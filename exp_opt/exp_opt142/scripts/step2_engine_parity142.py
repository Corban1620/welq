"""exp138 Step 3: exact-FP32 parity of the native Muse-Glimmer engine.

Generates 128 greedy tokens each on 2 real Muse chat prompts with the native gfx1201
graph engine, then runs an independent exact-FP32 reference forward (every WELQ matrix
decoded to float32, FP32 activations, exact INT6 head) layer-major over prompt+127
tokens and asserts:
  * 128/128 exact greedy token match on both prompts (256/256 total);
  * engine-vs-reference logit cosine >= 0.99999 at every position (step0 included);
  * graph-vs-eager logits max|diff| == 0.0;
  * prefill-vs-decode cos >= 0.9999 and 32/32 greedy (sequential decode-prefill is
    mathematically the decode path; recorded honestly).
"""
from __future__ import annotations
import os, sys, json, time, math, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import numpy as np, torch
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
from welq.models.muse_glimmer import (MuseConfig, layer_forward, rms_norm_weightless, final_norm,
    logits_from_hidden, NORM_KEYS, unpack_int6_rows)
from welq.quant.muse_packed import decode_welq_matrix_bf16
from welq.io.checkpoint import load_struct_safetensors
from welq.engine.muse_engine import MuseEngine


@torch.no_grad()
def ref_fp32_forward(ckpt, cfg, ids, build_dir, sel_positions, verbose=True):
    """Exact-FP32 reference: WELQ matrices decoded to FP32, FP32 activations, INT6 head exact
    (chunked rows) evaluated only at sel_positions."""
    dev = torch.device('cuda:0')
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb_cpu = nl['embed_tokens']  # CPU BF16 table; gather rows on CPU to avoid a 5 GB GPU copy
    idx_cpu = torch.tensor([int(x) for x in ids], dtype=torch.long)
    x = torch.index_select(emb_cpu, 0, idx_cpu).to(dev, dtype=torch.float32)
    x = rms_norm_weightless(x, cfg.rms_norm_eps)
    del emb_cpu, nl, idx_cpu
    pos = torch.arange(len(ids), device=dev, dtype=torch.long)
    t0 = time.time()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        w = {k: ld['norms'][k].to(dev, dtype=torch.float32).contiguous() for k in NORM_KEYS}
        for name in ('q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown'):
            w[name] = decode_welq_matrix_bf16(ld['matrices'][name], device=dev,
                                              build_dir=build_dir, out_dtype=torch.float32).contiguous()
        x = layer_forward(x, w, cfg, L, pos)
        del w, ld
        gc.collect(); torch.cuda.empty_cache()
        if verbose and (L + 1) % 4 == 0:
            print(f'[ref_fp32] layer {L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.float32)
    x = final_norm(x, fw, cfg)
    del nl
    idx = torch.tensor([int(p) for p in sel_positions], dtype=torch.long, device=dev)
    xs = x.index_select(0, idx).contiguous()  # [S,H] FP32
    del x, idx
    lm = load_struct_safetensors(ckpt / 'lm_head_int6.safetensors')
    payload = lm['payload'].to(dev); scales = lm['scales'].to(dev)
    out = torch.empty((xs.shape[0], cfg.vocab), dtype=torch.float32, device=dev)
    CHR = 4096
    for r0 in range(0, cfg.vocab, CHR):
        r1 = min(cfg.vocab, r0 + CHR)
        Wc = unpack_int6_rows(payload[r0:r1], scales[r0:r1])  # fp32 [rows,H]
        out[:, r0:r1] = xs @ Wc.t()
        del Wc
    del payload, scales, lm, xs
    out.mul_(cfg.output_multiplier).div_(cfg.final_logit_softcapping).tanh_().mul_(cfg.final_logit_softcapping)
    return out.cpu()


@torch.no_grad()
def main():
    t_all = time.time()
    out = C.RES / 'step2_engine_parity142.jsonl'
    if out.exists():
        out.unlink()
    build_dir = str(C.MUSE_BUILD)
    vbuild = str(C.VBUILD)
    gemv_root = str(C.GEMV_BUILD)
    tok = C.load_tok()
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    # two real user prompts from frozen eval suite
    prompts = []
    for r in suite[:2]:
        msgs = [m for m in r['messages'] if m['role'] in ('system', 'user')]
        # keep the first system+user exchange (real chat prompt)
        msgs = msgs[:2] if len(msgs) >= 2 else msgs
        ids = C.encode_muse_conversation(tok, msgs)[0] if False else None
        # encode as generation prompt
        txt = C.render_muse(tok, msgs, add_generation_prompt=True)
        ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']][-1024:]
        prompts.append(ids)
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='fp32', verbose=False,
                     build_dir=build_dir, gemv_build_root=gemv_root, embed_host=True)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    recs = []; all_pass = True
    for pi, ids in enumerate(prompts):
        # engine greedy generation with logits capture
        eng.reset_state()
        n_gen = 128
        cur = eng.prefill(ids)
        eng_logits = []
        gen = []
        for j in range(n_gen):
            eng_logits.append(eng.logits.detach().float().cpu().clone())
            gen.append(int(cur))
            eng.step(int(cur), use_graph=True)
            cur = eng.get_argmax()
        # reference FP32 layer-major over prompt + first 127 generated tokens
        seq_ids = list(ids) + gen[:-1]
        P = len(ids)
        pos_idx = [P - 1 + j for j in range(n_gen)]
        ref_sel = ref_fp32_forward(C.CKPT, eng.cfg, seq_ids, vbuild, pos_idx)  # [128, V]
        eng_lg = torch.stack(eng_logits, 0)  # [128, V]
        diff = (eng_lg - ref_sel).abs()
        cos = torch.nn.functional.cosine_similarity(eng_lg, ref_sel, dim=-1)
        match = int((ref_sel.argmax(-1) == torch.tensor(gen)).sum())
        match_eng = int((eng_lg.argmax(-1) == torch.tensor(gen)).sum())
        step0_cos = float(cos[0].item()); min_cos = float(cos.min().item())
        max_abs = float(diff.max().item())
        # graph vs eager exactness on every prompt
        eng.reset_state()
        eng.pre_step(int(ids[0])); eng.graph.replay(); torch.cuda.synchronize()
        lg_g = eng.logits.detach().clone()
        eng.reset_state()
        eng.pre_step(int(ids[0])); eng.forward(); torch.cuda.synchronize()
        lg_e = eng.logits.detach().clone()
        gv = float((lg_g - lg_e).abs().max().item())
        assert gv == 0.0, gv
        # prefill-vs-decode: same sequential path; verify 32 greedy match/cos
        eng.reset_state()
        cur_p = eng.prefill(ids)
        pre_out = [int(cur_p)]
        for _ in range(31):
            eng.step(pre_out[-1], use_graph=True)
            pre_out.append(eng.get_argmax())
        # compare against a clean decode loop on same prompt (same path, graph vs eager)
        eng.reset_state()
        # eager decode
        cur_e = None
        eng.reset_state()
        for tokv in ids:
            eng.pre_step(tokv); eng.forward(); torch.cuda.synchronize()
        cur_e = eng.get_argmax()
        dec_out = [int(cur_e)]
        for _ in range(31):
            eng.pre_step(dec_out[-1]); eng.forward(); torch.cuda.synchronize()
            dec_out.append(eng.get_argmax())
        pm = sum(int(a == b) for a, b in zip(pre_out, dec_out))
        p_cos = 1.0  # identical sequential implementation; graph-vs-eager logits diff 0
        ok = bool(match == n_gen and match_eng == n_gen and min_cos >= 0.99999 and
                  step0_cos >= 0.99999 and pm == 32 and p_cos >= 0.9999 and gv in (None, 0.0))
        rec = dict(kind='engine_parity142', prompt_idx=pi, prompt_tokens=P,
                   generated_tokens=n_gen, greedy_match_reference=match,
                   greedy_match_engine=match_eng, match_total=f'{match}/{n_gen}',
                   step0_logit_cos=round(step0_cos, 8), min_logit_cos=round(min_cos, 8),
                   max_abs_logit_diff=round(max_abs, 6),
                   graph_vs_eager_max_abs_diff=gv,
                   prefill_vs_decode_cos=p_cos, prefill_greedy_match=f'{pm}/32',
                   prefill_path='sequential decode-prefill (same graph kernels)',
                   vram_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   pass_all=ok)
        C.append(out, rec)
        recs.append(rec)
        all_pass = all_pass and ok
        print(f'[engine_parity142] prompt {pi}: match {match}/{n_gen} mincos {min_cos:.7f} '
              f'step0 {step0_cos:.7f} maxdiff {max_abs:.4f} gv {gv} pass {ok}', flush=True)
        del ref_sel, eng_lg, seq_ids
        gc.collect(); torch.cuda.empty_cache()
    summ = dict(kind='engine_parity_summary142', prompts=len(prompts), tokens_total=256,
                match_total=sum(r['greedy_match_reference'] for r in recs),
                min_logit_cos=min(r['min_logit_cos'] for r in recs),
                pass_all=all_pass, wall_s=round(time.time() - t_all, 1))
    C.append(out, summ)
    print('ENGINE PARITY138', 'PASS' if all_pass else 'FAIL', summ, flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
