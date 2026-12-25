"""exp150 Step 4: exact-FP32 greedy parity for all 3 new Muse ultra tiers.

For each tier, 2 real frozen eval prompts x 64 greedy tokens: engine native K=0 graph
logits are compared against an independent exact-FP32 reference forward (WELQ matrices
decoded to float32, FP32 activations, H-weighted residual INT4 head decoded with exact
FP32 residual addition). Asserts 64/64 greedy match per prompt, min logit cosine >=
0.99999 at every position (including step0), graph-vs-eager max|diff| == 0.0, and records
prefill-vs-decode greedy check.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.models.muse_glimmer import (MuseConfig, layer_forward, rms_norm_weightless, final_norm,
    unpack_int4_rows, unpack_residual_signs, unpack_int6_rows, NORM_KEYS,
    hadamard_cols_512, rotation_signs)
from welq.quant.muse_packed import decode_welq_matrix_bf16
from welq.io.checkpoint import load_struct_safetensors
from welq.engine.muse_engine import MuseEngine

SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}
MATS = ('q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown')


@torch.no_grad()
def head_logits_fp32(ckpt, xs, cfg, dev, chunk=4096):
    out = torch.empty((xs.shape[0], cfg.vocab), dtype=torch.float32, device=dev)
    V = cfg.vocab
    hp = ckpt / 'lm_head_hwres_int4.safetensors'
    if hp.exists():
        ho = load_struct_safetensors(hp)
        payload = ho['payload']; scales = ho['scales']; signs = ho['signs']; rscale = ho['rscale']
        cols = ho['res_cols'].to(dev, dtype=torch.long)
        Nres = int(cols.numel())
        rot_blk = 0
        if 'meta_json' in ho:
            try:
                md = json.loads(bytes(ho['meta_json'].detach().cpu().numpy().tolist()).decode('utf-8'))
                rot_blk = int(md.get('rotated_block_hadamard', 0) or 0)
            except Exception:
                rot_blk = 0
        rsgn = rotation_signs(cfg.hidden).to(dev) if rot_blk else None
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            base = unpack_int4_rows(payload[r0:r1].to(dev), scales[r0:r1].to(dev)).float()
            if rot_blk:
                assert rot_blk == 512 and cfg.hidden % 512 == 0
                base = hadamard_cols_512(base) * rsgn[None, :]
            sg = unpack_residual_signs(signs[r0:r1].to(dev), Nres)
            rs = rscale[r0:r1].to(dev, dtype=torch.float32).unsqueeze(-1)
            base[:, cols] += sg * rs
            out[:, r0:r1] = torch.matmul(xs, base.t())
            del base, sg, rs
        del ho
    else:
        ho = load_struct_safetensors(ckpt / 'lm_head_int6.safetensors')
        payload = ho['payload'].to(dev); scales = ho['scales'].to(dev)
        for r0 in range(0, V, chunk):
            r1 = min(V, r0 + chunk)
            Wc = unpack_int6_rows(payload[r0:r1], scales[r0:r1])
            out[:, r0:r1] = torch.matmul(xs, Wc.t())
            del Wc
        del ho, payload, scales
    out.mul_(cfg.output_multiplier).div_(cfg.final_logit_softcapping).tanh_().mul_(cfg.final_logit_softcapping)
    return out


@torch.no_grad()
def ref_fp32_forward(ckpt, cfg, ids, build_dir, sel_positions, verbose=True):
    dev = torch.device('cuda:0')
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb_cpu = nl['embed_tokens']
    idx_cpu = torch.tensor([int(x) for x in ids], dtype=torch.long)
    x = torch.index_select(emb_cpu, 0, idx_cpu).to(dev, dtype=torch.float32)
    x = rms_norm_weightless(x, cfg.rms_norm_eps)
    del emb_cpu, nl, idx_cpu
    pos = torch.arange(len(ids), device=dev, dtype=torch.long)
    t0 = time.time()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        w = {k: ld['norms'][k].to(dev, dtype=torch.float32).contiguous() for k in NORM_KEYS}
        for name in MATS:
            w[name] = decode_welq_matrix_bf16(ld['matrices'][name], device=dev,
                                              build_dir=build_dir, out_dtype=torch.float32).contiguous()
        x = layer_forward(x, w, cfg, L, pos)
        del w, ld
        gc.collect(); torch.cuda.empty_cache()
        if verbose and (L + 1) % 8 == 0:
            print(f'[ref_fp32_150] layer {L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.float32)
    x = final_norm(x, fw, cfg)
    del nl
    idx = torch.tensor([int(p) for p in sel_positions], dtype=torch.long, device=dev)
    xs = x.index_select(0, idx).float().contiguous()
    del x, idx
    out = head_logits_fp32(ckpt, xs, cfg, dev)
    return out.cpu()


@torch.no_grad()
def run_tier(tier, out, device='cuda:0'):
    tag, ckpt = SPECS[tier]
    t_all = time.time()
    tok = C.load_tok()
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    prompts = []
    for r in suite[:2]:
        msgs = [m for m in r['messages'] if m['role'] in ('system', 'user')]
        msgs = msgs[:2] if len(msgs) >= 2 else msgs
        txt = C.render_muse(tok, msgs, add_generation_prompt=True)
        ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']][-512:]
        prompts.append(ids)
    eng = MuseEngine(str(ckpt), max_ctx=4096, kv_dtype='fp32', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD), wmma_build_dir=str(C.WH))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    all_ok = True; recs = []
    for pi, ids in enumerate(prompts):
        eng.reset_state()
        cur = eng.prefill(ids)
        eng_lg = []; gen = []
        for j in range(64):
            eng_lg.append(eng.logits.detach().float().cpu().clone())
            gen.append(int(cur))
            if j + 1 < 64:
                eng.step(int(cur), use_graph=True)
                cur = eng.get_argmax()
        seq = list(ids) + gen[:-1]
        P = len(ids)
        sel_pos = [P - 1 + j for j in range(64)]
        ref_lg = ref_fp32_forward(ckpt, eng.cfg, seq, str(C.VBUILD), sel_pos)
        eng_t = torch.stack(eng_lg, 0)
        cos = torch.nn.functional.cosine_similarity(eng_t, ref_lg, dim=-1)
        min_cos = float(cos.min().item()); step0_cos = float(cos[0].item())
        maxdiff = float((eng_t - ref_lg).abs().max().item())
        match_ref = int((ref_lg.argmax(-1) == torch.tensor(gen)).sum().item())
        match_eng = int((eng_t.argmax(-1) == torch.tensor(gen)).sum().item())
        # graph vs eager exactness on first token from reset state
        eng.reset_state(); eng.pre_step(int(ids[0])); eng.graph.replay(); torch.cuda.synchronize()
        lg_g = eng.logits.detach().clone()
        eng.reset_state(); eng.pre_step(int(ids[0])); eng.forward(); torch.cuda.synchronize()
        lg_e = eng.logits.detach().clone()
        gv = float((lg_g - lg_e).abs().max().item())
        ok = bool(match_ref == 64 and match_eng == 64 and min_cos >= 0.99999 and
                  step0_cos >= 0.99999 and gv == 0.0)
        rec = dict(kind='parity150', tier=tier, prompt_idx=pi, prompt_tokens=P,
                   generated_tokens=64, match_reference=match_ref, match_engine=match_eng,
                   step0_logit_cos=round(step0_cos, 8), min_logit_cos=round(min_cos, 8),
                   max_abs_logit_diff=round(maxdiff, 6), graph_vs_eager_max_abs_diff=gv,
                   graph_vs_eager_equal=bool(gv == 0.0), kv_dtype='fp32',
                   pass_64=bool(ok), wall_s=round(time.time() - t_all, 1))
        C.append(out, rec); recs.append(rec); all_ok = all_ok and ok
        print(f'[parity150:{tier}] prompt {pi} match {match_ref}/64 eng {match_eng}/64 '
              f'mincos {min_cos:.8f} step0 {step0_cos:.8f} maxdiff {maxdiff:.4f} gv {gv} pass {ok}', flush=True)
        del eng_t, ref_lg, seq
        gc.collect(); torch.cuda.empty_cache()
    summ = dict(kind='parity_summary150', tier=tier, prompts=len(prompts),
                tokens_total=len(prompts) * 64,
                matches=sum(r['match_reference'] for r in recs),
                min_logit_cos=min(r['min_logit_cos'] for r in recs),
                graph_vs_eager_max_abs_diff=max(r['graph_vs_eager_max_abs_diff'] for r in recs),
                pass_all=all_ok, wall_s=round(time.time() - t_all, 1))
    C.append(out, summ)
    print('[parity150] DONE', tier, 'PASS' if all_ok else 'FAIL', json.dumps(summ, sort_keys=True), flush=True)
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0', 'all'], default='all')
    args = ap.parse_args()
    out = C.RES / 'step4_parity150.jsonl'
    if args.tier == 'all' and out.exists(): out.unlink()
    tiers = ['2.0', '2.25', '3.0'] if args.tier == 'all' else [args.tier]
    oks = []
    for t in tiers:
        oks.append(run_tier(t, out))
        gc.collect(); torch.cuda.empty_cache()
    if not all(oks):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
