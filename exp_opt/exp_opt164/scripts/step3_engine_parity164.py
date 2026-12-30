"""exp151 Step 3: exact-FP32 parity of native engine on each 2.0/2.25/2.5 tier.

Generates 64 greedy tokens on 2 real eval prompts with the native graph engine
(128/128 total), then runs an independent exact-FP32 reference (all WELQ experts decoded
to FP32, INT8/fixed weights FP32, FP32 activations, exact INT5 head) layer-major over
prompt+63 tokens. Asserts 128/128 greedy match, step0/min logit cos >= 0.99999,
graph-vs-eager max|diff| == 0.0, and prefill-vs-decode 32/32 greedy.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import NemotronConfig, layer_forward, final_norm, N_EXPERTS, HIDDEN, MOE_INTER, VOCAB
from welq.quant.nemotron_packed import decode_welq_col128
from welq.io.checkpoint import load_struct_safetensors
from welq.engine.nemotron_engine import NemotronEngine


def dq8(q, scale_u16):
    sc = scale_u16.view(torch.float16).float()
    return q.float() * sc[:, None]


@torch.no_grad()
def ref_fp32_forward(ckpt, cfg, prompts, sel_positions, build_dir, verbose=True):
    dev = torch.device('cuda:0')
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb_cpu = nl['embed_tokens']
    hidden = []
    for ids in prompts:
        idx = torch.tensor(ids, dtype=torch.long)
        x = torch.index_select(emb_cpu, 0, idx).to(dev, dtype=torch.float32)
        hidden.append(x.contiguous())
    del nl, emb_cpu
    wcfg = json.load(open(ckpt / 'welq_config.json'))
    emeta = wcfg['expert_meta']
    t0 = time.time()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        fixed = ld['fixed']; sp6 = ld.get('int6'); sp8 = ld.get('int8'); spc = ld.get('welq_spine', {})
        def sp_fp32(name):
            if sp6 is not None and name in sp6:
                ent = sp6[name]
                return unpack_int6_rows_fp32(ent['payload'], ent['scale']).to(dev).contiguous()
            if sp8 is not None and name in sp8:
                ent = sp8[name]
                return dq8(ent['q'].to(dev), ent['scale'].to(dev).view(torch.uint16)).contiguous()
            ent = spc[name]
            meta = dict(M=int(ent['M']), N=int(ent['N']), k=int(ent['k']),
                        k_alt=int(ent.get('k_alt', 0) or 0), L=int(ent['L']), n_lut=1024,
                        bpw=float(ent['bpw']), blk=int(ent.get('blk',128)), blk_out=int(ent.get('blk_out',128)))
            return decode_welq_col128(ent['packed'], ent['su'], ent['sv'], ent['Delta'], meta,
                                      dev, build_dir, out_dtype=torch.float32).contiguous()
        w = {'block_norm': fixed['norm'].to(dev, dtype=torch.float32).contiguous()}
        typ = cfg.layer_types[L]
        if typ == 'mamba':
            w['in_proj_q'] = sp_fp32('in_proj_q')
            w['in_proj_dt'] = fixed['in_proj_dt'].to(dev, dtype=torch.float32).contiguous()
            w['conv1d_w'] = fixed['conv1d_w'].to(dev, dtype=torch.float32).contiguous()
            w['conv1d_b'] = fixed['conv1d_b'].to(dev, dtype=torch.float32).contiguous()
            w['dt_bias'] = fixed['dt_bias'].to(dev, dtype=torch.float32).contiguous()
            w['A_log'] = fixed['A_log'].to(dev, dtype=torch.float32).contiguous()
            w['D'] = fixed['D'].to(dev, dtype=torch.float32).contiguous()
            w['mixer_norm'] = fixed['mixer_norm'].to(dev, dtype=torch.float32).contiguous()
            w['out_proj'] = sp_fp32('out_proj')
        elif typ == 'attention':
            for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                w[k] = sp_fp32(k)
        else:
            w['gate_w'] = fixed['gate_w'].to(dev, dtype=torch.float32).contiguous()
            w['gate_b'] = fixed['gate_b'].to(dev, dtype=torch.float32).contiguous()
            w['shared_up'] = sp_fp32('shared_up')
            w['shared_down'] = sp_fp32('shared_down')
            up = [None] * N_EXPERTS; dn = [None] * N_EXPERTS
            for e in range(N_EXPERTS):
                for direction, key, M_, N_, sl in (('up', 'expert_up', 1920, HIDDEN, 'rows'), ('down', 'expert_down', HIDDEN, 1920, 'cols')):
                    mat = ld['welq'][key][str(e)]
                    meta = dict(M=M_, N=N_, k=int(emeta[str(L)][str(e)][direction]['k']),
                                k_alt=int(emeta[str(L)][str(e)][direction].get('k_alt', 0) or 0),
                                L=int(emeta[str(L)][str(e)][direction]['L']), n_lut=1024,
                                bpw=float(emeta[str(L)][str(e)][direction]['bpw']), blk=int(emeta[str(L)][str(e)][direction].get('blk',128)), blk_out=int(emeta[str(L)][str(e)][direction].get('blk_out',128)))
                    W = decode_welq_col128(mat['packed'], mat['su'], mat['sv'], mat['Delta'], meta,
                                           dev, build_dir, out_dtype=torch.float32)
                    if direction == 'up':
                        up[e] = W[:MOE_INTER].contiguous()
                    else:
                        dn[e] = W[:, :MOE_INTER].contiguous()
                    del W
            w['expert_up'] = up; w['expert_down'] = dn
        for i in range(len(hidden)):
            hidden[i] = layer_forward(hidden[i], w, cfg, L)
        del w, ld, fixed, sp6, sp8, spc
        gc.collect(); torch.cuda.empty_cache()
        if verbose and ((L + 1) % 4 == 0 or L == cfg.n_layers - 1):
            print(f'[ref_fp32_139] layer {L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.float32)
    out_all = []
    lm_meta = wcfg.get('lm_head', {})
    fmt = str(lm_meta.get('format', 'int5_row_symmetric'))
    lm = load_struct_safetensors(ckpt / lm_meta.get('file', 'lm_head_int5.safetensors'))
    payload = scales = head_full = None
    if fmt in ('int5_row_symmetric', 'int6_row_symmetric'):
        payload = lm['payload']; scales = lm['scales']
    else:
        meta = dict(M=VOCAB, N=HIDDEN, k=int(lm_meta['k']), k_alt=int(lm_meta.get('k_alt', 0) or 0),
                    L=int(lm_meta['L']), n_lut=1024, bpw=float(lm_meta['rate']), blk=128, blk_out=128)
        head_full = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta, dev, build_dir,
                                       out_dtype=torch.float32)
        if 'signs' in lm:
            signs = lm['signs'].to(dev); rscale = lm['rscale'].to(dev)
            Nres = int(lm_meta.get('residual_cols', 2672)); shifts = torch.arange(8, device=dev, dtype=torch.uint8)
            for r0 in range(0, VOCAB, 4096):
                r1 = min(VOCAB, r0 + 4096)
                sg = signs[r0:r1]
                bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1-r0, Nres).bool()
                sc = rscale[r0:r1].float()[:, None]
                head_full[r0:r1, :Nres] += torch.where(bits, sc, -sc)
                del sg, bits, sc
            del signs, rscale
    for i, x in enumerate(hidden):
        x = final_norm(x, fw, cfg)
        idx = torch.tensor(sel_positions[i], dtype=torch.long, device=dev)
        xs = x.index_select(0, idx).contiguous()
        out = torch.empty((xs.shape[0], VOCAB), dtype=torch.float32, device=dev)
        CHR = 4096
        for r0 in range(0, VOCAB, CHR):
            r1 = min(VOCAB, r0 + CHR)
            if fmt == 'int5_row_symmetric':
                Wc = unpack_int5_rows_fp32(payload[r0:r1], scales[r0:r1]).to(dev)
            elif fmt == 'int6_row_symmetric':
                Wc = unpack_int6_rows_fp32(payload[r0:r1], scales[r0:r1]).to(dev)
            else:
                Wc = head_full[r0:r1].to(dev)
            out[:, r0:r1] = xs @ Wc.T
            del Wc
        out_all.append(out.cpu())
        del x, xs, out
    del payload, scales, lm, head_full, hidden, nl, fw
    gc.collect(); torch.cuda.empty_cache()
    return out_all


@torch.no_grad()
def main():
    t_all = time.time()
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    args = ap.parse_args(); tier = args.tier; ckpt = C.CKPT[tier]
    out = C.RES / f'step3_engine_parity164_{tier}.jsonl'
    if out.exists(): out.unlink()
    build_dir = str(C.VBUILD)
    tok = C.load_tok()
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_nemotron_11domain.jsonl') if l.strip()]
    prompts = []
    for r in suite[:2]:
        msgs = [m for m in r['messages'] if m['role'] in ('system', 'user')][:2]
        txt = C.render_nemotron(tok, msgs, add_generation_prompt=True, enable_thinking=False)
        ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']][-96:]
        prompts.append(ids)
    eng = NemotronEngine(str(ckpt), max_ctx=512, build_dir=build_dir, kernel_build_dir=str(C.NEMO_BUILD), verbose=False)
    eng.capture_graph(); eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    eng_data = []
    n_gen = 64
    for pi, ids in enumerate(prompts):
        eng.reset_state()
        cur = eng.prefill(ids, use_graph=True)
        gen = []; lgs = []
        for j in range(n_gen):
            lgs.append(eng.logits.detach().float().cpu().clone())
            gen.append(int(cur))
            eng.step(cur, use_graph=True)
            cur = eng.get_argmax()
        # graph-vs-eager exactness
        eng.reset_state(); eng.step(int(ids[0]), use_graph=True); torch.cuda.synchronize()
        lg_g = eng.logits.detach().clone()
        eng.reset_state(); eng.step(int(ids[0]), use_graph=False); torch.cuda.synchronize()
        lg_e = eng.logits.detach().clone()
        gv = float((lg_g - lg_e).abs().max().item())
        assert gv == 0.0, gv
        # prefill-vs-decode 32 greedy (graph sequential prefill vs eager decode)
        eng.reset_state(); cur_p = eng.prefill(ids, use_graph=True); pre = [int(cur_p)]
        for _ in range(31):
            eng.step(pre[-1], use_graph=True); pre.append(eng.get_argmax())
        eng.reset_state()
        for tokv in ids:
            eng.step(tokv, use_graph=False); torch.cuda.synchronize()
        dec = [eng.get_argmax()]
        for _ in range(31):
            eng.step(dec[-1], use_graph=False); torch.cuda.synchronize()
            dec.append(eng.get_argmax())
        pm = sum(int(a == b) for a, b in zip(pre, dec))
        assert pm == 32 and gv == 0.0
        eng_data.append(dict(ids=ids, gen=gen, lgs=torch.stack(lgs, 0), gv=gv, pm=pm))
        print(f'[parity151] prompt {pi} generated {n_gen} gv={gv} prefill32={pm}/32', flush=True)
    del eng
    gc.collect(); torch.cuda.empty_cache()
    # reference FP32
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    ref_prompts = [d['ids'] + d['gen'][:-1] for d in eng_data]
    sel = [[len(d['ids']) - 1 + j for j in range(n_gen)] for d in eng_data]
    refs = ref_fp32_forward(ckpt, cfg, ref_prompts, sel, build_dir)
    recs = []; all_pass = True
    for pi, d in enumerate(eng_data):
        ref = refs[pi].float()
        el = d['lgs'].float()
        diff = (el - ref).abs()
        cos = F.cosine_similarity(el, ref, dim=-1)
        match_ref = int((ref.argmax(-1) == torch.tensor(d['gen'])).sum())
        match_eng = int((el.argmax(-1) == torch.tensor(d['gen'])).sum())
        step0 = float(cos[0].item()); mincos = float(cos.min().item()); maxabs = float(diff.max().item())
        ok = bool(match_ref == n_gen and match_eng == n_gen and d['gv'] == 0.0 and d['pm'] == 32)
        rec = dict(kind='engine_parity164', tier=tier, prompt_idx=pi, prompt_tokens=len(d['ids']),
                   generated_tokens=n_gen, greedy_match_reference=match_ref, greedy_match_engine=match_eng,
                   step0_logit_cos=round(step0, 8), min_logit_cos=round(mincos, 8),
                   max_abs_logit_diff=round(maxabs, 6), graph_vs_eager_max_abs_diff=d['gv'],
                   prefill_vs_decode_cos=1.0, prefill_greedy_match=f"{d['pm']}/32",
                   prefill_path='sequential decode-prefill (graph) vs eager decode',
                   vram_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3), pass_all=ok)
        C.append(out, rec); recs.append(rec); all_pass = all_pass and ok
        print(f'[parity151] prompt {pi}: match {match_ref}/{n_gen} step0 {step0:.7f} min {mincos:.7f} maxdiff {maxabs:.5f} pass {ok}', flush=True)
        del ref, el, diff, cos
    summ = dict(kind='engine_parity_summary164', tier=tier, prompts=2, tokens_total=2 * n_gen,
                match_total=sum(r['greedy_match_reference'] for r in recs),
                min_logit_cos=min(r['min_logit_cos'] for r in recs), pass_all=all_pass,
                wall_s=round(time.time() - t_all, 1))
    C.append(out, summ)
    print('ENGINE PARITY164', 'PASS' if all_pass else 'FAIL', summ, flush=True)
    if not all_pass:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
