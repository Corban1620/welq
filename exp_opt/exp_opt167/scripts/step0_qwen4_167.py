"""exp167 Step 0 / Part A Qwen4 16K prefill baseline & verification benchmark."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch
from safetensors.torch import save_file, load_file

OUT = ROOT / 'exp_opt/exp_opt167/results/step0_profile167.jsonl'
WORK = ROOT / 'exp_opt/exp_opt167/work/step0'
WORK.mkdir(parents=True, exist_ok=True)
QCKPT = {
    '2.25': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
    '3.0': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra',
}
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 900


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.25', '3.0'])
    ap.add_argument('--phase', default='step0', choices=['step0', 'after'])
    a = ap.parse_args()
    tier = a.tier
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    ckpt = QCKPT[tier]
    md = resolve_model_dir(str(ckpt))
    try:
        tok = load_qwen4_tokenizer(md)
    except Exception:
        tok = load_qwen4_tokenizer('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
    ids_all = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)]
    head_alias = (tier == '3.0')
    t0 = time.time()
    eng = Qwen4Engine(str(ckpt), max_ctx=16384, kv_dtype='bf16', verbose=False,
                      model_dir=str(md), engram_offload='ram',
                      prefill_head_alias=head_alias, kv_vram_fraction=1.0)
    load_s = time.time() - t0
    print(f'[qwen {tier} {a.phase}] loaded {load_s:.1f}s', flush=True)
    # warmup per exp149
    eng.prefill_chunked(ids_all[:128], chunk_size=256)
    torch.cuda.synchronize(); eng.reset_state()

    def single_call(ids):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=2048, resume=False)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, eng.logits.detach().clone()

    def outer_call(ids):
        oseg = 1024 if tier == '3.0' else 8192
        cs = 256 if tier == '3.0' else min(8192, oseg)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        pos = 0
        while pos < len(ids):
            end = min(len(ids), pos + oseg)
            eng.prefill_chunked(ids[pos:end], chunk_size=cs, resume=(pos > 0))
            pos = end
        torch.cuda.synchronize()
        return time.perf_counter() - t0, eng.logits.detach().clone()

    def _safe_try(fn, *a):
        try:
            dt, lg = fn(*a)
            return True, dt, lg, ''
        except Exception as e:
            return False, 0.0, None, f'{type(e).__name__}: {str(e)[:160]}'

    def outer_cfg():
        return 2048 if tier == '3.0' else 8192

    for ctx in (16384, 2048):
        ids = ids_all[:ctx]
        eng.reset_state(); gc.collect(); torch.cuda.empty_cache()
        if a.phase == 'step0' and tier == '3.0' and ctx == 16384:
            ok, dt0, lg0, msg = False, 0.0, None, 'known baseline single-shot 16K OOM'
        else:
            ok, dt0, lg0, msg = _safe_try(single_call, ids)
        gc.collect(); torch.cuda.empty_cache()
        if ok:
            use_mode = 'single'; call_fn = lambda z: single_call(z)
        else:
            print(f'[qwen {tier}] ctx={ctx} single baseline OOM -> outer fallback ({msg})', flush=True)
            eng.reset_state(); gc.collect(); torch.cuda.empty_cache()
            use_mode = 'outer_fallback'; call_fn = outer_call
        # warmup once in chosen mode
        call_fn(ids); torch.cuda.synchronize(); eng.reset_state()
        chosen_rows = []
        for r in range(2):
            eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            dt, lg = call_fn(ids)
            pk_alloc = torch.cuda.max_memory_allocated() / 2**30
            pk_res = torch.cuda.max_memory_reserved() / 2**30
            rec = dict(kind='qwen_prefill167', phase=a.phase, tier=tier, ctx=ctx, run=r,
                       mode=use_mode, prefill_s=round(dt, 4), tok_s=round(ctx / dt, 2),
                       peak_alloc_gib=round(pk_alloc, 4), peak_reserved_gib=round(pk_res, 4),
                       head_alias=head_alias)
            append(rec); chosen_rows.append(rec)
            print(f'[qwen {tier} {a.phase}] ctx={ctx} r={r} {use_mode} {dt:.3f}s {ctx/dt:.1f} tok/s peakA {pk_alloc:.3f} peakR {pk_res:.3f}', flush=True)
        ms = [r['prefill_s'] for r in chosen_rows]
        append(dict(kind='qwen_prefill_summary167', phase=a.phase, tier=tier, ctx=ctx, mode=use_mode,
                    mean_s=round(statistics.mean(ms), 4), mean_tok_s=round(ctx / statistics.mean(ms), 2),
                    max_peak_alloc_gib=max(r['peak_alloc_gib'] for r in chosen_rows),
                    max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in chosen_rows)))
        if ctx == 16384:
            if a.phase == 'step0':
                save_file({'logits': lg.detach().float().cpu().contiguous(),
                           'mode': torch.tensor([0 if use_mode == 'single' else 1])},
                          str(WORK / f'prefill_ref_qwen_{tier}.safetensors'))
            else:
                refp = WORK / f'prefill_ref_qwen_{tier}.safetensors'
                if refp.exists():
                    rl = load_file(str(refp))['logits'].float().to(lg.device).reshape(-1)
                    curv = lg.detach().float().reshape(-1).cpu()
                    cos = float(torch.dot(curv, rl) / (curv.norm() * rl.norm() + 1e-30))
                    mdiff = float((curv - rl).abs().max())
                    cur_tok = int(lg.argmax().item()); gt = []
                    for _ in range(32):
                        gt.append(cur_tok); eng.run_token(cur_tok, use_graph=False, sync=True)
                        cur_tok = int(eng.get_argmax())
                    append(dict(kind='qwen_prefill_parity167', tier=tier, ctx=16384,
                                logits_cos=cos, logits_max_abs=mdiff, base_mode_recorded=True,
                                mode_after=use_mode))

        # stage profile pass on chosen mode
        import welq.engine.qwen4_prefill as qp
        pctx_cls = qp._PrefillCtx
        evs = {}; in_mlp = [0]
        names = ['mlp_stage', 'gdn_chunk', '_gdn_delta_fast', 'qsa_chunk', '_qsa_sparse_attn_fast',
                 'lin_chunk', 'gated_residual_into', 'ple_chunk', 'gather_engram_gpu']
        saved = {}
        for nm in names:
            if not hasattr(pctx_cls, nm): continue
            orig = getattr(pctx_cls, nm); saved[nm] = orig
            def mk(_o=orig, _nm=nm):
                def w(self, *args, **kw):
                    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
                    if _nm == 'mlp_stage': in_mlp[0] += 1
                    s.record()
                    try: return _o(self, *args, **kw)
                    finally:
                        e.record(); evs.setdefault(_nm, []).append((s, e))
                        if _nm == 'mlp_stage': in_mlp[0] -= 1
                        if _nm == 'lin_chunk' and in_mlp[0] > 0: evs.setdefault('lin_in_mlp', []).append((s, e))
                return w
            setattr(pctx_cls, nm, mk())
        eng.reset_state(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        dt, _ = call_fn(ids)
        torch.cuda.synchronize()
        for nm, orig in saved.items(): setattr(pctx_cls, nm, orig)
        sm = {k: round(sum(s.elapsed_time(e) for s, e in v), 2) for k, v in evs.items()}
        sm['wall_ms'] = round(dt * 1000, 2)
        sm['moe_non_linear_ms'] = round(sm.get('mlp_stage', 0) - sm.get('lin_in_mlp', 0), 2)
        append(dict(kind='qwen_prefill_stages167', phase=a.phase, tier=tier, ctx=ctx, mode=use_mode, stages=sm))
        print(f'[qwen {tier} {a.phase}] stages ctx={ctx} {use_mode} {sm}', flush=True)
    print(f'done qwen {tier} {a.phase}', flush=True)


if __name__ == '__main__':
    main()
