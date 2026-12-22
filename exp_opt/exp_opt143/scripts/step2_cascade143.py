"""exp143 Step2: Cascade3 --offload none K=0 regression + 8GiB hybrid 64/64 parity."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import numpy as np, torch
import common143 as C
from welq.engine.nemotron_engine import NemotronEngine

OUT = C.RES / 'step2_cascade143.jsonl'
REF = Path('/tmp/opencode/nem_ref143.npz')


def main():
    out_exists = OUT.exists()
    if out_exists:
        OUT.unlink()
    base141 = [json.loads(l) for l in open(C.ROOT / 'exp_opt/exp_opt141/results/step3_engine_bench141.jsonl') if l.strip()]
    b0 = next(r for r in base141 if r.get('kind') == 'speed_k0_141' and r.get('ctx') == 128)['tok_s']
    # ---- offload none K=0 regression ----
    t0 = time.time()
    eng = NemotronEngine(str(C.C141), max_ctx=2048, verbose=False, offload='none')
    load_s = time.time() - t0
    eng.capture_graph(); eng.reset_state()
    ids = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
    cur = int(eng.get_argmax())
    tw0 = time.time()
    while time.time() - tw0 < 1.0:
        eng.step(cur, use_graph=True); cur = int(eng.get_argmax())
    for _ in range(32):
        eng.step(cur, use_graph=True); cur = int(eng.get_argmax())
    torch.cuda.synchronize()
    import statistics
    trials = []
    for trial in range(3):
        t0 = time.perf_counter()
        for _ in range(128):
            eng.step(cur, use_graph=True); cur = int(eng.get_argmax())
        torch.cuda.synchronize()
        wall_t = time.perf_counter() - t0
        trials.append(128 / wall_t)
    tok_s = statistics.median(trials)
    wall = 128 / tok_s
    reg = (b0 - tok_s) / b0 * 100.0
    rec0 = dict(kind='none_cascade_k0_143', ckpt='cascade3', offload_none_fast_path=(eng.offload is None),
                tok_s=round(tok_s, 3), baseline_tok_s=round(b0, 3),
                regression_pct=round(reg, 3), pass_zero_regression=bool(reg <= 1.0 and eng.offload is None),
                load_s=round(load_s, 2), wall_s=round(wall, 4), tokens=128,
                trial_tok_s=[round(x, 3) for x in trials])
    C.append(OUT, rec0); print('[none cascade]', rec0, flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()
    # ---- 8 GiB hybrid 64/64 parity ----
    ref = np.load(REF)
    t0 = time.time()
    eng = NemotronEngine(str(C.C141), max_ctx=512, verbose=False, offload='hybrid',
                         vram_budget_gb=8.0)
    load_s = time.time() - t0
    eng.capture_graph()
    torch.cuda.reset_peak_memory_stats()
    tok0 = eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
    lp = eng.logits.float().cpu().numpy().copy()
    pre_maxabs = float(np.max(np.abs(lp - ref['logits_pre'])))
    pre_cos = float(np.dot(lp, ref['logits_pre']) /
                    (np.linalg.norm(lp) * np.linalg.norm(ref['logits_pre']) + 1e-30))
    rt = [int(x) for x in ref['tokens']]; rsteps = ref['steps']
    cur = tok0; out = []; max_abs = 0.0; min_cos = 1.0
    for i in range(64):
        out.append(cur)
        eng.step(cur, use_graph=True); torch.cuda.synchronize()
        lg = eng.logits.float().cpu().numpy()
        max_abs = max(max_abs, float(np.max(np.abs(lg - rsteps[i]))))
        if i < 8:
            min_cos = min(min_cos, float(np.dot(lg, rsteps[i]) /
                          (np.linalg.norm(lg) * np.linalg.norm(rsteps[i]) + 1e-30)))
        cur = int(eng.get_argmax())
    match = sum(int(a == b) for a, b in zip(out, rt))
    pst = eng.offload.stats_summary()
    peak = torch.cuda.max_memory_reserved() / 2**30
    rec = dict(kind='cascade_hybrid143', ckpt='cascade3', mode='hybrid', budget=8.0,
               policy='adaptive', load_s=round(load_s, 2), tokens=64, match=match,
               prefill_maxabs=pre_maxabs, prefill_cos=pre_cos,
               max_step_abs=max_abs, min_cos8=min_cos,
               parity_ok=bool(match == 64 and max_abs <= 5e-3 and min_cos >= 0.99995),
               peak_reserved_gib=round(peak, 4), budget_ok=bool(peak <= 8.0 + 1e-6),
               hit_rate=round(pst['hit_rate'], 4), hits=pst['hits'], misses=pst['misses'],
               admitted=pst['admitted'], evicted=pst['evicted'],
               cpu_n=sum(len(v) for v in pst.get('cpu_expert_times', {}).values()),
               cache_gib=round(pst['cache_bytes'] / 2**30, 4),
               out_head=out[:12], ref_head=rt[:12])
    C.append(OUT, rec); print('[cascade hybrid]', rec, flush=True)
    print('CASCADE143 DONE', flush=True)


if __name__ == '__main__':
    main()
