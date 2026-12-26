"""exp152 Step 0: Cascade-3 64-split attention gate (ctx>=16384 only) + frozen exp141 regression."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt152/scripts')]
import torch
import common152 as C
from welq.engine.nemotron_engine import NemotronEngine


@torch.no_grad()
def main():
    out = C.RES / 'step0_cascade152.jsonl'
    if out.exists(): out.unlink()
    src = (C.ROOT / 'welq/engine/nemotron_engine.py').read_text()
    gate_ok = ('if self.pos >= 16384:' in src and 'e.attention_ns64(' in src
               and 'else:' in src)
    gates = dict(kind='step0_gate_source152', gate='attention_ns64 iff pos>=16384',
                 source_gate_present=bool(gate_ok))
    C.append(out, gates)
    base_rows = C.rows(C.ROOT / 'exp_opt/exp_opt141/results/step3_engine_bench141.jsonl')
    base = {int(r['ctx']): float(r['tok_s']) for r in base_rows if r.get('kind') == 'speed_k0_141'}
    assert base and 128 in base
    eng = NemotronEngine(str(C.FROZEN141), max_ctx=8448, verbose=False,
                         build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
    eng.capture_graph(); eng.reset_state(); torch.cuda.reset_peak_memory_stats()
    recs = []
    for ctx in (128, 2048, 8192):
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; eng.tok_buf[0] = 1784
        t0 = time.time()
        while time.time() - t0 < 1.5:
            eng.step(1784, use_graph=True)
        torch.cuda.synchronize()
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
        for _ in range(32):
            eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
        torch.cuda.synchronize(); t0 = time.perf_counter(); n = 128
        for _ in range(n):
            eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        tok_s = n / wall
        reg = (base[ctx] - tok_s) / base[ctx] * 100.0   # negative = faster than frozen baseline
        abs_delta = abs(tok_s - base[ctx]) / base[ctx] * 100.0
        rec = dict(kind='step0_cascade152', ctx=ctx, tokens=n,
                   tok_s=round(tok_s, 2), baseline_tok_s=round(base[ctx], 2),
                   regression_pct=round(reg, 3), abs_delta_pct=round(abs_delta, 3),
                   pass_le_1pct=bool(reg <= 1.0), faster_than_baseline=bool(tok_s >= base[ctx]),
                   wall_s=round(wall, 4),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4))
        C.append(out, rec); recs.append(rec); print('[step0]', rec, flush=True)
    summ = dict(kind='step0_summary152', gate_mode='ns64@>=16K; ns32@<16K',
                pass_all=bool(gate_ok and all(r['pass_le_1pct'] for r in recs)),
                worst_regression_pct=max(r['regression_pct'] for r in recs),
                worst_abs_delta_pct=max(r['abs_delta_pct'] for r in recs),
                note='regression_pct=(baseline-new)/baseline*100; negative means faster; <=1% gate passes')
    C.append(out, summ); print('[step0]', summ, flush=True)


if __name__ == '__main__':
    main()
