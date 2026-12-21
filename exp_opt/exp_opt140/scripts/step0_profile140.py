"""exp140 Step 0: exact baseline prefill/TTFT stall profile at T=32/2048/8192."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import torch
import common140 as C
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_forward


def classify(name):
    n = name.lower()
    if 'dequant_col128' in n: return 'dequant_col128'
    if 'matmul' in n or 'gemm' in n or 'aten::mm' in n: return 'gemm'
    if 'index_add' in n or 'scatter' in n: return 'index_add'
    if 'nonzero' in n or 'aten::where' in n: return 'where_nonzero'
    if 'catarray' in n or 'aten::cat' in n or 'aten::stack' in n: return 'cat_stack'
    if 'elementwise' in n or 'aten::add' in n or 'aten::sub' in n or 'aten::mul' in n: return 'elementwise'
    if 'copy' in n or 'to_copy' in n or 'aten::to' in n: return 'copy'
    if 'dequant' in n or 'rmsnorm' in n or 'silu' in n or 'exp' in n: return 'elem_misc'
    return 'other'


@torch.no_grad()
def main():
    out = C.RES / 'step0_profile140.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_tok()
    base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
                                add_special_tokens=False)['input_ids']]
    filler = (base * (8448 // len(base) + 2))[:8192]
    eng = NemotronEngine(str(C.OLD_CKPT), max_ctx=8448, verbose=False)
    eng.capture_graph(); eng.reset_state()
    rows = []
    for T in (32, 2048, 8192):
        eng.reset_state()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prefill_forward(eng, filler[:T], write_state=False, return_logits=False)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        rec = dict(kind='profile_tsize140', T=T, wall_s=round(wall, 4),
                   tok_s=round(T / wall, 2), ms_per_tok=round(wall / T * 1000, 3),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3))
        rows.append(rec)
        print('[profile140]', rec, flush=True)
        gc.collect(); torch.cuda.empty_cache()
    # torch profiler breakdown at 2048
    eng.reset_state()
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        prefill_forward(eng, filler[:2048], write_state=False, return_logits=False)
    ev = prof.key_averages()
    cats = {}
    for e in ev:
        cat = classify(e.key)
        cu = float(getattr(e, 'self_device_time_total', getattr(e, 'self_cuda_time_total', 0.0)))
        cp = float(getattr(e, 'self_cpu_time_total', 0.0))
        d = cats.setdefault(cat, dict(cuda_ms=0.0, cpu_ms=0.0, calls=0))
        d['cuda_ms'] += cu / 1000.0
        d['cpu_ms'] += cp / 1000.0
        d['calls'] += int(e.count)
    cat_rows = [dict(cat=k, **{kk: round(vv, 3) for kk, vv in v.items()}) for k, v in sorted(cats.items())]
    # per-layer type wall at 2048 via verbose captured
    eng.reset_state()
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        prefill_forward(eng, filler[:2048], write_state=False, return_logits=False, verbose=True)
    layer_walls = []
    for line in buf.getvalue().splitlines():
        if line.startswith('[prefill] L'):
            parts = line.split()
            layer_walls.append(dict(layer=int(parts[1][1:]), type=parts[2],
                                    wall_s=float(parts[4].replace('s', ''))))
    summ = dict(kind='profile140', before_2k_tok_s=rows[1]['tok_s'], before_8k_tok_s=rows[2]['tok_s'],
                before_32_wall_s=rows[0]['wall_s'], category_breakdown_2k=cat_rows,
                layer_walls_2k=layer_walls,
                root_cause='per-expert Python loop: 23x128 experts x (GPU torch.where sync + 50-op torch had_lastdim + zeros/index_add + 2 dequant launches) ~4.9 s fixed per call',
                server_ttft_before_s=3.172)
    C.append(out, summ)
    print('PROFILE140 DONE', json.dumps({k: summ[k] for k in ('before_2k_tok_s', 'before_8k_tok_s', 'before_32_wall_s')}))


if __name__ == '__main__':
    main()
