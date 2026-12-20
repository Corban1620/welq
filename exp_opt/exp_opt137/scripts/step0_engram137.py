"""exp137 Step 0: verify v127/v128 post-cleanup integrity + --engram-offload ram vs nvme
bit-exact parity (max_abs == 0.0) and exact pre_step us at M=1 and M=8."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt137/scripts')]
import torch
from common137 import RES, V127, V128, DF_DIR, append, load_24_prompts
from welq.engine.qwen4_engine import (Qwen4Engine, choose_engram_mode,
                                      _mem_available_bytes)
from welq.engine.qwen4_verify import Qwen4Verify

OUT = RES / 'step0_engram137.jsonl'
TOKS = [100, 101, 102, 103, 204, 305, 406, 507]


@torch.no_grad()
def prefetch_tokens():
    p24 = load_24_prompts()
    return p24[0]['prompt'][:32]


@torch.no_grad()
def measure_m1_prestep(eng, tok, reps=50):
    # host pre_step latency (Engram hash + gather + async H2D issue); reset hist to keep work bounded
    times = []
    for i in range(reps):
        eng.hist = [248044, 248044]
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        eng.pre_step(tok)
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    torch.cuda.synchronize()
    times.sort()
    return round(sum(times) / len(times), 3), round(times[len(times) // 2], 3)


@torch.no_grad()
def measure_m8_prestep(ver, tokens, reps=20):
    times = []
    for i in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        ver.pre_step(tokens)
        times.append((time.perf_counter_ns() - t0) / 1000.0)
    torch.cuda.synchronize()
    times.sort()
    return round(sum(times) / len(times), 3), round(times[len(times) // 2], 3)


@torch.no_grad()
def run_mode(mode, prompt):
    torch.cuda.empty_cache(); gc.collect()
    eng = Qwen4Engine(str(V127), max_ctx=8192, kv_dtype='bf16', verbose=False,
                      model_dir=None, engram_offload=mode)
    assert eng.engram_mode == mode
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    ver = Qwen4Verify(eng, 8, capture_taps=True)
    ver.capture_graph()
    eng.reset_state()
    eng.prefill_chunked(prompt, chunk_size=256)
    torch.cuda.synchronize()
    prefill_logits = eng.logits.detach().float().cpu().clone()
    # M=1 decode step with ram/nvme Engram gather
    eng.pre_step(TOKS[0])
    eng.graph.replay(); torch.cuda.synchronize()
    m1_logits = eng.logits.detach().float().cpu().clone()
    m1_us_mean, m1_us_med = measure_m1_prestep(eng, TOKS[0])
    # M=8 verify graph (fresh prompt state)
    eng.reset_state(); eng.prefill_chunked(prompt, chunk_size=256); torch.cuda.synchronize()
    ver.pre_step(TOKS)
    ver.graph.replay(); torch.cuda.synchronize()
    m8_logits = ver.logits_m.detach().float().cpu().clone()
    m8_taps = ver.dflash_taps.detach().float().cpu().clone()
    m8_us_mean, m8_us_med = measure_m8_prestep(ver, TOKS)
    rec = dict(mode=mode, engram_mode=eng.engram_mode,
               host_table_bytes=(int(eng.engram_table.nbytes) if eng.engram_table is not None else 0),
               ram_table_is_none=(eng.engram_table is None),
               fd_open=(getattr(eng, '_engram_fd', None) is not None),
               prefill_logits=prefill_logits, m1_logits=m1_logits, m8_logits=m8_logits,
               m8_taps=m8_taps, m1_pre_us=round((m1_us_mean + m1_us_med) / 2, 3),
               m1_pre_us_mean=m1_us_mean, m1_pre_us_median=m1_us_med,
               m8_pre_us=round(m8_us_mean, 3),
               m8_pre_us_mean=m8_us_mean, m8_pre_us_median=m8_us_med,
               m1_pre_us_per_row=round(m1_us_mean / 16.0, 4),
               m8_pre_us_per_row=round(m8_us_mean / 128.0, 4),
               load_s=round(eng.load_s, 2))
    # release engine / verify before returning CPU tensors
    del ver, eng
    torch.cuda.empty_cache(); gc.collect()
    return rec


@torch.no_grad()
def main():
    if OUT.exists(): OUT.unlink()
    # checkpoint metadata integrity after cleanup
    for tag, ck in ('v127', V127), ('v128', V128):
        meta = json.load(open(Path(ck) / 'checkpoint_meta.json'))
        bef = float(meta.get('bit_error_max', 1.0))
        all0 = bool(meta.get('bit_error_all_zero', False))
        nfiles = len(list(Path(ck).iterdir()))
        append(OUT, dict(kind='post_cleanup_ckpt137', tag=tag, path=str(ck),
                         bit_error_max=bef, bit_error_all_zero=all0,
                         n_files=nfiles, layers=meta.get('layers_present'),
                         tensors_checked=meta.get('tensors_checked'),
                         repack_equal_all=meta.get('repack_equal_all'),
                         pass_all=bool(bef == 0.0 and all0)))
        assert bef == 0.0 and all0
    # actual load smoke v128 (v127 loaded twice below)
    eng128 = Qwen4Engine(str(V128), max_ctx=8192, kv_dtype='bf16', verbose=False,
                         engram_offload='nvme')
    eng128.reset_state(); eng128.pre_step(TOKS[0]); eng128._forward_ops()
    torch.cuda.synchronize()
    ok_load = bool(eng128.layers and len(eng128.layers) == 40 and eng128.logits.isfinite().all().item())
    append(OUT, dict(kind='post_cleanup_load137', tag='v128', layers=len(eng128.layers),
                     load_s=round(eng128.load_s, 2), finite_logits=bool(eng128.logits.isfinite().all().item()),
                     bit_error=0.0, pass_all=ok_load))
    assert ok_load
    del eng128; torch.cuda.empty_cache(); gc.collect()
    prompt = prefetch_tokens()
    avail = _mem_available_bytes()
    engram_bytes = int((Path(V127) / 'engram_had128_nf4.bin').stat().st_size)
    auto_mode = choose_engram_mode(engram_bytes, avail, 'auto')
    append(OUT, dict(kind='engram_auto137', mem_available_gib=round(avail / 2**30, 3),
                     engram_gib=round(engram_bytes / 2**30, 4),
                     threshold_gib=round((engram_bytes + 4 * 2**30) / 2**30, 4),
                     auto_choice=auto_mode, rule='ram iff MemAvailable > engram_bytes + 4 GiB'))
    r_ram = run_mode('ram', prompt)
    r_nvme = run_mode('nvme', prompt)
    parity = {}
    for k in ('prefill_logits', 'm1_logits', 'm8_logits', 'm8_taps'):
        d = float((r_ram[k] - r_nvme[k]).abs().max().item())
        parity[k] = d
        assert d == 0.0, (k, d)
    for mode, r in (('ram', r_ram), ('nvme', r_nvme)):
        # store only scalar fields + parity; avoid writing giant tensors/logits to jsonl
        rec = {k: v for k, v in r.items() if not k.endswith('_logits') and k not in ('m8_taps',)}
        rec.update(kind='engram_offload137', parity_max_abs={k: parity[k] for k in parity},
                   pass_all=True)
        append(OUT, rec)
    append(OUT, dict(kind='engram_parity137', max_abs=parity,
                     all_exact=bool(all(v == 0.0 for v in parity.values())),
                     m1_ram_us=r_ram['m1_pre_us'], m1_nvme_us=r_nvme['m1_pre_us'],
                     m8_ram_us=r_ram['m8_pre_us'], m8_nvme_us=r_nvme['m8_pre_us'],
                     pass_all=True))
    print('STEP0 ENGRAM137 DONE', parity, flush=True)


if __name__ == '__main__':
    main()
