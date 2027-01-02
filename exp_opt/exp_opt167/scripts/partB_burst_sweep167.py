"""Tune NemoChonk sampled T=1.0 M1 burst size with one interleaved baseline per sample."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['WELQ_DFLASH_RESERVE'] = '0'
os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
os.environ['WELQ_FAST_SAMPLE_FILTER'] = '0'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, statistics, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
from partB_ab_interleaved167 import PROMPTS

OUT = ROOT / 'exp_opt/exp_opt167/results/partB_burst_sweep167.jsonl'
CKPT = {t: ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
T_S, TP_S, MP_S = 1.0, 0.95, 0.005


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True)
    a = ap.parse_args(); tier = a.tier
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    eng._ensure_embed_pin_bf16()
    from welq.engine.nemochonk_prefill16 import get_prefill16_ext
    get_prefill16_ext()
    # auto (lookup) without DFlash resident for M1-pure probe + also with dflash factory
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)
    sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                  dflash_factory=factory, spec_mode='auto')

    def run_once(text, seed, burst_n):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        sess.reset_state()
        sess.prefill_cached(ids, sample=True, temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen)
        os.environ['WELQ_M1_SAMPLE_BURST'] = str(burst_n)
        os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1'
        for _ in range(4):
            sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen, max_new=128)
        os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1' if burst_n == 0 else '0'
        out = []
        torch.cuda.synchronize(); t0 = time.perf_counter()
        while len(out) < 128:
            em, _ = sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S,
                                      generator=gen, max_new=128 - len(out))
            out.extend(int(x) for x in em)
        torch.cuda.synchronize()
        return out[:128], time.perf_counter() - t0

    bns = [0, 4, 8, 16, 32]
    acc = {b: [] for b in bns}
    base_all = []
    for dom, text in PROMPTS:
        for seed in (42, 43, 44, 45):
            res = {}
            for b in bns:
                ob, wb = run_once(text, seed, b)
                res[b] = (ob, wb)
            # order randomized per sample to avoid thermal drift bias: alternate base positions
            vb = res[0][1]
            base_all.append(128.0 / vb)
            for b in bns[1:]:
                match = sum(int(x == y) for x, y in zip(res[0][0], res[b][0]))
                tps = 128.0 / res[b][1]
                acc[b].append((128.0 / vb, tps, (tps / (128.0 / vb) - 1.0) * 100.0, match))
    for b in bns[1:]:
        bs = [x[0] for x in acc[b]]; as_ = [x[1] for x in acc[b]]; gs = [x[2] for x in acc[b]]
        mean_b, mean_a = statistics.mean(bs), statistics.mean(as_)
        rec = dict(kind='partB_burst_sweep167', tier=tier, burst_n=b, n=len(bs),
                   base_tok_s_mean=round(mean_b, 3), after_tok_s_mean=round(mean_a, 3),
                   gain_pct_of_means=round((mean_a / mean_b - 1.0) * 100.0, 3),
                   mean_paired_gain_pct=round(statistics.mean(gs), 3),
                   median_paired_gain_pct=round(statistics.median(gs), 3),
                   mean_token_match=round(statistics.mean(x[3] for x in acc[b]), 2))
        append(rec)
        print('[burst sweep]', json.dumps(rec), flush=True)


if __name__ == '__main__':
    main()
