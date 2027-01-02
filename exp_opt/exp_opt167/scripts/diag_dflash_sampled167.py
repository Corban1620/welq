"""Tune sampled T=1.0 DFlash speculation: qtemp, base width, break-even guard."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['WELQ_DFLASH_RESERVE'] = '0'
os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, statistics, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
from partB_ab_interleaved167 import PROMPTS

OUT = ROOT / 'exp_opt/exp_opt167/results/diag_dflash_sampled167.jsonl'
CKPT = {t: ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{t}bpw' for t in ('2.50', '2.80', '3.00')}
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
T_S, TP_S, MP_S = 1.0, 0.95, 0.005


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.50')
    ap.add_argument('--domains', default='All')
    ap.add_argument('--seeds', default='42')
    ap.add_argument('--configs', default='')
    a = ap.parse_args(); tier = a.tier
    seeds = [int(x) for x in a.seeds.split(',')]
    doms = None if a.domains == 'All' else set(a.domains.split(','))
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)

    if a.configs:
        cfg_list = []
        for c in a.configs.split(';'):
            qt, bd, be = c.split(',')
            cfg_list.append((float(qt), int(bd), int(be)))
    else:
        cfg_list = [
            (1.0, 3, 0), (0.7, 3, 0), (0.5, 3, 0),
            (1.0, 2, 0), (0.7, 2, 0), (0.5, 2, 0),
            (1.0, 1, 0), (0.7, 1, 0), (0.5, 1, 0),
            (0.7, 2, 1), (0.5, 2, 1), (0.7, 1, 1),
        ]

    # K0 reference
    def k0_run(text, seed):
        os.environ['WELQ_FAST_REJECTION'] = '1'
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        from welq.spec.sampling import filtered_probs_rows, draw_from_row_weights
        eng.reset_state()
        lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
        p = filtered_probs_rows(lg.detach(), T_S, TP_S, 0, MP_S)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
        for _ in range(4):
            eng.step(cur, use_graph=True)
            p = filtered_probs_rows(eng.logits.detach(), T_S, TP_S, 0, MP_S)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(128):
            eng.step(cur, use_graph=True)
            p = filtered_probs_rows(eng.logits.detach(), T_S, TP_S, 0, MP_S)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize()
        return 128.0 / (time.perf_counter() - t0)

    sel = [(dom, text) for dom, text in PROMPTS if doms is None or dom in doms]
    k0s = []
    for dom, text in sel:
        for seed in seeds:
            k0s.append(k0_run(text, seed))
    append(dict(kind='dflash_tune_k0', tier=tier, tok_s_mean=round(statistics.mean(k0s), 3),
                tok_s_list=[round(x, 2) for x in k0s]))
    print(f'[dflash tune {tier}] K0 mean {statistics.mean(k0s):.2f} {k0s}', flush=True)

    for qt, bd, be in cfg_list:
        tag = f'q{qt}_bd{bd}_be{be}'
        try:
            os.environ['WELQ_DFLASH_QTEMP'] = str(qt)
            os.environ['WELQ_DFLASH_BASE_DRAFT'] = str(bd)
            os.environ['WELQ_DFLASH_BREAKEVEN'] = str(be)
            os.environ['WELQ_FAST_REJECTION'] = '1'
            os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1'
            sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                          dflash_factory=factory, spec_mode='dflash')
            def run(text, seed):
                ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
                gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
                sess.reset_state()
                sess.prefill_cached(ids, sample=True, temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen)
                for _ in range(4):
                    sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen, max_new=128)
                out = []; s0 = len(sess.stats)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                while len(out) < 128:
                    em, rec = sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S,
                                                generator=gen, max_new=128 - len(out))
                    out.extend(int(x) for x in em)
                torch.cuda.synchronize(); wall = time.perf_counter() - t0
                sts = sess.stats[s0:]
                return 128.0 / wall, len(sts), sum(len(em) for em in [out]) / max(1, len(sts)), sts
            tps = []
            for dom, text in sel:
                for seed in seeds:
                    tp, rounds, tau, sts = run(text, seed)
                    tps.append(tp)
            mh = {}
            for r in sts:
                mh[str(r.get('M'))] = mh.get(str(r.get('M')), 0) + 1
            rec = dict(kind='dflash_tune_cfg', tier=tier, tag=tag, qtemp=qt, base_draft=bd, breakeven=be,
                       tok_s_mean=round(statistics.mean(tps), 3), tok_s_list=[round(x, 2) for x in tps],
                       vs_k0_pct=round((statistics.mean(tps) / statistics.mean(k0s) - 1.0) * 100.0, 2),
                       last_rounds=rounds, last_tau=round(tau, 3), last_M_hist=mh,
                       peak_reserved_gib=round(eng.vram_gib()['peak_reserved'], 4))
            append(rec); print('[dflash tune]', json.dumps(rec), flush=True)
            del sess; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            append(dict(kind='dflash_tune_cfg', tier=tier, tag=tag, error=f'{type(e).__name__}: {str(e)[:160]}'))
            print('[dflash tune]', tag, 'ERR', type(e).__name__, str(e)[:120], flush=True)
            for _ in range(2):
                gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
