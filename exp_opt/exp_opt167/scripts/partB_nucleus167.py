"""exp167 Part B sampled T=1.0 (top_p=0.95, min_p=0.005) interleaved A/B per (tier, mode)."""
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

import sys, json, time, statistics, gc, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partB_nucleus167.jsonl'
CKPT = {
    '2.50': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
    '2.80': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
    '3.00': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
}
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
from partB_ab_interleaved167 import PROMPTS  # noqa: E402

T_S, TP_S, MP_S = 1.0, 0.95, 0.005


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def set_baseline_env():
    os.environ['WELQ_FAST_SAMPLE_FILTER'] = '0'
    os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1'


def set_after_env():
    os.environ['WELQ_FAST_SAMPLE_FILTER'] = '0'
    os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '0'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True)
    ap.add_argument('--mode', required=True, choices=['k0', 'auto', 'dflash'])
    a = ap.parse_args(); tier, mode = a.tier, a.mode
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession, _ref_filter_1d
    from welq.spec.sampling import pipelined_k0_tokens
    from transformers import AutoTokenizer

    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    if eng._can_step_graph_device():
        eng._ensure_embed_pin_bf16()
        from welq.engine.nemochonk_prefill16 import get_prefill16_ext
        get_prefill16_ext()

    sess = None
    if mode != 'k0':
        factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)
        sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                      dflash_factory=factory, spec_mode=mode)

    def k0_run(text, seed, after):
        set_after_env() if after else set_baseline_env()
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        eng.reset_state()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        p = _ref_filter_1d(logits.detach(), T_S, TP_S, 0, MP_S)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
        for _ in range(4):
            eng.step(cur, use_graph=True)
            p = _ref_filter_1d(eng.logits.detach(), T_S, TP_S, 0, MP_S)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if after:
            out = pipelined_k0_tokens(eng, torch.tensor(cur, dtype=torch.int64, device=eng.dev),
                                      128, T_S, TP_S, 0, MP_S, generator=gen, chunk=32)
        else:
            out = []
            for _ in range(128):
                out.append(cur)
                eng.step(cur, use_graph=True)
                p = _ref_filter_1d(eng.logits.detach(), T_S, TP_S, 0, MP_S)
                cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    def spec_run(text, seed, after):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        sess.reset_state()
        sess.prefill_cached(ids, sample=True, temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen)
        # identical warmup under baseline env for both arms
        set_baseline_env()
        for _ in range(4):
            sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S, generator=gen)
        set_after_env() if after else set_baseline_env()
        out = []; s0 = len(sess.stats)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        while len(out) < 128:
            em, rec = sess.step_sampled(temperature=T_S, top_p=TP_S, top_k=0, min_p=MP_S,
                                        generator=gen, max_new=128 - len(out))
            out.extend(int(x) for x in em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        set_after_env()
        return out[:128], wall, sess.stats[s0:]

    rows = []
    for dom, text in PROMPTS:
        for seed in (42, 43):
            if mode == 'k0':
                ob, wb1 = k0_run(text, seed, False)
                oa, wa = k0_run(text, seed, True)
                ob2, wb2 = k0_run(text, seed, False)
                stb = None
            else:
                ob, wb1, stb0 = spec_run(text, seed, False)
                oa, wa, sta = spec_run(text, seed, True)
                ob2, wb2, stb = spec_run(text, seed, False)
            vb = 0.5 * (wb1 + wb2)
            match = sum(1 for x, y in zip(ob, oa) if x == y)
            self_m = sum(1 for x, y in zip(ob, ob2) if x == y)
            vr = eng.vram_gib()
            rec = dict(kind='partB_nucleus167', tier=tier, mode=mode, domain=dom, seed=int(seed),
                       temp=T_S, top_p=TP_S, min_p=MP_S,
                       base_wall_s=round(vb, 4), after_wall_s=round(wa, 4),
                       base_tok_s=round(128.0 / vb, 3), after_tok_s=round(128.0 / wa, 3),
                       speedup_pct=round((vb / wa - 1.0) * 100.0, 3),
                       token_match=int(match), base_self_match=int(self_m), token_total=128,
                       peak_reserved_gib=round(vr['peak_reserved'], 4),
                       t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
            if mode != 'k0':
                rec['M_hist_base'] = {str(m): sum(1 for r in stb if r.get('M') == m) for m in sorted({r.get('M') for r in stb})}
                rec['M_hist_after'] = {str(m): sum(1 for r in sta if r.get('M') == m) for m in sorted({r.get('M') for r in sta})}
            append(rec); rows.append(rec)
            print(f'[partB nuc {tier} {mode}] {dom} s{seed} base {rec["base_tok_s"]:.2f} -> after {rec["after_tok_s"]:.2f} '
                  f'({rec["speedup_pct"]:+.1f}%) match {match}/128 self {self_m}/128 peakR {vr["peak_reserved"]:.3f}', flush=True)
    tps_b = statistics.mean(r['base_tok_s'] for r in rows)
    tps_a = statistics.mean(r['after_tok_s'] for r in rows)
    sum_rec = dict(kind='partB_nucleus_summary167', tier=tier, mode=mode,
                   base_tok_s_mean=round(tps_b, 3), after_tok_s_mean=round(tps_a, 3),
                   gain_pct=round((tps_a / tps_b - 1.0) * 100.0, 3),
                   median_gain_pct=round(statistics.median(r['speedup_pct'] for r in rows), 3),
                   max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                   mean_token_match=round(statistics.mean(r['token_match'] for r in rows), 2),
                   all_t3_zero=all(r['t3_zero'] for r in rows))
    append(sum_rec)
    print(f'[partB nuc SUMMARY {tier} {mode}] mean {tps_b:.2f} -> {tps_a:.2f} ({sum_rec["gain_pct"]:+.2f}%) med {sum_rec["median_gain_pct"]:+.2f}%', flush=True)


if __name__ == '__main__':
    main()
