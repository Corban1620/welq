"""exp167 Part B interleaved same-session A/B benchmark on identical token trajectories."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['WELQ_DFLASH_RESERVE'] = '0'
os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
os.environ['WELQ_PF_RECENCY_MAX'] = '0'
os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
os.environ['WELQ_VERIFY_MS'] = '2,4,8'
os.environ['WELQ_DFLASH_BASE_DRAFT'] = '1'
os.environ['WELQ_DFLASH_NSTRONG_MIN'] = '3'
os.environ['WELQ_DFLASH_ADAPT'] = '0'
os.environ['WELQ_DFLASH_LAZY'] = '1'
os.environ['WELQ_DFLASH_PROBATION'] = '4'
os.environ['WELQ_DFLASH_LAZY_SHORT'] = '64'
os.environ['WELQ_DFLASH_FUZZY'] = '1'

import sys, json, time, statistics, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partB_ab_interleaved167.jsonl'
CKPT = {
    '2.50': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
    '2.80': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
    '3.00': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
}
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')
PROMPTS = [
    ('Coding', 'Write a concise Python function to merge two sorted lists and include two example calls.'),
    ('Code-Edit', CODE_EDIT_REPEAT),
    ('Tools/JSON', 'Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.'),
    ('Math', 'Compute 17 * 23 step by step and explain each arithmetic step concisely.'),
    ('Chat/Prose', 'Explain in two short paragraphs why the sky is blue and why sunsets are red.'),
]


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.50', '2.80', '3.00'])
    a = ap.parse_args(); tier = a.tier
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession, _filtered_probs_row
    from welq.spec.sampling import pipelined_k0_tokens
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()

    def k0_run(text, seed, pipelined):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        eng.reset_state()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        p = _filtered_probs_row(logits.detach(), 1.0, 1.0, 0, 0.005)
        cur = int(torch.multinomial(p, 1, generator=gen).item())
        for _ in range(4):
            eng.step(cur, use_graph=True)
            p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
            cur = int(torch.multinomial(p, 1, generator=gen).item())
        torch.cuda.synchronize()
        if not pipelined:
            t0 = time.perf_counter(); out = []
            for _ in range(128):
                out.append(cur)
                eng.step(cur, use_graph=True)
                p = _filtered_probs_row(eng.logits.detach(), 1.0, 1.0, 0, 0.005)
                cur = int(torch.multinomial(p, 1, generator=gen).item())
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
        else:
            t0 = time.perf_counter()
            out = pipelined_k0_tokens(eng, torch.tensor(cur, dtype=torch.int64, device=eng.dev), 128,
                                      1.0, 1.0, 0, 0.005, generator=gen, chunk=16)
            torch.cuda.synchronize(); wall = time.perf_counter() - t0
        return out, wall

    def spec_run(sess, text, seed, burst_on):
        os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '0' if burst_on else '1'
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = torch.Generator(device=eng.dev).manual_seed(int(seed))
        sess.reset_state()
        sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=gen)
        for _ in range(4):
            sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=gen)
        out = []; s0 = len(sess.stats)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        while len(out) < 128:
            em, rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005,
                                        generator=gen, max_new=128 - len(out))
            out.extend(int(x) for x in em)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '0'
        return out[:128], wall, sess.stats[s0:]

    factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)
    sessions = {
        'auto': NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                       dflash_factory=factory, spec_mode='auto'),
        'dflash': NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                         dflash_factory=factory, spec_mode='dflash'),
    }

    for mode in ('k0', 'auto', 'dflash'):
        for di, (dom, text) in enumerate(PROMPTS):
            for seed in (42, 43):
                if mode == 'k0':
                    ob, wb = k0_run(text, seed, False)
                    oa, wa = k0_run(text, seed, True)
                    ob2, wb2 = k0_run(text, seed, False)
                    # verify token alignment (same trajectory -> same RNG state)
                    match = sum(1 for x, y in zip(ob, oa) if x == y)
                    vb = statistics.mean([wb, wb2])
                else:
                    sess = sessions[mode]
                    ob, wb1, _ = spec_run(sess, text, seed, False)
                    oa, wa, stsa = spec_run(sess, text, seed, True)
                    ob2, wb2, _ = spec_run(sess, text, seed, False)
                    match = sum(1 for x, y in zip(ob, oa) if x == y)
                    vb = statistics.mean([wb1, wb2])
                tps_b = 128.0 / vb; tps_a = 128.0 / wa
                vr = eng.vram_gib()
                rec = dict(kind='partB_ab167', tier=tier, mode=mode, domain=dom, seed=int(seed),
                           base_wall_s=round(vb, 4), after_wall_s=round(wa, 4),
                           base_tok_s=round(tps_b, 3), after_tok_s=round(tps_a, 3),
                           speedup_pct=round((tps_a / tps_b - 1.0) * 100.0, 3),
                           token_match=int(match), token_total=128, base_self_match=int(sum(1 for x, y in zip(ob, ob2) if x == y)),
                           peak_reserved_gib=vr['peak_reserved'],
                           t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
                if mode != 'k0':
                    rec['mean_tau_base'] = None
                    rec['M_hist_after'] = {str(m): sum(1 for r in stsa if r.get('M') == m) for m in sorted({r.get('M') for r in stsa})}
                append(rec)
                print(f'[partB AB {tier}] {mode} {dom} s{seed} base {tps_b:.2f} -> after {tps_a:.2f} ({rec["speedup_pct"]:+.1f}%) tok_match {match}/128 peakR {vr["peak_reserved"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
