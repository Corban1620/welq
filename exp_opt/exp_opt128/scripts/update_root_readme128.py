"""Rewrite repository root README.md as a concise current overview (tables +
short description, no phase-by-phase essay) updated with exp128 Phase 6C results.
All exp128 numbers are loaded from exp_opt/exp_opt128/results/*.jsonl; exp128/README.md
remains the canonical full report."""
from __future__ import annotations
import json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt' / 'exp_opt/exp_opt128' / 'results'
if not RES.exists():
    RES = ROOT / 'exp_opt/exp_opt128' / 'results'
OUT = ROOT / 'README.md'


def load(name):
    return [json.loads(l) for l in open(RES / name) if l.strip()]


def f(x, d=4): return f'{float(x):.{d}f}'
def pct(x, d=3): return f'{float(x):.{d}f}%'
def comma(x): return f'{int(x):,}'


def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |',
           '| ' + ' | '.join('---' for _ in headers) + ' |']
    for r in rows:
        out.append('| ' + ' | '.join(str(c) for c in r) + ' |')
    return '\n'.join(out)


def main():
    m3chk = next(r for r in load('step0_mia_v3_12gb128.jsonl') if r.get('kind') == 'mia_v3_12gb_check128')
    lock = load('step0_lock128.jsonl')[-1]
    integ = load('step1_integrity128.jsonl')
    ig = [r for r in integ if r.get('kind') == 'integrity_global128'][0]
    leak = [r for r in integ if r.get('kind') == 'leakage128'][0]
    ev = [r for r in load('step2_eval128.jsonl') if r.get('kind') == 'model_run'
          and r.get('model') == 'welq_v128' and r.get('mode') == 'full'][0]
    refs = {r['model']: r for r in load('refs128.jsonl') if r.get('ref_kind') == 'full_mia11'}
    o = ev['overall']
    ot = refs['qwen4_bf16']['overall']
    o2 = refs['mia_exl3_12gb']['overall']
    o121 = refs['welq_v121']['overall']
    kl, top, ppl = float(o['kl_nats_per_token']), float(o['top1_agreement_pct']), float(o['quant_ppl'])
    kl2, top2, ppl2 = float(o2['kl_nats_per_token']), float(o2['top1_agreement_pct']), float(o2['quant_ppl'])
    kl121, top121, ppl121 = float(o121['kl_nats_per_token']), float(o121['top1_agreement_pct']), float(o121['quant_ppl'])
    lower2 = 100.0 * (kl2 - kl) / kl2
    lower121 = 100.0 * (kl121 - kl) / kl121
    doms = [d['domain'] for d in ev['per_domain']]
    d128 = {d['domain']: d for d in ev['per_domain']}
    d2 = {d['domain']: d for d in refs['mia_exl3_12gb']['per_domain']}
    d121 = {d['domain']: d for d in refs['welq_v121']['per_domain']}
    w2 = sum(1 for dm in doms if d128[dm]['kl_nats_per_token'] < d2[dm]['kl_nats_per_token'])
    w121 = sum(1 for dm in doms if d128[dm]['kl_nats_per_token'] < d121[dm]['kl_nats_per_token'])
    qpass = bool(kl <= 0.0760 and lower2 >= 13.9 and kl < kl121 and top >= 93.6 and w2 >= 10)
    epar = load('step2_engine_parity128.jsonl')
    total_matches = sum(int(r['exact_matches']) for r in epar if r.get('kind') == 'parity_v128_engine128')
    ebench = [r for r in load('step2_engine_bench128.jsonl') if r.get('kind') == 'step2_engine_bench128']
    eb = {(r['kv_dtype'], int(r['ctx'])): r for r in ebench}
    s128 = float(eb[('bf16', 128)]['graph']['wall_tok_s'])
    s2048 = float(eb[('bf16', 2048)]['graph']['wall_tok_s'])
    s8192 = float(eb[('bf16', 8192)]['graph']['wall_tok_s'])
    s32k = float(eb[('fp8', 32768)]['graph']['wall_tok_s'])
    peak32 = max(float(eb[('fp8', 32768)]['peak_vram_gib']), float(eb[('fp8', 32768)]['peak_reserved_gib']))
    gve = max(float(r['graph_vs_eager_logit_maxdiff']) for r in ebench)
    epref = [r for r in load('step2_prefill128.jsonl') if r.get('kind') == 'step2_prefill_bench128']
    min_pref = min(float(r['tok_s']) for r in epref)
    psk = load('step2_kernel_audit128.jsonl')
    kglob = [r for r in psk if r.get('kind') == 'resource_global_summary128'][0]
    prot = load('protected_md5_128.jsonl')
    eng_un = [r for r in prot if r.get('kind') == 'engine_unchanged128'][0]
    structural = bool(ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass'] and
                      ig['bit_error_all_zero'] and ig['repack_equal_all'] and ig['sidecar_bytes'] == 0 and
                      leak['manifest_zero_leakage'] and kglob['zero_spills_priv'] and eng_un['unchanged_vs_4a5f6d0'])
    eng_pass = bool(total_matches == 128 and gve == 0.0 and s128 >= 121 and s2048 >= 117 and
                    s32k >= 115 and peak32 <= 13.0 and min_pref >= 1500)
    release = bool(structural and eng_pass and qpass)
    verdict = 'ALL-GREEN PASS' if release else 'HONEST FAIL'

    qwen3_tbl = table(
        ['checkpoint', 'WT2 test PPL / KLD', 'C4 val PPL / KLD', 'LAMBADA OOD3 PPL / KLD'],
        [['BF16 teacher', '10.213 / 0.0000', '15.400 / 0.0000', '27.457 / 0.0000'],
         ['Stock EXL3 2.00 bpw', '12.100 / 0.3117', '18.034 / 0.2254', '31.361 / 0.2382'],
         ['welq_sphere_v89', '**11.448 / 0.2662**', '18.099 / 0.2518', '31.593 / 0.2823'],
         ['welq_sphere_v92', '12.140 / 0.3121', '**17.362 / 0.2072**', '30.803 / 0.2485'],
         ['welq_sphere_v95 (locked)', '11.803 / 0.2987', '17.248 / 0.2044', '30.865 / 0.2448'],
         ['welq_col256_v113 (ALL-GREEN)', '11.888 / 0.2902', '17.406 / 0.2086', '31.021 / 0.2533']])
    qwen4_tbl = table(
        ['model', 'tier', 'Mia-11 KL', 'Top-1', 'PPL', 'status / source'],
        [['BF16 teacher', '—', f(ot['kl_nats_per_token'], 6), pct(ot['top1_agreement_pct'], 3),
          f(ot['quant_ppl'], 4), 'reference'],
         ['Mia EXL3-v2-12GB', '12GB', f(kl2, 6), pct(top2, 3), f(ppl2, 4), 'baseline'],
         ['Mia EXL3-v3-12GB', '12GB', 'unmeasured', 'unmeasured', 'unmeasured',
          f"disk skip ({f(m3chk['disk_free_gib'],2)} GiB free < 40 GiB); ceilings match v2"],
         ['WELQ v121', '12GB', f(kl121, 6), pct(top121, 3), f(ppl121, 4), 'prior 12GB checkpoint'],
         ['**WELQ v128 (exp128)**', '12GB', f'**{f(kl, 6)}**', f'**{pct(top, 3)}**', f'**{f(ppl, 4)}**',
          f"Phase 6C; {f(lower2,2)}% lower KL than Mia v2, {w2}/11 domain wins vs v2"],
         ['Mia EXL3-v2-16GB', '16GB', '0.058186', '94.466%', '2.1519', 'baseline'],
         ['Mia EXL3-v3-16GB', '16GB', '0.060386', '94.278%', '2.1407', 'baseline'],
         ['WELQ v125', '16GB', '0.057042', '94.576%', '2.1468', 'Phase 5C; TB_circ + Engram-v2'],
         ['WELQ v127', '16GB', '0.047503', '94.962%', '2.1311', 'Phase 6B; fairness cal_bal']])
    eng_tbl = table(
        ['checkpoint', 'kv dtype', 'ctx', 'graph tok/s', 'eager tok/s', 'peak VRAM GiB', 'max|diff|'],
        [['**v128**', 'bf16', '128', f'**{f(s128,2)}**', f(eb[('bf16',128)]['eager']['wall_tok_s'],2),
          f(eb[('bf16',128)]['peak_vram_gib'],3), f(gve,1)],
         ['**v128**', 'bf16', '2048', f'**{f(s2048,2)}**', f(eb[('bf16',2048)]['eager']['wall_tok_s'],2),
          f(eb[('bf16',2048)]['peak_vram_gib'],3), f(gve,1)],
         ['**v128**', 'bf16', '8192', f'**{f(s8192,2)}**', f(eb[('bf16',8192)]['eager']['wall_tok_s'],2),
          f(eb[('bf16',8192)]['peak_vram_gib'],3), f(gve,1)],
         ['**v128**', 'fp8', '32768', f'**{f(s32k,2)}**', f(eb[('fp8',32768)]['eager']['wall_tok_s'],2),
          f(peak32,3), f(gve,1)]])
    phases_tbl = table(
        ['phase', 'experiments', 'summary', 'details'],
        [['Phase 1', 'exp1–93', 'EXL3/WELQ prototype; WT2/C4/LAMBADA paired eval; Sphere8/Col256 checkpoints v83–v92; locked v95.', '`exp_opt/exp_opt95/README.md`'],
         ['Phase 2', 'exp94–110', 'Native gfx1201 HIP kernels, codebook/kernel bake-offs, Par-v5, zero-decode-cost codebooks; speed/quality gates.', '`exp_opt/exp_opt110/README.md`'],
         ['Phase 3', 'exp111–113', 'Qwen3-8B WELQ-Trellis-Col256 v111–v113, Split-KV attention, INT8 lm_head, sequential H_q build (ALL-GREEN).', '`exp_opt/exp_opt113/README.md`'],
         ['Phase 4', 'exp114–121', '`welq/` package; Qwen4-35B-A3B streaming/Mia-11 baselines; cal256/cal512/cal_long; 12GB checkpoints v118/v121; packed engine prototype.', '`exp_opt/exp_opt121/README.md`'],
         ['Phase 5', 'exp122–125', 'Native Qwen4 decode engine; 16GB v123; TB_circ multi-BPW codec + WELQ-Engram-v2; full 16GB v125.', '`exp_opt/exp_opt125/README.md`'],
         ['Phase 6A–6B', 'exp126–127', 'Engine fusion, chunked prefill, FP8 32K KV, CLI; zero-leakage 4-bucket cal_bal + fairness L25; 16GB v127 ALL-GREEN.', '`exp_opt/exp_opt127/README.md`'],
         ['Phase 6C', 'exp128', f"12GB backport of cal_bal fairness + 32-step TB_circ + WELQ-Engram-v2 -> v128 KL {f(kl,6)} / Top-1 {pct(top,3)}; engine unchanged; **{verdict}** (Mia v3-12GB disk-skipped).", '`exp_opt/exp_opt128/README.md`']])

    txt = f'''# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs

Strictly-packed ~2.0 bpw weight quantization for LLMs on a single AMD RX 9070 XT
(gfx1201, 16 GB VRAM): native gfx1201 HIP decode kernels, multi-BPW Col256 trellis
codecs, and full Qwen3-8B (2.0 bpw) / Qwen4-35B-A3B (12GB and 16GB tiers) packed
checkpoints with a live `B=1` decode engine. Across **128 experiments**, all under
`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt128`).

## Latest result — Phase 6C (exp128, 12GB tier)

WELQ **v128** (40 layers, 32-step `TB_circ`, `cal_bal_qwen4` min-max fairness, locked
L25 recipe `{lock['winner']}` `{lock['gamma_tag']}`, exact BF16 HC/router/norms,
hardlinked WELQ-Engram-v2 + INT6 lm_head): **{f(ig['gpu_text_excl_lm_head_bytes']/2**30,3)} GiB**
GPU text excl. lm_head ({comma(ig['gpu_text_excl_lm_head_bytes'])} B <= {comma(10896089104)}),
Engram {comma(ig['engram_file_bytes'])} B <= {comma(10560240920)}, 40/40 layers
`bit_error == 0.0`, {ig['repack_checks']} repack checks, zero sidecars/zero leakage.

- **Mia-11 full (116,007 tokens):** KL **{f(kl,6)}** / Top-1 **{pct(top,3)}** / PPL **{f(ppl,4)}**
  — KL **{f(lower2,2)}%** lower than Mia v2-12GB ({f(kl2,6)}) and **{f(lower121,2)}%** lower
  than v121 ({f(kl121,6)}); domain KL wins **{w2}/11** vs Mia v2-12GB, **{w121}/11** vs v121.
  Mia v3-12GB was not evaluated: free disk {f(m3chk['disk_free_gib'],2)} GiB < 40 GiB Step 0.1
  threshold (metadata ceilings verified identical to v2-12GB).
- **Unchanged exp126 engine:** exact-FP32 parity **{total_matches}/128**, graph-vs-eager
  max|diff| **{f(gve,1)}**, heated single-graph **{f(s128,2)} / {f(s2048,2)} / {f(s8192,2)} tok/s**
  @ctx128/2048/8192 bf16 and **{f(s32k,2)} tok/s** @ctx32768 fp8 (peak {f(peak32,3)} GiB),
  chunk=256 prefill ≥ **{f(min_pref,1)} tok/s** at 2K/8K, {kglob['n_functions']} HIP functions
  0 private/spills.
- **Gate verdict:** {verdict} (quality {'PASS' if qpass else 'FAIL'}, engine/structural {'PASS' if (structural and eng_pass) else 'FAIL'};
  full tables/assertions in `exp_opt/exp_opt128/README.md`).

### Qwen4-35B-A3B — full Mia-11 head-to-head (160 conversations, 116,007 official assistant tokens)

{qwen4_tbl}

### Qwen4-35B-A3B — live single-graph decode (unchanged exp126 exp128 engine, 128 generated tokens, heated)

{eng_tbl}

### Qwen3-8B — paired 20×1024 windows (20,460 scored tokens vs BF16 teacher)

{qwen3_tbl}

## Method / current pipeline

- **Qwen4 codec:** Col256 `V2` trellis with circular tail-biting (`TB_circ`, 32-step wrap),
  per-tile scales, rate set `{{2.0 bpw L=10 LUT128, 2.5 bpw L=9 LUT1024, 3.0 bpw L=8 LUT1024,
  4.0 bpw spine L=8 LUT1024}}`; `bit_error == 0.0` on every tensor.
- **Qwen4 quantization:** zero-leakage 4-bucket `cal_bal_qwen4` (800,000 tokens; official
  Qwen4 chat template), equal-bucket Hessians with `H_seq = 0.8 H_q + 0.2 H_t`, min-max
  fairness `S_e = (0.5·mean_d(p_e,d) + 0.5·max_d(p_e,d))·trace(W_e H_e W_eᵀ)`, upward
  allocation from the 2.0-bpW floor with carry-slack byte accounting vs Mia ceilings.
- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05` post-BCD scaling,
  `mult=1.04`, `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved.
- **Engram / head:** 66 B/row WELQ-Engram-v2 (Had128 + V2 trellis 4-bpW, 10,560,236,544 B)
  and v121 INT6 `had2048` head (381,916,160 B), hardlinked across checkpoints.
- **Qwen3-8B pipeline:** V2-L14-ICDF 128-level LUT (0.25 KB) Col256 2.0063 bpw,
  blk4096/blk128 Hadamard + Sinkhorn scaling, P4aB16 BCD, sequential `H_q` replay.
- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one
  `hipGraphExec_t` (embed/Engram/RMSNorm/HC/GDN/QSA Split-KV/router/MoE/shared/INT6
  head/argmax), dynamic pos/KV, `max_ctx=32768` with FP8 E4M3 KV, chunked layer-major
  prefill and `python -m welq.cli`.

## Repository layout

- `exp_opt/exp_opt1` … `exp_opt/exp_opt128/` — all experiments (`scripts/`, `results/`,
  generated `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.
- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`,
  `engine/`, `cli.py`).
- `welq/engine/qwen4_engine.py` + `welq/kernels/qwen4_decode.hip` — unchanged native
  Qwen4 decode engine (exp126), validated against exp128 without edits.
- Each experiment's `results/*.jsonl` is the durable record; README tables are generated
  programmatically from them. Checkpoints (`*.pt`), model weights and external work dirs
  are gitignored and rebuilt with per-experiment scripts.
- Exp114–128 were moved from the repo root into `exp_opt/` with script path constants
  updated; a local gitignored `exp_opt118` symlink preserves the targets of unchanged
  protected v118/v121 checkpoint symlinks without editing those assets.

## Evaluation protocol

- **Qwen3-8B:** paired 20×1024-token WT2/C4/LAMBADA windows vs cached BF16 teacher
  (PPL/KLD), downstream LAMBADA/HellaSwag/ARC/Winogrande N=500, live engine parity/speed.
- **Qwen4-35B-A3B:** frozen Mia-11 harness (160 conversations/116,007 official assistant
  tokens, 11 domains) with cached BF16 teacher logprobs; smoke (24 convs, 15,766 tokens)
  and Code+Math Probe (20 convs) for L25 bake-offs; fixed 12GB/16GB Mia byte ceilings.
- **Engine gates:** exact-FP32 reference greedy parity, graph-vs-eager logit max|diff|=0,
  heated `B=1` throughput per context/kv mode, chunk=256 prefill throughput, peak VRAM,
  and 0 private bytes/spills across all compiled HIP functions.

## Phase index

{phases_tbl}

## Status and honest limitations

- Latest quality gates: exp128 v128 **{'PASS' if qpass else 'FAIL'}** (KL target ≤0.0760,
  beats v121 and Mia v2-12GB, domain wins ≥10/11); engine/structural gates
  **{'PASS' if (structural and eng_pass) else 'FAIL'}**; overall **{verdict}**.
- Mia v3-12GB full eval and live decode remain unmeasured by the explicit Step 0.1
  ≥40 GiB free-disk rule; its metadata ceilings equal Mia v2-12GB.
- Calibration-domain balance is zero-sum (WT2 ↔ C4 ↔ LAMBADA); H_cal SQNR wins do not
  reliably transfer to held-out PPL/KLD, so all decisions use end-to-end paired eval.
- Protected assets unchanged: v113 MD5 `92dadb945c5f714ed405a3332179406d`, v95 MD5
  `d61571d4b6bd044944ffb57624b7d65d`; v127/v125/v121/v118/v123 snapshots and exp126
  engine files byte-identical (engine unchanged vs commit `4a5f6d0`).

## License

AGPL-3.0 — see `LICENSE`.
'''
    OUT.write_text(txt)
    print('REWROTE', OUT, 'bytes', len(txt), 'lines', txt.count('\n') + 1,
          'verdict', verdict, 'quality_pass', qpass, 'engine_pass', eng_pass)


if __name__ == '__main__':
    main()
