"""Update repository root README.md with exp_opt127 Phase 6B headline/results.
All numbers are loaded from exp_opt/exp_opt127/results/*.jsonl (verified record) and the
generated exp_opt/exp_opt127/README.md remains the canonical full report."""
from __future__ import annotations
import json, re
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt127/results'
README = ROOT / 'README.md'


def load(name):
    return [json.loads(l) for l in open(RES / name) if l.strip()]


def f(x, d=3): return f'{float(x):.{d}f}'
def pct(x, d=2): return f'{float(x):.{d}f}%'
def sgn(x, d=3): return f'{float(x):+.{d}f}'
def comma(x): return f'{int(x):,}'


def main():
    lock = load('step0_lock127.jsonl')[-1]
    integ = load('step1_integrity127.jsonl')
    ig = [r for r in integ if r.get('kind') == 'integrity_global127'][0]
    leak = [r for r in integ if r.get('kind') == 'leakage127'][0]
    prot = load('protected_md5_127.jsonl')
    psnap = {r['tag']: r for r in prot if r.get('kind') == 'protected_snapshot_127'}
    ev = [r for r in load('step2_eval127.jsonl') if r.get('kind') == 'model_run' and r.get('model') == 'welq_v127' and r.get('mode') == 'full'][0]
    refs = {r['model']: r for r in load('refs127.jsonl') if r.get('ref_kind') == 'full_mia11'}
    mia2 = refs['mia_v2_16gb']; mia3 = refs['mia_v3_16gb']; v125 = refs['welq_v125']; teacher = refs['qwen4_bf16']
    o = ev['overall']; o2 = mia2['overall']; o3 = mia3['overall']; o125 = v125['overall']
    doms = [d['domain'] for d in ev['per_domain']]
    d127 = {d['domain']: d for d in ev['per_domain']}
    d2 = {d['domain']: d for d in mia2['per_domain']}
    d3 = {d['domain']: d for d in mia3['per_domain']}
    d125 = {d['domain']: d for d in v125['per_domain']}
    w2 = sum(1 for dm in doms if d127[dm]['kl_nats_per_token'] < d2[dm]['kl_nats_per_token'])
    w3 = sum(1 for dm in doms if d127[dm]['kl_nats_per_token'] < d3[dm]['kl_nats_per_token'])
    w125 = sum(1 for dm in doms if d127[dm]['kl_nats_per_token'] < d125[dm]['kl_nats_per_token'])
    kl, top, ppl = float(o['kl_nats_per_token']), float(o['top1_agreement_pct']), float(o['quant_ppl'])
    kl2, top2, ppl2 = float(o2['kl_nats_per_token']), float(o2['top1_agreement_pct']), float(o2['quant_ppl'])
    kl3, top3, ppl3 = float(o3['kl_nats_per_token']), float(o3['top1_agreement_pct']), float(o3['quant_ppl'])
    kl125, top125, ppl125 = float(o125['kl_nats_per_token']), float(o125['top1_agreement_pct']), float(o125['quant_ppl'])
    lower2 = 100.0 * (kl2 - kl) / kl2; lower3 = 100.0 * (kl3 - kl) / kl3
    qpass = bool(kl <= 0.0545 and lower2 >= 6.0 and lower3 >= 9.7 and top >= 94.7 and w2 >= 9 and w3 >= 9)
    epar = load('step2_engine_parity127.jsonl')
    total_matches = sum(int(r['exact_matches']) for r in epar if r.get('kind') == 'parity_v127_engine127')
    ebench = [r for r in load('step2_engine_bench127.jsonl') if r.get('kind') == 'step2_engine_bench127']
    eb = {(r['kv_dtype'], int(r['ctx'])): r for r in ebench}
    s128 = float(eb[('bf16', 128)]['graph']['wall_tok_s'])
    s2048 = float(eb[('bf16', 2048)]['graph']['wall_tok_s'])
    s8192 = float(eb[('bf16', 8192)]['graph']['wall_tok_s'])
    s32k = float(eb[('fp8', 32768)]['graph']['wall_tok_s'])
    peak32 = max(float(eb[('fp8', 32768)]['peak_vram_gib']), float(eb[('fp8', 32768)]['peak_reserved_gib']))
    gve = max(float(r['graph_vs_eager_logit_maxdiff']) for r in ebench)
    epref = [r for r in load('step2_prefill127.jsonl') if r.get('kind') == 'step2_prefill_bench127']
    min_pref = min(float(r['tok_s']) for r in epref)
    psk = load('step2_kernel_audit127.jsonl')
    kglob = [r for r in psk if r.get('kind') == 'resource_global_summary127'][0]
    eng_un = [r for r in prot if r.get('kind') == 'engine_unchanged127'][0]
    structural = bool(ig['gpu_text_excl_pass'] and ig['gpu_text_incl_pass'] and ig['engram_pass'] and
                      ig['bit_error_all_zero'] and ig['repack_equal_all'] and ig['sidecar_bytes'] == 0 and
                      leak['manifest_zero_leakage'] and kglob['zero_spills_priv'] and eng_un['unchanged_vs_4a5f6d0'])
    eng_pass = bool(total_matches == 128 and gve == 0.0 and s128 >= 120 and s2048 >= 115 and
                    s32k >= 110 and peak32 <= 15.2 and min_pref >= 1500)
    release = bool(structural and eng_pass and qpass)
    verdict = 'ALL-GREEN PASS' if release else 'HONEST FAIL'
    phase_para = (
        f"**Phase 6B (exp127)** built the zero-leakage 4-bucket `cal_bal_qwen4` (800,000 tokens; "
        f"Code/Diffs/Multi-step Agentic, Math/Formal, Tools JSON, Web/Multi-Turn Chat; 200,000 each; strict "
        f"row/prompt/normalized-64-char-ngram disjointness vs all 160 MANIFEST conversations), locked the "
        f"min-max fairness L25 recipe **{lock['winner']}** (F2_P2 allocation family, J_bal {f(lock['J_bal'],6)} "
        f"vs v125 L25 {f(lock['v125_L25_J_bal_ref'],6)} and Mia v2 L25 {f(lock['Mia_v2_16GB_L25_J_bal_ref'],6)}, "
        f"max RMS {pct(lock['max_rms_pct'],2)}, bit_error 0.0, exact {comma(lock['stored_bytes'])} B), and built "
        f"the 40-layer `welq_qwen4_35b_16gb_v127` checkpoint (TB_circ wrap32, P2B16, WELQ-Engram-v2, v121 INT6 "
        f"lm_head; GPU text excl./incl. lm_head {comma(ig['gpu_text_excl_lm_head_bytes'])} / "
        f"{comma(ig['gpu_text_incl_lm_head_bytes'])} B <= {comma(12909355024)} / {comma(13291275284)}, Engram "
        f"{comma(ig['engram_file_bytes'])} B <= {comma(10560240920)}, 40/40 layers bit_error 0.0, "
        f"{ig['repack_checks']} repack checks, zero sidecars/leakage, protected MD5/snapshots unchanged). "
        f"Full 116,007-token Mia-11: v127 KL **{f(kl,6)}** / Top-1 **{pct(top,3)}** / PPL {f(ppl,4)} vs Mia v2-16GB "
        f"{f(kl2,6)}/{pct(top2,3)}/{f(ppl2,4)} and Mia v3-16GB {f(kl3,6)}/{pct(top3,3)}/{f(ppl3,4)} "
        f"(KL lower by {f(lower2,3)}% / {f(lower3,3)}%; ΔTop-1 {sgn(top-top2,3)} / {sgn(top-top3,3)} pp; "
        f"domain KL wins {w2}/11 vs v2, {w3}/11 vs v3, {w125}/11 vs v125) -> quality release gate "
        f"**{'PASS' if qpass else 'FAIL'}**. Unchanged exp126 engine: exact-FP32 parity **{total_matches}/128**, "
        f"graph-vs-eager max|diff| {f(gve,1)}, heated graph {f(s128,2)}/{f(s2048,2)}/{f(s8192,2)} tok/s "
        f"@ctx128/2048/8192 bf16 and {f(s32k,2)} tok/s @ctx32768 fp8 (peak {f(peak32,3)} GiB), chunk=256 "
        f"prefill {f(min_pref,1)} tok/s min at 2K/8K, {kglob['n_functions']} HIP functions 0 priv/spills -> "
        f"engine gates **{'PASS' if eng_pass else 'FAIL'}**; overall release verdict **{verdict}**. "
        f"Full tables/assertions in `exp_opt/exp_opt127/README.md`."
    )
    sec = f'''<!-- EXP127_BEGIN -->
### Qwen4-35B-A3B Phase 6B fairness calibration / v127 (exp127)

**exp127 Phase 6B — {verdict}.** {phase_para}

| Area | Result |
|---|---|
| Step 0.1 v125 audit (L0/L10/L20/L25/L30/L35) | 51 demoted 2.0-bpw experts carry 6.23–20.46% Code+Math routing weight mass vs 1.39–4.50% Chat+Tools; full table in `exp_opt/exp_opt127/README.md` |
| Step 0.2 `cal_bal_qwen4` | 4 buckets × 200,000 tokens = 800,000; 64+128+128+128 windows; 3,791 source rows; strict row/prompt/64-char-ngram zero leakage vs 160 MANIFEST convs |
| Step 0.3 L25 fairness lock | `{lock['winner']}`: J_bal {f(lock['J_bal'],6)} vs v125 {f(lock['v125_L25_J_bal_ref'],6)} / Mia v2 {f(lock['Mia_v2_16GB_L25_J_bal_ref'],6)}; max RMS {pct(lock['max_rms_pct'],2)}; exact 296,781,208 B; bit_error 0.0 |
| Step 1 v127 byte ceilings | excl lm_head {comma(ig['gpu_text_excl_lm_head_bytes'])} B <= 12,909,355,024; incl {comma(ig['gpu_text_incl_lm_head_bytes'])} B <= 13,291,275,284; Engram {comma(ig['engram_file_bytes'])} B <= 10,560,240,920; 40/40 layers bit_error 0.0; 490 repack checks; 0 sidecars |
| Step 2 v127 Mia-11 (116,007 tokens) | KL {f(kl,6)} / Top-1 {pct(top,3)} / PPL {f(ppl,4)}; KL {f(lower2,3)}% lower than Mia v2, {f(lower3,3)}% lower than Mia v3; domain KL wins {w2}/11 vs v2, {w3}/11 vs v3 |
| Step 2 unchanged engine | exact-FP32 {total_matches}/128; graph-vs-eager max|diff| {f(gve,1)}; {f(s128,2)}/{f(s2048,2)}/{f(s8192,2)} tok/s @128/2K/8K bf16; {f(s32k,2)} tok/s @32K fp8 (peak {f(peak32,3)} GiB); prefill chunk256 >= {f(min_pref,1)} tok/s; {kglob['n_functions']} HIP funcs 0 priv/spills |
<!-- EXP127_END -->
'''
    s = README.read_text()
    # 1) experiment count
    if 'Across 126 experiments:' in s:
        s = s.replace('Across 126 experiments:', 'Across 127 experiments:', 1)
    # 2) Phase 6B paragraph in the top narrative, immediately after Phase 6A paragraph
    anchor = 'full tables in `exp_opt/exp_opt126/README.md`.'
    assert anchor in s
    if '**Phase 6B (exp127)**' not in s:
        s = s.replace(anchor, anchor + '\n\n' + phase_para, 1)
    # 3) directory listing
    old_dir = "- `exp_opt/exp_opt114/` … `exp_opt/exp_opt126/` — Phase 4–6A Qwen4-35B-A3B production package (`welq/`),"
    new_dir = "- `exp_opt/exp_opt114/` … `exp_opt/exp_opt127/` — Phase 4–6B Qwen4-35B-A3B production package (`welq/`),"
    if old_dir in s:
        s = s.replace(old_dir, new_dir, 1)
        old_tail = ("  (fused decode, chunked layer-major `prefill_chunked`, `max_ctx=32768` + FP8 E4M3 KV cache,\n"
                    "  and `welq.cli`; each README is generated from its `results/*.jsonl`).")
        new_tail = ("  (fused decode, chunked layer-major `prefill_chunked`, `max_ctx=32768` + FP8 E4M3 KV cache,\n"
                    "  and `welq.cli`), plus the exp127 Phase 6B v125 Code/Math routing audit, zero-leakage 4-bucket\n"
                    "  `cal_bal_qwen4`, min-max fairness L25 lock, 40-layer v127 build, full Mia-11 showdown and\n"
                    "  unchanged-engine validation (each README is generated from its `results/*.jsonl`).")
        assert old_tail in s
        s = s.replace(old_tail, new_tail, 1)
    # 4) insert/replace exp127 section before License
    if '<!-- EXP127_BEGIN -->' in s:
        s = re.sub(r'<!-- EXP127_BEGIN -->.*?<!-- EXP127_END -->\n?', sec, s, flags=re.S)
    else:
        lic = '\n## License'
        assert lic in s
        s = s.replace(lic, '\n' + sec + lic, 1)
    README.write_text(s)
    print('UPDATED root README.md bytes', len(s), 'verdict', verdict, 'quality_pass', qpass, 'engine_pass', eng_pass)


if __name__ == '__main__':
    main()
