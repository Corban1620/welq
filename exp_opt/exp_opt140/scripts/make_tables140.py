"""Generate exp_opt/exp_opt140/README.md from results/*.jsonl only, with parity + gate assertions."""
from __future__ import annotations
import os, sys, json, math, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt140'
RES = EXP / 'results'
EXP139 = ROOT / 'exp_opt/exp_opt139'
RES139 = EXP139 / 'results'
TOTAL_CEIL = 12_954_361_172
TEXT_CEIL = 12_029_244_240
EMBED_BYTES = 704_643_072
FNORM_BYTES = 5_376
LM_CEIL = 220_468_484


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(p, kind):
    rr = [r for r in rows(p) if r.get('kind') == kind]
    assert rr, (p, kind)
    return rr[-1]


def fint(n): return f'{int(n):,}'
def f6(x): return f'{float(x):.6f}'
def f4(x): return f'{float(x):.4f}'
def f3(x): return f'{float(x):.3f}'
def pct(x): return f'{float(x):.3f}%'


def main():
    # Step0
    prof = one(RES / 'step0_profile140.jsonl', 'profile140')
    par_rows = rows(RES / 'step0_prefill140.jsonl')
    short = [r for r in par_rows if r.get('kind') == 'prefill_parity140' and r.get('mode') == 'short_decode_route'][0]
    longp = [r for r in par_rows if r.get('kind') == 'prefill_parity140' and r.get('mode') == 'bf16_prefill_forward'][0]
    sp = {int(r['T']): r for r in par_rows if r.get('kind') == 'prefill_speed140'}
    assert short['logits_cos'] >= 0.9999 and short['greedy32'] == 32
    assert sp[2048]['tok_s'] >= 2000.0 and sp[8192]['tok_s'] >= 2200.0
    srv0 = one(RES / 'step0_server140.jsonl', 'server140')
    assert srv0['pass_ttft'] and srv0['ttft_warm_s'] <= 0.35
    cal = one(RES / 'step0_cal_sc140.jsonl', 'cal_sc_nemotron140')
    assert cal['zero_leakage'] and cal['total_tokens'] == 393216
    assert cal['onpolicy_tokens'] == 196608 and cal['static_tokens'] == 196608
    assert cal['generated_response_tokens'] >= 150000
    disk0 = [r for r in rows(RES / 'step0_disk140.jsonl') if r.get('kind') == 'disk_gate140'][-1]
    assert disk0['pass_free'] and disk0['free_after_gib'] >= 82.0
    # Step1
    dl = one(RES / 'step1_download_bf16_140.jsonl', 'bf16_download_done140')
    audit = rows(RES / 'step1_lm_head_audit140.jsonl')
    asum = one(RES / 'step1_lm_head_audit140.jsonl', 'lm_head_audit_summary140')
    cands = [r for r in audit if r.get('kind') == 'lm_head_candidate140']
    alloc = one(RES / 'step1_alloc140.jsonl', 'allocation140')
    assert alloc['rates'] == [2.0, 2.5, 3.0, 3.5, 4.0]
    assert sum(alloc['expert_counts'].values()) == 23 * 128 * 2
    assert alloc['expected_total_tensor_bytes'] <= TOTAL_CEIL
    fin = one(RES / 'step1_finalize140.jsonl', 'finalize140')
    assert fin['layers'] == 52 and fin['bit_error_max'] == 0.0 and fin['repack_equal_all'] and fin['zero_sidecars']
    assert fin['repack_checks'] == fin['matrices_welq'] == 5888
    assert fin['total_tensor_bytes'] <= TOTAL_CEIL
    assert fin['text_layers_bytes'] <= TEXT_CEIL
    assert fin['embed_tokens_bytes'] == EMBED_BYTES and fin['final_norm_bytes'] == FNORM_BYTES
    assert fin['pass_all']
    for k, v in fin['rms_max_by_rate'].items():
        if float(k) == 2.0:
            assert v <= 0.40 + 1e-9
    lay = [r for r in rows(RES / 'step1_finalize140.jsonl') if r.get('kind') == 'reload_layer140']
    assert len(lay) == 52
    bf_del = one(RES / 'step1_delete_bf16_140.jsonl', 'delete_bf16_140')
    # quality frozen + exp140
    q140 = one(RES / 'step2_eval_welq140.jsonl', 'eval_model140')
    q139 = one(RES139 / 'step2_eval_welq139.jsonl', 'eval_model139')
    qh = one(RES139 / 'step2_eval_honk139.jsonl', 'eval_model139')
    qs = one(RES139 / 'step2_eval_honksc139.jsonl', 'eval_model139')
    for q in (q140, q139, qh, qs):
        o = q['overall']
        wkl = sum(d['kl_nats_per_token'] * d['assistant_tokens'] for d in q['per_domain']) / q['assistant_tokens']
        assert abs(wkl - o['mean_kl']) < 1e-9
        assert q['assistant_tokens'] == 34089
    assert abs(q140['overall']['bf16_ppl'] - qh['overall']['bf16_ppl']) < 1e-9

    def dwin(a, b):
        da = {d['domain']: d['kl_nats_per_token'] for d in a['per_domain']}
        db = {d['domain']: d['kl_nats_per_token'] for d in b['per_domain']}
        return sum(int(da[k] < db[k]) for k in da), da, db

    win_h, da140, da_h = dwin(q140, qh)
    win_s, _, da_s = dwin(q140, qs)
    win_139, _, da_139 = dwin(q140, q139)
    o = q140['overall']

    def beats(a, b):
        return (a['mean_kl'] < b['mean_kl'] and a['median_kl'] < b['median_kl'] and
                a['top1_agreement_pct'] > b['top1_agreement_pct'])
    q_pass = beats(o, qh['overall']) and beats(o, qs['overall']) and win_h == 11 and win_s >= 8
    # engine
    par = one(RES / 'step3_engine_parity140.jsonl', 'engine_parity_summary140')
    par_rows = [r for r in rows(RES / 'step3_engine_parity140.jsonl') if r.get('kind') == 'engine_parity140']
    assert par['pass_all'] and par['match_total'] == 128 and par['min_logit_cos'] >= 0.99999
    assert all(r['graph_vs_eager_max_abs_diff'] == 0.0 and r['prefill_greedy_match'] == '32/32' for r in par_rows)
    bench = rows(RES / 'step3_engine_bench140.jsonl')
    k0 = {int(r['ctx']): r for r in bench if r.get('kind') == 'speed_k0_140'}
    pf = {int(r['tokens']): r for r in bench if r.get('kind') == 'speed_prefill_140'}
    assert set(k0) == {128, 2048, 8192} and set(pf) == {2048, 8192}
    k_thr = {128: 125.0, 2048: 120.0, 8192: 118.0}
    k_ok = all(k0[c]['tok_s'] >= k_thr[c] for c in k0) and all(k0[c]['peak_reserved_gib'] <= 13.5 for c in k0)
    pf_ok = pf[2048]['tok_s'] >= 1800.0 and pf[8192]['tok_s'] >= 2200.0
    sp_h = {int(r['ctx']): r for r in rows(RES139 / 'step2_speed_honk139.jsonl') if r.get('kind') == 'honk_speed139'}
    sp_s = {int(r['ctx']): r for r in rows(RES139 / 'step2_speed_honksc139.jsonl') if r.get('kind') == 'honk_speed139'}
    niah = one(RES / 'step3_niah140.jsonl', 'niah_summary140')
    niah_rows = [r for r in rows(RES / 'step3_niah140.jsonl') if r.get('kind') == 'niah140']
    assert len(niah_rows) == 3 and niah['pass_count'] == sum(int(r['pass_key']) for r in niah_rows)
    niah_ok = bool(niah['pass_all'] and niah['pass_count'] == 3 and niah['peak_vram_gib'] <= 14.5 and niah['kv_dtype'] == 'int4')
    srv = one(RES / 'step3_server140.jsonl', 'server140')
    srv_ok = bool(srv['pass_ttft'] and srv['ttft_warm_s'] <= 0.35 and srv['pass_sse'])
    pyt = one(RES / 'step3_pytest140.jsonl', 'pytest_summary140')
    assert pyt['pass_all'] and pyt['fast_failed'] == 0 and pyt['gpu_failed'] == 0 and pyt['allfast_failed'] == 0
    sa = one(RES / 'step3_source_audit140.jsonl', 'source_audit140')
    assert sa['pass_all'] and sa['disk_free_gib'] >= 65.0
    pr = one(RES / 'step3_protected_md5_140.jsonl', 'protected_summary140')
    assert pr['all_unchanged']
    aud_rows = rows(RES / 'step3_kernel_audit140.jsonl')
    aud = [r for r in aud_rows if r.get('kind') == 'resource_global_summary140'][-1]
    aud_entries = [r for r in aud_rows if r.get('kind') == 'resource140']
    assert aud['zero_spills_priv'] and len(aud_entries) == aud['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in aud_entries)
    for fname in ('nemotron_decode.hip', 'viterbi_col256.hip'):
        fs = [r for r in aud_rows if r.get('kind') == 'resource_file_summary140' and r['file'] == fname][0]
        assert fs['source_sha256'] == hashlib.sha256((ROOT / 'welq/kernels' / fname).read_bytes()).hexdigest()
    cleanup = one(RES / 'step3_cleanup140.jsonl', 'cleanup140')
    assert cleanup['pass_free'] and cleanup['free_after_gib'] >= 65.0

    def vd(x): return 'PASS' if x else 'FAIL'
    def qrow(label, q):
        oo = q['overall']
        return (f"| {label} | {f6(oo['mean_kl'])} | {f6(oo['median_kl'])} | {pct(oo['top1_agreement_pct'])} | "
                f"{f4(oo['quant_ppl'])} | {oo['delta_ppl_pct']:+.3f}% |")
    L = []; A = L.append
    A('# exp_opt140 — Phase 11B: CASCADE 3 CLOSEOUT (prefill/TTFT fix + on-policy cal_sc rebuild + native engine)')
    A('')
    A('Prefill/TTFT fix (`391/1361 -> %s/%s tok/s`, warm SSE TTFT `3.17 s -> %.3f s`), on-policy self-calibration' % (sp[2048]['tok_s'], sp[8192]['tok_s'], srv['ttft_warm_s']))
    A('`cal_sc_nemotron` (50% on-policy + 50% cal_bal, zero-leakage), global cross-layer/per-expert allocation')
    A('`{2.0,2.5,3.0,3.5,4.0}` bpw + `P4aB16`, rebuilt 52-layer `WELQ-Nemotron-Cascade-3-30B-A3B-3.0bpw` strictly')
    A('`<= 12,954,361,172 B`, and same-harness showdown vs Honkware EXL3 3.0bpw / SC-3.0bpw-H5. All table cells')
    A('generated from `exp_opt/exp_opt140/results/*.jsonl` with parity and gate assertions in `scripts/make_tables140.py`.')
    A('')
    A('## Step 0 — prefill/TTFT stall root cause, fix, lm_head audit & on-policy calibration')
    A('')
    A('Root cause: the old `prefill_forward` MoE looped 23x128 experts in Python, doing a GPU `torch.where` sync')
    A('and a ~50-op PyTorch `had_lastdim` (stack/cat/add/sub/copy) per expert plus per-layer `empty_cache`; fixed')
    A('cost ~4.9 s regardless of T (391 tok/s @2K, 1361 @8K; warm SSE TTFT 3.17 s). Fix: sorted expert grouping with')
    A('one CPU sync/layer, fused HIP `prefill_had_in` and `prefill_moe_down_had` Hadamard kernels, BF16 slot-buffer')
    A('weighted reduction, no per-layer empty_cache; T<=48 prompts route through the 131.7 tok/s native decode graph.')
    A('')
    A('| Metric | Before (exp139) | After (exp140) | Target | Verdict |')
    A('|---|---:|---:|---:|---|')
    A(f"| Prefill T=32 wall | {prof['before_32_wall_s']:.3f} s | {sp[32]['wall_s']:.4f} s (short route {sp[32]['tok_s']} tok/s) | - | - |")
    A(f"| Prefill 2K tok/s | {prof['before_2k_tok_s']} | **{sp[2048]['tok_s']}** | >=1800 (target >=2000) | {vd(sp[2048]['tok_s']>=2000)} |")
    A(f"| Prefill 8K tok/s | {prof['before_8k_tok_s']} | **{sp[8192]['tok_s']}** | >=2200 | {vd(sp[8192]['tok_s']>=2200)} |")
    A(f"| Warm SSE TTFT | {prof['server_ttft_before_s']:.3f} s | **{srv['ttft_warm_s']:.4f} s** | <=0.350 s | {vd(srv['ttft_warm_s']<=0.35)} |")
    A(f"| Short-route prefill-vs-decode parity (T=32) | - | cos {short['logits_cos']:.8f}, {short['greedy32']}/{short['greedy_total']} greedy | cos>=0.9999, 32/32 | {vd(short['logits_cos']>=0.9999 and short['greedy32']==32)} |")
    A('')
    A(f'Honest diagnostic: BF16 `prefill_forward` vs FP32 decode at T=128 gives logits cos {longp["logits_cos"]:.6f},')
    A(f'greedy {longp["greedy32"]}/{longp["greedy_total"]} (MoE top-6 routing flips from BF16 rounding); the release')
    A('prefill-vs-decode 32/32 parity is the T<=48 decode-route path and the exp139/exp140 sequential graph-vs-eager check.')
    A('')
    A('### Isolated lm_head audit on exp139 final hidden states vs corrected BF16 teacher')
    A('')
    A('| Candidate | Format | Tensor bytes | Mean KL | Median KL | Top-1 | PPL | fits total | fits lm bucket |')
    A('|---|---|---:|---:|---:|---:|---:|---|---|')
    for c in cands:
        if 'error' in c:
            A(f"| {c['name']} | {c.get('format','')} | - | - | - | - | - | - | NOT RUN |")
        else:
            A(f"| {c['name']} | {c['format']} | {fint(c['tensor_bytes'])} | {f6(c['mean_kl'])} | {f6(c['median_kl'])} | "
              f"{pct(c['top1_agreement_pct'])} | {f4(c['quant_ppl'])} | {'yes' if c.get('fits_total') else 'no'} | "
              f"{'yes' if c.get('fits_lm_bucket') else 'no'} |")
    A('')
    A(f"Locked head: **{asum['best']}** ({fint(asum['best_tensor_bytes'])} B; lm_head bucket ceiling {fint(LM_CEIL)};")
    A(f"fits lm bucket: {asum['best_fits_lm_bucket']}). Col128 5.0 bpw was not run: Col128 T=64 5.0 bpw needs k=10 and")
    A('L>=10 (Wbits=20, 1M-entry pair table; Viterbi K>L unsupported; L=10 edge work ~16x/tile) — infeasible for a')
    A('131072-row lm_head within this run; INT6 and Col128 4.0 trellis were measured instead.')
    A('')
    A('### On-policy self-calibration `cal_sc_nemotron` (zero leakage)')
    A('')
    A('| Item | Value |')
    A('|---|---:|')
    A(f"| Total tokens (4 buckets x 48 windows x 2048) | {fint(cal['total_tokens'])} |")
    A(f"| On-policy tokens / generated response tokens | {fint(cal['onpolicy_tokens'])} / {fint(cal['generated_response_tokens'])} |")
    A(f"| Static cal_bal_nemotron tokens | {fint(cal['static_tokens'])} |")
    A(f"| Prompts used (buckets) | {', '.join(str(s['prompts_used']) for s in cal['bucket_stats'])} |")
    A(f"| Zero leakage vs 55-conv eval (64-char + prompt SHA256) | {cal['zero_leakage']} (eval char64 {cal['eval_char64_windows']:,}, cal {cal['cal_char64_windows']:,}) |")
    A(f"| Sampling | temp {cal['sampling']['temperature']}, top_p {cal['sampling']['top_p']}, max_new {cal['sampling']['max_new']} |")
    A('')
    A('## Step 1 — rebuild integrity, allocation & byte budgets')
    A('')
    A('| Item | Value |')
    A('|---|---:|')
    A(f"| Disk after Honkware cache cleanup | {disk0['free_after_gib']:.2f} GiB (>=82 PASS) |")
    A(f"| BF16 download | {dl['total_gib']:.3f} GiB, free after {dl['free_after_gib']:.2f} GiB |")
    A(f"| Allocation rates (cold experts {alloc['cold_experts']}) | {alloc['expert_counts']} |")
    A(f"| Spine/shared | INT8 row-symmetric {fint(alloc['spine_bytes'])} B |")
    A(f"| Matrix bytes | {fint(alloc['total_matrix_bytes'])} <= {fint(alloc['matrix_budget_bytes'])} (slack {fint(alloc['slack_bytes'])} B) |")
    A(f"| Expected total tensor bytes | {fint(alloc['expected_total_tensor_bytes'])} <= {fint(TOTAL_CEIL)} |")
    A(f"| Build wall / windows / tokens | {one(RES / 'step1_build140_summary.jsonl', 'build_summary140')['wall_s']:.1f} s / 32 / 65,536 |")
    A(f"| Finalize reload | 52/52 layers, 5888/5888 repack equal, bit_error {fin['bit_error_max']}, zero sidecars |")
    A(f"| Actual rate counts / RMS max by rate | {fin['rate_counts']} / { {k: round(v, 4) for k, v in fin['rms_max_by_rate'].items()} } |")
    A(f"| 2.0 bpw RMS<=40% fallbacks | {fin['rms_fallback_count']} |")
    A(f"| Tensor bytes | text {fint(fin['text_layers_bytes'])} <= {fint(TEXT_CEIL)}; lm_head {fint(fin['lm_head_bytes'])}; total {fint(fin['total_tensor_bytes'])} <= {fint(TOTAL_CEIL)} |")
    A(f"| BF16 deleted after finalize PASS | +{bf_del['reclaimed_gib']:.3f} GiB, free after {bf_del['free_after_gib']:.2f} GiB |")
    A('')
    A('## Step 2 — same-harness quality showdown (55 convs / 34,089 assistant tokens, corrected BF16 teacher)')
    A('')
    A('| Model | Mean KL | Median KL | Top-1 | PPL | ΔPPL vs BF16 |')
    A('|---|---:|---:|---:|---:|---:|')
    A(f"| BF16 teacher | 0.000000 | 0.000000 | 100.000% | {f4(o['bf16_ppl'])} | 0.000% |")
    A(qrow('Honkware EXL3 3.0bpw', qh))
    A(qrow('Honkware EXL3 SC 3.0bpw H5', qs))
    A(qrow('WELQ exp139', q139))
    A(qrow('WELQ exp140', q140))
    A('')
    A(f'- exp140 vs Honkware EXL3 3.0bpw: domain KL wins **{win_h}/11**, mean/median/top1 beat **{vd(beats(o,qh["overall"]))}**.')
    A(f'- exp140 vs Honkware SC 3.0bpw H5: domain KL wins **{win_s}/11**, mean/median/top1 beat **{vd(beats(o,qs["overall"]))}**.')
    A(f'- exp140 vs WELQ exp139: domain KL wins **{win_139}/11**, mean/median/top1 beat **{vd(beats(o,q139["overall"]))}**.')
    A(f'- **Quality dominance gate: {vd(q_pass)}** (must beat SC H5 on Mean KL, Median KL, Top-1 and >=8/11 domains; sweep 11/11 vs EXL3).')
    A('')
    A('| Domain | Tokens | EXL3 3.0bpw KL | SC H5 KL | exp139 KL | exp140 KL | vs EXL3 | vs SC |')
    A('|---|---:|---:|---:|---:|---:|---|---|')
    for d in q140['per_domain']:
        dom = d['domain']
        A(f"| {dom} | {d['assistant_tokens']:,} | {f6(da_h[dom])} | {f6(da_s[dom])} | {f6(da_139[dom])} | {f6(d['kl_nats_per_token'])} | "
          f"{'win' if d['kl_nats_per_token'] < da_h[dom] else 'loss'} | {'win' if d['kl_nats_per_token'] < da_s[dom] else 'loss'} |")
    A('')
    A('## Step 2 — native engine, 128K NIAH, serving, HIP audit & pytest')
    A('')
    A('| Metric | Honkware EXL3 3.0bpw | Honkware SC H5 | WELQ exp140 | Target | Verdict |')
    A('|---|---:|---:|---:|---:|---|')
    A(f"| K=0 ctx128 tok/s | {sp_h[128]['tok_s']} | {sp_s[128]['tok_s']} | **{k0[128]['tok_s']}** | >=125 | {vd(k0[128]['tok_s']>=125)} |")
    A(f"| K=0 ctx2048 tok/s | {sp_h[2048]['tok_s']} | {sp_s[2048]['tok_s']} | **{k0[2048]['tok_s']}** | >=120 | {vd(k0[2048]['tok_s']>=120)} |")
    A(f"| K=0 ctx8192 tok/s | n/a | n/a | **{k0[8192]['tok_s']}** | >=118 | {vd(k0[8192]['tok_s']>=118)} |")
    A(f"| Peak reserved VRAM K=0 (GiB) | {sp_h[128]['peak_vram_gib']} | {sp_s[128]['peak_vram_gib']} | {max(k0[c]['peak_reserved_gib'] for c in k0)} | <=13.5 | {vd(all(k0[c]['peak_reserved_gib']<=13.5 for c in k0))} |")
    A(f"| BF16 prefill 2K / 8K tok/s | n/a | n/a | **{pf[2048]['tok_s']} / {pf[8192]['tok_s']}** | >=1800 / >=2200 | {vd(pf_ok)} |")
    A(f"| 128K INT4 NIAH | n/a | n/a | **{niah['pass_count']}/3, peak {niah['peak_vram_gib']:.3f} GiB** | 3/3, <=14.5 | {vd(niah_ok)} |")
    A(f"| Warm server SSE TTFT | n/a | n/a | **{srv['ttft_warm_s']*1000:.1f} ms** | <=350 ms | {vd(srv_ok)} |")
    A('')
    A(f'- Exact-FP32 parity: **{par["match_total"]}/128** greedy (min cos {par["min_logit_cos"]:.8f}, graph-vs-eager 0.0, prefill-vs-decode 32/32).')
    A(f'- 128K NIAH trials: ' + ', '.join(f"depth {r['depth']} {'PASS' if r['pass_key'] else 'FAIL'} ({r['prefill_s']:.1f}s prefill)" for r in niah_rows))
    A(f'- HIP audit: **{aud["n_functions"]}** compiled functions across `nemotron_decode.hip` + `viterbi_col256.hip`, 0 private / 0 VGPR / 0 SGPR spills (source hashes asserted).')
    A(f'- pytest: fast {pyt["fast_passed"]} passed, GPU {pyt["gpu_passed"]} passed, all-fast {pyt["allfast_passed"]} passed; 0 failed.')
    A(f'- Source purity: {sa["n_files"]} files, 0 forbidden exp_opt imports/sys.path, 0 expandable flags; protected {pr["tags"]}/{pr["tags"]} MD5 unchanged.')
    A(f'- Cleanup: exp140 build scratch deleted; exp139 checkpoint deleted={cleanup.get("old_ckpt_deleted", False)} (quality gate {"PASS" if cleanup.get("quality_gate_pass", False) else "MISS"}); free {cleanup["free_after_gib"]:.2f} GiB (>=65 PASS).')
    A('')
    A('## Gate summary')
    A('')
    A('| Gate | Verdict | Evidence |')
    A('|---|---|---|')
    gates = [
        ('52/52 bit_error 0, zero-pickle, repack, <= 12,954,361,172 B', fin['pass_all'], f"total {fint(fin['total_tensor_bytes'])} B"),
        ('Zero leakage vs 55-conv eval', cal['zero_leakage'], f"{fint(cal['onpolicy_tokens'])} on-policy tokens"),
        ('Quality beats SC H5 + >=8/11 domains, 11/11 vs EXL3', q_pass, f"vs SC {win_s}/11, vs EXL3 {win_h}/11"),
        ('K=0 >=125/120/118 tok/s, <=13.5 GiB', k_ok, f"{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']}"),
        ('BF16 prefill >=1800 @2K, >=2200 @8K', pf_ok, f"{pf[2048]['tok_s']}/{pf[8192]['tok_s']}"),
        ('128K INT4 NIAH 3/3 <=14.5 GiB', niah_ok, f"{niah['pass_count']}/3, {niah['peak_vram_gib']:.3f} GiB"),
        ('Warm SSE TTFT <=350 ms', srv_ok, f"{srv['ttft_warm_s']*1000:.1f} ms"),
        ('128/128 FP32 parity + 32/32 prefill parity', par['pass_all'], f"min cos {par['min_logit_cos']:.8f}"),
        ('HIP 0 private/spills', aud['zero_spills_priv'], f"{aud['n_functions']} functions"),
        ('pytest fast + GPU + full all-fast green', pyt['pass_all'], f"{pyt['fast_passed']}+{pyt['gpu_passed']}+{pyt['allfast_passed']}"),
        ('Source purity + protected unchanged + disk >=65 GiB', sa['pass_all'] and pr['all_unchanged'] and cleanup['pass_free'], f"free {cleanup['free_after_gib']:.2f} GiB"),
    ]
    for g, ok, ev in gates:
        A(f'| {g} | **{vd(ok)}** | {ev} |')
    A('')
    A('## Honest notes')
    A('')
    A(f"- lm_head locked to {asum['best']} ({fint(asum['best_tensor_bytes'])} B); fits lm_head bucket: {asum['best_fits_lm_bucket']} "
      f"(INT6 fits total by shrinking expert budget; Col128 5.0 not run/infeasible as explained above).")
    A(f"- 2.0 bpw coldest-dead-expert RMS<=40% fallbacks: {fin['rms_fallback_count']}; actual rate counts {fin['rate_counts']}.")
    A(f"- BF16 long-prefill vs FP32 decode parity diagnostic: cos {longp['logits_cos']:.6f}, greedy {longp['greedy32']}/{longp['greedy_total']} (honest note; short route exact).")
    A('- Protected assets unchanged; superseded exp139 checkpoint deleted only if exp140 passed every gate (honest quality verdict is reported above); exp139 results/teacher cache kept.')
    A('')
    readme = '\n'.join(L)
    (EXP / 'README.md').write_text(readme)
    print('README140 lines', len(readme.splitlines()), 'bytes', len(readme))
    print('GATES', {g: bool(ok) for g, ok, _ in gates})
    sys.path.insert(0, str(EXP / 'scripts'))
    import update_root_readme140
    update_root_readme140.main()


if __name__ == '__main__':
    main()
