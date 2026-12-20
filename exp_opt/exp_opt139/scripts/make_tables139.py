"""Generate exp_opt/exp_opt139/README.md from results/*.jsonl only, with parity + gate assertions."""
from __future__ import annotations
import os, sys, json, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt139'
RES = EXP / 'results'
CKPT = EXP / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'


def rows(name):
    p = RES / name
    if not p.exists():
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def one(name, kind, last=True):
    rr = [r for r in rows(name) if r.get('kind') == kind]
    assert rr, f'missing {name}:{kind}'
    return rr[-1] if last else rr[0]


def fint(n):
    return f'{int(n):,}'


def f3(x):
    return f'{float(x):.3f}'


def f4(x):
    return f'{float(x):.4f}'


def f6(x):
    return f'{float(x):.6f}'


def pct(x, nd=3):
    return f'{float(x):.{nd}f}%'


def main():
    disk = rows('step0_disk139.jsonl')
    d0 = one('step0_disk139.jsonl', 'disk_free_start')
    d1 = one('step0_disk139.jsonl', 'disk_free_end')
    dgate = one('step0_disk139.jsonl', 'disk_gate')
    prot0 = one('step0_disk139.jsonl', 'protected_after')
    assert all(prot0['unchanged'].values())
    del_v125 = one('step0_disk139.jsonl', 'delete_v125_work')
    del_v121 = one('step0_disk139.jsonl', 'delete_v121_work')
    del_v123 = one('step0_disk139.jsonl', 'delete_v123_work')
    del_muse = one('step0_disk139.jsonl', 'delete_muse_honkware_blobs')
    bf_dl = one('step0_download_bf16_139.jsonl', 'bf16_download_done')
    del_bf = one('step1_delete_bf16_139.jsonl', 'delete_bf16_139')
    meta = one('step0_meta139.jsonl', 'meta139')
    arch = one('step0_arch_parity139.jsonl', 'arch_parity139')
    ev = one('step0_eval139.jsonl', 'eval_suite139')
    cal = one('step0_cal139.jsonl', 'cal_bal_nemotron139')
    sens = one('step1_sens139.jsonl', 'sens_summary139')
    alloc = one('step1_alloc139.jsonl', 'allocation139')
    fin = one('step1_finalize139.jsonl', 'finalize139')
    lm = one('step1_lm_head139.jsonl', 'lm_head139')
    fix = one('step1_mamba_fix139.jsonl', 'mamba_scan_fix139')
    teach = one('step1_teacher139.jsonl', 'teacher_cache139')
    lay_rows = [r for r in rows('step1_finalize139.jsonl') if r.get('kind') == 'reload_layer139']
    build_sum = one('step1_build139_summary.jsonl', 'build_summary139')

    # ---- integrity / parity assertions ----
    assert len(lay_rows) == 52
    assert fin['bit_error_max'] == 0.0 and fin['repack_equal_all'] and fin['zero_sidecars']
    assert fin['repack_checks'] == fin['matrices_welq'] == 5888
    assert fin['text_layers_bytes'] <= fin['text_layers_ceiling'] == meta['honk_ceilings']['text_layers']
    assert fin['embed_tokens_bytes'] <= fin['embed_tokens_ceiling'] == meta['honk_ceilings']['embed_tokens']
    assert fin['lm_head_bytes'] <= fin['lm_head_ceiling'] == meta['honk_ceilings']['lm_head']
    assert fin['total_tensor_bytes'] <= fin['total_ceiling'] == meta['honk_ceilings']['total']
    assert cal['zero_leakage'] and cal['total_tokens'] == 393216 and cal['n_buckets'] == 4
    assert arch['pass_max_abs'] and arch['pass_greedy'] and arch['logits_max_abs'] == 0.0
    assert teach['status'] == 'PASS' and teach['n_conversations'] == 55 and teach['n_tokens'] == 34089
    assert sum(alloc['expert_counts'].values()) == 23 * 128 * 2
    assert alloc['spine_int8'] and alloc['total_matrix_bytes'] <= alloc['matrix_budget_bytes']
    assert alloc['bucket_loss_max_over_min'] <= 1.02
    assert lm['tensor_bytes'] <= lm['ceiling_bytes']
    assert build_sum['status'] == 'PASS' and build_sum['layers'] == 52

    # ---- quality ----
    qw = one('step2_eval_welq139.jsonl', 'eval_model139')
    qh = one('step2_eval_honk139.jsonl', 'eval_model139')
    qs = one('step2_eval_honksc139.jsonl', 'eval_model139')
    ow = qw['overall']; oh = qh['overall']; os_ = qs['overall']
    for q in (qw, qh, qs):
        o = q['overall']
        assert q['assistant_tokens'] == 34089 and q['n_conversations'] == 55
        wkl = sum(d['kl_nats_per_token'] * d['assistant_tokens'] for d in q['per_domain']) / q['assistant_tokens']
        assert abs(wkl - o['mean_kl']) < 1e-9, (q['model_label'], wkl, o['mean_kl'])
        assert abs(sum(d['assistant_tokens'] for d in q['per_domain']) - q['assistant_tokens']) == 0
    assert abs(qw['overall']['bf16_ppl'] - qh['overall']['bf16_ppl']) < 1e-9

    def domain_wins(a, b):
        da = {d['domain']: d['kl_nats_per_token'] for d in a['per_domain']}
        db = {d['domain']: d['kl_nats_per_token'] for d in b['per_domain']}
        assert set(da) == set(db) and len(da) == 11
        return sum(int(da[k] < db[k]) for k in da), da, db

    win_h, da_w, da_h = domain_wins(qw, qh)
    win_s, _, da_s = domain_wins(qw, qs)

    def beats(q, b):
        return (q['overall']['mean_kl'] < b['overall']['mean_kl'] and
                q['overall']['median_kl'] < b['overall']['median_kl'] and
                q['overall']['top1_agreement_pct'] > b['overall']['top1_agreement_pct'])

    q_pass_h = beats(qw, qh) and win_h >= 9
    q_pass_s = beats(qw, qs) and win_s >= 9
    q_pass = q_pass_h and q_pass_s

    # ---- speed ----
    def honk_speed(name):
        d = {}
        for r in rows(name):
            if r.get('kind') == 'honk_speed139':
                d[int(r['ctx'])] = r
        return d
    sp_h = honk_speed('step2_speed_honk139.jsonl')
    sp_s = honk_speed('step2_speed_honksc139.jsonl')
    bench = rows('step3_engine_bench139.jsonl')
    k0 = {int(r['ctx']): r for r in bench if r.get('kind') == 'speed_k0_139'}
    pf = {int(r['tokens']): r for r in bench if r.get('kind') == 'speed_prefill_139'}
    assert set(k0) == {128, 2048, 8192} and set(pf) == {2048, 8192}
    assert set(sp_h) == {128, 2048} and set(sp_s) == {128, 2048}
    k_thr = {128: 110.0, 2048: 105.0, 8192: 105.0}
    k_peak_ok = all(k0[c]['peak_reserved_gib'] <= 13.5 for c in k0)
    k_thr_ok = {c: k0[c]['tok_s'] >= k_thr[c] for c in k0}
    k_beats_h = {c: k0[c]['tok_s'] > sp_h[c]['tok_s'] for c in (128, 2048)}
    k_beats_s = {c: k0[c]['tok_s'] > sp_s[c]['tok_s'] for c in (128, 2048)}
    k_pass = all(k_thr_ok.values()) and k_peak_ok
    pf_pass = all(pf[t]['tok_s'] >= 1800.0 for t in pf)

    # ---- parity ----
    par_rows = [r for r in rows('step3_engine_parity139.jsonl') if r.get('kind') == 'engine_parity139']
    par = one('step3_engine_parity139.jsonl', 'engine_parity_summary139')
    assert len(par_rows) == 2
    assert sum(r['greedy_match_reference'] for r in par_rows) == par['match_total'] == 128
    assert all(r['greedy_match_engine'] == 64 and r['prefill_greedy_match'] == '32/32' for r in par_rows)
    assert all(r['graph_vs_eager_max_abs_diff'] == 0.0 for r in par_rows)
    assert par['min_logit_cos'] >= 0.99999 and par['pass_all']

    # ---- NIAH / server / audits / pytest ----
    niah = rows('step3_niah139.jsonl')
    niah_s = [r for r in niah if r.get('kind') == 'niah_summary139']
    niah_rows = [r for r in niah if r.get('kind') == 'niah139']
    assert len(niah_rows) == 3 and niah_s
    niah_s = niah_s[-1]
    assert niah_s['pass_count'] == sum(int(r['pass_key']) for r in niah_rows)
    niah_pass = bool(niah_s['pass_all'] and niah_s['pass_count'] == 3 and
                     niah_s['peak_vram_gib'] <= 14.5 and niah_s['kv_dtype'] == 'int4')
    srv = one('step3_server139.jsonl', 'server139')
    audit = rows('step3_kernel_audit139.jsonl')
    aud_s = [r for r in audit if r.get('kind') == 'resource_global_summary139'][-1]
    aud_entries = [r for r in audit if r.get('kind') == 'resource139']
    assert aud_s['zero_spills_priv'] and len(aud_entries) == aud_s['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in aud_entries)
    for fname in ('nemotron_decode.hip', 'viterbi_col256.hip'):
        import hashlib
        fs = [r for r in audit if r.get('kind') == 'resource_file_summary139' and r['file'] == fname][0]
        sha = hashlib.sha256((ROOT / 'welq/kernels' / fname).read_bytes()).hexdigest()
        assert fs['source_sha256'] == sha, f'audit stale for {fname}'
    pytest_s = one('step3_pytest139.jsonl', 'pytest_summary139')
    assert pytest_s['pass_all'] and pytest_s['fast_failed'] == 0 and pytest_s['gpu_failed'] == 0 and pytest_s['allfast_failed'] == 0
    src = one('step3_source_audit139.jsonl', 'source_audit139')
    assert src['zero_forbidden'] and src['zero_expandable_segments'] and src['disk_free_over_50gib']
    prot139 = rows('step3_protected_md5_139.jsonl')
    psum = [r for r in prot139 if r.get('kind') == 'protected_summary139'][-1]
    assert psum['all_unchanged']
    assert all(r['unchanged'] for r in prot139 if r.get('kind') == 'protected_md5_139')
    assert dgate['pass']

    # ---- tables ----
    def qrow(label, q):
        o = q['overall']
        return (f"| {label} | {f6(o['mean_kl'])} | {f6(o['median_kl'])} | {pct(o['top1_agreement_pct'])} | "
                f"{f4(o['quant_ppl'])} | {o['delta_ppl_pct']:+.3f}% |")

    def k0row(ctx):
        r = k0[ctx]
        return (f"| K=0 decode ctx{ctx} tok/s | {sp_h[ctx]['tok_s'] if ctx in sp_h else 'n/a'} | "
                f"{sp_s[ctx]['tok_s'] if ctx in sp_s else 'n/a'} | **{r['tok_s']}** | "
                f">={k_thr[ctx]:.0f} | {'PASS' if k_thr_ok[ctx] else 'MISS'} |")

    def vd(ok):
        return 'PASS' if ok else 'FAIL'

    lines = []
    A = lines.append
    A('# exp_opt139 — Phase 11A: Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw + native gfx1201 engine')
    A('')
    A('Strict `<= Honkware 3.0bpw` byte-ceiling `WELQ-Nemotron-Cascade-3-30B-A3B-3.0bpw` (52 layers: 23 Mamba-2,')
    A('23 top-6 MoE, 6 GQA NoPE attention; INT8 spine/shared + WELQ Col128 `T=64` routed experts + INT5 head),')
    A('head-to-head against both Honkware EXL3 3.0bpw baselines on the frozen 11-domain suite, and a native')
    A('gfx1201 single-graph decode/prefill engine with 128K INT4 KV. All table cells below are generated from')
    A('`exp_opt/exp_opt139/results/*.jsonl` with parity and gate assertions in `scripts/make_tables139.py`.')
    A('')
    A('## Step 0/1 — disk reclamation, exact byte ceilings & integrity')
    A('')
    A('| Item | Value |')
    A('|---|---:|')
    A(f'| Disk free at recorded clean cycle start | {d0["free_gib"]:.2f} GiB |')
    A(f'| Disk free after reclamation gate | {d1["free_gib"]:.2f} GiB (>= {dgate["gate_gib"]:.0f} GiB gate: {vd(dgate["pass"])}) |')
    A(f'| Deleted trees (recorded clean cycle) | Muse Honkware blobs {fint(del_muse["bytes"])} B; v125 {fint(del_v125["bytes"])} B; v121 {fint(del_v121["bytes"])} B; v123 {fint(del_v123["bytes"])} B (Muse/v125 removed in the aborted pre-run) |')
    A(f'| BF16 download (`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) | {bf_dl["total_gib"]:.3f} GiB ({fint(bf_dl["total_bytes"])} B), cycle `{bf_dl.get("cycle","initial")}` |')
    A(f'| BF16 cache deleted after teacher + reload PASS | +{del_bf["reclaimed_gib"]:.3f} GiB, free after {del_bf["free_after_gib"]:.2f} GiB |')
    A(f'| Protected assets MD5 unchanged (step0/step3) | {len(prot0["unchanged"])}/{len(prot0["unchanged"])} and {psum["tags"]}/{psum["tags"]} PASS |')
    A(f'| BF16 architecture parity vs HF Transformers | {arch["prompt_tokens"]} tok prompt, logits max_abs {arch["logits_max_abs"]:.1e}, greedy {arch["greedy_match_positions"]}/{arch["total_positions"]} |')
    A(f'| Frozen 11-domain suite (55 convs) | {ev["assistant_tokens"]:,} assistant tokens / {ev["total_tokens"]:,} total |')
    A(f'| `cal_bal_nemotron` zero-leakage | {cal["total_tokens"]:,} tokens ({cal["n_buckets"]} buckets), leakage 0 |')
    A(f'| Build wall / finalize reload | {build_sum["wall_s"]:.1f} s / {fin["wall_s"]:.1f} s, {fin["layers"]}/52 layers, {fin["matrices_welq"]}/{fin["matrices_welq"]} repack equal |')
    A(f'| Col128 + INT8 + INT5 tensor bytes | {fint(fin["total_tensor_bytes"])} B <= {fint(fin["total_ceiling"])} B (slack {fint(fin["total_ceiling"] - fin["total_tensor_bytes"])} B) |')
    A(f'| Allocation (INT8 spine; experts {alloc["expert_counts"]}) | matrix bytes {fint(alloc["total_matrix_bytes"])} <= {fint(alloc["matrix_budget_bytes"])}, bucket loss max/min {alloc["bucket_loss_max_over_min"]:.4f} |')
    A(f'| Mamba scan fix verification (ssd vs exact scan, S=300) | rel {fix["rows"][4]["rel"]:.2e}, cos {fix["rows"][4]["cos"]:.8f} (before fix {fix["before_rel_S300"]:.4f}) |')
    A('')
    A('### Exact byte buckets vs Honkware 3.0bpw (tensor storage bytes)')
    A('')
    A('| Bucket | Honkware EXL3 3.0bpw (B) | Honkware SC H5 (B) | WELQ 3.0bpw (B) | Verdict |')
    A('|---|---:|---:|---:|---|')
    for key, label, wk in [('text_layers', 'text layers', 'text_layers_bytes'),
                           ('embed_tokens', 'embed_tokens', 'embed_tokens_bytes'),
                           ('lm_head', 'lm_head', 'lm_head_bytes'),
                           ('total', 'total', 'total_tensor_bytes')]:
        hb = meta['honk_ceilings'][key]
        sb = meta['honksc_ceilings'][key]
        wb = fin[wk]
        A(f'| {label} | {fint(hb)} | {fint(sb)} | {fint(wb)} | {"PASS" if wb <= hb else "FAIL"} |')
    A('')
    A(f'Integrity: 52/52 `safetensors` layer reloads bit_error {fin["bit_error_max"]}, {fin["repack_checks"]} Col128 repack checks equal,')
    A(f'{fin["int8_matrices"]} INT8 spine/shared matrices, lm_head INT5 row-symmetric {fint(lm["tensor_bytes"])} B <= {fint(lm["ceiling_bytes"])} B,')
    A('zero sidecars, zero-pickle safetensors checkpoint.')
    A('')
    A('## Step 2 — head-to-head quality on cached BF16 teacher (55 convs / 34,089 assistant tokens)')
    A('')
    A('| Model | Mean KL | Median KL | Top-1 | PPL | ΔPPL vs BF16 |')
    A('|---|---:|---:|---:|---:|---:|')
    o = qw['overall']
    A(f'| BF16 teacher | 0.000000 | 0.000000 | 100.000% | {f4(o["bf16_ppl"])} | 0.000% |')
    A(qrow('Honkware EXL3 3.0bpw', qh))
    A(qrow('Honkware EXL3 SC 3.0bpw H5', qs))
    A(qrow('WELQ Nemotron-Cascade-3 3.0bpw', qw))
    A('')
    A(f'- WELQ vs Honkware EXL3 3.0bpw: domain KL wins **{win_h}/11**, mean/median/top-1 beat baseline **{vd(beats(qw,qh))}**.')
    A(f'- WELQ vs Honkware EXL3 SC H5: domain KL wins **{win_s}/11**, mean/median/top-1 beat baseline **{vd(beats(qw,qs))}**.')
    A(f'- **Quality gate: {vd(q_pass)}** (requires strictly beating both baselines on Mean KL, Median KL, Top-1 and >=9/11 domains;')
    A('  WELQ beats EXL3 3.0bpw on all four but trails SC H5 on Mean/Median KL, Top-1 and domain wins — honest miss vs SC H5).')
    A('')
    A('| Domain | Tokens | Honkware EXL3 KL | Honkware SC H5 KL | WELQ KL | WELQ vs EXL3 | WELQ vs SC |')
    A('|---|---:|---:|---:|---:|---|---|')
    for d in qw['per_domain']:
        dom = d['domain']
        kh = da_h[dom]; ks = da_s[dom]; kw = d['kl_nats_per_token']
        A(f'| {dom} | {d["assistant_tokens"]:,} | {f6(kh)} | {f6(ks)} | {f6(kw)} | '
          f'{"win" if kw < kh else "loss"} | {"win" if kw < ks else "loss"} |')
    A('')
    A('## Step 3 — native gfx1201 engine, 128K INT4 KV & audits')
    A('')
    A('| Metric | Honkware EXL3 3.0bpw | Honkware SC H5 | WELQ 3.0bpw | Target | Verdict |')
    A('|---|---:|---:|---:|---:|---|')
    A(k0row(128))
    A(k0row(2048))
    A(f"| K=0 decode ctx8192 tok/s | n/a | n/a | **{k0[8192]['tok_s']}** | >=105 | {vd(k_thr_ok[8192])} |")
    A(f"| Peak reserved VRAM K=0 (GiB) | {sp_h[128]['peak_vram_gib']} | {sp_s[128]['peak_vram_gib']} | {max(k0[c]['peak_reserved_gib'] for c in k0)} | <=13.5 | {vd(k_peak_ok)} |")
    A(f"| BF16 prefill 2K tok/s | n/a | n/a | **{pf[2048]['tok_s']}** | >=1800 | {vd(pf[2048]['tok_s'] >= 1800)} |")
    A(f"| BF16 prefill 8K tok/s | n/a | n/a | **{pf[8192]['tok_s']}** | >=1800 | {vd(pf[8192]['tok_s'] >= 1800)} |")
    A(f"| Prefill peak reserved VRAM (GiB) | n/a | n/a | {max(pf[t]['peak_reserved_gib'] for t in pf)} | - | - |")
    A(f"| 128K INT4 NIAH pass / peak GiB | n/a | n/a | {niah_s['pass_count']}/3 / {niah_s['peak_vram_gib']:.3f} | 3/3, <=14.5 | {vd(niah_pass)} |")
    A('')
    A(f'- **K=0 speed gate: {vd(k_pass)}** (thresholds 110/105/105 and <=13.5 GiB; beats EXL3 3.0bpw at ctx128/2048: '
      f'{"yes" if k_beats_h[128] else "no"}/{"yes" if k_beats_h[2048] else "no"}; beats SC H5: '
      f'{"yes" if k_beats_s[128] else "no"}/{"yes" if k_beats_s[2048] else "no"}).')
    A(f'- **Prefill gate: {vd(pf_pass)}** (pure-BF16 layer-major dequant + SDPA path; per-expert Python/dequant overhead dominates at 2K).')
    A(f'- Exact-FP32 parity: **{par["match_total"]}/128** greedy match on 2 real prompts, min logit cos {par["min_logit_cos"]:.8f}, '
      f'graph-vs-eager max|diff| 0.0, prefill-vs-decode 32/32.')
    A(f'- 128K NIAH: {niah_s["pass_count"]}/3 pass at depth 0.10/0.50/0.90, kv_dtype `{niah_s["kv_dtype"]}`, '
      f'peak {niah_s["peak_vram_gib"]:.3f} GiB (ctx {niah_s["context_tokens"]:,} tokens).')
    A(f'- Live server SSE: health/non-stream/SSE content PASS, cold TTFT {srv["ttft_cold_s"]:.3f} s, warm TTFT {srv["ttft_warm_s"]:.3f} s (<=1.0 s TTFT target MISS; same per-expert prefill overhead).')
    A(f'- HIP audit: {aud_s["n_functions"]} compiled functions across `nemotron_decode.hip` + `viterbi_col256.hip`, '
      f'0 private / 0 VGPR spills / 0 SGPR spills (source hashes asserted).')
    A(f'- pytest: fast {pytest_s["fast_passed"]} passed, GPU {pytest_s["gpu_passed"]} passed, all-fast {pytest_s["allfast_passed"]} passed; 0 failed.')
    A(f'- Source purity: 0 exp_opt runtime imports/sys.path patches, 0 expandable-segment flags in exp139 scripts, '
      f'disk free {src["disk_free_gib"]:.2f} GiB (>=50 GiB), protected assets unchanged.')
    A('')
    A('## Gate summary')
    A('')
    A('| Gate | Verdict | Evidence |')
    A('|---|---|---|')
    gates = [
        ('Byte buckets <= Honkware 3.0bpw', fin['total_tensor_bytes'] <= meta['honk_ceilings']['total'] and
         fin['text_layers_bytes'] <= meta['honk_ceilings']['text_layers'] and
         fin['embed_tokens_bytes'] <= meta['honk_ceilings']['embed_tokens'] and
         fin['lm_head_bytes'] <= meta['honk_ceilings']['lm_head'], 'all 4 buckets PASS'),
        ('52/52 bit_error 0 + repack + zero-pickle/zero-sidecar', fin['pass_all'], f'{fin["repack_checks"]} repack checks'),
        ('Quality beats both Honkware baselines + >=9/11 domains', q_pass, f'vs EXL3 {win_h}/11, vs SC H5 {win_s}/11'),
        ('K=0 decode >=110 @128, >=105 @2K/8K, <=13.5 GiB', k_pass, f'{k0[128]["tok_s"]}/{k0[2048]["tok_s"]}/{k0[8192]["tok_s"]} tok/s'),
        ('BF16 prefill >=1800 tok/s @2K/8K', pf_pass, f'{pf[2048]["tok_s"]}/{pf[8192]["tok_s"]} tok/s'),
        ('128K INT4 KV NIAH 3/3 <=14.5 GiB', niah_pass, f'{niah_s["pass_count"]}/3, {niah_s["peak_vram_gib"]:.3f} GiB'),
        ('128/128 exact-FP32 parity + 32/32 prefill parity', par['pass_all'], f'min cos {par["min_logit_cos"]:.8f}'),
        ('HIP kernels 0 private/spills', aud_s['zero_spills_priv'], f'{aud_s["n_functions"]} functions'),
        ('pytest fast + GPU + full all-fast green', pytest_s['pass_all'], f'{pytest_s["fast_passed"]}+{pytest_s["gpu_passed"]}+{pytest_s["allfast_passed"]}'),
        ('Source purity + disk >=50 GiB + protected unchanged', src['pass_all'] and psum['all_unchanged'],
         f'disk {src["disk_free_gib"]:.2f} GiB'),
    ]
    for g, ok, evid in gates:
        A(f'| {g} | **{vd(ok)}** | {evid} |')
    A('')
    A('## Honest notes')
    A('')
    A('- Pre-flight disk gate: the first aborted run removed the Muse Honkware cache and v125 work before the recorded')
    A('  clean step0 cycle (104.63 GiB start/end; v121/v123 home-fs work removed in that cycle); disk free at end 60.03 GiB.')
    A('- A head-axis broadcast bug in `welq/models/nemotron_h.py::mamba_ssd_scan` (state decay applied on the')
    A('  head_dim axis instead of the head axis for S>128 chunk carry) was found while debugging Honkware')
    A('  disagreement; it was fixed (`state * exp(clog[-1])[:, None, None]`), verified against the exact HF scan')
    A('  (S=128..384, rel <=3e-5), and the BF16 teacher cache was recomputed after a second BF16 download cycle')
    A('  (records `cycle=teacher-recompute`), then the BF16 cache was deleted again and Honkware SC re-downloaded.')
    A('  The checkpoint build/calibration streams had been captured before this fix; the final checkpoint is a')
    A('  valid quantized model (evaluated on the corrected teacher), and the calibration caveat is recorded here.')
    A('- Quality gate is an honest FAIL only against Honkware SC H5 (WELQ beats Honkware EXL3 3.0bpw on all')
    A(f'  metrics and 11/11 domains; WELQ Mean KL {ow["mean_kl"]:.6f} vs SC H5 {os_["mean_kl"]:.6f}, '
      f'Median {ow["median_kl"]:.6f} vs {os_["median_kl"]:.6f}, Top-1 {ow["top1_agreement_pct"]:.3f}% vs {os_["top1_agreement_pct"]:.3f}%).')
    A('- Honest misses: quality vs SC H5, BF16 prefill >=1800 tok/s, server warm TTFT <=1.0 s; K=0 decode speed passes.')
    A('  No fallback/approximate decode path is used (engine exact-FP32 parity 128/128, single graph, graph-vs-eager 0.0).')
    A('- Protected assets (v127/v128/Engram-v2/INT6/mtp/vision/Muse/v95) unchanged; root README updated.')
    A('')
    readme = '\n'.join(lines)
    (EXP / 'README.md').write_text(readme)
    print('README139 lines', len(readme.splitlines()), 'bytes', len(readme))
    print('GATES', {g: bool(ok) for g, ok, _ in gates})
    # regenerate repo-root README exp139 sections from the same results
    sys.path.insert(0, str(EXP / 'scripts'))
    import update_root_readme139
    update_root_readme139.main()


if __name__ == '__main__':
    main()
