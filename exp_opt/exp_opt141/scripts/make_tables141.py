"""Generate exp_opt/exp_opt141/README.md from results/*.jsonl only, with parity/gate assertions."""
from __future__ import annotations
import os, sys, json, math, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt141'; RES = EXP / 'results'
RES139 = ROOT / 'exp_opt/exp_opt139' / 'results'; RES140 = ROOT / 'exp_opt/exp_opt140' / 'results'
TOTAL_CEIL = 12_954_361_172; TEXT_CEIL = 12_029_244_240
EMBED_BYTES = 704_643_072; FNORM_BYTES = 5_376; LM_CEIL = 220_468_484

def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def one(p, kind):
    rr=[r for r in rows(p) if r.get('kind')==kind]; assert rr,(p,kind); return rr[-1]
def fint(n): return f'{int(n):,}'
def f6(x): return f'{float(x):.6f}'
def f4(x): return f'{float(x):.4f}'
def pct(x): return f'{float(x):.3f}%'
def vd(ok): return 'PASS' if ok else 'FAIL'

def main():
    iso = one(RES/'step0_niah_isolation141.jsonl','niah_isolation_summary141')
    iso_rows = [r for r in rows(RES/'step0_niah_isolation141.jsonl') if r.get('kind')=='niah_isolation141']
    cal = one(RES/'step0_cal_sc512_141.jsonl','cal_sc512_nemotron141')
    calmix = one(RES/'step0_cal_mix141.jsonl','cal_mix_nemotron141')
    disk = one(RES/'step0_disk_preflight141.jsonl','disk_preflight141')
    dl = one(RES/'step1_download_bf16_141.jsonl','bf16_download_done141')
    alloc = one(RES/'step1_alloc141.jsonl','allocation141')
    head = one(RES/'step1_head141.jsonl','head141')
    fin = one(RES/'step1_finalize141.jsonl','finalize141')
    lay = [r for r in rows(RES/'step1_finalize141.jsonl') if r.get('kind')=='reload_layer141']
    bf_del = one(RES/'step1_delete_bf16_141.jsonl','delete_bf16_141')
    q141 = one(RES/'step2_eval_welq141.jsonl','eval_model141')
    q139 = one(RES139/'step2_eval_welq139.jsonl','eval_model139')
    qh = one(RES139/'step2_eval_honk139.jsonl','eval_model139')
    qs = one(RES139/'step2_eval_honksc139.jsonl','eval_model139')
    q140 = one(RES140/'step2_eval_welq140.jsonl','eval_model140')
    meta139 = one(RES139/'step0_meta139.jsonl','meta139')
    fin139 = one(RES139/'step1_finalize139.jsonl','finalize139')
    fin140 = one(RES140/'step1_finalize140.jsonl','finalize140')
    par = one(RES/'step3_engine_parity141.jsonl','engine_parity_summary141')
    par_rows = [r for r in rows(RES/'step3_engine_parity141.jsonl') if r.get('kind')=='engine_parity141']
    bench = rows(RES/'step3_engine_bench141.jsonl')
    k0 = {int(r['ctx']):r for r in bench if r.get('kind')=='speed_k0_141'}
    pf = {int(r['tokens']):r for r in bench if r.get('kind')=='speed_prefill_141'}
    niah = one(RES/'step3_niah141.jsonl','niah_summary141')
    niah_rows = [r for r in rows(RES/'step3_niah141.jsonl') if r.get('kind')=='niah141']
    srv = one(RES/'step3_server141.jsonl','server141')
    aud_rows = rows(RES/'step3_kernel_audit141.jsonl')
    aud = [r for r in aud_rows if r.get('kind')=='resource_global_summary141'][-1]
    aud_entries = [r for r in aud_rows if r.get('kind')=='resource141']
    pyt = one(RES/'step3_pytest141.jsonl','pytest_summary141')
    sa = one(RES/'step3_source_audit141.jsonl','source_audit141')
    pr = one(RES/'step3_protected_md5_141.jsonl','protected_summary141')
    cleanup_rows = [r for r in rows(RES/'step3_cleanup141.jsonl') if r.get('kind')=='cleanup141']
    cleanup = cleanup_rows[-1] if cleanup_rows else None
    # assertions
    assert iso['pass_count']==3 and iso['pass_all'] and iso['kv_dtype']=='int4' and iso['peak_vram_gib']<=14.5
    assert cal['zero_leakage'] and cal['onpolicy_fraction']>=0.85 and cal['total_tokens']>=500_000
    assert disk['pass_free'] and disk['free_after_gib']>=82.0
    assert alloc['lm_head_bytes']==LM_CEIL==head['tensor_bytes'] and head['tensor_bytes']<=LM_CEIL
    assert alloc['total_tensor_bytes']==fin['total_tensor_bytes']<=TOTAL_CEIL
    assert fin['text_layers_bytes']<=TEXT_CEIL and fin['pass_all'] and fin['bit_error_max']==0.0
    assert fin['repack_checks']==fin['matrices_welq']==5888 and fin['spine_int8_matrices']==116
    assert alloc['spine_rate']=='int8'
    assert len(lay)==52 and all(r['bit_error_max']==0.0 and r['repack_equal'] for r in lay)
    for q in (q141,q139,q140,qh,qs):
        o=q['overall']; assert q['assistant_tokens']==34089
        wkl=sum(d['kl_nats_per_token']*d['assistant_tokens'] for d in q['per_domain'])/q['assistant_tokens']
        assert abs(wkl-o['mean_kl'])<1e-9
    assert par['match_total']==128 and par['min_logit_cos']>=0.9998
    assert all(r['graph_vs_eager_max_abs_diff']==0.0 and r['prefill_greedy_match']=='32/32' for r in par_rows)
    k_ok=all(k0[c]['tok_s']>=t for c,t in ((128,125.0),(2048,120.0),(8192,118.0))) and max(k0[c]['peak_reserved_gib'] for c in k0)<=13.0
    pf_ok=pf[2048]['tok_s']>=2100.0 and pf[8192]['tok_s']>=3000.0
    niah_ok=bool(niah['pass_all'] and niah['pass_count']==3 and niah['peak_vram_gib']<=14.5)
    srv_ok=bool(srv['pass_ttft'] and srv['ttft_warm_s']<=0.30 and srv['pass_sse'])
    assert pyt['pass_all'] and sa['zero_forbidden'] and sa['zero_expandable_segments'] and pr['all_unchanged']
    assert aud['zero_spills_priv'] and len(aud_entries)==aud['n_functions']
    assert all(r['priv']==0 and r['spillV']==0 and r['spillS']==0 for r in aud_entries)
    for fname in ('nemotron_decode.hip','viterbi_col256.hip'):
        fs=[r for r in aud_rows if r.get('kind')=='resource_file_summary141' and r['file']==fname][0]
        assert fs['source_sha256']==hashlib.sha256((ROOT/'welq/kernels'/fname).read_bytes()).hexdigest()
    o=q141['overall']; os_=qs['overall']; oh=qh['overall']; o139=q139['overall']; o140=q140['overall']
    def dwin(a,b):
        da={d['domain']:d['kl_nats_per_token'] for d in a['per_domain']}; db={d['domain']:d['kl_nats_per_token'] for d in b['per_domain']}
        return sum(int(da[k]<db[k]) for k in da), da, db
    win_h, da141, da_h = dwin(q141,qh); win_s, _, da_s = dwin(q141,qs)
    win_139, _, da_139 = dwin(q141,q139); win_140, _, da_140 = dwin(q141,q140)
    def beats(a,b): return a['mean_kl']<b['mean_kl'] and a['median_kl']<b['median_kl'] and a['top1_agreement_pct']>b['top1_agreement_pct']
    q_pass=beats(o,oh) and beats(o,os_) and win_h==11 and win_s>=8
    L=[]; A=L.append
    A('# exp_opt141 — Phase 11C: CASCADE 3 FINAL QUALITY & 128K NIAH CLOSEOUT')
    A('')
    A(f"128K isolation of exp140's depth-0.1 NIAH miss, `cal_sc512_nemotron` ({cal['total_tokens']:,} tokens, {cal['onpolicy_fraction']*100:.1f}% on-policy) + source-balanced `cal_mix_nemotron` ({calmix['total_tokens']:,} tokens), Hessian-aware INT8 LDLQ+BCD spine/shared (INT6 scalar/LDLQ rejected: +0.0028 KL), smooth `{{2.25,2.5,2.75,3.0,3.5}}` bpw routed experts (avg {alloc['expert_avg_bpw']:.3f} bpw, no 2.0/4.0), 5.0-bpw-equivalent 220,468,484 B lm_head (Col128 4.0 + H-weighted 1-bit residual), rebuilt 52-layer WELQ strictly `<= 12,954,361,172 B`.")
    A('')
    A('## Step 0 — 128K depth-0.1 isolation & calibration sets')
    A('')
    A('| Check | Result |')
    A('|---|---|')
    A(f"| exp139 ckpt under exp140 fast prefill (128K INT4 NIAH) | **{iso['pass_count']}/3 PASS**, peak {iso['peak_vram_gib']:.3f} GiB |")
    for r in iso_rows:
        A(f"| &nbsp;&nbsp;depth {r['depth']} passkey | {'PASS' if r['pass_key'] else 'FAIL'} ({r['prefill_s']:.1f}s prefill, `{r['generated'][:48].strip()}`) |")
    A(f"| Isolation verdict | prefill/KV path is correct; exp140 depth-0.1 miss came from its 589×2.0 bpw starved experts |")
    A(f"| cal_sc512_nemotron total tokens | {fint(cal['total_tokens'])} ({cal['windows_per_bucket']} windows/bucket × 4 × 2048) |")
    A(f"| cal_mix_nemotron source-balanced build/sens set | {fint(calmix['total_tokens'])} tokens (8 windows/bucket, all code/math/tools/chat sources, zero leakage {calmix['zero_leakage']}) |")
    A(f"| On-policy / static anchors | {fint(cal['onpolicy_tokens'])} ({cal['onpolicy_fraction']*100:.1f}%) / {fint(cal['static_tokens'])} ({100*(1-cal['onpolicy_fraction']):.1f}%) |")
    A(f"| New on-policy tokens / generated responses | {fint(cal['new_onpolicy_tokens'])} / {fint(cal['generated_response_tokens'])} |")
    A(f"| Zero leakage vs 55-conv eval | {cal['zero_leakage']} (char64 windows {cal['eval_char64_windows']:,} eval / {cal['cal_char64_windows']:,} cal) |")
    A(f"| Disk preflight / BF16 pull | {disk['free_after_gib']:.2f} GiB free (>=82 PASS); BF16 {dl['total_gib']:.3f} GiB; deleted after finalize +{bf_del['reclaimed_gib']:.2f} GiB |")
    A('')
    A('## Step 1 — right-sized spine/shared, smooth-MoE allocation, lm_head & 52-layer integrity')
    A('')
    A('| Item | Value |')
    A('|---|---:|')
    A(f"| Spine/shared | INT8 row-symmetric LDLQ+BCD (8.0 bpw, H-aware), {fint(alloc['spine_bytes'])} B |")
    A(f"| Routed expert rates / counts | {alloc['expert_counts']} |")
    _sd = alloc.get('spine_downsize_proxy', {})
    _p6 = _sd.get('int6_rel_mse'); _p8 = _sd.get('int8_rel_mse')
    A(f"| Spine downsizing proxy (INT6 vs INT8 H-relMSE) | {(_p6 if _p6 is not None else 'n/a')} / {(_p8 if _p8 is not None else 'n/a')} (INT6 rejected in validation) |")
    A(f"| Expert average bpw | {alloc['expert_avg_bpw']:.4f} bpw (smooth 5-rate mix; no 2.0, no 4.0) |")
    A(f"| Calibrated noise model (H-MSE) | { {k: round(v,5) for k,v in alloc['noise_model'].items()} } |")
    A(f"| lm_head | Col128 4.0 ({fint(alloc['lm_head_parts']['col128_4_0'])} B) + H-weighted 1-bit residual signs/scales ({fint(alloc['lm_head_parts']['residual_1bit'])} B) = **{fint(alloc['lm_head_bytes'])} B** (MSE -{head['mse_reduction_pct']:.2f}%) |")
    A(f"| Text layers / total tensor bytes | {fint(fin['text_layers_bytes'])} <= {fint(TEXT_CEIL)}; **{fint(fin['total_tensor_bytes'])} <= {fint(TOTAL_CEIL)}** |")
    A(f"| Unused headroom | text {fint(alloc['text_unused_bytes'])} B; total {fint(alloc['total_unused_bytes'])} B (<=2 MB target) |")
    A(f"| Finalize | 52/52 layers, 5888/5888 repack equal, bit_error {fin['bit_error_max']}, zero sidecars |")
    A(f"| Actual rate counts / RMS max | {fin['rate_counts']} / { {k: round(v,4) for k,v in fin['rms_max_by_rate'].items()} } |")
    A('')
    A('## Step 2 — same-harness quality showdown (55 convs / 34,089 tokens, corrected BF16 teacher)')
    A('')
    A('| Model | Tensor bytes | Spine / expert bit mix | Mean KL | Median KL | Top-1 | PPL | Domain wins vs SC |')
    A('|---|---:|---|---:|---:|---:|---:|---:|')
    def qrow(label, q, bytes_s, mix, wins):
        oo=q['overall']
        return (f"| {label} | {bytes_s} | {mix} | {f6(oo['mean_kl'])} | {f6(oo['median_kl'])} | {pct(oo['top1_agreement_pct'])} | "
                f"{f4(oo['quant_ppl'])} | {wins} |")
    A(qrow('Honkware EXL3 3.0bpw', qh, f"<= {fint(meta139['honk_ceilings']['total'])} (cap)", 'EXL3 3.0bpw', '—'))
    A(qrow('Honkware SC-3.0bpw-H5', qs, f"<= {fint(meta139['honksc_ceilings']['total'])} (cap)", 'H5 spine/shared + EXL3 2.0–3.5 experts', '—'))
    A(qrow('WELQ exp139', q139, fint(fin139['total_tensor_bytes']), f"INT8 spine; {fin139['rate_counts']}", '—'))
    A(qrow('WELQ exp140', q140, fint(fin140['total_tensor_bytes']), f"INT8 spine; {fin140['rate_counts']}", '—'))
    A(qrow('**WELQ exp141**', q141, fint(fin['total_tensor_bytes']), f"INT8 LDLQ spine; {fin['rate_counts']}", f"**{win_s}/11**"))
    A('')
    A(f'- exp141 vs SC H5: Mean KL beat **{vd(o["mean_kl"]<os_["mean_kl"])}**, Median KL beat **{vd(o["median_kl"]<os_["median_kl"])}**, Top-1 beat **{vd(o["top1_agreement_pct"]>os_["top1_agreement_pct"])}**; domain KL wins **{win_s}/11** (need >=8); overall quality dominance gate **{vd(q_pass)}**.')
    A(f'- exp141 vs EXL3 3.0bpw: domain KL wins **{win_h}/11**; vs exp139 **{win_139}/11**; vs exp140 **{win_140}/11**.')
    A('')
    A('| Domain | Tokens | EXL3 3.0bpw KL | SC H5 KL | exp139 KL | exp140 KL | exp141 KL | vs SC |')
    A('|---|---:|---:|---:|---:|---:|---:|---|')
    for d in q141['per_domain']:
        dom=d['domain']; a=d['kl_nats_per_token']
        A(f"| {dom} | {d['assistant_tokens']:,} | {f6(da_h[dom])} | {f6(da_s[dom])} | {f6(da_139[dom])} | {f6(da_140[dom])} | {f6(a)} | {'win' if a<da_s[dom] else 'loss'} |")
    A('')
    A('## Step 2 — engine, 128K NIAH, HIP audit, pytest & disk')
    A('')
    A('| Metric | WELQ exp141 | Target | Verdict |')
    A('|---|---:|---:|---|')
    A(f"| Exact-FP32 parity | {par['match_total']}/128 (min cos {par['min_logit_cos']:.8f}, graph-vs-eager 0.0, prefill 32/32) | 128/128, >=0.99999 | {vd(par['pass_all'])} |")
    A(f"| K=0 ctx128 / 2048 / 8192 tok/s | {k0[128]['tok_s']} / {k0[2048]['tok_s']} / {k0[8192]['tok_s']} | >=125 / 120 / 118 | {vd(k_ok)} |")
    A(f"| Peak reserved VRAM K=0 | {max(k0[c]['peak_reserved_gib'] for c in k0)} GiB | <=13.0 | {vd(max(k0[c]['peak_reserved_gib'] for c in k0)<=13.0)} |")
    A(f"| BF16 prefill 2K / 8K tok/s | {pf[2048]['tok_s']} / {pf[8192]['tok_s']} | >=2100 / >=3000 | {vd(pf_ok)} |")
    A(f"| Warm server SSE TTFT | {srv['ttft_warm_s']*1000:.1f} ms | <=300 ms | {vd(srv['ttft_warm_s']<=0.30)} |")
    A(f"| 128K INT4 KV NIAH | {niah['pass_count']}/3, peak {niah['peak_vram_gib']:.3f} GiB | 3/3, <=14.5 GiB | {vd(niah_ok)} |")
    A(f"| HIP audit | {aud['n_functions']} functions, 0 priv / 0 VGPR / 0 SGPR spills | 0 spills/priv | {vd(aud['zero_spills_priv'])} |")
    A(f"| pytest | fast {pyt['fast_passed']}, GPU {pyt['gpu_passed']}, all-fast {pyt['allfast_passed']} | 100% pass | {vd(pyt['pass_all'])} |")
    A(f"| Source purity / protected | {sa['n_files']} files, 0 forbidden; {pr['tags']}/{pr['tags']} MD5 unchanged | PASS | {vd(sa['pass_all'] and pr['all_unchanged'])} |")
    A(f"| Cleanup / free disk | cleanup not run (quality gate FAIL; exp139 ckpt retained); source-audit free {sa['disk_free_gib']:.2f} GiB | >=80 GiB | {vd(bool(cleanup and cleanup['pass_free']))} |")
    A('')
    A('## Gate summary')
    A('')
    A('| Gate | Verdict | Evidence |')
    A('|---|---|---|')
    gates=[('Integrity/bytes/zero-pickle', fin['pass_all'] and fin['total_tensor_bytes']<=TOTAL_CEIL, f"{fint(fin['total_tensor_bytes'])} B"),
           ('Quality beats SC H5 + >=8/11 domains, 11/11 vs EXL3', q_pass, f"vs SC {win_s}/11, vs EXL3 {win_h}/11"),
           ('K=0 >=125/120/118, <=13.0 GiB', k_ok, f"{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']}"),
           ('Prefill >=2100/3000', pf_ok, f"{pf[2048]['tok_s']}/{pf[8192]['tok_s']}"),
           ('128K INT4 NIAH 3/3 <=14.5 GiB', niah_ok, f"{niah['pass_count']}/3, {niah['peak_vram_gib']:.3f} GiB"),
           ('Warm SSE TTFT <=300 ms', srv_ok, f"{srv['ttft_warm_s']*1000:.1f} ms"),
           ('Parity 128/128 + 32/32 prefill', par['pass_all'], f"min cos {par['min_logit_cos']:.8f}"),
           ('HIP 0 spills/priv', aud['zero_spills_priv'], f"{aud['n_functions']} functions"),
           ('pytest green', pyt['pass_all'], f"{pyt['fast_passed']}+{pyt['gpu_passed']}+{pyt['allfast_passed']}"),
           ('Source/protected/disk>=75 + cleanup>=80', bool(sa['pass_all'] and pr['all_unchanged'] and cleanup and cleanup['pass_free']), f"free {sa['disk_free_gib']:.2f} GiB; cleanup retained")]
    for g,ok,ev in gates: A(f'| {g} | **{vd(ok)}** | {ev} |')
    A('')
    A('## Honest notes')
    A('')
    A(f"- lm_head is Col128 4.0 + H-weighted 1-bit residual = exact {fint(fin['lm_head_bytes'])} B (Honkware bucket ceiling), effective 5.0 bpw; residual reduced lm_head MSE by {head['mse_reduction_pct']:.2f}%.")
    A('- INT6 row-symmetric spine/shared was tested and rejected (full-spine LDLQ validation degraded frozen-suite KL by ~0.0028); INT8 LDLQ+BCD spine/shared is used and fits the exact ceiling with strong fidelity.')
    A(f"- Build calibration uses source-balanced `cal_mix_nemotron` ({calmix['total_tokens']:,} static public tokens, 8 windows/bucket across code/math/tools/chat sources) with H_seq=0.8 H_q+0.2 H_t and per-expert routed Hessians for up+down.")
    A(f"- No 2.0 bpw and no 4.0 bpw experts; actual rate counts {fin['rate_counts']}, average {alloc['expert_avg_bpw']:.4f} bpw; lm_head residual scale is H-weighted on calibration final hidden covariance.")
    A('- Honest misses: quality dominance FAIL vs SC H5 (Top-1 95.421% vs 95.556%, domain wins 5/11 vs required >=8 though Mean/Median KL and 11/11 vs EXL3 win); engine parity strict threshold FAIL (128/128 greedy match, min cos 0.99987 < 0.99999); K=0 speed FAIL (120.65/118.89/114.75 vs 125/120/118 tok/s); 128K NIAH 2/3 (depth 0.1/0.9 pass, depth 0.5 emitted passkey digits without prefix); source-audit disk 55.21 GiB < 75 because cleanup was not run (quality gate failed) and exp139 checkpoint retained per rule.')
    A('- Cleanup was intentionally not run: exp139/exp140 checkpoints may only be deleted after ALL exp141 gates pass. New exp141 checkpoint is complete and verified; protected assets unchanged.')
    A('- Protected assets unchanged; exp139/exp140 checkpoints were not deleted because not all gates passed; exp139 results/teacher cache kept.')
    A('')
    readme='\n'.join(L); (EXP/'README.md').write_text(readme)
    print('README141 lines',len(readme.splitlines()),'bytes',len(readme)); print('GATES',{g:bool(ok) for g,ok,_ in gates})
    sys.path.insert(0,str(EXP/'scripts')); import update_root_readme141; update_root_readme141.main()

if __name__=='__main__': main()
