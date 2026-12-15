"""exp112 tables: generated programmatically ONLY from exp_opt112/results/*.jsonl with assertions."""
import json, statistics, math
from math import comb
from pathlib import Path
from collections import defaultdict
RES = Path('../exp_opt112/results')
def load(n):
    p = RES / n
    return [json.loads(l) for l in open(p) if l.strip()]
# ---- load all jsonl sources ----
swap = load('swap_audit112.jsonl')
hq = load('hq_capture112.jsonl')
pq = load('patch_quant112.jsonl')
pe = load('patch_eval112.jsonl')
lock = load('lock112.jsonl')
asm = load('assembly112.jsonl')
vk = load('verify_kernel112.jsonl')
bench = load('bench112.jsonl')
zero = load('zeroshot112.jsonl')
audit = load('audit112.jsonl')
ker = load('kernels112.jsonl')
lmq = load('lmhead_quality112.jsonl')
par = load('parity112.jsonl')
eng = load('engine112.jsonl')
identity = load('identity112.jsonl')
out = []

# ---------------- A.1 swap audit ----------------
out.append('### A.1 — LAMBADA-OOD3 swap audit: model_v111 -> model_v95 (20x1024 paired)')
out.append('')
sw = [r for r in swap if r.get('kind') == 'swap']
assert len(sw) == 12, len(sw)
base = [r for r in sw if r['subset_type'] == 'base']
assert len(base) == 1 and base[0]['subset'] == 'model_v111'
fams = [r for r in sw if r['subset_type'] == 'family']
bands = [r for r in sw if r['subset_type'] == 'band']
assert len(fams) == 7 and len(bands) == 4, (len(fams), len(bands))
assert {r['subset'] for r in fams} == {'q', 'k', 'v', 'o', 'gate', 'up', 'down'}
assert {r['subset'] for r in bands} == {'L0-5', 'L6-11', 'L12-23', 'L24-35'}
out.append('| subset | donor | n_matrices | PPL | KLD (nats/tok) | ΔPPL vs v111 | ΔKLD vs v111 | n_tokens |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for r in sw:
    name = r['subset'] if r['subset_type'] == 'base' else f"{r['subset_type']}:{r['subset']}"
    out.append(f"| {name} | {r['donor']} | {r['n_matrices']} | {r['ppl']:.3f} | {r['kld']:.5f} | {r['delta_ppl_vs_v111']:+.4f} | {r['delta_kld_vs_v111']:+.5f} | {r['n_tokens']} |")
out.append(f"- Audit read: family swaps show v/gate/up/k/o swaps toward v95 improve KLD (largest gate {[r for r in fams if r['subset']=='gate'][0]['delta_kld_vs_v111']:+.5f}); q/down swaps worsen it. Band swaps show L12-23 and L24-35 carry the OOD3 gain; L0-5 worsens. Flagged A.2 candidate S2 = gate_proj L12-35 (24 matrices).")
out.append('')

# ---------------- A.2 H_q capture + patches ----------------
out.append('### A.2 — propagated H_q capture (TriMix cal256, zero LAMBADA) + surgical patches (P4a B16 mult1.08 Bld1)')
out.append('')
assert len(hq) >= 1
hc = hq[-1]
assert hc['kind'] == 'capture' and hc['n_windows'] == 256 and hc['ntok'] == 262144 and hc['targets'] == 36
out.append(f"- H_q capture: {hc['n_windows']} TriMix cal256 windows ({hc['ntok']} tokens; 128 C4-train + 64 FineWeb-Edu + 64 WT2-train, zero LAMBADA) propagated through model_v111; {hc['targets']} output grams; wall {hc['wall_s']} s. Source: {hc['source']}.")
assert len(pq) == 48, len(pq)
assert all(r.get('kind') == 'patch_matrix' and r['bit_error'] == 0.0 for r in pq)
byp = defaultdict(list)
for r in pq:
    key = r['key']; layer = int(key.split('.')[2])
    if ('self_attn.v_proj' in key and 6 <= layer <= 11) or ('mlp.up_proj' in key and 6 <= layer <= 23): pn = 'S1_Dbest24'
    elif 'mlp.gate_proj' in key and 12 <= layer <= 35: pn = 'S2_flagged24'
    else: raise AssertionError(key)
    byp[pn].append(r)
assert set(byp) == {'S1_Dbest24', 'S2_flagged24'} and all(len(v) == 24 for v in byp.values())
out.append('')
out.append('| patch subset | n | modules | mean RMS % | max RMS % | mean solve s | max bit_error |')
out.append('|---|---:|---|---:|---:|---:|---:|')
comp = {'S1_Dbest24': 'v L6-11 p0.75 + up L6-23 p0.75', 'S2_flagged24': 'gate L12-35 p0.75'}
for pn in ['S1_Dbest24', 'S2_flagged24']:
    rs = byp[pn]
    out.append(f"| {pn} | {len(rs)} | {comp[pn]} | {statistics.mean(r['rms'] for r in rs)*100:.2f} | {max(r['rms'] for r in rs)*100:.2f} | {statistics.mean(r['solve_s'] for r in rs):.1f} | {max(r['bit_error'] for r in rs):.1e} |")
assert len(pe) == 12, len(pe)
pemap = {(r['patch'], r['bench']): r for r in pe}
patches = ['base_v111', 'S1_Dbest24', 'S2_flagged24', 'S3_combo48']
for pn in patches:
    for bn in ['WT2', 'C4', 'OOD3']:
        assert (pn, bn) in pemap, (pn, bn)
out.append('')
out.append('| patch | WT2 PPL/KLD | C4 PPL/KLD | OOD3 PPL/KLD | mean PPL | mean KLD | wins vs EXL3 (PPL+KLD) |')
out.append('|---|---|---|---|---:|---:|---:|')
ex = {'WT2': (12.1002, 0.31168), 'C4': (18.0344, 0.22538), 'OOD3': (31.3607, 0.23818)}
computed_summary = {}
for pn in patches:
    vals = []
    for bn in ['WT2', 'C4', 'OOD3']:
        r = pemap[(pn, bn)]
        vals.append(f"{r['ppl']:.4f}/{r['kld']:.5f}")
    mp = statistics.mean(pemap[(pn, bn)]['ppl'] for bn in ['WT2', 'C4', 'OOD3'])
    mk = statistics.mean(pemap[(pn, bn)]['kld'] for bn in ['WT2', 'C4', 'OOD3'])
    wp = sum(pemap[(pn, bn)]['ppl'] < ex[bn][0] for bn in ['WT2', 'C4', 'OOD3'])
    wk = sum(pemap[(pn, bn)]['kld'] < ex[bn][1] for bn in ['WT2', 'C4', 'OOD3'])
    computed_summary[pn] = (round(mp, 4), round(mk, 6), wp, wk)
    out.append(f"| {pn} | {vals[0]} | {vals[1]} | {vals[2]} | {mp:.4f} | {mk:.5f} | {wp}+{wk}={wp+wk}/6 |")
# lock assertions
ps = {r['patch']: r for r in lock if r.get('kind') == 'patch_summary'}
assert set(ps) == set(patches)
for pn in patches:
    mp, mk, wp, wk = computed_summary[pn]
    r = ps[pn]
    assert abs(r['mean_ppl'] - mp) < 1e-4 and abs(r['mean_kld'] - mk) < 5e-6, (pn, r, computed_summary[pn])
    assert r['ppl_wins_vs_exl3'] == wp and r['kld_wins_vs_exl3'] == wk
lockrow = [r for r in lock if r.get('kind') == 'lock_decision'][-1]
winners = [pn for pn in patches if pn != 'base_v111' and computed_summary[pn][0] < 20.498 and computed_summary[pn][1] < 0.25842 and computed_summary[pn][2] + computed_summary[pn][3] >= 5]
assert winners == [] and lockrow['adopt_patch'] is None and lockrow['clean_keep_v111'] is True
out.append(f"- A.3 gate (mean KLD < 0.25842, mean PPL < 20.498, >=5/6 wins): NO candidate patch passes; winner set empty. Per decision: **clean keep v111**, no patch adopted (`work/welq_col256_v112.pt` byte-identical to v111). Best candidate {lockrow['best_candidate']} still has mean KLD {lockrow['best_candidate_mean_kld']:.5f} (>0.25842) and {lockrow['best_candidate_wins']}/6 wins. Honest: surgical H_q patch did not flip the KLD gate.")
out.append('')

# ---------------- A.3 assembly + kernel parity ----------------
out.append('### A.3 — locked v112 reload-from-disk + strict assembly + kernel parity')
out.append('')
assert len(asm) == 252, len(asm)
assert all(r['shape_ok'] is True for r in asm)
assert all(r['bit_error'] == 0.0 for r in asm)
assert all(r['words_repack_equal'] is True and r['container_pack_equal'] is True for r in asm)
maxdev = max(r['rms_dev'] for r in asm)
assert maxdev < 1e-4, maxdev
assert all(r['rms_dev'] < 1e-4 for r in asm)
assert sum(r['rms_jsonl'] > 0.35 for r in asm) == 0
assert sum(r['rms_jsonl'] > 0.335 for r in asm) == 0
def fam_of(key):
    return key.split('.')[-1].replace('_proj', '')
byf = defaultdict(list)
for r in asm:
    byf[fam_of(r['key'])].append(r)
assert len(byf) == 7 and all(len(v) == 36 for v in byf.values())
assert len(identity) == 1
idr = identity[0]
assert idr['kind'] == 'checkpoint_identity' and idr['v112_equals_v111'] is True and idr['v95_unchanged'] is True
out.append(f"- Checkpoint identity: v112 md5 `{idr['v112_md5']}` == v111 md5 `{idr['v111_md5']}` (clean keep, no patch); v95 md5 `{idr['v95_md5']}` unchanged.")
out.append(f"- Reload strictness: 252/252 matrices, all shape_ok, all words_repack_equal, all container_pack_equal; max |RMS_decoded - RMS_jsonl| = {maxdev:.2e} (<1e-4); max bit_error = {max(r['bit_error'] for r in asm):.1e}; 0/252 >33.5% and 0/252 >35% RMS.")
out.append(f"- Overall RMS vs teacher: mean {statistics.mean(r['rms_jsonl'] for r in asm)*100:.2f}%, max {max(r['rms_jsonl'] for r in asm)*100:.2f}% (v95 mean/max {statistics.mean(r['rms_v95'] for r in asm)*100:.2f}%/{max(r['rms_v95'] for r in asm)*100:.2f}%, EXL3 {statistics.mean(r['rms_exl3'] for r in asm)*100:.2f}%/{max(r['rms_exl3'] for r in asm)*100:.2f}%).")
out.append('')
out.append('| family | n | mean RMS % | max RMS % | mean RMS % v95 | mean RMS % exl3 | max bit_error | shape_ok | words repack | container pack |')
out.append('|---|---:|---:|---:|---:|---:|---:|---|---|---|')
for fam in sorted(byf):
    rs = byf[fam]
    out.append(f"| {fam} | {len(rs)} | {statistics.mean(r['rms_jsonl'] for r in rs)*100:.2f} | {max(r['rms_jsonl'] for r in rs)*100:.2f} | {statistics.mean(r['rms_v95'] for r in rs)*100:.2f} | {statistics.mean(r['rms_exl3'] for r in rs)*100:.2f} | {max(r['bit_error'] for r in rs):.1e} | {all(r['shape_ok'] for r in rs)} | {all(r['words_repack_equal'] for r in rs)} | {all(r['container_pack_equal'] for r in rs)} |")
out.append('')
assert len(vk) == 2
for r in vk:
    assert r['kind'] == 'kernel_parity' and r['pass_cos'] and r['pass_rel']
    out.append(f"- Direct Par-v5 engine-kernel parity {r['key']} {r['shape']}: cos={r['cos']:.9f}, rel_L2={r['rel_L2']:.2e}, maxdiff={r['maxdiff']:.2e} (cos>=0.999999 PASS, rel<=1e-5 PASS).")
out.append('')

# ---------------- A.3 quality fresh v112 + siblings ----------------
out.append('### A.3 quality — fresh reloaded model_v112 3-domain PPL/KLD (paired 20x1024; sibling rows source-labelled from exp111)')
out.append('')
bmap = {(r['bench'], r['model']): r for r in bench}
models = ['teacher_bf16', 'welq_v112', 'welq_v111', 'welq_v95', 'stock_exl3']
for bn in ['WT2', 'C4', 'OOD3']:
    for m in models:
        assert (bn, m) in bmap, (bn, m)
for bn in ['WT2', 'C4', 'OOD3']:
    assert abs(bmap[(bn, 'welq_v112')]['ppl'] - bmap[(bn, 'welq_v111')]['ppl']) < 1e-3
    assert abs(bmap[(bn, 'welq_v112')]['kld'] - bmap[(bn, 'welq_v111')]['kld']) < 1e-5
out.append('| bench | model | PPL | KLD (nats/tok) | n_tokens | source |')
out.append('|---|---|---:|---:|---:|---|')
for bn in ['WT2', 'C4', 'OOD3']:
    for m in models:
        r = bmap[(bn, m)]
        out.append(f"| {bn} | {m} | {r['ppl']:.4f} | {r['kld']:.5f} | {r['n_tokens']} | {r.get('source', 'exp_opt112 fresh')} |")
mp = {m: statistics.mean(bmap[(bn, m)]['ppl'] for bn in ['WT2', 'C4', 'OOD3']) for m in models}
mk = {m: statistics.mean(bmap[(bn, m)]['kld'] for bn in ['WT2', 'C4', 'OOD3']) for m in models}
out.append('| 3-domain MEAN | ' + ' | '.join(f"{m}: PPL {mp[m]:.4f} / KLD {mk[m]:.5f}" for m in models) + ' |')
wp_e = sum(1 for bn in ['WT2', 'C4', 'OOD3'] if bmap[(bn, 'welq_v112')]['ppl'] < bmap[(bn, 'stock_exl3')]['ppl'])
wk_e = sum(1 for bn in ['WT2', 'C4', 'OOD3'] if bmap[(bn, 'welq_v112')]['kld'] < bmap[(bn, 'stock_exl3')]['kld'])
wp_95 = sum(1 for bn in ['WT2', 'C4', 'OOD3'] if bmap[(bn, 'welq_v112')]['ppl'] < bmap[(bn, 'welq_v95')]['ppl'])
wk_95 = sum(1 for bn in ['WT2', 'C4', 'OOD3'] if bmap[(bn, 'welq_v112')]['kld'] < bmap[(bn, 'welq_v95')]['kld'])
out.append(f"- Wins vs Stock EXL3: PPL {wp_e}/3, KLD {wk_e}/3 (total {wp_e+wk_e}/6; target >=5/6). vs v95: PPL {wp_95}/3, KLD {wk_95}/3 ({wp_95+wk_95}/6). 3-domain mean: v112 {'beats' if mp['welq_v112'] < mp['stock_exl3'] and mk['welq_v112'] < mk['stock_exl3'] else 'does NOT beat'} Stock EXL3 on both mean PPL and mean KLD (mean KLD {mk['welq_v112']:.5f} vs 0.25842 gate).")
out.append('')

def mcnemar(c1, c2):
    b = sum(1 for a, bb in zip(c1, c2) if a == 1 and bb == 0)
    c = sum(1 for a, bb in zip(c1, c2) if a == 0 and bb == 1)
    n = b + c
    if n == 0: return 1.0, b, c
    p = sum(comb(n, k) for k in range(0, min(b, c) + 1)) * 2 / (2 ** n)
    return min(1.0, p), b, c

out.append('### A.3 quality — 4-task downstream zero-shot (N=500; fresh v112 + source-labelled sibling rows)')
out.append('')
zmap = {(r['task'], r['model']): r for r in zero}
tasks = ['lambada', 'hellaswag', 'arc', 'winogrande']
for t in tasks:
    for m in models:
        assert (t, m) in zmap, (t, m)
    assert abs(zmap[(t, 'welq_v112')]['acc'] - zmap[(t, 'welq_v111')]['acc']) < 1e-9
out.append('| task | model | acc % | target-pos KLD vs teacher | teacher top-1 agree % | Δpp vs v95 | McNemar p vs v95 | Δpp vs EXL3 | McNemar p vs EXL3 |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for t in tasks:
    for m in models:
        r = zmap[(t, m)]
        c_v = zmap[(t, 'welq_v95')]['correct']; c_e = zmap[(t, 'stock_exl3')]['correct']
        pv, _, _ = mcnemar(r['correct'], c_v); pe, _, _ = mcnemar(r['correct'], c_e)
        dv = (r['acc'] - zmap[(t, 'welq_v95')]['acc']) * 100
        de = (r['acc'] - zmap[(t, 'stock_exl3')]['acc']) * 100
        kld = f"{r['target_kld_mean']:.4f}" if t == 'lambada' else '-'
        agr = f"{r['teacher_agreement']*100:.2f}" if (t == 'lambada' and r.get('teacher_agreement') is not None) else '-'
        out.append(f"| {t} | {m} | {r['acc']*100:.2f} | {kld} | {agr} | {dv:+.2f} | {pv:.4g} | {de:+.2f} | {pe:.4g} |")
out.append('- Lambada metric = first-500 split greedy first-token accuracy; target KLD = mean KL(teacher||student); teacher agreement = top-1 match fraction. Fresh rows are model_v112; sibling rows are copied unchanged from exp_opt111 results with source label.')
out.append('')

# ---------------- Part B kernels ----------------
out.append('### Part B.1 — gfx1201 Split-KV FlashDecoding GQA + BF16 KV cache + INT8 lm_head: parity/speed/resources')
out.append('')
assert len(audit) >= 10
assert all(r.get('kind') == 'resource112' and r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in audit)
need_names = ['attn_split_pass1', 'attn_split_pass2', 'lm_head_int8_kernel', 'qk_rope_kv_kernel']
for nn in need_names:
    assert any(nn in r['name'] for r in audit), nn
out.append(f"- Resource audit (`-Rpass-analysis=kernel-resource-usage`): {len(audit)} compiled kernel variants, total private/scratch bytes = {sum(r['priv'] for r in audit)}, total VGPR spills = {sum(r['spillV'] for r in audit)}, total SGPR spills = {sum(r['spillS'] for r in audit)} -> **0 priv, 0 spills**.")
out.append('')
out.append('| kernel | VGPRs | SGPRs | LDS B | priv | VGPR spill | SGPR spill | occ waves/SIMD |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
def klabel(n):
    if 'attn_split_pass1' in n: return 'attn_split_pass1'
    if 'attn_split_pass2' in n: return 'attn_split_pass2'
    if 'lm_head_int8_kernel' in n: return 'lm_head_int8'
    if 'qk_rope_kv_kernel' in n: return 'qk_rope_kv'
    if 'colmat_icdf_kernel' in n:
        import re
        m = re.search(r'ILi(\d+)ELi(\d+)ELi(\d+)E', n)
        return f"colmat W{m.group(1)} SK{m.group(2)} SF{m.group(3)}" if m else n
    for key in ['engine_epilogue_add_kernel', 'engine_epilogue_kernel', 'norm_prewht_kernel', 'wht_pre_engine_kernel', 'rmsnorm_kernel', 'add_inplace_kernel', 'embed_kernel', 'silu_mul_kernel']:
        if key in n: return key.replace('_kernel', '')
    return n
for r in sorted(audit, key=lambda r: klabel(r['name'])):
    out.append(f"| {klabel(r['name'])} | {r['vgpr']} | {r['sgpr']} | {r['lds']} | {r['priv']} | {r['spillV']} | {r['spillS']} | {r['occ_est']} |")
out.append('')
qk = [r for r in ker if r['kind'] == 'qk_parity']
assert len(qk) == 1 and qk[0]['pass_'] is True
q = qk[0]
out.append(f"- qk_rope_kv BF16-cache parity: cos_q={q['cos_q']:.9f}, maxdiff_q={q['maxdiff_q']:.2e}, kcache_maxdiff={q['kcache_maxdiff']:.2e}, vcache_maxdiff={q['vcache_maxdiff']:.2e}, k_bf16_bitdiff={q['k_bf16_bitdiff']} PASS.")
att = {r['ctx']: r for r in ker if r['kind'] == 'attn_parity'}
assert set(att) == {128, 2048, 8192}
for ctx in (128, 2048, 8192):
    assert att[ctx]['pass_'] is True, ctx
out.append('')
out.append('| attn ctx | cos vs PyTorch ref | maxdiff | pass parity (cos>=0.999999, maxdiff<=2e-3) | single-layer call ms | eff GB/s |')
out.append('|---:|---:|---:|---|---:|---:|')
for ctx in (128, 2048, 8192):
    r = att[ctx]
    out.append(f"| {ctx} | {r['cos']:.9f} | {r['maxdiff']:.2e} | {r['pass_']} | {r['ms']:.4f} | {r['gbps']:.1f} |")
out.append('- Attention speed gate is evaluated on the 36-layer engine component below (exp111 reference: 0.592 ms @128 / 7.538 ms @2048): gate <=0.45 ms @128 and <=1.25 ms @2048.')
lms = [r for r in ker if r['kind'] == 'lmhead_parity_small']
lmf = [r for r in ker if r['kind'] == 'lmhead_parity_full']
lmb = [r for r in ker if r['kind'] == 'lmhead_bench']
assert len(lms) == 1 and len(lmf) == 1 and len(lmb) == 1
assert lms[0]['pass_'] and lmf[0]['pass_'] and lmb[0]['pass_speed']
out.append('')
out.append('| lm_head check | vocab | cos | maxdiff | gate | ms | eff GB/s | pass |')
out.append('|---|---:|---:|---:|---|---:|---:|---|')
out.append(f"| kernel parity small | {lms[0]['vocab']} | {lms[0]['cos']:.9f} | {lms[0]['maxdiff']:.2e} | cos>=0.999999, maxdiff<=1e-2 | - | - | {lms[0]['pass_']} |")
out.append(f"| kernel parity full | {lmf[0]['vocab']} | {lmf[0]['cos']:.9f} | {lmf[0]['maxdiff']:.2e} | cos>=0.999999, maxdiff<=1e-2 | - | - | {lmf[0]['pass_']} |")
b = lmb[0]
out.append(f"| int8 GEMV speed | {lmf[0]['vocab']} | - | - | >=500 GB/s & <=1.25 ms | {b['ms']:.4f} | {b['gbps']:.1f} | {b['pass_speed']} |")
out.append('')
assert len(lmq) == 1 and lmq[0]['pass_'] is True
l = lmq[0]
out.append(f"- INT8 lm_head WT2 quality check on model_v112: orig {l['orig_ppl']:.4f}/{l['orig_kld']:.5f}, dequantized INT8 {l['int8_ppl']:.4f}/{l['int8_kld']:.5f}; |ΔPPL|={l['delta_ppl']:.6f} (<=0.01 PASS), |ΔKLD|={l['delta_kld']:.6f} (<=0.001 PASS).")
out.append('')

# ---------------- Part B engine parity + benchmark ----------------
out.append('### Part B.2 — live engine end-to-end parity vs HF fp32 model_v112 (2 prompts x 32 greedy tokens)')
out.append('')
prow = [r for r in par if r.get('prompt_idx', -1) >= 0]
ptot = [r for r in par if r.get('prompt_idx', -1) == -1]
assert len(prow) == 2 and len(ptot) == 1
for r in prow:
    assert r['step0_cos'] >= 0.9999, r
assert ptot[0]['n'] == 64
out.append('| prompt | prompt_len | step-0 logits cos | step-0 max|diff| | token match | pass cos>=0.9999 |')
out.append('|---|---:|---:|---:|---|---|')
for r in prow:
    out.append(f"| {r['prompt'][:48]}… | {r['prompt_len']} | {r['step0_cos']:.7f} | {r['step0_maxdiff']:.4f} | {r['match']}/{r['n']} | {r['pass_cos']} |")
out.append(f"- Total token match: {ptot[0]['match']}/{ptot[0]['n']} across both prompts (step-0 cos pass both prompts; prompt1 near-tie formatting divergence documented).")
out.append('')
out.append('### Part B.3 — end-to-end throughput (128 tokens, heated clocks, eager vs HIP-Graph), components, VRAM, sample')
out.append('')
bm = {(r['ctx'], r['mode']): r for r in eng if r.get('kind') == 'bench'}
assert {128, 2048, 8192} <= {r['ctx'] for r in eng if r.get('kind') == 'bench'}
for ctx in (128, 2048, 8192):
    for mode in ('eager', 'graph'):
        assert (ctx, mode) in bm, (ctx, mode)
out.append('| ctx | eager ms/tok | eager tok/s | graph ms/tok | graph tok/s | n_tokens | prefill_s |')
out.append('|---:|---:|---:|---:|---:|---:|---:|')
for ctx in (128, 2048, 8192):
    e = bm[(ctx, 'eager')]; g = bm[(ctx, 'graph')]
    out.append(f"| {ctx} | {e['ms_per_tok']:.3f} | {e['tok_s']:.1f} | {g['ms_per_tok']:.3f} | {g['tok_s']:.1f} | {g['n_tokens']} | {g.get('prefill_s', 0):.2f} |")
g128 = bm[(128, 'graph')]; g2048 = bm[(2048, 'graph')]
out.append(f"- Engine speed gates: ctx=128 graph {g128['tok_s']:.1f} tok/s vs >=105 target ({'PASS' if g128['tok_s']>=105 else 'FAIL'}) and >=90 floor ({'PASS' if g128['tok_s']>=90 else 'FAIL'}); ctx=2048 graph {g2048['tok_s']:.1f} tok/s vs >=90 target ({'PASS' if g2048['tok_s']>=90 else 'FAIL'}).")
out.append('')
compd = {(r['ctx'], r['comp']): r['ms_per_tok'] for r in eng if r.get('kind') == 'component'}
out.append('| ctx | linear | attn | norms_rope_silu | lm_head | embed | misc/graph | graph total | component sum |')
out.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for ctx in (128, 2048, 8192):
    tot = bm[(ctx, 'graph')]['ms_per_tok']
    cs = [compd.get((ctx, c)) for c in ['linear', 'attn', 'norms_rope_silu', 'lm_head', 'embed']]
    assert all(v is not None for v in cs), (ctx, cs)
    used = sum(cs); misc = tot - used
    out.append(f"| {ctx} | {cs[0]:.3f} | {cs[1]:.3f} | {cs[2]:.3f} | {cs[3]:.3f} | {cs[4]:.3f} | {misc:+.3f} | {tot:.3f} | {used:.3f} |")
att_comp_128 = compd[(128, 'attn')]
att_comp_2048 = compd[(2048, 'attn')]
attn_comp_ok = att_comp_128 <= 0.45 and att_comp_2048 <= 1.25
out.append(f"- Attention 36-layer engine component gate: ctx=128 **{att_comp_128:.3f} ms** vs <=0.45 ({'PASS' if att_comp_128<=0.45 else 'FAIL'}); ctx=2048 **{att_comp_2048:.3f} ms** vs <=1.25 ({'PASS' if att_comp_2048<=1.25 else 'FAIL'}) (exp111 reference 0.592/7.538 ms).")
v2048 = [r for r in eng if r.get('kind') == 'vram_ctx2048']
assert len(v2048) >= 1
v2 = v2048[-1]
assert v2['pass_'] is True, v2
out.append(f"- VRAM at ctx=2048: peak allocated **{v2['peak_alloc_gb']:.3f} GB** (gate <=5.0 GB: PASS; init after load {v2['init_after_load_gb']:.3f} GB, Tmax={v2['Tmax']}).")
initr = [r for r in eng if r.get('kind') == 'init']
if initr:
    out.append(f"- Engine init (checkpoint->GPU + one-time extension JIT if rebuilt): {initr[-1]['load_s']} s. Tmax={initr[-1].get('Tmax')}, Nsplits={initr[-1].get('Nsplits')}.")
samp = [r for r in eng if r.get('kind') == 'sample']
if samp:
    out.append('')
    out.append('**30-token coherent sample (live packed engine, prompt 0):**')
    out.append('```text')
    out.append(samp[-1]['text'])
    out.append('```')
out.append('')

# ---------------- final gates ----------------
out.append('### Final gates (computed)')
out.append('')
integ_ok = (len(asm) == 252 and all(r['bit_error'] == 0.0 for r in asm) and maxdev < 1e-4 and sum(r['rms_jsonl'] > 0.35 for r in asm) == 0 and all(r['pass_cos'] and r['pass_rel'] for r in vk) and all(r['pass_cos'] for r in prow))
out.append(f"- Part A format/integrity (252/252 bit_error==0, 0/252 >35% RMS, shape_ok, max RMS dev <1e-4, kernel parity PASS, engine step-0 cos>=0.9999): **{'PASS' if integ_ok else 'FAIL'}**.")
qual_ok = (mk['welq_v112'] < mk['stock_exl3'] and mp['welq_v112'] < mp['stock_exl3'] and (wp_e + wk_e) >= 5)
out.append(f"- Part A quality target (mean KLD <0.25842, mean PPL <20.498, >=5/6 wins): **{'PASS' if qual_ok else 'FAIL'}** — v112 mean KLD {mk['welq_v112']:.5f} > 0.25842, mean PPL {mp['welq_v112']:.4f} < 20.498, wins {wp_e+wk_e}/6; fallback clean-keep-v111 executed.")
spd_ok = g128['tok_s'] >= 105 and g2048['tok_s'] >= 90
vram_ok = v2['peak_alloc_gb'] <= 5.0
attn_ok = attn_comp_ok and all(att[c]['pass_'] for c in (128, 2048, 8192))
lmh_ok = lms[0]['pass_'] and lmf[0]['pass_'] and lmb[0]['pass_speed'] and lmq[0]['pass_']
eng_ok = all(r['pass_cos'] for r in prow)
out.append(f"- Part B kernels: attention parity + engine component speed ({'PASS' if attn_ok else 'FAIL'}: {att_comp_128:.3f}/{att_comp_2048:.3f} ms vs 0.45/1.25 gates), INT8 lm_head parity/speed/quality ({'PASS' if lmh_ok else 'FAIL'}), 0 priv/0 spills ({'PASS' if all(r['priv']==0 and r['spillV']==0 and r['spillS']==0 for r in audit) else 'FAIL'}), engine step-0 parity ({'PASS' if eng_ok else 'FAIL'}).")
out.append(f"- Part B engine speed/VRAM: ctx128 graph >=105 tok/s ({'PASS' if g128['tok_s']>=105 else 'FAIL'}, {g128['tok_s']:.1f}), ctx2048 graph >=90 tok/s ({'PASS' if g2048['tok_s']>=90 else 'FAIL'}, {g2048['tok_s']:.1f}), VRAM <=5.0 GB at ctx2048 ({'PASS' if vram_ok else 'FAIL'}, {v2['peak_alloc_gb']:.3f} GB) -> **{'PASS' if (spd_ok and vram_ok) else 'FAIL'}**.")
out.append('')
out.append(f"OVERALL verification: Part A integrity {'PASS' if integ_ok else 'FAIL'}, Part A quality target {'PASS' if qual_ok else 'FAIL'} (clean-keep fallback), Part B engine {'PASS' if (attn_ok and lmh_ok and eng_ok and spd_ok and vram_ok) else 'FAIL'}.")
(RES / 'tables112.md').write_text('\n'.join(out) + '\n')
print('tables112 written; gates', integ_ok, qual_ok, attn_ok, lmh_ok, eng_ok, spd_ok, vram_ok)
