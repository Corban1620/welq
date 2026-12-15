"""exp113 tables: generated programmatically ONLY from exp_opt113/results/*.jsonl with hard assertions."""
import json, math, statistics, collections, re
from math import comb
from pathlib import Path
RES=Path('../exp_opt113/results')
def load(n):
    p=RES/n
    return [json.loads(l) for l in open(p) if l.strip()]
cap=load('step0_capture113.jsonl')
s0=load('step0_113.jsonl'); s0b=load('step0_blend113.jsonl')
lock=load('lock113.jsonl')
full=load('full252_113.jsonl')
layers=load('step1_layers113.jsonl')
acct=load('acct113.jsonl')
asm=load('assembly113.jsonl')
vk=load('verify_kernel113.jsonl')
bench=load('bench113.jsonl')
lmq=load('lmhead_quality113.jsonl')
zero=load('zeroshot113.jsonl')
par=load('parity113.jsonl')
eng=load('engine113.jsonl')
identity=load('identity113.jsonl')
out=[]
def mcnemar(c1,c2):
    b=sum(1 for a,bb in zip(c1,c2) if a==1 and bb==0)
    c=sum(1 for a,bb in zip(c1,c2) if a==0 and bb==1)
    n=b+c
    if n==0: return 1.0,b,c
    p=sum(comb(n,k) for k in range(0,min(b,c)+1))*2/(2**n)
    return min(1.0,p),b,c

# ---------------- Step 0 ----------------
out.append('### Step 0 — 90-second forensic pre-flight: L12–35 v/gate/up (H_q vs H_t, p, mult, post-BCD su_eff scaling)')
out.append('')
hqcap=[r for r in cap if r.get('kind')=='hq_capture']
egcap=[r for r in cap if r.get('kind')=='eval_gram']
assert len(hqcap)==4 and len(egcap)==3
for r in hqcap:
    if r.get('compare_exp112'):
        assert r['compare_exp112']['rel_diff']<1e-3, r
out.append(f"- Captures: propagated H_q for L18/L28 v+gate via standalone model_v111 layer forward over exact exp92 TriMix cal256 (zero LAMBADA; gate/up grams vs exp112 cached rel_diff {hqcap[1]['compare_exp112']['rel_diff']:.6f} / {hqcap[3]['compare_exp112']['rel_diff']:.6f}); evaluation-only diagnostic grams captured on teacher BF16 for WT2/C4/OOD3 windows (never used as quantization Hessians).")
base={}
for r in s0:
    if r.get('kind')=='baseline': base[(r['matrix'],r['model'])]=r
mats=['L18.v','L18.up','L28.v','L28.gate'];
for m in mats:
    for mod in ['v111','v95','exl3']: assert (m,mod) in base,(m,mod)
out.append('')
out.append('| matrix | model | Δ_WT2 | Δ_C4 | Δ_OOD3 | mean3 | RMS % | norm ratio Ht | norm ratio Hq |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for m in mats:
    for mod in ['v111','v95','exl3']:
        r=base[(m,mod)]
        out.append(f"| {m} | {mod} | {r['delta_WT2']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_OOD3']:+.3f} | {r['mean3']:+.3f} | {r['rms_pct']:.2f} | {r['norm_ratio_ht']:.4f} | {r['norm_ratio_hq']:.4f} |")
v111_m3=sum(base[(m,'v111')]['mean3'] for m in mats)/4; v111_do=sum(base[(m,'v111')]['delta_OOD3'] for m in mats)/4
v95_m3=sum(base[(m,'v95')]['mean3'] for m in mats)/4; exl_rms=sum(base[(m,'exl3')]['rms_pct'] for m in mats)/4
v111_nr=sum(base[(m,'v111')]['norm_ratio_ht'] for m in mats)/4; exl_nr=sum(base[(m,'exl3')]['norm_ratio_ht'] for m in mats)/4
v95_nr=sum(base[(m,'v95')]['norm_ratio_ht'] for m in mats)/4
out.append(f"- Baseline aggregate: v111 mean3 {v111_m3:+.3f} dB / Δ_OOD3 {v111_do:+.3f} dB / mean RMS {statistics.mean(base[(m,'v111')]['rms_pct'] for m in mats):.2f}% / output norm ratio {v111_nr:.4f}; v95 mean3 {v95_m3:+.3f} dB / norm ratio {v95_nr:.4f}; EXL3 mean3 0.000 dB / RMS {exl_rms:.2f}% / norm ratio {exl_nr:.4f}. v111 has systematic output-norm shrinkage below both v95 and EXL3.")
# ablation summary rows
summ=[r for r in s0 if r.get('kind')=='summary']
assert len(summ)==32, len(summ)
summ_sorted=sorted(summ,key=lambda r:(-r['mean3'],-r['delta_OOD3']))
out.append('')
out.append('| Hsrc | p | mult | su_mode | mean3 | Δ_OOD3 | RMS avg % | RMS max % | norm ratio Ht | improves v111 mean3 | improves Δ_OOD3 | RMS<=33.5% |')
out.append('|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|')
for r in summ_sorted:
    out.append(f"| {r['Hsrc']} | {r['p']:.2f} | {r['mult']:.2f} | {r['su_mode']} | {r['mean3']:+.4f} | {r['delta_OOD3']:+.4f} | {r['rms_pct']:.2f} | {r['rms_max_pct']:.2f} | {r['norm_ratio_ht']:.4f} | {r['improves_v111_mean3']} | {r['improves_v111_OOD3']} | {r['rms_ok_all']} |")
# blend summary aggregates (lam 0.2 / 0.5)
bg=collections.defaultdict(list)
for r in s0b:
    if r.get('kind')=='blend_ablation': bg[(r['lam'],r['p'],r['mult'],r['su_mode'])].append(r)
bsumm=[]
for k,v in bg.items():
    assert len(v)==4,k
    m3=statistics.mean(x['mean3'] for x in v); do=statistics.mean(x['delta_OOD3'] for x in v)
    rms=statistics.mean(x['rms_pct'] for x in v); mx=max(x['rms_pct'] for x in v); nr=statistics.mean(x['norm_ratio_ht'] for x in v)
    bsumm.append(dict(Hsrc=f'blend_lam{k[0]}',lam=k[0],p=k[1],mult=k[2],su_mode=k[3],mean3=round(m3,4),delta_OOD3=round(do,4),
        rms_pct=round(rms,4),rms_max_pct=round(mx,4),norm_ratio_ht=round(nr,4),improves_v111_mean3=bool(m3>v111_m3),
        improves_v111_OOD3=bool(do>v111_do),rms_ok_all=bool(mx<=33.5)))
out.append('')
out.append('| Hsrc/lam | p | mult | su_mode | mean3 | Δ_OOD3 | RMS avg % | RMS max % | norm ratio Ht | improves v111 mean3 | improves Δ_OOD3 | RMS<=33.5% |')
out.append('|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|')
for r in sorted(bsumm,key=lambda r:(-r['mean3'],-r['delta_OOD3'])):
    out.append(f"| {r['Hsrc']} | {r['p']:.2f} | {r['mult']:.2f} | {r['su_mode']} | {r['mean3']:+.4f} | {r['delta_OOD3']:+.4f} | {r['rms_pct']:.2f} | {r['rms_max_pct']:.2f} | {r['norm_ratio_ht']:.4f} | {r['improves_v111_mean3']} | {r['improves_v111_OOD3']} | {r['rms_ok_all']} |")
# lock decision
dec=[r for r in lock if r.get('kind')=='decision'][-1]
rec=dec['recipe']; allsumm=summ+bsumm
sel=[r for r in allsumm if r['Hsrc']==dec['selected_Hsrc'] and abs(r['p']-dec['selected_p'])<1e-9 and abs(r['mult']-dec['selected_mult'])<1e-9 and r['su_mode']==dec['su_refit_mode']]
assert len(sel)==1, (dec['selected_Hsrc'],sel)
sel=sel[0]
assert sel['improves_v111_mean3'] is True and sel['improves_v111_OOD3'] is True and sel['rms_ok_all'] is True
assert abs(sel['mean3']-dec['selected_mean3'])<1e-6 and abs(sel['delta_OOD3']-dec['selected_delta_OOD3'])<1e-6
assert dec['pass_mean3'] and dec['pass_OOD3'] and dec['pass_rms']
out.append('')
out.append(f"- **Locked Step0 recipe**: Hsrc={dec['selected_Hsrc']}, p={dec['selected_p']:.2f}, mult={dec['selected_mult']:.2f}, su_refit_mode={dec['su_refit_mode']}; selected aggregate mean3 {sel['mean3']:+.4f} dB (v111 {v111_m3:+.3f}), Δ_OOD3 {sel['delta_OOD3']:+.4f} dB (v111 {v111_do:+.3f}), mean/max RMS {sel['rms_pct']:.2f}/{sel['rms_max_pct']:.2f}% (<=33.5% PASS), norm ratio {sel['norm_ratio_ht']:.4f}. Recipe JSON: `{json.dumps(rec,sort_keys=True)}`. Selection basis: {dec['selection_basis']}.")
out.append('')

# ---------------- Step 1 ----------------
out.append('### Step 1 — full 36-layer sequential propagated H_q replay quantization (`work/welq_col256_v113.pt`)')
out.append('')
a=acct[-1]; assert a['kind']=='acct'
assert a['n_matrices']==252 and a['max_bit_error']==0.0 and a['n_over_35']==0
assert abs(a['bpw_linear']-2.0062842622471315)<1e-9, a['bpw_linear']
assert a['payload_bytes']==1736441856 and a['linear_payload_bytes']==1741897984, (a['payload_bytes'],a['linear_payload_bytes'])
# dedup full rows last per key
flast={}
for r in full:
    if 'key' in r: flast[r['key']]=r
assert len(flast)==252, len(flast)
assert all(r['bit_error']==0.0 for r in flast.values())
assert all(r['bit_error']==0.0 for r in asm) and len(asm)==252
out.append('| metric | value |')
out.append('|---|---:|')
for k in ['n_matrices','total_params','payload_bytes','scale_bytes','lut_bytes','sign_bytes','linear_payload_bytes','file_bytes','bpw_payload','bpw_linear','bpw_file','nominal_2p00630_bytes','capture_s','iter0_s','bcd_s','pack_s','bal_s','ctx_s','overhead_s','solve_sum_s','save_s','wall_total_s','max_rms','mean_rms','max_bit_error','n_over_33p5','n_over_35','refit_accept_count']:
    if k=='bpw_payload': val=a['payload_bytes']*8/a['total_params']
    else: val=a.get(k)
    out.append(f"| {k} | {val} |")
out.append(f"- Sequential wall breakdown: capture/forward replay {a['capture_s']} s + iter0 {a['iter0_s']} s + BCD {a['bcd_s']} s + pack {a['pack_s']} s + bal {a['bal_s']} s + ctx {a['ctx_s']} s + other {a['overhead_s']} s = solve_sum {a['solve_sum_s']} s (+ checkpoint save {a['save_s']} s); total wall {a['wall_total_s']} s. Calibration: exact exp92 TriMix cal256 only, ZERO LAMBADA; source: {dec['source_note'] if 'source_note' in dec else 'sequential H_q replay (lam=0.0)'}.")
out.append('')

# ---------------- reload + assembly ----------------
out.append('### Step 1b — strict reload from disk, assembly `work/model_v113/`, 252/252 integrity + kernel parity')
out.append('')
assert len(asm)==252
assert all(r['shape_ok'] is True and r['bit_error']==0.0 and r['words_repack_equal'] is True and r['container_pack_equal'] is True for r in asm)
maxdev=max(r['rms_dev'] for r in asm); assert maxdev<1e-4
assert all(r['rms_dev']<1e-4 for r in asm)
assert sum(r['rms_jsonl']>0.35 for r in asm)==0
assert sum(r['rms_jsonl']>0.335 for r in asm)==0
# cell parity: assembly rms_jsonl equal full252 rms per key
for r in asm:
    assert abs(r['rms_jsonl']-flast[r['key']]['rms'])<1e-12, r['key']
mean_rms=statistics.mean(r['rms_jsonl'] for r in asm); max_rms=max(r['rms_jsonl'] for r in asm)
assert len(identity)==1
idr=identity[0]
assert idr['v111_unchanged'] and idr['v112_unchanged'] and idr['v95_unchanged']
out.append(f"- Untouched-checkpoint identity: v111 md5 `{idr['md5']['v111']}`, v112 md5 `{idr['md5']['v112']}`, v95 md5 `{idr['md5']['v95']}` all unchanged; v113 md5 `{idr['md5']['v113']}` (file {idr['v113_bytes']} B, same size as v111 {idr['v111_bytes']} B).")
out.append(f"- Reload strictness: 252/252 matrices shape_ok, all words_repack_equal, all container_pack_equal; max |RMS_decoded - RMS_jsonl| = {maxdev:.2e} (<1e-4); max bit_error = {max(r['bit_error'] for r in asm):.1e}; 0/252 >33.5% and 0/252 >35% RMS.")
out.append(f"- Overall RMS vs teacher: v113 mean/max {mean_rms*100:.2f}%/{max_rms*100:.2f}%; v111 {statistics.mean(r['rms_v111'] for r in asm)*100:.2f}%/{max(r['rms_v111'] for r in asm)*100:.2f}%; v95 {statistics.mean(r['rms_v95'] for r in asm)*100:.2f}%/{max(r['rms_v95'] for r in asm)*100:.2f}%; EXL3 {statistics.mean(r['rms_exl3'] for r in asm)*100:.2f}%/{max(r['rms_exl3'] for r in asm)*100:.2f}%.")
byf=collections.defaultdict(list)
for r in asm: byf[r['key'].split('.')[-1].replace('_proj','')].append(r)
assert len(byf)==7 and all(len(v)==36 for v in byf.values())
out.append('')
out.append('| family | n | mean RMS % | max RMS % | mean RMS % v111 | mean RMS % v95 | mean RMS % exl3 | max bit_error | shape_ok | words repack | container pack |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|')
for fam in sorted(byf):
    rs=byf[fam]
    out.append(f"| {fam} | {len(rs)} | {statistics.mean(r['rms_jsonl'] for r in rs)*100:.2f} | {max(r['rms_jsonl'] for r in rs)*100:.2f} | {statistics.mean(r['rms_v111'] for r in rs)*100:.2f} | {statistics.mean(r['rms_v95'] for r in rs)*100:.2f} | {statistics.mean(r['rms_exl3'] for r in rs)*100:.2f} | {max(r['bit_error'] for r in rs):.1e} | {all(r['shape_ok'] for r in rs)} | {all(r['words_repack_equal'] for r in rs)} | {all(r['container_pack_equal'] for r in rs)} |")
out.append('')
assert len(vk)==2
for r in vk:
    assert r.get('kind')=='kernel_parity' and r['pass_cos'] and r['pass_rel']
    out.append(f"- Direct Col256-Par-v5 engine-kernel parity {r['key']} {r['shape']}: cos={r['cos']:.9f}, rel_L2={r['rel_L2']:.2e}, maxdiff={r['maxdiff']:.2e} (cos>=0.999999 PASS, rel<=1e-5 PASS).")
out.append('')

# ---------------- Step 2: quality ----------------
out.append('### Step 2a — strict-reloaded `model_v113` 3-benchmark paired 20x1024 PPL/KLD')
out.append('')
bmap={(r['bench'],r['model']):r for r in bench}
models=['teacher_bf16','welq_v113','welq_v111','welq_v95','stock_exl3']
for bn in ['WT2','C4','OOD3']:
    for m in models: assert (bn,m) in bmap,(bn,m)
out.append('| bench | model | PPL | KLD (nats/tok) | n_tokens | source |')
out.append('|---|---|---:|---:|---:|---|')
for bn in ['WT2','C4','OOD3']:
    for m in models:
        r=bmap[(bn,m)]
        out.append(f"| {bn} | {m} | {r['ppl']:.4f} | {r['kld']:.5f} | {r['n_tokens']} | {r.get('source','exp_opt113 fresh')} |")
mp={m:statistics.mean(bmap[(bn,m)]['ppl'] for bn in ['WT2','C4','OOD3']) for m in models}
mk={m:statistics.mean(bmap[(bn,m)]['kld'] for bn in ['WT2','C4','OOD3']) for m in models}
out.append('| 3-domain MEAN | ' + ' | '.join(f"{m}: PPL {mp[m]:.4f} / KLD {mk[m]:.5f}" for m in models) + ' |')
wp_e=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,'welq_v113')]['ppl']<bmap[(bn,'stock_exl3')]['ppl'])
wk_e=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,'welq_v113')]['kld']<bmap[(bn,'stock_exl3')]['kld'])
wp_111=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,'welq_v113')]['ppl']<bmap[(bn,'welq_v111')]['ppl'])
wk_111=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,'welq_v113')]['kld']<bmap[(bn,'welq_v111')]['kld'])
wp_95=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,'welq_v113')]['ppl']<bmap[(bn,'welq_v95')]['ppl'])
wk_95=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,'welq_v113')]['kld']<bmap[(bn,'welq_v95')]['kld'])
qual_ok = (wp_e+wk_e>=5 and mp['welq_v113']<20.4984 and mk['welq_v113']<0.25842)
out.append(f"- Wins vs Stock EXL3: PPL {wp_e}/3, KLD {wk_e}/3 = {wp_e+wk_e}/6 (target >=5/6). vs v111: PPL {wp_111}/3, KLD {wk_111}/3. vs v95: PPL {wp_95}/3, KLD {wk_95}/3. 3-domain mean: v113 PPL {mp['welq_v113']:.4f} vs EXL3 {mp['stock_exl3']:.4f} (<20.4984 {'PASS' if mp['welq_v113']<20.4984 else 'FAIL'}); v113 KLD {mk['welq_v113']:.5f} vs EXL3 {mk['stock_exl3']:.5f} (<0.25842 {'PASS' if mk['welq_v113']<0.25842 else 'FAIL'}). Quality gate **{'PASS' if qual_ok else 'FAIL'}**.")
out.append('')
assert len(lmq)==1 and lmq[0]['pass_'] is True
lq=lmq[0]
out.append('| lm_head WT2 sanity check | PPL | KLD | |ΔPPL| | |ΔKLD| | pass (ΔPPL<=0.01, ΔKLD<=0.001) |')
out.append('|---|---:|---:|---:|---:|---|')
out.append(f"| v113 BF16 lm_head | {lq['orig_ppl']:.4f} | {lq['orig_kld']:.5f} | - | - | - |")
out.append(f"| v113 INT8-dequant lm_head | {lq['int8_ppl']:.4f} | {lq['int8_kld']:.5f} | {lq['delta_ppl']:.6f} | {lq['delta_kld']:.6f} | {lq['pass_']} |")
out.append('')

# downstream
out.append('### Step 2b — 4-task downstream zero-shot accuracy (N=500/task; v113 fresh + source-labelled siblings)')
out.append('')
zmap={(r['task'],r['model']):r for r in zero}
tasks=['lambada','hellaswag','arc','winogrande']
for t in tasks:
    for m in models: assert (t,m) in zmap,(t,m)
out.append('| task | model | acc % | target-pos KLD vs teacher | teacher top-1 agree % |')
out.append('|---|---|---:|---:|---:|')
for t in tasks:
    for m in models:
        r=zmap[(t,m)]
        kld=f"{r['target_kld_mean']:.4f}" if t=='lambada' else '-'
        agr=f"{r['teacher_agreement']*100:.2f}" if (t=='lambada' and r.get('teacher_agreement') is not None) else '-'
        out.append(f"| {t} | {m} | {r['acc']*100:.2f} | {kld} | {agr} |")
mean_acc={m:statistics.mean(zmap[(t,m)]['acc'] for t in tasks)*100 for m in models}
out.append('')
out.append('| model | Lambada % | HellaSwag % | ARC-C % | Winogrande % | 4-task mean acc % |')
out.append('|---|---:|---:|---:|---:|---:|')
for m in models:
    out.append('| '+m+' | '+' | '.join(f"{zmap[(t,m)]['acc']*100:.2f}" for t in tasks)+f" | {mean_acc[m]:.2f} |")
out.append('')
out.append('| task | Δpp vs v111 | p vs v111 | Δpp vs v95 | p vs v95 | Δpp vs EXL3 | p vs EXL3 |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for t in tasks:
    cells=[]
    for b in ['welq_v111','welq_v95','stock_exl3']:
        d=(zmap[(t,'welq_v113')]['acc']-zmap[(t,b)]['acc'])*100
        p,_,_=mcnemar(zmap[(t,'welq_v113')]['correct'],zmap[(t,b)]['correct'])
        cells += [f"{d:+.2f}",f"{p:.4g}"]
    out.append(f"| {t} | "+' | '.join(cells)+' |')
down_ok = mean_acc['welq_v113'] >= mean_acc['welq_v95']
allc={m:[x for t in tasks for x in zmap[(t,m)]['correct']] for m in models}
overall_p={b:mcnemar(allc['welq_v113'],allc[b])[0] for b in ['welq_v111','welq_v95','stock_exl3']}
out.append(f"- 4-task mean accuracy: v113 {mean_acc['welq_v113']:.2f}% vs v95 {mean_acc['welq_v95']:.2f}% (gate >= v95 56.2%: {'PASS' if down_ok else 'FAIL'}); v111 {mean_acc['welq_v111']:.2f}%, EXL3 {mean_acc['stock_exl3']:.2f}%, teacher {mean_acc['teacher_bf16']:.2f}%. Overall (N=2000 pooled) McNemar p vs v111 {overall_p['welq_v111']:.4g}, vs v95 {overall_p['welq_v95']:.4g}, vs EXL3 {overall_p['stock_exl3']:.4g}.")
out.append('')

# ---------------- Step 3 engine ----------------
out.append('### Step 3 — unchanged exp112 live engine on `welq_col256_v113.pt`: parity, throughput, VRAM, sample')
out.append('')
prow=[r for r in par if r.get('prompt_idx',-1)>=0]; ptot=[r for r in par if r.get('prompt_idx',-1)==-1]
assert len(prow)==2 and len(ptot)==1
for r in prow: assert r['step0_cos']>=0.9999, r
out.append('| prompt | prompt_len | step-0 logits cos | step-0 max|diff| | token match | pass cos>=0.9999 |')
out.append('|---|---:|---:|---:|---|---|')
for r in prow:
    out.append(f"| {r['prompt'][:48]}… | {r['prompt_len']} | {r['step0_cos']:.7f} | {r['step0_maxdiff']:.4f} | {r['match']}/{r['n']} | {r['pass_cos']} |")
out.append(f"- Total token match: {ptot[0]['match']}/{ptot[0]['n']} across both prompts; engine logit parity gate cos>=0.9999 **{'PASS' if all(r['pass_cos'] for r in prow) else 'FAIL'}**.")
out.append('')
bm={(r['ctx'],r['mode']):r for r in eng if r.get('kind')=='bench'}
for ctx in (128,2048,8192):
    for mode in ('eager','graph'): assert (ctx,mode) in bm,(ctx,mode)
out.append('| ctx | eager ms/tok | eager tok/s | graph ms/tok | graph tok/s | n_tokens | prefill_s |')
out.append('|---:|---:|---:|---:|---:|---:|---:|')
for ctx in (128,2048,8192):
    e=bm[(ctx,'eager')]; g=bm[(ctx,'graph')]
    out.append(f"| {ctx} | {e['ms_per_tok']:.3f} | {e['tok_s']:.1f} | {g['ms_per_tok']:.3f} | {g['tok_s']:.1f} | {g['n_tokens']} | {g.get('prefill_s',0):.2f} |")
g128=bm[(128,'graph')]; g2048=bm[(2048,'graph')]; g8192=bm[(8192,'graph')]
vrows=[r for r in eng if r.get('kind')=='vram_ctx2048']; assert len(vrows)>=1
v2=vrows[-1]
vram45=bool(v2['peak_alloc_gb']<=4.5)
spd_ok=bool(g128['tok_s']>=105 and g2048['tok_s']>=90)
out.append(f"- Throughput gates: ctx128 graph {g128['tok_s']:.1f} tok/s vs >=105 {'PASS' if g128['tok_s']>=105 else 'FAIL'}; ctx2048 graph {g2048['tok_s']:.1f} tok/s vs >=90 {'PASS' if g2048['tok_s']>=90 else 'FAIL'}; ctx8192 {g8192['tok_s']:.1f} tok/s. VRAM at ctx2048: **{v2['peak_alloc_gb']:.3f} GB** vs <=4.5 GB gate {'PASS' if vram45 else 'FAIL'} (exp112 4.370 GB; final peak incl ctx8192 caches {[r for r in eng if r.get('kind')=='vram_final_peak'][-1]['peak_alloc_gb']:.3f} GB).")
out.append('')
compd={(r['ctx'],r['comp']):r['ms_per_tok'] for r in eng if r.get('kind')=='component'}
if compd:
    out.append('| ctx | linear | attn | norms_rope_silu | lm_head | embed | misc/graph | graph total |')
    out.append('|---:|---:|---:|---:|---:|---:|---:|---:|')
    for ctx in (128,2048,8192):
        tot=bm[(ctx,'graph')]['ms_per_tok']; cs=[compd.get((ctx,c)) for c in ['linear','attn','norms_rope_silu','lm_head','embed']]
        if all(x is not None for x in cs):
            used=sum(cs); out.append(f"| {ctx} | {cs[0]:.3f} | {cs[1]:.3f} | {cs[2]:.3f} | {cs[3]:.3f} | {cs[4]:.3f} | {tot-used:+.3f} | {tot:.3f} |")
    out.append('')
samp=[r for r in eng if r.get('kind')=='sample']
if samp:
    out.append('**Coherent live-engine sample (prompt 0):**')
    out.append('```text')
    out.append(samp[-1]['text'])
    out.append('```')
out.append('')

# ---------------- final gate ----------------
out.append('### Final All-Green Gate (computed)')
out.append('')
format_ok = (abs(a['bpw_linear']-2.0062842622471315)<1e-9 and a['n_matrices']==252 and a['max_bit_error']==0.0 and a['n_over_35']==0 and len(asm)==252 and all(r['bit_error']==0.0 and r['shape_ok'] for r in asm) and maxdev<1e-4 and all(r['pass_cos'] and r['pass_rel'] for r in vk) and all(r['step0_cos']>=0.9999 for r in prow))
speed_ok = spd_ok and vram45
all_green = format_ok and qual_ok and down_ok and speed_ok
out.append(f"- **Format & Integrity**: exact bpw_linear {a['bpw_linear']:.9f} (2.006284), 252/252 bit_error==0, 0/252 >35% RMS, max RMS dev {maxdev:.2e}, kernel parity PASS, engine logit cos>=0.9999: **{'PASS' if format_ok else 'FAIL'}**.")
out.append(f"- **Quality**: >=5/6 PPL/KLD wins vs Stock EXL3 ({wp_e+wk_e}/6: PPL {wp_e}/3, KLD {wk_e}/3), 3-domain mean PPL {mp['welq_v113']:.4f} < 20.4984 ({'PASS' if mp['welq_v113']<20.4984 else 'FAIL'}), 3-domain mean KLD {mk['welq_v113']:.5f} < 0.25842 ({'PASS' if mk['welq_v113']<0.25842 else 'FAIL'}), 4-task mean acc {mean_acc['welq_v113']:.2f}% >= v95 {mean_acc['welq_v95']:.2f}% ({'PASS' if down_ok else 'FAIL'}): **{'PASS' if (qual_ok and down_ok) else 'FAIL'}**.")
out.append(f"- **Speed**: ctx128 graph {g128['tok_s']:.1f} tok/s >=105 ({'PASS' if g128['tok_s']>=105 else 'FAIL'}), ctx2048 graph {g2048['tok_s']:.1f} tok/s >=90 ({'PASS' if g2048['tok_s']>=90 else 'FAIL'}), VRAM {v2['peak_alloc_gb']:.3f} GB <=4.5 GB ({'PASS' if vram45 else 'FAIL'}): **{'PASS' if speed_ok else 'FAIL'}**.")
out.append(f"- **ALL-GREEN: {'PASS' if all_green else 'FAIL'}**.")
(RES/'tables113.md').write_text('\n'.join(out)+'\n')
print('tables113 written; gates',format_ok,qual_ok,down_ok,speed_ok,all_green)
