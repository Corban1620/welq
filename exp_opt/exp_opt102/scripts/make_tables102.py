"""exp102 tables from exp102/results/*.jsonl ONLY (+ labeled exp101 refs)."""
import json,re,statistics
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
aut=load('autopsy102.jsonl'); tr=load('train102.jsonl'); s1=load('step1_102.jsonl'); ker=load('kernel102.jsonl'); aud2=load('audit102.jsonl'); bon=load('bonus102.jsonl')
out=[]
# Step0
out.append('### Step 0 — forensic autopsy of exp101 Sym8-1024 gap')
out.append('')
lut=[r for r in aut if r.get('kind')=='lut_norms']
if lut: out.append(f"- Sym8-1024 LUT norms: max {lut[-1]['max']:.2f}, p99 {lut[-1]['p99']:.2f}, mean {lut[-1]['mean']:.2f}.")
out.append('')
out.append('| module | v95 iter0 | v95 post | v95 BCDgain | Sym iter0 | Sym post | Sym BCDgain | clip% blocks | H-MSE from clipped |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
seen={}
for r in aut:
    if r.get('kind')=='autopsy': seen[r['key']]=r
for key,r in seen.items():
    mod=key.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
    clip=r.get('clip') or {}
    out.append(f"| {mod} | {r['v95_iter0_mean3']:+.3f} | {r['v95_post_mean3']:+.3f} | {r['v95_bcd_gain']:+.3f} | {r['sym_iter0_mean3']:+.3f} | {r['sym_post_mean3']:+.3f} | {r['sym_bcd_gain']:+.3f} | {100*clip.get('frac_over_max',0):.2f}% | {100*clip.get('h_mse_share_from_clipped',0):.1f}% |")
for r in aut:
    if r.get('kind')=='control_K1024':
        out.append(f"- Solver control K=1024 (vs K=32 screened) on {r['key']}: mean3 delta {r['delta_vs_exp101']:+.3f} dB (BCD {r['bcd_s']}s vs ~2-7s) -- screening/settings innocent; loss is at iter0 + BCD-gain collapse.")
out.append('')
# Step1 G_test
out.append('### Step 1a — G_test SQNR (seed123)')
out.append('')
out.append('| config | SQNR dB | RMS % | LUT KB |')
out.append('|---|---:|---:|---:|')
last={}
for r in tr:
    if r.get('kind')=='gtest': last[r['config']]=r
for c in ['Sym8-1024-HT','Sym8-1024-Emp','Sym8-2048-HT','E8-Core1024','Sym8-512-HT']:
    r=last.get(c)
    if r: out.append(f"| {c} | {r['sqnr_db']} | {r['rms_pct']} | {r['lut_kb']} |")
out.append('| Sym8-1024 orig (exp101) | 10.480 | 29.92 | 16.0 |')
for r in tr:
    if r.get('kind')=='exactness': out.append(f"- {r['config']} exactness vs brute: {r['code_mismatch']} mismatches / {r['checked']}.")
out.append('')
# Step1 modules
out.append('### Step 1b — 6-module quality (mean3 dB vs EXL3; + = beats EXL3)')
out.append('')
cfgs=['Sym8-1024-HT','Sym8-1024-Emp','Sym8-2048-HT','E8-Core1024','GScale2006','GScale2069']
mods=[]
for r in s1:
    if r['key'] not in mods: mods.append(r['key'])
def modname(k): return k.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
hdr='| module | v95(exp101) | Sym1024(exp101) | '+' | '.join(cfgs)+' |'
out.append(hdr)
out.append('|---|---:|---:|'+'---:|'*len(cfgs))
v95={}; s1024={}
for l in open('../exp_opt101/results/step3_101.jsonl'):
    r=json.loads(l)
    if r['run']=='v95': v95[r['key']]=r['mean3']
    if r['run']=='Sym8-1024': s1024[r['key']]=r['mean3']
S1={}
for r in s1:
    if 'error' not in r: S1[(r['key'],r['run'])]=r
for key in mods:
    cells=[]
    for c in cfgs:
        r=S1.get((key,c)); cells.append(f"{r['mean3']:+.2f}" if r else '-')
    out.append(f"| {modname(key)} | {v95.get(key,float('nan')):+.2f} | {s1024.get(key,float('nan')):+.2f} | "+" | ".join(cells)+" |")
out.append('')
for c in cfgs:
    rs=[S1[(k,c)] for k in mods if (k,c) in S1]
    if rs:
        out.append(f"- {c}: 6-mod mean3 avg {statistics.mean(r['mean3'] for r in rs):+.3f} dB, beats EXL3 {sum(1 for r in rs if r['mean3']>0)}/6, mean BCD_s {statistics.mean(r['bcd_s'] for r in rs):.2f}, max RMS {max(r['rms'] for r in rs)}, biterr0={all(r['bit_error']==0.0 for r in rs)}.")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s |')
out.append('|---|---|---:|---:|---:|---:|---:|')
for key in mods:
    for c in cfgs:
        r=S1.get((key,c))
        if r: out.append(f"| {modname(key)} | {c} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']} | {r['bcd_s']} |")
out.append('')
# Step2 kernels
def lastb(shape,lab):
    rs=[r for r in ker if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==lab]
    return rs[-1] if rs else None
def cell(shape,lab):
    r=lastb(shape,lab); return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}" if r else '-'
out.append('### Step 2 — cold-cache kernels + WHT closure')
out.append('')
out.append('| shape | HT load | HT T32U8 | HT T32U4 | HT T16U8 | 2048 T32U8 | 2048 T32U4 | GS2006 T32 | BF16* |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for shape in ['q','k','gate','down']:
    out.append(f"| {shape} | {cell(shape,'HT_load')} | {cell(shape,'HT_T32U8g')} | {cell(shape,'HT_T32U4g')} | {cell(shape,'HT_T16U8g')} | {cell(shape,'HT2048_T32U8g')} | {cell(shape,'HT2048_T32U4g')} | {cell(shape,'GS2006_T32g')} | {cell(shape,'BF16matvec_Sym8-256')} |")
out.append('*BF16 from exp101 driver101.jsonl (labeled; re-measured in exp101).')
par={}
for r in ker:
    if r.get('kind')=='parity': par[(r['shape'],r['label'])]=r
for lab in ['Sym1024HT_fp16x','Sym1024HT_fp32x','Sym2048HT_fp16x','GScale2006_fp16x']:
    rs=[v for (s,l),v in par.items() if l==lab]
    if rs: out.append(f"- parity {lab}: worst cos {min(r['cos'] for r in rs):.8f}, worst rel_L2 {max(r['rel_L2'] for r in rs):.2e}, worst maxdiff {max(r['maxdiff'] for r in rs):.2e}")
wht={}
for r in ker:
    if r.get('kind')=='wht': wht[(r['what'],r.get('N',r.get('M')))]=r['median_us']
pre4=wht.get(('pre',4096)); pre12=wht.get(('post',12288))
preN=wht.get(('pre',12288)); postM={m:wht.get(('post',m)) for m in (1024,4096,12288)}
sc4=wht.get(('svscale_half',4096)); sc12=wht.get(('svscale_half',12288))
out.append('')
out.append(f"- WHT measured: pre4096 {pre4}us, pre12288 {preN}us, post1024/4096/12288 = {postM.get(1024)}/{postM.get(4096)}/{postM.get(12288)}us, svscale+half 4096 {sc4}us / 12288 {sc12}us.")
def best_us(shape,pfx,labs):
    vals=[]
    for l in labs:
        r=lastb(shape,f'{pfx}_{l}')
        if r: vals.append(r['median_us'])
    return min(vals) if vals else 0
for nm,pfx,labs in [('Sym8-1024-HT','HT',['T32U8g','T32U4g','T32U2g','T16U8g','T8U8g','T32U8lds','T32U8L1']),
                    ('Sym8-2048-HT','HT2048',['T32U8g','T32U4g','T16U8g','T32U8lds']),
                    ('GScale2006','GS2006',['T32g','T32lds','T16g'])]:
    gemv=sum(cnt*best_us(s,pfx,labs) for s,cnt in [('q',72),('k',72),('gate',144),('down',36)])
    shared_pre=108*(pre4 or 0)+36*(preN or 0)
    scales=216*(sc4 or 0)+36*(sc12 or 0)
    post=72*(postM.get(4096) or 0)+72*(postM.get(1024) or 0)+144*(postM.get(12288) or 0)+36*(postM.get(4096) or 0)
    tot=(gemv+shared_pre+scales+post)/1000
    out.append(f"- {nm}: GEMV {gemv/1000:.2f}ms + shared-pre(144) {shared_pre/1000:.2f} + svscale(252) {scales/1000:.2f} + post(252) {post/1000:.2f} = TOTAL {tot:.2f} ms/tok ({1000/tot:.0f} tok/s).")
for r in bon:
    if r.get('kind')=='bonus': out.append(f"- Bonus per-16w 4-bit scale on {r['key']}: plain {r['sq_plain_1024HT']} dB -> {r['sq_per16scale_4bit']} dB (+{r['gain_db']} dB at 2.25bpw) -- 16-weight dynamic range is worth ~0.9dB Euclidean.")
def res102(pat):
    rs=[r for r in aud2 if r.get('kind')=='resource102' and pat in r['name'] and 'ILi1E' in r['name']]
    return rs[-1] if rs else None
for lab,pat in [('Sym2048 T32U8g','Li2048ELi0ELi8'),('Sym2048 T32U4g','Li2048ELi0ELi4'),('GS2006 T32g','gs2006_kernelILi1ELi32ELi0'),('HT T32U4g(1024)','Li1024ELi0ELi4'),('HT T32U8g(1024)','Li1024ELi0ELi8')]:
    r=res102(pat)
    if r: out.append(f"- resources {lab}: VGPRs {r['vgpr']}, SGPRs {r['sgpr']}, priv {r['priv']}, spill {r['spillV']}, occ~{r['occ_est']}.")
open(f'{RES}/tables102.md','w').write('\n'.join(out)+'\n')
print('tables102 written')
