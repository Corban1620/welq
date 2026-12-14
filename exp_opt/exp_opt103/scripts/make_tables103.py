"""exp103 tables from exp103/results/*.jsonl ONLY (+ labeled exp101/102 refs)."""
import json,re,statistics
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
recon=load('step0_recon.jsonl'); tr=load('trellis103.jsonl'); ker=load('kernel103.jsonl'); aud=load('audit103.jsonl'); s3=load('step3_103.jsonl')
out=[]
out.append('### Step 0 — 9.4ms vs 6.63ms reconciliation (exp101 Sym8-1024 T32U8g medians)')
out.append('')
for r in recon:
    if r.get('kind')=='recon':
        out.append(f"- exp101 formula 72*q+72*k+72*gate+36*down = {r['wrong_ms']} ms (gate undercounted: 72 instead of 144 = 72 gate + 72 up).")
        out.append(f"- Correct 72*q+72*k+144*gate+36*down = {r['right_ms']} ms (matches exp102 9.4ms class). Root cause: gate_proj count error in exp101 projection.")
out.append('')
out.append('### Step 1 — G_test trellis bake-off (4096x4096 seed123)')
out.append('')
last={}
for r in tr:
    if r.get('kind')=='gtest': last[r['config']]=r
out.append('| config | SQNR dB | RMS % | LUT KB | Viterbi ms |')
out.append('|---|---:|---:|---:|---:|')
for c in ['V1-L16','V2-L16-ICDF','V2-L16-2DLUT','V2-L14-ICDF','V4-L16-Sym4']:
    r=last.get(c)
    if r: out.append(f"| {c} | {r['sqnr_db']} | {r['rms_pct']} | {r['lut_kb']} | {r['viterbi_ms']} |")
out.append('| Sphere8 K32 (exp77 B0 ref) | 10.353 | ~31.9 | - | - |')
out.append('Trellis* (Step3 primary) = V2-L14-ICDF (11.464 dB, 11.4s encode); secondary = V4-L16-Sym4 (11.348 dB). V1/V2L16 SQNR-best but 60-125s encodes infeasible for BCD loops.')
out.append('')
def lastb(shape,lab):
    rs=[r for r in ker if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==lab]
    return rs[-1] if rs else None
def cell(shape,lab):
    r=lastb(shape,lab); return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}" if r else '-'
out.append('### Step 2 — cold-cache trellis kernels (median us / eff GB/s)')
out.append('')
out.append('| shape | V2L14 T32LDS | V2L14 T16LDS | V4 T32LDS | V4 T32g | V1 T32LDS | load(V2L14) |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for shape in ['q','k','gate','down','QKV','O','GateUp']:
    out.append(f"| {shape} | {cell(shape,'V2-L14-ICDF_T32U8LDS')} | {cell(shape,'V2-L14-ICDF_T16U8LDS')} | {cell(shape,'V4-L16-Sym4_T32U8LDS')} | {cell(shape,'V4-L16-Sym4_T32U8g')} | {cell(shape,'V1-L16_T32U8LDS')} | {cell(shape,'V2-L14-ICDF_load')} |")
par={}
for r in ker:
    if r.get('kind')=='parity': par[(r['shape'],r['label'])]=r
for lab in ['V2-L14-ICDF_fp32x','V4-L16-Sym4_fp32x','V1-L16_fp32x','V2-L14-ICDF_fp16x']:
    rs=[v for (s,l),v in par.items() if l==lab]
    if rs: out.append(f"- parity {lab}: worst cos {min(r['cos'] for r in rs):.8f}, worst rel_L2 {max(r['rel_L2'] for r in rs):.2e}, worst maxdiff {max(r['maxdiff'] for r in rs):.2e}")
wht={}
for r in ker:
    if r.get('kind')=='wht': wht[(r['what'],r.get('N',r.get('M')))]=r['median_us']
pre4=wht.get(('pre',4096),0); pre12=wht.get(('pre',12288),0)
post={m:wht.get(('post',m),0) for m in (1024,4096,6144,12288,24576)}
sc4=wht.get(('svscale_half',4096),0); sc12=wht.get(('svscale_half',12288),0)
out.append(f"- WHT measured: pre4096 {pre4}us pre12288 {pre12}us; post {post}; svscale+half {sc4}/{sc12}us (launch-bound).")
def best_us(shape,vname):
    labs=['T32U8LDS','T32U8g','T16U8LDS','T16U8g','T8U8LDS','T8U8g','T32U8L1','T32U8fp32x']
    vals=[]
    for l in labs:
        r=lastb(shape,f'{vname}_{l}')
        if r: vals.append(r['median_us'])
    return min(vals) if vals else 0
def bestfx_us(vname):
    return sum(36*best_us(s,vname) for s in ['QKV','O','GateUp','down'])
for vname in ['V2-L14-ICDF','V4-L16-Sym4','V1-L16']:
    gemv_ind=sum(cnt*best_us(s,vname) for s,cnt in [('q',72),('k',72),('gate',144),('down',36)])
    gemv_fused=bestfx_us(vname)
    shared_pre=108*pre4+36*pre12
    svscale=216*sc4+36*sc12
    post_ind=72*post[4096]+72*post[1024]+144*post[12288]+36*post[4096]
    post_fused=36*(post[6144]+post[4096]+post[24576]+post[4096])
    tot_ind=(gemv_ind+shared_pre+svscale+post_ind)/1000
    tot_fused=(gemv_fused+shared_pre+svscale+post_fused)/1000
    out.append(f"- {vname}: GEMV ind {gemv_ind/1000:.2f}ms fused {gemv_fused/1000:.2f}ms; shared-pre {shared_pre/1000:.2f} + svscale {svscale/1000:.2f} + post ind {post_ind/1000:.2f}/fused {post_fused/1000:.2f} -> TOTAL ind {tot_ind:.2f}ms fused {tot_fused:.2f}ms ({1000/tot_fused:.0f} tok/s fused).")
out.append('- BF16 ref: 38.7 ms/tok (exp101 measured). Gate <=7.5ms fused.')
out.append('')
def reslab(pat):
    rs=[r for r in aud if r.get('kind')=='resource103' and pat in r['name']]
    return rs[-1] if rs else None
for lab,pat in [('V1 T32LDS fp16','ILi1ELi32ELi1ELi1ELi1E'),('V2L14 T32LDS fp16','ILi1ELi32ELi1ELi1ELi4E'),('V2L14 T32g fp16','ILi1ELi32ELi0ELi1ELi4E'),('V4 T32LDS fp16','ILi1ELi32ELi1ELi1ELi5E'),('V4 T32g fp16','ILi1ELi32ELi0ELi1ELi5E'),('V2L16ICDF T32LDS fp16','ILi1ELi32ELi1ELi1ELi2E')]:
    r=reslab(pat)
    if r: out.append(f"- resources {lab}: VGPRs {r['vgpr']}, SGPRs {r['sgpr']}, priv {r['priv']}, spill {r['spillV']}, occ~{r['occ_est']}.")
out.append('')
out.append('### Step 3 — 6-module quality (mean3 dB vs EXL3)')
out.append('')
v95={}; s1024={}; semp={}
for l in open('../exp_opt101/results/step3_101.jsonl'):
    r=json.loads(l)
    if r['run']=='v95': v95[r['key']]=r['mean3']
    if r['run']=='Sym8-1024': s1024[r['key']]=r['mean3']
for l in open('../exp_opt102/results/step1_102.jsonl'):
    r=json.loads(l)
    if r.get('run')=='Sym8-1024-Emp': semp[r['key']]=r['mean3']
out.append('| module | v95 | Sym1024(exp101) | Emp(exp102) | V2-L14 iter0->post | V4 iter0->post |')
out.append('|---|---:|---:|---:|---:|---:|')
S3={(r['key'],r['run']):r for r in s3 if 'error' not in r}
mods=[]
for r in s3:
    if r['key'] not in mods: mods.append(r['key'])
def modname(k): return k.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
for key in mods:
    a=S3.get((key,'V2-L14-ICDF')); b=S3.get((key,'V4-L16-Sym4'))
    ca=f"{a['iter0_mean3']:+.2f}->{a['mean3']:+.2f}" if a else '-'
    cb=f"{b['iter0_mean3']:+.2f}->{b['mean3']:+.2f}" if b else '-'
    out.append(f"| {modname(key)} | {v95.get(key,float('nan')):+.2f} | {s1024.get(key,float('nan')):+.2f} | {semp.get(key,float('nan')):+.2f} | {ca} | {cb} |")
for run in ['V2-L14-ICDF','V4-L16-Sym4']:
    rs=[S3[k] for k in S3 if k[1]==run]
    if rs:
        out.append(f"- {run}: 6-mod avg mean3 {statistics.mean(r['mean3'] for r in rs):+.3f} dB, beats EXL3 {sum(1 for r in rs if r['mean3']>0)}/6, mean solve {statistics.mean(r['solve_s'] for r in rs):.1f}s, max RMS {max(r['rms'] for r in rs)}, biterr max {max(r['bit_error'] for r in rs):.1e}.")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for key in mods:
    for run in ['V2-L14-ICDF','V4-L16-Sym4']:
        r=S3.get((key,run))
        if r: out.append(f"| {modname(key)} | {run} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']} | {r['bcd_s']} | {r['solve_s']} |")
open(f'{RES}/tables103.md','w').write('\n'.join(out)+'\n')
print('tables103 written')