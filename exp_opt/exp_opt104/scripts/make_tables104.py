"""exp104 tables from exp104/results/*.jsonl ONLY (+ labeled exp101 refs)."""
import json,re,statistics
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
aud0=load('step0_audit.jsonl'); s3=load('step3_104.jsonl'); ker=load('kernel104.jsonl'); aud=load('audit104.jsonl')
out=[]
out.append('### Step 0 — exact 252-matrix / 144-fused-launch audit')
out.append('')
for r in aud0:
    if r.get('kind')=='audit_counts':
        out.append(f"- n_matrices={r['n_matrices']} (72 q/o + 72 k/v + 72 gate/up + 36 down), params={r['params']:,}, packed={r['packed_mb']} MB @2.00630bpw (assert 1730-1750), BF16={r['bf16_gb']} GB.")
        out.append(f"- exp101 Sym8-1024 GEMV: wrong-gatecount {r['sym1024_wrong_ms']}ms -> corrected {r['sym1024_correct_ms']}ms. exp103 trellis (T32LDS only): V2-L14 {r.get('V2-L14-ICDF')}ms, V4 {r.get('V4-L16-Sym4')}ms, V1 {r.get('V1-L16')}ms (252-count).")
out.append('- Fused 144 launches = 36 QKV[6144,4096] + 36 O[4096,4096] + 36 Gate+Up[24576,4096] + 36 Down[4096,12288]. BF16 true ~24.3ms/tok (ticket; our fused BF16 measured in kernel104.jsonl).')
out.append('')
out.append('### Step 1 — Col256 6-module quality (mean3 dB vs EXL3)')
out.append('')
v95={}; semp={}
for l in open('../exp_opt101/results/step3_101.jsonl'):
    r=json.loads(l)
    if r['run']=='v95': v95[r['key']]=r['mean3']
for l in open('../exp_opt102/results/step1_102.jsonl'):
    r=json.loads(l)
    if r.get('run')=='Sym8-1024-Emp': semp[r['key']]=r['mean3']
S3={(r['key'],r['run']):r for r in s3 if 'error' not in r}
mods=[]
for r in s3:
    if r['key'] not in mods: mods.append(r['key'])
def modname(k): return k.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
out.append('| module | v95 | Emp102 | V2L14 iter0->post | V4 iter0->post | V2L12 iter0->post |')
out.append('|---|---:|---:|---:|---:|---:|')
for key in mods:
    cells=[]
    for run in ['V2-L14-ICDF-Col256','V4-L16-Sym4-Col256','V2-L12-ICDF-Col256']:
        r=S3.get((key,run)); cells.append(f"{r['iter0_mean3']:+.2f}->{r['mean3']:+.2f}" if r else '-')
    out.append(f"| {modname(key)} | {v95.get(key,float('nan')):+.2f} | {semp.get(key,float('nan')):+.2f} | {cells[0]} | {cells[1]} | {cells[2]} |")
for run in ['V2-L14-ICDF-Col256','V4-L16-Sym4-Col256','V2-L12-ICDF-Col256']:
    rs=[S3[k] for k in S3 if k[1]==run]
    if rs:
        out.append(f"- {run}: 6-mod avg mean3 {statistics.mean(r['mean3'] for r in rs):+.3f} dB, beats EXL3 {sum(1 for r in rs if r['mean3']>0)}/6, mean solve {statistics.mean(r['solve_s'] for r in rs):.1f}s, max RMS {max(r['rms'] for r in rs)}, BCDgain avg {statistics.mean(r['bcd_gain'] for r in rs):+.3f} dB, biterr max {max(r['bit_error'] for r in rs):.1e}.")
for r in s3:
    if r.get('run')=='Tile16x16-iter0':
        out.append(f"- 16x16 control {modname(r['key'])}: iter0 mean3 {r['mean3']:+.3f} (plain encode, no LDLQ) vs Col256 iter0 above -- Col256 >> 16x16.")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for key in mods:
    for run in ['V2-L14-ICDF-Col256','V4-L16-Sym4-Col256','V2-L12-ICDF-Col256']:
        r=S3.get((key,run))
        if r: out.append(f"| {modname(key)} | {run} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']} | {r['bcd_s']} | {r['solve_s']} |")
out.append('')
def lastb(shape,lab):
    rs=[r for r in ker if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==lab]
    return rs[-1] if rs else None
def cell(shape,lab):
    r=lastb(shape,lab); return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}" if r else '-'
out.append('### Step 2 — Col256 kernels (median us / eff GB/s; fused-Had128 epilogue in-kernel for SK1)')
out.append('')
out.append('| shape | V2L14 SK1 | V2L14 SK4+epi | V4 SK1 | V4 SK4+epi | BF16 (corr. run) |')
out.append('|---|---:|---:|---:|---:|---:|')
for shape in ['q','k','gate','down','QKV','O','GateUp']:
    out.append(f"| {shape} | {cell(shape,'V2-L14-ICDF_SK1')} | {cell(shape,'V2-L14-ICDF_SK4')} | {cell(shape,'V4-L16-Sym4_SK1')} | {cell(shape,'V4-L16-Sym4_SK4')} | {cell(shape,'BF16_V2-L14-ICDF')} |")
par={}
for r in ker:
    if r.get('kind')=='parity': par[(r['shape'],r['label'])]=r
rs=list(par.values())
if rs: out.append(f"- parity (28 pairs): worst cos {min(r['cos'] for r in rs):.8f}, worst rel_L2 {max(r['rel_L2'] for r in rs):.2e}, worst maxdiff {max(r['maxdiff'] for r in rs):.2e}.")
pre2={}
for r in ker:
    if r.get('kind')=='whtpre': pre2[r['N']]=r
for N_,r in pre2.items():
    out.append(f"- pre-WHT N={N_}: old {r['old_us']}us -> pre2 {r['pre2_us']}us.")
def bestf(vname,sk):
    tot=0
    for s in ['QKV','O','GateUp','down']:
        r=lastb(s,f'{vname}_SK{sk}')
        epi=lastb(s,f'{vname}_epiSK{sk}')
        tot+=36*((r['median_us'] if r else 0)+(epi['median_us'] if epi else 0))
    return tot
pre_shared=108*pre2.get(4096,{}).get('pre2_us',0)+36*pre2.get(12288,{}).get('pre2_us',0)
for vname in ['V2-L14-ICDF','V4-L16-Sym4']:
    for sk in (1,4):
        gemv=bestf(vname,sk)
        tot=(gemv+pre_shared)/1000
        out.append(f"- {vname} SK{sk}: GEMV(fused144) {gemv/1000:.2f}ms + shared-pre2 {pre_shared/1000:.2f}ms = TOTAL {tot:.2f} ms/tok ({1000/tot:.0f} tok/s linear).")
bf_fused=sum(36*lastb(s,'BF16_V2-L14-ICDF')['median_us'] for s in ['QKV','O','GateUp','down'] if lastb(s,'BF16_V2-L14-ICDF'))/1000
out.append(f"- BF16 fused projection (measured rows): {bf_fused:.1f} ms/tok (ticket true BF16 ~24.3ms).")
def reslab(pat):
    rs=[r for r in aud if r.get('kind')=='resource104' and pat in r['name']]
    return rs[-1] if rs else None
for lab,pat in [('Col256 V2L14 SK1','col256_kernelILi4ELi1E'),('Col256 V2L14 SK4','col256_kernelILi4ELi4E'),('Col256 V4 SK1','col256_kernelILi5ELi1E'),('Col256 V4 SK4','col256_kernelILi5ELi4E'),('epilogue','col256_epilogue'),('wht_pre2','wht_pre2')]:
    r=reslab(pat)
    if r: out.append(f"- resources {lab}: VGPRs {r['vgpr']}, SGPRs {r['sgpr']}, priv {r['priv']}, spill {r['spillV']}, occ~{r['occ_est']}.")
open(f'{RES}/tables104.md','w').write('\n'.join(out)+'\n')
print('tables104 written')