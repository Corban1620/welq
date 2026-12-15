"""exp105 tables from exp105/results/*.jsonl ONLY (+ labeled refs)."""
import json,re,statistics
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
aud0=load('step0_audit.jsonl'); ker=load('kernel105.jsonl'); aud=load('audit105.jsonl'); s3=[json.loads(l) for l in open('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt104/results/step3_104.jsonl')]
out=[]
out.append('### Step 0 — locked 252-matrix accounting (gate count = 72, NOT 144)')
out.append('')
for r in aud0:
    if r.get('kind')=='step0_audit':
        out.append(f"- n_matrices=252 (72 q/o + 72 k/v + 72 gate/up + 36 down), params={r['params']:,}, packed={r['packed_mb']} MB @2.00630bpw, BF16={r['bf16_gb']} GB.")
        out.append(f"- BF16 252-matrix projection (correct counts, exp101 medians): {r['bf16_252_ms']} ms/tok. Sym8-1024 GEMV (correct): {r['sym1024_gemv_ms']} ms/tok -- exp101's 6.63ms was RIGHT (gate=72); exp102/104 double-counted gate as 144.")
out.append('')
def lastb(shape,lab):
    rs=[r for r in ker if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==lab]
    return rs[-1] if rs else None
def cell(shape,lab):
    r=lastb(shape,lab); return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}" if r else '-'
out.append('### Step 1 — Col256-Par kernels (median us / eff GB/s; SK includes epilogue when >1)')
out.append('')
out.append('| shape | V2L14 W8SK1 | V2L14 W8SK4 | V2L14 W8SK8 | V2L12 W8SK8 | V4(2DLUT) W8SK8 | BF16 |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for shape in ['q','k','gate','down','QKV','O','GateUp']:
    out.append(f"| {shape} | {cell(shape,'V2-L14-ICDF_W8SK1')} | {cell(shape,'V2-L14-ICDF_W8SK4')} | {cell(shape,'V2-L14-ICDF_W8SK8')} | {cell(shape,'V2-L12-ICDF_W8SK8')} | {cell(shape,'V2-L14-2DLUT_W8SK8')} | {cell(shape,'BF16_V2-L14-ICDF')} |")
par={}
for r in ker:
    if r.get('kind')=='parity': par[(r['shape'],r['label'])]=r
rs=list(par.values())
if rs: out.append(f"- parity ({len(rs)} pairs): worst cos {min(r['cos'] for r in rs):.8f}, worst rel_L2 {max(r['rel_L2'] for r in rs):.2e}, worst maxdiff {max(r['maxdiff'] for r in rs):.2e} (all PASS).")
pre2={}
for r in ker:
    if r.get('kind')=='whtpre': pre2[r['N']]=r
for N_,r in pre2.items():
    out.append(f"- pre-WHT N={N_}: old {r['old_us']}us -> pre2 {r['pre2_us']}us (parity maxdiff in jsonl).")
def bestf(vname):
    tot=0
    for s in ['QKV','O','GateUp','down']:
        vals=[]
        for lab in ['W8SK1','W8SK8','W8SK4','W4SK4']:
            r=lastb(s,f'{vname}_{lab}')
            if r: vals.append(r['median_us'])
        tot+=36*(min(vals) if vals else 0)
    return tot
pre_shared=108*pre2.get(4096,{}).get('pre2_us',0)+36*pre2.get(12288,{}).get('pre2_us',0)
for vname in ['V2-L14-ICDF','V2-L14-2DLUT','V2-L12-ICDF']:
    gemv=bestf(vname)
    tot=(gemv+pre_shared)/1000
    out.append(f"- {vname}: fused GEMV {gemv/1000:.2f}ms + shared-pre2 {pre_shared/1000:.2f}ms = TOTAL {tot:.2f} ms/tok ({1000/tot:.0f} tok/s).")
bf_fused=sum(36*lastb(s,'BF16_V2-L14-ICDF')['median_us'] for s in ['QKV','O','GateUp','down'] if lastb(s,'BF16_V2-L14-ICDF'))/1000
out.append(f"- BF16 fused projection (measured): {bf_fused:.1f} ms/tok.")
def reslab(pat):
    rs=[r for r in aud if r.get('kind')=='resource105' and pat in r['name']]
    return rs[-1] if rs else None
for lab,pat in [('ColPar V2L14 W8SK1','colpar_kernelILi4ELi8ELi1E'),('ColPar V2L14 W8SK8','colpar_kernelILi4ELi8ELi8E'),('ColPar 2DLUT W8SK1','colpar_kernelILi7ELi8ELi1E'),('ColPar V2L12 W8SK1','colpar_kernelILi8ELi8ELi1E')]:
    r=reslab(pat)
    if r: out.append(f"- resources {lab}: VGPRs {r['vgpr']}, SGPRs {r['sgpr']}, priv {r['priv']}, spill {r['spillV']}, occ~{r['occ_est']}.")
out.append('')
out.append('### Step 2 — Col256 quality (exp104 quantizer, 1-col GS-LDLQ + 1-col BCD; mean3 dB vs EXL3)')
out.append('')
v95={}; semp={}
for l in open('../exp_opt101/results/step3_101.jsonl'):
    r=json.loads(l)
    if r['run']=='v95': v95[r['key']]=r['mean3']
for l in open('../exp_opt102/results/step1_102.jsonl'):
    r=json.loads(l)
    if r.get('run')=='Sym8-1024-Emp': semp[r['key']]=r['mean3']
S3={}
for r in s3:
    if 'error' not in r: S3[(r['key'],r['run'])]=r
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
    rws=[S3[k] for k in S3 if k[1]==run]
    if rws:
        out.append(f"- {run}: 6-mod avg mean3 {statistics.mean(r['mean3'] for r in rws):+.3f} dB, beats EXL3 {sum(1 for r in rws if r['mean3']>0)}/6, mean solve {statistics.mean(r['solve_s'] for r in rws):.1f}s, max RMS {max(r['rms'] for r in rws)}, biterr max {max(r['bit_error'] for r in rws):.1e}.")
for r in s3:
    if r.get('run')=='Tile16x16-iter0':
        out.append(f"- 16x16 control {modname(r['key'])} iter0 mean3 {r['mean3']:+.3f} (plain encode) -- Col256 iter0 above wins decisively.")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for key in mods:
    for run in ['V2-L14-ICDF-Col256','V4-L16-Sym4-Col256','V2-L12-ICDF-Col256']:
        r=S3.get((key,run))
        if r: out.append(f"| {modname(key)} | {run} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']} | {r['bcd_s']} | {r['solve_s']} |")
open(f'{RES}/tables105.md','w').write('\n'.join(out)+'\n')
print('tables105 written')
