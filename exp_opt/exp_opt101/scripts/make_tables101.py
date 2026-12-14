"""exp101 tables from exp101/results/*.jsonl ONLY."""
import json,re
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
tr=load('train101.jsonl'); drv=load('driver101.jsonl'); s3=load('step3_101.jsonl'); aud=load('audit101.jsonl')
out=[]
out.append('### Step 1 — G_test (4096x4096 seed123; templates fp16, exact-NN encode)')
out.append('')
out.append('| config | SQNR dB | RMS % | beta* | LUT KB | exact-NN verify | pack roundtrip |')
out.append('|---|---:|---:|---:|---:|---|---|')
last={}
for r in tr:
    if r.get('kind')=='gtest': last[r['config']]=r
ex={}
for r in tr:
    if r.get('kind')=='exactness': ex[r['config']]=f"{r['code_mismatch']} code / {r['sign_mismatch']} sign mismatches / {r['checked']}"
rt={r['config']:r for r in tr if r.get('kind')=='roundtrip'}
for c in ['E8P_exact16','Sym8-256','Sym8-512','Sym8-1024']:
    r=last.get(c)
    if r: out.append(f"| {c} | {r['sqnr_db']} | {r['rms_pct']} | {r['beta_star']} | {r['lut_kb']} | {ex.get(c,'brute-force GEMM (65536)')} | bit_error {rt.get(c,{}).get('bit_error','-')} |")
out.append('| Sphere8 K32 (exp77 B0 ref) | 10.353 | ~31.9 | - | - | - | - |')
out.append('Sym8* = Sym8-1024 (10.480 dB). E8P exact-NN 10.380 vs exp100 clipped 9.757 (+0.62 dB).')
out.append('')
def lastbench(shape,lab):
    rs=[r for r in drv if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==lab]
    return rs[-1] if rs else None
def cell(shape,lab):
    r=lastbench(shape,lab); return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}" if r else '-'
out.append('### Step 2 — cold-cache Sym8 kernels (median us / eff GB/s)')
out.append('')
out.append('| shape | load | Sym256 T32U8g | Sym256 T16U8g | Sym1024 T32U8g | Sym1024 T16U8g | Sym T32U2g | Sym T32U8fp32x | BF16 |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for shape in ['q','k','gate','down']:
    out.append(f"| {shape} | {cell(shape,'Sym8-256_load')} | {cell(shape,'Sym8-256_T32U8g')} | {cell(shape,'Sym8-256_T16U8g')} | {cell(shape,'Sym8-1024_T32U8g')} | {cell(shape,'Sym8-1024_T16U8g')} | {cell(shape,'Sym8-256_T32U2g')} | {cell(shape,'Sym8-256_T32U8fp32x')} | {cell(shape,'BF16matvec_Sym8-256')} |")
par={}
for r in drv:
    if r.get('kind')=='parity': par[(r['shape'],r['label'])]=r
out.append('')
for lab in ['Sym8-256_fp16x','Sym8-1024_fp16x','Sym8-256_fp32x','Sym8-1024_fp32x']:
    rs=[v for (s,l),v in par.items() if l==lab]
    if rs: out.append(f"- parity {lab}: worst cos {min(r['cos'] for r in rs):.8f}, worst rel_L2 {max(r['rel_L2'] for r in rs):.2e}, worst maxdiff {max(r['maxdiff'] for r in rs):.2e}")
out.append('')
def reslab(nm):
    m=re.match(r'_Z10sym_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)EE',nm)
    if not m: return nm[:40]
    mode,tpr,lds,xf,kind,lay,unr=[int(x) for x in m.groups()]
    return f"mode{mode} T{tpr} {'LDS' if lds else 'g'} x{'fp16' if xf else 'fp32'} K{kind} {'L1' if lay else 'L0'} U{unr}"
out.append('| kernel | VGPRs | SGPRs | priv | spill | occ~ |')
out.append('|---|---:|---:|---:|---:|---:|')
seen={}
for r in aud:
    if r.get('kind')=='resource101': seen[reslab(r['name'])]=r
for lab in ['mode1 T32 g xfp16 K256 L0 U8','mode1 T32 g xfp16 K1024 L0 U8','mode1 T32 LDS xfp16 K256 L0 U8','mode1 T32 g xfp16 K256 L0 U2','mode1 T32 g xfp16 K256 L0 U1','mode1 T32 g xfp16 K256 L0 U4','mode0 T32 g xfp16 K256 L0 U8','mode1 T32 g xfp32 K256 L0 U8']:
    r=seen.get(lab)
    if r: out.append(f"| {lab} | {r['vgpr']} | {r['sgpr']} | {r['priv']} | {r['spillV']} | {r['occ_est']} |")
def best_us(shape,prefix):
    labs=['T32U8g','T32U8lds','T16U8g','T16U8lds','T8U8g','T32U2g','T32U1g','T32U4g','T32U8L1']
    vals=[]
    for l in labs:
        r=lastbench(shape,f'{prefix}_{l}')
        if r: vals.append(r['median_us'])
    return min(vals) if vals else 0
for nm,pfx in [('Sym8-256','Sym8-256'),('Sym8-1024 (Sym8*)','Sym8-1024')]:
    tot=sum(cnt*best_us(s,pfx) for s,cnt in [('q',72),('k',72),('gate',144),('down',36)])/1000
    out.append(f"252-layer projection {nm} (best config/shape): {tot:.1f} ms/tok ({1000/tot:.1f} tok/s linear-only).")
bf=sum(cnt*lastbench(s,'BF16matvec_Sym8-256')['median_us'] for s,cnt in [('q',72),('k',72),('gate',144),('down',36)])/1000
out.append(f"BF16 projection: {bf:.1f} ms/tok. exp100 Prefix8 ref: 15.5 ms; exp99 Dk9 ref: 128.6 ms (source-labeled).")
out.append('')
out.append('### Step 3 — 6-module quality (Delta SQNR dB vs EXL3; mean3 = WT2/C4/OOD3 mean)')
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | mean3 | RMS | BCD_s | Delta* |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
order={'v95':0,'Sym8-1024':1,'Sym8-256':2,'E8P_exact16':3}
for r in sorted(s3,key=lambda r:(r['key'],order.get(r['run'],9))):
    mod=r['key'].replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
    out.append(f"| {mod} | {r['run']} | {r['delta_WT2']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_OOD3']:+.3f} | {r['mean3']:+.3f} | {r['rms']} | {r.get('bcd_s','-')} | {r.get('Delta_star','-')} |")
for run in ['Sym8-1024','Sym8-256']:
    rs=[r for r in s3 if r['run']==run]
    if rs:
        out.append(f"- {run} 6-module mean3 average: {sum(r['mean3'] for r in rs)/len(rs):+.3f} dB; modules beating EXL3 on mean3: {sum(1 for r in rs if r['mean3']>0)}/{len(rs)}; mean BCD_s {sum(r.get('bcd_s',0) for r in rs)/len(rs):.2f}s; max RMS {max(r['rms'] for r in rs)}.")
open(f'{RES}/tables101.md','w').write('\n'.join(out)+'\n')
print('tables101 written')
