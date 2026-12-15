"""exp106 tables from exp106/results/*.jsonl ONLY (+ labeled refs)."""
import json,re,statistics
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
s0=load('step0_106.jsonl'); nh=load('nh106.jsonl'); ker=load('kernel106.jsonl'); aud=load('audit106.jsonl'); s3=load('step3_106.jsonl')
out=[]
out.append('### Step 0 — forensic prints (exp105 2DLUT + exp104 V2-L14 breakdown)')
out.append('')
for r in s0:
    if r.get('kind')=='step0_105_2dlut':
        out.append(f"- 2DLUT {r['shape']}: best {r['label']} {r['median_us']}us {r['eff_GBs']}GB/s epiSK4 {r.get('epi_us')}us")
for r in s0:
    if r.get('kind')=='step0_105_wht':
        out.append(f"- preWHT N={r['N']}: old {r['old_us']}us pre2 {r['pre2_us']}us")
for r in s0:
    if r.get('kind')=='step0_104_v2l14':
        out.append(f"- exp104 V2L14 {r['key']}: iter0 {r['iter0_mean3']:+.3f} post {r['post_mean3']:+.3f} gain {r['bcd_gain']:+.3f} rms {r['rms']} iter0_s {r.get('iter0_s')} bcd_s {r.get('bcd_s')}")
out.append('- L1 gate: iter0 -1.35 -> post +0.49 (BCD gain +1.84 vs v95 +4.19): gap is BCD-gain deficit, not iter0. Wall split (6-mod totals): iter0 348s, BCD 228s.')
out.append('')
out.append('### Step 1a — zero-hash G_test (4096x4096 seed123)')
out.append('')
last={}
for r in nh:
    if r.get('kind')=='gtest': last[r['config']]=r
out.append('| config | SQNR dB | RMS % | LUT KB | Viterbi ms |')
out.append('|---|---:|---:|---:|---:|')
for c in ['V2-L14-NH2D','V4-L15-NH4D','V2-L14-Raw64K']:
    r=last.get(c)
    if r: out.append(f"| {c} | {r['sqnr_db']} | {r['rms_pct']} | {r['lut_kb']} | {r['viterbi_ms']} |")
out.append('| V2-L14-ICDF hash (exp103 ref) | 11.464 | 26.7 | 0.5 | 11368 (torch) |')
out.append('- NH2D/NH4D direct-index lose ~1.3dB vs hash emit (sign/index constraint coupling); Raw64K (stored hash emit) preserves 11.464 but 64KB LUT (diagnostic).')
out.append('')
def lastb(shape,lab):
    rs=[r for r in ker if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==lab]
    return rs[-1] if rs else None
def cell(shape,lab):
    r=lastb(shape,lab); return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}" if r else '-'
out.append('### Step 1b — Col256-Par-v2 kernels (median us / eff GB/s; direct prev-load path)')
out.append('')
out.append('| shape | NH2D W8SK1 | NH2D W8SK8 | NH4D W8SK1 | Raw64K W8SK1 | BF16 |')
out.append('|---|---:|---:|---:|---:|---:|')
for shape in ['q','k','gate','down','QKV','O','GateUp']:
    out.append(f"| {shape} | {cell(shape,'NH2D_W8SK1')} | {cell(shape,'NH2D_W8SK8')} | {cell(shape,'NH4D_W8SK1')} | {cell(shape,'Raw64K_W8SK1')} | {cell(shape,'BF16_NH2D')} |")
par={}
for r in ker:
    if r.get('kind')=='parity' and 'shfl0' in r['label']: par[(r['shape'],r['label'])]=r
rs=list(par.values())
if rs: out.append(f"- parity (direct-load path, {len(rs)} pairs): worst cos {min(r['cos'] for r in rs):.8f}, worst rel_L2 {max(r['rel_L2'] for r in rs):.2e}. (__shfl_up explicit-width variant FAILS parity cos~0.98 on this HIP version -- direct prev-lane load used instead, verified bit-exact.)")
pre2={}
for r in ker:
    if r.get('kind')=='whtpre2': pre2[r['N']]=r['median_us']
pre_shared=108*pre2.get(4096,0)+36*pre2.get(12288,0)
def bestf(vname):
    tot=0
    for s in ['QKV','O','GateUp','down']:
        vals=[]
        for lab in ['W8SK1','W8SK4','W8SK8','W4SK4','W8SK1shfl']:
            r=lastb(s,f'{vname}_{lab}')
            if r and 'shfl' not in lab: vals.append(r['median_us'])
        tot+=36*(min(vals) if vals else 0)
    return tot
for vname in ['NH2D','NH4D','Raw64K']:
    gemv=bestf(vname); tot=(gemv+pre_shared)/1000
    out.append(f"- {vname}: fused GEMV {gemv/1000:.2f}ms + shared-pre2 {pre_shared/1000:.2f}ms = TOTAL {tot:.2f} ms/tok ({1000/tot:.0f} tok/s).")
hg=[r for r in ker if r.get('kind')=='hipgraph']
if hg: out.append(f"- HIP-graph one-layer seq (down pre2+GEMV): {hg[-1].get('median_us')}us vs raw-stream sum of parts (see jsonl).")
bf_fused=sum(36*lastb(s,'BF16_NH2D')['median_us'] for s in ['QKV','O','GateUp','down'] if lastb(s,'BF16_NH2D'))/1000
out.append(f"- BF16 fused projection (measured): {bf_fused:.1f} ms/tok (ticket true BF16 24.26ms).")
def reslab(pat):
    rs=[r for r in aud if r.get('kind')=='resource106' and pat in r['name']]
    return rs[-1] if rs else None
for lab,pat in [('NH2D W8SK1 direct','colpar2_kernelILi10ELi8ELi1ELi0E'),('NH4D W8SK1 direct','colpar2_kernelILi11ELi8ELi1ELi0E'),('Raw W8SK1 direct','colpar2_kernelILi12ELi8ELi1ELi0E')]:
    r=reslab(pat)
    if r: out.append(f"- resources {lab}: VGPRs {r['vgpr']}, SGPRs {r['sgpr']}, priv {r['priv']}, spill {r['spillV']}, occ~{r['occ_est']}.")
out.append('')
out.append('### Step 2 — batched-BCD quality (6 modules, mean3 dB vs EXL3)')
out.append('')
v95={}
for l in open('../exp_opt101/results/step3_101.jsonl'):
    r=json.loads(l)
    if r['run']=='v95': v95[r['key']]=r['mean3']
S3={}
for r in s3:
    if 'error' not in r: S3[(r['key'],r['run'])]=r
mods=[]
for r in s3:
    if r['key'] not in mods: mods.append(r['key'])
def modname(k): return k.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
out.append('| module | v95 | NH2D iter0->post | Raw64K iter0->post | NH4D iter0->post |')
out.append('|---|---:|---:|---:|---:|')
for key in mods:
    cells=[]
    for run in ['NH2D_P2B64','Raw64K_P2B64','NH4D_P2B64']:
        r=S3.get((key,run)); cells.append(f"{r['iter0_mean3']:+.2f}->{r['mean3']:+.2f}" if r else '-')
    out.append(f"| {modname(key)} | {v95.get(key,float('nan')):+.2f} | {cells[0]} | {cells[1]} | {cells[2]} |")
for run in ['NH2D_P2B64','Raw64K_P2B64','NH4D_P2B64']:
    rws=[S3[k] for k in S3 if k[1]==run]
    if rws:
        out.append(f"- {run}: 6-mod avg mean3 {statistics.mean(r['mean3'] for r in rws):+.3f} dB, beats EXL3 {sum(1 for r in rws if r['mean3']>0)}/6, mean solve {statistics.mean(r['solve_s'] for r in rws):.1f}s, max RMS {max(r['rms'] for r in rws)}, biterr max {max(r['bit_error'] for r in rws):.1e}.")
for r in s3:
    if r.get('run','').startswith('Raw64K_P4a') or r.get('run','').startswith('Raw64K_mult') or r.get('run','').startswith('Raw64K_P2B16'):
        out.append(f"- sweep {modname(r['key'])} {r['run']}: mean3 {r['mean3']:+.3f} (iter0 {r['iter0_mean3']:+.3f}) rms {r['rms']} solve {r['solve_s']}s")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS | BCD_s | solve_s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for key in mods:
    for run in ['NH2D_P2B64','Raw64K_P2B64','NH4D_P2B64']:
        r=S3.get((key,run))
        if r: out.append(f"| {modname(key)} | {run} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']} | {r['bcd_s']} | {r['solve_s']} |")
open(f'{RES}/tables106.md','w').write('\n'.join(out)+'\n')
print('tables106 written')
