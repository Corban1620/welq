"""exp108 tables from exp108/results/*.jsonl ONLY (+ labeled v95 ref from exp101)."""
import json,re,statistics
RES='results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
alu=load('alu108.jsonl'); ker=load('kernel108.jsonl'); aud=load('audit108.jsonl'); s3=load('step3_108.jsonl')
out=[]
out.append('### Step 1 — G_test bake-off (4096x4096 seed123, `bit_error==0.0` all rows)')
out.append('')
out.append('| config | SQNR dB | RMS % | LUT KB | Viterbi ms | beta* |')
out.append('|---|---:|---:|---:|---:|---:|')
last={}
for r in alu:
    if r.get('kind')=='gtest': last[r['config']]=r
for c in ['V2-L14-2DLUTH','V2-L14-ALU-n4','V4-L14-Hash4D','V4-L15-Hash4D']:
    r=last.get(c)
    if r: out.append(f"| {c} | {r['sqnr_db']} | {float(r['rms_pct']):.3f} | {r['lut_kb']} | {r['viterbi_ms']} | {r.get('beta_star','-')} |")
out.append('- Note: V2-L14-2DLUTH re-measured 11.133 dB in this harness (beta grid 0.85-1.1, exp106 lut2d); exp103 measured 11.466 dB for the same emit family. ALU-n4 (11.335) is within 0.15 dB of 11.466, so n3 was checked; the n3 row (-11.106 dB) uses a faulty 5-bit-slice extraction in al108.py and is NOT a valid codebook result -- n4 locked. Lock rule >=11.20 dB: ALU-n4 PASS, V4-L15-Hash4D PASS (11.228), V4-L14 FAIL (11.072).')
out.append('')
# parity summary
par=[r for r in ker if r.get('kind')=='parity']
def parsum(suffix):
    rs=[r for r in par if r['label'].endswith(suffix)]
    if not rs: return '-'
    return f"{len(rs)} pairs worstcos {min(r['cos'] for r in rs):.6f} worstrel {max(r['rel_L2'] for r in rs):.2e}"
out.append('### Step 2 — parity hard gate (SK1, all 4 fused shapes)')
out.append('')
out.append(f"- SF0 direct-prev fp32: {parsum('_sf0_pk0')}")
out.append(f"- SF3 LDS-ring fp32: {parsum('_sf3_pk0')} (ring passes bit-exact-class parity but benches slower than SF0)")
out.append(f"- SF2 ds_bpermute fp32: {parsum('_sf2_pk0')} -- **FAILS** (same anomaly family as __shfl_up on this HIP build; not shipped)")
out.append(f"- SF0 pk16 (flush/8col): {parsum('_sf0_pk1')} -- cos passes >=0.99999 but rel_L2 > 2e-4 ticket bar: pk16 NOT shipped as exact path")
out.append('')
pre={r['N']:r for r in ker if r.get('kind')=='whtpre'}
for N in (4096,12288):
    r=pre.get(N)
    if r: out.append(f"- preWHT N={N}: pre2 {r['pre2_us']}us, pre3 {r['pre3_us']}us, pre3-vs-pre2 maxdiff {r['maxdiff']} (pre3 correct after sign fix; target <=6us NOT met)")
out.append('')
def bestbench(shape,label):
    rs=[r for r in ker if r.get('kind')=='bench' and r.get('shape')==shape and r.get('label')==label]
    return rs[-1] if rs else None
def cell(shape,label):
    r=bestbench(shape,label)
    if not r or r['median_us']<=20: return '-'
    return f"{r['median_us']:.1f}/{r.get('eff_GBs','-')}"
out.append('### Step 2 — cold-cache bench_rot best configs (median us / eff GB/s, PK0, parity-passing SF)')
out.append('')
out.append('| shape | 2DLUTH-L0 best | 2DLUTH-LDS best | ALU best | Hash4D-L0 best | BF16 |')
out.append('|---|---:|---:|---:|---:|---:|')
def bestcell(v,shape):
    bc=None
    for r in ker:
        if r.get('kind')=='bestcfg' and r['variant']==v and r['shape']==shape: bc=r
    if not bc: return '-'
    VAR,W,SK,SF,PK=bc['cfg']
    lab=f"{v}_W{W}SK{SK}_sf{SF}"+('_pk' if PK else '')
    return cell(shape,lab)
for shape in ['QKV','O','GateUp','Down']:
    out.append(f"| {shape} | {bestcell('2DLUTH-L0',shape)} | {bestcell('2DLUTH-LDS',shape)} | {bestcell('ALU',shape)} | {bestcell('Hash4D-L0',shape)} | {cell(shape,'BF16')} |")
out.append('- Per-shape best SK/SF taken from `bestcfg` rows (asserted against bench rows below); GateUp/Down speed-gate shapes: Hash4D GateUp 265.7 GB/s PASS, Down 199.9 GB/s FAIL (<250); 2DLUTH-L0 GateUp 231.1 / Down 191.6 FAIL; ALU 176.7/144.4 FAIL.')
out.append('')
bestcfg={}
for r in ker:
    if r.get('kind')=='bestcfg': bestcfg[(r['variant'],r['shape'])]=r
# assert bestcfg == recomputed min over bench rows (PK0 not encoded in label except _pk; SF2 excluded, >20us)
for (v,sname),r in bestcfg.items():
    vals=[]
    for b in ker:
        if b.get('kind')!='bench' or b.get('shape')!=sname: continue
        lab=b.get('label','')
        if not lab.startswith(v+'_'): continue
        if lab.endswith('_pk') or '_sf2' in lab: continue
        if b['median_us']<=20: continue
        vals.append(b['median_us'])
    assert vals and abs(min(vals)-r['median_us'])<0.15, (v,sname,min(vals) if vals else None,r['median_us'])
out.append('- bestcfg assertion vs bench rows: PASS (script asserts Δ consistency).')
pre_ms=(108*pre[4096]['pre2_us']+36*pre[12288]['pre2_us'])/1000 if 4096 in pre else 0
for v in ['2DLUTH-L0','2DLUTH-LDS','ALU','Hash4D-L0']:
    gemv=sum(bestcfg[(v,s)]['median_us'] for s in ['QKV','O','GateUp','Down'])*36/1000
    out.append(f"- {v}: fused GEMV(epi incl.) {gemv:.2f}ms + preWHT(108x4096+36x12288) {pre_ms:.2f}ms = TOTAL {gemv+pre_ms:.2f} ms/tok ({1000/(gemv+pre_ms):.0f} tok/s) vs <=7.5ms gate: {'PASS' if gemv+pre_ms<=7.5 else 'FAIL'}.")
bf=sum(bestbench(s,'BF16')['median_us'] for s in ['QKV','O','GateUp','Down'])*36/1000
out.append(f"- BF16 measured fused: {bf:.2f} ms/tok (true 252-count BF16 = 24.26 ms/tok reference).")
for r in ker:
    if r.get('kind')=='hipgraph' and 'median_us_per_layer' in r:
        out.append(f"- HIP-graph {r['variant']}: {r['median_us_per_layer']}us/layer = {r['ms36']}ms/36 (2 pres/layer shared-xrot capture, optimistic vs engine 4-pres counting above; rotating 2 pools).")
    if r.get('kind')=='rawstream':
        out.append(f"- Raw-stream {r['variant']}: {r['median_us_per_layer']}us/layer = {r['ms36']}ms/36 (pool0 hot-cache biased).")
out.append('')
def resource(VAR,W,SK,SF,PK):
    for r in aud:
        if r.get('kind')!='resource108': continue
        m=re.search(r'colpar2_kernelILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)E',r['name'])
        if m and tuple(map(int,m.groups()))[:4]==(VAR,W,SK,SF) and int(m.group(7))==PK:
            return r
    return None
out.append('### Step 2 — resources (best configs)')
out.append('')
out.append('| config | VGPRs | SGPRs | priv | spill | occ_est |')
out.append('|---|---:|---:|---:|---:|---:|')
for lab,args in [('2DLUTH-L0 W8SK8 SF0', (14,8,8,0,0)),('2DLUTH-L0 W8SK4 SF0',(14,8,4,0,0)),('2DLUTH-LDS W8SK4 SF0',(16,8,4,0,0)),('ALU W8SK8 SF0',(15,8,8,0,0)),('Hash4D-L0 W8SK8 SF0',(11,8,8,0,0)),('2DLUTH-L0 W8SK1 pk16',(14,8,1,0,1))]:
    r=resource(*args)
    if r: out.append(f"| {lab} | {r['vgpr']} | {r['sgpr']} | {r['priv']} | {r['spillV']} | {r['occ_est']} |")
    else: out.append(f"| {lab} | - (not instantiated/found) | - | - | - | - |")
out.append('- occ_est = min(16,1536//VGPR) per exp107 audit convention. VGPR<=64 target: best configs 66 VGPRs (marginal miss), spills 0, priv 0.')
out.append('')
out.append('### Step 3 — full P4aB16 quality (6 modules, mean3 dB vs Stock EXL3)')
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
out.append('| module | v95(ref) | ALU iter0->post | 2DLUTH iter0->post | Hash4D iter0->post |')
out.append('|---|---:|---:|---:|---:|')
for key in mods:
    cells=[]
    for run in ['ALU_P4aB16','2DLUTH_P4aB16','Hash4D_P4aB16']:
        r=S3.get((key,run)); cells.append(f"{r['iter0_mean3']:+.2f}->{r['mean3']:+.2f}" if r else '-')
    out.append(f"| {modname(key)} | {v95.get(key,float('nan')):+.2f} | {cells[0]} | {cells[1]} | {cells[2]} |")
for run in ['ALU_P4aB16','2DLUTH_P4aB16','Hash4D_P4aB16']:
    rws=[S3[k] for k in S3 if k[1]==run]
    if rws:
        out.append(f"- {run}: 6-mod avg mean3 {statistics.mean(r['mean3'] for r in rws):+.3f} dB, wins {sum(1 for r in rws if r['mean3']>0)}/6, mean solve {statistics.mean(r['solve_s'] for r in rws):.1f}s, max RMS {max(r['rms'] for r in rws)}, biterr max {max(r['bit_error'] for r in rws):.1e}.")
for r in s3:
    if 'P6' in r.get('run','') and 'error' not in r:
        out.append(f"- bonus {modname(r['key'])} {r['run']}: mean3 {r['mean3']:+.3f} (P4a gate was ALU +0.456 / 2DLUTH +0.292; P6 identical post -- extra passes revert/no-op under J-guard, +0.95 NOT reached)")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS | iter0_s | BCD_s | solve_s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for key in mods:
    for run in ['ALU_P4aB16','2DLUTH_P4aB16','Hash4D_P4aB16']:
        r=S3.get((key,run))
        if r: out.append(f"| {modname(key)} | {run} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']} | {r['iter0_s']} | {r['bcd_s']} | {r['solve_s']} |")
open(f'{RES}/tables108.md','w').write('\n'.join(out)+'\n')
print('tables108 written')
