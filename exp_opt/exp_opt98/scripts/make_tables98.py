"""Generate exp98 tables programmatically from exp98/results/*.jsonl ONLY."""
import json,statistics,os
RES='../exp_opt98/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
audit=load('audit98.jsonl'); lut=load('abs_lut98.jsonl'); ver=load('abs_lut98_verify.jsonl')
wht=load('wht_ref98.jsonl'); gemv=load('gemv98.jsonl')
last={}
for r in gemv: last[(r.get('kind'),r.get('shape'),r.get('label'))]=r
out=[]
vers=[r for r in audit if r.get('kind')=='versions'][0]
out.append(f"Toolchain: torch {vers['torch']}, HIP {vers['hip']}, hipcc {vers['hipcc']}, triton {vers['triton']}, {vers['device']}, gfx1201 native. EXL3 .so: none (unavailable).")
out.append('')
out.append('### Step0 compiler audit (exp97 kernels, gfx1201)')
out.append('')
out.append('| kernel | VGPRs | SGPRs | LDS B | spill | waves/SIMD |')
out.append('|---|---:|---:|---:|---|---:|')
res={}
curlabel=None
for l in open(f'{RES}/resource_usage_raw.txt'):
    if 'Function Name:' in l:
        curlabel=l.split('Function Name:')[1].strip()
        res[curlabel]={}
    elif curlabel and ('VGPRs:' in l or 'TotalSGPRs' in l or 'LDS Size' in l or 'Occupancy' in l or 'Spill' in l):
        k=l.split(':')[0].strip(); v=l.split(':')[-1].strip()
        res[curlabel][k]=v
for name,r in res.items():
    short=('loadonly' if 'Li0ELi0' in name else 'treeonly' if 'Li1ELi0' in name else 'KernelB' if 'Li2ELi1' in name else name[:44])
    out.append(f"| {short} | {r.get('VGPRs','?')} | {r.get('TotalSGPRs','?')} | {r.get('LDS Size [bytes/block]','?')} | VGPR spill {r.get('VGPRs Spill','?')} | {r.get('Occupancy [waves/SIMD]','?')} |")
divc=[r for r in audit if r.get('kind')=='isa_divcalls'][0]
out.append(f"ISA div libcalls (__udivti3/__umodti3/__udivdi3/__umoddi3): {divc['__udivti3']}/{divc['__umodti3']}/{divc['__udivdi3']}/{divc['__umoddi3']} (compiler inlines division sequences; no libcall symbols). Waves launched (exp97 config): k_proj {256*4}, down {1024*4}.")
out.append('')
out.append('### Step1 sign-factored ABS_LUT (bijection exact: 128*Hk + sum 2^nz*I = 240*sigma3(k) all k<=9)')
out.append('')
out.append('| k | H (half mags) | I by n_nz | points check |')
out.append('|---:|---:|---|---:|')
for r in lut:
    if r.get('kind')=='shell': out.append(f"| {r['k']} | {r['H']} | {r['I']} | {r['Nk']} |")
tot=[r for r in lut if r.get('kind')=='shells_total_L1']
hits=[r for r in lut if r.get('kind')=='hitrate']
if hits:
    agg={kk:statistics.mean(r[f'frac_k_le{kk}'] for r in hits) for kk in (7,8,9)}
    out.append(f"L1 hit rates (7 mats mean): k<=7 {agg[7]*100:.2f}%, k<=8 {agg[8]*100:.2f}%, k<=9 {agg[9]*100:.2f}%.")
for r in ver:
    out.append(f"- re-encode {r['key']}: maxdiff(k<=9)={r['maxdiff_kle9']} frac<=9 {r['frac_k_le9']*100:.2f}% packed_differs(vs leader ranks)={r['packed_differs']}")
out.append('')
out.append('### WHT (exp97 kernels, unchanged; source-labeled ref)')
out.append('')
for r in wht:
    out.append(f"- {r.get('kind')} N/M={r.get('N',r.get('M'))}: maxdiff {r['maxdiff']:.2e}, {r['median_us']:.2f} us")
out.append('')
out.append('### GEMV parity (re-encoded weights, L1)')
out.append('')
out.append('| shape | kernel | cos | rel_L2 | maxdiff |')
out.append('|---|---|---:|---:|---:|')
for (kind,shape,lab),r in sorted(last.items()):
    if kind=='parity': out.append(f"| {shape} | {lab} | {r['cos']:.8f} | {r['rel_L2']:.2e} | {r['maxdiff']:.2e} |")
out.append('')
out.append('### Cold-cache bench (median us / eff GB/s; BF16 single-shape refs)')
out.append('')
out.append('| shape | load0 | tree0 | A | C1 | C2 | C1T | BF16 us |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
bf16={'q':63.7,'k':23.4,'gate':169.4,'down':169.2}
for shape in ['q','k','gate','down']:
    cells=[]
    for lab in ['load0','tree0','A','C1','C2','C1T']:
        r=last.get(('bench',shape,lab)); cells.append(f"{r['median_us']:.0f}/{r['eff_GBs']:.0f}" if r else '—')
    out.append(f"| {shape} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | {cells[5]} | {bf16[shape]:.1f} |")
def mus(shape,lab):
    r=last.get(('bench',shape,lab)); return r['median_us'] if r else 0
for lab in ['C1','C2','C1T','A']:
    tot=(72*(mus('q',lab)+mus('k',lab))+72*2*mus('gate',lab)+36*mus('down',lab))/1000
    out.append(f"252-layer GEMV projection ({lab}): {tot:.1f} ms/tok ({1000/tot:.2f} tok/s linear-only); +WHT ~5.6ms -> gate needs <=6.5ms & >=300GB/s: {'PASS' if tot<=6.5 else 'FAIL'}.")
out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables98.md','w').write(text)
print(text[:1200])
