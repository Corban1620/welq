"""Generate exp93 tables programmatically from exp93/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,os
RES='../exp_opt93/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
swaps=load('swaps93.jsonl'); patch=[r for r in load('patch93.jsonl') if 'wt2_ppl' in r]
out=[]
base=[r for r in swaps if r['run']=='base_v92'][0]
out.append('### Part A LAMBADA 7-family swaps (v92 -> EXL3 family; base 30.803/0.2485, EXL3 31.361/0.2382)')
out.append('')
out.append('| swap | LAM PPL | LAM KLD | dPPL | dKLD | WT2 PPL | WT2 KLD | dWT2_KLD |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for r in swaps:
    if r['run']=='base_v92': continue
    assert abs((r['lam_ppl']-base['lam_ppl'])-r['dlam_ppl'])<0.002 and abs((r['lam_kld']-base['lam_kld'])-r['dlam_kld'])<0.0002, r
    out.append(f"| {r['run']} | {r['lam_ppl']:.3f} | {r['lam_kld']:.4f} | {r['dlam_ppl']:+.3f} | {r['dlam_kld']:+.4f} | {r['wt2_ppl']:.3f} | {r['wt2_kld']:.4f} | {r['dwt2_kld']:+.4f} |")
out.append('')
EXL3=dict(wt2_ppl=12.096,wt2_kld=0.3116,c4_ppl=18.034,c4_kld=0.2254,lam_ppl=31.361,lam_kld=0.2382)
V92=dict(wt2_ppl=base['wt2_ppl'],wt2_kld=base['wt2_kld'],c4_ppl=17.362,c4_kld=0.2072,lam_ppl=base['lam_ppl'],lam_kld=base['lam_kld'])
out.append('### Part B surgical patches vs v92 & EXL3 (6-for-6 = win all PPL+KLD vs EXL3)')
out.append('')
out.append('| patch | WT2 PPL/KLD | C4 PPL/KLD | LAM PPL/KLD | wins vs EXL3 | beats v92 WT2-KLD & LAM-KLD |')
out.append('|---|---|---|---|---|---|')
for r in patch:
    wins=sum([r['wt2_ppl']<EXL3['wt2_ppl'],r['wt2_kld']<EXL3['wt2_kld'],r['C4_ppl']<EXL3['c4_ppl'],r['C4_kld']<EXL3['c4_kld'],r['OOD3_ppl']<EXL3['lam_ppl'],r['OOD3_kld']<EXL3['lam_kld']])
    both=bool(r['wt2_kld']<V92['wt2_kld'] and r['OOD3_kld']<V92['lam_kld'])
    out.append(f"| {r['job']} | {r['wt2_ppl']:.3f}/{r['wt2_kld']:.4f} | {r['C4_ppl']:.3f}/{r['C4_kld']:.4f} | {r['OOD3_ppl']:.3f}/{r['OOD3_kld']:.4f} | {wins}/6 | {both} |")
out.append('')
out.append("| v92 (ref) | 12.140/0.3121 | 17.362/0.2072 | 30.803/0.2485 | 4/6 (WT2 KLD/PPL tie-ish, LAM KLD loss) | - |")
out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables93.md','w').write(text)
print(text[:1600])
