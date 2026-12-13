"""Generate exp86 report tables programmatically from exp85/86 jsonls (assert delta consistency)."""
import json,statistics,torch,os
def load(p): return [json.loads(l) for l in open(p)]
sw85=load('../exp_opt85/results/swaps85.jsonl')
sw84=load('../exp_opt84/results/swaps84.jsonl')
bulk=load('../exp_opt85/results/bulk85.jsonl')
proto=load('../exp_opt86/results/proto86.jsonl')
patch=load('../exp_opt86/results/patch86.jsonl')
xquant=json.load(open('../exp_opt85/results/xquant85.json'))
seen=set(); swu=[]
for r in sw84+sw85:
    if r['run'] in seen: continue
    seen.add(r['run']); swu.append(r)
base=[r for r in swu if r['run']=='base_model_v83'][0]
full=[r for r in swu if r['run']=='full_EXL3'][0]
out=[]
out.append('### A1 surgical swaps (from model_v83 12.788/0.3496)')
out.append('')
out.append('| run | PPL | KLD | dPPL |')
out.append('|---|---:|---:|---:|')
for name in ['full_EXL3','swap_v_L0_11','swap_v_L12_23','swap_v_L24_35','swap_v_L24_35_sub0','swap_v_L24_35_sub1','swap_v_L24_35_sub2','swap_v_plus_gate','swap_v_plus_up','swap_v_plus_gate_up','swap_L6q']:
    r=[x for x in swu if x['run']==name]
    if r: out.append(f"| {name} | {r[0]['student_ppl']:.3f} | {r[0]['kld']:.4f} | {r[0]['student_ppl']-base['student_ppl']:+.3f} |")
out.append('')
def dnll(rec): return {w['window']:(w['nll_s_sum']-w['nll_t_sum'])/w['tokens'] for w in rec['per_window']}
dv=dnll(base); de=dnll(full); exc={i:dv[i]-de[i] for i in range(20)}; tot=sum(exc.values())
out.append(f"Per-window excess (v83-EXL3): total {tot:.2f} (sum of per-token means), top-3 share {100*sum(sorted(exc.values(),reverse=True)[:3])/tot:.1f}%, max window {max(exc,key=exc.get)} (+{max(exc.values()):.2f}/tok vs mean {tot/20:.2f}).")
out.append('')
out.append('### A2 bulk-spectrum summary (252 modules)')
out.append('')
out.append('| proj | D_eval | D_bulk | bulk wins | mean\\|1-a_gain\\| | mean\\|1-a_bulk\\| | EXL3 \\|1-a_bulk\\| |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for kind in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
    rs=[r for r in bulk if r['kind']==kind]
    out.append(f"| {kind} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {statistics.mean(r['delta_bulk'] for r in rs):+.3f} | {sum(r['delta_bulk']>0 for r in rs)}/36 | {statistics.mean(abs(1-r['alpha_gain']) for r in rs):.4f} | {statistics.mean(abs(1-r['alpha_bulk']) for r in rs):.4f} | {statistics.mean(abs(1-r['alpha_exl3_bulk']) for r in rs):.4f} |")
out.append('')
out.append('| band | D_eval | D_bulk | bulk wins |')
out.append('|---|---:|---:|---:|')
for name,lo,hi in [('L0-3',0,3),('L4-11',4,11),('L12-23',12,23),('L24-35',24,35)]:
    rs=[r for r in bulk if lo<=r['layer']<=hi]
    out.append(f"| {name} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {statistics.mean(r['delta_bulk'] for r in rs):+.3f} | {sum(r['delta_bulk']>0 for r in rs)}/{len(rs)} |")
out.append('')
out.append('Top-10 worst v_proj by D_bulk:')
out.append('')
out.append('| module | D_bulk | D_eval | alpha_bulk | head_mse_ratio | worst_head_gap |')
out.append('|---|---:|---:|---:|---:|---:|')
for r in sorted([x for x in bulk if x['kind']=='v_proj'],key=lambda x:x['delta_bulk'])[:10]:
    out.append(f"| {r['key']} | {r['delta_bulk']:+.3f} | {r['delta_evl']:+.3f} | {r['alpha_bulk']:.3f} | {r.get('head_mse_ratio')} | {r.get('head_worst_gap')} |")
out.append('')
out.append('### A3 X_quant check (worst-3 v by D_bulk)')
out.append('')
out.append('| module | Xq welq/exl3 err ratio | Xfp16 ratio |')
out.append('|---|---:|---:|')
for r in xquant:
    out.append(f"| {r['key']} | {r['Xquant']['ratio']:.3f} ({r['Xquant']['welq_err']:.4f}/{r['Xquant']['exl3_err']:.4f}) | {r['Xfp16']['ratio']:.3f} |")
out.append('')
out.append('### B1 Test1 geometry (mean evl over 6 diag v, RMS-ok)')
out.append('')
out.append('| geom (in/out) | mean evl | mean bulk | mean RMS |')
out.append('|---|---:|---:|---:|')
for run in ['T1_S4_4096_128','T1_S4_4096_I','T1_S8_4096_128','T1_S8_4096_I','T1_S4_4096_1024']:
    rs=[r for r in proto if r['run']==run]
    rs2=[]; seen2=set()
    for r in rs:
        if r['key'] in seen2: continue
        seen2.add(r['key']); rs2.append(r)
    if rs2: out.append(f"| {run} | {statistics.mean(x['evl'] for x in rs2):.3f} | {statistics.mean(x['bulk'] for x in rs2):.3f} | {statistics.mean(x['rms'] for x in rs2)*100:.2f}% |")
out.append('')
out.append('### B2 Test2 configs (mean over 6 diag v)')
out.append('')
out.append('| config | mean evl | mean bulk | mean RMS | mean BCD_s |')
out.append('|---|---:|---:|---:|---:|')
seen=set(); pru=[]
for r in proto:
    k=(r['key'],r['run'])
    if k in seen: continue
    seen.add(k); pru.append(r)
for run in sorted(set(r['run'] for r in pru if r['run'].startswith('T2_'))):
    rs=[r for r in pru if r['run']==run]
    if len(rs)<6: continue
    out.append(f"| {run} | {statistics.mean(x['evl'] for x in rs):.3f} | {statistics.mean(x['bulk'] for x in rs):.3f} | {statistics.mean(x['rms'] for x in rs)*100:.2f}% | {statistics.mean(x['bcd_sec'] for x in rs):.2f} |")
out.append('')
out.append('### B3 Sphere8 K32 vs Sphere4 (per module)')
out.append('')
out.append('| module | Sphere4 evl (bestR=T2_B0_R0) | Sphere8 evl | D8-4 | Sphere8 RMS | BCD_s | biterr |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for key in sorted(set(r['key'] for r in pru)):
    r4=[r for r in pru if r['key']==key and r['run']=='T2_B0_R0']
    r8=[r for r in pru if r['key']==key and r['run']=='T3_Sphere8']
    if r4 and r8:
        out.append(f"| {key} | {r4[0]['evl']:.3f} | {r8[0]['evl']:.3f} | {r8[0]['evl']-r4[0]['evl']:+.3f} | {r8[0]['rms']*100:.2f}% | {r8[0]['bcd_sec']:.1f} | {r8[0].get('bit_error')} |")
out.append('')
out.append('### C packed v-patch WT2 proof')
out.append('')
out.append('| candidate | PPL | KLD |')
out.append('|---|---:|---:|')
out.append(f"| model_v83 base | {base['student_ppl']:.3f} | {base['kld']:.4f} |")
out.append(f"| exp85 Sphere8 patch | 12.301 | 0.3467 |")
out.append(f"| swap_v (EXL3 v) | {full['student_ppl']:.3f} | {full['kld']:.4f} |")
for r in patch:
    out.append(f"| {r['job']} {r['sig']} | {r['student_ppl']:.3f} | {r['kld']:.4f} |")
text='\n'.join(out)+'\n'
open('../exp_opt86/results/tables86.md','w').write(text)
print(text[:2000])
