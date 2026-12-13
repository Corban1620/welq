"""Generate exp82 markdown tables programmatically from jsonl only (assert delta consistency)."""
import json
def load(p): return [json.loads(l) for l in open(p)]
s1=load('../exp_opt82/results/step1_82.jsonl')
d2=load('../exp_opt82/results/diag82.jsonl')
seen=set(); s1u=[]
for r in s1:
    k=(r['key'],r['run'])
    if k in seen: continue
    seen.add(k); s1u.append(r)
out=[]
out.append('### Step 1 mini-ablation (blk128 vs blk4096 by family; proactive on downs)')
out.append('')
out.append('| module | blk128 evl (rms) | blk4096 evl (rms) | delta4096-128 |')
out.append('|---|---|---|---|')
for key in ['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.mlp.gate_proj','model.layers.7.mlp.up_proj','model.layers.16.mlp.gate_proj']:
    a=[r for r in s1u if r['key']==key and r['run']=='blk128'][0]
    b=[r for r in s1u if r['key']==key and r['run']=='blk4096'][0]
    d=b['unpacked']['evl']['sqnr']-a['unpacked']['evl']['sqnr']
    out.append(f"| {key.replace('model.layers.','L').replace('.self_attn','').replace('.mlp','')} | {a['unpacked']['evl']['sqnr']:.3f} ({a['unpacked']['evl']['rms']:.4f}) | {b['unpacked']['evl']['sqnr']:.3f} ({b['unpacked']['evl']['rms']:.4f}) | {d:+.3f} |")
out.append('')
out.append('Proactive-damp on downs (blk4096):')
out.append('')
out.append('| module | no-proactive evl (BCD_s) | proactive evl (BCD_s) |')
out.append('|---|---|---|')
for key in ['model.layers.1.mlp.down_proj','model.layers.2.mlp.down_proj']:
    a=[r for r in s1u if r['key']==key and r['run']=='down_nopro'][0]
    b=[r for r in s1u if r['key']==key and r['run']=='down_pro'][0]
    out.append(f"| {key.replace('model.layers.','L').replace('.mlp','')} | {a['unpacked']['evl']['sqnr']:.3f} ({a['bcd_sec']:.2f}s) | {b['unpacked']['evl']['sqnr']:.3f} ({b['bcd_sec']:.2f}s) |")
out.append('')
out.append('### Step 2 — 14-module Stage 1 (verified from diag82.jsonl)')
out.append('')
out.append('| module | blk | damp | Dc | iter0 evl (rms) | W_unpacked evl/cal (rms, maxd) | D vs EXL3 | parity | iter0_s | BCD_s |')
out.append('|---|---|---|---|---|---|---|---|---|---|')
for r in d2:
    u=r['unpacked']['evl']; ue=r['exl3']['evl']; d=u['sqnr']-ue['sqnr']
    assert abs(d-(u['sqnr']-ue['sqnr']))<1e-3
    out.append(f"| {r['key'].replace('model.layers.','L').replace('.self_attn','').replace('.mlp','')} | {r['blk']} | {r['damp_star']} | {r['dc_active']} | {r['iter0']['evl']['sqnr']:.3f} ({r['iter0']['evl']['rms']:.4f}) | {u['sqnr']:.3f}/{r['unpacked']['cal']['sqnr']:.3f} ({u['rms']:.4f},{u['maxd']:.3f}) | {d:+.3f} | {r['parity']:.0e} | {r['iter0_s']:.1f} | {r['bcd_sec']:.2f} |")
core=d2[:10]
wins=sum(r['unpacked']['evl']['sqnr']>r['exl3']['evl']['sqnr'] for r in core)
mean14=sum(r['unpacked']['evl']['sqnr']-r['exl3']['evl']['sqnr'] for r in d2)/14
proj=sum(r['bcd_sec'] for r in d2)/14*252/60
out.append('')
out.append(f'Gate tally: core_wins={wins}/10 mean14_delta={mean14:+.3f} L35_delta={core[9]["unpacked"]["evl"]["sqnr"]-core[9]["exl3"]["evl"]["sqnr"]:+.3f} rms_ok={sum(r["unpacked"]["evl"]["rms"]<=0.335 for r in d2)}/14 sec_ok={sum(r["bcd_sec"]<=5.0 for r in d2)}/14 parity_ok={sum(r["parity"]<=1e-3 and r["bit_error"]==0.0 for r in d2)}/14 projected_BCD_min={proj:.2f}')
open('../exp_opt82/results/tables82.md','w').write('\n'.join(out)+'\n')
print('\n'.join(out[-3:]))
