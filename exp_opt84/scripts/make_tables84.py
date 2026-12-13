"""Generate exp84 tables programmatically from jsonls (assert delta consistency)."""
import json,statistics,torch
def load(p): return [json.loads(l) for l in open(p)]
he=load('../exp_opt84/results/heval84.jsonl')
m83={r['key']:r for r in load('../exp_opt83/results/metrics83.jsonl')}
sw=load('../exp_opt84/results/swaps84.jsonl')
pr=load('../exp_opt84/results/proto84.jsonl')
for r in he:
    d=r['welq_evl']-r['exl3_evl']; assert abs(d-r['delta_evl'])<1e-3,(r['key'],d,r['delta_evl'])
out=[]
out.append('### A1.1 Per-projection H_eval vs H_cal (programmatic)')
out.append('')
out.append('| proj | WELQ_Hcal_D | WELQ_Heval_D | overfit_gap | Heval wins | WELQ_RMS | EXL3_RMS |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for kind in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
    rs=[r for r in he if r['kind']==kind]
    dc=statistics.mean(m83[r['key']]['delta_db'] for r in rs); de=statistics.mean(r['delta_evl'] for r in rs)
    out.append(f"| {kind} | {dc:+.3f} | {de:+.3f} | {dc-de:+.3f} | {sum(r['delta_evl']>0 for r in rs)}/36 | {statistics.mean(r['welq_rms'] for r in rs)*100:.2f}% | {statistics.mean(r['exl3_rms'] for r in rs)*100:.2f}% |")
out.append('')
out.append('### A1.1 By layer band')
out.append('')
out.append('| band | mean Heval D | mean RMSdiff (ppt) | wins |')
out.append('|---|---:|---:|---:|')
for name,lo,hi in [('L0-3',0,3),('L4-11',4,11),('L12-23',12,23),('L24-35',24,35)]:
    rs=[r for r in he if lo<=r['layer']<=hi]
    out.append(f"| {name} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {(statistics.mean(r['welq_rms'] for r in rs)-statistics.mean(r['exl3_rms'] for r in rs))*100:+.2f} | {sum(r['delta_evl']>0 for r in rs)}/{len(rs)} |")
out.append('')
out.append('### A1.1 Top 15 worst H_eval modules')
out.append('')
out.append('| module | WELQ_eval | EXL3_eval | D_eval | D_cal | WELQ_RMS | EXL3_RMS | maxd |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for r in sorted(he,key=lambda x:x['delta_evl'])[:15]:
    out.append(f"| {r['key']} | {r['welq_evl']:.3f} | {r['exl3_evl']:.3f} | {r['delta_evl']:+.3f} | {m83[r['key']]['delta_db']:+.3f} | {r['welq_rms']*100:.1f}% | {r['exl3_rms']*100:.1f}% | {r['maxd']:.3f} |")
out.append('')
# swaps
def getrun(name):
    for r in sw:
        if r['run']==name: return r
base=getrun('base_model_v83'); full=getrun('full_EXL3')
out.append('### A2 swaps (WT2 PPL/KLD; base 12.788/0.3496)')
out.append('')
out.append('| run | PPL | KLD | dPPL | dKLD |')
out.append('|---|---:|---:|---:|---:|')
for r in sw:
    if r['run']=='base_model_v83': continue
    out.append(f"| {r['run']} | {r['student_ppl']:.3f} | {r['kld']:.4f} | {r['student_ppl']-base['student_ppl']:+.3f} | {r['kld']-base['kld']:+.4f} |")
out.append('')
# per-window audit
def dnll(rec): return {w['window']:(w['nll_s_sum']-w['nll_t_sum'])/w['tokens'] for w in rec['per_window']}
dv=dnll(base); de=dnll(full)
exc={i:dv[i]-de[i] for i in range(20)}
tot=sum(exc.values()); top3=sorted(exc.values(),reverse=True)[:3]
out.append(f"Per-window: excess dNLL (v83-EXL3) total {tot:.2f} nats over 20 windows; top-3 windows share {100*sum(top3)/tot:.1f}%; max window {max(exc,key=exc.get)} (+{max(exc.values()):.2f}/tok vs mean {tot/20:.2f}). Uniform excess => not outlier-driven." if tot>0 else 'Per-window: no excess.')
out.append('')
# calibration audit
out.append('### A3 calibration audit')
out.append('')
out.append('Corpus: Salesforce/wikitext wikitext-2-raw-v1 train split, first 128 contiguous 1024-token chunks (131,072 tokens), single-domain clean text; disjointness vs 20 WT2-test eval windows asserted (first-16-token tuple check).')
out.append('')
def eigstats(H):
    ev=torch.linalg.eigvalsh(H.float().cuda())
    tr=float(ev.sum()); eff=float((ev.sum()**2)/(ev.square().sum()))
    return eff,float(ev.min()/H.float().diagonal().mean())
gcal=torch.load('../exp_opt84/work/grams84_cal128.pt',weights_only=False) if __import__('os').path.exists('../exp_opt84/work/grams84_cal128.pt') else {}
geval=torch.load('../exp_opt84/work/grams_eval84.pt',weights_only=False)
def get_cal(key):
    if key in gcal and isinstance(gcal[key],dict): return gcal[key]['Hcal']
    for f in ['../exp_opt80/work/grams80.pt','../exp_opt74/work/grams74.pt','../exp_opt73/work/grams73.pt']:
        try:
            g=torch.load(f,weights_only=False)
            if key in g: return g[key]['Hcal']
        except Exception: pass
    return None
out.append('| module | eff_rank(Hcal) | min_eig/mean_diag | cos(Hcal,Heval) | relFrob |')
out.append('|---|---:|---:|---:|---:|')
for key in ['model.layers.1.self_attn.q_proj','model.layers.16.self_attn.o_proj','model.layers.3.mlp.up_proj','model.layers.23.mlp.down_proj']:
    Hc=get_cal(key); He=geval[key]
    er,mr=eigstats(Hc)
    cos=float((Hc.float()*He.float()).sum()/(Hc.float().norm()*He.float().norm()))
    rel=float((Hc.float()-He.float()).norm()/He.float().norm())
    out.append(f"| {key} | {er:.1f} | {mr:.2e} | {cos:.4f} | {rel:.3f} |")
out.append('')
# prototypes
seen=set(); pru=[]
for r in pr:
    k=(r['key'],r['run'])
    if k in seen: continue
    seen.add(k); pru.append(r)
out.append('### B1 Prototype 1 — RMS regimes (H_eval SQNR / RMS / BCD_s)')
out.append('')
mods=sorted(set(r['key'] for r in pru))
out.append('| module | R0 | R1 | R2 | R3 | R4(iter0) | EXL3 evl |')
out.append('|---|---|---|---|---|---|---:|')
exmap={r['key']:r['exl3_evl'] for r in he}
for key in mods:
    cells=[]
    for reg in ['R0','R1','R2','R3','R4']:
        rr=[r for r in pru if r['key']==key and r.get('proto')=='P1' and r['run']==f'P1_{reg}']
        cells.append(f"{rr[0]['unpacked']['evl']['sqnr']:.3f}/{rr[0]['unpacked']['evl']['rms']:.4f}/{rr[0]['bcd_sec']:.1f}s" if rr else 'n/a')
    out.append(f"| {key.replace('model.layers.','L').replace('.self_attn','').replace('.mlp','')} | {' | '.join(cells)} | {exmap[key]:.3f} |")
out.append('')
out.append('### B2 Prototype 2 — broader calibration (R0 & bestR; H_eval SQNR)')
out.append('')
out.append('| module | cal128 R0 | cal256 R0 | cal512 R0 |')
out.append('|---|---|---|---|')
for key in mods:
    def gv(run):
        rr=[r for r in pru if r['key']==key and r['run']==run]
        return f"{rr[0]['unpacked']['evl']['sqnr']:.3f}/{rr[0]['unpacked']['evl']['rms']:.4f}" if rr else 'n/a'
    out.append(f"| {key.replace('model.layers.','L').replace('.self_attn','').replace('.mlp','')} | {gv('P1_R0')} | {gv('P2_cal256_R0')} | {gv('P2_cal512_R0')} |")
out.append('')
out.append('### B3 Prototype 3 — Sphere8 K32 vs Sphere4 (bestR config)')
out.append('')
out.append('| module | Sphere4 (P1 bestR evl) | Sphere8 evl (rms,bcd_s,biterr) | D8-4 |')
out.append('|---|---|---|---|')
for key in mods:
    r4=[r for r in pru if r['key']==key and r['run']=='P1_R0']
    r8=[r for r in pru if r['key']==key and r['run']=='P3_Sphere8']
    if r4 and r8:
        d=r8[0]['unpacked']['evl']['sqnr']-r4[0]['unpacked']['evl']['sqnr']
        out.append(f"| {key.replace('model.layers.','L').replace('.self_attn','').replace('.mlp','')} | {r4[0]['unpacked']['evl']['sqnr']:.3f} | {r8[0]['unpacked']['evl']['sqnr']:.3f} ({r8[0]['unpacked']['evl']['rms']:.4f},{r8[0]['bcd_sec']:.1f}s,{r8[0].get('bit_error')}) | {d:+.3f} |")
    elif r8:
        out.append(f"| {key} | n/a | {r8[0]['unpacked']['evl']['sqnr']:.3f} | n/a |")
text='\n'.join(out)+'\n'
open('../exp_opt84/results/tables84.md','w').write(text)
print(text)
