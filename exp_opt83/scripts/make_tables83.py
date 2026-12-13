"""Generate exp83 report tables programmatically from metrics83.jsonl + hf_v83.json (asserted)."""
import json, statistics
recs=[json.loads(l) for l in open('../exp_opt83/results/metrics83.jsonl')]
hf=json.load(open('../exp_opt83/results/hf_v83.json'))
assert len(recs)==252
for r in recs:
    d=r['sqnr_hcal_unpacked']-r['exl3_sqnr_hcal']
    assert abs(d-r['delta_db'])<1e-3, (r['key'],d,r['delta_db'])
out=[]
out.append('### Head-to-head WT2 (20x1024, 20,460 tokens)')
out.append('')
out.append('| model | PPL | KLD |')
out.append('|---|---:|---:|')
out.append('| BF16 teacher | 10.213 | 0.0000 |')
out.append(f"| **WELQ-Sphere exp83 (packed 2.00629 bpw, unpacked from disk)** | **{hf['wt2_student_ppl']:.3f}** | **{hf['wt2_kld_nats']:.4f}** |")
out.append('| Stock EXL3 2.00 bpw | 12.096 | 0.3116 |')
out.append('| exp55 (prior packable baseline) | 14.293 | 0.6012 |')
out.append('')
out.append('### Per-projection summary (252 modules, H_cal)')
out.append('')
out.append('| proj | n | SQNR mean/min | RMS mean/max | mean D dB | wins |')
out.append('|---|---|---|---|---|---|')
for kind in ['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']:
    rs=[r for r in recs if r['kind']==kind]
    out.append(f"| {kind} | {len(rs)} | {statistics.mean(r['sqnr_hcal_unpacked'] for r in rs):.3f} / {min(r['sqnr_hcal_unpacked'] for r in rs):.3f} | {statistics.mean(r['rms_full'] for r in rs)*100:.2f}% / {max(r['rms_full'] for r in rs)*100:.2f}% | {statistics.mean(r['delta_db'] for r in rs):+.3f} | {sum(r['delta_db']>0 for r in rs)}/{len(rs)} |")
out.append('')
out.append('### Top 15 worst modules (WELQ - EXL3, H_cal SQNR)')
out.append('')
out.append('| module | WELQ SQNR | EXL3 SQNR | D dB | RMS | maxd |')
out.append('|---|---:|---:|---:|---:|---:|')
for r in sorted(recs,key=lambda x:x['delta_db'])[:15]:
    out.append(f"| {r['key']} | {r['sqnr_hcal_unpacked']:.3f} | {r['exl3_sqnr_hcal']:.3f} | {r['delta_db']:+.3f} | {r['rms_full']*100:.2f}% | {r['maxd']:.3f} |")
out.append('')
outl=[r for r in recs if r['maxd']>0.5]
out.append(f"max|dW|>0.5 outliers: {len(outl)}" + (': '+', '.join(f"{r['key']}={r['maxd']:.3f}" for r in sorted(outl,key=lambda x:-x['maxd'])[:10]) if outl else ''))
text='\n'.join(out)+'\n'
open('../exp_opt83/results/tables83.md','w').write(text)
print(text)
print('mean RMS',round(statistics.mean(r['rms_full'] for r in recs)*100,3),'max RMS',round(max(r['rms_full'] for r in recs)*100,3),
      'n>35%',sum(r['rms_full']>0.35 for r in recs),'meanD',round(statistics.mean(r['delta_db'] for r in recs),3),
      'wins',sum(r['delta_db']>0 for r in recs),'dc_active',sum(1 for r in recs if r.get('dc_active')))
