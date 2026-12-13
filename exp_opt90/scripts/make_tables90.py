"""Generate exp90 tables programmatically from exp90/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,os
RES='../exp_opt90/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
swaps=load('swaps90.jsonl'); audit=load('audit90.jsonl'); bake=load('bakeoff90.jsonl')
gate=load('step1_gate90.jsonl'); fp=load('fastpack90.jsonl'); capt=load('capture_timing90.jsonl')
out=[]
out.append('### Part A.1 C4-val family swaps (v89 -> EXL3 family only; same 20460 tokens as exp89)')
out.append('')
base=[r for r in swaps if r['run']=='base_v89'][0]
out.append(f"base_v89: PPL {base['c4_ppl']:.3f} / KLD {base['c4_kld']:.4f} (teacher PPL {base['teacher_ppl']:.3f})")
out.append('')
out.append('| swap ->EXL3 | C4 PPL | C4 KLD | dPPL | dKLD |')
out.append('|---|---:|---:|---:|---:|')
for r in swaps:
    if r['run']=='base_v89': continue
    assert abs((r['c4_ppl']-base['c4_ppl'])-r['dppl'])<0.002 and abs((r['c4_kld']-base['c4_kld'])-r['dkld'])<0.0002, r
    out.append(f"| {r['family']} | {r['c4_ppl']:.3f} | {r['c4_kld']:.4f} | {r['dppl']:+.3f} | {r['dkld']:+.4f} |")
out.append('')
out.append('### Part A.2 10-module audit (v89 vs EXL3)')
out.append('')
out.append('| module | D_WT2 | D_C4 | D_C4_bulk | cos(calWT2,evalC4) | cos(calWT2,evalWT2) |')
out.append('|---|---:|---:|---:|---:|---:|')
for r in sorted(audit,key=lambda x:x['key']):
    out.append(f"| {r['key']} | {r['delta_WT2']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_C4_bulk']:+.3f} | {r['cos_calWT2_evalC4']:.4f} | {r['cos_calWT2_evalWT2']:.4f} |")
out.append('')
seen=set(); pr=[]
for r in bake:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
out.append('### Part B c4-train bake-off summaries (10 diag modules; vs EXL3)')
out.append('')
out.append('| cfg | mean D_WT2 (wins) | mean D_WT2_bulk | mean D_C4 (wins) | mean D_C4_bulk | maxRMS% | maxBCD_s |')
out.append('|---|---:|---:|---:|---:|---:|---:|')
for run in ['C0','C1','C2','C3']:
    rs=[r for r in pr if r['run']==run]
    out.append(f"| {run} | {statistics.mean(r['delta_WT2'] for r in rs):+.3f} ({sum(r['delta_WT2']>0 for r in rs)}/10) | {statistics.mean(r['delta_WT2_bulk'] for r in rs):+.3f} | {statistics.mean(r['delta_C4'] for r in rs):+.3f} ({sum(r['delta_C4']>0 for r in rs)}/10) | {statistics.mean(r['delta_C4_bulk'] for r in rs):+.3f} | {max(r['rms'] for r in rs)*100:.2f} | {max(r['bcd_sec'] for r in rs):.2f} |")
c4=[r for r in pr if r['run']=='C4cal512']
if c4:
    c0={r['key']:r for r in pr if r['run']=='C0'}
    out.append('')
    out.append('C4cal512 vs C0 (4 modules):')
    out.append('')
    out.append('| module | dWT2 diff | dC4 diff |')
    out.append('|---|---:|---:|')
    for r in sorted(c4,key=lambda x:x['key']):
        b=c0[r['key']]
        out.append(f"| {r['key']} | {r['delta_WT2']-b['delta_WT2']:+.3f} | {r['delta_C4']-b['delta_C4']:+.3f} |")
out.append('')
if fp:
    f=fp[0]
    out.append('### Part C.1 fast packer (L0 down payload, 786,432 groups; bit-identical)')
    out.append('')
    out.append(f"- pack: ref {f['ref_pack_s']:.2f}s -> fast {f['fast_pack_s']:.2f}s ({f['ref_pack_s']/f['fast_pack_s']:.1f}x); unpack: ref {f['ref_unpack_s']:.2f}s -> fast {f['fast_unpack_s']:.2f}s ({f['ref_unpack_s']/f['fast_unpack_s']:.1f}x); encode: ref {f['ref_encode_s']:.2f}s -> fast {f['fast_encode_s']:.2f}s ({f['ref_encode_s']/f['fast_encode_s']:.1f}x)")
    out.append(f"- equality: pack={f['pack_equal']}, unpack={f['unpack_equal']}, encode={f['encode_equal']} (bit-for-bit)")
    out.append('')
if capt:
    c=capt[0]
    out.append('### Part C.1 capture profiling (cal256_C4train, all inputs, batch=2/4)')
    out.append('')
    out.append(f"- Pass A (attn/o/mlp all layers, batch2): {c['passA_attn_o_mlp_s']}s; Pass B down (6 groups batch4): {c['down_total_s']}s; total measured {c['total_capture_s']}s vs exp89 2654s ({c['exp89_capture_s']/c['total_capture_s']:.1f}x faster; still above 400s target - down-gram FLOPs/transfers dominate)")
    out.append('')
if gate:
    g=gate[0]
    out.append('### Stage 1 gate verdict')
    out.append('')
    out.append(f"- winner={g['winner']} (balanced score {g['scores'][g['winner']]}), cal_mode={g['cal_mode']} (cal512 gain {g['cal512_gain_vs_cal256']:+.3f} dB < +0.20)")
    out.append(f"- legs: {g['legs']}")
    out.append(f"- speed projection: {g['speed']} (gate <=1800s)")
    out.append(f"- **STAGE2_TRIGGERED={g['STAGE2_TRIGGERED']}**")
    out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables90.md','w').write(text)
print(text[:2000])
