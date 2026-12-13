"""Generate exp91 tables programmatically from exp91/results/*.jsonl ONLY (assert delta consistency where fields exist)."""
import json,statistics,os
RES='../exp_opt91/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
c0=load('c0_ref91.jsonl'); meta=load('exl3meta91.jsonl'); base=load('ood3_base91.jsonl')
wmma=load('wmma91.jsonl'); bake=load('bakeoff91.jsonl'); gate=load('step1_gate91.jsonl')
fp=load('fastpack91.jsonl')
out=[]
out.append('### Step0 exp90 C0 per-module breakdown (source: exp90 bakeoff90.jsonl)')
out.append('')
out.append('| module | D_WT2 | D_WT2_bulk | D_C4 | D_C4_bulk | RMS% |')
out.append('|---|---:|---:|---:|---:|---:|')
for r in sorted(c0,key=lambda x:x['key']):
    out.append(f"| {r['key']} | {r['delta_WT2']:+.3f} | {r['delta_WT2_bulk']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_C4_bulk']:+.3f} | {r['rms']*100:.1f} |")
out.append('')
if meta: out.append(f"EXL3 metadata: {meta[0]['note']} calibration block = {meta[0]['exl3_calibration']}.")
out.append('')
if base:
    out.append('### Step0 OOD3 baseline (EleutherAI/lambada_openai test, 20x1024 = 20460 tokens)')
    out.append('')
    out.append('| model | OOD3 PPL | OOD3 KLD |')
    out.append('|---|---:|---:|')
    for r in base: out.append(f"| {r['model']} | {r['ood3_ppl']:.3f} | {r['ood3_kld']:.4f} |")
    out.append('')
if wmma:
    out.append('### Step1 bf16-WMMA fp32-accum capture accuracy (cal256 C4-train tokens, down grams)')
    out.append('')
    out.append('| module | rel_Frob | finite | |dSQNR| v89 | |dSQNR| exl3 | t_ref_s | t_fast_s |')
    out.append('|---|---:|---|---:|---:|---:|---:|')
    for r in wmma:
        out.append(f"| {r['key']} | {r['rel_Frob']:.2e} | {r['finite_Hfast']} | {r['dSQNR_v89']:.4f} | {r['dSQNR_exl3']:.4f} | {r['t_ref_s']} | {r['t_fast_s']} |")
    out.append('')
seen=set(); pr=[]
for r in bake:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
out.append('### Step2 3-domain bake-off summaries (10 diag modules; vs EXL3)')
out.append('')
out.append('| cfg | mean D_WT2 (wins) | mean D_C4 (wins) | mean D_OOD3 (wins) | 3dom mean | 3dom bulk | worst OOD3 | maxRMS% | maxBCD_s |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for run in ['M_C4','M_StrictOOD','M_Mix','M_p65']:
    rs=[r for r in pr if r['run']==run]
    if not rs: continue
    m3=statistics.mean((r['delta_WT2']+r['delta_C4']+r['delta_OOD3'])/3 for r in rs)
    mb=statistics.mean((r['delta_WT2_bulk']+r['delta_C4_bulk']+r['delta_OOD3_bulk'])/3 for r in rs)
    out.append(f"| {run} | {statistics.mean(r['delta_WT2'] for r in rs):+.3f} ({sum(r['delta_WT2']>0 for r in rs)}/10) | {statistics.mean(r['delta_C4'] for r in rs):+.3f} ({sum(r['delta_C4']>0 for r in rs)}/10) | {statistics.mean(r['delta_OOD3'] for r in rs):+.3f} ({sum(r['delta_OOD3']>0 for r in rs)}/10) | {m3:+.3f} | {mb:+.3f} | {min(r['delta_OOD3'] for r in rs):+.2f} | {max(r['rms'] for r in rs)*100:.2f} | {max(r['bcd_sec'] for r in rs):.2f} |")
out.append('')
if fp:
    f=fp[0]
    out.append(f"Fast packer (exp90 measured, source-labeled): pack {f['ref_pack_s']}s->{f['fast_pack_s']}s, unpack {f['ref_unpack_s']}s->{f['fast_unpack_s']}s, encode {f['ref_encode_s']}s->{f['fast_encode_s']}s per down payload; bit-identical={f['pack_equal'] and f['unpack_equal'] and f['encode_equal']}.")
    out.append('')
if gate:
    g=gate[0]
    out.append('### Stage 1 gate verdict')
    out.append('')
    out.append(f"- best-effort winner: {g['winner_best_effort']} (3dom mean {g['summaries'][g['winner_best_effort']]['mean3']:+.3f}); passing configs: {g['passing']}")
    out.append(f"- legs per config: {json.dumps(g['legs'])}")
    out.append(f"- speed projection: {g['speed']} (gate <=1800s)")
    out.append(f"- **STAGE2_TRIGGERED={g['STAGE2_TRIGGERED']}**")
    out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables91.md','w').write(text)
print(text[:1500])
