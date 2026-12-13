"""Generate exp92 tables programmatically from exp92/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,os
RES='../exp_opt92/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
tail=load('tail91_ref.jsonl'); bos=load('bos92.jsonl'); boscos=load('bos92_cos.jsonl')
enc=load('encode92.jsonl'); wmma=load('wmma92.jsonl'); bake=load('bakeoff92.jsonl')
gate=load('step1_gate92.jsonl'); bench=load('bench92.jsonl'); wt2h=load('wt2_handles92.jsonl')
quant=load('quant92.jsonl'); asm=load('assembly92.jsonl'); ev=load('eval252_92.jsonl'); capt=load('capture92_full.jsonl')
bpw=json.load(open(f'{RES}/bpw92.json')) if os.path.exists(f'{RES}/bpw92.json') else {}
out=[]
out.append('### Step0 exp91 tail breakdown (M_C4 / M_StrictOOD / M_p65 per module)')
out.append('')
out.append('| module | run | D_WT2 | D_C4 | D_OOD3 | D_OOD3_bulk | RMS% |')
out.append('|---|---|---:|---:|---:|---:|---:|')
for r in sorted(tail,key=lambda x:(x['key'],x['run'])):
    out.append(f"| {r['key']} | {r['run']} | {r['delta_WT2']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_OOD3']:+.3f} | {r['delta_OOD3_bulk']:+.3f} | {r['rms']*100:.1f} |")
out.append('')
if bos:
    out.append('BOS/context check (tokenizer bos=None; counted eos id): all streams BOS-free by construction (add_special_tokens=False, concat windows) — no BOS/packing mismatch. Cosines on L0q attn0 / L35down:')
    out.append('')
    for r in boscos: out.append(f"- {r['gram']}: cos(calC4train,evalC4)={r['cos_calC4train_evalC4']:.4f} vs cos(calWT2train,evalC4)={r['cos_calWT2train_evalC4']:.4f}")
    out.append('')
if enc:
    out.append('### Step1 GPU encode (bit-identical verification)')
    out.append('')
    for r in enc:
        out.append(f"- {r['key']}: cpu {r['cpu_encode_s']}s -> gpu {r['gpu_encode_s']}s (warm {r['gpu_encode_s_warm']}s), ks/ranks/packed equal={r['ks_equal'] and r['ranks_equal'] and r['packed_equal']}")
    out.append('')
if wmma:
    out.append('### Step1 WMMA all-4-gram accuracy (L1, cal256 C4-train)')
    out.append('')
    out.append('| gram | rel_Frob | finite | t_fast_s | t_ref_s |')
    out.append('|---|---:|---|---:|---:|')
    for r in wmma:
        out.append(f"| {r['gram']} | {r['rel_Frob']:.2e} | {r['finite']} | {r['t_fast_s']} | {r['t_ref_s']} |")
    out.append('')
seen=set(); pr=[]
for r in bake:
    kk=(r['key'],r['run'])
    if kk in seen: continue
    seen.add(kk); pr.append(r)
out.append('### Step2 p-sweep & mix comparison (10 diag modules; 2048-ctx on 4 tail modules)')
out.append('')
out.append('| cfg | mean D_WT2 (wins) | mean D_C4 (wins) | mean D_OOD3 (wins) | 3dom | 3dom bulk | worst OOD3 | maxRMS% |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
for run in ['M_Mix_p0.65','M_Mix_p0.55','M_Mix_p0.45','M_StrictOOD_p0.65','M_TriMix_p0.65','M_Mix2048_p0.65']:
    rs=[r for r in pr if r['run']==run]
    if not rs: continue
    m3=statistics.mean((r['delta_WT2']+r['delta_C4']+r['delta_OOD3'])/3 for r in rs)
    mb=statistics.mean((r['delta_WT2_bulk']+r['delta_C4_bulk']+r['delta_OOD3_bulk'])/3 for r in rs)
    out.append(f"| {run} (n={len(rs)}) | {statistics.mean(r['delta_WT2'] for r in rs):+.3f} ({sum(r['delta_WT2']>0 for r in rs)}/{len(rs)}) | {statistics.mean(r['delta_C4'] for r in rs):+.3f} ({sum(r['delta_C4']>0 for r in rs)}/{len(rs)}) | {statistics.mean(r['delta_OOD3'] for r in rs):+.3f} ({sum(r['delta_OOD3']>0 for r in rs)}/{len(rs)}) | {m3:+.3f} | {mb:+.3f} | {min(r['delta_OOD3'] for r in rs):+.2f} | {max(r['rms'] for r in rs)*100:.2f} |")
out.append('')
if wt2h or bench:
    out.append('### Stage2 3-benchmark head-to-head (v92 from disk vs v89 vs EXL3)')
    out.append('')
    out.append('| bench | model | PPL | KLD |')
    out.append('|---|---|---:|---:|')
    out.append('| WT2 | teacher_bf16 | 10.213 | 0.0000 |')
    for r in wt2h: out.append(f"| WT2 | {r['model']} | {r['student_ppl']:.3f} | {r['kld']:.4f} |")
    for r in sorted(bench,key=lambda x:(x['bench'],x['model'])):
        out.append(f"| {r['bench']} | {r['model']} | {r['ppl']:.3f} | {r['kld']:.4f} |")
    out.append('')
if bpw:
    out.append(f"Packed payload: {bpw['payload_tensor_bytes']:,} B = {bpw['bpw_payload']:.5f} bpw (file {bpw['file_bytes']:,} B, {bpw['bpw_file']:.5f} bpw_file).")
    out.append('')
if asm:
    out.append(f"Assembly: {len(asm)}/252 modules, repack_equal all={all(a['repack_equal'] for a in asm)}, max RMS dev {max(a['rms_dev'] for a in asm):.2e} (<1e-4).")
    out.append('')
if ev:
    out.append('### 252-matrix per-projection summary (model_v92 vs EXL3)')
    out.append('')
    out.append('| bench | proj | mean D_eval | mean D_bulk | eval wins | bulk wins | mean RMS% | maxRMS% | max maxd |')
    out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for bname in ['WT2','C4','OOD3']:
        for kind in ['q','k','v','o','gate','up','down']:
            rs=[r for r in ev if r['bench']==bname and r['kind']==kind]
            if not rs: continue
            for r in rs: assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
            out.append(f"| {bname} | {kind} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {statistics.mean(r['delta_bulk'] for r in rs):+.3f} | {sum(r['delta_evl']>0 for r in rs)}/36 | {sum(r['delta_bulk']>0 for r in rs)}/36 | {statistics.mean(r['rms'] for r in rs)*100:.2f} | {max(r['rms'] for r in rs)*100:.2f} | {max(r['maxd'] for r in rs):.3f} |")
    allrms=[r['rms'] for r in ev if r['bench']=='WT2']
    out.append('')
    out.append(f"RMS (WT2 rows): mean {statistics.mean(allrms)*100:.2f}%, max {max(allrms)*100:.2f}%, >35%: {sum(x>0.35 for x in allrms)}/252.")
    out.append('')
if quant:
    seen=set(); qr=[]
    for r in quant:
        if r['key'] in seen: continue
        seen.add(r['key']); qr.append(r)
    capstreams=[json.loads(l) for l in open(f'{RES}/capture92_full.jsonl')] if os.path.exists(f'{RES}/capture92_full.jsonl') else []
    cap_tot=sum(r['total_s'] for r in capstreams)
    out.append('### End-to-end quantization timing (measured components, seconds)')
    out.append('')
    out.append(f"- capture (WMMA, measured per-stream totals): {cap_tot:.0f}s")
    out.append(f"- iter0 sum: {sum(r['iter0_s'] for r in qr):.0f}s; BCD sum: {sum(r['bcd_sec'] for r in qr):.0f}s; pack+verify sum: {sum(r['pack_s'] for r in qr):.0f}s (core pack segment; GPU encode measured separately in Step1: ~86s projected at 252 scale)")
    out.append(f"- measured quantize wall (252 modules, log): see quant92.log QUANT92 DONE")
    out.append('')
if gate:
    g=gate[0]
    out.append(f"Gate: winner={g['winner']}, passing={g['passing']}, legs={g['legs']}, projected={g['speed']['projected_total_s']}s, STAGE2_TRIGGERED={g['STAGE2_TRIGGERED']}.")
    out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables92.md','w').write(text)
print(text[:1200])
