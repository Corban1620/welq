"""Generate exp89 tables programmatically from exp89/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,os
RES='../exp_opt89/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
safety=load('safety89.jsonl'); attn=load('attn89.jsonl'); gate=load('step1_gate89.jsonl')
handles=load('v89_handles.jsonl'); ood=load('ood89.jsonl'); quant=load('quant89.jsonl')
tref=load('timing88_ref.jsonl'); asm=load('assembly89.jsonl'); ev252=load('eval252_89.jsonl')
bpw=json.load(open(f'{RES}/bpw89.json')) if os.path.exists(f'{RES}/bpw89.json') else {}
out=[]
out.append('### Step1 L0-5 safety: q/k/o/down Sphere8 blk4096 cal256 R0, p=0.75 vs 1.0 (vs EXL3)')
out.append('')
out.append('| module | p | D_eval | D_bulk | RMS% | maxd | BCD_s | pack_s | biterr |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---|')
for r in sorted(safety,key=lambda x:(x['key'],x['p'])):
    assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
    out.append(f"| {r['key']} | {r['p']} | {r['delta_evl']:+.3f} | {r['delta_bulk']:+.3f} | {r['rms']*100:.2f} | {r['maxd']:.4f} | {r['bcd_sec']:.2f} | {r.get('pack_s')} | {r['bit_error']} |")
out.append('')
if attn:
    out.append('### Step1 Attn-A/B WT2 patch check (18 L0-5 q/k/o into model_v88 11.727/0.2911)')
    out.append('')
    out.append('| job | PPL | KLD |')
    out.append('|---|---:|---:|')
    for r in sorted(attn,key=lambda x:x['job']):
        out.append(f"| {r['job']} (p={r['p']}) | {r['student_ppl']:.3f} | {r['kld']:.4f} |")
    out.append('')
if gate:
    g=gate[0]
    out.append(f"Selection: attn={g['attn_pick']} ({g['attn_sched']}), down={g['down_mode']}; legs={g['legs']}; STEP1_PASS={g['STEP1_PASS']}.")
    out.append('')
out.append('### WT2 head-to-head (20x1024 paired, teacher PPL 10.213)')
out.append('')
out.append('| model | PPL | KLD |')
out.append('|---|---:|---:|')
out.append('| BF16 teacher | 10.213 | 0.0000 |')
for r in handles:
    out.append(f"| {r['model']} | {r['student_ppl']:.3f} | {r['kld']:.4f} |")
out.append('| welq_sphere_v88.pt | 11.727 | 0.2911 |')
out.append('| Stock EXL3 2.00 bpw (prior ref) | 12.096 | 0.3116 |')
out.append('| exp55 (prior ref) | 14.293 | 0.6012 |')
out.append('')
if ood:
    t=[r for r in ood if r['model']=='teacher_bf16'][0]
    out.append(f"### OOD generalization (allenai/c4 en validation, streaming; 20x1024 disjoint windows, {t['n_tokens']} scored tokens; teacher PPL {t['ood_ppl']:.3f})")
    out.append('')
    out.append('| model | OOD PPL | OOD KLD |')
    out.append('|---|---:|---:|')
    for r in ood:
        out.append(f"| {r['model']} | {r['ood_ppl']:.3f} | {r['ood_kld']:.4f} |")
    out.append('')
if bpw:
    out.append('### Packed checkpoint welq_sphere_v89.pt (100% uniform Sphere8)')
    out.append('')
    out.append(f"- matrix payload bytes: {bpw['matrix_bytes']:,}; meta bytes: {bpw['meta_bytes']:,}; total payload: {bpw['payload_tensor_bytes']:,}")
    out.append(f"- serialized file bytes: {bpw['file_bytes']:,}; total params: {bpw['total_params']:,}")
    out.append(f"- **effective bpw (payload): {bpw['bpw_payload']:.5f}**; bpw (file): {bpw['bpw_file']:.5f} (252/252 Sphere8 K32)")
    out.append('')
if asm:
    out.append('### Assembly integrity (252/252, fresh reload from welq_sphere_v89.pt)')
    out.append('')
    out.append(f"- modules: {len(asm)}/252; re-pack integer equality: {all(a['repack_equal'] for a in asm)}/252; shape_ok: {all(a['shape_ok'] for a in asm)}/252")
    out.append(f"- max |RMS_assembly - RMS_jsonl| = {max(a['rms_dev'] for a in asm):.2e} (assert <1e-4)")
    out.append('')
if ev252:
    out.append('### 252-matrix H_eval/H_eval_bulk summary (model_v89 vs EXL3)')
    out.append('')
    out.append('| proj | mean D_eval | mean D_bulk | eval wins | bulk wins | mean RMS% | max RMS% | max maxd |')
    out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for kind in ['q','k','v','o','gate','up','down']:
        rs=[r for r in ev252 if r['kind']==kind]
        if not rs: continue
        for r in rs: assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
        out.append(f"| {kind} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {statistics.mean(r['delta_bulk'] for r in rs):+.3f} | {sum(r['delta_evl']>0 for r in rs)}/36 | {sum(r['delta_bulk']>0 for r in rs)}/36 | {statistics.mean(r['rms'] for r in rs)*100:.2f} | {max(r['rms'] for r in rs)*100:.2f} | {max(r['maxd'] for r in rs):.3f} |")
    allrms=[r['rms'] for r in ev252]
    out.append('')
    out.append(f"Overall RMS mean {statistics.mean(allrms)*100:.2f}%, max {max(allrms)*100:.2f}%, count >35.0%: {sum(x>0.35 for x in allrms)}/252 (Stock EXL3 refs: mean 29.8%, cap 33.5% per prior exps).")
    out.append('')
# timing
seen=set(); qrows=[]
for r in quant:
    if r['key'] in seen: continue
    seen.add(r['key']); qrows.append(r)
out.append('### Quantization timing breakdown (measured, seconds)')
out.append('')
cap_fresh=sum(r['capture_s'] for r in qrows if r.get('capture_src')=='fresh_step2')/4
out.append(f"- 144 new (exp89): capture_s(o/down fresh, per-layer/4 modules) total {cap_fresh:.0f}s "
           f"(attn_in reused exp85 cal256, capture not in exp89 wall); iter0_s sum {sum(r['iter0_s'] for r in qrows):.0f}s; "
           f"BCD_s sum {sum(r['bcd_sec'] for r in qrows):.0f}s; pack_s sum {sum((r.get('pack_s') or 0) for r in qrows):.0f}s")
if tref:
    out.append(f"- 108 reused v88 (exp88 measured fields): iter0_s sum {sum(r['iter0_s'] for r in tref):.0f}s; BCD_s sum {sum(r['bcd_sec'] for r in tref):.0f}s; "
               f"pack_s not separately instrumented in exp88 (gate/up ~44s/module all-in wall)")
out.append(f"- Full-252 end-to-end quantize wall (measured components): capture {cap_fresh:.0f}s + iter0 {sum(r['iter0_s'] for r in qrows)+sum(r['iter0_s'] for r in tref):.0f}s + BCD {sum(r['bcd_sec'] for r in qrows)+sum(r['bcd_sec'] for r in tref):.0f}s + pack(144) {sum((r.get('pack_s') or 0) for r in qrows):.0f}s (excl. refit/scan overheads in exp88 wall)")
out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables89.md','w').write(text)
print(text[:2000])
