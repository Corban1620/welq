"""Generate exp88 tables programmatically from exp88/results/*.jsonl ONLY (assert delta consistency)."""
import json,statistics,os
RES='../exp_opt88/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
cause=load('cause88.jsonl'); v=load('v88.jsonl'); safety=load('safety88.jsonl')
gate=load('step1_gate88.jsonl'); quant=load('quant88.jsonl'); asm=load('assembly88.jsonl')
ev252=load('eval252_88.jsonl'); s3=load('step3_88.jsonl')
bpw=json.load(open(f'{RES}/bpw88.json')) if os.path.exists(f'{RES}/bpw88.json') else {}
out=[]
out.append('### Step1.1 V_win selection (Sphere8 blk4096 cal256 R0 v-patches into model_v83, WT2 20x1024 paired)')
out.append('')
out.append('| job | p schedule (L0-3/L4-5/L6-11/L12-23/L24-35) | PPL | KLD |')
out.append('|---|---|---:|---:|')
sched={'V1':'1.0/1.0/1.0/0.85/0.75','V1_a':'1.0/1.0/0.85/0.75/0.75','V1_b':'1.0/0.85/0.85/0.75/0.75'}
for r in sorted(v,key=lambda x:x['job']):
    out.append(f"| {r['job']} | {sched.get(r['job'],'?')} | {r['student_ppl']:.3f} | {r['kld']:.4f} |")
out.append('')
if cause:
    c=cause[0]
    out.append('V2/V3/V4 blowup cause (L0-3 means from exp87 jsonl, source-labeled; maxd not recorded in exp87):')
    out.append('')
    out.append('| job | L0-3 D_eval | L0-3 D_bulk | L0-3 RMS% | L0-11 D_eval mean |')
    out.append('|---|---:|---:|---:|---:|')
    for j in ['V1','V2','V3','V4']:
        if j in c: out.append(f"| {j} | {c[j]['delta_evl_L0_3']:+.3f} | {c[j]['delta_bulk_L0_3']:+.3f} | {c[j]['rms_L0_3_pct']:.2f} | {c[j]['delta_evl_L0_11']:+.3f} |")
    out.append('')
out.append('### Step1.2 L0-3 gate/up safety (Sphere8 blk4096 cal256 R0; intra-config vs EXL3)')
out.append('')
out.append('| module | run | D_eval | D_bulk | RMS% | maxd | BCD_s | biterr |')
out.append('|---|---|---:|---:|---:|---:|---:|---|')
for r in sorted(safety,key=lambda x:(x['key'],x['run'])):
    assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
    out.append(f"| {r['key']} | {r['run']} | {r['delta_evl']:+.3f} | {r['delta_bulk']:+.3f} | {r['rms']*100:.2f} | {r['maxd']:.4f} | {r.get('bcd_sec')} | {r.get('bit_error')} |")
out.append('')
if gate:
    g=gate[0]
    out.append(f"Step1 gate: V_win={g['V_win']} ({g['V_win_ppl']:.3f}/{g['V_win_kld']:.4f}); G_mode={g['G_mode']} (L0-3 gate p0.75-minus-p1.0 D_eval {g['G_gate_degradation_eval']:+.3f}, D_bulk {g['G_gate_degradation_bulk']:+.3f}); STEP1_PASS={g['STEP1_PASS']}.")
    out.append('')
if bpw:
    out.append('### Step2 packed checkpoint welq_sphere_v88.pt (exact accounting)')
    out.append('')
    out.append(f"- matrix payload bytes: {bpw['matrix_bytes']:,}; meta bytes: {bpw['meta_bytes']:,}; total payload: {bpw['payload_tensor_bytes']:,}")
    out.append(f"- serialized file bytes: {bpw['file_bytes']:,}; total params: {bpw['total_params']:,}")
    out.append(f"- **effective bpw (payload): {bpw['bpw_payload']:.5f}**; bpw (file): {bpw['bpw_file']:.5f} (Sphere4 x{bpw['n_sphere4']} reused from v83 + Sphere8 x{bpw['n_sphere8']} new)")
    out.append('')
if asm:
    out.append('### Step2 assembly integrity (252/252)')
    out.append('')
    out.append(f"- modules assembled: {len(asm)}/252; max RMS deviation vs quantize-time jsonl: {max(a['rms_dev'] for a in asm):.2e} (assert <1e-5)")
    out.append(f"- re-pack integer equality (unpacked payload == stored payload): {all(a['repack_equal'] for a in asm)}/252; shape_ok: {all(a['shape_ok'] for a in asm)}/252")
    out.append('')
if ev252:
    out.append('### Step2 252-matrix H_eval/H_eval_bulk summary by projection (model_v88 unpacked-from-disk vs EXL3)')
    out.append('')
    out.append('| proj | mean D_eval | mean D_bulk | eval wins | bulk wins | mean RMS% | max RMS% | max maxd |')
    out.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for kind in ['q','k','v','o','gate','up','down']:
        rs=[r for r in ev252 if r['kind']==kind]
        if not rs: continue
        for r in rs: assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
        out.append(f"| {kind} | {statistics.mean(r['delta_evl'] for r in rs):+.3f} | {statistics.mean(r['delta_bulk'] for r in rs):+.3f} | {sum(r['delta_evl']>0 for r in rs)}/36 | {sum(r['delta_bulk']>0 for r in rs)}/36 | {statistics.mean(r['rms'] for r in rs)*100:.2f} | {max(r['rms'] for r in rs)*100:.2f} | {max(r['maxd'] for r in rs):.3f} |")
    out.append('')
if s3:
    out.append('### Step3 uniform-Sphere8 preview (blk4096 cal256 R0; vs EXL3)')
    out.append('')
    out.append('| module | run | D_eval | D_bulk | RMS% | maxd | BCD_s | biterr |')
    out.append('|---|---|---:|---:|---:|---:|---:|---|')
    for r in sorted(s3,key=lambda x:(x['key'],str(x['run']))):
        assert abs((r['welq_evl']-r['exl3_evl'])-r['delta_evl'])<0.002 and abs((r['welq_bulk']-r['exl3_bulk'])-r['delta_bulk'])<0.002, r
        out.append(f"| {r['key']} | {r['run']} | {r['delta_evl']:+.3f} | {r['delta_bulk']:+.3f} | {r['rms']*100:.2f} | {r['maxd']:.4f} | {r.get('bcd_sec')} | {r.get('bit_error')} |")
    out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables88.md','w').write(text)
print(text[:2500])
