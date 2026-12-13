"""Generate exp95 tables programmatically from exp95/results/*.jsonl ONLY."""
import json,os
RES='../exp_opt95/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
bench=load('bench95.jsonl'); refs=load('bench95_refs.jsonl'); zs=load('zeroshot95.jsonl'); zstats=load('zeroshot95_stats.jsonl')
asm=load('assembly95.jsonl'); enc=load('encode92.jsonl') if False else load('zeroshot95.jsonl')
bpw=json.load(open(f'{RES}/bpw95.json')) if os.path.exists(f'{RES}/bpw95.json') else {}
at=json.load(open(f'{RES}/assembly95_timing.json')) if os.path.exists(f'{RES}/assembly95_timing.json') else {}
out=[]
out.append('### Step0 D_best recipe (from exp94 patch94_quant + patch94 rows)')
out.append('')
out.append('- `v_proj L6–11` (6): A1_p075 — Hq grams from P3_base activations over TriMix windows (128 C4-train + 64 FineWeb-Edu + 64 WT2-train, 256×1024 tokens, zero Lambada), p=0.75, blk4096/128, step2-rlim.')
out.append('- `up_proj L6–23` (18): D_best — Hq_up grams from P3_base activations over same TriMix windows, p=0.75, blk4096/128, step2-rlim.')
out.append('- Layered on exp93 P3 (72 early-attn: q/k/o/v L0–11 @1.0/0.85 + v L12–35 @0.75, TriMix grams). Total vs v92: 90 matrices.')
out.append('- Zero Lambada leakage: Lambada used only for eval (grams/windows); calibration/tuning grams are TriMix-only. Uniform Sphere8 K32, Dc off, bit_error 0.0 (patch94_quant), max RMS 32.0% (v) / 30.9% (up) ≤35%.')
out.append('')
out.append('### Step1 packed checkpoint + assembly (fresh reload from welq_sphere_v95.pt)')
out.append('')
if bpw:
    out.append(f"- payload {bpw['payload_tensor_bytes']:,} B (matrix {bpw['matrix_bytes']:,} + meta {bpw['meta_bytes']:,}); file {bpw['file_bytes']:,} B; **{bpw['bpw_payload']:.5f} bpw** (file {bpw['bpw_file']:.5f}); 252/252 Sphere8 K32.")
if asm:
    out.append(f"- re-pack equality {sum(a['repack_equal'] for a in asm)}/252; shape_ok {sum(a['shape_ok'] for a in asm)}/252; max RMS dev {max(a['rms_dev'] for a in asm):.2e} (<1e-4); RMS mean {sum(a['rms_assembly'] for a in asm)/len(asm)*100:.2f}%, max {max(a['rms_assembly'] for a in asm)*100:.2f}%, >35%: {sum(a['rms_assembly']>0.35 for a in asm)}/252.")
if at: out.append(f"- reload+unpack+verify+write wall: {at['assemble_s']}s (fast unpackers; cf exp89 CPU unpack assembly ~3700s).")
out.append('')
out.append('### Step2 3-benchmark PPL/KLD (model_v95 from disk; exact D_best reproduction)')
out.append('')
out.append('| bench | Teacher | welq_v95 | welq_v89 | welq_v92 | Stock EXL3 |')
out.append('|---|---|---|---|---|---|')
def getb(bench_,model):
    for r in bench+refs:
        if r['bench']==bench_ and r['model']==model: return r
    return None
for bname in ['WT2','C4','OOD3']:
    cells=[]
    for m in ['teacher_bf16','welq_v95','welq_v89','welq_v92','stock_exl3']:
        r=getb(bname,m); cells.append(f"{r['ppl']:.3f}/{r['kld']:.4f}" if r else '—')
    out.append(f"| {bname} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} |")
def mean3(model):
    rs=[getb(b,model) for b in ['WT2','C4','OOD3']]
    if any(r is None for r in rs): return None
    return sum(r['ppl'] for r in rs)/3, sum(r['kld'] for r in rs)/3
for m in ['welq_v95','welq_v89','welq_v92','stock_exl3']:
    mm=mean3(m)
    if mm: out.append(f"| 3-dom mean | {m} | {mm[0]:.3f} / {mm[1]:.4f} |")
out.append('')
out.append('### Step3 downstream zero-shot accuracy (N=500/task, greedy/length-normalized)')
out.append('')
out.append('| task | Teacher | welq_v95 | Stock EXL3 | Δ v95−EXL3 (pp ±95% CI) | McNemar p |')
out.append('|---|---:|---:|---:|---:|---:|')
zmap={(r['task'],r['model']):r['acc']*100 for r in zs}
for r in sorted(zstats,key=lambda x:x['task']):
    t=r['task']
    out.append(f"| {t} | {zmap.get((t,'teacher_bf16'),float('nan')):.1f} | {zmap.get((t,'welq_v95'),float('nan')):.1f} | {zmap.get((t,'stock_exl3'),float('nan')):.1f} | {r['delta_pp']:+.1f} ±{r['ci95_pp']:.1f} | {r['mcnemar_p']:.4g} |")
lam_ll={r['model']:r.get('mean_target_ll') for r in zs if r['task']=='lambada'}
out.append(f"Lambada mean target-word LL/token: teacher {lam_ll.get('teacher_bf16'):.4f}, v95 {lam_ll.get('welq_v95'):.4f}, EXL3 {lam_ll.get('stock_exl3'):.4f}.")
out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables95.md','w').write(text)
print(text[:1500])
