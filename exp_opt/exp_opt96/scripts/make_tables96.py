"""Generate exp96 tables programmatically from exp96/results/*.jsonl ONLY."""
import json,os,math
RES='../exp_opt96/results'
def load(n):
    try: return [json.loads(l) for l in open(f'{RES}/{n}')]
    except FileNotFoundError: return []
lam=load('lambada96.jsonl'); kld={r['model']:r['mean_targetpos_kld'] for r in load('kld96.jsonl')}
dec=load('decomp96.jsonl'); hell=load('hellarc96.jsonl'); swaps=load('swaps96.jsonl'); ex=load('examples96.jsonl')
by={(r['model'],r['subset']):r for r in lam}
def mcnemar(a,b):
    bc=sum(1 for x,y in zip(a,b) if x==1 and y==0); cb=sum(1 for x,y in zip(a,b) if x==0 and y==1)
    N=bc+cb
    if N==0: return bc,cb,1.0
    k=min(bc,cb); p=min(1.0,2*sum(math.comb(N,i) for i in range(k+1))*(0.5**N))
    return bc,cb,p
out=[]
out.append('### Part1 Lambada full-split accuracy + leapfrog/drop decomposition (vs Teacher)')
out.append('')
out.append(f"Layout note: evaluator = exact exp95 greedy protocol; first-500 teacher/v95/EXL3 = 67.4/62.2/68.4% (exp95 measured 65.6/61.4/68.4%; bf16 device-placement nondeterminism shifts teacher/v95 by ~1-2pp, EXL3 identical). All comparisons below are within-experiment (same evaluator run).")
out.append('')
out.append('| subset | model | acc% | dpp vs Teacher | dpp vs EXL3 | McNemar p (vs EXL3) |')
out.append('|---|---|---:|---:|---:|---:|')
for subset in ['first500','full']:
    t=by[('teacher_bf16',subset)]; x=by[('stock_exl3',subset)]
    for m in ['teacher_bf16','welq_v95','welq_v92','welq_v89','stock_exl3']:
        r=by[(m,subset)]
        p='—'
        if m=='welq_v95':
            _,_,p=mcnemar(r['correct'],x['correct']); p=f"{p:.3g}"
        out.append(f"| {subset} | {m} | {r['acc']*100:.1f} | {(r['acc']-t['acc'])*100:+.1f} | {(r['acc']-x['acc'])*100:+.1f} | {p} |")
out.append('')
out.append('| subset | model | leapfrogs | drops | vol | f | top1 agree% |')
out.append('|---|---|---:|---:|---:|---:|---:|')
for r in dec:
    if 'bulk' in r or r['subset'].startswith('first500_'): continue
    out.append(f"| {r['subset']} | {r['model']} | {r['leapfrogs']} | {r['drops']} | {r['vol']} | {r['f']:.3f} | {r['top1_agree']*100:.1f} |")
out.append('')
out.append('### Part1 target-position diagnostics (first-500)')
out.append('')
out.append('| model | target-pos KLD | mean NLL | mean margin | logit std | logit RMS |')
out.append('|---|---:|---:|---:|---:|---:|')
for m in ['teacher_bf16','welq_v95','welq_v92','welq_v89','stock_exl3']:
    r=by[(m,'first500')]
    out.append(f"| {m} | {kld.get(m,float('nan')):.4f} | {r['mean_nll']:.4f} | {r['mean_margin']:.3f} | {r['mean_logit_std']:.3f} | {r['mean_logit_rms']:.3f} |")
sing={r['model']:r for r in dec if r['subset']=='first500_single'}; multi={r['model']:r for r in dec if r['subset']=='first500_multi'}
out.append('')
out.append('| model | single-token acc (n) | multi-token acc (n) |')
out.append('|---|---:|---:|')
for m in ['teacher_bf16','welq_v95','welq_v92','welq_v89','stock_exl3']:
    if m in sing: out.append(f"| {m} | {sing[m]['acc']*100:.1f} ({sing[m]['n']}) | {multi[m]['acc']*100:.1f} ({multi[m]['n']}) |")
out.append('')
out.append('### Part2 HellaSwag / ARC cross-checkpoint (N=500)')
out.append('')
out.append('| task | Teacher(exp95) | v89 | v92 | v95 | EXL3 |')
out.append('|---|---:|---:|---:|---:|---:|')
hteacher={'hellaswag':61.6,'arc':56.0}
for task in ['hellaswag','arc']:
    cells=[]
    for m in ['welq_v89','welq_v92','welq_v95','stock_exl3']:
        r=[x for x in hell if x['task']==task and x['model']==m]
        cells.append(f"{r[0]['acc']*100:.1f}" if r else '—')
    out.append(f"| {task} | {hteacher[task]:.1f} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
out.append('')
out.append('### Part3 swaps on v95 (Lambada first-500; v95 base 62.2%)')
out.append('')
out.append('| swap | acc% | dpp | agree% | drops/leaps | target-pos KLD | margin |')
out.append('|---|---:|---:|---:|---|---:|---:|')
for r in swaps:
    out.append(f"| {r['run']} | {r['acc']*100:.1f} | {(r['acc']-0.622)*100:+.1f} | {r['agree']*100:.1f} | {r['drops']}/{r['leaps']} | {r['mean_kld']:.4f} | {r['mean_margin']:.3f} |")
out.append('')
out.append('### Error examples (diagnosis in README text)')
out.append('')
for e in ex:
    if e['cat']=='a_drop':
        out.append(f"- (a) #{e['i']} target `{e['target']}` — T: {e['teacher_top2']} · v95: {e['v95_top2']} · EXL3: {e['exl3_top2']}")
for e in ex:
    if e['cat']=='b_leapfrog':
        out.append(f"- (b) #{e['i']} target `{e['target']}` — T: {e['teacher_top2']} · v95: {e['v95_top2']} · EXL3: {e['exl3_top2']}")
out.append('')
text='\n'.join(out)+'\n'
open(f'{RES}/tables96.md','w').write(text)
print(text[:1200])
