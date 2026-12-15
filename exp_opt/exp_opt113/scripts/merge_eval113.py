"""exp113: merge fresh v113 bench/zeroshot rows with source-labelled sibling rows from exp112 results (same protocol)."""
import json
from pathlib import Path
RES=Path('../exp_opt113/results'); R112=Path('../exp_opt112/results')
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
# bench
b=load(RES/'bench113.jsonl')
fresh=[r for r in b if r.get('model')=='welq_v113']
assert len(fresh)==3, len(fresh)
old=load(R112/'bench112.jsonl')
sib={}
for r in old:
    if r.get('model') in ('teacher_bf16','welq_v111','welq_v95','stock_exl3'):
        rr=dict(r); rr['source']='exp_opt112/results/bench112.jsonl (upstream '+rr.get('source','exp_opt111/results/bench111.jsonl')+')'
        sib[(rr['model'],rr['bench'])]=rr
out=[]
for bn in ['WT2','C4','OOD3']:
    out.append(sib[('teacher_bf16',bn)])
    out.append([r for r in fresh if r['bench']==bn][0])
    for m in ['welq_v111','welq_v95','stock_exl3']:
        out.append(sib[(m,bn)])
with open(RES/'bench113.jsonl','w') as f:
    for r in out: f.write(json.dumps(r)+'\n')
# zeroshot
z=load(RES/'zeroshot113.jsonl')
fresh=[r for r in z if r.get('model')=='welq_v113']
assert len(fresh)==4, len(fresh)
old=load(R112/'zeroshot112.jsonl')
sib={}
for r in old:
    if r.get('model') in ('teacher_bf16','welq_v111','welq_v95','stock_exl3'):
        rr=dict(r); rr['source']='exp_opt112/results/zeroshot112.jsonl (upstream '+rr.get('source','exp_opt111/results/zeroshot111.jsonl')+')'
        sib[(rr['model'],rr['task'])]=rr
out=[]
for t in ['lambada','hellaswag','arc','winogrande']:
    out.append(sib[('teacher_bf16',t)])
    out.append([r for r in fresh if r['task']==t][0])
    for m in ['welq_v111','welq_v95','stock_exl3']:
        out.append(sib[(m,t)])
with open(RES/'zeroshot113.jsonl','w') as f:
    for r in out: f.write(json.dumps(r)+'\n')
print('merged bench/zeroshot rows',len(out))
