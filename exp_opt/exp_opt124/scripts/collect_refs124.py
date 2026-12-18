"""exp124: collect full Mia-11 reference rows (from prior verified JSONL) into exp124 results."""
import json, hashlib
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); RES=ROOT/'exp_opt/exp_opt124/results'
SRC=[
 (ROOT/'exp_opt/exp_opt118/results/step2_teacher_full118.jsonl','qwen4_bf16','full'),
 (ROOT/'exp_opt/exp_opt121/results/refs121.jsonl','mia_exl3_12gb','full'),
 (ROOT/'exp_opt/exp_opt118/results/step2_welq_full118.jsonl','welq_qwen4_35b_12gb_v118','full'),
 (ROOT/'exp_opt/exp_opt121/results/step2_welq_full121.jsonl','welq_v121','full'),
 (ROOT/'exp_opt/exp_opt123/results/step2_eval_packed123.jsonl','welq_v123','full'),
 (ROOT/'exp_opt/exp_opt123/results/step0_mia_eval123.jsonl','mia_v2_16gb','full'),
 (ROOT/'exp_opt/exp_opt123/results/step0_mia_eval123.jsonl','mia_v3_16gb','full'),
 (RES/'step2_engram_full_eval124.jsonl','v123_engram_v2','full'),
]
out=[]
for src,model,mode in SRC:
    found=None
    for line in open(src):
        if not line.strip(): continue
        r=json.loads(line)
        if r.get('kind')=='model_run' and r.get('model')==model and r.get('mode')==mode: found=r; break
    assert found is not None,(src,model)
    rec=dict(found); rec['ref_source_file']=str(src.relative_to(ROOT)); rec['ref_source_sha256']=hashlib.sha256(src.read_bytes()).hexdigest(); out.append(rec)
    print('REF',model,round(rec['overall']['kl_nats_per_token'],6),round(rec['overall']['top1_agreement_pct'],3),rec['overall']['assistant_tokens'])
assert len({r['overall']['assistant_tokens'] for r in out})==1 and out[0]['overall']['assistant_tokens']==116007
with open(RES/'step2_refs124.jsonl','w') as f:
    for r in out: f.write(json.dumps(r,sort_keys=True)+'\n')
print('wrote refs',len(out))
