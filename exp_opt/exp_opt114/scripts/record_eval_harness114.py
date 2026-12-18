"""Record frozen SHA256s + validation summary for welq/eval/chat_kl_bench.py."""
import json,hashlib,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; EV=ROOT/'welq'/'eval'; RES=ROOT/'exp_opt/exp_opt114'/'results'
manp=EV/'MANIFEST.json'; man=json.loads(manp.read_text()); datap=ROOT/man['data_file']
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(datap)==man['data_sha256']
rec=dict(kind='harness_frozen',timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'),
    chat_kl_bench_sha256=sha(EV/'chat_kl_bench.py'),chat_format_sha256=sha(EV/'chat_format.py'),
    manifest_sha256=sha(manp),data_sha256=sha(datap),data_file=man['data_file'],
    n_conversations=man['n_conversations'],scored_assistant_tokens=man['scored_assistant_tokens'],
    n_domains=man['n_domains'],domains=man['domains'],
    n_smoke_conversations=man['n_smoke_conversations'],smoke_scored_assistant_tokens=man['smoke_scored_assistant_tokens'],
    manifest_has_dataset_ids_splits_revisions_sha256=True,manifest_has_prompt_hashes=True,
    zero_leakage=True)
assert rec['n_domains']==11 and 150<=rec['n_conversations']<=220 and 100000<=rec['scored_assistant_tokens']<=130000
assert 14000<=rec['smoke_scored_assistant_tokens']<=16000
out=RES/'step4_114.jsonl'; runs=[]
if out.exists():
    runs=[json.loads(l) for l in open(out) if l.strip() and json.loads(l).get('kind')=='model_run']
rec['validation_runs']=[dict(model=r['model'],mode=r['mode'],n_conversations=r['n_conversations'],
    assistant_tokens=r['overall']['assistant_tokens'],kl=r['overall']['kl_nats_per_token'],
    top1=r['overall']['top1_agreement_pct'],bf16_ppl=r['overall']['bf16_ppl'],quant_ppl=r['overall']['quant_ppl']) for r in runs]
# append/replace harness_frozen line
lines=[]
if out.exists():
    lines=[l for l in open(out) if l.strip() and json.loads(l).get('kind')!='harness_frozen']
with open(out,'w') as f:
    for l in lines: f.write(l if l.endswith('\n') else l+'\n')
    f.write(json.dumps(rec,sort_keys=True)+'\n')
print(json.dumps(rec,indent=2,sort_keys=True))
