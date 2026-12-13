import sys,json,math,torch
sys.path[:0]=['../exp_opt68/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import fix_gate_up as F
import profile_exl3 as P41
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
rows=[json.loads(l) for l in open('../exp_opt68/results/gapmap.jsonl')]
nan_keys=[r['key'] for r in rows if isinstance(r['sqnr66'],float) and math.isnan(r['sqnr66'])]
print('nan',len(nan_keys),flush=True)
meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
grams=F.capture_batch(nan_keys,meta['token_ids'])
shard={}
for p in sorted(SRC.glob('model-*.safetensors')):
    with safe_open(str(p),framework='pt') as f:
        for k in f.keys(): shard[k]=p
by={r['key']:r for r in rows}
with safe_open(str(EXL3),framework='pt') as fx:
    for key in nan_keys:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M66/shard[key+'.weight'].name),framework='pt') as f: W66h=f.get_tensor(key+'.weight').float()
        Wt=Whf.T.contiguous(); W66=W66h.T.contiguous(); Wex=P41.dequant(fx,key)
        H=grams[key]/ (128*len(meta['token_ids'])); H=(H+H.T)/2
        m66=F.metrics(Wt,W66,H); mex=F.metrics(Wt,Wex,H)
        r=by[key]; r.update(sqnr66=m66['sqnr'],sqnr_exl3=mex['sqnr'],gap=round(mex['sqnr']-m66['sqnr'],3),rms66=m66['rms'],rms_exl3=mex['rms'],maxd66=m66['maxd'],maxd_exl3=mex['maxd'])
        print(key,m66,mex,flush=True)
with open('../exp_opt68/results/gapmap.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+'\n')
bands={'L0-3':(0,3),'L4-11':(4,11),'L12-23':(12,23),'L24-35':(24,35)}
for b,(lo,hi) in bands.items():
    print(b)
    for fam in ('gate_proj','up_proj','o_proj','down_proj'):
        sel=[r for r in rows if r['kind']==fam and lo<=r['layer']<=hi]
        print(f"  {fam:10s} dsqnr {sum(r['gap'] for r in sel)/len(sel):+.2f} drms {sum((r['rms66']-r['rms_exl3'])*100 for r in sel)/len(sel):+.2f}pts n={len(sel)}")
print('TOP15')
for r in sorted(rows,key=lambda z:-z['gap'])[:15]: print(round(r['gap'],2),r['key'],'sqnr66',r['sqnr66'],'exl3',r['sqnr_exl3'],'fb05',r['fb05'])
