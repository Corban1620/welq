"""exp83: collect per-module packed files -> work/welq_sphere_v83.pt + exact bytes/bpw."""
import sys,os,json,torch
sys.path[:0]=['../exp_opt83/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import LeaderCoder
from sphere80 import build_k17sub
from pathlib import Path
WORK=Path('../exp_opt83/work'); RES=Path('../exp_opt83/results')
def main():
    sub=build_k17sub(); coder=LeaderCoder(17)
    recs=[json.loads(l) for l in open(RES/'metrics83.jsonl')]
    assert len(recs)==252, len(recs)
    mats={}; total_bytes=0
    # leader table int8 [175,8] (b=2|v| desc per shell concatenated in k order) + shell offsets (leader counts)
    leaders=[]; loffs=[0]
    for k in range(18):
        arr=coder.leaders[k]; leaders.append(arr); loffs.append(loffs[-1]+len(arr))
    leaders_i8=np.concatenate(leaders,axis=0).astype(np.int8)
    allowed_np=np.array(sub['allowed'],dtype=np.int16)
    offs_np=np.array(sub['offsets'],dtype=np.uint64)
    meta_bytes=int(leaders_i8.nbytes+np.array(loffs,dtype=np.int64).nbytes+allowed_np.nbytes+offs_np.nbytes)
    for r in recs:
        key=r['key']
        tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
        d=torch.load(str(WORK/f'packed83_{tag}.pt'),weights_only=False)
        mats[key]=d
        total_bytes+=d['u64'].numel()*8+d['su'].numel()*2+d['sv'].numel()*2+(d['Dc'].numel()*2 if d.get('Dc') is not None else 0)
    total_bytes+=meta_bytes
    out=dict(matrices=mats,
             leaders_int8=torch.from_numpy(leaders_i8),
             leader_shell_offsets=torch.tensor(loffs,dtype=torch.int64),
             k17_allowed=torch.from_numpy(allowed_np),
             k17_offsets=torch.from_numpy(offs_np.view(np.int64)),
             seed=42,G=4,Kmax=17)
    torch.save(out,str(WORK/'welq_sphere_v83.pt'))
    fsize=os.path.getsize(WORK/'welq_sphere_v83.pt')
    tot_p=sum(r['shape_hf'][0]*r['shape_hf'][1] for r in recs)
    acct=dict(payload_tensor_bytes=int(total_bytes),file_bytes=int(fsize),total_params=int(tot_p),
              bpw_payload=total_bytes*8/tot_p,bpw_file=fsize*8/tot_p,meta_bytes=int(meta_bytes))
    json.dump(acct,open(RES/'bpw83.json','w'),indent=2)
    print('PACK83 DONE',acct,flush=True)
if __name__=='__main__': main()
