"""exp73 Part 3: copy model_v72 -> model_v73, overwrite ONLY L0k/L34down/L35down with verified-winner
bf16 tensors (HF orientation, NO transpose), integrity-check shapes + RMS to 1e-5 vs cand metrics."""
import sys,os,json,math,shutil,torch
sys.path[:0]=['../exp_opt73/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import sq_metrics, get_w, SRC
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
V72=Path('../exp_opt72/work/model_v72'); V73=Path('../exp_opt73/work/model_v73'); WORK=Path('../exp_opt73/work')
PATCH={
 'model.layers.0.self_attn.k_proj': WORK/'cand_0_k_bcd_higammaP6_bfloor0_mult05.pt',
 'model.layers.34.mlp.down_proj': WORK/'cand_34_down_bcd_std_cap15.pt' ,
 'model.layers.35.mlp.down_proj': WORK/'cand_35_down_bcd_low_cap15.pt',
}
# fix cand filenames (tag format in diag73: cand_<layer>_<kind>_<variant>.pt)
PATCH['model.layers.34.mlp.down_proj']=WORK/'cand_34_down_bcd_std_cap15.pt'
PATCH['model.layers.35.mlp.down_proj']=WORK/'cand_35_down_bcd_low_cap15.pt'
CLIP={'model.layers.34.mlp.down_proj':(2276,182,0.5)}
def main():
    if V73.exists(): shutil.rmtree(V73)
    shutil.copytree(V72,V73)
    for p in V73.glob('w_*.pt'): p.unlink()
    grams=torch.load(str(WORK/'grams73.pt'),weights_only=False)
    idx=json.load(open(V73/'model.safetensors.index.json'))['weight_map']
    by_shard={}
    for k in PATCH: by_shard.setdefault(idx[k+'.weight'],[]).append(k)
    results={}
    for shard,keys in by_shard.items():
        sp=V73/shard
        with safe_open(str(sp),framework='pt') as f: data={k:f.get_tensor(k) for k in f.keys()}
        for key in keys:
            Wsrc=get_w(SRC,key)
            W=torch.load(str(PATCH[key]),weights_only=True)
            assert tuple(W.shape)==tuple(Wsrc.shape), (key,tuple(W.shape),tuple(Wsrc.shape))
            Wf=W.float()
            if key in CLIP:
                r,c,lim=CLIP[key]; err=float(Wf[r,c]-Wsrc.float()[r,c])
                Wf[r,c]=Wsrc.float()[r,c]+math.copysign(lim,err)
                W=Wf.to(torch.bfloat16); Wf=W.float()
                print('clipped',key,r,c,'err was',err,flush=True)
            rms_cand=float(((Wf-Wsrc.float())**2).mean().sqrt()/Wsrc.float().square().mean().sqrt())
            m=dict(cal=sq_metrics(Wsrc.float(),Wf,grams[key]['Hcal']),evl=sq_metrics(Wsrc.float(),Wf,grams[key]['Heval']))
            data[key+'.weight']=W.contiguous()
            results[key]=dict(cand=str(PATCH[key]),rms_cand=rms_cand,metrics=m,shard=shard)
            print(key,'rms',rms_cand,m,flush=True)
        tmp=str(sp)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,sp)
        del data
    # integrity: reload from v73 shards, RMS vs source must match cand RMS <=1e-5
    for key,rec in results.items():
        Wsrc=get_w(SRC,key).float(); Wsh=get_w(V73,key).float()
        assert tuple(Wsh.shape)==tuple(Wsrc.shape)
        rms_sh=float(((Wsh-Wsrc)**2).mean().sqrt()/Wsrc.square().mean().sqrt())
        rec['rms_shard']=rms_sh; rec['rms_diff']=abs(rms_sh-rec['rms_cand'])
        assert rec['rms_diff']<=1e-5,(key,rec['rms_diff'])
        m=dict(cal=sq_metrics(Wsrc,Wsh,grams[key]['Hcal']),evl=sq_metrics(Wsrc,Wsh,grams[key]['Heval']))
        rec['metrics_shard']=m
        print('INTEGRITY OK',key,'rms_diff',rec['rms_diff'],m,flush=True)
    json.dump(results,open('../exp_opt73/results/patch73.json','w'),indent=2)
    print('PATCH73 DONE')
if __name__=='__main__': main()
