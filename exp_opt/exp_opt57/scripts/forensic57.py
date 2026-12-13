import os,sys,json,math,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt57/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, profile_exl3 as P41
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M55=Path('../exp_opt55/work/model_cap15')
# --- bitrate from trellis shapes ---
bands={'L0-3':[],'L4-26':[],'L27-35':[]}; qkv=[]
mods=S8.modules()
with safe_open(str(EXL3),framework='pt') as f:
    for key,kind in mods:
        lay=int(key.split('.')[2]); last=f.get_slice(key+'.trellis').get_shape()[-1]
        bpw=last/16.0
        band='L0-3' if lay<=3 else 'L4-26' if lay<=26 else 'L27-35'
        bands[band].append(bpw)
        if lay<=3 and any(s in key for s in ('q_proj','k_proj','v_proj')): qkv.append(bpw)
print('EXL3 payload bpw by band:',{k:(len(v),sorted(set(v)),round(sum(v)/len(v),4)) for k,v in bands.items()})
print('L0-3 qkv bpw:',sorted(set(qkv)),'n',len(qkv))
# --- L1 q/k error structure ---
cap=S8.capture_activations(DEV)
shard={}
for p in sorted(SRC.glob('model-*.safetensors')):
    with safe_open(str(p),framework='pt') as f:
        for k in f.keys(): shard[k]=p
out={}
with safe_open(str(EXL3),framework='pt') as fx:
    for key in ['model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']:
        with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
        with safe_open(str(M55/shard[key+'.weight'].name),framework='pt') as f: W55=f.get_tensor(key+'.weight').float()
        Wex=P41.dequant(fx,key).T.contiguous().float()
        X=cap[key]; H=(X.T@X)/X.shape[0]; H=(H+H.T)/2
        rec={}
        for name,Wq in [('exp55',W55),('exl3',Wex)]:
            E=(Wq-Whf).to(DEV); Hg=H.float().to(DEV)
            # per-output-row exact weighted energy (HF rows=out): e H e^T
            rowe=(E*(E@Hg)).sum(1)
            tot=float(rowe.sum()); srt,_=torch.sort(rowe,descending=True)
            nout=E.shape[0]
            # per-input-col diagonal attribution
            diag=Hg.diagonal()
            colc=(E.float()**2).sum(0)*diag
            csrt,_=torch.sort(colc,descending=True)
            rec[name]=dict(rms=round(float(E.square().mean().sqrt()/Whf.square().mean().sqrt()),4),
                           top1pct_rows_pct=round(float(srt[:max(1,nout//100)].sum()/tot*100),2),
                           top10rows_pct=round(float(srt[:10].sum()/tot*100),2),
                           top1pct_cols_diag_pct=round(float(csrt[:max(1,E.shape[1]//100)].sum()/float(colc.sum())*100),2),
                           maxd=round(float(E.abs().max()),4))
        out[key]=rec; print(key,rec,flush=True)
json.dump(dict(bpw_bands={k:sorted(set(v)) for k,v in bands.items()},qkv=qkv,modules=out),open('../exp_opt57/results/forensic.json','w'),indent=2)
