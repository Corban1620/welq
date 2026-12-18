"""exp117 smoke L0-L3 sequential layer-output SQNR vs BF16 teacher path."""
from __future__ import annotations
import sys,json,time,argparse,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'exp_opt/exp_opt117/scripts'))
import numpy as np, torch, torch.nn.functional as F
from qwen4_stream117 import Qwen4StreamModel
from eval_smoke117 import swap_selector
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
EXP=ROOT/'exp_opt/exp_opt117'; RES=EXP/'results'; EXP115=ROOT/'exp_opt/exp_opt115'
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
IN_CACHE=EXP115/'work/qwen4_smoke_inputs.json'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--label',required=True)
    ap.add_argument('--override-dir',default=None)
    ap.add_argument('--override-dir2',default=None)
    ap.add_argument('--swap-mode',default='none')
    ap.add_argument('--compact-engram',default=str(EXP115/'work/engram_compact_smoke115'))
    ap.add_argument('--out',default=str(RES/'step0_swaps_sqnr117.jsonl'))
    args=ap.parse_args(); t0=time.time()
    m,convs,df=load_manifest(DEFAULT_MANIFEST,None); sel=select_convs(m,convs,smoke=True)
    raw,encoded=load_input_cache(str(IN_CACHE),sel)
    model=Qwen4StreamModel(str(BASE),device='cuda:0',dtype=torch.bfloat16,override_dir=args.override_dir,
                           override_dir2=args.override_dir2,compact_engram_dir=args.compact_engram)
    if args.swap_mode!='none': model.override_select=swap_selector(args.swap_mode)
    dev=model.device
    enc_sorted=sorted(encoded,key=lambda it:(len(it['ids']),it['conv']['id']))
    batches=[]; cur=[]
    for it in enc_sorted:
        cand=cur+[it]; tmax=max(len(x['ids']) for x in cand)
        if cur and (tmax*len(cand)>16000 or len(cand)>8): batches.append(cur); cur=[it]
        else: cur=cand
    if cur: batches.append(cur)
    k='model.language_model.embed_tokens.weight'
    from safetensors import safe_open
    with safe_open(str(BASE/model.weight_map[k]),framework='pt',device='cpu') as fh: Wemb=fh.get_tensor(k).to(device=dev,dtype=torch.bfloat16)
    eos=int(getattr(model.config,'eos_token_id',248044)); eos=eos[0] if isinstance(eos,list) else eos
    binfo=[]
    with torch.no_grad():
        for batch in batches:
            Tmax=max(len(it['ids']) for it in batch)
            ids=torch.full((len(batch),Tmax),eos,dtype=torch.long); am=torch.zeros((len(batch),Tmax),dtype=torch.long)
            for bi,it in enumerate(batch):
                L=len(it['ids']); ids[bi,:L]=torch.tensor(it['ids'],dtype=torch.long); am[bi,:L]=1
            ids=ids.to(dev); am=am.to(dev); emb=F.embedding(ids,Wemb)
            h=emb.repeat(1,1,model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            conv=create_recurrent_attention_mask(config=model.config,inputs_embeds=emb,attention_mask=am,cache=None)
            ple=torch.where(conv.bool(),ids,torch.full_like(ids,eos)) if conv is not None else ids
            comp=create_compression_mask(config=model.config,inputs_embeds=emb,attention_mask=am,cache=None)
            pos=model.rotary_emb(emb,torch.arange(Tmax,device=dev).view(1,1,-1).expand(4,len(batch),-1)[1:])
            binfo.append(dict(ids=ids,ple=ple,conv=conv,comp=comp,pos=pos,am=am.cpu(),hr=h,hq=h.clone()))
            del emb
        del Wemb; gc.collect(); torch.cuda.empty_cache()
    recs=[]
    for li in range(4):
        model.override_select=None; model.override_dir=None; model.override_dir2=None
        lb=model._make_layer(li)
        model.override_dir=Path(args.override_dir) if args.override_dir else None
        model.override_dir2=Path(args.override_dir2) if args.override_dir2 else None
        if args.swap_mode!='none': model.override_select=swap_selector(args.swap_mode)
        lq=model._make_layer(li)
        sig_t=err_t=0.0; maxd=0.0
        for info in binfo:
            hr=info['hr'].to(dev); hq=info['hq'].to(dev)
            with torch.no_grad():
                orb=lb(hr,position_embeddings=info['pos'],attention_mask=info['comp'],conv_mask=info['conv'],cache=None,ple_input_ids=info['ple'])
                orq=lq(hq,position_embeddings=info['pos'],attention_mask=info['comp'],conv_mask=info['conv'],cache=None,ple_input_ids=info['ple'])
            mask=info['am'].to(dev,dtype=torch.bool)[:,:,None]
            d=(orq.float()-orb.float())*mask
            sig_t+=float((orb.float()*mask).square().sum()); err_t+=float(d.square().sum()); maxd=max(maxd,float(d.abs().max()))
            info['hr']=orb.to(torch.bfloat16).cpu(); info['hq']=orq.to(torch.bfloat16).cpu()
            del hr,hq,orb,orq,d
        sqnr=10*np.log10(sig_t/max(err_t,1e-30)); rms=100*np.sqrt(err_t/max(sig_t,1e-30))
        rec=dict(kind='smoke_layer_sqnr',model=args.label,layer=li,sqnr_db=round(float(sqnr),4),
                 rms_pct=round(float(rms),4),max_abs_diff=round(maxd,6),wall_s=round(time.time()-t0,1))
        recs.append(rec); print(rec,flush=True)
        del lb,lq; gc.collect(); torch.cuda.empty_cache()
    p=Path(args.out)
    old=[]
    if p.exists():
        old=[json.loads(l) for l in open(p) if l.strip() and json.loads(l).get('model')!=args.label]
    with open(p,'w') as f:
        for r in old+recs: f.write(json.dumps(r,sort_keys=True)+'\n')
    print('DONE',round(time.time()-t0,1))

if __name__=='__main__': main()
