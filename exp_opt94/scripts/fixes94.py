"""exp94 Step1 (build-only): Fix A1 (H_q), A2 (sequential W_comp), B1/B2/B3 regularization on L6-11 v -> patch dirs on P3_base."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct,argparse
sys.path[:0]=['../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
sys.path.insert(0,'.')
from diag73 import get_w, SRC, DEV
from quant_core94 import quantize_sphere8, bal_H
from fastcore.quantize import bal_H_cached
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt94/work'); RES=Path('../exp_opt94/results'); PK=WORK/'packed94'; GD=WORK/'grams94'
P3=Path('../exp_opt93/work/patch_P3_dir')
LAYERS=list(range(6,12))
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def trimix_windows():
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:128*1024]
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    from transformers import AutoTokenizer
    from datasets import load_dataset
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wtoks=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
    toks=torch.cat([ctoks,ftoks,wtoks])
    wins=[toks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(256)]
    return wins
def capture_X(model,wins,layers):
    # returns dict L -> list of per-window input tensors (cpu bf16), batched forwards batch4
    mods=dict(model.named_modules())
    store={L:[] for L in layers}
    def mk(L):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            store[L].append(x.cpu())
        return hook
    hs=[mods[f'model.layers.{L}.self_attn.v_proj'].register_forward_hook(mk(L)) for L in layers]
    for i in range(0,len(wins),4):
        b=torch.cat(wins[i:i+4],dim=0)
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
    for h in hs: h.remove()
    return store
def gram_of(chunks):
    G=None
    for x in chunks:
        g=(x.float().T@x.float())
        G=g if G is None else G+g
    return (G/262144).float()
def build_dir(job,Ws):
    SCRATCH=WORK/f'patch_{job}_dir'
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(P3,SCRATCH,copy_function=os.link)
    wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
    by={}
    for key,Wt in Ws.items(): by.setdefault(wm[key+'.weight'],[]).append((key,Wt))
    for shard,items in by.items():
        sp=SCRATCH/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, r0.stderr[-300:]
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base_off=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                fh.seek(base_off+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        del items; gc.collect()
    return SCRATCH
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--jobs',default='A1_p075,A1_p100,B1_p075,B1_p100,B2_eps005,B2_eps020,B3_iter0')
    args=ap.parse_args()
    t00=time.time(); PK.mkdir(parents=True,exist_ok=True); GD.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'patch94_quant.jsonl','a')
    qdone={(json.loads(l)['job'],json.loads(l)['key']) for l in open(RES/'patch94_quant.jsonl')} if (RES/'patch94_quant.jsonl').exists() else set()
    done_jobs={json.loads(l)['job'] for l in open(RES/'patch94_builds.jsonl')} if (RES/'patch94_builds.jsonl').exists() else set()
    blf=open(RES/'patch94_builds.jsonl','a')
    wins=trimix_windows()
    full={L:torch.load(f'../exp92/work/grams92/full/L{L}.pt',weights_only=False) if False else torch.load(f'../exp_opt92/work/grams92/full/L{L}.pt',weights_only=False) for L in LAYERS}
    def quantize_and_cache(job,key,Hc,Hraw,p,**kw):
        cf=PK/f'{job}_{tag_of(key)}.pt'
        if cf.exists():
            d=torch.load(str(cf),weights_only=False); return d['W'],d['packed'],d['stats']
        r=quantize_sphere8(key,Hc,Hcal_raw=Hraw,blk_in=4096,blk_out=128,**kw)
        torch.save(dict(W=r['W'],packed=r['packed'],stats=r['stats']),str(cf))
        if (job,key) not in qdone:
            lf.write(json.dumps(dict(job=job,key=key,p=p,**r['stats']))+chr(10)); lf.flush()
        print(job,key,'p',p,'rms',r['stats']['rms'],'%.0fs'%(time.time()-t00),flush=True)
        return r['W'],r['packed'],r['stats']
    def capture_Xq_from_P3():
        # H_q grams from P3_base activations (cached files)
        Hq={}
        need=[L for L in LAYERS if not (GD/f'Hq_L{L}.pt').exists()]
        if need:
            from transformers import AutoModelForCausalLM
            model=AutoModelForCausalLM.from_pretrained(str(P3),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            store=capture_X(model,wins,LAYERS)
            del model; gc.collect(); torch.cuda.empty_cache()
            for L in LAYERS:
                H=gram_of(store[L]); H=((H+H.T)/2).contiguous(); assert torch.isfinite(H).all()
                torch.save(H,str(GD/f'Hq_L{L}.pt'))
                # also persist Xq chunks for A2 reuse (bf16 stacked)
                torch.save(torch.cat(store[L]),str(GD/f'Xq_L{L}.pt'))
            del store; gc.collect()
        for L in LAYERS: Hq[L]=torch.load(str(GD/f'Hq_L{L}.pt'),weights_only=False)
        return Hq
    def capture_Xt():
        if all((GD/f'Xt_L{L}.pt').exists() for L in LAYERS):
            return {L:torch.load(str(GD/f'Xt_L{L}.pt'),weights_only=False) for L in LAYERS}
        from transformers import AutoModelForCausalLM
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        store=capture_X(model,wins,LAYERS)
        del model; gc.collect(); torch.cuda.empty_cache()
        out={}
        for L in LAYERS:
            X=torch.cat(store[L]); torch.save(X,str(GD/f'Xt_L{L}.pt')); out[L]=X
        del store; gc.collect()
        return out
    jobs=args.jobs.split(',')
    for job in jobs:
        if job in done_jobs and (WORK/f'patch_{job}_dir').exists(): continue
        Ws={}
        if job.startswith('A1'):
            p=int(job.split('_p')[1])/100.0
            Hq=capture_Xq_from_P3()
            for L in LAYERS:
                key=f'model.layers.{L}.self_attn.v_proj'
                W,_,_=quantize_and_cache(job,key,bal_H(Hq[L],p),Hq[L],p,rlim_mode='step2')
                Ws[key]=W
        elif job.startswith('A2'):
            # sequential compensated: parse alpha and p from job name A2_a002_p075 etc.
            parts=job.split('_'); alpha=float(parts[1][1:])/100.0; p=float(parts[2][1:])/100.0
            Xt=capture_Xt()
            from transformers import AutoModelForCausalLM, AutoConfig
            model=AutoModelForCausalLM.from_pretrained(str(P3),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            mods=dict(model.named_modules())
            for L in LAYERS:
                key=f'model.layers.{L}.self_attn.v_proj'
                store=capture_X(model,wins,[L])
                Xq=torch.cat(store[L]); del store
                Hq=(Xq.float().T@Xq.float())/262144
                Ctq=(Xt[L].float().T@Xq.float())/262144
                Worig=get_w(SRC,key).float()
                md=float(Hq.diagonal().mean())
                Hreg=Hq+alpha*md*torch.eye(Hq.shape[0])
                Xsol=torch.linalg.solve(Hreg.to(DEV),Ctq.to(DEV).T)
                Wcomp=(Worig.to(DEV)@Xsol).float().cpu()
                del Xq,Xsol,Hreg; gc.collect(); torch.cuda.empty_cache()
                W,_,_=quantize_and_cache(job,key,bal_H(Hq,p),Hq,p,rlim_mode='step2',W_override=Wcomp)
                Ws[key]=W
                # patch working model in-memory for next layer
                with torch.no_grad():
                    mods[f'model.layers.{L}.self_attn.v_proj'].weight.data.copy_(W.to(mods[f'model.layers.{L}.self_attn.v_proj'].weight.device).to(torch.bfloat16))
                del Wcomp; gc.collect()
            del model,mods; gc.collect(); torch.cuda.empty_cache()
        elif job.startswith('B1'):
            p=int(job.split('_p')[1])/100.0
            for L in LAYERS:
                key=f'model.layers.{L}.self_attn.v_proj'
                W,_,_=quantize_and_cache(job,key,bal_H(full[L]['attn'],p),full[L]['attn'],p,cap=0.298,rlim_fixed=0.305,gammas=(1.00,0.50,0.25,0.15),mult=1.00)
                Ws[key]=W
        elif job.startswith('B2'):
            eps=0.05 if 'eps005' in job else 0.20
            for L in LAYERS:
                key=f'model.layers.{L}.self_attn.v_proj'
                Hb=bal_H(full[L]['attn'],0.75)
                md=float(Hb.diagonal().mean())
                Hs=((1-eps)*Hb.float()+eps*md*torch.eye(Hb.shape[0])).contiguous()
                W,_,_=quantize_and_cache(job,key,Hs,Hs,0.75,cap=0.328,rlim_fixed=0.315,gammas=(0.80,0.30),bcd_P=2)
                Ws[key]=W
        elif job.startswith('B3'):
            for L in LAYERS:
                key=f'model.layers.{L}.self_attn.v_proj'
                W,_,_=quantize_and_cache(job,key,bal_H(full[L]['attn'],0.75),full[L]['attn'],0.75,cap=0.305,rlim_fixed=0.305,skip_bcd=True)
                Ws[key]=W
        else: raise ValueError(job)
        SCRATCH=build_dir(job,Ws)
        blf.write(json.dumps(dict(job=job,built=str(SCRATCH),n=len(Ws)))+chr(10)); blf.flush()
        print(job,'built',SCRATCH,'%.0fs'%(time.time()-t00),flush=True)
        del Ws; gc.collect()
    lf.close(); blf.close(); print('FIXES94 BUILD DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
