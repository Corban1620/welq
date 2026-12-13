"""exp88 Step3: uniform-Sphere8 preview on L1 q, L16 o, L1 down, L35 down (p in 1.0/0.85/0.75) + v83 ref rows.
Captures cal256 (o_in L16, down_in L1/L35) and eval20 grams in-script; q uses cal256 attn_in (exp85 allv)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from quant_core88 import quantize_sphere8, bal_H, rms_rel
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results')
V83=Path('../exp_opt83/work/model_v83')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
MODS=['model.layers.1.self_attn.q_proj','model.layers.16.self_attn.o_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
def capture(model,keys,windows):
    grams={}; ntok=0
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[k]=g if k not in grams else grams[k]+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==len(keys),(len(hs),keys)
    for w in windows:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
    for h in hs: h.remove()
    out={}
    for k,v in grams.items():
        H=(v/ntok).float(); out[k]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[k]).all()
    return out
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time()
    # windows
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    calwin=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    assert not ({tuple(w[0,:16].tolist()) for w in calwin}&eval_starts)
    cache=Path('../exp_opt1/work/eval/2.0')
    evwin=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    need=['model.layers.16.self_attn.o_proj','model.layers.1.mlp.down_proj','model.layers.35.mlp.down_proj']
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    cald=capture(model,need,calwin); print('cal256 captured %.0fs'%(time.time()-t00),flush=True)
    evid=capture(model,need,evwin); print('eval20 captured %.0fs'%(time.time()-t00),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    allv=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    gevalq=torch.load('../exp_opt88/work/grams88_eval_L1v.pt',weights_only=False)
    calmap={'model.layers.1.self_attn.q_proj':allv['model.layers.1.self_attn.v_proj'],
            'model.layers.16.self_attn.o_proj':cald['model.layers.16.self_attn.o_proj'],
            'model.layers.1.mlp.down_proj':cald['model.layers.1.mlp.down_proj'],
            'model.layers.35.mlp.down_proj':cald['model.layers.35.mlp.down_proj']}
    evmap={'model.layers.1.self_attn.q_proj':gevalq['model.layers.1.self_attn.v_proj'],
           'model.layers.16.self_attn.o_proj':evid['model.layers.16.self_attn.o_proj'],
           'model.layers.1.mlp.down_proj':evid['model.layers.1.mlp.down_proj'],
           'model.layers.35.mlp.down_proj':evid['model.layers.35.mlp.down_proj']}
    lf=open(RES/'step3_88.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'step3_88.jsonl')} if (RES/'step3_88.jsonl').exists() else set()
    tops={}; exl={}
    def metrics(Whf,W,key,fx):
        He=evmap[key]; Hg=He.to(DEV)
        if key not in tops:
            if Hg.shape[0]>4096:
                X=torch.randn(Hg.shape[0],24,device=DEV)
                lv,vecs=torch.lobpcg(Hg,k=8,X=X,largest=True,niter=100,tol=1e-8)
                o=torch.argsort(lv,descending=True); tops[key]=(lv[o].contiguous(),vecs[:,o].contiguous())
            else:
                vals,vecs=torch.linalg.eigh(Hg)
                tops[key]=(vals[-8:].flip(0).contiguous(),vecs[:,-8:].flip(1).contiguous())
        tv=tops[key]
        def sqb(W_):
            Wg=W_.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
            def J(E_,bulk=False):
                Jf=float(((E_@Hg)*E_).sum())
                if not bulk: return Jf
                proj=E_@tv[1][:,:8]; return Jf-float(((proj**2)*tv[0][:8][None,:]).sum())
            Jr=J(Wf); Jrb=J(Wf,True)
            return (-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)), -10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30)))
        sw,sbw=sqb(W.float().cpu())
        if key not in exl:
            Wx=P41.dequant(fx,key).T.contiguous().float(); se,sbe=sqb(Wx)
            exl[key]=(round(se,3),round(sbe,3),round(rms_rel(Wx,Whf),4)); del Wx
        se,sbe,re=exl[key]
        del Hg; gc.collect(); torch.cuda.empty_cache()
        return dict(welq_evl=round(sw,3),welq_bulk=round(sbw,3),exl3_evl=se,exl3_bulk=sbe,exl3_rms=re,
                    delta_evl=round(sw-se,3),delta_bulk=round(sbw-sbe,3),rms=round(rms_rel(W.float().cpu(),Whf),4),
                    maxd=round(float((W.float().cpu()-Whf).abs().max()),4))
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in MODS:
            Whf=get_w(SRC,key).float()
            if (key,'G0_v83') not in done:
                W=get_w(V83,key).float(); m=metrics(Whf,W,key,fx)
                lf.write(json.dumps(dict(key=key,run='G0_v83',p=None,G=4,**m,bcd_sec=0.0,bit_error=0.0))+'\n'); lf.flush()
                del W; gc.collect()
            for p in (1.0,0.85,0.75):
                run=f'S8_p{p}'
                if (key,run) in done: continue
                r=quantize_sphere8(key,bal_H(calmap[key],p),Hcal_raw=calmap[key],blk_in=4096,blk_out=128,rlim_mode='exp87')
                m=metrics(Whf,r['W'],key,fx)
                lf.write(json.dumps(dict(key=key,run=run,p=p,G=8,blk_in=4096,blk_out=128,**m,
                                         bcd_sec=r['stats']['bcd_sec'],bit_error=r['stats']['bit_error'],parity=r['stats']['parity']))+'\n'); lf.flush()
                print(key,'p',p,'De',m['delta_evl'],'Db',m['delta_bulk'],'%.0fs'%(time.time()-t00),flush=True)
                del r; gc.collect(); torch.cuda.empty_cache()
            del Whf; gc.collect()
    lf.close(); print('STEP3 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
