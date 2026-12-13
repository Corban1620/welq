"""exp89 Step1.1: L0,1,4,5 x q/k/o/down safety: Sphere8 p0.75 vs p1.0 (cal256/eval20 fresh o/down grams; attn from exp85 grams)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from quant_core89 import quantize_sphere8, bal_H, rms_rel
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results'); SC=WORK/'s1cache'
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
LAYERS=[0,1,4,5]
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
    return out,ntok
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time(); SC.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    calwin=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    assert not ({tuple(w[0,:16].tolist()) for w in calwin}&eval_starts)
    cache=Path('../exp_opt1/work/eval/2.0')
    evwin=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    okeys=[f'model.layers.{L}.self_attn.o_proj' for L in LAYERS]+[f'model.layers.{L}.mlp.down_proj' for L in LAYERS]
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    cal_od,ntok=capture(model,okeys,calwin); print('cal256 o/down ntok',ntok,'%.0fs'%(time.time()-t00),flush=True)
    ev_od,_=capture(model,okeys,evwin); print('eval20 o/down done %.0fs'%(time.time()-t00),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    torch.save(cal_od,str(WORK/'grams89_cal256_od_s1.pt')); torch.save(ev_od,str(WORK/'grams89_eval_od_s1.pt'))
    allv=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    evv=torch.load('../exp_opt85/work/grams85_eval_v.pt',weights_only=False)
    def calgram(key):
        if key.endswith('v_proj') or key.endswith('q_proj') or key.endswith('k_proj'):
            return allv[key.split('.self_attn.')[0]+'.self_attn.v_proj']
        return cal_od[key]
    def evgram(key):
        if key.endswith('v_proj') or key.endswith('q_proj') or key.endswith('k_proj'):
            return evv[key.split('.self_attn.')[0]+'.self_attn.v_proj']
        return ev_od[key]
    tops={}; exl={}
    def metrics(Whf,W,key,fx):
        He=evgram(key); Hg=He.to(DEV)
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
    lf=open(RES/'safety89.jsonl','a')
    done={(json.loads(l)['key'],json.loads(l)['run']) for l in open(RES/'safety89.jsonl')} if (RES/'safety89.jsonl').exists() else set()
    KEYS=[f'model.layers.{L}.{g}.{p}_proj' for L in LAYERS for g,p in [('self_attn','q'),('self_attn','k'),('self_attn','o'),('mlp','down')]]
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in KEYS:
            Whf=get_w(SRC,key).float()
            tag=key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
            for p in (0.75,1.0):
                run=f'S8_p{p}'
                if (key,run) in done: continue
                cf=SC/f'{tag}_p{p}.pt'
                if cf.exists():
                    d=torch.load(str(cf),weights_only=False); W=d['W']; st=d['stats']
                else:
                    r=quantize_sphere8(key,bal_H(calgram(key),p),Hcal_raw=calgram(key),blk_in=4096,blk_out=128,rlim_mode='exp87')
                    W=r['W']; st=r['stats']
                    torch.save(dict(W=W,packed=r['packed'],stats=st),str(cf)); del r; gc.collect(); torch.cuda.empty_cache()
                m=metrics(Whf,W,key,fx)
                rec=dict(key=key,run=run,p=p,G=8,blk_in=4096,blk_out=128,**m,
                         bcd_sec=st['bcd_sec'],pack_s=st.get('pack_s'),iter0_s=st['iter0_s'],
                         bit_error=st['bit_error'],parity=st['parity'],damp_star=st['damp_star'])
                lf.write(json.dumps(rec)+'\n'); lf.flush()
                print(tag,'p',p,'De',m['delta_evl'],'Db',m['delta_bulk'],'rms',round(m['rms']*100,2),'%.0fs'%(time.time()-t00),flush=True)
                del W; gc.collect()
            del Whf; gc.collect()
    lf.close(); print('SAFETY89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
