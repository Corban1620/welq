"""exp88 Step2.4: streaming H_eval20 capture per layer -> all-252 d_eval/d_bulk vs EXL3 for model_v88."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results'); M89=WORK/'model_v89'
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    cache=Path('../exp_opt1/work/eval/2.0')
    windows=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    lf=open(RES/'eval252_89.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'eval252_89.jsonl')} if (RES/'eval252_89.jsonl').exists() else set()
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    with safe_open(str(EXL3),framework='pt') as fx:
        for L in range(36):
            keys=[f'model.layers.{L}.self_attn.q_proj',f'model.layers.{L}.self_attn.k_proj',f'model.layers.{L}.self_attn.v_proj',
                  f'model.layers.{L}.self_attn.o_proj',f'model.layers.{L}.mlp.gate_proj',f'model.layers.{L}.mlp.up_proj',f'model.layers.{L}.mlp.down_proj']
            if all(k in done for k in keys): continue
            grams={}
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
            assert len(hs)==7,(len(hs),L)
            for w in windows:
                with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
            for h in hs: h.remove()
            for key in keys:
                if key in done: continue
                H=(grams[key]/20480).float(); H=((H+H.T)/2).contiguous()
                Whf=get_w(SRC,key).float(); W89=get_w(M89,key).float(); Wx=P41.dequant(fx,key).T.contiguous().float()
                Hg=H.to(DEV)
                tv=None; tvals=None
                if Hg.shape[0]>4096:
                    X=torch.randn(Hg.shape[0],24,device=DEV)
                    lv,vecs=torch.lobpcg(Hg,k=8,X=X,largest=True,niter=100,tol=1e-8)
                    order=torch.argsort(lv,descending=True); tvals=lv[order].contiguous(); tv=vecs[:,order].contiguous()
                    del lv,vecs
                else:
                    try:
                        _vals,_vecs=torch.linalg.eigh(Hg)
                        tv=_vecs[:,-8:].flip(1).contiguous(); tvals=_vals[-8:].flip(0).contiguous()
                        del _vals,_vecs
                    except Exception as _e:
                        print('gpu eigh failed, CPU fallback:',_e,flush=True)
                        _vals,_vecs=torch.linalg.eigh(Hg.cpu())
                        tv=_vecs[:,-8:].flip(1).to(DEV).contiguous(); tvals=_vals[-8:].flip(0).to(DEV).contiguous()
                        del _vals,_vecs
                vals=None
                def sqb(W_):
                    Wg=W_.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
                    def J(E_,bulk=False):
                        Jf=float(((E_@Hg)*E_).sum())
                        if not bulk: return Jf
                        proj=E_@tv[:,:8]; return Jf-float(((proj**2)*tvals[:8][None,:]).sum())
                    Jr=J(Wf); Jrb=J(Wf,True)
                    return (-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)), -10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30)))
                sw,sbw=sqb(W89); se,sbe=sqb(Wx)
                rec=dict(key=key,kind=key.split('.')[-1].replace('_proj',''),layer=L,
                         welq_evl=round(sw,3),welq_bulk=round(sbw,3),exl3_evl=round(se,3),exl3_bulk=round(sbe,3),
                         delta_evl=round(sw-se,3),delta_bulk=round(sbw-sbe,3),
                         rms=round(float(((W89-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4),
                         maxd=round(float((W89-Whf).abs().max()),4))
                lf.write(json.dumps(rec)+'\n'); lf.flush()
                del Hg,W89,Wx,H; gc.collect(); torch.cuda.empty_cache()
            del grams; gc.collect()
            print('eval252 L',L,'%.0fs'%(time.time()-t00),flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    lf.close(); print('EVAL252 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
