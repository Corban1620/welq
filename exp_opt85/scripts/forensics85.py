"""exp85 Part A2: 252-matrix H_eval_bulk audit + alpha gains + per-head v audit (per-layer fp32 capture)."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt85/work'); RES=Path('../exp_opt85/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
V83=Path('../exp_opt83/work/model_v83')
def capture_layer(model,keys,windows):
    grams={}; ntok=0
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=x.float().T@x.float()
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
        H=(v/ntok).cpu().float(); out[k]=((H+H.T)/2).contiguous()
    return out,ntok
def top8_eig(H):
    """Top-8 eigenpairs of H [N,N] GPU fp32. Returns (vals [8] desc, vecs [N,8])."""
    Hg=H.to(DEV)
    if Hg.shape[0]<=4096:
        vals,vecs=torch.linalg.eigh(Hg)
        return vals[-8:].flip(0).contiguous(), vecs[:,-8:].flip(1).contiguous()
    # lobpcg for large
    X=torch.randn(Hg.shape[0],24,device=DEV)
    vals,vecs=torch.lobpcg(Hg,k=8,X=X,largest=True,niter=100,tol=1e-8)
    order=torch.argsort(vals,descending=True)
    return vals[order].contiguous(), vecs[:,order].contiguous()
def q_energy(E_rows,H,top_vals,top_vecs,topk=8):
    """E_rows [M,N] error rows: returns (J_full, J_bulk) sums: sum_r e H e^T and bulk (top8 removed)."""
    EH=E_rows@H
    Jfull=float((EH*E_rows).sum())
    proj=E_rows@top_vecs[:,:topk]  # [M,8]
    Jtop=float(((proj**2)*top_vals[:topk][None,:]).sum())
    return Jfull,Jfull-Jtop
def main():
    t00=time.time(); WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    from transformers import AutoModelForCausalLM
    cache=Path('../exp_opt1/work/eval/2.0')
    windows=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    lf=open(RES/'bulk85.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'bulk85.jsonl')} if (RES/'bulk85.jsonl').exists() else set()
    vgrams={}
    if (WORK/'grams85_eval_v.pt').exists(): vgrams=torch.load(str(WORK/'grams85_eval_v.pt'),weights_only=False)
    with safe_open(str(EXL3),framework='pt') as fx:
        for L in range(36):
            keys=[f'model.layers.{L}.self_attn.q_proj',f'model.layers.{L}.self_attn.k_proj',f'model.layers.{L}.self_attn.v_proj',f'model.layers.{L}.self_attn.o_proj',f'model.layers.{L}.mlp.gate_proj',f'model.layers.{L}.mlp.up_proj',f'model.layers.{L}.mlp.down_proj']
            if all(k in done for k in keys): continue
            model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
            grams,ntok=capture_layer(model,keys,windows)
            del model; gc.collect(); torch.cuda.empty_cache()
            assert ntok==20480 and all(torch.isfinite(g).all() for g in grams.values())
            # distinct Hessians: attn_in (qkv share), o_in, mlp_in (gate/up), down_in (cache v grams for Part B/C reuse)
            vgrams[keys[2]]=grams[keys[2]]
            torch.save(vgrams,str(WORK/'grams85_eval_v.pt'))
            # top8 per distinct input dim group (compute per module's own H; qkv identical inputs->same gram values from hooks? grams per module are from same activations so equal up to fp; compute per module for exactness on qkv/o/gate/up/down distinct: use per-module H)
            for key in keys:
                if key in done: continue
                H=grams[key]; N=H.shape[0]
                tvals,tvecs=top8_eig(H)
                top1_frac=float(tvals[0]/H.diagonal().sum()) if float(H.diagonal().sum())>0 else 0.0
                Whf=get_w(SRC,key).float(); Ww=get_w(V83,key).float(); Wex=P41.dequant(fx,key).T.contiguous().float()
                Hg=H.to(DEV)
                def metrics(W):
                    E=(W-Whf).to(DEV)
                    Jf_w,Jb_w=q_energy(E,Hg,tvals,tvecs)
                    Jr,Jrb=q_energy(Whf.to(DEV),Hg,tvals,tvecs)
                    sq_f=-10*math.log10(max(Jf_w/max(Jr,1e-30),1e-30))
                    sq_b=-10*math.log10(max(Jb_w/max(Jrb,1e-30),1e-30))
                    # alpha gains: Tr(What H W^T)/Tr(W H W^T)
                    a_gain=float(((W.to(DEV)@Hg)*W.to(DEV)).sum()/max(float(((Whf.to(DEV)@Hg)*Whf.to(DEV)).sum()),1e-30))
                    # bulk alphas via top8 subtraction
                    def bulkE(Wm):
                        _,Jb=q_energy(Wm.to(DEV),Hg,tvals,tvecs); return Jb
                    a_bulk=bulkE(W)/max(bulkE(Whf),1e-30)
                    return sq_f,sq_b,a_gain,a_bulk
                sw,bw,ag,ab=metrics(Ww); se,be,aeg,aeb=metrics(Wex)
                rec=dict(key=key,kind=key.split('.')[-1],layer=L,welq_evl=round(sw,3),exl3_evl=round(se,3),delta_evl=round(sw-se,3),
                         welq_bulk=round(bw,3),exl3_bulk=round(be,3),delta_bulk=round(bw-be,3),
                         alpha_gain=round(ag,4),alpha_bulk=round(ab,4),alpha_exl3_gain=round(aeg,4),alpha_exl3_bulk=round(aeb,4),
                         top1_frac=round(top1_frac,4),top8_frac=round(float(tvals.sum()/H.diagonal().sum()),4),
                         welq_rms=round(float(((Ww-Whf)**2).mean().sqrt()/Whf.square().mean().sqrt()),4))
                if key.endswith('v_proj'):
                    # per-head (8 heads x128 rows): MSE ratio + worst head SQNR gap vs EXL3 (full H)
                    Ew=(Ww-Whf).to(DEV); Ee=(Wex-Whf).to(DEV)
                    hw=(Ew@Hg*Ew).sum(1); he=(Ee@Hg*Ee).sum(1); sig=((Whf.to(DEV)@Hg)*Whf.to(DEV)).sum(1)
                    sqw_h=-10*torch.log10((hw.reshape(8,128).mean(1)/sig.reshape(8,128).mean(1)).clamp_min(1e-30))
                    sqe_h=-10*torch.log10((he.reshape(8,128).mean(1)/sig.reshape(8,128).mean(1)).clamp_min(1e-30))
                    mse_w=(Ew**2).reshape(8,-1).mean(1)
                    rec['head_mse_ratio']=round(float(mse_w.max()/mse_w.mean()),3)
                    rec['head_worst_gap']=round(float((sqw_h-sqe_h).min()),3)
                lf.write(json.dumps(rec)+'\n'); lf.flush()
                del Whf,Ww,Wex,Hg,tvals,tvecs; gc.collect(); torch.cuda.empty_cache()
            del grams; gc.collect(); torch.cuda.empty_cache()
            print('layer',L,'done %.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('FORENSICS85 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
