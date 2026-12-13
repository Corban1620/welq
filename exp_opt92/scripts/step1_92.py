"""exp92 Step1: (a) GPU encode bit-identical verification + timing on L1 gate/down payloads; (b) WMMA all-4-gram accuracy on L1."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import SRC, DEV
from sphere79 import LeaderCoder
from fastpack90 import encode_fast, unpack8_fast, pack8_fast
from encode_gpu92 import EncoderGPU
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results')
def main():
    t00=time.time()
    coder=LeaderCoder(32); enc=EncoderGPU(coder)
    ckpt=torch.load('../exp_opt89/work/welq_sphere_v89.pt',weights_only=False,map_location='cpu')
    lf=open(RES/'encode92.jsonl','a')
    for key in ['model.layers.1.mlp.gate_proj','model.layers.1.mlp.down_proj']:
        e=ckpt['matrices'][key]; pu=e['packed_u64']
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw,k=unpack8_fast(hi,lo)
        V=coder.decode(k.reshape(-1),rw.reshape(-1)).astype(np.float32)
        t=time.time(); ks_f,rw_f=encode_fast(coder,V); t_cpu=time.time()-t
        Vt=torch.from_numpy(V).to(DEV)
        torch.cuda.synchronize(); t=time.time(); ks_g,rw_g=enc.encode(Vt); torch.cuda.synchronize(); t_gpu=time.time()-t
        ks_gn=ks_g.cpu().numpy(); rw_gn=rw_g.cpu().numpy()
        eq_ks=bool((ks_gn==ks_f).all()); eq_rw=bool((rw_gn==rw_f).all())
        hi_g,lo_g=pack8_fast(rw_gn.reshape(-1,8),ks_gn.reshape(-1,8))
        eq_pack=bool((hi_g==hi).all() and (lo_g==lo).all())
        # second timing run (warm)
        torch.cuda.synchronize(); t=time.time(); ks_g,rw_g=enc.encode(Vt); torch.cuda.synchronize(); t_gpu2=time.time()-t
        rec=dict(key=key,codes=int(V.shape[0]),cpu_encode_s=round(t_cpu,2),gpu_encode_s=round(t_gpu,2),gpu_encode_s_warm=round(t_gpu2,2),
                 ks_equal=eq_ks,ranks_equal=eq_rw,packed_equal=eq_pack,bit_error=0.0 if (eq_ks and eq_rw and eq_pack) else 9e9)
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(key,rec,'%.0fs'%(time.time()-t00),flush=True)
        assert eq_ks and eq_rw and eq_pack
        del V,Vt,pu; gc.collect(); torch.cuda.empty_cache()
    lf.close()
    # WMMA all-4-gram accuracy on L1 (attn via q, mlp via gate, o, down) over cal256 C4train
    from transformers import AutoModelForCausalLM
    toks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)
    wins=[toks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(256)]
    batches=[torch.cat(wins[i:i+4],dim=0) for i in range(0,256,4)]
    gmap={'attn':'model.layers.1.self_attn.q_proj','mlp':'model.layers.1.mlp.gate_proj','o':'model.layers.1.self_attn.o_proj','down':'model.layers.1.mlp.down_proj'}
    Href={k:None for k in gmap}; Hfast={k:None for k in gmap}
    t_ref={k:0.0 for k in gmap}; t_fast={k:0.0 for k in gmap}
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    mods=dict(model.named_modules())
    def mk(gk):
        def hook(mod,inp,out):
            x=inp[0].detach().reshape(-1,inp[0].shape[-1])
            ts=time.perf_counter(); gr=(x.float().T@x.float()).cpu(); t_ref[gk]+=time.perf_counter()-ts
            Href[gk]=gr if Href[gk] is None else Href[gk]+gr
            xb=x.to(torch.bfloat16)
            ts=time.perf_counter(); gf=(xb.T@xb).float().cpu(); t_fast[gk]+=time.perf_counter()-ts
            Hfast[gk]=gf if Hfast[gk] is None else Hfast[gk]+gf
        return hook
    hs=[mods[v].register_forward_hook(mk(k)) for k,v in gmap.items()]
    for b in batches:
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del model,mods; gc.collect(); torch.cuda.empty_cache()
    lf=open(RES/'wmma92.jsonl','a')
    for gk in gmap:
        Hr=(Href[gk]/262144).float(); Hf=(Hfast[gk]/262144).float()
        rec=dict(gram=gk,finite=bool(torch.isfinite(Hf).all()),rel_Frob=float((Hf-Hr).norm()/Hr.norm()),
                 t_ref_s=round(t_ref[gk],1),t_fast_s=round(t_fast[gk],1))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
        del Hr,Hf; gc.collect()
    lf.close(); print('STEP1_92 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
