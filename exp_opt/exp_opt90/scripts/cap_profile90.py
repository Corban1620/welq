"""exp90 Part C.1 capture profiling: batched (batch=8 windows) single-pass capture of cal256_C4train grams.
Pass A: attn/o/mlp hooks all layers (108), GPU accumulators. Pass B: down hooks in 6 groups of 6 layers (GPU accumulators).
Saves per-layer gram files work/grams90/fullcal/L{L}.pt {attn,o,mlp,down} for reuse. Times each pass."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt90/work'); RES=Path('../exp_opt90/results'); FD=WORK/'grams90'/'fullcal'
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time(); FD.mkdir(parents=True,exist_ok=True)
    toks=torch.load(str(WORK/'c4train_tokens.pt'),weights_only=False)
    wins=[toks[i*1024:(i+1)*1024] for i in range(256)]
    batches=[torch.stack(wins[i:i+2]) for i in range(0,256,2)]
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    mods=dict(model.named_modules())
    timing={}
    # Pass A: attn (q hook), o, mlp (gate hook) all layers
    gramsA={}
    def mkA(gk):
        def hook(mod,inp,out):
            x=inp[0].detach().float().reshape(-1,inp[0].shape[-1])
            g=(x.T@x).cpu()
            gramsA[gk]=g if gk not in gramsA else gramsA[gk]+g
        return hook
    hs=[]
    for L in range(36):
        hs.append(mods[f'model.layers.{L}.self_attn.q_proj'].register_forward_hook(mkA(f'attn{L}')))
        hs.append(mods[f'model.layers.{L}.self_attn.o_proj'].register_forward_hook(mkA(f'o{L}')))
        hs.append(mods[f'model.layers.{L}.mlp.gate_proj'].register_forward_hook(mkA(f'mlp{L}')))
    t=time.time()
    for b in batches:
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
    for h in hs: h.remove()
    timing['passA_attn_o_mlp_s']=round(time.time()-t,1)
    print('passA %.0fs'%(time.time()-t),flush=True)
    # save A grams per layer (cpu)
    per={}
    for gk,g in gramsA.items():
        _pre='attn' if gk.startswith('attn') else ('mlp' if gk.startswith('mlp') else 'o')
        L=int(gk[len(_pre):])
        per.setdefault(L,{})[_pre]=((g/262144).float().cpu())
    del gramsA; gc.collect(); torch.cuda.empty_cache()
    for L in range(36): torch.save(per[L],str(FD/f'L{L}_passA.pt'))
    # Pass B: down in 6 groups of 6 layers
    tB=time.time()
    for g0 in range(0,36,6):
        gramsB={}
        def mkB(gk):
            def hook(mod,inp,out):
                x=inp[0].detach().float().reshape(-1,inp[0].shape[-1])
                g=(x.T@x).cpu()
                gramsB[gk]=g if gk not in gramsB else gramsB[gk]+g
            return hook
        hs=[mods[f'model.layers.{L}.mlp.down_proj'].register_forward_hook(mkB(f'down{L}')) for L in range(g0,g0+6)]
        for b in batches:
            with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
        for h in hs: h.remove()
        for gk,g in gramsB.items():
            L=int(gk[4:]); per.setdefault(L,{})['down']=((g/262144).float().cpu())
        del gramsB; gc.collect(); torch.cuda.empty_cache()
        print('down group',g0,'%.0fs'%(time.time()-tB),flush=True)
    timing['passB_down_6groups_s']=round(time.time()-tB,1)
    del model,mods; gc.collect(); torch.cuda.empty_cache()
    for L in range(36):
        assert set(per[L].keys())=={'attn','o','mlp','down'}, (L,per[L].keys())
        for k,v in per[L].items(): assert torch.isfinite(v).all(), (L,k)
        torch.save(per[L],str(FD/f'L{L}.pt'))
    timing['total_s']=round(time.time()-t00,1)
    timing['ntok']=262144; timing['batch']=2
    json.dump(timing,open(RES/'cap_profile90.json','w'),indent=2)
    with open(RES/'cap_profile90.jsonl','w') as f: f.write(json.dumps(timing)+'\n')
    print('CAP_PROFILE90 DONE',timing,flush=True)
if __name__=='__main__': main()
