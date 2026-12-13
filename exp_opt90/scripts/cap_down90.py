"""exp90 capture profile (down part): batch=4, 6-layer groups, GPU gram compute + CPU accumulate, per-group file save/resume."""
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
    batches=[torch.stack(wins[i:i+4]) for i in range(0,256,4)]
    lf=open(RES/'cap_down90.jsonl','a')
    done={json.loads(l)['group'] for l in open(RES/'cap_down90.jsonl')} if (RES/'cap_down90.jsonl').exists() else set()
    todo=[g0 for g0 in range(0,36,6) if g0 not in done]
    if todo:
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        mods=dict(model.named_modules())
        for g0 in todo:
            grams={}
            def mk(gk):
                def hook(mod,inp,out):
                    x=inp[0].detach().float().reshape(-1,inp[0].shape[-1])
                    g=(x.T@x).cpu()
                    grams[gk]=g if gk not in grams else grams[gk]+g
                return hook
            hs=[mods[f'model.layers.{L}.mlp.down_proj'].register_forward_hook(mk(f'down{L}')) for L in range(g0,g0+6)]
            tc=time.time()
            for b in batches:
                with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
            for h in hs: h.remove()
            gs=time.time()-tc
            for gk,g in grams.items():
                L=int(gk[4:]); H=(g/262144).float(); assert torch.isfinite(H).all()
                torch.save(H.contiguous(),str(FD/f'L{L}_down.pt'))
            lf.write(json.dumps(dict(group=g0,sec=round(gs,1),batch=4))+'\n'); lf.flush()
            print('down group',g0,'%.0fs'%gs,'cum %.0fs'%(time.time()-t00),flush=True)
            del grams; gc.collect(); torch.cuda.empty_cache()
        del model,mods; gc.collect(); torch.cuda.empty_cache()
    # merge passA + down into fullcal per layer
    for L in range(36):
        pa=torch.load(str(FD/f'L{L}_passA.pt'),weights_only=False)
        dn=torch.load(str(FD/f'L{L}_down.pt'),weights_only=False)
        out=dict(pa); out['down']=dn
        assert set(out.keys())=={'attn','o','mlp','down'}
        torch.save(out,str(FD/f'L{L}.pt'))
    lf.close(); print('CAP_DOWN90 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
