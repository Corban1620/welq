"""exp92 Stage2 capture v2: WMMA all-layer TriMix grams, per-pass/per-group checkpoints (restart-safe)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from pathlib import Path
WORK=Path('../exp_opt92/work'); RES=Path('../exp_opt92/results'); FD=WORK/'grams92'/'full'
def run_hooks(model,mods,batches,specs):
    grams={}
    def mk(gk):
        def hook(mod,inp,out):
            x=inp[0].detach().reshape(-1,inp[0].shape[-1]).to(torch.bfloat16)
            g=(x.T@x).float().cpu()
            grams[gk]=g if gk not in grams else grams[gk]+g
        return hook
    hs=[mods[name].register_forward_hook(mk(gk)) for gk,name in specs]
    for b in batches:
        with torch.inference_mode(): model.model(input_ids=b.to(DEV),use_cache=False)
    for h in hs: h.remove()
    return grams
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time(); FD.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:128*1024]
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wtoks=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
    streams={'c4':ctoks,'fwe':ftoks,'wt2':wtoks}
    lf=open(RES/'capture92_full.jsonl','a')
    def afile(L,s,part): return FD/f'L{L}_{s}_{part}.pt'
    todo=[s for s in streams if not (afile(0,s,'A').exists() and afile(35,s,'down').exists())]
    if todo:
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        mods=dict(model.named_modules())
        for sname in todo:
            toks=streams[sname]; nw=len(toks)//1024; ntok=nw*1024
            wins=[toks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(nw)]
            batches=[torch.cat(wins[i:i+4],dim=0) for i in range(0,nw,4)]
            if not afile(0,sname,'A').exists():
                tc=time.time()
                specs=[]
                for L in range(36):
                    specs.append((f'attn{L}',f'model.layers.{L}.self_attn.q_proj'))
                    specs.append((f'o{L}',f'model.layers.{L}.self_attn.o_proj'))
                    specs.append((f'mlp{L}',f'model.layers.{L}.mlp.gate_proj'))
                gA=run_hooks(model,mods,batches,specs); tA=time.time()-tc
                for L in range(36):
                    d={}
                    for pre in ('attn','o','mlp'):
                        H=(gA[f'{pre}{L}']/ntok).float(); d[pre]=((H+H.T)/2).contiguous(); assert torch.isfinite(d[pre]).all()
                    torch.save(d,str(afile(L,sname,'A')))
                del gA; gc.collect(); torch.cuda.empty_cache()
                print(sname,'passA done %.0fs'%(time.time()-t00),flush=True)
            else:
                tA=0.0; print(sname,'passA cached',flush=True)
            td=time.time()
            for g0 in range(0,36,6):
                if afile(g0,sname,'down').exists(): continue
                specs=[(f'down{L}',f'model.layers.{L}.mlp.down_proj') for L in range(g0,g0+6)]
                gB=run_hooks(model,mods,batches,specs)
                for L in range(g0,g0+6):
                    H=(gB[f'down{L}']/ntok).float(); H=((H+H.T)/2).contiguous(); assert torch.isfinite(H).all()
                    torch.save(H,str(afile(L,sname,'down')))
                del gB; gc.collect(); torch.cuda.empty_cache()
                print(sname,'down group',g0,'%.0fs'%(time.time()-t00),flush=True)
            tD=time.time()-td
            lf.write(json.dumps(dict(stream=sname,ntok=ntok,passA_s=round(tA,1),passDown_s=round(tD,1),total_s=round(tA+tD,1)))+chr(10)); lf.flush()
        del model,mods; gc.collect(); torch.cuda.empty_cache()
    for L in range(36):
        mixed={}
        for pre in ('attn','o','mlp'):
            mixed[pre]=(0.5*torch.load(str(afile(L,'c4','A')),weights_only=False)[pre].float()
                        +0.25*torch.load(str(afile(L,'fwe','A')),weights_only=False)[pre].float()
                        +0.25*torch.load(str(afile(L,'wt2','A')),weights_only=False)[pre].float()).contiguous()
        mixed['down']=(0.5*torch.load(str(afile(L,'c4','down')),weights_only=False).float()
                       +0.25*torch.load(str(afile(L,'fwe','down')),weights_only=False).float()
                       +0.25*torch.load(str(afile(L,'wt2','down')),weights_only=False).float()).contiguous()
        for k,v in mixed.items(): assert torch.isfinite(v).all(),(L,k)
        torch.save(mixed,str(FD/f'L{L}.pt'))
    lf.close(); print('CAPTURE92_FULL DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
