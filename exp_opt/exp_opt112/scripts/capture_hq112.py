"""exp112 Step A.2: propagate exp92 TriMix cal256 windows through model_v111 (zero LAMBADA) -> H_q grams for gate_proj + v_proj all layers."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from diag73 import SRC
WORK=Path('../exp_opt112/work'); RES=Path('../exp_opt112/results'); HQ=WORK/'hq112'
def main():
    t00=time.time(); HQ.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:128*1024]
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wtoks=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
    wins=[]
    for toks in (ctoks,ftoks,wtoks):
        for i in range(len(toks)//1024): wins.append(toks[i*1024:(i+1)*1024])
    ntok=len(wins)*1024
    assert len(wins)==256 and ntok==262144, (len(wins),ntok)
    print('TriMix cal256 windows',len(wins),'tokens',ntok,flush=True)
    M=Path('../exp_opt111/work/model_v111')
    model=AutoModelForCausalLM.from_pretrained(str(M),dtype=torch.bfloat16,device_map='cuda:0',low_cpu_mem_usage=True); model.eval()
    emb_cpu=model.model.embed_tokens.weight.detach().cpu()
    model.model.embed_tokens.to('cpu'); torch.cuda.empty_cache()
    dev=torch.device('cuda:0')
    mods=dict(model.named_modules())
    targets=[]
    for L in range(6,36):
        targets.append((f'gate_L{L}',f'model.layers.{L}.mlp.gate_proj'))
    for L in range(6,12):
        targets.append((f'v_L{L}',f'model.layers.{L}.self_attn.v_proj'))
    grams={}
    def mk(key):
        def hook(mod,args):
            x=args[0].detach().reshape(-1,args[0].shape[-1])
            g=(x.to(torch.bfloat16).T@x.to(torch.bfloat16)).float().cpu()
            if key in grams: grams[key].add_(g)
            else: grams[key]=g
        return hook
    hs=[mods[mname].register_forward_pre_hook(mk(key)) for key,mname in targets]
    t1=time.time()
    with torch.inference_mode():
        for wi,w in enumerate(wins):
            ie=torch.nn.functional.embedding(w.view(1,-1)[0],emb_cpu).unsqueeze(0).to(dev)
            model.model(inputs_embeds=ie,use_cache=False)
            del ie
            if (wi+1)%32==0:
                print('capture window',wi+1,'/',len(wins),'%.0fs'%(time.time()-t1),flush=True)
                gc.collect(); torch.cuda.empty_cache()
    for h in hs: h.remove()
    for L in range(6,36):
        H=(grams[f'gate_L{L}']/ntok).float(); H=((H+H.T)/2).contiguous(); assert torch.isfinite(H).all()
        torch.save(H,str(HQ/f'gate_L{L}.pt'))
    for L in range(6,12):
        H=(grams[f'v_L{L}']/ntok).float(); H=((H+H.T)/2).contiguous(); assert torch.isfinite(H).all()
        torch.save(H,str(HQ/f'v_L{L}.pt'))
    lf=open(RES/'hq_capture112.jsonl','a')
    lf.write(json.dumps(dict(kind='capture',n_windows=len(wins),ntok=ntok,targets=len(targets),wall_s=round(time.time()-t00,1),
                             source='exp92 TriMix cal256 windows propagated through model_v111; zero LAMBADA'))+'\n'); lf.close()
    print('CAPTURE_HQ112 DONE targets',len(targets),'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
