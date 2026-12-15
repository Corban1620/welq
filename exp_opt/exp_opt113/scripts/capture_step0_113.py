"""exp113 Step0 capture: (1) propagated H_q for L18/L28 v/gate via standalone layer forward on model_v111 over exact exp92 TriMix cal256; (2) evaluation-only input grams for L18.v/L18.up/L28.v/L28.gate on WT2/C4/OOD3 windows (diagnostic metric only; never used as quantization Hessian)."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from layerlib113 import LayerRunner, embed_tokens_cpu
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results'); EG=WORK/'eval_grams113'; HQ=WORK/'hq113'
M111=Path('../exp_opt111/work/model_v111')
DEV=torch.device('cuda:0')
def trimix_windows():
    from transformers import AutoTokenizer
    from datasets import load_dataset
    from diag73 import SRC
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:128*1024]
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wtoks=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
    wins=[]
    for toks in (ctoks,ftoks,wtoks):
        for i in range(len(toks)//1024): wins.append(toks[i*1024:(i+1)*1024])
    assert len(wins)==256 and sum(len(w) for w in wins)==262144
    return wins
def run_pass(runner, X_cpu, layers, targets, gram_dtype='bf16'):
    """Process X_cpu [N,1024,4096] bf16 in place through given layers; capture input grams for sites {L:{'attn','mlp'}}.
    targets: dict L -> set('attn','mlp'); returns dict (L,site)->gram fp32 avg over tokens."""
    N,T,H=X_cpu.shape; ntok=N*T; grams={}
    dev=DEV
    for L in layers:
        runner.load_teacher(L)
        capture=targets.get(L,set())
        for b0 in range(0,N,4):
            b1=min(N,b0+4); xb=X_cpu[b0:b1].to(dev,non_blocking=False)
            xnorm=runner.layer.input_layernorm(xb)
            if 'attn' in capture:
                if gram_dtype=='bf16':
                    z=xnorm.reshape(-1,H).to(torch.bfloat16); g=(z.T@z).float().cpu()
                else:
                    z=xnorm.reshape(-1,H).float(); g=(z.T@z).cpu()
                k=(L,'attn'); grams[k]=g if k not in grams else grams[k]+g
            pe=runner.pe(T)
            with torch.inference_mode():
                attn_out,_=runner.layer.self_attn(xnorm,position_embeddings=pe,attention_mask=None,cache=None,use_cache=False)
                xmid=xb+attn_out
                xn2=runner.layer.post_attention_layernorm(xmid)
                if 'mlp' in capture:
                    if gram_dtype=='bf16':
                        z=xn2.reshape(-1,H).to(torch.bfloat16); g=(z.T@z).float().cpu()
                    else:
                        z=xn2.reshape(-1,H).float(); g=(z.T@z).cpu()
                    k=(L,'mlp'); grams[k]=g if k not in grams else grams[k]+g
                mlp_out=runner.layer.mlp(xn2)
                y=(xmid+mlp_out).to(torch.bfloat16)
            X_cpu[b0:b1].copy_(y.cpu())
            del xb,xnorm,attn_out,xmid,xn2,mlp_out,y
            if (b0//4)%16==15: torch.cuda.empty_cache()
        del capture
        if L%4==0: print('  pass layer',L,'%.0fs'%(time.time()-t0),flush=True)
    out={k:(((v/ntok).float()+((v/ntok).float()).T)/2).contiguous() for k,v in grams.items()}
    return out
t0=time.time()
def main():
    global t0
    t0=time.time(); EG.mkdir(parents=True,exist_ok=True); HQ.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'step0_capture113.jsonl','a')
    # 1) propagated H_q on model_v111 (exact TriMix cal256, zero LAMBADA)
    need_hq=[f for f in ['L18_attn.pt','L18_mlp.pt','L28_attn.pt','L28_mlp.pt'] if not (HQ/f).exists()]
    if need_hq:
        wins=trimix_windows(); X=embed_tokens_cpu(M111,wins); print('Hq X',tuple(X.shape),'%.0fs'%(time.time()-t0),flush=True)
        runner=LayerRunner(M111); targets={18:{'attn','mlp'},28:{'attn','mlp'}}
        H=run_pass(runner,X,list(range(29)),targets,'bf16')
        del runner,X; gc.collect(); torch.cuda.empty_cache()
        for (L,site),Hm in H.items():
            torch.save(Hm,str(HQ/f'L{L}_{site}.pt'))
            # compare gate/up cached exp112 if available
            cmp_=None
            if site=='mlp':
                cp=Path(f'../exp_opt112/work/hq112/gate_L{L}.pt')
                if cp.exists():
                    old=torch.load(str(cp),weights_only=False,map_location='cpu').float()
                    cmp_=dict(rel_diff=float((Hm-old).norm()/max(old.norm(),1e-30)),maxdiff=float((Hm-old).abs().max()))
            rec=dict(kind='hq_capture',layer=L,site=site,ntok=262144,source='model_v111 sequential standalone-layer forward; exp92 TriMix cal256; zero LAMBADA',compare_exp112=cmp_)
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    else:
        print('Hq cached',flush=True)
    # 2) evaluation diagnostic grams on teacher model SRC (NOT used in any quantizer Hessian)
    need_eg=[b for b in ['WT2','C4','OOD3'] if not (EG/f'{b}.pt').exists()]
    if need_eg:
        from diag73 import SRC
        cache=Path('../exp_opt1/work/eval/2.0')
        winmap={
          'WT2':[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'] for i in range(20)],
          'C4':[w.reshape(-1) for w in torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False)],
          'OOD3':[w.reshape(-1) for w in torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)]}
        # per-bench diagnostic grams (teacher BF16 forward through layers 0..28)
        for b in need_eg:
            Xb=embed_tokens_cpu(SRC,winmap[b]); runner=LayerRunner(SRC)
            Hb=run_pass(runner,Xb,list(range(29)),targets,'fp32')
            del runner,Xb; gc.collect(); torch.cuda.empty_cache()
            out={f'L{L}.{site}':Hb[(L,site)] for L in (18,28) for site in ('attn','mlp')}
            torch.save(out,str(EG/f'{b}.pt'))
            rec=dict(kind='eval_gram',bench=b,ntok=20*1024,keys=sorted(out.keys()),source='teacher BF16 model; evaluation-only diagnostic Hessians for Step0 ablation; NEVER used as quantization Hessian')
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t0),flush=True)
    lf.close(); print('CAPTURE_STEP0_113 DONE %.0fs'%(time.time()-t0),flush=True)
if __name__=='__main__': main()
