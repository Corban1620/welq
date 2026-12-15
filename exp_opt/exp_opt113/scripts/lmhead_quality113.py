"""exp113 Step2: WT2 quality check of lossless per-row symmetric INT8 lm_head vs original BF16 lm_head on model_v112."""
import sys,os,json,math,time,gc,argparse,torch
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt86/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from transformers import AutoModelForCausalLM
RES=Path('../exp_opt113/results'); WORK=Path('../exp_opt113/work'); M112=WORK/'model_v113'
def main():
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    cache=Path('../exp_opt1/work/eval/2.0')
    wins=[torch.load(str(cache/f'teacher_{i:05d}.pt'),weights_only=True)['input_ids'].unsqueeze(0) for i in range(20)]
    tl=torch.load('../exp_opt94/work/tl_WT2.pt',weights_only=False,map_location='cpu')
    model=AutoModelForCausalLM.from_pretrained(str(M112),dtype=torch.bfloat16,device_map='cuda:0',low_cpu_mem_usage=True); model.eval()
    emb_cpu=model.model.embed_tokens.weight.detach().cpu(); model.model.embed_tokens.to('cpu'); torch.cuda.empty_cache()
    dev=torch.device('cuda:0'); lmw=model.lm_head.weight; assert lmw.dtype==torch.bfloat16 and lmw.shape==(151936,4096)
    def run_eval():
        ns=0.0; ks=0.0; nt=0
        with torch.inference_mode():
            for i,w in enumerate(wins):
                ie=torch.nn.functional.embedding(w.view(-1),emb_cpu).unsqueeze(0).to(dev)
                hs=model.model(inputs_embeds=ie,use_cache=False).last_hidden_state[0,:-1,:]
                del ie
                T=hs.shape[0]
                for j in range(0,T,128):
                    je=min(T,j+128)
                    sl=torch.nn.functional.linear(hs[j:je],lmw).float()[:,:vocab].cpu()
                    t=tl[i][j:je].float(); tgt=w[0,1+j:1+je].long()
                    lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(t,-1)
                    ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
                    del sl,t,lp_s,lp_t
                del hs; gc.collect()
        return math.exp(ns/nt),ks/nt,nt
    p0,k0,nt=run_eval(); t1=time.time()
    print('orig WT2',p0,k0,'%.0fs'%(t1-t00),flush=True)
    # quantize per-row symmetric int8 + fp16 row scale, dequantize bf16 back into lm_head weight in row chunks (streams, no extra full model)
    V,H=lmw.shape
    with torch.no_grad():
        for r0 in range(0,V,8192):
            r1=min(V,r0+8192)
            f=lmw[r0:r1].float()
            sc=(f.abs().amax(dim=1)/127.0).clamp_min(1e-12).to(torch.float16)
            q=torch.round(f/sc.float().unsqueeze(1)).clamp_(-127,127).to(torch.int8)
            deq=(q.float()*sc.float().unsqueeze(1)).to(torch.bfloat16)
            lmw[r0:r1].copy_(deq)
            del f,sc,q,deq
    torch.cuda.empty_cache()
    p1,k1,nt=run_eval()
    print('int8deq WT2',p1,k1,'%.0fs'%(time.time()-t00),flush=True)
    rec=dict(kind='lmhead_quality',model='welq_v113',bench='WT2',n_tokens=nt,
             orig_ppl=p0,orig_kld=k0,int8_ppl=p1,int8_kld=k1,
             delta_ppl=abs(p1-p0),delta_kld=abs(k1-k0),pass_ppl=bool(abs(p1-p0)<=0.01),pass_kld=bool(abs(k1-k0)<=0.001))
    rec['pass_']=bool(rec['pass_ppl'] and rec['pass_kld'])
    lf=open(RES/'lmhead_quality113.jsonl','w'); lf.write(json.dumps(rec)+'\n'); lf.close(); print(rec,flush=True)
if __name__=='__main__': main()
