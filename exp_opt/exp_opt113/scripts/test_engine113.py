"""exp113 Step3 parity: promote live packed WelqEngine vs HF model_v111 on 2 prompts x 32 greedy tokens (split --side engine|hf)."""
import sys,os,json,time,torch,argparse
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from pathlib import Path
from diag73 import SRC
RES=Path('../exp_opt113/results'); WORK=Path('../exp_opt113/work')
PROMPTS=["Question: What is the capital of France? Answer: The capital of France is",
         "Write a short Python function to compute Fibonacci numbers:\n\ndef fib(n):"]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--side',required=True)
    args=ap.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    if args.side=='engine':
        from welq_engine112 import WelqEngine
        eng=WelqEngine(ckpt_path=WORK/'welq_col256_v113.pt',model_dir=WORK/'model_v113')
        out=[]
        for pi,prompt in enumerate(PROMPTS):
            pids=tok.encode(prompt,add_special_tokens=False)
            L=len(pids)
            # prefill engine token-by-token; at last prompt token capture step0 logits
            for t in range(L):
                eng.set_token(pids[t]); eng.set_pos(t); eng.decode_step(); torch.cuda.synchronize()
            step0=eng.logits_buf[0].float().cpu()
            nxt=int(eng.next_tok.item()); gen=[nxt]
            for g in range(31):
                eng.set_token(nxt); eng.set_pos(L+g); eng.decode_step(); torch.cuda.synchronize()
                nxt=int(eng.next_tok.item()); gen.append(nxt)
            txt=tok.decode(gen)
            rec=dict(side='engine',prompt_idx=pi,prompt=prompt,prompt_ids=pids,step0_logits=step0,generated=gen,text=txt)
            torch.save(rec,str(WORK/f'engine_parity_{pi}.pt'))
            out.append(dict(prompt_idx=pi,prompt=prompt,prompt_len=L,text=txt,generated=gen))
            print('ENGINE prompt',pi,'text:',txt[:120].replace('\n',' '),flush=True)
        json.dump(out,open(str(WORK/'engine_parity_text.json'),'w'),indent=2)
    else:
        from transformers import AutoModelForCausalLM
        model=AutoModelForCausalLM.from_pretrained(str(WORK/'model_v113'),dtype=torch.float32,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device
        lf=open(RES/'parity113.jsonl','a')
        tot_match=0; tot_tok=0
        for pi,prompt in enumerate(PROMPTS):
            er=torch.load(str(WORK/f'engine_parity_{pi}.pt'),weights_only=False)
            pids=er['prompt_ids']
            ids=torch.tensor(pids,dtype=torch.long,device=dev).unsqueeze(0)
            with torch.inference_mode():
                out=model(input_ids=ids,use_cache=True)
                hf_step0=out.logits[0,-1,:].float().cpu()
                past=out.past_key_values
                gen=[]; nxt=int(out.logits[0,-1,:].argmax())
                tok_cur=nxt; cur_id=torch.tensor([[nxt]],dtype=torch.long,device=dev)
                for g in range(32):
                    gen.append(tok_cur)
                    if g==31: break
                    o=model(input_ids=cur_id,past_key_values=past,use_cache=True)
                    past=o.past_key_values
                    tok_cur=int(o.logits[0,-1,:].argmax())
                    cur_id=torch.tensor([[tok_cur]],dtype=torch.long,device=dev)
            e0=er['step0_logits'].float(); h0=hf_step0.float()
            cos=float((e0@h0)/(e0.norm()*h0.norm())); mx=float((e0-h0).abs().max())
            match=sum(1 for a,b in zip(er['generated'],gen) if a==b); tot_match+=match; tot_tok+=len(gen)
            rec=dict(prompt_idx=pi,prompt=prompt,prompt_len=len(pids),step0_cos=cos,step0_maxdiff=mx,match=match,n=len(gen),
                     engine_gen=er['generated'],hf_gen=gen,engine_text=tok.decode(er['generated']),hf_text=tok.decode(gen),
                     pass_cos=bool(cos>=0.9999),pass_maxdiff=bool(mx<=0.15))
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print('PARITY prompt',pi,'cos %.7f'%cos,'maxdiff %.4f'%mx,'match',match,'/',len(gen),'pass',rec['pass_cos'],rec['pass_maxdiff'],flush=True)
        rec=dict(prompt_idx=-1,total_prompt='both',match=tot_match,n=tot_tok,pass_=bool(tot_match>=60))
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        lf.close(); print('TEST_ENGINE113 HF DONE match',tot_match,'/',tot_tok,flush=True)
if __name__=='__main__': main()
