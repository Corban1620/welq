"""exp90 Part A.1: 7 projection-family swaps (v89 -> EXL3 family) evaluated on C4 validation windows (same tokens as exp89)."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt90/work'); RES=Path('../exp_opt89/results') if False else Path('../exp_opt90/results')
V89=Path('../exp_opt89/work/model_v89'); EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
FAMS={'q':'self_attn.q_proj','k':'self_attn.k_proj','v':'self_attn.v_proj','o':'self_attn.o_proj','gate':'mlp.gate_proj','up':'mlp.up_proj','down':'mlp.down_proj'}
def eval_model(path,wins,teacher_logits,vocab):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(path),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; ks=0.0; ns=0.0; nt=0
    for i,w in enumerate(wins):
        with torch.inference_mode(): sl=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        tl=teacher_logits[i].float()
        lp_s=torch.log_softmax(sl,-1); lp_t=torch.log_softmax(tl,-1)
        tgt=w[0,1:].long()
        ks+=float((lp_t.exp()*(lp_t-lp_s)).sum()); ns+=float(-lp_s.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
        del sl,tl,lp_s,lp_t; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    return math.exp(ns/nt), ks/nt, nt
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time(); RES.mkdir(parents=True,exist_ok=True)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    wins=torch.load(str(WORK/'c4val_windows.pt'),weights_only=False)
    lf=open(RES/'swaps90.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'swaps90.jsonl')} if (RES/'swaps90.jsonl').exists() else set()
    # teacher logits fp16 in RAM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; teacher_logits=[]; nts=0.0
    for w in wins:
        with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        teacher_logits.append(lg.half())
        lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long(); nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum())
        del lg,lp; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    ntok=sum(w.shape[1]-1 for w in wins); tppl=math.exp(nts/ntok)
    base=None
    if 'base_v89' not in done:
        ppl,kld,_=eval_model(V89,wins,teacher_logits,vocab); base=(ppl,kld)
        lf.write(json.dumps(dict(run='base_v89',family='all_v89',c4_ppl=ppl,c4_kld=kld,teacher_ppl=tppl,n_tokens=ntok))+'\n'); lf.flush()
        print('base_v89',round(ppl,3),round(kld,4),'teacher',round(tppl,3),'%.0fs'%(time.time()-t00),flush=True)
    else:
        r=[json.loads(l) for l in open(RES/'swaps90.jsonl') if json.loads(l)['run']=='base_v89'][0]; base=(r['c4_ppl'],r['c4_kld'])
    wm=json.load(open(V89/'model.safetensors.index.json'))['weight_map']
    wm_x=json.load(open(EXL3HF/'model.safetensors.index.json'))['weight_map']
    for fam,sub in FAMS.items():
        run=f'swap_{fam}_exl3'
        if run in done: continue
        SCRATCH=WORK/f'swap_{fam}'
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(V89,SCRATCH,copy_function=os.link)
        by={}
        for L in range(36):
            key=f'model.layers.{L}.{sub}'
            by.setdefault(wm[key+'.weight'],[]).append(key)
        for shard,keys_ in by.items():
            sp=SCRATCH/shard; dst=str(sp)+'.new'
            r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
            assert r0.returncode==0, r0.stderr[-300:]
            os.replace(dst,sp)
            # read tensors from exl3hf shards
            xshards={}
            for key in keys_: xshards.setdefault(wm_x[key+'.weight'],[]).append(key)
            xdata={}
            for xs,xks in xshards.items():
                with safe_open(str(EXL3HF/xs),framework='pt') as sf:
                    for key in xks: xdata[key]=sf.get_tensor(key+'.weight')
            with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
            base_off=8+hlen
            with open(sp,'r+b') as fh:
                for key in keys_:
                    Wt=xdata[key]
                    fh.seek(base_off+hdr[key+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
            del xdata; gc.collect()
        ppl,kld,_=eval_model(SCRATCH,wins,teacher_logits,vocab)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        rec=dict(run=run,family=fam,c4_ppl=ppl,c4_kld=kld,dppl=ppl-base[0],dkld=kld-base[1])
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(run,'PPL',round(ppl,3),'KLD',round(kld,4),'dPPL %+.3f dKLD %+.4f'%(rec['dppl'],rec['dkld']),'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('SWAPS90 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
