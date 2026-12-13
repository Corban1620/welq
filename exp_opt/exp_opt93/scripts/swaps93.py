"""exp93 Part A: family + early-layer swaps from model_v92 -> EXL3, evaluated on LAMBADA (in-process) and WT2 (subprocess)."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt93/work'); RES=Path('../exp_opt93/results')
V92=Path('../exp_opt92/work/model_v92'); EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
FAMS={'q':'self_attn.q_proj','k':'self_attn.k_proj','v':'self_attn.v_proj','o':'self_attn.o_proj','gate':'mlp.gate_proj','up':'mlp.up_proj','down':'mlp.down_proj'}
def eval_lambada(path,wins,teacher_logits,vocab):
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
    return math.exp(ns/nt),ks/nt,nt
def build_swap(keys):
    SCRATCH=WORK/'swap_tmp'
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(V92,SCRATCH,copy_function=os.link)
    wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
    wm_x=json.load(open(EXL3HF/'model.safetensors.index.json'))['weight_map']
    by={}
    for key in keys: by.setdefault(wm[key+'.weight'],[]).append(key)
    for shard,ks_ in by.items():
        sp=SCRATCH/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, r0.stderr[-300:]
        os.replace(dst,sp)
        xshards={}
        for key in ks_: xshards.setdefault(wm_x[key+'.weight'],[]).append(key)
        xdata={}
        for xs,xks in xshards.items():
            with safe_open(str(EXL3HF/xs),framework='pt') as sf:
                for key in xks: xdata[key]=sf.get_tensor(key+'.weight')
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base_off=8+hlen
        with open(sp,'r+b') as fh:
            for key in ks_:
                Wt=xdata[key]
                fh.seek(base_off+hdr[key+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        del xdata; gc.collect()
    return SCRATCH
def main():
    from transformers import AutoModelForCausalLM
    t00=time.time()
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    wins=torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)
    lf=open(RES/'swaps93.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'swaps93.jsonl')} if (RES/'swaps93.jsonl').exists() else set()
    if 'base_v92' not in done:
        # teacher logits fp16 RAM (needed below anyway); compute teacher row
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        dev=model.device; teacher_logits=[]; nts=0.0; nt=0
        for w in wins:
            with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
            teacher_logits.append(lg.half())
            lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long(); nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
            del lg,lp; gc.collect()
        del model; gc.collect(); torch.cuda.empty_cache()
        torch.save(teacher_logits,str(WORK/'lambada_teacher_logits.pt'))
    else:
        teacher_logits=torch.load(str(WORK/'lambada_teacher_logits.pt'),weights_only=False)
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    def wt2_eval(path,tag):
        outj=RES/f'swap_{tag}_wt2.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(path),'--out',str(outj)],capture_output=True,text=True,env=env)
        assert r.returncode==0, r.stderr[-400:]
        d=json.load(open(outj)); return d['wt2_student_ppl'],d['wt2_kld_nats']
    base=None
    if 'base_v92' not in done:
        lp,lk,_=eval_lambada(V92,wins,teacher_logits,vocab)
        wp,wk=wt2_eval(V92,'base_v92')
        base=dict(run='base_v92',family='all_v92',lam_ppl=lp,lam_kld=lk,wt2_ppl=wp,wt2_kld=wk)
        lf.write(json.dumps(base)+chr(10)); lf.flush(); print('base_v92',base,'%.0fs'%(time.time()-t00),flush=True)
    else:
        base=[json.loads(l) for l in open(RES/'swaps93.jsonl') if json.loads(l)['run']=='base_v92'][0]
    swaps=[]
    for fam,sub in FAMS.items(): swaps.append((f'swap_{fam}_exl3',[f'model.layers.{L}.{sub}' for L in range(36)]))
    swaps.append(('swap_v_L0_5',[f'model.layers.{L}.self_attn.v_proj' for L in range(6)]))
    swaps.append(('swap_v_L0_11',[f'model.layers.{L}.self_attn.v_proj' for L in range(12)]))
    swaps.append(('swap_v_all',[f'model.layers.{L}.self_attn.v_proj' for L in range(36)]))
    swaps.append(('swap_L0_5_attn',[f'model.layers.{L}.self_attn.{p}_proj' for L in range(6) for p in ('q','k','v','o')]))
    for run,keys in swaps:
        if run in done: continue
        SCRATCH=build_swap(keys)
        lp,lk,_=eval_lambada(SCRATCH,wins,teacher_logits,vocab)
        wp,wk=wt2_eval(SCRATCH,run)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        rec=dict(run=run,n_swapped=len(keys),lam_ppl=lp,lam_kld=lk,wt2_ppl=wp,wt2_kld=wk,
                 dlam_ppl=lp-base['lam_ppl'],dlam_kld=lk-base['lam_kld'],dwt2_ppl=wp-base['wt2_ppl'],dwt2_kld=wk-base['wt2_kld'])
        lf.write(json.dumps(rec)+chr(10)); lf.flush()
        print(run,'LAM',round(lp,3),round(lk,4),'dKLD %+.4f'%rec['dlam_kld'],'WT2',round(wp,3),round(wk,4),'dKLD %+.4f'%rec['dwt2_kld'],'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('SWAPS93 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
