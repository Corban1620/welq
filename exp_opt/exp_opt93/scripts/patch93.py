"""exp93 Part B: surgical patches P1/P2 (v) on model_v92 with TriMix grams; quantize subset, patch, eval WT2+C4+Lambada."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct,argparse
sys.path[:0]=['../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import get_w, SRC, DEV
from quant_core92 import quantize_sphere8, bal_H
from pathlib import Path
WORK=Path('../exp_opt93/work'); RES=Path('../exp_opt93/results'); PK=WORK/'packed93'; FD=Path('../exp_opt92/work/grams92/full')
V92=Path('../exp_opt92/work/model_v92')
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def gram_key(key):
    if 'q_proj' in key or 'k_proj' in key or 'v_proj' in key: return 'attn'
    if 'o_proj' in key: return 'o'
    if 'gate' in key or 'up' in key: return 'mlp'
    return 'down'
def eval_bench(path,wins,teacher_logits,vocab):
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
def teacher_logits_for(wins,vocab):
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    dev=model.device; tl=[]; nts=0.0; nt=0
    for w in wins:
        with torch.inference_mode(): lg=model(input_ids=w.to(dev),use_cache=False).logits[0,:-1,:vocab].float().cpu()
        tl.append(lg.half())
        lp=torch.log_softmax(lg,-1); tgt=w[0,1:].long(); nts+=float(-lp.gather(-1,tgt.unsqueeze(-1)).sum()); nt+=tgt.numel()
        del lg,lp; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    return tl,math.exp(nts/nt),nt
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--jobs',default='P1,P2'); ap.add_argument('--build-only',action='store_true')
    args=ap.parse_args(); BUILD_ONLY=args.build_only
    t00=time.time(); PK.mkdir(parents=True,exist_ok=True)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json')); vocab=meta['vocab_size']
    benches={'C4':torch.load('../exp_opt90/work/c4val_windows.pt',weights_only=False),
             'OOD3':torch.load('../exp_opt91/work/ood3_windows.pt',weights_only=False)}
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    lf=open(RES/'patch93.jsonl','a')
    done={json.loads(l)['job'] for l in open(RES/'patch93.jsonl')} if (RES/'patch93.jsonl').exists() else set()
    qlf=open(RES/'patch93_quant.jsonl','a')
    qdone={(json.loads(l)['job'],json.loads(l)['key']) for l in open(RES/'patch93_quant.jsonl')} if (RES/'patch93_quant.jsonl').exists() else set()
    def quantize_subset(job,specs):
        # specs: list of (key,p); returns dict key->W bf16 cpu (cached in PK)
        out={}
        grams_cache={}
        for key,p in specs:
            cf=PK/f'{job}_{tag_of(key)}_p{p}.pt'
            if cf.exists():
                d=torch.load(str(cf),weights_only=False); out[key]=d['W']; continue
            L=int(key.split('.')[2])
            if L not in grams_cache: grams_cache[L]=torch.load(str(FD/f'L{L}.pt'),weights_only=False)
            Hraw=grams_cache[L][gram_key(key)]
            r=quantize_sphere8(key,bal_H(Hraw,p),Hcal_raw=Hraw,blk_in=4096,blk_out=128,rlim_mode='step2')
            torch.save(dict(W=r['W'],packed=r['packed'],stats=r['stats']),str(cf))
            if (job,key) not in qdone:
                qlf.write(json.dumps(dict(job=job,key=key,p=p,**r['stats']))+chr(10)); qlf.flush()
            out[key]=r['W']
            print(job,key,'p',p,'rms',r['stats']['rms'],'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        return out
    def build_and_eval(job,specs,base_dir):
        Ws=quantize_subset(job,specs)
        SCRATCH=WORK/f'patch_{job}_dir' if BUILD_ONLY else WORK/'patch_tmp'
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(base_dir,SCRATCH,copy_function=os.link)
        wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
        by={}
        for key,Wt in Ws.items(): by.setdefault(wm[key+'.weight'],[]).append((key,Wt))
        for shard,items in by.items():
            sp=SCRATCH/shard; dst=str(sp)+'.new'
            r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
            assert r0.returncode==0, r0.stderr[-300:]
            os.replace(dst,sp)
            with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
            base_off=8+hlen
            with open(sp,'r+b') as fh:
                for k,Wt in items:
                    fh.seek(base_off+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
            del items; gc.collect()
        if BUILD_ONLY:
            print(job,'built',SCRATCH,flush=True); return dict(job=job,n_patched=len(specs),built=str(SCRATCH))
        # WT2
        outj=RES/f'patch_{job}_wt2.json'
        torch.cuda.empty_cache(); gc.collect()
        r=None
        for _attempt in range(3):
            r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
            if r.returncode==0: break
            print(job,'WT2 eval attempt',_attempt,'failed, retrying',flush=True); time.sleep(5)
        assert r is not None and r.returncode==0, (r.stderr[-400:] if r else 'none')
        dwt=json.load(open(outj))
        res=dict(job=job,n_patched=len(specs),wt2_ppl=dwt['wt2_student_ppl'],wt2_kld=dwt['wt2_kld_nats'])
        for bname,wins in benches.items():
            cachef=WORK/f'teacher_{bname}.pt'
            if cachef.exists(): tl=torch.load(str(cachef),weights_only=False)
            else:
                tl,tppl,nt_=teacher_logits_for(wins,vocab); torch.save(tl,str(cachef))
            ppl,kld,nt2=eval_bench(SCRATCH,wins,tl,vocab)
            res[f'{bname}_ppl']=ppl; res[f'{bname}_kld']=kld
        shutil.rmtree(SCRATCH,ignore_errors=True)
        return res
    jobs=args.jobs.split(',')
    for job in jobs:
        if job in done: continue
        if job=='P1':
            specs=[(f'model.layers.{L}.self_attn.v_proj',1.0 if L<6 else (0.85 if L<12 else 0.75)) for L in range(36)]
            base=V92
        elif job=='P2':
            specs=[(f'model.layers.{L}.self_attn.v_proj',1.0 if L<6 else 0.85) for L in range(12)]
            base=V92
        elif job=='P3':
            # superset on v92: q/k/o L0-11 @1.0/0.85 + v L0-11 @1.0/0.85 + v L12-35 @0.75
            specs=[(f'model.layers.{L}.self_attn.{p}_proj',1.0 if L<6 else 0.85) for L in range(12) for p in ('q','k','o','v')]
            specs+=[(f'model.layers.{L}.self_attn.v_proj',0.75) for L in range(12,36)]
            base=V92
        elif job=='P4':
            # P1 (v all36 V1_a schedule) + up36 @0.75 layered superset on v92
            specs=[(f'model.layers.{L}.self_attn.v_proj',1.0 if L<6 else (0.85 if L<12 else 0.75)) for L in range(36)]
            specs+=[(f'model.layers.{L}.mlp.up_proj',0.75) for L in range(36)]
            base=V92
        else: raise ValueError(job)
        res=build_and_eval(job,specs,base)
        lf.write(json.dumps(res)+chr(10)); lf.flush()
        print(job,res,'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); qlf.close(); print('PATCH93 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
