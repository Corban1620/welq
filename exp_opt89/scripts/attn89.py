"""exp89 Step1.2: quantize L2/L3 q/k/o both p (o grams captured fresh), Attn-A/B patches into model_v88 + WT2."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from quant_core89 import quantize_sphere8, bal_H
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results'); SC=WORK/'s1cache'
V88=Path('../exp_opt88/work/model_v88'); SCRATCH=WORK/'patch_tmp'
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def capture_o23():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    calwin=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    assert not ({tuple(w[0,:16].tolist()) for w in calwin}&eval_starts)
    keys=['model.layers.2.self_attn.o_proj','model.layers.3.self_attn.o_proj']
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    grams={}; ntok=0
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[k]=g if k not in grams else grams[k]+g
        return hook
    hs=[]
    for name,mod in model.named_modules():
        if name in keys and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==2
    for w in calwin:
        with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
        ntok+=w.shape[1]
    for h in hs: h.remove()
    del model; gc.collect(); torch.cuda.empty_cache()
    out={}
    for k,v in grams.items():
        H=(v/ntok).float(); out[k]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[k]).all()
    torch.save(out,str(WORK/'grams89_cal256_o23.pt'))
    return out
def main():
    t00=time.time(); SC.mkdir(parents=True,exist_ok=True)
    allv=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    o23=torch.load(str(WORK/'grams89_cal256_o23.pt'),weights_only=False) if (WORK/'grams89_cal256_o23.pt').exists() else capture_o23()
    for L in (2,3):
        for proj in ('q','k','o'):
            key=f'model.layers.{L}.self_attn.{proj}_proj'
            Hcal=allv[f'model.layers.{L}.self_attn.v_proj'] if proj in ('q','k') else o23[key]
            for p in (0.75,1.0):
                cf=SC/f'{tag_of(key)}_p{p}.pt'
                if cf.exists(): continue
                r=quantize_sphere8(key,bal_H(Hcal,p),Hcal_raw=Hcal,blk_in=4096,blk_out=128,rlim_mode='exp87')
                torch.save(dict(W=r['W'],packed=r['packed'],stats=r['stats']),str(cf))
                print('quantized',key,'p',p,'%.0fs'%(time.time()-t00),flush=True)
                del r; gc.collect(); torch.cuda.empty_cache()
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    lf=open(RES/'attn89.jsonl','a')
    jdone={json.loads(l)['job'] for l in open(RES/'attn89.jsonl')} if (RES/'attn89.jsonl').exists() else set()
    for job,p in [('Attn-A',0.75),('Attn-B',1.0)]:
        if job in jdone: continue
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(V88,SCRATCH,copy_function=os.link)
        wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
        by={}
        for L in range(6):
            for proj in ('q','k','o'):
                key=f'model.layers.{L}.self_attn.{proj}_proj'
                d=torch.load(str(SC/f'{tag_of(key)}_p{p}.pt'),weights_only=False)
                by.setdefault(wm[key+'.weight'],[]).append((key,d['W'])); del d
        for shard,items in by.items():
            sp=SCRATCH/shard; dst=str(sp)+'.new'
            r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
            assert r0.returncode==0, r0.stderr[-300:]
            os.replace(dst,sp)
            with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
            base=8+hlen
            with open(sp,'r+b') as fh:
                for k,Wt in items:
                    fh.seek(base+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
            del items; gc.collect()
        outj=RES/f'patch_{job}.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        assert r.returncode==0, r.stderr[-500:]
        d=json.load(open(outj))
        rec=dict(job=job,p=p,student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],per_window=d['per_window'])
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        print(job,'PPL',round(rec['student_ppl'],3),'KLD',round(rec['kld'],4),'%.0fs'%(time.time()-t00),flush=True)
    lf.close(); print('ATTN89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
