"""exp89 Step2 (two-phase): A) per-layer cal256 o/down capture -> work/grams89_od/L{L}.pt + capture89.jsonl.
B) free capture model, quantize remaining q/k/o/down Sphere8 p0.75 step2-rlim, packed89 cache per module."""
import sys,os,json,time,gc,torch
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from quant_core89 import quantize_sphere8, bal_H
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results'); PK=WORK/'packed89'; GD=WORK/'grams89_od'
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time(); PK.mkdir(parents=True,exist_ok=True); GD.mkdir(parents=True,exist_ok=True)
    gate=json.load(open(RES/'step1_gate89.json')); assert gate['STEP1_PASS']
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    eval_starts={tuple(w[:16]) for w in meta['token_ids']}
    tok=AutoTokenizer.from_pretrained('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw',use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    calwin=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(256)]
    assert not ({tuple(w[0,:16].tolist()) for w in calwin}&eval_starts)
    s1od=torch.load(str(WORK/'grams89_cal256_od_s1.pt'),weights_only=False)
    capf=RES/'capture89.jsonl'
    capdone={json.loads(l)['layer'] for l in open(capf)} if capf.exists() else set()
    cl=open(capf,'a')
    need=[L for L in range(36) if L not in capdone]
    if need:
        model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        mods=dict(model.named_modules())
        for L in need:
            okey=f'model.layers.{L}.self_attn.o_proj'; dkey=f'model.layers.{L}.mlp.down_proj'
            if okey in s1od:
                torch.save({okey:s1od[okey],dkey:s1od[dkey]},str(GD/f'L{L}.pt'))
                cl.write(json.dumps(dict(layer=L,capture_s=0.0,ntok=262144,src='reused_exp89_s1'))+'\n'); cl.flush()
                print('layer',L,'reused s1 grams','%.0fs'%(time.time()-t00),flush=True); continue
            grams={}; ntok=0; tc=time.time()
            def mk(k):
                def hook(mod,inp,out):
                    x=inp[0].detach()
                    if x.ndim==3: x=x[0]
                    g=(x.float().T@x.float()).cpu()
                    grams[k]=g if k not in grams else grams[k]+g
                return hook
            hs=[mods[okey].register_forward_hook(mk(okey)),mods[dkey].register_forward_hook(mk(dkey))]
            for w in calwin:
                with torch.inference_mode(): model.model(input_ids=w.to(DEV),use_cache=False)
                ntok+=w.shape[1]
            for h in hs: h.remove()
            cap_s=time.time()-tc
            out={}
            for k,v in grams.items():
                H=(v/ntok).float(); out[k]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[k]).all()
            assert ntok>=262144
            torch.save(out,str(GD/f'L{L}.pt'))
            cl.write(json.dumps(dict(layer=L,capture_s=round(cap_s,2),ntok=ntok,src='fresh_step2'))+'\n'); cl.flush()
            print('layer',L,'captured cap_s',round(cap_s,1),'%.0fs'%(time.time()-t00),flush=True)
            del grams,out; gc.collect(); torch.cuda.empty_cache()
        del model, mods; gc.collect(); torch.cuda.empty_cache()
    cl.close()
    caps={json.loads(l)['layer']:json.loads(l) for l in open(capf)}
    allv=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    lf=open(RES/'quant89.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'quant89.jsonl')} if (RES/'quant89.jsonl').exists() else set()
    for L in range(36):
        keys=[f'model.layers.{L}.self_attn.q_proj',f'model.layers.{L}.self_attn.k_proj',f'model.layers.{L}.self_attn.o_proj',f'model.layers.{L}.mlp.down_proj']
        if all(k in done for k in keys): continue
        od=torch.load(str(GD/f'L{L}.pt'),weights_only=False)
        attng=allv[f'model.layers.{L}.self_attn.v_proj']
        assert torch.isfinite(attng).all()
        for key in keys:
            if key in done: continue
            Hc_raw=attng if key.endswith(('q_proj','k_proj')) else od[key]
            assert torch.isfinite(Hc_raw).all()
            r=quantize_sphere8(key,bal_H(Hc_raw,0.75),Hcal_raw=Hc_raw,blk_in=4096,blk_out=128,rlim_mode='step2')
            torch.save(dict(packed=r['packed'],stats=r['stats']),str(PK/f'{tag_of(key)}.pt'))
            rec=dict(key=key,run='Step2_v89',p=0.75,G=8,blk_in=4096,blk_out=128,
                     capture_s=caps[L]['capture_s'],capture_src=caps[L]['src'],ntok=caps[L]['ntok'],
                     attn_capture_src='reused_exp85_allv',**r['stats'])
            lf.write(json.dumps(rec)+'\n'); lf.flush()
            print(key,'rms',r['stats']['rms'],'bcd',r['stats']['bcd_sec'],'pack',round(r['stats'].get('pack_s',0),1),'%.0fs'%(time.time()-t00),flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
        del od; gc.collect()
    lf.close(); print('QUANT89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
