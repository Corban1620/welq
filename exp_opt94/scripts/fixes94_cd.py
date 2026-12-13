"""exp94 Fix C (QuadMix) + Fix D (A1 v + Hq up L6-23): capture grams, quantize subsets, build patch dirs on P3_base."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
from diag73 import SRC, DEV
from quant_core94 import quantize_sphere8, bal_H
from pathlib import Path
WORK=Path('../exp_opt94/work'); RES=Path('../exp_opt94/results'); PK=WORK/'packed94'; GD=WORK/'grams94'
P3=Path('../exp_opt93/work/patch_P3_dir')
VL=list(range(6,12)); UPL=list(range(6,24))
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def capture_grams(model,batches,specs):
    mods=dict(model.named_modules()); grams={}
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
def build_dir(job,Ws):
    SCRATCH=WORK/f'patch_{job}_dir'
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(P3,SCRATCH,copy_function=os.link)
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
    return SCRATCH
def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    t00=time.time(); PK.mkdir(parents=True,exist_ok=True); GD.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(str(SRC),use_fast=False)
    # substream tokens (64 windows each)
    ctoks=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:64*1024]
    ftoks=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'][:2000])
    wtoks=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
    ds=load_dataset('roneneldan/TinyStories',split='train',streaming=True)
    texts=[]; ntoks=None
    for ex in ds:
        texts.append(ex['text'])
        if len(texts)%20==0:
            ntoks=tok.encode("\n\n".join(texts),add_special_tokens=False)
            if len(ntoks)>=64*1024: break
    ntoks=torch.tensor(ntoks[:64*1024],dtype=torch.long)
    streams={'c4':ctoks,'fwe':ftoks,'wt2':wtoks,'narr':ntoks}
    specs=[]
    for L in VL: specs.append((f'attn{L}',f'model.layers.{L}.self_attn.v_proj'))
    for L in UPL: specs.append((f'mlp{L}',f'model.layers.{L}.mlp.gate_proj'))
    model=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
    sub_grams={}
    for sname,toks in streams.items():
        cf=GD/f'quad_{sname}.pt'
        if cf.exists():
            sub_grams[sname]=torch.load(str(cf),weights_only=False); continue
        wins=[toks[i*1024:(i+1)*1024].unsqueeze(0) for i in range(64)]
        batches=[torch.cat(wins[i:i+4],dim=0) for i in range(0,64,4)]
        g=capture_grams(model,batches,specs)
        out={}
        for gk,v in g.items():
            H=(v/65536).float(); out[gk]=((H+H.T)/2).contiguous(); assert torch.isfinite(out[gk]).all()
        torch.save(out,str(cf)); sub_grams[sname]=out
        print('captured',sname,'%.0fs'%(time.time()-t00),flush=True)
        del g; gc.collect(); torch.cuda.empty_cache()
    quad={gk:sum(sub_grams[s][gk].float() for s in streams)/4 for gk in sub_grams['c4']}
    torch.save(quad,str(GD/'quadmix_diag.pt'))
    # Hq for up L6-23 from P3 activations on TriMix windows (reuse trimix token files)
    hq_up={}
    if all((GD/f'HqUp_L{L}.pt').exists() for L in UPL):
        for L in UPL: hq_up[L]=torch.load(str(GD/f'HqUp_L{L}.pt'),weights_only=False)
    else:
        del model; gc.collect(); torch.cuda.empty_cache()
        model=AutoModelForCausalLM.from_pretrained(str(P3),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); model.eval()
        ctoks256=torch.load('../exp_opt90/work/c4train_tokens.pt',weights_only=False)[:128*1024]
        ftoks256=torch.load('../exp_opt91/work/fineweb_tokens.pt',weights_only=False)[:64*1024]
        wtoks256=torch.tensor(tok.encode(text,add_special_tokens=False)[:64*1024],dtype=torch.long)
        toks256=torch.cat([ctoks256,ftoks256,wtoks256])
        wins=[toks256[i*1024:(i+1)*1024].unsqueeze(0) for i in range(256)]
        batches=[torch.cat(wins[i:i+4],dim=0) for i in range(0,256,4)]
        specs_up=[(f'mlp{L}',f'model.layers.{L}.mlp.up_proj') for L in UPL]
        g=capture_grams(model,batches,specs_up)
        for L in UPL:
            H=(g[f'mlp{L}']/262144).float(); hq_up[L]=((H+H.T)/2).contiguous()
            torch.save(hq_up[L],str(GD/f'HqUp_L{L}.pt'))
        del g; gc.collect()
    del model; gc.collect(); torch.cuda.empty_cache()
    lf=open(RES/'patch94_quant.jsonl','a')
    qdone={(json.loads(l)['job'],json.loads(l)['key']) for l in open(RES/'patch94_quant.jsonl')} if (RES/'patch94_quant.jsonl').exists() else set()
    blf=open(RES/'patch94_builds.jsonl','a')
    def quantize_and_cache(job,key,Hc,Hraw,p,**kw):
        cf=PK/f'{job}_{tag_of(key)}.pt'
        if cf.exists():
            d=torch.load(str(cf),weights_only=False); return d['W']
        r=quantize_sphere8(key,Hc,Hcal_raw=Hraw,blk_in=4096,blk_out=128,**kw)
        torch.save(dict(W=r['W'],packed=r['packed'],stats=r['stats']),str(cf))
        if (job,key) not in qdone:
            lf.write(json.dumps(dict(job=job,key=key,p=p,**r['stats']))+chr(10)); lf.flush()
        print(job,key,'p',p,'rms',r['stats']['rms'],'%.0fs'%(time.time()-t00),flush=True)
        return r['W']
    # Fix C: QuadMix on v L6-11 + up L6-23 @p0.65
    Ws={}
    for L in VL:
        key=f'model.layers.{L}.self_attn.v_proj'
        Ws[key]=quantize_and_cache('C_quad',key,bal_H(quad[f'attn{L}'],0.65),quad[f'attn{L}'],0.65,cap=0.328,rlim_fixed=0.335)
    for L in UPL:
        key=f'model.layers.{L}.mlp.up_proj'
        Ws[key]=quantize_and_cache('C_quad',key,bal_H(quad[f'mlp{L}'],0.65),quad[f'mlp{L}'],0.65,cap=0.328,rlim_fixed=0.335)
    build_dir('C_quad',Ws); blf.write(json.dumps(dict(job='C_quad',built='patch_C_quad_dir',n=len(Ws)))+chr(10)); blf.flush()
    print('C_quad built %.0fs'%(time.time()-t00),flush=True)
    # Fix D: A1_p075 v specs (reuse packed cache W) + up L6-23 with Hq_up @p0.75
    Ws={}
    for L in VL:
        key=f'model.layers.{L}.self_attn.v_proj'
        d=torch.load(str(PK/f'A1_p075_{tag_of(key)}.pt'),weights_only=False); Ws[key]=d['W']; del d
    for L in UPL:
        key=f'model.layers.{L}.mlp.up_proj'
        Ws[key]=quantize_and_cache('D_best',key,bal_H(hq_up[L],0.75),hq_up[L],0.75,cap=0.328,rlim_fixed=0.335)
    build_dir('D_best',Ws); blf.write(json.dumps(dict(job='D_best',built='patch_D_best_dir',n=len(Ws)))+chr(10)); blf.flush()
    print('D_best built %.0fs'%(time.time()-t00),flush=True)
    lf.close(); blf.close(); print('FIXES94_CD DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
