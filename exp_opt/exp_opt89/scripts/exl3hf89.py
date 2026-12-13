"""exp89: build work/model_exl3_hf (stock EXL3 dequantized, all 252) for OOD paired eval; template v88 reflink writer."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results')
V88=Path('../exp_opt88/work/model_v88'); DST=WORK/'model_exl3_hf'
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
def main():
    t00=time.time()
    if DST.exists(): shutil.rmtree(DST)
    shutil.copytree(V88,DST,copy_function=os.link)
    wm=json.load(open(DST/'model.safetensors.index.json'))['weight_map']
    by={}
    with safe_open(str(EXL3),framework='pt') as fx:
        keys=sorted(set(k[:-7] for k in wm.keys() if k.endswith('.weight') and ('proj' in k or 'embed' in k or 'lm_head' in k)))
        # all linear weight keys in shard map are model weights; dequant only proj keys present in exl3 file
        proj_keys=[]
        for k in keys:
            try:
                fx.get_slice(k+'.suh'); proj_keys.append(k)
            except Exception: pass
        print('proj keys in exl3:',len(proj_keys),flush=True)
        proj_keys=[k for k in proj_keys if k!='lm_head']
        assert len(proj_keys)==252, len(proj_keys)
        for key in proj_keys:
            W=P41.dequant(fx,key).T.contiguous().to(torch.bfloat16).cpu()
            by.setdefault(wm[key+'.weight'],[]).append((key,W))
            if len(by)%50==0: print('dequanted shard groups',len(by),'%.0fs'%(time.time()-t00),flush=True)
            del W; gc.collect()
        # lm_head (quantized in EXL3) + embed (plain in EXL3 file)
        Wlm=P41.dequant(fx,'lm_head').T.contiguous().to(torch.bfloat16).cpu()
        by.setdefault(wm['lm_head.weight'],[]).append(('lm_head',Wlm)); del Wlm
        Wemb=fx.get_tensor('model.embed_tokens.weight').to(torch.bfloat16).cpu()
        by.setdefault(wm['model.embed_tokens.weight'],[]).append(('model.embed_tokens',Wemb)); del Wemb
    for shard,items in sorted(by.items()):
        sp=DST/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, r0.stderr[-300:]
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                fh.seek(base+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        print('wrote',shard,len(items),'%.0fs'%(time.time()-t00),flush=True)
        del items; gc.collect()
    print('EXL3HF89 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
