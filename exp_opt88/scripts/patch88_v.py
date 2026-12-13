"""exp88 Step1.1: rebuild V1 + V1_a + V1_b (Sphere8 blk4096 cal256 R0, per-layer p), strict pack cache, patch model_v83, WT2 eval. Plus V2/V3/V4 cause row from exp87 jsonl."""
import sys,os,json,math,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from diag73 import get_w, SRC, DEV
from quant_core88 import quantize_sphere8, bal_H
from safetensors import safe_open
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results'); VC=WORK/'vcache'
V83=Path('../exp_opt83/work/model_v83'); SCRATCH=WORK/'patch_tmp'
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
def pmap_for(job):
    if job=='V1': return {L:(1.0 if L<12 else (0.85 if L<24 else 0.75)) for L in range(36)}
    if job=='V1_a': return {L:(1.0 if L<6 else (0.85 if L<12 else 0.75)) for L in range(36)}
    if job=='V1_b': return {L:(1.0 if L<4 else (0.85 if L<12 else 0.75)) for L in range(36)}
    raise ValueError(job)
def metrics_v(Whf,W,He,fx,key):
    Hg=He.to(DEV); vals,vecs=torch.linalg.eigh(Hg)
    tv=vecs[:,-8:].flip(1).contiguous(); tvals=vals[-8:].flip(0).contiguous()
    def sqb(W_):
        Wg=W_.to(DEV); Wf=Whf.to(DEV); E=Wg-Wf
        def J(E_,bulk=False):
            Jf=float(((E_@Hg)*E_).sum())
            if not bulk: return Jf
            proj=E_@tv[:,:8]; return Jf-float(((proj**2)*tvals[:8][None,:]).sum())
        Jr=J(Wf); Jrb=J(Wf,True)
        return (-10*math.log10(max(J(E)/max(Jr,1e-30),1e-30)), -10*math.log10(max(J(E,True)/max(Jrb,1e-30),1e-30)))
    sw,sbw=sqb(W); Wx=P41.dequant(fx,key).T.contiguous().float(); se,sbe=sqb(Wx)
    del Hg,vals,vecs; gc.collect(); torch.cuda.empty_cache()
    return round(sw,3),round(sbw,3),round(se,3),round(sbe,3)
def main():
    t00=time.time(); VC.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
    cal256=torch.load('../exp_opt85/work/grams85_cal256_allv.pt',weights_only=False)
    geval=torch.load('../exp_opt87/work/grams87_eval.pt',weights_only=False)
    needed=set()
    for job in ['V1','V1_a','V1_b']:
        for L,p in pmap_for(job).items(): needed.add((L,p))
    lf=open(RES/'v88_layers.jsonl','a')
    ldone={(json.loads(l)['layer'],json.loads(l)['p']) for l in open(RES/'v88_layers.jsonl')} if (RES/'v88_layers.jsonl').exists() else set()
    with safe_open(str(EXL3),framework='pt') as fx:
        for (L,p) in sorted(needed):
            key=f'model.layers.{L}.self_attn.v_proj'
            cf=VC/f'L{L}_p{p}.pt'
            if cf.exists() and (L,p) in ldone: continue
            if cf.exists() and (L,p) not in ldone:
                d=torch.load(str(cf),weights_only=False); W=d['W']; st=d['stats']
            else:
                Hc=bal_H(cal256[key],p)
                r=quantize_sphere8(key,Hc,Hcal_raw=cal256[key],blk_in=4096,blk_out=128,rlim_mode='exp87')
                W=r['W']; st=r['stats']
                sw,sbw,se,sbe=metrics_v(r['Whf_cpu'],W.float(),geval[key],fx,key)
                st=dict(st,welq_evl=sw,welq_bulk=sbw,exl3_evl=se,exl3_bulk=sbe,delta_evl=round(sw-se,3),delta_bulk=round(sbw-sbe,3))
                torch.save(dict(W=W,packed=r['packed'],stats=st),str(cf))
                del r,Hc; gc.collect(); torch.cuda.empty_cache()
            if (L,p) not in ldone:
                lf.write(json.dumps(dict(key=key,layer=L,p=p,**st))+'\n'); lf.flush()
            if L%6==0: print('vcache L',L,'p',p,'%.0fs'%(time.time()-t00),flush=True)
            del W; gc.collect()
    lf.close()
    # cause row from exp87 jsonl (source-labeled; maxd not recorded there)
    rows87=[json.loads(l) for l in open('../exp_opt87/results/patch87_layers.jsonl')]
    cause=dict(kind='cause_V2V3V4_vs_V1_L0_3',source='exp_opt87/results/patch87_layers.jsonl (maxd not recorded in exp87)')
    import statistics
    for job in ['V1','V2','V3','V4']:
        rs=[r for r in rows87 if r['job']==job and r['layer']<4]
        cause[job]=dict(delta_evl_L0_3=round(statistics.mean(x['delta_evl'] for x in rs),3),
                        delta_bulk_L0_3=round(statistics.mean(x['delta_bulk'] for x in rs),3),
                        rms_L0_3_pct=round(statistics.mean(x['rms'] for x in rs)*100,2),
                        delta_evl_L0_11=round(statistics.mean(x['delta_evl'] for x in rows87 if x['job']==job and x['layer']<12),3))
    with open(RES/'cause88.jsonl','w') as f: f.write(json.dumps(cause)+'\n')
    print('CAUSE',cause,flush=True)
    # compose + eval jobs
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    layrows=[json.loads(l) for l in open(RES/'v88_layers.jsonl')]
    lmap={(r['layer'],r['p']):r for r in layrows}
    lf2=open(RES/'v88.jsonl','a')
    jdone={json.loads(l)['job'] for l in open(RES/'v88.jsonl')} if (RES/'v88.jsonl').exists() else set()
    for job in ['V1','V1_a','V1_b']:
        if job in jdone: continue
        pm=pmap_for(job)
        if SCRATCH.exists(): shutil.rmtree(SCRATCH)
        shutil.copytree(V83,SCRATCH,copy_function=os.link)
        wm=json.load(open(SCRATCH/'model.safetensors.index.json'))['weight_map']
        by={}
        for L in range(36):
            key=f'model.layers.{L}.self_attn.v_proj'
            d=torch.load(str(VC/f'L{L}_p{pm[L]}.pt'),weights_only=False)
            by.setdefault(wm[key+'.weight'],[]).append((key,d['W'])); del d
        for shard,items in by.items():
            sp=SCRATCH/shard; dst=str(sp)+'.new'
            r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
            if r0.returncode!=0: shutil.copyfile(str(sp),dst)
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
        def bm(lo,hi,f):
            rs=[lmap[(L,pm[L])] for L in range(lo,hi)]; return round(sum(x[f] for x in rs)/len(rs),3)
        bands={f'L{lo}_{hi-1}':dict(delta_evl=bm(lo,hi,'delta_evl'),delta_bulk=bm(lo,hi,'delta_bulk'),rms=bm(lo,hi,'rms')) for lo,hi in [(0,12),(12,24),(24,36)]}
        rec=dict(job=job,pmap={str(k):v for k,v in pm.items()},student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],
                 per_window=d['per_window'],bands=bands,
                 max_parity=max(lmap[(L,pm[L])]['parity'] for L in range(36)),
                 max_biterr=max(lmap[(L,pm[L])]['bit_error'] for L in range(36)))
        lf2.write(json.dumps(rec)+'\n'); lf2.flush()
        print(job,'PPL',round(rec['student_ppl'],3),'KLD',round(rec['kld'],4),'bands',bands,'%.0fs'%(time.time()-t00),flush=True)
    lf2.close(); print('PATCH88_V DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
