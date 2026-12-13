"""exp95 Step1: build welq_sphere_v95.pt (v92 ckpt + D_best 24 packed replacements) + reload-assemble model_v95 with 252/252 asserts."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from diag73 import get_w, SRC, DEV
from packed85 import decode_U85
from packed75 import signs
from sphere79 import LeaderCoder
from fastcore.pack import CodecGPU, pack8_fast, unpack8_fast
from pathlib import Path
WORK=Path('../exp_opt95/work'); RES=Path('../exp_opt95/results')
V92CK=Path('../exp_opt92/work/welq_sphere_v92.pt'); V92=Path('../exp_opt92/work/model_v92')
PK94=Path('../exp_opt94/work/packed94')
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def rms_rel(W,Whf): return float(((W.float()-Whf.float())**2).mean().sqrt()/Whf.float().square().mean().sqrt())
def main():
    t00=time.time()
    v92=torch.load(str(V92CK),weights_only=False,map_location='cpu')
    mats=dict(v92['matrices'])
    # normalize entries to uniform fields
    for k,e in list(mats.items()):
        if 'packed_u64' not in e:  # sphere4-era entry (should not exist in v92 ckpt - all sphere8)
            raise RuntimeError(f'unexpected entry format {k}: {list(e.keys())}')
        mats[k]=dict(packed_u64=e['packed_u64'],su=e['su'],sv=e['sv'])
    replaced=[]
    PK93=Path('../exp_opt93/work/packed93')
    def _load_packed(cf):
        d=torch.load(str(cf),weights_only=False,map_location='cpu')
        pk=d['packed']; M=int(pk['su'].numel()); N=int(pk['sv'].numel())
        return torch.stack([torch.from_numpy(pk['hi'].copy()).reshape(M,N//64),torch.from_numpy(pk['lo'].copy()).reshape(M,N//64)],dim=-1),pk
    for L in range(12):
        for proj in ('q','k','o','v'):
            key=f'model.layers.{L}.self_attn.{proj}_proj'
            p=1.0 if L<6 else 0.85
            pu,pk=_load_packed(PK93/f'P3_{tag_of(key)}_p{p}.pt')
            mats[key]=dict(packed_u64=pu,su=pk['su'],sv=pk['sv']); replaced.append(key)
    for L in range(12,36):
        key=f'model.layers.{L}.self_attn.v_proj'
        pu,pk=_load_packed(PK93/f'P3_{tag_of(key)}_p0.75.pt')
        mats[key]=dict(packed_u64=pu,su=pk['su'],sv=pk['sv']); replaced.append(key)
    for L in range(6,12):
        key=f'model.layers.{L}.self_attn.v_proj'
        pu,pk=_load_packed(PK94/f'A1_p075_{tag_of(key)}.pt')
        mats[key]=dict(packed_u64=pu,su=pk['su'],sv=pk['sv'])
        if key not in replaced: replaced.append(key)
    for L in range(6,24):
        key=f'model.layers.{L}.mlp.up_proj'
        d=torch.load(str(PK94/f'D_best_{tag_of(key)}.pt'),weights_only=False,map_location='cpu')
        pk=d['packed']; M=int(pk['su'].numel()); N=int(pk['sv'].numel())
        pu=torch.stack([torch.from_numpy(pk['hi'].copy()).reshape(M,N//64),torch.from_numpy(pk['lo'].copy()).reshape(M,N//64)],dim=-1)
        mats[key]=dict(packed_u64=pu,su=pk['su'],sv=pk['sv']); replaced.append(key); del d
    assert len(mats)==252 and len(set(replaced))==90, (len(mats),len(set(replaced)))
    total=sum(int(e['packed_u64'].numel()*8+e['su'].numel()*2+e['sv'].numel()*2) for e in mats.values())
    meta_bytes=int(v92['leaders32_int8'].nbytes+v92['leader32_offsets'].numel()*8+16*(len(v92['C4'])+len(v92['cum8'])))
    out=dict(matrices=mats,leaders32_int8=v92['leaders32_int8'],leader32_offsets=v92['leader32_offsets'],
             C4=v92['C4'],cum8=v92['cum8'],seed=42,blk_in=4096,blk_out=128,G=8,Kmax=32)
    torch.save(out,str(WORK/'welq_sphere_v95.pt'))
    fsize=os.path.getsize(WORK/'welq_sphere_v95.pt')
    r83=[json.loads(l) for l in open('../exp_opt83/results/metrics83.jsonl')]
    tot_p=sum(r['shape_hf'][0]*r['shape_hf'][1] for r in r83)
    acct=dict(payload_tensor_bytes=int(total+meta_bytes),matrix_bytes=int(total),meta_bytes=int(meta_bytes),
              file_bytes=int(fsize),total_params=int(tot_p),bpw_payload=(total+meta_bytes)*8/tot_p,bpw_file=fsize*8/tot_p,n_sphere8=252,replaced=replaced)
    json.dump(acct,open(RES/'bpw95.json','w'),indent=2)
    print('PACK95',acct,'%.0fs'%(time.time()-t00),flush=True)
    del v92,out,mats; gc.collect()
    # reload + assemble
    t_asm=time.time()
    ckpt=torch.load(str(WORK/'welq_sphere_v95.pt'),weights_only=False,map_location='cpu')
    mats=ckpt['matrices']; assert len(mats)==252
    coder=LeaderCoder(32); codec=CodecGPU(coder)
    exp_rms={}
    for r in [json.loads(l) for l in open('../exp_opt92/results/quant92.jsonl')]:
        exp_rms[r['key']]=r['rms']
    for r in [json.loads(l) for l in open('../exp_opt93/results/patch93_quant.jsonl')]:
        if r['job']=='P3': exp_rms[r['key']]=r['rms']
    for r in [json.loads(l) for l in open('../exp_opt94/results/patch94_quant.jsonl')]:
        if r['job'] in ('A1_p075','D_best'): exp_rms[r['key']]=r['rms']
    assert len(exp_rms)>=252, len(exp_rms)
    M95=WORK/'model_v95'
    if M95.exists(): shutil.rmtree(M95)
    shutil.copytree(V92,M95,copy_function=os.link)
    wm=json.load(open(M95/'model.safetensors.index.json'))['weight_map']
    by={}; lf=open(RES/'assembly95.jsonl','a')
    done={json.loads(l)['key'] for l in open(RES/'assembly95.jsonl')} if (RES/'assembly95.jsonl').exists() else set()
    n=0; maxrms=0.0
    for key in sorted(mats.keys()):
        e=mats[key]; Whf=get_w(SRC,key).float(); M,N=Whf.shape
        pu=e['packed_u64']
        assert tuple(pu.shape)==(M,N//64,2), (key,tuple(pu.shape),(M,N))
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw2,k2=unpack8_fast(hi,lo)
        hi2,lo2=pack8_fast(rw2.reshape(-1,8),k2.reshape(-1,8))
        repack_eq=bool((hi2==hi).all() and (lo2==lo).all()); assert repack_eq, key
        kt=torch.from_numpy(k2.reshape(-1)).to(DEV); rt=torch.from_numpy(rw2.reshape(-1)).to(DEV)
        V=codec.decode(kt,rt).reshape(M,N)
        Dc=torch.ones(N,device=DEV)
        W=decode_U85(V.float(),e['su'].float().to(DEV),e['sv'].float().to(DEV),Dc,signs(N),signs(M),4096,128)
        Wb=W.to(torch.bfloat16).cpu()
        r_=rms_rel(Wb.float(),Whf); maxrms=max(maxrms,r_)
        x_=exp_rms[key]
        rec=dict(key=key,shape=[M,N],rms_assembly=r_,rms_jsonl=x_,rms_dev=abs(r_-x_),repack_equal=repack_eq,shape_ok=True)
        assert abs(r_-x_)<1e-4, (key,r_,x_)
        if key not in done: lf.write(json.dumps(rec)+chr(10)); lf.flush()
        n+=1
        if key in replaced: by.setdefault(wm[key+'.weight'],[]).append((key,Wb))
        del V,W,Wb,Whf,kt,rt; gc.collect(); torch.cuda.empty_cache()
        if n%36==0: print('assembled',n,'%.0fs'%(time.time()-t_asm),flush=True)
    lf.close(); assert n==252
    for shard,items in sorted(by.items()):
        sp=M95/shard; dst=str(sp)+'.new'
        r0=subprocess.run(['cp','--reflink=always',str(sp),dst],capture_output=True,text=True)
        assert r0.returncode==0, r0.stderr[-300:]
        os.replace(dst,sp)
        with open(sp,'rb') as fh: hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen))
        base_off=8+hlen
        with open(sp,'r+b') as fh:
            for k,Wt in items:
                fh.seek(base_off+hdr[k+'.weight']['data_offsets'][0]); fh.write(Wt.contiguous().view(torch.int16).numpy().tobytes())
        print('wrote shard',shard,len(items),flush=True)
        del items; gc.collect()
    asm_s=time.time()-t_asm
    print('ASSEMBLE95 DONE asm_s %.0f maxRMS %.4f'%(asm_s,maxrms),flush=True)
    json.dump(dict(assemble_s=round(asm_s,1),max_rms=maxrms),open(RES/'assembly95_timing.json','w'))
if __name__=='__main__': main()
