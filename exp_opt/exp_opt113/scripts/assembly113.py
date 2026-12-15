"""exp113 Step1b: reload work/welq_col256_v113.pt fresh, verify 252/252 integer re-pack + RMS, assemble work/model_v113/, report kernel parity inputs."""
import sys,os,json,time,gc,torch,shutil,subprocess,struct
sys.path[:0]=['../exp_opt113/scripts','../exp_opt112/scripts','../exp_opt111/scripts','../exp_opt110/scripts','../exp_opt109/scripts','../exp_opt108/scripts','../exp_opt107/scripts','../exp_opt106/scripts','../exp_opt105/scripts','../exp_opt104/scripts','../exp_opt103/scripts','../exp_opt102/scripts','../exp_opt101/scripts','../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt72/scripts','../exp_opt71/scripts','../exp_opt70/scripts','../exp_opt69/scripts','../exp_opt68/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from pathlib import Path
from torch.utils.cpp_extension import load
from diag73 import get_w, SRC, DEV
from packed85 import decode_U85
from packed75 import signs
from fastcore.quantize import rms_rel
from codebooks110 import make_emit
from quant111 import encode_points110
WORK=Path('../exp_opt113/work'); RES=Path('../exp_opt113/results'); M95=Path('../exp_opt95/work/model_v95'); M111=WORK/'model_v113'; BASE=Path('../exp_opt112/work/model_v112'); M111OLD=Path('../exp_opt111/work/model_v111')
EXL3HF=Path('../exp_opt89/work/model_exl3_hf')
def from_par(par_u32,ntr,N):
    a=par_u32.reshape(ntr,N//8,32,4)
    lo=(a&np.uint32(0xFFFF)).astype(np.uint64); hi=(a>>np.uint32(16)).astype(np.uint64)
    segs=np.empty((ntr,N//8,32,8),dtype=np.uint64); segs[...,0::2]=lo; segs[...,1::2]=hi
    S=segs.transpose(0,1,3,2).reshape(ntr,N,32)
    out=np.zeros((ntr*N,8),dtype=np.uint64)
    for l in range(32):
        ch=S[:,:,l].reshape(-1)
        bit=16*l; wi=bit//64; off=bit%64
        out[:,wi]|=ch<<np.uint64(off)
    return out
def to_par(words_np,ntr,N):
    w=words_np.reshape(ntr*N,8)
    segs=np.empty((ntr*N,32),dtype=np.uint64)
    for l in range(32):
        off=16*l; wi=off//64; o=off%64
        lo=w[:,wi]>>np.uint64(o)
        hi=np.where(o>0,(w[:,wi+1]<<np.uint64(64-o)) if wi+1<8 else np.uint64(0),np.uint64(0))
        segs[:,l]=(lo|hi)&np.uint64(0xFFFF)
    S=segs.reshape(ntr,N,32)
    Sg=S.reshape(ntr,N//8,8,32).transpose(0,1,3,2)
    u32=(Sg[...,0::2]|(Sg[...,1::2]<<np.uint64(16))).astype(np.uint32)
    return np.ascontiguousarray(u32)
def main():
    t00=time.time()
    ckpt=torch.load(str(WORK/'welq_col256_v113.pt'),weights_only=False,map_location='cpu')
    mats=ckpt['matrices']; assert len(mats)==252
    # make independent copy model_v111
    if M111.exists(): shutil.rmtree(M111)
    r=subprocess.run(['cp','-r','--reflink=always',str(BASE),str(M111)],capture_output=True,text=True)
    if r.returncode!=0:
        print('reflink failed, plain copy',r.stderr[-200:],flush=True)
        r=subprocess.run(['cp','-r',str(BASE),str(M111)],capture_output=True,text=True); assert r.returncode==0
    wm=json.load(open(M111/'model.safetensors.index.json'))['weight_map']
    shards=sorted({str(M111/v) for v in wm.values()})
    fhs={}; hdrs={}; bases={}
    for sp in shards:
        fh=open(sp,'r+b'); hlen=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(hlen)); fhs[sp]=fh; hdrs[sp]=hdr; bases[sp]=8+hlen
    ext=load(name='enc110ext',sources=[str(Path('../exp_opt110/scripts/enc110.cu').resolve())],extra_cuda_cflags=['-O3','--offload-arch=gfx1201'],build_directory=str(Path('../exp_opt110/work/extbuildenc110')),verbose=False)
    emit_np,meta,_=make_emit('V2-L14-ICDF'); emit_t=torch.from_numpy(np.ascontiguousarray(emit_np)).to(DEV)
    jsonl={json.loads(l)['key']:json.loads(l) for l in open(Path('../exp_opt113/results/full252_113.jsonl')) if l.strip() and '"key"' in l}
    lf=open(RES/'assembly113.jsonl','w')
    # clear prior
    lf.close(); lf=open(RES/'assembly113.jsonl','a')
    maxdev=0.0; maxrms=0.0; n=0; words_eq_all=True; bit_all=0.0; rms_v95=[]; rms_exl=[]; rms_v111=[]
    from safetensors import safe_open
    for key in sorted(mats.keys()):
        e=mats[key]; M,N=int(e['rows']),int(e['cols']); Delta=float(e['Delta_star']); ntr=M//256
        par=e['packed_u4'].numpy().astype(np.uint32)
        # container pack->unpack integer equality
        wnp=from_par(par,ntr,N)
        par2=to_par(wnp.copy(),ntr,N)
        cont_eq=bool(np.array_equal(par,par2))
        words_t=torch.from_numpy(np.ascontiguousarray(wnp).view(np.int64)).to(DEV)
        P=torch.empty((ntr*N,256),dtype=torch.float32,device=DEV)
        ext.launch_decode_tiles(words_t,emit_t,P,4)
        V=(P*Delta).reshape(ntr,N,256).permute(0,2,1).reshape(M,N).contiguous()
        su_f=e['su'].float().to(DEV); sv_f=e['sv'].float().to(DEV)
        din=signs(N).float().to(DEV); dout=signs(M).float().to(DEV); onesN=torch.ones(N,device=DEV)
        Wf=decode_U85(V,su_f,sv_f,onesN,din,dout,4096,128)
        Wb=Wf.to(torch.bfloat16).cpu()
        Whf=get_w(SRC,key).float()
        shape_ok=tuple(Whf.shape)==(M,N)
        rdec=rms_rel(Wb.float(),Whf); maxrms=max(maxrms,rdec)
        rj=e['rms']; rjl=jsonl[key]['rms']
        dev=abs(rdec-rj); maxdev=max(maxdev,dev)
        # v95 and exl3 RMS vs teacher
        Wv=get_w(M95,key).float(); r95=rms_rel(Wv,Whf); del Wv
        W111w=get_w(M111OLD,key).float(); r111=rms_rel(W111w,Whf); del W111w; rms_v111.append(r111)
        # proper exl3 rms uses same decode? use stored dequantized weight already float/bf16
        Wx=get_w(EXL3HF,key).float()
        rms_v95.append(r95); rms_exl.append(rms_rel(Wx,Whf)); del Wx
        # re-encode integer equality
        su2=(e['su'].float().to(DEV)**2)
        nt=ntr; Bcol=min(64,max(1,N)); berr=0.0; weq=True
        orig_words=wnp.reshape(ntr,N,8).view(np.int64)
        for c0 in range(0,N,Bcol):
            c1=min(N,c0+Bcol); bc=c1-c0
            Xtc=(V[:,c0:c1]/Delta).permute(1,0).reshape(-1,256).contiguous()
            Wtc=su2.reshape(nt,256).repeat(bc,1).contiguous()
            P2,w2=encode_points110(Xtc,'V2-L14-ICDF',Wtc)
            Vrec=(P2*Delta).reshape(bc,nt,256).permute(1,2,0).reshape(M,bc)
            berr=max(berr,float((Vrec-V[:,c0:c1]).abs().max()))
            weq=weq and bool((w2.reshape(bc,nt,8).permute(1,0,2)==torch.from_numpy(orig_words[:,c0:c1,:]).to(w2.device)).all())
        bit_all=max(bit_all,berr); words_eq_all=words_eq_all and weq
        assert shape_ok and dev<1e-4 and berr==0.0 and cont_eq, (key,shape_ok,dev,berr,cont_eq)
        # write bf16 weight into shard
        sp=str(M111/wm[key+'.weight']); hdr=hdrs[sp]; off=bases[sp]+hdr[key+'.weight']['data_offsets'][0]
        b=Wb.contiguous().view(torch.int16).numpy().tobytes(); fhs[sp].seek(off); fhs[sp].write(b)
        rec=dict(key=key,rows=M,cols=N,shape_ok=shape_ok,rms_decoded=rdec,rms_ckpt=rj,rms_jsonl=rjl,rms_dev=dev,
                 rms_v95=round(r95,4),rms_exl3=round(rms_exl[-1],4),rms_v111=round(r111,4),bit_error=berr,words_repack_equal=weq,container_pack_equal=cont_eq)
        lf.write(json.dumps(rec)+'\n'); lf.flush()
        n+=1
        if n%20==0: print('assembled',n,'maxrms',round(maxrms,4),'maxdev',maxdev,'%.0fs'%(time.time()-t00),flush=True)
        del P,V,Wf,Wb,Whf,words_t; gc.collect(); torch.cuda.empty_cache()
    for fh in fhs.values(): fh.flush(); fh.close()
    lf.close()
    assert n==252 and bit_all==0.0
    summ=dict(n=252,max_rms=maxrms,mean_rms=round(float(np.mean([jsonl[k]['rms'] for k in jsonl])),4),max_rms_dev=maxdev,
              max_bit_error=bit_all,words_repack_equal_all=words_eq_all,
              rms_overall_mean_v95=round(float(np.mean(rms_v95)),4),rms_overall_max_v95=round(float(np.max(rms_v95)),4),
              rms_overall_mean_v111=round(float(np.mean(rms_v111)),4),rms_overall_max_v111=round(float(np.max(rms_v111)),4),
              rms_overall_mean_exl3=round(float(np.mean(rms_exl)),4),rms_overall_max_exl3=round(float(np.max(rms_exl)),4),
              n_over_35=int(np.sum([jsonl[k]['rms']>0.35 for k in jsonl])),assemble_s=round(time.time()-t00,1))
    json.dump(summ,open(RES/'assembly113_summary.json','w'),indent=2)
    print('ASSEMBLY113 DONE',summ,flush=True)
if __name__=='__main__': main()
