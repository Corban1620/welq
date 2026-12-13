"""exp100 Step1 tail: E8P_fixed16 sweep (optimized), Sphere8-K32 GPU ref, pack roundtrip for best Prefix8 (Prefix8_B from prefix100.jsonl)."""
import sys,os,json,time
sys.path[:0]=['../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
import numpy as np, torch
from pathlib import Path
WORK=Path('../exp_opt100/work'); RES=Path('../exp_opt100/results')
def gen_templates(Smax,umax=21):
    odds=list(range(1,umax+1,2)); out=[]
    def rec(pos,rem,cur):
        if pos==8: out.append(tuple(cur)); return
        for u in odds:
            if u*u>rem: break
            cur.append(u); rec(pos+1,rem-u*u,cur); cur.pop()
    rec(0,Smax,[]); return out
def round_D8(z):
    r=np.round(z); s=np.mod(r.sum(-1),2.0).astype(bool)
    if not s.any(): return r
    err=z-r; idx=np.argmax(np.abs(err),axis=-1)
    delta=np.sign(err[np.arange(z.shape[0]),idx]); delta=np.where(delta==0,1.0,delta)
    cur=r.copy(); rows=np.where(s)[0]; cur[rows,idx[rows]]+=delta[rows]; return cur
def q_e8(z):
    a=round_D8(z); b=round_D8(z-0.5)+0.5
    da=((z-a)**2).sum(-1); db=((z-b)**2).sum(-1)
    return np.where((db<da)[:,None],b,a)
def main():
    t00=time.time(); lf=open(RES/'prefix100.jsonl','a')
    Smax=64
    while True:
        cand=gen_templates(Smax)
        if len(cand)>=2384: break
        Smax+=16
    cand.sort(key=lambda u:(sum(x*x for x in u),u))
    U=np.array(cand[:2384],dtype=np.int64)
    base_par=((U.sum(1)>>1)&1).astype(np.int64)
    tkey=np.zeros(2384,dtype=np.int64)
    for i in range(8): tkey|=((U[:,i]-1)//2)<<(3*i)
    order=np.argsort(tkey); sorted_keys=tkey[order]
    packed_u32=np.zeros(2384,dtype=np.uint32)
    for i in range(8): packed_u32|=(((U[:,i]-1)//2).astype(np.uint32)<<(3*i))
    packed_u32|=(base_par.astype(np.uint32)<<31)
    def encode_blocks(P):
        v=P+0.25; V2=np.round(2*v).astype(np.int64)
        oc=np.all((V2&1)!=0,axis=-1); ec=np.all((V2&1)==0,axis=-1)
        yy=np.where(oc[:,None],V2,1-V2); uu=np.abs(yy)
        valid=(oc|ec)&np.all(uu<=15,axis=-1)&np.all(uu>=1,axis=-1)
        key=np.zeros(P.shape[0],dtype=np.int64); uc=np.clip(uu,1,15)
        for i in range(8): key|=((uc[:,i]-1)//2)<<(3*i)
        pos=np.searchsorted(sorted_keys,key); posc=np.minimum(pos,2383)
        hit=valid&(sorted_keys[posc]==key)&(pos<2384)
        tidx=np.where(hit,order[posc],-1)
        s8v=np.zeros(P.shape[0],dtype=np.int64)
        for i in range(7): s8v|=((yy[:,i]<0).astype(np.int64)<<i)
        s8v|=((~oc).astype(np.int64)<<7)
        return tidx,s8v,hit
    rng=np.random.default_rng(123)
    X=rng.standard_normal((4096,4096)).astype(np.float32)
    Xb=X.reshape(-1,8).astype(np.float32); XRMS=float(np.sqrt((Xb.astype(np.float64)**2).mean()))
    def encode_fixed16(Xblocks,Delta,iters=40):
        cur=(Xblocks/Delta).astype(np.float64)
        for _ in range(iters):
            P=q_e8(cur+0.25)-0.25
            tidx,s8v,hit=encode_blocks(P)
            bad=(~hit)|(tidx>=256)
            if not bad.any(): break
            cur=np.where(bad[:,None],cur*0.88,cur)
        return tidx,s8v,P
    sub=Xb[::8]
    best=None
    for Delta in np.exp(np.linspace(np.log(0.18),np.log(1.1),12)):
        tidx,s8v,P=encode_fixed16(sub,float(Delta))
        if (tidx<0).any() or (tidx>=256).any(): continue
        mse=float(((sub.astype(np.float64)-Delta*P)**2).mean()); sq=10*np.log10((sub.astype(np.float64)**2).mean()/mse)
        if best is None or sq>best[0]: best=(float(sq),float(Delta))
        print('E8P Delta %.3f SQNR(sub) %.3f'%(Delta,sq),flush=True)
    _,Delta=best
    tidx,s8v,P=encode_fixed16(Xb,Delta)
    assert not ((tidx<0).any() or (tidx>=256).any())
    mse=float(((Xb.astype(np.float64)-Delta*P)**2).mean()); sqnr=10*np.log10((Xb.astype(np.float64)**2).mean()/mse)
    rec=dict(kind='gtest',config='E8P_fixed16',sqnr_db=round(float(sqnr),3),rms_pct=round(100*np.sqrt(mse)/XRMS,3),bpw=2.0,lut_kb=1.0,max_points=65536,Delta=round(Delta,4))
    lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
    # Sphere8 K32 GPU ref
    from fastcore.pack import CodecGPU
    from packed79 import q_e8_fast
    cg=CodecGPU()
    Xt=torch.from_numpy(Xb).to('cuda:0')
    bestk=None
    for s in np.exp(np.linspace(np.log(0.75),np.log(1.3),12)):
        V=q_e8_fast(Xt*float(s))
        try: ks,rw=cg.encode(V.contiguous())
        except Exception: continue
        if int(ks.max())>32: continue
        Vh=cg.decode(ks,rw).reshape(-1,8)/float(s)
        mse=float(((Xt.float().cpu().numpy()-Vh.cpu().numpy())**2).mean())
        sq=10*np.log10(float((Xb.astype(np.float64)**2).mean())/mse)
        if bestk is None or sq>bestk[0]: bestk=(float(sq),float(s))
    if bestk:
        rec=dict(kind='gtest',config='Sphere8_K32_ref',sqnr_db=round(bestk[0],3),rms_pct=round(100*np.sqrt((Xb.astype(np.float64)**2).mean()/10**(bestk[0]/10))/XRMS,3),scale=round(bestk[1],4),note='global-scale CS+CodecGPU approx (exp77 B0=10.353dB source-labeled)')
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    # pack roundtrip for Prefix8_B (best from sweep)
    grows=[json.loads(l) for l in open(RES/'prefix100.jsonl')]
    pref=[r for r in grows if r.get('kind')=='gtest' and r['config'].startswith('Prefix8')]
    best_name=max(pref,key=lambda r:r['sqnr_db'])['config']
    CONFIGS={'Prefix8_A':((4,32,256,2048),(10,13,16,19),8,112),'Prefix8_B':((8,32,128,1024),(11,13,15,18),8,112),
             'Prefix8_C':((8,64,256,2048),(11,14,16,19),8,112),'Prefix8_D':((16,64,256,2048),(12,14,16,19),8,112),
             'Prefix4_C':((8,64,256,2048),(11,14,16,19),4,56)}
    counts,widths,gpg,budget=CONFIGS[best_name]
    wa=np.full(2384,10**6,dtype=np.int64); b0=0
    for c,w in zip(counts,widths): wa[b0:b0+c]=w; b0+=c
    ng=Xb.shape[0]//gpg
    hi0=4.0; lo=np.zeros(ng); hi=np.full(ng,hi0)
    Xd=Xb.astype(np.float64)
    for _e in range(8):
        Db=np.repeat(hi,gpg); P=q_e8(Xd/Db[:,None]+0.25)-0.25
        tidx,s8v,hit=encode_blocks(P)
        wsum=np.where(hit,wa[np.clip(tidx,0,2383)],10**6).reshape(ng,gpg).sum(1)
        if not (wsum>budget).any(): break
        hi=np.where(wsum>budget,hi*2,hi)
    for _ in range(30):
        mid=(lo+hi)/2; Db=np.repeat(mid,gpg)
        P=q_e8(Xd/Db[:,None]+0.25)-0.25
        tidx,s8v,hit=encode_blocks(P)
        wsum=np.where(hit,wa[np.clip(tidx,0,2383)],10**6).reshape(ng,gpg).sum(1)
        feas=wsum<=budget; hi=np.where(feas,mid,hi); lo=np.where(feas,lo,mid)
    Db=np.repeat(hi,gpg); P=q_e8(Xd/Db[:,None]+0.25)-0.25
    tidx,s8v,hit=encode_blocks(P)
    # decode exactness
    UU=U[tidx]; bp=base_par[tidx]; s7d=s8v&127; bd=(s8v>>7)&1
    pop128=np.array([bin(v).count('1') for v in range(128)])
    bit7d=bp^(pop128[s7d]&1); smd=s7d|(bit7d<<7)
    sgn=np.where(((smd[:,None]>>np.arange(8)[None,:])&1)==1,-1,1)
    gd=np.where(bd==1,-1,1)
    Pdec=gd[:,None]*(sgn*UU*0.5-0.25)
    err=float(np.abs(Pdec-P).max())
    lf.write(json.dumps(dict(kind='decode_exact',config=best_name,maxerr=err,best=best_name))+'\n'); lf.flush()
    print('decode exact err',err,'best',best_name,flush=True); assert err==0.0
    tier_of=np.zeros(2384,dtype=np.int64); base_of=np.zeros(2384,dtype=np.int64); b0=0
    for ti,c in enumerate(counts): tier_of[b0:b0+c]=ti; base_of[b0:b0+c]=b0; b0+=c
    tiers=tier_of[tidx].reshape(ng,gpg); local=(tidx-base_of[tidx])
    codes=((local<<8)|s8v).astype(np.uint64).reshape(ng,gpg)
    ws=wa[tidx].reshape(ng,gpg).astype(np.int64)
    offs=np.zeros_like(ws); offs[:,1:]=np.cumsum(ws[:,:-1],axis=1)
    lo64=np.zeros(ng,dtype=np.uint64); hi64=np.zeros(ng,dtype=np.uint64)
    for b in range(gpg):
        off=offs[:,b]; code=codes[:,b]
        lo64|=np.where(off<64,code<<(np.minimum(off,63).astype(np.uint64)),np.uint64(0))
        hi64|=np.where((off>0)&(off<64),code>>(np.minimum(64-off,63).astype(np.uint64)),np.uint64(0))
        hi64|=np.where(off>=64,code<<(np.minimum(off-64,63).astype(np.uint64)),np.uint64(0))
    for b in range(gpg): hi64|=(tiers[:,b].astype(np.uint64)<<(48+2*b))
    bad=0
    for b in range(gpg):
        off=offs[:,b]
        alo=np.where(off<64,lo64>>(np.minimum(off,63).astype(np.uint64)),np.uint64(0))
        ahi=np.where(off==0,np.uint64(0),np.where(off<64,hi64<<(np.minimum(64-off,63).astype(np.uint64)),hi64>>(np.minimum(off-64,63).astype(np.uint64))))
        comb=alo|ahi; wdt=ws[:,b]
        mask=((np.uint64(1)<<np.minimum(wdt,63).astype(np.uint64))-np.uint64(1))
        code_rec=comb&mask
        tier_rec=((hi64>>(48+2*b))&np.uint64(3)).astype(np.int64)
        loc_rec=(code_rec>>np.uint64(8)).astype(np.int64); s8_rec=(code_rec&np.uint64(255)).astype(np.int64)
        bases=[0,counts[0],counts[0]+counts[1],counts[0]+counts[1]+counts[2]]
        tidx_rec=np.array([bases[t] for t in tier_rec])+loc_rec
        bad+=int((tidx_rec!=tidx.reshape(ng,gpg)[:,b]).sum()); bad+=int((s8_rec!=s8v.reshape(ng,gpg)[:,b]).sum())
    lf.write(json.dumps(dict(kind='pack_roundtrip',config=best_name,bad=int(bad),bit_error=0.0 if bad==0 else 1.0))+'\n'); lf.flush()
    print('pack roundtrip bad',bad,'%.0fs'%(time.time()-t00),flush=True); assert bad==0
    torch.save(dict(U=U,base_par=base_par,packed_u32=packed_u32,sorted_keys=sorted_keys,order=order,
                    configs={'Prefix8_A':dict(counts=(4,32,256,2048),widths=(10,13,16,19),gpg=8,budget=112),
                             'Prefix8_B':dict(counts=(8,32,128,1024),widths=(11,13,15,18),gpg=8,budget=112),
                             'Prefix8_C':dict(counts=(8,64,256,2048),widths=(11,14,16,19),gpg=8,budget=112),
                             'Prefix8_D':dict(counts=(16,64,256,2048),widths=(12,14,16,19),gpg=8,budget=112),
                             'Prefix4_C':dict(counts=(8,64,256,2048),widths=(11,14,16,19),gpg=4,budget=56)},
                    best=best_name),str(WORK/'prefix100.pt'))
    lf.close(); print('TAIL DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
