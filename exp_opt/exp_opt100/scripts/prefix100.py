"""exp100 Step1: E8-1/4 sign-factored bijection verify (610,304 pts) + G_test shaping sweep + pack roundtrip."""
import sys,os,json,time,itertools
sys.path[:0]=['../exp_opt100/scripts','../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
import numpy as np
import torch
from pathlib import Path
WORK=Path('../exp_opt100/work'); RES=Path('../exp_opt100/results')
WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
def gen_templates(Smax, umax=21):
    odds=list(range(1,umax+1,2))
    out=[]
    def rec(pos,rem,cur,sq):
        if pos==8:
            if rem==0: pass
            out.append(tuple(cur)); return
        for u in odds:
            if u*u>rem: break
            cur.append(u); rec(pos+1,rem-u*u,cur,sq+u*u); cur.pop()
    rec(0,Smax,[],0)
    return out
def round_D8(z):
    r=np.round(z)
    s=np.mod(r.sum(axis=-1),2.0).astype(bool)
    if not s.any(): return r
    err=z-r
    idx=np.argmax(np.abs(err),axis=-1)
    delta=np.sign(err[np.arange(z.shape[0]),idx]); delta=np.where(delta==0,1.0,delta)
    cur=r.copy()
    rows=np.where(s)[0]
    cur[rows,idx[rows]]+=delta[rows]
    return cur
def q_e8(z):
    a=round_D8(z)
    b=round_D8(z-0.5)+0.5
    da=((z-a)**2).sum(-1); db=((z-b)**2).sum(-1)
    return np.where((db<da)[:,None],b,a)
def main():
    t00=time.time()
    lf=open(RES/'prefix100.jsonl','a')
    # ---- templates ----
    Smax=64
    while True:
        cand=gen_templates(Smax,umax=21)
        if len(cand)>=2384: break
        Smax+=16
    cand=[u for u in cand]
    cand.sort(key=lambda u:(sum(x*x for x in u),u))
    U=np.array(cand[:2384],dtype=np.int64)  # [2384,8]
    maxu=int(U.max())
    lf.write(json.dumps(dict(kind='templates',count=2384,Smax=Smax,max_u=maxu,max_norm2=int((U.astype(object)**2).sum(1).max())))+'\n'); lf.flush()
    print('templates ready max_u',maxu,'norm2max',int((U**2).sum(1).max()),'%.0fs'%(time.time()-t00),flush=True)
    assert maxu<=15, 'templates exceed 3-bit range!'
    base_par=((U.sum(1)>>1)&1).astype(np.int64)
    # ---- bijection verify: all 2384 x 256 ----
    s8all=np.arange(256,dtype=np.int64)
    s7=s8all&127; bbit=(s8all>>7)&1
    # popcount parity of s7
    pop=np.array([bin(int(v)).count('1') for v in s7])
    bit7=base_par[:,None]^(pop[None,:]&1)          # [2384,256]
    smask=s7[None,:]|(bit7<<7)                     # [2384,256]
    signs=np.where(((smask[:,:,None]>>np.arange(8)[None,None,:])&1)==1,-1,1)  # [T,256,8]
    g=np.where(bbit[None,:]==1,-1,1)               # [1,256]
    SU=signs*U[:,None,:]                           # signed u
    P4=g[:,:,None]*(2*SU-1)                        # 4p ints
    # E8 membership: 2v = g*s*u all odd, sum%4==0
    Y2=g[:,:,None]*SU
    assert np.all((Y2&1)!=0)
    assert np.all(np.mod(Y2.sum(-1),4)==0), 'E8 membership fail'
    # distinctness via 48-bit keys
    key=np.zeros(P4.shape[:2],dtype=np.int64)
    for i in range(8): key|= (P4[:,:,i]+32)<<(6*i)
    nun=len(np.unique(key))
    assert nun==2384*256, nun
    # encode inverse roundtrip (integer exact)
    oddclass=np.all((Y2&1)!=0,axis=-1)
    evenclass=np.all((Y2&1)==0,axis=-1)
    # Y2 here all-odd rows only when b=0; for b=1 points Y2v = 2v where v=p+0.25: recompute v-ints properly:
    # 4v = P4+1 ; 2v = (P4+1)/2 exact ints
    assert np.all(((P4+1)&1)==0)
    V2=((P4+1)//2)  # 2v
    oc=np.all((V2&1)!=0,axis=-1); ec=np.all((V2&1)==0,axis=-1)
    assert np.all(oc|ec), 'mixed parity rows'
    yy=np.where(oc[:,:,None],V2,1-V2)
    uu=np.abs(yy)
    assert np.all(uu==U[:,None,:]), 'u mismatch'
    s7rec=np.zeros_like(s7[None,:].repeat(2384,0))
    for i in range(7): s7rec|= ((yy[:,:,i]<0).astype(np.int64)<<i)
    s8rec=s7rec|(oc[:,:,None].repeat(1,2)[:,:,0]*0)  # placeholder shape fix below
    s8rec=s7rec|((~oc).astype(np.int64)<<7)
    assert np.all(s8rec==s8all[None,:]), 's8 roundtrip fail'
    lf.write(json.dumps(dict(kind='bijection',templates=2384,points=610304,distinct=int(nun),roundtrip_err=0.0))+ '\n'); lf.flush()
    print('bijection VERIFIED 610304 pts, distinct, roundtrip 0.0  %.0fs'%(time.time()-t00),flush=True)
    # template lookup structures
    tkey=np.zeros(2384,dtype=np.int64)
    for i in range(8): tkey|= ((U[:,i]-1)//2)<<(3*i)
    order=np.argsort(tkey); sorted_keys=tkey[order]; perm=np.empty(2384,dtype=np.int64); perm[order]=np.arange(2384)
    # perm[pos]=template idx? we need: given key, find pos in sorted, then template idx = order[pos]
    packed_u32=np.zeros(2384,dtype=np.uint32)
    for i in range(8): packed_u32 |= (((U[:,i]-1)//2).astype(np.uint32)<<(3*i))
    packed_u32 |= (base_par.astype(np.uint32)<<31)
    def encode_blocks(P):
        """P [nb,8] float shifted points (v-0.25). Returns tidx, widthless s8, valid, P4unscaled(=4p ints)."""
        v=P+0.25
        V2=np.round(2*v).astype(np.int64)
        oc=np.all((V2&1)!=0,axis=-1); ec=np.all((V2&1)==0,axis=-1)
        yy=np.where(oc[:,None],V2,1-V2)
        uu=np.abs(yy)
        valid=(oc|ec)&np.all(uu<=15,axis=-1)&np.all(uu>=1,axis=-1)
        key=np.zeros(P.shape[0],dtype=np.int64)
        uc=np.clip(uu,1,15)
        for i in range(8): key|= ((uc[:,i]-1)//2)<<(3*i)
        pos=np.searchsorted(sorted_keys,key)
        posc=np.minimum(pos,2383)
        hit=valid&(sorted_keys[posc]==key)&(pos<2384)
        tidx=np.where(hit,order[posc],-1)
        s8v=np.zeros(P.shape[0],dtype=np.int64)
        for i in range(7): s8v|= ((yy[:,i]<0).astype(np.int64)<<i)
        s8v|= ((~oc).astype(np.int64)<<7)
        return tidx,s8v,hit
    # config definitions: (name, tier_counts, tier_widths(tuple values w), blocks_per_group, budget)
    CONFIGS=[
        ('Prefix8_A',(4,32,256,2048),(10,13,16,19),8,112),
        ('Prefix8_B',(8,32,128,1024),(11,13,15,18),8,112),
        ('Prefix8_C',(8,64,256,2048),(11,14,16,19),8,112),
        ('Prefix8_D',(16,64,256,2048),(12,14,16,19),8,112),
        ('Prefix4_C',(8,64,256,2048),(11,14,16,19),4,56),
    ]
    def width_array(counts,widths):
        wa=np.full(2384,10**6,dtype=np.int64); base=0
        for c,w in zip(counts,widths):
            wa[base:base+c]=w; base+=c
        return wa
    # ---- G_test ----
    rng=np.random.default_rng(123)
    X=rng.standard_normal((4096,4096)).astype(np.float32)
    Xb=X.reshape(-1,8).astype(np.float64)
    nb=Xb.shape[0]; XRMS=float(np.sqrt((Xb**2).mean()))
    print('G_test blocks',nb,'%.0fs'%(time.time()-t00),flush=True)
    results={}
    for name,counts,widths,gpg,budget in CONFIGS:
        wa=width_array(counts,widths)
        ng=nb//gpg
        Xg=Xb.reshape(ng,gpg,8)
        lo=np.zeros(ng); hi=np.full(ng,4.0)
        # verify hi feasible (expand if needed)
        for _expand in range(8):
            Db=np.repeat(hi,gpg)
            P=q_e8(Xb/Db[:,None]+0.25)-0.25
            tidx,s8v,hit=encode_blocks(P)
            wsum=np.where(hit,wa[np.clip(tidx,0,2383)],10**6).reshape(ng,gpg).sum(1)
            bad=wsum>budget
            if not bad.any(): break
            hi=np.where(bad,hi*2,hi)
        for it in range(30):
            mid=(lo+hi)/2
            Db=np.repeat(mid,gpg)
            P=q_e8(Xb/Db[:,None]+0.25)-0.25
            tidx,s8v,hit=encode_blocks(P)
            wsum=np.where(hit,wa[np.clip(tidx,0,2383)],10**6).reshape(ng,gpg).sum(1)
            feas=wsum<=budget
            hi=np.where(feas,mid,hi); lo=np.where(feas,lo,mid)
        Db=np.repeat(hi,gpg)
        P=q_e8(Xb/Db[:,None]+0.25)-0.25
        tidx,s8v,hit=encode_blocks(P)
        wsum=np.where(hit,wa[np.clip(tidx,0,2383)],10**6).reshape(ng,gpg).sum(1)
        assert np.all(wsum<=budget) and hit.all(), (name,'infeasible final')
        Xhat=(Db[:,None]*P)
        mse=float(((Xb-Xhat)**2).mean()); sqnr=10*np.log10((Xb**2).mean()/mse)
        rms=100*np.sqrt(mse)/XRMS
        total_bits=int((wsum+2*gpg).sum()); bpw=total_bits/(ng*gpg*8)
        rec=dict(kind='gtest',config=name,sqnr_db=round(float(sqnr),3),rms_pct=round(float(rms),3),bpw=round(float(bpw),4),
                 max_wsum=int(wsum.max()),lut_kb=round(float(sum(counts)*4/1024),2),max_points=int(sum(counts)*256),niters=30)
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
        results[name]=dict(rec=rec,tidx=tidx,s8=s8v,Delta=hi.copy(),P=P)
    # ---- E8P_fixed16 (256 templates, global Delta grid + shrink-to-256 projection) ----
    def encode_fixed16(Xblocks,Delta):
        cur=Xblocks/Delta
        for shrink_it in range(30):
            P=q_e8(cur+0.25)-0.25
            tidx,s8v,hit=encode_blocks(P)
            over=hit&(tidx>=256); bad=over|(~hit)
            if not bad.any(): break
            cur=np.where(bad[:,None],cur*0.92,cur)
        return tidx,s8v,P,cur
    best=None
    for Delta in np.exp(np.linspace(np.log(0.12),np.log(0.5),28)):
        tidx,s8v,P,cur=encode_fixed16(Xb,float(Delta))
        if (tidx<0).any() or (tidx>=256).any(): continue
        Xhat=Delta*P
        mse=float(((Xb-Xhat)**2).mean()); sq=10*np.log10((Xb**2).mean()/mse)
        if best is None or sq>best[0]: best=(float(sq),float(Delta),tidx,s8v,P)
    sqnr,Delta,tidx,s8v,P=best
    mse=float(((Xb-Delta*P)**2).mean()); rms=100*np.sqrt(mse)/XRMS
    rec=dict(kind='gtest',config='E8P_fixed16',sqnr_db=round(float(sqnr),3),rms_pct=round(float(rms),3),bpw=2.0,lut_kb=1.0,max_points=65536,Delta=Delta)
    lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,'%.0fs'%(time.time()-t00),flush=True)
    results['E8P_fixed16']=dict(rec=rec,tidx=tidx,s8=s8v,Delta=np.full(nb//8,Delta),P=P)
    # ---- Sphere8 K32 reference (global-scale CS + CodecGPU) ----
    try:
        from fastcore.pack import CodecGPU
        from packed79 import q_e8_fast
        cg=CodecGPU()
        Xt=torch.from_numpy(Xb.astype(np.float32)).to('cuda:0')
        bestk=None
        for s in np.exp(np.linspace(np.log(0.75),np.log(1.3),12)):
            V=q_e8_fast(Xt*float(s))
            ks,rw=cg.encode(V.contiguous())
            if int(ks.max())>32: continue
            Vh=cg.decode(ks,rw).reshape(-1,8)/float(s)
            mse=float(((Xt.float().cpu().numpy()-Vh.cpu().numpy())**2).mean())
            sq=10*np.log10((Xb**2).mean()/mse)
            if bestk is None or sq>bestk[0]: bestk=(float(sq),float(s))
        if bestk:
            rec=dict(kind='gtest',config='Sphere8_K32_ref',sqnr_db=round(bestk[0],3),rms_pct=round(100*np.sqrt((Xb**2).mean()/10**(bestk[0]/10))/XRMS,3),scale=bestk[1],note='global-scale CS+CodecGPU approx (exp77 B0=10.353dB source-labeled)')
            lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec,flush=True)
    except Exception as e:
        lf.write(json.dumps(dict(kind='gtest',config='Sphere8_K32_ref',error=str(e)))+'\n'); lf.flush()
        print('K32 ref failed:',e,flush=True)
    # ---- pack/unpack roundtrip on best Prefix8 ----
    pref_names=[c[0] for c in CONFIGS if c[0].startswith('Prefix8')]
    best_name=max(pref_names,key=lambda n:results[n]['rec']['sqnr_db'])
    lf.write(json.dumps(dict(kind='best_prefix',name=best_name))+ '\n'); lf.flush()
    print('BEST PREFIX:',best_name,results[best_name]['rec'],flush=True)
    # unpack-decode check: decode from (tidx,s8) via templates must equal P exactly (unit space, P4 ints)
    r=results[best_name]; tidx,s8v,P=r['tidx'],r['s8'],r['P']
    # decode unit points
    UU=U[tidx]; bp=base_par[tidx]
    s7d=s8v&127; bd=(s8v>>7)&1
    bit7d=bp^(np.array([bin(int(v)).count('1') for v in range(128)])[s7d]&1)
    smd=s7d|(bit7d<<7)
    sgn=np.where(((smd[:,None]>>np.arange(8)[None,:])&1)==1,-1,1)
    gd=np.where(bd==1,-1,1)
    Pdec=gd[:,None]*(sgn*UU*0.5-0.25)
    err=float(np.abs(Pdec-P).max())
    lf.write(json.dumps(dict(kind='decode_exact',config=best_name,maxerr=float(err)))+'\n'); lf.flush()
    assert err==0.0
    # funnel pack/unpack roundtrip (best config)
    name_,counts,widths,gpg,budget=[c for c in CONFIGS if c[0]==best_name][0]
    wa=width_array(counts,widths)
    tier_of=np.zeros(2384,dtype=np.int64); base_of=np.zeros(2384,dtype=np.int64)
    b0=0
    for ti,c in enumerate(counts):
        tier_of[b0:b0+c]=ti; base_of[b0:b0+c]=b0; b0+=c
    ng=nb//gpg
    tiers=tier_of[tidx].reshape(ng,gpg); local=(tidx-base_of[tidx])
    codes=((local<<8)|s8v).astype(np.uint64).reshape(ng,gpg)
    ws=wa[tidx].reshape(ng,gpg).astype(np.int64)
    offs=np.zeros_like(ws); offs[:,1:]=np.cumsum(ws[:,:-1],axis=1)
    lo64=np.zeros(ng,dtype=np.uint64); hi64=np.zeros(ng,dtype=np.uint64)
    for b in range(gpg):
        off=offs[:,b]; code=codes[:,b]
        lo64 |= np.where(off<64, code<<np.minimum(off,63), np.uint64(0))
        cross=(off>0)&(off<64)
        hi64 |= np.where(cross, code>>np.minimum(64-off,63), np.uint64(0))
        hi64 |= np.where(off>=64, code<<np.minimum(off-64,63), np.uint64(0))
    for b in range(gpg):
        hi64 |= (tiers[:,b].astype(np.uint64)<<(48+2*b))
    # unpack
    P4err=0.0; bad=0
    rec_tid=np.zeros_like(tidx)
    for b in range(gpg):
        off=offs[:,b]
        alo=np.where(off<64, lo64>>np.minimum(off,63), np.uint64(0))
        ahi=np.where(off==0, np.uint64(0), np.where(off<64, hi64<<np.minimum(64-off,63), hi64>>np.minimum(off-64,63)))
        comb=alo|ahi
        wdt=ws[:,b]
        mask=((np.uint64(1)<<np.minimum(wdt,63))-np.uint64(1))
        code_rec=(comb&mask)
        tier_rec=((hi64>>(48+2*b))&np.uint64(3)).astype(np.int64)
        loc_rec=(code_rec>>np.uint64(8)).astype(np.int64)
        s8_rec=(code_rec&np.uint64(255)).astype(np.int64)
        base_rec=np.array([ [0,counts[0],counts[0]+counts[1],counts[0]+counts[1]+counts[2]][t] for t in range(4)])
        tidx_rec=np.where(tier_rec<4, base_rec[np.clip(tier_rec,0,3)]+loc_rec, -1)
        rec_tid.reshape(ng,gpg)[:,b]=tidx_rec
        bad+=int((tidx_rec!=tidx.reshape(ng,gpg)[:,b]).sum()); bad+=int((s8_rec!=s8v.reshape(ng,gpg)[:,b]).sum())
    lf.write(json.dumps(dict(kind='pack_roundtrip',config=best_name,bad=int(bad),bit_error=0.0 if bad==0 else 1.0))+ '\n'); lf.flush()
    print('pack roundtrip bad:',bad,'%.0fs'%(time.time()-t00),flush=True)
    assert bad==0
    torch.save(dict(U=U,base_par=base_par,packed_u32=packed_u32,sorted_keys=sorted_keys,order=order,
                    configs={c[0]:dict(counts=c[1],widths=c[2],gpg=c[3],budget=c[4]) for c in CONFIGS},
                    best=best_name),str(WORK/'prefix100.pt'))
    lf.close(); print('PREFIX100 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
