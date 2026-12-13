"""exp99 prep: padded tables + magics, D_k9/k8/k7 sparse-split streams for L1 shapes,
Sphere4-K5 synthetic pack, full-252 k-distribution stats. CPU-only, checkpointed jsonl."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt99/scripts','../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import LeaderCoder, sigma3, dp_tables79
from fastcore.pack import unpack8_fast, pack8_fast
from pathlib import Path
WORK=Path('../exp_opt99/work'); RES=Path('../exp_opt99/results')
WORK.mkdir(parents=True,exist_ok=True); RES.mkdir(parents=True,exist_ok=True)
INF64=(1<<64)-1; INF128=(1<<128)-1
def magic_search(d, rem_samples, maxerr=1):
    d=int(d)
    if d<=1: return ((1<<64)-1,0,0)
    best=None
    for s in range(0,64):
        M=-(-(1<<(64+s))//d)
        if M>=(1<<64): continue
        err=0
        for v in rem_samples:
            q0=((int(v)*M)>>(64+s))
            e=abs(q0-int(v)//d)
            if e>err: err=e
            if err>maxerr: break
        if err<=maxerr: return (M,s,err)
        if best is None or err<best[2]: best=(M,s,err)
    return best
def main():
    t00=time.time()
    lf=open(RES/'prep99.jsonl','a')
    rng=np.random.default_rng(1234)
    counts=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64)
    tab=dp_tables79(counts)
    C1=[int(x) for x in tab['C1']]; C2=[int(x) for x in tab['C2']]; C4=[int(x) for x in tab['C4']]; C8=[int(x) for x in tab['C8']]
    cum8=[int(x) for x in tab['cum8']]
    # pair magic for C1 divisors; rem < max(C2)
    maxrem=max(C2)
    pairM=[]; pairS=[]; pairErr=[]
    for d in C1:
        samples=[0,1,max(d-1,0),d,d+1,(1<<20),(1<<40),maxrem-1,maxrem,maxrem//2]
        samples+= [int(x) for x in rng.integers(0,maxrem,size=300)]
        M,s,e=magic_search(d,samples,maxerr=1)
        pairM.append(M); pairS.append(s); pairErr.append(e)
    lf.write(json.dumps(dict(kind='pair_magic',maxerr=max(pairErr),M=pairM,S=pairS))+chr(10)); lf.flush()
    print('pair magic maxerr(samples)',max(pairErr),'%.0fs'%(time.time()-t00),flush=True)
    # Mdhi for C4 hi-parts (KR 0..128)
    Mdhi=[]; sdhi=[]; dhierr=[]
    for KR in range(129):
        dh=C4[KR]>>64
        if dh<=1: Mdhi.append(0); sdhi.append(0); dhierr.append(0); continue
        samples=[0,1,dh-1,dh,dh+1,(1<<32),(1<<63)]+[int(x) for x in rng.integers(0,1<<64,size=300,dtype=np.uint64)]
        M,s,e=magic_search(dh,samples,maxerr=2)
        Mdhi.append(M); sdhi.append(s); dhierr.append(e)
    lf.write(json.dumps(dict(kind='mdhi_magic',maxerr=max(dhierr)))+chr(10)); lf.flush()
    print('mdhi magic maxerr(samples)',max(dhierr),'%.0fs'%(time.time()-t00),flush=True)
    # 128/128 reciprocal inverses: inv = ceil(2^192 / C4[KR]) for KR>=18 (d>=2^64)
    C4invHi=[]; C4invLo=[]
    for KR in range(129):
        d=C4[KR]
        if d < (1<<64): C4invHi.append(0); C4invLo.append(0); continue
        inv=-(-(1<<192)//d)
        assert inv < (1<<128)
        C4invHi.append(inv>>64); C4invLo.append(inv&((1<<64)-1))
    lf.write(json.dumps(dict(kind='c4inv128',done=True))+chr(10)); lf.flush()
    # padded Q tables [K][128]
    def qpad(C, Kmax, smax):
        # Q[s][K] cumulative over s; build rows K=0..Kmax, entry s = sum_{t<s} C[t]*C[K-t]
        out=np.full((Kmax+1,128),INF128,dtype=object)
        for K in range(Kmax+1):
            acc=0
            for s in range(0,min(smax,K)+2):
                if s<=smax and s<=128: out[K,s]=min(acc,INF128)
                s2=K-s
                if 0<=s<smax+1 and 0<=s2<len(C) and s<len(C): acc+=C[s]*C[s2] if s2<len(C) else 0
            out[K,smax+1]=INF128
        return out
    Q4p=qpad(C4,128,64); Q2p=qpad(C2,128,64)
    # Q4 rows need K up to 128 (C4 index), Q2 rows K up to 128 as quad K arg (KL/KR <=128) entries s<=64
    def hi_lo128(mat):
        flat=mat.reshape(-1)
        hi=np.array([int(x)>>64 for x in flat],dtype=np.uint64)
        lo=np.array([int(x)&INF64 for x in flat],dtype=np.uint64)
        return hi,lo
    Q4hi,Q4lo=hi_lo128(Q4p); Q2hi,Q2lo=hi_lo128(Q2p)
    # PBpad [s=0..64][k0=0..63]
    PBpad=np.full((65,64),INF64,dtype=np.uint64)
    for s in range(65):
        acc=0
        for kk in range(34):
            PBpad[s,kk]=acc
            k1=s-kk
            if kk<len(C1) and 0<=k1<len(C1): acc+=C1[kk]*C1[k1]
    # Sphere4 K5 truncated tables
    c1t=[1]+[240*sigma3(k) for k in range(1,6)]
    tabt=dp_tables79(c1t)
    C1t=[int(x) for x in tabt['C1']]; C2t=[int(x) for x in tabt['C2']]; C4t=[int(x) for x in tabt['C4']]; cum4t=[int(x) for x in tabt['cum4']]
    assert cum4t[-1] < (1<<64)
    cum4p=np.full(32,INF64,dtype=np.uint64); cum4p[:len(cum4t)]=np.array(cum4t,dtype=np.uint64)
    Q24p=qpad(C2t,20,10)
    Q24p64=np.array([[int(x) if int(x)<(1<<64) else INF64 for x in row] for row in Q24p],dtype=np.uint64).reshape(-1)
    PB5p=np.full((11,64),INF64,dtype=np.uint64)
    for s in range(11):
        acc=0
        for kk in range(6):
            PB5p[s,kk]=acc
            k1=s-kk
            if 0<=k1<len(C1t): acc+=C1t[kk]*C1t[k1]
    # S4 magics: C1t (6) then C2t (11)
    s4M=[]; s4S=[]
    for d in list(C1t):
        samples=[0,1,max(d-1,0),d,d+1,int(max(C2t))]+[int(x) for x in rng.integers(0,max(C2t)+1,size=200)]
        M,s,e=magic_search(d,samples,maxerr=1); s4M.append(M); s4S.append(s)
    for d in list(C2t):
        mx=int(cum4t[-1])
        samples=[0,1,max(d-1,0),d,d+1,mx]+[int(x) for x in (rng.random(200)*mx).astype(np.uint64)]
        M,s,e=magic_search(d,samples,maxerr=1); s4M.append(M); s4S.append(s)
    tabs99=dict(pairM=np.array(pairM,dtype=np.uint64),pairS=np.array(pairS,dtype=np.uint8),
                Mdhi=np.array(Mdhi,dtype=np.uint64),sdhi=np.array(sdhi,dtype=np.uint8),
                C4invHi=np.array(C4invHi,dtype=np.uint64),C4invLo=np.array(C4invLo,dtype=np.uint64),
                Q4hiP=Q4hi,Q4loP=Q4lo,Q2hiP=Q2hi,Q2loP=Q2lo,PBpad=PBpad,
                cum4p=cum4p,Q24p=Q24p64.reshape(-1),PB5p=PB5p.reshape(-1),
                C1t=np.array(C1t,dtype=np.uint64),C2t=np.array(C2t,dtype=np.uint64),
                pairM5=np.array(s4M,dtype=np.uint64),pairS5=np.array(s4S,dtype=np.uint8),
                C4_np=np.array([str(x) for x in C4]))
    torch.save(tabs99,str(WORK/'tabs99.pt'))
    lf.write(json.dumps(dict(kind='tabs99',cum4top_bits=int(cum4t[-1]).bit_length(),ngroups_s4=1572864))+chr(10)); lf.flush()
    print('tabs99 saved %.0fs'%(time.time()-t00),flush=True)
    # ---- D streams for L1 shapes ----
    coder=LeaderCoder(32)
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    saved=torch.load('../exp_opt98/work/abs_lut98.pt',weights_only=False,map_location='cpu')
    shapes=[('q','model.layers.1.self_attn.q_proj'),('k','model.layers.1.self_attn.k_proj'),
            ('gate','model.layers.1.mlp.gate_proj'),('down','model.layers.1.mlp.down_proj')]
    streams={}
    s4_marginal=None
    for sname,key in shapes:
        ent0=ckpt['matrices'][key]
        pu0=ent0['packed_u64']
        M=int(pu0.shape[0]); ng=int(pu0.shape[1]); N=ng*64
        hi0=pu0[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu0[...,1].numpy().astype(np.uint64).reshape(-1)
        rw0,k0=unpack8_fast(hi0,lo0)
        k0f=k0.reshape(-1)
        if sname=='down':
            s4_marginal=np.bincount(np.minimum(k0f,32),minlength=33).astype(np.float64)
        # sign-factored ranks from exp98 saved
        pu=saved[key]['packed_u64']
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw_new,k_new=unpack8_fast(hi,lo)
        assert (k_new.reshape(-1)==k0f).all()
        rwnf=rw_new.reshape(-1)
        recs={}
        for cut in (9,8,7):
            m_sparse=(k0f>cut)
            k_main=np.where(m_sparse,0,k0f).astype(np.int64)
            rw_main=np.where(m_sparse,0,rwnf)
            hi2,lo2=pack8_fast(rw_main.reshape(-1,8),k_main.reshape(-1,8))
            # sparse values: decode coords for sparse blocks only
            idxs=np.where(m_sparse)[0]
            if len(idxs):
                V=coder.decode(k0f[idxs].astype(np.int64),rw0.reshape(-1)[idxs].astype(np.int64))
                coords=np.round(V*2).astype(np.int8)
                rows=(idxs//ng).astype(np.uint16); cols=((idxs%ng)*64 + (0)).astype(np.uint16)
                # col = g*64 + c*8 where c parity within group: block flat index counts sub-blocks; group = idx//8
                gidx=idxs//8; cidx=idxs%8
                rows=(gidx//ng).astype(np.uint16); cols=( (gidx%ng)*64 + cidx*8 ).astype(np.uint16)
                sarr=np.zeros(len(idxs)*12,dtype=np.uint8)
                sarr[0::12]=rows.view(np.uint8)[0::2]; sarr[1::12]=rows.view(np.uint8)[1::2]
                sarr[2::12]=cols.view(np.uint8)[0::2]; sarr[3::12]=cols.view(np.uint8)[1::2]
                sarr.reshape(len(idxs),12)[:,4:]=coords.view(np.uint8)
                sparse_bytes=sarr.copy()
            else:
                sparse_bytes=np.zeros(0,dtype=np.uint8); coords=None
            streams[f'{sname}_k{cut}']=dict(packed=np.stack([hi2.reshape(M,ng),lo2.reshape(M,ng)],axis=-1),
                                            sparse=torch.from_numpy(sparse_bytes.copy()),nsparse=int(len(idxs)),
                                            frac_sparse=float(m_sparse.mean()),maxK=int(k0f.reshape(-1,8).sum(1).max()))
            lf.write(json.dumps(dict(kind='dstream',shape=sname,cut=cut,nsparse=int(len(idxs)),frac_sparse=float(m_sparse.mean()),M=M,N=N)) +chr(10)); lf.flush()
            print(sname,'cut',cut,'sparse',len(idxs),'frac %.4f'%m_sparse.mean(),'setup %.0fs'%(time.time()-t00),flush=True)
        del rw0,k0,rw_new,k_new,hi0,lo0,hi,lo
    torch.save(streams,str(WORK/'dstreams99.pt'))
    print('dstreaams saved %.0fs'%(time.time()-t00),flush=True)
    # ---- Sphere4 synthetic pack ----
    # sample ks from down marginal restricted k<=5
    p=s4_marginal[:6]; p=p/p.sum()
    ks4=rng.choice(6,size=(1572864,4),p=p).astype(np.int64)
    K4=ks4.sum(1)
    cum4t_np=np.array(cum4t[:-1],dtype=object)  # cum4t[K]=sum_{<K}
    ranks=np.zeros(1572864,dtype=np.uint64)
    for K in range(21):
        sel=np.where(K4==K)[0]
        hi_=int(cum4t[K+1]-cum4t[K]) if K<20 else 1
        if len(sel):
            samp=(rng.random(len(sel))*hi_).astype(np.uint64)
            ranks[sel]=(np.uint64(cum4t[K])+samp).astype(np.uint64)
    # python mirror unpack4 for parity reference (store ks4_ref from ranks: decode via mirror below in driver? store ranks + sampled ks sums)
    torch.save(dict(ranks=torch.from_numpy(ranks.copy()),K4=torch.from_numpy(K4.copy())),str(WORK/'s4pack99.pt'))
    lf.write(json.dumps(dict(kind='s4pack',ngroups=1572864,maxK4=int(K4.max())))+chr(10)); lf.flush()
    print('s4 pack saved %.0fs'%(time.time()-t00),flush=True)
    # ---- full-252 k distribution ----
    import glob
    mat=ckpt['matrices']
    tot_blocks=0; tot_gt={7:0,8:0,9:0}
    done=set()
    jf=RES/'kdist252.jsonl'
    if jf.exists():
        for l in open(jf):
            r=json.loads(l)
            if r.get('kind')=='matrix': done.add(r['key'])
    jf=open(jf,'a')
    for key in sorted(mat.keys()):
        if key in done: continue
        pu=mat[key]['packed_u64']
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw_,kk_=unpack8_fast(hi,lo)
        kf=kk_.reshape(-1)
        rec=dict(kind='matrix',key=key,nblocks=int(kf.size),gt7=int((kf>7).sum()),gt8=int((kf>8).sum()),gt9=int((kf>9).sum()))
        jf.write(json.dumps(rec)+chr(10)); jf.flush()
        done.add(key)
    jf.close()
    # aggregate (include previously done)
    tb=0; gt={7:0,8:0,9:0}
    for l in open(jf):
        r=json.loads(l)
        if r.get('kind')=='matrix':
            tb+=r['nblocks']; gt[7]+=r['gt7']; gt[8]+=r['gt8']; gt[9]+=r['gt9']
    agg=dict(kind='kdist_total',nblocks=tb,gt7=gt[7],gt8=gt[8],gt9=gt[9],
             frac_gt7=gt[7]/tb,frac_gt8=gt[8]/tb,frac_gt9=gt[9]/tb,
             sparse_bytes={str(c): int(gt[c]*12) for c in (7,8,9)})
    lf.write(json.dumps(agg)+chr(10)); lf.flush()
    print('PREP99 DONE',agg,'%.0fs'%(time.time()-t00),flush=True)
    lf.close()
if __name__=='__main__': main()
