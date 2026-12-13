"""exp98 Step1: sign-factored |E8| bijection (k<=9), ABS_LUT build, lossless re-encode verification on L1."""
import sys,os,json,time,gc,torch,itertools
sys.path[:0]=['../exp_opt98/scripts','../exp_opt97/scripts','../exp_opt95/scripts','../exp_opt94/scripts','../exp_opt93/scripts','../exp_opt92/scripts','../exp_opt91/scripts','../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','.']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import LeaderCoder, sigma3
from fastcore.pack import unpack8_fast, pack8_fast
from pathlib import Path
WORK=Path('../exp_opt98/work'); RES=Path('../exp_opt98/results')
def enum_mags(k):
    target=8*k
    out=[]
    def rec(pos,rem,cur):
        if pos==8:
            if rem==0: out.append(tuple(cur))
            return
        for u in range(0,int(rem**0.5)+1):
            if u*u>rem: break
            cur.append(u); rec(pos+1,rem-u*u,cur); cur.pop()
    rec(0,target,[])
    return out
def build_shell(k):
    mags=enum_mags(k)
    half=[]; integ={}
    for u in mags:
        if all(x%2==1 for x in u): half.append(u)
        elif all(x%2==0 for x in u):
            nnz=sum(1 for x in u if x>0)
            integ.setdefault(nnz,[]).append(u)
        else:
            pass  # mixed parity: not an E8 lattice point, excluded
    half.sort(); 
    for nnz in integ: integ[nnz].sort()
    return half,integ
def pack_u32(u):
    v=0
    for j,x in enumerate(u): v|=int(x)<<(4*j)
    return v
def main():
    t00=time.path if False else time.time()
    lf=open(RES/'abs_lut98.jsonl','a')
    shells={}
    total_entries=0
    for k in range(10):
        half,integ=build_shell(k)
        Nk=240*sigma3(k) if k>0 else 1
        tot=128*len(half)+sum((1<<nnz)*len(v) for nnz,v in integ.items())
        assert tot==Nk,(k,tot,Nk)
        # ordered entries: half first (128 each), then integer by nnz desc
        entries=[]
        for u in half: entries.append(('half',u))
        for nnz in sorted(integ.keys(),reverse=True):
            for u in integ[nnz]: entries.append((f'int{nnz}',u))
        shells[k]=dict(half=half,integ=integ,entries=entries)
        total_entries+=len(entries)
        lf.write(json.dumps(dict(kind='shell',k=k,H=len(half),I={str(n):len(v) for n,v in integ.items()},Nk=int(Nk),entries=len(entries)))+chr(10)); lf.flush()
        print(f'k={k} H={len(half)} I={ {n:len(v) for n,v in integ.items()} } total_points={tot} OK',flush=True)
    print('total magnitude entries k<=9:',total_entries,'bytes:',total_entries*4)
    # hit rates from L1 ks distribution (v95 ckpt)
    ckpt=torch.load('../exp_opt95/work/welq_sphere_v95.pt',weights_only=False,map_location='cpu')
    coder=LeaderCoder(32)
    reenc={}
    for proj,g in [('q','self_attn'),('k','self_attn'),('v','self_attn'),('o','self_attn'),('gate','mlp'),('up','mlp'),('down','mlp')]:
        key=f'model.layers.1.{g}.{proj}_proj'
        pu=ckpt['matrices'][key]['packed_u64']
        hi=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw,k=unpack8_fast(hi,lo)
        for kk_ in (7,8,9):
            pass
        frac={kk_:float((k<=kk_).mean()) for kk_ in (7,8,9)}
        lf.write(json.dumps(dict(kind='hitrate',key=key,**{f'frac_k_le{kk_}':frac[kk_] for kk_ in (7,8,9)}))+chr(10)); lf.flush()
        print(key,'hit<=7 %.4f <=8 %.4f <=9 %.4f'%(frac[7],frac[8],frac[9]),flush=True)
        if proj in ('q','k','gate','down'):
            V=coder.decode(k.reshape(-1),rw.reshape(-1))
            reenc[key]=(k,rw,V,pu)
    lf.close()
    # lossless re-encode for the 4 bench shapes
    lf=open(RES/'abs_lut98_verify.jsonl','a')
    for key,(k,rw,V,pu) in reenc.items():
        coords=np.round(V*2).astype(int)  # signed 2v
        _acc=np.zeros(rw.size,dtype=np.int64)
        assert np.allclose(V*2,coords)
        new_ranks=np.zeros_like(rw)
        # per-shell maps
        for kk_ in range(10):
            sel=np.where(k.reshape(-1)==kk_)[0]
            if len(sel)==0: continue
            sh=shells[kk_]
            # build lookup dicts
            half_index={u:i for i,u in enumerate(sh['half'])}
            int_index={nnz:{u:i for i,u in enumerate(sh['integ'].get(nnz,[]))} for nnz in sh['integ']}
            # sub offsets: half block size 128*Hk, then int blocks by nnz desc
            offs={}; off=128*len(sh['half'])
            for nnz in sorted(sh['integ'].keys(),reverse=True):
                offs[nnz]=off; off+=(1<<nnz)*len(sh['integ'][nnz])
            sub=coords[sel]
            u=np.abs(sub)
            is_half=np.all(u%2==1,axis=1)
            ranks_new=np.zeros(len(sel),dtype=np.int64)
            # half-int part
            idxh=np.where(is_half)[0]
            for j in idxh:
                ut=tuple(u[j].tolist())
                mi=half_index[ut]
                signs=(sub[j]<0).astype(int)
                s7=int(signs[:7].sum()%2) ^ ((sum(ut)>>1)&1)
                assert signs[7]==s7,(key,kk_,ut,signs.tolist())
                srank=int(sum(int(signs[t])<<t for t in range(7)))
                ranks_new[j]=mi*128+srank
            idxi=np.where(~is_half)[0]
            for j in idxi:
                ut=tuple(u[j].tolist())
                nnz=int((u[j]>0).sum())
                mi=int_index[nnz][ut]
                nzpos=np.where(u[j]>0)[0]
                smask=0
                for bi,pos in enumerate(nzpos):
                    if sub[j][pos]<0: smask|=(1<<bi)
                ranks_new[j]=offs[nnz]+mi*(1<<nnz)+smask
            # assign flat
            flat=new_ranks.reshape(-1)
            # ranks_new computed in sel order -> place back
            tmp=np.zeros_like(rw.reshape(-1)); tmp[sel]=ranks_new
            # merge into new_ranks flat only for this shell (others zero) - accumulate via global array
            _acc[sel]=ranks_new
        new_flat=_acc.copy(); del _acc
        new_ranks=new_flat.reshape(rw.shape)
        # repack groups
        hi2,lo2=pack8_fast(new_ranks.reshape(-1,8),k.reshape(-1,8))
        hi0=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        # decode new ranks via sign-factored decoder (python) -> coords compare
        new_coords=np.zeros_like(coords)
        flat_k=k.reshape(-1); flat_nr=new_ranks.reshape(-1)
        for kk_ in range(10):
            sel=np.where(flat_k==kk_)[0]
            if len(sel)==0: continue
            sh=shells[kk_]
            offs={}; off=128*len(sh['half'])
            for nnz in sorted(sh['integ'].keys(),reverse=True):
                offs[nnz]=off; off+=(1<<nnz)*len(sh['integ'][nnz])
            total_half=128*len(sh['half'])
            for j in sel:
                r=int(flat_nr[j])
                if r<total_half:
                    mi=u_r=r//128; srank=r%128
                    ut=sh['half'][mi]
                    signs=[(srank>>t)&1 for t in range(7)]
                    s7=int(sum(signs)%2) ^ ((sum(ut)>>1)&1)
                    signs.append(s7)
                else:
                    rr=r-total_half
                    for nnz in sorted(sh['integ'].keys(),reverse=True):
                        blk=(1<<nnz)*len(sh['integ'][nnz])
                        if rr<blk:
                            mi=rr//(1<<nnz); smask=rr%(1<<nnz)
                            ut=sh['integ'][nnz][mi]
                            signs=[0]*8; bi=0
                            for pos in range(8):
                                if ut[pos]>0: signs[pos]=(smask>>bi)&1; bi+=1
                            break
                        rr-=blk
                new_coords[j]=[(-ut[t] if signs[t] else ut[t]) for t in range(8)]
        md=int(np.abs(new_coords-coords).max())
        # for k>=10 codes: new decoder falls back to leader ranks (unchanged in re-encode? we only re-ranked k<=9; k>=10 ranks untouched in new_ranks? _acc only filled k<=9 shells; k>=10 entries remain 0 -> restrict compare to k<=9 subset + note)
        mask9=(flat_k<=9)
        md9=int(np.abs(new_coords[mask9]-coords[mask9]).max()) if mask9.any() else 0
        rec=dict(kind='reencode',key=key,maxdiff_kle9=md9,frac_k_le9=float(mask9.mean()),packed_differs=bool((hi2!=hi0).any() or (lo2!=lo0).any()))
        lf.write(json.dumps(rec)+chr(10)); lf.flush(); print(rec,flush=True)
        assert md9==0
        reenc[key]=(k,new_ranks,pu.shape)
    lf.close()
    # save ABS_LUT + reencoded packed for bench shapes (k<=9 shells only in LUT; full re-encode for bench uses new ranks everywhere with k>=10 ranks unchanged from original rw)
    lut_entries=[]
    lut_off=[0]
    for kk_ in range(10):
        sh=shells[kk_]
        for typ,u in sh['entries']: lut_entries.append(pack_u32(u))
        lut_off.append(len(lut_entries))
    lut=np.array(lut_entries,dtype=np.uint64)
    save={'lut':lut,'lut_off':np.array(lut_off)}
    for key,(k,new_ranks,shape_) in reenc.items():
        # full new ranks: k<=9 from sign-factored, k>=10 = original rw (leader fallback unchanged)
        pu=ckpt['matrices'][key]['packed_u64']
        hi0=pu[...,0].numpy().astype(np.uint64).reshape(-1); lo0=pu[...,1].numpy().astype(np.uint64).reshape(-1)
        rw0,k0=unpack8_fast(hi0,lo0)
        full=new_ranks.copy()
        m10=(k0.reshape(-1)>9)
        full.reshape(-1)[m10]=rw0.reshape(-1)[m10]
        hi2,lo2=pack8_fast(full.reshape(-1,8),k0.reshape(-1,8))
        M,N=int(ckpt['matrices'][key]['packed_u64'].shape[0]),int(ckpt['matrices'][key]['packed_u64'].shape[1]*64)
        save[key]=dict(packed_u64=torch.stack([torch.from_numpy(hi2.copy()).reshape(M,N//64),torch.from_numpy(lo2.copy()).reshape(M,N//64)],dim=-1),su=ckpt['matrices'][key]['su'],sv=ckpt['matrices'][key]['sv'])
    torch.save(save,str(WORK/'abs_lut98.pt'))
    # hit rates summary rows already in jsonl; print sizes
    for kk_ in (7,8,9):
        n=sum(len(shells[k]['entries']) for k in range(kk_+1))
        print(f'k<={kk_}: entries {n} bytes {n*4} KB {n*4/1024:.1f}')
    print('ABS_LUT98 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
