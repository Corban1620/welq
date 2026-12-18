"""exp124 Step3: verify every candidate L25 packed file (stored bytes/budget,
bit_error==0, pack/unpack repack equality, decode-vs-torch maxdiff==0.0)."""
from __future__ import annotations
import sys, os, json, time, gc, argparse
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from welq.codebooks.col256 import (packed_to_words, packed_to_words_frac, words_to_packed,
                                   words_to_packed_frac, decode_torch_general)
from welq.quant.codec import Col256Codec
EXP=ROOT/'exp_opt/exp_opt124'; RES=EXP/'results'; WORK=EXP/'work'
VB='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt124_work/extbuild_viterbi124'
DEV='cuda:0'
_C={}
def codec_for(bpw,L,n_lut,k0,k1):
    key=(round(float(bpw),2),int(L),int(n_lut),int(k0),int(k1))
    if key not in _C:
        _C[key]=Col256Codec(bpw,L,n_lut=n_lut,device=DEV,build_dir=VB,tb_mode=2)
        assert _C[key].k0==k0 and _C[key].k1==k1,(key,_C[key].k0,_C[key].k1)
    return _C[key]
def tb(t): return int(t.numel()*t.element_size())
def storage_bytes(ld):
    tot=0; sp=0; ex=0
    for rel,e in ld['tensors'].items():
        k=e['kind']; b=0
        if k=='raw': b=tb(e['tensor'])
        elif k=='int8': b=tb(e['q'])+tb(e['scale'])
        elif k=='welq':
            for f in ('packed','su','sv','Delta'): b+=tb(e[f])
        else: raise ValueError(k)
        sp+=b
    for direction in ('gateup','down'):
        for grp in ld['experts'][direction].values():
            for f in ('packed','su','sv','Delta'): ex+=tb(grp[f])
    return int(sp+ex),int(sp),int(ex)
@torch.no_grad()
def check_tile_group(packed, E, nt, N, k0, k1, L, n_lut, bpw, label, chunk_e=None):
    """Verify all tiles of a packed group [E,nt,N/8,32,K] (dense: E=1)."""
    codec=codec_for(bpw,L,n_lut,k0,k1)
    emit_t=torch.from_numpy(np.asarray(codec.emit,dtype=np.float32)).to(DEV)
    nc=int(packed.shape[2]); lane=int(packed.shape[-1])
    assert packed.shape[0]==E and packed.shape[1]==nt,(label,tuple(packed.shape),E,nt)
    E_chunk=int(chunk_e or E)
    max_berr=0.0; max_torchdiff=0.0; repack_ok=True; n_tiles=0; n_words=0
    for a in range(0,E,E_chunk):
        b=min(E,a+E_chunk); Ee=b-a
        pk=np.ascontiguousarray(packed[a:b].cpu().numpy())
        if k1>0:
            pk=pk.astype(np.uint16)
            assert lane==(2*(k0+k1)*8+15)//16,(label,lane,k0,k1)
            words=packed_to_words_frac(pk,Ee*nt,N,k0,k1)
            rep=words_to_packed_frac(words,Ee*nt,N,k0,k1).reshape(Ee,nt,nc,32,lane)
        else:
            pk=pk.astype(np.uint32)
            assert lane==k0,(label,lane,k0)
            words=packed_to_words(pk,Ee*nt,N,k0)
            rep=words_to_packed(words,Ee*nt,N,k0).reshape(Ee,nt,nc,32,lane)
        if not np.array_equal(rep.astype(pk.dtype,copy=False),pk):
            repack_ok=False
        NW=words.shape[-1]
        # [Ee*nt, N] tiles -> flat tiles
        wf=torch.from_numpy(np.ascontiguousarray(words.reshape(-1,NW)).view(np.int64)).to(DEV)
        P=codec.decode_words(wf,tb_mode=2)  # kernel decode (tb_circ)
        Pt=decode_torch_general(wf,emit_t,codec.k0,codec.k1,codec.L,T=codec.T,tb_mode=2)
        td=float((P-Pt).abs().max())
        if td>max_torchdiff: max_torchdiff=td
        # lattice membership: re-encode decoded points, decode again -> bit_error
        P2,w2=codec.encode_points(P)
        be=float((P2-P).abs().max())
        if be>max_berr: max_berr=be
        # also word-level roundtrip repack equality for re-encoded words
        n_tiles+=int(wf.shape[0]); n_words+=int(wf.numel())
        del wf,P,Pt,P2,w2,words,rep,pk
        torch.cuda.empty_cache()
        if E>E_chunk: gc.collect()
    return dict(n_tiles=n_tiles,n_words=n_words,bit_error_max=max_berr,decode_torch_maxdiff=max_torchdiff,repack_equal=repack_ok)
@torch.no_grad()
def verify_file(budget,tag,path):
    t0=time.time(); ld=torch.load(str(path),map_location='cpu',weights_only=False)
    assert ld.get('format')=='welq_v2_l25_124',ld.get('format')
    assert int(ld['layer'])==25 and ld['type']=='GDN'
    meta=ld['meta']; budget_bytes=int(meta['mia_l25_bytes']); stored=int(meta['stored_bytes'])
    calc,calc_sp,calc_ex=storage_bytes(ld)
    assert calc==stored,(budget,tag,calc,stored)
    assert calc_sp==int(meta['spine_bytes']),(budget,tag,calc_sp,meta['spine_bytes'])
    assert calc_ex==int(meta['expert_bytes']),(budget,tag,calc_ex,meta['expert_bytes'])
    assert stored<=budget_bytes,(budget,tag,stored,budget_bytes)
    max_be=0.0; max_td=0.0; all_repack=True; total_tiles=0; groups=0
    # dense welq tensors
    nd=0
    for rel,e in ld['tensors'].items():
        if e['kind']!='welq': continue
        assert e.get('v2') and int(e.get('tb_mode',-1))==2,(rel,e.get('v2'),e.get('tb_mode'))
        k0=int(e['k']); k1=int(e.get('k_alt',e.get('k_alt',0)) or 0); L=int(e['L']); n_lut=int(e['n_lut']); bpw=float(e['bpw'])
        M=int(e['M']); N=int(e['N']); assert M%256==0
        r=check_tile_group(e['packed'],1,M//256,N,k0,k1,L,n_lut,bpw,rel,chunk_e=1)
        max_be=max(max_be,r['bit_error_max']); max_td=max(max_td,r['decode_torch_maxdiff']); all_repack &= r['repack_equal']
        total_tiles+=r['n_tiles']; groups+=1; nd+=1
        print('  dense',rel,tuple(e['packed'].shape),'be',r['bit_error_max'],'td',r['decode_torch_maxdiff'],'repack',r['repack_equal'],flush=True)
        del r; gc.collect(); torch.cuda.empty_cache()
    # expert groups
    ng=0
    for direction in ('gateup','down'):
        rates=sorted(ld['experts'][direction].keys())
        for rate in rates:
            grp=ld['experts'][direction][rate]
            assert grp.get('v2') and int(grp.get('tb_mode',-1))==2,(direction,rate)
            ids=list(grp['expert_ids']); E=len(ids)
            M=int(grp['M']); N=int(grp['N']); k0=int(grp['k']); k1=int(grp.get('k_alt',0) or 0)
            L=int(grp['L']); n_lut=int(grp['n_lut']); bpw=float(grp.get('bpw',rate))
            assert abs(bpw-float(rate))<1e-9,(direction,rate,bpw)
            r=check_tile_group(grp['packed'],E,M//256,N,k0,k1,L,n_lut,bpw,f'{direction}:{rate}',chunk_e=8)
            max_be=max(max_be,r['bit_error_max']); max_td=max(max_td,r['decode_torch_maxdiff']); all_repack &= r['repack_equal']
            total_tiles+=r['n_tiles']; groups+=1; ng+=1
            print('  expert',direction,rate,'E',E,'k',k0,k1,'L',L,'be',r['bit_error_max'],'td',r['decode_torch_maxdiff'],'repack',r['repack_equal'],flush=True)
            del r; gc.collect(); torch.cuda.empty_cache()
    rec=dict(kind='l25_bitcheck124',budget=int(budget),tag=tag,cand_file=str(path),
             stored_bytes=stored,budget_bytes=budget_bytes,slack=budget_bytes-stored,
             spine_bytes=calc_sp,expert_bytes=calc_ex,
             n_dense_welq=nd,n_expert_groups=ng,n_groups=groups,n_tiles_checked=int(total_tiles),
             bit_error=float(max_be),bit_error_max=float(max_be),
             repack_equal=bool(all_repack),decode_torch_maxdiff=float(max_td),
             wall_s=round(time.time()-t0,2))
    assert max_be==0.0,(budget,tag,max_be)
    assert max_td==0.0,(budget,tag,max_td)
    assert all_repack,(budget,tag,'repack')
    del ld; gc.collect(); torch.cuda.empty_cache()
    return rec
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(RES/'step3_l25_bitcheck124.jsonl')); args=ap.parse_args()
    out=open(args.out,'w'); t0=time.time()
    for budget in (12,16):
        for tag in ('CodecOnly','FineMix'):
            p=WORK/f'cand_{budget}_{tag}.pt'; assert p.exists(),p
            print('VERIFY',budget,tag,flush=True)
            rec=verify_file(budget,tag,p)
            out.write(json.dumps(rec,sort_keys=True)+'\n'); out.flush()
            print('VERIFIED',json.dumps(rec,sort_keys=True),flush=True)
    out.close(); print('BITCHECK124 DONE wall_s',round(time.time()-t0,1),flush=True)
if __name__=='__main__': main()
