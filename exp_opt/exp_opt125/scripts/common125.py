"""exp125 shared paths, codecs, allocations and quantizers (TB_circ fast recipes)."""
from __future__ import annotations
import sys, os, json, time, math, gc, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
import numpy as np, torch
EXP = ROOT/'exp_opt/exp_opt125'; WORK = EXP/'work'; RES = EXP/'results'
BD = '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/extbuild_viterbi125'
V121 = ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
V123 = ROOT/'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123'
V118 = ROOT/'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
V125 = WORK/'welq_qwen4_35b_16gb_v125'
ENG_V2_FULL = ROOT/'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin'
COMPACT_FULL_V2 = ROOT/'exp_opt/exp_opt124/work/compact_full_v2'
COMPACT_SMOKE_V2 = ROOT/'exp_opt/exp_opt124/work/compact_smoke_v2'
NGRAM_CAL = ROOT/'exp_opt/exp_opt120/work/ngram_cal_long'
NGRAM_CAL_V2 = WORK/'ngram_cal_long_v2'
P2_GAMMAS = (0.35, 0.06)
P4_GAMMAS = (0.45, 0.20, 0.08, 0.03)
QUNIT = 98304
DEV = 'cuda:0'

def log(rec, path=None):
    line = json.dumps(rec, sort_keys=True)
    print(line, flush=True)
    if path is not None:
        with open(path, 'a') as f: f.write(line + '\n')

def make_codecs125(device=DEV):
    from welq.quant.codec import Col256Codec
    return {
        2.0: Col256Codec(2.0, 10, n_lut=128, device=device, build_dir=BD, tb_mode=2),
        2.5: Col256Codec(2.5, 9, n_lut=1024, device=device, build_dir=BD, tb_mode=2),
        3.0: Col256Codec(3.0, 8, n_lut=1024, device=device, build_dir=BD, tb_mode=2),
        2.75: Col256Codec(2.75, 10, n_lut=1024, device=device, build_dir=BD, tb_mode=2),
    }

def make_spine_codec(device=DEV):
    from welq.quant.codec import Col256Codec
    return Col256Codec(4.0, 8, n_lut=1024, device=device, build_dir=BD, tb_mode=2)

def pair_bytes_rate(rate, codecs):
    codec=codecs[round(float(rate),2)]
    tot=0
    for M,N in ((1024,2048),(2048,512)):
        nt=M//256; nc=N//8
        if codec.k1>0:
            pb=nt*nc*32*int(codec.c['lane_words'])*2
        else:
            pb=nt*nc*32*int(codec.k)*4
        tot += pb + (M+N)*2 + 4
    return int(tot)

def allocate_rates125(policy, U, scores, codecs):
    order_hi=sorted(range(256),key=lambda e:(float(scores[e]),-e),reverse=True)
    order_lo=list(reversed(order_hi))
    U=int(U)
    if policy in ('F1_Floor25','F1_Floor25_TB'):
        assert U>=256,(policy,U)
        rates=[2.5]*256
        extra=min(256,U-256)
        for e in order_hi[:extra]: rates[e]=3.0
        counts={'2.0':0,'2.5':256-extra,'3.0':extra}
        units=256+extra
    elif policy in ('F3_Floor25_275','F1_Floor25_TB_275','F3_Floor25_275_TB'):
        assert U>=256,(policy,U)
        rates=[2.5]*256
        extra_units=min(128,U-256)
        n275=min(256,2*extra_units)
        for e in order_hi[:n275]: rates[e]=2.75
        counts={'2.0':0,'2.5':256-n275,'2.75':n275,'3.0':0}
        units=256+extra_units
    elif policy in ('F2_A2_Mix','F2_A2_Mix_TB'):
        n20=min(51,256)
        n30=U-256+n20
        if n30<0:
            n30=0; n20=min(256,256-U)
        assert 0<=n30<=256-n20,(policy,U,n20,n30)
        rates=[2.5]*256
        for e in order_lo[:n20]: rates[e]=2.0
        for e in order_hi[:n30]:
            assert rates[e]!=2.0
            rates[e]=3.0
        counts={'2.0':n20,'2.5':256-n20-n30,'3.0':n30}
        units=counts['2.5']+2*counts['3.0']
    else:
        raise ValueError(policy)
    assert units==U,(policy,U,units,counts)
    return [float(x) for x in rates], counts, units

def expected_expert_bytes(rates, codecs):
    tot=0
    for r in sorted(set(round(float(x),2) for x in rates)):
        cnt=sum(1 for x in rates if abs(float(x)-r)<1e-9)
        tot += cnt*pair_bytes_rate(r,codecs)
    return int(tot)

@torch.no_grad()
def quantize_experts125(L, Wgu, Wdn, rates, Hgu, Hdn, counts_t, Hin_seq, gdiag,
                        codecs, dev=DEV, gammas=P2_GAMMAS, n_prior=2048.0, batch=32, log_every=False):
    from quant121 import gateup_H_eff, down_H_eff
    from welq.quant.moe_quant import quantize_welq_batch
    out={'gateup':{},'down':{}}
    rms_all=[]; wall_q=0.0; recs=[]; diags=[]
    for rate in sorted(set(round(float(x),2) for x in rates)):
        sub=[e for e in range(256) if abs(rates[e]-rate)<1e-9]
        if not sub: continue
        codec=codecs[rate]
        for direction in ('gateup','down'):
            M,N=(1024,2048) if direction=='gateup' else (2048,512)
            blk=2048 if direction=='gateup' else 512
            pk_l=[]; su_l=[]; sv_l=[]; de_l=[]
            for b0 in range(0,len(sub),batch):
                ids=sub[b0:b0+batch]; E=len(ids)
                if direction=='gateup':
                    Heff=gateup_H_eff(Hgu,ids,counts_t,Hin_seq,dev,n_prior=n_prior).contiguous()
                    Wb=Wgu[ids].to(device=dev,dtype=torch.float32)
                else:
                    Heff=down_H_eff(Hdn,ids,counts_t,gdiag,dev).contiguous()
                    Wb=Wdn[ids].to(device=dev,dtype=torch.float32)
                t1=time.time()
                r=quantize_welq_batch(Wb,Heff,bpw=rate,n_lut=int(codec.n_lut),codec=codec,
                                      blk=blk,blk_out=128,mult=1.04,p_bal=1.0,su_mode='blend05',
                                      gammas=tuple(gammas))
                st=r['stats']; assert st['bit_error_max']==0.0
                ws=time.time()-t1; wall_q+=ws
                pk_l.append(torch.from_numpy(np.ascontiguousarray(r['packed'])).contiguous())
                su_l.append(r['su'].contiguous().cpu()); sv_l.append(r['sv'].contiguous().cpu())
                de_l.append(torch.tensor(st['Delta'],dtype=torch.float32))
                rms_all.extend([float(x) for x in st['rms']])
                nrh=st.get('norm_ratio_h',[1.0]*E)
                for j,eid in enumerate(ids):
                    diags.append(dict(layer=int(L),direction=direction,rate=float(rate),expert=int(eid),
                                      rms=float(st['rms'][j]),norm_ratio_h=float(nrh[j]),
                                      Delta=float(st['Delta'][j]),maxd=float(st['maxd'][j])))
                recs.append(dict(kind='expert125',layer=int(L),direction=direction,rate=float(rate),
                                 n_experts=E,stored_bytes=int(st['stored_bytes'])+4*E,
                                 bit_error_max=0.0,wall_s=round(ws,2),gammas=list(gammas)))
                if log_every:
                    print(f'  expert125 L{L} {direction} rate{rate} {b0+E}/{len(sub)} wall={ws:.1f}s',flush=True)
                del Heff,Wb,r; gc.collect(); torch.cuda.empty_cache()
            if not pk_l: continue
            out[direction][str(rate)]={
                'expert_ids':list(sub),'packed':torch.cat(pk_l,dim=0).contiguous(),
                'su':torch.cat(su_l,dim=0).contiguous(),'sv':torch.cat(sv_l,dim=0).contiguous(),
                'Delta':torch.cat(de_l,dim=0).contiguous(),
                'k':int(codec.k0),'k_alt':int(codec.k1),'L':int(codec.L),'n_lut':int(codec.n_lut),
                'bpw':float(rate),'M':int(M),'N':int(N),'tb_mode':2,'v2':True,
                'gammas':list(gammas)}
            del pk_l,su_l,sv_l,de_l
            gc.collect(); torch.cuda.empty_cache()
    return out, rms_all, wall_q, recs, diags

@torch.no_grad()
def quantize_spine125(L, layer_type, keys, dense_seq, base_tensors, codec4, gammas):
    from welq.quant.spine import SPINE_DENSE_MAP
    from welq.quant.moe_quant import quantize_welq_batch, choose_blk
    from welq.codebooks.col256 import rate_n_lut
    from packed118 import to_packed_tensor, tensor_nbytes, quantize_int8_rows_packed
    entries={}; rms_all=[]; wall_tot=0.0; recs=[]
    for rel in keys['welq']:
        fam,hkey=SPINE_DENSE_MAP[rel]
        W=base_tensors[rel]
        H=dense_seq[hkey].float().clone()
        d=H.diagonal().mean().clamp_min(1e-12)
        Hn=(H + 1e-6*d*torch.eye(H.shape[0],dtype=torch.float32,device=H.device)).contiguous()
        t1=time.time()
        r=quantize_welq_batch(W.float()[None].to(Hn.device),Hn[None],bpw=4.0,
                              n_lut=int(codec4.n_lut),codec=codec4,blk=choose_blk(W.shape[1]),blk_out=128,
                              mult=1.04,p_bal=1.0,su_mode='blend05',gammas=tuple(gammas))
        st=r['stats']; assert st['bit_error_max']==0.0
        ws=time.time()-t1; wall_tot+=ws
        M,N=int(W.shape[0]),int(W.shape[1])
        e={'kind':'welq','packed':to_packed_tensor(r['packed']),'su':r['su'].contiguous().cpu(),
           'sv':r['sv'].contiguous().cpu(),'Delta':torch.tensor(st['Delta'],dtype=torch.float32),
           'M':M,'N':N,'k':int(codec4.k0),'k_alt':int(codec4.k1),'L':int(codec4.L),
           'n_lut':int(codec4.n_lut),'bpw':4.0,'shape':list(W.shape),'tb_mode':2,'v2':True,
           'gammas':list(gammas)}
        nb=sum(tensor_nbytes(e[f]) for f in ('packed','su','sv','Delta'))
        assert nb==int(st['stored_bytes'])+4,(nb,st['stored_bytes'])
        entries[rel]=e
        rms_all.extend([float(x) for x in st['rms']])
        recs.append(dict(kind='spine125',layer=int(L),key=rel,family=fam,codec='welq_col256_tb',
                         bpw=4.0,stored_bytes=nb,rms=float(st['rms'][0]),bit_error_max=0.0,
                         wall_s=round(ws,2),L=int(codec4.L),gammas=list(gammas)))
        del r,H,Hn; gc.collect(); torch.cuda.empty_cache()
    for rel in keys['int8']:
        W=base_tensors[rel]
        t1=time.time()
        qi,s16,deq,rec=quantize_int8_rows_packed(W)
        entries[rel]={'kind':'int8','q':qi.contiguous(),'scale':s16.contiguous(),
                      'M':int(W.shape[0]),'N':int(W.shape[1]),'shape':list(W.shape)}
        nb=tensor_nbytes(qi)+tensor_nbytes(s16)
        assert nb==rec['stored_bytes']
        rms_all.append(float(rec['rms'])); wall_tot+=time.time()-t1
        recs.append(dict(kind='spine125',layer=int(L),key=rel,family='QSA_indexer',codec='int8_row',
                         bpw=8.0,stored_bytes=nb,rms=float(rec['rms']),bit_error_max=0.0,
                         wall_s=round(time.time()-t1,3)))
    for rel in keys['raw']:
        t=base_tensors[rel]
        entries[rel]={'kind':'raw','tensor':t.contiguous().cpu()}
    return entries,rms_all,round(wall_tot,2),recs

class CalLongNgramV2(torch.nn.Module):
    """Compact cal_long n-gram lookup using decoded WELQ-Engram-v2 bf16 rows."""
    def __init__(self, table_path=None, uniq_path=None, device='cuda:0', dtype=torch.bfloat16):
        super().__init__()
        self.device=torch.device(device); self.dtype=dtype
        self.weight=torch.empty(0,dtype=torch.float16)
        self.uniq=np.load(str(uniq_path or (NGRAM_CAL/'uniq.npy')))
        self.table=np.load(str(table_path or (NGRAM_CAL_V2/'table.npy')),mmap_mode='r')
        self.out_device=self.device
    def forward(self,ngram_ids):
        shp=tuple(ngram_ids.shape)
        flat=ngram_ids.reshape(-1).cpu().numpy()
        idx=np.searchsorted(self.uniq,flat)
        assert int(idx.max())<len(self.uniq)
        assert np.array_equal(self.uniq[idx],flat),'v2 ngram id missing'
        rows=np.asarray(self.table[idx])
        t=torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*shp,128)
