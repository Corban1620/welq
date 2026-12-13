"""exp73 Part 4: native WELQ packed format for Layer 1 (no EXL3 format, no kernels).
Captures fp32 H_cal for L1's 7 matrices, quantizes with the production iter0 pipeline
while capturing packed components (indices/su2/sv2/Dc/signs), saves work/welq_pack_L1.pt,
reloads purely from file, decodes, and compares vs (a) dense iter0 output of the same run
and (b) model_v73 BF16 imprint. Computes exact payload bytes/bpw and 252-matrix extrapolation."""
import sys,os,json,math,time,gc,torch
sys.path[:0]=['../exp_opt73/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8, diag60 as D60, incoh as I
from diag73 import build_windows, get_w, SRC, DEV
from cslq import quantize as CQ
from cslq import e8p
from welq4_engine import refit_gpu
from convert_welq_adaptive import block_rms
from pathlib import Path
WORK=Path('../exp_opt73/work'); RES=Path('../exp_opt73/results'); V73=Path('../exp_opt73/work/model_v73')
L1=[f'model.layers.1.{s}.{k}' for s,k in [('self_attn','q_proj'),('self_attn','k_proj'),('self_attn','v_proj'),('self_attn','o_proj'),('mlp','gate_proj'),('mlp','up_proj'),('mlp','down_proj')]]

@torch.no_grad()
def regularize_full(Wf):
    """Copy of incoh.regularize_sign that also returns g (asserted identical in main)."""
    x=Wf.float(); k,n=x.shape
    din=I.signs(k); dout=I.signs(n)
    x=x*dout[None,:]
    sv=(block_rms(x,0)/block_rms(x,0).mean()).clamp_min(1e-6)
    x=x/sv
    x=CQ.preapply_had(x,1)
    x=x*din[:,None]
    su=block_rms(x,1).clamp_min(1e-6)
    x=x/su
    x=CQ.preapply_had(x,0)
    g=e8p.e8p_g_scale(x,1.018)
    return (x/g).contiguous(), su, sv, din, dout, g

@torch.no_grad()
def quantize_components(Wt,H,C):
    """Production iter0 (diag60.quantize_incoh_mode) replicated, returning packed components."""
    Wf=Wt.float().to(DEV); Hf=H.float().to(DEV); Hf=(Hf+Hf.T)/2
    x,su,sv,din,dout=I.regularize_sign(Wf)
    Hs=CQ.rotate_hessian(Hf,su)
    A=CQ.preapply_had(Hs,0); A=A*din[:,None]; A=CQ.preapply_had(A,0)
    A=CQ.preapply_had(A,1); A=A*din[None,:]; A=CQ.preapply_had(A,1)
    Hs=(A+A.T)/2
    base=max(float(Hs.diag().mean()),1e-2); eye=torch.eye(Hs.shape[0],device=DEV)
    L=None; used=None
    for mult in (0.025,0.1,0.5,2.0):
        try: L=CQ.block_ldl(Hs+eye*(mult*base),16); used=mult; break
        except Exception: pass
    srch=S8.make_search(C); kk,nn=x.shape
    idx=torch.zeros((kk,nn//8),dtype=torch.int64,device=DEV); q=torch.zeros_like(x)
    for i0 in range(kk//16-1,-1,-1):
        rows=x[i0*16:(i0+1)*16]
        if i0+1<kk//16:
            err=x[(i0+1)*16:]-q[(i0+1)*16:]
            rows=rows+L[(i0+1)*16:,i0*16:(i0+1)*16].T@err
        g8=rows.reshape(-1,8)
        ii=S8.nearest8(g8,C,srch).reshape(16,nn//8)
        idx[i0*16:(i0+1)*16]=ii
        q[i0*16:(i0+1)*16]=C[ii.reshape(-1)].float().reshape(16,nn)
    y=CQ.preapply_had(q,0); y=y*su; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*sv.to(DEV); y=y*dout[None,:]
    Hd=Hf+eye*0.025*Hf.diag().mean()
    y,su2,sv2=refit_gpu(Wf,y,Hd,su.view(kk,1),sv.view(1,nn).to(DEV),damping=0.025)
    comp=dict(indices=idx.cpu().to(torch.uint16),su=su.cpu(),sv=sv.cpu(),su2=su2.view(-1).cpu(),sv2=sv2.view(-1).cpu(),
              din=din.cpu(),dout=dout.cpu(),mult_used=used,base=base)
    return y.cpu(),comp

@torch.no_grad()
def decode_packed(Cc,comp,Dc):
    idx=comp['indices'].long().to(DEV); Cc=Cc.to(DEV); kk,nn8=idx.shape; nn=nn8*8
    q=Cc.float()[idx.reshape(-1)].reshape(kk,nn)
    din=comp['din'].float().to(DEV); dout=comp['dout'].float().to(DEV)
    y=CQ.preapply_had(q,0); y=y*comp['su2'].float().to(DEV)[:,None]; y=y*din[:,None]
    y=CQ.preapply_had(y,1); y=y*comp['sv2'].float().to(DEV)[None,:]; y=y*dout[None,:]
    if Dc is not None: y=y/Dc.float().to(DEV)[:,None]
    return y.cpu()

def pack_bits(s):
    b=(s>0).to(torch.uint8)
    return torch.from_numpy(__import__('numpy').packbits(b.numpy()).copy())
def unpack_bits(pb,n):
    import numpy as np
    return torch.from_numpy(np.unpackbits(pb.numpy())[:n].astype('float32')*2-1)

def capture_L1(cal):
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(str(SRC),dtype=torch.bfloat16,device_map='auto',low_cpu_mem_usage=True); m.eval()
    grams={}
    def mk(k):
        def hook(mod,inp,out):
            x=inp[0].detach()
            if x.ndim==3: x=x[0]
            g=(x.float().T@x.float()).cpu()
            grams[k]=g if k not in grams else grams[k]+g
        return hook
    hs=[]
    for name,mod in m.named_modules():
        if name in L1 and isinstance(mod,torch.nn.Linear): hs.append(mod.register_forward_hook(mk(name)))
    assert len(hs)==7, len(hs)
    for w in cal:
        with torch.inference_mode(): m.model(input_ids=w.to(DEV),use_cache=False)
    for h in hs: h.remove()
    del m; gc.collect(); torch.cuda.empty_cache()
    return {k:((v/(len(cal)*1024)).T.float()) for k,v in grams.items()}

def main():
    t00=time.time()
    # verify regularize_full copy == production (on dummy)
    Wd=torch.randn(256,256,device=DEV)
    a=I.regularize_sign(Wd); b=regularize_full(Wd)
    assert all(torch.equal(x,y) for x,y in zip(a,b[:5])), 'regularize copy mismatch'
    print('regularize copy verified identical; g dummy',float(b[5]),flush=True)
    C=S8.prepare_codebook(DEV)
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    gfile=WORK/'grams_L1_73.pt'
    if gfile.exists(): grams=torch.load(str(gfile),weights_only=False)
    else:
        cal,_=build_windows(); grams=capture_L1(cal)
        grams={k:((v+v.T)/2).float() for k,v in grams.items()}
        torch.save(grams,str(gfile)); print('captured L1 grams %.0fs'%(time.time()-t00),flush=True)
    pack={'codebook':C.cpu().half(),'format':'welq_native_v1','engine_orientation':'rows=input_dim(M), cols=output_dim(N); indices [M,N//8] uint16; su2[M] fp16 (post-refit row scales, incl Dc-folded refit); sv2[N] fp16 (post-refit col scales); Dc[M] fp16|None (pre-scale over input dim, cap15 alpha0.25); din[M]/dout[N] packed uint8 bits (+1=1); g folded into refit scales','matrices':{}}
    report={}
    for key in L1:
        t=time.time(); H=grams[key]; Whf=get_w(SRC,key).float(); Wt=Whf.T.contiguous()
        Hf=H.float().to(DEV); diag=Hf.diagonal().clamp_min(0); med=diag.median().clamp_min(1e-12)
        Dc=((diag/med).clamp_min(1.0)**0.25).clamp(max=15.0)
        Ws=Wt.float().to(DEV)*Dc[:,None]; Hs=Hf/Dc[:,None]/Dc[None,:]
        Wqs,comp=quantize_components(Ws.cpu(),Hs.cpu(),C)
        W0=(Wqs.float().to(DEV)/Dc[:,None]).cpu()
        rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
        guard=False
        if rms0>1.02*base.get(key,9e9) or rms0>0.36:
            W0d,comp2=quantize_components(Wt,H,C); W0=W0d; comp=comp2; Dc=None; guard=True
            rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
        kk,nn=Wt.shape
        entry=dict(indices=comp['indices'],su2=comp['su2'].half(),sv2=comp['sv2'].half(),
                   Dc=(None if Dc is None else Dc.cpu().half()),
                   din_packed=pack_bits(comp['din']),dout_packed=pack_bits(comp['dout']),
                   Bk=kk,Bn=nn,mult_used=comp['mult_used'],guardrail_noDc=guard)
        pack['matrices'][key]=entry
        # decode from in-memory packed (fp16 scales as stored)
        comp_stored=dict(indices=entry['indices'],su2=entry['su2'].float(),sv2=entry['sv2'].float(),
                         din=unpack_bits(entry['din_packed'],kk),dout=unpack_bits(entry['dout_packed'],nn))
        Wdec=decode_packed(C.cpu(),comp_stored,entry['Dc'].float() if entry['Dc'] is not None else None)
        Wimp=get_w(V73,key).float().T.contiguous()  # to engine orientation
        d_iter0=float((Wdec-W0).abs().max()); d_imp=float((Wdec.bfloat16().float()-Wimp).abs().max())
        rms_imp=float(((Wdec.bfloat16().float()-Wimp)**2).mean().sqrt()/Whf.square().mean().sqrt())
        rms0_imp=float(((W0.bfloat16().float()-Wimp)**2).mean().sqrt()/Whf.square().mean().sqrt())
        report[key]=dict(shape_engine=[kk,nn],mult_used=comp['mult_used'],guardrail_noDc=guard,iter0_rms=rms0,
                         packed_vs_iter0_maxd=d_iter0,packed_bf16_vs_imprintv73_maxd=d_imp,
                         packed_bf16_vs_imprintv73_rmsrel=rms_imp,iter0bf16_vs_imprintv73_rmsrel=rms0_imp,
                         sec=round(time.time()-t,1))
        print(key,'%.0fs'%(time.time()-t),'iter0rawrms',round(rms0,4),'packed_vs_iter0_maxd',d_iter0,'vs_imprint_maxd',d_imp,flush=True)
    torch.save(pack,str(WORK/'welq_pack_L1.pt'))
    # reload-from-file verification (pure file decode) on all 7
    pk=torch.load(str(WORK/'welq_pack_L1.pt'),weights_only=False)
    Cc=pk['codebook']
    for key in L1:
        e=pk['matrices'][key]; kk,nn=e['Bk'],e['Bn']
        cs=dict(indices=e['indices'],su2=e['su2'].float(),sv2=e['sv2'].float(),
                din=unpack_bits(e['din_packed'],kk),dout=unpack_bits(e['dout_packed'],nn))
        Wdec=decode_packed(Cc,cs,e['Dc'].float() if e['Dc'] is not None else None)
        Wimp=get_w(V73,key).float().T.contiguous()
        report[key]['file_vs_imprintv73_maxd']=float((Wdec.bfloat16().float()-Wimp).abs().max())
        report[key]['file_vs_imprintv73_rmsrel']=float(((Wdec.bfloat16().float()-Wimp)**2).mean().sqrt()/Wimp.square().mean().sqrt())
    # payload accounting
    def mat_bytes(k,n,dc=True,signs=True,sv=True):
        b=2*k*(n//8)+2*k  # indices + su2
        if sv: b+=2*n
        if dc: b+=2*k
        if signs: b+=(k+7)//8+(n+7)//8
        return b
    L1bytes=sum(mat_bytes(r['shape_engine'][0],r['shape_engine'][1],dc=not r['guardrail_noDc']) for r in report.values())
    recs=[json.loads(l) for l in open('../exp_opt72/results/metrics.jsonl')]
    tot_params=sum(r['shape_engine'][0]*r['shape_engine'][1] for r in recs)
    acct={}
    for name,kw in [('full_spec_Dc_all',dict(dc=True,signs=True,sv=True)),
                    ('full_spec_noDc',dict(dc=False,signs=True,sv=True)),
                    ('signs_seed_derivable',dict(dc=True,signs=False,sv=True)),
                    ('minimal_su_sv_Dc',dict(dc=True,signs=False,sv=True))]:
        tot=sum(mat_bytes(r['shape_engine'][0],r['shape_engine'][1],**kw) for r in recs)+1048576
        acct[name]=dict(bytes=tot,bpw=tot*8/tot_params)
    # seed-derivable signs true cost: one vector per distinct length (seed42), packed bits, shared
    lens=sorted({r['shape_engine'][0] for r in recs}|{r['shape_engine'][1] for r in recs})
    sign_bytes=sum((L+7)//8 for L in lens)
    acct['signs_shared_once_extra']=dict(distinct_lengths=lens,bytes=sign_bytes)
    tot2=sum(mat_bytes(r['shape_engine'][0],r['shape_engine'][1],dc=True,signs=False,sv=True) for r in recs)+1048576+sign_bytes
    acct['full_spec_signs_shared_once']=dict(bytes=tot2,bpw=tot2*8/tot_params)
    out=dict(l1=report,L1_packed_bytes_excl_codebook=L1bytes,codebook_bytes=1048576,
             total_params=tot_params,accounting_252=acct,elapsed_s=round(time.time()-t00,1))
    json.dump(out,open(RES/'pack73.json','w'),indent=2)
    print(json.dumps(acct,indent=1)); print('PACK73 DONE %.0fs'%(time.time()-t00),flush=True)

if __name__=='__main__': main()
