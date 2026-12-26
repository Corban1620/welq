"""Restore 9 exp151 2.0 MoE layers double-scaled by an accidental Stage3 rerun.

Re-quantizes affected layers from locked allocation/build recipe/streams and leaves all
other layers unchanged. Backup of affected files is made by the caller."""
from __future__ import annotations
import os,sys,json,time,gc,argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX']='1'
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0]=[str(ROOT),str(ROOT/'exp_opt/exp_opt151/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common151 as C
import step1_build151 as BLD
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
    layer_forward, rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS, TOP_K)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file

DEV='cuda:0'; TIER='2.0'; AFFECTED={1,3,6,8,10,13,17,22,29}; WPB=8; NWIN=32

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reset',action='store_true'); args=ap.parse_args()
    torch.set_grad_enabled(False); dev=torch.device(DEV); cfg=NemotronConfig.from_json(C.META/'bf16/config.json')
    ckpt=C.CKPT[TIER]; alloc=json.load(open(C.WORK/f'allocation151_{TIER}.json'))
    snap=C.find_snap(C.BF16_SNAP); assert snap is not None
    set_layer_meta(json.load(open(ckpt/'welq_config.json')))
    store=NemotronHFStore(snap); cal=np.load(C.CAL_NPZ)['tokens']
    sel=[(b,w) for b in range(4) for w in range(WPB)]
    sd=C.WORK/'repair20_streams'; sd.mkdir(parents=True,exist_ok=True)
    pp=C.WORK/'repair20_progress.json'
    def save_state(L):
        for nm,X in (('X_t',X_t),('X_q',X_q)):
            tmp=sd/f'.{nm}.tmp.npy'; arr=X.detach().cpu().view(torch.int16).numpy()
            np.save(str(tmp),arr); os.replace(str(tmp),str(sd/f'{nm}.npy'))
        pp.write_text(json.dumps(dict(done=int(L))))
    if pp.exists() and not args.reset and (sd/'X_t.npy').exists():
        done=json.load(open(pp))['done']; start=done+1
        X_t=torch.from_numpy(np.load(sd/'X_t.npy').view(np.int16)).to(DEV).view(torch.bfloat16).contiguous()
        X_q=torch.from_numpy(np.load(sd/'X_q.npy').view(np.int16)).to(DEV).view(torch.bfloat16).contiguous()
        store.close_files(); print('[repair20] resumed at',start,flush=True)
    else:
        emb=store.tensor('backbone.embeddings.weight',device=DEV,dtype=torch.bfloat16)
        X_t=torch.empty((NWIN,2048,HIDDEN),dtype=torch.bfloat16,device=DEV)
        for i,(b,w) in enumerate(sel):
            ids=torch.from_numpy(cal[b,w].astype(np.int64)).to(DEV)
            X_t[i]=F.embedding(ids,emb).to(torch.bfloat16)
        X_q=X_t.clone(); del emb; store.close_files(); torch.cuda.empty_cache()
        start=0
        save_state(-1)
        print('[repair20] initialized streams',flush=True)

    def prop_win(X,w,c,L):
        if c.layer_types[L]=='moe':
            outs=[None]*NWIN
            for b0 in range(0,NWIN,8):
                cat=torch.cat([X[i] for i in range(b0,b0+8)],0)
                y=layer_forward(cat,w,c,L); off=0
                for i in range(b0,b0+8):
                    n=X[i].shape[0]; outs[i]=y[off:off+n].to(torch.bfloat16).contiguous(); off+=n
                del cat,y
            return torch.stack(outs,0).contiguous()
        return torch.stack([layer_forward(x,w,c,L).to(torch.bfloat16).contiguous() for x in X],0).contiguous()

    for L in range(start,30):
        tl=time.time()
        if L not in AFFECTED:
            raw=store.load_layer(L,device=DEV); store.close_files(); w_bf=canonical_from_raw(raw,L); del raw
            ld=load_struct_safetensors(ckpt/f'layer_{L:02d}.safetensors')
            wq=dequantize_layer(ld,L,cfg,device=dev,build_dir=str(C.VBUILD)); del ld
            X_t=prop_win(X_t,w_bf,cfg,L); X_q=prop_win(X_q,wq,cfg,L)
            del w_bf,wq; gc.collect(); torch.cuda.empty_cache()
            save_state(L)
            print(f'[repair20] propagate L{L:02d} {time.time()-tl:.1f}s',flush=True)
            continue
        print(f'[repair20] RESTORE L{L:02d} start',flush=True)
        raw=store.load_layer(L,device=DEV); store.close_files(); w_bf=canonical_from_raw(raw,L); del raw
        alloc_l=alloc['layers'][str(L)]
        int8={}; welq_spine={}; deq={}
        layer_rec=dict(kind='repair_layer151',tier=TIER,layer=L,type='moe',rates={},spine_formats={})

        def q_spine(name_file,W,H,M,N):
            ent=BLD.spine_alloc(alloc_l,name_file,L)
            if ent['kind']=='int8':
                q8,sc,dq=BLD.int8_ldlq_rows(W,H,passes=2,damp=1e-3)
                int8[name_file]=dict(q=q8,scale=sc)
                dq=dq.to(DEV,dtype=torch.bfloat16).contiguous()
                nb=int(q8.numel()+sc.numel()*2); assert nb==int(ent['bytes']),(L,name_file,nb,ent['bytes'])
                layer_rec['spine_formats'][name_file]='int8'; layer_rec['rates'][name_file]='int8'
            else:
                obj,dq,info=BLD.quant_col128_single(W,H,float(ent['rate']))
                dq=dq.to(DEV,dtype=torch.bfloat16).contiguous()
                welq_spine[name_file]=dict(obj,**{k:info[k] for k in ('rate','M','N','k','k_alt','L','n_lut','bpw','blk','blk_out','tb_mode','rms','maxd','norm_ratio_h','p4a16','gammas')},kind='welq',bit_error=0.0)
                nb=int(obj['packed'].numel()*2+obj['su'].numel()*2+obj['sv'].numel()*2+4); assert nb==int(ent['bytes']),(L,name_file,nb,ent['bytes'])
                layer_rec['spine_formats'][name_file]='col128'; layer_rec['rates'][name_file]=float(ent['rate'])
            deq[name_file]=dq; return dq

        typ='moe'; wpb=WPB; log=BLD.log; quant_batch=BLD.quant_batch; blend_avg=BLD.blend_avg
        t_moe = time.time()
        H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
        H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
        H_sd_t = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
        H_sd_q = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
        hb_t = [None]*4; hb_q = [None]*4; ti_t = [None]*4; tw_t = [None]*4
        ti_q = [None]*4; tw_q = [None]*4; shared_out_t = [None]*4; shared_out_q = []
        for b in range(4):
            sl = slice(b*wpb, (b+1)*wpb)
            xb_t = X_t[sl].reshape(-1, HIDDEN); hbt = rms_norm(xb_t, w_bf['block_norm'], cfg.rms_norm_eps)
            hf = hbt.float(); H_in_t[b].addmm_(hf.T, hf)
            t_i, t_w = router_topk(hbt, w_bf['gate_w'], w_bf['gate_b'], cfg)
            ti_t[b] = t_i; tw_t[b] = t_w
            a_st = F.relu(F.linear(hbt, w_bf['shared_up'])).square(); af = a_st.float()
            H_sd_t[b].addmm_(af.T, af); shared_out_t[b] = F.linear(a_st, w_bf['shared_down'])
            hb_t[b] = hbt; del xb_t, hf, a_st, af
            xb_q = X_q[sl].reshape(-1, HIDDEN); hbq = rms_norm(xb_q, w_bf['block_norm'], cfg.rms_norm_eps)
            hfq = hbq.float(); H_in_q[b].addmm_(hfq.T, hfq)
            q_i, q_w = router_topk(hbq, w_bf['gate_w'], w_bf['gate_b'], cfg)
            ti_q[b] = q_i; tw_q[b] = q_w
            a_sq = F.relu(F.linear(hbq, w_bf['shared_up'])).square(); afq = a_sq.float()
            H_sd_q[b].addmm_(afq.T, afq); hb_q[b] = hbq
            del xb_q, hfq, a_sq, afq
        H_in = blend_avg(H_in_t, H_in_q); H_sd = blend_avg(H_sd_t, H_sd_q)
        del H_in_t, H_in_q, H_sd_t, H_sd_q
        q_spine('shared_up', w_bf['shared_up'], H_in, SHARED_INTER, HIDDEN)
        q_spine('shared_down', w_bf['shared_down'], H_sd, HIDDEN, SHARED_INTER)
        del H_in, H_sd
        fixed = dict(norm=w_bf['block_norm'].cpu(), gate_w=w_bf['gate_w'].cpu(), gate_b=w_bf['gate_b'].cpu())
        for b in range(4):
            a_sq = F.relu(F.linear(hb_q[b], deq['shared_up'])).square()
            shared_out_q.append(F.linear(a_sq, deq['shared_down']).to(torch.bfloat16))
            del a_sq
        # teacher output and hidden accumulation for X_t update
        out_flat_t = [None]*4
        for b in range(4):
            sl = slice(b*wpb, (b+1)*wpb)
            xb = X_t[sl].reshape(-1, HIDDEN)
            out_flat_t[b] = torch.zeros(xb.shape[0], HIDDEN, dtype=torch.float32, device=DEV)
            for e in range(N_EXPERTS):
                rows, ranks = torch.where(ti_t[b] == e)
                if rows.numel() == 0: continue
                he = hb_t[b].index_select(0, rows)
                a = F.relu(F.linear(he, w_bf['expert_up'][e])).square()
                ye = F.linear(a, w_bf['expert_down'][e])
                ew = tw_t[b][rows, ranks].unsqueeze(1)
                out_flat_t[b].index_add_(0, rows, ye.float() * ew)
                del he, a, ye, ew
            out = out_flat_t[b].to(torch.bfloat16) + shared_out_t[b]
            X_t[sl] = (xb + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
            del xb, out
        del out_flat_t, shared_out_t
        gc.collect(); torch.cuda.empty_cache()
        welq_up = {}; welq_dn = {}
        exp_meta = {str(e): dict(up=None, down=None) for e in range(N_EXPERTS)}
        deq_up = [None] * N_EXPERTS; deq_dn = [None] * N_EXPERTS
        t_h = time.time()
        # up matrices grouped by rate; routed Hessian computed per batch (bounded memory)
        groups = {}
        for e in range(N_EXPERTS):
            r = float(alloc_l[f'up.{e}']['rate']); groups.setdefault(r, []).append(e)
        for rate in sorted(groups):
            ids = groups[rate]
            for bi in range(0, len(ids), 8):
                be = ids[bi:bi + 8]; B = len(be)
                Wb = torch.zeros((B, 1920, HIDDEN), dtype=torch.float32, device=DEV)
                Hb = torch.empty((B, HIDDEN, HIDDEN), dtype=torch.float32, device=DEV)
                for i, e in enumerate(be):
                    Wu = w_bf['expert_up'][e]
                    Wb[i, :MOE_INTER, :] = Wu.float()
                    Hu = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV)
                    for b in range(4):
                        rows_t, _ = torch.where(ti_t[b] == e)
                        if rows_t.numel():
                            hef = hb_t[b].index_select(0, rows_t).float()
                            Hu.addmm_(hef.T, hef, alpha=0.05); del hef
                        rows_q, _ = torch.where(ti_q[b] == e)
                        if rows_q.numel():
                            hef = hb_q[b].index_select(0, rows_q).float()
                            Hu.addmm_(hef.T, hef, alpha=0.20); del hef
                    Hb[i] = Hu; del Hu
                tq = time.time(); outs = quant_batch(Wb, Hb, rate); del Wb, Hb
                for i, e in enumerate(be):
                    o, dq, info = outs[i]
                    welq_up[str(e)] = o; deq_up[e] = dq[:MOE_INTER].to(DEV).contiguous()
                    exp_meta[str(e)]['up'] = info; layer_rec['rates'][f'up.{e}'] = rate
                del outs
                log(f'L{L:02d} up rate {rate} {bi+len(be)}/{len(ids)} wall {time.time()-tq:.1f}s', flush=True)
        # down matrices grouped by rate; routed Hessian recomputed per batch
        groups = {}
        for e in range(N_EXPERTS):
            r = float(alloc_l[f'down.{e}']['rate']); groups.setdefault(r, []).append(e)
        for rate in sorted(groups):
            ids = groups[rate]
            for bi in range(0, len(ids), 8):
                be = ids[bi:bi + 8]; B = len(be)
                Wb = torch.zeros((B, HIDDEN, 1920), dtype=torch.float32, device=DEV)
                Hb = torch.zeros((B, 1920, 1920), dtype=torch.float32, device=DEV)
                for i, e in enumerate(be):
                    Wb[i, :, :MOE_INTER] = w_bf['expert_down'][e].float()
                    Wu = w_bf['expert_up'][e]
                    Hd = torch.zeros(MOE_INTER, MOE_INTER, dtype=torch.float32, device=DEV)
                    for b in range(4):
                        rows_t, _ = torch.where(ti_t[b] == e)
                        if rows_t.numel():
                            he = hb_t[b].index_select(0, rows_t)
                            af = F.relu(F.linear(he, Wu)).square().float()
                            Hd.addmm_(af.T, af, alpha=0.05); del he, af
                        rows_q, _ = torch.where(ti_q[b] == e)
                        if rows_q.numel():
                            he = hb_q[b].index_select(0, rows_q)
                            af = F.relu(F.linear(he, Wu)).square().float()
                            Hd.addmm_(af.T, af, alpha=0.20); del he, af
                    Hb[i, :MOE_INTER, :MOE_INTER] = Hd
                    dmean = Hd.diagonal().mean().clamp_min(1e-12)
                    Hb[i, MOE_INTER:, MOE_INTER:] = torch.eye(64, dtype=torch.float32, device=DEV) * (dmean * 1e-2)
                    del Hd
                tq = time.time(); outs = quant_batch(Wb, Hb, rate); del Wb, Hb
                for i, e in enumerate(be):
                    o, dq, info = outs[i]
                    welq_dn[str(e)] = o; deq_dn[e] = dq[:, :MOE_INTER].to(DEV).contiguous()
                    exp_meta[str(e)]['down'] = info; layer_rec['rates'][f'down.{e}'] = rate
                del outs
                log(f'L{L:02d} down rate {rate} {bi+len(be)}/{len(ids)} wall {time.time()-tq:.1f}s', flush=True)
        layer_rec['hessian_wall_s'] = round(time.time() - t_h, 1)
        del hb_t, ti_t, tw_t
        # X_q propagation through quantized spine/shared + experts
        for b in range(4):
            sl = slice(b*wpb, (b+1)*wpb)
            hbq = hb_q[b]; outq = torch.zeros(hbq.shape[0], HIDDEN, dtype=torch.float32, device=DEV)
            for e in range(N_EXPERTS):
                rows, ranks = torch.where(ti_q[b] == e)
                if rows.numel() == 0: continue
                he = hbq.index_select(0, rows)
                a = F.relu(F.linear(he, deq_up[e])).square()
                ye = F.linear(a, deq_dn[e])
                ew = tw_q[b][rows, ranks].unsqueeze(1)
                outq.index_add_(0, rows, ye.float() * ew)
                del he, a, ye, ew
            xbq = X_q[sl].reshape(-1, HIDDEN)
            out = outq.to(torch.bfloat16) + shared_out_q[b]
            X_q[sl] = (xbq + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
            del outq, xbq, out
        welq = {'expert_up': welq_up, 'expert_down': welq_dn}
        layer_rec['expert_meta'] = exp_meta
        layer_rec['spine_bytes'] = int(sum(e['bytes'] for k, e in alloc_l.items()
                                           if k in BLD.FILE_TO_ALLOC.values()))
        layer_rec['expert_wall_s'] = round(time.time() - t_moe, 1)
        layer_rec['spine_quant'] = f'mixed_int8_col128_ldlq_bcd{2}'
        del hb_q, ti_q, tw_q, shared_out_q, deq_up, deq_dn, deq
        if w_bf is not None: del w_bf
        store.close_files(); gc.collect(); torch.cuda.empty_cache()
        obj=dict(fixed=fixed,int8=int8,welq_spine=welq_spine,welq=welq,layer=int(L),layer_type='moe',meta=dict(layer=int(L),layer_type='moe'))
        info=BLD.save_layer_file(ckpt,L,obj); del obj
        layer_rec.update(file=info['file'],bytes=info['bytes'],n_tensors=info['n_tensors'],sha256=info['sha256'],wall_s=round(time.time()-tl,1))
        bm=C.WORK/f'build_meta151_{TIER}'/f'layer_{L:02d}.json'; bm.write_text(json.dumps(layer_rec,indent=1,sort_keys=True))
        save_state(L)
        print(f'[repair20] RESTORE L{L:02d} done wall {time.time()-tl:.1f}s',flush=True)
    print('[repair20] DONE',flush=True)
if __name__=='__main__': main()
