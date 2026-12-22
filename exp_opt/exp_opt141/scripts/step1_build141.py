"""exp141 Step 1d: crash-resumable 52-layer WELQ-Nemotron-Cascade-3 build.

* cal_mix_nemotron source-balanced calibration windows (4 buckets x 8 x 2048); H_seq=0.80 H_q + 0.20 H_t.
* Spine/shared INT8 LDLQ+BCD (Hessian-aware); routed experts smooth {2.25,2.5,2.75,3.0,3.5} bpw.
* Per-expert routed-token Hessians for BOTH up and down (fixes exp140 up global-H mismatch).
* P4aB16 (4 gammas), mult=1.04, blend05, Col128 T=64 TB_circ; atomic safetensors + stream resume.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common141 as C
import ctypes
try:
    _LIBC = ctypes.CDLL('libc.so.6'); _LIBC.malloc_trim(0)
except Exception:
    _LIBC = None
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS,
                                    IN_PROJ_OUT, DT_ROWS, TOP_K)
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0
from welq.io.checkpoint import save_struct_safetensors, _sha256_file

DEV = 'cuda:0'
BD = str(C.WORK / 'extbuild_viterbi141')
BUILD_META = C.WORK / 'build_meta141'
STREAM_DIR = C.WORK / 'streams141'
GAM4 = tuple(GAM_R0)


def log(msg, **kw):
    try:
        with open('/proc/self/statm') as _f:
            _rss_gb = int(_f.read().split()[1]) * 4096 / 2**30
        kw = dict(kw, rss_gb=round(_rss_gb, 2), gpu_alloc_gb=round(torch.cuda.memory_allocated()/2**30, 2),
                  gpu_res_gb=round(torch.cuda.memory_reserved()/2**30, 2))
    except Exception:
        pass
    print('[build141]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


@torch.no_grad()
def int8_ldlq_rows(W, H, passes=2, damp=1e-3, refit=True):
    """Hessian-aware 8-bit row-symmetric LDLQ+BCD quantizer (INT8 payload/scale format)."""
    Wf = W.detach().float().contiguous(); M, N = Wf.shape
    amax = Wf.abs().amax(1, keepdim=True).clamp_min(1e-12)
    s1 = (amax / 127.0).half().float().clamp_min(1e-12)
    Hs = 0.5 * (H.float() + H.float().T)
    dm = Hs.diagonal().mean().clamp_min(1e-12)
    Hd = Hs + torch.eye(N, device=Wf.device, dtype=torch.float32) * (damp * dm)
    Lc = torch.linalg.cholesky(Hd)
    r = torch.zeros(N, M, device=Wf.device, dtype=torch.float32)
    Q = torch.zeros(M, N, device=Wf.device, dtype=torch.float32)
    s = s1[:, 0]
    for j in range(N - 1, -1, -1):
        if j < N - 1:
            corr = Lc[j + 1:, j] @ r[j + 1:]
        else:
            corr = torch.zeros(M, device=Wf.device)
        tgt = Wf[:, j] - corr / Lc[j, j]
        qj = torch.round(tgt / s).clamp(-127, 127)
        Q[:, j] = qj; r[j] = qj * s - Wf[:, j]
    if passes > 0:
        e = Q * s[:, None] - Wf
        Hc = Hd.contiguous(); dg = torch.diagonal(Hc)
        for _ in range(passes):
            corr = e @ Hc
            for j in range(N):
                excl = corr[:, j] - dg[j] * e[:, j]
                tgt = Wf[:, j] - excl / dg[j]
                qj = torch.round(tgt / s).clamp(-127, 127)
                de = qj * s - Wf[:, j] - e[:, j]
                Q[:, j] = qj; e[:, j] += de
                corr.add_(de[:, None] * Hc[j][None, :])
    if refit:
        PH = Hd @ Q.T
        num = (PH * Wf.T).sum(0); den = (PH * Q.T).sum(0).clamp_min(1e-30)
        s_final = (num / den).clamp_min(1e-12).half()
    else:
        s_final = s1[:, 0].half()
    q8 = Q.to(torch.int8).contiguous().cpu()
    scales = s_final.cpu().contiguous()
    deq = (q8.to(Wf.device).float() * scales.to(Wf.device).float()[:, None]).to(torch.bfloat16).contiguous()
    return q8, scales, deq


def quant_batch(Wb, Hb, rate):
    codec = get_codec(rate); t0 = time.time(); B = Wb.shape[0]
    r = quantize_welq_batch(Wb, Hb, bpw=float(rate), n_lut=1024, codec=codec, mult=1.04,
                            gammas=GAM4, bpar=16, su_mode='blend05', blk=128, blk_out=128)
    st = r['stats']; assert float(st['bit_error_max']) == 0.0
    outs = []
    for i in range(B):
        packed = torch.from_numpy(np.ascontiguousarray(r['packed'][i])).to(torch.uint16).contiguous().clone()
        su = r['su'][i].to(torch.float16).contiguous(); sv = r['sv'][i].to(torch.float16).contiguous()
        Delta = torch.tensor([float(st['Delta'][i])], dtype=torch.float32)
        deq = r['W'][i].to(torch.bfloat16)
        info = dict(rate=float(rate), M=int(st['M']), N=int(st['N']), k=int(codec.k0),
                    k_alt=int(codec.k1), L=int(codec.L), n_lut=1024, bpw=float(rate),
                    blk=128, blk_out=128, tb_mode=2, rms=float(st['rms'][i]), maxd=float(st['maxd'][i]),
                    norm_ratio_h=float(st['norm_ratio_h'][i]), iter0_rms=float(st['iter0_rms'][i]),
                    damp=float(st['damp'][i]), packed_bytes=int(packed.numel() * 2),
                    su_bytes=int(su.numel() * 2), sv_bytes=int(sv.numel() * 2), delta_bytes=4,
                    p4a16=True, gammas=list(GAM4), wall_s=round(time.time() - t0, 2))
        outs.append((dict(packed=packed, su=su, sv=sv, Delta=Delta), deq, info))
    del r
    return outs


def blend_avg(Ht, Hq):
    out = None
    for b in range(4):
        term = 0.8 * Hq[b] + 0.2 * Ht[b]
        out = term if out is None else out + term
    out = out * 0.25
    return ((out + out.transpose(-1, -2)) * 0.5).contiguous()


_codecs = {}
def get_codec(rate):
    r = round(float(rate), 2)
    if r not in _codecs:
        _codecs[r] = Col128Codec(r, None, n_lut=1024, device=DEV, build_dir=BD, tb_mode=2)
    return _codecs[r]


def save_layer_file(L, obj):
    BUILD_META.mkdir(parents=True, exist_ok=True); C.CKPT.mkdir(parents=True, exist_ok=True)
    tmp = C.CKPT / f'.layer_{L:02d}.safetensors.tmp'; dst = C.CKPT / f'layer_{L:02d}.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'nemotron_h'})
    os.replace(tmp, dst)
    return dict(file=dst.name, bytes=int(dst.stat().st_size), n_tensors=info['n_tensors'], sha256=_sha256_file(dst))


def save_streams(X_t, X_q, L):
    STREAM_DIR.mkdir(parents=True, exist_ok=True)
    for name, X in (('X_t', X_t), ('X_q', X_q)):
        arr = X.detach().cpu().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
        tmp = STREAM_DIR / f'.{name}_{L:02d}.npy'; np.save(str(tmp), arr)
        os.replace(str(tmp), STREAM_DIR / f'{name}_{L:02d}.npy')
    for name in ('X_t', 'X_q'):
        for f in STREAM_DIR.glob(f'{name}_*.npy'):
            try:
                ll = int(f.stem.split('_')[-1])
                if ll < L - 1: f.unlink()
            except Exception: pass


def load_streams(L):
    out = []
    for name in ('X_t', 'X_q'):
        arr = np.load(STREAM_DIR / f'{name}_{L:02d}.npy')
        out.append(torch.from_numpy(arr.view(np.int16)).to(DEV).view(torch.bfloat16).contiguous())
    return out[0], out[1]


def quant_one(W, H, rate, tag=''):
    codec = get_codec(rate)
    t0 = time.time()
    r = quantize_welq_batch(W, H, bpw=float(rate), n_lut=1024, codec=codec, mult=1.04,
                            gammas=GAM4, bpar=16, su_mode='blend05', blk=128, blk_out=128)
    st = r['stats']; assert float(st['bit_error_max']) == 0.0
    packed = torch.from_numpy(np.ascontiguousarray(r['packed'][0])).to(torch.uint16).contiguous()
    su = r['su'][0].to(torch.float16).contiguous(); sv = r['sv'][0].to(torch.float16).contiguous()
    Delta = torch.tensor([float(st['Delta'][0])], dtype=torch.float32)
    deq = r['W'][0].to(torch.bfloat16)
    info = dict(rate=float(rate), M=int(W.shape[1]), N=int(W.shape[2]), k=int(codec.k0),
                k_alt=int(codec.k1), L=int(codec.L), n_lut=1024, bpw=float(rate), blk=128, blk_out=128,
                tb_mode=2, rms=float(st['rms'][0]), maxd=float(st['maxd'][0]),
                norm_ratio_h=float(st['norm_ratio_h'][0]), iter0_rms=float(st['iter0_rms'][0]),
                damp=float(st['damp'][0]), packed_bytes=int(packed.numel()*2),
                su_bytes=int(su.numel()*2), sv_bytes=int(sv.numel()*2), delta_bytes=4,
                p4a16=True, gammas=list(GAM4), wall_s=round(time.time()-t0, 2))
    obj = dict(packed=packed, su=su, sv=sv, Delta=Delta)
    del r
    return obj, deq, info


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win-per-bucket', type=int, default=8)
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=52)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--ldlq-passes', type=int, default=2)
    ap.add_argument('--ldlq-damp', type=float, default=1e-3)
    args = ap.parse_args()
    t_all = time.time(); cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    alloc = json.load(open(C.WORK / 'allocation141.json'))
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    torch.set_grad_enabled(False)
    wpb = int(args.win_per_bucket); assert 1 <= wpb <= 55
    nwin = 4 * wpb
    C.CKPT.mkdir(parents=True, exist_ok=True); BUILD_META.mkdir(parents=True, exist_ok=True)
    if args.reset:
        for p in C.CKPT.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
        for p in BUILD_META.glob('layer_*.json'): p.unlink()
        if STREAM_DIR.exists(): shutil.rmtree(STREAM_DIR)
        prog = C.WORK / 'progress141.json'
        if prog.exists(): prog.unlink()
        for p in (C.RES / 'step1_build141.jsonl',):
            if p.exists(): p.unlink()
    prog_path = C.WORK / 'progress141.json'
    prog = json.load(open(prog_path)) if prog_path.exists() else dict(done=-1, win_per_bucket=wpb)
    assert int(prog.get('win_per_bucket', wpb)) == wpb
    start = int(prog['done']) + 1
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL / 'cal_mix_nemotron.npz')['tokens']
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    if start == 0 or not (STREAM_DIR / f'X_t_{start-1:02d}.npy').exists():
        emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
        X_t = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=DEV)
        for i, (b, w) in enumerate(sel):
            ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(DEV)
            X_t[i] = F.embedding(ids, emb).to(torch.bfloat16)
        del emb; store.close_files(); X_q = X_t.clone(); start = 0
        log('initialized streams', windows=nwin, tokens=nwin*2048)
    else:
        X_t, X_q = load_streams(start - 1)
        log('resumed streams', start=start, windows=nwin)
    torch.cuda.empty_cache()
    out_log = C.RES / 'step1_build141.jsonl'
    with open(out_log, 'a') as flog:
        for L in range(start, cfg.n_layers):
            tl = time.time(); typ = cfg.layer_types[L]
            raw = store.load_layer(L, device=DEV); w_bf = canonical_from_raw(raw, L); del raw
            alloc_l = alloc['layers'][str(L)]
            layer_rec = dict(kind='build_layer141', layer=L, type=typ, rates={})
            obj = None
            if typ == 'mamba':
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_out_t = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_out_q = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=DEV) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X_t[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    hf = h.float(); H_in_t[b].addmm_(hf.T, hf)
                    scan = mamba_ssd_scan(h, w_bf, cfg); sf = scan.float(); H_out_t[b].addmm_(sf.T, sf)
                    out = F.linear(scan, w_bf['out_proj']); X_t[i] = x + out
                    del h, hf, scan, sf, out
                    xq = X_q[i]; hq = rms_norm(xq, w_bf['block_norm'], cfg.rms_norm_eps)
                    hfq = hq.float(); H_in_q[b].addmm_(hfq.T, hfq)
                    scanq = mamba_ssd_scan(hq, w_bf, cfg); sfq = scanq.float(); H_out_q[b].addmm_(sfq.T, sfq)
                    del hq, hfq, scanq, sfq
                H_in = blend_avg(H_in_t, H_in_q); H_out = blend_avg(H_out_t, H_out_q)
                del H_in_t, H_in_q, H_out_t, H_out_q
                p_in, sc_in, deq_in = int8_ldlq_rows(w_bf['in_proj'][:10240], H_in, passes=args.ldlq_passes, damp=args.ldlq_damp)
                p_out, sc_out, deq_out = int8_ldlq_rows(w_bf['out_proj'], H_out, passes=args.ldlq_passes, damp=args.ldlq_damp)
                fixed = dict(norm=w_bf['block_norm'].cpu(), in_proj_dt=w_bf['in_proj'][10240:].cpu().contiguous(),
                             conv1d_w=w_bf['conv1d_w'].cpu(), conv1d_b=w_bf['conv1d_b'].cpu(),
                             dt_bias=w_bf['dt_bias'].cpu(), A_log=w_bf['A_log'].cpu(), D=w_bf['D'].cpu(),
                             mixer_norm=w_bf['mixer_norm'].cpu())
                int8 = dict(in_proj_q=dict(q=p_in, scale=sc_in), out_proj=dict(q=p_out, scale=sc_out))
                obj = dict(fixed=fixed, int8=int8, welq={})
                w_q = dict(block_norm=w_bf['block_norm'], in_proj_q=deq_in,
                           in_proj_dt=w_bf['in_proj'][10240:].contiguous(),
                           conv1d_w=w_bf['conv1d_w'], conv1d_b=w_bf['conv1d_b'],
                           dt_bias=w_bf['dt_bias'], A_log=w_bf['A_log'], D=w_bf['D'],
                           mixer_norm=w_bf['mixer_norm'], out_proj=deq_out)
                for i in range(nwin):
                    x = X_q[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    scan = mamba_ssd_scan(h, w_q, cfg); out = F.linear(scan, deq_out)
                    X_q[i] = x + out; del h, scan, out
                layer_rec['rates'] = {'in_proj_q': 'int8', 'out_proj': 'int8'}
                layer_rec['spine_bytes'] = int(p_in.numel()+sc_in.numel()*2+p_out.numel()+sc_out.numel()*2)
                del H_in, H_out, w_q, deq_in, deq_out, p_in, sc_in, p_out, sc_out
            elif typ == 'attention':
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_o_t = [torch.zeros(4096, 4096, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_o_q = [torch.zeros(4096, 4096, dtype=torch.float32, device=DEV) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X_t[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps); hf = h.float()
                    H_in_t[b].addmm_(hf.T, hf); o = attention_o_input(h, w_bf, cfg); of = o.float()
                    H_o_t[b].addmm_(of.T, of); out = F.linear(o, w_bf['o_proj']); X_t[i] = x + out
                    del h, hf, o, of, out
                    xq = X_q[i]; hq = rms_norm(xq, w_bf['block_norm'], cfg.rms_norm_eps); hfq = hq.float()
                    H_in_q[b].addmm_(hfq.T, hfq); oq = attention_o_input(hq, w_bf, cfg); ofq = oq.float()
                    H_o_q[b].addmm_(ofq.T, ofq); del hq, hfq, oq, ofq
                H_in = blend_avg(H_in_t, H_in_q); H_o = blend_avg(H_o_t, H_o_q)
                del H_in_t, H_in_q, H_o_t, H_o_q
                fixed = dict(norm=w_bf['block_norm'].cpu()); int8 = {}; deq_w = {}
                for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                    Huse = H_o if name == 'o_proj' else H_in
                    p6, sc6, deq = int8_ldlq_rows(w_bf[name], Huse, passes=args.ldlq_passes, damp=args.ldlq_damp)
                    int8[name] = dict(q=p6, scale=sc6); deq_w[name] = deq
                obj = dict(fixed=fixed, int8=int8, welq={})
                w_q = dict(block_norm=w_bf['block_norm'], **deq_w)
                for i in range(nwin):
                    x = X_q[i]; h = rms_norm(x, w_q['block_norm'], cfg.rms_norm_eps)
                    o = attention_o_input(h, w_q, cfg); out = F.linear(o, w_q['o_proj']); X_q[i] = x + out
                    del h, o, out
                layer_rec['rates'] = {k: 'int8' for k in ('q_proj','k_proj','v_proj','o_proj')}
                layer_rec['spine_bytes'] = int(sum(int8[k]['q'].numel()+int8[k]['scale'].numel()*2 for k in int8))
                del H_in, H_o, w_q, deq_w, int8
            elif typ == 'moe':
                t_moe = time.time()
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_sd_t = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_sd_q = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
                hb_t = [None]*4; hb_q = [None]*4; ti_t = [None]*4; tw_t = [None]*4
                ti_q = [None]*4; tw_q = [None]*4; shared_out_t = [None]*4; out_flat_t = [None]*4
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb)
                    xb_t = X_t[sl].reshape(-1, HIDDEN); hbt = rms_norm(xb_t, w_bf['block_norm'], cfg.rms_norm_eps)
                    hf = hbt.float(); H_in_t[b].addmm_(hf.T, hf)
                    t_i, t_w = router_topk(hbt, w_bf['gate_w'], w_bf['gate_b'], cfg)
                    ti_t[b] = t_i; tw_t[b] = t_w
                    a_st = F.relu(F.linear(hbt, w_bf['shared_up'])).square(); af = a_st.float()
                    H_sd_t[b].addmm_(af.T, af); shared_out_t[b] = F.linear(a_st, w_bf['shared_down'])
                    out_flat_t[b] = torch.zeros(xb_t.shape[0], HIDDEN, dtype=torch.float32, device=DEV)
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
                fixed = dict(norm=w_bf['block_norm'].cpu(), gate_w=w_bf['gate_w'].cpu(), gate_b=w_bf['gate_b'].cpu())
                p_su, sc_su, deq_su = int8_ldlq_rows(w_bf['shared_up'], H_in, passes=args.ldlq_passes, damp=args.ldlq_damp)
                p_sd, sc_sd, deq_sd = int8_ldlq_rows(w_bf['shared_down'], H_sd, passes=args.ldlq_passes, damp=args.ldlq_damp)
                int8 = dict(shared_up=dict(q=p_su, scale=sc_su), shared_down=dict(q=p_sd, scale=sc_sd))
                shared_out_q = []
                for b in range(4):
                    a_sq = F.relu(F.linear(hb_q[b], deq_su)).square(); ys = F.linear(a_sq, deq_sd)
                    shared_out_q.append(ys.to(torch.bfloat16)); del a_sq, ys
                # per-expert up/down routed Hessians; X_t routed accumulation
                H_up_cpu = [None] * N_EXPERTS; H_dn_cpu = [None] * N_EXPERTS
                t_h = time.time()
                for e in range(N_EXPERTS):
                    Wu = w_bf['expert_up'][e]; Wd = w_bf['expert_down'][e]
                    Hu = torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV)
                    Hd = torch.zeros(MOE_INTER, MOE_INTER, dtype=torch.float32, device=DEV)
                    for b in range(4):
                        rows, ranks = torch.where(ti_t[b] == e)
                        if rows.numel():
                            he = hb_t[b].index_select(0, rows); hef = he.float(); Hu.addmm_(hef.T, hef, alpha=0.05)
                            a = F.relu(F.linear(he, Wu)).square(); af = a.float(); Hd.addmm_(af.T, af, alpha=0.05)
                            ye = F.linear(a, Wd); ew = tw_t[b][rows, ranks].unsqueeze(1)
                            out_flat_t[b].index_add_(0, rows, ye.float() * ew)
                            del he, hef, a, af, ye, ew
                        rows, ranks = torch.where(ti_q[b] == e)
                        if rows.numel():
                            he = hb_q[b].index_select(0, rows); hef = he.float(); Hu.addmm_(hef.T, hef, alpha=0.20)
                            a = F.relu(F.linear(he, Wu)).square(); af = a.float(); Hd.addmm_(af.T, af, alpha=0.20)
                            del he, hef, a, af
                    H_up_cpu[e] = Hu.cpu(); H_dn_cpu[e] = Hd.cpu(); del Hu, Hd
                    if e % 16 == 15:
                        log(f'L{L:02d} hess experts {e+1}/128 wall {time.time()-t_h:.1f}s', flush=True)
                layer_rec['hessian_wall_s'] = round(time.time() - t_h, 1)
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb)
                    xb = X_t[sl].reshape(-1, HIDDEN)
                    out = out_flat_t[b].to(torch.bfloat16) + shared_out_t[b]
                    X_t[sl] = (xb + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
                    del xb, out
                del out_flat_t, shared_out_t, hb_t, ti_t, tw_t
                gc.collect(); torch.cuda.empty_cache()
                welq_up = {}; welq_dn = {}
                exp_meta = {str(e): dict(up=None, down=None) for e in range(N_EXPERTS)}
                deq_up = [None] * N_EXPERTS; deq_dn = [None] * N_EXPERTS
                # ----- up matrices grouped by rate -----
                groups = {}
                for e in range(N_EXPERTS):
                    r = float(alloc_l[f'expert_up.{e}']['rate']); groups.setdefault(r, []).append(e)
                for rate in sorted(groups):
                    ids = groups[rate]
                    for bi in range(0, len(ids), args.batch):
                        be = ids[bi:bi + args.batch]; B = len(be)
                        Wb = torch.zeros((B, 1920, HIDDEN), dtype=torch.float32, device=DEV)
                        Hb = torch.empty((B, HIDDEN, HIDDEN), dtype=torch.float32, device=DEV)
                        for i, e in enumerate(be):
                            Wb[i, :MOE_INTER, :] = w_bf['expert_up'][e].float()
                            Hb[i] = H_up_cpu[e].to(DEV)
                        tq = time.time(); outs = quant_batch(Wb, Hb, rate); del Wb, Hb
                        for i, e in enumerate(be):
                            o, deq, info = outs[i]
                            welq_up[str(e)] = o; deq_up[e] = deq[:MOE_INTER].to(DEV).contiguous()
                            exp_meta[str(e)]['up'] = info; layer_rec['rates'][f'up.{e}'] = rate
                        del outs
                        log(f'L{L:02d} up rate {rate} {bi+len(be)}/{len(ids)} wall {time.time()-tq:.1f}s', flush=True)
                # ----- down matrices grouped by rate -----
                groups = {}
                for e in range(N_EXPERTS):
                    r = float(alloc_l[f'expert_down.{e}']['rate']); groups.setdefault(r, []).append(e)
                for rate in sorted(groups):
                    ids = groups[rate]
                    for bi in range(0, len(ids), args.batch):
                        be = ids[bi:bi + args.batch]; B = len(be)
                        Wb = torch.zeros((B, HIDDEN, 1920), dtype=torch.float32, device=DEV)
                        Hb = torch.zeros((B, 1920, 1920), dtype=torch.float32, device=DEV)
                        for i, e in enumerate(be):
                            Wb[i, :, :MOE_INTER] = w_bf['expert_down'][e].float()
                            Hacc = H_dn_cpu[e].to(DEV); Hb[i, :MOE_INTER, :MOE_INTER] = Hacc
                            dmean = Hacc.diagonal().mean().clamp_min(1e-12).cpu()
                            Hb[i, MOE_INTER:, MOE_INTER:] = torch.eye(64, dtype=torch.float32, device=DEV) * (dmean * 1e-2)
                            del Hacc
                        tq = time.time(); outs = quant_batch(Wb, Hb, rate); del Wb, Hb
                        for i, e in enumerate(be):
                            o, deq, info = outs[i]
                            welq_dn[str(e)] = o; deq_dn[e] = deq[:, :MOE_INTER].to(DEV).contiguous()
                            exp_meta[str(e)]['down'] = info; layer_rec['rates'][f'down.{e}'] = rate
                        del outs
                        log(f'L{L:02d} down rate {rate} {bi+len(be)}/{len(ids)} wall {time.time()-tq:.1f}s', flush=True)
                del H_up_cpu, H_dn_cpu
                try:
                    o = deq = info = None
                except Exception:
                    pass
                # X_q update using quantized spine/shared + expert weights
                for b in range(4):
                    sl = slice(b*wpb, (b+1)*wpb)
                    hbq = hb_q[b]; outq = torch.zeros(hbq.shape[0], HIDDEN, dtype=torch.float32, device=DEV)
                    for e in range(N_EXPERTS):
                        rows, ranks = torch.where(ti_q[b] == e)
                        if rows.numel() == 0: continue
                        he = hbq.index_select(0, rows)
                        a = F.relu(F.linear(he, deq_up[e])).square(); ye = F.linear(a, deq_dn[e])
                        ew = tw_q[b][rows, ranks].unsqueeze(1)
                        outq.index_add_(0, rows, ye.float() * ew)
                        del he, a, ye, ew
                    xbq = X_q[sl].reshape(-1, HIDDEN)
                    out = outq.to(torch.bfloat16) + shared_out_q[b]
                    X_q[sl] = (xbq + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
                    del outq, xbq, out
                obj = dict(fixed=fixed, int8=int8, welq={'expert_up': welq_up, 'expert_down': welq_dn})
                layer_rec['expert_meta'] = exp_meta
                layer_rec['spine_bytes'] = int(p_su.numel()+sc_su.numel()*2+p_sd.numel()+sc_sd.numel()*2)
                layer_rec['expert_wall_s'] = round(time.time() - t_moe, 1)
                layer_rec['spine_quant'] = f'int8_ldlq_bcd{args.ldlq_passes}'
                del hb_q, ti_q, tw_q, shared_out_q, deq_up, deq_dn, deq_su, deq_sd
                del p_su, sc_su, p_sd, sc_sd, int8, H_in, H_sd
            else:
                raise ValueError(typ)
            if w_bf is not None: del w_bf
            store.close_files(); gc.collect(); torch.cuda.empty_cache()
            info = save_layer_file(L, obj); del obj
            try:
                welq_up = welq_dn = exp_meta = None
            except Exception:
                pass
            layer_rec.update(file=info['file'], file_bytes=info['bytes'], n_tensors=info['n_tensors'],
                             sha256=info['sha256'], wall_s=round(time.time() - tl, 1))
            (BUILD_META / f'layer_{L:02d}.json').write_text(json.dumps(layer_rec, sort_keys=True))
            save_streams(X_t, X_q, L)
            prog = dict(done=L, win_per_bucket=wpb, windows=nwin, tokens=nwin*2048,
                        last_file=info['file'], ts=time.time())
            tmp = C.WORK / '.progress141.json.tmp'; tmp.write_text(json.dumps(prog, sort_keys=True))
            os.replace(tmp, prog_path)
            flog.write(json.dumps(layer_rec, sort_keys=True) + '\n'); flog.flush()
            gc.collect(); torch.cuda.empty_cache()
            if _LIBC is not None: _LIBC.malloc_trim(0)
            log(f'L{L:02d} {typ} done', wall=round(time.time() - tl, 1), file_bytes=info['bytes'])
            del layer_rec
            if L + 1 >= args.max_layers: break
    rec = dict(kind='build_summary141', layers=int(prog['done']) + 1, windows=nwin,
               tokens=nwin*2048, wall_s=round(time.time() - t_all, 1), status='PASS',
               cal='cal_mix_nemotron', ldlq_passes=int(args.ldlq_passes), ldlq_damp=float(args.ldlq_damp), batch=int(args.batch))
    C.append(C.RES / 'step1_build141_summary.jsonl', rec)
    print('BUILD141 DONE', rec, flush=True)

if __name__ == '__main__':
    main()
