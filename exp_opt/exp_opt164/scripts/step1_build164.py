"""exp151 Step 1d: crash-resumable 52-layer ultra Cascade-3 build for 2.0/2.25/2.5 tiers.

Per tier uses locked allocation164_{tier}.json:
  * spine/shared: H-aware INT8 LDLQ+BCD (8 bpw) or cell-balanced WELQ Col128 4.0 bpw;
  * 5,888 routed experts: smooth Col128 rates {1.5,1.75,2.0,2.25,2.5,2.75,3.0,3.5};
  * calibration zero-leakage cal_sc_cascade3 (4 buckets x w windows x 2048);
    H_seq = 0.80 H_q + 0.20 H_t, per-expert routed-token Hessians for up+down;
  * P4aB16 gammas, mult=1.04, su_mode=blend05, blend05; atomic zero-pickle safetensors.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, shutil, ctypes
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS,
                                    IN_PROJ_OUT, DT_ROWS, TOP_K)
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, _sha256_file

try:
    _LIBC = ctypes.CDLL('libc.so.6'); _LIBC.malloc_trim(0)
except Exception:
    _LIBC = None

DEV = 'cuda:0'
GAM4 = tuple(GAM_R0)
BD = str(C.VBUILD)
TIER_NAMES = {'2.0': '2.0', '2.25': '2.25', '2.5': '2.5'}
SPINE_ALIAS = {
    'mamba_in_proj': 'in_proj_q', 'mamba_out_proj': 'out_proj',
    'attn_q_proj': 'q_proj', 'attn_k_proj': 'k_proj', 'attn_v_proj': 'v_proj', 'attn_o_proj': 'o_proj',
    'shared_up': 'shared_up', 'shared_down': 'shared_down',
}
FILE_TO_ALLOC = {v: k for k, v in SPINE_ALIAS.items()}


def log(msg, **kw):
    try:
        with open('/proc/self/statm') as _f:
            rss = int(_f.read().split()[1]) * 4096 / 2**30
        kw = dict(kw, rss_gb=round(rss, 2), gpu_alloc_gb=round(torch.cuda.memory_allocated()/2**30, 2),
                  gpu_res_gb=round(torch.cuda.memory_reserved()/2**30, 2))
    except Exception:
        pass
    print('[build151]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


@torch.no_grad()
def int8_ldlq_rows(W, H, passes=2, damp=1e-3, refit=True):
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
        corr = (Lc[j + 1:, j] @ r[j + 1:]) if j < N - 1 else torch.zeros(M, device=Wf.device)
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


_codecs = {}
def get_codec(rate):
    r = round(float(rate), 2)
    if r not in _codecs:
        _codecs[r] = Col128Codec(r, None, n_lut=1024, device=DEV, build_dir=BD, tb_mode=2)
    return _codecs[r]


def quant_col128_single(W, H, rate):
    """Quantize one spine/shared [M,N] matrix with Col128 (e.g. 4.0 bpw)."""
    codec = get_codec(rate); t0 = time.time()
    B = 1
    Wb = W.detach().float().unsqueeze(0).to(DEV).contiguous()
    Hb = H.detach().float().unsqueeze(0).to(DEV).contiguous()
    r = quantize_welq_batch(Wb, Hb, bpw=float(rate), n_lut=1024, codec=codec, mult=C.MULT,
                            gammas=GAM4, bpar=16, su_mode='blend05', blk=128, blk_out=128)
    st = r['stats']; assert float(st['bit_error_max']) == 0.0
    packed = torch.from_numpy(np.ascontiguousarray(r['packed'][0])).to(torch.uint16).contiguous().clone()
    su = r['su'][0].to(torch.float16).contiguous().cpu()
    sv = r['sv'][0].to(torch.float16).contiguous().cpu()
    Delta = torch.tensor([float(st['Delta'][0])], dtype=torch.float32)
    deq = r['W'][0].to(torch.bfloat16).contiguous()
    M, N = int(W.shape[0]), int(W.shape[1])
    info = dict(rate=float(rate), M=M, N=N, k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L),
                n_lut=1024, bpw=float(rate), blk=128, blk_out=128, tb_mode=2,
                rms=float(st['rms'][0]), maxd=float(st['maxd'][0]),
                norm_ratio_h=float(st['norm_ratio_h'][0]), iter0_rms=float(st['iter0_rms'][0]),
                damp=float(st['damp'][0]), bit_error=0.0,
                packed_bytes=int(packed.numel()*2), su_bytes=int(su.numel()*2),
                sv_bytes=int(sv.numel()*2), delta_bytes=4,
                p4a16=True, gammas=list(GAM4), wall_s=round(time.time()-t0, 2))
    obj = dict(packed=packed, su=su, sv=sv, Delta=Delta)
    del r, Wb, Hb
    torch.cuda.empty_cache()
    return obj, deq, info


def quant_batch(Wb, Hb, rate, blk=128, blk_out=128):
    codec = get_codec(rate); t0 = time.time(); B = Wb.shape[0]
    r = quantize_welq_batch(Wb, Hb, bpw=float(rate), n_lut=1024, codec=codec, mult=1.04,
                            gammas=GAM4, bpar=16, su_mode='blend05', blk=int(blk), blk_out=int(blk_out))
    st = r['stats']; assert float(st['bit_error_max']) == 0.0
    outs = []
    for i in range(B):
        packed = torch.from_numpy(np.ascontiguousarray(r['packed'][i])).to(torch.uint16).contiguous().clone()
        su = r['su'][i].to(torch.float16).contiguous()
        sv = r['sv'][i].to(torch.float16).contiguous()
        Delta = torch.tensor([float(st['Delta'][i])], dtype=torch.float32)
        deq = r['W'][i].to(torch.bfloat16)
        info = dict(rate=float(rate), M=int(st['M']), N=int(st['N']), k=int(codec.k0),
                    k_alt=int(codec.k1), L=int(codec.L), n_lut=1024, bpw=float(rate),
                    blk=int(blk), blk_out=int(blk_out), tb_mode=2, rms=float(st['rms'][i]), maxd=float(st['maxd'][i]),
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


def save_layer_file(ckpt, L, obj):
    tmp = ckpt / f'.layer_{L:02d}.safetensors.tmp'; dst = ckpt / f'layer_{L:02d}.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'nemotron_h'})
    os.replace(tmp, dst)
    return dict(file=dst.name, bytes=int(dst.stat().st_size), n_tensors=info['n_tensors'], sha256=_sha256_file(dst))


def save_streams(sdir, X_t, X_q, L):
    sdir.mkdir(parents=True, exist_ok=True)
    for name, X in (('X_t', X_t), ('X_q', X_q)):
        arr = X.detach().cpu().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
        tmp = sdir / f'.{name}_{L:02d}.npy'; np.save(str(tmp), arr)
        os.replace(str(tmp), sdir / f'{name}_{L:02d}.npy')
    for name in ('X_t', 'X_q'):
        for f in sdir.glob(f'{name}_*.npy'):
            try:
                ll = int(f.stem.split('_')[-1])
                if ll < L - 1: f.unlink()
            except Exception:
                pass


def load_streams(sdir, L):
    out = []
    for name in ('X_t', 'X_q'):
        arr = np.load(sdir / f'{name}_{L:02d}.npy')
        out.append(torch.from_numpy(arr.view(np.int16)).to(DEV).view(torch.bfloat16).contiguous())
    return out[0], out[1]


def spine_alloc(alloc_l, file_name, L):
    key = FILE_TO_ALLOC.get(file_name, file_name)
    return alloc_l[key]


@torch.no_grad()
def quant_spine_by_alloc(w_bf, name_file, Huse, alloc_l, L, logf):
    ent = spine_alloc(alloc_l, name_file, L)
    W = w_bf[name_file] if name_file in w_bf else w_bf[SPINE_ALIAS_INV(file_name)]
    return ent, W


def SPINE_ALIAS_INV(x):
    return x


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=list(TIER_NAMES), required=True)
    ap.add_argument('--win-per-bucket', type=int, default=8)
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=52)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--ldlq-passes', type=int, default=2)
    ap.add_argument('--ldlq-damp', type=float, default=1e-3)
    args = ap.parse_args()
    tier = args.tier; ckpt = C.CKPT[tier]
    t_all = time.time(); cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    alloc_path = C.WORK / f'allocation164_{tier}.json'
    alloc = json.load(open(alloc_path))
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None, 'BF16 pull missing'
    torch.set_grad_enabled(False)
    wpb = int(args.win_per_bucket); assert 1 <= wpb <= 63
    nwin = 4 * wpb
    ckpt.mkdir(parents=True, exist_ok=True)
    build_meta = C.WORK / f'build_meta164_{tier}'; build_meta.mkdir(parents=True, exist_ok=True)
    stream_dir = C.WORK / f'streams164_{tier}'
    prog_path = C.WORK / f'progress164_{tier}.json'
    out_log = C.RES / f'step1_build164_{tier}.jsonl'
    if args.reset:
        for p in ckpt.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
        for p in build_meta.glob('layer_*.json'): p.unlink()
        if stream_dir.exists(): shutil.rmtree(stream_dir)
        if prog_path.exists(): prog_path.unlink()
        if out_log.exists(): out_log.unlink()
    prog = json.load(open(prog_path)) if prog_path.exists() else dict(done=-1, win_per_bucket=wpb)
    assert int(prog.get('win_per_bucket', wpb)) == wpb, (prog, wpb)
    start = int(prog['done']) + 1
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL_NPZ)['tokens']
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    if start == 0 or not (stream_dir / f'X_t_{start-1:02d}.npy').exists():
        emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
        X_t = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=DEV)
        for i, (b, w) in enumerate(sel):
            ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(DEV)
            X_t[i] = F.embedding(ids, emb).to(torch.bfloat16)
        del emb; store.close_files(); X_q = X_t.clone(); start = 0
        log('initialized streams', tier=tier, windows=nwin, tokens=nwin*2048)
    else:
        X_t, X_q = load_streams(stream_dir, start - 1)
        log('resumed streams', tier=tier, start=start, windows=nwin)
    torch.cuda.empty_cache()
    with open(out_log, 'a') as flog:
        for L in range(start, cfg.n_layers):
            tl = time.time(); typ = cfg.layer_types[L]
            raw = store.load_layer(L, device=DEV); store.close_files()
            w_bf = canonical_from_raw(raw, L); del raw
            alloc_l = alloc['layers'][str(L)]
            layer_rec = dict(kind='build_layer164', tier=tier, layer=L, type=typ, rates={},
                             spine_formats={})
            int8 = {}; welq_spine = {}; deq = {}

            def q_spine(name_file, W, H, M, N):
                ent = spine_alloc(alloc_l, name_file, L)
                if ent['kind'] == 'int8':
                    q8, sc, dq = int8_ldlq_rows(W, H, passes=args.ldlq_passes, damp=args.ldlq_damp)
                    int8[name_file] = dict(q=q8, scale=sc)
                    dq = dq.to(DEV, dtype=torch.bfloat16).contiguous()
                    nb = int(q8.numel() + sc.numel()*2)
                    assert nb == int(ent['bytes']), (L, name_file, nb, ent['bytes'])
                    layer_rec['spine_formats'][name_file] = 'int8'
                    layer_rec['rates'][name_file] = 'int8'
                elif ent['kind'] == 'col128':
                    obj, dq, info = quant_col128_single(W, H, float(ent['rate']))
                    dq = dq.to(DEV, dtype=torch.bfloat16).contiguous()
                    welq_spine[name_file] = dict(obj, **{k: info[k] for k in
                        ('rate', 'M', 'N', 'k', 'k_alt', 'L', 'n_lut', 'bpw', 'blk', 'blk_out',
                         'tb_mode', 'rms', 'maxd', 'norm_ratio_h', 'p4a16', 'gammas')},
                        kind='welq', bit_error=0.0)
                    nb = int(obj['packed'].numel()*2 + obj['su'].numel()*2 + obj['sv'].numel()*2 + 4)
                    assert nb == int(ent['bytes']), (L, name_file, nb, ent['bytes'])
                    layer_rec['spine_formats'][name_file] = 'col128'
                    layer_rec['rates'][name_file] = float(ent['rate'])
                else:
                    raise ValueError(ent)
                deq[name_file] = dq
                return dq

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
                q_spine('in_proj_q', w_bf['in_proj'][:10240], H_in, 10240, HIDDEN)
                q_spine('out_proj', w_bf['out_proj'], H_out, HIDDEN, MAMBA_DIM)
                fixed = dict(norm=w_bf['block_norm'].cpu(), in_proj_dt=w_bf['in_proj'][10240:].cpu().contiguous(),
                             conv1d_w=w_bf['conv1d_w'].cpu(), conv1d_b=w_bf['conv1d_b'].cpu(),
                             dt_bias=w_bf['dt_bias'].cpu(), A_log=w_bf['A_log'].cpu(), D=w_bf['D'].cpu(),
                             mixer_norm=w_bf['mixer_norm'].cpu())
                w_q = dict(block_norm=w_bf['block_norm'], in_proj_q=deq['in_proj_q'],
                           in_proj_dt=w_bf['in_proj'][10240:].contiguous(),
                           conv1d_w=w_bf['conv1d_w'], conv1d_b=w_bf['conv1d_b'],
                           dt_bias=w_bf['dt_bias'], A_log=w_bf['A_log'], D=w_bf['D'],
                           mixer_norm=w_bf['mixer_norm'], out_proj=deq['out_proj'])
                for i in range(nwin):
                    x = X_q[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    scan = mamba_ssd_scan(h, w_q, cfg); out = F.linear(scan, deq['out_proj'])
                    X_q[i] = x + out; del h, scan, out
                layer_rec['spine_bytes'] = int(sum(e['bytes'] for k, e in alloc_l.items()
                                                   if k in FILE_TO_ALLOC.values()))
                del H_in, H_out, w_q, deq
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
                q_spine('q_proj', w_bf['q_proj'], H_in, 4096, HIDDEN)
                q_spine('k_proj', w_bf['k_proj'], H_in, 256, HIDDEN)
                q_spine('v_proj', w_bf['v_proj'], H_in, 256, HIDDEN)
                q_spine('o_proj', w_bf['o_proj'], H_o, HIDDEN, 4096)
                fixed = dict(norm=w_bf['block_norm'].cpu())
                w_q = dict(block_norm=w_bf['block_norm'], q_proj=deq['q_proj'], k_proj=deq['k_proj'],
                           v_proj=deq['v_proj'], o_proj=deq['o_proj'])
                for i in range(nwin):
                    x = X_q[i]; h = rms_norm(x, w_q['block_norm'], cfg.rms_norm_eps)
                    o = attention_o_input(h, w_q, cfg); out = F.linear(o, w_q['o_proj']); X_q[i] = x + out
                    del h, o, out
                layer_rec['spine_bytes'] = int(sum(e['bytes'] for k, e in alloc_l.items()
                                                   if k in FILE_TO_ALLOC.values()))
                del H_in, H_o, w_q, deq
            elif typ == 'moe':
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
                    for bi in range(0, len(ids), args.batch):
                        be = ids[bi:bi + args.batch]; B = len(be)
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
                        tq = time.time(); outs = quant_batch(Wb, Hb, rate, blk=128, blk_out=64); del Wb, Hb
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
                    for bi in range(0, len(ids), args.batch):
                        be = ids[bi:bi + args.batch]; B = len(be)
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
                        tq = time.time(); outs = quant_batch(Wb, Hb, rate, blk=64, blk_out=128); del Wb, Hb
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
                                                   if k in FILE_TO_ALLOC.values()))
                layer_rec['expert_wall_s'] = round(time.time() - t_moe, 1)
                layer_rec['spine_quant'] = f'mixed_int8_col128_ldlq_bcd{args.ldlq_passes}'
                del hb_q, ti_q, tw_q, shared_out_q, deq_up, deq_dn, deq
            else:
                raise ValueError(typ)
            if w_bf is not None: del w_bf
            store.close_files(); gc.collect(); torch.cuda.empty_cache()
            obj = dict(fixed=fixed, int8=int8, welq_spine=welq_spine, welq=(welq if typ == 'moe' else {}),
                       layer=int(L), layer_type=typ,
                       meta=dict(layer=int(L), layer_type=typ))
            info = save_layer_file(ckpt, L, obj); del obj
            layer_rec.update(file=info['file'], file_bytes=info['bytes'], n_tensors=info['n_tensors'],
                             sha256=info['sha256'], wall_s=round(time.time() - tl, 1))
            (build_meta / f'layer_{L:02d}.json').write_text(json.dumps(layer_rec, sort_keys=True))
            save_streams(stream_dir, X_t, X_q, L)
            prog = dict(done=L, win_per_bucket=wpb, windows=nwin, tokens=nwin*2048,
                        last_file=info['file'], ts=time.time())
            tmp = prog_path.with_suffix('.tmp'); tmp.write_text(json.dumps(prog, sort_keys=True))
            os.replace(tmp, prog_path)
            flog.write(json.dumps(layer_rec, sort_keys=True) + '\n'); flog.flush()
            gc.collect(); torch.cuda.empty_cache()
            if _LIBC is not None: _LIBC.malloc_trim(0)
            log(f'L{L:02d} {typ} done', wall=round(time.time() - tl, 1), file_bytes=info['bytes'])
            del layer_rec
            if typ == 'moe':
                del welq, welq_up, welq_dn, exp_meta
            if L + 1 >= args.max_layers: break
    rec = dict(kind='build_summary164', tier=tier, layers=int(prog['done']) + 1, windows=nwin,
               tokens=nwin*2048, wall_s=round(time.time() - t_all, 1), status='PASS',
               cal='cal_sc_cascade3', ldlq_passes=int(args.ldlq_passes), ldlq_damp=float(args.ldlq_damp),
               batch=int(args.batch))
    C.append(C.RES / f'step1_build_{tier}_summary.jsonl', rec)
    print('BUILD164 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
