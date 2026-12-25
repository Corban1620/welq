"""exp150 Step 2: sequential 52-layer ultra P4aB16 build for 2.0/2.25/3.0 tiers.

Per layer:
  * BF16 teacher hidden stream X_t updated and H_t captured (192 cal windows = 393,216 tok = full cal_sc_muse)
  * incoming quantized hidden stream X_q passed through BF16 layer for H_q
  * H_seq = 0.80 H_q + 0.20 H_t (+ 1e-6 trace jitter) for WELQ Col256 solver, 32-step
    TB_circ, P4aB16 gammas=(0.45,0.20,0.08,0.03), mult=1.08, blend05;
  * matrices quantized at the locked true-MSE Lagrangian rates (2.0/2.5/3.0/4.0),
    packed atomically zero-pickle safetensors; bit_error==0 asserted immediately;
  * X_q propagated through the quantized layer before the next layer.
Shared non_layer BF16 embed/final norm and canonical H-weighted residual INT4 head are
installed once per tier. Resumable at layer boundaries.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, load_bf16_layer, layer_forward,
    rms_norm_weightless, EMBED_KEY, NORM_KEY, NORM_KEYS, PROJ_KEYS)
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import quantize_welq_batch, choose_blk
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs, _sha256_file

NSEQ = 192
WIN = 2048
HIDDEN = 6656
MATS = ['q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown']
HKEY = {'q': 'x1', 'k': 'x1', 'v': 'x1', 'agate': 'x1', 'o': 'o_in',
        'mgate': 'x2', 'mup': 'x2', 'mdown': 'd_in'}
H_KEYS = ('x1', 'o_in', 'x2', 'd_in')
TIER_SPECS = {'2.0': ('20', C.CKPT_20), '2.25': ('225', C.CKPT_225), '3.0': ('30', C.CKPT_30)}


def log(msg, **kw):
    print('[build150]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


def read_seq(mm, i, dev):
    a = np.array(mm[i], dtype=np.uint16)
    t = torch.from_numpy(a.view(np.int16)).to(dev).view(torch.bfloat16)
    return t


def write_seq(mm, i, y):
    yc = y.detach().to('cpu', dtype=torch.bfloat16).contiguous()
    mm[i] = yc.view(torch.int16).numpy().view(np.uint16)


def _codecs(dev):
    cache = {}
    def get(rate):
        r = round(float(rate), 2)
        if r not in cache:
            k, k2, L, nl = C.RATE_CODEC[r]
            cache[r] = Col256Codec(r, L, n_lut=nl, device=dev, build_dir=str(C.VBUILD), tb_mode=2)
        return cache[r]
    return get


def alloc_map(tier_tag):
    p = C.WORK / f'allocation150_{tier_tag}.json'
    return json.load(open(p))


def init_streams(snap, cfg, dev, tier_tag, force=False):
    shm_t = Path(f'/dev/shm/exp150_{tier_tag}_x_t.npy')
    shm_q = Path(f'/dev/shm/exp150_{tier_tag}_x_q.npy')
    shape = (NSEQ, WIN, HIDDEN)
    if force or not (shm_t.exists() and shm_q.exists()):
        cal = np.load(C.CAL_NPZ)['tokens']
        sel = [(b, w) for b in range(4) for w in range(48)]
        assert len(sel) == NSEQ
        mt = np.lib.format.open_memmap(str(shm_t), mode='w+', dtype=np.uint16, shape=shape)
        mq = np.lib.format.open_memmap(str(shm_q), mode='w+', dtype=np.uint16, shape=shape)
        st = MuseHFStore(snap, device=dev)
        emb = st.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
        for i, (b, w) in enumerate(sel):
            ids = torch.tensor(cal[b, w].astype(np.int64), device=dev)
            x = torch.nn.functional.embedding(ids, emb).to(torch.bfloat16)
            x = rms_norm_weightless(x, cfg.rms_norm_eps)
            xc = x.cpu().view(torch.int16).numpy().view(np.uint16)
            mt[i] = xc; mq[i] = xc
        del st, emb, mt, mq
        gc.collect(); torch.cuda.empty_cache()
        log('streams initialized', tier=tier_tag, nseq=NSEQ, tokens=NSEQ * WIN)
    else:
        log('streams resumed', tier=tier_tag)
    return (np.lib.format.open_memmap(str(shm_t), mode='r+'),
            np.lib.format.open_memmap(str(shm_q), mode='r+'))


def save_layer(ckpt, L, cfg, norms, matrices, alloc_l, meta_extra):
    obj = dict(layer=int(L), layer_type=cfg.layer_types[L], norms=norms, matrices=matrices,
               meta=dict(layer=int(L), layer_type=cfg.layer_types[L], rates=alloc_l,
                         bit_error_max=0.0, tb_mode=2, v2=True,
                         gamma_tag='P4aB16', gammas=list(C.GAMMA_P4), mult=C.MULT,
                         su_mode='blend05', p_bal=1.0, **meta_extra))
    tmp = ckpt / f'.layer_{L:02d}.safetensors.tmp'
    dst = ckpt / f'layer_{L:02d}.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'muse_glimmer_dense'})
    os.replace(tmp, dst)
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst), n_tensors=info['n_tensors'])


def write_non_layer(snap, cfg, ckpt, dev):
    st = MuseHFStore(snap, device=dev)
    emb = st.tensor(EMBED_KEY, device='cpu', dtype=torch.bfloat16).contiguous()
    fnorm = st.tensor(NORM_KEY, device='cpu', dtype=torch.bfloat16).contiguous()
    assert emb.shape == (cfg.vocab, cfg.hidden) and fnorm.shape == (cfg.hidden,)
    obj = dict(embed_tokens=emb, final_norm=fnorm,
               meta=dict(vocab=cfg.vocab, hidden=cfg.hidden,
                         final_norm_bytes=fnorm.numel() * 2,
                         embed_bytes=emb.numel() * 2, kind='muse_non_layer'))
    del st
    tmp = ckpt / '.non_layer.safetensors.tmp'; dst = ckpt / 'non_layer.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'model_family': 'muse_glimmer_dense'})
    os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    cmp = compare_structs(obj, got)
    assert cmp['pass_all'], cmp
    del got, obj, emb, fnorm
    gc.collect()
    log('non_layer saved', bytes=dst.stat().st_size, tier=str(ckpt.name))
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst),
                n_tensors=info['n_tensors'], bit_error=0.0,
                embed_tensor_bytes=2689662976, final_norm_tensor_bytes=13312)


def install_head(ckpt, head_rec):
    src = Path(head_rec['file'])
    dst = ckpt / 'lm_head_hwres_int4.safetensors'
    if dst.exists():
        assert dst.stat().st_size == src.stat().st_size and _sha256_file(dst) == _sha256_file(src)
        return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst),
                    tensor_bytes=int(head_rec['tensor_bytes']), bit_error=0.0)
    tmp = ckpt / '.lm_head_hwres_int4.safetensors.tmp'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst),
                tensor_bytes=int(head_rec['tensor_bytes']), bit_error=0.0)


@torch.no_grad()
def quant_group(names, wmat_cpu, Hgrp, rates, dev, get_codec, L, log=log):
    """Quantize a list of same-shape/same-H matrices individually or batched (E<=2, small)."""
    out_mats = {}; out_w = {}
    def one(name):
        rate = float(rates[name]['rate']); codec = get_codec(rate)
        hk = HKEY[name]; M, N = wmat_cpu[name].shape
        t0 = time.time()
        Wb = wmat_cpu[name].to(dev, dtype=torch.float32).unsqueeze(0).contiguous()
        H = Hgrp[hk]
        for attempt in range(3):
            try:
                r = quantize_welq_batch(Wb, H.unsqueeze(0), bpw=rate, n_lut=int(codec.n_lut),
                    codec=codec, blk=choose_blk(N), blk_out=128, mult=C.MULT, p_bal=1.0,
                    su_mode='blend05', gammas=C.GAMMA_P4, bpar=16, bsub=64)
                break
            except Exception as e:
                if attempt == 2: raise
                log(f'L{L} {name} retry {attempt+1} {type(e).__name__}: {str(e)[:100]}')
                idx = torch.arange(N, device=dev)
                H = Hgrp[hk]
                H[idx, idx] = H[idx, idx] * 1.02 + max(1e-9, 1e-4 * float(H.diagonal().mean().item()))
        stt = r['stats']
        assert float(stt['bit_error_max']) == 0.0, (L, name, stt)
        pk = r['packed'][0]
        if isinstance(pk, np.ndarray):
            pk = torch.from_numpy(np.ascontiguousarray(pk))
        packed = pk.contiguous()
        su = r['su'][0].contiguous().half().cpu()
        sv = r['sv'][0].contiguous().half().cpu()
        delta = torch.tensor([float(stt['Delta'][0])], dtype=torch.float32)
        assert packed.shape[0] == M // 256 and packed.shape[1] == N // 8
        tensor_bytes = int(packed.numel() * packed.element_size() + su.numel() * 2 + sv.numel() * 2 + 4)
        assert tensor_bytes == int(rates[name]['bytes']), (L, name, tensor_bytes, rates[name]['bytes'])
        out_mats[name] = dict(kind='welq', packed=packed.cpu(), su=su, sv=sv, Delta=delta,
            M=int(M), N=int(N), k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L),
            n_lut=int(codec.n_lut), bpw=float(rate), tb_mode=2, v2=True, bit_error=0.0,
            rms=float(stt['rms'][0]), maxd=float(stt['maxd'][0]),
            rms_h=float(stt.get('norm_ratio_h', [1.0])[0]),
            stored_bytes=tensor_bytes,
            su_fallback=bool(stt.get('su_fallback', [False])[0]))
        out_w[name] = r['W'][0].to(torch.bfloat16).contiguous()
        del Wb, r
        torch.cuda.empty_cache()
        log(f'L{L:02d} {name:5s} bpw {rate} bytes {tensor_bytes} rms {stt["rms"][0]} wall {time.time()-t0:.1f}s')
    # batch only small same-rate groups q+agate and k+v
    if len(names) == 2 and names in (['q', 'agate'], ['k', 'v'], ['mgate', 'mup']):
        r0 = float(rates[names[0]]['rate']); r1 = float(rates[names[1]]['rate'])
        hk0, hk1 = HKEY[names[0]], HKEY[names[1]]
        if abs(r0 - r1) < 1e-9 and hk0 == hk1:
            codec = get_codec(r0)
            M, N = wmat_cpu[names[0]].shape
            Wb = torch.stack([wmat_cpu[nm].to(dev, dtype=torch.float32) for nm in names], 0).contiguous()
            H2 = Hgrp[hk0].unsqueeze(0).expand(2, N, N).contiguous()
            t0 = time.time()
            for attempt in range(3):
                try:
                    r = quantize_welq_batch(Wb, H2, bpw=r0, n_lut=int(codec.n_lut), codec=codec,
                        blk=choose_blk(N), blk_out=128, mult=C.MULT, p_bal=1.0, su_mode='blend05',
                        gammas=C.GAMMA_P4, bpar=16, bsub=64)
                    break
                except Exception as e:
                    if attempt == 2: raise
                    log(f'L{L} batch {names} retry {attempt+1} {type(e).__name__}: {str(e)[:100]}')
                    idx = torch.arange(N, device=dev)
                    Hgrp[hk0][idx, idx] = Hgrp[hk0][idx, idx] * 1.02 + max(1e-9, 1e-4 * float(Hgrp[hk0].diagonal().mean().item()))
                    H2 = Hgrp[hk0].unsqueeze(0).expand(2, N, N).contiguous()
            stt = r['stats']
            assert float(stt['bit_error_max']) == 0.0, (L, names, stt)
            for ei, name in enumerate(names):
                pk = r['packed'][ei]
                if isinstance(pk, np.ndarray): pk = torch.from_numpy(np.ascontiguousarray(pk))
                packed = pk.contiguous()
                su = r['su'][ei].contiguous().half().cpu(); sv = r['sv'][ei].contiguous().half().cpu()
                delta = torch.tensor([float(stt['Delta'][ei])], dtype=torch.float32)
                tensor_bytes = int(packed.numel() * packed.element_size() + su.numel() * 2 + sv.numel() * 2 + 4)
                assert tensor_bytes == int(rates[name]['bytes']), (L, name, tensor_bytes)
                out_mats[name] = dict(kind='welq', packed=packed.cpu(), su=su, sv=sv, Delta=delta,
                    M=int(M), N=int(N), k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L),
                    n_lut=int(codec.n_lut), bpw=float(r0), tb_mode=2, v2=True, bit_error=0.0,
                    rms=float(stt['rms'][ei]), maxd=float(stt['maxd'][ei]),
                    rms_h=float(stt.get('norm_ratio_h', [1.0]*2)[ei]),
                    stored_bytes=tensor_bytes,
                    su_fallback=bool(stt.get('su_fallback', [False]*2)[ei]))
                out_w[name] = r['W'][ei].to(torch.bfloat16).contiguous()
            del Wb, H2, r; torch.cuda.empty_cache()
            log(f'L{L:02d} {names} BATCH bpw {r0} wall {time.time()-t0:.1f}s')
            return out_mats, out_w
    for nm in names:
        one(nm)
    return out_mats, out_w


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0'], required=True)
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=52)
    args = ap.parse_args()
    tier = args.tier; tag, ckpt = TIER_SPECS[tier]
    t_all = time.time()
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    alloc = alloc_map(tier)
    res_out = C.RES / f'step2_build_{tag}.jsonl'
    if args.reset and res_out.exists(): res_out.unlink()
    if args.reset and ckpt.exists():
        for p in ckpt.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
    ckpt.mkdir(parents=True, exist_ok=True)
    prog_path = C.WORK / f'progress150_{tag}.json'
    if args.reset and prog_path.exists(): prog_path.unlink()
    head_rec = C.rows(C.RES / 'step0_head150.jsonl')[-1]
    files = {}
    if not (ckpt / 'non_layer.safetensors').exists():
        files['non_layer.safetensors'] = write_non_layer(snap, cfg, ckpt, dev)
    files['lm_head_hwres_int4.safetensors'] = install_head(ckpt, head_rec)
    mt, mq = init_streams(snap, cfg, dev, tag, force=args.reset)
    start = 0; cum_bytes = 0; layer_files = {}
    if prog_path.exists() and not args.reset:
        pr = json.load(open(prog_path))
        start = int(pr['next_layer']); cum_bytes = int(pr['cumulative_matrix_bytes'])
        layer_files = pr.get('files', {})
        for L in range(start):
            assert (ckpt / f'layer_{L:02d}.safetensors').exists(), (L, start)
        log('RESUME', tier=tier, start=start, cum_bytes=cum_bytes)
    get_codec = _codecs(dev)
    pos = torch.arange(WIN, device=dev, dtype=torch.long)
    for L in range(start, min(cfg.n_layers, start + args.max_layers)):
        tl = time.time(); torch.cuda.empty_cache()
        layer_alloc = alloc['layers'][str(L)]
        st = MuseHFStore(snap, device=dev)
        w = load_bf16_layer(st, L, device=dev, dtype=None)
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        del st
        norms_cpu = {k: w[k].detach().to('cpu', dtype=torch.bfloat16).contiguous() for k in NORM_KEYS}
        # teacher stream X_t update + H_t
        Ht = {}
        for k in H_KEYS:
            n = 4096 if k == 'o_in' else (19968 if k == 'd_in' else 6656)
            Ht[k] = torch.zeros(n, n, dtype=torch.float32, device=dev)
        t0 = time.time()
        for i in range(NSEQ):
            x = read_seq(mt, i, dev)
            y = layer_forward(x, w, cfg, L, pos, accum=Ht)
            write_seq(mt, i, y)
            del x, y
        th = time.time() - t0
        Hq = {k: torch.zeros_like(Ht[k]) for k in H_KEYS}
        t0 = time.time()
        for i in range(NSEQ):
            x = read_seq(mq, i, dev)
            _ = layer_forward(x, w, cfg, L, pos, accum=Hq)
            del x, _
        tq = time.time() - t0
        jitter = {}
        for k in H_KEYS:
            N = Hq[k].shape[0]
            Hq[k].mul_(0.80); Hq[k].add_(Ht[k], alpha=0.20); del Ht[k]
            idx = torch.arange(N, device=dev)
            dmean = float(Hq[k].diagonal().mean().item())
            eps = max(1e-10, 1e-6 * dmean)
            Hq[k][idx, idx] += eps
            jitter[k] = dict(eps=eps, diag_mean=dmean)
            del idx
        del Ht
        Hseq = Hq
        wmat_cpu = {k: v.detach().to('cpu', dtype=torch.bfloat16).contiguous() for k, v in w.items() if k in PROJ_KEYS}
        del w; gc.collect(); torch.cuda.empty_cache()
        log(f'LAYER {L:02d} hessians', tier=tier, th=round(th, 1), tq=round(tq, 1), type=cfg.layer_types[L])
        # quantize groups; free Hessians once all owner matrices done
        matrices = {}; wq_hat = {}
        total_layer_bytes = 0
        groups = [['q', 'agate'], ['k', 'v'], ['o'], ['mgate', 'mup'], ['mdown']]
        h_remaining = {'x1': 2, 'o_in': 1, 'x2': 2, 'd_in': 1}  # owner counts after q+agate=1
        for gi, grp in enumerate(groups):
            grp = [g for g in grp if g not in matrices]
            if not grp: continue
            d_in_bak = None
            same_rate_big = (grp == ['mgate', 'mup'] and
                             abs(float(layer_alloc['mgate']['rate']) - float(layer_alloc['mup']['rate'])) < 1e-9)
            if same_rate_big:
                # free the 1.59 GB down-projection Hessian while the 2x mgate/mup batch runs
                d_in_bak = Hseq.pop('d_in').to('cpu', non_blocking=True).pin_memory()
                torch.cuda.empty_cache()
            om, ow = quant_group(grp, wmat_cpu, Hseq, layer_alloc, dev, get_codec, L, log)
            if d_in_bak is not None:
                Hseq['d_in'] = d_in_bak.to(dev, non_blocking=True)
                del d_in_bak
            matrices.update(om); wq_hat.update(ow)
            for nm in grp:
                total_layer_bytes += int(om[nm]['stored_bytes'])
            # free no-longer-needed Hessians
            needed = set(HKEY[nm] for nm in MATS if nm not in matrices)
            for k in list(Hseq.keys()):
                if k not in needed:
                    del Hseq[k]
            torch.cuda.empty_cache()
        assert len(matrices) == 8
        del Hseq
        gc.collect(); torch.cuda.empty_cache()
        meta_extra = dict(cum_before=cum_bytes, matrix_bytes=int(total_layer_bytes),
                          hessians=dict(th=round(th, 1), tq=round(tq, 1), jitter=jitter),
                          cal_tokens=NSEQ * WIN, cal_windows=NSEQ,
                          cal_source='cal_sc_muse 4x48x2048 windows (full locked calibration)',
                          hseq_formula='0.80*Hq + 0.20*Ht')
        lf = save_layer(ckpt, L, cfg, norms_cpu, matrices, layer_alloc, meta_extra)
        cum_bytes += total_layer_bytes
        layer_files[lf['file']] = lf
        # update X_q through quantized layer
        t0 = time.time()
        wq = {k: norms_cpu[k].to(dev, dtype=torch.bfloat16) for k in NORM_KEYS}
        wq.update({k: v.to(dev, dtype=torch.bfloat16) for k, v in wq_hat.items()})
        del wq_hat
        for i in range(NSEQ):
            x = read_seq(mq, i, dev)
            y = layer_forward(x, wq, cfg, L, pos)
            write_seq(mq, i, y)
            del x, y
        tqhat = time.time() - t0
        del wq, norms_cpu, matrices
        gc.collect(); torch.cuda.empty_cache()
        prog = dict(next_layer=L + 1, cumulative_matrix_bytes=int(cum_bytes),
                    cumulative_layer_tensor_bytes=int(cum_bytes + (L + 1) * 4 * 6656 * 2),
                    files=layer_files, non_layer='non_layer.safetensors',
                    lm_head='lm_head_hwres_int4.safetensors', tier=tier)
        tmp = prog_path.with_suffix('.tmp'); tmp.write_text(json.dumps(prog, indent=1, sort_keys=True)); os.replace(tmp, prog_path)
        C.append(res_out, dict(kind='build_layer150', tier=tier, layer=L, layer_type=cfg.layer_types[L],
                               rates={k: float(layer_alloc[k]['rate']) for k in MATS},
                               matrix_bytes=int(total_layer_bytes),
                               cumulative_matrix_bytes=int(cum_bytes),
                               hessian_s=round(th + tq, 2), quant_hat_update_s=round(tqhat, 1),
                               layer_wall_s=round(time.time() - tl, 1),
                               bit_error_max=0.0, file=lf['file'], file_bytes=lf['bytes'],
                               gamma_tag='P4aB16', gammas=list(C.GAMMA_P4), mult=C.MULT))
        log(f'LAYER {L:02d} DONE', tier=tier, bytes=total_layer_bytes, cum=cum_bytes,
            wall=round(time.time() - tl, 1))
    del mt, mq; gc.collect(); torch.cuda.empty_cache()
    log('BUILD STAGE DONE', tier=tier, layers_done=min(52, start + args.max_layers),
        cum_matrix_bytes=cum_bytes, wall_s=round(time.time() - t_all, 1))


if __name__ == '__main__':
    main()
