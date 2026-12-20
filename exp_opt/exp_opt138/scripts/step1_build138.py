"""exp138 Step 1: sequential 52-layer WELQ-Muse-Glimmer-1.5-30B-2.5bpw build.

Per layer L:
  * BF16 teacher hidden stream X_t (64 balanced cal windows = 131,072 tokens) updated
    and Hessians H_t captured through the BF16 layer.
  * BF16 layer applied to quantized-model incoming hidden stream X_q to capture H_q.
  * H_seq = 0.80 H_q + 0.20 H_t (plus 1e-6 trace jitter) used by the WELQ P2B16
    gamma=[0.35,0.06], mult=1.04, blend05, 32-step TB_circ solver.
  * All 8 linear matrices quantized at locked per-matrix allocation rates (rate map from
    allocate138.py, total exact bytes <= Honkware 2.5bpw text matrix ceiling); norms exact
    BF16; packed + scales + Delta saved atomically as zero-pickle layer_XX.safetensors.
  * Quantized hidden stream X_q updated through the dequantized quantized layer.
Hidden streams live in /dev/shm memmaps; progress.json makes the build resumable at
layer boundaries. Also saves non_layer.safetensors (embed_tokens BF16 + final norm) and
lm_head_int6.safetensors (INT6 row-symmetric, <= Honkware lm_head bytes).
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import numpy as np, torch
import common138 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, load_bf16_layer, layer_forward,
    rms_norm_weightless, EMBED_KEY, NORM_KEY, HEAD_KEY, NORM_KEYS, PROJ_KEYS,
    pack_int6_rows)
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import quantize_welq_batch, choose_blk
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs

EXPECTED_MATRIX_CEIL = 7_876_765_312
NSEQ = 64
WIN = 2048
HIDDEN = 6656
MATS = ['q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown']
HKEY = {'q': 'x1', 'k': 'x1', 'v': 'x1', 'agate': 'x1', 'o': 'o_in',
        'mgate': 'x2', 'mup': 'x2', 'mdown': 'd_in'}
GAMMAS = (0.35, 0.06)
MULT = 1.04
H_KEYS = ('x1', 'o_in', 'x2', 'd_in')


def log(msg, **kw):
    print('[build138]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


def read_seq(mm, i, dev):
    a = np.array(mm[i], dtype=np.uint16)
    t = torch.from_numpy(a.view(np.int16)).to(dev).view(torch.bfloat16)
    return t


def write_seq(mm, i, y):
    yc = y.detach().to('cpu', dtype=torch.bfloat16).contiguous()
    mm[i] = yc.view(torch.int16).numpy().view(np.uint16)


def _codecs(dev):
    bd = str(C.WORK / 'extbuild_viterbi138')
    cache = {}

    def get(rate):
        r = float(rate)
        if r not in cache:
            n_lut = 128 if abs(r - 2.0) < 1e-9 else 1024
            cache[r] = Col256Codec(r, None, n_lut=n_lut, device=dev, build_dir=bd, tb_mode=2)
        return cache[r]
    return get


def alloc_map():
    d = json.load(open(C.WORK / 'allocation138.json'))
    assert d['total_matrix_bytes'] <= EXPECTED_MATRIX_CEIL
    return d


def init_streams(snap, cfg, dev, force=False):
    shm_t = Path('/dev/shm/exp138_x_t.npy')
    shm_q = Path('/dev/shm/exp138_x_q.npy')
    shape = (NSEQ, WIN, HIDDEN)
    if force or not (shm_t.exists() and shm_q.exists()):
        cal = np.load(C.CAL / 'cal_bal_muse.npz')['tokens']
        sel = [(b, w) for b in range(4) for w in range(16)]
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
        del st, emb
        del mt, mq
        gc.collect(); torch.cuda.empty_cache()
        log('streams initialized', nseq=NSEQ, tokens=NSEQ * WIN)
    else:
        log('streams resumed from /dev/shm')
    return np.lib.format.open_memmap(str(shm_t), mode='r+'), np.lib.format.open_memmap(str(shm_q), mode='r+')


def save_layer(L, cfg, norms, matrices, alloc_l, meta_extra):
    obj = dict(
        layer=int(L), layer_type=cfg.layer_types[L],
        norms=norms, matrices=matrices,
        meta=dict(layer=int(L), layer_type=cfg.layer_types[L], rates=alloc_l,
                  bit_error_max=0.0, tb_mode=2, v2=True, gammas=list(GAMMAS), mult=MULT,
                  su_mode='blend05', p_bal=1.0, gamma_tag='P2B16', **meta_extra),
    )
    tmp = C.CKPT / f'.layer_{L:02d}.safetensors.tmp'
    dst = C.CKPT / f'layer_{L:02d}.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'muse_glimmer_dense'})
    os.replace(tmp, dst)
    # recompute file info from final path
    from welq.io.checkpoint import _sha256_file
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst),
                n_tensors=info['n_tensors'])


def write_non_layer(snap, cfg, dev):
    st = MuseHFStore(snap, device=dev)
    emb = st.tensor(EMBED_KEY, device='cpu', dtype=torch.bfloat16).contiguous()
    fnorm = st.tensor(NORM_KEY, device='cpu', dtype=torch.bfloat16).contiguous()
    assert emb.shape == (cfg.vocab, cfg.hidden) and fnorm.shape == (cfg.hidden,)
    obj = dict(embed_tokens=emb, final_norm=fnorm,
               meta=dict(vocab=cfg.vocab, hidden=cfg.hidden, final_norm_bytes=fnorm.numel() * 2,
                         embed_bytes=emb.numel() * 2, kind='muse_non_layer'))
    del st
    tmp = C.CKPT / '.non_layer.safetensors.tmp'
    dst = C.CKPT / 'non_layer.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'model_family': 'muse_glimmer_dense'})
    os.replace(tmp, dst)
    # immediate strict load check
    got = load_struct_safetensors(dst)
    cmp = compare_structs(obj, got)
    assert cmp['pass_all'], cmp
    del got, obj, emb, fnorm
    gc.collect()
    from welq.io.checkpoint import _sha256_file
    log('non_layer saved', bytes=dst.stat().st_size, embed_bytes=2_689_662_976, cmp=cmp['bit_error'])
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst),
                n_tensors=info['n_tensors'], bit_error=0.0,
                embed_tensor_bytes=2_689_662_976, final_norm_tensor_bytes=6656 * 2)


def write_lm_head(snap, cfg, dev):
    st = MuseHFStore(snap, device=dev)
    Wcpu = st.tensor(HEAD_KEY, device='cpu', dtype=torch.bfloat16)
    assert tuple(Wcpu.shape) == (cfg.vocab, cfg.hidden)
    t0 = time.time()
    payload = torch.empty((cfg.vocab, cfg.hidden * 6 // 8), dtype=torch.uint8)
    scales = torch.empty((cfg.vocab,), dtype=torch.float16)
    CHUNK = 4096
    from welq.models.muse_glimmer import unpack_int6_rows
    chk_err = 0.0; chk_sample = None
    for r0 in range(0, cfg.vocab, CHUNK):
        r1 = min(cfg.vocab, r0 + CHUNK)
        Wc = Wcpu[r0:r1].to(dev, dtype=torch.float32)
        pc, sc, deq, be = pack_int6_rows(Wc)
        assert be == 0.0, (r0, be)
        payload[r0:r1].copy_(pc.cpu()); scales[r0:r1].copy_(sc.cpu())
        chk_err = max(chk_err, float(be))
        if r0 == 0:
            chk_sample = (pc[:8].cpu().clone(), sc[:8].cpu().clone(), deq[:8].cpu().clone())
        del Wc, pc, sc, deq
        torch.cuda.empty_cache()
    # independent reload check on sample rows + all chunk bit_error 0
    pc8, sc8, deq8 = chk_sample
    chk = unpack_int6_rows(pc8, sc8).to(torch.bfloat16)
    assert torch.equal(chk, deq8), 'int6 reload mismatch'
    assert chk_err == 0.0
    obj = dict(payload=payload.contiguous(), scales=scales.contiguous(),
               meta=dict(rows=cfg.vocab, cols=cfg.hidden, payload_bytes=int(payload.numel()),
                         scales_bytes=int(scales.numel() * 2), bits=6, head_bits=6,
                         format='int6_row_symmetric', bit_error=0.0))
    del Wcpu, payload, scales, st
    gc.collect(); torch.cuda.empty_cache()
    tmp = C.CKPT / '.lm_head_int6.safetensors.tmp'
    dst = C.CKPT / 'lm_head_int6.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'model_family': 'muse_glimmer_dense'})
    os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    cmp = compare_structs(obj, got)
    assert cmp['pass_all'], cmp
    del got, obj
    from welq.io.checkpoint import _sha256_file
    tensor_bytes = cfg.vocab * cfg.hidden * 6 // 8 + cfg.vocab * 2
    log('lm_head saved', bytes=dst.stat().st_size, tensor_bytes=tensor_bytes, wall_s=round(time.time() - t0, 1))
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst),
                n_tensors=info['n_tensors'], bit_error=0.0,
                payload_bytes=cfg.vocab * cfg.hidden * 6 // 8, scales_bytes=cfg.vocab * 2,
                tensor_bytes=tensor_bytes)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=52)
    args = ap.parse_args()
    t_all = time.time()
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    alloc = alloc_map()
    if args.reset and C.CKPT.exists():
        for p in C.CKPT.iterdir():
            if p.is_file() or p.is_symlink():
                p.unlink()
    C.CKPT.mkdir(parents=True, exist_ok=True)
    prog_path = C.WORK / 'progress138.json'
    if args.reset and prog_path.exists():
        prog_path.unlink()
    # write non-layer + lm_head once
    files = {}
    if not (C.CKPT / 'non_layer.safetensors').exists():
        files['non_layer.safetensors'] = write_non_layer(snap, cfg, dev)
    if not (C.CKPT / 'lm_head_int6.safetensors').exists():
        files['lm_head_int6.safetensors'] = write_lm_head(snap, cfg, dev)
    mt, mq = init_streams(snap, cfg, dev, force=args.reset)
    start = 0; cum_bytes = 0; layer_files = {}
    if prog_path.exists() and not args.reset:
        pr = json.load(open(prog_path))
        start = int(pr['next_layer']); cum_bytes = int(pr['cumulative_matrix_bytes'])
        layer_files = {k: v for k, v in pr.get('files', {}).items()}
        for L in range(start):
            assert (C.CKPT / f'layer_{L:02d}.safetensors').exists(), (L, start)
        log('RESUME', start=start, cum_bytes=cum_bytes)
    get_codec = _codecs(dev)
    pos = torch.arange(WIN, device=dev, dtype=torch.long)
    res_out = C.RES / 'step1_build138.jsonl'
    if args.reset and res_out.exists():
        res_out.unlink()
    for L in range(start, min(cfg.n_layers, start + args.max_layers)):
        tl = time.time(); torch.cuda.empty_cache()
        norm_rates = alloc['layers'][str(L)]
        st = MuseHFStore(snap, device=dev)
        w = load_bf16_layer(st, L, device=dev, dtype=None)
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        del st
        # norms saved exact BF16 on CPU
        norms_cpu = {k: w[k].detach().to('cpu', dtype=torch.bfloat16).contiguous() for k in NORM_KEYS}
        # --- teacher hidden update + H_t ---
        Ht = {
            'x1': torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
            'o_in': torch.zeros(4096, 4096, dtype=torch.float32, device=dev),
            'x2': torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
            'd_in': torch.zeros(19968, 19968, dtype=torch.float32, device=dev),
        }
        t0 = time.time()
        for i in range(NSEQ):
            x = read_seq(mt, i, dev)
            y = layer_forward(x, w, cfg, L, pos, accum=Ht)
            write_seq(mt, i, y)
            del x, y
        th = time.time() - t0
        # --- H_q on X_q incoming hidden through same BF16 layer ---
        Hq = {
            'x1': torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
            'o_in': torch.zeros(4096, 4096, dtype=torch.float32, device=dev),
            'x2': torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
            'd_in': torch.zeros(19968, 19968, dtype=torch.float32, device=dev),
        }
        t0 = time.time()
        for i in range(NSEQ):
            x = read_seq(mq, i, dev)
            _ = layer_forward(x, w, cfg, L, pos, accum=Hq)
            del x, _
        tq = time.time() - t0
        # combine H_seq = 0.8 H_q + 0.2 H_t + jitter
        jitter = {}
        for k in H_KEYS:
            N = Hq[k].shape[0]
            Hq[k].mul_(0.80)
            Hq[k].add_(Ht[k], alpha=0.20)
            del Ht[k]
            idx = torch.arange(N, device=dev)
            dmean = float(Hq[k].diagonal().mean().item())
            eps = max(1e-10, 1e-6 * dmean)
            Hq[k][idx, idx] += eps
            jitter[k] = dict(eps=eps, diag_mean=dmean)
            del idx
        del Ht
        Hseq = Hq
        # keep matrices CPU, free GPU teacher layer
        wmat_cpu = {k: v.detach().to('cpu', dtype=torch.bfloat16).contiguous() for k, v in w.items() if k in PROJ_KEYS}
        del w
        gc.collect(); torch.cuda.empty_cache()
        log(f'LAYER {L:02d} hessians', th=round(th, 1), tq=round(tq, 1), type=cfg.layer_types[L])
        # --- quantize 8 matrices ---
        matrices = {}
        wq_hat = {}
        h_owner = {'x1': ['q', 'k', 'v', 'agate'], 'o_in': ['o'], 'x2': ['mgate', 'mup'], 'd_in': ['mdown']}
        h_remaining = {k: list(v) for k, v in h_owner.items()}
        total_layer_bytes = 0
        for name in MATS:
            rate = float(norm_rates[name]['rate'])
            codec = get_codec(rate)
            hk = HKEY[name]
            M, N = wmat_cpu[name].shape
            t0 = time.time()
            Wb = wmat_cpu[name].to(dev, dtype=torch.float32).unsqueeze(0).contiguous()
            # retry with extra jitter on cholesky failure
            for attempt in range(3):
                try:
                    r = quantize_welq_batch(Wb, Hseq[hk].unsqueeze(0), bpw=rate, n_lut=int(codec.n_lut),
                                            codec=codec, blk=choose_blk(N), blk_out=128, mult=MULT,
                                            p_bal=1.0, su_mode='blend05', gammas=GAMMAS)
                    break
                except Exception as e:
                    if attempt == 2:
                        raise
                    log(f'L{L} {name} retry attempt {attempt+1} due {type(e).__name__}: {str(e)[:120]}')
                    idx = torch.arange(N, device=dev)
                    Hseq[hk][idx, idx] *= 1.02
                    Hseq[hk][idx, idx] += max(1e-9, 1e-4 * float(Hseq[hk].diagonal().mean().item()))
                    del idx
            stt = r['stats']
            assert float(stt['bit_error_max']) == 0.0, (L, name, stt)
            pk_raw = r['packed'][0]
            if isinstance(pk_raw, np.ndarray):
                pk_raw = torch.from_numpy(np.ascontiguousarray(pk_raw))
            packed = pk_raw.contiguous()
            su = r['su'][0].contiguous().half().cpu()
            sv = r['sv'][0].contiguous().half().cpu()
            delta = float(stt['Delta'][0])
            assert packed.shape[0] == M // 256 and packed.shape[1] == N // 8
            tensor_bytes = int(packed.numel() * packed.element_size() + su.numel() * 2 + sv.numel() * 2 + 4)
            assert tensor_bytes == int(norm_rates[name]['bytes']), (L, name, tensor_bytes, norm_rates[name]['bytes'])
            matrices[name] = dict(
                kind='welq', packed=packed.cpu(), su=su, sv=sv,
                Delta=torch.tensor([delta], dtype=torch.float32),
                M=int(M), N=int(N), k=int(codec.k0), k_alt=int(codec.k1),
                L=int(codec.L), n_lut=int(codec.n_lut), bpw=float(rate), tb_mode=2, v2=True,
                bit_error=0.0, rms=float(stt['rms'][0]), maxd=float(stt['maxd'][0]),
                rms_h=float(stt.get('norm_ratio_h', [1.0])[0]),
                stored_bytes=tensor_bytes,
                su_fallback=bool(stt.get('su_fallback', [False])[0]),
            )
            wq_hat[name] = r['W'][0].to(torch.bfloat16).contiguous()
            del Wb, r
            total_layer_bytes += tensor_bytes
            h_remaining[hk].remove(name)
            if not h_remaining[hk]:
                del Hseq[hk]
            torch.cuda.empty_cache()
            log(f'L{L:02d} {name:5s} bpw {rate} M{M} N{N} bytes {tensor_bytes} rms {stt["rms"][0]} wall {time.time()-t0:.1f}s')
        del Hseq, wmat_cpu
        gc.collect(); torch.cuda.empty_cache()
        # --- save layer atomically ---
        meta_extra = dict(cum_before=cum_bytes, matrix_bytes=int(total_layer_bytes),
                          hessians=dict(th=round(th, 1), tq=round(tq, 1), jitter=jitter),
                          cal_tokens=NSEQ * WIN, cal_windows=NSEQ,
                          cal_source='cal_bal_muse (4 buckets x 16 of 32 windows, stratified)',
                          hseq_formula='0.80*Hq + 0.20*Ht')
        lf = save_layer(L, cfg, norms_cpu, matrices, norm_rates, meta_extra)
        cum_bytes += total_layer_bytes
        layer_files[lf['file']] = lf
        # --- update quantized hidden stream X_q with dequantized quantized layer ---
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
        # --- progress ---
        prog = dict(next_layer=L + 1, cumulative_matrix_bytes=int(cum_bytes),
                    cumulative_layer_tensor_bytes=int(cum_bytes + (L + 1) * 4 * 6656 * 2),
                    files=layer_files, non_layer=files.get('non_layer.safetensors'),
                    lm_head=files.get('lm_head_int6.safetensors'))
        tmp = prog_path.with_suffix('.tmp'); tmp.write_text(json.dumps(prog, indent=1, sort_keys=True)); os.replace(tmp, prog_path)
        C.append(res_out, dict(kind='build_layer138', layer=L, layer_type=cfg.layer_types[L],
                               rates={k: float(norm_rates[k]['rate']) for k in MATS},
                               matrix_bytes=int(total_layer_bytes),
                               cumulative_matrix_bytes=int(cum_bytes),
                               hessian_s=round(th + tq, 2), quant_hat_update_s=round(tqhat, 1),
                               layer_wall_s=round(time.time() - tl, 1),
                               bit_error_max=0.0, file=lf['file'], file_bytes=lf['bytes'],
                               jitter={k: v['eps'] for k, v in jitter.items()}))
        log(f'LAYER {L:02d} DONE bytes {total_layer_bytes} cum {cum_bytes} wall {time.time()-tl:.1f}s')
    del mt, mq
    gc.collect(); torch.cuda.empty_cache()
    log('BUILD STAGE DONE', layers_done=min(cfg.n_layers, start + args.max_layers),
        cum_matrix_bytes=cum_bytes, wall_s=round(time.time() - t_all, 1))


if __name__ == '__main__':
    main()
