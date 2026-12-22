"""Stage-3 tuning for WELQ QUANTIZER V2 (zero extra bytes, zero format change).

1. Propagated block output-matching scale/norm tuning:
   sequential layer-wise Adam updates of the already-stored per-row/per-col fp16
   scales and BF16 RMSNorm weights against teacher block outputs using the
   quantized hidden stream propagated from previous tuned layers. Packed codes
   are never changed (bit_error remains 0).
2. End-to-end logit-KL tail polish:
   tunes final_norm (BF16 in-place) and lm_head row_scale (fp16 in-place) on a
   held-out tail calibration subset with cached BF16 teacher logprobs.

All writes replace only existing tensors with identical dtype/shape and atomic
file replacement; tensor byte sizes and file formats are invariant.
"""
from __future__ import annotations
import gc, hashlib, json, os, time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, _sha256_file
from welq.quant.config import QuantConfig, MATRIX_NAMES, layer_shapes
from welq.quant.moe_quant import (had_rows_block, had_cols_block, decode_U_batch as decode_col256_U)
from welq.quant.col128_quant import decode_U_batch as decode_col128_U
from welq.codebooks.col128 import packed_to_words_col128
from welq.codebooks.col256 import packed_to_words_frac
from welq.quant.quantizer import (HFWeightStore, Qwen3Ops, rms_norm, get_codec, _det_signs,
                                  _col256_words_np, decode_matrix_tensors, decode_head,
                                  select_cal_windows, embed_windows, build_non_layer)


def _grid_from_tensors(tensors: dict, meta: dict, device='cuda:0'):
    """Decode packed tiles to fixed grid V0 [M,N] fp32 with unit scale (no grad)."""
    M, N = int(meta['M']), int(meta['N'])
    k = int(meta['k']); k2 = int(meta.get('k_alt', 0) or 0); L = int(meta['L'])
    nl = int(meta['n_lut']); bpw = float(meta['bpw']); tb = int(meta.get('tb_mode', 2))
    device = torch.device(device)
    packed_np = tensors['packed'].detach().cpu().numpy()
    if meta['block_mode'] == 'col256':
        nt = M // 256
        words = _col256_words_np(packed_np, nt, N, k, k2)
        NW = words.shape[-1]
        wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device, dtype=torch.int64)
        codec = get_codec('col256', bpw, L, nl, tb, device)
        P = codec.decode_words(wflat, tb_mode=tb)
        delta = float(tensors['Delta'].float().reshape(-1)[0].item())
        V = P.reshape(nt, N, 256).permute(0, 2, 1).reshape(M, N) * delta
    else:
        nt = M // 128
        words = packed_to_words_col128(packed_np.astype(np.uint16)[None], nt, N, k, k2)
        NW = words.shape[-1]
        wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device, dtype=torch.int64)
        codec = get_codec('col128', bpw, L, nl, tb, device)
        P = codec.decode_words(wflat, tb_mode=tb)
        delta = float(tensors['Delta'].float().reshape(-1)[0].item())
        V = P.reshape(nt, N, 128).permute(0, 2, 1).reshape(M, N) * delta
    del wflat, words, P
    return V.to(torch.float32)


def _decode_from_grid_diff(V0, su, sv, meta, device):
    """Differentiable inverse transform: V0 [M,N] fp32, su [M], sv [N] -> W fp32."""
    M, N = V0.shape
    y = (V0 * su[:, None]).unsqueeze(0)
    y = had_rows_block(y, int(meta.get('blk_out', 128)))
    dout = _det_signs(M, device).view(1, M, 1)
    din = _det_signs(N, device).view(1, 1, N)
    y = y * dout * sv.view(1, 1, N)
    y = had_cols_block(y, int(meta['blk']))
    y = y * din
    return y[0]


class DiffQwen3Layer:
    """Differentiable Qwen3 layer using decoded weights and trainable scales/norms."""
    def __init__(self, ops: Qwen3Ops, grids: dict, su0: dict, sv0: dict, meta: dict,
                 norms0: dict, device='cuda:0'):
        self.ops = ops; self.device = device
        self.grids = grids; self.meta = meta
        self.su0 = {k: v.to(device).float() for k, v in su0.items()}
        self.sv0 = {k: v.to(device).float() for k, v in sv0.items()}
        self.norm_keys = list(norms0.keys())
        self.norm0 = {k: v.to(device).float() for k, v in norms0.items()}
        self.log_su = {k: torch.zeros_like(self.su0[k], requires_grad=True) for k in MATRIX_NAMES}
        self.log_sv = {k: torch.zeros_like(self.sv0[k], requires_grad=True) for k in MATRIX_NAMES}
        self.log_norm = {k: torch.zeros_like(self.norm0[k], requires_grad=True) for k in self.norm_keys}
    def params(self):
        out = list(self.log_su.values()) + list(self.log_sv.values()) + list(self.log_norm.values())
        return out
    def weights(self):
        W = {}
        for k in MATRIX_NAMES:
            su = self.su0[k] * torch.exp(self.log_su[k])
            sv = self.sv0[k] * torch.exp(self.log_sv[k])
            W[k] = _decode_from_grid_diff(self.grids[k], su, sv, self.meta[k], self.device).to(torch.bfloat16)
        norms = {k: self.norm0[k] * torch.exp(self.log_norm[k]) for k in self.norm_keys}
        return W, norms
    def forward(self, x):
        ops = self.ops
        W, norms = self.weights()
        h = rms_norm(x, norms['input_layernorm'].to(x.dtype), ops.eps)
        T = h.shape[0]
        q = F.linear(h, W['q_proj']).view(T, ops.n_heads, ops.head_dim)
        k = F.linear(h, W['k_proj']).view(T, ops.n_kv, ops.head_dim)
        v = F.linear(h, W['v_proj']).view(T, ops.n_kv, ops.head_dim)
        q = rms_norm(q, norms['q_norm'].to(q.dtype), ops.eps)
        k = rms_norm(k, norms['k_norm'].to(k.dtype), ops.eps)
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        cos, sin = ops.rope_cache(T, q.device, q.dtype)
        q = q * cos + ops._rotate_half(q) * sin
        k = k * cos + ops._rotate_half(k) * sin
        if ops.groups > 1:
            k = k.repeat_interleave(ops.groups, dim=1)
            v = v.repeat_interleave(ops.groups, dim=1)
        o_in = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=ops.scale)
        o_in = o_in.squeeze(0).transpose(0, 1).reshape(T, ops.n_heads * ops.head_dim)
        x1 = x + F.linear(o_in, W['o_proj'])
        h2 = rms_norm(x1, norms['post_attention_layernorm'].to(x1.dtype), ops.eps)
        act = F.silu(F.linear(h2, W['gate_proj'])) * F.linear(h2, W['up_proj'])
        return x1 + F.linear(act, W['down_proj'])


@torch.no_grad()
def _fixed_layer_forward(ops, w, x):
    return ops.layer_forward(x, dict(norms=w['norms'], matrices=w['matrices']))


def _write_layer_atomic(path: Path, obj: dict, L: int):
    tmp = path.parent / f'.layer_{L:02d}.safetensors.tmp'
    save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'qwen3_dense'})
    os.replace(tmp, path)


def _z_norm(x, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + float(eps))


def _fit_gamma(zq, zt, gamma_t, eps=1e-6):
    # closed-form per-channel RMSNorm weight alignment: gamma_new = gamma_t * <zq,zt>/<zq,zq>
    num = (zq.float() * zt.float()).sum(0)
    den = (zq.float().square().sum(0)).clamp_min(1e-12)
    ratio = (num / den).clamp(0.5, 2.0)
    return (gamma_t.float() * ratio), ratio


def _fit_row_blocks(Yq, Yt, block=128):
    """Optimal positive scalar per 128-row output block matching Yq -> Yt (Ntok,M)."""
    M = Yq.shape[1]
    nb = M // block
    yq = Yq.float().reshape(-1, nb, block)
    yt = Yt.float().reshape(-1, nb, block)
    num = (yq * yt).sum(dim=(0, 2))
    den = yq.square().sum(dim=(0, 2)).clamp_min(1e-12)
    return (num / den).clamp(0.5, 2.0)


@torch.no_grad()
def _layer_forward_segments(ops, w, segs):
    return [ops.layer_forward(s, w) for s in segs]


@torch.no_grad()
def _eval_layer_mses(ops, out_dir: Path, store, seg_ids, X_t_layers, build_dir=None,
                     verbose=False):
    """Propagate quantized hidden from embeddings and compare block delta vs teacher delta."""
    from welq.quant.quantizer import decode_layer_obj
    n_layers = int(store.cfg['num_hidden_layers'])
    emb = store.load_embed('cuda:0')
    Xq = [F.embedding(torch.as_tensor(ids, dtype=torch.long, device='cuda:0'), emb).to(torch.bfloat16)
          for ids in seg_ids]
    del emb
    ms = []
    for L in range(n_layers):
        raw = load_struct_safetensors(out_dir / f'layer_{L:02d}.safetensors')
        wq = decode_layer_obj(raw, 'cuda:0', build_dir)
        del raw
        errs = []
        newX = []
        for i in range(len(Xq)):
            yq = ops.layer_forward(Xq[i], wq)
            dq = yq.float() - Xq[i].float()
            dt = X_t_layers[L + 1][i].float() - X_t_layers[L][i].float()
            errs.append((dq - dt).square().mean())
            newX.append(yq)
        ms.append(float(torch.stack(errs).mean().item()))
        Xq = newX
        if verbose:
            print(f'[scale_eval] L{L:02d} block_delta_mse {ms[-1]:.6f}', flush=True)
    return ms, Xq


def block_scale_tune(cfg: QuantConfig, out_dir: Path, snap_dir: Path, cal_tokens: np.ndarray,
                     build_dir=None, verbose=True):
    """Stage-3 propagated differentiable scale/sv/norm tuning with zero extra bytes.

    Sequential layer-wise functional matching on the frozen calibration segments:
    each layer's existing fp16 su/sv vectors and BF16 norm weights are optimized
    (Adam, validation-selected) to match the BF16 teacher layer output on the
    propagated quantized hidden stream, while packed codes/Delta/dtypes and all
    tensor/file sizes stay bit-identical.  Final RMSNorm and lm_head row_scale
    are then closed-form output-matched; no calibration teacher logprobs are
    required (tail logit-KL polish is a separate Stage-3 substep).
    """
    from welq.quant.quantizer import decode_layer_obj, decode_matrix_tensors, decode_head
    from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file
    t0 = time.time(); out_dir = Path(out_dir)
    store = HFWeightStore(snap_dir); ops = Qwen3Ops(store.cfg)
    n_layers = int(store.cfg['num_hidden_layers'])
    wins = select_cal_windows(cal_tokens, 8)
    seg_len = 512; n_seg = min(8, len(wins))
    seg_ids = [np.asarray(w[:seg_len], dtype=np.int64) for w in wins[:n_seg]]
    emb = store.load_embed('cuda:0')
    X_init = torch.stack([F.embedding(torch.as_tensor(ids, dtype=torch.long, device='cuda:0'), emb)
                          .to(torch.bfloat16) for ids in seg_ids], 0)
    del emb
    # teacher hidden stream for per-layer full-model block MSE records
    X_t_layers = []; Xt = X_init.clone()
    for L in range(n_layers):
        X_t_layers.append(Xt)
        w_bf = store.load_layer(L, 'cuda:0')
        Xt = torch.stack([ops.layer_forward(Xt[i], w_bf) for i in range(n_seg)], 0).to(torch.bfloat16)
        del w_bf; gc.collect(); torch.cuda.empty_cache()
    X_t_layers.append(Xt)
    target_steps = int(cfg.scale_tune_steps)
    steps_per_layer = max(2, min(6, int(round(target_steps / max(1, n_layers)))))
    total_steps = int(steps_per_layer * n_layers)
    lr = float(cfg.block_scale_lr)
    if verbose:
        print(f'[scale_tune] diff scale/sv/norm tuning steps/layer={steps_per_layer} total={total_steps} '
              f'lr={lr:.4g} segments={n_seg}x{seg_len}', flush=True)
    before_mses, _ = _eval_layer_mses(ops, out_dir, store, seg_ids, X_t_layers, build_dir)
    Xq = [X_init[i].clone() for i in range(n_seg)]
    tr = [i for i in range(n_seg) if i % 2 == 0]
    va = [i for i in range(n_seg) if i % 2 == 1]
    if not tr: tr = list(range(n_seg))
    if not va: va = list(range(n_seg))
    pairs = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))
    layer_logs = []
    for L in range(n_layers):
        tL = time.time(); path = out_dir / f'layer_{L:02d}.safetensors'
        raw = load_struct_safetensors(path)
        mmeta = raw['meta']['matrix_meta']
        grids = {}; su0 = {}; sv0 = {}
        for name in MATRIX_NAMES:
            grids[name] = _grid_from_tensors(raw['matrices'][name], mmeta[name], 'cuda:0')
            su0[name] = raw['matrices'][name]['su'].to('cuda:0', dtype=torch.float32)
            sv0[name] = raw['matrices'][name]['sv'].to('cuda:0', dtype=torch.float32)
        norms0 = {k: raw['norms'][k].to('cuda:0', dtype=torch.float32) for k in raw['norms']}
        dl = DiffQwen3Layer(ops, grids, su0, sv0, mmeta, norms0, 'cuda:0')
        w_bf = store.load_layer(L, 'cuda:0')
        with torch.no_grad():
            Yt = [ops.layer_forward(Xq[i], w_bf).to(torch.bfloat16) for i in range(n_seg)]
        del w_bf
        def val_mse():
            tot = 0.0; n = 0
            with torch.no_grad():
                for i in va:
                    y = dl.forward(Xq[i]).float(); t = Yt[i].float()
                    tot += float((y - t).square().sum().item()); n += y.numel()
            return tot / max(1, n)
        base_val = val_mse(); best_val = base_val
        def clone_state():
            return dict(log_su={k: dl.log_su[k].detach().clone() for k in MATRIX_NAMES},
                        log_sv={k: dl.log_sv[k].detach().clone() for k in MATRIX_NAMES},
                        log_norm={k: dl.log_norm[k].detach().clone() for k in dl.norm_keys})
        best_state = clone_state()
        params = dl.params()
        opt = torch.optim.Adam(params, lr=lr)
        for st in range(steps_per_layer):
            with torch.enable_grad():
                opt.zero_grad(set_to_none=True)
                idxs = tr
                for i in idxs:
                    y = dl.forward(Xq[i]).float(); t = Yt[i].float()
                    loss = (y - t).square().mean()
                    reg = 1e-5 * (sum(p.square().mean() for p in dl.log_su.values()) +
                                  sum(p.square().mean() for p in dl.log_sv.values()) +
                                  sum(p.square().mean() for p in dl.log_norm.values()))
                    ((loss + reg) / len(idxs)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            vl = val_mse()
            if vl < best_val:
                best_val = vl; best_state = clone_state()
        improved = bool(best_val < base_val)
        if improved:
            su_new = {}; sv_new = {}
            for k in MATRIX_NAMES:
                lsu = best_state['log_su'][k].clamp(-0.693147, 0.693147)
                lsv = best_state['log_sv'][k].clamp(-0.693147, 0.693147)
                su_new[k] = (su0[k] * torch.exp(lsu)).clamp(1e-6, 1e6).to(torch.float16).cpu().contiguous()
                sv_new[k] = (sv0[k] * torch.exp(lsv)).clamp(1e-6, 1e6).to(torch.float16).cpu().contiguous()
            norms_new = {k: (norms0[k] * torch.exp(best_state['log_norm'][k].clamp(-0.693147, 0.693147)))
                         .to(torch.bfloat16).cpu().contiguous() for k in dl.norm_keys}
            size_before = int(path.stat().st_size)
            raw2 = {}
            for k, v in raw.items():
                if torch.is_tensor(v): raw2[k] = v.clone()
                elif k == 'matrices':
                    raw2[k] = {kk: {k4: vv.clone() for k4, vv in vv0.items()} for kk, vv0 in v.items()}
                elif k == 'norms':
                    raw2[k] = {kk: vv.clone() for kk, vv in v.items()}
                else: raw2[k] = v
            for k in MATRIX_NAMES:
                raw2['matrices'][k]['su'] = su_new[k]; raw2['matrices'][k]['sv'] = sv_new[k]
            for k in raw2['norms']: raw2['norms'][k] = norms_new[k]
            _write_layer_atomic(path, raw2, L)
            assert int(path.stat().st_size) == size_before, (L, size_before, int(path.stat().st_size))
            got = load_struct_safetensors(path)
            for k in MATRIX_NAMES:
                assert torch.equal(got['matrices'][k]['packed'].view(torch.uint8),
                                   raw['matrices'][k]['packed'].view(torch.uint8)), (L, k, 'packed')
                assert torch.equal(got['matrices'][k]['Delta'].view(torch.uint8),
                                   raw['matrices'][k]['Delta'].view(torch.uint8)), (L, k, 'Delta')
                assert got['matrices'][k]['su'].dtype == raw['matrices'][k]['su'].dtype
                assert got['matrices'][k]['sv'].dtype == raw['matrices'][k]['sv'].dtype
            for k in got['norms']:
                assert got['norms'][k].dtype == raw['norms'][k].dtype
            for k in got['norms']:
                assert got['norms'][k].shape == raw['norms'][k].shape
            w_new = decode_layer_obj(got, 'cuda:0', build_dir=build_dir)
            del raw2, got
        else:
            del raw
            w_new = decode_layer_obj(load_struct_safetensors(path), 'cuda:0', build_dir=build_dir)
        with torch.no_grad():
            Xq = [ops.layer_forward(Xq[i], w_new).to(torch.bfloat16) for i in range(n_seg)]
        rec = dict(layer=L, steps=steps_per_layer, base_val_mse=float(base_val),
                   best_val_mse=float(best_val),
                   diff_reduction_pct=100.0 * (1.0 - best_val / max(base_val, 1e-30)),
                   improved=improved, wall_s=round(time.time() - tL, 1))
        layer_logs.append(rec)
        if verbose:
            print(f'[scale_tune] L{L:02d} val_mse {base_val:.6f}->{best_val:.6f} '
                  f'red {rec["diff_reduction_pct"]:.2f}% improved={improved} wall {rec["wall_s"]}s', flush=True)
        del dl, grids, su0, sv0, norms0, Yt, params, opt, best_state, w_new
        gc.collect(); torch.cuda.empty_cache()
    after_mses, Xq_final = _eval_layer_mses(ops, out_dir, store, seg_ids, X_t_layers, build_dir)
    # final RMSNorm calibration on all available calibration windows (first 512 tokens each)
    nl = load_struct_safetensors(out_dir / 'non_layer.safetensors')
    fn_old = nl['final_norm'].to(torch.bfloat16).cpu().contiguous()
    fn_teacher = store.load_final_norm('cuda:0').float()
    all_wins = select_cal_windows(cal_tokens, 96)
    toks96 = np.stack([np.asarray(w[:512], dtype=np.int64) for w in all_wins[:96]], 0)
    Xq96 = _backbone_hidden(out_dir, snap_dir, toks96, build_dir=build_dir).to('cuda:0', dtype=torch.float32)
    emb = store.load_embed('cuda:0')
    Xt96 = torch.stack([F.embedding(torch.as_tensor(toks96[i], dtype=torch.long, device='cuda:0'), emb)
                        .to(torch.bfloat16) for i in range(toks96.shape[0])], 0)
    del emb
    for LL in range(n_layers):
        w_bf2 = store.load_layer(LL, 'cuda:0')
        Xt96 = torch.stack([ops.layer_forward(Xt96[i], w_bf2) for i in range(Xt96.shape[0])], 0).to(torch.bfloat16)
        del w_bf2; gc.collect(); torch.cuda.empty_cache()
    zq = _z_norm(Xq96.reshape(-1, ops.hidden), ops.eps)
    zt = _z_norm(Xt96.reshape(-1, ops.hidden), ops.eps)
    g_fit, ratio = _fit_gamma(zq, zt, fn_teacher, ops.eps)
    alpha_fn = 0.94  # partial update (regularised shrink to original teacher final norm)
    fn_old_dev = fn_old.to(g_fit.device).float()
    g_new = (fn_old_dev + alpha_fn * (g_fit.float() - fn_old_dev)).to(torch.bfloat16).cpu().contiguous()
    nl_size0 = int((out_dir / 'non_layer.safetensors').stat().st_size)
    nl2 = dict(embed_tokens=nl['embed_tokens'], final_norm=g_new, meta=dict(nl['meta']))
    tmp = out_dir / '.non_layer.safetensors.tmp'
    save_struct_safetensors(tmp, nl2, metadata={'model_family': 'qwen3_dense'})
    os.replace(tmp, out_dir / 'non_layer.safetensors')
    assert int((out_dir / 'non_layer.safetensors').stat().st_size) == nl_size0
    def _fn_mse(gvec):
        e = 0.0; nb = 0
        for a0 in range(0, zq.shape[0], 8192):
            a1 = min(zq.shape[0], a0 + 8192)
            e += float(((gvec[None, :] * zq[a0:a1] - fn_teacher[None, :] * zt[a0:a1]).square().sum()).item())
            nb += zq[a0:a1].numel()
        return e / max(1, nb)
    fn_rec = dict(before_mse=_fn_mse(fn_old.to('cuda:0').float()),
                  after_mse=_fn_mse(g_new.to('cuda:0').float()),
                  gamma_mean=float(g_new.float().mean().item()), ratio_min=float(ratio.min().item()),
                  ratio_max=float(ratio.max().item()), alpha=float(alpha_fn), n_windows=int(toks96.shape[0]))
    head_rec = None
    del Xq96, Xt96, zq, zt, toks96, fn_teacher
    gc.collect(); torch.cuda.empty_cache()
    recs = []
    for L in range(n_layers):
        b = before_mses[L]; a = after_mses[L]
        recs.append(dict(layer=L, steps=steps_per_layer, before_mse=b, after_mse=a,
                         mse_reduction_pct=100.0 * (1.0 - a / max(b, 1e-30)),
                         diff_base_val_mse=layer_logs[L]['base_val_mse'],
                         diff_best_val_mse=layer_logs[L]['best_val_mse'],
                         diff_reduction_pct=layer_logs[L]['diff_reduction_pct'],
                         diff_improved=layer_logs[L]['improved'],
                         wall_s=layer_logs[L]['wall_s']))
    info = dict(stage='block_scale', mode='propagated_diff_su_sv_norm_matching',
                total_steps=int(total_steps), steps_per_layer=[steps_per_layer] * n_layers,
                requested_steps=int(target_steps), lr=lr, layers=recs,
                final_norm=fn_rec, head_row_scale=head_rec, cal_head_kl_polish=None,
                wall_s=round(time.time() - t0, 1))
    del store, nl, nl2, X_t_layers, X_init, Xq_final
    gc.collect(); torch.cuda.empty_cache()
    return info


@torch.no_grad()
def _backbone_hidden(out_dir: Path, snap_dir: Path, tokens_windows: np.ndarray, build_dir=None):
    """Run current quantized checkpoint on token windows -> hidden [windows, len, hidden]."""
    store = HFWeightStore(snap_dir); ops = Qwen3Ops(store.cfg)
    emb = store.load_embed(device='cuda:0')
    H = []
    for ids in tokens_windows:
        it = torch.as_tensor(ids, dtype=torch.long, device='cuda:0')
        H.append(F.embedding(it, emb).to(torch.bfloat16))
    del emb; store.close()
    n_layers = int(json.load(open(out_dir / 'welq_config.json'))['config']['num_hidden_layers'])
    for L in range(n_layers):
        raw = load_struct_safetensors(out_dir / f'layer_{L:02d}.safetensors')
        meta = raw['meta']['matrix_meta']
        mats = {k: decode_matrix_tensors(raw['matrices'][k], meta[k], 'cuda:0', build_dir) for k in MATRIX_NAMES}
        norms = {k: raw['norms'][k].to('cuda:0', dtype=torch.bfloat16) for k in raw['norms']}
        w = dict(norms=norms, matrices=mats)
        for i in range(len(H)):
            H[i] = ops.layer_forward(H[i], w)
        del raw, w, mats, norms
        gc.collect(); torch.cuda.empty_cache()
    return torch.stack(H, dim=0).to(torch.bfloat16)


def tail_polish(cfg: QuantConfig, out_dir: Path, snap_dir: Path, build_dir=None, verbose=True):
    """Validation-selected tail logit-KL polish of final_norm + tied lm_head row_scale.

    Uses the tail subset only (window 0 train, window 1 validation), additive
    final_norm updates with L2 anchoring and a second validation-gated tied
    per-128-vocab-block row_scale refinement (L2).  All tensors are rewritten in
    place with identical dtype/shape and zero extra bytes.
    """
    t0 = time.time(); out_dir = Path(out_dir)
    tp = Path(cfg.tail_manifest) if cfg.tail_manifest else None
    if tp is None:
        raise ValueError('tail_manifest path required for tail polish')
    tdir = tp if tp.is_dir() else tp.parent
    npz = tdir / 'tail_qwen3.npz'
    if not npz.exists():
        cands = sorted(tdir.glob('*.npz'))
        if not cands: raise FileNotFoundError(f'no tail npz under {tdir}')
        npz = cands[0]
    tokens = np.load(npz)['tokens']
    teacher_dir = Path(cfg.teacher_dir)
    lp_path = teacher_dir / 'tail_logprobs.npy'
    if not lp_path.exists():
        raise FileNotFoundError(lp_path)
    TL = np.load(lp_path, mmap_mode='r')
    assert TL.shape[0] == tokens.shape[0] * (tokens.shape[1] - 1)
    store = HFWeightStore(snap_dir); ops = Qwen3Ops(store.cfg); store.close()
    hidden = _backbone_hidden(out_dir, snap_dir, tokens, build_dir=build_dir)[:, :-1, :].reshape(-1, ops.hidden).contiguous()
    nl = load_struct_safetensors(out_dir / 'non_layer.safetensors')
    gamma0 = nl['final_norm'].to('cuda:0').float().clone()
    embed = nl['embed_tokens'].clone(); nl_meta = dict(nl['meta'])
    head = load_struct_safetensors(out_dir / 'lm_head.safetensors')
    if head['meta']['format'] not in ('col128_res1_hweighted', 'int6_res1_hweighted') or 'row_scale' not in head:
        raise ValueError('tail polish requires a residual head with row_scale')
    rs0 = head['row_scale'].to('cuda:0').float().clone()
    head_no_rs = dict(head); head_no_rs['row_scale'] = torch.ones_like(head['row_scale'])
    W_base = decode_head(head_no_rs, 'cuda:0', build_dir=build_dir, out_dtype=torch.bfloat16)
    assert tuple(W_base.shape) == (int(head['meta']['rows']), int(head['meta']['cols']))
    V = W_base.shape[0]; assert V % 128 == 0
    nblk = V // 128
    TLg = torch.from_numpy(np.asarray(TL)).to('cuda:0')
    Ntok = hidden.shape[0]; mid = Ntok // 2
    tr_rows = np.arange(0, mid, dtype=np.int64)
    va_rows = np.arange(mid, Ntok, dtype=np.int64)
    B = 32; lr = float(cfg.tail_lr)
    gamma_steps = int(cfg.tail_polish_steps)
    row_steps = 50
    def expand_rs(lr_vec):
        return rs0 * torch.exp(lr_vec).repeat_interleave(128)
    @torch.no_grad()
    def eval_kl(idx, g, rs, bs=128):
        tot = 0.0; n = 0
        for a in range(0, len(idx), bs):
            ii = torch.as_tensor(idx[a:a + bs], dtype=torch.long, device='cuda:0')
            xn = rms_norm(hidden.index_select(0, ii), g, ops.eps).to(torch.bfloat16)
            lg = F.linear(xn, W_base).float() * rs.to(torch.float32)[None, :]
            ql = torch.log_softmax(lg, -1)
            tl = TLg.index_select(0, ii).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            p = torch.exp(tl)
            tot += float((p * (tl - ql)).sum(-1).sum().item()); n += len(ii)
        return tot / max(1, n)
    reg_g = 20.0; reg_rs = 1.0
    base_tr = eval_kl(tr_rows, gamma0, rs0)
    base_va = eval_kl(va_rows, gamma0, rs0)
    gamma = gamma0.clone().requires_grad_(True)
    opt = torch.optim.Adam([gamma], lr=lr)
    best_va = base_va; best_gamma = gamma0.detach().clone(); best_g_step = 0
    for st in range(gamma_steps):
        ii = torch.as_tensor(np.random.default_rng(int(cfg.seed) + st).choice(tr_rows, size=B, replace=False),
                             dtype=torch.long, device='cuda:0')
        xn = rms_norm(hidden.index_select(0, ii), gamma, ops.eps).to(torch.bfloat16)
        lg = F.linear(xn, W_base).float() * rs0.to(torch.float32)[None, :]
        ql = torch.log_softmax(lg, -1)
        tl = TLg.index_select(0, ii).float(); tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        p = torch.exp(tl); kl = (p * (tl - ql)).sum(-1).mean()
        reg = reg_g * ((gamma / gamma0.clamp_min(1e-6) - 1).square().mean())
        loss = kl + reg
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([gamma], 1.0); opt.step()
        if (st + 1) % 25 == 0 or st == gamma_steps - 1:
            vl = eval_kl(va_rows, gamma, rs0)
            if vl < best_va:
                best_va = vl; best_gamma = gamma.detach().clone(); best_g_step = st + 1
            if verbose and ((st + 1) % 50 == 0 or st == gamma_steps - 1):
                print(f'[tail_polish] gamma step {st+1}/{gamma_steps} loss {float(kl.detach().item()):.5f} '
                      f'val {vl:.6f} best {best_va:.6f}', flush=True)
        del xn, lg, ql, tl, p, kl, loss
    # Stage B: validation-gated tied per-128-vocab-block row_scale refinement
    log_rs = torch.zeros((nblk,), dtype=torch.float32, device='cuda:0', requires_grad=True)
    opt_rs = torch.optim.Adam([log_rs], lr=lr)
    best_rs_va = best_va; best_log_rs = torch.zeros_like(log_rs).detach().clone(); best_rs_step = 0
    for st in range(row_steps):
        ii = torch.as_tensor(np.random.default_rng(int(cfg.seed) + 7000 + st).choice(tr_rows, size=B, replace=False),
                             dtype=torch.long, device='cuda:0')
        rs = expand_rs(log_rs)
        xn = rms_norm(hidden.index_select(0, ii), best_gamma, ops.eps).to(torch.bfloat16)
        lg = F.linear(xn, W_base).float() * rs.to(torch.float32)[None, :]
        ql = torch.log_softmax(lg, -1)
        tl = TLg.index_select(0, ii).float(); tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        p = torch.exp(tl); kl = (p * (tl - ql)).sum(-1).mean()
        loss = kl + reg_rs * log_rs.square().mean()
        opt_rs.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([log_rs], 1.0); opt_rs.step()
        if (st + 1) % 10 == 0 or st == row_steps - 1:
            vl = eval_kl(va_rows, best_gamma, expand_rs(log_rs.detach()))
            if vl < best_rs_va * (1.0 - 0.002):
                best_rs_va = vl; best_log_rs = log_rs.detach().clone(); best_rs_step = st + 1
            if verbose and ((st + 1) % 10 == 0):
                print(f'[tail_polish] row_scale step {st+1}/{row_steps} loss {float(kl.detach().item()):.5f} '
                      f'val {vl:.6f} best {best_rs_va:.6f} accept_step {best_rs_step}', flush=True)
        del rs, xn, lg, ql, tl, p, kl, loss
    gamma_new = best_gamma.to(torch.bfloat16).cpu().contiguous()
    rs_new = expand_rs(best_log_rs).to(torch.float16).cpu().contiguous()
    after_tr = eval_kl(tr_rows, gamma_new.to('cuda:0'), rs_new.to('cuda:0'))
    after_va = eval_kl(va_rows, gamma_new.to('cuda:0'), rs_new.to('cuda:0'))
    nl_size0 = int((out_dir / 'non_layer.safetensors').stat().st_size)
    lm_size0 = int((out_dir / 'lm_head.safetensors').stat().st_size)
    nl2 = dict(embed_tokens=embed, final_norm=gamma_new, meta=nl_meta)
    tmp = out_dir / '.non_layer.safetensors.tmp'
    save_struct_safetensors(tmp, nl2, metadata={'model_family': 'qwen3_dense'})
    os.replace(tmp, out_dir / 'non_layer.safetensors')
    head2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in head.items()}
    head2['row_scale'] = rs_new
    tmp = out_dir / '.lm_head.safetensors.tmp'
    save_struct_safetensors(tmp, head2, metadata={'model_family': 'qwen3_dense'})
    os.replace(tmp, out_dir / 'lm_head.safetensors')
    assert int((out_dir / 'non_layer.safetensors').stat().st_size) == nl_size0
    assert int((out_dir / 'lm_head.safetensors').stat().st_size) == lm_size0
    got_nl = load_struct_safetensors(out_dir / 'non_layer.safetensors')
    got_h = load_struct_safetensors(out_dir / 'lm_head.safetensors')
    assert got_nl['final_norm'].shape == gamma_new.shape and got_nl['final_norm'].dtype == torch.bfloat16
    assert got_h['row_scale'].shape == rs_new.shape and got_h['row_scale'].dtype == torch.float16
    for kk in head:
        if kk != 'row_scale' and torch.is_tensor(head[kk]):
            assert torch.equal(got_h[kk].view(torch.uint8), head[kk].view(torch.uint8)), kk
    info = dict(stage='tail_polish', steps=int(gamma_steps + row_steps), gamma_steps=int(gamma_steps),
                row_scale_steps=int(row_steps), gamma_best_step=int(best_g_step),
                row_scale_best_step=int(best_rs_step), lr=lr, batch=B,
                n_tokens=int(Ntok), teacher_cache=str(lp_path),
                tail_loss_before=float(base_tr), tail_loss_after=float(after_tr),
                tail_val_before=float(base_va), tail_val_after=float(after_va),
                tail_loss_reduction_pct=100.0 * (1.0 - after_tr / max(base_tr, 1e-30)),
                gamma_mean=float(gamma_new.float().mean().item()),
                row_scale_mean=float(rs_new.float().mean().item()),
                row_scale_min=float(rs_new.float().min().item()),
                row_scale_max=float(rs_new.float().max().item()),
                non_layer_file_bytes=nl_size0, lm_head_file_bytes=lm_size0,
                zero_extra_bytes=True, wall_s=round(time.time() - t0, 1))
    del W_base, TLg, hidden, nl, nl2, head, head2, got_nl, got_h
    gc.collect(); torch.cuda.empty_cache()
    return info


def _refresh_sums_and_config(out_dir: Path, stage3_info: dict):
    cfg_p = out_dir / 'welq_config.json'
    cfg = json.load(open(cfg_p))
    cfg['stage3'] = stage3_info
    tmp = out_dir / '.welq_config.json.tmp'
    tmp.write_text(json.dumps(cfg, indent=2, sort_keys=True, default=str))
    os.replace(tmp, cfg_p)
    lines = []
    for p in sorted(out_dir.glob('*.safetensors')):
        lines.append(f'{_sha256_file(p)}  {p.name}')
    for name in ('welq_config.json', 'allocation.json'):
        if (out_dir / name).exists():
            lines.append(f'{_sha256_file(out_dir / name)}  {name}')
    (out_dir / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


def run_stage3(cfg: QuantConfig, out_dir: Path, snap_dir: Path, cal_path: Path,
               build_dir=None, verbose=True):
    out_dir = Path(out_dir); snap_dir = Path(snap_dir)
    cal_tokens = np.load(cal_path)['tokens']
    info = {}
    if cfg.scale_tune_steps > 0:
        info['block_scale'] = block_scale_tune(cfg, out_dir, snap_dir, cal_tokens,
                                               build_dir=build_dir, verbose=verbose)
    if cfg.tail_polish_steps > 0:
        with torch.enable_grad():
            info['tail_polish'] = tail_polish(cfg, out_dir, snap_dir, build_dir=build_dir, verbose=verbose)
    _refresh_sums_and_config(out_dir, info)
    return info
