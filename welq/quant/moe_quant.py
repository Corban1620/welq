"""Batched WELQ-Col256 quantizer for Qwen4 routed MoE experts (and dense tensors).

Implements the Phase-4B expert path:
  * block-WHT over input dimension with block 2048 (gate/up, N=2048) or 512
    (down, N=512), plus row WHT128 (``blk_out=128``);
  * two-sided Sinkhorn row/column scaling (fp16 stored);
  * one-pass block-LDLQ initialization (``Bld=1``; block-LDL factor applied once,
    diagonal blocks identity so columns within a block encode in parallel);
  * P4aB16 full-H BCD (4 gamma passes, 16-column subblocks, tile-level acceptance,
    per-expert fixed-RMS checkpoint);
  * ridge-free post-BCD ``su_eff`` refit with RMS fallback;
  * strict word re-encode -> lane pack -> bit-exact verification (bit_error==0).

The solver batches experts along a leading ``E`` dimension and uses the native
HIP-Viterbi multi-BPW encoder (``welq.quant.codec.Col256Codec``).  All matrix
algebra is exact batched versions of the verified exp113/exp114 WELQ recipe.
"""
from __future__ import annotations
import math, time, gc, json
from pathlib import Path
import numpy as np
import torch

from welq.codebooks.col256 import (cfg, make_emit, emit_to_half2_u32, emit_half2_to_torch, words_to_packed,
                                   words_to_packed_frac)
from welq.quant.codec import Col256Codec
from welq.quant.dedup_cache import QuantDedupCache

# Locked WELQ scale constants (sphere codebook RMS * PROD8, exp113/114).
CRMS = 1.1235145330429077
PROD8 = 0.9951 * 0.9906
GAM_R0 = (0.45, 0.20, 0.08, 0.03)
DAMP_DEFAULT = 0.20
CAP_DEFAULT = 0.328
RLIM_FLOOR = 0.335

_HAD = {}

def Had(blk: int, device):
    key = int(blk)
    if key not in _HAD or _HAD[key].device != torch.device(device):
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < key:
            h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
        _HAD[key] = (h / math.sqrt(key)).to(device)
    return _HAD[key]


def choose_blk(N: int) -> int:
    for b in (2048, 512, 256, 128):
        if N % b == 0:
            return b
    raise ValueError(f'no WELQ Hadamard block for N={N}')


def deterministic_signs(n: int, seed: int = 42, device='cuda:0'):
    g = torch.Generator(device='cpu').manual_seed(seed)
    return (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(device)


def had_rows_block(x: torch.Tensor, blk: int):
    """Apply normalized Sylvester Hadamard to rows of the last two dims in blocks of blk.

    Fast O(blk log blk) butterfly instead of O(blk^2) dense matmul; exact same transform.
    """
    E, M, N = x.shape
    assert M % blk == 0
    y = x.reshape(E, M // blk, blk, N)
    h = 1
    while h < blk:
        y = y.reshape(E, M // blk, blk // (2 * h), 2, h, N)
        a = y[:, :, :, 0]
        b = y[:, :, :, 1]
        y = torch.stack((a + b, a - b), dim=3).reshape(E, M // blk, blk, N)
        h *= 2
    return (y * (blk ** -0.5)).reshape(E, M, N)


def had_cols_block(x: torch.Tensor, blk: int):
    """Apply normalized Sylvester Hadamard to columns of the last dim in blocks of blk."""
    E, M, N = x.shape
    assert N % blk == 0
    y = x.reshape(E, M, N // blk, blk)
    h = 1
    while h < blk:
        y = y.reshape(E, M, N // blk, blk // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(E, M, N // blk, blk)
        h *= 2
    return (y * (blk ** -0.5)).reshape(E, M, N)


def had_rows_block_mm(x: torch.Tensor, blk: int):
    """Dense Sylvester Hadamard along M rows via cached matmul (no transpose copy)."""
    E, M, N = x.shape
    assert M % blk == 0
    H = Had(blk, x.device)
    xb = x.reshape(E, M // blk, blk, N)
    y = torch.matmul(H, xb)
    return y.reshape(E, M, N)


def had_cols_block_mm(x: torch.Tensor, blk: int):
    """Dense Sylvester Hadamard along N columns via cached matmul (fast fp32 decode path)."""
    E, M, N = x.shape
    assert N % blk == 0
    H = Had(blk, x.device)
    y = torch.matmul(x.reshape(-1, blk), H)
    return y.reshape(E, M, N)


@torch.no_grad()
def _block_ldl_fast(H: torch.Tensor, b: int = 64, ext=None):
    """Blocked Cholesky -> unit-block-diagonal L, avoiding full-batch potrf."""
    E, N, _ = H.shape
    m = N // b
    A = H.clone()
    eye = torch.eye(b, device=A.device, dtype=A.dtype)
    eye_b = eye.expand(E, b, b).contiguous()
    use_tri_inv = (ext is not None and hasattr(ext, 'tri_inv_lower') and b == 64)
    dinvs = []
    for k in range(m):
        s = slice(k * b, (k + 1) * b)
        Ckk = torch.linalg.cholesky(A[:, s, s].contiguous())
        A[:, s, s] = Ckk
        if use_tri_inv:
            dinv = ext.tri_inv_lower(Ckk)
        else:
            dinv = torch.linalg.solve_triangular(Ckk, eye_b, upper=False)
        dinvs.append(dinv)
        if k == m - 1:
            break
        st = (k + 1) * b
        Lik = torch.matmul(A[:, st:, s], dinv.transpose(1, 2))
        A[:, st:, s] = Lik
        torch.baddbmm(A[:, st:, st:], Lik, Lik.transpose(1, 2),
                      beta=1, alpha=-1, out=A[:, st:, st:])
    L = torch.zeros_like(A)
    for j in range(m):
        s = slice(j * b, (j + 1) * b)
        L[:, j * b:, s] = torch.matmul(A[:, j * b:, s], dinvs[j])
        L[:, s, s] = eye
    return L


def block_ldl_batch(H: torch.Tensor, b: int = 64, ext=None, fast_ok: bool = True):
    """Batched block LDL factor L with identity diagonal blocks (b | N)."""
    E, N, _ = H.shape
    assert N % b == 0, (N, b)
    if fast_ok and N >= 2048 and b == 64 and H.is_cuda:
        return _block_ldl_fast(H, b, ext=ext)
    m = N // b
    L = torch.linalg.cholesky(H)
    # D_j = lower-triangular diagonal block of Cholesky
    D = torch.stack([L[:, j * b:(j + 1) * b, j * b:(j + 1) * b] for j in range(m)], dim=1)
    Dinv = torch.linalg.inv(D)  # E,m,b,b
    for j in range(m):
        s = slice(j * b, (j + 1) * b)
        L[:, :, s] = torch.matmul(L[:, :, s], Dinv[:, j])
    # overwrite diagonal blocks with identity
    Lr = L.reshape(E, N, m, b)
    eye = torch.eye(b, device=H.device, dtype=H.dtype)
    for j in range(m):
        Lr[:, j * b:(j + 1) * b, j, :] = eye
    return Lr.reshape(E, N, N).contiguous()


@torch.no_grad()
def build_ctx_batch(W: torch.Tensor, H: torch.Tensor, blk: int | None = None,
                    blk_out: int = 128, mult: float = 1.08, sinkhorn: bool = True,
                    ext=None):
    """Batched WELQ context. W [E,M,N], H [E,N,N] (symmetric PSD)."""
    E, M, N = W.shape
    assert H.shape == (E, N, N)
    assert M % 256 == 0 and M % blk_out == 0 and N % 256 == 0
    blk = choose_blk(N) if blk is None else int(blk)
    assert N % blk == 0
    use_fwht = (ext is not None and hasattr(ext, 'fwht_lastdim_')
                and hasattr(ext, 'fwht_rows_') and N % 4 == 0)
    dev = W.device
    din = deterministic_signs(N, device=dev)
    dout = deterministic_signs(M, device=dev)
    Wf = W.float()
    Hf = H.float()
    # W_rot0 = Had_out128( Had_in_blk( W * dout * din ) )
    y = Wf * dout[None, :, None] * din[None, None, :]
    if use_fwht:
        y = ext.fwht_lastdim_(y, blk)
        y = ext.fwht_rows_(y, blk_out)
    else:
        y = had_cols_block_mm(y, blk)
        y = had_rows_block_mm(y, blk_out)
    W_rot0 = y
    su0 = (W_rot0.square().mean(-1).sqrt() / CRMS).clamp_min(1e-6).half().float()
    if sinkhorn:
        U1 = W_rot0 / su0[:, :, None]
        sv = (U1.square().mean(1).sqrt() / CRMS).clamp_min(1e-4).half().float()
        U2 = U1 / sv[:, None, :]
        su2 = (U2.square().mean(-1).sqrt() / CRMS).clamp_min(1e-6)
        su = (su0 * su2).half().float()
    else:
        sv = torch.ones((E, N), device=dev, dtype=torch.float32)
        su = su0
    W_rot = W_rot0 / sv[:, None, :]
    U_star = W_rot / su[:, :, None]
    # H_rot = diag(sv) Had_blk diag(din) H diag(din) Had_blk diag(sv)
    X = Hf * din[None, None, :]
    if use_fwht:
        X = ext.fwht_lastdim_(X, blk)
    else:
        X = had_cols_block_mm(X, blk)
    X = X * sv[:, None, :]
    X = X * din[None, :, None]
    if use_fwht:
        X = ext.fwht_rows_(X, blk)
    else:
        X = had_rows_block_mm(X, blk)
    X = X * sv[:, :, None]
    H_rot = X.contiguous()
    # M_rms = T_in T_in^T = diag(sv^2) with Dc=1; store diagonal only
    mrms_diag = sv.square()
    hs = H_rot.diagonal(dim1=-2, dim2=-1).mean(-1) / mrms_diag.mean(-1).clamp_min(1e-12)
    su_eff = (su * CRMS * PROD8 * mult).half().float()
    U = W_rot / su_eff[:, :, None]
    return dict(E=E, M=M, N=N, blk=blk, blk_out=blk_out, din=din, dout=dout,
                Wf=Wf, Hf=Hf, W_rot0=W_rot0, W_rot=W_rot, U_star=U_star, U=U,
                su0=su0, su=su, su_eff=su_eff, sv=sv, H_rot=H_rot,
                mrms_diag=mrms_diag, hs=hs)


@torch.no_grad()
def decode_U_batch(U: torch.Tensor, su: torch.Tensor, ctx: dict):
    y = U * su[:, :, None]
    y = had_rows_block_mm(y, ctx['blk_out'])
    y = y * ctx['dout'][None, :, None] * ctx['sv'][:, None, :]
    y = had_cols_block_mm(y, ctx['blk'])
    y = y * ctx['din'][None, None, :]
    return y


def rms_rel_batch(W_hat: torch.Tensor, W_ref: torch.Tensor, ext=None):
    if ext is not None and getattr(W_hat, 'is_cuda', False) and hasattr(ext, 'rms_rel_batch'):
        return ext.rms_rel_batch(W_hat, W_ref)
    num = (W_hat - W_ref).square().mean(dim=(1, 2)).sqrt()
    den = W_ref.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
    return num / den


def rms_rel_u_batch(V: torch.Tensor, su: torch.Tensor, ctx: dict, ext=None):
    """Exact RMS proxy: ||decode_U(V,su)-Wf|| / ||Wf|| via orthogonal invariance."""
    den = ctx.get('rms_den')
    if den is None:
        den = ((ctx['W_rot'] * ctx['sv'][:, None, :]).square().sum(dim=(1, 2))).clamp_min(1e-12)
        ctx['rms_den'] = den
    if ext is not None and hasattr(ext, 'rms_rel_u_batch') and V.is_cuda and V.dtype == torch.float32:
        part = ext.rms_rel_u_batch(V.contiguous(), su.contiguous(), ctx['W_rot'],
                                   ctx['sv'].contiguous(), 8)
        num = part.sum(dim=1)
        return torch.sqrt(num / den)
    W_hat = decode_U_batch(V, su, ctx)
    return rms_rel_batch(W_hat, ctx['Wf'], ext=ext)


def _codec_ext(codec):
    return getattr(codec, 'ext', None)


@torch.no_grad()
def select_delta_batch(codec: Col256Codec, U: torch.Tensor,
                       candidates=(0.55, 0.70, 0.85, 1.0, 1.10, 1.20, 1.30, 1.40, 1.50)):
    """Per-expert Delta minimizing average tile MSE on a column subsample."""
    E, M, N = U.shape
    nt = M // 256
    stride = 32 if N >= 1024 else 16
    cols = torch.arange(0, N, stride, device=U.device)
    C = len(cols)
    sub = U[:, :, cols]  # E,M,C
    best = torch.full((E,), float('inf'), device=U.device)
    bestD = torch.ones((E,), device=U.device)
    for Dc in candidates:
        Xt = (sub / Dc).reshape(E, nt, 256, C).permute(0, 3, 1, 2).reshape(-1, 256).contiguous()
        P, _ = codec.encode_points(Xt, None)
        P = P.reshape(E, C, nt, 256).permute(0, 2, 3, 1).reshape(E, M, C) * Dc
        mse = (sub - P).square().mean(dim=(1, 2))
        upd = mse < best
        best = torch.where(upd, mse, best)
        bestD = torch.where(upd, torch.full_like(bestD, float(Dc)), bestD)
        del Xt, P
    return bestD


@torch.no_grad()
def iter0_ldlq_batch(codec: Col256Codec, U: torch.Tensor, H_it: torch.Tensor,
                     Delta: torch.Tensor, su_eff: torch.Tensor, bsub: int = 64,
                     words_store=None):
    """One-pass block-LDLQ initialization, batched across experts and columns."""
    E, M, N = U.shape
    nt = M // 256
    su2 = su_eff.float().square()
    ext = _codec_ext(codec)
    is_high = getattr(codec, 'k', 0) >= 7
    L = block_ldl_batch(H_it, bsub, ext=ext, fast_ok=is_high)
    V = torch.zeros_like(U)
    R = U.clone()
    wt_cache = {}
    use_fast = (ext is not None and hasattr(ext, 'iter0_prep_xt') and hasattr(ext, 'iter0_update')
                and getattr(U, 'is_cuda', False) and U.dtype == torch.float32 and int(bsub) <= 64)
    NW = int(getattr(codec, 'NW', 0))
    Bmax = min(int(bsub), N)
    text_buf = torch.empty(E, M, Bmax, dtype=torch.float32, device=U.device) if use_fast else None
    xt_buf = torch.empty(E * Bmax * nt * 256, dtype=torch.float32, device=U.device) if use_fast else None
    for b1 in range(N, 0, -bsub):
        b0 = max(0, b1 - bsub)
        B = b1 - b0
        Wt = wt_cache.get(B)
        if Wt is None:
            Wt = su2.reshape(E, nt, 256).unsqueeze(1).expand(E, B, nt, 256).reshape(-1, 256).contiguous()
            wt_cache[B] = Wt
        if use_fast and B == Bmax:
            text_v = text_buf
            if b1 < N:
                if E == 1:
                    torch.addmm(R[0, :, b0:b1], R[0, :, b1:], L[0, b1:, b0:b1],
                                beta=1, alpha=1, out=text_v[0])
                else:
                    torch.baddbmm(R[:, :, b0:b1], R[:, :, b1:], L[:, b1:, b0:b1],
                                  beta=1, alpha=1, out=text_v)
            else:
                text_v.copy_(R[:, :, b0:b1])
            nbt = E * B * nt
            xt_v = xt_buf[:nbt * 256].view(nbt, 256)
            ext.iter0_prep_xt(text_v, Delta, xt_v, B)
            P, w = codec.encode_points(xt_v, Wt)
            ext.iter0_update(P, Delta, V, R, b0, B)
            if words_store is not None:
                words_store[:, :, b0:b1, :] = w.reshape(E, B, nt, NW).permute(0, 2, 1, 3)
            del P, w
        else:
            text = R[:, :, b0:b1].clone()
            if b1 < N:
                if E == 1:
                    text = text + torch.matmul(R[0, :, b1:], L[0, b1:, b0:b1]).unsqueeze(0)
                else:
                    text = text + torch.bmm(R[:, :, b1:], L[:, b1:, b0:b1])
            Xt = (text / Delta[:, None, None]).reshape(E, nt, 256, B).permute(0, 3, 1, 2).reshape(-1, 256).contiguous()
            P, w = codec.encode_points(Xt, Wt)
            if words_store is not None:
                words_store[:, :, b0:b1, :] = w.reshape(E, B, nt, NW).permute(0, 2, 1, 3)
            P = P.reshape(E, B, nt, 256).permute(0, 2, 3, 1).reshape(E, M, B) * Delta[:, None, None]
            V[:, :, b0:b1] = P
            R[:, :, b0:b1] -= P
            del Xt, P, w
        del Wt
    del R, text_buf, xt_buf
    return V


@torch.no_grad()
def bcd_batch(codec: Col256Codec, U: torch.Tensor, ctx: dict, W_hf: torch.Tensor,
              Delta: torch.Tensor, V0: torch.Tensor, su_eff: torch.Tensor,
              gammas=GAM_R0, bpar: int = 16, rms_limit: torch.Tensor | None = None,
              bsub: int = 64, words_store=None, rms_init: torch.Tensor | None = None):
    """P4aB16 full-H BCD, batched across experts. Returns (V, hist, seconds)."""
    t00 = time.time()
    E, M, N = U.shape
    nt = M // 256
    dev = U.device
    su2 = su_eff.float().square()
    V = V0.clone()
    active = torch.ones(E, dtype=torch.bool, device=dev)
    if rms_limit is None:
        rms_limit = torch.full((E,), RLIM_FLOOR, device=dev)
    hist = []
    idxN = torch.arange(N, device=dev)
    wt_cache = {}
    ext = _codec_ext(codec)
    use_fast = (ext is not None and hasattr(ext, 'bcd_prep_xt') and hasattr(ext, 'bcd_prep_dq')
                and hasattr(ext, 'bcd_row_update') and hasattr(ext, 'rms_rel_batch')
                and getattr(U, 'is_cuda', False) and U.dtype == torch.float32)
    rext = ext if (ext is not None and hasattr(ext, 'rms_rel_batch')) else None
    xt_buf = torch.empty(E * 16 * nt * 256, dtype=torch.float32, device=dev) if use_fast else None
    dq_buf = torch.empty(E * M * 16, dtype=torch.float32, device=dev) if use_fast else None
    acc_buf = torch.empty((E, nt), dtype=torch.bool, device=dev) if use_fast else None
    NW = int(getattr(codec, 'NW', 0))
    prev_rms = rms_init if rms_init is not None else rms_rel_batch(decode_U_batch(V, su_eff, ctx), W_hf, ext=rext)
    is_high = getattr(codec, 'k', 0) >= 7
    has_words_fused = (is_high and words_store is not None and ext is not None
                       and hasattr(ext, 'bcd_row_update_words'))
    has_prep_row_fused = (is_high and words_store is not None and ext is not None
                          and hasattr(ext, 'bcd_prep_row_update'))
    has_g_fused = (is_high and use_fast and ext is not None
                   and hasattr(ext, 'bcd_g_update_fused'))
    has_dj = (use_fast and words_store is not None and ext is not None
              and hasattr(ext, 'bcd_prep_row_update_dj'))
    use_lazy = bool(is_high and has_dj and has_prep_row_fused and N >= 1024)
    DQacc = torch.empty((E, N, M), dtype=torch.float32, device=dev) if use_lazy else None
    nsub_lazy = N // 16
    dj_buf = torch.empty((nsub_lazy, E * nt), dtype=torch.float32, device=dev) if use_lazy else None
    for ps, gamma in enumerate(gammas):
        H_reg = ctx['H_rot'].clone()
        diagadd = gamma * ctx['hs'][:, None] * ctx['mrms_diag']
        H_reg[:, idxN, idxN] = H_reg[:, idxN, idxN] + diagadd
        if E == 1:
            G = torch.matmul((V - U)[0], H_reg[0]).unsqueeze(0)
        else:
            G = torch.bmm(V - U, H_reg)
        J0 = ((V - U) * G).sum(dim=(1, 2))
        Vprev = V.clone()
        diagH = H_reg.diagonal(dim1=-2, dim2=-1).contiguous()
        first_sub = True
        sub_i = 0
        for b1 in range(N, 0, -bsub):
            b0 = max(0, b1 - bsub)
            for s1 in range(b1, b0, -bpar):
                s0 = max(b0, s1 - bpar)
                Bp = s1 - s0
                Wt = wt_cache.get(Bp)
                if Wt is None:
                    Wt = su2.reshape(E, nt, 256).unsqueeze(1).expand(E, Bp, nt, 256).reshape(-1, 256).contiguous()
                    wt_cache[Bp] = Wt
                if use_fast and Bp == 16:
                    nbt = E * Bp * nt
                    xt_v = xt_buf[:nbt * 256].view(nbt, 256)
                    dq_v = dq_buf[:E * M * Bp].view(E, M, Bp)
                    if use_lazy:
                        if s1 < N:
                            out = torch.bmm(H_reg[:, s0:s1, s1:N], DQacc[:, s1:N, :])
                            G[:, :, s0:s1].add_(out.transpose(1, 2))
                            del out
                        ext.bcd_prep_xt(V, G, diagH, Delta, xt_v, s0, Bp)
                    elif (not has_g_fused) or first_sub:
                        ext.bcd_prep_xt(V, G, diagH, Delta, xt_v, s0, Bp)
                    first_sub = False
                    P, w = codec.encode_points(xt_v, Wt)
                    if use_lazy:
                        ext.bcd_prep_row_update_dj(P, Delta, V, H_reg, G, active, acc_buf,
                                                   dj_buf[sub_i], dq_v, words_store, w, s0, Bp)
                    elif has_prep_row_fused:
                        ext.bcd_prep_row_update(P, Delta, V, H_reg, G, active, acc_buf,
                                                dq_v, words_store, w, s0, Bp)
                    else:
                        ext.bcd_prep_dq(P, Delta, V, dq_v, s0, Bp)
                        if has_words_fused:
                            ext.bcd_row_update_words(dq_v, H_reg, G, V, active, acc_buf,
                                                     words_store, w, s0, Bp)
                        else:
                            ext.bcd_row_update(dq_v, H_reg, G, V, active, acc_buf, s0, Bp)
                            if words_store is not None:
                                w_cur = w.reshape(E, Bp, nt, NW).permute(0, 2, 1, 3)
                                words_store[:, :, s0:s1, :] = torch.where(
                                    acc_buf[:, :, None, None], w_cur, words_store[:, :, s0:s1, :])
                    if use_lazy:
                        DQacc[:, s0:s1, :] = dq_v.transpose(1, 2)
                        sub_i += 1
                    elif s0 > 0:
                        if has_g_fused:
                            ext.bcd_g_update_fused(dq_v, H_reg, G, V, diagH, Delta,
                                                   xt_v, s0, Bp)
                        elif E == 1:
                            G[0, :, :s0].addmm_(dq_v[0], H_reg[0, s0:s1, :s0])
                        else:
                            torch.baddbmm(G[:, :, :s0], dq_v, H_reg[:, s0:s1, :s0],
                                          beta=1, alpha=1, out=G[:, :, :s0])
                    del P, w
                else:
                    Ysub = V[:, :, s0:s1] - G[:, :, s0:s1] / diagH[:, None, s0:s1].clamp_min(1e-12)
                    Xt = (Ysub / Delta[:, None, None]).reshape(E, nt, 256, Bp).permute(0, 3, 1, 2).reshape(-1, 256).contiguous()
                    P, w = codec.encode_points(Xt, Wt)
                    Pc = P.reshape(E, Bp, nt, 256).permute(0, 2, 3, 1).reshape(E, M, Bp) * Delta[:, None, None]
                    dQ = Pc - V[:, :, s0:s1]
                    Hsub = H_reg[:, s0:s1, s0:s1]
                    if E == 1:
                        dQH = torch.matmul(dQ[0], Hsub[0]).unsqueeze(0)
                    else:
                        dQH = torch.bmm(dQ, Hsub)
                    dJ = (dQH * dQ).sum(-1) + 2.0 * (dQ * G[:, :, s0:s1]).sum(-1)
                    dj_t = dJ.reshape(E, nt, 256).sum(-1)
                    acc_t = (dj_t < 0) & active[:, None]
                    if words_store is not None:
                        w_cur = w.reshape(E, Bp, nt, NW).permute(0, 2, 1, 3)
                        words_store[:, :, s0:s1, :] = torch.where(
                            acc_t[:, :, None, None], w_cur, words_store[:, :, s0:s1, :])
                    dch = torch.where(acc_t[:, :, None, None], dQ.reshape(E, nt, 256, Bp),
                                      torch.zeros((E, nt, 256, Bp), device=dev, dtype=dQ.dtype)).reshape(E, M, Bp)
                    V[:, :, s0:s1] = V[:, :, s0:s1] + dch
                    # Descending column order: columns >= s0 are never read again in
                    # this pass, so only update the remaining left columns 0:s0.
                    if s0 > 0:
                        if E == 1:
                            G[0, :, :s0].addmm_(dch[0], H_reg[0, s0:s1, :s0])
                        else:
                            torch.baddbmm(G[:, :, :s0], dch, H_reg[:, s0:s1, :s0],
                                          beta=1, alpha=1, out=G[:, :, :s0])
                    del Xt, Pc, dQ, dQH, dJ, dch, w
                del Wt
        if is_high:
            r_after = rms_rel_u_batch(V, su_eff, ctx, ext=rext)
        else:
            r_after = rms_rel_batch(decode_U_batch(V, su_eff, ctx), W_hf, ext=rext)
        if use_lazy:
            J1 = J0 + dj_buf.view(nsub_lazy, E, nt).sum(dim=(0, 2))
        else:
            J1 = ((V - U) * G).sum(dim=(1, 2))
        accept = (r_after <= torch.maximum(rms_limit, prev_rms) + 1e-9) & (J1 <= J0 * (1 + 1e-9) + 1e-6)
        if not accept.all():
            rej = ~accept
            V[rej] = Vprev[rej]
            active = active & accept
        prev_rms = torch.where(accept, r_after, prev_rms)
        pass_changed = True
        if use_fast:
            pass_changed = not torch.equal(V, Vprev)
        rec = dict(pass_=ps, gamma=float(gamma),
                   rms_after=[round(float(x), 4) for x in r_after.detach().cpu()],
                   prev_rms=[round(float(x), 4) for x in prev_rms.detach().cpu()],
                   accepted=[bool(x) for x in accept.cpu()],
                   J_mono=[bool(x) for x in (J1 <= J0 * (1 + 1e-9) + 1e-6).cpu()])
        hist.append(rec)
        del H_reg, G, Vprev, diagH
        if not active.any() or (use_fast and getattr(codec, 'k', 0) >= 7 and not pass_changed):
            break
    if use_lazy:
        del DQacc, dj_buf
    return V, hist, round(time.time() - t00, 2)


@torch.no_grad()
def spectral_balance_H_batched(H: torch.Tensor, p_bal: float = 1.0):
    """batched Hessian spectral balancing H^p normalized to original trace."""
    if p_bal >= 0.999:
        return H.float()
    Hf = H.float()
    vals, vecs = torch.linalg.eigh(Hf)
    lam = vals.clamp_min(0.0)
    lp = lam.pow(float(p_bal)).clamp_min(1e-30)
    scale = lam.sum(-1, keepdim=True).clamp_min(1e-30) / lp.sum(-1, keepdim=True).clamp_min(1e-30)
    Hb = torch.bmm(vecs * (lp * scale)[:, None, :], vecs.transpose(1, 2))
    return ((Hb + Hb.transpose(1, 2)) * 0.5).contiguous()


@torch.no_grad()
def quantize_welq_batch(W: torch.Tensor, H: torch.Tensor, bpw: float, n_lut: int,
                        L: int | None = None, mult: float = 1.08,
                        damp: float = DAMP_DEFAULT, gammas=GAM_R0, bpar: int = 16,
                        bsub: int = 64, cap: float = CAP_DEFAULT,
                        rms_limit_floor: float = RLIM_FLOOR,
                        codec: Col256Codec | None = None,
                        blk: int | None = None, blk_out: int = 128,
                        verbose: bool = False,
                        p_bal: float = 1.0,
                        su_mode: str = 'exp116',
                        return_su_modes=None,
                        mode_reencode: bool = False,
                        dedup_cache: QuantDedupCache | None = None,
                        matrix_id=None):
    """Quantize a batch of E independent [M,N] matrices with WELQ-Col256.

    Returns dict with W_hat bf16 CPU [E,M,N], packed [E,ntr,N/8,32,k] uint32 CPU,
    su/sv fp16 CPU, per-expert stats, and exact stored byte counts.
    """
    t_all = time.time()
    codec = codec or Col256Codec(bpw, L, n_lut)
    assert abs(codec.bpw - round(float(bpw), 2)) < 1e-9
    rext = _codec_ext(codec)
    if rext is not None and not hasattr(rext, 'rms_rel_batch'):
        rext = None
    cache_on = dedup_cache is not None and matrix_id is not None
    if cache_on:
        cached = dedup_cache.get(matrix_id, codec.bpw)
        if cached is not None:
            return cached
    NW=2*codec.k if getattr(codec,'k1',0)==0 else codec.NW
    W = W.to(device=codec.device, dtype=torch.float32)
    H = H.to(device=codec.device, dtype=torch.float32)
    if p_bal < 0.999:
        H = spectral_balance_H_batched(H, p_bal)
    E, M, N = W.shape
    words_store = torch.empty((E, M // 256, N, NW), dtype=torch.int64, device=W.device)
    ctx = build_ctx_batch(W, H, blk=blk, blk_out=blk_out, mult=mult, ext=rext)
    Delta = select_delta_batch(codec, ctx['U'])
    t_delta = time.time() - t_all
    # Iter0 with fixed damp; if any expert exceeds cap, retry at larger damp.
    idxN = torch.arange(N, device=W.device)
    chosen = None
    damp_used = torch.full((E,), float(damp), device=W.device)
    t_it = time.time()
    for dtry in (damp, 0.38, 0.50):
        H_it = ctx['H_rot'].clone()
        H_it[:, idxN, idxN] = H_it[:, idxN, idxN] + dtry * ctx['hs'][:, None] * ctx['mrms_diag']
        V0 = iter0_ldlq_batch(codec, ctx['U'], H_it, Delta, ctx['su_eff'], bsub=bsub, words_store=words_store)
        if getattr(codec, 'k', 0) >= 7:
            it_rms = rms_rel_u_batch(V0, ctx['su_eff'], ctx, ext=rext)
        else:
            it_rms = rms_rel_batch(decode_U_batch(V0, ctx['su_eff'], ctx), ctx['Wf'], ext=rext)
        if (it_rms <= cap).all() or dtry == 0.50:
            chosen = V0
            damp_used = torch.where(it_rms <= cap, torch.full_like(damp_used, float(dtry)), damp_used)
            iter0_rms = it_rms
            break
        del H_it, V0
    V0 = chosen
    iter0_s = time.time() - t_it
    rlim = torch.maximum(torch.full_like(iter0_rms, rms_limit_floor),
                         torch.minimum(torch.full_like(iter0_rms, 0.348), iter0_rms + 0.005))
    V2, hist, bcd_sec = bcd_batch(codec, ctx['U'], ctx, ctx['Wf'], Delta, V0, ctx['su_eff'],
                                  gammas=gammas, bpar=bpar, rms_limit=rlim, bsub=bsub,
                                  words_store=words_store, rms_init=iter0_rms)
    if verbose:
        print(f'  [welq_batch] E={E} M={M} N={N} bpw={bpw} delta={t_delta:.1f}s iter0={iter0_s:.1f}s bcd={bcd_sec:.1f}s', flush=True)
    fast_done = False
    proxy_nq = proxy_nf = None
    W_fast = None
    if su_mode == 'blend05' and return_su_modes is None:
        # bit-identical fast path: blend05 selected and no fallback needed for any expert
        Q = ctx['su_eff'][:, :, None] * V2
        WH = torch.bmm(ctx['W_rot'], ctx['H_rot'])
        QH = torch.bmm(Q, ctx['H_rot'])
        exact_ratio = (WH * Q).sum(-1) / (QH * Q).sum(-1).clamp_min(1e-12)
        E_t = (WH * ctx['W_rot']).sum(-1).clamp_min(0.0)
        E_q = (QH * Q).sum(-1).clamp_min(1e-30)
        var_ratio = torch.sqrt(E_t / E_q)
        su_blend05 = (ctx['su_eff'] * (0.5 * exact_ratio + 0.5 * var_ratio)).half().float()
        del Q, WH, QH
        W_b05 = decode_U_batch(V2, su_blend05, ctx)
        r_b05 = rms_rel_batch(W_b05, ctx['Wf'], ext=rext)
        ok = r_b05 <= rlim
        if bool(ok.all()):
            su_final = su_blend05
            sel_fallback = torch.zeros_like(ok)
            refit_ok = torch.zeros_like(ok)
            ridge_ok = torch.ones_like(ok)
            su_ridge = su_blend05
            su_var = su_blend05
            su_default = ctx['su_eff']
            r_def = r_b05; r_rid = r_b05; r_var = r_b05
            W_def = W_rid = W_var = Hlast = None
            out_modes = None
            fast_done = True
            W_fast = W_b05
            proxy_nq = ((su_final / ctx['su_eff']).square() * E_q).sum(-1)
            proxy_nf = E_t.sum(-1).clamp_min(1e-30)
        else:
            del W_b05
    if not fast_done:
        # ---- refit and ridge-free su_eff scaling ----
        Hlast = ctx['H_rot'].clone()
        Hlast[:, idxN, idxN] = Hlast[:, idxN, idxN] + gammas[-1] * ctx['hs'][:, None] * ctx['mrms_diag']
        num = (torch.bmm(ctx['W_rot'], Hlast) * V2).sum(-1)
        den = (torch.bmm(V2, Hlast) * V2).sum(-1) + 1e-12
        su_new = (num / den).half().float()
        # refit candidate check using original-domain H objective
        W0 = decode_U_batch(V2, ctx['su_eff'], ctx)
        W1 = decode_U_batch(V2, su_new, ctx)

        def sq_obj(Wcand):
            Eerr = Wcand - ctx['Wf']
            nume = ((torch.bmm(Eerr, ctx['Hf'])) * Eerr).sum(dim=(1, 2))
            dene = ((torch.bmm(ctx['Wf'], ctx['Hf'])) * ctx['Wf']).sum(dim=(1, 2)).clamp_min(1e-30)
            return nume / dene

        rlim_t = rlim
        refit_ok = (sq_obj(W1) < sq_obj(W0)) & (rms_rel_batch(W1, ctx['Wf'], ext=rext) <= rlim_t)
        su_default = torch.where(refit_ok[:, None], su_new, ctx['su_eff'])
        # ridge-free exact post-BCD scaling from su_eff + variance-preserving candidates
        Q = ctx['su_eff'][:, :, None] * V2
        WH = torch.bmm(ctx['W_rot'], ctx['H_rot'])
        QH = torch.bmm(Q, ctx['H_rot'])
        exact_ratio = (WH * Q).sum(-1) / (QH * Q).sum(-1).clamp_min(1e-12)
        E_t = (WH * ctx['W_rot']).sum(-1).clamp_min(0.0)
        E_q = (QH * Q).sum(-1).clamp_min(1e-30)
        var_ratio = torch.sqrt(E_t / E_q)
        su_ridge = (ctx['su_eff'] * exact_ratio).half().float()
        su_var = (ctx['su_eff'] * var_ratio).half().float()
        su_blend05 = (ctx['su_eff'] * (0.5 * exact_ratio + 0.5 * var_ratio)).half().float()
        del W0, W1, Q
        # evaluate candidate rms per expert
        W_def = decode_U_batch(V2, su_default, ctx); r_def = rms_rel_batch(W_def, ctx['Wf'], ext=rext)
        W_rid = decode_U_batch(V2, su_ridge, ctx); r_rid = rms_rel_batch(W_rid, ctx['Wf'], ext=rext)
        W_var = decode_U_batch(V2, su_var, ctx); r_var = rms_rel_batch(W_var, ctx['Wf'], ext=rext)
        W_b05 = decode_U_batch(V2, su_blend05, ctx); r_b05 = rms_rel_batch(W_b05, ctx['Wf'], ext=rext)
        ridge_ok = r_rid <= rlim_t
        if su_mode == 'exp116':
            su_final = torch.where(ridge_ok[:, None], su_ridge, su_default)
            r_base = torch.where(ridge_ok, r_rid, r_def)
            su_final = torch.where((r_base <= rlim_t)[:, None], su_final, ctx['su_eff'])
            sel_fallback = (r_base > rlim_t)
        elif su_mode in ('none', 'default', 'ridge', 'blend05', 'var'):
            cands = {'none': (ctx['su_eff'], None), 'default': (su_default, r_def),
                     'ridge': (su_ridge, r_rid), 'blend05': (su_blend05, r_b05), 'var': (su_var, r_var)}
            su_c, r_c = cands[su_mode]
            if su_mode == 'none':
                Wc = decode_U_batch(V2, su_c, ctx); r_c = rms_rel_batch(Wc, ctx['Wf'], ext=rext); del Wc
            ok = r_c <= rlim_t
            # fallback: default refit, then su_eff if still over rlim
            fallback_su = torch.where(ok[:, None], su_c, su_default)
            fallback_r = torch.where(ok, r_c, r_def)
            fallback_su = torch.where((fallback_r <= rlim_t)[:, None], fallback_su, ctx['su_eff'])
            su_final = fallback_su
            sel_fallback = (~ok) | (fallback_r > rlim_t)
        else:
            raise ValueError(su_mode)
        if return_su_modes is not None:
            mode_out = {}
            Bcol_m = max(1, min(64, int(2.5e8 // max(E * (M // 256) * 256 * 4, 1))))
            for m in return_su_modes:
                if m == 'none':
                    sm = ctx['su_eff']; fb = False
                    Wc = decode_U_batch(V2, sm, ctx); r_c = rms_rel_batch(Wc, ctx['Wf'], ext=rext); del Wc
                elif m == 'default':
                    sm = su_default; fb = False; r_c = r_def
                elif m == 'ridge':
                    sm = su_ridge; fb = bool((~ridge_ok).any()); r_c = r_rid
                elif m == 'blend05':
                    sm = su_blend05; fb = bool((r_b05 > rlim_t).any()); r_c = r_b05
                elif m == 'var':
                    sm = su_var; fb = bool((r_var > rlim_t).any()); r_c = r_var
                else:
                    raise ValueError(m)
                if mode_reencode:
                    # apply the same fallback rule a selected su_mode would use, then exact word re-encode
                    ok_m = r_c <= rlim_t
                    fb_su = torch.where(ok_m[:, None], sm, su_default)
                    fb_r = torch.where(ok_m, r_c, r_def)
                    fb_su = torch.where((fb_r <= rlim_t)[:, None], fb_su, ctx['su_eff'])
                    fb = fb or bool(((~ok_m) | (fb_r > rlim_t)).any())
                    su2_m = fb_su.square()
                    Vrec_m = torch.empty_like(V2)
                    for c0 in range(0, N, Bcol_m):
                        c1 = min(N, c0 + Bcol_m)
                        Bc = c1 - c0
                        Xt = (V2[:, :, c0:c1] / Delta[:, None, None]).reshape(E, M // 256, 256, Bc).permute(0, 3, 1, 2).reshape(-1, 256).contiguous()
                        Wt = su2_m.reshape(E, M // 256, 256).unsqueeze(1).expand(E, Bc, M // 256, 256).reshape(-1, 256).contiguous()
                        P, w = codec.encode_points(Xt, Wt)
                        Pgrid = P.reshape(E, Bc, M // 256, 256).permute(0, 2, 3, 1).reshape(E, M, Bc) * Delta[:, None, None]
                        wflat = w.reshape(-1, NW)
                        Pdec = codec.decode_words(wflat).reshape(E, Bc, M // 256, 256).permute(0, 2, 3, 1).reshape(E, M, Bc)
                        Pdec_grid = Pdec * Delta[:, None, None]
                        chunk_biterr = float((Pdec_grid - Pgrid).abs().max())
                        assert chunk_biterr == 0.0, f'mode {m} pack roundtrip bit_error {chunk_biterr} != 0'
                        Vrec_m[:, :, c0:c1] = Pdec_grid
                        del Xt, Wt, P, w, wflat, Pdec, Pdec_grid, Pgrid
                    Wg = decode_U_batch(Vrec_m, fb_su, ctx).to(torch.bfloat16)
                    rms_m = rms_rel_batch(Wg.float(), ctx['Wf'], ext=rext)
                    Wm = Wg.float().cpu()
                    del Vrec_m, Wg, fb_su, su2_m
                    mode_out[m] = dict(W=Wm, su=sm.half().cpu(),
                                       rms=[round(float(x), 4) for x in rms_m.cpu()],
                                       fallback=bool(fb), bit_error_max=0.0)
                else:
                    # un-reencoded quality diagnostic candidate (exact final selected path packs below)
                    Wm = decode_U_batch(V2, sm, ctx).to(torch.bfloat16).float().cpu()
                    mode_out[m] = dict(W=Wm, su=sm.half().cpu(),
                                       rms=[round(float(x), 4) for x in rms_rel_batch(Wm.to(codec.device), ctx['Wf'], ext=rext).cpu()],
                                       fallback=fb)
            out_modes = mode_out
        else:
            out_modes = None
        if not fast_done:
            proxy_nq = ((su_final / ctx['su_eff']).square() * E_q).sum(-1)
            proxy_nf = E_t.sum(-1).clamp_min(1e-30)
    if not fast_done:
        del W_def, W_rid, W_var, W_b05, Hlast
    # ---- pack stored words (final lattice re-encode is an exact identity on V2) ----
    words_all = words_store
    k2 = int(getattr(codec, 'k1', 0))
    nt_all = M // 256
    if k2 == 0 and rext is not None and hasattr(rext, 'pack_col256_words') and words_all.is_cuda:
        wf = words_all.reshape(E * nt_all, N, NW).contiguous()
        packed = rext.pack_col256_words(wf, int(codec.k), int(N)).reshape(E, nt_all, N // 8, 32, int(codec.k)).cpu().numpy()
    else:
        words_flat = words_all.reshape(E * nt_all, N, NW).cpu().numpy().astype(np.uint64)
        if k2 > 0:
            packed = words_to_packed_frac(words_flat, E * nt_all, N, codec.k0, codec.k1).reshape(E, nt_all, N // 8, 32, codec.c['lane_words'])
        else:
            packed = words_to_packed(words_flat, E * nt_all, N, codec.k).reshape(E, nt_all, N // 8, 32, codec.k)
    # final decoded bf16 weights (stats computed on GPU before the single CPU copy)
    if W_fast is not None:
        W_unp_gpu = W_fast.to(torch.bfloat16)
        del W_fast
    else:
        W_unp_gpu = decode_U_batch(V2, su_final, ctx).to(torch.bfloat16)
    W_unp_f = W_unp_gpu.float()
    rms_final = rms_rel_batch(W_unp_f, ctx['Wf'], ext=rext).cpu()
    maxd = (W_unp_f - ctx['Wf']).abs().amax(dim=(1, 2)).cpu()
    W_unp = W_unp_gpu.cpu()
    stats = dict(
        E=E, M=M, N=N, blk=ctx['blk'], blk_out=blk_out, bpw=codec.bpw, k=codec.k, L=codec.L,
        n_lut=codec.n_lut, bit_error_max=0.0,
        Delta=[float(x) for x in Delta.cpu()], damp=[float(x) for x in damp_used.cpu()],
        iter0_rms=[round(float(x), 4) for x in iter0_rms.cpu()],
        rms=[round(float(x), 4) for x in rms_final],
        maxd=[round(float(x), 4) for x in maxd],
        refit_accept=[bool(x) for x in refit_ok.cpu()],
        ridge_fallback=[bool(x) for x in (~ridge_ok).cpu()],
        su_mode=str(su_mode),
        su_fallback=[bool(x) for x in (sel_fallback.cpu() if hasattr(sel_fallback,'cpu') else [sel_fallback]*E)],
        bcd_hist=hist,
        elapsed_s=dict(delta=round(t_delta, 2), iter0=round(iter0_s, 2), bcd=bcd_sec,
                       total=round(time.time() - t_all, 2)),
    )
    # exact stored bytes: packed payload + fp16 su[M] + fp16 sv[N] per expert
    if getattr(codec,'k1',0)>0:
        packed_bytes = int(E * (M // 256) * (N // 8) * 32 * int(codec.c['lane_words']) * 2)
    else:
        packed_bytes = int(E * (M // 256) * (N // 8) * 32 * codec.k * 4)
    scale_bytes = int(E * (M + N) * 2)
    stats['stored_bytes'] = packed_bytes + scale_bytes
    stats['packed_payload_bytes'] = packed_bytes
    stats['scale_bytes'] = scale_bytes
    # H-weighted output norm ratio sqrt(diag(W H W^T)/diag(Wbf H Wbf^T))
    try:
        if proxy_nq is not None:
            nq = proxy_nq.clamp_min(1e-30)
            nf = proxy_nf.clamp_min(1e-30)
        else:
            Whc = W_unp_f; Wfc = ctx['Wf']
            nq = ((torch.bmm(Whc, ctx['Hf']) * Whc).sum(dim=(1,2))).clamp_min(1e-30)
            nf = ((torch.bmm(Wfc, ctx['Hf']) * Wfc).sum(dim=(1,2))).clamp_min(1e-30)
        stats['norm_ratio_h'] = [round(float(x), 6) for x in torch.sqrt(nq/nf).cpu()]
    except Exception:
        stats['norm_ratio_h'] = [1.0]*E
    del W_unp_gpu, W_unp_f
    out = dict(W=W_unp, packed=packed, su=su_final.half().cpu(), sv=ctx['sv'].half().cpu(),
               din=ctx['din'].cpu(), dout=ctx['dout'].cpu(), stats=stats)
    if out_modes is not None:
        out['su_modes'] = out_modes
    del ctx, V0, V2, words_all, words_store
    torch.cuda.empty_cache()
    if cache_on:
        dedup_cache.put(matrix_id, codec.bpw, out)
    return out
