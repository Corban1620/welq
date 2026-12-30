"""Batched WELQ-Col128 (T=64) quantizer for Nemotron-Cascade-3 routed MoE experts and dense tensors.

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
HIP-Viterbi multi-BPW encoder (``welq.codebooks.col128.Col128Codec``, T=64).  All matrix
algebra is exact batched versions of the verified exp113/exp114 WELQ recipe.
"""
from __future__ import annotations
import math, time, gc, json
from pathlib import Path
import numpy as np
import torch

from welq.codebooks.col128 import (Col128Codec, words_to_packed_col128, packed_to_words_col128,
                                   ROWS_PER_TILE, NLANES, lane_params)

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


def choose_hadamard_blocks(M: int, N: int, active_M: int | None = None,
                           active_N: int | None = None,
                           max_blk: int = 128):
    """Choose exact 2D Hadamard block sizes isolating zero padding.

    Cascade-3 routed experts are stored padded to 1920 rows/cols while only
    1856 are active (64 zero pad).  A 64-row/col block places the 64 pad rows/cols
    in their own zero block, so the 2D transform never mixes active and padding
    coordinates and the pad scales stay zero.  Non-padded dimensions use the
    largest power-of-two block <= max_blk dividing the active dimension.
    """
    def pick(dim_total, active):
        a = int(dim_total if active is None else active)
        b = 1
        while b * 2 <= max_blk and a % (b * 2) == 0 and dim_total % (b * 2) == 0:
            b *= 2
        # if active is smaller than padded total, ensure blocks align to active
        if active is not None and int(active) % b != 0:
            b = 1
            while b * 2 <= max_blk and int(active) % (b * 2) == 0 and int(dim_total) % (b * 2) == 0:
                b *= 2
        assert b >= 8 and int(dim_total) % b == 0, (dim_total, active, b)
        return int(b)
    return pick(M, active_M), pick(N, active_N)


def had2d_block(x: torch.Tensor, blk_m: int = 128, blk_n: int = 128):
    """Exact normalized separable 2D Sylvester Hadamard on [E,M,N] blocks.

    Applies H_{blk_m} along output rows and H_{blk_n} along input columns; the
    transform is its own inverse (orthogonal, unit Frobenius norm) when both
    dimensions divide the matrix shape.  No padding is allocated.
    """
    assert x.dim() == 3
    E, M, N = x.shape
    assert M % blk_m == 0 and N % blk_n == 0, (M, N, blk_m, blk_n)
    y = had_rows_block(x, blk_m)
    y = had_cols_block(y, blk_n)
    return y


def had2d_zero_padded(x: torch.Tensor, blk_m: int = 128, blk_n: int = 128):
    """Zero-padded 2D Hadamard helper for arbitrary [E,M,N] shapes.

    Pads rows/cols with zeros to multiples of (blk_m, blk_n), applies the
    exact block 2D Hadamard, and crops back.  For Cascade-3 shapes (e.g.
    1856+64 pad, 2688) the pad forms its own block so active coordinates are
    untouched and the padded transform is exactly block-orthogonal.
    """
    assert x.dim() == 3
    E, M, N = x.shape
    pm = (-M) % int(blk_m); pn = (-N) % int(blk_n)
    y = x
    if pm or pn:
        y = torch.nn.functional.pad(y, (0, pn, 0, pm))
    y = had2d_block(y, int(blk_m), int(blk_n))
    return y[..., :M, :N]


def block_ldl_batch(H: torch.Tensor, b: int = 64):
    """Batched block LDL factor L with identity diagonal blocks (b | N)."""
    E, N, _ = H.shape
    assert N % b == 0, (N, b)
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
                    blk_out: int = 128, mult: float = 1.08, sinkhorn: bool = True):
    """Batched WELQ context. W [E,M,N], H [E,N,N] (symmetric PSD)."""
    E, M, N = W.shape
    assert H.shape == (E, N, N)
    assert M % 128 == 0 and M % blk_out == 0 and N % 128 == 0
    blk = choose_blk(N) if blk is None else int(blk)
    assert N % blk == 0
    dev = W.device
    din = deterministic_signs(N, device=dev)
    dout = deterministic_signs(M, device=dev)
    Wf = W.float()
    Hf = H.float()
    # W_rot0 = Had_out128( Had_in_blk( W * dout * din ) )
    y = Wf * dout[None, :, None] * din[None, None, :]
    y = had_cols_block(y, blk)
    y = had_rows_block(y, blk_out)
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
    X = had_cols_block(X, blk)
    X = X * sv[:, None, :]
    X = X * din[None, :, None]
    X = had_rows_block(X, blk)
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
    y = had_rows_block(y, ctx['blk_out'])
    y = y * ctx['dout'][None, :, None] * ctx['sv'][:, None, :]
    y = had_cols_block(y, ctx['blk'])
    y = y * ctx['din'][None, None, :]
    return y


def rms_rel_batch(W_hat: torch.Tensor, W_ref: torch.Tensor):
    num = (W_hat - W_ref).square().mean(dim=(1, 2)).sqrt()
    den = W_ref.square().mean(dim=(1, 2)).sqrt().clamp_min(1e-12)
    return num / den


@torch.no_grad()
def select_delta_batch(codec: Col128Codec, U: torch.Tensor,
                       candidates=(0.55, 0.70, 0.85, 1.0, 1.10, 1.20, 1.30, 1.40, 1.50)):
    """Per-expert Delta minimizing average tile MSE on a column subsample."""
    E, M, N = U.shape
    nt = M // 128
    stride = 32 if N >= 1024 else 16
    cols = torch.arange(0, N, stride, device=U.device)
    C = len(cols)
    sub = U[:, :, cols]  # E,M,C
    best = torch.full((E,), float('inf'), device=U.device)
    bestD = torch.ones((E,), device=U.device)
    for Dc in candidates:
        Xt = (sub / Dc).reshape(E, nt, 128, C).permute(0, 3, 1, 2).reshape(-1, 128).contiguous()
        P, _ = codec.encode_points(Xt, None)
        P = P.reshape(E, C, nt, 128).permute(0, 2, 3, 1).reshape(E, M, C) * Dc
        mse = (sub - P).square().mean(dim=(1, 2))
        upd = mse < best
        best = torch.where(upd, mse, best)
        bestD = torch.where(upd, torch.full_like(bestD, float(Dc)), bestD)
        del Xt, P
    return bestD


@torch.no_grad()
def iter0_ldlq_batch(codec: Col128Codec, U: torch.Tensor, H_it: torch.Tensor,
                     Delta: torch.Tensor, su_eff: torch.Tensor, bsub: int = 64):
    """One-pass block-LDLQ initialization, batched across experts and columns."""
    E, M, N = U.shape
    nt = M // 128
    su2 = su_eff.float().square()
    L = block_ldl_batch(H_it, bsub)
    V = torch.zeros_like(U)
    for b1 in range(N, 0, -bsub):
        b0 = max(0, b1 - bsub)
        B = b1 - b0
        text = U[:, :, b0:b1].clone()
        if b1 < N:
            diff = U[:, :, b1:] - V[:, :, b1:]
            if E == 1:
                text = text + torch.matmul(diff[0], L[0, b1:, b0:b1]).unsqueeze(0)
            else:
                text = text + torch.bmm(diff, L[:, b1:, b0:b1])
        Xt = (text / Delta[:, None, None]).reshape(E, nt, 128, B).permute(0, 3, 1, 2).reshape(-1, 128).contiguous()
        Wt = su2.reshape(E, nt, 128).unsqueeze(1).expand(E, B, nt, 128).reshape(-1, 128).contiguous()
        P, _ = codec.encode_points(Xt, Wt)
        P = P.reshape(E, B, nt, 128).permute(0, 2, 3, 1).reshape(E, M, B) * Delta[:, None, None]
        V[:, :, b0:b1] = P
        del Xt, Wt, P
    return V


@torch.no_grad()
def bcd_batch(codec: Col128Codec, U: torch.Tensor, ctx: dict, W_hf: torch.Tensor,
              Delta: torch.Tensor, V0: torch.Tensor, su_eff: torch.Tensor,
              gammas=GAM_R0, bpar: int = 16, rms_limit: torch.Tensor | None = None,
              bsub: int = 64):
    """P4aB16 full-H BCD, batched across experts. Returns (V, hist, seconds)."""
    t00 = time.time()
    E, M, N = U.shape
    nt = M // 128
    dev = U.device
    su2 = su_eff.float().square()
    V = V0
    active = torch.ones(E, dtype=torch.bool, device=dev)
    if rms_limit is None:
        rms_limit = torch.full((E,), RLIM_FLOOR, device=dev)
    hist = []
    idxN = torch.arange(N, device=dev)
    for ps, gamma in enumerate(gammas):
        prev_rms = rms_rel_batch(decode_U_batch(V, su_eff, ctx), W_hf)
        H_reg = ctx['H_rot'].clone()
        diagadd = gamma * ctx['hs'][:, None] * ctx['mrms_diag']
        H_reg[:, idxN, idxN] = H_reg[:, idxN, idxN] + diagadd
        if E == 1:
            G = torch.matmul((V - U)[0], H_reg[0]).unsqueeze(0)
        else:
            G = torch.bmm(V - U, H_reg)
        J0 = ((V - U) * G).sum(dim=(1, 2))
        Vprev = V.clone()
        diagH = H_reg.diagonal(dim1=-2, dim2=-1)
        for b1 in range(N, 0, -bsub):
            b0 = max(0, b1 - bsub)
            for s1 in range(b1, b0, -bpar):
                s0 = max(b0, s1 - bpar)
                Bp = s1 - s0
                Ysub = V[:, :, s0:s1] - G[:, :, s0:s1] / diagH[:, None, s0:s1].clamp_min(1e-12)
                Xt = (Ysub / Delta[:, None, None]).reshape(E, nt, 128, Bp).permute(0, 3, 1, 2).reshape(-1, 128).contiguous()
                Wt = su2.reshape(E, nt, 128).unsqueeze(1).expand(E, Bp, nt, 128).reshape(-1, 128).contiguous()
                P, _ = codec.encode_points(Xt, Wt)
                Pc = P.reshape(E, Bp, nt, 128).permute(0, 2, 3, 1).reshape(E, M, Bp) * Delta[:, None, None]
                dQ = Pc - V[:, :, s0:s1]
                Hsub = H_reg[:, s0:s1, s0:s1]
                if E == 1:
                    dQH = torch.matmul(dQ[0], Hsub[0]).unsqueeze(0)
                else:
                    dQH = torch.bmm(dQ, Hsub)
                dJ = (dQH * dQ).sum(-1) + 2.0 * (dQ * G[:, :, s0:s1]).sum(-1)
                dj_t = dJ.reshape(E, nt, 128).sum(-1)
                acc_t = (dj_t < 0) & active[:, None]
                dch = torch.where(acc_t[:, :, None, None], dQ.reshape(E, nt, 128, Bp),
                                  torch.zeros((E, nt, 128, Bp), device=dev, dtype=dQ.dtype)).reshape(E, M, Bp)
                V[:, :, s0:s1] = V[:, :, s0:s1] + dch
                # Descending column order: columns >= s0 are never read again in
                # this pass, so only update the remaining left columns 0:s0.
                if s0 > 0:
                    if E == 1:
                        G[0, :, :s0].addmm_(dch[0], H_reg[0, s0:s1, :s0])
                    else:
                        G[:, :, :s0].add_(torch.bmm(dch, H_reg[:, s0:s1, :s0]))
                del Xt, Wt, P, Pc, dQ, dQH, dJ, dch
        r_after = rms_rel_batch(decode_U_batch(V, su_eff, ctx), W_hf)
        J1 = ((V - U) * G).sum(dim=(1, 2))
        accept = (r_after <= torch.maximum(rms_limit, prev_rms) + 1e-9) & (J1 <= J0 * (1 + 1e-9) + 1e-6)
        if not accept.all():
            rej = ~accept
            V[rej] = Vprev[rej]
            active = active & accept
        rec = dict(pass_=ps, gamma=float(gamma),
                   rms_after=[round(float(x), 4) for x in r_after.detach().cpu()],
                   prev_rms=[round(float(x), 4) for x in prev_rms.detach().cpu()],
                   accepted=[bool(x) for x in accept.cpu()],
                   J_mono=[bool(x) for x in (J1 <= J0 * (1 + 1e-9) + 1e-6).cpu()])
        hist.append(rec)
        del H_reg, G, Vprev, diagH
        if not active.any():
            break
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
                        codec: Col128Codec | None = None,
                        blk: int | None = None, blk_out: int = 128,
                        verbose: bool = False,
                        p_bal: float = 1.0,
                        su_mode: str = 'exp116',
                        return_su_modes=None,
                        mode_reencode: bool = False):
    """Quantize a batch of E independent [M,N] matrices with WELQ-Col128 (T=64).

    Returns dict with W_hat bf16 CPU [E,M,N], packed [E,ntr,N/8,16,Lw] uint16 CPU,
    su/sv fp16 CPU, per-expert stats, and exact stored byte counts.
    """
    t_all = time.time()
    codec = codec or Col128Codec(bpw, L, n_lut)
    assert abs(codec.bpw - round(float(bpw), 2)) < 1e-9
    NW=codec.NW
    W = W.to(device=codec.device, dtype=torch.float32)
    H = H.to(device=codec.device, dtype=torch.float32)
    if p_bal < 0.999:
        H = spectral_balance_H_batched(H, p_bal)
    E, M, N = W.shape
    ctx = build_ctx_batch(W, H, blk=blk, blk_out=blk_out, mult=mult)
    ctx.pop('W_rot0', None); ctx.pop('U_star', None)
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
        V0 = iter0_ldlq_batch(codec, ctx['U'], H_it, Delta, ctx['su_eff'], bsub=bsub)
        it_rms = rms_rel_batch(decode_U_batch(V0, ctx['su_eff'], ctx), ctx['Wf'])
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
                                  gammas=gammas, bpar=bpar, rms_limit=rlim, bsub=bsub)
    if verbose:
        print(f'  [welq_batch] E={E} M={M} N={N} bpw={bpw} delta={t_delta:.1f}s iter0={iter0_s:.1f}s bcd={bcd_sec:.1f}s', flush=True)
    fast_done = False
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
        r_b05 = rms_rel_batch(W_b05, ctx['Wf'])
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
        refit_ok = (sq_obj(W1) < sq_obj(W0)) & (rms_rel_batch(W1, ctx['Wf']) <= rlim_t)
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
        W_def = decode_U_batch(V2, su_default, ctx); r_def = rms_rel_batch(W_def, ctx['Wf'])
        W_rid = decode_U_batch(V2, su_ridge, ctx); r_rid = rms_rel_batch(W_rid, ctx['Wf'])
        W_var = decode_U_batch(V2, su_var, ctx); r_var = rms_rel_batch(W_var, ctx['Wf'])
        W_b05 = decode_U_batch(V2, su_blend05, ctx); r_b05 = rms_rel_batch(W_b05, ctx['Wf'])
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
                Wc = decode_U_batch(V2, su_c, ctx); r_c = rms_rel_batch(Wc, ctx['Wf']); del Wc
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
            Bcol_m = max(1, min(64, int(2.5e8 // max(E * (M // 128) * 128 * 4, 1))))
            for m in return_su_modes:
                if m == 'none':
                    sm = ctx['su_eff']; fb = False
                    Wc = decode_U_batch(V2, sm, ctx); r_c = rms_rel_batch(Wc, ctx['Wf']); del Wc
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
                        Xt = (V2[:, :, c0:c1] / Delta[:, None, None]).reshape(E, M // 128, 128, Bc).permute(0, 3, 1, 2).reshape(-1, 128).contiguous()
                        Wt = su2_m.reshape(E, M // 128, 128).unsqueeze(1).expand(E, Bc, M // 128, 128).reshape(-1, 128).contiguous()
                        P, w = codec.encode_points(Xt, Wt)
                        Pgrid = P.reshape(E, Bc, M // 128, 128).permute(0, 2, 3, 1).reshape(E, M, Bc) * Delta[:, None, None]
                        wflat = w.reshape(-1, NW)
                        Pdec = codec.decode_words(wflat).reshape(E, Bc, M // 128, 128).permute(0, 2, 3, 1).reshape(E, M, Bc)
                        Pdec_grid = Pdec * Delta[:, None, None]
                        chunk_biterr = float((Pdec_grid - Pgrid).abs().max())
                        assert chunk_biterr == 0.0, f'mode {m} pack roundtrip bit_error {chunk_biterr} != 0'
                        Vrec_m[:, :, c0:c1] = Pdec_grid
                        del Xt, Wt, P, w, wflat, Pdec, Pdec_grid, Pgrid
                    Wg = decode_U_batch(Vrec_m, fb_su, ctx).to(torch.bfloat16)
                    rms_m = rms_rel_batch(Wg.float(), ctx['Wf'])
                    Wm = Wg.float().cpu()
                    del Vrec_m, Wg, fb_su, su2_m
                    mode_out[m] = dict(W=Wm, su=sm.half().cpu(),
                                       rms=[round(float(x), 4) for x in rms_m.cpu()],
                                       fallback=bool(fb), bit_error_max=0.0)
                else:
                    # un-reencoded quality diagnostic candidate (exact final selected path packs below)
                    Wm = decode_U_batch(V2, sm, ctx).to(torch.bfloat16).float().cpu()
                    mode_out[m] = dict(W=Wm, su=sm.half().cpu(),
                                       rms=[round(float(x), 4) for x in rms_rel_batch(Wm.to(codec.device), ctx['Wf']).cpu()],
                                       fallback=fb)
            out_modes = mode_out
        else:
            out_modes = None
    del W_def, W_rid, W_var, W_b05, Hlast
    # ---- re-encode -> strict bit_error and packing ----
    su2 = su_final.square()
    Vrec = torch.empty_like(V2)
    words_list = []
    Bcol = max(1, min(64, int(2.5e8 // max(E * (M // 128) * 128 * 4, 1))))
    for c0 in range(0, N, Bcol):
        c1 = min(N, c0 + Bcol)
        Bc = c1 - c0
        Xt = (V2[:, :, c0:c1] / Delta[:, None, None]).reshape(E, M // 128, 128, Bc).permute(0, 3, 1, 2).reshape(-1, 128).contiguous()
        Wt = su2.reshape(E, M // 128, 128).unsqueeze(1).expand(E, Bc, M // 128, 128).reshape(-1, 128).contiguous()
        P, w = codec.encode_points(Xt, Wt)
        Pgrid = P.reshape(E, Bc, M // 128, 128).permute(0, 2, 3, 1).reshape(E, M, Bc) * Delta[:, None, None]
        # Verify stored words decode bit-exact to the encoded grid points (pack/unpack round-trip).
        wflat = w.reshape(-1, NW)
        Pdec = codec.decode_words(wflat).reshape(E, Bc, M // 128, 128).permute(0, 2, 3, 1).reshape(E, M, Bc)
        Pdec_grid = Pdec * Delta[:, None, None]
        chunk_biterr = float((Pdec_grid - Pgrid).abs().max())
        assert chunk_biterr == 0.0, f'pack roundtrip bit_error {chunk_biterr} != 0'
        Vrec[:, :, c0:c1] = Pdec_grid
        # w: [E,Bc,nt,2k] -> [E,nt,Bc,2k]
        nt = M // 128
        w2 = w.reshape(E, Bc, nt, NW).permute(0, 2, 1, 3)
        words_list.append(w2)
        del Xt, Wt, P, w, w2, wflat, Pdec, Pdec_grid, Pgrid
    bit_error = torch.zeros((E,), device=Vrec.device)
    words_all = torch.cat(words_list, dim=2)  # [E,nt,N,NW]
    # pad N to multiple of 8 guaranteed
    words_flat = words_all.reshape(E * (M // 128), N, NW).cpu().numpy().astype(np.uint64)
    packed = words_to_packed_col128(words_flat, E * (M // 128), N, codec.k0, codec.k1).reshape(E, M // 128, N // 8, NLANES, codec.lw)
    # final decoded bf16 weights
    W_unp = decode_U_batch(Vrec, su_final, ctx).to(torch.bfloat16).cpu()
    rms_final = rms_rel_batch(W_unp.float(), ctx['Wf'].cpu())
    maxd = (W_unp.float() - ctx['Wf'].cpu()).abs().amax(dim=(1, 2))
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
    packed_bytes = int(codec.packed_bytes(M, N, E))
    scale_bytes = int(E * (M + N) * 2)
    stats['stored_bytes'] = packed_bytes + scale_bytes
    stats['packed_payload_bytes'] = packed_bytes
    stats['scale_bytes'] = scale_bytes
    # H-weighted output norm ratio sqrt(diag(W H W^T)/diag(Wbf H Wbf^T))
    try:
        Whc = W_unp.float().to(codec.device); Wfc = ctx['Wf']
        nq = ((torch.bmm(Whc, ctx['Hf']) * Whc).sum(dim=(1,2))).clamp_min(1e-30)
        nf = ((torch.bmm(Wfc, ctx['Hf']) * Wfc).sum(dim=(1,2))).clamp_min(1e-30)
        stats['norm_ratio_h'] = [round(float(x), 6) for x in torch.sqrt(nq/nf).cpu()]
    except Exception:
        stats['norm_ratio_h'] = [1.0]*E
    out = dict(W=W_unp, packed=packed, su=su_final.half().cpu(), sv=ctx['sv'].half().cpu(),
               din=ctx['din'].cpu(), dout=ctx['dout'].cpu(), stats=stats)
    if out_modes is not None:
        out['su_modes'] = out_modes
    del ctx, V0, V2, Vrec, words_all, words_flat
    gc.collect(); torch.cuda.empty_cache()
    return out
