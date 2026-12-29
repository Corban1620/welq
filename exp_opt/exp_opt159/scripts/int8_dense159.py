"""H-weighted INT8 LDLQ + BCD dense-spine / lm_head quantizer for exp159."""
from __future__ import annotations
import os, time, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
import torch

@torch.no_grad()
def prep_chol(H, damp=1e-3):
    Hs = 0.5 * (H.float() + H.float().T)
    dm = Hs.diagonal().mean().clamp_min(1e-12)
    I = torch.eye(Hs.shape[0], device=Hs.device, dtype=torch.float32)
    Hd = Hs + I * (float(damp) * dm)
    Lc = None
    for jit in (0.0, 1e-5, 1e-4, 1e-3, 1e-2):
        try:
            if jit:
                Hd = Hs + I * ((float(damp) + jit) * dm)
            Lc = torch.linalg.cholesky(Hd)
            break
        except Exception:
            Lc = None
    if Lc is None:
        raise RuntimeError('Cholesky failed')
    return Lc.contiguous(), Hd.contiguous()


@torch.no_grad()
def int8_ldlq_bcd_rows(W, H, passes=2, damp=1e-3, refit=True, chol=None, log_fn=None):
    """Per-row symmetric INT8 ([-127,127]) LDLQ + coordinate-descent BCD with H weighting.

    W [M,N] float/BF16, H [N,N] PSD input Hessian; returns int8 q [M,N] CPU and fp16
    per-row refit scales [M] CPU.  Cholesky factor may be shared across matrices with the
    same input Hessian (e.g. q/k/v/o_gate sharing xmix)."""
    t0 = time.time(); Wf = W.detach().float().contiguous(); M, N = Wf.shape
    if chol is None:
        Lc, Hd = prep_chol(H, damp=damp)
    else:
        Lc, Hd = chol
    t1 = time.time()
    amax = Wf.abs().amax(1, keepdim=True).clamp_min(1e-12)
    s1 = (amax / 127.0).half().float().clamp_min(1e-8)
    s = s1[:, 0]
    r = torch.zeros(N, M, device=Wf.device, dtype=torch.float32)
    Q = torch.zeros(M, N, device=Wf.device, dtype=torch.float32)
    for j in range(N - 1, -1, -1):
        corr = (Lc[j + 1:, j] @ r[j + 1:]) if j < N - 1 else torch.zeros(M, device=Wf.device)
        tgt = Wf[:, j] - corr / Lc[j, j]
        qj = torch.round(tgt / s).clamp(-127, 127)
        Q[:, j] = qj; r[j] = qj * s - Wf[:, j]
    if passes > 0:
        e = Q * s[:, None] - Wf
        dg = torch.diagonal(Hd)
        Hc = Hd.contiguous()
        for _ in range(int(passes)):
            corr = e @ Hc
            for j in range(N):
                excl = corr[:, j] - dg[j] * e[:, j]
                tgt = Wf[:, j] - excl / dg[j]
                qj = torch.round(tgt / s).clamp(-127, 127)
                de = qj * s - Wf[:, j] - e[:, j]
                Q[:, j] = qj; e[:, j] += de
                corr.add_(de[:, None] * Hc[j][None, :])
            del corr
    if refit:
        PH = Hd @ Q.T  # [N,M]
        num = (PH * Wf.T).sum(0)
        den = (PH * Q.T).sum(0).clamp_min(1e-30)
        s_final = (num / den).clamp_min(1e-5).half()
    else:
        s_final = s.half()
    q8 = Q.to(torch.int8).contiguous().cpu()
    scales = s_final.contiguous().cpu()
    if log_fn:
        log_fn(f'int8 {M}x{N} passes={passes} wall={time.time()-t0:.2f}s chol={t1-t0:.2f}s')
    del Wf, Q, r, s, s_final
    return q8, scales


def relative_err_h(q, scale, W, H):
    """Return H-weighted relative error ||(W_hat-W)||_H^2 / ||W||_H^2 and RMS-ish."""
    Wf = W.float(); M, N = Wf.shape
    Wh = q.to(Wf.device).float() * scale.to(Wf.device).float()[:, None]
    D = Wh - Wf
    num = ((D @ H.float()) * D).sum()
    den = ((Wf @ H.float()) * Wf).sum().clamp_min(1e-30)
    return float((num / den).item())
