"""exp117 cal512 Hessian helpers: normalized H_seq=0.80 H_q+0.20 H_t expert/dense loading,
n_prior blending, adaptive down eps, and batched spectral balancing."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from welq.quant.moe_quant import spectral_balance_H_batched

def load_dense(hess_dir, layer):
    p = Path(hess_dir) / f'L{layer}_dense.safetensors'
    if not p.exists():
        raise FileNotFoundError(f'legacy pickle Hessian unsupported; expected safetensors: {p}')
    from safetensors.torch import load_file
    d = load_file(str(p), device='cpu')
    meta_p = Path(hess_dir) / f'L{layer}_dense_meta.json'
    if meta_p.exists():
        import json
        d.update(json.loads(meta_p.read_text()))
    return d

def down_gdiag(dense, mmap_d):
    counts = np.asarray(dense['counts_t'], dtype=np.float64)
    tot = counts.sum()
    gdiag = 0.0
    for e in range(256):
        if counts[e] <= 0: continue
        h = np.asarray(mmap_d[e], dtype=np.float32)
        dm = float(np.trace(h) / h.shape[0])
        gdiag += (counts[e] / tot) * (counts[e] * dm)
    return float(gdiag)

def expert_H_gateup_cal(dense, mmap_g, idxs, n_prior=2048, p_bal=1.0, jitter=1e-6, device='cuda:0'):
    counts = torch.tensor([float(dense['counts_t'][i]) for i in idxs], dtype=torch.float32)
    Hm = torch.from_numpy(np.asarray(mmap_g[idxs], dtype=np.float16)).to(device=device, dtype=torch.float32)
    H_layer = dense['hessians']['layer_in'].float().to(device)
    w = (n_prior / (counts + n_prior)).to(device)[:, None, None]
    H_eff = (1.0 - w) * Hm + w * H_layer[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (jitter * d)[:, None, None] * torch.eye(H_eff.shape[-1], device=device)[None]
    if p_bal < 0.999:
        H_eff = spectral_balance_H_batched(H_eff, p_bal)
    return H_eff.contiguous()

def expert_H_down_cal(dense, mmap_d, idxs, gdiag, floor_scale=1.0, jitter=2e-5, p_bal=1.0, device='cuda:0'):
    counts = torch.tensor([float(dense['counts_t'][i]) for i in idxs], dtype=torch.float32)
    Hm = torch.from_numpy(np.asarray(mmap_d[idxs], dtype=np.float16)).to(device=device, dtype=torch.float32)
    cnt_c = counts.clamp_min(1.0).to(device)
    floor = (float(gdiag) * floor_scale / cnt_c)[:, None, None]
    dim = Hm.shape[-1]
    H_eff = Hm + floor * torch.eye(dim, device=device)[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (jitter * d)[:, None, None] * torch.eye(dim, device=device)[None]
    if p_bal < 0.999:
        H_eff = spectral_balance_H_batched(H_eff, p_bal)
    return H_eff.contiguous()

def load_expert_gateup_mmap(hess_dir, layer):
    return np.memmap(str(Path(hess_dir) / f'L{layer}_expert_gateup.npy'), dtype=np.float16, mode='r', shape=(256, 2048, 2048))

def load_expert_down_mmap(hess_dir, layer):
    return np.memmap(str(Path(hess_dir) / f'L{layer}_expert_down.npy'), dtype=np.float16, mode='r', shape=(256, 512, 512))
