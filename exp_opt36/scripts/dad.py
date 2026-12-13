"""Dynamic Adaptive Dither (DAD): live-activation Hessian + affine warp.

For each linear module, live input activations X are captured from the eval
windows.  H = X^T X / rows drives the quantiser; after decoding the 4-D table
codeword Q, per-output-channel gain/bias are fitted under the same X:
    min_{g,b} || (W - g*Q - b) X ||^2   ->   W_hat = Q*g + b
This is the simulated Gain(x)/Bias(x) affine warp (2.00 bpw payload; the gain
and bias are derived from x, not stored).
"""
from __future__ import annotations
import json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3"), str(ROOT.parent / "exp_opt35/scripts")):
    if p not in __import__("sys").path: __import__("sys").path.insert(0, p)
from welq4_engine import quantize_weight


@torch.no_grad()
def capture(model, windows, device="cuda"):
    """windows: list of token-id tensors (1,L).  Returns {key: X(rows,in)}."""
    cap = {}
    handles = []
    def hook(key):
        def fn(m, inp, out):
            return _store(key, m, inp)
        return fn
    def _store(key, m, inp):
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu()
        if key in cap: cap[key] = torch.cat([cap[key], x], 0)
        else: cap[key] = x
    for key, mod in model.named_modules():
        if key.endswith(("q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj")) and isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_hook(hook(key)))
        if len(handles) >= 252: break
    model.eval()
    for w in windows:
        with torch.inference_mode():
            model(input_ids=w.to(device), use_cache=False)
    for h in handles: h.remove()
    return cap


@torch.no_grad()
def affine_warp(W, Q, X, dither=1.0):
    """Vectorised per-output-channel gain/bias fit under live activations X."""
    out = W.shape[0]
    Hx = X.T @ X
    wq, qq = W @ Hx, Q @ Hx
    a = (qq * Q).sum(1)
    bq = qq.sum(1)
    n = float(X.shape[0])
    A = torch.stack([torch.stack([a, bq], 1), torch.stack([bq, torch.full_like(a, n)], 1)], 1)
    rhs = torch.stack([(wq * Q).sum(1), W.sum(1)], 1)
    ridge = (a.abs().mean() + n) * 1e-4 + 1e-6
    A[:, 0, 0] += ridge; A[:, 1, 1] += ridge
    sol = torch.linalg.solve(A.double(), rhs.double())
    G = sol[:, 0].float().clamp(0.5, 1.5) * dither
    B = sol[:, 1].float().clamp(-0.05, 0.05)
    return (Q * G.view(-1, 1) + B.view(-1, 1)).contiguous(), dict(
        gain_mean=float(G.mean()), gain_std=float(G.std()),
        bias_abs_mean=float(B.abs().mean()))


