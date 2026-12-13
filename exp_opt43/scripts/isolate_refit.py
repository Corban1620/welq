"""Isolate scale-refit amplification on the worst spike modules.

Quantise once (pre-refit), then apply refit variants to identical decoded
weights: none / original / clamped-cumulative / ridge.  Metrics are computed
on the same fresh calibration Hessians as exp38.
"""
from __future__ import annotations
import json, math, sys, time
from pathlib import Path
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt38/scripts"),
          str(ROOT.parent / "exp_opt35/scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
import sanitize8 as S8
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu

SRC = ROOT.parent / "exp_opt1/models/Qwen3-8B-BF16"
DEV = "cuda:0"
TARGETS = [f"model.layers.{l}.mlp.gate_proj" for l in (1, 2, 3)] + \
          [f"model.layers.{l}.mlp.down_proj" for l in (1, 2)] + \
          ["model.layers.0.self_attn.q_proj", "model.layers.3.self_attn.q_proj"]


@torch.no_grad()
def quantize_pre(Wt, H, C):
    Wf = Wt.float().to(DEV); Hf = H.float().to(DEV)
    Hf = (Hf + Hf.T) / 2
    x, su, sv = regularize_gpu(Wf)
    Hs = CQ.rotate_hessian(Hf, su); Hs = (Hs + Hs.T) / 2
    base = max(float(Hs.diag().mean()), 1e-2)
    eye = torch.eye(Hs.shape[0], device=DEV)
    L = None
    for mult in (0.025, 0.1, 0.5, 2.0, 10.0, 100.0):
        try:
            L = CQ.block_ldl(Hs + eye * (mult * base), 16); break
        except Exception:
            continue
    srch = S8.make_search(C)
    q = torch.zeros_like(x); kk, n = x.shape
    for i0 in range(kk // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < kk // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        q[i0 * 16:(i0 + 1) * 16] = S8.encode8(rows, C, srch)
    xq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv.to(DEV)
    return Wf, xq, Hf, su, sv


@torch.no_grad()
def refit_variant(Wf, Q0, Hf, su, sv, mode, ridge_frac=0.1, clamp_lo=0.85, clamp_hi=1.15, rounds=2):
    dev = Q0.device
    Wq = Q0.float().clone(); k, n = Wq.shape
    su0 = su.float().view(k, 1).clone(); sv0 = sv.float().view(1, n).clone()
    su_c, sv_c = su0.clone(), sv0.clone()
    Hd = Hf + torch.eye(k, device=dev) * 0.025 * Hf.diag().mean()
    stats = dict(c_min=1e9, c_max=-1e9, r_min=1e9, r_max=-1e9)
    for _ in range(rounds):
        num = torch.zeros(n, device=dev); den = torch.zeros(n, device=dev)
        for a in range(0, n, 4096):
            b = min(a + 4096, n)
            wc, qc = Wf[:, a:b], Wq[:, a:b]
            num[a:b] = (qc * (Hd @ wc)).sum(0)
            den[a:b] = (qc * (Hd @ qc)).sum(0)
        if mode == "clamp":
            c_raw = torch.where(den > 1e-30, num / den.clamp_min(1e-30), torch.ones_like(num))
            sv_new = (sv_c.view(-1) * c_raw).clamp(sv0.view(-1) * clamp_lo, sv0.view(-1) * clamp_hi)
            c_eff = sv_new / sv_c.view(-1)
            sv_c = sv_new.view(1, n)
        elif mode == "ridge":
            lam = ridge_frac * den.mean().clamp_min(1e-12)
            c_eff = (num + lam) / (den + lam)
            sv_c = sv_c * c_eff.view(1, n)
        else:
            c_eff = torch.where(den > 1e-30, num / den.clamp_min(1e-30), torch.ones_like(num))
            sv_c = sv_c * c_eff.view(1, n)
        Wq *= c_eff.view(1, n)
        stats["c_min"] = min(stats["c_min"], float(c_eff.min())); stats["c_max"] = max(stats["c_max"], float(c_eff.max()))
        A = (Wq @ Wq.T) * Hd
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        b_vec = torch.zeros(k, device=dev)
        for a in range(0, n, 4096):
            b = min(a + 4096, n)
            b_vec += (Wq[:, a:b] * (Hd @ Wf[:, a:b])).sum(1)
        if mode == "ridge":
            lamr = ridge_frac * A.diagonal().mean().clamp_min(1e-12)
            r_eff = torch.linalg.solve(A + lamr * torch.eye(k, device=dev), b_vec + lamr)
            su_c = su_c * r_eff.view(k, 1)
        elif mode == "clamp":
            r_raw = torch.linalg.solve(A, b_vec)
            r_raw = torch.where(torch.isfinite(r_raw) & (r_raw > 0), r_raw, torch.ones_like(r_raw))
            su_new = (su_c.view(-1) * r_raw).clamp(su0.view(-1) * clamp_lo, su0.view(-1) * clamp_hi)
            r_eff = su_new / su_c.view(-1)
            su_c = su_new.view(k, 1)
        else:
            r_eff = torch.linalg.solve(A, b_vec)
            r_eff = torch.where(torch.isfinite(r_eff) & (r_eff > 0), r_eff, torch.ones_like(r_eff))
            su_c = su_c * r_eff.view(k, 1)
        Wq *= r_eff.view(k, 1)
        stats["r_min"] = min(stats["r_min"], float(r_eff.min())); stats["r_max"] = max(stats["r_max"], float(r_eff.max()))
    return Wq.cpu(), stats


@torch.no_grad()
def score(Wt, Wq, H):
    Wg = Wt.float().to(DEV); Qg = Wq.float().to(DEV); Hg = H.float().to(DEV)
    E = Qg - Wg
    hp = CQ.h_weighted_error(E, Hg) / max(CQ.h_weighted_error(Wg, Hg), 1e-12)
    return dict(rms=round(float(E.square().mean().sqrt() / Wg.square().mean().sqrt()), 4),
                sqnr=round(-10 * math.log10(max(hp, 1e-30)), 3),
                maxd=round(float(E.abs().max()), 4),
                corr=round(float((Wg * Qg).mean() / (Wg.square().mean().sqrt() * Qg.square().mean().sqrt())), 4))


def main():
    t0 = time.time()
    cap = S8.capture_activations(DEV)
    C = S8.prepare_codebook(DEV)
    shard = {}
    for p in sorted(SRC.glob("model-*.safetensors")):
        with safe_open(str(p), framework="pt") as f:
            for k in f.keys():
                shard[k] = p
    out = []
    for key in TARGETS:
        with safe_open(str(shard[key + ".weight"]), framework="pt") as f:
            Wt = f.get_tensor(key + ".weight").float().T.contiguous()
        X = cap[key]; H = (X.T @ X) / X.shape[0]; H = (H + H.T) / 2
        Wf, Q0, Hf, su, sv = quantize_pre(Wt, H, C)
        rec = dict(key=key)
        for name, mode, kw in [("none", "none", {}), ("orig", "orig", {}),
                               ("clamp15", "clamp", {}), ("ridge01", "ridge", dict(ridge_frac=0.01)),
                               ("ridge10", "ridge", dict(ridge_frac=0.1)), ("ridge100", "ridge", dict(ridge_frac=1.0))]:
            if name == "none":
                Wq = Q0.cpu(); st = {}
            else:
                Wq, st = refit_variant(Wf, Q0, Hf, su, sv, mode, **kw)
            rec[name] = {**score(Wt, Wq, H), **{k: round(v, 4) for k, v in st.items()}}
        out.append(rec)
        print(key, {n: (r["rms"], r["sqnr"], r["maxd"]) for n, r in rec.items() if isinstance(r, dict)},
              round(time.time() - t0, 1), flush=True)
        del Wt, Wf, Q0
    (ROOT / "results/isolation.json").write_text(json.dumps(out, indent=2))
    print("saved", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
