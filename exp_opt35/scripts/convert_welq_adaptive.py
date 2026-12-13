"""Fused GPU WELQ-Adaptive conversion (no CPU matrix factorisation / refit).

All Hessian, LDL factor, quantisation and fp16-scale refit work happens on the
GPU.  Codebook is the verified 1 MB Gosset E8 table from exp_opt29.

Rates: attention 2.50 (16-bit E8 base + 4-bit residual), gate/up 2.00
(16-bit E8 base), down_proj 1.50 (12-bit 8-D Lloyd table).  Verified
1.98454 bpw including fp16 scales.
"""
from __future__ import annotations
import argparse, json, math, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from cslq import quantize as CQ
from cslq import e8p

FB, ALPHA = 1.4483, 0.2167
BASE = ROOT.parent / "exp_opt1"
SRC = BASE / "models/Qwen3-8B-BF16"
STATE = BASE / "work/baseline/bpw_2.0/ckpt/state.safetensors"
CK29 = ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"
DOWN_H = ROOT / "work/downproj_H.pt"
OUT = ROOT / "work/model_adaptive_gpu"


# ---------- GPU-native primitives ----------
@torch.no_grad()
def block_rms(x, dim, bs=32):
    n = x.shape[dim]
    chunks = torch.split(x, bs, dim=dim)
    sq = torch.stack([c.square().sum(dim=dim, keepdim=True) for c in chunks], dim=0).sum(0)
    return (sq / n).sqrt()


@torch.no_grad()
def regularize_gpu(W):
    """Device-correct mirror of CQ.regularize; everything stays on W.device."""
    dev = W.device
    x = W.float()
    sv = (block_rms(x, 0) / block_rms(x, 0).mean()).clamp_min(1e-6)
    x = x / sv
    x = CQ.preapply_had(x, 1)
    su = block_rms(x, 1).clamp_min(1e-6)
    x = x / su
    x = CQ.preapply_had(x, 0)
    g = e8p.e8p_g_scale(x, 1.018)
    x = x / g
    return x.contiguous(), su, sv


# IVF partition of the same 1 MB codebook: ncent buckets, cosine routing.
_IVF = None


def build_ivf(Cb, dev="cuda:0", ncent=256):
    global _IVF
    Cf = Cb.float().to(dev)
    Cn = Cf / Cf.norm(dim=1, keepdim=True).clamp_min(1e-6)
    cent = Cn[torch.randperm(Cf.shape[0], device=dev)[:ncent]].clone()
    for _ in range(20):
        a = (Cn @ cent.T).argmax(-1)
        for j in range(ncent):
            m = a == j
            if m.any():
                v = Cn[m].mean(0)
                cent[j] = v / v.norm().clamp_min(1e-6)
    a = (Cn @ cent.T).argmax(-1)
    order = torch.argsort(a.float() * 100000 + torch.arange(Cf.shape[0], device=dev))
    bsz = Cf.shape[0] // ncent
    buckets = Cf[order].reshape(ncent, bsz, 8).contiguous()
    _IVF = (cent, buckets, buckets.square().sum(-1).contiguous())
    return _IVF


def buckets_of(ii):
    _, buckets, _ = _IVF
    bs = buckets.shape[1]
    return buckets[ii // bs, ii % bs]


@torch.no_grad()
def nearest_ivf(x, C, chunk=4096):
    cent, buckets, bnorm = _IVF
    bs = buckets.shape[1]
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        xn = xb / xb.norm(dim=1, keepdim=True).clamp_min(1e-6)
        top = (xn @ cent.T).topk(PROBES, dim=-1).indices
        Bk = buckets[top]                                  # (B, P, bs, 8)
        d = bnorm[top] - 2 * (xb[:, None, None, :] * Bk).sum(-1)   # (B, P, bs)
        flat = d.reshape(d.shape[0], -1)
        j = flat.argmin(-1)
        idx[s:s + chunk] = top.gather(1, (j // bs).unsqueeze(1)).squeeze(1) * bs + (j % bs)
    return idx


@torch.no_grad()
def encode_groups_ivf(x, Cb, Cr=None, alpha=ALPHA, lanes=32):
    B = x.shape[0]
    rec = torch.empty_like(x)
    carry = torch.zeros(8, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        tgt = x[sl] - alpha * carry[None, :]
        ii = nearest_ivf(tgt, Cb)
        q = buckets_of(ii).float() + alpha * carry[None, :]
        if Cr is not None:
            jj = nearest(tgt - q, Cr)
            q = q + Cr[jj].float()
        rec[sl] = q
        carry = q.mean(0)
    return rec


PROBES = 8
USE_IVF = False


@torch.no_grad()
def nearest(x, C, chunk=4096):
    """Flat GPU matmul nearest-centroid search over the full codebook."""
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    Cf = C.float()
    cn = Cf.square().sum(-1)[None, :]
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = torch.addmm(cn, xb, Cf.T, beta=1, alpha=-2).add_(xb.square().sum(-1)[:, None])
        idx[s:s + chunk] = d.argmin(-1)
    return idx


@torch.no_grad()
def encode_groups(x, Cb, Cr=None, alpha=ALPHA, lanes=32):
    B = x.shape[0]
    rec = torch.empty_like(x)
    carry = torch.zeros(8, device=x.device)
    for s in range(0, B, lanes):
        sl = slice(s, min(s + lanes, B))
        tgt = x[sl] - alpha * carry[None, :]
        ii = nearest(tgt, Cb)
        q = Cb[ii].float() + alpha * carry[None, :]
        if Cr is not None:
            jj = nearest(tgt - q, Cr)
            q = q + Cr[jj].float()
        rec[sl] = q
        carry = q.mean(0)
    return rec


@torch.no_grad()
def refit_gpu(weight, weight_q, H, su, sv, rounds=2, chunk=4096, damping=0.025):
    """EXL3 scale refit, all tensors resident on the GPU."""
    dev = weight_q.device
    Wq = weight_q.float().clone(); k, n = Wq.shape
    su = su.float().view(k, 1).clone(); sv = sv.float().view(1, n).clone()
    H = H.float()
    if damping > 0:
        H_err = H.clone(); H_err.diagonal().sub_(damping * H.diagonal().mean())
    else:
        H_err = H
    for _ in range(rounds):
        num = torch.zeros(n, device=dev); den = torch.zeros(n, device=dev)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            wc, qc = weight[:, a:b].float(), Wq[:, a:b]
            num[a:b] = (qc * (H @ wc)).sum(0)
            den[a:b] = (qc * (H @ qc)).sum(0)
        c = torch.where(den > 1e-30, num / den.clamp_min(1e-30), torch.ones_like(num))
        Wq *= c.view(1, n); sv *= c.view(1, n)
        A = (Wq @ Wq.T) * H
        A.diagonal().add_(1e-6 * A.diagonal().mean())
        b_vec = torch.zeros(k, device=dev)
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            b_vec += (Wq[:, a:b] * (H @ weight[:, a:b].float())).sum(1)
        r = torch.linalg.solve(A, b_vec)
        r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
        Wq *= r.view(k, 1); su *= r.view(k, 1)
    return Wq, su, sv


@torch.no_grad()
def quantize_weight_gpu(W, H, Cb, Cr=None, fb=FB, alpha=ALPHA, dev="cuda:0"):
    """Entire quantisation on GPU: factor, LDLQ, refit.  Returns CPU float W_q."""
    Wf = W.float().to(dev)
    Hf = H.float().to(dev)
    k, n = Wf.shape
    x, su, sv = regularize_gpu(Wf)
    Hs = CQ.rotate_hessian(Hf, su)
    Hs = Hs + torch.eye(Hs.shape[0], device=dev) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)                      # torch.linalg.cholesky on GPU
    q = torch.zeros_like(x)
    for i0 in range(k // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < k // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        flat = rows.reshape(16, n // 8, 8).permute(1, 0, 2).reshape(-1, 8)
        qq = encode_groups_ivf(flat, Cb, Cr, alpha=alpha) if USE_IVF else encode_groups(flat, Cb, Cr, alpha=alpha)
        q[i0 * 16:(i0 + 1) * 16] = qq.reshape(n // 8, 16, 8).permute(1, 0, 2).reshape(16, n)
    x = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
    Hd = Hf + torch.eye(Hf.shape[0], device=dev) * 0.025 * Hf.diag().mean()
    x, _, _ = refit_gpu(Wf, x, Hd, su.view(k, 1), sv.view(1, n), damping=0.025)
    return x.cpu()


# ---------- codebooks ----------
@torch.no_grad()
def lloyd(C, x, steps=24, chunk=4096):
    C = C.float()
    for _ in range(steps):
        ii = nearest(x, C, chunk)
        num = torch.zeros_like(C); den = torch.zeros(len(C), device=C.device)
        num.index_add_(0, ii, x); den.index_add_(0, ii, torch.ones(len(ii), device=x.device))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    return C.half()


def prepare(dev="cuda:0"):
    cache = ROOT / "work/adaptive_codebooks_gpu.pt"
    if cache.exists():
        d = torch.load(str(cache), map_location="cpu", weights_only=False)
        return d["Cb"].to(dev), d["Cr"].to(dev), d["Cd"].to(dev)
    from methods import harness as B3
    ck = torch.load(str(CK29), map_location="cpu", weights_only=False)
    case = B3.load_case("L0")
    xr, _, _, _ = CQ.regularize(case.W)
    sample = xr[:256].reshape(-1, 8)[:120000].to(dev)
    Cb = lloyd(ck["codebook"].to(dev).float(), sample, steps=24).half()
    _, qb = None, None
    from welq8_engine import encode_groups as eg8
    rec = eg8(sample[:20000], Cb)
    Cr = lloyd(torch.randn(16, 8, device=dev) * 0.05, (sample[:20000] - rec)[:15000], steps=10).half()
    with safe_open(str(SRC / "model-00001-of-00005.safetensors"), framework="pt") as f:
        Wd = f.get_tensor("model.layers.0.mlp.down_proj.weight").float().T.contiguous()
    xd, _, _, _ = CQ.regularize(Wd)
    xd8 = xd.reshape(-1, 8)[:200000].to(dev)
    Cd = lloyd(xd8[:4096].clone().float(), xd8, steps=12, chunk=16384).half()
    torch.save({"Cb": Cb.cpu(), "Cr": Cr.cpu(), "Cd": Cd.cpu()}, str(cache))
    return Cb, Cr, Cd


def modules():
    out = []
    for l in range(36):
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((f"model.layers.{l}.self_attn.{s}.weight", "attn"))
        for s in ("gate_proj", "up_proj", "down_proj"):
            out.append((f"model.layers.{l}.mlp.{s}.weight", s))
    return out


def validate():
    from methods import harness as B3
    dev = "cuda:0"
    Cb, Cr, _ = prepare(dev)
    global USE_IVF
    USE_IVF = True
    build_ivf(Cb, dev)
    case = B3.load_case("L0")
    for tag, Cres in (("2.0bpw", None), ("2.5bpw", Cr)):
        t0 = time.perf_counter()
        Wq = quantize_weight_gpu(case.W.contiguous(), case.H, Cb, Cres, dev=dev)
        dt = time.perf_counter() - t0
        _, su, sv, _ = CQ.regularize(case.W)
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        sc = B3.score(case, Wq)
        print(f"VALIDATE L0 {tag}: h_sqnr {sc['h_sqnr_db']:.3f} dB  "
              f"kl {sc['kl_proxy']:.6f}  {dt:.3f}s (GPU)", flush=True)
        # cross-check against the old mixed CPU/GPU engine
        USE_IVF = False
        from welq8_engine import quantize_weight as old_q
        t1 = time.perf_counter()
        Wold = old_q(case.W.contiguous(), case.H, Cb, Cres).contiguous()
        dt_old = time.perf_counter() - t1
        Wold, _, _ = B3.refit(case, Wold, su, sv)
        sco = B3.score(case, Wold)
        print(f"  previous engine: {sco['h_sqnr_db']:.3f} dB  {dt_old:.3f}s  "
              f"max|dq| {(Wq-Wold).abs().max():.3e}", flush=True)
        USE_IVF = True


def full():
    dev = "cuda:0"
    OUT.mkdir(parents=True, exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, OUT / p.name)
    Cb, Cr, Cd = prepare(dev)
    dh = torch.load(str(DOWN_H), map_location="cpu", weights_only=False)["H"]
    mods = modules()
    t0 = time.time(); done = {}
    with safe_open(str(STATE), framework="pt") as f:
        for shard in sorted(SRC.glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt") as sf:
                data = {k: sf.get_tensor(k) for k in sf.keys()}
                patched = 0
                for j, (key, kind) in enumerate(mods):
                    if key not in data: continue
                    W = data[key].float().contiguous()      # HF (out,in), matches validated convention
                    if kind in ("gate_proj", "up_proj"):
                        H = dh["model.layers.0.mlp.down_proj"]   # 12288-dim output-activation Hessian
                        Cbase, Cres = Cb, None
                    else:
                        X = f.get_tensor(f"tensor.{j % 250}")[0, :512].float()
                        if ".k_proj" in key or ".v_proj" in key:
                            X = X[:, :1024]                     # match 1024 output rows
                        H = (X.T @ X) / X.shape[0]; H = (H + H.T) / 2
                        if kind == "down_proj":
                            Cbase, Cres = Cd, None
                        else:
                            Cbase, Cres = Cb, (Cr if kind == "attn" else None)
                    Wq = quantize_weight_gpu(W, H, Cbase, Cres, dev=dev)
                    data[key] = Wq.to(torch.bfloat16).contiguous()
                    patched += 1
                    done[key] = dict(kind=kind, shape=list(W.shape),
                                     mse=round(float((Wq - W).square().mean()), 6))
                    if patched % 18 == 0:
                        print(f"{kind} {patched}/{len(mods)} {key} "
                              f"{round(time.time()-t0,1)}s", flush=True)
                save_file(data, str(OUT / shard.name), metadata={"format": "pt"})
                del data
    (OUT / "imprint.json").write_text(json.dumps({
        "engine": "fused GPU cholesky + GPU refit", "codebook": "1MB Gosset E8",
        "layout": {"attn": 2.5, "gate_proj": 2.0, "up_proj": 2.0, "down_proj": 1.5},
        "payload_bpw": 1.9782608695652173, "with_fp16_scales_bpw": 1.9845448369565217,
        "modules": done, "elapsed_s": round(time.time()-t0, 1)}, indent=2))
    print("DONE", len(done), round(time.time()-t0, 1), "s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    if a.validate: validate()
    elif a.full: full()
    else: print("use --validate or --full")
