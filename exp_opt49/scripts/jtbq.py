"""Joint Tensor-Block Quantiser (JTBQ).

No block-LDLQ, no Cholesky, no error-diffusion carry, no lookahead.
The regularised matrix is sliced into 16x16 tiles (16 input rows x 16 output
cols = 2 E8 vectors per row).  Inside each tile, indices are optimised by
parallel coordinate descent against the block-diagonal rotated Hessian:
for row r, the optimal continuous reconstruction given the other rows is
    Q[r,:] = X[r,:] + (sum_{s!=r} H_rs E[s,:]) / H_rr ,  E = X - Q
and each 8-wide group of that target is snapped to the nearest E8 codeword.
Rows are updated sequentially within a sweep (each update is exact given the
others), tiles are independent.  Inverse Hadamard/scale + standard refit
finish the pipeline, matching exp38.
"""
from __future__ import annotations
import math, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt38/scripts"),
          str(ROOT.parent / "exp_opt35/scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
import sanitize8 as S8
from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu

DEV = "cuda:0"


@torch.no_grad()
def quantize_jtbq(Wt, H, C, sweeps=4, tile=16, damp_frac=0.025, dev=DEV):
    Wf = Wt.float().to(dev); Hf = H.float().to(dev)
    Hf = (Hf + Hf.T) / 2
    x, su, sv = regularize_gpu(Wf)
    Hs = CQ.rotate_hessian(Hf, su)
    Hs = (Hs + Hs.T) / 2
    srch = S8.make_search(C)
    kk, n = x.shape
    q = torch.zeros_like(x)
    gmean = float(Hs.diag().mean())
    eye = torch.eye(tile, device=dev)
    for rb in range(0, kk, tile):
        Xt = x[rb:rb + tile]                                  # (16, n)
        Ht = Hs[rb:rb + tile, rb:rb + tile] + eye * (damp_frac * gmean)
        # initialise with plain nearest E8 (no coupling)
        g0 = Xt.reshape(tile, n // 8, 8).reshape(-1, 8)
        Qt = C[S8.nearest8(g0, C, srch)].float().reshape(tile, n)
        E = Xt - Qt
        for _ in range(sweeps):
            for r in range(tile):
                corr = (Ht[r] @ E - Ht[r, r] * E[r]) / Ht[r, r]
                target = Xt[r] + corr
                ii = S8.nearest8(target.reshape(-1, 8), C, srch)
                qrow = C[ii].float().reshape(n)
                Qt[r] = qrow
                E[r] = Xt[r] - qrow
        q[rb:rb + tile] = Qt
    xq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv.to(dev)
    Hd = Hf + torch.eye(kk, device=dev) * 0.025 * Hf.diag().mean()
    xq, _, _ = refit_gpu(Wf, xq, Hd, su.view(kk, 1), sv.view(1, n).to(dev), damping=0.025)
    return xq.cpu()


@torch.no_grad()
def raw_metrics(W_hf, Wq_hf):
    E = Wq_hf.float() - W_hf.float()
    return dict(raw_rms_rel=round(float(E.square().mean().sqrt() / W_hf.square().mean().sqrt()), 6),
                max_abs_delta=float(E.abs().max()))


def main():
    import json
    from methods import harness as B3
    C = S8.prepare_codebook(DEV)
    out = {}
    for tag in ("L0", "L10"):
        case = B3.load_case(tag)
        Wt = case.W.contiguous().T.contiguous()
        res = {}
        t0 = time.time()
        Wq = quantize_jtbq(Wt, case.H, C, sweeps=0)
        sc = B3.score(case, Wq.T.contiguous()); sc.update(raw_metrics(case.W, Wq.T.contiguous()))
        res["plain_sweeps0"] = sc
        print(tag, "plain", round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              "rms", sc["raw_rms_rel"], "maxd", round(sc["max_abs_delta"], 3),
              round(time.time() - t0, 1), "s", flush=True)
        t0 = time.time()
        Wq = quantize_jtbq(Wt, case.H, C, sweeps=4)
        sc = B3.score(case, Wq.T.contiguous()); sc.update(raw_metrics(case.W, Wq.T.contiguous()))
        res["jtbq_sweeps4"] = sc
        print(tag, "JTBQ", round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              "rms", sc["raw_rms_rel"], "maxd", round(sc["max_abs_delta"], 3),
              round(time.time() - t0, 1), "s", flush=True)
        t0 = time.time()
        Wq = S8.quantize_engine(Wt, case.H, C, dev=DEV)
        sc = B3.score(case, Wq.T.contiguous()); sc.update(raw_metrics(case.W, Wq.T.contiguous()))
        res["ldlq_control"] = sc
        print(tag, "LDLQ", round(sc["h_sqnr_db"], 3), round(sc["kl_proxy"], 6),
              "rms", sc["raw_rms_rel"], "maxd", round(sc["max_abs_delta"], 3),
              round(time.time() - t0, 1), "s", flush=True)
        out[tag] = res
    (ROOT / "results/jtbq.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
