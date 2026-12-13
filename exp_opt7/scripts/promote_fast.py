"""Fast promotion of the Gate-0 CAQ config to the exact L0/L10 harness.

Uses batched CAQ (256 tiles in parallel, 256-step memory chain per tile).
Bitrate, metrics, Hadamard, LDLQ and refit are identical to offline_eval_exl3.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from caq import refine_P, levels4
from caq_fast import viterbi_batch, decode_batch
from methods import harness as B3
from cslq import quantize as CQ


def gate0_config():
    cfg = dict(W=8, rule=1, init_scale=1.0, init_state_mag=0.5, rounds=3, seed=0)
    torch.manual_seed(0)
    P0 = torch.cat([(torch.rand(cfg["W"]) - 0.5) * 2 * cfg["init_state_mag"],
                    levels4(cfg["init_scale"])])
    trial = dict(cfg); trial["P"] = P0
    torch.manual_seed(0)
    x = torch.randn(4096)
    c, bits, y = refine_P(x, trial, rounds=trial["rounds"])
    sqnr = -10 * __import__("math").log10(float((x - y).square().mean()))
    return trial, c, sqnr


def quantize_tiles(rows, cfg):
    n = rows.shape[1]
    tiles = rows.reshape(16, n // 16, 16).permute(1, 2, 0).reshape(n // 16, 256)
    _, q, _ = viterbi_batch(tiles, cfg)
    return q.reshape(n // 16, 16, 16).permute(2, 0, 1).reshape(16, n)


def main():
    cfg, c_p, sqnr = gate0_config()
    print("Gate0 SQNR", round(sqnr, 3), flush=True)
    results = {}
    for tag in B3.LAYERS:
        case = B3.load_case(tag)
        t0 = time.time()
        xr, su, sv, _g = CQ.regularize(case.W)
        Hs = CQ.rotate_hessian(case.H, su)
        Hs = Hs + torch.eye(case.k) * 0.025 * Hs.diag().mean()
        L = CQ.block_ldl(Hs, 16)
        q = torch.zeros_like(xr)
        for i0 in range(case.k // 16 - 1, -1, -1):
            rows = xr[i0 * 16:(i0 + 1) * 16]
            if i0 + 1 < case.k // 16:
                err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
                rows = rows + L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err
            q[i0 * 16:(i0 + 1) * 16] = quantize_tiles(rows.contiguous(), c_p)
        Wq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        out = B3.score(case, Wq)
        out["seconds"] = round(time.time() - t0, 1)
        out["budget"] = {"effective_bpw": 2.007814}
        results[tag] = out
        print(tag, "SQNR", round(out["h_sqnr_db"], 3), "KL", round(out["kl_proxy"], 6),
              "sec", out["seconds"], flush=True)
    cfg_json = dict(cfg); cfg_json["P"] = cfg["P"].tolist()
    B3.save_json("results/promotion.json", dict(gate0_sqnr=sqnr, cfg=cfg_json,
                                                results=results))


if __name__ == "__main__":
    main()
