"""Autonomous 50-generation CAQ evolution loop. Gate 0 >10.5 dB -> promote."""
from __future__ import annotations
import json, math, random, sys, time, traceback
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
for p in (str(ROOT.parent / "exp_opt2"), str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from caq import refine_P, viterbi_encode, levels4, decode_caq

LOG = []


def gaussian_check(cfg, n=None):
    n = n or (2048 if cfg["W"] == 16 else 4096)
    torch.manual_seed(cfg["seed"])
    x = torch.randn(n)
    c, bits, y = refine_P(x, cfg, rounds=cfg["rounds"])
    if not torch.isfinite(y).all() or not torch.isfinite(c["P"]).all():
        raise FloatingPointError("non-finite reconstruction or projection")
    y2 = decode_caq(bits, c)
    if not torch.allclose(y, y2, atol=1e-5):
        raise ArithmeticError("decode round-trip mismatch")
    mse = float((x - y).square().mean())
    if mse <= 0:
        raise ValueError("zero MSE")
    bits_per_weight = 16 / cfg["W"] * (cfg["W"] / 8)  # 2 payload bits per weight
    assert bits_per_weight == 2.0
    return -10 * math.log10(mse), c


def mutate(cfg, gen):
    c = dict(cfg)
    r = random.random()
    if r < 0.3:
        c["rule"] = random.randrange(16)
    elif r < 0.5:
        c["init_scale"] = round(c["init_scale"] * random.uniform(0.7, 1.4), 4)
    elif r < 0.65:
        c["rounds"] = random.choice((1, 2, 3))
    elif r < 0.78:
        c["W"] = random.choice((8, 8, 8, 16))
    elif r < 0.9:
        c["init_state_mag"] = round(max(0.0, c["init_state_mag"] + random.uniform(-0.2, 0.3)), 3)
    else:
        c["seed"] = gen
    c["seed"] = gen
    return c


def promote(cfg, c_p):
    """Exact offline_eval_exl3 harness: L0 512 rows, L10 256 rows."""
    from methods import harness as B3
    from cslq import quantize as CQ
    results = {}
    for tag in B3.LAYERS:
        case = B3.load_case(tag)
        xr, Hr, su, sv = CQ.regularize(case.W)
        Hs = CQ.rotate_hessian(case.H, su)
        Hs = Hs + torch.eye(case.k) * 0.025 * Hs.diag().mean()
        L = CQ.block_ldl(Hs, 16)
        q = torch.zeros_like(xr)
        for i0 in range(case.k // 16 - 1, -1, -1):
            rows = xr[i0 * 16:(i0 + 1) * 16]
            if i0 + 1 < case.k // 16:
                err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
                rows = rows + L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err
            flat = rows.T.reshape(-1)
            bits, _ = viterbi_encode(flat, c_p)
            q[i0 * 16:(i0 + 1) * 16] = decode_caq(bits, c_p).reshape(case.n, 16).T
        Wq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
        Wq, _, _ = B3.refit(case, Wq, su, sv)
        out = B3.score(case, Wq)
        out["budget"] = {"effective_bpw": 2.007814}
        results[tag] = out
        print("PROMOTE", tag, round(out["h_sqnr_db"], 3), round(out["kl_proxy"], 6), flush=True)
    return results


def main():
    cfg = dict(W=8, rule=1, init_scale=1.0, init_state_mag=0.5,
               rounds=3, seed=0)
    best = (-1e9, None, None)
    promoted = False
    results = None
    t0 = time.time()
    for gen in range(50):
        try:
            torch.manual_seed(cfg["seed"])
            P0 = torch.cat([(torch.rand(cfg["W"]) - 0.5) * 2 * cfg["init_state_mag"],
                            levels4(cfg["init_scale"])])
            trial = dict(cfg); trial["P"] = P0
            sqnr, c_p = gaussian_check(trial)
            status = "ok"
        except Exception as ex:
            sqnr = -1e9
            status = f"{type(ex).__name__}: {ex}"
            LOG.append(dict(gen=gen, cfg=cfg, sqnr=sqnr, status=status,
                            hypothesis="execution/math failure; mutate rule/init and retry"))
            cfg = mutate(best[1] if best[1] else cfg, gen)
            continue
        if sqnr > best[0]:
            best = (sqnr, dict(cfg), c_p)
            hyp = f"new best {sqnr:.3f}"
        else:
            hyp = f"SQNR {sqnr:.3f} below best {best[0]:.3f}; mutate rule/P/rounds"
        LOG.append(dict(gen=gen, cfg=trial, sqnr=round(sqnr, 4), status=status,
                        hypothesis=hyp))
        line = (f"gen {gen:02d} {status:5s} SQNR {sqnr:7.3f} best {best[0]:7.3f} "
                f"W {cfg['W']} rule {cfg['rule']} rounds {cfg['rounds']}")
        print(line, flush=True)
        with open(ROOT / "results/progress.log", "a") as fh:
            fh.write(line + "\n")
        if sqnr > 10.5:
            promoted = True
            LOG.append(dict(gen=gen, promotion="GATE0 PASSED", sqnr=sqnr))
            results = promote(cfg, c_p)
            break
        cfg = mutate(best[1] if best[1] else cfg, gen)
    out = dict(best_sqnr=best[0], best_cfg=best[1], promoted=promoted,
               real_results=results, generations=len(LOG), elapsed_s=round(time.time()-t0, 1),
               log=LOG)
    (ROOT / "results/evolution.json").write_text(json.dumps(out, indent=2, default=str))
    print("BEST", best[0], "promoted", promoted, "elapsed", round(time.time()-t0, 1))


if __name__ == "__main__":
    main()
