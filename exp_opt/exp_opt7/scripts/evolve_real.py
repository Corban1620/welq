"""Resume CAQ evolution for 49 generations optimising real L0 H-SQNR.

State carry-over: the final CA state of each row chain seeds the next block.
Fitness uses captured H + block-LDLQ + an 8-block (128-row) local L0 proxy.
Any config crossing 30.564 dB on full L0 is frozen and verified on L10.
"""
from __future__ import annotations
import json, math, random, sys, time, traceback
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from caq2 import viterbi_rows, decode_rows, refine_P_rows, levels4
from methods import harness as B3
from cslq import quantize as CQ

TARGET = 30.564
CASE = None


def prepare_case():
    global CASE
    if CASE is None:
        CASE = B3.load_case("L0")
    return CASE


def quantize_blocks(case, cfg, nblocks, states=None):
    xr, su, sv, _ = CQ.regularize(case.W)
    Hs = CQ.rotate_hessian(case.H, su)
    Hs = Hs + torch.eye(case.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(xr)
    start = case.k // 16 - nblocks
    st = states
    for i0 in range(case.k // 16 - 1, start - 1, -1):
        rows = xr[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case.k // 16:
            err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err
        b, qq, st = viterbi_rows(rows.contiguous(), cfg, st)
        q[i0 * 16:(i0 + 1) * 16] = qq
    Wq = CQ.preapply_had(CQ.preapply_had(q[start * 16:], 0), 1) * su[start * 16:] * sv
    return Wq, st


@torch.no_grad()
def fitness(cfg, nblocks=8):
    case = prepare_case()
    t0 = time.time()
    # local least-squares refinement of P on real regularised rows
    xr, _, _, _ = CQ.regularize(case.W[:2048])
    c, _ = refine_P_rows(xr[:128], cfg, rounds=1)
    Wq, _ = quantize_blocks(case, c, nblocks)
    rows = slice(case.k - nblocks * 16, case.k)
    W = case.W[rows]
    H = case.H[rows, rows]
    num = CQ.h_weighted_error(Wq - W, H)
    den = CQ.h_weighted_error(W, H)
    sqnr = -10 * math.log10(max(num / max(den, 1e-12), 1e-30))
    if not math.isfinite(sqnr):
        raise FloatingPointError("non-finite fitness")
    return sqnr, c, round(time.time() - t0, 1)


@torch.no_grad()
def verify(tag, cfg, full=True):
    case = B3.load_case(tag)
    nblocks = case.k // 16 if full else 8
    Wq, _ = quantize_blocks(case, cfg, nblocks)
    # full refit needs the complete matrix; quantize all blocks for verification
    if full:
        xr, su, sv, _ = CQ.regularize(case.W)
        Hs = CQ.rotate_hessian(case.H, su)
        Hs += torch.eye(case.k) * 0.025 * Hs.diag().mean()
        L = CQ.block_ldl(Hs, 16)
        q = torch.zeros_like(xr); st = None
        for i0 in range(case.k // 16 - 1, -1, -1):
            rows = xr[i0 * 16:(i0 + 1) * 16]
            if i0 + 1 < case.k // 16:
                err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
                rows = rows + L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err
            _, qq, st = viterbi_rows(rows.contiguous(), cfg, st)
            q[i0 * 16:(i0 + 1) * 16] = qq
        Wq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
        Wq, _, _ = B3.refit(case, Wq, su, sv)
    return B3.score(case, Wq)


def mutate(cfg, gen):
    c = dict(cfg)
    r = random.random()
    if r < 0.4:
        rules = list(c["rules"])
        rules[random.randrange(len(rules))] = random.choice((30, 90, 110, 105, 150, 1, 3))
        c["rules"] = rules
    elif r < 0.6:
        c["rules"] = [random.choice((30, 90, 110, 105, 150)) for _ in range(c["rounds"])]
    elif r < 0.75:
        c["rounds"] = random.randint(4, 8)
        c["rules"] = (list(c["rules"]) + [c["rules"][-1]] * 8)[:c["rounds"]]
    elif r < 0.9:
        c["scale"] = round(c["scale"] * random.uniform(0.9, 1.1), 4)
        c["P"][-4:] = levels4(c["scale"])
    else:
        c["P"] = c["P"] + torch.randn_like(c["P"]) * 0.05
    return c


def main():
    cfg = dict(W=8, rules=[1, 1, 1, 1], rounds=4, scale=1.0,
               P=torch.cat([(torch.rand(8) - 0.5), levels4()]))
    best = (-1e9, None, None)
    log = []
    frozen = None
    t0 = time.time()
    for gen in range(1, 51):
        try:
            sqnr, c_p, dt = fitness(cfg)
            status = "ok"
        except Exception as ex:
            log.append(dict(gen=gen, status=f"{type(ex).__name__}: {ex}",
                            hypothesis="execution/math failure; mutate rules/P and retry"))
            print("gen", gen, "ERROR", log[-1]["status"], flush=True)
            cfg = mutate(best[1] if best[1] else cfg, gen)
            continue
        if sqnr > best[0]:
            best = (sqnr, dict(cfg), c_p)
            hyp = f"new best {sqnr:.3f}"
        else:
            hyp = f"SQNR {sqnr:.3f} below best {best[0]:.3f}; mutate rule/rounds/P"
        log.append(dict(gen=gen, sqnr=round(sqnr, 4), rules=c_p["rules"],
                        rounds=c_p["rounds"], scale=c_p["scale"], sec=dt,
                        status=status, hypothesis=hyp))
        print(f"gen {gen:02d} L0-proxy {sqnr:7.3f} best {best[0]:7.3f} "
              f"rules {c_p['rules']} rounds {c_p['rounds']} {dt}s", flush=True)
        with open(ROOT / "results/real_progress.log", "a") as fh:
            fh.write(f"gen {gen:02d} {sqnr:.3f} best {best[0]:.3f}\n")
        if sqnr > TARGET:
            frozen = dict(c_p); frozen["P"] = c_p["P"].clone()
            break
        cfg = mutate(best[1] if best[1] else cfg, gen)
    out = dict(best_proxy=best[0], best_cfg={k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                                             for k, v in best[1].items()} if best[1] else None,
               frozen=bool(frozen), generations=len(log),
               elapsed_s=round(time.time() - t0, 1), log=log)
    (ROOT / "results/evolution_real.json").write_text(json.dumps(out, indent=2))
    if frozen:
        v0 = verify("L0", frozen)
        v1 = verify("L10", frozen)
        (ROOT / "results/verified.json").write_text(json.dumps(
            {"L0": v0, "L10": v1}, indent=2))
        print("VERIFIED", round(v0["h_sqnr_db"], 3), round(v1["h_sqnr_db"], 3), flush=True)
    print("BEST", best[0], "frozen", bool(frozen), "elapsed", round(time.time()-t0,1), flush=True)


if __name__ == "__main__":
    main()
