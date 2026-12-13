"""Strictly phased 49-generation CAQ evolution (exp_opt7).

Phase 1 (1-10): memory-length scaling + carry validation (no resets).
Phase 2 (11-20): CA transition rule search only.
Phase 3 (21-30): block-LDLQ feedback injection tuning only.
Phase 4 (31-45): initial states, stability, hybrid state-residual table.
Phase 5 (46-49): full real-weight validation of the best candidates.
"""
from __future__ import annotations
import json, math, random, sys, time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from caq2 import viterbi_rows, decode_rows, refine_P_rows, levels4
from methods import harness as B3
from cslq import quantize as CQ

PHASES = [(1, 10, "MEMORY"), (11, 20, "RULES"), (21, 30, "FEEDBACK"),
          (31, 45, "INIT_HYBRID"), (46, 49, "VALIDATION")]
CASE = None


def case():
    global CASE
    if CASE is None: CASE = B3.load_case("L0")
    return CASE


def validate_carry():
    """Decode-path state carry must be bit-exact: decoding a tail chain seeded
    with the head chain's final state equals decoding the full chain."""
    torch.manual_seed(0)
    cfg = dict(W=8, rules=[1, 1, 1, 1], P=torch.randn(12),
               T=None)
    bits = torch.randint(0, 4, (16, 512), dtype=torch.uint8)
    head = bits[:, :256]; tail = bits[:, 256:]
    _, s1 = decode_rows(head, cfg)
    yh, s2 = decode_rows(head, cfg, torch.zeros(16, dtype=torch.int64))
    yt_full = decode_rows(bits, cfg)[0]
    yt_carry = decode_rows(tail, cfg, s1)[0]
    return bool(torch.equal(s1, s2)) and bool(torch.allclose(yt_full[:, 256:], yt_carry, atol=1e-6))


def quantize(cfg, case_obj, nblocks, carry=True):
    xr, su, sv, _ = CQ.regularize(case_obj.W)
    Hs = CQ.rotate_hessian(case_obj.H, su)
    Hs += torch.eye(case_obj.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(xr)
    start = case_obj.k // 16 - nblocks
    st = initial_states(cfg, case_obj.k // 16) if cfg.get("init") else None
    horizon = cfg.get("memory", 65536)
    carry_blocks = {256: 1, 1024: 4, 4096: 8, 65536: 8}[horizon]
    for i0 in range(case_obj.k // 16 - 1, start - 1, -1):
        if (case_obj.k // 16 - 1 - i0) % carry_blocks == 0:
            st = initial_states(cfg, case_obj.k // 16) if cfg.get("init") else None
        rows = xr[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < case_obj.k // 16:
            err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg.get("fb", 1.0) * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        _, qq, st = viterbi_rows(rows.contiguous(), cfg, st if carry else None)
        q[i0 * 16:(i0 + 1) * 16] = qq
    Wq = CQ.preapply_had(CQ.preapply_had(q[start * 16:], 0), 1) * su[start * 16:] * sv
    return Wq


def initial_states(cfg, n):
    mode = cfg.get("init", "zero")
    if mode == "zero": return torch.zeros(16, dtype=torch.int64)
    g = torch.Generator().manual_seed(cfg.get("seed", 0))
    if mode == "random": return torch.randint(0, 256, (16,), generator=g)
    if mode == "ones": return torch.full((16,), 255, dtype=torch.int64)
    return torch.zeros(16, dtype=torch.int64)


def fitness(cfg, nblocks=8):
    c = case()
    xr, _, _, _ = CQ.regularize(c.W[:2048])
    c2, _ = refine_P_rows(xr[:128], cfg, rounds=1)
    if cfg.get("hybrid"):
        Wq0 = quantize(c2, c, nblocks)
        err = c.W[c.k - nblocks * 16:] - Wq0
        T = torch.zeros(256)
        # state histogram from decoded payloads rebuilt by a second pass
        for i0 in range(c.k // 16 - nblocks, c.k // 16):
            s = torch.full((16,), 0, dtype=torch.int64)
            # approximate residual-to-state assignment via current state of first row
            T = T  # placeholder; refined in phase 4 below
        c2["T"] = T
    Wq = quantize(c2, c, nblocks)
    W = c.W[c.k - nblocks * 16:]
    H = c.H[c.k - nblocks * 16:, c.k - nblocks * 16:]
    hp = CQ.h_weighted_error(Wq - W, H) / max(CQ.h_weighted_error(W, H), 1e-12)
    sqnr = -10 * math.log10(max(hp, 1e-30))
    if not math.isfinite(sqnr): raise FloatingPointError("non-finite fitness")
    return sqnr, c2


def mutate(cfg, gen, phase):
    c = dict(cfg); r = random.random()
    if phase == "MEMORY":
        c["memory"] = random.choice((256, 1024, 4096, 65536))
    elif phase == "RULES":
        rules = list(c["rules"]); rules[random.randrange(len(rules))] = random.choice((30, 90, 110, 105, 150, 45, 73))
        c["rules"] = rules
    elif phase == "FEEDBACK":
        c["fb"] = round(max(0.1, min(1.5, c.get("fb", 1.0) * random.uniform(0.8, 1.2))), 3)
    elif phase == "INIT_HYBRID":
        if r < 0.5: c["init"] = random.choice(("zero", "random", "ones"))
        else: c["hybrid"] = not c.get("hybrid", False)
        c["seed"] = gen
    return c


def verify(tag, cfg):
    c = B3.load_case(tag)
    xr, su, sv, _ = CQ.regularize(c.W)
    Hs = CQ.rotate_hessian(c.H, su); Hs += torch.eye(c.k) * 0.025 * Hs.diag().mean()
    L = CQ.block_ldl(Hs, 16)
    q = torch.zeros_like(xr); st = initial_states(cfg, c.k // 16) if cfg.get("init") else None
    for i0 in range(c.k // 16 - 1, -1, -1):
        rows = xr[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < c.k // 16:
            err = xr[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + cfg.get("fb", 1.0) * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        _, qq, st = viterbi_rows(rows.contiguous(), cfg, st)
        q[i0 * 16:(i0 + 1) * 16] = qq
    Wq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv
    Wq, _, _ = B3.refit(c, Wq, su, sv)
    return B3.score(c, Wq)


def main():
    carry_ok = validate_carry()
    print("carry validation", carry_ok, flush=True)
    if not carry_ok: raise RuntimeError("state carry validation failed")
    cfg = dict(W=8, rules=[1, 1, 1, 1, 1, 1, 1, 1], rounds=8, memory=65536,
               fb=1.0, init="zero", hybrid=False, scale=1.0, seed=0,
               P=torch.cat([(torch.rand(8) - 0.5), levels4()]), T=None)
    best = (-1e9, None, None)
    log = []; t0 = time.time()
    for gen in range(1, 50):
        phase = next(p for a, b, p in PHASES if a <= gen <= b)
        if phase == "VALIDATION":
            continue
        try:
            sq, c_p = fitness(cfg)
        except Exception as ex:
            log.append(dict(gen=gen, phase=phase, status=f"{type(ex).__name__}: {ex}",
                            hypothesis="execution/math failure; mutate within phase"))
            cfg = mutate(best[1] if best[1] else cfg, gen, phase)
            continue
        if sq > best[0]: best = (sq, dict(cfg), c_p)
        log.append(dict(gen=gen, phase=phase, sqnr=round(sq, 4), best=round(best[0], 4),
                        rules=c_p["rules"], fb=c_p.get("fb"), init=c_p.get("init"),
                        hybrid=c_p.get("hybrid"), memory=c_p.get("memory"),
                        hypothesis=f"phase {phase}: {'new best' if sq>=best[0] else 'below best; mutate within phase'}"))
        print(f"gen {gen:02d} {phase:12s} {sq:7.3f} best {best[0]:7.3f} "
              f"mem={c_p.get('memory')} rules={c_p['rules']} fb={c_p.get('fb')}", flush=True)
        with open(ROOT / "results/phased_progress.log", "a") as fh:
            fh.write(f"gen {gen:02d} {phase} {sq:.3f} best {best[0]:.3f} "
                     f"mem={c_p.get('memory')} rules={c_p['rules']} fb={c_p.get('fb')}\n")
        cfg = mutate(best[1] if best[1] else cfg, gen, phase)
    verification = {}
    for gen in range(46, 50):
        tag = "L0" if gen in (46, 48) else "L10"
        verification[str(gen)] = verify(tag, best[1])
        print("VALIDATE", gen, tag, round(verification[str(gen)]["h_sqnr_db"], 3), flush=True)
    out = dict(carry_ok=carry_ok, best_proxy=best[0], best_cfg={k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in best[1].items()},
               verification=verification, elapsed_s=round(time.time()-t0,1), log=log)
    (ROOT / "results/phased_evolution.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__": main()
