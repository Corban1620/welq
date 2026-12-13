"""Self-contained checks.  Run: python tests/test_all.py  (no pytest needed)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import e8p, global_target as gt, quantize as Q, shared  # noqa: E402

PASS = []


def check(name, cond, detail=""):
    assert cond, f"FAIL {name}: {detail}"
    PASS.append(name)
    print(f"ok  {name}  {detail}")


def test_e8p():
    check("S table", e8p.S_TABLE.shape == (256, 8), str(tuple(e8p.S_TABLE.shape)))
    check("parity table", e8p.S_PARITY.shape == (256,))
    check("codebook fits L1", e8p.CODEBOOK_BYTES < 8192,
          f"{e8p.CODEBOOK_BYTES} bytes")
    idx = torch.arange(65536, dtype=torch.int32)
    q = e8p.decode(idx)
    check("all indices finite", bool(torch.isfinite(q).all()))
    check("codeword norm bound", float(q.square().sum(-1).max()) < 20.0,
          f"max ||c||^2={float(q.square().sum(-1).max()):.2f}")
    check("codebook RMS", abs(float(q.square().mean().sqrt()) - e8p.E8P_RMS) < 1e-3,
          f"{e8p.E8P_RMS:.5f}")
    x = torch.randn(4096, 8)
    i, qi = e8p.encode(x)
    check("encode roundtrip", torch.equal(e8p.decode(i), qi))
    check("index range", int(i.min()) >= 0 and int(i.max()) < 65536)
    mse = float((x - qi).square().mean())
    check("lattice beats 2-bit scalar", mse < 0.115, f"mse={mse:.4f}")
    tiles = torch.randn(32, 256)
    qtile, enc = e8p.quantize_tiles_e8p(tiles)
    packed = e8p.pack_trellis_e8p(enc, {"K": 2})
    check("tile contract", qtile.shape == tiles.shape and packed.shape == (32, 32))
    check("pack order", bool(torch.equal(packed, enc[:, ::8])))


def test_ldlq():
    torch.manual_seed(0)
    k = 64
    A = torch.randn(k, k // 2)
    H = A @ A.T / k + torch.eye(k) * 0.01
    L = Q.block_ldl(H, 16)
    D = torch.zeros(k, k)
    Lc = torch.linalg.cholesky(H)
    for i in range(k // 16):
        B = Lc[i * 16:(i + 1) * 16, i * 16:(i + 1) * 16]
        D[i * 16:(i + 1) * 16, i * 16:(i + 1) * 16] = B @ B.T
    check("block LDL factorisation", float((L @ D @ L.T - H).abs().max()) < 1e-4)
    Wr = torch.randn(k, 128)
    L2 = Q.block_ldl(H, 16)
    qs, _ = Q.scalar_quantize(Wr)
    e0 = float((qs * (H @ qs)).sum())
    qfb, _ = Q.ldlq_lattice(Wr, L2, code="scalar2", use_feedback=True)
    e1 = float((qfb * (H @ qfb)).sum())
    # Compare the error objective, not the raw unweighted MSE
    obj0 = float(((qs - Wr) * (H @ (qs - Wr))).sum())
    obj1 = float(((qfb - Wr) * (H @ (qfb - Wr))).sum())
    check("error feedback reduces H-proxy", obj1 < obj0,
          f"{obj0:.1f} -> {obj1:.1f}")


def test_global_target():
    torch.manual_seed(0)
    V, d, T = 512, 32, 16
    logits = torch.randn(T, V)
    ids = torch.randint(0, V, (T + 1,))
    g = gt.logit_scores(logits, ids)
    check("CE score shape", g.shape == (T, V))
    check("CE score zero-mean", abs(float(g.mean())) < 1e-4)
    C = gt.score_sketch(g, rank=8, seed=0)
    check("sketch shape and pd", C.shape == (8, 8) and
          bool((torch.linalg.eigvalsh(C) > 0).all()))
    W = torch.randn(V, d)
    s = gt.residual_sensitivity(W, C, rank=8)
    check("sensitivity shape", s.shape == (d,))
    check("sensitivity positive", bool((s >= 0).all()))
    sn = gt.normalise(s)
    check("sensitivity normalised", abs(float(sn.mean()) - 1) < 1e-3)
    base = Path("../exp_opt1/work/eval/2.0")
    if (base / "teacher_00000.pt").exists():
        o = torch.load(base / "teacher_00000.pt", map_location="cpu", weights_only=False)
        g2 = gt.logit_scores(o["logits"], o["input_ids"])
        check("cached teacher score", g2.shape[0] == 1023 and g2.shape[1] == 151669)


def test_shared():
    torch.manual_seed(0)
    base = torch.rand(4096) * 3 + 0.1
    prof = torch.stack([base * (1 + 0.02 * torch.randn(4096)) for _ in range(12)])
    check("cross-layer correlation", shared.profile_correlation(prof) > 0.95)
    shrunk, prior = shared.shrink_profiles(prof, 0.5)
    check("shrink shape", shrunk.shape == prof.shape and prior.shape == (4096,))
    mats = [torch.randn(128, 128) for _ in range(8)]
    basis, frac = shared.shared_low_rank(mats, rank=4)
    check("shared basis", basis.shape == (128, 4) and frac.shape == (8,))


def test_integration():
    try:
        import cslq.integrate as I
        status = I.install(None, enabled=False)
        check("integration disabled path", status["enabled"] is False)
    except ImportError as ex:
        print(f"skip  integration import ({ex})")


if __name__ == "__main__":
    test_e8p()
    test_ldlq()
    test_global_target()
    test_shared()
    test_integration()
    print(f"\n{len(PASS)} checks passed")
