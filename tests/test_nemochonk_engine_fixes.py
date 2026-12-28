"""Regression checks for exp157 engine fixes: compact DSA topk path and 3-tier placement."""
from __future__ import annotations
import numpy as np


def test_dsa_compact_topk_and_attn_parity():
    import torch
    from welq.engine.nemochonk_kernels import get_nemochonk_ext
    if not torch.cuda.is_available():
        return
    ext = get_nemochonk_ext()
    dev = 'cuda:0'
    torch.manual_seed(7)
    q_idx = torch.randn(512, device=dev) * 0.1
    w_idx = torch.randn(4, device=dev)
    k_idx = torch.randn(4096, 128, device=dev) * 0.2
    scores = torch.empty(4096, device=dev)
    keep = torch.empty(4096, dtype=torch.uint8, device=dev)
    keep2 = torch.empty_like(keep)
    idx = torch.empty(4096, dtype=torch.int32, device=dev)
    cnt = torch.zeros(1, dtype=torch.int32, device=dev)
    pos = torch.tensor([4095], dtype=torch.int32, device=dev)
    q = torch.randn(4096, device=dev) * 0.1
    kc = torch.randn(4096, 256, device=dev, dtype=torch.bfloat16)
    vc = torch.randn(4096, 256, device=dev, dtype=torch.bfloat16)
    out = torch.empty(4096, device=dev); out2 = torch.empty_like(out)
    empty = torch.empty(0, device=dev)
    ext.dsa_scores_dyn(q_idx, w_idx, k_idx, scores, pos, 16)
    ext.dsa_topk_mask_dyn(scores, keep, pos, 2048)
    ext.dsa_topk_index_dyn(scores, keep2, idx, cnt, pos, 2048)
    torch.cuda.synchronize()
    assert bool((keep == keep2).all())
    n = int(cnt.item())
    assert n >= 2048
    exp_idx = torch.nonzero(keep[:4096], as_tuple=False).view(-1).to(torch.int32)
    assert torch.equal(idx[:n], exp_idx)
    ext.sparse_mqa_attn_dyn(q, kc, vc, empty, empty, keep, out, pos, 0)
    ext.sparse_mqa_attn_idx_dyn(q, kc, vc, empty, empty, idx, cnt, out2, pos, 0)
    torch.cuda.synchronize()
    assert float((out - out2).abs().max().item()) <= 1e-4


def test_tier_partition_is_exclusive_and_budgeted():
    from welq.engine.offload.nemochonk_tiered import build_tier_partition, TIER_T1, TIER_T2, TIER_T3
    class Cache:
        L = 3; E = 7; nrates = 2
        owner_slot = np.full((L, E), -1, dtype=np.int32)
        owner_slot[0, 0] = 0; owner_slot[1, 1] = 0; owner_slot[2, 2] = 0
    scan = dict(rates_of_layer=np.zeros((3, 7), dtype=np.int32),
                combos=[dict(gu_bytes=10, dn_bytes=20), dict(gu_bytes=20, dn_bytes=30)])
    freq = np.arange(21, dtype=np.float32).reshape(3, 7)
    pl = build_tier_partition(scan, Cache(), freq, ram_budget_bytes=120, align=16)
    tiers = pl['tier_of']
    assert int((tiers == TIER_T1).sum()) == 3
    assert int((tiers == TIER_T3).sum()) >= 1
    assert pl['t2_total_bytes'] <= 120
    # each expert pair lives in exactly one tier and T3 has no pinned offset
    assert np.all((tiers < TIER_T3) == (pl['t2_pair_off'] >= 0)) or np.all(
        (pl['t2_pair_off'] >= 0) <= (tiers == TIER_T2))
    assert np.all(pl['t2_pair_off'][tiers == TIER_T1] == -1)
    assert np.all(pl['t2_pair_off'][tiers == TIER_T3] == -1)
