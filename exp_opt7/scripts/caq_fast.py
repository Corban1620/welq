"""Batched CAQ Viterbi/decode: identical math to caq.py, but vectorised over
many independent tiles so Python-loop iterations drop from O(weights) to
O(weights per tile).

A (16, n) LDLQ block is processed as n/16 tiles of 256 weights, tile-major,
with all tiles decoded in one batched stateful sweep. Same 2-bit payload and
same CA projection; only the grouping order of the sequential chain changes.
"""
from __future__ import annotations
import torch
from caq import ca_step, step_output


@torch.no_grad()
def viterbi_batch(x: torch.Tensor, cfg, init_states=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x (B,T) -> bits (B,T), recon (B,T)."""
    W = cfg["W"]; S = 1 << W
    B, T = x.shape
    dev = x.device
    states = torch.arange(S, device=dev)
    b_all = torch.arange(4, device=dev)
    nxt = torch.stack([ca_step(states, torch.full_like(states, int(b)), W, cfg["rule"])
                       for b in b_all], 0)
    out = torch.stack([step_output(nxt[i], b_all[i], cfg) for i in range(4)], 0)  # (4,S)
    DP = torch.full((B, S), 1e18, device=dev)
    if init_states is None:
        init_states = torch.zeros(B, dtype=torch.long, device=dev)
    DP[torch.arange(B, device=dev), init_states.long()] = 0.0
    pb = torch.zeros((T, B, S), dtype=torch.uint8, device=dev)
    ps = torch.zeros((T, B, S), dtype=torch.long, device=dev)
    for t in range(T):
        nDP = torch.full((B, S), 1e18, device=dev)
        nb = torch.zeros((B, S), dtype=torch.uint8, device=dev)
        nps = torch.zeros((B, S), dtype=torch.long, device=dev)
        for b in range(4):
            tgt = nxt[b]
            val = DP + (x[:, t, None] - out[b][None, :]).square()
            upd = val < nDP[:, tgt]
            nDP[:, tgt] = torch.where(upd, val, nDP[:, tgt])
            nb[:, tgt] = torch.where(upd, torch.full_like(nb, b, dtype=torch.uint8), nb[:, tgt])
            nps[:, tgt] = torch.where(upd, states[None, :].expand(B, -1), nps[:, tgt])
        pb[t], ps[t], DP = nb, nps, nDP
    s = DP.argmin(-1)
    bits = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    for t in range(T - 1, -1, -1):
        bidx = torch.arange(B, device=dev)
        b = pb[t, bidx, s]
        bits[:, t] = b
        s = ps[t, bidx, s]
    q, final_states = decode_batch(bits, cfg, init_states)
    return bits, q, final_states


@torch.no_grad()
def decode_batch(bits: torch.Tensor, cfg, init_states=None) -> tuple[torch.Tensor, torch.Tensor]:
    W = cfg["W"]
    s = torch.zeros(bits.shape[0], dtype=torch.int64, device=bits.device) if init_states is None \
        else init_states.long().to(bits.device)
    out = torch.empty_like(bits, dtype=torch.float32)
    for t in range(bits.shape[1]):
        s = ca_step(s, bits[:, t], W, cfg["rule"])
        out[:, t] = step_output(s, bits[:, t], cfg)
    return out, s


@torch.no_grad()
def quantize_block(rows: torch.Tensor, cfg) -> torch.Tensor:
    """rows (16,n) -> reconstructed rows (16,n), tile-major batched CAQ."""
    k, n = rows.shape
    tiles = rows.reshape(16, n // 16, 16).permute(1, 2, 0).reshape(n // 16, 256)
    states = torch.zeros(n // 16, dtype=torch.int64, device=tiles.device)
    qs = []
    for t in range(n // 16):
        _, q, new_state = viterbi_batch(tiles[t:t + 1], cfg, states[t:t + 1])
        states[t] = new_state[0]
        qs.append(q[0])
    q = torch.cat(qs, 0)
    return q.reshape(n // 16, 16, 16).permute(2, 0, 1).reshape(k, n)
