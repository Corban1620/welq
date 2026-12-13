"""Stateful Cellular-Automata Quantisation (CAQ), 2.00 bpw.

A W-bit CA state is driven by a 2-bit payload per weight. Encode is a Viterbi
sweep over the state trellis; decode is stateful integer/bitwise CA evolution
plus a fixed scalar projection P. No CUDA, no lookup tables.
"""
from __future__ import annotations
import math
import torch


def levels4(scale=1.0):
    return torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104]) * scale


def ca_step(s: torch.Tensor, b: torch.Tensor, W: int, rule: int) -> torch.Tensor:
    """Vectorised CA update: shift, inject 2-bit control, XOR feedback."""
    mask = (1 << W) - 1
    s = s.long(); b = b.long()
    # bijective bitwise CA update: rotate state, XOR the 2-bit control masks.
    rot = ((s << 1) & mask) | (s >> (W - 1))
    a = ((rule * 37 + 11) & mask) | 1
    c = ((rule * 101 + 29) & mask) | (1 << (W - 1))
    return (rot ^ ((b & 1) * a) ^ ((b >> 1) * c)) & mask


def step_output(s: torch.Tensor, b: torch.Tensor, cfg) -> torch.Tensor:
    W = cfg["W"]
    P = cfg["P"].to(s.device)
    if s.dim() == 0:
        s = s[None]
    if b.dim() == 0:
        b = b.expand(s.shape[0])
    bits = ((s[:, None] >> torch.arange(W, device=s.device)) & 1).float()
    onehot = torch.nn.functional.one_hot(b.long(), 4).float()
    feat = torch.cat([bits, onehot], -1)
    return feat @ P


@torch.no_grad()
def viterbi_encode(x: torch.Tensor, cfg) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Viterbi over the CA state trellis; 2 bits per weight."""
    W = cfg["W"]; S = 1 << W; T = x.shape[0]
    dev = x.device
    states = torch.arange(S, device=dev)
    b_all = torch.arange(4, device=dev)
    nxt = torch.stack([ca_step(states, torch.full_like(states, int(b)), W, cfg["rule"])
                       for b in b_all], 0)                       # (4,S)
    out = torch.stack([step_output(nxt[i], b_all[i], cfg) for i in range(4)], 0)
    for b in range(4):
        assert torch.unique(nxt[b]).numel() == S, "CA transition is not bijective"
    DP = torch.full((S,), 1e18, device=dev); DP[0] = 0.0
    pred_s = torch.zeros((T, S), dtype=torch.long, device=dev)
    pred_b = torch.zeros((T, S), dtype=torch.uint8, device=dev)
    for t in range(T):
        nDP = torch.full((S,), 1e18, device=dev)
        nb = torch.zeros(S, dtype=torch.uint8, device=dev)
        ns_pred = torch.zeros(S, dtype=torch.long, device=dev)
        for b in range(4):
            tgt = nxt[b]
            val = DP + (x[t] - out[b]).square()
            upd = val < nDP[tgt]
            nDP[tgt] = torch.where(upd, val, nDP[tgt])
            nb[tgt] = torch.where(upd, torch.full_like(nb, b, dtype=torch.uint8), nb[tgt])
            ns_pred[tgt] = torch.where(upd, states, ns_pred[tgt])
        pred_s[t] = ns_pred
        pred_b[t] = nb
        DP = nDP
    s = int(DP.argmin().item())
    bits = torch.zeros(T, dtype=torch.uint8, device=dev)
    for t in range(T - 1, -1, -1):
        b = int(pred_b[t, s].item())
        bits[t] = b
        s = int(pred_s[t, s].item())
    return bits, decode_caq(bits, cfg)


@torch.no_grad()
def decode_caq(bits: torch.Tensor, cfg) -> torch.Tensor:
    """Pure stateful bitwise decode (no search)."""
    W = cfg["W"]
    s = torch.zeros((), dtype=torch.int64, device=bits.device)
    out = torch.empty(bits.shape[0], dtype=torch.float32, device=bits.device)
    for t in range(bits.shape[0]):
        s = ca_step(s[None], bits[t:t+1], W, cfg["rule"])[0]
        out[t] = step_output(s[None], bits[t:t+1], cfg)[0]
    return out


@torch.no_grad()
def features_from_bits(bits: torch.Tensor, W: int, rule: int) -> torch.Tensor:
    s = torch.zeros((), dtype=torch.int64, device=bits.device)
    feats = []
    for t in range(bits.shape[0]):
        s = ca_step(s[None], bits[t:t + 1], W, rule)[0]
        onehot = torch.nn.functional.one_hot(bits[t:t + 1].long(), 4).float()
        sbits = ((s[None, None] >> torch.arange(W, device=bits.device)) & 1).float()
        feats.append(torch.cat([sbits, onehot], -1)[0])
    return torch.stack(feats)


@torch.no_grad()
def refine_P(x: torch.Tensor, cfg, rounds: int = 3, ridge: float = 1e-3):
    c = dict(cfg)
    P = c["P"].clone()
    for _ in range(rounds):
        c["P"] = P
        bits, _ = viterbi_encode(x, c)
        F = features_from_bits(bits, c["W"], c["rule"])
        A = F.T @ F + ridge * torch.eye(F.shape[1], device=x.device)
        P = torch.linalg.solve(A, F.T @ x)
    c["P"] = P
    bits, y = viterbi_encode(x, c)
    return c, bits, y
