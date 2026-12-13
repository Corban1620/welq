"""Stateful CAQ v2: infinite-horizon CA chains, batched across 16 rows.

No state is reset at any boundary: the final CA state of a chain seeds the
next chain. Viterbi encodes a full 4096-weight row in one pass; vectorised
over 16 rows. Decode is a stateful integer/bitwise CA trajectory + projection.
"""
from __future__ import annotations
import math, torch


def levels4(scale=1.0):
    return torch.tensor([-1.5104, -0.4538, 0.4538, 1.5104]) * scale


def ca_step(s: torch.Tensor, b: torch.Tensor, W: int, rules) -> torch.Tensor:
    """Bijective multi-round bitwise rule. rules: list of rule ids."""
    mask = (1 << W) - 1
    s = s.long(); b = b.long()
    for rule in rules:
        rot = ((s << 1) & mask) | (s >> (W - 1))
        a = ((rule * 37 + 11) & mask) | 1
        c = ((rule * 101 + 29) & mask) | (1 << (W - 1))
        s = (rot ^ ((b & 1) * a) ^ ((b >> 1) * c)) & mask
    return s


def step_output(s: torch.Tensor, b: torch.Tensor, cfg) -> torch.Tensor:
    W = cfg["W"]; P = cfg["P"].to(s.device)
    if s.dim() == 0: s = s[None]
    if b.dim() == 0: b = b.expand(s.shape[0])
    sbits = ((s[:, None] >> torch.arange(W, device=s.device)) & 1).float()
    onehot = torch.nn.functional.one_hot(b.long(), 4).float()
    out = torch.cat([sbits, onehot], -1) @ P
    if cfg.get("T") is not None:
        out = out + cfg["T"][s.long()]
    return out


@torch.no_grad()
def viterbi_rows(x: torch.Tensor, cfg, init_states=None, keep=True):
    """x (16,4096) -> bits (16,4096), recon (16,4096), final states (16,)."""
    W = cfg["W"]; S = 1 << W
    B, T = x.shape
    dev = x.device
    states = torch.arange(S, device=dev)
    b_all = torch.arange(4, device=dev)
    nxt = torch.stack([ca_step(states, torch.full_like(states, int(b)), W, cfg["rules"])
                       for b in b_all], 0)
    out = torch.stack([step_output(nxt[i], b_all[i], cfg) for i in range(4)], 0)
    DP = torch.full((B, S), 1e18, device=dev)
    if init_states is None:
        init_states = torch.zeros(B, dtype=torch.long, device=dev)
    DP[torch.arange(B, device=dev), init_states.long()] = 0.0
    pb = torch.zeros((T, B, S), dtype=torch.uint8, device=dev) if keep else None
    ps = torch.zeros((T, B, S), dtype=torch.long, device=dev) if keep else None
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
        if keep:
            pb[t], ps[t] = nb, nps
        DP = nDP
    s = DP.argmin(-1)
    if not keep:
        return None, DP.min(-1).values, s
    bits = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    bidx = torch.arange(B, device=dev)
    for t in range(T - 1, -1, -1):
        b = pb[t, bidx, s]
        bits[:, t] = b
        s = ps[t, bidx, s]
    q, final = decode_rows(bits, cfg, init_states)
    return bits, q, final


@torch.no_grad()
def decode_rows(bits: torch.Tensor, cfg, init_states=None) -> tuple[torch.Tensor, torch.Tensor]:
    W = cfg["W"]
    s = torch.zeros(bits.shape[0], dtype=torch.int64, device=bits.device) if init_states is None \
        else init_states.long().to(bits.device)
    out = torch.empty_like(bits, dtype=torch.float32)
    for t in range(bits.shape[1]):
        s = ca_step(s, bits[:, t], W, cfg["rules"])
        out[:, t] = step_output(s, bits[:, t], cfg)
    return out, s


@torch.no_grad()
def refine_P_rows(x: torch.Tensor, cfg, rounds=2, ridge=1e-3):
    c = dict(cfg); P = c["P"].clone()
    for _ in range(rounds):
        c["P"] = P
        bits, q, _ = viterbi_rows(x, c)
        s = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
        feats = []
        for t in range(x.shape[1]):
            s = ca_step(s, bits[:, t], c["W"], c["rules"])
            sb = ((s[:, None] >> torch.arange(c["W"], device=x.device)) & 1).float()
            oh = torch.nn.functional.one_hot(bits[:, t].long(), 4).float()
            feats.append(torch.cat([sb, oh], -1))
        F = torch.stack(feats, 1)
        A = torch.einsum("bti,btj->ij", F, F) + ridge * torch.eye(F.shape[-1], device=x.device)
        rhs = torch.einsum("bti,bt->i", F, x)
        try:
            P = torch.linalg.solve(A, rhs)
        except torch._C._LinAlgError:
            P = torch.linalg.pinv(A) @ rhs
    c["P"] = P
    return c, P
