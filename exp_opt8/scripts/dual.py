"""Dual-grid product Cellular Automata Quantiser, 2.00 bpw.

Two independent 8-bit state grids, driven by the two payload bits. Output is
LUT_A[state_A] + LUT_B[state_B]: two 256-entry tables, no 65k LUT. Encoding
is alternating Viterbi over the two 256-state trellises; decode is pure
stateful bitwise evolution. State is carried across every tile boundary.
"""
from __future__ import annotations
import torch

W = 8
S = 256


def step(s: torch.Tensor, bit: torch.Tensor, rules) -> torch.Tensor:
    mask = 255
    s = s.long(); bit = bit.long()
    for rule in rules:
        rot = ((s << 1) & mask) | (s >> 7)
        a = ((rule * 37 + 11) & mask) | 1
        s = rot ^ (bit * a)
    return s & mask


@torch.no_grad()
def viterbi_grid(x: torch.Tensor, lut: torch.Tensor, rules, init=None, drive=None):
    """x (B,T) -> bits (B,T), recon (B,T), final state (B,)."""
    B, T = x.shape
    dev = x.device
    states = torch.arange(S, device=dev)
    nxt = torch.stack([step(states, torch.full_like(states, b), rules) for b in (0, 1)])
    out = torch.stack([lut[nxt[b]] for b in (0, 1)])
    DP = torch.full((B, S), 1e18, device=dev)
    if init is None: init = torch.zeros(B, dtype=torch.long, device=dev)
    DP[torch.arange(B, device=dev), init.long()] = 0.0
    pb = torch.zeros((T, B, S), dtype=torch.uint8, device=dev)
    ps = torch.zeros((T, B, S), dtype=torch.long, device=dev)
    for t in range(T):
        nDP = torch.full((B, S), 1e18, device=dev)
        nb = torch.zeros((B, S), dtype=torch.uint8, device=dev)
        nps = torch.zeros((B, S), dtype=torch.long, device=dev)
        for b in (0, 1):
            tgt = nxt[b]
            val = DP + (x[:, t, None] - out[b][None, :]).square()
            upd = val < nDP[:, tgt]
            nDP[:, tgt] = torch.where(upd, val, nDP[:, tgt])
            nb[:, tgt] = torch.where(upd, torch.full_like(nb, b, dtype=torch.uint8), nb[:, tgt])
            nps[:, tgt] = torch.where(upd, states[None, :].expand(B, -1), nps[:, tgt])
        pb[t], ps[t], DP = nb, nps, nDP
    s = DP.argmin(-1)
    bits = torch.zeros((B, T), dtype=torch.uint8, device=dev)
    bidx = torch.arange(B, device=dev)
    for t in range(T - 1, -1, -1):
        b = pb[t, bidx, s]; bits[:, t] = b
        s = ps[t, bidx, s]
    dec, final = decode_grid(bits, lut, rules, init)
    return bits, dec, final


@torch.no_grad()
def decode_grid(bits, lut, rules, init=None):
    s = torch.zeros(bits.shape[0], dtype=torch.int64, device=bits.device) if init is None else init.long().to(bits.device)
    out = torch.empty_like(bits, dtype=torch.float32)
    for t in range(bits.shape[1]):
        s = step(s, bits[:, t], rules)
        out[:, t] = lut[s]
    return out, s


@torch.no_grad()
def dual_encode(x: torch.Tensor, cfg, initA=None, initB=None, rounds=2):
    A, B = cfg["LUT_A"].to(x.device), cfg["LUT_B"].to(x.device)
    rA, rB = cfg["rules_A"], cfg["rules_B"]
    ba = bb = None; ya = yb = None; sa = sb = None
    for _ in range(rounds):
        target = x if yb is None else x - yb
        ba, ya, sa = viterbi_grid(target, A, rA, initA)
        bb, yb, sb = viterbi_grid(x - ya, B, rB, initB)
    return ba, bb, ya + yb, sa, sb


@torch.no_grad()
def dual_decode(ba, bb, cfg, initA=None, initB=None):
    ya, sa = decode_grid(ba, cfg["LUT_A"].to(ba.device), cfg["rules_A"], initA)
    yb, sb = decode_grid(bb, cfg["LUT_B"].to(bb.device), cfg["rules_B"], initB)
    return ya + yb, sa, sb


@torch.no_grad()
def refine_luts(x, cfg, rounds=2):
    c = dict(cfg)
    LA = cfg["LUT_A"].clone(); LB = cfg["LUT_B"].clone()
    for _ in range(rounds):
        c["LUT_A"], c["LUT_B"] = LA, LB
        ba, bb, y, sa, sb = dual_encode(x, c, rounds=1)
        for lut, bits, rules, target in (
                (LA, ba, c["rules_A"], x - LB[bb.long()].to(x.device)),
                (LB, bb, c["rules_B"], x - LA[ba.long()].to(x.device))):
            s = torch.zeros(bits.shape[0], dtype=torch.int64, device=x.device)
            idx = []
            for t in range(bits.shape[1]):
                s = step(s, bits[:, t], rules); idx.append(s)
            idx = torch.stack(idx, 1)
            one = torch.nn.functional.one_hot(idx.reshape(-1).long(), S).float()
            counts = one.sum(0)
            sums = one.T @ target.reshape(-1)
            updated = torch.where(counts > 0, sums / counts.clamp_min(1), lut)
            if lut is LA: LA = updated
            else: LB = updated
    c["LUT_A"], c["LUT_B"] = LA, LB
    return c
