"""
E8P lattice code -- closed-form 8-dimensional vector quantizer at 2 bits/weight.

This is a faithful, dependency-light reconstruction of the E8P code from
QuIP# (Tseng et al., ICML 2024, Sec. 4.2 and App. C).  A 16-bit index encodes a
point of E8 + 1/4 using:

    8 bits  index into a 256-entry table S of absolute half-integer patterns
    7 bits  sign flips for coordinates 0..6
    1 bit   global shift of +1/4 or -1/4

The eighth sign is *not stored*: it is implied by the parity requirement of the
half-integer lattice (the number of negated coordinates must have the parity of
sum_i (a_i - 1/2)).  Consequently:

  * encoding is a closed-form nearest-point computation over 256 candidates
    (no 65k-state Viterbi trellis, no codebook search over 2**16 points);
  * decoding is a table lookup of at most 4 KiB plus sign/parity/shift arithmetic,
    i.e. a handful of register instructions per weight on a GPU;
  * the only shared state is S (256 x 8 half-integers = 4 KiB) and the 256-byte
    parity vector.  Both fit in L1 cache and are identical for every tensor in
    the model -- this is the shared codebook required by the cross-matrix design.

Units: decoded values are stored as int32 multiples of 1/4 (``decode4``) so the
GPU path needs no floating-point table at all.  ``decode()`` returns float values.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import torch

__all__ = [
    "S_TABLE", "S_PARITY", "E8P_POINTS", "E8P_RMS", "CODEBOOK_BYTES",
    "encode", "decode", "decode4", "encode_tiles", "pack_trellis_e8p",
    "quantize_tiles_e8p", "e8p_g_scale", "export_tables_h",
]

# ---------------------------------------------------------------------------
# Shared codebook construction (done once, hosted in the CPU/GPU constant cache)
# ---------------------------------------------------------------------------

# Absolute half-integer patterns  a_i in {1/2, 3/2, 5/2, 7/2}, norm^2 <= 10.
# Stored as a_i * 2 in int16, i.e. values 1, 3, 5, 7.
_PAD = (
    (3, 1, 1, 1, 3, 3, 3, 3), (1, 3, 1, 1, 3, 3, 3, 3),
    (1, 1, 3, 1, 3, 3, 3, 3), (1, 1, 1, 3, 3, 3, 3, 3),
    (3, 3, 3, 1, 3, 3, 1, 1), (3, 3, 3, 1, 3, 1, 3, 1),
    (3, 3, 3, 1, 1, 3, 3, 1), (3, 3, 3, 1, 3, 1, 1, 3),
    (3, 3, 3, 1, 1, 3, 1, 3), (3, 3, 3, 1, 1, 1, 3, 3),
    (3, 3, 1, 3, 3, 3, 1, 1), (3, 3, 1, 3, 3, 1, 3, 1),
    (3, 3, 1, 3, 1, 3, 3, 1), (3, 3, 1, 3, 3, 1, 1, 3),
    (3, 3, 1, 3, 1, 3, 1, 3), (3, 3, 1, 3, 1, 1, 3, 3),
    (3, 1, 3, 3, 3, 3, 1, 1), (3, 1, 3, 3, 3, 1, 3, 1),
    (3, 1, 3, 3, 1, 3, 3, 1), (3, 1, 3, 3, 3, 1, 1, 3),
    (3, 1, 3, 3, 1, 3, 1, 3), (1, 3, 3, 3, 1, 1, 3, 3),
    (1, 3, 3, 3, 3, 3, 1, 1), (1, 3, 3, 3, 3, 1, 3, 1),
    (1, 3, 3, 3, 1, 3, 3, 1), (1, 3, 3, 3, 3, 1, 1, 3),
    (1, 3, 3, 3, 1, 3, 1, 3), (1, 1, 3, 3, 1, 3, 3, 3),
    (3, 3, 1, 1, 3, 3, 3, 1),
)


def _build_s_table() -> torch.Tensor:
    rows = [c for c in product((1, 3, 5, 7), repeat=8) if sum(v * v for v in c) <= 40]
    if len(rows) != 227:
        raise RuntimeError(f"E8P: expected 227 norm<=10 patterns, got {len(rows)}")
    rows.extend(_PAD)
    if len(rows) != 256:
        raise RuntimeError(f"E8P: expected 256 S entries, got {len(rows)}")
    return torch.tensor(rows, dtype=torch.int16)


S_TABLE = _build_s_table()                                    # (256, 8), values 2*a
S_PARITY = ((S_TABLE.long() - 1) // 2).sum(dim=1).remainder_(2).to(torch.uint8)
E8P_POINTS = 1 << 16
CODEBOOK_BYTES = S_TABLE.numel() * S_TABLE.element_size() + S_PARITY.numel()


def _rms() -> float:
    """RMS of the 65,536 E8P codewords, used to normalise the lattice grid."""
    idx = torch.arange(E8P_POINTS, dtype=torch.int32)
    idx = idx.to(torch.int64)
    s_idx = (idx >> 8).long()
    sb = ((idx >> 1) & 0x7F).long()
    sh = (idx & 1).long()
    a2 = S_TABLE[s_idx].long()
    neg = torch.zeros((E8P_POINTS, 8), dtype=torch.bool)
    for i in range(7):
        neg[:, i] = ((sb >> i) & 1).bool()
    neg[:, 7] = (S_PARITY[s_idx].bool() ^ (neg[:, :7].sum(1).remainder_(2).bool()))
    dec4 = torch.where(neg, -2 * a2, 2 * a2) + torch.where(sh.bool().unsqueeze(-1), 1, -1)
    return float((dec4.double().square().mean() / 16.0).sqrt().item())


E8P_RMS = _rms()


# ---------------------------------------------------------------------------
# Decoding -- pure register arithmetic, no 65k table
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _tables(device: str, dtype: torch.dtype):
    dev = torch.device(device)
    return (S_TABLE.to(device=dev), S_PARITY.to(device=dev),
            torch.arange(7, device=dev, dtype=torch.int32))


def decode4(idx: torch.Tensor) -> torch.Tensor:
    """Decode packed 16-bit indices to integer codewords in units of 1/4.

    idx: any shape, integer tensor.  Returns (*idx.shape, 8) int32.
    """
    dev = idx.device
    s_tab, par, _ = _tables(str(dev), torch.int32)
    i = idx.long()
    s_idx = (i >> 8).clamp_(0, 255)
    sb = ((i >> 1) & 0x7F)
    sh = (i & 1)
    a2 = S_TABLE.to(device=dev)[s_idx].to(torch.int32)          # 2*a
    neg = torch.empty((*idx.shape, 8), dtype=torch.bool, device=dev)
    for k in range(7):
        neg[..., k] = ((sb >> k) & 1).bool()
    neg[..., 7] = (S_PARITY.to(device=dev)[s_idx].bool() ^
                   neg[..., :7].sum(-1).remainder_(2).bool())
    return torch.where(neg, -2 * a2, 2 * a2) + torch.where(sh.bool().unsqueeze(-1), 1, -1)


def decode(idx: torch.Tensor) -> torch.Tensor:
    """Decode packed 16-bit indices to float E8P codewords."""
    return decode4(idx).to(torch.float32) / 4.0


# ---------------------------------------------------------------------------
# Encoding -- closed-form nearest lattice point, 256 candidates per tile
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode(x: torch.Tensor, chunk: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantise 8-vectors to E8P.

    x: (..., 8) float.  Returns (idx int32, q float) of shape (...,) and (..., 8).
    The 256-candidate nearest-point search is fully vectorised and uses no
    trellis / Viterbi state and no 65k-entry codebook.
    """
    shape = x.shape
    flat = x.reshape(-1, 8).to(torch.float32)
    out_i = torch.empty((flat.shape[0],), dtype=torch.int32, device=x.device)
    out_q = torch.empty_like(flat)
    a = S_TABLE.to(device=x.device, dtype=torch.float32) / 2.0     # (256, 8)
    par = S_PARITY.to(device=x.device)
    coord = torch.arange(8, device=x.device)
    for start in range(0, flat.shape[0], chunk):
        xb = flat[start:start + chunk].unsqueeze(1)                # (B, 1, 8)
        sign = torch.where(xb >= 0, 1.0, -1.0)                     # (B, 256, 8)
        neg_cnt = (sign < 0).sum(-1)                                # (B, 256)
        need_flip = (neg_cnt.remainder_(2) != par.unsqueeze(0))
        # Flipping coordinate i costs 4*|x_i*a_i|; flip the cheapest coordinate.
        flip_i = (xb.abs() * a.unsqueeze(0)).argmin(-1)             # (B, 256)
        flip_mask = need_flip.unsqueeze(-1) & (coord == flip_i.unsqueeze(-1))
        sign = torch.where(flip_mask, -sign, sign)
        base = sign * a
        shift = torch.where((xb - base).sum(-1, keepdim=True) > 0, 0.25, -0.25)
        qb = base + shift
        dist = (xb - qb).square().sum(-1)                          # (B, 256)
        best = dist.argmin(-1)                                     # (B,)
        bidx = torch.arange(best.shape[0], device=x.device)
        bsign = sign[bidx, best]                                   # (B, 8)
        sbits = 0
        for k in range(7):
            sbits = sbits | ((bsign[:, k] < 0).to(torch.int32) << k)
        sbit = ((qb[bidx, best] - base[bidx, best])[:, 0] > 0).to(torch.int32)
        out_i[start:start + best.shape[0]] = (best.to(torch.int32) << 8) | (sbits << 1) | sbit
        out_q[start:start + best.shape[0]] = qb[bidx, best]
    return out_i.reshape(shape[:-1]), out_q.reshape(shape)


# ---------------------------------------------------------------------------
# EXL3-compatible tile interface and packing
# ---------------------------------------------------------------------------

@torch.no_grad()
def quantize_tiles_e8p(tiles: torch.Tensor, quant_args: dict | None = None):
    """Drop-in replacement for ``quantize.quantize_tiles``.

    Input tiles are (num_tiles, 256) in EXL3 tensor-core element order.  Groups
    of 8 consecutive elements form one E8P codeword (32 groups per tile).  The
    returned ``encoded`` keeps the EXL3 contract: one int16 per weight; all 8
    weights in a group carry the group's index so the custom packer can recover
    it.  Storage stays at 16 * K uint16 words per tile (K=2).
    """
    nt = tiles.shape[0]
    g = tiles.reshape(nt, 32, 8)
    idx, q = encode(g)
    encoded = idx.unsqueeze(-1).expand(-1, -1, 8).reshape(nt, 256).to(torch.int16)
    return q.reshape(nt, 256), encoded


def pack_trellis_e8p(encoded: torch.Tensor, quant_args: dict) -> torch.Tensor:
    """Pack E8P indices into EXL3's ``trellis`` tensor, 32 uint16 per tile.

    Each group occupies exactly one uint16 word; the order matches
    ``quantize_tiles_e8p`` and the GPU E8P decode kernel.
    """
    K = quant_args["K"]
    assert abs(float(K) - 2.0) < 1e-9, "E8P packing currently defined for 2 bpw"
    assert encoded.shape[-1] == 256 and encoded.dtype == torch.int16
    words = encoded[..., ::8].contiguous()          # (t_k, t_n, 32)
    return words.to(torch.int16)


def e8p_g_scale(weight: torch.Tensor, drift: float = 1.0) -> torch.Tensor:
    """Per-matrix scale that maps the regularised weight onto the E8P grid."""
    rms = weight.float().square().mean().clamp_min(1e-20).sqrt()
    return (rms / (E8P_RMS * drift)).detach()


def export_tables_h() -> str:
    """Emit the two shared tables as a C header for the GPU decode kernel."""
    s = ", ".join("{" + ",".join(str(int(v)) for v in row) + "}"
                  for row in S_TABLE.tolist())
    p = ", ".join(str(int(v)) for v in S_PARITY.tolist())
    return (f"// generated by cslq.e8p.export_tables_h(); 4352 bytes total\n"
            f"static const int8_t cslq_e8p_s[256][8] = {{{s}}};\n"
            f"static const uint8_t cslq_e8p_par[256] = {{{p}}};\n")
