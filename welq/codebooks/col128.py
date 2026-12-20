"""WELQ Col128 (T=64) trellis packing + native codec wrapper for exp139 Nemotron.

T=64 steps x 2 coordinates = 128 weights per tile along the matrix row (M) dimension.
Layout: [ntr=M/128, N/8, 16 lanes, Lw] uint16, where each lane owns 4 steps (8 rows)
and stores 8 column segments concatenated:
  * fixed rate K: lane segment 4K bits -> 8*4K = 32K bits = 2K uint16
  * fractional K0/K1 (2.75): 2*(K0+K1) bits -> 8*2*(K0+K1)=16*(K0+K1) bits=(K0+K1) uint16
Exact bits: 128 * N * bpw / 8 bytes per matrix, zero padding.
"""
from __future__ import annotations
import numpy as np
import torch
from welq.codebooks.col256 import cfg, make_emit, emit_to_half2_u32, emit_half2_to_torch, decode_np, decode_torch

T_COL128 = 64
ROWS_PER_TILE = 128
NLANES = 16
STEPS_PER_LANE = 4


def lane_params(k: int, k2: int = 0):
    sb = (4 * k) if k2 == 0 else (2 * (k + k2))
    lw = (2 * k) if k2 == 0 else (k + k2)
    assert sb * 8 == lw * 16
    return sb, lw


def _extract_bits(words, bitpos: int, width: int):
    """words [..., NW] uint64 -> uint64 bits [bitpos,bitpos+width) for all leading dims."""
    NW = words.shape[-1]
    wi = bitpos >> 6
    off = bitpos & 63
    lo = words[..., wi] >> np.uint64(off)
    if off + width > 64:
        hi = words[..., wi + 1] << np.uint64(64 - off) if wi + 1 < NW else 0
        lo = lo | hi
    mask = (1 << width) - 1
    return (lo & np.uint64(mask)).astype(np.uint64)


def _insert_bits(words, bitpos: int, width: int, val):
    """OR val (uint64 [...]) into words [..., NW] at bitpos,width."""
    NW = words.shape[-1]
    wi = bitpos >> 6
    off = bitpos & 63
    v = val.astype(np.uint64)
    if off + width <= 64:
        mask = np.uint64(((1 << width) - 1) << off)
        words[..., wi] |= (v << np.uint64(off)) & mask
    else:
        lo_bits = 64 - off
        m_lo = np.uint64((1 << lo_bits) - 1)
        words[..., wi] |= (v & m_lo) << np.uint64(off)
        if wi + 1 < NW:
            words[..., wi + 1] |= v >> np.uint64(lo_bits)


def words_to_packed_col128(words: np.ndarray, ntr: int, N: int, k: int, k2: int = 0):
    """Pack [B*ntr, N, NW] uint64 bitstreams -> [B, ntr, N/8, 16, Lw] uint16."""
    w = np.asarray(words, dtype=np.uint64)
    assert w.ndim == 3 and w.shape[1] == N and N % 8 == 0
    Bn = w.shape[0]
    assert Bn % ntr == 0
    B = Bn // ntr
    NW = w.shape[-1]
    sb, lw = lane_params(k, k2)
    # expected bits per tile
    exp_bits = (T_COL128 * k) if k2 == 0 else ((T_COL128 // 2) * (k + k2))
    assert exp_bits <= NW * 64 and (NW - 1) * 64 < exp_bits
    ncg = N // 8
    wcg = w.reshape(Bn, ncg, 8, NW)
    out = np.zeros((Bn, ncg, NLANES, lw), dtype=np.uint16)
    for l in range(NLANES):
        bit0 = l * sb
        # extract 8 column segments [Bn,ncg,8]
        segs = np.stack([_extract_bits(wcg[:, :, c, :], bit0, sb) for c in range(8)], axis=2)
        # pack 8 segments into lw uint16 words
        for wi in range(lw):
            ws = wi * 16
            we = ws + 16
            val = np.zeros((Bn, ncg), dtype=np.uint64)
            for c in range(8):
                cs = c * sb
                ce = cs + sb
                ov0 = max(ws, cs)
                ov1 = min(we, ce)
                if ov1 > ov0:
                    bits = ov1 - ov0
                    part = (segs[:, :, c] >> np.uint64(ov0 - cs)) & np.uint64((1 << bits) - 1)
                    val |= part << np.uint64(ov0 - ws)
            out[:, :, l, wi] = val.astype(np.uint16)
    return out.reshape(B, ntr, ncg, NLANES, lw)


def packed_to_words_col128(packed: np.ndarray, nt: int, N: int, k: int, k2: int = 0):
    """Unpack [B, nt, N/8, 16, Lw] uint16 -> [B*nt, N, NW] uint64 bitstreams."""
    p = np.asarray(packed, dtype=np.uint16)
    assert p.ndim == 5 and p.shape[1] == nt and p.shape[2] == N // 8 and p.shape[3] == NLANES
    sb, lw = lane_params(k, k2)
    assert p.shape[4] == lw
    B, nt, ncg = p.shape[0], p.shape[1], p.shape[2]
    Bn = B * nt
    arr = p.reshape(Bn, ncg, NLANES, lw)
    exp_bits = (T_COL128 * k) if k2 == 0 else ((T_COL128 // 2) * (k + k2))
    NW = (exp_bits + 63) // 64
    out = np.zeros((Bn, ncg, 8, NW), dtype=np.uint64)
    for l in range(NLANES):
        bit0 = l * sb
        for c in range(8):
            cs = c * sb
            ce = cs + sb
            seg = np.zeros((Bn, ncg), dtype=np.uint64)
            for wi in range(lw):
                ws = wi * 16
                we = ws + 16
                ov0 = max(cs, ws)
                ov1 = min(ce, we)
                if ov1 > ov0:
                    bits = ov1 - ov0
                    part = (arr[:, :, l, wi].astype(np.uint64) >> np.uint64(ov0 - ws)) & np.uint64((1 << bits) - 1)
                    seg |= part << np.uint64(ov0 - cs)
            _insert_bits(out[:, :, c, :], bit0, sb, seg)
    return out.reshape(Bn, N, NW)


class Col128Codec:
    """T=64 WELQ Viterbi codec using the shared HIP extension (launch_viterbi_mode T=64)."""
    def __init__(self, bpw: float, L=None, n_lut: int = 1024, device='cuda:0', build_dir=None, tb_mode=2):
        import torch
        from welq.quant.codec import get_viterbi_ext
        self.bpw = round(float(bpw), 2)
        self.c = cfg(self.bpw, L)
        self.k = self.c['k']; self.k_alt = int(self.c.get('k_alt', 0)); self.k0 = self.k; self.k1 = self.k_alt
        self.L = self.c['L']; self.T = T_COL128; self.tb_mode = int(tb_mode)
        self.fractional = bool(self.k1 > 0)
        self.n_lut = int(n_lut); self.device = torch.device(device)
        kmax = max(self.k0, self.k1)
        self.emit, self.lut = make_emit(kmax, self.L, self.n_lut)
        self.emit_u32 = emit_to_half2_u32(self.emit)
        self.emit_t = emit_half2_to_torch(self.emit_u32, self.device)
        self.lut_mag_t = torch.from_numpy(np.ascontiguousarray(self.lut).view(np.uint16).copy()).to(self.device)
        self.ext = get_viterbi_ext(build_dir)
        self.empty_w = torch.empty(0, dtype=torch.float32, device=self.device)
        self.empty_s = torch.empty(0, dtype=torch.int32, device=self.device)
        self.NW = (self.T * self.k0 + 63) // 64 if self.k1 == 0 else ((self.T // 2) * (self.k0 + self.k1) + 63) // 64
        self.sb, self.lw = lane_params(self.k0, self.k1)

    @property
    def tile_rows(self):
        return ROWS_PER_TILE

    @property
    def lanes(self):
        return NLANES

    @property
    def lane_words_u16(self):
        return self.lw

    @torch.no_grad()
    def encode_points_ext(self, Xt, weights=None, words=None, tb_mode=None, Kc=None):
        import torch
        B = int(Xt.shape[0])
        tb = self.tb_mode if tb_mode is None else int(tb_mode)
        kc = 1 if Kc is None else int(Kc)
        if words is None:
            words = torch.empty((B, self.NW), dtype=torch.int64, device=self.device)
        Wt = weights if weights is not None else self.empty_w
        starts = torch.zeros((B,), dtype=torch.int32, device=self.device) if tb == 1 else self.empty_s
        self.ext.launch_viterbi_mode(Xt.contiguous(), self.emit_t, Wt, words,
                                     starts, self.k0, self.k1, self.L, self.T, tb, kc)
        P = self.decode_words(words, start_states=starts if tb == 1 else None, tb_mode=tb)
        return P, words, starts

    @torch.no_grad()
    def encode_points(self, Xt, weights=None, words=None):
        P, w, _ = self.encode_points_ext(Xt, weights, words)
        return P, w

    @torch.no_grad()
    def decode_words(self, words, start_states=None, tb_mode=None):
        import torch
        B = int(words.shape[0])
        P = torch.empty((B, ROWS_PER_TILE), dtype=torch.float32, device=self.device)
        tb = self.tb_mode if tb_mode is None else int(tb_mode)
        st = start_states if start_states is not None else self.empty_s
        self.ext.launch_decode_multi2(words.contiguous(), self.emit_t, P, st,
                                      self.k0, self.k1, self.L, self.T, tb)
        return P

    def pack_words(self, words, nt, N):
        """words tensor/array [B*nt, N, NW] -> torch uint16 [B,nt,N/8,16,Lw]."""
        import torch
        arr = words.cpu().numpy() if torch.is_tensor(words) else np.asarray(words)
        out = words_to_packed_col128(arr, nt, N, self.k0, self.k1)
        return torch.from_numpy(np.ascontiguousarray(out))

    def unpack_words(self, packed, nt, N):
        import torch
        arr = packed.cpu().numpy() if torch.is_tensor(packed) else np.asarray(packed)
        out = packed_to_words_col128(arr, nt, N, self.k0, self.k1)
        return torch.from_numpy(np.ascontiguousarray(out.astype(np.int64)))

    def packed_bytes(self, M, N, E=1):
        return int(E * (M // ROWS_PER_TILE) * (N // 8) * NLANES * self.lw * 2)


__all__ = ['Col128Codec', 'words_to_packed_col128', 'packed_to_words_col128', 'lane_params',
           'ROWS_PER_TILE', 'NLANES', 'T_COL128']
