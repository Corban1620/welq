"""exp116 WELQ Engram 4.125-bpw codecs (66 B/row: 64 B payload + fp16 row scale).

All codecs operate on 128-dim Engram rows after an exact fixed orthonormal Had_128
rotation and per-row fp16 scale:
  * NF4: 16-level Lloyd-Max Gaussian scalar, 32 B fp16 LUT, 4-bit codes.
  * Sym4-4096: 4096 positive 4-D K-means++ centroids + 4 sign bits per group
    (16 bits / 4 dims = 4.0 bpw payload, 32 KB fp16 LUT).
  * V2-L4: 16-state x 256-edge scalar Gaussian ICDF trellis (8 bits/2 dims).
"""
from __future__ import annotations
import math, time
from pathlib import Path
import numpy as np
import torch


def had128_matrix(device='cpu', dtype=torch.float32):
    h = torch.ones((1, 1), dtype=dtype)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
    return (h / math.sqrt(128.0)).to(device=device, dtype=dtype)


def rotate_rows(x: torch.Tensor) -> torch.Tensor:
    H = had128_matrix(x.device, torch.float32)
    return x.float() @ H


def inv_rotate_rows(y: torch.Tensor) -> torch.Tensor:
    H = had128_matrix(y.device, torch.float32)
    return y.float() @ H


def f16_scale_bits(s: torch.Tensor) -> torch.Tensor:
    return s.to(torch.float16).view(torch.uint16)


def bits_f16_scale(bits: torch.Tensor) -> torch.Tensor:
    return bits.to(torch.uint16).view(torch.float16).float()


def pack4_codes(codes: torch.Tensor) -> torch.Tensor:
    """codes [N,128] values 0..15 -> [N,64] uint8, low nibble first."""
    c = codes.to(torch.uint8).reshape(-1, 128)
    assert int(c.max()) < 16
    return (c[:, 0::2] | (c[:, 1::2] << 4)).to(torch.uint8)


def unpack4_codes(packed: torch.Tensor) -> torch.Tensor:
    p = packed.to(torch.uint8).reshape(-1, 64)
    out = torch.empty((p.shape[0], 128), dtype=torch.uint8, device=p.device)
    out[:, 0::2] = p & 0x0F
    out[:, 1::2] = (p >> 4) & 0x0F
    return out


def lloyd_max_gaussian16(device='cuda:0', n_samples=2_000_000, iters=100, seed=42):
    """16-level Lloyd-Max quantizer for N(0,1); returns fp16-exact levels fp32 [16]."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(n_samples, device=device, generator=g)
    # quantile-informed initial levels
    from statistics import NormalDist
    nd = NormalDist()
    lev = torch.tensor([nd.inv_cdf((i + 0.5) / 16.0) for i in range(16)], dtype=torch.float32, device=device)
    for _ in range(iters):
        # boundaries midpoints
        b = (lev[:-1] + lev[1:]) * 0.5
        idx = torch.bucketize(x, b)
        s = torch.zeros(16, device=device); cnt = torch.zeros(16, device=device)
        s.index_add_(0, idx, x); cnt.index_add_(0, idx, torch.ones_like(x))
        lev = torch.where(cnt > 0, s / cnt.clamp_min(1), lev)
    # convert to fp16 LUT, return fp32 values of stored LUT
    lev = lev.to(torch.float16).to(torch.float32)
    return lev.sort().values.contiguous()


class NF4Codec:
    name = 'Had128+NF4'; lut_bytes = 32; bytes_per_row = 66
    def __init__(self, levels=None, device='cuda:0'):
        self.device = torch.device(device)
        if levels is None:
            levels = lloyd_max_gaussian16(device=self.device)
        self.levels = levels.to(device=self.device, dtype=torch.float32)  # fp16-exact
        self.levels_f16 = self.levels.to(torch.float16).cpu()
        self._levels_np = self.levels_f16.float().numpy()
        self.bounds = ((self.levels[:-1] + self.levels[1:]) * 0.5).contiguous()
    def save_lut(self, path):
        from safetensors.torch import save_file
        save_file({'levels_f16': self.levels_f16.contiguous()}, str(path))
    @staticmethod
    def load_lut(path, device='cuda:0'):
        from safetensors.torch import load_file
        d = load_file(str(path), device='cpu')
        return NF4Codec(d['levels_f16'], device=device)
    def _nearest(self, v):
        # nearest level among16 via 15 mid-point thresholds
        return torch.bucketize(v.contiguous(), self.bounds).clamp(0, 15)
    @torch.no_grad()
    def encode_rows(self, x_rows: torch.Tensor, refine=1, return_packed=True):
        x = x_rows.to(self.device, torch.float32)
        y = rotate_rows(x)
        rms = y.square().mean(-1).sqrt().clamp_min(1e-12)
        s = rms.to(torch.float16).float().clamp_min(1e-12)
        idx = self._nearest((y / s[:, None]).clamp(-8, 8))
        for _ in range(refine):
            q = self.levels[idx]
            num = (y * q).sum(-1); den = (q * q).sum(-1).clamp_min(1e-12)
            s = (num / den).clamp_min(1e-12)
            s = s.to(torch.float16).float().clamp_min(1e-12)
            idx = self._nearest((y / s[:, None]).clamp(-8, 8))
        s_f16 = s.to(torch.float16)
        # pack exact stored representation: codes 4b + fp16 scale
        packed = pack4_codes(idx)
        sbits = f16_scale_bits(s_f16)
        if return_packed:
            return dict(codes=packed, scale_bits=sbits, scale_f16=s_f16)
        return idx, s_f16
    @torch.no_grad()
    def decode_packed(self, packed_codes, scale_f16):
        idx = unpack4_codes(packed_codes)
        s = scale_f16.to(self.device, torch.float32).reshape(-1, 1)
        q = self.levels[idx.to(self.device).long()] * s
        return inv_rotate_rows(q)
    @torch.no_grad()
    def quant_dequant_rows(self, x_rows: torch.Tensor, refine=1):
        p = self.encode_rows(x_rows, refine=refine)
        return self.decode_packed(p['codes'], p['scale_f16'])

    def decode_row_cpu(self, packed_row_bytes: np.ndarray, scale_bits: int):
        # packed_row_bytes [64] uint8; returns float32 [128]
        n = np.asarray(packed_row_bytes, dtype=np.uint8)
        idx = np.empty(128, dtype=np.int64)
        idx[0::2] = n & 0x0F; idx[1::2] = (n >> 4) & 0x0F
        s = float(np.frombuffer(np.uint16(scale_bits).tobytes(), dtype=np.float16)[0])
        lev = self._levels_np
        y = lev[idx] * s
        H = _numpy_had128()
        return (y @ H).astype(np.float32)


_NP_H128 = None

def _numpy_had128():
    global _NP_H128
    if _NP_H128 is None:
        h = np.ones((1, 1), dtype=np.float32)
        while h.shape[0] < 128:
            h = np.block([[h, h], [h, -h]])
        _NP_H128 = (h / math.sqrt(128.0)).astype(np.float32)
    return _NP_H128


@torch.no_grad()
def train_sym4_codebook(n_centroids=4096, device='cuda:0', seed=123, n_sample=200_000,
                        kpp_sample=12000, kmeans_iters=25, verbose=True):
    """K-means++ + Lloyd k-means on |N(0,I4)|; returns fp16 centroids [4096,4]."""
    dev = torch.device(device)
    g = torch.Generator(device=dev).manual_seed(seed)
    z = torch.randn((n_sample, 4), device=dev, generator=g).abs().float()
    # k-means++ seeding on a subset for speed
    zk = torch.randn((kpp_sample, 4), device=dev, generator=g).abs().float()
    centers = torch.empty((n_centroids, 4), device=dev, dtype=torch.float32)
    first = int(torch.randint(0, kpp_sample, (1,), device=dev, generator=g).item())
    centers[0] = zk[first]
    d2 = (zk - centers[0]).square().sum(-1)
    for k in range(1, n_centroids):
        # select proportional to d2
        probs = d2.clamp_min(0)
        tot = float(probs.sum())
        if tot <= 0:
            j = int(torch.randint(0, kpp_sample, (1,), device=dev, generator=g).item())
        else:
            u = float(torch.rand((), device=dev, generator=g)) * tot
            j = int(torch.searchsorted(probs.cumsum(0), torch.tensor(u, device=dev)).clamp_max(kpp_sample - 1).item())
        centers[k] = zk[j]
        dist = (zk - centers[k]).square().sum(-1)
        d2 = torch.minimum(d2, dist)
        if (k & 511) == 0 and verbose:
            print(f'  kmeans++ {k}/{n_centroids}', flush=True)
    # Lloyd k-means on n_sample; chunked assignments
    chunk = 8192
    for it in range(kmeans_iters):
        assign = torch.empty((n_sample,), dtype=torch.long, device=dev)
        for a in range(0, n_sample, chunk):
            b = min(n_sample, a + chunk)
            # squared distances: ||z||^2 + ||c||^2 - 2 z c^T
            dist = z[a:b].square().sum(-1, keepdim=True) + centers.square().sum(-1)[None, :] - 2.0 * (z[a:b] @ centers.t())
            assign[a:b] = dist.argmin(-1)
        sums = torch.zeros_like(centers); cnt = torch.zeros((n_centroids,), device=dev)
        sums.index_add_(0, assign, z); cnt.index_add_(0, assign, torch.ones((n_sample,), device=dev))
        live = cnt > 0
        centers = torch.where(live[:, None], sums / cnt.clamp_min(1)[:, None], centers)
        if verbose and (it % 5 == 0 or it == kmeans_iters - 1):
            print(f'  kmeans iter {it+1}/{kmeans_iters}', flush=True)
    centers_f16 = centers.to(torch.float16).cpu().contiguous()
    return centers_f16


class Sym4Codec:
    name = 'Had128+Sym4-4096'; lut_bytes = 32768; bytes_per_row = 66
    def __init__(self, centroids_f16: torch.Tensor, device='cuda:0'):
        self.device = torch.device(device)
        self.cent_f16 = centroids_f16.to(torch.float16).contiguous()
        assert self.cent_f16.shape == (4096, 4)
        self.cent = self.cent_f16.to(device=self.device, dtype=torch.float32)
        self.cent_gpu_f16_f32 = self.cent_f16.to(self.device).float()
        self.cent_half = self.cent_f16.to(self.device, dtype=torch.float16)
        self.cent_norm2 = self.cent.square().sum(-1)  # [4096]
        self.cent_norm2_half = self.cent_norm2.to(torch.float16)
        self.neg_half_norm2_half = (-0.5 * self.cent_norm2).to(torch.float16).contiguous()
        self._cent_cpu = self.cent_f16.float()
    def save_lut(self, path):
        from safetensors.torch import save_file
        save_file({'centroids_f16': self.cent_f16.contiguous()}, str(path))
    @staticmethod
    def load_lut(path, device='cuda:0'):
        from safetensors.torch import load_file
        d = load_file(str(path), device='cpu')
        return Sym4Codec(d['centroids_f16'], device=device)
    def _nearest_groups(self, z_flat, chunk=32768, center_block=4096):
        """z_flat [G,4] float32 -> nearest centroid index [G] (fp16 GEMM, bounded memory)."""
        G = z_flat.shape[0]
        out = torch.empty((G,), dtype=torch.long, device=self.device)
        C = self.cent_half  # [4096,4] fp16
        bias = self.neg_half_norm2_half  # maximize z.c - 0.5||c||^2
        for a in range(0, G, chunk):
            b = min(G, a + chunk)
            zh = z_flat[a:b].to(torch.float16)
            dist = torch.mm(zh, C.t())
            dist.add_(bias[None, :])
            out[a:b] = dist.argmax(-1)
            del zh, dist
        return out
    @torch.no_grad()
    def encode_rows(self, x_rows: torch.Tensor, refine=0):
        x = x_rows.to(self.device, torch.float32)
        N = x.shape[0]
        y = rotate_rows(x)
        rms = y.square().mean(-1).sqrt().clamp_min(1e-12)
        s = rms.to(torch.float16).float().clamp_min(1e-12)
        # nearest for s
        yn = y / s[:, None]
        signs = (yn < 0)
        zb = yn.abs().reshape(-1, 4)
        idx = self._nearest_groups(zb)
        idx = idx.reshape(N, 32)
        # optional LS scale refinement (centroids fp16-exact)
        for _ in range(refine):
            cen = self.cent_gpu_f16_f32[idx.reshape(-1)].reshape(N, 32, 4)
            un = cen * torch.where(signs.reshape(N, 32, 4), -1.0, 1.0)
            num = (y.reshape(N, 32, 4) * un).sum(dim=(1, 2))
            den = un.square().sum(dim=(1, 2)).clamp_min(1e-12)
            s = (num / den).clamp_min(1e-12).to(torch.float16).float().clamp_min(1e-12)
            yn = y / s[:, None]
            signs = (yn < 0)
            idx = self._nearest_groups(yn.abs().reshape(-1, 4)).reshape(N, 32)
        # pack 16-bit words: idx low12 | sign bits high4 (bit c = coord c negative)
        idx_u = idx.to(torch.int32)
        sign_bits = torch.zeros((N, 32), dtype=torch.int32, device=self.device)
        sg = signs.reshape(N, 32, 4)
        for c in range(4):
            sign_bits |= sg[:, :, c].to(torch.int32) << c
        words = (idx_u | (sign_bits << 12)).to(torch.uint16)  # [N,32] uint16 =64B
        s_f16 = s.to(torch.float16)
        return dict(codes=words.contiguous(), scale_bits=f16_scale_bits(s_f16), scale_f16=s_f16)
    @torch.no_grad()
    def decode_packed(self, codes_u16, scale_f16):
        N = codes_u16.shape[0]
        w = codes_u16.to(self.device).to(torch.int32)
        idx = (w & 0x0FFF).long()
        sb = (w >> 12) & 0x0F
        cen = self.cent_gpu_f16_f32[idx.reshape(-1)].reshape(N, 32, 4)
        sg = torch.empty((N, 32, 4), dtype=torch.float32, device=self.device)
        for c in range(4):
            sg[:, :, c] = torch.where(((sb >> c) & 1).bool(), -1.0, 1.0)
        y = (cen * sg).reshape(N, 128) * scale_f16.to(self.device, torch.float32)[:, None]
        return inv_rotate_rows(y)
    @torch.no_grad()
    def quant_dequant_rows(self, x_rows, refine=0):
        p = self.encode_rows(x_rows, refine=refine)
        return self.decode_packed(p['codes'], p['scale_f16'])


class V2L4Codec:
    name = 'Had128+V2-L4'; lut_bytes = 8192; bytes_per_row = 66
    def __init__(self, emit_f32: torch.Tensor, device='cuda:0'):
        # emit [4096,2] fp16-exact values
        self.device = torch.device(device)
        self.emit_f16 = emit_f32.to(torch.float16).cpu().contiguous()
        self.emit = self.emit_f16.float().to(self.device)
        # build grid [s,n,l] edge emit values where W=s+256*n+16*l
        s = torch.arange(16, device=self.device)[:, None, None]
        n = torch.arange(16, device=self.device)[None, :, None]
        l = torch.arange(16, device=self.device)[None, None, :]
        W = (s + 256 * n + 16 * l).long()
        self.ex = self.emit[W, 0].contiguous()  # [16,16,16]
        self.ey = self.emit[W, 1].contiguous()
    @staticmethod
    def from_lut(n_lut=128):
        from welq.codebooks.col256 import make_emit
        emit, lut = make_emit(8, 4, n_lut)
        return V2L4Codec(torch.from_numpy(emit))
    def save_lut(self, path):
        from safetensors.torch import save_file
        save_file({'emit_f16': self.emit_f16.contiguous()}, str(path))
    @staticmethod
    def load_lut(path, device='cuda:0'):
        from safetensors.torch import load_file
        d = load_file(str(path), device='cpu')
        return V2L4Codec(d['emit_f16'].float(), device=device)
    @torch.no_grad()
    def encode_rows(self, x_rows: torch.Tensor, batch=512, refine=0):
        x = x_rows.to(self.device, torch.float32)
        N = x.shape[0]
        y = rotate_rows(x)
        s = y.square().mean(-1).sqrt().clamp_min(1e-12).to(torch.float16).float().clamp_min(1e-12)
        # normalize, keep exact scale
        out_sym = torch.empty((N, 64), dtype=torch.uint8)
        ex = self.ex; ey = self.ey
        for a in range(0, N, batch):
            b = min(N, a + batch); B = b - a
            yn = (y[a:b] / s[a:b, None]).reshape(B, 64, 2)
            dp = torch.full((B, 16), float('inf'), device=self.device, dtype=torch.float32)
            dp[:, 0] = 0.0
            back = torch.empty((64, B, 16), dtype=torch.uint8, device=self.device)
            for t in range(64):
                x0 = yn[:, t, 0][:, None, None, None]
                x1 = yn[:, t, 1][:, None, None, None]
                cost = dp[:, :, None, None] + (ex[None] - x0).square() + (ey[None] - x1).square()
                # permute to [B, n, s, l] then flatten (s,l)
                c2 = cost.permute(0, 2, 1, 3).reshape(B, 16, 256)
                v, arg = c2.min(-1)
                dp = v
                back[t] = arg.to(torch.uint8)
            state = dp.argmin(-1)  # [B] next state n
            syms = torch.empty((64, B), dtype=torch.uint8, device=self.device)
            for t in range(63, -1, -1):
                n = state
                arg = back[t].gather(1, n[:, None]).squeeze(1).long()
                prev = (arg >> 4) & 0x0F
                l = arg & 0x0F
                sym = (n << 4) | l
                syms[t] = sym.to(torch.uint8)
                state = prev
            out_sym[a:b] = syms.t().contiguous()
        s_f16 = s.to(torch.float16)
        return dict(codes=out_sym.contiguous(), scale_bits=f16_scale_bits(s_f16), scale_f16=s_f16)
    @torch.no_grad()
    def decode_packed(self, codes_u8, scale_f16):
        N = codes_u8.shape[0]
        sym = codes_u8.to(self.device).long()  # [N,64]
        state = torch.zeros((N,), dtype=torch.long, device=self.device)
        y = torch.empty((N, 128), dtype=torch.float32, device=self.device)
        for t in range(64):
            nb = sym[:, t]
            W = state + (nb << 4)
            y[:, 2 * t] = self.emit[W, 0]
            y[:, 2 * t + 1] = self.emit[W, 1]
            state = (W >> 8) & 0x0F
        y = y * scale_f16.to(self.device, torch.float32)[:, None]
        return inv_rotate_rows(y)
    @torch.no_grad()
    def quant_dequant_rows(self, x_rows, batch=512, refine=0):
        p = self.encode_rows(x_rows, batch=batch, refine=refine)
        return self.decode_packed(p['codes'], p['scale_f16'])
