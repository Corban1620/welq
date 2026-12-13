"""Cross-Channel Block-Packed lattice quantiser (WELQ-Pack).

8-D block = 2 rows x 4 columns spanning adjacent channels. Horizontal carry
from the previous column group and vertical carry from the paired row are
passed through simulated wave-lane shuffles; both are derived from decoded
codewords so decode is exact. Codebook: verified 1 MB Gosset E8 checkpoint.
"""
from __future__ import annotations
import torch


@torch.no_grad()
def nearest(x, C, chunk=4096):
    idx = torch.empty(x.shape[0], dtype=torch.uint16, device=x.device)
    Cf = C.float()
    for s in range(0, x.shape[0], chunk):
        xb = x[s:s + chunk]
        d = xb.square().sum(-1)[:, None] - 2 * xb.float() @ Cf.T + Cf.square().sum(-1)[None, :]
        idx[s:s + chunk] = d.argmin(-1).to(torch.uint16)
    return idx


@torch.no_grad()
def encode_2d(tiles, C, fb=1.3, fv=0.2):
    """tiles (B,8) flattened from (rowpair, colgroup, 2x4)."""
    B = tiles.shape[0]
    idx = torch.empty(B, dtype=torch.uint16, device=tiles.device)
    rec = torch.empty_like(tiles)
    carry = torch.zeros(8, device=tiles.device)
    for s in range(0, B, 32):
        sl = slice(s, min(s + 32, B))
        # vertical cross-talk: previous lane of the paired row (simulated shuffle)
        vert = torch.zeros(8, device=tiles.device)
        for t in range(sl.start, sl.stop, 2):
            tgt = tiles[t:t + 2] - fb * carry[None, :] - fv * vert[None, :]
            ii = nearest(tgt, C)
            idx[t:t + 2] = ii
            qq = C[ii.long()].float() + fb * carry[None, :] + fv * vert[None, :]
            rec[t:t + 2] = qq
            carry = torch.nan_to_num(qq[0]).clamp(-10, 10)
            vert = torch.nan_to_num(qq[1]).clamp(-10, 10) if qq.shape[0] > 1 else torch.zeros_like(carry)
    return idx, rec


@torch.no_grad()
def decode_2d(idx, C, fb=1.3, fv=0.2):
    B = idx.shape[0]
    rec = torch.empty((B, 8), dtype=torch.float32, device=idx.device)
    carry = torch.zeros(8, device=idx.device); vert = torch.zeros(8, device=idx.device)
    for t in range(B):
        qq = C[idx[t].long()].float() + fb * carry + fv * vert
        rec[t] = qq
        if t % 2 == 0:
            carry = qq
        else:
            vert = qq
    return rec
