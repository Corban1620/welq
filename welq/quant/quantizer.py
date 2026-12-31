"""WELQ QUANTIZER V2 production dense pipeline (Phase 13A).

Pure standalone library (no experiment-tree imports or sys.path patches):
  * Qwen3 dense HF safetensors reader + exact BF16 layer forward/activations;
  * sequential layer quantization with H_seq = 0.80 H_q + 0.20 H_t;
  * P2B16 (fast) / P4aB16 (hq/ultra) WELQ Col256/Col128 trellis recipes,
    TB_circ 32-step wrap, blend05 scale refit, bit_error==0;
  * global Lagrangian / proxy allocator under an exact per-layer byte ceiling;
  * atomic per-layer zero-pickle safetensors + resume;
  * fast INT6 lm_head or H-weighted residual Col128 lm_head.
"""
from __future__ import annotations
import gc, hashlib, json, math, os, shutil, time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from welq.codebooks.col256 import (words_to_packed, words_to_packed_frac,
                                   packed_to_words_frac)
from welq.quant.codec import Col256Codec
from welq.codebooks.col128 import Col128Codec, words_to_packed_col128, packed_to_words_col128
from welq.quant.moe_quant import quantize_welq_batch as quantize_col256_batch, decode_U_batch as decode_col256_U, choose_blk
from welq.quant.col128_quant import (quantize_welq_batch as quantize_col128_batch,
    decode_U_batch as decode_col128_U, deterministic_signs as _det_signs128,
    had_rows_block as _had_rows128, had_cols_block as _had_cols128,
    iter0_ldlq_batch, bcd_batch as _bcd128, rms_rel_batch as _rms_rel128,
    select_delta_batch, CRMS as CRMS128, PROD8 as PROD8_128)
from welq.quant.config import (QuantConfig, MATRIX_NAMES, layer_shapes, exact_bpw_ceiling,
                               fixed_norm_bytes, layer_tensor_ceiling)
from welq.quant.allocator import (allocate_model, proxy_sensitivity, true_mse_energy,
                                  default_noise_curve)
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, _sha256_file

H_KEY = {
    'q_proj': 'attn_in', 'k_proj': 'attn_in', 'v_proj': 'attn_in',
    'o_proj': 'o_in', 'gate_proj': 'mlp_in', 'up_proj': 'mlp_in', 'down_proj': 'down_in',
}
H_DIM = {'attn_in': None, 'o_in': None, 'mlp_in': None, 'down_in': None}
NORM_NAMES = ('input_layernorm', 'post_attention_layernorm', 'q_norm', 'k_norm')


class HFWeightStore:
    """Layer-wise bf16 reader for a HuggingFace Qwen3 safetensors snapshot."""
    def __init__(self, snapshot_dir):
        from safetensors import safe_open
        self.snap = Path(snapshot_dir)
        self.cfg = json.load(open(self.snap / 'config.json'))
        idx = json.load(open(self.snap / 'model.safetensors.index.json'))
        self.weight_map = idx['weight_map']
        self._handles = {}
        self._safe_open = safe_open

    def _handle(self, shard):
        if shard not in self._handles:
            self._handles[shard] = self._safe_open(str(self.snap / shard), framework='pt', device='cpu')
        return self._handles[shard]

    def get(self, key, device='cpu', dtype=torch.bfloat16):
        shard = self.weight_map[key]
        t = self._handle(shard).get_tensor(key)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t.to(device=device) if device != 'cpu' else t

    def close(self):
        self._handles.clear()

    def load_layer(self, L: int, device='cuda:0'):
        p = f'model.layers.{L}.'
        norms = {
            'input_layernorm': self.get(p + 'input_layernorm.weight', device, torch.bfloat16),
            'post_attention_layernorm': self.get(p + 'post_attention_layernorm.weight', device, torch.bfloat16),
            'q_norm': self.get(p + 'self_attn.q_norm.weight', device, torch.bfloat16),
            'k_norm': self.get(p + 'self_attn.k_norm.weight', device, torch.bfloat16),
        }
        src = {
            'q_proj': 'self_attn.q_proj.weight', 'k_proj': 'self_attn.k_proj.weight',
            'v_proj': 'self_attn.v_proj.weight', 'o_proj': 'self_attn.o_proj.weight',
            'gate_proj': 'mlp.gate_proj.weight', 'up_proj': 'mlp.up_proj.weight',
            'down_proj': 'mlp.down_proj.weight',
        }
        mats = {k: self.get(p + v, device, torch.bfloat16) for k, v in src.items()}
        return dict(norms=norms, matrices=mats)

    def load_embed(self, device='cuda:0'):
        return self.get('model.embed_tokens.weight', device, torch.bfloat16)

    def load_final_norm(self, device='cpu'):
        return self.get('model.norm.weight', device, torch.bfloat16)

    def load_lm_head(self, device='cuda:0'):
        key = 'lm_head.weight' if 'lm_head.weight' in self.weight_map else 'model.embed_tokens.weight'
        return self.get(key, device, torch.bfloat16)


def rms_norm(x, weight, eps):
    dt = x.dtype
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(eps))
    return weight * y.to(dt)


class Qwen3Ops:
    """Exact-enough Qwen3 decoder layer math for Hessians/Stage3."""
    def __init__(self, cfg_json):
        self.cfg = cfg_json
        self.hidden = int(cfg_json['hidden_size'])
        self.n_heads = int(cfg_json['num_attention_heads'])
        self.n_kv = int(cfg_json['num_key_value_heads'])
        self.head_dim = int(cfg_json['head_dim'])
        self.eps = float(cfg_json.get('rms_norm_eps', 1e-6))
        self.theta = float(cfg_json.get('rope_theta', 1000000.0))
        self.groups = self.n_heads // self.n_kv
        self.scale = self.head_dim ** -0.5
        self.inv_freq = 1.0 / (self.theta ** (torch.arange(0, self.head_dim, 2,
                                                            dtype=torch.float32) / self.head_dim))

    def rope_cache(self, T, device, dtype):
        pos = torch.arange(T, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]

    @staticmethod
    def _rotate_half(x):
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def _attend(self, h, w):
        T = h.shape[0]
        q = F.linear(h, w['q_proj']).view(T, self.n_heads, self.head_dim)
        k = F.linear(h, w['k_proj']).view(T, self.n_kv, self.head_dim)
        v = F.linear(h, w['v_proj']).view(T, self.n_kv, self.head_dim)
        q = rms_norm(q, w['q_norm'], self.eps)
        k = rms_norm(k, w['k_norm'], self.eps)
        q = q.transpose(0, 1).unsqueeze(0)          # [1,nh,T,hd]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        cos, sin = self.rope_cache(T, q.device, q.dtype)
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        out = out.squeeze(0).transpose(0, 1).reshape(T, self.n_heads * self.head_dim)
        return out

    def layer_forward_acts(self, x, w):
        """x [T,hidden] bf16 -> dict of block activations and residual output."""
        if 'matrices' in w and 'norms' in w:
            w = {**w['norms'], **w['matrices']}
        h = rms_norm(x, w['input_layernorm'], self.eps)
        o_in = self._attend(h, w)
        o = F.linear(o_in, w['o_proj'])
        x1 = x + o
        h2 = rms_norm(x1, w['post_attention_layernorm'], self.eps)
        gate = F.linear(h2, w['gate_proj'])
        up = F.linear(h2, w['up_proj'])
        act = F.silu(gate) * up
        down = F.linear(act, w['down_proj'])
        x2 = x1 + down
        return dict(attn_in=h, o_in=o_in, mlp_in=h2, down_in=act, out=x2)

    def layer_forward(self, x, w):
        return self.layer_forward_acts(x, w)['out']


# -------------------- codecs / decode / quantize --------------------
_CODECS = {}


def get_codec(block_mode: str, bpw: float, L=None, n_lut=1024, tb_mode=2, device='cuda:0', build_dir=None):
    key = (block_mode, round(float(bpw), 2), L, int(n_lut), int(tb_mode), str(device), str(build_dir))
    if key not in _CODECS:
        if block_mode == 'col256':
            _CODECS[key] = Col256Codec(float(bpw), L, n_lut=int(n_lut), device=str(device),
                                       build_dir=build_dir, tb_mode=int(tb_mode))
        elif block_mode == 'col128':
            _CODECS[key] = Col128Codec(float(bpw), L, n_lut=int(n_lut), device=str(device),
                                       build_dir=build_dir, tb_mode=int(tb_mode))
        else:
            raise ValueError(block_mode)
    return _CODECS[key]


def _col256_words_np(packed, nt, N, k, k2):
    if k2 > 0:
        return packed_to_words_frac(packed.astype(np.uint16), nt, N, k, k2)
    P = np.asarray(packed, dtype=np.uint32).reshape(nt, N // 8, 32, k)
    BP = 4 * k; mask = (1 << BP) - 1
    out_seg = np.empty((nt, N // 8, 32, 8), dtype=np.uint64)
    for c in range(8):
        bit = c * BP; wi = bit // 32; off = bit % 32
        val = P[..., wi].astype(np.uint64) >> np.uint64(off)
        if off > 0 and wi + 1 < k:
            val |= P[..., wi + 1].astype(np.uint64) << np.uint64(32 - off)
        out_seg[..., c] = val & np.uint64(mask)
    segs = out_seg.transpose(0, 1, 3, 2).reshape(nt, N, 32)
    words = np.zeros((nt, N, 2 * k), dtype=np.uint64)
    for lane in range(32):
        seg = segs[:, :, lane]
        bit = lane * BP; wi = bit // 64; off = bit % 64
        words[:, :, wi] |= (seg << np.uint64(off)) & np.uint64(0xFFFFFFFFFFFFFFFF)
        if off + BP > 64:
            words[:, :, wi + 1] |= seg >> np.uint64(64 - off)
    return words


@torch.no_grad()
def decode_matrix_tensors(tensors: dict, meta: dict, device='cuda:0',
                          build_dir=None, out_dtype=torch.bfloat16):
    M, N = int(meta['M']), int(meta['N'])
    k = int(meta['k']); k2 = int(meta.get('k_alt', 0) or 0); L = int(meta['L'])
    nl = int(meta['n_lut']); bpw = float(meta['bpw']); tb = int(meta.get('tb_mode', 2))
    device = torch.device(device)
    packed = tensors['packed']
    packed_np = packed.detach().cpu().numpy()
    if meta['block_mode'] == 'col256':
        nt = M // 256
        words = _col256_words_np(packed_np, nt, N, k, k2)
        NW = words.shape[-1]
        wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device, dtype=torch.int64)
        codec = get_codec('col256', bpw, L, nl, tb, device, build_dir)
        P = codec.decode_words(wflat, tb_mode=tb)
        delta = float(tensors['Delta'].float().reshape(-1)[0].item())
        V = P.reshape(nt, N, 256).permute(0, 2, 1).reshape(1, M, N) * delta
        su = tensors['su'].to(device=device, dtype=torch.float32).reshape(1, M)
        sv = tensors['sv'].to(device=device, dtype=torch.float32).reshape(1, N)
        ctx = dict(blk=int(meta['blk']), blk_out=int(meta.get('blk_out', 128)),
                   din=_det_signs(N, device), dout=_det_signs(M, device), sv=sv)
        W = decode_col256_U(V, su, ctx).to(out_dtype)
        del P, V, wflat, words
        return W[0].contiguous()
    elif meta['block_mode'] == 'col128':
        nt = M // 128
        words = packed_to_words_col128(packed_np.astype(np.uint16)[None], nt, N, k, k2)
        NW = words.shape[-1]
        wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW))).to(device=device, dtype=torch.int64)
        codec = get_codec('col128', bpw, L, nl, tb, device, build_dir)
        P = codec.decode_words(wflat, tb_mode=tb)
        delta = float(tensors['Delta'].float().reshape(-1)[0].item())
        V = P.reshape(nt, N, 128).permute(0, 2, 1).reshape(1, M, N) * delta
        su = tensors['su'].to(device=device, dtype=torch.float32).reshape(1, M)
        sv = tensors['sv'].to(device=device, dtype=torch.float32).reshape(1, N)
        ctx = dict(blk=int(meta['blk']), blk_out=int(meta.get('blk_out', 128)),
                   din=_det_signs(N, device), dout=_det_signs(M, device), sv=sv)
        W = decode_col128_U(V, su, ctx).to(out_dtype)
        del P, V, wflat, words
        return W[0].contiguous()
    else:
        raise ValueError(meta['block_mode'])


def _det_signs(n, device, seed=42):
    g = torch.Generator(device='cpu').manual_seed(seed)
    return (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(device)


@torch.no_grad()
def decode_layer_obj(obj: dict, device='cuda:0', build_dir=None, out_dtype=torch.bfloat16):
    """Decode a saved layer object -> dict(norms=..., matrices=...) on device."""
    w = {'norms': {}, 'matrices': {}}
    for k, v in obj['norms'].items():
        w['norms'][k] = v.to(device=device, dtype=torch.bfloat16)
    meta = obj['meta']['matrix_meta']
    for name in MATRIX_NAMES:
        w['matrices'][name] = decode_matrix_tensors(obj['matrices'][name], meta[name], device,
                                                    build_dir, out_dtype)
    return w


@torch.no_grad()
def quantize_one_matrix(W: torch.Tensor, H: torch.Tensor, rate: float, block_mode: str,
                        cfg: QuantConfig, build_dir=None, dedup_cache=None, matrix_id=None):
    dev = 'cuda:0'
    H = H.float().to(dev)
    H = 0.5 * (H + H.T)
    d = float(H.diagonal().mean().item())
    if d > 0:
        H = H + torch.eye(H.shape[0], device=dev, dtype=torch.float32) * (d * 1e-6)
    H = H.contiguous()
    if block_mode == 'col256':
        codec = get_codec('col256', rate, None, cfg.n_lut, cfg.tb_mode, dev, build_dir)
        r = quantize_col256_batch(W.float().unsqueeze(0), H.unsqueeze(0), bpw=float(rate),
                                  n_lut=cfg.n_lut, codec=codec, blk=None, blk_out=cfg.blk_out,
                                  mult=cfg.mult, p_bal=1.0, su_mode=cfg.su_mode,
                                  gammas=tuple(cfg.gammas), bpar=16, verbose=False,
                                  return_su_modes=None, dedup_cache=dedup_cache,
                                  matrix_id=matrix_id)
        pk_np = np.ascontiguousarray(r['packed'][0])
        assert pk_np.dtype in (np.uint16, np.uint32), pk_np.dtype
        packed = torch.from_numpy(pk_np).to(torch.uint16 if pk_np.dtype == np.uint16 else torch.uint32).contiguous()
    else:
        codec = get_codec('col128', rate, None, cfg.n_lut, cfg.tb_mode, dev, build_dir)
        r = quantize_col128_batch(W.float().unsqueeze(0), H.unsqueeze(0), bpw=float(rate),
                                  n_lut=cfg.n_lut, codec=codec, blk=None, blk_out=cfg.blk_out,
                                  mult=cfg.mult, p_bal=1.0, su_mode=cfg.su_mode,
                                  gammas=tuple(cfg.gammas), bpar=16, verbose=False,
                                  return_su_modes=None)
        packed = torch.from_numpy(np.ascontiguousarray(r['packed'][0])).to(torch.uint16).contiguous()
    st = r['stats']
    assert float(st['bit_error_max']) == 0.0, st['bit_error_max']
    assert int(packed.numel() * packed.element_size()) == int(st['packed_payload_bytes']), (block_mode, rate, packed.dtype, packed.shape, st['packed_payload_bytes'])
    su = r['su'][0].to(torch.float16).contiguous().cpu()
    sv = r['sv'][0].to(torch.float16).contiguous().cpu()
    Delta = torch.tensor([float(st['Delta'][0])], dtype=torch.float32)
    deq = r['W'][0].to(torch.bfloat16).contiguous()
    meta = dict(
        block_mode=block_mode, M=int(st['M']), N=int(st['N']), rate=float(rate), bpw=float(rate),
        k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L), n_lut=int(cfg.n_lut),
        blk=int(st['blk']), blk_out=int(cfg.blk_out), tb_mode=int(cfg.tb_mode),
        tb_wrap_steps=(int(cfg.tb_wrap_steps) if block_mode == 'col256' else 64),
        gamma_tag=str(cfg.gamma_tag), gammas=[float(g) for g in cfg.gammas],
        p4a16=bool(len(cfg.gammas) >= 4), mult=float(cfg.mult), su_mode=str(cfg.su_mode),
        bit_error_max=float(st['bit_error_max']),
        rms=float(st['rms'][0]), maxd=float(st['maxd'][0]),
        norm_ratio_h=float(st['norm_ratio_h'][0]),
        iter0_rms=float(st['iter0_rms'][0]), damp=float(st['damp'][0]),
        stored_bytes=int(st['packed_payload_bytes']) + int(st['scale_bytes']) + 4,
        packed_payload_bytes=int(st['packed_payload_bytes']),
        scale_bytes=int(st['scale_bytes']), delta_bytes=4,
        elapsed_s=st.get('elapsed_s'),
    )
    tensors = dict(packed=packed.cpu(), su=su, sv=sv, Delta=Delta)
    del r, H
    return tensors, deq, meta


# -------------------- head packing helpers --------------------
def pack_int6_rows(W, chunk=2048):
    V, H = W.shape
    assert H % 8 == 0
    ngrp = H // 8; rb = ngrp * 6
    payload = torch.empty((V, rb), dtype=torch.uint8)
    scales = torch.empty((V,), dtype=torch.float16)
    shifts = torch.arange(8, dtype=torch.int64) * 6
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        Wc = W[r0:r1].float()
        amax = Wc.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        sc = (amax / 31.0).half()
        q = torch.round(Wc / sc.float().clamp_min(1e-12)).clamp(-31, 31).to(torch.int64)
        qu = (q & 0x3F).reshape(r1 - r0, ngrp, 8)
        g = (qu * (1 << shifts)).sum(dim=-1)
        by = ((g.unsqueeze(-1) >> byte_shifts) & 0xFF).to(torch.uint8).reshape(r1 - r0, rb)
        payload[r0:r1] = by
        scales[r0:r1] = sc.squeeze(1).cpu()
    return payload, scales


def unpack_int6_rows(payload, scales, chunk=4096):
    V, rb = payload.shape
    assert rb % 6 == 0
    ngrp = rb // 6; H = ngrp * 8
    deq = torch.empty((V, H), dtype=torch.bfloat16)
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 6
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 6)
        g = (p * (1 << byte_shifts)).sum(dim=-1)
        vals = ((g.unsqueeze(-1) >> val_shifts) & 0x3F).reshape(r1 - r0, H)
        vals = torch.where(vals >= 32, vals - 64, vals)
        deq[r0:r1] = (vals.float() * scales[r0:r1].float()[:, None]).to(torch.bfloat16)
    return deq


@torch.no_grad()
def decode_head(head_obj: dict, device='cuda:0', build_dir=None, out_dtype=torch.bfloat16):
    meta = head_obj['meta']
    fmt = meta['format']
    if fmt == 'int6_row_symmetric':
        W = unpack_int6_rows(head_obj['payload'], head_obj['scales']).to(device=device, dtype=out_dtype)
        return W
    if fmt == 'int6_res1_hweighted':
        V, N = int(meta['rows']), int(meta['cols'])
        W = unpack_int6_rows(head_obj['payload'], head_obj['scales']).to(device=device, dtype=torch.float32)
        Nres = int(meta['residual_cols'])
        signs = head_obj['signs'].to(device=device)
        rscale = head_obj['rscale'].to(device=device, dtype=torch.float32)
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        for r0 in range(0, V, 4096):
            r1 = min(V, r0 + 4096)
            sg = signs[r0:r1]
            bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1 - r0, Nres).bool()
            sc = rscale[r0:r1, None]
            W[r0:r1, :Nres] += torch.where(bits, sc, -sc)
        if 'row_scale' in head_obj:
            W *= head_obj['row_scale'].to(device=device, dtype=torch.float32)[:, None]
        return W.to(out_dtype)
    if fmt == 'col128_res1_hweighted':
        # memory-safe row-chunked decode (vocab chunks aligned to 128-row tiles)
        V, N = int(meta['rows']), int(meta['cols'])
        k = int(meta['k']); k2 = int(meta.get('k_alt', 0) or 0); L = int(meta['L'])
        nl = int(meta['n_lut']); bpw = float(meta['bpw']); tb = int(meta.get('tb_mode', 2))
        blk = int(meta['blk']); blk_out = int(meta['blk_out'])
        codec = get_codec('col128', bpw, L, nl, tb, device, build_dir)
        sv = head_obj['sv'].to(device=device, dtype=torch.float32).reshape(1, N)
        delta = float(head_obj['Delta'].float().reshape(-1)[0].item())
        din = _det_signs128(N, device=device)
        dout_full = _det_signs128(V, device=device)
        packed = head_obj['packed'].cpu().numpy().astype(np.uint16)
        su_all = head_obj['su'].to(device=device, dtype=torch.float32)
        signs = head_obj['signs'].to(device=device)
        rscale = head_obj['rscale'].to(device=device, dtype=torch.float32)
        row_scale = (head_obj['row_scale'].to(device=device, dtype=torch.float32)
                     if 'row_scale' in head_obj else torch.ones(V, device=device))
        Nres = int(meta['residual_cols'])
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        Wout = torch.empty((V, N), dtype=out_dtype, device=device)
        NV = codec.NW
        CH = 16384 // 128
        nt_all = V // 128
        for tr0 in range(0, nt_all, CH):
            tr1 = min(nt_all, tr0 + CH); ntc = tr1 - tr0
            r0, r1 = tr0 * 128, tr1 * 128; C = r1 - r0
            pk_chunk = packed[tr0:tr1]
            words = packed_to_words_col128(pk_chunk[None], ntc, N, k, k2)
            wflat = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NV))).to(device=device, dtype=torch.int64)
            P = codec.decode_words(wflat, tb_mode=tb)
            Vg = P.reshape(ntc, N, 128).permute(0, 2, 1).reshape(1, C, N) * delta
            su_c = su_all[r0:r1].reshape(1, C)
            ctx = dict(blk=blk, blk_out=blk_out, din=din, dout=dout_full[r0:r1], sv=sv)
            Wc = decode_col128_U(Vg, su_c, ctx).float().reshape(C, N)
            sg = signs[r0:r1]
            bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(C, Nres).bool()
            sc = rscale[r0:r1][:, None]
            Wc[:, :Nres] += torch.where(bits, sc, -sc)
            Wc *= row_scale[r0:r1, None]
            Wout[r0:r1].copy_(Wc.to(out_dtype))
            del words, wflat, P, Vg, Wc, bits
        return Wout
    raise ValueError(fmt)


# -------------------- layer/hf helpers --------------------
def select_cal_windows(cal_tokens: np.ndarray, n_windows: int) -> List[np.ndarray]:
    arr = np.asarray(cal_tokens)
    assert arr.ndim == 3, arr.shape
    nb, nw, wl = arr.shape
    per = [n_windows // nb + (1 if b < n_windows % nb else 0) for b in range(nb)]
    out = []
    for b in range(nb):
        for w in range(min(per[b], nw)):
            out.append(np.asarray(arr[b, w], dtype=np.int64))
    return out[:n_windows]


def embed_windows(store: HFWeightStore, windows: List[np.ndarray], device='cuda:0'):
    emb = store.load_embed(device=device)
    X = torch.empty((len(windows), len(windows[0]), emb.shape[1]), dtype=torch.bfloat16, device=device)
    for i, ids in enumerate(windows):
        it = torch.from_numpy(ids).to(device=device, dtype=torch.long)
        X[i] = F.embedding(it, emb).to(torch.bfloat16)
    del emb
    return X


@torch.no_grad()
def _accumulate_hessians(ops: Qwen3Ops, X: torch.Tensor, w: dict, want_out=False):
    keys = ('attn_in', 'o_in', 'mlp_in', 'down_in')
    dims = {'attn_in': ops.hidden, 'o_in': ops.n_heads * ops.head_dim,
            'mlp_in': ops.hidden, 'down_in': int(ops.cfg['intermediate_size'])}
    H = {k: torch.zeros((dims[k], dims[k]), dtype=torch.float32, device=X.device) for k in keys}
    outs = []
    for i in range(X.shape[0]):
        acts = ops.layer_forward_acts(X[i], w)
        for k in keys:
            a = acts[k].float()
            H[k].addmm_(a.T, a)
        if want_out:
            outs.append(acts['out'])
        del acts
    if want_out:
        return H, torch.stack(outs, dim=0).to(torch.bfloat16)
    return H, None


def _blend_hessians(Hq: dict, Ht: dict, q=0.80, t=0.20):
    out = {}
    for k in Hq:
        H = q * Hq[k] + t * Ht[k]
        H = 0.5 * (H + H.transpose(0, 1))
        d = float(H.diagonal().mean().item())
        if d > 0:
            H = H + torch.eye(H.shape[0], device=H.device, dtype=torch.float32) * (d * 1e-6)
        out[k] = H.contiguous()
    return out


@torch.no_grad()
def capture_sensitivities(store: HFWeightStore, ops: Qwen3Ops, cal_tokens: np.ndarray,
                          cfg: QuantConfig, device='cuda:0'):
    windows = select_cal_windows(cal_tokens, cfg.hessian_windows)
    X = embed_windows(store, windows, device)
    shapes = layer_shapes(store.cfg)
    sens = {}
    for L in range(int(store.cfg['num_hidden_layers'])):
        t0 = time.time()
        w = store.load_layer(L, device)
        H, X = _accumulate_hessians(ops, X, w, want_out=True)
        rows = []
        for name in MATRIX_NAMES:
            W = w['matrices'][name].float()
            Hk = H[H_KEY[name]]
            if cfg.allocator == 'lagrangian_mse':
                # H-weighted expected per-element output MSE under isotropic WELQ error
                M_e = true_mse_energy(W, Hk)
                s = proxy_sensitivity(W, Hk)
            else:
                M_e = 0.0
                s = proxy_sensitivity(W, Hk)
            rows.append(dict(layer=L, name=name, M=int(shapes[name][0]), N=int(shapes[name][1]),
                             sensitivity=float(s), true_mse=float(M_e)))
            del W
        sens[L] = rows
        del w, H
        gc.collect(); torch.cuda.empty_cache()
        print(f'[quantizer] sensitivity L{L:02d}/36 wall {time.time()-t0:.1f}s', flush=True)
    # head Hessian from final normalized teacher hidden
    fn = store.load_final_norm(device=device)
    H_head = torch.zeros((ops.hidden, ops.hidden), dtype=torch.float32, device=device)
    for i in range(X.shape[0]):
        hn = rms_norm(X[i], fn, ops.eps).float()
        H_head.addmm_(hn.T, hn)
    H_head = 0.5 * (H_head + H_head.transpose(0, 1))
    d = float(H_head.diagonal().mean().item())
    H_head = H_head + torch.eye(H_head.shape[0], device=device, dtype=torch.float32) * (d * 1e-6)
    del X, fn
    gc.collect(); torch.cuda.empty_cache()
    return sens, H_head.contiguous()


@torch.no_grad()
def build_non_layer(store: HFWeightStore, out_dir: Path, device='cuda:0'):
    emb = store.load_embed(device='cpu').contiguous()
    fn = store.load_final_norm(device='cpu').contiguous()
    obj = dict(embed_tokens=emb, final_norm=fn,
               meta=dict(vocab=int(emb.shape[0]), hidden=int(emb.shape[1]),
                         embed_bytes=int(emb.numel() * 2), final_norm_bytes=int(fn.numel() * 2)))
    tmp = out_dir / '.non_layer.safetensors.tmp'; dst = out_dir / 'non_layer.safetensors'
    save_struct_safetensors(tmp, obj, metadata={'model_family': 'qwen3_dense'})
    os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    assert torch.equal(got['embed_tokens'].view(torch.uint8), emb.view(torch.uint8))
    assert torch.equal(got['final_norm'].view(torch.uint8), fn.view(torch.uint8))
    del got, obj, emb, fn
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst))


@torch.no_grad()
def _quantize_head_col128_chunked(W_cpu: torch.Tensor, H_head: torch.Tensor, cfg: QuantConfig,
                                  device='cuda:0', build_dir=None, chunk_rows: int = 16384):
    """Low-memory row-chunked Col128 quantization for the large vocab lm_head base."""
    rate = float(cfg.lm_head_base_bpw)
    V, N = int(W_cpu.shape[0]), int(W_cpu.shape[1])
    assert V % 128 == 0 and N % 128 == 0
    blk = choose_blk(N); blk_out = 128
    codec = get_codec('col128', rate, None, 1024, 2, device, build_dir)
    k2 = int(codec.k1); NW = codec.NW
    din = _det_signs128(N, device=device)
    dout_full = _det_signs128(V, device=device)
    Hf = H_head.to(device=device, dtype=torch.float32)
    Hf = Hf + torch.eye(N, device=device, dtype=torch.float32) * (float(Hf.diagonal().mean()) * 1e-6)

    def rot_W_chunk(s0, s1):
        Wc = W_cpu[s0:s1].to(device=device, dtype=torch.float32)
        y = Wc * dout_full[s0:s1, None] * din[None, :]
        y = _had_cols128(y.unsqueeze(0), blk)[0]
        y = _had_rows128(y.unsqueeze(0), blk_out)[0]
        return y

    sum_sq = torch.zeros(N, dtype=torch.float32, device=device)
    for s0 in range(0, V, chunk_rows):
        s1 = min(V, s0 + chunk_rows)
        y = rot_W_chunk(s0, s1)
        su0 = (y.square().mean(-1).sqrt() / CRMS128).clamp_min(1e-6).half().float()
        U1 = y / su0[:, None]
        sum_sq += U1.square().sum(0)
        del y, U1, su0
    sv = ((sum_sq / float(V)).sqrt() / CRMS128).clamp_min(1e-4).half().float()[None, :]  # [1,N]
    X = Hf[None] * din[None, None, :]
    X = _had_cols128(X, blk)
    X = X * sv[:, None, :]
    X = X * din[None, :, None]
    X = _had_rows128(X, blk)
    X = X * sv[:, :, None]
    H_rot = X.contiguous()
    mrms_diag = sv.square()  # [1,N]
    hs = H_rot.diagonal(dim1=-2, dim2=-1).mean(-1) / mrms_diag.mean(-1).clamp_min(1e-12)

    def make_ctx(s0, s1):
        C = s1 - s0
        Wc = W_cpu[s0:s1].to(device=device, dtype=torch.float32)
        W3 = Wc[None]
        y = rot_W_chunk(s0, s1)
        y3 = y[None]
        su0 = (y3.square().mean(-1).sqrt() / CRMS128).clamp_min(1e-6).half().float()  # [1,C]
        U1 = y3 / su0[:, :, None]
        U2 = U1 / sv[:, None, :]
        su2 = (U2.square().mean(-1).sqrt() / CRMS128).clamp_min(1e-6)
        su = (su0 * su2).half().float()
        W_rot = y3 / sv[:, None, :]
        su_eff = (su * CRMS128 * PROD8_128 * cfg.mult).half().float()
        U = W_rot / su_eff[:, :, None]
        ctx = dict(E=1, M=C, N=N, blk=blk, blk_out=blk_out, din=din,
                   dout=dout_full[s0:s1], sv=sv, Wf=W3, H_rot=H_rot,
                   mrms_diag=mrms_diag, hs=hs, su_eff=su_eff, U=U, W_rot=W_rot, su=su)
        del Wc, y, y3, su0, U1, U2, su2
        return ctx, W3

    ctx0, _ = make_ctx(0, min(chunk_rows, V))
    Delta = select_delta_batch(codec, ctx0['U']).detach().contiguous()  # [1]
    del ctx0; torch.cuda.empty_cache()
    Nres = min(int(cfg.lm_head_residual_cols), N); assert Nres % 8 == 0
    nbytes = Nres // 8
    signs_cpu = torch.empty((V, nbytes), dtype=torch.uint8)
    rscale_cpu = torch.empty((V,), dtype=torch.float16)
    su_cpu = torch.empty((V,), dtype=torch.float16)
    packed_chunks = []
    base_mse = 0.0; res_mse = 0.0; rms_list = []; bit_max = 0.0
    for c0 in range(0, V, chunk_rows):
        c1 = min(V, c0 + chunk_rows); C = c1 - c0
        ctx, W3 = make_ctx(c0, c1)
        idxN = torch.arange(N, device=device)
        chosen = None
        for dtry in (0.20, 0.38, 0.50):
            H_it = H_rot.clone()
            H_it[:, idxN, idxN] = H_it[:, idxN, idxN] + dtry * hs[:, None] * mrms_diag
            V0 = iter0_ldlq_batch(codec, ctx['U'], H_it, Delta, ctx['su_eff'], bsub=64)
            it_rms = _rms_rel128(decode_col128_U(V0, ctx['su_eff'], ctx), W3)
            if bool((it_rms <= 0.328).all()) or dtry == 0.50:
                chosen = V0; iter0_rms = it_rms; break
            del H_it, V0
        V0 = chosen
        rlim = torch.maximum(torch.full_like(iter0_rms, 0.335),
                             torch.minimum(torch.full_like(iter0_rms, 0.348), iter0_rms + 0.005))
        V2, hist, bcd_s = _bcd128(codec, ctx['U'], ctx, W3, Delta, V0, ctx['su_eff'],
                                  gammas=tuple(cfg.gammas), bpar=16, rms_limit=rlim, bsub=64)
        Q = ctx['su_eff'][:, :, None] * V2
        WH = torch.bmm(ctx['W_rot'], H_rot); QH = torch.bmm(Q, H_rot)
        exact_ratio = (WH * Q).sum(-1) / (QH * Q).sum(-1).clamp_min(1e-12)
        E_t = (WH * ctx['W_rot']).sum(-1).clamp_min(0.0)
        E_q = (QH * Q).sum(-1).clamp_min(1e-30)
        var_ratio = torch.sqrt(E_t / E_q)
        su_blend = (ctx['su_eff'] * (0.5 * exact_ratio + 0.5 * var_ratio)).half().float()
        del Q, WH, QH
        Wb = decode_col128_U(V2, su_blend, ctx)
        r_b = _rms_rel128(Wb, W3)
        su_final = torch.where((r_b <= rlim)[:, None], su_blend, ctx['su_eff'])
        del Wb
        words_list = []
        Vrec = torch.empty_like(V2)
        su2f = su_final.square()
        nt = C // 128
        Bcol = max(1, min(64, int(2.5e8 // max((C // 128) * 128 * 4, 1))))
        for j0 in range(0, N, Bcol):
            j1 = min(N, j0 + Bcol); Bc = j1 - j0
            Xt = (V2[:, :, j0:j1] / Delta[:, None, None]).reshape(1, nt, 128, Bc).permute(0, 3, 1, 2).reshape(-1, 128).contiguous()
            Wt = su2f.reshape(1, nt, 128).unsqueeze(1).expand(1, Bc, nt, 128).reshape(-1, 128).contiguous()
            P, w = codec.encode_points(Xt, Wt)
            Pgrid = P.reshape(1, Bc, nt, 128).permute(0, 2, 3, 1).reshape(1, C, Bc) * Delta[:, None, None]
            wflat = w.reshape(-1, NW)
            Pdec = codec.decode_words(wflat).reshape(1, Bc, nt, 128).permute(0, 2, 3, 1).reshape(1, C, Bc)
            Pdec_grid = Pdec * Delta[:, None, None]
            be = float((Pdec_grid - Pgrid).abs().max().item())
            bit_max = max(bit_max, be)
            assert be == 0.0, f'head chunk bit_error {be}'
            Vrec[:, :, j0:j1] = Pdec_grid
            words_list.append(w.reshape(1, Bc, nt, NW).permute(0, 2, 1, 3))
            del Xt, Wt, P, w, wflat, Pdec, Pdec_grid, Pgrid
        words_all = torch.cat(words_list, dim=2)
        w_np = words_all.reshape(nt, N, NW).cpu().numpy().astype(np.uint64)
        pk = words_to_packed_col128(w_np, nt, N, int(codec.k0), k2)[0]
        packed_chunks.append(pk)
        Wq = decode_col128_U(Vrec, su_final, ctx).to(torch.bfloat16)
        rms_now = _rms_rel128(Wq.float(), W3)
        rms_list.append(float(rms_now[0].item()))
        su_cpu[c0:c1] = su_final[0].half().cpu()
        R = W3[0] - Wq.float()[0]
        Rr = R[:, :Nres]; sgn = (Rr > 0)
        bits = sgn.to(torch.uint8).reshape(C, nbytes, 8)
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        signs_cpu[c0:c1] = (bits << shifts[None, None, :]).sum(dim=-1, dtype=torch.uint8).cpu()
        Sp = torch.zeros((C, N), dtype=torch.float32, device=device)
        Sp[:, :Nres] = torch.where(sgn, 1.0, -1.0)
        Rp = torch.zeros((C, N), dtype=torch.float32, device=device); Rp[:, :Nres] = Rr
        HRT = Hf @ Rp.T; HST = Hf @ Sp.T
        num = (Sp * HRT.T).sum(1); den = (Sp * HST.T).sum(1).clamp_min(1e-30)
        cvec = (num / den).clamp_min(1e-12).half()
        rscale_cpu[c0:c1] = cvec.cpu()
        scf = cvec.float()[:, None]
        qw = torch.where(sgn, scf, -scf)
        base_mse += float((R * R).sum().item())
        res_mse += float(((Rr - qw) ** 2).sum().item() + (R[:, Nres:] ** 2).sum().item())
        del ctx, W3, V0, V2, Vrec, words_all, Wq, R, Rr, sgn, Sp, Rp, HRT, HST, qw
        gc.collect(); torch.cuda.empty_cache()
        print(f'[head_chunk] rows {c1}/{V} rms {rms_list[-1]:.4f} bcd {bcd_s}s', flush=True)
    packed = torch.from_numpy(np.ascontiguousarray(np.concatenate(packed_chunks, axis=0))).to(torch.uint16).contiguous()
    su = su_cpu.contiguous(); signs = signs_cpu.contiguous(); rscale = rscale_cpu.contiguous()
    stat = dict(bit_error_max=float(bit_max), base_mse=float(base_mse), residual_mse=float(res_mse),
                rms=float(sum(rms_list) / len(rms_list)), Delta=Delta, blk=blk,
                mse_reduction_pct=100.0 * (1.0 - res_mse / max(base_mse, 1e-30)))
    return dict(packed=packed, su=su, sv=sv[0].half().cpu().contiguous(), Delta=Delta.cpu().float().reshape(1),
                signs=signs, rscale=rscale, stat=stat)


@torch.no_grad()
def build_lm_head(store: HFWeightStore, out_dir: Path, cfg: QuantConfig, H_head: torch.Tensor,
                  device='cuda:0', build_dir=None):
    W_cpu = store.load_lm_head(device='cpu')
    V, N = int(W_cpu.shape[0]), int(W_cpu.shape[1])
    if cfg.lm_head_format == 'int6_row_symmetric':
        payload, scales = pack_int6_rows(W_cpu)
        deq = unpack_int6_rows(payload, scales)
        obj = dict(payload=payload.contiguous(), scales=scales.contiguous(),
                   meta=dict(format='int6_row_symmetric', rows=V, cols=N,
                             payload_bytes=int(payload.numel()), scales_bytes=int(scales.numel() * 2),
                             tensor_bytes=int(payload.numel() + scales.numel() * 2),
                             bit_error_max=0.0))
        meta = obj['meta']
    elif cfg.lm_head_format == 'int6_res1_hweighted':
        payload, scales = pack_int6_rows(W_cpu)
        V0, N0 = V, N
        Nres = min(int(cfg.lm_head_residual_cols), N0)
        assert Nres % 8 == 0
        nbytes = Nres // 8
        signs = torch.empty((V0, nbytes), dtype=torch.uint8, device=device)
        rscale = torch.empty((V0,), dtype=torch.float16, device=device)
        Wq = unpack_int6_rows(payload, scales).to(device=device, dtype=torch.float32)
        H = H_head.to(device=device, dtype=torch.float32)
        H = H + torch.eye(N0, device=device, dtype=torch.float32) * (float(H.diagonal().mean()) * 1e-6)
        CH = 4096; base_mse = 0.0; res_mse = 0.0
        shifts = torch.arange(8, device=device, dtype=torch.uint8)
        for r0 in range(0, V0, CH):
            r1 = min(V0, r0 + CH); C = r1 - r0
            Wc = W_cpu[r0:r1].to(device=device, dtype=torch.float32)
            R = Wc - Wq[r0:r1]; del Wc
            Rr = R[:, :Nres]; sgn = (Rr > 0)
            bits = sgn.to(torch.uint8).reshape(C, nbytes, 8)
            signs[r0:r1] = (bits << shifts[None, None, :]).sum(dim=-1, dtype=torch.uint8)
            Sp = torch.zeros((C, N0), dtype=torch.float32, device=device)
            Sp[:, :Nres] = torch.where(sgn, 1.0, -1.0)
            Rp = torch.zeros((C, N0), dtype=torch.float32, device=device); Rp[:, :Nres] = Rr
            HRT = H @ Rp.T; HST = H @ Sp.T
            num = (Sp * HRT.T).sum(1); den = (Sp * HST.T).sum(1).clamp_min(1e-30)
            c = (num / den).clamp_min(1e-12).half()
            rscale[r0:r1] = c
            scf = c.float()[:, None]; qw = torch.where(sgn, scf, -scf)
            base_mse += float((R * R).sum().item())
            res_mse += float(((Rr - qw) ** 2).sum().item() + (R[:, Nres:] ** 2).sum().item())
            del R, Rr, sgn, bits, Sp, Rp, HRT, HST, qw
        row_scale = torch.ones((V0,), dtype=torch.float16)
        signs = signs.cpu().contiguous(); rscale = rscale.cpu().contiguous()
        tb = int(payload.numel() + scales.numel()*2 + signs.numel() + rscale.numel()*2 + row_scale.numel()*2)
        obj = dict(payload=payload.contiguous(), scales=scales.contiguous(), signs=signs,
                   rscale=rscale, row_scale=row_scale,
                   meta=dict(format='int6_res1_hweighted', rows=V0, cols=N0,
                             residual_cols=Nres, bits=6.0, effective_bpw=6.0,
                             payload_bytes=int(payload.numel()), scales_bytes=int(scales.numel()*2),
                             signs_bytes=int(signs.numel()), rscale_bytes=int(rscale.numel()*2),
                             row_scale_bytes=int(row_scale.numel()*2), tensor_bytes=tb,
                             base_mse=float(base_mse), residual_mse=float(res_mse),
                             mse_reduction_pct=100.0 * (1.0 - res_mse / max(base_mse, 1e-30)),
                             bit_error_max=0.0))
        meta = obj['meta']
        del Wq, H
    elif cfg.lm_head_format == 'col128_res1_hweighted':
        ch = _quantize_head_col128_chunked(W_cpu, H_head, cfg, device=device, build_dir=build_dir)
        st = ch['stat']; bit_max = float(st['bit_error_max']); assert bit_max == 0.0
        packed = ch['packed']; su = ch['su']; sv = ch['sv']; Delta = ch['Delta']
        signs = ch['signs']; rscale = ch['rscale']
        row_scale = torch.ones((V,), dtype=torch.float16)
        rate = float(cfg.lm_head_base_bpw); codec = get_codec('col128', rate, None, 1024, 2, device, build_dir)
        obj = dict(packed=packed, su=su, sv=sv, Delta=Delta, signs=signs, rscale=rscale,
                   row_scale=row_scale,
                   meta=dict(format='col128_res1_hweighted', block_mode='col128', rows=V, cols=N,
                             M=V, N=N, rate=rate, bpw=rate, k=int(codec.k0), k_alt=int(codec.k1),
                             L=int(codec.L), n_lut=1024, blk=int(st['blk']), blk_out=128,
                             tb_mode=2, tb_wrap_steps=64, residual_cols=min(int(cfg.lm_head_residual_cols), N),
                             base_mse=float(st['base_mse']), residual_mse=float(st['residual_mse']),
                             mse_reduction_pct=float(st['mse_reduction_pct']),
                             base_bit_error_max=float(st['bit_error_max']), rms=float(st['rms'])))
        meta = obj['meta']
        meta['packed_bytes'] = int(packed.numel() * 2)
        meta['su_bytes'] = int(su.numel() * 2); meta['sv_bytes'] = int(sv.numel() * 2)
        meta['delta_bytes'] = 4; meta['signs_bytes'] = int(signs.numel())
        meta['rscale_bytes'] = int(rscale.numel() * 2)
        meta['row_scale_bytes'] = int(row_scale.numel() * 2)
        meta['tensor_bytes'] = int(packed.numel() * 2 + su.numel() * 2 + sv.numel() * 2 + 4 +
                                   signs.numel() + rscale.numel() * 2 + row_scale.numel() * 2)
    else:
        raise ValueError(cfg.lm_head_format)
    tmp = out_dir / '.lm_head.safetensors.tmp'; dst = out_dir / 'lm_head.safetensors'
    save_struct_safetensors(tmp, obj, metadata={'model_family': 'qwen3_dense'})
    os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    for k in obj:
        if torch.is_tensor(obj[k]):
            assert torch.equal(obj[k].view(torch.uint8), got[k].view(torch.uint8)), k
    del got, obj, W_cpu
    gc.collect(); torch.cuda.empty_cache()
    return dict(file=dst.name, bytes=int(dst.stat().st_size), sha256=_sha256_file(dst), meta=meta)

def _check_resume_layer(obj, cfg):
    meta = obj.get('meta', {})
    bm = meta.get('matrix_meta', {})
    if not bm:
        return False
    anym = next(iter(bm.values()))
    return (anym.get('block_mode') == cfg.block_mode and
            str(anym.get('gamma_tag')) == str(cfg.gamma_tag) and
            anym.get('p4a16') == bool(len(cfg.gammas) >= 4))


@torch.no_grad()
def run_quantize(cfg: QuantConfig, build_dir=None, verbose=True):
    """Full production quantization run with atomic per-layer resume."""
    cfg.validate()
    if not cfg.model_dir or not cfg.output_dir or not cfg.calibration_dir:
        raise ValueError('model_dir, output_dir and calibration_dir are required')
    snapshot = Path(cfg.model_dir)
    if (snapshot / 'model.safetensors.index.json').exists():
        snap_dir = snapshot
    else:
        snaps = sorted(p for p in snapshot.iterdir() if p.is_dir()) if snapshot.exists() else []
        if snaps:
            snap_dir = snaps[-1]
        else:
            raise FileNotFoundError(f'no HF safetensors snapshot under {snapshot}')
    out_dir = Path(cfg.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    store = HFWeightStore(snap_dir)
    ops = Qwen3Ops(store.cfg)
    cal_path = Path(cfg.calibration_dir)
    if cal_path.is_dir():
        cands = sorted(cal_path.glob('*.npz'))
        if not cands:
            raise FileNotFoundError(f'no .npz calibration in {cal_path}')
        cal_path = cands[0]
    cal_tokens = np.load(cal_path)['tokens']
    shapes = layer_shapes(store.cfg)
    n_layers = int(store.cfg['num_hidden_layers'])
    mat_ceiling = exact_bpw_ceiling(shapes, cfg.target_bpw)
    norm_bytes = fixed_norm_bytes(store.cfg)
    tensor_ceiling = layer_tensor_ceiling(shapes, store.cfg, cfg.target_bpw)
    if cfg.target_bytes is not None:
        # interpret target_bytes as an exact per-layer linear-matrix byte ceiling
        mat_ceiling = int(cfg.target_bytes)
        tensor_ceiling = mat_ceiling + norm_bytes

    # detect complete existing checkpoint for fast resume/Stage3-only execution
    layer_complete = all((out_dir / f'layer_{L:02d}.safetensors').exists() for L in range(n_layers))
    core_complete = layer_complete and (out_dir / 'non_layer.safetensors').exists() and (out_dir / 'lm_head.safetensors').exists()
    need_quant = not (cfg.resume and core_complete and (out_dir / 'welq_config.json').exists())
    allocation = None; head_info = None; layer_records = []
    if need_quant:
        # ---------------- sensitivity pass + global allocation ----------------
        sens, H_head = capture_sensitivities(store, ops, cal_tokens, cfg)
        noise_curve = cfg.noise_curve or default_noise_curve()
        noise_curve = {float(k): float(v) for k, v in noise_curve.items()}
        mat_by_layer = {L: [{k: v for k, v in m.items() if k != 'layer'} for m in sens[L]] for L in range(n_layers)}
        assigned, alloc_info = allocate_model(
            mat_by_layer, {L: mat_ceiling for L in range(n_layers)},
            target_bpw=cfg.target_bpw, cold_floor_bpw=cfg.cold_floor_bpw,
            allocator=cfg.allocator, noise_curve=noise_curve, cold_frac=0.25,
            max_slack_bytes=2_000_000)
        allocation = dict(info=alloc_info, layers={str(L): assigned[L] for L in range(n_layers)},
                          matrix_ceiling_bytes=int(mat_ceiling), tensor_ceiling_bytes=int(tensor_ceiling),
                          norm_bytes=int(norm_bytes), noise_curve=noise_curve)
        (out_dir / 'allocation.json').write_text(json.dumps(allocation, indent=2, sort_keys=True))
        (out_dir / '.head_H.safetensors').unlink(missing_ok=True)
        from safetensors.torch import save_file as _st_save
        _st_save({'H_head': H_head.cpu().contiguous()}, str(out_dir / '.head_H.safetensors'))
        if verbose:
            print('[quantizer] allocation', json.dumps({k: alloc_info[k] for k in
                  ('allocator','total_bytes','total_ceiling','total_slack','max_layer_slack',
                   'all_layer_ceilings_ok','all_slack_le_2mb')}, sort_keys=True), flush=True)
        # ---------------- sequential quantization pass ----------------
        windows = select_cal_windows(cal_tokens, cfg.hessian_windows)
        X_t = embed_windows(store, windows, device='cuda:0')
        X_q = X_t.clone()
        keys = ('attn_in', 'o_in', 'mlp_in', 'down_in')
        for L in range(n_layers):
            tL = time.time()
            layer_path = out_dir / f'layer_{L:02d}.safetensors'
            w_bf = store.load_layer(L, 'cuda:0')
            if cfg.resume and layer_path.exists():
                obj = load_struct_safetensors(layer_path)
                if _check_resume_layer(obj, cfg):
                    # propagate X_t through teacher and X_q through decoded saved weights
                    Xt_new = []
                    for i in range(X_t.shape[0]):
                        Xt_new.append(ops.layer_forward(X_t[i], w_bf))
                    X_t = torch.stack(Xt_new, dim=0).to(torch.bfloat16)
                    del Xt_new
                    wq = decode_layer_obj(obj, 'cuda:0', build_dir)
                    Xq_new = []
                    for i in range(X_q.shape[0]):
                        Xq_new.append(ops.layer_forward(X_q[i], wq))
                    X_q = torch.stack(Xq_new, dim=0).to(torch.bfloat16)
                    meta = obj['meta']; layer_records.append(meta)
                    print(f'[quantizer] L{L:02d} resumed ({layer_path.name}) wall {time.time()-tL:.1f}s', flush=True)
                    del obj, wq, w_bf, Xt_new, Xq_new
                    gc.collect(); torch.cuda.empty_cache()
                    continue
            # H_t and teacher next hidden; H_q from propagated hidden
            H_t, X_t_next = _accumulate_hessians(ops, X_t, w_bf, want_out=True)
            H_q, _ = _accumulate_hessians(ops, X_q, w_bf, want_out=False)
            H_seq = _blend_hessians(H_q, H_t, cfg.h_seq_q, cfg.h_seq_t)
            del H_t, H_q
            alloc_l = {m['name']: m for m in assigned[L]}
            mats_obj = {}; mats_meta = {}; deq_gpu = {}
            bit_max = 0.0; layer_matrix_bytes = 0
            for name in MATRIX_NAMES:
                rate = float(alloc_l[name]['rate'])
                Huse = H_seq[H_KEY[name]]
                tensors, deq, meta = quantize_one_matrix(w_bf['matrices'][name], Huse, rate,
                                                         cfg.block_mode, cfg, build_dir=build_dir)
                mats_obj[name] = tensors; mats_meta[name] = meta
                deq_gpu[name] = deq.to('cuda:0', dtype=torch.bfloat16)
                bit_max = max(bit_max, float(meta['bit_error_max']))
                layer_matrix_bytes += int(meta['stored_bytes'])
                print(f'[quantizer] L{L:02d} {name:10s} rate {rate:.2f} bytes {meta["stored_bytes"]} '
                      f'rms {meta["rms"]:.4f} wall {time.time()-tL:.1f}s', flush=True)
                del tensors, deq, Huse
            norms_obj = {k: w_bf['norms'][k].to('cpu', dtype=torch.bfloat16).contiguous() for k in NORM_NAMES}
            norms_bytes_actual = sum(int(v.numel() * v.element_size()) for v in norms_obj.values())
            assert norms_bytes_actual == norm_bytes, (norms_bytes_actual, norm_bytes)
            assert layer_matrix_bytes <= mat_ceiling, (L, layer_matrix_bytes, mat_ceiling)
            actual_mat_tensor_bytes = 0
            for _name in MATRIX_NAMES:
                actual_mat_tensor_bytes += sum(int(mats_obj[_name][kk].numel() * mats_obj[_name][kk].element_size()) for kk in ('packed', 'su', 'sv', 'Delta'))
            assert actual_mat_tensor_bytes == layer_matrix_bytes, (L, actual_mat_tensor_bytes, layer_matrix_bytes)
            slack = mat_ceiling - layer_matrix_bytes
            assert slack <= 2_000_000, (L, slack)
            layer_meta = dict(
                layer=int(L), layer_type='qwen3_dense', recipe_tag=cfg.gamma_tag,
                gamma_tag=cfg.gamma_tag, gammas=[float(g) for g in cfg.gammas],
                mult=float(cfg.mult), su_mode=str(cfg.su_mode), tb_mode=int(cfg.tb_mode),
                tb_wrap_steps=int(cfg.tb_wrap_steps), h_seq_q=float(cfg.h_seq_q),
                h_seq_t=float(cfg.h_seq_t), target_bpw=float(cfg.target_bpw),
                matrix_ceiling_bytes=int(mat_ceiling), layer_matrix_bytes=int(layer_matrix_bytes),
                slack_bytes=int(slack), norm_bytes=int(norm_bytes),
                layer_tensor_bytes=int(layer_matrix_bytes + norms_bytes_actual),
                layer_tensor_ceiling_bytes=int(tensor_ceiling), bit_error_max=float(bit_max),
                rates={name: float(mats_meta[name]['bpw']) for name in MATRIX_NAMES},
                matrix_meta=mats_meta,
                rms={name: float(mats_meta[name]['rms']) for name in MATRIX_NAMES},
                maxd={name: float(mats_meta[name]['maxd']) for name in MATRIX_NAMES},
                norm_ratio_h={name: float(mats_meta[name]['norm_ratio_h']) for name in MATRIX_NAMES},
                wall_s=round(time.time() - tL, 1),
            )
            obj = dict(norms=norms_obj, matrices=mats_obj, meta=layer_meta)
            tmp = out_dir / f'.layer_{L:02d}.safetensors.tmp'
            dst = out_dir / f'layer_{L:02d}.safetensors'
            save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'qwen3_dense'})
            os.replace(tmp, dst)
            # reload strict bit-exactness on the written file
            got = load_struct_safetensors(dst)
            assert torch.equal(got['norms']['input_layernorm'].view(torch.uint8),
                               obj['norms']['input_layernorm'].view(torch.uint8))
            for name in MATRIX_NAMES:
                for kk in ('packed', 'su', 'sv', 'Delta'):
                    assert torch.equal(got['matrices'][name][kk].view(torch.uint8),
                                       obj['matrices'][name][kk].view(torch.uint8)), (L, name, kk)
            del got, obj
            # update teacher hidden and quantized hidden
            X_t = X_t_next
            wq = dict(norms=w_bf['norms'], matrices=deq_gpu)
            Xq_new = []
            for i in range(X_q.shape[0]):
                Xq_new.append(ops.layer_forward(X_q[i], wq))
            X_q = torch.stack(Xq_new, dim=0).to(torch.bfloat16)
            (out_dir / 'progress.json').write_text(json.dumps(dict(done_layer=L, n_layers=n_layers,
                                                                    ts=time.time())))
            layer_records.append(layer_meta)
            del w_bf, H_seq, deq_gpu, mats_obj, norms_obj, wq, Xq_new, X_t_next
            gc.collect(); torch.cuda.empty_cache()
            print(f'[quantizer] L{L:02d} DONE bytes {layer_matrix_bytes}/{mat_ceiling} slack {slack} '
                  f'wall {time.time()-tL:.1f}s', flush=True)
        # ---------------- final head & non-layer ----------------
        del X_t, X_q
        gc.collect(); torch.cuda.empty_cache()
        from safetensors.torch import load_file as _st_load
        H_head = _st_load(str(out_dir / '.head_H.safetensors'), device='cpu')['H_head']
        nl_info = build_non_layer(store, out_dir, 'cuda:0')
        head_info_full = build_lm_head(store, out_dir, cfg, H_head, 'cuda:0', build_dir=build_dir)
        head_info = head_info_full['meta']
        (out_dir / '.head_H.safetensors').unlink(missing_ok=True)
        # layer records from saved meta
        layer_records = [load_struct_safetensors(out_dir / f'layer_{L:02d}.safetensors')['meta']
                         for L in range(n_layers)]
        del H_head
    else:
        # complete resume path: load persisted metadata
        allocation = json.load(open(out_dir / 'allocation.json'))
        layer_records = [load_struct_safetensors(out_dir / f'layer_{L:02d}.safetensors')['meta']
                         for L in range(n_layers)]
        nl_obj = load_struct_safetensors(out_dir / 'non_layer.safetensors')
        head_obj = load_struct_safetensors(out_dir / 'lm_head.safetensors')
        head_info = head_obj['meta']
        nl_info = dict(file='non_layer.safetensors', bytes=int((out_dir / 'non_layer.safetensors').stat().st_size))
        del nl_obj, head_obj

    # ---------------- config / integrity / Stage3 ----------------
    layer_bytes = [int(r['layer_matrix_bytes']) for r in layer_records]
    layer_tensor_bytes = [int(r['layer_tensor_bytes']) for r in layer_records]
    assert all(b <= int(r['matrix_ceiling_bytes']) for r, b in zip(layer_records, layer_bytes))
    assert all(int(r['matrix_ceiling_bytes']) - b <= 2_000_000 for r, b in zip(layer_records, layer_bytes))
    assert all(float(r['bit_error_max']) == 0.0 for r in layer_records)
    # stage3 (optional)
    stage3_info = None
    if cfg.scale_tune_steps > 0 or cfg.tail_polish_steps > 0:
        from welq.quant import scale_tune
        cp = out_dir / 'welq_config.json'
        if not cp.exists():
            prov = dict(kind='welq_qwen3_dense_v2', format_version=2, model_family='qwen3_dense',
                        mode=cfg.mode, config=store.cfg, layers=n_layers, stage3=None)
            cp.write_text(json.dumps(prov, indent=2, sort_keys=True, default=str))
        stage3_info = scale_tune.run_stage3(cfg, out_dir, snap_dir, cal_path, build_dir=build_dir,
                                            verbose=verbose)
        # resume tail-only refinement must preserve previously written block_scale metadata
        prev_cfg_path = out_dir / 'welq_config.json'
        if prev_cfg_path.exists():
            try:
                prev_s3 = json.loads(prev_cfg_path.read_text()).get('stage3')
                if isinstance(prev_s3, dict):
                    merged = dict(prev_s3)
                    merged.update(stage3_info)
                    stage3_info = merged
            except Exception:
                pass
    # write final config + checksums
    cfg_obj = dict(
        kind='welq_qwen3_dense_v2', format_version=2, model_family='qwen3_dense',
        mode=cfg.mode, config=store.cfg, recipe=cfg.to_dict(),
        target_bpw=float(cfg.target_bpw),
        matrix_ceiling_bytes=int(mat_ceiling), layer_tensor_ceiling_bytes=int(tensor_ceiling),
        fixed_norm_bytes=int(norm_bytes),
        layers=n_layers, layer_meta={str(i): {k: layer_records[i][k] for k in
                ('rates','layer_matrix_bytes','slack_bytes','matrix_ceiling_bytes',
                 'layer_tensor_bytes','layer_tensor_ceiling_bytes','bit_error_max')} for i in range(n_layers)},
        allocation=dict(info=allocation['info'], matrix_ceiling_bytes=allocation['matrix_ceiling_bytes'],
                        tensor_ceiling_bytes=allocation['tensor_ceiling_bytes'],
                        noise_curve=allocation.get('noise_curve')),
        non_layer=nl_info, lm_head=head_info, stage3=stage3_info,
        total_layer_matrix_bytes=int(sum(layer_bytes)),
        total_layer_tensor_bytes=int(sum(layer_tensor_bytes)),
        total_layer_ceiling=int(mat_ceiling * n_layers),
        total_slack_bytes=int(mat_ceiling * n_layers - sum(layer_bytes)),
        max_layer_slack_bytes=int(max(int(r['matrix_ceiling_bytes']) - b for r, b in zip(layer_records, layer_bytes))),
        bit_error_max=0.0, zero_pickle=True,
        calibration_source_sha256=_sha256_file(cal_path),
        source_index_sha256=_sha256_file(snap_dir / 'model.safetensors.index.json'),
        tokenizer_sha256=_sha256_file(snap_dir / 'tokenizer.json') if (snap_dir / 'tokenizer.json').exists() else None,
    )
    tmp = out_dir / '.welq_config.json.tmp'; dst = out_dir / 'welq_config.json'
    tmp.write_text(json.dumps(cfg_obj, indent=2, sort_keys=True, default=str))
    os.replace(tmp, dst)
    # SHA256SUMS
    sums = []
    for p in sorted(out_dir.glob('*.safetensors')):
        sums.append(f'{_sha256_file(p)}  {p.name}')
    for name in ('welq_config.json', 'allocation.json'):
        if (out_dir / name).exists():
            sums.append(f'{_sha256_file(out_dir / name)}  {name}')
    (out_dir / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    result = dict(kind='quantize_summary144', mode=cfg.mode, output_dir=str(out_dir),
                  target_bpw=float(cfg.target_bpw),
                  matrix_ceiling_bytes=int(mat_ceiling), layer_tensor_ceiling_bytes=int(tensor_ceiling),
                  total_layer_matrix_bytes=int(sum(layer_bytes)),
                  total_layer_ceiling=int(mat_ceiling * n_layers),
                  total_slack_bytes=int(mat_ceiling * n_layers - sum(layer_bytes)),
                  max_layer_slack_bytes=int(max(int(r['matrix_ceiling_bytes']) - b
                                                for r, b in zip(layer_records, layer_bytes))),
                  all_layer_ceilings_ok=True, all_slack_le_2mb=True,
                  bit_error_max=0.0, n_layers=n_layers,
                  allocator=cfg.allocator, noise_curve=allocation.get('noise_curve'),
                  allocation_info={k: v for k, v in allocation['info'].items() if k != 'layers'},
                  rate_counts={str(r): sum(1 for rec in layer_records
                                            for x in rec['matrix_meta'].values()
                                            if abs(float(x['bpw']) - float(r)) < 1e-9)
                               for r in (2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0)},
                  lm_head=head_info, non_layer=nl_info, stage3=stage3_info,
                  config=cfg.to_dict(), wall_s=round(time.time() - t_all, 1),
                  config_sha256=_sha256_file(dst))
    (out_dir / 'quantize_result.json').write_text(json.dumps(result, indent=2, sort_keys=True, default=str))
    store.close()
    return result
