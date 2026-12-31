"""Zero-pickle 4.0-bpw WELQ storage + target INT6 lm_head adapter for additive Qwen4 DSpine2 (exp145)."""
from __future__ import annotations
import json, math, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
H = 2048


def _fwht_rows(x: torch.Tensor) -> torch.Tensor:
    """Normalized Sylvester Hadamard on last dim (matches qwen4 prewht block kernel)."""
    shp = x.shape
    N = int(shp[-1])
    y = x.reshape(-1, N).float()
    step = 1
    while step < N:
        y = y.reshape(y.shape[0], -1, 2 * step)
        a = y[..., :step]
        b = y[..., step:]
        y = torch.cat((a + b, a - b), dim=-1)
        step <<= 1
    return (y * (N ** -0.5)).reshape(shp)


class PackedLinearWeight:
    """4.0-bpw Col256 WELQ linear weight, packed on GPU, decoded on demand into BF16."""
    def __init__(self, packed=None, su=None, sv=None, delta=None, meta=None,
                 w_bf16=None, device='cuda:0', exact=False):
        self.use_fp8 = False
        self.exact = bool(exact)
        self.out_features = int(meta['M']) if meta is not None else int(w_bf16.shape[0])
        self.in_features = int(meta['N']) if meta is not None else int(w_bf16.shape[1])
        self.meta = meta
        self.device = torch.device(device)
        if exact:
            self.w_bf16 = w_bf16.to(self.device, dtype=torch.bfloat16).contiguous()
            self.packed = None; self.su = None; self.sv = None; self.Delta = None
            self._cached = self.w_bf16
        else:
            self.w_bf16 = None
            self.packed = packed.to(self.device).contiguous()
            self.su = su.to(self.device, dtype=torch.float16).contiguous()
            self.sv = sv.to(self.device, dtype=torch.float16).contiguous()
            self.Delta = delta.to(self.device, dtype=torch.float32).reshape(1).contiguous()
            self._cached = None
            self._cache_key = None
            self._cache_hits = 0
            # precompute dequantized weight once if requested via cache (runtime option)
            self.cache_decoded = False

    def decode_weight(self):
        if self.exact:
            return self.w_bf16
        if self.cache_decoded:
            if self._cached is None:
                self._cached = self._decode_packed()
            return self._cached
        return self._decode_packed()

    def _decode_packed(self):
        from welq.quant.quantizer import decode_matrix_tensors
        tensors = dict(packed=self.packed, su=self.su, sv=self.sv, Delta=self.Delta)
        return decode_matrix_tensors(tensors, self.meta, str(self.device),
                                     out_dtype=torch.bfloat16)

    def forward_packed(self, x):
        W = self.decode_weight()
        if x.dtype != W.dtype:
            x = x.to(W.dtype)
        return F.linear(x, W)


import triton
import triton.language as tl


@triton.jit
def _int6_gather_dot_kernel(
    x_ptr,          # [R, 2048] fp32 (rotated x)
    payload_ptr,    # [V, 1536] uint8 (rotated int6 rows, offset-32 encoding)
    scales_ptr,     # [V] fp16
    ids_ptr,        # [R, K] int32/int64
    out_ptr,        # [R, K] fp32
    V,
    K,
    stride_xr,
    stride_idsr,
    stride_outr,
    D: tl.constexpr = 2048,
):
    pid_r = tl.program_id(0)
    pid_k = tl.program_id(1)
    tok = tl.load(ids_ptr + pid_r * stride_idsr + pid_k).to(tl.int64)
    tok = tl.minimum(tl.maximum(tok, 0), V - 1)
    tid = tl.arange(0, 256)
    base = payload_ptr + tok * 1536 + tid * 6
    b0 = tl.load(base + 0).to(tl.int64)
    b1 = tl.load(base + 1).to(tl.int64)
    b2 = tl.load(base + 2).to(tl.int64)
    b3 = tl.load(base + 3).to(tl.int64)
    b4 = tl.load(base + 4).to(tl.int64)
    b5 = tl.load(base + 5).to(tl.int64)
    word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32) | (b5 << 40)
    sf = tl.load(scales_ptr + tok).to(tl.float32)
    acc = tl.zeros([256], dtype=tl.float32)
    for i in tl.static_range(8):
        q = ((word >> (6 * i)) & 63) - 32
        wq = (q.to(tl.float32) * sf).to(tl.bfloat16).to(tl.float32)
        xv = tl.load(x_ptr + pid_r * stride_xr + tid * 8 + i)
        acc += wq * xv
    total = tl.sum(acc, axis=0)
    tl.store(out_ptr + pid_r * stride_outr + pid_k, total)


class HeadAdapter:
    """Target lm_head adapter: BF16 weights for parity tests or Qwen4 INT6 payload for v127/v128."""
    def __init__(self, engine=None, embed=None, w_bf16=None, core_ids=None):
        self.use_fp8 = False
        self.engine = engine
        self.w_bf16 = w_bf16
        self.embed = embed
        if engine is not None:
            self.V = int(engine.V); self.Hdim = int(engine.Hdim if hasattr(engine, 'Hdim') else engine.Hdim)
            self.payload = engine.lm_payload
            self.scales = engine.lm_scales
            self.ext = engine.ext
            self.device = engine.device
        else:
            assert w_bf16 is not None
            self.V, self.Hdim = int(w_bf16.shape[0]), int(w_bf16.shape[1])
            self.payload = None; self.scales = None; self.ext = None
            self.device = w_bf16.device
        self.out_features = self.V; self.in_features = self.Hdim
        self.core_ids = core_ids
        self._core_cache = None
        self._H = None
        self._empty = torch.empty(0, dtype=torch.float32, device=self.device)
        self._empty_i = torch.empty(0, dtype=torch.int32, device=self.device)
        self._pv = torch.empty((8, 8192), dtype=torch.float32, device=self.device)
        self._pi = torch.empty((8, 8192), dtype=torch.int32, device=self.device)
        self.last_ms = None

    @torch.no_grad()
    def ensure_prepared(self):
        if self.payload is not None and self._H is None:
            H = torch.ones((1, 1), dtype=torch.float32, device=self.device)
            while H.shape[0] < self.Hdim:
                H = torch.cat((torch.cat((H, H), 1), torch.cat((H, -H), 1)), 0)
            self._H = (H * (self.Hdim ** -0.5)).contiguous()

    @torch.no_grad()
    def _rot_fp32(self, x):
        # exact normalized Sylvester FWHT on last dim via one matmul
        if self._H is None:
            self.ensure_prepared()
        xf = x.to(self.device).float()
        orig = tuple(xf.shape[:-1])
        return (xf.reshape(-1, self.Hdim) @ self._H).reshape(*orig, self.Hdim)

    @torch.no_grad()
    def _fwht(self, x):
        return _fwht_rows(x.to(self.device))

    @torch.no_grad()
    def _decode_rot_rows(self, ids):
        """Decode INT6 payload rows (in engine rotated coordinates) to BF16 (chunked)."""
        if self.payload is None:
            return self.w_bf16[ids].to(torch.bfloat16)
        ids = ids.to(self.device, dtype=torch.long).reshape(-1)
        out = torch.empty((ids.numel(), self.Hdim), dtype=torch.bfloat16, device=self.device)
        for a in range(0, ids.numel(), 1024):
            b = min(ids.numel(), a + 1024)
            ii = ids[a:b]
            p = self.payload[ii]
            p0 = p[:, 0::3].long(); p1 = p[:, 1::3].long(); p2 = p[:, 2::3].long()
            c0 = p0 & 63
            c1 = ((p0 >> 6) & 3) | ((p1 & 15) << 2)
            c2 = ((p1 >> 4) & 15) | ((p2 & 3) << 4)
            c3 = (p2 >> 2) & 63
            q = torch.stack((c0, c1, c2, c3), dim=-1).reshape(-1, self.Hdim) - 32
            sc = self.scales[ii].to(torch.float32)
            out[a:b] = (q.to(torch.float32) * sc[:, None]).to(torch.bfloat16)
            del p, p0, p1, p2, q
        return out

    @torch.no_grad()
    def rows_rot(self, ids):
        return self._decode_rot_rows(ids)

    @torch.no_grad()
    def rows_orig(self, ids):
        Wr = self._decode_rot_rows(ids)
        if self.payload is None:
            return Wr
        out = torch.empty_like(Wr)
        if self._H is None:
            self.ensure_prepared()
        for a in range(0, Wr.shape[0], 1024):
            b = min(Wr.shape[0], a + 1024)
            out[a:b] = (Wr[a:b].float() @ self._H).to(torch.bfloat16)
        return out

    @torch.no_grad()
    def full_logits(self, x):
        t0 = time.perf_counter()
        x = x.to(self.device)
        if self.w_bf16 is not None:
            out = F.linear(x.to(torch.bfloat16), self.w_bf16.to(self.device))
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            return out
        orig = tuple(x.shape[:-1])
        xf = x.reshape(-1, self.Hdim)
        # INT6 target head: rotate each row by normalized H, run engine MR kernel in <=8-row chunks
        xr = self._rot_fp32(xf).contiguous()
        R = xr.shape[0]
        out = torch.empty((R, self.V), dtype=torch.float32, device=self.device)
        ext = self.ext
        for a in range(0, R, 8):
            b = min(R, a + 8); m = b - a
            xc = xr[a:b].contiguous()
            oc = out[a:b].contiguous()
            if m == 1:
                ext.lmhead_int6_fast(self.payload, self.scales, xc[0].contiguous(), oc[0],
                                     self.V, 1024, self._pv[0], self._pi[0])
            else:
                pv = self._pv[:m].contiguous(); pi = self._pi[:m].contiguous()
                ext.lmhead_int6_mr_noargmax(self.payload, self.scales, xc, oc, pv, pi,
                                            self.V, 1024, m)
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return out.to(torch.bfloat16).reshape(*orig, self.V)

    def forward_packed(self, x):
        return self.full_logits(x)

    @torch.no_grad()
    def core_forward(self, x):
        if self.w_bf16 is not None:
            if self._core_cache is None:
                self._core_cache = self.w_bf16[self.core_ids.to(self.w_bf16.device)]
            return F.linear(x.to(torch.bfloat16), self._core_cache)
        if self._core_cache is None:
            self._core_cache = self.rows_orig(self.core_ids)  # original rows for direct x dot
        return F.linear(x.to(torch.bfloat16), self._core_cache)

    @torch.no_grad()
    def candidate_scores(self, x, ids, mask=None):
        """fp32 logits x [R,H] bf16 x candidate ids [R,K] -> [R,K] fp32."""
        R, K = ids.shape
        if self.w_bf16 is not None:
            W = self.w_bf16[ids.long().reshape(-1)].reshape(R, K, self.Hdim).float()
            xb = x.to(torch.bfloat16).float()
            sc = torch.matmul(xb[:, None, :], W.transpose(1, 2)).squeeze(1)
        else:
            # rotated-domain x dotted directly against packed INT6 payload rows
            xr = self._rot_fp32(x.to(torch.bfloat16).float()).contiguous()
            ids_c = ids.to(torch.int64).contiguous()
            if ids_c.dtype == torch.int64:
                ids_i = ids_c.to(torch.int32)
            else:
                ids_i = ids_c
            sc = torch.empty((R, K), dtype=torch.float32, device=self.device)
            _int6_gather_dot_kernel[(R, K)](xr, self.payload, self.scales, ids_i, sc,
                                           self.V, K, xr.stride(0), ids_i.stride(0),
                                           sc.stride(0), D=self.Hdim, num_warps=8)
        if mask is not None:
            sc = torch.where(mask.to(torch.bool), sc, torch.full_like(sc, -1.0e9))
        return sc.contiguous()

    @torch.no_grad()
    def candidate_scores_rot_x(self, xrot_bf, ids):
        W = self._decode_rot_rows(ids.long().reshape(-1)).reshape(ids.shape[0], ids.shape[1], self.Hdim).float()
        sc = torch.matmul(xrot_bf.float()[:, None, :], W.transpose(1, 2)).squeeze(1)
        return sc.contiguous()


class CoreHeadProxy:
    def __init__(self, head):
        self.head = head
        self.use_fp8 = False
        self.out_features = len(head.core_ids)
        self.in_features = head.Hdim

    def forward_packed(self, x):
        return self.head.core_forward(x)


# ---------------------------------------------------------------------------
# Zero-pickle packed 4.0-bpw DSpine2 draft checkpoint (exp145)
# ---------------------------------------------------------------------------
@torch.no_grad()
def load_dspine2_packed(ckpt_dir, device='cuda:0', verify_hashes=True):
    """Load packed WELQ DSpine2 draft artifact; return (cfg_dict, state_dict_cpu).

    Decodes every 4.0-bpw Col256 matrix back to BF16 and keeps exact tensors as-is.
    Payload hashes are verified against the artifact metadata (zero pickle loading).
    """
    import hashlib, json
    from pathlib import Path
    from safetensors.torch import load_file
    from welq.quant.quantizer import decode_matrix_tensors
    p = Path(ckpt_dir)
    meta = json.loads((p / 'dspine2_packed_meta.json').read_text())
    fpath = p / meta['file']
    if verify_hashes:
        h = hashlib.sha256()
        with open(fpath, 'rb') as f:
            while True:
                b = f.read(32 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        assert h.hexdigest() == meta['file_sha256'], 'packed artifact sha mismatch'
    tmap = load_file(str(fpath), device='cpu')
    dev = torch.device(device)
    sd = {}
    for k in meta['exact_keys']:
        sd[k] = tmap['e|' + k]
    for k in meta['packed_keys']:
        m = meta['packed_meta'][k]
        pk = {part: tmap['p|' + k + '|' + ('delta' if part == 'delta' else part)]
              for part in ('payload', 'su', 'sv', 'delta')}
        # decode_matrix_tensors uses 'packed' and 'Delta' names
        tens = dict(packed=pk['payload'], su=pk['su'], sv=pk['sv'], Delta=pk['delta'])
        if verify_hashes:
            for part, key in (('payload', 'packed'), ('su', 'su'), ('sv', 'sv'), ('delta', 'Delta')):
                h = hashlib.sha256()
                h.update(tens[key].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
                assert h.hexdigest() == m[part + '_sha256'], (k, part, 'hash mismatch')
        W = decode_matrix_tensors(tens, m, str(dev), out_dtype=torch.bfloat16)
        sd[k] = W.cpu()
        del W, tens, pk
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    return meta['config'], sd


# ---------------------------------------------------------------------------
# exp147: per-channel INT8 DSpine2 runtime + zero-pickle loader
# ---------------------------------------------------------------------------
_DSPINE2_INT8_EXT = None


def get_dspine2_int8_ext():
    global _DSPINE2_INT8_EXT
    if _DSPINE2_INT8_EXT is None:
        import os
        from pathlib import Path
        from torch.utils.cpp_extension import load as _cpp_load
        root = Path(__file__).resolve().parents[2]
        bd = Path(os.environ.get('WELQ_DSPINE2_INT8_BUILD',
                                 str(root / '.welq_build' / 'dspine2_int8')))
        bd.mkdir(parents=True, exist_ok=True)
        _DSPINE2_INT8_EXT = _cpp_load(
            name='dspine2_int8', sources=[str(root / 'welq/kernels/dspine2_int8.hip')],
            extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
            build_directory=str(bd), verbose=False)
    return _DSPINE2_INT8_EXT


class Int8LinearWeight:
    """Per-output-channel symmetric INT8 linear weight with fast M<=8 HIP kernel."""
    def __init__(self, q, scale, out_features, in_features):
        self.q = q.contiguous()
        self.scale = scale.to(torch.float32).contiguous()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.use_fp8 = False
        self.ext = get_dspine2_int8_ext()
        self.w_bf16 = None

    @classmethod
    def from_bf16(cls, w):
        wf = w.detach().to(torch.float32)
        M, N = int(wf.shape[0]), int(wf.shape[1])
        assert N % 128 == 0, ('int8 group128 requires N%128==0', M, N)
        NG = N // 128
        wg = wf.view(M, NG, 128)
        sc = (wg.abs().amax(dim=2) / 127.0).clamp_min(1e-12)
        q = torch.clamp(torch.round(wg / sc[:, :, None]), -127, 127).to(torch.int8)
        q = q.reshape(M, N).contiguous()
        return cls(q, sc.contiguous(), M, N)

    def slice_rows(self, r0: int, r1: int):
        return Int8LinearWeight(self.q[r0:r1].contiguous(),
                                self.scale[r0:r1].contiguous(),
                                r1 - r0, self.in_features)

    @torch.no_grad()
    def forward_packed(self, x):
        orig = tuple(x.shape)
        N = self.in_features
        Mout = self.out_features
        xf = x.reshape(-1, N).float().contiguous()
        M = int(xf.shape[0])
        out = torch.empty((M, Mout), dtype=torch.bfloat16, device=xf.device)
        if not hasattr(self, '_part'):
            self._part = {}
        if not hasattr(self, '_dummy'):
            self._dummy = torch.empty(1, dtype=torch.float32, device=xf.device)
        def run(xsub, osub, m):
            ng = N // 128
            ns = 4 if (m >= 4 and Mout < 8192 and ng >= 4) else (2 if (m >= 4 and Mout < 16384 and ng >= 2) else 1)
            if ns == 1:
                self.ext.int8_linear(self.q, self.scale, xsub, osub, self._dummy,
                                     Mout, N, m, 1)
            else:
                key = (m, ns)
                part = self._part.get(key)
                if part is None:
                    part = torch.empty((ns, m, Mout), dtype=torch.float32, device=xf.device)
                    self._part[key] = part
                self.ext.int8_linear(self.q, self.scale, xsub, osub, part,
                                     Mout, N, m, ns)
        if M <= 8:
            run(xf, out, M)
        else:
            for a in range(0, M, 8):
                b = min(M, a + 8); m = b - a
                ob = out[a:b].contiguous()
                run(xf[a:b].contiguous(), ob, m)
                out[a:b].copy_(ob)
        return out.view(*orig[:-1], Mout)


class _Int8StateDict:
    """Lazy zero-pickle mapping from packed INT8 safetensors to BF16 tensors."""
    def __init__(self, tmap, exact_keys, quant_meta):
        self.tmap = tmap
        self.exact_set = set(exact_keys)
        self.qmeta = quant_meta
        self._cache = {}

    def __contains__(self, k):
        return k in self.exact_set or k in self.qmeta

    def __getitem__(self, k):
        v = self._cache.get(k)
        if v is not None:
            return v
        if k in self.exact_set:
            v = self.tmap['e|' + k]
        else:
            q = self.tmap['q|' + k]
            sc = self.tmap['s|' + k].to(torch.float32)
            M, N = int(q.shape[0]), int(q.shape[1])
            NG = N // 128
            v = (q.float().view(M, NG, 128) * sc.view(M, NG, 1)).reshape(M, N).to(torch.bfloat16)
        self._cache[k] = v
        return v

    def get(self, k, default=None):
        return self[k] if k in self else default

    def clear(self):
        self._cache.clear()
        self.tmap = {}
        self.exact_set = set()
        self.qmeta = {}


@torch.no_grad()
def load_dspine2_int8(ckpt_dir, device='cuda:0', verify_hashes=True):
    """Load exp147 INT8 zero-pickle DSpine2 artifact -> (cfg_dict, state mapping)."""
    import hashlib, json
    from pathlib import Path
    from safetensors.torch import load_file
    p = Path(ckpt_dir)
    meta = json.loads((p / 'dspine2_int8_meta.json').read_text())
    fpath = p / meta['file']
    if verify_hashes:
        h = hashlib.sha256()
        with open(fpath, 'rb') as f:
            while True:
                b = f.read(32 * 1024 * 1024)
                if not b:
                    break
                h.update(b)
        assert h.hexdigest() == meta['file_sha256'], 'int8 artifact sha mismatch'
    tmap = load_file(str(fpath), device='cpu')
    sd = _Int8StateDict(tmap, meta['exact_keys'], meta['quant_meta'])
    return meta['config'], sd
