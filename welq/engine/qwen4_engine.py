"""Native gfx1201 HIP decode engine (exp122-126) for packed Qwen4-35B-A3B WELQ checkpoints.

All B=1 hot decode operations are native HIP kernels launched inside one full-model
hipGraphExec_t (PyTorch CUDAGraph, backed by hipGraphExec_t): embed, Engram NF4 decode,
RMSNorm, HyperConnections, GDN conv+recurrence+norm, QSA indexer/compression/selection/
Split-KV attention, router top-8, mixed-BPW Col256 Top-8 MoE, shared expert, INT6
had2048 lm_head, argmax and position update.  Host-side pre-step only computes the
current token's 16 Engram n-gram ids and gathers their 16x66B NF4 rows into a pinned
staging buffer before the single graph launch.  FP32 activations with exact float WELQ /
INT8 / INT6 / NF4 dequantization; no persistent BF16 weight unpacking.
"""
from __future__ import annotations
import os
import sys, json, math, time, gc, warnings, ctypes
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import load as _cpp_load
from welq.io.checkpoint import (is_safetensors_dir, load_struct_safetensors,
                                load_lm_head_safe, load_any_struct)

ROOT = Path(__file__).resolve().parents[2]
EOS = 248044
HIDDEN = 2048
HC = 4
HC_DIM = 8192
EPS = 1e-6
ROWS_TOTAL = 160_003_584
DFLASH_TAP_LAYERS = (19, 23, 27, 31, 35)

_EXT = None
def get_decode_ext():
    global _EXT
    if _EXT is None:
        bd = Path(os.environ.get('WELQ_Q4_DECODE_BUILD', str(ROOT / '.welq_build' / 'qwen4_decode')))
        bd.mkdir(parents=True, exist_ok=True)
        _EXT = _cpp_load(name='qwen4_decode', sources=[str(ROOT / 'welq/kernels/qwen4_decode.hip')],
                         extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
                         build_directory=str(bd), verbose=False)
    return _EXT

get_engine_ext = get_decode_ext


def _build_pair_table(mag, logn, nwords):
    """Expand the deterministic Col256 hash+sign+magnitude LUT into a direct fp16x2
    edge table for qwen4_decode.hip emit_pair (bit-identical values)."""
    np_mag = np.asarray(mag, dtype=np.float16).view(np.uint16).astype(np.uint32)
    W = np.arange(nwords, dtype=np.uint64)
    h = (W * np.uint64(0x2C1B3C6D)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    b0 = (h >> np.uint64(24)) & np.uint64(0xFF)
    b1 = (h >> np.uint64(16)) & np.uint64(0xFF)
    if logn == 7:
        m0 = b0 & np.uint64(127)
        m1 = b1 & np.uint64(127)
    else:
        m0 = ((b0 & np.uint64(127)) << np.uint64(3)) | ((h >> np.uint64(13)) & np.uint64(7))
        m1 = ((b1 & np.uint64(127)) << np.uint64(3)) | ((h >> np.uint64(10)) & np.uint64(7))
    v0 = np_mag[m0.astype(np.int64)] ^ (((b0 >> np.uint64(7)) & 1).astype(np.uint32) << np.uint32(15))
    v1 = np_mag[m1.astype(np.int64)] ^ (((b1 >> np.uint64(7)) & 1).astype(np.uint32) << np.uint32(15))
    out = (v0 | (v1 << np.uint32(16))).astype(np.uint32)
    return torch.from_numpy(np.ascontiguousarray(out.view(np.int32)).copy()).to('cuda:0')

def resolve_model_dir(ckpt_dir=None, model_dir=None):
    """Locate the local Qwen4 HF model directory (config/tokenizer/rotary) without
    hard-coded experiment paths.  Priority: explicit model_dir, WELQ_QWEN4_MODEL_DIR /
    WELQ_QWEN4_BASE env, checkpoint dir, repo/nearest-parent hf_cache snapshot, HF cache."""
    cands = []
    if model_dir:
        cands.append(Path(model_dir))
    for k in ('WELQ_QWEN4_MODEL_DIR', 'WELQ_QWEN4_BASE'):
        v = os.environ.get(k)
        if v:
            cands.append(Path(v))
    roots = []
    if ckpt_dir:
        ck = Path(ckpt_dir).resolve()
        cands.append(ck)
        roots.extend(list(ck.parents)[:6])
    roots.append(ROOT)
    seen = set()
    for root in roots:
        if root in seen:
            continue
        seen.add(root)
        for hub in (root / 'hf_cache' / 'hub', root / 'hub'):
            pat = hub / 'models--Qwen--Qwen4-35B-A3B' / 'snapshots'
            if pat.is_dir():
                for snap in sorted(pat.iterdir(), reverse=True):
                    cands.append(snap)
    hf_home = os.environ.get('HF_HOME') or os.environ.get('TRANSFORMERS_CACHE')
    if hf_home:
        pat = Path(hf_home) / 'hub' / 'models--Qwen--Qwen4-35B-A3B' / 'snapshots'
        if pat.is_dir():
            for snap in sorted(pat.iterdir(), reverse=True):
                cands.append(snap)
    for c in cands:
        try:
            if (c / 'config.json').exists():
                return c.resolve()
        except OSError:
            pass
    raise FileNotFoundError(
        'Qwen4 model directory (config.json) not found; set WELQ_QWEN4_MODEL_DIR or pass model_dir')


# legacy helper retained only for reporting/pre-step compatibility (not used in hot loop)
class EngineNgEmbedding(torch.nn.Module):
    ROWS_TOTAL = ROWS_TOTAL
    def __init__(self, ckpt_dir, device='cuda:0'):
        super().__init__()
        self.device = torch.device(device)
        self.weight = torch.zeros(1, dtype=torch.bfloat16)
        p = Path(ckpt_dir) / 'engram_had128_nf4.bin'
        self.table = np.memmap(str(p), dtype=np.uint8, mode='r', shape=(ROWS_TOTAL, 66))
        lut = Path(ckpt_dir) / 'engram_nf4_lut.bin'
        self.levels = np.frombuffer(open(lut, 'rb').read(), dtype=np.float16).astype(np.float32)
        from welq.quant.engram_codec import had128_matrix
        self.H = had128_matrix('cpu', torch.float32).numpy()
    @torch.no_grad()
    def forward(self, ngram_ids):
        ids_np = ngram_ids.detach().to('cpu', torch.int64).reshape(-1).numpy()
        rows = np.asarray(self.table[ids_np])
        n = rows.shape[0]
        idx = np.empty((n, 128), dtype=np.int64)
        idx[:, 0::2] = rows[:, :64] & 0x0F
        idx[:, 1::2] = (rows[:, :64] >> 4) & 0x0F
        sb = np.ascontiguousarray(rows[:, 64:66]).view(np.float16).reshape(n).astype(np.float32)
        y = (self.levels[idx] * sb[:, None]).astype(np.float32) @ self.H
        t = torch.from_numpy(y).to(device=self.device, dtype=torch.bfloat16)
        return t.reshape(*ngram_ids.shape, 128)


def _mem_available_bytes():
    try:
        for line in open('/proc/meminfo'):
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    except Exception:
        pass
    try:
        return int(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
    except Exception:
        return 0


def choose_engram_mode(engram_bytes, free_bytes=None, requested='auto'):
    req = str(requested or 'auto').lower()
    assert req in ('auto', 'ram', 'nvme'), req
    if req != 'auto':
        return req
    if free_bytes is None:
        free_bytes = _mem_available_bytes()
    return 'ram' if int(free_bytes) > int(engram_bytes) + 4 * 1024 * 1024 * 1024 else 'nvme'


def _try_mlock(ptr, nbytes):
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mlock.restype = ctypes.c_int
        rc = int(libc.mlock(ctypes.c_void_p(int(ptr)), ctypes.c_size_t(int(nbytes))))
        return rc == 0
    except Exception:
        return False


class _OffloadReplayGraph:
    def __init__(self, eng, skip_lm=False):
        self.eng = eng; self.skip_lm = bool(skip_lm)

    def replay(self):
        self.eng._forward_ops(skip_lm=self.skip_lm)


class Qwen4Engine:
    def __init__(self, ckpt_dir=None, device='cuda:0', max_ctx=8192, kv_dtype='fp32', verbose=True,
                 model_dir=None, vision_path=None, engram_offload='auto', engram_mlock=False,
                 offload='none', vram_budget_gb=None, ram_budget_gb=None,
                 offload_cpu_threads=0, prefill_head_alias=False, engram_direct_io=False,
                 offload_experts=None, offload_admit_margin=0.0, offload_policy=None,
                 kv_vram_fraction=1.0, qsa_indexer_dtype='fp32'):
        if ckpt_dir is None:
            ckpt_dir = os.environ.get('WELQ_CHECKPOINT')
            if not ckpt_dir:
                raise ValueError('Qwen4Engine requires ckpt_dir (or WELQ_CHECKPOINT)')
        self.ckpt_dir = Path(ckpt_dir); self.device = torch.device(device)
        self.model_dir = resolve_model_dir(self.ckpt_dir, model_dir)
        self.max_ctx = int(max_ctx)
        assert 128 <= self.max_ctx <= 1049088, 'max_ctx must be in [128, 1049088]'
        self.kv_vram_fraction = float(kv_vram_fraction)
        assert 0.01 <= self.kv_vram_fraction <= 1.0, 'kv_vram_fraction must be in (0,1]'
        self.qsa_indexer_dtype = str(qsa_indexer_dtype).lower()
        assert self.qsa_indexer_dtype in ('fp32', 'bf16', 'fp8'), self.qsa_indexer_dtype
        if self.max_ctx > 266240 and self.kv_vram_fraction >= 1.0:
            raise ValueError('max_ctx > 266240 requires --kv-vram-fraction < 1.0 (tiered KV)')
        self.kv_dtype = str(kv_dtype).lower()
        assert self.kv_dtype in ('fp32', 'bf16', 'fp8', 'int4'), self.kv_dtype
        self.kv_mode = {'fp32': 0, 'bf16': 1, 'fp8': 2, 'int4': 3}[self.kv_dtype]
        self.max_groups = self.max_ctx // 4 + 8
        self.ext = get_decode_ext()
        self.t0 = time.time(); self.verbose = verbose
        dev = self.device
        # ---- exp143 offload config / activation decision ----
        from welq.engine.offload.config import OffloadConfig
        self._offload_cfg = OffloadConfig(
            mode=str(offload or 'none').lower(), vram_budget_gb=vram_budget_gb,
            ram_budget_gb=ram_budget_gb, cpu_threads=int(offload_cpu_threads or 0),
            prefill_head_alias=bool(prefill_head_alias),
            engram_direct_io=bool(engram_direct_io),
            experts_path=offload_experts, admit_margin=float(offload_admit_margin or 0.0),
            policy=offload_policy)
        self.safe_format = is_safetensors_dir(self.ckpt_dir)
        req_mode = self._offload_cfg.mode
        offload_active = req_mode not in ('none', '')
        offload_backend = req_mode
        if req_mode == 'auto':
            budget = self._offload_cfg.budget_bytes
            if budget is None:
                offload_active = False
            else:
                est = 0
                try:
                    cm = json.load(open(self.ckpt_dir / 'checkpoint_meta.json'))
                    est = int(cm.get('gpu_text_incl_lm_head_bytes', cm.get('total_tensor_bytes', 0)))
                except Exception:
                    est = 0
                if est <= 0:
                    est = int(13.0 * 2**30)
                est_total = est + 512 * 1024 * 1024
                if est_total <= budget:
                    offload_active = False
                else:
                    offload_backend = 'hybrid'
        self._offload_active = bool(offload_active)
        self._offload_mode = offload_backend if offload_active else 'none'
        self._offload_scan = None; self._offload_store = None
        self._offload_gu_offs = []; self._offload_dn_offs = []
        self._offload_li = 0
        self._head_alias = bool(self._offload_cfg.prefill_head_alias
                                and not self._offload_active)
        self._head_bytes_total = 0
        self._embed_pin = None; self._lm_pin = None; self._lm_payload_bytes = 0
        self.offload = None
        self.head_alias_rt = None
        self._in_prefill = False
        if self._offload_active:
            from welq.engine.offload.qwen4_runtime import prescan_qwen4_layers, Qwen4OffloadStore
            if self.safe_format:
                _cfg0 = json.load(open(self.ckpt_dir / 'welq_config.json'))
                _li0 = [int(x) for x in _cfg0.get('layers') or []]
            else:
                _li0 = list(range(40))
            try:
                self._offload_scan = prescan_qwen4_layers(self.ckpt_dir, _li0)
                self._offload_store = Qwen4OffloadStore(
                    self._offload_cfg, self._offload_mode, self._offload_scan['layout'],
                    log=(lambda s: print(s, flush=True)) if verbose else None)
            except Exception as e:
                if req_mode == 'auto':
                    if verbose:
                        print(f'[offload] auto prescan unavailable ({e}); using full VRAM path', flush=True)
                    self._offload_active = False; self._offload_mode = 'none'
                    self._offload_scan = None; self._offload_store = None
                    self._head_alias = False
                else:
                    raise
        self.eps = EPS
        self.side_stream = torch.cuda.Stream() if dev.type == 'cuda' else None
        self.ev_mlp = torch.cuda.Event()
        self.ev_router = torch.cuda.Event()
        self.ev_act = torch.cuda.Event()
        self.ev_shared = torch.cuda.Event()
        # ---- global symbol / codebook tables ----
        from welq.quant.moe_quant import deterministic_signs
        from welq.codebooks.col256 import make_emit
        self.signs = {}
        for n in (512, 1024, 2048, 4096, 8192):
            self.signs[n] = deterministic_signs(n, device=dev).contiguous()
        _, l7 = make_emit(4, 10, 128)
        self.lut7 = torch.from_numpy(np.ascontiguousarray(l7).astype(np.float32).copy()).to(dev)
        _, l10 = make_emit(8, 8, 1024)
        self.lut10 = torch.from_numpy(np.ascontiguousarray(l10).astype(np.float32).copy()).to(dev)
        # ---- RoPE cos/sin table (text 1D positions, 32 freqs duplicated to 64) ----
        from transformers import AutoConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
        root_cfg = AutoConfig.from_pretrained(str(self.model_dir), trust_remote_code=True)
        cfg = root_cfg.text_config if hasattr(root_cfg, 'text_config') and root_cfg.text_config is not None else root_cfg
        inv, _scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(cfg)
        self.rope_inv_freq = inv.to(dev, dtype=torch.float32).contiguous()
        self.rope_mrope_section = tuple(cfg.rope_parameters.get('mrope_section', [11, 11, 10]))
        freqs = (torch.arange(self.max_ctx + 8, device=dev, dtype=torch.float32)[:, None]
                 * self.rope_inv_freq[None, :])
        cos32 = freqs.cos().to(torch.float32); sin32 = freqs.sin().to(torch.float32)
        self.cos_tab = torch.cat((cos32, cos32), dim=-1).contiguous()
        self.sin_tab = torch.cat((sin32, sin32), dim=-1).contiguous()
        self.image_token_id = int(getattr(root_cfg, 'image_token_id', 248056))
        vcfg = getattr(root_cfg, 'vision_config', None)
        self.vision_spatial_merge_size = int(getattr(vcfg, 'spatial_merge_size', 2))
        self.vision_path = Path(vision_path) if vision_path else None
        self.vision = None
        self.vision_error = None
        self._rope_modified = False
        self._mm_pending = None
        self._mm_info = None
        # ---- embedding, lm_head, Engram (legacy .pt dir OR zero-pickle safetensors dir) ----
        self.safe_format = is_safetensors_dir(self.ckpt_dir)
        self._non_layer_cache = None
        if self.safe_format:
            nl = load_struct_safetensors(self.ckpt_dir / 'non_layer.safetensors')
            self._non_layer_cache = nl
            embed_t = nl['embed_tokens']
            lm_meta, lm_payload, lm_scales = load_lm_head_safe(self.ckpt_dir)
            self.V = int(lm_meta['rows']); self.Hdim = int(lm_meta['cols'])
            if self._head_alias:
                from welq.engine.offload.hip_ext import PinnedArena
                emb_bytes = int(embed_t.numel() * 2)
                self._embed_pin = PinnedArena(emb_bytes)
                emb_raw = np.ascontiguousarray(embed_t.contiguous().view(torch.uint16).numpy()).view(np.uint8).reshape(-1)
                np.copyto(self._embed_pin.np, emb_raw)
                pb = int(lm_meta['payload_bytes'])
                self._lm_payload_bytes = pb
                self._lm_pin = PinnedArena(pb + int(self.V) * 2)
                pay_raw = np.ascontiguousarray(lm_payload.reshape(-1).numpy(), dtype=np.uint8)
                scl_raw = np.ascontiguousarray(lm_scales.contiguous().view(torch.uint8).numpy(), dtype=np.uint8)
                assert pay_raw.size == pb and scl_raw.size == int(self.V) * 2, (pay_raw.size, pb, scl_raw.size)
                self._lm_pin.np[:pb] = pay_raw
                self._lm_pin.np[pb:pb + int(self.V) * 2] = scl_raw
                self._head_bytes_total = emb_bytes + pb + int(self.V) * 2
                if not self._offload_active:
                    import ctypes
                    _u16 = np.ctypeslib.as_array(
                        (ctypes.c_uint16 * (emb_bytes // 2)).from_address(self._embed_pin.ptr))
                    self.embed = torch.from_numpy(_u16.reshape(-1, 2048).view(np.int16))
                else:
                    self.embed = None
                self.lm_payload = None; self.lm_scales = None
            else:
                self.embed = embed_t.view(torch.int16).to(dev).contiguous()
                self.lm_payload = lm_payload.to(dev).contiguous()
                self.lm_scales = lm_scales.to(torch.float16).to(dev).contiguous()
        else:
            emb_mm = np.memmap(str(self.ckpt_dir / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
            lm_meta = json.load(open(self.ckpt_dir / 'lm_head_meta.json'))
            self.V = int(lm_meta['rows']); self.Hdim = int(lm_meta['cols'])
            lm_path = Path(lm_meta['file']) if Path(lm_meta['file']).exists() else (self.ckpt_dir / 'lm_head_int6.bin')
            raw_mm = np.memmap(str(lm_path), dtype=np.uint8, mode='r')
            pb = int(lm_meta['payload_bytes']); so = int(lm_meta['scales_offset'])
            if self._head_alias:
                from welq.engine.offload.hip_ext import PinnedArena
                emb_bytes = int(emb_mm.nbytes)
                self._embed_pin = PinnedArena(emb_bytes)
                np.copyto(self._embed_pin.np, np.asarray(emb_mm).view(np.uint8).reshape(-1))
                self._lm_payload_bytes = pb
                self._lm_pin = PinnedArena(pb + int(self.V) * 2)
                self._lm_pin.np[:pb] = np.asarray(raw_mm[:pb]).reshape(-1)
                self._lm_pin.np[pb:pb + int(self.V) * 2] = np.asarray(raw_mm[so:so + self.V * 2]).reshape(-1)
                self._head_bytes_total = emb_bytes + pb + int(self.V) * 2
                if not self._offload_active:
                    import ctypes
                    _u16 = np.ctypeslib.as_array(
                        (ctypes.c_uint16 * (emb_bytes // 2)).from_address(self._embed_pin.ptr))
                    self.embed = torch.from_numpy(_u16.reshape(-1, 2048).view(np.int16))
                else:
                    self.embed = None
                self.lm_payload = None; self.lm_scales = None
            else:
                self.embed = torch.from_numpy(np.asarray(emb_mm).copy()).view(torch.int16).to(dev).contiguous()
                self.lm_payload = torch.from_numpy(np.asarray(raw_mm[:pb]).reshape(self.V, self.Hdim * 6 // 8).copy()).to(dev).contiguous()
                self.lm_scales = torch.from_numpy(np.asarray(raw_mm[so:so + self.V * 2]).copy()).view(torch.float16).reshape(self.V).to(dev).contiguous()
            del emb_mm, raw_mm
        self.lm_xrot = torch.empty(self.Hdim, dtype=torch.float32, device=dev)
        self.logits = torch.empty(self.V, dtype=torch.float32, device=dev)
        # WELQ-Engram-v2: v125+ has no NF4 LUT file (66B/row V2-Trellis-4bpw L5 TB_circ)
        if self.safe_format:
            ep = self.ckpt_dir / 'engram_v2.bin'
            if not ep.exists():
                ep = self.ckpt_dir / 'engram_had128_nf4.bin'
            engram_path = ep.resolve()
            self.engram_v2 = not (self.ckpt_dir / 'engram_nf4_lut.bin').exists()
        else:
            engram_path = None
            self.engram_v2 = not (self.ckpt_dir / 'engram_nf4_lut.bin').exists()
        if self.engram_v2:
            from welq.codebooks.col256 import make_emit
            from welq.quant.engram_codec_v2 import had128_np
            v2_emit, _ = make_emit(8, 5, 1024)
            pb = np.arange(256, dtype=np.int64)[:, None]
            cb = np.arange(256, dtype=np.int64)[None, :]
            Wp = (pb >> 3) | (cb << 5)
            self._v2_pair0 = v2_emit[:, 0][Wp].astype(np.float32).copy()
            self._v2_pair1 = v2_emit[:, 1][Wp].astype(np.float32).copy()
            self._v2_Hn = had128_np()
            self._v2_pair0_t = torch.from_numpy(self._v2_pair0).to(dev).contiguous()
            self._v2_pair1_t = torch.from_numpy(self._v2_pair1).to(dev).contiguous()
            self._v2_H_t = torch.from_numpy(self._v2_Hn.copy()).to(dev).contiguous()
            self.engram_levels = None; self.engram_H = None
        else:
            lut_bytes = open(self.ckpt_dir / 'engram_nf4_lut.bin', 'rb').read()
            levels = np.frombuffer(lut_bytes, dtype=np.float16).astype(np.float32)
            assert levels.shape == (16,)
            self.engram_levels = torch.from_numpy(np.ascontiguousarray(levels)).to(dev).contiguous()
            from welq.quant.engram_codec import had128_matrix
            self.engram_H = had128_matrix(dev, torch.float32).contiguous()
        if engram_path is None:
            engram_path = (self.ckpt_dir / 'engram_had128_nf4.bin').resolve()
        self.engram_path = engram_path
        # ---- fixed final mixer ----
        if self.safe_format:
            fixed = self._non_layer_cache['fixed_text']['tensors']
        else:
            raise RuntimeError('legacy pickle .pt checkpoint unsupported; use a safetensors WELQ checkpoint')
        self.fixed = {
            'norm': fixed['hc_norm.weight'].to(dev).contiguous(),
            'down': fixed['input_mix_weight_down.weight'].to(dev).contiguous(),
            'up': fixed['input_mix_weight_up.weight'].to(dev).contiguous(),
        }
        del fixed
        if self._non_layer_cache is not None:
            del self._non_layer_cache
            self._non_layer_cache = None
        # ---- layers ----
        self.layers = []
        self._has_new_rates = False
        self._rate_expert_counts = {}
        self._dummy_gk = None
        if self.qsa_indexer_dtype != 'fp32':
            self._dummy_gk = torch.zeros((1, 128), dtype=torch.float32, device=dev)
        self.tiered_kv_host = None
        self.tiered_stage = None
        self.tiered_mirror = None
        self.tiered_stats = torch.zeros(2, dtype=torch.int64, device=dev)
        if self.kv_vram_fraction < 1.0:
            from .qwen4_kv_tiered import TieredKVHost, TieredKVStage, TieredKVMirror
            if self.kv_mode == 3:
                self.tiered_mirror = TieredKVMirror(self.max_ctx, self.kv_mode, dev,
                                                    self.kv_vram_fraction)
                self.tiered_kv_host = self.tiered_mirror
                self.tiered_stage = TieredKVStage(dev)
            else:
                self.tiered_kv_host = TieredKVHost(self.max_ctx, self.kv_mode, dev)
        meta_keys = ('ple.ple_embedding.layer_multipliers', 'ple.ple_embedding.ngram_heads_offsets',
                     'ple.ple_embedding.ngram_heads_vocab_sizes')
        self.ple_meta = None
        self.n_gdn = 0; self.n_qsa = 0
        self.tb_mode = None
        if self.safe_format:
            _cfg = json.load(open(self.ckpt_dir / 'welq_config.json'))
            layer_indices = [int(x) for x in _cfg.get('layers') or []]
            assert layer_indices, 'safe checkpoint config has no layers'
        else:
            layer_indices = list(range(40))
        for L in layer_indices:
            tlay = time.time()
            if self.safe_format:
                ld = load_struct_safetensors(self.ckpt_dir / f'layer_{L:02d}.safetensors')
            else:
                raise RuntimeError('legacy pickle .pt checkpoint unsupported; use a safetensors WELQ checkpoint')
            ltb = int((ld.get('meta') or {}).get('tb_mode', 0))
            if self.tb_mode is None: self.tb_mode = ltb
            else: assert self.tb_mode == ltb, (L, self.tb_mode, ltb)
            raw = {}; welq = {}; int8 = {}; meta_cpu = {}
            for rel, e in ld['tensors'].items():
                kind = e['kind']
                if kind == 'raw':
                    if rel in meta_keys:
                        meta_cpu[rel] = e['tensor'].clone()
                    else:
                        raw[rel] = e['tensor'].to(dev).contiguous()
                elif kind == 'welq':
                    M, N = int(e['M']), int(e['N']); k = int(e['k']); Lq = int(e['L']); nl = int(e['n_lut'])
                    assert (k, Lq, nl) == (8, 8, 1024), (L, rel, k, Lq, nl)
                    packed = e['packed'].contiguous().view(torch.int32).reshape(-1).to(dev)
                    delta = float(e['Delta'].float().reshape(-1)[0])
                    su_k = (e['su'].float().reshape(-1) * delta).to(dev).contiguous()
                    sv = e['sv'].float().reshape(-1).to(dev).contiguous()
                    welq[rel] = self._dense_pack(packed, su_k, sv, M, N)
                elif kind == 'int8':
                    int8[rel] = {
                        'q': e['q'].to(torch.int8).contiguous().to(dev),
                        'scale': e['scale'].contiguous().to(dev),
                    }
                else:
                    raise ValueError((L, rel, kind))
            # expert flat buffers
            ex_fields = self._pack_experts(ld['experts'], L)
            del ld
            if self._offload_active:
                li_off = self._offload_li; self._offload_li += 1
                self._offload_store.store_layer(
                    li_off,
                    ex_fields['gu_packed_cpu'].numpy(),
                    ex_fields['dn_packed_cpu'].numpy())
                self._offload_gu_offs.append(ex_fields['gu_off_cpu'].numpy().astype(np.int64).copy())
                self._offload_dn_offs.append(ex_fields['dn_off_cpu'].numpy().astype(np.int64).copy())
                ex_fields['gu_packed_cpu'] = None; ex_fields['dn_packed_cpu'] = None
            # decode layer type from present keys
            is_gdn = 'linear_attn.in_proj_qkv.weight' in welq
            is_qsa = 'self_attn.q_proj.weight' in welq
            assert is_gdn ^ is_qsa, (L, is_gdn, is_qsa)
            hc_att = self._hc(raw, 'attn_hyper_connection')
            hc_mlp = self._hc(raw, 'mlp_hyper_connection')
            lay = dict(L=L, type='gdn' if is_gdn else 'qsa', attn_hc=hc_att, mlp_hc=hc_mlp, experts=ex_fields,
                       shared_gate=welq['mlp.shared_expert.gate_proj.weight'],
                       shared_up=welq['mlp.shared_expert.up_proj.weight'],
                       shared_down=welq['mlp.shared_expert.down_proj.weight'],
                       router_gate_w=torch.cat((raw['mlp.gate.weight'], raw['mlp.shared_expert_gate.weight']), 0).contiguous())
            lay['shared_gate']['sk'] = 8; lay['shared_up']['sk'] = 8
            if is_gdn:
                self.n_gdn += 1
                lay.update(
                    qkv=welq['linear_attn.in_proj_qkv.weight'],
                    z=welq['linear_attn.in_proj_z.weight'],
                    oproj=welq['linear_attn.out_proj.weight'],
                    conv_w=raw['linear_attn.conv1d.weight'].reshape(8192, 4).contiguous(),
                    A_log=raw['linear_attn.A_log'].contiguous(),
                    dt_bias=raw['linear_attn.dt_bias'].contiguous(),
                    norm_w=raw['linear_attn.norm.weight'].contiguous(),
                    ba_w=torch.cat((raw['linear_attn.in_proj_b.weight'], raw['linear_attn.in_proj_a.weight']), 0).contiguous(),
                    ssm_state=torch.zeros((32, 128, 128), dtype=torch.float32, device=dev),
                    conv_state=torch.zeros((3, 8192), dtype=torch.float32, device=dev),
                )
                used = {'linear_attn.conv1d.weight','linear_attn.A_log','linear_attn.dt_bias','linear_attn.norm.weight',
                        'linear_attn.in_proj_a.weight','linear_attn.in_proj_b.weight'}
            else:
                self.n_qsa += 1
                _tier_info = None
                if self.tiered_mirror is not None:
                    _hkv = self.tiered_mirror.layer_tensors(L)
                    _tier_info = _hkv
                    _kv_t = dict(kcache=_hkv['gpu_k'], vcache=_hkv['gpu_v'],
                                 kscale=_hkv['gpu_ks'], vscale=_hkv['gpu_vs'])
                elif self.tiered_kv_host is not None:
                    _hkv = self.tiered_kv_host.layer_tensors(L)
                    _kv_t = dict(kcache=_hkv['kcache'], vcache=_hkv['vcache'],
                                 kscale=_hkv['kscale'], vscale=_hkv['vscale'])
                else:
                    _kv_t = dict(
                        kcache=torch.zeros((self.max_ctx, 2, 128 if self.kv_mode == 3 else 256),
                                           dtype=torch.float32 if self.kv_mode == 0 else (torch.int16 if self.kv_mode == 1 else torch.uint8),
                                           device=dev),
                        vcache=torch.zeros((self.max_ctx, 2, 128 if self.kv_mode == 3 else 256),
                                           dtype=torch.float32 if self.kv_mode == 0 else (torch.int16 if self.kv_mode == 1 else torch.uint8),
                                           device=dev),
                        kscale=torch.zeros((self.max_ctx, 2, 8) if self.kv_mode == 3 else (self.max_ctx, 2),
                                           dtype=torch.float16, device=dev),
                        vscale=torch.zeros((self.max_ctx, 2, 8) if self.kv_mode == 3 else (self.max_ctx, 2),
                                           dtype=torch.float16, device=dev),
                    )
                lay.update(
                    q_proj=welq['self_attn.q_proj.weight'],
                    k_proj=welq['self_attn.k_proj.weight'],
                    v_proj=welq['self_attn.v_proj.weight'],
                    o_proj=welq['self_attn.o_proj.weight'],
                    idx_q=int8['self_attn.indexer.index_qk_proj.weight']['q'],
                    idx_scale=int8['self_attn.indexer.index_qk_proj.weight']['scale'],
                    q_norm_w=raw['self_attn.q_norm.weight'].contiguous(),
                    k_norm_w=raw['self_attn.k_norm.weight'].contiguous(),
                    idx_qln=raw['self_attn.indexer.q_layernorm.weight'].contiguous(),
                    idx_kln=raw['self_attn.indexer.k_layernorm.weight'].contiguous(),
                    group_keys=torch.zeros((self.max_groups, 128),
                                           dtype=(torch.bfloat16 if self.qsa_indexer_dtype == 'bf16'
                                                  else (torch.uint8 if self.qsa_indexer_dtype == 'fp8'
                                                        else torch.float32)), device=dev),
                    gscale=(torch.ones((self.max_groups,), dtype=torch.float16, device=dev)
                            if self.qsa_indexer_dtype == 'fp8' else None),
                    tail=torch.zeros((4, 128), dtype=torch.float32, device=dev),
                    **_kv_t,
                )
                if _tier_info is not None:
                    lay['tier'] = _tier_info
                lay['q_proj']['sk'] = 16
                used = {'self_attn.q_norm.weight','self_attn.k_norm.weight',
                        'self_attn.indexer.q_layernorm.weight','self_attn.indexer.k_layernorm.weight'}
            if 'ple.key_proj.weight' in raw:
                assert L == 1
                lay['has_ple'] = True
                lay.update(
                    ple_key=raw['ple.key_proj.weight'].contiguous(),
                    ple_val=raw['ple.value_proj.weight'].contiguous(),
                    ple_conv=raw['ple.conv1d.weight'].reshape(8192, 4).contiguous(),
                    ple_norm_key=raw['ple.norm_key.weight'].contiguous(),
                    ple_norm_query=raw['ple.norm_query.weight'].contiguous(),
                    ple_norm_conv=raw['ple.norm_conv.weight'].contiguous(),
                    ple_conv_state=torch.zeros((9, 8192), dtype=torch.float32, device=dev),
                )
                self.ple_meta = {
                    'mult': meta_cpu['ple.ple_embedding.layer_multipliers'].numpy().astype(np.int64),
                    'offs': meta_cpu['ple.ple_embedding.ngram_heads_offsets'].numpy().astype(np.int64),
                    'vocab': meta_cpu['ple.ple_embedding.ngram_heads_vocab_sizes'].numpy().astype(np.int64),
                }
                used |= {'ple.key_proj.weight','ple.value_proj.weight','ple.conv1d.weight','ple.norm_key.weight',
                         'ple.norm_query.weight','ple.norm_conv.weight'}
            else:
                lay['has_ple'] = False
            # sanity: all raw keys consumed
            leftovers = set(raw.keys()) - used - {
                'attn_hyper_connection.hc_norm.weight','attn_hyper_connection.input_mix_weight_down.weight',
                'attn_hyper_connection.input_mix_weight_up.weight','attn_hyper_connection.block_inject_weight.weight',
                'mlp_hyper_connection.hc_norm.weight','mlp_hyper_connection.input_mix_weight_down.weight',
                'mlp_hyper_connection.input_mix_weight_up.weight','mlp_hyper_connection.block_inject_weight.weight',
                'mlp.gate.weight','mlp.shared_expert_gate.weight'}
            # for GDN layers unused raw keys still in raw; keep dictionary alive? free
            assert not leftovers, (L, leftovers)
            self.layers.append(lay)
            del raw, welq, int8
            gc.collect()
            if verbose and (L % 8 == 7 or L == 39):
                print(f'[q4native] loaded L{L} wall {time.time()-self.t0:.1f}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)
        assert self.ple_meta is not None
        self.mr_legacy = not self._has_new_rates
        # WELQ-Engram-v2 storage backend (exp137):
        #   ram  : one contiguous anonymous host buffer (direct pointer gather, zero syscalls)
        #   nvme : os.preadv(row) on a POSIX_FADV_RANDOM fd (zero extra host RAM)
        #   auto : ram iff MemAvailable > engram_bytes + 4 GiB, else nvme.
        _engram_bytes = int(engram_path.stat().st_size)
        _req_mode = str(engram_offload or 'auto').lower()
        assert _req_mode in ('auto', 'ram', 'nvme'), _req_mode
        _avail = _mem_available_bytes()
        _threshold = _engram_bytes + 4 * 1024 * 1024 * 1024
        _mode = choose_engram_mode(_engram_bytes, _avail, _req_mode)
        self.engram_offload_requested = _req_mode
        self.engram_mode = _mode
        self.engram_mem_available_bytes = int(_avail)
        self.engram_mlock_requested = bool(engram_mlock)
        self.engram_mlocked = False
        self.engram_table = None
        self._engram_table_ptr = 0
        self._engram_fd = None
        self.engram_direct_io_requested = bool(self._offload_cfg.engram_direct_io)
        self.engram_direct = None
        self.engram_direct_fallback = None
        _t_eng = time.perf_counter()
        if _mode == 'ram':
            self.engram_table = np.empty(_engram_bytes, dtype=np.uint8)
            _tmv = memoryview(self.engram_table)
            _fd = os.open(str(engram_path), os.O_RDONLY)
            try:
                _pos = 0; _chunk = 32 * 1024 * 1024
                while _pos < _engram_bytes:
                    _n = os.preadv(_fd, [_tmv[_pos:_pos + _chunk]], _pos)
                    if _n <= 0:
                        raise IOError(f'short read of Engram table at {_pos}')
                    _pos += _n
                try:
                    os.posix_fadvise(_fd, 0, 0, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            finally:
                os.close(_fd)
                del _tmv
            self._engram_table_ptr = int(self.engram_table.ctypes.data)
            if engram_mlock:
                self.engram_mlocked = _try_mlock(self._engram_table_ptr, _engram_bytes)
        else:
            if self.engram_direct_io_requested:
                from welq.engine.offload.engram_direct import EngramDirectReader
                self.engram_direct = EngramDirectReader(
                    engram_path,
                    log=(lambda x: print(x, flush=True)) if verbose else None)
                self.engram_direct_fallback = self.engram_direct.fallback_reason
            else:
                self._engram_fd = os.open(str(engram_path), os.O_RDONLY)
                try:
                    os.posix_fadvise(self._engram_fd, 0, 0, os.POSIX_FADV_RANDOM)
                except Exception:
                    pass
        self.engram_load_s = round(time.perf_counter() - _t_eng, 4)
        self.load_s = round(time.time() - self.t0, 2)
        # ---- preallocated activation / scratch buffers ----
        def f(n, shape=None):
            return torch.empty(n if shape is None else shape, dtype=torch.float32, device=dev)
        self.h = f(8192); self.mixed = f(2048); self.inj = f(4)
        self.hc_normed = f(8192); self.hc_w = f(256); self.hc_up = f(8192)
        self.xrot_mixed = f(2048); self.xrot_out = f(4096)
        # dense outputs in ONE contiguous zeroable region (atomic split-K epilogue)
        # layout: sub(2048), qkv(8192), z(4096), q_proj(8192), k_proj(512), v_proj(512),
        #         shared_gate(512), shared_up(512), shared_down(2048)
        sizes = [2048, 8192, 4096, 8192, 512, 512, 512, 512, 2048]
        total = sum(sizes)
        self.dense_out = f(total)
        off = 0; spans = {}
        for nm, sz in zip(['sub','qkv','z','q_proj','k_proj','v_proj','shared_gate','shared_up','shared_down'], sizes):
            spans[nm] = self.dense_out[off:off+sz]; off += sz
        self.sub = spans['sub']; self.qkv_proj = spans['qkv']; self.z_proj = spans['z']
        self.q_proj = spans['q_proj']; self.k_proj = spans['k_proj']; self.v_proj = spans['v_proj']
        self.shared_gate = spans['shared_gate']; self.shared_up = spans['shared_up']; self.shared_down = spans['shared_down']
        # split-K partial buffers per dense output type (contiguous slices)
        p_sizes = {'qkv':8192*16, 'z':4096*16, 'sub':2048*16, 'q_proj':8192*16, 'k_proj':512*16,
                   'v_proj':512*16, 'shared_gate':512*16, 'shared_up':512*16, 'shared_down':2048*4}
        self.partials = f(sum(p_sizes.values()))
        self.part_views = {}; off = 0
        for nm, sz in p_sizes.items():
            self.part_views[nm] = self.partials[off:off+sz]; off += sz
        # GDN scratch
        self.qkv_conv = f(8192); self.gdn_norm = f(4096)
        # QSA scratch
        self.qbuf = f(4096); self.gatebuf = f(4096); self.qk_out = f(640); self.qidx = f(512)
        self.qsa_scores = f(self.max_groups); self.qsa_sel = torch.empty(2051, dtype=torch.int32, device=dev)
        self.qsa_pacc = f(16 * 32 * 256); self.qsa_pm = f(16 * 32); self.qsa_pl = f(16 * 32)
        self.attn_raw = f(4096)
        # PLE scratch
        self.ngram_emb = f(2048); self.ple_key_raw = f(8192); self.ple_key_n = f(8192)
        self.ple_query_n = f(8192); self.ple_value = f(2048); self.ple_gated = f(8192); self.ple_gated_n = f(8192)
        # (combined staged token+rows buffer allocated below with pinned host staging)
        # MoE scratch
        self.top8_ids = torch.empty(8, dtype=torch.int32, device=dev)
        self.top8_w = f(8)
        self.router_gate_out = f(257)
        self.router_logits = self.router_gate_out[:256]
        self.shared_gate_logit = self.router_gate_out[256:]
        self.gdn_ba = f(64)
        self.gdn_b_view = self.gdn_ba[:32]
        self.gdn_a_view = self.gdn_ba[32:]
        self.y_gu = f(8 * 1024); self.y_part = f(8 * 2048)
        self.y_gu_part = f(2 * 8 * 1024); self.xr_down = f(8 * 512)
        # exp129 Step0: shared_gate/up/down are views into dense_out (allocated above);
        # do not shadow them with dead duplicate buffers. Only xrot_act is separate.
        self.xrot_act = f(512)
        self.final_mixed = f(2048)
        # step scalar / token / ngram host staging
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self.kv_len = torch.zeros(1, dtype=torch.int32, device=dev)
        self.argmax_out = torch.zeros(1, dtype=torch.int32, device=dev)
        self.argmax_pv = torch.empty(8192, dtype=torch.float32, device=dev)
        self.argmax_pi = torch.empty(8192, dtype=torch.int32, device=dev)
        self.empty_f32 = torch.empty(0, dtype=torch.float32, device=dev)
        self.hc_npart = f(64); self.hc_injpart = f(128)
        self.hc_bar_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.hc_bar_gen = torch.zeros(1, dtype=torch.int32, device=dev)
        # Single pinned staging buffer: [4-byte token][16 x 66-byte Engram rows].
        nstage = 4 + 16 * 66
        self._stage_t = torch.zeros(nstage, dtype=torch.uint8, pin_memory=True)
        self._stage_dev = torch.empty(nstage, dtype=torch.uint8, device=dev).contiguous()
        self.ple_rows = self._stage_dev[4:].view(16, 66)
        self.ple_rows_flat = self.ple_rows.view(-1)
        self.input_tok = self._stage_dev[:4].view(torch.int32)
        self.h_tok_t = self._stage_t[:4].view(torch.int32)
        self.h_rows_t = self._stage_t[4:]
        self._stage_np = self._stage_t.numpy()
        self._tok_np = self._stage_np[:4].view(np.int32)
        self.h_tok_np = self._tok_np
        self.h_rows_np = self._stage_np[4:]
        self._rows_mv = memoryview(self.h_rows_np).cast('B')
        self._row_mvs = [self._rows_mv[i * 66:(i + 1) * 66] for i in range(16)]
        self._stage_rows_ptr = int(self.h_rows_np.ctypes.data)
        self._engram_offs_t = torch.empty(16, dtype=torch.int64)
        self._engram_offs_np = self._engram_offs_t.numpy()
        self.ngram_emb_t_t = None; self._v2_out_np = None; self._v2_rows_np = None
        if self.tb_mode is None: self.tb_mode = 0
        self._ple_mult = [int(x) & 0xFFFFFFFFFFFFFFFF for x in self.ple_meta['mult']]
        self._ple_vocab = [int(x) for x in self.ple_meta['vocab']]
        self._ple_offs = [int(x) for x in self.ple_meta['offs']]
        self.hist = [EOS, EOS]
        # exp137 DFlash2 target tap capture (disabled by default => zero decode overhead)
        self.capture_dflash_taps = False
        self.dflash_taps_prefill = None
        self.decode_taps = None
        self.last_dflash_taps = None
        # exp145 additive DSpine2 target-state capture (zero cost when disabled)
        self.capture_dspine_state = False
        self._dspine_qsa_lids = (23, 27, 31, 35, 39)
        self._dspine_gdn_lids = (34, 38)
        self._dspine_qidx_cap = {}
        self._dspine_gdn_cap = {}
        self._dspine_h_prev = None
        self._dspine_gdn_dec = {}
        self._dspine_qsa_sel_dec = {}
        self.graph = None
        self._warmed = False
        # Preload Step-2 prefill kernels + 67.2 MB (<=128 MB) dequant scratchpad now so the
        # first prefill_chunked call measures pure prefill, not one-time extension loading.
        from welq.kernels.col256_gemv import get_gemv_ext
        self._prefill_ext = get_gemv_ext(n_lut=1024)
        # exp133: 67.2 MB prefill scratch is allocated lazily by _PrefillCtx so idle
        # decode/vision-offload VRAM stays lower (freed again before vision staging).
        if hasattr(self, '_w_scratch'):
            del self._w_scratch
        if self._offload_active and self._offload_store is not None:
            from welq.engine.offload.qwen4_runtime import Qwen4Offload
            self._offload_store.finish()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            reserved = int(torch.cuda.memory_reserved())
            head_extra = int(self._head_bytes_total) if self._head_alias else 0
            base_for_budget = reserved + head_extra
            self.offload = Qwen4Offload(
                self, self._offload_cfg, self._offload_mode, self._offload_scan,
                self._offload_store, self._offload_gu_offs, self._offload_dn_offs,
                base_for_budget, self._head_bytes_total, verbose=verbose,
                log=(lambda x: print(x, flush=True)))
            self._offload_store = None
        if self._head_alias and not self._offload_active:
            from welq.engine.offload.head_alias import HeadAliasRuntime
            self.head_alias_rt = HeadAliasRuntime(self)
        self.load_s = round(time.time() - self.t0, 2)
        self.reset_state()
        if verbose:
            print(f'[q4native] ready {self.load_s}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)

    @staticmethod
    def _choose_sk(M, N):
        if M >= 4096:
            return 16
        if M >= 2048:
            return 16 if N >= 4096 else 4
        if M >= 512:
            return 16
        return 1

    def _dense_pack(self, packed, su_k, sv, M, N):
        return dict(packed=packed, su=su_k, sv=sv, M=M, N=N, sk=self._choose_sk(M, N))

    def _pack_experts(self, ex, L):
        exp_cfg = [('2.0', (4, 0, 10, 128)), ('2.5', (5, 0, 9, 1024)), ('3.0', (6, 0, 8, 1024)),
                   ('2.75', (5, 6, 10, 1024)), ('4.0', (8, 0, 8, 1024)),
                   ('3.5', (7, 0, 8, 1024)), ('2.25', (4, 5, 10, 1024))]
        allowed = [x[0] for x in exp_cfg]
        rates = sorted(ex['gateup'].keys(), key=lambda s: float(s))
        rates_dn = sorted(ex['down'].keys(), key=lambda s: float(s))
        assert rates == rates_dn, (L, rates, rates_dn)
        assert all(r in allowed for r in rates), (L, rates)
        for _r in rates:
            _rk = str(_r)
            self._rate_expert_counts[_rk] = (self._rate_expert_counts.get(_rk, 0)
                                             + len(ex['gateup'][_r]['expert_ids']))
        if any(str(r) not in ('2.0', '2.5', '3.0') for r in rates):
            self._has_new_rates = True
        def pack_dir(direction, rt, M, N, su_len, sv_len):
            rate_of = torch.full((256,), -1, dtype=torch.int8)
            offs = [0] * 256; parts = []
            su_flat = torch.empty((256, su_len), dtype=torch.float32)
            sv_flat = torch.empty((256, sv_len), dtype=torch.float32)
            cur = 0
            for r, (rate, (k0, k1, L0, nl0)) in enumerate(exp_cfg):
                if rate not in ex[direction]:
                    continue
                grp = ex[direction][rate]
                k, Lq, nl = int(grp['k']), int(grp['L']), int(grp['n_lut'])
                k2g = int(grp.get('k_alt', 0) or 0)
                assert (k, k2g, Lq, nl) == (k0, k1, L0, nl0), (L, direction, rate, k, k2g, Lq, nl)
                ids = [int(x) for x in grp['expert_ids']]
                ids_t = torch.tensor(ids, dtype=torch.long)
                rate_of[ids_t] = r
                for i, eid in enumerate(ids):
                    pk = grp['packed'][i]
                    if k1 > 0:
                        assert tuple(pk.shape) == ((M // 256), N // 8, 32, k0 + k1), (L, direction, rate, tuple(pk.shape))
                        assert pk.dtype == torch.uint16, (L, direction, rate, pk.dtype)
                    else:
                        assert tuple(pk.shape) == ((M // 256), N // 8, 32, k0), (L, direction, rate, tuple(pk.shape))
                        assert pk.dtype == torch.uint32, (L, direction, rate, pk.dtype)
                    arr = pk.reshape(-1).view(torch.int32)
                    offs[eid] = cur
                    parts.append(arr.contiguous())
                    cur += arr.numel()
                delta = grp['Delta'].float().reshape(-1)
                su_flat[ids_t] = grp['su'].float() * delta[:, None]
                sv_flat[ids_t] = grp['sv'].float()
            flat_cpu = torch.cat(parts).contiguous()
            flat = None if self._offload_active else flat_cpu.to(self.device)
            keep_cpu = bool(self._offload_active and self._offload_mode == 'hybrid')
            su_c = su_flat if keep_cpu else None
            sv_c = sv_flat if keep_cpu else None
            return (flat, flat_cpu, torch.tensor(offs, dtype=torch.int32, device=self.device),
                    su_flat.to(self.device), sv_flat.to(self.device), rate_of.to(self.device),
                    su_c, sv_c)
        gu_p, gu_pc, gu_off, gu_su, gu_sv, gu_rate, gu_suc, gu_svc = pack_dir('gateup', rates, 1024, 2048, 1024, 2048)
        dn_p, dn_pc, dn_off, dn_su, dn_sv, dn_rate, dn_suc, dn_svc = pack_dir('down', rates, 2048, 512, 2048, 512)
        assert bool((gu_rate == dn_rate).all()), (L, 'gateup/down rate partitions differ')
        d = dict(gu_packed=gu_p, gu_off=gu_off, gu_su=gu_su, gu_sv=gu_sv,
                 dn_packed=dn_p, dn_off=dn_off, dn_su=dn_su, dn_sv=dn_sv, rate_of=gu_rate,
                 gu_off_cpu=gu_off.cpu(), dn_off_cpu=dn_off.cpu(), rate_of_cpu=gu_rate.cpu())
        if self._offload_active:
            d.update(gu_packed_cpu=gu_pc, dn_packed_cpu=dn_pc,
                     gu_su_cpu=gu_suc, gu_sv_cpu=gu_svc,
                     dn_su_cpu=dn_suc, dn_sv_cpu=dn_svc)
        return d

    @staticmethod
    def _hc(raw, pfx):
        down = torch.cat((raw[pfx + '.input_mix_weight_down.weight'],
                          raw[pfx + '.block_inject_weight.weight']), 0).contiguous()
        return {
            'norm': raw[pfx + '.hc_norm.weight'].contiguous(),
            'down': down,
            'up': raw[pfx + '.input_mix_weight_up.weight'].contiguous(),
        }

    # ---------------- tiered/indexer helpers ----------------
    def _group_keys_float(self, lay, G):
        gk = lay['group_keys']
        dt = self.qsa_indexer_dtype
        if dt == 'bf16':
            return gk[:G].float()
        if dt == 'fp8':
            return gk[:G].view(torch.float8_e4m3fn).float() * lay['gscale'][:G].float().unsqueeze(1)
        return gk[:G].float()

    @torch.no_grad()
    def _store_group_keys_chunk(self, lay, g0, gk):
        dt = self.qsa_indexer_dtype
        n = gk.shape[0]
        if dt == 'bf16':
            lay['group_keys'][g0:g0 + n].copy_(gk.to(torch.bfloat16))
        elif dt == 'fp8':
            am = gk.abs().amax(dim=-1).clamp_min(1e-12)
            sc = (am / 448.0).to(torch.float16)
            q = (gk.float() / sc.float().unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            lay['group_keys'][g0:g0 + n].copy_(q.view(torch.uint8))
            lay['gscale'][g0:g0 + n].copy_(sc)
        else:
            lay['group_keys'][g0:g0 + n].copy_(gk)

    @torch.no_grad()
    def _store_group_key_from_tail(self, lay, pos_i):
        tail = lay['tail']
        mean = (tail[0] + tail[1] + tail[2] + tail[3]) * 0.25
        inv = torch.rsqrt(mean.float().pow(2).mean() + self.eps)
        kn = mean.float() * inv * (1.0 + lay['idx_kln'].float())
        gp = int(pos_i) - 3
        c = self.cos_tab[gp, :32].float()
        s = self.sin_tab[gp, :32].float()
        out = kn.clone()
        out[:32] = kn[:32] * c - kn[32:64] * s
        out[32:64] = kn[32:64] * c + kn[:32] * s
        g = int(pos_i) >> 2
        dt = self.qsa_indexer_dtype
        if dt == 'bf16':
            lay['group_keys'][g].copy_(out.to(torch.bfloat16))
        elif dt == 'fp8':
            am = out.abs().amax().clamp_min(1e-12)
            sc = (am / 448.0).to(torch.float16)
            q = (out / sc.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
            lay['group_keys'][g].copy_(q)
            lay['gscale'][g] = sc
        else:
            lay['group_keys'][g].copy_(out)

    @torch.no_grad()
    def _torch_qsa_select(self, lay, pos_vals, qidx_t, sel_out, M=1):
        Gs = [min((int(p0) + 1) >> 2, self.max_groups) for p0 in pos_vals]
        Gmax = max(Gs)
        if Gmax <= 512:
            return
        raw_gk = lay['group_keys']
        gsc = lay.get('gscale')
        q = qidx_t.float().reshape(M, 4, 128)
        dev = q.device
        # chunked group-key scoring: bounded temporary memory (<=~16 MiB at 1M ctx)
        sc = torch.empty((M, Gmax), dtype=torch.float32, device=dev)
        chunk = 16384
        dt = self.qsa_indexer_dtype
        for a in range(0, Gmax, chunk):
            b = min(Gmax, a + chunk)
            if dt == 'fp8':
                gk = raw_gk[a:b].view(torch.float8_e4m3fn).float() * gsc[a:b].float().unsqueeze(1)
            else:
                gk = raw_gk[a:b].float()
            part = torch.relu(torch.matmul(q, gk.t())).sum(dim=1) * (128.0 ** -0.5)
            sc[:, a:b].copy_(part)
            del gk, part
        tok4 = torch.arange(4, dtype=torch.int64, device=dev)
        for r in range(M):
            G = Gs[r]
            s = sc[r, :G]
            k = min(512, G)
            order = torch.argsort(s, descending=True, stable=True)[:k]
            tokens = (order[:, None] * 4 + tok4[None, :]).reshape(-1)
            n = min(2048, tokens.numel())
            if M == 1:
                sel_out[:n].copy_(tokens[:n].to(torch.int32))
                sel_out[n:2048].fill_(-1)
                tailc = (int(pos_vals[r]) + 1) & 3
                if tailc:
                    sel_out[2048:2048 + tailc] = (G * 4 + torch.arange(tailc, device=dev, dtype=torch.int32))
                    sel_out[2048 + tailc:2051].fill_(-1)
            else:
                sel_out[r, :n].copy_(tokens[:n].to(torch.int32))
                sel_out[r, n:2048].fill_(-1)
                tailc = (int(pos_vals[r]) + 1) & 3
                if tailc:
                    sel_out[r, 2048:2048 + tailc] = (G * 4 + torch.arange(tailc, device=dev, dtype=torch.int32))
                    sel_out[r, 2048 + tailc:2051].fill_(-1)

    # ---------------- state / pre-step ----------------
    def reset_state(self):
        if getattr(self, '_rope_modified', False):
            from .qwen4_vision import restore_base_rope
            restore_base_rope(self)
        self._mm_pending = None
        for lay in self.layers:
            if lay['type'] == 'gdn':
                lay['ssm_state'].zero_(); lay['conv_state'].zero_()
            else:
                if self.tiered_mirror is not None:
                    self.tiered_mirror.reset_gpu()
                elif self.tiered_kv_host is None:
                    lay['kcache'].zero_(); lay['vcache'].zero_()
                    lay['kscale'].zero_(); lay['vscale'].zero_()
                lay['group_keys'].zero_(); lay['tail'].zero_()
                if lay.get('gscale') is not None:
                    lay['gscale'].fill_(1.0)
            if lay['has_ple']:
                lay['ple_conv_state'].zero_()
        self.dense_out.zero_()
        self.hc_bar_count.zero_(); self.hc_bar_gen.zero_()
        self.pos.zero_(); self.kv_len.zero_(); self.input_tok.zero_()
        self.argmax_out.zero_(); self.logits.zero_()
        self.hist = [EOS, EOS]

    def reset_tier_stats(self):
        if getattr(self, 'tiered_stats', None) is not None:
            self.tiered_stats.zero_()

    def tier_stats(self):
        if getattr(self, 'tiered_stats', None) is None:
            return dict(total=0, misses=0, miss_pct=0.0)
        tot, miss = [int(x) for x in self.tiered_stats.detach().cpu().tolist()]
        return dict(total=tot, misses=miss, miss_pct=round(100.0 * miss / max(1, tot), 4))

    def _ngram_ids(self, token_id):
        h = self.hist
        h.append(int(token_id))
        h0, h1, h2 = h[-3], h[-2], h[-1]
        e0 = 0 if h0 == EOS else -1
        e1 = 1 if h1 == EOS else -1
        maxs = 1 - (e0 if e0 > e1 else e1)
        s0 = h2 if maxs >= 0 else EOS
        s1 = h1 if maxs >= 1 else EOS
        s2 = h0 if maxs >= 2 else EOS
        MASK = 0xFFFFFFFFFFFFFFFF
        m = self._ple_mult
        mix2 = (((s0 & MASK) * m[0]) & MASK) ^ (((s1 & MASK) * m[1]) & MASK)
        mix3 = (mix2 ^ (((s2 & MASK) * m[2]) & MASK)) & MASK
        sgn2 = mix2 - (1 << 64) if (mix2 >> 63) else mix2
        sgn3 = mix3 - (1 << 64) if (mix3 >> 63) else mix3
        v = self._ple_vocab
        o = self._ple_offs
        return [sgn2 % v[i] + o[i] for i in range(8)] + [sgn3 % v[i] + o[i] for i in range(8, 16)]

    def gather_engram_host(self, dst_np, offs_t):
        """Gather len(offs_t) 66-byte Engram rows into writable uint8 numpy dst_np[n,66].

        ram: one C++ pointer-table memcpy loop (zero syscalls).  nvme: direct os.preadv
        into the pinned destination buffer with POSIX_FADV_RANDOM (zero table RAM)."""
        n = int(offs_t.numel())
        assert dst_np.nbytes >= n * 66, (dst_np.nbytes, n)
        if self.engram_mode == 'ram':
            self.ext.gather_rows_host(self._engram_table_ptr, int(dst_np.ctypes.data), offs_t)
            return
        if getattr(self, 'engram_direct', None) is not None:
            self.engram_direct.gather_rows(dst_np, offs_t.numpy().astype(np.int64))
            return
        offs = offs_t.numpy()
        mv = memoryview(dst_np).cast('B')
        fd = self._engram_fd
        for i in range(n):
            o = int(offs[i]) * 66
            got = os.preadv(fd, [mv[i * 66:(i + 1) * 66]], o)
            if got != 66:
                raise IOError(f'short Engram preadv at row {i} offset {o}: {got}')

    def gather_engram_batch_host(self, dst_ptr, offs_t):
        """Compatibility pointer API used by batch/verify/prefill staging paths."""
        if self.engram_mode == 'ram':
            self.ext.gather_rows_batch_host(self._engram_table_ptr, int(dst_ptr), offs_t)
            return
        # Wrap caller's destination pointer in a temporary numpy view (zero copy).
        n = int(offs_t.numel())
        arr = np.ctypeslib.as_array((ctypes.c_uint8 * (n * 66)).from_address(int(dst_ptr)))
        self.gather_engram_host(arr.reshape(n, 66), offs_t)

    def pre_step(self, token_id):
        tok = int(token_id)
        h = self.hist
        h.append(tok)
        h0, h1, h2 = h[-3], h[-2], h[-1]
        e0 = 0 if h0 == EOS else -1
        e1 = 1 if h1 == EOS else -1
        maxs = 1 - (e0 if e0 > e1 else e1)
        s0 = h2 if maxs >= 0 else EOS
        s1 = h1 if maxs >= 1 else EOS
        s2 = h0 if maxs >= 2 else EOS
        MASK = 0xFFFFFFFFFFFFFFFF
        m = self._ple_mult
        mix2 = (((s0 & MASK) * m[0]) & MASK) ^ (((s1 & MASK) * m[1]) & MASK)
        mix3 = (mix2 ^ (((s2 & MASK) * m[2]) & MASK)) & MASK
        sgn2 = mix2 - (1 << 64) if (mix2 >> 63) else mix2
        sgn3 = mix3 - (1 << 64) if (mix3 >> 63) else mix3
        v = self._ple_vocab; o = self._ple_offs
        offs = self._engram_offs_np
        for i in range(8):
            offs[i] = sgn2 % v[i] + o[i]
            offs[i + 8] = sgn3 % v[i + 8] + o[i + 8]
        self.gather_engram_host(self.h_rows_np, self._engram_offs_t)
        self._tok_np[0] = tok
        # One contiguous H2D copy ships the token id and both Engram row formats.
        self._stage_dev.copy_(self._stage_t, non_blocking=True)

    def pre_step_into(self, token_id, stage_t):
        """Async-safe pre-step using a caller-owned pinned staging buffer."""
        tok = int(token_id)
        h = self.hist
        h.append(tok)
        h0, h1, h2 = h[-3], h[-2], h[-1]
        e0 = 0 if h0 == EOS else -1
        e1 = 1 if h1 == EOS else -1
        maxs = 1 - (e0 if e0 > e1 else e1)
        s0 = h2 if maxs >= 0 else EOS
        s1 = h1 if maxs >= 1 else EOS
        s2 = h0 if maxs >= 2 else EOS
        MASK = 0xFFFFFFFFFFFFFFFF
        m = self._ple_mult
        mix2 = (((s0 & MASK) * m[0]) & MASK) ^ (((s1 & MASK) * m[1]) & MASK)
        mix3 = (mix2 ^ (((s2 & MASK) * m[2]) & MASK)) & MASK
        sgn2 = mix2 - (1 << 64) if (mix2 >> 63) else mix2
        sgn3 = mix3 - (1 << 64) if (mix3 >> 63) else mix3
        v = self._ple_vocab; o = self._ple_offs
        offs = self._engram_offs_np
        for i in range(8):
            offs[i] = sgn2 % v[i] + o[i]
            offs[i + 8] = sgn3 % v[i + 8] + o[i + 8]
        snp = stage_t.numpy()
        snp[:4].view(np.int32)[0] = tok
        self.gather_engram_host(snp[4:], self._engram_offs_t)
        self._stage_dev.copy_(stage_t, non_blocking=True)

    # ---------------- forward kernels ----------------
    def _hc_prep(self, hc, out_mixed, out_inj):
        ext = self.ext; h = self.h; eps = self.eps
        ext.hc_norm_down_fused(h, hc['norm'], hc['down'], self.hc_normed, self.hc_w, out_inj, 1, eps)
        ext.gemv_bf16(self.hc_w, hc['up'], self.hc_up, 8192, 256, 0, 0)
        ext.hc_mix_prewht(self.hc_normed, self.hc_up, self.signs[2048], out_mixed, self.xrot_mixed)

    def _dense_kernel(self, dm, xrot, y, part):
        self.ext.dense_kernel(dm['packed'], dm['su'], xrot, dm['sv'], self.signs[dm['M']], y,
                              part, dm['M'], dm['N'], dm['sk'], self.lut10, self.tb_mode)

    def _forward_ops(self, skip_lm=False):
        _tier_host_head = (getattr(self, 'tiered_mirror', None) is not None
                           and getattr(self, 'head_alias_rt', None) is not None)
        if (not _tier_host_head and getattr(self, 'head_alias_rt', None) is not None
                and (self.embed is None or self.lm_payload is None)):
            self.ensure_head_gpu()
        ext = self.ext; sg = self.signs; eps = self.eps
        if self.offload is not None:
            self.offload.ensure_head_gpu()
            if not getattr(self, '_in_prefill', False):
                self.offload.begin_token()
        # Fused embedding repeat (h) + Engram NF4/v2 decode (ngram_emb) in one launch
        if self.engram_v2:
            ext.embed_engram_v2(self.embed, self.input_tok, self.h, 2048, self.ple_rows,
                                self._v2_pair0_t, self._v2_pair1_t, self._v2_H_t, self.ngram_emb)
        else:
            ext.embed_engram_v1(self.embed, self.input_tok, self.h, 2048, self.ple_rows,
                                self.engram_levels, self.engram_H, self.ngram_emb)
        for li_lay, lay in enumerate(self.layers):
            if lay['has_ple']:
                ext.gemv_bf16_dual(self.ngram_emb, lay['ple_key'], self.ple_key_raw, 8192,
                                   lay['ple_val'], self.ple_value, 2048, 2048)
                ext.rmsnorm_dual(self.ple_key_raw, lay['ple_norm_key'], self.ple_key_n,
                                 self.h, lay['ple_norm_query'], self.ple_query_n, 2048, 4, eps)
                ext.ple_gate_norm_conv(self.ple_key_n, self.ple_query_n, self.ple_value,
                                       lay['ple_norm_conv'], lay['ple_conv'], lay['ple_conv_state'],
                                       self.h, 8192, eps)
            # attention HC
            self._hc_prep(lay['attn_hc'], self.mixed, self.inj)
            if (getattr(self, 'capture_dspine_state', False)
                    and int(lay.get('L', -1)) in self._dspine_gdn_lids):
                self._dspine_gdn_dec[int(lay['L'])] = self.mixed.detach().clone()
            if (getattr(self, 'capture_dflash_taps', False)
                    and (int(lay.get('L', -1)) - 1) in DFLASH_TAP_LAYERS):
                ti = DFLASH_TAP_LAYERS.index(int(lay['L']) - 1)
                if getattr(self, 'decode_taps', None) is None:
                    self.decode_taps = torch.empty((5, 2048), dtype=torch.float32, device=self.device)
                self.decode_taps[ti].copy_(self.mixed)
            if lay['type'] == 'gdn':
                ext.dense_multi2(lay['qkv']['packed'], lay['qkv']['su'], self.xrot_mixed, lay['qkv']['sv'], sg[8192],
                                 self.qkv_proj, self.part_views['qkv'], 8192,
                                 lay['z']['packed'], lay['z']['su'], lay['z']['sv'], sg[4096],
                                 self.z_proj, self.part_views['z'], 4096, 2048, lay['qkv']['sk'], self.lut10, self.tb_mode)
                ext.gdn_epi2_convba(self.part_views['qkv'], lay['qkv']['su'], sg[8192], self.qkv_proj, lay['qkv']['sk'],
                                    self.part_views['z'], lay['z']['su'], sg[4096], self.z_proj, lay['z']['sk'],
                                    lay['conv_w'], lay['conv_state'], self.qkv_conv,
                                    self.mixed, lay['ba_w'], self.gdn_ba)
                ext.gdn_recurrent2(self.qkv_conv, self.z_proj, self.gdn_b_view, self.gdn_a_view, lay['A_log'], lay['dt_bias'],
                                   lay['norm_w'], lay['ssm_state'], self.gdn_norm, eps)
                ext.prewht(self.gdn_norm, sg[4096], self.xrot_out, 4096, 2048)
                self._dense_kernel(lay['oproj'], self.xrot_out, self.sub, self.part_views['sub'])
                ext.dense_epi_addinj(self.part_views['sub'], lay['oproj']['su'], sg[2048], self.h, self.inj, 2048, lay['oproj']['sk'])
            else:
                ext.dense_multi3(lay['q_proj']['packed'], lay['q_proj']['su'], self.xrot_mixed, lay['q_proj']['sv'], sg[8192],
                                 self.q_proj, self.part_views['q_proj'], 8192,
                                 lay['k_proj']['packed'], lay['k_proj']['su'], lay['k_proj']['sv'], sg[512],
                                 self.k_proj, self.part_views['k_proj'], 512,
                                 lay['v_proj']['packed'], lay['v_proj']['su'], lay['v_proj']['sv'], sg[512],
                                 self.v_proj, self.part_views['v_proj'], 512, 2048, 16, self.lut10, self.tb_mode)
                ext.qsa_epi3_idx(self.part_views['q_proj'], lay['q_proj']['su'], sg[8192], self.q_proj,
                                 lay['q_proj']['sk'], self.part_views['k_proj'], lay['k_proj']['su'],
                                 sg[512], self.k_proj, lay['k_proj']['sk'], self.part_views['v_proj'],
                                 lay['v_proj']['su'], sg[512], self.v_proj, lay['v_proj']['sk'],
                                 self.mixed, lay['idx_q'], lay['idx_scale'], self.qk_out)
                if self.qsa_indexer_dtype != 'fp32':
                    if self.tiered_mirror is not None:
                        _ti = lay['tier']
                        ext.qsa_post_fused_nogk_tier(
                            self.q_proj, lay['q_norm_w'], self.k_proj, self.v_proj, lay['k_norm_w'],
                            self.cos_tab, self.sin_tab, self.pos, lay['kcache'], lay['vcache'],
                            lay['kscale'], lay['vscale'], self.qbuf, self.gatebuf, self.qk_out,
                            lay['idx_qln'], lay['idx_kln'], self.qidx, lay['tail'], self._dummy_gk,
                            eps, self.kv_mode, _ti['host_k'], _ti['host_v'],
                            _ti['host_ks'], _ti['host_vs'], _ti['sink'], _ti['ring'])
                    else:
                        ext.qsa_post_fused_nogk(self.q_proj, lay['q_norm_w'], self.k_proj, self.v_proj, lay['k_norm_w'],
                                                self.cos_tab, self.sin_tab, self.pos, lay['kcache'], lay['vcache'],
                                                lay['kscale'], lay['vscale'], self.qbuf, self.gatebuf, self.qk_out,
                                                lay['idx_qln'], lay['idx_kln'], self.qidx, lay['tail'], self._dummy_gk,
                                                eps, self.kv_mode)
                    _posi = int(self.pos.item())
                    if (_posi & 3) == 3:
                        self._store_group_key_from_tail(lay, _posi)
                    if ((_posi + 1) >> 2) > 512:
                        self._torch_qsa_select(lay, [_posi], self.qidx, self.qsa_sel, 1)
                else:
                    if self.tiered_mirror is not None:
                        _ti = lay['tier']
                        ext.qsa_post_fused_tier(
                            self.q_proj, lay['q_norm_w'], self.k_proj, self.v_proj, lay['k_norm_w'],
                            self.cos_tab, self.sin_tab, self.pos, lay['kcache'], lay['vcache'],
                            lay['kscale'], lay['vscale'], self.qbuf, self.gatebuf, self.qk_out,
                            lay['idx_qln'], lay['idx_kln'], self.qidx, lay['tail'], lay['group_keys'],
                            eps, self.kv_mode, _ti['host_k'], _ti['host_v'],
                            _ti['host_ks'], _ti['host_vs'], _ti['sink'], _ti['ring'])
                    else:
                        ext.qsa_post_fused(self.q_proj, lay['q_norm_w'], self.k_proj, self.v_proj, lay['k_norm_w'],
                                           self.cos_tab, self.sin_tab, self.pos, lay['kcache'], lay['vcache'],
                                           lay['kscale'], lay['vscale'], self.qbuf, self.gatebuf, self.qk_out,
                                           lay['idx_qln'], lay['idx_kln'], self.qidx, lay['tail'], lay['group_keys'],
                                           eps, self.kv_mode)
                    ext.qsa_select(self.qidx, lay['group_keys'], self.qsa_scores, self.pos, self.qsa_sel, self.max_groups, self.hc_bar_count, self.hc_bar_gen)
                if (getattr(self, 'capture_dspine_state', False)
                        and int(lay.get('L', -1)) in self._dspine_qsa_lids):
                    self._dspine_qsa_sel_dec[int(lay['L'])] = self.qsa_sel.detach().clone()
                if self.tiered_mirror is not None:
                    _k, _v, _ks, _vs, _sel = self.tiered_stage.stage_single_mirror(
                        lay['tier'], self.qsa_sel, self.pos, self.tiered_stats)
                    ext.qsa_attn_pass1(self.qbuf, _k, _v, _ks, _vs, _sel, self.pos,
                                       self.qsa_pacc, self.qsa_pm, self.qsa_pl, self.kv_mode)
                elif self.tiered_stage is not None and int(self.pos.item()) >= 2048:
                    _src = (lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'])
                    _k, _v, _ks, _vs, _sel = self.tiered_stage.stage_single(_src, self.qsa_sel, self.pos)
                    ext.qsa_attn_pass1(self.qbuf, _k, _v, _ks, _vs, _sel, self.pos,
                                       self.qsa_pacc, self.qsa_pm, self.qsa_pl, self.kv_mode)
                else:
                    ext.qsa_attn_pass1(self.qbuf, lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                                       self.qsa_sel, self.pos, self.qsa_pacc, self.qsa_pm, self.qsa_pl, self.kv_mode)
                ext.qsa_attn_pass2(self.qsa_pacc, self.qsa_pm, self.qsa_pl, self.attn_raw)
                ext.gate_prewht4096(self.attn_raw, self.gatebuf, sg[4096], self.xrot_out)
                self._dense_kernel(lay['o_proj'], self.xrot_out, self.sub, self.part_views['sub'])
                ext.dense_epi_addinj(self.part_views['sub'], lay['o_proj']['su'], sg[2048], self.h, self.inj, 2048, lay['o_proj']['sk'])
            # MLP HC
            self._hc_prep(lay['mlp_hc'], self.mixed, self.inj)
            if self.offload is not None:
                self.offload.mlp_layer_forward(li_lay, lay, self)
            else:
                ex = lay['experts']
                # shared expert gate/up dense GEMVs + router BF16 GEMV in one launch (router
                # blocks run concurrently with the 64 dense split-K blocks)
                ext.dense_multi2_shared_router(lay['shared_gate']['packed'], lay['shared_gate']['su'],
                                               lay['shared_gate']['sv'], sg[512], self.part_views['shared_gate'],
                                               lay['shared_up']['packed'], lay['shared_up']['su'],
                                               lay['shared_up']['sv'], sg[512], self.part_views['shared_up'],
                                               self.xrot_mixed, self.lut10, 2048,
                                               self.mixed, lay['router_gate_w'], self.router_gate_out, self.tb_mode,
                                               lay['shared_gate']['sk'])
                # Fused single launch: shared-MLP epilogue/Had512 (block 64) + topk/split-N gateup (blocks 0..63)
                ext.mlp_moe_gateup_split(self.part_views['shared_gate'], lay['shared_gate']['su'],
                                         self.part_views['shared_up'], lay['shared_up']['su'],
                                         sg[512], sg[512], self.xrot_act, lay['shared_gate']['sk'], lay['shared_up']['sk'],
                                         ex['gu_packed'], ex['gu_off'], ex['gu_sv'], self.xrot_mixed,
                                         self.router_logits, self.top8_ids, self.top8_w, ex['rate_of'],
                                         self.y_gu_part, self.lut7, self.lut10, self.tb_mode)
                self._dense_kernel(lay['shared_down'], self.xrot_act, self.shared_down, self.part_views['shared_down'])
                ext.moe_gateup_epi_prep(self.y_gu_part, ex['gu_su'], ex['dn_sv'], sg[1024], sg[512],
                                        self.top8_ids, self.y_gu, self.xr_down)
                ext.moe_down_fast(ex['dn_packed'], ex['dn_off'], ex['dn_su'], sg[2048], self.xr_down,
                                  self.top8_ids, self.top8_w, ex['rate_of'], self.y_part,
                                  self.lut7, self.lut10, self.tb_mode)
                ext.moe_shared_epi_combine(self.part_views['shared_down'], lay['shared_down']['su'], sg[2048],
                                           self.y_part, self.shared_gate_logit, self.h, self.inj, 2048, lay['shared_down']['sk'])
        if not skip_lm:
            # final mixer (no combine) + lm_head pre-rotation
            ext.hc_norm_down_fused(self.h, self.fixed['norm'], self.fixed['down'], self.hc_normed,
                                   self.hc_w, self.inj, 0, eps)
            ext.gemv_bf16(self.hc_w, self.fixed['up'], self.hc_up, 8192, 256, 0, 0)
            ext.hc_mix_prewht(self.hc_normed, self.hc_up, self.empty_f32, self.final_mixed, self.lm_xrot)
            # INT6 lm_head + argmax
            if _tier_host_head and self.lm_payload is None:
                self.head_alias_rt.decode_lmhead_chunked(self.lm_xrot)
            else:
                ext.lmhead_int6_fast(self.lm_payload, self.lm_scales, self.lm_xrot, self.logits, self.V, 1024,
                                     self.argmax_pv, self.argmax_pi)
                ext.argmax_warps_fin(self.argmax_pv, self.argmax_pi, 8192, self.argmax_out)
        ext.step_end(self.pos, self.kv_len)

    def _capture_one_graph(self, skip_lm):
        self.reset_state()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._forward_ops(skip_lm=skip_lm)
        torch.cuda.current_stream().wait_stream(s)
        self.reset_state()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_ops(skip_lm=skip_lm)
        self.reset_state()
        return g

    def ensure_head_gpu(self):
        if self.offload is not None:
            self.offload.ensure_head_gpu()
        elif getattr(self, 'head_alias_rt', None) is not None:
            self.head_alias_rt.ensure_head_gpu()

    def capture_graph(self):
        assert self.graph is None
        if (self.offload is not None or getattr(self, 'tiered_kv_host', None) is not None
                or self.qsa_indexer_dtype != 'fp32' or getattr(self, '_head_alias', False)):
            self.graph = _OffloadReplayGraph(self, skip_lm=False)
            self.graph_nolm = _OffloadReplayGraph(self, skip_lm=True)
            self.reset_state()
            return self.graph
        self.graph = self._capture_one_graph(False)
        if getattr(self, 'graph_nolm', None) is None:
            self.graph_nolm = self._capture_one_graph(True)
        self.reset_state()
        return self.graph

    def run_token(self, token_id, use_graph=True, sync=True):
        self.pre_step(token_id)
        if use_graph:
            if self.graph is None:
                self.capture_graph()
            self.graph.replay()
        else:
            self._forward_ops()
        if sync:
            torch.cuda.synchronize()
        return self

    def prefill_chunked(self, token_ids, chunk_size=128, resume=False):
        from welq.engine.qwen4_prefill import prefill_chunked as _pc
        if self.offload is None:
            return _pc(self, token_ids, chunk_size=chunk_size, resume=resume)
        ids = [int(t) for t in token_ids]
        self._in_prefill = True
        self.offload.cache.set_decode(False)
        try:
            if len(ids) <= 2048:
                return _pc(self, token_ids, chunk_size=chunk_size, resume=resume)
            # bound activation memory for >2K prompts by outer segments aligned to the
            # requested chunk grid (each segment streams experts layer-by-layer)
            seg = 2048
            res = None
            for st in range(0, len(ids), seg):
                part = ids[st:st + seg]
                r = resume if st == 0 else True
                res = _pc(self, part, chunk_size=chunk_size, resume=r)
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            return res
        finally:
            self._in_prefill = False
            self.offload.cache.set_decode(True)

    def load_vision(self, vision_path=None, cpu_offload=False):
        if self.vision is not None:
            return self.vision
        p = Path(vision_path) if vision_path else self.vision_path
        if p is None:
            from .qwen4_vision import default_vision_path
            p = default_vision_path()
            if (self.ckpt_dir / 'vision_welq.safetensors').exists():
                p = self.ckpt_dir / 'vision_welq.safetensors'
        if not p.exists():
            raise FileNotFoundError(f'vision_welq.pt/.safetensors not found: {p}')
        from .qwen4_vision import load_vision_tower
        self.vision = load_vision_tower(p, self.model_dir, device=self.device,
                                        cpu_offload=bool(cpu_offload))
        self.vision_path = p
        return self.vision

    def prepare_multimodal(self, token_ids, pixel_values=None, image_grid_thw=None,
                           mm_token_type_ids=None, image_features=None, processor=None, images=None):
        from .qwen4_vision import prepare_engine_multimodal
        return prepare_engine_multimodal(
            self, [int(x) for x in token_ids], pixel_values=pixel_values,
            image_grid_thw=image_grid_thw, mm_token_type_ids=mm_token_type_ids,
            image_features=image_features, processor=processor, images=images)

    def prefill_multimodal(self, token_ids, pixel_values=None, image_grid_thw=None,
                           mm_token_type_ids=None, image_features=None, processor=None,
                           images=None, chunk_size=256):
        ids = [int(x) for x in token_ids]
        self.prepare_multimodal(ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                                mm_token_type_ids=mm_token_type_ids,
                                image_features=image_features, processor=processor, images=images)
        return self.prefill_chunked(ids, chunk_size=chunk_size, resume=False)

    def get_argmax(self):
        return int(self.argmax_out.item())

    def get_logits_cpu(self):
        return self.logits.detach().float().cpu()

    def get_h_cpu(self):
        return self.h.detach().float().cpu()


class PrefixStateCache:
    """LRU cache of prefix states for exact continuation (exp130 Step 3).

    Each slot stores token_ids_prefix + pos + all 30 GDN ssm_state/conv_state
    tensors + PLE conv_state + QSA tails + engine h/logits/argmax + MTP tail/pos.
    QSA/MTP KV byte caches are not copied: the current engine history must start
    with the slot's token prefix (and does when match() succeeds), so KV rows
    < prefix_len remain valid and suffix prefill overwrites rows >= prefix_len.
    A slot is <=80 MB of GPU tensors (30x GDN ssm 60 MiB dominates).
    """
    def __init__(self, eng, max_slots=2, budget_bytes=80 * 1024 * 1024):
        self.eng = eng
        self.max_slots = int(max_slots)
        assert 1 <= self.max_slots <= 2
        self.budget_bytes = int(budget_bytes)
        self._slots = []
        self.hits = 0
        self.misses = 0
        self.saves = 0
        self.anchor_hits = 0
        self.latest_hits = 0
        self.last_hit_kind = None
        self.last_hit_tokens = 0
        self.events = []
        self.gdn_layers = [lay for lay in eng.layers if lay['type'] == 'gdn']
        self.qsa_layers = [lay for lay in eng.layers if lay['type'] == 'qsa']
        self.ple_layers = [lay for lay in eng.layers if lay.get('has_ple')]
        self.slot_bytes = None

    def _alloc_slot(self):
        eng = self.eng
        dev = eng.device
        slot = {}
        slot['ssm'] = [torch.empty_like(lay['ssm_state']) for lay in self.gdn_layers]
        slot['conv'] = [torch.empty_like(lay['conv_state']) for lay in self.gdn_layers]
        slot['ple'] = [torch.empty_like(lay['ple_conv_state']) for lay in self.ple_layers]
        slot['qsa_tail'] = [torch.empty_like(lay['tail']) for lay in self.qsa_layers]
        slot['h'] = torch.empty_like(eng.h)
        slot['logits'] = torch.empty_like(eng.logits)
        slot['mtp_tail'] = torch.empty((4, 128), dtype=torch.float32, device=dev)
        slot['tokens'] = np.zeros(0, dtype=np.int64)
        slot['pos'] = 0
        slot['argmax'] = 0
        slot['mtp_pos'] = 0
        slot['mtp_kv_len'] = 0
        slot['has_mtp'] = False
        slot['kind'] = 'latest'
        total = 0
        for k in ('ssm', 'conv', 'ple', 'qsa_tail'):
            for t in slot[k]:
                total += t.numel() * t.element_size()
        for k in ('h', 'logits', 'mtp_tail'):
            total += slot[k].numel() * slot[k].element_size()
        self.slot_bytes = int(total)
        if total > self.budget_bytes:
            raise RuntimeError(f'PrefixStateCache slot {total} > budget {self.budget_bytes}')
        return slot

    def find(self, token_ids, mtp=None):
        """Return the longest valid cached prefix (system+tools anchor or latest turn)."""
        ids = np.asarray([int(x) for x in token_ids], dtype=np.int64)
        cur = np.asarray([int(x) for x in self.eng.hist[2:]], dtype=np.int64)
        best = None; best_n = -1; best_rank = -1
        for slot in self._slots:
            st = slot['tokens']
            n = int(st.shape[0])
            if n <= 0:
                continue
            if n > ids.shape[0] or n > cur.shape[0]:
                continue
            if np.array_equal(ids[:n], st) and np.array_equal(cur[:n], st):
                rank = 1 if slot.get('kind') == 'latest' else 0
                if n > best_n or (n == best_n and rank > best_rank):
                    best = slot; best_n = n; best_rank = rank
        if best is not None:
            self.last_hit_kind = best.get('kind')
            self.last_hit_tokens = int(best['tokens'].shape[0])
            if best.get('kind') == 'anchor':
                self.anchor_hits += 1
            else:
                self.latest_hits += 1
        return best

    def restore(self, slot, mtp=None):
        eng = self.eng
        for i, s in enumerate(self._slots):
            if s is slot:
                self._slots.pop(i)
                self._slots.append(slot)
                break
        for buf, lay in zip(slot['ssm'], self.gdn_layers):
            lay['ssm_state'].copy_(buf)
        for buf, lay in zip(slot['conv'], self.gdn_layers):
            lay['conv_state'].copy_(buf)
        for buf, lay in zip(slot['ple'], self.ple_layers):
            lay['ple_conv_state'].copy_(buf)
        for buf, lay in zip(slot['qsa_tail'], self.qsa_layers):
            lay['tail'].copy_(buf)
        p = int(slot['pos'])
        eng.h.copy_(slot['h'])
        eng.logits.copy_(slot['logits'])
        eng.argmax_out.fill_(int(slot['argmax']))
        eng.pos.fill_(p)
        eng.kv_len.fill_(p)
        eng.hist = [EOS, EOS] + [int(x) for x in slot['tokens'].tolist()]
        eng.last_h_stack = None
        if mtp is not None and slot['has_mtp']:
            mtp.ensure_cache()
            mtp.tail.copy_(slot['mtp_tail'])
            mtp.pos.fill_(int(slot['mtp_pos']))
            mtp.kv_len.fill_(int(slot['mtp_kv_len']))
        return slot

    def save(self, token_ids=None, mtp=None, kind='latest'):
        eng = self.eng
        if token_ids is None:
            tokens = [int(x) for x in eng.hist[2:]]
        else:
            tokens = [int(x) for x in token_ids]
        p = int(eng.pos.item())
        if len(tokens) != p:
            raise RuntimeError(f'prefix save mismatch tokens {len(tokens)} pos {p}')
        kind = str(kind)
        st = np.asarray(tokens, dtype=np.int64)
        slot = None
        for i, s in enumerate(self._slots):
            if s['tokens'].shape == st.shape and np.array_equal(s['tokens'], st):
                slot = self._slots.pop(i)
                break
        if slot is None:
            if len(self._slots) >= self.max_slots:
                # dual-anchor policy: keep one anchor (system+tools) + one latest end-state
                ev = next((i for i, s in enumerate(self._slots)
                           if s.get('kind') == kind), None)
                if ev is None:
                    ev = next((i for i, s in enumerate(self._slots)
                               if s.get('kind') != 'anchor'), 0) if kind == 'latest' else 0
                self._slots.pop(ev)
            slot = self._alloc_slot()
        for buf, lay in zip(slot['ssm'], self.gdn_layers):
            buf.copy_(lay['ssm_state'])
        for buf, lay in zip(slot['conv'], self.gdn_layers):
            buf.copy_(lay['conv_state'])
        for buf, lay in zip(slot['ple'], self.ple_layers):
            buf.copy_(lay['ple_conv_state'])
        for buf, lay in zip(slot['qsa_tail'], self.qsa_layers):
            buf.copy_(lay['tail'])
        slot['h'].copy_(eng.h)
        slot['logits'].copy_(eng.logits)
        slot['argmax'] = int(eng.argmax_out.item())
        slot['tokens'] = st
        slot['pos'] = p
        if mtp is not None:
            snap = mtp.snapshot_prefix()
            slot['mtp_tail'].copy_(snap['tail'])
            slot['mtp_pos'] = int(snap['pos'])
            slot['mtp_kv_len'] = int(snap['kv_len'])
            slot['has_mtp'] = True
        else:
            slot['has_mtp'] = False
        slot['kind'] = kind
        slot['kind'] = kind
        self._slots.append(slot)
        self.saves += 1
        self.events.append(('save', kind, int(len(tokens)), [(s.get('kind'), int(s['tokens'].shape[0])) for s in self._slots]))
        return slot

    def clear(self):
        self._slots.clear()

    def total_alloc_bytes(self):
        if self.slot_bytes is None:
            return 0
        return self.slot_bytes * len(self._slots)
