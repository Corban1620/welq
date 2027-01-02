"""Native gfx1201 NemoChonk-Nano-95B-A7B decode engine (exp146).

FP32-activation semantics matching welq/models/nemochonk.py / the exact FP32 decoded
reference:
  * WELQ4 dense matrices: packed Col256 on GPU via welq/kernels/gemv_col256.hip
    (launch_dense_multi_tb hash-LUT path, su_scaled = su*Delta, sv, deterministic signs).
  * INT8/INT6 dense matrices: row-symmetric packed on GPU, native row GEMV kernels.
  * Routed experts: packed 2.0/2.5/3.0 bpw permuted direct LDS64 layout in an existing
    --offload subsystem host arena / Tier-3 disk pack with an adaptive per-(rate1,rate2)
    GPU cache; per-expert GEMV via launch_dense_lds64 (MR=1) / lds64_mr (prefill).
  * GDP token step / prefill scan, SparseMQA NoPE attention + DSA Lightning Indexer
    score/top-2048 mask: welq/kernels/nemochonk_decode.hip.
  * lm_head: int6 row-symmetric native GEMV (BF16-rounded decoded weight semantics),
    FP32 logits.
"""
from __future__ import annotations

import gc
import json
import math
import os
import resource
import struct
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from welq.codebooks.col256 import build_lut
from welq.engine.offload.arena import LayerLayout, HostArena, DiskPackWriter, PinnedArena
from welq.engine.offload.backend import RamExpertSource, DiskExpertSource
from welq.engine.offload.cache import PerRateCache
from welq.engine.offload.nemochonk_tiered import (
    load_expert_freq, build_tier_partition, check_tiered_pack, TieredPackWriter,
    TieredExpertSource, TieredLayerWriter, write_tiered_pack_meta, TIER_T1, TIER_T2, TIER_T3,
    RangeAllocator, FlatTierCache, plan_flat_tier)
from welq.quant.moe_quant import deterministic_signs, choose_blk, had_cols_block, had_rows_block
from welq.quant.nemochonk_packed import (
    decode_int6_packed,
    decode_int8_packed,
    decode_welq_packed_float,
    read_layer_file,
)
from welq.quant.muse_packed import build_direct_pair_table
from welq.kernels.col256_gemv import get_gemv_ext as _get_gemv_ext
from welq.engine.nemochonk_kernels import get_nemochonk_ext
from welq.models.nemochonk import NemoChonkTextConfig, parse_hybrid_layer_pattern

ROOT = Path(__file__).resolve().parents[2]
DEV = torch.device('cuda:0')
HIDDEN = 3072
VOCAB = 262144
N_LAYERS = 40
N_EXPERTS = 512
DTOT = 16896
DQ = 3072
DK = 9216
DV = 4608
DO = 1536

_HELPERS = {}


def _select_cfg(M: int, N: int, weight_bytes: int, MR: int = 1, direct: bool = True):
    """Warp-occupancy based split-K/grid choice (matches MuseEngine)."""
    key = (M, N, weight_bytes, MR, direct)
    if key in _HELPERS:
        return _HELPERS[key]
    nt = M // 256; ncg = N // 8
    P = 64 * 8
    best = None
    maxsk = min(64, max(8, ncg // 2))
    for sk in range(8, maxsk + 1):
        total = nt * sk
        waves = (total + P - 1) // P
        eff = total / float(P * waves) if total > 0 else 0.0
        part = sk * M * 4 * 2 * max(1, MR)
        cost = 1.0 / max(eff, 1e-6) + 1.0 * (part / max(1, weight_bytes)) + 1e-4 * sk
        if best is None or cost < best[0]:
            grid = max(1, (total + 7) // 8)
            best = (cost, sk, grid)
    res = (best[1], best[2]) if best else (16, 64)
    _HELPERS[key] = res
    return res


def _load_layer_info(path: Path) -> Dict[str, Any]:
    with safe_open(str(path), framework='pt', device='cpu') as f:
        md = dict(f.metadata() or {})
    return json.loads(md['info'])


def _rss_gib() -> float:
    try:
        pages = int(open('/proc/self/statm').read().split()[1])
        return pages * 4096 / (1024.0 ** 3)
    except Exception:
        return 0.0


# Fixed non-routed trunk GPU footprints for the exp157/2.80/3.00 reference spine
# (frozen v146 WELQ4/INT8/INT6 dense spine + INT6 lm_head).  Dynamic T1 sizing
# reserves any positive delta over these baselines so dense8 + lm8 tiers keep the
# same peak VRAM envelope.
_DENSE_GPU_BASELINE_BYTES = 1_944_815_104
_LM_GPU_BASELINE_BYTES = 604_504_064


def _dense_entry_gpu_bytes(di: dict) -> int:
    """Estimate on-GPU bytes of one dense metadata entry (no tensor load)."""
    kind = str(di.get('kind', '')).lower()
    fmt = ' '.join(str(di.get(k, '')) for k in
                   ('format', 'quant_format', 'codec', 'dtype')).lower()
    sh = di.get('shape')
    if sh is not None and len(sh) >= 2:
        M, N = int(sh[0]), int(sh[1])
        if 'int8' in kind or 'int8' in fmt or kind in ('int8_row', 'int8_row_symmetric'):
            if 'int6' not in kind and 'int6' not in fmt:
                return M * N + 2 * M
        if 'int6' in kind or 'int6' in fmt:
            return M * N * 6 // 8 + 2 * M
        if kind in ('welq', 'welq4') and int(di.get('stored_bytes', 0)) > 0:
            # stored: packed + fp16 su/sv + 4B Delta; GPU keeps fp32 su/sv.
            return int(di['stored_bytes']) + 2 * (M + N) - 4
    return int(di.get('stored_bytes', 0))


def _dense_gpu_bytes_from_infos(layer_infos: list) -> int:
    total = 0
    for info in layer_infos or []:
        for di in (info.get('dense') or {}).values():
            total += _dense_entry_gpu_bytes(di)
    return int(total)


def _dense_gpu_bytes_from_files(layer_paths) -> int:
    """Exact on-GPU dense spine bytes from safetensors headers (no tensor load)."""
    total = 0
    for path in layer_paths or []:
        try:
            with safe_open(str(path), framework='pt', device='cpu') as f:
                grp = {}
                for k in list(f.keys()):
                    if not k.startswith('dense::'):
                        continue
                    rel, _, fld = k[len('dense::'):].rpartition('::')
                    sl = f.get_slice(k)
                    num = 1
                    for x in sl.get_shape():
                        num *= int(x)
                    grp.setdefault(rel, {})[fld] = int(num)
            for fl in grp.values():
                if 'packed' in fl and 'su' in fl and 'sv' in fl:
                    # packed U32 + fp32 su/sv on GPU (Delta folded into su).
                    total += fl['packed'] * 4 + fl['su'] * 4 + fl['sv'] * 4
                else:
                    qn = fl.get('q', fl.get('payload'))
                    sn = fl.get('scale', fl.get('scales'))
                    if qn is not None and sn is not None:
                        total += int(qn) + int(sn) * 2
        except Exception:
            return 0
    return int(total)


def _lm_head_gpu_bytes(ckpt: Path) -> int:
    """Estimate on-GPU lm_head bytes from safetensors metadata/headers (no load)."""
    try:
        with safe_open(str(ckpt / 'lm_head.safetensors'), framework='pt', device='cpu') as f:
            lkey = skey = None
            for kk in list(f.keys()):
                kl = kk.lower()
                if lkey is None and ('payload' in kl or kl.endswith('.q') or kl.endswith('.weight')):
                    lkey = kk
                if skey is None and 'scale' in kl:
                    skey = kk
            if lkey is None or skey is None:
                return _LM_GPU_BASELINE_BYTES
            ls = tuple(f.get_slice(lkey).get_shape())
            ss = tuple(f.get_slice(skey).get_shape())
            ln = 1
            for x in ls:
                ln *= int(x)
            sn = 1
            for x in ss:
                sn *= int(x)
            # payload/q is 1 byte/elem; scales are stored/used as fp16.
            return int(ln + 2 * sn)
    except Exception:
        return _LM_GPU_BASELINE_BYTES


class _FallbackArena(LayerLayout):
    """Pageable CPU fallback arena when pinned host allocation is unavailable."""

    def __init__(self, layer_spans):
        super().__init__(layer_spans)
        self.buffer = torch.empty(self.total_bytes, dtype=torch.uint8)

    def write_packed(self, L, gu_np, dn_np):
        ug = torch.from_numpy(np.ascontiguousarray(gu_np).view(np.uint8).reshape(-1).copy())
        ud = torch.from_numpy(np.ascontiguousarray(dn_np).view(np.uint8).reshape(-1).copy())
        og = self.layer_off_gu[L]; od = self.layer_off_dn[L]
        self.buffer[og:og + ug.numel()].copy_(ug)
        self.buffer[od:od + ud.numel()].copy_(ud)

    def write_layer_blob(self, L, blob_np):
        b = torch.from_numpy(np.ascontiguousarray(blob_np).view(np.uint8).reshape(-1).copy())
        off = self.layer_off_gu[L]
        self.buffer[off:off + b.numel()].copy_(b)

    def free(self):
        self.buffer = None


class _NemoExpertSource:
    """Unified range-copy source over pinned/pageable RAM or Tier-3 disk pack."""

    def __init__(self, kind: str, backing, max_chunk_bytes: int):
        self.kind = kind
        self.inner = None
        self.buf = None
        if kind == 'disk':
            self.inner = DiskExpertSource(backing, max_chunk_bytes=max_chunk_bytes,
                                          ring_slots=32)
        elif kind == 'pinned':
            self.inner = RamExpertSource(backing)
        else:
            self.buf = backing.buffer

    def copy_range_to_gpu(self, dst: torch.Tensor, dst_byte_off: int,
                          src_byte_off: int, nbytes: int, stream_ptr: int = 0):
        nbytes = int(nbytes)
        if nbytes <= 0:
            return
        if self.inner is not None:
            if self.kind == 'pinned':
                self.inner.pinned.copy_h2d(dst, dst_byte_off, src_byte_off, nbytes, stream_ptr)
            else:
                self.inner.copy_range_to_gpu(dst, dst_byte_off, src_byte_off, nbytes, stream_ptr)
            self.inner.n_reads += 1
            self.inner.n_bytes += nbytes
        else:
            src = self.buf[src_byte_off:src_byte_off + nbytes]
            dst[dst_byte_off:dst_byte_off + nbytes].copy_(src)

    def close(self):
        if self.inner is not None and hasattr(self.inner, 'close'):
            try:
                self.inner.close()
            except Exception:
                pass


class NemoChonkOffload:
    """Adaptive per-(rate1,rate2) GPU cache over a host arena / Tier-3 disk expert store."""

    def __init__(self, cfg, mode: str, scan: dict, layout: LayerLayout, source,
                 base_reserved_bytes: int, verbose: bool = False, cache=None,
                 skip_preload: bool = False):
        self.cfg = cfg
        self.mode = mode
        self.scan = scan
        self.layout = layout
        self.source = source
        self.device = DEV
        self.combos = scan['combos']
        self.rates_of_layer = scan['rates_of_layer']
        self.n_layers = self.rates_of_layer.shape[0]
        self.n_experts = N_EXPERTS
        self.layer_to_moe = scan['layer_to_moe']
        self.off_w1 = scan['off_w1']
        self.off_w2 = scan['off_w2']
        self.combo_of_layer = scan['combo_of_layer']
        budget = cfg.budget_bytes
        if budget is None:
            props = torch.cuda.get_device_properties(self.device)
            budget = int(props.total_memory * 0.85)
        self.budget_bytes = int(budget)
        self.base_reserved_bytes = int(base_reserved_bytes)
        margin_mb = float(os.environ.get('WELQ_OFFLOAD_MARGIN_MB', '512'))
        margin = int(margin_mb * 1024 * 1024)
        cache_budget = int(budget - base_reserved_bytes - margin)
        # cap expert cache to the safe measured working-set envelope (~9 GiB)
        cache_cap_gib = float(os.environ.get('WELQ_OFFLOAD_CACHE_CAP_GIB', '8.75'))
        if cache_cap_gib > 0:
            cache_budget = min(cache_budget, int(cache_cap_gib * 1024 * 1024 * 1024))
        if cache_budget < 256 * 1024 * 1024:
            margin = 192 * 1024 * 1024
            cache_budget = int(budget - base_reserved_bytes - margin)
        self.cache_budget = cache_budget
        pol = str(getattr(cfg, 'policy', None) or os.environ.get('WELQ_OFFLOAD_POLICY', 'adaptive')).lower()
        self.policy = 'static' if pol == 'static' else 'adaptive'
        nemo_decay = float(os.environ.get('WELQ_NEMO_CACHE_DECAY', '1.0'))
        if abs(float(cfg.decay) - 0.97) > 1e-9:
            nemo_decay = float(cfg.decay)
        if cache is not None:
            self.cache = cache
        else:
            self.cache = PerRateCache(
                self.combos, self.n_layers, self.n_experts, self.rates_of_layer,
                cache_budget, seed_scores=scan['seed_scores'], device=self.device,
                adaptive=(self.policy != 'static'), decay=nemo_decay, admit_margin=cfg.admit_margin,
                scratch_per_dir=16)
        self.cache.min_admit_score = float(os.environ.get('WELQ_NEMO_MIN_ADMIT', '0.0'))
        self.copy_stream = torch.cuda.Stream()
        self.copy_event = torch.cuda.Event()
        self.cache_words = self.cache.cache.view(torch.uint32)
        # exp147: multi-group async prefill copy ring (coalesced events per 8-expert group)
        self.ring_slots = int(os.environ.get('WELQ_PREFILL_RING_SLOTS', '8'))
        self.ring_group = 8
        self.ring_groups = max(1, self.ring_slots // self.ring_group)
        self.ring_slots = self.ring_groups * self.ring_group
        max_gu = max((int(c['gu_bytes']) for c in self.combos), default=0)
        max_dn = max((int(c['dn_bytes']) for c in self.combos), default=0)
        self.ring_gu = torch.empty((self.ring_slots, max_gu), dtype=torch.uint8, device=self.device)
        self.ring_dn = torch.empty((self.ring_slots, max_dn), dtype=torch.uint8, device=self.device)
        self._ring_copy_events = [torch.cuda.Event() for _ in range(self.ring_groups)]
        self._ring_comp_events = [torch.cuda.Event() for _ in range(self.ring_groups)]
        self._ring_prefetched = 0
        # async publish queue: verify keeps using host pointers for slots whose
        # H2D copy is still in flight, so copies overlap the next verify graph.
        self._pending_batches = []
        self._pending_slots = set()
        self._cur_copy_slots = []
        self._ver_copy_version = 0
        self.tiered = bool(getattr(source, 'kind', None) == 'tiered')
        self._t3_stride = max((int(c['gu_bytes']) + int(c['dn_bytes']) for c in self.combos), default=0)
        self._t3_slots = 16
        self._t3_buf = (torch.empty((self._t3_slots, max(1, self._t3_stride)), dtype=torch.uint8,
                                    device=self.device) if self.tiered else None)
        if not bool(skip_preload):
            self._preload_seed_slots()
        self.preloaded_slots = 0 if bool(skip_preload) else getattr(self, 'preloaded_slots', 0)
        self.stats = dict(mode=self.mode, policy=self.policy, budget_bytes=self.budget_bytes,
                          base_reserved_bytes=self.base_reserved_bytes,
                          cache_bytes=int(self.cache.total_bytes),
                          cache_fraction=round(self.cache.total_bytes / float(layout.total_bytes), 4))
        self.tier_access = [0, 0, 0]
        if verbose:
            print(f'[nemochonk.offload] mode={self.mode} policy={self.policy} '
                  f'budget={self.budget_bytes/2**30:.2f}GiB base={self.base_reserved_bytes/2**30:.2f}GiB '
                  f'cache={self.cache.total_bytes/2**30:.2f}GiB slots={self.cache.n_slots.tolist()}', flush=True)

    def _src_off(self, moe_li: int, eid: int, direction: str) -> int:
        if direction == 'w1':
            return int(self.layout.layer_off_gu[moe_li] + int(self.off_w1[moe_li][eid]))
        return int(self.layout.layer_off_dn[moe_li] + int(self.off_w2[moe_li][eid]))

    def resolve_decode_ptrs(self, moe_li: int, ids_np):
        """Tiered fast path: absolute w1/w2 pointers for graph-mode HashSet descriptors.

        T1 -> GPU cache slot, T2 -> pinned host arena pointer (direct UVA read),
        T3 -> async O_DIRECT fetch into the one-token GPU staging buffer.
        """
        src = self.source
        if not self.tiered:
            gu_w, dn_w, _p = self.prepare_decode_layer_fast(self._layer_from_moe(moe_li),
                                                            np.asarray(ids_np, dtype=np.int64))
            base = int(self.cache.cache.data_ptr())
            return (base + gu_w.astype(np.int64) * 4, base + dn_w.astype(np.int64) * 4,
                    np.zeros(len(ids_np), dtype=np.int8))
        ids = [int(x) for x in np.asarray(ids_np).reshape(-1).tolist()]
        n = len(ids)
        p1 = np.empty(n, dtype=np.int64); p2 = np.empty(n, dtype=np.int64)
        tiers = np.empty(n, dtype=np.int8)
        if not hasattr(self, 'tier_access'):
            self.tier_access = [0, 0, 0]
        cache = self.cache; rates = self.rates_of_layer[moe_li]
        st = cache.stats
        t3n = 0
        stream = torch.cuda.current_stream().cuda_stream
        off_w1 = self.scan['off_w1'][moe_li]
        base_full = int(self.layout.layer_off_gu[moe_li])
        for i, eid in enumerate(ids):
            r = int(rates[eid]); g = self.combos[r]
            t, gp, dp = src.expert_ptrs(moe_li, eid)
            if t == 2:
                nb = int(g['gu_bytes']) + int(g['dn_bytes'])
                slot = t3n % self._t3_slots; t3n += 1
                dst_off = slot * self._t3_stride
                src.copy_range_to_gpu(self._t3_buf, dst_off,
                                      base_full + int(off_w1[eid]), nb, stream)
                gp = int(self._t3_buf.data_ptr()) + dst_off
                dp = gp + int(g['gu_bytes'])
            tiers[i] = t; p1[i] = gp; p2[i] = dp
            self.tier_access[int(t)] += 1
            st['accesses'] += 1
            if t == 0:
                st['hits'] += 1; cache.rate_stats[r]['hits'] += 1
            else:
                st['misses'] += 1; cache.rate_stats[r]['misses'] += 1
                if t == 1: st['gpu_misses'] += 1
                else: st['scratch_uses'] += 1
            cache.rate_stats[r]['accesses'] += 1
        st['hit_rate'] = st['hits'] / max(1, st['accesses'])
        return p1, p2, tiers

    def _layer_from_moe(self, moe_li: int) -> int:
        inv = getattr(self, '_moe_to_layer', None)
        if inv is None:
            inv = {int(v): int(k) for k, v in self.scan['layer_to_moe'].items()}
            self._moe_to_layer = inv
        return int(inv[int(moe_li)])

    def _preload_seed_slots(self):
        st = torch.cuda.current_stream().cuda_stream
        n = 0
        for r in range(self.cache.nrates):
            g = self.combos[r]
            for sl in range(int(self.cache.n_slots[r])):
                Lm = int(self.cache.slot_L[r][sl]); E = int(self.cache.slot_E[r][sl])
                if Lm < 0:
                    continue
                src_u = self._src_off(Lm, E, 'w1')
                src_d = self._src_off(Lm, E, 'w2')
                dst_u = self.cache.gu_word_offset(r, sl) * 4
                dst_d = self.cache.dn_word_offset(r, sl) * 4
                self.source.copy_range_to_gpu(self.cache.cache, dst_u, src_u, int(g['gu_bytes']), st)
                self.source.copy_range_to_gpu(self.cache.cache, dst_d, src_d, int(g['dn_bytes']), st)
                n += 1
        torch.cuda.current_stream().synchronize()
        self.preloaded_slots = n

    def begin_decode_token(self):
        self.cache.set_decode(True)
        self.cache.begin_decode_token()

    def begin_prefill(self):
        self.cache.set_decode(False)

    def prepare_decode_layer(self, L: int, ids: List[int]):
        """Returns per-id (gu_word_off, dn_word_off) after copying any misses, plus stats."""
        moe_li = self.layer_to_moe[L]
        cache = self.cache
        ids_np = np.asarray(ids, dtype=np.int64)
        slots = cache.owner_slot[moe_li, ids_np]
        if bool((slots >= 0).all()):
            # fast vectorized all-hit path (no swap/eviction/scratch logic needed)
            rates = cache.rates_of_layer[moe_li, ids_np]
            K = len(ids)
            cache.stats['accesses'] += K; cache.stats['hits'] += K
            uniq = np.unique(rates)
            for r in uniq:
                ri = int(r); nr = int((rates == r).sum())
                cache.rate_stats[ri]['accesses'] += nr; cache.rate_stats[ri]['hits'] += nr
            if cache.adaptive and cache.decode_mode:
                cache.scores[moe_li, ids_np] += 1.0
                for r in uniq:
                    ri = int(r); m = (rates == r)
                    cache.slot_score[ri][slots[m]] += 1.0
            if cache.decode_mode:
                cache.stats['hit_rate'] = cache.stats['hits'] / max(1, cache.stats['accesses'])
            cache._parity ^= 1
            out = [(cache.gu_word_offset(int(rates[i]), int(slots[i])),
                    cache.dn_word_offset(int(rates[i]), int(slots[i]))) for i in range(K)]
            return out, None
        prep = cache.prepare_layer(moe_li, ids, cpu_cap=0, allow_swap=True)
        misses = prep['misses']
        if misses:
            st = self.copy_stream.cuda_stream
            for m in misses:
                eid = int(m['eid'])
                r = int(m['rate'])
                g = self.combos[r]
                src = self._src_off(moe_li, eid, 'w1')
                if m.get('admitted', False):
                    # admitted slots store gu+dn contiguously (dn_off = gu_off + gu_bytes);
                    # source interleaved layout is also gu||dn contiguous -> single H2D copy.
                    self.source.copy_range_to_gpu(self.cache.cache, m['gu_byte'], src,
                                                  int(g['gu_bytes']) + int(g['dn_bytes']), st)
                else:
                    self.source.copy_range_to_gpu(self.cache.cache, m['gu_byte'], src,
                                                  int(g['gu_bytes']), st)
                    self.source.copy_range_to_gpu(self.cache.cache, m['dn_byte'],
                                                  self._src_off(moe_li, eid, 'w2'),
                                                  int(g['dn_bytes']), st)
            self.copy_event.record(self.copy_stream)
            torch.cuda.current_stream().wait_event(self.copy_event)
        miss_map = {int(m['ae']): (int(m['gu_byte']) // 4, int(m['dn_byte']) // 4) for m in misses}
        out = []
        for ae, eid in enumerate(ids):
            r = int(self.rates_of_layer[moe_li, eid])
            if prep['decisions'][ae] == 0:
                slot = int(self.cache.owner_slot[moe_li, eid])
                out.append((self.cache.gu_word_offset(r, slot),
                            self.cache.dn_word_offset(r, slot)))
            else:
                out.append(miss_map[ae])
        return out, prep

    def _fast_tables_init(self):
        if hasattr(self, '_fast_owner'):
            return
        cache = self.cache
        self._fast_owner = [cache.owner_slot[l].tolist() for l in range(self.n_layers)]
        self._fast_slot_np = cache.owner_slot.copy()
        self._fast_rates = [cache.rates_of_layer[l].tolist() for l in range(self.n_layers)]
        self._fast_gu = np.zeros((self.n_layers, self.n_experts), dtype=np.int64)
        self._fast_dn = np.zeros((self.n_layers, self.n_experts), dtype=np.int64)
        self._fast_gu_bytes = np.asarray([int(g['gu_bytes']) for g in cache.rate_geoms], dtype=np.int64)
        self._fast_slot_bytes = np.asarray([int(g['slot_bytes']) for g in cache.rate_geoms], dtype=np.int64)
        self._fast_pool_base = np.asarray(cache.pool_base, dtype=np.int64)
        for l in range(self.n_layers):
            self._refresh_layer_offsets(l, init=True)

    def _refresh_layer_offsets(self, L: int, init: bool = False):
        cache = self.cache
        owner_row = cache.owner_slot[L]
        self._fast_owner[L] = owner_row.tolist()
        rates_row = cache.rates_of_layer[L]
        gu = self._fast_gu[L]; dn = self._fast_dn[L]
        for r in range(self.cache.nrates):
            idx = np.flatnonzero((rates_row == r) & (owner_row >= 0))
            if idx.size:
                base = self._fast_pool_base[r] + owner_row[idx].astype(np.int64) * self._fast_slot_bytes[r]
                gu[idx] = base // 4
                dn[idx] = (base + self._fast_gu_bytes[r]) // 4

    def _fast_tables_sync(self):
        cur = self.cache.owner_slot
        diff = np.nonzero(cur != self._fast_slot_np)
        if diff[0].size:
            for l, e in zip(diff[0].tolist(), diff[1].tolist()):
                slot = int(cur[l, e])
                self._fast_owner[l][e] = slot
                if slot >= 0:
                    r = self._fast_rates[l][e]
                    base = int(self._fast_pool_base[r]) + slot * int(self._fast_slot_bytes[r])
                    self._fast_gu[l, e] = base // 4
                    self._fast_dn[l, e] = (base + int(self._fast_gu_bytes[r])) // 4
                else:
                    self._fast_gu[l, e] = 0
                    self._fast_dn[l, e] = 0
            self._fast_slot_np = cur.copy()

    def prepare_decode_layer_fast(self, L: int, ids_np: np.ndarray):
        """Fast all-hit path using Python owner lists + precomputed offsets."""
        if not hasattr(self, '_fast_owner'):
            self._fast_tables_init()
        cache = self.cache
        moe_li = self.layer_to_moe[L]
        ids_list = ids_np.tolist()
        owner = self._fast_owner[moe_li]
        slots = [owner[e] for e in ids_list]
        if min(slots) >= 0:
            rates_l = self._fast_rates[moe_li]
            rates = [rates_l[e] for e in ids_list]
            K = len(ids_list)
            cache.stats['accesses'] += K; cache.stats['hits'] += K
            rs = cache.rate_stats
            for r in rates:
                rs[r]['accesses'] += 1; rs[r]['hits'] += 1
            if cache.adaptive and cache.decode_mode:
                scores = cache.scores[moe_li]
                for e in ids_list:
                    scores[e] += 1.0
                for r, sl in zip(rates, slots):
                    cache.slot_score[r][sl] += 1.0
            if cache.decode_mode:
                cache.stats['hit_rate'] = cache.stats['hits'] / max(1, cache.stats['accesses'])
            cache._parity ^= 1
            gu_row = self._fast_gu[moe_li]; dn_row = self._fast_dn[moe_li]
            return gu_row[ids_np], dn_row[ids_np], None
        out, prep = self.prepare_decode_layer(L, ids_list)
        self._fast_tables_sync()
        arr = np.asarray(out, dtype=np.int64)
        return arr[:, 0], arr[:, 1], prep

    def prepare_decode_layer_warm(self, L: int, ids, wait: bool = True):
        """Admit/copy only resident-eligible misses for verify prefetch (no scratch overflow).

        Returns True when H2D copies were enqueued (and, with wait=False, the caller must
        record+wait the shared copy_event once after batching all layers)."""
        if not len(ids):
            return False
        moe_li = self.layer_to_moe[L]
        cache = self.cache
        ids_np = np.asarray(ids, dtype=np.int64)
        slots = cache.owner_slot[moe_li, ids_np]
        if bool((slots >= 0).all()):
            rates = cache.rates_of_layer[moe_li, ids_np]
            K = len(ids_np)
            cache.stats['accesses'] += K; cache.stats['hits'] += K
            uniq, cnts = np.unique(rates, return_counts=True)
            for r, cn in zip(uniq.tolist(), cnts.tolist()):
                cache.rate_stats[int(r)]['accesses'] += int(cn)
                cache.rate_stats[int(r)]['hits'] += int(cn)
            if cache.adaptive and cache.decode_mode:
                cache.scores[moe_li, ids_np] += 1.0
                for r in uniq.tolist():
                    ri = int(r); m = (rates == ri)
                    cache.slot_score[ri][slots[m]] += 1.0
            if cache.decode_mode:
                cache.stats['hit_rate'] = cache.stats['hits'] / max(1, cache.stats['accesses'])
            cache._parity ^= 1
            return False
        prep = cache.prepare_layer(moe_li, ids, cpu_cap=0, allow_swap=True)
        misses = [m for m in prep['misses'] if m.get('admitted')]
        if misses:
            st = self.copy_stream.cuda_stream
            for m in misses:
                eid = int(m['eid']); r = int(m['rate']); g = self.combos[r]
                self.source.copy_range_to_gpu(self.cache.cache, m['gu_byte'],
                                              self._src_off(moe_li, eid, 'w1'),
                                              int(g['gu_bytes']) + int(g['dn_bytes']), st)
                self._cur_copy_slots.append((r, int(m['slot'])))
            if wait:
                self.copy_event.record(self.copy_stream)
                torch.cuda.current_stream().wait_event(self.copy_event)
            return True
        return False

    def poll_copy_batches(self):
        """Reap completed async cache-fill batches without blocking the compute stream."""
        if not self._pending_batches:
            return
        remain = []
        for ev, slots in self._pending_batches:
            if not ev.query():
                remain.append((ev, slots))
        if len(remain) != len(self._pending_batches):
            self._pending_batches = remain
            merged = set()
            for _, slots in remain:
                merged.update(slots)
            self._pending_slots = merged
            self._ver_copy_version += 1
            if not remain:
                self._ver_copy_pending = False

    def wait_ver_copies(self, stream=None):
        """Blocking drain used by prompt re-seeding / tests (not the decode hot path)."""
        for ev, _slots in list(self._pending_batches):
            ev.synchronize()
        if self._pending_batches:
            self._pending_batches = []
            self._pending_slots = set()
            self._ver_copy_version += 1
        if getattr(self, '_ver_copy_pending', False):
            if stream is None:
                stream = torch.cuda.current_stream()
            stream.wait_event(self.copy_event)
            self._ver_copy_pending = False

    def fetch_prefill_expert(self, L: int, eid: int) -> Tuple[int, int]:
        """Copy one expert's packed w1/w2 bytes to the staging buffers for prefill."""
        moe_li = self.layer_to_moe[L]
        r = int(self.rates_of_layer[moe_li, eid])
        g = self.combos[r]
        self.cache.stats['prefill_accesses'] += 1
        st = torch.cuda.current_stream().cuda_stream
        self.source.copy_range_to_gpu(self._prefill_w1_buf, 0, self._src_off(moe_li, eid, 'w1'),
                                      int(g['gu_bytes']), st)
        self.source.copy_range_to_gpu(self._prefill_w2_buf, 0, self._src_off(moe_li, eid, 'w2'),
                                      int(g['dn_bytes']), st)
        return 0, 0

    def ring_prefill_layer(self, moe_li: int, tasks: list, compute_cb):
        """Copy tasks ahead in multi-slot VRAM ring on copy_stream and run compute_cb."""
        G = self.ring_group
        ng = (len(tasks) + G - 1) // G
        A = max(1, min(4, self.ring_groups - 1))
        cs = self.copy_stream.cuda_stream
        compute_stream = torch.cuda.current_stream()
        def launch_copy(g):
            if g >= self.ring_groups:
                self.copy_stream.wait_event(self._ring_comp_events[g % self.ring_groups])
            base = (g % self.ring_groups) * G
            for j, task in enumerate(tasks[g * G:(g + 1) * G]):
                eid = int(task['eid']); slot = base + j
                r = int(self.rates_of_layer[moe_li, eid]); gg = self.combos[r]
                self.source.copy_range_to_gpu(self.ring_gu[slot], 0,
                                              self._src_off(moe_li, eid, 'w1'),
                                              int(gg['gu_bytes']), cs)
                self.source.copy_range_to_gpu(self.ring_dn[slot], 0,
                                              self._src_off(moe_li, eid, 'w2'),
                                              int(gg['dn_bytes']), cs)
            self._ring_copy_events[g % self.ring_groups].record(self.copy_stream)
        for g in range(min(A, ng)):
            launch_copy(g)
        for g in range(ng):
            compute_stream.wait_event(self._ring_copy_events[g % self.ring_groups])
            base = (g % self.ring_groups) * G
            for j, task in enumerate(tasks[g * G:(g + 1) * G]):
                eid = int(task['eid']); slot = base + j
                r = int(self.rates_of_layer[moe_li, eid]); gg = self.combos[r]
                ngu = int(gg['gu_bytes']) // 4
                ndn = int(gg['dn_bytes']) // 4
                pv1 = self.ring_gu[slot].view(torch.uint32)[:ngu]
                pv2 = self.ring_dn[slot].view(torch.uint32)[:ndn]
                compute_cb(task, pv1, pv2)
            self._ring_comp_events[g % self.ring_groups].record(compute_stream)
            h = g + A
            if h < ng:
                launch_copy(h)

    def stats_summary(self) -> dict:
        s = dict(self.stats)
        cs = self.cache.summary()
        s.update(cs)
        hits = int(cs.get('hits', 0)); misses = int(cs.get('misses', 0))
        s['n_hits'] = hits
        s['n_misses'] = misses
        s['adaptive_hit_pct'] = round(100.0 * hits / max(1, hits + misses), 3)
        si = getattr(self.source, 'inner', None)
        s['source_bytes'] = int(getattr(si if si is not None else self.source, 'n_bytes', 0) or 0)
        s['source_reads'] = int(getattr(si if si is not None else self.source, 'n_reads', 0) or 0)
        if getattr(self, 'tiered', False):
            s['tier_reads'] = [int(x) for x in getattr(self.source, 'tier_reads', [0, 0, 0])]
            s['tier_bytes'] = [int(x) for x in getattr(self.source, 'tier_bytes', [0, 0, 0])]
            s['tier_access'] = [int(x) for x in getattr(self, 'tier_access', [0, 0, 0])]
        return s

    def close(self):
        self.source.close()


class _NemoGraphBundle:
    def __init__(self, eng, dense_graphs, moe_pre, final_graph, layers_short=None, layers_long=None):
        self.eng = eng
        self.dense_graphs = dense_graphs
        self.moe_pre = moe_pre
        self.final_graph = final_graph
        self.layers_short = layers_short
        self.layers_long = layers_long
    def replay(self):
        self.eng._run_graph_token(int(self.eng._pending_tok))

class NemoChonkEngine:
    def __init__(self, ckpt_dir, max_ctx=32768, kv_dtype='bf16', verbose=False,
                 offload='none', vram_budget_gb=None, ram_budget_gb=None,
                 offload_cpu_threads=0, prefill_head_alias=False, engram_direct_io=False,
                 offload_experts=None, offload_admit_margin=0.0, offload_policy=None,
                 build_dir=None, kernel_build_dir=None, gemv_build_root=None,
                 tokenizer_dir=None, prefill_chunk_size=2048, lookup=None,
                 spec_mode=None, **kwargs):
        t0 = time.time()
        self.ckpt = Path(ckpt_dir)
        self.spec_mode = spec_mode
        self.verbose = bool(verbose)
        self.wcfg = json.loads((self.ckpt / 'welq_config.json').read_text())
        if self.wcfg.get('model_family') != 'nemochonk':
            raise ValueError(f"expected model_family='nemochonk', got {self.wcfg.get('model_family')!r}")
        self.cfg = NemoChonkTextConfig.from_dict(self.wcfg['config'])
        self.specs = self.cfg.layer_specs
        self.n_layers = len(self.specs)
        assert self.n_layers == N_LAYERS
        self.dev = DEV
        self.max_ctx = int(max_ctx)
        self.kv_dtype = str(kv_dtype)
        if self.kv_dtype not in ('bf16', 'fp8', 'int4', 'fp32'):
            raise ValueError(f'unsupported kv_dtype {kv_dtype!r}')
        self.kv_mode = {'bf16': 0, 'fp8': 1, 'int4': 2, 'fp32': 3}[self.kv_dtype]
        self.tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir else (
            self.ckpt / self.wcfg.get('tokenizer_subdir', 'tokenizer'))
        self._offload_cfg = _offload_config(offload, vram_budget_gb, ram_budget_gb,
                                            offload_cpu_threads, prefill_head_alias,
                                            engram_direct_io, offload_experts,
                                            offload_admit_margin, offload_policy)
        req_mode = str(offload or 'none').lower()
        if req_mode not in ('none', 'auto', 'hybrid', 'pcie', 'disk', 'tiered'):
            raise ValueError(f'unsupported offload mode {offload!r}')
        self.offload_mode = req_mode
        self.offload = None
        self._source = None
        self._arena = None
        self._store = None
        self._tier_ctx = None
        self.ext = get_nemochonk_ext(kernel_build_dir or build_dir)
        gemv_root = Path(gemv_build_root) if gemv_build_root else Path(
            os.environ.get('WELQ_GEMV_BUILD_DIR', str(ROOT / '.welq_build' / 'nemochonk_gemv')))
        self.gemv = {7: _get_gemv_ext(1 << 7, str(gemv_root / 'l7')),
                     10: _get_gemv_ext(1 << 10, str(gemv_root / 'l10'))}
        self.luts_u16 = {}
        self.luts_f32 = {}
        self.luts_signed_u16 = {}
        for nl in (128, 1024):
            _m = build_lut(nl).view(np.uint16).copy()
            self.luts_u16[nl] = torch.from_numpy(np.ascontiguousarray(_m)).to(self.dev).contiguous()
            self.luts_signed_u16[nl] = torch.from_numpy(
                np.ascontiguousarray(np.concatenate([_m, (_m ^ np.uint16(0x8000)).astype(np.uint16)]))
            ).to(self.dev).contiguous()
            self.luts_f32[nl] = torch.from_numpy(
                np.ascontiguousarray(build_lut(nl).astype('float32').copy())).to(self.dev).contiguous()
        self.tabs_direct = {nl: build_direct_pair_table(nl).to(self.dev).contiguous()
                            for nl in (128, 1024)}
        # deterministic signs (seed 42) for all matrix dims used by WELQ
        self.signs = {}
        for n in (768, 1536, 3072, 4096, 4096, 4608, 9216, 12288, 256):
            if n not in self.signs:
                self.signs[n] = deterministic_signs(n, 42, self.dev).float().contiguous()
        # buffers
        self.partials = torch.empty(2_000_000, dtype=torch.float32, device=self.dev)
        self._dense_counters = torch.zeros(256, dtype=torch.int32, device=self.dev)
        self._gdp_pw_counters = torch.zeros(2, dtype=torch.int32, device=self.dev)
        self._gate_logits_buf = torch.empty(512, dtype=torch.float32, device=self.dev)
        self.xrot_buf = torch.empty(8 * 12288 + 256, dtype=torch.float32, device=self.dev)
        self.xrot_buf2 = torch.empty(8 * 12288 + 256, dtype=torch.float32, device=self.dev)
        self.xp_buf = torch.empty(8 * (12288 // 2) + 16, dtype=torch.int32, device=self.dev)
        self.dequant_scratch = torch.empty(12288 * 3072 + 1024, dtype=torch.float16, device=self.dev)
        self.sa_scores = torch.empty(self.max_ctx, dtype=torch.float32, device=self.dev)
        self.sa_keep = torch.empty(self.max_ctx, dtype=torch.uint8, device=self.dev)
        self.sa_idx = torch.empty(self.max_ctx, dtype=torch.int32, device=self.dev)
        self.sa_count = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.attn_buf = torch.empty(4096, dtype=torch.float32, device=self.dev)
        self.out_expert = torch.empty(8 * 4096, dtype=torch.float32, device=self.dev)
        self.out_expert2 = torch.empty(8 * 4096, dtype=torch.float32, device=self.dev)
        self._empty_u8 = torch.empty(0, dtype=torch.uint8, device=self.dev)
        self._empty_f32 = torch.empty(0, dtype=torch.float32, device=self.dev)
        self._tok_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self._pending_tok = 0
        self.graph = None
        self.captured = False
        self._graph_static_ready = False
        self._graph_capture = False
        self._graph_pool = None
        self._graph_bundle = None
        self.logits = torch.zeros(VOCAB, dtype=torch.float32, device=self.dev)
        self.pos = 0
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.taps = None
        self._prefill_active = False
        self.last_prefill_s = 0.0

        # ---- pre-scan layer files: expert layout / offload scan ----
        layer_paths = [self.ckpt / f'layer_{L:02d}.safetensors' for L in range(self.n_layers)]
        missing = [str(p) for p in layer_paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f'checkpoint incomplete; missing {len(missing)} layer files e.g. {missing[:3]}')
        layer_infos = [_load_layer_info(p) for p in layer_paths]
        _dg = _dense_gpu_bytes_from_files(layer_paths) or _dense_gpu_bytes_from_infos(layer_infos)
        self._dense8_trunk = bool(_dg > _DENSE_GPU_BASELINE_BYTES + (64 << 20))
        self.scan = self._prescan(layer_infos)
        # batched generic MoE kernels: 8/16 split-K keeps partial traffic small while
        # still filling 60 blocks per launch (validated sweep: 15.8->14.5 ms/token).
        for _co in self.scan['combos']:
            _w1 = _co['w1']; _w2 = _co['w2']
            _w1['sk1'] = 8
            _w1['grid1'] = max(1, ((int(_w1['M']) // 256) * 8 + 7) // 8)
            _w2['sk1'] = 16
            _w2['grid1'] = max(1, ((int(_w2['M']) // 256) * 16 + 7) // 8)
        self._max_grid1 = max(int(c['w1']['grid1']) for c in self.scan['combos'])
        self._max_grid2 = max(int(c['w2']['grid1']) for c in self.scan['combos'])
        n_expert_bytes = int(self.scan['layout'].total_bytes)
        # reusable prefill batch buffers
        self._pb_max_rows = 64
        self._pb_xrot = torch.empty(self._pb_max_rows * 4096, dtype=torch.float32, device=self.dev)
        self._pb_xp = torch.empty(self._pb_max_rows * (4096 // 2), dtype=torch.uint32, device=self.dev)
        max_part = 0
        for c in self.scan['combos']:
            for dn_ in ('w1', 'w2'):
                wm = c[dn_]
                max_part = max(max_part, self._pb_max_rows * int(wm['sk8']) * int(wm['M']))
        self._pb_part = torch.empty(max_part, dtype=torch.float32, device=self.dev)
        self._pb_out = {}

        # ---- decide offload mode / prepare store ----
        req = str(offload or 'none').lower()
        if req == 'none':
            props = torch.cuda.get_device_properties(self.dev)
            if n_expert_bytes > int(props.total_memory * 0.70):
                raise RuntimeError(
                    f'--offload none cannot fit NemoChonk experts ({n_expert_bytes/2**30:.2f} GiB) '
                    f'in {props.total_memory/2**30:.1f} GiB VRAM; use --offload hybrid/auto')
            self._offload_active = False
        else:
            self._offload_active = True
            self.offload_mode = 'hybrid' if req == 'auto' else req
            ram_b = self._offload_cfg.ram_budget_bytes
            if self._offload_cfg.mode == 'disk':
                exp_path = (_offload_exp_path(self._offload_cfg, self.ckpt))
                self.scan['experts_path'] = str(exp_path)
                if exp_path.exists() and exp_path.stat().st_size == self.scan['layout'].total_bytes:
                    self._store = None
                else:
                    self._store = DiskPackWriter(self.scan['layout'], exp_path)
            elif self.offload_mode == 'tiered':
                self._setup_tiered_before_layers(verbose=verbose, layer_infos=layer_infos,
                                                 layer_paths=layer_paths)
            else:
                if ram_b is not None and n_expert_bytes > ram_b:
                    raise RuntimeError(f'expert arena {n_expert_bytes/2**30:.2f} GiB > --ram-budget-gb '
                                       f'{self._offload_cfg.ram_budget_gb}')
                try:
                    self._arena = HostArena(list(self.scan['layout'].layer_spans))
                except Exception as e:
                    if verbose:
                        print(f'[nemochonk_engine] pinned arena failed ({type(e).__name__}: {e}); '
                              f'using pageable CPU arena', flush=True)
                    self._arena = _FallbackArena(self.scan['layout'].layer_spans)
        self._prefill_w1_buf = torch.empty(max(c['gu_bytes'] for c in self.scan['combos']),
                                           dtype=torch.uint8, device=self.dev)
        self._prefill_w2_buf = torch.empty(max(c['dn_bytes'] for c in self.scan['combos']),
                                           dtype=torch.uint8, device=self.dev)

        # ---- non-layer weights ----
        self._load_nonlayer()
        # ---- layers ----
        self.layers = []
        self._moe_layer_count = 0
        for L in range(self.n_layers):
            self._load_layer(L, layer_paths[L], layer_infos[L])
            if verbose and (L + 1) % 8 == 0:
                print(f'[nemochonk_engine] loaded {L+1}/40 wall {time.time()-t0:.1f}s '
                      f'vram {torch.cuda.memory_allocated()/2**30:.2f} GiB rss {_rss_gib():.2f} GiB',
                      flush=True)
        # ---- finish arena/disk + create adaptive cache ----
        if self._store is not None:
            self._store.close()
            self._store = None
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        if self._offload_active:
            layout = self.scan['layout']
            if self.offload_mode == 'tiered':
                ctx = self._tier_ctx
                ctx['layer_writer'].close()
                disk_src = None
                if ctx['placement']['n_t3'] > 0:
                    disk_src = DiskExpertSource(ctx['pack_path'],
                        max_chunk_bytes=max(max(int(c['gu_bytes']) + int(c['dn_bytes'])
                                                for c in self.scan['combos']),
                                            max(c['gu_bytes'] for c in self.scan['combos']),
                                            max(c['dn_bytes'] for c in self.scan['combos'])),
                        ring_slots=16)
                src = TieredExpertSource(layout, self.scan, ctx['placement'], ctx['cache'],
                                         ctx['t2_arena'], disk_src, verbose=verbose,
                                         t1_bufs=ctx['t1_bufs'])
                self._source = src
                base_reserved = int(torch.cuda.memory_reserved())
                self.offload = NemoChonkOffload(self._offload_cfg, self.offload_mode, self.scan,
                                                layout, src, base_reserved, verbose=verbose,
                                                cache=ctx['cache'], skip_preload=True)
                if verbose:
                    pl = ctx['placement']
                    print(f"[nemochonk.tiered] T1={pl['n_t1']}exp/{pl['bytes_t1']/2**30:.3f}GiB "
                          f"T2={pl['n_t2']}exp/{pl['bytes_t2']/2**30:.3f}GiB "
                          f"T3={pl['n_t3']}exp/{pl['bytes_t3']/2**30:.3f}GiB "
                          f"RSS={_rss_gib():.2f}GiB cache={ctx['cache'].total_bytes/2**30:.3f}GiB "
                          f"extra={0.0 if ctx.get('extra_cache') is None else ctx['extra_cache'].total_bytes/2**30:.3f}GiB",
                          flush=True)
            else:
                if self.offload_mode == 'disk':
                    src = _NemoExpertSource('disk', self.scan['experts_path'],
                                            max_chunk_bytes=max(max(c['gu_bytes'] for c in self.scan['combos']),
                                                                max(c['dn_bytes'] for c in self.scan['combos'])))
                else:
                    if isinstance(self._arena, HostArena):
                        src = _NemoExpertSource('pinned', self._arena,
                                                max_chunk_bytes=layout.max_layer_bytes)
                    else:
                        src = _NemoExpertSource('pageable', self._arena,
                                                max_chunk_bytes=layout.max_layer_bytes)
                self._source = src
                base_reserved = int(torch.cuda.memory_reserved())
                try:
                    self.offload = NemoChonkOffload(self._offload_cfg, self.offload_mode, self.scan,
                                                    layout, src, base_reserved, verbose=verbose)
                except Exception:
                    if self.offload_mode == 'disk' and self._offload_cfg.vram_budget_gb is not None:
                        raise
                    raise
            # attach prefill scratch hooks into offload for fetch_prefill_expert
            self.offload._prefill_w1_buf = self._prefill_w1_buf
            self.offload._prefill_w2_buf = self._prefill_w2_buf
        if verbose:
            print(f'[nemochonk_engine] ready {time.time()-t0:.1f}s vram '
                  f'{torch.cuda.memory_allocated()/2**30:.2f} GiB reserved '
                  f'{torch.cuda.memory_reserved()/2**30:.2f} GiB rss {_rss_gib():.2f} GiB', flush=True)
        # default fast-path controls (prompt-seeded expert cache + deferred
        # verify cache update overlap; both are exact and disableable)
        self._pf_seed_cache = os.environ.get('WELQ_PF_SEED_CACHE', '1') != '0'
        self._pf_seed_last_sig = None
        self._pf_seed_gen = None
        self._ver_defer_update = os.environ.get('WELQ_VER_DEFER_UPDATE', '1') != '0'
        self._ver_gridn = int(os.environ.get('WELQ_VER_GRIDN', '4') or 0)
        self._attn_splits = max(1, min(16, int(os.environ.get('WELQ_ATTN_SPLITS', '4') or 4)))
        # exp158 tuning switches (defaults preserve the verified fast path):
        # tiled MR int8/int6 kernels share activations in LDS, grouped verify MoE
        # reuses decoded expert rows across tokens sharing an expert.
        self._ver_tiled = os.environ.get('WELQ_VER_TILED', '0') != '0'
        self._ver_int8_kernel = os.environ.get('WELQ_VER_KERNEL', 'auto').lower()
        self._ver_group_moe = os.environ.get('WELQ_VER_GROUP_MOE', '1') != '0'
        self._ver_t2_prefetch = False
        self._ver_t2_scratch = None
        self._ver_t2_stride = 0
        # exp158: prompt-adaptive dynamic T1 refit from observed verify routes.
        self._dyn_slot_caps = None
        self._dyn_refit_scores = None
        self._dyn_refit_calls = 0
        self._ver_routes_pending = False
        # Optional synchronous per-verify route/tier stats.  Off by default:
        # syncing T1/T2 stats on the T3=0 fast path drains the verify graph and
        # destroys speculative decode throughput.  T3>0 still checks exact routes.
        self._ver_tier_stats = os.environ.get('WELQ_VER_TIER_STATS', '0') != '0'
        # Optional decode MoE row-kernel gridn override (0 = 64 // top-k).
        self._moe_gridn_override = int(os.environ.get('WELQ_MOE_GRIDN', '0') or 0)
        self.lookup_engine = None
        if lookup:
            from welq.spec.lookup import LookupEngine
            self.lookup_engine = LookupEngine(mode='on' if lookup in (True, 'on') else 'auto',
                                             offloaded=bool(self._offload_active))
        self.load_s = round(time.time() - t0, 2)
        self.reset_state()

    # universal lookup history hooks (exp152; no-hijack when not used by a spec session)
    def lookup_reset(self, ids):
        if self.lookup_engine is not None:
            self.lookup_engine.reset(ids)
        return self.lookup_engine

    def lookup_append(self, ids):
        if self.lookup_engine is not None:
            self.lookup_engine.append(ids)

    def lookup_propose(self, pending, neural_draft=None, max_k=None):
        if self.lookup_engine is None: return None
        return self.lookup_engine.propose(int(pending), neural_draft=neural_draft, max_k=max_k)

    def lookup_stats(self):
        return None if self.lookup_engine is None else self.lookup_engine.stats()

    # ------------------------------------------------------------------ scan
    def _prescan(self, layer_infos: List[dict]) -> dict:
        infos = layer_infos
        moe_Ls = [L for L in range(self.n_layers) if self.specs[L]['ffn_type'] == 'moe']
        layer_to_moe = {L: i for i, L in enumerate(moe_Ls)}
        combo_map = {}
        combos = []
        rates_of_layer = np.zeros((len(moe_Ls), N_EXPERTS), dtype=np.int32)
        spans = []
        off_w1 = []
        off_w2 = []
        combo_of_layer = []
        for mi, L in enumerate(moe_Ls):
            info = infos[L]
            exp = info['experts']
            # per direction: map eid -> rate group
            gmap = {'w1': {}, 'w2': {}}
            grp_bytes = {}
            for d, (M, N) in (('w1', (4096, 768)), ('w2', (768, 4096))):
                for rate_s, gi in exp[d].items():
                    eids = list(gi['expert_ids'])
                    k = int(gi['k']); nt = M // 256; ncg = N // 8
                    nbytes = nt * ncg * 32 * k * 4
                    grp_bytes[(d, rate_s)] = nbytes
                    for eid in eids:
                        gmap[d][int(eid)] = rate_s
            # combo per expert
            row = np.zeros(N_EXPERTS, dtype=np.int32)
            combo_of_e = np.zeros(N_EXPERTS, dtype=np.int32)
            for eid in range(N_EXPERTS):
                r1 = gmap['w1'][eid]; r2 = gmap['w2'][eid]
                if r1 not in exp['w1'] or r2 not in exp['w2']:
                    raise RuntimeError(f'layer {L} expert {eid} missing rate group')
                key = (r1, r2)
                if key not in combo_map:
                    g1 = exp['w1'][r1]; g2 = exp['w2'][r2]
                    combo_map[key] = len(combos)
                    combos.append(dict(
                        name=f'{r1}/{r2}', rate1=r1, rate2=r2,
                        gu_bytes=int(grp_bytes[('w1', r1)]),
                        dn_bytes=int(grp_bytes[('w2', r2)]),
                        w1=dict(M=4096, N=768, k=int(g1['k']), L=int(g1['L']), n_lut=int(g1['n_lut'])),
                        w2=dict(M=768, N=4096, k=int(g2['k']), L=int(g2['L']), n_lut=int(g2['n_lut'])),
                    ))
                ci = combo_map[key]
                row[eid] = ci
                combo_of_e[eid] = ci
            rates_of_layer[mi] = row
            combo_of_layer.append(combo_of_e)
            ow1 = np.zeros(N_EXPERTS, dtype=np.int64)
            ow2 = np.zeros(N_EXPERTS, dtype=np.int64)
            cur = 0
            for eid in range(N_EXPERTS):
                # exp156 interleaved per-expert pair (w1 bytes then w2 bytes) for single-pass prefill H2D
                ow1[eid] = cur; cur += grp_bytes[('w1', gmap['w1'][eid])]
                ow2[eid] = cur; cur += grp_bytes[('w2', gmap['w2'][eid])]
            off_w1.append(ow1); off_w2.append(ow2)
            spans.append((cur, 0))
        layout = LayerLayout(spans)
        # both directions address the same interleaved layer blob base; off_w2 already includes gu bytes
        layout.layer_off_dn = list(layout.layer_off_gu)
        # cache engine helper metadata on combos (sk/grid per MR for direct lds64)
        for ci, c in enumerate(combos):
            for d in ('w1', 'w2'):
                wm = c[d]
                M, N, k, L, nl = wm['M'], wm['N'], wm['k'], wm['L'], wm['n_lut']
                wm['logn'] = 7 if nl == 128 else 10
                wm['blk'] = choose_blk(N)
                wbytes = (M // 256) * (N // 8) * 32 * k * 4
                wm['sk1'], wm['grid1'] = _select_cfg(M, N, wbytes, MR=1, direct=True)
                wm['sk8'], wm['grid8'] = _select_cfg(M, N, wbytes, MR=8, direct=True)
        return dict(moe_Ls=moe_Ls, layer_to_moe=layer_to_moe, combos=combos,
                    rates_of_layer=rates_of_layer, spans=spans,
                    layout=layout, off_w1=off_w1, off_w2=off_w2,
                    combo_of_layer=combo_of_layer,
                    seed_scores=np.ones((len(moe_Ls), N_EXPERTS), dtype=np.float32))

    def _fixed_trunk_extra_bytes(self, layer_infos=None, layer_paths=None) -> int:
        extra = 0
        if layer_paths:
            dense_gpu = _dense_gpu_bytes_from_files(layer_paths)
            if dense_gpu <= 0 and layer_infos:
                dense_gpu = _dense_gpu_bytes_from_infos(layer_infos)
        elif layer_infos:
            dense_gpu = _dense_gpu_bytes_from_infos(layer_infos)
        else:
            dense_gpu = 0
        if dense_gpu:
            extra += max(0, int(dense_gpu) - _DENSE_GPU_BASELINE_BYTES)
        if getattr(self._offload_cfg, 'prefill_head_alias', False):
            lm_gpu = 0; lm_base = 0
        else:
            lm_gpu = _lm_head_gpu_bytes(self.ckpt)
            lm_base = _LM_GPU_BASELINE_BYTES
        extra += max(0, int(lm_gpu) - int(lm_base))
        return int(extra)

    def _setup_tiered_before_layers(self, verbose=False, layer_infos=None, layer_paths=None):
        req_freq = os.environ.get('WELQ_NEMO_FREQ') or os.environ.get('WELQ_NEMO_EXPERT_FREQ')
        freq_path = req_freq
        if not freq_path:
            for cand in (self.ckpt / 'expert_freq.npy', self.ckpt.parent / 'expert_freq.npy'):
                if Path(cand).exists():
                    freq_path = str(cand); break
        freq = load_expert_freq(freq_path, self.scan['moe_Ls'],
                                n_layers=self.n_layers, n_experts=N_EXPERTS, verbose=verbose)
        combos = self.scan['combos']
        nrates = len(combos)
        ft = np.asarray(freq, dtype=np.float64)
        fixed_extra_bytes = self._fixed_trunk_extra_bytes(layer_infos, layer_paths)
        fixed_extra_gib = fixed_extra_bytes / float(2**30)
        # Dynamic T1 capacity from the actual device size, workspace reserve,
        # fixed-trunk upgrade footprint (dense8 + lm8) and context prefill/KV.
        t1_env = os.environ.get('WELQ_TIER1_GIB')
        if t1_env is not None:
            t1_cap_bytes = int(float(t1_env) * 2**30)
        else:
            props = torch.cuda.get_device_properties(self.dev)
            total_gib = float(props.total_memory) / 2**30
            n_sparse = sum(1 for sp in self.specs if sp.get('mixer_type') == 'sparse_mqa')
            kv_bpt = {0: 1024, 1: 512, 2: 256, 3: 2048}.get(int(self.kv_mode), 1024)
            ctx_extra_gib = max(0, int(self.max_ctx) - 8192) * n_sparse * kv_bpt / (2**30)
            reserve_gib = (float(os.environ.get('WELQ_TIER_RUNTIME_RESERVE_GIB', '7.70'))
                           + fixed_extra_gib + ctx_extra_gib)
            t1_place_gib = max(0.50, total_gib - reserve_gib)
            t1_place_gib = min(t1_place_gib, 8.20)
            t1_cap_bytes = int(t1_place_gib * 2**30)
        trim_env = os.environ.get('WELQ_TIER_T1_TRIM_GIB', '0.90')
        trim_bytes = max(0, int(float(trim_env) * 2**30))
        trim_bytes = min(trim_bytes, max(0, t1_cap_bytes // 2))
        main_bytes = t1_cap_bytes - trim_bytes
        ram_b = self._offload_cfg.ram_budget_bytes
        if ram_b is None:
            ram_b = int(float(os.environ.get('WELQ_TIER2_GIB', '22.0')) * 2**30)
        pl = plan_flat_tier(self.scan, freq, main_bytes, trim_bytes, int(ram_b))
        # dense8 + lm8: the fixed trunk grew and T1 shrank; keep the full expert
        # set in T2 (T3=0) by letting the host arena grow to the exact remainder
        # when it stays inside the 26.5 GiB RSS envelope.
        if fixed_extra_bytes > 0 and int(pl['n_t3']) > 0:
            pl_full = plan_flat_tier(self.scan, freq, main_bytes, trim_bytes, 1 << 60)
            if int(pl_full['n_t3']) == 0 and int(pl_full['t2_total_bytes']) <= int(24.0 * 2**30):
                ram_b = int(pl_full['t2_total_bytes'])
                pl = pl_full
        # round byte allocations to 4 so .view(torch.uint32) base-pointer words
        # are valid when prefill builds its unified word-addressing descriptor.
        t1_bufs = [torch.empty(((int(cap) + 3) // 4) * 4, dtype=torch.uint8, device=self.dev)
                   for cap in pl['t1_caps'] if cap > 0]
        # map slab ids to the compact tensor list (cap=0 slabs are omitted)
        remap = []; k = 0
        for cap in pl['t1_caps']:
            if cap > 0:
                remap.append(k); k += 1
            else:
                remap.append(-1)
        if -1 in remap:
            bid = pl['t1_buf_id']; off = pl['t1_byte_off']
            for li in range(bid.shape[0]):
                for eid in range(bid.shape[1]):
                    if bid[li, eid] >= 0:
                        bid[li, eid] = remap[int(bid[li, eid])]
        pl['t1_caps'] = [int(c) for c in pl['t1_caps'] if c > 0]
        t2_need = int(pl['t2_total_bytes'])
        spare = int(float(os.environ.get('WELQ_TIER2_SPARE_GIB', '1.25')) * 2**30)
        arena_bytes = ((t2_need + spare + 4095) // 4096) * 4096 if t2_need > 0 else 0
        t2_arena = PinnedArena(arena_bytes) if arena_bytes > 0 else None
        layout = self.scan['layout']
        pack_path = self._offload_cfg.experts_path or os.environ.get('WELQ_OFFLOAD_EXPERTS')
        if not pack_path:
            pack_path = str(Path.cwd() / f'welq_nemochonk_tier3_{self.ckpt.name}.experts')
        pack_path = Path(pack_path)
        if pl['n_t3'] == 0:
            writer = None
        elif check_tiered_pack(pack_path, layout, pl['tier_of']):
            writer = None
        else:
            writer = TieredPackWriter(pack_path, layout.total_bytes)
        cache = FlatTierCache(combos, len(self.scan['moe_Ls']), N_EXPERTS,
                              self.scan['rates_of_layer'], int(pl['bytes_t1']), device=self.dev)
        t1_free = [RangeAllocator() for _ in range(len(t1_bufs))]
        for bid, cap in enumerate(pl['t1_caps']):
            if bid < len(t1_free):
                slack = int(cap) - int(pl['t1_used'][bid])
                if slack > 0:
                    t1_free[bid].add(int(pl['t1_used'][bid]), slack)
        ctx = dict(freq=freq, placement=pl, cache=cache, t1_bufs=t1_bufs,
                   t1_free=t1_free, t2_arena=t2_arena, t2_arena_bytes=arena_bytes,
                   pack_path=pack_path, writer=writer,
                   t1_target_bytes=int(t1_cap_bytes), t1_trim_bytes=int(trim_bytes))
        self._tier_ctx = ctx
        self._tier_placement = pl
        self._tier_of_np = pl['tier_of']
        self._tier_has_t3 = bool(pl['n_t3'] > 0)
        self._dflash_reserved = False
        ctx['layer_writer'] = TieredLayerWriter(self, pl, t1_bufs, t2_arena, pack_path,
                                                writer if writer is not None else None)
        if verbose:
            print(f"[nemochonk.tiered] setup fixed_extra={fixed_extra_gib:.3f}GiB "
                  f"T1={pl['n_t1']}exp/{pl['bytes_t1']/2**30:.3f}GiB "
                  f"slabs={[round(c/2**30,3) for c in pl['t1_caps']]} "
                  f"T2={pl['n_t2']}exp/{pl['bytes_t2']/2**30:.3f}GiB(T2cap={ram_b/2**30:.2f},"
                  f"arena={arena_bytes/2**30:.2f}) "
                  f"T3={pl['n_t3']}exp/{pl['bytes_t3']/2**30:.3f}GiB pack={pack_path} "
                  f"reuse={writer is None}", flush=True)

    # --------------------------------------------------------------- loading
    def _load_nonlayer(self):
        from safetensors.torch import load_file as st_load
        ck = self.ckpt
        emb = st_load(str(ck / 'embed_tokens.safetensors'), device='cpu')
        self.embed_cpu = emb['embed_tokens.weight'].to('cpu', dtype=torch.bfloat16).contiguous()
        self.embed_bf16 = None
        assert tuple(self.embed_cpu.shape) == (VOCAB, HIDDEN)
        del emb
        fin = st_load(str(ck / 'final.safetensors'), device='cpu')
        self.final_norm = fin['norm.weight'].to(self.dev, dtype=torch.float32).contiguous()
        self.readout_logit = fin['wide_residual_readout.read_logit'].to(
            self.dev, dtype=torch.float32).contiguous()
        del fin
        # Optional INT6 or INT8 lm_head, selected from the safetensors metadata/keys.
        with safe_open(str(ck / 'lm_head.safetensors'), framework='pt', device='cpu') as lmf:
            lmd = dict(lmf.metadata() or {})
            lkey = None; skey = None
            for kk in list(lmf.keys()):
                kl = kk.lower()
                if lkey is None and ('payload' in kl or kl.endswith('.q') or kl.endswith('weight')):
                    lkey = kk
                if skey is None and 'scale' in kl:
                    skey = kk
            if lkey is None or skey is None:
                raise ValueError(f'unsupported lm_head tensors: {list(lmf.keys())}')
            wt = lmf.get_tensor(lkey)
            sc = lmf.get_tensor(skey).to('cpu', dtype=torch.float16).contiguous()
        fmt_meta = ' '.join(str(v) for v in lmd.values()).lower()
        is_int8 = (wt.dtype == torch.int8) or ('int8' in fmt_meta) or (
            wt.dtype == torch.uint8 and tuple(wt.shape) == (VOCAB, HIDDEN))
        if is_int8:
            q_cpu = wt.to('cpu').contiguous()
            if q_cpu.dtype == torch.uint8:
                q_cpu = q_cpu.view(torch.int8)
            elif q_cpu.dtype != torch.int8:
                q_cpu = q_cpu.to(torch.int8)
            assert tuple(q_cpu.shape) == (VOCAB, HIDDEN), q_cpu.shape
            self.lm_format = 'int8'
            payload_cpu = None
        else:
            payload_cpu = wt.to('cpu', dtype=torch.uint8).contiguous()
            assert tuple(payload_cpu.shape) == (VOCAB, HIDDEN * 6 // 8), payload_cpu.shape
            self.lm_format = 'int6'
            q_cpu = None
        sc = sc.reshape(-1).contiguous()
        assert tuple(sc.shape) == (VOCAB,), sc.shape
        self._head_alias = bool(getattr(self._offload_cfg, 'prefill_head_alias', False))
        self._lm_payload_host = None; self._lm_scales_host = None
        self._lm_q_host = None; self._lm_scale_host = None
        self.lm_payload = None; self.lm_scales = None
        self.lm_q = None; self.lm_scale = None
        if self.lm_format == 'int8':
            if self._head_alias:
                self._lm_q_host = q_cpu.pin_memory()
                self._lm_scale_host = sc.pin_memory()
            else:
                self.lm_q = q_cpu.to(self.dev).contiguous()
                self.lm_scale = sc.to(self.dev).contiguous()
        else:
            if self._head_alias:
                self._lm_payload_host = payload_cpu.pin_memory()
                self._lm_scales_host = sc.pin_memory()
            else:
                self.lm_payload = payload_cpu.to(self.dev).contiguous()
                self.lm_scales = sc.to(self.dev).contiguous()
        del wt, sc, q_cpu, payload_cpu

    def _load_layer(self, L: int, path: Path, info: dict):
        raw, dense_entries, expert_groups, _info = read_layer_file(path)
        spec = self.specs[L]
        lay = dict(L=L, spec=spec, raw={}, dense={}, exp=None)
        # raw exact tensors -> float32 on GPU
        for rel, t in raw.items():
            lay['raw'][rel] = t.to(self.dev, dtype=torch.float32).contiguous()
        # dense entries -> GPU representations
        for rel, e in dense_entries.items():
            kind = e['kind']
            if kind == 'welq':
                M, N = int(e['M']), int(e['N'])
                k, Lc, nl = int(e['k']), int(e['L']), int(e['n_lut'])
                logn = 7 if nl == 128 else 10
                delta = float(e['Delta'].float().reshape(-1)[0])
                su_scaled = (e['su'].float().reshape(-1).to(self.dev) * delta).contiguous()
                sv = e['sv'].float().reshape(-1).to(self.dev).contiguous()
                packed = e['packed'].to(self.dev).contiguous()
                # exp157: splitk=8 measured fastest for MR4/MR8 verify across all dense shapes
                sk = 8
                de = dict(kind='welq', M=M, N=N, k=k, L=Lc, n_lut=nl, logn=logn,
                          blk=choose_blk(N), packed=packed, su=su_scaled, sv=sv,
                          dout=self.signs[M], din=self.signs[N], splitk=sk,
                          lut=self.luts_u16[nl], lut_signed=self.luts_signed_u16[nl],
                          lut_f32=self.luts_f32[nl])
                lay['dense'][rel] = de
            elif kind == 'int8':
                qt = e['q'].to('cpu')
                if qt.dtype == torch.uint8:
                    qt = qt.view(torch.int8)
                q = qt.to(self.dev, dtype=torch.int8).contiguous()
                scale = e['scale'].to(self.dev, dtype=torch.float16).reshape(-1).contiguous()
                if e.get('shape') is not None:
                    M, N = int(e['shape'][0]), int(e['shape'][1])
                else:
                    M, N = int(q.shape[0]), int(q.shape[1])
                assert tuple(q.shape) == (M, N) and int(scale.numel()) == M, (rel, q.shape, scale.shape)
                lay['dense'][rel] = dict(kind='int8', q=q, scale=scale, M=M, N=N)
            elif kind == 'int6':
                payload = e['payload'].to(self.dev, dtype=torch.uint8).contiguous()
                scale = e['scale'].to(self.dev, dtype=torch.float16).reshape(-1).contiguous()
                M, N = int(e['shape'][0]), int(e['shape'][1])
                lay['dense'][rel] = dict(kind='int6', payload=payload, scale=scale, M=M, N=N)
            else:
                raise ValueError(kind)
        # raw-derived concatenated conv weights for GDP
        if spec['mixer_type'] == 'gdp':
            qc = lay['raw']['mixer.q_conv1d']; kc = lay['raw']['mixer.k_conv1d']
            vc = lay['raw']['mixer.v_conv1d']
            lay['w_conv'] = torch.cat([qc, kc, vc], dim=0).contiguous()
            lay['conv_state'] = torch.zeros((DTOT, 3), dtype=torch.float32, device=self.dev)
            lay['recur_state'] = torch.zeros((24, 64, 128), dtype=torch.float32, device=self.dev)
        if spec['mixer_type'] == 'sparse_mqa':
            self._init_sa_cache(lay)
        # experts
        if spec['ffn_type'] == 'moe':
            lay['exp'] = self._load_layer_experts(lay, L, expert_groups)
        self.layers.append(lay)
        del raw, dense_entries, expert_groups

    def _init_sa_cache(self, lay):
        ctx = self.max_ctx
        mode = self.kv_mode
        if mode == 0:
            lay['kc'] = torch.zeros((ctx, 256), dtype=torch.bfloat16, device=self.dev)
            lay['vc'] = torch.zeros((ctx, 256), dtype=torch.bfloat16, device=self.dev)
            lay['ksc'] = None; lay['vsc'] = None
        elif mode == 3:
            lay['kc'] = torch.zeros((ctx, 256), dtype=torch.float32, device=self.dev)
            lay['vc'] = torch.zeros((ctx, 256), dtype=torch.float32, device=self.dev)
            lay['ksc'] = None; lay['vsc'] = None
        elif mode == 1:
            lay['kc'] = torch.zeros((ctx, 256), dtype=torch.uint8, device=self.dev)
            lay['vc'] = torch.zeros((ctx, 256), dtype=torch.uint8, device=self.dev)
            lay['ksc'] = None; lay['vsc'] = None
        else:
            lay['kc'] = torch.zeros((ctx, 128), dtype=torch.uint8, device=self.dev)
            lay['vc'] = torch.zeros((ctx, 128), dtype=torch.uint8, device=self.dev)
            lay['ksc'] = torch.zeros((ctx,), dtype=torch.float32, device=self.dev)
            lay['vsc'] = torch.zeros((ctx,), dtype=torch.float32, device=self.dev)
        lay['idxk'] = torch.zeros((ctx, 128), dtype=torch.float32, device=self.dev)

    def _load_layer_experts(self, lay, L: int, expert_groups: dict) -> dict:
        mi = self.scan['layer_to_moe'][L]
        active = self._offload_active
        exp = dict(
            su1=torch.empty((N_EXPERTS, 4096), dtype=torch.float32, device=self.dev),
            sv1=torch.empty((N_EXPERTS, 768), dtype=torch.float32, device=self.dev),
            su2=torch.empty((N_EXPERTS, 768), dtype=torch.float32, device=self.dev),
            sv2=torch.empty((N_EXPERTS, 4096), dtype=torch.float32, device=self.dev),
            k1=np.zeros(N_EXPERTS, dtype=np.int32), L1=np.zeros(N_EXPERTS, dtype=np.int32),
            nl1=np.zeros(N_EXPERTS, dtype=np.int32), logn1=np.zeros(N_EXPERTS, dtype=np.int32),
            k2=np.zeros(N_EXPERTS, dtype=np.int32), L2=np.zeros(N_EXPERTS, dtype=np.int32),
            nl2=np.zeros(N_EXPERTS, dtype=np.int32), logn2=np.zeros(N_EXPERTS, dtype=np.int32),
            blk1=np.zeros(N_EXPERTS, dtype=np.int32), blk2=np.zeros(N_EXPERTS, dtype=np.int32),
            rate1=[None] * N_EXPERTS, rate2=[None] * N_EXPERTS,
            gid={'w1': [None] * N_EXPERTS, 'w2': [None] * N_EXPERTS},
            gpu={'w1': {}, 'w2': {}},
        )
        for d, (su_key, sv_key, karr, Larr, nlarr, lognarr, blkarr, M, N, gkey) in (
                ('w1', ('su1', 'sv1', 'k1', 'L1', 'nl1', 'logn1', 'blk1', 4096, 768, 'rate1')),
                ('w2', ('su2', 'sv2', 'k2', 'L2', 'nl2', 'logn2', 'blk2', 768, 4096, 'rate2'))):
            groups = expert_groups[d]
            for rate_s, grp in groups.items():
                ids = list(grp['expert_ids'])
                ids_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
                delta = grp['Delta'].float().reshape(-1).to(self.dev)
                su_sc = (grp['su'].float().to(self.dev) * delta[:, None]).contiguous()
                sv_f = grp['sv'].float().to(self.dev).contiguous()
                exp[su_key][ids_t] = su_sc
                exp[sv_key][ids_t] = sv_f
                k = int(grp['k']); Lc = int(grp['L']); nl = int(grp['n_lut'])
                ek, eL, enl, elog, eblk = exp[karr], exp[Larr], exp[nlarr], exp[lognarr], exp[blkarr]
                for j, eid in enumerate(ids):
                    ek[eid] = k; eL[eid] = Lc; enl[eid] = nl
                    elog[eid] = 7 if nl == 128 else 10
                    eblk[eid] = choose_blk(N)
                    exp[gkey][eid] = rate_s
                    exp['gid'][d][eid] = (rate_s, j)
                # permuted direct packed layout [E, nt, ncg, k, 32]
                nt = M // 256; ncg = N // 8
                if active and self.offload_mode == 'disk' and self._store is None:
                    grp['packed'] = None
                    continue
                pk = grp['packed']
                pk_perm = pk.reshape(-1, nt, ncg, 32, k).permute(0, 1, 2, 4, 3).contiguous()
                grp['packed'] = None
                del pk
                if not active:
                    gpu_pk = pk_perm.to(self.dev).contiguous()
                    exp['gpu'][d][rate_s] = gpu_pk
                else:
                    exp[f'_pk_{d}_{rate_s}'] = pk_perm
        def _cls_arr(karr, Larr, nlarr):
            c = np.zeros(N_EXPERTS, dtype=np.int32)
            for eid in range(N_EXPERTS):
                kk = int(karr[eid]); LL = int(Larr[eid]); nn = int(nlarr[eid])
                if kk == 4 and LL == 10 and nn == 128: c[eid] = 0
                elif kk == 5 and LL == 9 and nn != 128: c[eid] = 1
                elif kk == 6 and LL == 8 and nn != 128: c[eid] = 2
                elif kk == 8 and LL == 8 and nn != 128: c[eid] = 3
                elif kk == 7 and LL == 8 and nn != 128: c[eid] = 4
                elif kk == 8 and LL == 9 and nn != 128: c[eid] = 5
                elif kk == 7 and LL == 8 and nn == 128: c[eid] = 6
                elif kk == 4 and LL == 10 and nn != 128: c[eid] = 7
                elif kk == 5 and LL == 9 and nn == 128: c[eid] = 8
                elif kk == 6 and LL == 8 and nn == 128: c[eid] = 9
                elif kk == 8 and LL == 9 and nn == 128: c[eid] = 10
                elif kk == 8 and LL == 8 and nn == 128: c[eid] = 12
                else: raise ValueError(f'unsupported prefill WELQ class k={kk} L={LL} n_lut={nn}')
            return torch.from_numpy(np.ascontiguousarray(c)).to(self.dev).contiguous()
        exp['cls1'] = _cls_arr(exp['k1'], exp['L1'], exp['nl1'])
        exp['cls2'] = _cls_arr(exp['k2'], exp['L2'], exp['nl2'])
        exp['has_high_w1'] = bool((np.asarray(exp['k1']) >= 7).any())
        exp['has_high_w2'] = bool((np.asarray(exp['k2']) >= 7).any())
        if active:
            if self.offload_mode == 'disk' and self._store is None:
                for k in [k for k in list(exp.keys()) if k.startswith('_pk_')]:
                    del exp[k]
                return exp
            if self.offload_mode == 'tiered' and self._tier_ctx is not None:
                self._tier_ctx['layer_writer'].write_groups(mi, exp)
            else:
                # assemble one interleaved per-expert layer blob [w1||w2] and write flat
                total = int(self.scan['layout'].layer_spans[mi][0])
                blob = np.empty(total, dtype=np.uint8)
                for d in ('w1', 'w2'):
                    groups = expert_groups[d]
                    offs = self.scan['off_w1' if d == 'w1' else 'off_w2'][mi]
                    for rate_s, grp in groups.items():
                        E = len(grp['expert_ids'])
                        pk_perm = exp[f'_pk_{d}_{rate_s}']
                        arr = pk_perm.view(torch.uint8).reshape(E, -1).numpy()
                        for j, eid in enumerate(grp['expert_ids']):
                            o = int(offs[eid])
                            blob[o:o + arr.shape[1]] = arr[j]
                if self._store is not None:
                    self._store.write_layer_blob(mi, blob)
                elif self._arena is not None:
                    self._arena.write_layer_blob(mi, blob)
            # drop temporary permuted tensors
            for k in [k for k in list(exp.keys()) if k.startswith('_pk_')]:
                del exp[k]
        return exp

    # ------------------------------------------------------------------ utils
    def _wide_read(self, streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
        if (streams.dim() == 3 and streams.shape[0] == 1 and streams.shape[1] == 3
                and streams.is_contiguous() and streams.device.type == 'cuda'):
            N = int(streams.shape[2])
            out = torch.empty((1, N), dtype=torch.float32, device=streams.device)
            self.ext.wide_read(streams, read_logit.float().contiguous(), out, N)
            return out
        alpha = torch.sigmoid(read_logit.float())
        return (streams * alpha.view(1, -1, 1)).sum(dim=1)

    def _wide_read_norm(self, streams: torch.Tensor, logit: torch.Tensor,
                        weight: torch.Tensor, eps: float, fuse_prewht: bool = False) -> torch.Tensor:
        if (streams.dim() == 3 and streams.shape[0] == 1 and streams.shape[1] == 3
                and streams.is_contiguous() and streams.shape[2] == 3072
                and streams.device.type == 'cuda'):
            N = 3072
            if not hasattr(self, '_xnorm_buf'):
                self._xnorm_buf = torch.empty((1, 3072), dtype=torch.float32, device=streams.device)
            out = self._xnorm_buf
            if fuse_prewht:
                self.ext.wide_read_rmsnorm_pw(
                    streams, logit.float().contiguous(), weight.reshape(-1).contiguous(),
                    out, float(eps), self.signs[3072], self.xrot_buf[:3072],
                    N, int(choose_blk(N)))
            else:
                self.ext.wide_read_rmsnorm(streams, logit.float().contiguous(),
                                           weight.reshape(-1).contiguous(), out, N, float(eps))
            return out
        return self._rms_norm(self._wide_read(streams, logit), weight, eps)

    def _wide_write(self, streams: torch.Tensor, update: torch.Tensor,
                    write_logit: torch.Tensor, retention_logit: torch.Tensor,
                    max_forget: float, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if (streams.dim() == 3 and streams.shape[0] == 1 and streams.shape[1] == 3
                and streams.is_contiguous() and update.dim() == 2 and update.shape[0] == 1
                and update.shape[1] == 3072 and streams.shape[2] == 3072
                and streams.device.type == 'cuda'):
            N = 3072
            if out is None:
                if not hasattr(self, '_stream_bufs'):
                    self._mid_buf = torch.empty((1, 3, 3072), dtype=torch.float32, device=streams.device)
                    self._ffn_buf = torch.empty((1, 3072), dtype=torch.float32, device=streams.device)
                    self._stream_bufs = [torch.empty((1, 3, 3072), dtype=torch.float32, device=streams.device)
                                         for _ in range(2)]
                    self._stream_toggle = 0
                out = self._stream_bufs[self._stream_toggle]
                self._stream_toggle ^= 1
            self.ext.wide_write(streams, update.contiguous(), write_logit.float().contiguous(),
                                retention_logit.float().contiguous(), out, N, float(max_forget))
            return out
        w = 2.0 * torch.sigmoid(write_logit.float())
        gamma = 1.0 - max_forget * torch.sigmoid(-retention_logit.float())
        return gamma.view(1, -1, 1) * streams + w.view(1, -1, 1) * update.unsqueeze(1)

    def _wide_read_norm2(self, streams, logit1, weight1, logit2, weight2, eps,
                         fuse_prewht: bool = False, fuse_prewht2: bool = False):
        if (streams.dim() == 3 and streams.shape[0] == 1 and streams.shape[1] == 3
                and streams.is_contiguous() and streams.shape[2] == 3072
                and streams.device.type == 'cuda'):
            if not hasattr(self, '_xnorm_buf'):
                self._xnorm_buf = torch.empty((1, 3072), dtype=torch.float32, device=streams.device)
            if not hasattr(self, '_xnorm2_buf'):
                self._xnorm2_buf = torch.empty((1, 3072), dtype=torch.float32, device=streams.device)
            o1 = self._xnorm_buf; o2 = self._xnorm2_buf
            if fuse_prewht:
                self.ext.wide_read_rmsnorm2_pw(
                    streams, logit1.float().contiguous(), weight1.reshape(-1).contiguous(),
                    logit2.float().contiguous(), weight2.reshape(-1).contiguous(),
                    o1, o2, float(eps), self.signs[3072],
                    self.xrot_buf[:3072], self.xrot_buf2[:3072],
                    1 if fuse_prewht2 else 0, 3072, int(choose_blk(3072)))
            else:
                self.ext.wide_read_rmsnorm2(
                    streams, logit1.float().contiguous(), weight1.reshape(-1).contiguous(),
                    logit2.float().contiguous(), weight2.reshape(-1).contiguous(),
                    o1, o2, 3072, float(eps))
            return o1, o2
        return (self._wide_read_norm(streams, logit1, weight1, eps),
                self._wide_read_norm(streams, logit2, weight2, eps))

    def _wide_write_read_norm(self, streams, update, wlogit, rlogit, flogit, weight,
                              max_forget, eps, fuse_prewht: bool = False):
        if (streams.dim() == 3 and streams.shape[0] == 1 and streams.shape[1] == 3
                and streams.is_contiguous() and update.dim() == 2 and update.shape[0] == 1
                and update.shape[1] == 3072 and streams.shape[2] == 3072
                and streams.device.type == 'cuda'):
            N = 3072
            if not hasattr(self, '_mid_buf'):
                self._mid_buf = torch.empty((1, 3, 3072), dtype=torch.float32, device=streams.device)
                self._ffn_buf = torch.empty((1, 3072), dtype=torch.float32, device=streams.device)
                self._stream_bufs = [torch.empty((1, 3, 3072), dtype=torch.float32, device=streams.device)
                                     for _ in range(2)]
                self._stream_toggle = 0
            out_s = self._mid_buf; out_n = self._ffn_buf
            if fuse_prewht:
                self.ext.wide_write_read_norm_pw(
                    streams, update.contiguous(), wlogit.float().contiguous(),
                    rlogit.float().contiguous(), flogit.float().contiguous(),
                    weight.reshape(-1).contiguous(), out_s, out_n,
                    float(max_forget), float(eps), self.signs[3072],
                    self.xrot_buf[:3072], N, int(choose_blk(N)))
            else:
                self.ext.wide_write_read_norm(
                    streams, update.contiguous(), wlogit.float().contiguous(),
                    rlogit.float().contiguous(), flogit.float().contiguous(),
                    weight.reshape(-1).contiguous(), out_s, out_n, N, float(max_forget), float(eps))
            return out_s, out_n
        mid = self._wide_write(streams, update, wlogit, rlogit, max_forget)
        return mid, self._wide_read_norm(mid, flogit, weight, eps)

    def _rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if x.device.type == 'cuda' and (x.dim() == 1 or (x.dim() == 2 and x.shape[0] == 1)):
            N = int(x.numel())
            xc = x.reshape(-1).contiguous()
            wc = weight.reshape(-1).contiguous()
            out = torch.empty((N,), dtype=torch.float32, device=x.device)
            self.ext.rmsnorm_vec(xc, wc, out, N, float(eps))
            return out.view_as(x)
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x.float() * torch.rsqrt(var + eps) * weight.float()

    def _clamped_relu2(self, x: torch.Tensor, clamp_scale: float = 16.0,
                       fuse_prewht: bool = False) -> torch.Tensor:
        if x.device.type == 'cuda' and x.dim() == 1:
            N = int(x.numel())
            xc = x.contiguous()
            buf = getattr(self, '_relu_buf', None)
            if buf is None or buf.numel() < N:
                buf = torch.empty(max(N, 16384), dtype=torch.float32, device=x.device)
                self._relu_buf = buf
            out = buf[:N]
            if fuse_prewht and N in (4096, 12288):
                self.ext.clamped_relu2_pw(
                    xc, out, N, float(clamp_scale), self.signs[N],
                    self.xrot_buf[:N], int(choose_blk(N)))
            else:
                self.ext.clamped_relu2(xc, out, N, float(clamp_scale))
            return out
        c = clamp_scale * torch.tanh(x.float() / clamp_scale)
        return F.relu(c).pow(2)

    def _linbuf(self, lay: dict, rel: str, M: int):
        bufs = lay.get('_linbuf')
        if bufs is None:
            bufs = {}; lay['_linbuf'] = bufs
        b = bufs.get(rel)
        if b is None or b.numel() != M:
            b = torch.empty(M, dtype=torch.float32, device=self.dev)
            bufs[rel] = b
        return b

    def _linear(self, lay: dict, rel: str, x: torch.Tensor,
                prewht: bool = False, prewht_buf: int = 0) -> torch.Tensor:
        e = lay['dense'].get(rel)
        one_d = (x.dim() == 1)
        if e is None:
            W = lay['raw'][rel]
            if one_d and W.dim() == 2:
                out = self._linbuf(lay, rel, int(W.shape[0]))
                torch.mv(W, x, out=out)
                return out
            return F.linear(x, W)
        kind = e['kind']
        if kind == 'welq':
            if one_d:
                out = e.get('_out1d')
                if out is None:
                    out = torch.empty(int(e['M']), dtype=torch.float32, device=self.dev)
                    e['_out1d'] = out
                self._welq_linear_vec(e, x, out, prewht=prewht, prewht_buf=prewht_buf)
                return out
            W = self._dequant_welq_fp32(e)
            return F.linear(x, W)
        if kind == 'int8':
            M, N = e['M'], e['N']
            if one_d:
                out = e.get('_out1d')
                if out is None:
                    out = torch.empty(M, dtype=torch.float32, device=self.dev)
                    e['_out1d'] = out
                if N >= 768 and (N % 16) == 0:
                    self.ext.int8_gemv_v2(e['q'], e['scale'], x.contiguous(), out, M, N)
                else:
                    self.ext.int8_gemv(e['q'], e['scale'], x.contiguous(), out, M, N)
                return out
            W = decode_int8_packed(e['q'], e['scale'].float(), out_device=self.dev).float()
            return F.linear(x, W)
        if kind == 'int6':
            M, N = e['M'], e['N']
            if one_d:
                out = e.get('_out1d')
                if out is None:
                    out = torch.empty(M, dtype=torch.float32, device=self.dev)
                    e['_out1d'] = out
                self.ext.int6_gemv(e['payload'], e['scale'], x.contiguous(), out, M, N)
                return out
            W = decode_int6_packed(e['payload'], e['scale'], out_device=self.dev).float()
            return F.linear(x, W)
        raise ValueError(kind)

    def _welq_linear_vec(self, e: dict, x: torch.Tensor, out=None,
                         prewht: bool = False, prewht_buf: int = 0) -> torch.Tensor:
        M, N = e['M'], e['N']
        x = x.contiguous()
        if prewht:
            xrot = (self.xrot_buf2 if prewht_buf == 2 else self.xrot_buf)[:N]
            self._last_xrot_key = None
        else:
            xrot = self.xrot_buf[:N]
            key = (id(x), N)
            if getattr(self, '_last_xrot_key', None) != key:
                self.ext.prewht_sign(x, e['din'], xrot, 1, N, e['blk'])
                self._last_xrot_key = key
        if out is None:
            out = torch.empty(M, dtype=torch.float32, device=self.dev)
        sk = e['splitk']
        part = self.partials[:sk * M]
        extg = self.gemv[e['logn']]
        extg.launch_dense_fused(e['packed'], e['su'], xrot, e['sv'], e['dout'], out, part,
                                e['lut_signed'], self._dense_counters,
                                e['k'], e['L'], e['logn'], M, N, 8, sk)
        return out

    def _dequant_welq_fp32(self, e: dict) -> torch.Tensor:
        M, N = e['M'], e['N']
        k, L, logn = e['k'], e['L'], e['logn']
        need = N * M
        if self.dequant_scratch.numel() < need:
            self.dequant_scratch = torch.empty(need + 1024, dtype=torch.float16, device=self.dev)
        outT = self.dequant_scratch[:need].view(N, M)
        extg = self.gemv[logn]
        extg.dequant_col256_fp16(e['packed'], outT, M, N, k, L, logn, e['lut_f32'], 0, 0, 0)
        W = outT.t().float().contiguous()
        W.mul_(e['su'][:, None])
        W = had_rows_block(W.unsqueeze(0), 128)[0]
        W.mul_(e['sv'][None, :]).mul_(e['dout'][:, None])
        W = had_cols_block(W.unsqueeze(0), e['blk'])[0]
        W.mul_(e['din'][None, :])
        return W.contiguous()

    # -------------------------------------------------------------- expert ops
    def _expert_packed_view_decode(self, lay, direction: str, eid: int, packed_offsets):
        """packed_offsets: (gu_word_off, dn_word_off) for this eid in the cache."""
        moe_li = self.scan['layer_to_moe'][lay['L']]
        ci = int(self.scan['rates_of_layer'][moe_li, eid])
        combo = self.scan['combos'][ci]
        wm = combo['w1' if direction == 'w1' else 'w2']
        word_off = (packed_offsets[0] if direction == 'w1' else packed_offsets[1])
        nwords = (wm['M'] // 256) * (wm['N'] // 8) * 32 * wm['k']
        return self.offload.cache_words[word_off:word_off + nwords]

    def _expert_packed_view_prefill(self, lay, direction: str, eid: int):
        if self._offload_active:
            self.offload.fetch_prefill_expert(lay['L'], eid)
            buf = self._prefill_w1_buf if direction == 'w1' else self._prefill_w2_buf
            return buf.view(torch.uint32)
        d = lay['exp']
        rate, j = d['gid'][direction][eid]
        pk = d['gpu'][direction][rate][j].reshape(-1)
        return pk

    def _expert_meta(self, lay, direction: str, eid: int):
        mc = lay.get('_emeta')
        if mc is None:
            mc = {}; lay['_emeta'] = mc
        key = (direction, int(eid))
        m = mc.get(key)
        if m is not None:
            return m
        d = lay['exp']
        if direction == 'w1':
            su = d['su1'][eid]; sv = d['sv1'][eid]; M = 4096; N = 768
            k = int(d['k1'][eid]); L = int(d['L1'][eid]); nl = int(d['nl1'][eid])
            logn = int(d['logn1'][eid]); blk = int(d['blk1'][eid])
        else:
            su = d['su2'][eid]; sv = d['sv2'][eid]; M = 768; N = 4096
            k = int(d['k2'][eid]); L = int(d['L2'][eid]); nl = int(d['nl2'][eid])
            logn = int(d['logn2'][eid]); blk = int(d['blk2'][eid])
        tab = self.luts_u16[nl] if k >= 7 else self.tabs_direct[nl]
        m = dict(su=su, sv=sv, M=M, N=N, k=k, L=L, n_lut=nl, logn=logn, blk=blk,
                 dout=self.signs[M], din=self.signs[N], tab=tab,
                 gemv=self.gemv[logn])
        mc[key] = m
        return m

    def _layer_dir_high(self, lay, direction: str) -> bool:
        exp = lay.get('exp') if isinstance(lay, dict) else None
        if exp is not None:
            key = 'has_high_w1' if direction == 'w1' else 'has_high_w2'
            v = exp.get(key)
            if v is not None:
                return bool(v)
            kkey = 'k1' if direction == 'w1' else 'k2'
            karr = exp.get(kkey)
            if karr is not None:
                return bool((np.asarray(karr) >= 7).any())
        return True

    def _moe_row_batched_all(self, lay, desc, doff, ng, M, N, gridn, t7, t10):
        high = self._layer_dir_high(lay, 'w2' if int(doff) == 8 else 'w1')
        self.ext.nemo_lds64_row_batched_all_low(desc, doff, ng, M, N, gridn, t7, t10)
        if high:
            self.ext.nemo_lds64_row_batched_all_high(desc, doff, ng, M, N, gridn)

    def _ver_group_row(self, lay, desc, g_rank, ng, doff, ngmax, M, N, gridn, t7, t10):
        high = self._layer_dir_high(lay, 'w2' if int(doff) == 8 else 'w1')
        self.ext.ver_moe_group_row_low(desc, g_rank, ng, doff, ngmax, M, N, gridn, t7, t10)
        if high:
            self.ext.ver_moe_group_row_high(desc, g_rank, ng, doff, ngmax, M, N, gridn)

    def _expert_gemv(self, lay, direction: str, eid: int, x_rows: torch.Tensor,
                     packed_view=None) -> torch.Tensor:
        meta = self._expert_meta(lay, direction, eid)
        M, N = meta['M'], meta['N']
        if packed_view is None:
            packed_view = self._expert_packed_view_prefill(lay, direction, eid)
        x_rows = x_rows.contiguous()
        n = int(x_rows.shape[0])
        if n == 1:
            xrot = self.xrot_buf[:N]
            self.ext.prewht_sign(x_rows[0].contiguous(), meta['din'], xrot, 1, N, meta['blk'])
            if M == 4096:
                if not hasattr(self, '_dec_out1'): self._dec_out1 = torch.empty(4096, dtype=torch.float32, device=self.dev)
                out = self._dec_out1
            else:
                if not hasattr(self, '_dec_out2'): self._dec_out2 = torch.empty(768, dtype=torch.float32, device=self.dev)
                out = self._dec_out2
            sk = self.scan['combos'][int(self.scan['rates_of_layer'][
                self.scan['layer_to_moe'][lay['L']], eid])]['w1' if direction == 'w1' else 'w2']['sk1']
            grid = self.scan['combos'][int(self.scan['rates_of_layer'][
                self.scan['layer_to_moe'][lay['L']], eid])]['w1' if direction == 'w1' else 'w2']['grid1']
            part = self.partials[:sk * M]
            self.ext.nemo_lds64(packed_view, meta['su'], xrot, meta['sv'],
                                meta['dout'], out, part, meta['tab'],
                                meta['k'], meta['L'], M, N, sk, grid)
            return out.view(1, M)
        # batched multi-row prefill: group up to 64 rows into one launch wave
        wm = self.scan['combos'][int(self.scan['rates_of_layer'][
            self.scan['layer_to_moe'][lay['L']], eid])]['w1' if direction == 'w1' else 'w2']
        outs = []
        max_rows = self._pb_max_rows
        fill = 0
        if M not in self._pb_out:
            self._pb_out[M] = torch.empty(max_rows * M, dtype=torch.float32, device=self.dev)
        outbuf = self._pb_out[M]
        for a in range(0, n, max_rows):
            b = min(n, a + max_rows)
            nc = b - a
            if nc <= 2:
                mr = 2; ng = 1
            elif nc <= 4:
                mr = 4; ng = 1
            elif nc <= 8:
                mr = 8; ng = 1
            else:
                mr = 8; ng = (nc + 7) // 8
            mrtot = ng * mr
            padded = torch.zeros((mrtot, N), dtype=torch.float32, device=self.dev)
            padded[:nc].copy_(x_rows[a:b])
            xrot = self._pb_xrot[:mrtot * N]
            xp = self._pb_xp[:mrtot * (N // 2)]
            self.ext.prewht_sign(padded, meta['din'], xrot, mrtot, N, meta['blk'])
            sk = wm['sk8']; grid = wm['grid8']
            part = self._pb_part[:mrtot * sk * M]
            outb = outbuf[:mrtot * M]
            if meta['k'] >= 7 and ng == 1:
                self.ext.nemo_lds64_mr_f32_high(
                    packed_view, meta['su'], xrot, meta['sv'], meta['dout'],
                    outb, part, meta['tab'], meta['k'], meta['L'], M, N,
                    mr, sk, grid)
            else:
                self.gemv[meta['logn']].launch_dense_prep_xp(xrot, meta['sv'], xp, mrtot, N)
                self.ext.nemo_lds64_mr_batch(packed_view, meta['su'], xp,
                                             meta['dout'], outb, part, meta['tab'],
                                             meta['k'], meta['L'], M, N, mr, sk, grid, ng)
            outs.append(outb[:nc * M].view(nc, M).clone())
            del padded
        if len(outs) == 1:
            return outs[0].contiguous()
        return torch.cat(outs, dim=0).contiguous()

    # ---------------------------------------------------------------- caches
    def _kv_store_chunk(self, lay, k: torch.Tensor, v: torch.Tensor, k_idx: torch.Tensor,
                        pos0: int):
        T = int(k.shape[0]); p1 = pos0 + T
        assert p1 <= self.max_ctx, (p1, self.max_ctx)
        mode = self.kv_mode
        if mode == 0:
            lay['kc'][pos0:p1].copy_(k.to(torch.bfloat16))
            lay['vc'][pos0:p1].copy_(v.to(torch.bfloat16))
        elif mode == 3:
            lay['kc'][pos0:p1].copy_(k.float())
            lay['vc'][pos0:p1].copy_(v.float())
        elif mode == 1:
            k8 = k.float().to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
            v8 = v.float().to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
            lay['kc'][pos0:p1].copy_(k8)
            lay['vc'][pos0:p1].copy_(v8)
        else:
            kp, ks = _int4_pack_rows(k.float())
            vp, vs = _int4_pack_rows(v.float())
            lay['kc'][pos0:p1].copy_(kp)
            lay['vc'][pos0:p1].copy_(vp)
            lay['ksc'][pos0:p1].copy_(ks)
            lay['vsc'][pos0:p1].copy_(vs)
        lay['idxk'][pos0:p1].copy_(k_idx.float())

    def _kv_read_all(self, lay, kv_len: int):
        mode = self.kv_mode
        if mode == 3:
            return lay['kc'][:kv_len], lay['vc'][:kv_len]
        if mode == 0:
            return lay['kc'][:kv_len].float(), lay['vc'][:kv_len].float()
        if mode == 1:
            K = lay['kc'][:kv_len].contiguous().view(torch.float8_e4m3fn).float()
            V = lay['vc'][:kv_len].contiguous().view(torch.float8_e4m3fn).float()
            return K, V
        K = _int4_unpack_rows(lay['kc'][:kv_len], lay['ksc'][:kv_len])
        V = _int4_unpack_rows(lay['vc'][:kv_len], lay['vsc'][:kv_len])
        return K, V

    def reset_state(self):
        try:
            self._drop_dynamic_t1()
        except Exception as _e:
            if self.verbose:
                print(f'[nemochonk.tiered] drop dynamic failed: {type(_e).__name__}: {_e}', flush=True)
        self.pos = 0
        if getattr(self, '_pos_buf', None) is not None:
            self._pos_buf.zero_()
        for lay in self.layers:
            if lay['spec']['mixer_type'] == 'gdp':
                bufs = lay.get('_ver_gdp_bufs')
                if bufs is not None:
                    lay['conv_state'] = bufs[0]
                    lay['recur_state'] = bufs[1]
                lay.pop('_ver_gdp_old', None)
                lay['conv_state'].zero_()
                lay['recur_state'].zero_()
        if self.offload is not None:
            # preserve owner map but reset stats/scores deterministic seed
            pass

    def begin_prefill_state(self):
        if self.offload is not None:
            self.offload.begin_prefill()

    def _begin_token(self):
        if self.offload is not None:
            self.offload.begin_decode_token()

    # ------------------------------------------------------- graph decode path
    def _ensure_route_pack(self):
        if hasattr(self, '_route_pack_gpu'):
            return
        dev = self.dev
        self._route_pack_gpu = torch.zeros(15, dtype=torch.int64, device=dev)
        self._route_ids_gpu = self._route_pack_gpu[:10]
        self._route_wts_gpu = self._route_pack_gpu[10:15].view(torch.float32)
        self._route_pack_pin = torch.zeros(15, dtype=torch.int64).pin_memory()
        self._route_ids_pin = self._route_pack_pin[:10]
        self._route_wts_pin = self._route_pack_pin[10:15].view(torch.float32)
        self._route_evt = torch.cuda.Event()

    def _init_graph_static(self):
        if getattr(self, '_graph_static_ready', False):
            return
        dev = self.dev
        self._g_emb = torch.empty(HIDDEN, dtype=torch.float32, device=dev)
        self._emb_pin = torch.empty(HIDDEN, dtype=torch.float32).pin_memory()
        self._g_streams = torch.zeros((1, 3, HIDDEN), dtype=torch.float32, device=dev)
        self._xnorm_buf = torch.empty((1, HIDDEN), dtype=torch.float32, device=dev)
        self._xnorm2_buf = torch.empty((1, HIDDEN), dtype=torch.float32, device=dev)
        self._mid_buf = torch.empty((1, 3, HIDDEN), dtype=torch.float32, device=dev)
        self._ffn_buf = torch.empty((1, HIDDEN), dtype=torch.float32, device=dev)
        self._stream_bufs = [torch.empty((1, 3, HIDDEN), dtype=torch.float32, device=dev)
                             for _ in range(2)]
        self._stream_toggle = 0
        self._relu_buf = torch.empty(16384, dtype=torch.float32, device=dev)
        self._u0_buf = torch.empty(DO, dtype=torch.float32, device=dev)
        self._xrot_w1 = torch.empty(4096, dtype=torch.float32, device=dev)
        self._xrot_w1_ptr = int(self._xrot_w1.data_ptr())
        self._pos_buf = torch.zeros(1, dtype=torch.int32, device=dev)
        self._g_wk = torch.empty(128, dtype=torch.float32, device=dev)
        self._g_kidx = torch.empty(128, dtype=torch.float32, device=dev)
        self._g_qin = torch.empty(HIDDEN, dtype=torch.float32, device=dev)
        self._g_qidx = torch.empty(512, dtype=torch.float32, device=dev)
        self._g_widx = torch.empty(4, dtype=torch.float32, device=dev)
        self._g_gate_logits = torch.empty(512, dtype=torch.float32, device=dev)
        self._ensure_route_pack()
        self._max_val = torch.empty((), dtype=torch.float32, device=dev)
        self._argmax_buf = torch.empty((), dtype=torch.int64, device=dev)
        self._attn_split_m = torch.empty((16, 16), dtype=torch.float32, device=dev)
        self._attn_split_l = torch.empty((16, 16), dtype=torch.float32, device=dev)
        self._attn_split_acc = torch.empty((16, 16, 256), dtype=torch.float32, device=dev)
        for lay in self.layers:
            for rel, e in lay['dense'].items():
                if e['kind'] in ('welq', 'int8', 'int6'):
                    e['_out1d'] = torch.empty(int(e['M']), dtype=torch.float32, device=dev)
        self._graph_static_ready = True

    def _graph_sparse_mixer(self, lay, xi, long_sparse: bool):
        cfg = self.cfg; raw = lay['raw']
        q = self._linear(lay, 'mixer.q_proj.weight', xi, prewht=True)
        kk = self._linear(lay, 'mixer.k_proj.weight', xi, prewht=True)
        v = self._linear(lay, 'mixer.v_proj.weight', xi, prewht=True)
        torch.mv(raw['mixer.indexer_wk.weight'], xi, out=self._g_wk)
        self.ext.layernorm_vec(self._g_wk, raw['mixer.indexer_k_norm.weight'],
                               raw['mixer.indexer_k_norm.bias'], self._g_kidx, 128,
                               float(cfg.dsa_norm_eps))
        self.ext.kv_store_decode(kk.contiguous(), v.contiguous(), self._g_kidx,
                                 lay['kc'], lay['vc'], lay['idxk'], self._pos_buf,
                                 int(self.kv_mode))
        if long_sparse:
            self.ext.layernorm_vec(xi, raw['mixer.indexer_q_input_norm.weight'],
                                   raw['mixer.indexer_q_input_norm.bias'], self._g_qin,
                                   HIDDEN, float(cfg.dsa_norm_eps))
            self.ext.raw_gemv(self._g_qin, raw['mixer.indexer_wq_b.weight'],
                              self._g_qidx, 512, HIDDEN)
            torch.mv(raw['mixer.indexer_weights_proj.weight'], xi, out=self._g_widx)
            wscale = float((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5)
            max_blocks = (int(self.max_ctx) + 255) // 256
            self.ext.dsa_scores_dyn_scaled(self._g_qidx, self._g_widx, lay['idxk'],
                                           self.sa_scores, self._pos_buf, max_blocks, wscale)
            self.ext.dsa_topk_index_dyn(self.sa_scores, self.sa_keep, self.sa_idx,
                                        self.sa_count, self._pos_buf, int(cfg.dsa_topk))
            if hasattr(self.ext, 'sparse_mqa_attn_idx_split'):
                self.ext.sparse_mqa_attn_idx_split(
                    q.contiguous(), lay['kc'], lay['vc'],
                    lay['ksc'] if lay['ksc'] is not None else self._empty_f32,
                    lay['vsc'] if lay['vsc'] is not None else self._empty_f32,
                    self.sa_idx, self.sa_count, self.attn_buf, self._pos_buf,
                    self._attn_split_m, self._attn_split_l, self._attn_split_acc,
                    int(self.kv_mode), int(self._attn_splits))
            else:
                self.ext.sparse_mqa_attn_idx_dyn(
                    q.contiguous(), lay['kc'], lay['vc'],
                    lay['ksc'] if lay['ksc'] is not None else self._empty_f32,
                    lay['vsc'] if lay['vsc'] is not None else self._empty_f32,
                    self.sa_idx, self.sa_count, self.attn_buf, self._pos_buf, int(self.kv_mode))
        else:
            self.ext.sparse_mqa_attn_dyn(
                q.contiguous(), lay['kc'], lay['vc'],
                lay['ksc'] if lay['ksc'] is not None else self._empty_f32,
                lay['vsc'] if lay['vsc'] is not None else self._empty_f32,
                self._empty_u8, self.attn_buf, self._pos_buf, int(self.kv_mode))
        return self._linear(lay, 'mixer.o_proj.weight', self.attn_buf).unsqueeze(0)

    def _graph_moe_pre(self, lay, long_sparse: bool = False, fuse_gather: bool = False):
        cfg = self.cfg; spec = lay['spec']; raw = lay['raw']; eps = cfg.rms_norm_eps
        self._last_xrot_key = None
        streams_pre = self._g_streams
        down_e = lay['dense'].get('ffn.routed_expert_down_proj.weight')
        down_welq = (down_e is not None and down_e.get('kind') == 'welq')
        x_mix, pre_sc = self._wide_read_norm2(
            streams_pre, raw['attention_connection.reader.read_logit'],
            raw['attention_norm.weight'], raw['ffn.shortcut_moe_reader.read_logit'],
            raw['ffn.shortcut_moe_pre_norm.weight'], eps,
            fuse_prewht=True, fuse_prewht2=down_welq)
        xi = x_mix[0]; x_sc = pre_sc[0]
        if spec['mixer_type'] == 'gdp':
            q0 = self._linear(lay, 'mixer.q_proj.weight', xi, prewht=True)
            k0 = self._linear(lay, 'mixer.k_proj.weight', xi, prewht=True)
            v0 = self._linear(lay, 'mixer.v_proj.weight', xi, prewht=True)
            z = self._linear(lay, 'mixer.o_gate_proj.weight', xi, prewht=True)
            lb = cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None else -1e30
            o_e = lay['dense'].get('mixer.o_proj.weight')
            o_pw = (o_e is not None and o_e.get('kind') == 'welq')
            if o_pw:
                self.ext.gdp_step_fused_opt512_pw(q0, k0, v0, z, raw['mixer.decay_proj.weight'],
                                           raw['mixer.beta_proj.weight'], xi,
                                           lay['w_conv'], lay['conv_state'],
                                           raw['mixer.A_log'], raw['mixer.dt_bias'],
                                           raw['mixer.o_norm'], lay['recur_state'], self._u0_buf,
                                           float(eps), float(lb), HIDDEN,
                                           self.signs[1536], self.xrot_buf[:1536],
                                           self._gdp_pw_counters)
            else:
                self.ext.gdp_step_fused_opt512(q0, k0, v0, z, raw['mixer.decay_proj.weight'],
                                        raw['mixer.beta_proj.weight'], xi,
                                        lay['w_conv'], lay['conv_state'],
                                        raw['mixer.A_log'], raw['mixer.dt_bias'],
                                        raw['mixer.o_norm'], lay['recur_state'], self._u0_buf,
                                        float(eps), float(lb), HIDDEN)
            u_mix = self._linear(lay, 'mixer.o_proj.weight', self._u0_buf, prewht=o_pw).unsqueeze(0)
        else:
            u_mix = self._graph_sparse_mixer(lay, xi, long_sparse)
        streams_mid, x_ffn = self._wide_write_read_norm(
            streams_pre, u_mix,
            raw['attention_connection.writer.write_logit'],
            raw['attention_connection.writer.retention_logit'],
            raw['ffn_connection.reader.read_logit'], raw['ffn_norm.weight'],
            cfg.wide_residual_max_forget, eps, fuse_prewht=True)
        shared_w2_e = lay['dense'].get('ffn.shared_w2.weight')
        shared_pw = (shared_w2_e is not None and shared_w2_e.get('kind') == 'welq')
        hsh = self._clamped_relu2(self._linear(lay, 'ffn.shared_w1.weight', x_ffn[0], prewht=True),
                                  cfg.squared_relu_tanh_clamp_scale, fuse_prewht=shared_pw)
        self._linear(lay, 'ffn.shared_w2.weight', hsh, prewht=shared_pw)
        self.ext.raw_gemv(x_sc.contiguous(), raw['ffn.gate.weight'],
                          self._gate_logits_buf, 512, HIDDEN)
        self.ext.router_topk10(self._gate_logits_buf, raw['ffn.router_biases'],
                               self._route_ids_gpu, self._route_wts_gpu,
                               float(cfg.moe_routed_scale))
        z_in = self._linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc,
                            prewht=down_welq, prewht_buf=2 if down_welq else 0)
        if fuse_gather:
            tab = lay['_moe_fast_tab']
            desc = tab['desc_dev']
            n = int(cfg.moe_num_experts_per_tok)
            moe_li = int(self._moe_graph_layer_index[int(lay['L'])])
            self.ext.prewht_sign_gather(
                z_in.contiguous(), self.signs[768], self._xrot_w1[:768], 1, 768, 256,
                self._moe_rows_tpl_dev, self._moe_expert_tbl_dev,
                self._route_ids_gpu, desc, self._moe_routes_saved_dev,
                moe_li, n,
                int(self._moe_p1_base), int(self._moe_h_base), int(self._moe_x2_base),
                int(self._moe_p2_base), int(self._moe_y_base),
                int(self._moe_p1_stride), int(self._moe_p2_stride))
        else:
            self.ext.prewht_sign(z_in.contiguous(), self.signs[768],
                                 self._xrot_w1[:768], 1, 768, 256)

    def _ensure_moe_fast_tables(self, lay):
        tab = lay.get('_moe_fast_tab')
        if tab is not None:
            return tab
        if not hasattr(self, '_moe_h'):
            max_sk1 = max(int(c['w1']['sk1']) for c in self.scan['combos'])
            max_sk2 = max(int(c['w2']['sk1']) for c in self.scan['combos'])
            self._moe_max_sk1 = max_sk1; self._moe_max_sk2 = max_sk2
            self._moe_h = torch.empty((10, 4096), dtype=torch.float32, device=self.dev)
            self._moe_xrot2 = torch.empty((10, 4096), dtype=torch.float32, device=self.dev)
            self._moe_y = torch.empty((10, 768), dtype=torch.float32, device=self.dev)
            self._moe_part1 = torch.empty((10, max_sk1, 4096), dtype=torch.float32, device=self.dev)
            self._moe_part2 = torch.empty((10, max_sk2, 768), dtype=torch.float32, device=self.dev)
            self._moe_h_base = self._moe_h.data_ptr()
            self._moe_x2_base = self._moe_xrot2.data_ptr()
            self._moe_y_base = self._moe_y.data_ptr()
            self._moe_p1_base = self._moe_part1.data_ptr()
            self._moe_p2_base = self._moe_part2.data_ptr()
            self._moe_p1_stride = max_sk1 * 4096 * 4
            self._moe_p2_stride = max_sk2 * 768 * 4
            self._moe_zr = torch.empty(768, dtype=torch.float32, device=self.dev)
        if not hasattr(self, '_xrot_w1'):
            self._xrot_w1 = torch.empty(4096, dtype=torch.float32, device=self.dev)
            self._xrot_w1_ptr = int(self._xrot_w1.data_ptr())
        exp = lay['exp']
        moe_li = int(self.scan['layer_to_moe'][lay['L']])
        rates = self.scan['rates_of_layer'][moe_li].astype(np.int64)
        sk1_c = np.asarray([int(c['w1']['sk1']) for c in self.scan['combos']], dtype=np.int64)
        sk2_c = np.asarray([int(c['w2']['sk1']) for c in self.scan['combos']], dtype=np.int64)
        k1 = exp['k1'].astype(np.int64); L1 = exp['L1'].astype(np.int64); logn1 = exp['logn1'].astype(np.int64)
        k2 = exp['k2'].astype(np.int64); L2 = exp['L2'].astype(np.int64); logn2 = exp['logn2'].astype(np.int64)
        meta1 = k1 | (L1 << 4) | (logn1 << 8) | (sk1_c[rates] << 16)
        meta2 = k2 | (L2 << 4) | (logn2 << 8) | (sk2_c[rates] << 16)
        eids = np.arange(N_EXPERTS, dtype=np.int64)
        su1 = np.int64(exp['su1'].data_ptr()) + eids * (4096 * 4)
        sv1 = np.int64(exp['sv1'].data_ptr()) + eids * (768 * 4)
        su2 = np.int64(exp['su2'].data_ptr()) + eids * (768 * 4)
        sv2 = np.int64(exp['sv2'].data_ptr()) + eids * (4096 * 4)
        ranks = np.arange(10, dtype=np.int64)
        xrot_ptr = int(self._xrot_w1_ptr)
        dout1 = np.int64(self.signs[4096].data_ptr())
        dout2 = np.int64(self.signs[768].data_ptr())
        rows_tpl = np.zeros((N_EXPERTS, 16), dtype=np.int64)
        rows_tpl[:, 1] = sv1; rows_tpl[:, 2] = xrot_ptr; rows_tpl[:, 4] = su1
        rows_tpl[:, 5] = dout1; rows_tpl[:, 7] = meta1
        rows_tpl[:, 9] = sv2; rows_tpl[:, 12] = su2
        rows_tpl[:, 13] = dout2; rows_tpl[:, 15] = meta2
        tab = dict(
            rows_tpl=rows_tpl, meta1=meta1, meta2=meta2, su1=su1, su2=su2,
            sv1=sv1, sv2=sv2, dout1=dout1, dout2=dout2, xrot=xrot_ptr,
            rank_p1=self._moe_p1_base + ranks * self._moe_p1_stride,
            rank_h=self._moe_h_base + ranks * (4096 * 4),
            rank_x2=self._moe_x2_base + ranks * (4096 * 4),
            rank_p2=self._moe_p2_base + ranks * self._moe_p2_stride,
            rank_y=self._moe_y_base + ranks * (768 * 4),
            norm_w=lay['raw']['ffn.routed_expert_norm.weight'].reshape(-1).contiguous(),
        )
        if '_moe_desc_t' not in lay:
            dt = torch.zeros((16, 16), dtype=torch.int64).pin_memory()
            lay['_moe_desc_t'] = dt; lay['_moe_desc_np'] = dt.numpy()
        if '_moe_desc_dev' not in lay:
            lay['_moe_desc_dev'] = torch.zeros((16, 16), dtype=torch.int64, device=self.dev)
        tab['desc_np'] = lay['_moe_desc_np']
        tab['desc_cpu'] = lay['_moe_desc_t']
        tab['desc_dev'] = lay['_moe_desc_dev']
        tab['base_cache_ptr'] = np.int64(self.offload.cache_words.data_ptr()) if self._offload_active else np.int64(0)
        lay['_moe_fast_tab'] = tab
        return tab

    def _moe_full_graph_capable(self):
        if not (bool(getattr(self, '_offload_active', False)) and self.offload is not None
                and self._source is not None
                and getattr(self._source, 'kind', None) in ('pinned', 'tiered')
                and int(self.cfg.moe_num_experts_per_tok) == 10):
            return False
        return True

    def _init_moe_graph_tables(self):
        if getattr(self, '_moe_graph_tables_ready', False):
            return
        if not self._moe_full_graph_capable():
            raise RuntimeError('pinned or tiered offload required for full MoE graph')
        off = self.offload
        cache = off.cache
        tiered = bool(getattr(off, 'tiered', False))
        if not tiered:
            off._fast_tables_init(); off._fast_tables_sync()
        moe_Ls = list(self.scan['moe_Ls'])
        self._moe_graph_layers = moe_Ls
        n_moe = len(moe_Ls)
        self._moe_graph_layer_index = {int(L): i for i, L in enumerate(moe_Ls)}
        rows_list = []
        for L in moe_Ls:
            lay = self.layers[L]
            tab = self._ensure_moe_fast_tables(lay)
            rows_list.append(np.asarray(tab['rows_tpl'], dtype=np.int64))
        rows_np = np.stack(rows_list, axis=0).reshape(n_moe, N_EXPERTS, 16)
        self._moe_rows_tpl_dev = torch.from_numpy(np.ascontiguousarray(rows_np)).to(self.dev).contiguous()
        tiered = bool(getattr(off, 'tiered', False))
        if tiered:
            src = self._source
            tbl = np.zeros((n_moe, N_EXPERTS, 2), dtype=np.int64)
            tblv = np.zeros((n_moe, N_EXPERTS, 2), dtype=np.int64)
            T2_FLAG = -(1 << 63)
            t3_buf = getattr(off, '_t3_buf', None)
            dummy = int(t3_buf.data_ptr()) if t3_buf is not None else 0
            for mi in range(n_moe):
                rates = self.scan['rates_of_layer'][mi]
                for eid in range(N_EXPERTS):
                    t, gp, dp = src.expert_ptrs(mi, eid)
                    if t == TIER_T3:
                        if dummy == 0:
                            raise RuntimeError('Tier-3 table requires staging buffer')
                        gb = int(self.scan['combos'][int(rates[eid])]['gu_bytes'])
                        gp = dummy; dp = dummy + gb
                    gpi = int(gp); dpi = int(dp)
                    tbl[mi, eid, 0] = gpi; tbl[mi, eid, 1] = dpi
                    if t == TIER_T2:
                        # Mark pinned-host pointers for the verify-graph T2
                        # prefetch kernel (bit 63 = negative signed int64).
                        gpi += T2_FLAG; dpi += T2_FLAG
                    tblv[mi, eid, 0] = gpi; tblv[mi, eid, 1] = dpi
            self._tier_expert_tbl_np = tbl
            self._moe_host_gu_addr = None
            self._moe_host_dn_addr = None
            self._moe_expert_tbl_cpu = torch.from_numpy(np.ascontiguousarray(tbl)).pin_memory()
            self._moe_expert_tbl_np = self._moe_expert_tbl_cpu.numpy()
            self._moe_expert_tbl_dev = self._moe_expert_tbl_cpu.to(self.dev).contiguous()
            self._ver_expert_tbl_cpu = torch.from_numpy(np.ascontiguousarray(tblv)).pin_memory()
            self._ver_expert_tbl_np = self._ver_expert_tbl_cpu.numpy()
            self._ver_expert_tbl_dev = self._ver_expert_tbl_cpu.to(self.dev).contiguous()
        else:
            arena_ptr = int(self._arena.ptr) if self._arena is not None and hasattr(self._arena, 'ptr') else 0
            host_gu = np.zeros((n_moe, N_EXPERTS), dtype=np.int64)
            host_dn = np.zeros((n_moe, N_EXPERTS), dtype=np.int64)
            for mi in range(n_moe):
                base_gu = arena_ptr + int(off.layout.layer_off_gu[mi])
                base_dn = arena_ptr + int(off.layout.layer_off_dn[mi])
                host_gu[mi] = base_gu + np.asarray(self.scan['off_w1'][mi], dtype=np.int64)
                host_dn[mi] = base_dn + np.asarray(self.scan['off_w2'][mi], dtype=np.int64)
            self._moe_host_gu_addr = host_gu
            self._moe_host_dn_addr = host_dn
            self._moe_expert_tbl_cpu = torch.zeros((n_moe, N_EXPERTS, 2), dtype=torch.int64).pin_memory()
            self._moe_expert_tbl_np = self._moe_expert_tbl_cpu.numpy()
            self._moe_expert_tbl_dev = torch.zeros((n_moe, N_EXPERTS, 2), dtype=torch.int64, device=self.dev)
            self._rebuild_moe_expert_table(copy_to_gpu=True, blocking=True)
        self._moe_routes_saved_dev = torch.zeros((n_moe, 16), dtype=torch.int64, device=self.dev)
        self._moe_routes_saved_cpu = torch.zeros((n_moe, 16), dtype=torch.int64).pin_memory()
        self._moe_route_ready_evt = torch.cuda.Event()
        self._moe_route_copy_evt = torch.cuda.Event()
        self._moe_tbl_sig = self._moe_cache_sig()
        self._moe_graph_tables_ready = True

    def _refresh_tiered_expert_table(self):
        if not getattr(self, '_moe_graph_tables_ready', False):
            return
        if self._source is None or getattr(self._source, 'kind', None) != 'tiered':
            return
        off = self.offload; src = self._source
        n_moe = len(self._moe_graph_layers)
        tbl = np.zeros((n_moe, N_EXPERTS, 2), dtype=np.int64)
        tblv = np.zeros((n_moe, N_EXPERTS, 2), dtype=np.int64)
        T2_FLAG = -(1 << 63)
        t3_buf = getattr(off, '_t3_buf', None)
        dummy = int(t3_buf.data_ptr()) if t3_buf is not None else 0
        for mi in range(n_moe):
            rates = self.scan['rates_of_layer'][mi]
            for eid in range(N_EXPERTS):
                t, gp, dp = src.expert_ptrs(mi, eid)
                if t == TIER_T3:
                    gb = int(self.scan['combos'][int(rates[eid])]['gu_bytes'])
                    gp = dummy; dp = dummy + gb
                gpi = int(gp); dpi = int(dp)
                tbl[mi, eid, 0] = gpi; tbl[mi, eid, 1] = dpi
                if t == TIER_T2:
                    gpi += T2_FLAG; dpi += T2_FLAG
                tblv[mi, eid, 0] = gpi; tblv[mi, eid, 1] = dpi
        self._tier_expert_tbl_np = tbl
        self._moe_expert_tbl_cpu.copy_(torch.from_numpy(tbl))
        self._moe_expert_tbl_dev.copy_(self._moe_expert_tbl_cpu)
        if getattr(self, '_ver_expert_tbl_cpu', None) is not None:
            self._ver_expert_tbl_cpu.copy_(torch.from_numpy(tblv))
            self._ver_expert_tbl_dev.copy_(self._ver_expert_tbl_cpu)
        torch.cuda.current_stream().synchronize()

    def reserve_for_dflash(self, verbose=False):
        """Release the disposable flat T1 slab (~0.9 GiB) before loading DFlash-2.

        Experts stored in the extra slab are copied into the unused tail of the
        T2 pinned arena; the slab tensor is then freed so DFlash reuses that VRAM."""
        if getattr(self, '_dflash_reserved', False):
            return
        self._dflash_reserved = True
        ctx = getattr(self, '_tier_ctx', None)
        if ctx is None:
            return
        bufs = ctx.get('t1_bufs') or []
        pl = ctx['placement']
        if len(bufs) < 2 or bufs[1] is None:
            return
        main_buf, extra_buf = bufs[0], bufs[1]
        mask = (pl['tier_of'] == TIER_T1) & (pl['t1_buf_id'] == 1)
        coords = np.argwhere(mask)
        t2 = ctx.get('t2_arena')
        if t2 is None:
            raise RuntimeError('T2 arena unavailable for DFlash reserve')
        cur = int(pl['t2_total_bytes'])
        arena_nb = int(t2.nbytes)
        items = []
        for li, eid in coords.tolist():
            li = int(li); eid = int(eid)
            r = int(self.scan['rates_of_layer'][li, eid])
            g = self.scan['combos'][r]
            gb = int(g['gu_bytes']); db = int(g['dn_bytes']); nb = gb + db
            off = int(pl['t1_byte_off'][li, eid])
            start = (cur + 4095) & ~4095
            if start + nb > arena_nb:
                raise RuntimeError('T2 spare capacity exhausted while reserving for DFlash')
            items.append((li, eid, off, start, nb))
            cur = start + nb
        if not items:
            # no expert happened to live in the extra slab; still free it
            pass
        else:
            torch.cuda.current_stream().synchronize()
            stream = torch.cuda.current_stream().cuda_stream
            chunk_cap = 128 * 1024 * 1024
            tmp = PinnedArena(chunk_cap)
            try:
                pos = 0
                while pos < len(items):
                    chunk = []
                    buf_b = 0
                    while pos < len(items):
                        li, eid, off, start, nb = items[pos]
                        nb_a = (nb + 15) & ~15
                        if chunk and buf_b + nb_a > chunk_cap:
                            break
                        chunk.append((li, eid, off, start, nb, buf_b))
                        buf_b += nb_a
                        pos += 1
                    for li, eid, off, start, nb, b in chunk:
                        tmp.copy_d2h(extra_buf, off, b, nb, stream)
                    torch.cuda.current_stream().synchronize()
                    for li, eid, off, start, nb, b in chunk:
                        np.copyto(t2.np[start:start + nb], tmp.np[b:b + nb])
                        pl['tier_of'][li, eid] = TIER_T2
                        pl['t2_pair_off'][li, eid] = start
                        pl['t1_buf_id'][li, eid] = -1
                        pl['t1_byte_off'][li, eid] = -1
            finally:
                try: tmp.free()
                except Exception: pass
        moved_bytes = int(sum(it[4] for it in items))
        moved = len(items)
        if cur > 0:
            pl['t2_total_bytes'] = int((cur + 4095) & ~4095)
        pl['bytes_t1'] = int(pl['bytes_t1']) - moved_bytes
        pl['bytes_t2'] = int(pl['bytes_t2']) + moved_bytes
        pl['n_t1'] = int(pl['n_t1']) - moved
        pl['n_t2'] = int(pl['n_t2']) + moved
        ctx['t1_bufs'] = [main_buf]
        pl['t1_caps'] = [int(pl['t1_caps'][0])] if pl.get('t1_caps') else []
        if 't1_free' in ctx:
            ctx['t1_free'] = ctx['t1_free'][:1]
        src = self._source
        if src is not None and hasattr(src, 'set_t1_bufs'):
            src.set_t1_bufs([main_buf])
        self._tier_placement = pl
        self._tier_of_np = pl['tier_of']
        self._tier_has_t3 = bool(int(pl['n_t3']) > 0)
        lw = ctx.get('layer_writer')
        if lw is not None:
            lw.t1_bufs = [main_buf]
        del extra_buf, bufs
        try:
            import gc as _gc
            _gc.collect()
        except Exception:
            pass
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        if getattr(self, '_moe_graph_tables_ready', False):
            self._refresh_tiered_expert_table()
        if verbose:
            print(f"[nemochonk.tiered] DFlash reserve moved {moved} experts/{moved_bytes/2**30:.3f}GiB "
                  f"T1={pl['bytes_t1']/2**30:.3f}GiB T2={pl['bytes_t2']/2**30:.3f}GiB "
                  f"T3={pl['bytes_t3']/2**30:.3f}GiB", flush=True)

    def _moe_cache_sig(self):
        st = self.offload.cache.stats
        return (int(st.get('admitted', 0)), int(st.get('evicted', 0)),
                int(st.get('prefill_evicted', 0)), int(st.get('prefill_swaps', 0)),
                int(getattr(self.offload, '_ver_copy_version', 0)))

    def _rebuild_moe_expert_table(self, copy_to_gpu=True, blocking=False):
        off = self.offload
        if getattr(off, 'tiered', False) or getattr(self._source, 'kind', None) == 'tiered':
            return
        cache = off.cache
        off._fast_tables_sync()
        n_moe = len(self._moe_graph_layers)
        owner = cache.owner_slot
        base = np.int64(cache.cache.data_ptr())
        gu = base + off._fast_gu[:n_moe].astype(np.int64) * 4
        dn = base + off._fast_dn[:n_moe].astype(np.int64) * 4
        mask = owner[:n_moe] >= 0
        tbl = self._moe_expert_tbl_np
        tbl[:, :, 0] = np.where(mask, gu, self._moe_host_gu_addr)
        tbl[:, :, 1] = np.where(mask, dn, self._moe_host_dn_addr)
        pending = getattr(off, '_pending_slots', None)
        if pending:
            for r, sl in list(pending):
                if sl < len(cache.slot_L[r]):
                    l = int(cache.slot_L[r][sl]); e = int(cache.slot_E[r][sl])
                    if 0 <= l < n_moe:
                        tbl[l, e, 0] = self._moe_host_gu_addr[l, e]
                        tbl[l, e, 1] = self._moe_host_dn_addr[l, e]
        if copy_to_gpu:
            if blocking:
                self._moe_expert_tbl_dev.copy_(self._moe_expert_tbl_cpu)
            else:
                self._moe_expert_tbl_dev.copy_(self._moe_expert_tbl_cpu, non_blocking=True)

    def _ensure_moe_table_current(self):
        if self.offload is not None and not getattr(self.offload, 'tiered', False):
            self.offload.poll_copy_batches()
        if not getattr(self, '_moe_graph_tables_ready', False):
            self._init_moe_graph_tables()
        if self.offload is not None and getattr(self.offload, 'tiered', False):
            return
        sig = self._moe_cache_sig()
        if sig != getattr(self, '_moe_tbl_sig', None):
            self._rebuild_moe_expert_table(copy_to_gpu=True)
            self._moe_tbl_sig = sig

    def _graph_moe_post_capture(self, lay):
        cfg = self.cfg; eps = cfg.rms_norm_eps
        tab = lay['_moe_fast_tab']
        desc = tab['desc_dev']
        n = int(self.cfg.moe_num_experts_per_tok)
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
        gridn = int(getattr(self, '_moe_gridn_override', 0) or 0) or max(1, 64 // max(1, n))
        self._moe_row_batched_all(lay, desc, 0, n, 4096, 768, gridn, t7, t10)
        self.ext.nemo_lds64_w1_epi_batched_all(desc, n, 4096, clamp)
        self.ext.prewht_batched_w2(desc, n, self.signs[4096], 4096, 2048)
        self._moe_row_batched_all(lay, desc, 8, n, 768, 4096, gridn, t7, t10)
        self.ext.nemo_lds64_w2_epi_batched_all(desc, n, 768)
        self.ext.moe_reduce_rmsnorm_batched_dev(
            desc, n, 768, tab['norm_w'], self._moe_zr, float(eps), self._route_wts_gpu)
        up_e = lay['dense']['ffn.routed_expert_up_proj.weight']
        u_shared = lay['dense']['ffn.shared_w2.weight']['_out1d']
        raw = lay['raw']
        if up_e.get('kind') == 'int8':
            self.ext.int8_gemv_v2_wide(
                up_e['q'], up_e['scale'], self._moe_zr, u_shared,
                self._mid_buf,
                raw['ffn_connection.writer.write_logit'].float().contiguous(),
                raw['ffn_connection.writer.retention_logit'].float().contiguous(),
                self._g_streams, int(up_e['M']), int(up_e['N']),
                float(cfg.wide_residual_max_forget))
        else:
            u_routed = self._linear(lay, 'ffn.routed_expert_up_proj.weight', self._moe_zr)
            self.ext.wide_write2(
                self._mid_buf, u_routed, u_shared,
                raw['ffn_connection.writer.write_logit'].float().contiguous(),
                raw['ffn_connection.writer.retention_logit'].float().contiguous(),
                self._g_streams, HIDDEN, float(cfg.wide_residual_max_forget))

    def _post_token_moe_cache_update(self):
        off = self.offload
        # Wait for the graph(s) to finish on the compute stream, then copy the small
        # route table directly.  Using the offload copy stream here added a large
        # serialization penalty at long context on ROCm; default-stream sync is exact
        # and keeps only the lm_head overlap cost.
        torch.cuda.current_stream().synchronize()
        self._moe_routes_saved_cpu.copy_(self._moe_routes_saved_dev)
        ids_all = self._moe_routes_saved_cpu.numpy()
        n = int(self.cfg.moe_num_experts_per_tok)
        for L in self._moe_graph_layers:
            ids_np = np.ascontiguousarray(ids_all[self._moe_graph_layer_index[int(L)], :n])
            off.prepare_decode_layer_fast(int(L), ids_np)
        self._rebuild_moe_expert_table(copy_to_gpu=True)
        self._moe_tbl_sig = self._moe_cache_sig()

    def _graph_moe_post_fast(self, lay, ids_np, wts_np):
        cfg = self.cfg; eps = cfg.rms_norm_eps
        tab = self._ensure_moe_fast_tables(lay)
        if self._offload_active:
            gu_w, dn_w, _prep = self.offload.prepare_decode_layer_fast(lay['L'], ids_np)
            pv1 = tab['base_cache_ptr'] + gu_w * 4
            pv2 = tab['base_cache_ptr'] + dn_w * 4
        else:
            exp = lay['exp']; raise RuntimeError('non-offload graph post not supported')
        eids = np.asarray(ids_np, dtype=np.int64)
        n = int(len(eids))
        arr = tab['desc_np']
        arr[:n] = tab['rows_tpl'][eids]
        arr[:n, 0] = pv1
        arr[:n, 3] = tab['rank_p1'][:n]
        arr[:n, 6] = tab['rank_h'][:n]
        arr[:n, 8] = pv2
        arr[:n, 10] = tab['rank_x2'][:n]
        arr[:n, 11] = tab['rank_p2'][:n]
        arr[:n, 14] = tab['rank_y'][:n]
        desc_cpu = tab['desc_cpu']
        desc_dev = tab['desc_dev']
        desc_dev.copy_(desc_cpu, non_blocking=True)
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
        gridn = int(getattr(self, '_moe_gridn_override', 0) or 0) or max(1, 64 // max(1, n))
        self._moe_row_batched_all(lay, desc_dev, 0, n, 4096, 768, gridn, t7, t10)
        self.ext.nemo_lds64_w1_epi_batched_all(desc_dev, n, 4096, clamp)
        self.ext.prewht_batched_w2(desc_dev, n, self.signs[4096], 4096, 2048)
        self._moe_row_batched_all(lay, desc_dev, 8, n, 768, 4096, gridn, t7, t10)
        self.ext.nemo_lds64_w2_epi_batched_all(desc_dev, n, 768)
        self.ext.moe_reduce_rmsnorm_batched(desc_dev, n, 768, tab['norm_w'],
                                            self._moe_zr, float(eps), wts_np.tolist())
        u_routed = self._linear(lay, 'ffn.routed_expert_up_proj.weight', self._moe_zr)
        u_shared = lay['dense']['ffn.shared_w2.weight']['_out1d']
        raw = lay['raw']
        self.ext.wide_write2(
            self._mid_buf, u_routed, u_shared,
            raw['ffn_connection.writer.write_logit'].float().contiguous(),
            raw['ffn_connection.writer.retention_logit'].float().contiguous(),
            self._g_streams, HIDDEN, float(cfg.wide_residual_max_forget))

    def _graph_moe_post_tiered(self, lay, ids_np, wts_np):
        cfg = self.cfg; eps = cfg.rms_norm_eps
        tab = self._ensure_moe_fast_tables(lay)
        off = self.offload
        li = int(off.layer_to_moe[int(lay['L'])])
        p1, p2, tiers = off.resolve_decode_ptrs(li, ids_np)
        eids = np.asarray(ids_np, dtype=np.int64)
        n = int(len(eids))
        arr = tab['desc_np']
        arr[:n] = tab['rows_tpl'][eids]
        arr[:n, 0] = p1
        arr[:n, 3] = tab['rank_p1'][:n]
        arr[:n, 6] = tab['rank_h'][:n]
        arr[:n, 8] = p2
        arr[:n, 10] = tab['rank_x2'][:n]
        arr[:n, 11] = tab['rank_p2'][:n]
        arr[:n, 14] = tab['rank_y'][:n]
        desc_cpu = tab['desc_cpu']; desc_dev = tab['desc_dev']
        desc_dev.copy_(desc_cpu, non_blocking=True)
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
        gridn = int(getattr(self, '_moe_gridn_override', 0) or 0) or max(1, 64 // max(1, n))
        self._moe_row_batched_all(lay, desc_dev, 0, n, 4096, 768, gridn, t7, t10)
        self.ext.nemo_lds64_w1_epi_batched_all(desc_dev, n, 4096, clamp)
        self.ext.prewht_batched_w2(desc_dev, n, self.signs[4096], 4096, 2048)
        self._moe_row_batched_all(lay, desc_dev, 8, n, 768, 4096, gridn, t7, t10)
        self.ext.nemo_lds64_w2_epi_batched_all(desc_dev, n, 768)
        self.ext.moe_reduce_rmsnorm_batched(desc_dev, n, 768, tab['norm_w'],
                                            self._moe_zr, float(eps), wts_np.tolist())
        u_routed = self._linear(lay, 'ffn.routed_expert_up_proj.weight', self._moe_zr)
        u_shared = lay['dense']['ffn.shared_w2.weight']['_out1d']
        raw = lay['raw']
        self.ext.wide_write2(
            self._mid_buf, u_routed, u_shared,
            raw['ffn_connection.writer.write_logit'].float().contiguous(),
            raw['ffn_connection.writer.retention_logit'].float().contiguous(),
            self._g_streams, HIDDEN, float(cfg.wide_residual_max_forget))

    def _graph_moe_post(self, lay):
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps
        self._route_pack_pin.copy_(self._route_pack_gpu, non_blocking=True)
        self._route_evt.record()
        self._route_evt.synchronize()
        ids_np = self._route_ids_pin.numpy()
        wts_np = self._route_wts_pin.numpy()
        ids = [int(x) for x in ids_np.tolist()]
        if self._offload_active and getattr(self.offload, 'tiered', False):
            self._graph_moe_post_tiered(lay, ids_np, wts_np)
            return
        if self._offload_active and len(set(ids)) == len(ids):
            self._graph_moe_post_fast(lay, ids_np, wts_np)
            return
        wts = [float(x) for x in wts_np.tolist()]
        packed_offsets = None
        if self._offload_active:
            packed_offsets, _prep = self.offload.prepare_decode_layer(lay['L'], ids)
        if len(set(ids)) == len(ids):
            exp_list = [(eid, float(wts[i]), i) for i, eid in enumerate(ids)]
        else:
            pairs = sorted(zip(ids, wts, range(len(ids))), key=lambda z: z[0])
            seen = {}
            for eid, wt, slot in pairs:
                seen.setdefault(eid, []).append((wt, slot))
            exp_list = [(eid, sum(w for w, _ in seen[eid]), seen[eid][0][1])
                        for eid in sorted(seen)]
        if not hasattr(self, '_moe_h'):
            max_sk1 = max(int(c['w1']['sk1']) for c in self.scan['combos'])
            max_sk2 = max(int(c['w2']['sk1']) for c in self.scan['combos'])
            self._moe_max_sk1 = max_sk1; self._moe_max_sk2 = max_sk2
            self._moe_h = torch.empty((10, 4096), dtype=torch.float32, device=self.dev)
            self._moe_xrot2 = torch.empty((10, 4096), dtype=torch.float32, device=self.dev)
            self._moe_y = torch.empty((10, 768), dtype=torch.float32, device=self.dev)
            self._moe_part1 = torch.empty((10, max_sk1, 4096), dtype=torch.float32, device=self.dev)
            self._moe_part2 = torch.empty((10, max_sk2, 768), dtype=torch.float32, device=self.dev)
            self._moe_h_base = self._moe_h.data_ptr()
            self._moe_x2_base = self._moe_xrot2.data_ptr()
            self._moe_y_base = self._moe_y.data_ptr()
            self._moe_p1_base = self._moe_part1.data_ptr()
            self._moe_p2_base = self._moe_part2.data_ptr()
            self._moe_p1_stride = max_sk1 * 4096 * 4
            self._moe_p2_stride = max_sk2 * 768 * 4
            self._moe_zr = torch.empty(768, dtype=torch.float32, device=self.dev)
        xrot_w1_ptr = self._xrot_w1_ptr
        moe_li = self.scan['layer_to_moe'][lay['L']]
        st_cache = lay.get('_moe_st')
        if st_cache is None:
            st_cache = [None] * 512; lay['_moe_st'] = st_cache
        base_cache_ptr = int(self.offload.cache_words.data_ptr()) if self._offload_active else 0
        items = []
        for eid, wt_val, slot0 in exp_list:
            stt = st_cache[eid]
            if stt is None:
                m1 = self._expert_meta(lay, 'w1', eid)
                m2 = self._expert_meta(lay, 'w2', eid)
                r = int(self.scan['rates_of_layer'][moe_li, eid])
                combo = self.scan['combos'][r]
                w1m = combo['w1']; w2m = combo['w2']
                stt = (r, int(m1['k']), int(m1['L']), int(m1['M']), int(m1['N']),
                       int(w1m['sk1']), int(w1m['grid1']),
                       int(m1['su'].data_ptr()), int(m1['sv'].data_ptr()),
                       int(m1['dout'].data_ptr()), m1['tab'],
                       int(m2['k']), int(m2['L']), int(m2['M']), int(m2['N']),
                       int(w2m['sk1']), int(w2m['grid1']),
                       int(m2['su'].data_ptr()), int(m2['sv'].data_ptr()),
                       int(m2['dout'].data_ptr()), m2['tab'],
                       int(m2['din'].data_ptr()), int(m2['blk']),
                       int(m1['logn']), int(m2['logn']))
                st_cache[eid] = stt
            if self._offload_active:
                goff, doff = packed_offsets[slot0]
                pv1_ptr = base_cache_ptr + int(goff) * 4
                pv2_ptr = base_cache_ptr + int(doff) * 4
            else:
                pv1 = self._expert_packed_view_prefill(lay, 'w1', eid)
                pv2 = self._expert_packed_view_prefill(lay, 'w2', eid)
                pv1_ptr = int(pv1.data_ptr()); pv2_ptr = int(pv2.data_ptr())
            items.append((eid, float(wt_val), slot0, stt, pv1_ptr, pv2_ptr))
        ordered = items
        n_exp = len(ordered)
        h_base = self._moe_h_base; x2_base = self._moe_x2_base; y_base = self._moe_y_base
        p1_base = self._moe_p1_base; p2_base = self._moe_p2_base
        p1_stride = self._moe_p1_stride; p2_stride = self._moe_p2_stride
        if '_moe_desc_t' not in lay:
            dt = torch.zeros((16, 16), dtype=torch.int64).pin_memory()
            lay['_moe_desc_t'] = dt; lay['_moe_desc_np'] = dt.numpy()
            lay['_moe_desc_dev'] = torch.zeros((16, 16), dtype=torch.int64, device=self.dev)
        arr = lay['_moe_desc_np']
        for slot, it in enumerate(ordered):
            stt = it[3]; rank = it[2]
            row = arr[slot]
            row[0] = it[4]; row[1] = stt[8]; row[2] = xrot_w1_ptr
            row[3] = p1_base + rank * p1_stride; row[4] = stt[7]; row[5] = stt[9]
            row[6] = h_base + rank * 16384
            row[8] = it[5]; row[9] = stt[18]; row[10] = x2_base + rank * 16384
            row[11] = p2_base + rank * p2_stride; row[12] = stt[17]; row[13] = stt[19]
            row[14] = y_base + rank * 3072
            row[7] = int(stt[1]) | (int(stt[2]) << 4) | (int(stt[23]) << 8) | (int(stt[5]) << 16)
            row[15] = int(stt[11]) | (int(stt[12]) << 4) | (int(stt[24]) << 8) | (int(stt[15]) << 16)
        lay['_moe_desc_dev'].copy_(lay['_moe_desc_t'], non_blocking=True)
        desc_gpu = lay['_moe_desc_dev']
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
        gridn = int(getattr(self, '_moe_gridn_override', 0) or 0) or max(1, 64 // max(1, n_exp))
        self._moe_row_batched_all(lay, desc_gpu, 0, n_exp, 4096, 768, gridn, t7, t10)
        self.ext.nemo_lds64_w1_epi_batched_all(desc_gpu, n_exp, 4096, clamp)
        st0 = ordered[0][3]
        self.ext.prewht_batched_w2(desc_gpu, n_exp, self.signs[4096], st0[14], st0[22])
        self._moe_row_batched_all(lay, desc_gpu, 8, n_exp, 768, 4096, gridn, t7, t10)
        self.ext.nemo_lds64_w2_epi_batched_all(desc_gpu, n_exp, 768)
        norm_w = lay.get('_moe_norm_w_flat')
        if norm_w is None:
            norm_w = raw['ffn.routed_expert_norm.weight'].reshape(-1).contiguous()
            lay['_moe_norm_w_flat'] = norm_w
        self.ext.moe_reduce_rmsnorm_batched(desc_gpu, n_exp, 768, norm_w,
                                            self._moe_zr, float(eps),
                                            [it[1] for it in ordered])
        u_routed = self._linear(lay, 'ffn.routed_expert_up_proj.weight', self._moe_zr)
        u_shared = lay['dense']['ffn.shared_w2.weight']['_out1d']
        self.ext.wide_write2(
            self._mid_buf, u_routed, u_shared,
            raw['ffn_connection.writer.write_logit'].float().contiguous(),
            raw['ffn_connection.writer.retention_logit'].float().contiguous(),
            self._g_streams, HIDDEN, float(cfg.wide_residual_max_forget))

    def _gdp_snapshot_t3(self):
        shadow = getattr(self, '_gdp_shadow', None)
        if shadow is None:
            shadow = {}
            for lay in self.layers:
                if 'conv_state' in lay:
                    shadow[int(lay['L'])] = (torch.empty_like(lay['conv_state']),
                                             torch.empty_like(lay['recur_state']))
            self._gdp_shadow = shadow
        for lay in self.layers:
            if 'conv_state' in lay:
                sc, sr = shadow[int(lay['L'])]
                sc.copy_(lay['conv_state']); sr.copy_(lay['recur_state'])

    def _gdp_restore_t3(self):
        shadow = getattr(self, '_gdp_shadow', None)
        if shadow is None:
            return
        for lay in self.layers:
            if 'conv_state' in lay:
                sc, sr = shadow[int(lay['L'])]
                lay['conv_state'].copy_(sc); lay['recur_state'].copy_(sr)

    def _post_routes_after_graph(self):
        """Consume copied route IDs while the final lm_head graph runs.

        Returns True only when a Tier-3 expert was selected and the token must
        be replayed exactly through the eager path."""
        off = self.offload
        ids_all = self._moe_routes_saved_cpu.numpy()
        n = int(self.cfg.moe_num_experts_per_tok)
        if off is not None and getattr(off, 'tiered', False):
            n_moe = len(self._moe_graph_layers)
            ids = ids_all[:n_moe, :n].astype(np.int64)
            row = np.arange(n_moe, dtype=np.int64)[:, None]
            tiers = self._tier_of_np[row, ids]
            counts = np.bincount(tiers.ravel(), minlength=3)
            ta = off.tier_access
            ta[0] += int(counts[0]); ta[1] += int(counts[1]); ta[2] += int(counts[2])
            st = off.cache.stats
            k = int(tiers.size)
            st['accesses'] += k; st['hits'] += int(counts[0])
            st['misses'] += int(counts[1] + counts[2])
            st['gpu_misses'] += int(counts[1]); st['scratch_uses'] += int(counts[2])
            st['hit_rate'] = st['hits'] / max(1, st['accesses'])
            if self._tier_has_t3 and int(counts[2]) > 0:
                return True
            return False
        for L in self._moe_graph_layers:
            ids_np = np.ascontiguousarray(ids_all[self._moe_graph_layer_index[int(L)], :n])
            off.prepare_decode_layer_fast(int(L), ids_np)
        sig = self._moe_cache_sig()
        if sig != getattr(self, '_moe_tbl_sig', None):
            self._rebuild_moe_expert_table(copy_to_gpu=True)
            self._moe_tbl_sig = sig
        return False

    def _run_graph_token(self, token_id: int):
        if self.pos >= self.max_ctx:
            raise RuntimeError(f'context length {self.pos} >= max_ctx {self.max_ctx}')
        self._sync_gdp_canon()
        self._begin_token()
        tok = int(token_id)
        self._emb_pin.copy_(self.embed_cpu[tok])
        self._g_emb.copy_(self._emb_pin, non_blocking=True)
        pos_here = int(self.pos)
        self._pos_buf.fill_(pos_here)
        b = self._graph_bundle
        full_moe = bool(getattr(self, '_moe_full_graph', False))
        if full_moe:
            off = self.offload
            tiered = bool(off is not None and getattr(off, 'tiered', False))
            if (not tiered) or not getattr(self, '_moe_graph_tables_ready', False):
                self._ensure_moe_table_current()
            has_t3 = bool(getattr(self, '_tier_has_t3', False))
            need_routes = (not tiered) or has_t3
            if has_t3:
                self._gdp_snapshot_t3()
            long_dsa = (pos_here + 1) > int(self.cfg.dsa_topk)
            g = b.layers_long if (long_dsa and b.layers_long is not None) else b.layers_short
            g.replay()
            if need_routes:
                self._moe_routes_saved_cpu.copy_(self._moe_routes_saved_dev, non_blocking=True)
                self._moe_route_copy_evt.record()
            b.final_graph.replay()
            if need_routes:
                self._moe_route_copy_evt.synchronize()
                fallback = self._post_routes_after_graph()
                if fallback:
                    torch.cuda.current_stream().synchronize()
                    self._gdp_restore_t3()
                    self._forward_token(tok, compute_logits=True)
                    return
        else:
            i = 0
            long_dsa = (pos_here + 1) > int(self.cfg.dsa_topk)
            while i < len(self.layers):
                if i in b.dense_graphs:
                    end, g = b.dense_graphs[i]
                    g.replay()
                    i = end
                    continue
                lay = self.layers[i]
                mp = b.moe_pre[i]
                if long_dsa and mp['long'] is not None:
                    mp['long'].replay()
                else:
                    mp['short'].replay()
                if not mp.get('full', False):
                    self._graph_moe_post(lay)
                i += 1
            b.final_graph.replay()
        self._graph_argmax_valid = True
        self.pos += 1

    def _run_dense_segment(self, a: int, b: int, include_embed: bool):
        if include_embed:
            self.ext.broadcast3(self._g_emb, self._g_streams, HIDDEN)
        for L in range(a, b):
            self._layer_step(self.layers[L], self._g_streams, 0)

    # ------------------------------------------------------------ layer forward
    def _layer_step(self, lay, streams: torch.Tensor, pos: int) -> torch.Tensor:
        """T=1 layer forward FP32 matching welq.models.nemochonk (decoder_layer_forward)."""
        self._last_xrot_key = None
        cfg = self.cfg
        spec = lay['spec']
        raw = lay['raw']
        eps = cfg.rms_norm_eps
        streams_pre = streams  # [1,3,H]
        pre_sc = None
        down_e = lay['dense'].get('ffn.routed_expert_down_proj.weight') if spec['ffn_type'] == 'moe' else None
        down_welq = (down_e is not None and down_e.get('kind') == 'welq')
        if spec['ffn_type'] == 'moe':
            x_mix, pre_sc = self._wide_read_norm2(
                streams_pre, raw['attention_connection.reader.read_logit'],
                raw['attention_norm.weight'], raw['ffn.shortcut_moe_reader.read_logit'],
                raw['ffn.shortcut_moe_pre_norm.weight'], eps,
                fuse_prewht=True, fuse_prewht2=down_welq)
            pre_sc = pre_sc[0]
        else:
            x_mix = self._wide_read_norm(streams_pre, raw['attention_connection.reader.read_logit'],
                                         raw['attention_norm.weight'], eps,
                                         fuse_prewht=True)  # [1,H]
        if spec['mixer_type'] == 'gdp':
            xi = x_mix[0]
            q0 = self._linear(lay, 'mixer.q_proj.weight', xi, prewht=True)
            k0 = self._linear(lay, 'mixer.k_proj.weight', xi, prewht=True)
            v0 = self._linear(lay, 'mixer.v_proj.weight', xi, prewht=True)
            z = self._linear(lay, 'mixer.o_gate_proj.weight', xi, prewht=True)
            if not hasattr(self, '_u0_buf'):
                self._u0_buf = torch.empty(DO, dtype=torch.float32, device=self.dev)
            u0 = self._u0_buf
            lb = cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None else -1e30
            o_e = lay['dense'].get('mixer.o_proj.weight')
            o_pw = (o_e is not None and o_e.get('kind') == 'welq')
            if o_pw:
                self.ext.gdp_step_fused_opt512_pw(q0, k0, v0, z, raw['mixer.decay_proj.weight'],
                                           raw['mixer.beta_proj.weight'], xi,
                                           lay['w_conv'], lay['conv_state'],
                                           raw['mixer.A_log'], raw['mixer.dt_bias'],
                                           raw['mixer.o_norm'], lay['recur_state'], u0,
                                           float(eps), float(lb), HIDDEN,
                                           self.signs[1536], self.xrot_buf[:1536],
                                           self._gdp_pw_counters)
            else:
                self.ext.gdp_step_fused_opt512(q0, k0, v0, z, raw['mixer.decay_proj.weight'],
                                        raw['mixer.beta_proj.weight'], xi,
                                        lay['w_conv'], lay['conv_state'],
                                        raw['mixer.A_log'], raw['mixer.dt_bias'],
                                        raw['mixer.o_norm'], lay['recur_state'], u0,
                                        float(eps), float(lb), HIDDEN)
            u_mix = self._linear(lay, 'mixer.o_proj.weight', u0, prewht=o_pw).unsqueeze(0)
        else:
            xi = x_mix[0]
            q = self._linear(lay, 'mixer.q_proj.weight', xi, prewht=True)
            kv_k = self._linear(lay, 'mixer.k_proj.weight', xi, prewht=True)
            v = self._linear(lay, 'mixer.v_proj.weight', xi, prewht=True)
            wk = F.linear(xi, raw['mixer.indexer_wk.weight'])
            k_idx = F.layer_norm(wk, (128,), raw['mixer.indexer_k_norm.weight'],
                                 raw['mixer.indexer_k_norm.bias'], cfg.dsa_norm_eps)
            self._kv_store_chunk(lay, kv_k.view(1, 256), v.view(1, 256), k_idx.view(1, 128), pos)
            kv_len = pos + 1
            if kv_len > cfg.dsa_topk:
                q_in = F.layer_norm(xi, (HIDDEN,), raw['mixer.indexer_q_input_norm.weight'],
                                    raw['mixer.indexer_q_input_norm.bias'], cfg.dsa_norm_eps)
                q_idx = F.linear(q_in, raw['mixer.indexer_wq_b.weight']).view(4, 128).contiguous()
                w_idx = (F.linear(xi, raw['mixer.indexer_weights_proj.weight'])
                         * ((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5)).contiguous()
                scores = self.sa_scores[:kv_len]
                self.ext.dsa_scores(q_idx.view(-1), w_idx, lay['idxk'], scores, kv_len, pos)
                keep = self.sa_keep[:kv_len]
                self.ext.dsa_topk_mask(scores, keep, kv_len, cfg.dsa_topk)
            else:
                keep = self._empty_u8
            q_contig = q.contiguous()
            self.ext.sparse_mqa_attn(q_contig, lay['kc'], lay['vc'],
                                     lay['ksc'] if lay['ksc'] is not None else self._empty_f32,
                                     lay['vsc'] if lay['vsc'] is not None else self._empty_f32,
                                     keep, self.attn_buf, kv_len, self.kv_mode)
            u_mix = self._linear(lay, 'mixer.o_proj.weight', self.attn_buf).unsqueeze(0)
        if spec['ffn_type'] == 'none':
            streams_mid = self._wide_write(
                streams_pre, u_mix,
                raw['attention_connection.writer.write_logit'],
                raw['attention_connection.writer.retention_logit'],
                cfg.wide_residual_max_forget,
                out=self._g_streams if self._graph_capture else None)
            return streams_mid
        streams_mid, x_ffn = self._wide_write_read_norm(
            streams_pre, u_mix,
            raw['attention_connection.writer.write_logit'],
            raw['attention_connection.writer.retention_logit'],
            raw['ffn_connection.reader.read_logit'], raw['ffn_norm.weight'],
            cfg.wide_residual_max_forget, eps, fuse_prewht=True)
        if spec['ffn_type'] == 'dense':
            h = self._clamped_relu2(self._linear(lay, 'ffn.w1.weight', x_ffn[0], prewht=True),
                                    cfg.squared_relu_tanh_clamp_scale, fuse_prewht=True)
            u_ffn = self._linear(lay, 'ffn.w2.weight', h, prewht=True).unsqueeze(0)
        else:
            u_ffn = self._moe_step(lay, streams_pre, x_ffn[0], x_sc=pre_sc)
        return self._wide_write(
            streams_mid, u_ffn,
            raw['ffn_connection.writer.write_logit'],
            raw['ffn_connection.writer.retention_logit'],
            cfg.wide_residual_max_forget,
            out=self._g_streams if self._graph_capture else None)

    def _moe_step(self, lay, streams_pre: torch.Tensor, x_ffn: torch.Tensor, x_sc=None) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps
        if x_sc is None:
            x_sc = self._wide_read_norm(streams_pre, raw['ffn.shortcut_moe_reader.read_logit'],
                                        raw['ffn.shortcut_moe_pre_norm.weight'], eps)[0]
        self._ensure_route_pack()
        down_e = lay['dense'].get('ffn.routed_expert_down_proj.weight')
        down_welq = (down_e is not None and down_e.get('kind') == 'welq')
        z_in = self._linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc,
                            prewht=down_welq, prewht_buf=2 if down_welq else 0)  # [768]
        self.ext.raw_gemv(x_sc.contiguous(), raw['ffn.gate.weight'],
                          self._gate_logits_buf, 512, HIDDEN)
        self.ext.router_topk10(self._gate_logits_buf, raw['ffn.router_biases'],
                               self._route_ids_gpu, self._route_wts_gpu,
                               float(cfg.moe_routed_scale))
        self._route_pack_pin.copy_(self._route_pack_gpu, non_blocking=True)
        self._route_evt.record()
        self._route_evt.synchronize()
        ids = [int(x) for x in self._route_ids_pin.tolist()]
        wts = [float(x) for x in self._route_wts_pin.tolist()]
        # unique-expert fast path (top-10 ids almost always distinct)
        if len(set(ids)) == len(ids):
            exp_list = [(eid, float(wts[i]), i) for i, eid in enumerate(ids)]
        else:
            pairs = sorted(zip(ids, wts, range(len(ids))), key=lambda z: z[0])
            seen = {}
            for eid, wt, slot in pairs:
                seen.setdefault(eid, []).append((wt, slot))
            exp_list = [(eid, sum(w for w, _ in seen[eid]), seen[eid][0][1])
                        for eid in sorted(seen)]
        packed_offsets = None
        ptr_override = None
        tiered = bool(self._offload_active and getattr(self.offload, 'tiered', False))
        if tiered:
            src = self.offload.source
            moe_st = self.scan['layer_to_moe'][lay['L']]
            base_full = int(self.offload.layout.layer_off_gu[moe_st])
            off_w1 = self.scan['off_w1'][moe_st]
            t3buf = self.offload._t3_buf; t3stride = int(self.offload._t3_stride)
            ptr_override = {}; t3n = 0
            stream = torch.cuda.current_stream().cuda_stream
            for eid, _wt, _s0 in exp_list:
                r = int(self.scan['rates_of_layer'][moe_st, eid])
                g = self.scan['combos'][r]
                t, gp, dp = src.expert_ptrs(moe_st, eid)
                if t == 2:
                    if t3n >= int(self.offload._t3_slots):
                        raise RuntimeError('T3 eager staging overflow')
                    nb = int(g['gu_bytes']) + int(g['dn_bytes'])
                    dst_off = t3n * t3stride
                    src.copy_range_to_gpu(t3buf, dst_off, base_full + int(off_w1[eid]),
                                          nb, stream)
                    gp = int(t3buf.data_ptr()) + dst_off
                    dp = gp + int(g['gu_bytes'])
                    t3n += 1
                ptr_override[eid] = (int(gp), int(dp))
        elif self._offload_active:
            packed_offsets, _prep = self.offload.prepare_decode_layer(lay['L'], ids)
        if not hasattr(self, '_moe_h'):
            max_sk1 = max(int(c['w1']['sk1']) for c in self.scan['combos'])
            max_sk2 = max(int(c['w2']['sk1']) for c in self.scan['combos'])
            self._moe_max_sk1 = max_sk1; self._moe_max_sk2 = max_sk2
            self._moe_h = torch.empty((10, 4096), dtype=torch.float32, device=self.dev)
            self._moe_xrot2 = torch.empty((10, 4096), dtype=torch.float32, device=self.dev)
            self._moe_y = torch.empty((10, 768), dtype=torch.float32, device=self.dev)
            self._moe_part1 = torch.empty((10, max_sk1, 4096), dtype=torch.float32, device=self.dev)
            self._moe_part2 = torch.empty((10, max_sk2, 768), dtype=torch.float32, device=self.dev)
            self._moe_h_base = self._moe_h.data_ptr()
            self._moe_x2_base = self._moe_xrot2.data_ptr()
            self._moe_y_base = self._moe_y.data_ptr()
            self._moe_p1_base = self._moe_part1.data_ptr()
            self._moe_p2_base = self._moe_part2.data_ptr()
            self._moe_p1_stride = max_sk1 * 4096 * 4
            self._moe_p2_stride = max_sk2 * 768 * 4
            self._moe_zr = torch.empty(768, dtype=torch.float32, device=self.dev)
        if not hasattr(self, '_xrot_w1'):
            self._xrot_w1 = torch.empty(4096, dtype=torch.float32, device=self.dev)
            self._xrot_w1_ptr = int(self._xrot_w1.data_ptr())
        xrot_w1 = self._xrot_w1[:768]
        self.ext.prewht_sign(z_in.contiguous(), self.signs[768], xrot_w1, 1, 768, 256)
        xrot_w1_ptr = self._xrot_w1_ptr
        moe_li = self.scan['layer_to_moe'][lay['L']]
        st_cache = lay.get('_moe_st')
        if st_cache is None:
            st_cache = [None] * 512; lay['_moe_st'] = st_cache
        base_cache_ptr = int(self.offload.cache_words.data_ptr()) if self._offload_active else 0
        items = []
        for eid, wt_val, slot0 in exp_list:
            stt = st_cache[eid]
            if stt is None:
                m1 = self._expert_meta(lay, 'w1', eid)
                m2 = self._expert_meta(lay, 'w2', eid)
                r = int(self.scan['rates_of_layer'][moe_li, eid])
                combo = self.scan['combos'][r]
                w1m = combo['w1']; w2m = combo['w2']
                stt = (r, int(m1['k']), int(m1['L']), int(m1['M']), int(m1['N']),
                       int(w1m['sk1']), int(w1m['grid1']),
                       int(m1['su'].data_ptr()), int(m1['sv'].data_ptr()),
                       int(m1['dout'].data_ptr()), m1['tab'],
                       int(m2['k']), int(m2['L']), int(m2['M']), int(m2['N']),
                       int(w2m['sk1']), int(w2m['grid1']),
                       int(m2['su'].data_ptr()), int(m2['sv'].data_ptr()),
                       int(m2['dout'].data_ptr()), m2['tab'],
                       int(m2['din'].data_ptr()), int(m2['blk']),
                       int(m1['logn']), int(m2['logn']))
                st_cache[eid] = stt
            if tiered:
                pv1_ptr, pv2_ptr = ptr_override[eid]
            elif self._offload_active:
                goff, doff = packed_offsets[slot0]
                pv1_ptr = base_cache_ptr + int(goff) * 4
                pv2_ptr = base_cache_ptr + int(doff) * 4
            else:
                pv1 = self._expert_packed_view_prefill(lay, 'w1', eid)
                pv2 = self._expert_packed_view_prefill(lay, 'w2', eid)
                pv1_ptr = int(pv1.data_ptr()); pv2_ptr = int(pv2.data_ptr())
            items.append((eid, float(wt_val), slot0, stt, pv1_ptr, pv2_ptr))
        ordered = items
        n_exp = len(ordered)
        h_base = self._moe_h_base; x2_base = self._moe_x2_base; y_base = self._moe_y_base
        p1_base = self._moe_p1_base; p2_base = self._moe_p2_base
        p1_stride = self._moe_p1_stride; p2_stride = self._moe_p2_stride
        if '_moe_desc_t' not in lay:
            dt = torch.zeros((16, 16), dtype=torch.int64).pin_memory()
            lay['_moe_desc_t'] = dt; lay['_moe_desc_np'] = dt.numpy()
            lay['_moe_desc_dev'] = torch.zeros((16, 16), dtype=torch.int64, device=self.dev)
        arr = lay['_moe_desc_np']
        for slot, it in enumerate(ordered):
            stt = it[3]; rank = it[2]
            row = arr[slot]
            row[0] = it[4]; row[1] = stt[8]; row[2] = xrot_w1_ptr
            row[3] = p1_base + rank * p1_stride; row[4] = stt[7]; row[5] = stt[9]
            row[6] = h_base + rank * 16384
            row[8] = it[5]; row[9] = stt[18]; row[10] = x2_base + rank * 16384
            row[11] = p2_base + rank * p2_stride; row[12] = stt[17]; row[13] = stt[19]
            row[14] = y_base + rank * 3072
            row[7] = int(stt[1]) | (int(stt[2]) << 4) | (int(stt[23]) << 8) | (int(stt[5]) << 16)
            row[15] = int(stt[11]) | (int(stt[12]) << 4) | (int(stt[24]) << 8) | (int(stt[15]) << 16)
        lay['_moe_desc_dev'].copy_(lay['_moe_desc_t'], non_blocking=True)
        desc_gpu = lay['_moe_desc_dev']
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
        gridn = int(getattr(self, '_moe_gridn_override', 0) or 0) or max(1, 64 // max(1, n_exp))
        self._moe_row_batched_all(lay, desc_gpu, 0, n_exp, 4096, 768, gridn, t7, t10)
        self.ext.nemo_lds64_w1_epi_batched_all(desc_gpu, n_exp, 4096, clamp)
        st0 = ordered[0][3]
        self.ext.prewht_batched_w2(desc_gpu, n_exp, self.signs[4096], st0[14], st0[22])
        self._moe_row_batched_all(lay, desc_gpu, 8, n_exp, 768, 4096, gridn, t7, t10)
        self.ext.nemo_lds64_w2_epi_batched_all(desc_gpu, n_exp, 768)
        norm_w = lay.get('_moe_norm_w_flat')
        if norm_w is None:
            norm_w = raw['ffn.routed_expert_norm.weight'].reshape(-1).contiguous()
            lay['_moe_norm_w_flat'] = norm_w
        self.ext.moe_reduce_rmsnorm_batched(desc_gpu, n_exp, 768, norm_w,
                                            self._moe_zr, float(eps),
                                            [it[1] for it in ordered])
        zr = self._moe_zr
        u_routed = self._linear(lay, 'ffn.routed_expert_up_proj.weight', zr)
        shared_w2_e = lay['dense'].get('ffn.shared_w2.weight')
        shared_pw = (shared_w2_e is not None and shared_w2_e.get('kind') == 'welq')
        hsh = self._clamped_relu2(self._linear(lay, 'ffn.shared_w1.weight', x_ffn, prewht=True),
                                  cfg.squared_relu_tanh_clamp_scale, fuse_prewht=shared_pw)
        u_shared = self._linear(lay, 'ffn.shared_w2.weight', hsh, prewht=shared_pw)
        return (u_routed + u_shared).unsqueeze(0)

    def _release_lm_gpu(self):
        if not getattr(self, '_head_alias', False):
            return
        changed = False
        if getattr(self, 'lm_format', 'int6') == 'int8':
            if getattr(self, 'lm_q', None) is not None:
                self.lm_q = None; self.lm_scale = None; changed = True
        else:
            if getattr(self, 'lm_payload', None) is not None:
                self.lm_payload = None; self.lm_scales = None; changed = True
        if changed:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _ensure_lm_gpu(self):
        if getattr(self, 'lm_format', 'int6') == 'int8':
            if getattr(self, 'lm_q', None) is None:
                hq = getattr(self, '_lm_q_host', None)
                hs = getattr(self, '_lm_scale_host', None)
                if hq is None or hs is None:
                    raise RuntimeError('lm_head tensors unavailable')
                q = torch.empty(hq.shape, dtype=hq.dtype, device=self.dev)
                q.copy_(hq, non_blocking=True)
                s = torch.empty(hs.shape, dtype=hs.dtype, device=self.dev)
                s.copy_(hs, non_blocking=True)
                self.lm_q = q; self.lm_scale = s
        else:
            if getattr(self, 'lm_payload', None) is None:
                hp = getattr(self, '_lm_payload_host', None)
                hs = getattr(self, '_lm_scales_host', None)
                if hp is None or hs is None:
                    raise RuntimeError('lm_head tensors unavailable')
                pay = torch.empty(hp.shape, dtype=hp.dtype, device=self.dev)
                pay.copy_(hp, non_blocking=True)
                scl = torch.empty(hs.shape, dtype=hs.dtype, device=self.dev)
                scl.copy_(hs, non_blocking=True)
                self.lm_payload = pay
                self.lm_scales = scl

    def _lm_gemv_1d(self, hidden: torch.Tensor, out: torch.Tensor):
        if getattr(self, 'lm_format', 'int6') == 'int8':
            self.ext.int8_gemv_v2(self.lm_q, self.lm_scale,
                                  hidden.contiguous(), out, VOCAB, HIDDEN)
        else:
            self.ext.int6_gemv(self.lm_payload, self.lm_scales,
                               hidden.contiguous(), out, VOCAB, HIDDEN)

    def _lm_gemv_mr(self, xp: torch.Tensor, out: torch.Tensor, mr: int):
        if getattr(self, 'lm_format', 'int6') == 'int8':
            self._ver_int8_mr(self.lm_q, self.lm_scale, xp, out, VOCAB, HIDDEN, mr)
            return
        if mr == 8:
            self.ext.int6_gemv_mr_var(self.lm_payload, self.lm_scales, xp, out, VOCAB, HIDDEN, 8, 8, 4)
        elif mr == 4:
            self.ext.int6_gemv_mr_v2(self.lm_payload, self.lm_scales, xp, out, VOCAB, HIDDEN, 4, 8)
        elif getattr(self, '_ver_tiled', False) or mr >= 8:
            self.ext.int6_gemv_mr_tiled(self.lm_payload, self.lm_scales, xp, out, VOCAB, HIDDEN, mr)
        else:
            self.ext.int6_gemv_mr(self.lm_payload, self.lm_scales, xp, out, VOCAB, HIDDEN, mr)

    def _forward_token(self, token_id: int, compute_logits: bool = True):
        if self.pos >= self.max_ctx:
            raise RuntimeError(f'context length {self.pos} >= max_ctx {self.max_ctx}')
        self._sync_gdp_canon()
        self._graph_argmax_valid = False
        self._ensure_lm_gpu()
        self._begin_token()
        emb = self.embed_cpu[int(token_id)].to(self.dev, dtype=torch.float32)  # [H]
        streams = emb.view(1, 1, HIDDEN).expand(1, 3, HIDDEN).contiguous()  # [T=1,3,H]
        pos_here = self.pos
        for lay in self.layers:
            streams = self._layer_step(lay, streams, pos_here)
        self.pos += 1
        if compute_logits:
            hidden = self._wide_read_norm(streams, self.readout_logit,
                                          self.final_norm, self.cfg.rms_norm_eps)  # [1,H]
            out = torch.empty(VOCAB, dtype=torch.float32, device=self.dev)
            self._lm_gemv_1d(hidden[0], out)
            self.logits.copy_(out)
        return streams

    def _forward_ops(self, compute_logits: bool = True):
        self._forward_token(int(self._pending_tok), compute_logits=compute_logits)

    # ------------------------------------------------- exp156 fast prefill path
    def _pf_ensure_scratch(self):
        if getattr(self, '_pf_ready', False):
            return
        dev = self.dev
        # Short-prompt prefill runs beside resident DFlash graph pools; use a
        # smaller pair-batch ring/dequant slab there (same exact kernels) while
        # keeping the 16-expert batch for >=2K prefill throughput.
        self._pf_bmax = int(getattr(self, '_pf_next_bmax', 16) or 16)
        self._pf_slab_n = max(12288 * 3072, self._pf_bmax * 4096 * 768)
        need = 2 * self._pf_slab_n + 1024
        if self.dequant_scratch.numel() < need or self.dequant_scratch.dtype != torch.float16:
            # Release the old slab before allocating the larger prefill slab so
            # the two do not overlap in peak allocated memory.
            self.dequant_scratch = None
            torch.cuda.empty_cache()
            self.dequant_scratch = torch.empty(need, dtype=torch.float16, device=dev)
        self._pf_wslab = self.dequant_scratch
        self._pf_wslab_hi = self._pf_wslab[:self._pf_slab_n]
        self._pf_wslab_lo = self._pf_wslab[self._pf_slab_n:2 * self._pf_slab_n]
        max_pair = 0
        for c in self.scan['combos']:
            max_pair = max(max_pair, int(c['gu_bytes']) + int(c['dn_bytes']))
        self._pf_pair_stride = ((max_pair + 4095) // 4096) * 4096
        self._pf_ring_slot_bytes = self._pf_bmax * self._pf_pair_stride
        self._pf_ring = torch.empty((2, self._pf_ring_slot_bytes), dtype=torch.uint8, device=dev)
        self._pf_ring_words = self._pf_ring.view(torch.uint32)
        self._pf_copy_done = [torch.cuda.Event() for _ in range(2)]
        self._pf_comp_done = [torch.cuda.Event() for _ in range(2)]
        self._pf_slot_used = [False, False]
        self._pf_rows = 0
        self._pf_D1 = None
        self._pf_Hhi = None
        self._pf_Hlo = None
        self._pf_Xhi = None
        self._pf_Xlo = None
        self._pf_D2 = None
        self._pf_meta_pin = torch.empty((8192, 3, 16), dtype=torch.int64).pin_memory()
        self._pf_meta_np = self._pf_meta_pin.numpy()
        self._pf_meta_dev = torch.empty((3, 16), dtype=torch.int64, device=dev)
        self._pf_meta_slot = 0
        self._pf_empty_f32 = torch.empty(0, dtype=torch.float32, device=dev)
        self._pf_ready = True

    def _pf_release(self):
        if not getattr(self, '_pf_ready', False):
            return
        self._pf_D1 = None; self._pf_D2 = None
        self._pf_Hhi = None; self._pf_Hlo = None
        self._pf_Xhi = None; self._pf_Xlo = None
        self._pf_ring = None; self._pf_ring_words = None
        self._pf_topk_buf = None
        self._pf_yassigned = None; self._pf_inv_order = None; self._pf_reduce_order = None
        self._pf_wslab = None; self._pf_wslab_hi = None; self._pf_wslab_lo = None
        self.dequant_scratch = None
        self._pf_meta_pin = None; self._pf_meta_np = None; self._pf_meta_dev = None
        self._pf_rows = 0
        self._pf_ready = False
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        # Do not keep a 75 MiB scratch slab resident between prefills; the next
        # prefill reallocates the exact size it needs from _pf_ensure_scratch.
        self.dequant_scratch = torch.empty(0, dtype=torch.float16, device=self.dev)

    def _pf_ensure_rows(self, nrows: int):
        if nrows <= self._pf_rows and self._pf_D1 is not None:
            return
        val = max(int(nrows), 512 if self._pf_rows == 0 else self._pf_rows * 2)
        if getattr(self, '_pf_long_active', False):
            # Exact 512-row rounded capacity avoids doubling blowups at 16K rows.
            cap = ((max(int(nrows), 512) + 511) // 512) * 512
        else:
            # Short-prompt batch scratch growth (power-of-two floor; original).
            cap = 1 << max(9, (val - 1).bit_length())
            if self._pf_rows >= 4096:
                cap = max(val, self._pf_rows * 2)
        dev = self.dev
        self._pf_D1 = torch.empty((cap, 4096), dtype=torch.float32, device=dev)
        self._pf_Hhi = torch.empty((cap, 4096), dtype=torch.float16, device=dev)
        self._pf_Hlo = torch.empty((cap, 4096), dtype=torch.float16, device=dev)
        self._pf_Xhi = torch.empty((cap, 768), dtype=torch.float16, device=dev)
        self._pf_Xlo = torch.empty((cap, 768), dtype=torch.float16, device=dev)
        self._pf_D2 = torch.empty((cap, 768), dtype=torch.float32, device=dev)
        self._pf_rows = cap

    def _pf_prewht(self, x: torch.Tensor, din: torch.Tensor, blk: int) -> torch.Tensor:
        T, N = int(x.shape[0]), int(x.shape[1])
        out = torch.empty((T, N), dtype=torch.float16, device=self.dev)
        self.gemv[10].prefill_prewht(x.contiguous(), din, self._pf_empty_f32, out, int(blk), 2)
        return out

    def _pf_dequant_dense(self, e: dict):
        M, N = int(e['M']), int(e['N'])
        need = M * N
        outT = self._pf_wslab_hi[:need].view(N, M)
        logn = int(e['logn'])
        mag = self.luts_u16[128 if logn == 7 else 1024]
        self.gemv[10].prefill_dequant_dense(
            e['packed'], e['su'], e['sv'], e['dout'], outT,
            int(e['k']), int(e['L']), logn, M, N, mag)
        return outT

    def _pf_prewht_pair(self, x: torch.Tensor, din: torch.Tensor, blk: int):
        T, N = int(x.shape[0]), int(x.shape[1])
        hi = torch.empty((T, N), dtype=torch.float16, device=self.dev)
        lo = torch.empty((T, N), dtype=torch.float16, device=self.dev)
        self.gemv[10].prefill_prewht_f16_pair(x.contiguous(), din, hi, lo, int(blk))
        return hi, lo

    def _pf_split_pair(self, x: torch.Tensor):
        xc = x.contiguous()
        hi = torch.empty(xc.shape, dtype=torch.float16, device=self.dev)
        lo = torch.empty(xc.shape, dtype=torch.float16, device=self.dev)
        self.ext.prefill_split_f16_pair(xc, hi, lo)
        return hi, lo

    def _pf_dequant_dense_pair(self, e: dict):
        M, N = int(e['M']), int(e['N'])
        need = M * N
        hi = self._pf_wslab_hi[:need].view(N, M)
        lo = self._pf_wslab_lo[:need].view(N, M)
        logn = int(e['logn'])
        mag = self.luts_u16[128 if logn == 7 else 1024]
        self.gemv[10].prefill_dequant_dense_pair(
            e['packed'], e['su'], e['sv'], e['dout'], hi, lo,
            int(e['k']), int(e['L']), logn, M, N, mag)
        return hi, lo

    def _pf_linear(self, lay: dict, rel: str, x: torch.Tensor,
                   xrot=None) -> torch.Tensor:
        e = lay['dense'].get(rel)
        if e is None:
            return F.linear(x, lay['raw'][rel])
        T = int(x.shape[0]); M, N = int(e['M']), int(e['N'])
        kind = e['kind']
        pmode = int(getattr(self, '_pf_pair_mode', 2))
        out = torch.empty((T, M), dtype=torch.float32, device=self.dev)
        if kind == 'welq':
            if xrot is None:
                use_p = pmode in (1, 2, 5)
                xrot = (self._pf_prewht_pair(x, e['din'], int(e['blk'])) if use_p
                        else self._pf_prewht(x, e['din'], int(e['blk'])))
            if pmode in (2, 5):
                xhi, xlo = xrot
                Whi, Wlo = self._pf_dequant_dense_pair(e)
                self.gemv[10].prefill_gemm_f16_f32_sb3(Whi, Wlo, xhi, xlo, out, M, N, T, 1)
            elif pmode == 1:
                xhi, xlo = xrot
                Wt = self._pf_dequant_dense(e)
                self.gemv[10].prefill_gemm_f16_f32_sb2(Wt, xhi, xlo, out, M, N, T, 1)
            else:
                Wt = self._pf_dequant_dense(e)
                self.gemv[10].prefill_gemm_f16_f32_sb(Wt, xrot, out, M, N, T, 1)
            return out
        if kind in ('int8', 'int6'):
            Wt = self._pf_wslab_hi[:M * N].view(N, M)
            if kind == 'int8':
                self.ext.prefill_dequant_int8_T_f16(e['q'], e['scale'], Wt, M, N)
            else:
                self.ext.prefill_dequant_int6_T_f16(e['payload'], e['scale'], Wt, M, N)
            # dense8+lm8: split activation hi+lo in every prefill mode so the
            # BF16-rounded int8 weights hold 1e-4 FP32 parity at 2K too. Older
            # mixed-trunk checkpoints keep the original single-fp16 2K path.
            dense8_pair = (os.environ.get('WELQ_PF_DENSE8_PAIR', '1') != '0')
            if (not dense8_pair) and int(T) <= int(os.environ.get('WELQ_PF_DENSE8_PAIR_MAX_T', '512')):
                dense8_pair = True
            if pmode in (1, 2) or (getattr(self, '_dense8_trunk', True) and dense8_pair):
                xhi, xlo = self._pf_split_pair(x)
                self.gemv[10].prefill_gemm_f16_f32_sb2(Wt, xhi, xlo, out, M, N, T, 1)
            else:
                xh = x.to(torch.float16).contiguous()
                self.gemv[10].prefill_gemm_f16_f32_sb(Wt, xh, out, M, N, T, 1)
            return out
        raise ValueError(kind)

    def _pf_rmsnorm(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        T, N = int(x.shape[0]), int(x.shape[1])
        out = torch.empty_like(x)
        self.ext.prefill_rmsnorm_batch(x.contiguous(), w.reshape(-1).contiguous(), out,
                                       T, N, float(eps))
        return out

    def _pf_wide_read(self, streams: torch.Tensor, logit: torch.Tensor) -> torch.Tensor:
        T = int(streams.shape[0])
        out = torch.empty((T, HIDDEN), dtype=torch.float32, device=self.dev)
        self.ext.prefill_wide_read_batch(streams, logit.reshape(-1).contiguous(), out, T, HIDDEN)
        return out

    def _pf_wide_write_inplace(self, streams: torch.Tensor, update: torch.Tensor,
                               wlogit: torch.Tensor, rlogit: torch.Tensor, max_forget: float):
        T = int(streams.shape[0])
        self.ext.prefill_wide_write_batch(
            streams, update.contiguous(), wlogit.reshape(-1).contiguous(),
            rlogit.reshape(-1).contiguous(), T, HIDDEN, float(max_forget))

    def _pf_clamp_inplace(self, x: torch.Tensor, clamp_scale: float):
        self.ext.prefill_clamp_relu2_batch(x.contiguous(), float(clamp_scale))

    def _pf_gdp_mixer(self, lay: dict, x_mix: torch.Tensor, T: int) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps; dev = self.dev
        rels = ('mixer.q_proj.weight', 'mixer.k_proj.weight',
                'mixer.v_proj.weight', 'mixer.o_gate_proj.weight')
        need_w = any(lay['dense'].get(r) is not None and lay['dense'][r]['kind'] == 'welq'
                     for r in rels)
        if need_w:
            pm = int(getattr(self, '_pf_pair_mode', 2))
            xrot = (self._pf_prewht_pair(x_mix, self.signs[3072], choose_blk(3072))
                    if pm in (1, 2, 5)
                    else self._pf_prewht(x_mix, self.signs[3072], choose_blk(3072)))
        else:
            xrot = None
        def lin(rel):
            e = lay['dense'].get(rel)
            xr = xrot if (e is not None and e['kind'] == 'welq') else None
            return self._pf_linear(lay, rel, x_mix, xrot=xr)
        q = lin('mixer.q_proj.weight')
        k = lin('mixer.k_proj.weight')
        v = lin('mixer.v_proj.weight')
        z = lin('mixer.o_gate_proj.weight')
        if xrot is not None:
            del xrot
        a = self._pf_linear(lay, 'mixer.decay_proj.weight', x_mix)
        b = self._pf_linear(lay, 'mixer.beta_proj.weight', x_mix)
        if T >= 3:
            wc = lay['w_conv']; cs = lay['conv_state']
            if getattr(self, '_pf_long_active', False):
                # Sequential conv per projection so only ONE temporary output exists
                # at a time (bounds 16K prefill peak activation VRAM).
                for idx_q, off_q, c_q in ((0, 0, DQ), (1, DQ, DK), (2, DQ + DK, DV)):
                    if idx_q == 0:
                        src = q
                    elif idx_q == 1:
                        src = k
                    else:
                        src = v
                    dst = torch.empty_like(src)
                    self.ext.prefill_gdp_conv_silu_out(src, wc, cs, dst, off_q, c_q, T)
                    cs[off_q:off_q + c_q].copy_(src[T - 3:T].transpose(0, 1))
                    if idx_q == 0:
                        q = dst
                    elif idx_q == 1:
                        k = dst
                    else:
                        v = dst
                    del src, dst
            else:
                qo = torch.empty_like(q); ko = torch.empty_like(k); vo = torch.empty_like(v)
                self.ext.prefill_gdp_conv_silu_out(q, wc, cs, qo, 0, DQ, T)
                self.ext.prefill_gdp_conv_silu_out(k, wc, cs, ko, DQ, DK, T)
                self.ext.prefill_gdp_conv_silu_out(v, wc, cs, vo, DQ + DK, DV, T)
                cs[0:DQ].copy_(q[T - 3:T].transpose(0, 1))
                cs[DQ:DQ + DK].copy_(k[T - 3:T].transpose(0, 1))
                cs[DQ + DK:DTOT].copy_(v[T - 3:T].transpose(0, 1))
                q, k, v = qo, ko, vo
        else:
            self.ext.prefill_gdp_conv_silu_inplace(q, lay['w_conv'], lay['conv_state'], 0, DQ, T)
            self.ext.prefill_gdp_conv_silu_inplace(k, lay['w_conv'], lay['conv_state'], DQ, DK, T)
            self.ext.prefill_gdp_conv_silu_inplace(v, lay['w_conv'], lay['conv_state'], DQ + DK, DV, T)
        self.ext.prefill_gdp_prep_qk_inplace(q, k, T)
        lb = cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None else -1e30
        self.ext.prefill_gdp_decay_inplace(a, raw['mixer.A_log'], raw['mixer.dt_bias'], T, float(lb))
        self.ext.prefill_gdp_beta_silu_inplace(b, z, T)
        u0 = torch.empty((T, DO), dtype=torch.float32, device=dev)
        self.ext.prefill_gdp_scan_fast(q, k, v, a, b, z, lay['recur_state'], u0, T)
        self.ext.prefill_gdp_out_norm_inplace(u0, raw['mixer.o_norm'], T, float(eps))
        del q, k, v, a, b, z
        u_mix = self._pf_linear(lay, 'mixer.o_proj.weight', u0)
        del u0
        return u_mix

    def _pf_sparse_dsa_ranged(self, lay: dict, q: torch.Tensor, x_mix: torch.Tensor,
                              T: int, pos0: int, kv_len: int) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; dev = self.dev
        ext16 = getattr(self, '_pf16_ext', None)
        if ext16 is None:
            from welq.engine.nemochonk_prefill16 import get_prefill16_ext
            ext16 = get_prefill16_ext()
            self._pf16_ext = ext16
        topk_k = int(cfg.dsa_topk)
        q_in = F.layer_norm(x_mix, (HIDDEN,), raw['mixer.indexer_q_input_norm.weight'],
                            raw['mixer.indexer_q_input_norm.bias'], cfg.dsa_norm_eps)
        q_idx_all = F.linear(q_in, raw['mixer.indexer_wq_b.weight']).reshape(T, 512).contiguous()
        w_idx_all = (F.linear(x_mix, raw['mixer.indexer_weights_proj.weight'])
                     * ((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5)).contiguous()
        idxk_all = lay['idxk'][:kv_len].contiguous()
        attn_t = torch.empty((T, 4096), dtype=torch.float32, device=dev)
        QB = max(topk_k, int(os.environ.get('WELQ_PF_DSA_QB', '2048') or 2048))
        score_ws = torch.empty(QB * max(kv_len, 1), dtype=torch.float32, device=dev)
        topk_ws = torch.empty((QB, topk_k), dtype=torch.int32, device=dev)
        for a0 in range(0, T, QB):
            a1 = min(T, a0 + QB); qs = a1 - a0
            qoff = int(pos0) + a0
            kvb = min(kv_len, qoff + qs)
            sbuf = score_ws[:qs * kvb].view(qs, kvb)
            tbuf = topk_ws[:qs]
            ext16.prefill_dsa_topk_ranged(
                q_idx_all[a0:a1], w_idx_all[a0:a1], idxk_all[:kvb],
                sbuf, tbuf, qs, kvb, qoff, topk_k)
            ext16.prefill_dsa_attn_bf16_ranged(
                q[a0:a1], lay['kc'], lay['vc'], tbuf, attn_t[a0:a1], qs, qoff, topk_k)
        del q_idx_all, w_idx_all, score_ws, topk_ws
        return attn_t

    def _pf_sparse_mixer(self, lay: dict, x_mix: torch.Tensor, T: int, pos0: int = 0) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; dev = self.dev
        q = self._pf_linear(lay, 'mixer.q_proj.weight', x_mix)
        kk = self._pf_linear(lay, 'mixer.k_proj.weight', x_mix)
        vv = self._pf_linear(lay, 'mixer.v_proj.weight', x_mix)
        wk = F.linear(x_mix, raw['mixer.indexer_wk.weight'])
        k_idx = F.layer_norm(wk, (128,), raw['mixer.indexer_k_norm.weight'],
                             raw['mixer.indexer_k_norm.bias'], cfg.dsa_norm_eps)
        self._kv_store_chunk(lay, kk, vv, k_idx, int(pos0))
        kv_len = int(pos0) + int(T)
        if kv_len > cfg.dsa_topk and self.kv_mode == 0 and (int(pos0) > 0 or T > 8192):
            attn_t = self._pf_sparse_dsa_ranged(lay, q, x_mix, T, int(pos0), kv_len)
            del q, kk, vv, wk, k_idx
            return self._pf_linear(lay, 'mixer.o_proj.weight', attn_t)
        if kv_len > cfg.dsa_topk and self.kv_mode == 0 and T <= 8192:
            topk_k = int(cfg.dsa_topk)
            q_in = F.layer_norm(x_mix, (HIDDEN,), raw['mixer.indexer_q_input_norm.weight'],
                                raw['mixer.indexer_q_input_norm.bias'], cfg.dsa_norm_eps)
            q_idx_all = F.linear(q_in, raw['mixer.indexer_wq_b.weight']).reshape(T, 512).contiguous()
            w_idx_all = (F.linear(x_mix, raw['mixer.indexer_weights_proj.weight'])
                         * ((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5)).contiguous()
            k_idx_all = lay['idxk'][:kv_len].contiguous()
            tb = getattr(self, '_pf_topk_buf', None)
            if tb is None or tb.shape[0] < T:
                tb = torch.empty((T, topk_k), dtype=torch.int32, device=dev)
                self._pf_topk_buf = tb
            topk_buf = tb[:T]
            self.ext.prefill_dsa_topk(q_idx_all, w_idx_all, k_idx_all, topk_buf, T, topk_k)
            attn_t = torch.empty((T, 4096), dtype=torch.float32, device=dev)
            self.ext.prefill_dsa_attn_bf16(q.contiguous(), lay['kc'], lay['vc'],
                                           topk_buf, attn_t, T, topk_k)
            del q, kk, vv, wk, k_idx, q_in, q_idx_all, w_idx_all, k_idx_all
            return self._pf_linear(lay, 'mixer.o_proj.weight', attn_t)
        K, V = self._kv_read_all(lay, kv_len)
        qh = q.view(T, 16, 256).permute(1, 0, 2).contiguous()
        attn = torch.empty((16, T, 256), dtype=torch.float32, device=dev)
        if kv_len <= cfg.dsa_topk:
            QS = 256
            kpos = torch.arange(kv_len, device=dev)[None, :]
            for a0 in range(0, T, QS):
                a1 = min(T, a0 + QS)
                qh_s = qh[:, a0:a1, :]
                scores = torch.matmul(qh_s, K.t()) * (256 ** -0.5)
                qpos = torch.arange(int(pos0) + a0, int(pos0) + a1, device=dev)[:, None]
                allowed = (kpos <= qpos).unsqueeze(0)
                scores = scores.masked_fill(~allowed, float('-inf'))
                probs = torch.softmax(scores, dim=-1)
                attn[:, a0:a1, :] = torch.matmul(probs, V)
                del scores, probs
        else:
            q_in = F.layer_norm(x_mix, (HIDDEN,), raw['mixer.indexer_q_input_norm.weight'],
                                raw['mixer.indexer_q_input_norm.bias'], cfg.dsa_norm_eps)
            q_idx_all = F.linear(q_in, raw['mixer.indexer_wq_b.weight']).view(T, 4, 128)
            w_idx_all = (F.linear(x_mix, raw['mixer.indexer_weights_proj.weight'])
                         * ((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5))
            k_idx_all = lay['idxk'][:kv_len]
            QS = 32
            kk_top = min(cfg.dsa_topk, kv_len)
            kpos = torch.arange(kv_len, device=dev)
            for a0 in range(0, T, QS):
                a1 = min(T, a0 + QS)
                qs = a1 - a0
                qs_idx = q_idx_all[a0:a1]
                dots = torch.einsum('qhd,kd->qhk', qs_idx, k_idx_all)
                s_idx = (F.relu(dots) * w_idx_all[a0:a1].unsqueeze(-1)).sum(dim=1)
                qpos_sub = torch.arange(int(pos0) + a0, int(pos0) + a1, device=dev)
                causal = kpos.unsqueeze(0) <= qpos_sub.unsqueeze(1)
                s_idx = s_idx.masked_fill(~causal, float('-inf'))
                topk = torch.topk(s_idx, k=kk_top, dim=-1).indices
                valid = torch.gather(causal, 1, topk)
                flat = topk.reshape(-1)
                Ksel = K.index_select(0, flat).view(qs, kk_top, 256)
                Vsel = V.index_select(0, flat).view(qs, kk_top, 256)
                qsub = qh[:, a0:a1, :].permute(1, 0, 2)
                sc = torch.einsum('qhd,qkd->qhk', qsub, Ksel) * (256 ** -0.5)
                sc = sc.masked_fill(~valid.unsqueeze(1), float('-inf'))
                pr = torch.softmax(sc, dim=-1)
                osub = torch.einsum('qhk,qkd->qhd', pr, Vsel)
                attn[:, a0:a1, :] = osub.permute(1, 0, 2)
                del dots, s_idx, topk, valid, flat, Ksel, Vsel, qsub, sc, pr, osub
        attn_t = attn.permute(1, 0, 2).reshape(T, 4096).contiguous()
        del q, kk, vv, K, V, qh, attn, wk, k_idx
        return self._pf_linear(lay, 'mixer.o_proj.weight', attn_t)

    def _pf_dense_ffn(self, lay: dict, x_ffn: torch.Tensor, T: int) -> torch.Tensor:
        dev = self.dev
        out = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        ch = min(T, 1024)
        clamp = float(self.cfg.squared_relu_tanh_clamp_scale)
        for c0 in range(0, T, ch):
            c1 = min(T, c0 + ch)
            xc = x_ffn[c0:c1].contiguous()
            h = self._pf_linear(lay, 'ffn.w1.weight', xc)
            self._pf_clamp_inplace(h, clamp)
            y = self._pf_linear(lay, 'ffn.w2.weight', h.contiguous())
            out[c0:c1].copy_(y)
            del h, y, xc
        return out

    def _pf_launch_cold_copy(self, batch: list, slot: int, moe_li: int):
        cs = self.offload.copy_stream
        if self._pf_slot_used[slot]:
            cs.wait_event(self._pf_comp_done[slot])
        slot_base = slot * self._pf_ring_slot_bytes
        combos = self.scan['combos']
        tiered = bool(getattr(self.offload, 'tiered', False))
        if tiered:
            tier_row = self._tier_placement['tier_of'][moe_li]
            owner = None
        else:
            owner = self.offload.cache.owner_slot[moe_li]
            tier_row = None
        for j, it in enumerate(batch):
            eid = int(it[0])
            if (int(tier_row[eid]) == TIER_T1) if tiered else (owner[eid] >= 0):
                continue
            r = int(it[2])
            g = combos[r]
            nb = int(g['gu_bytes']) + int(g['dn_bytes'])
            src = self.offload._src_off(moe_li, eid, 'w1')
            self.offload.source.copy_range_to_gpu(
                self._pf_ring, slot_base + j * self._pf_pair_stride, src, nb, cs.cuda_stream)
            st = getattr(self, '_pf_stats', None)
            if st is not None:
                st['h2d_bytes'] += nb
        self._pf_copy_done[slot].record(cs)
        self._pf_slot_used[slot] = True

    def _pf_moe(self, lay: dict, x_ffn: torch.Tensor, x_sc: torch.Tensor, T: int) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; dev = self.dev; eps = cfg.rms_norm_eps
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        gate_logits = F.linear(x_sc, raw['ffn.gate.weight'])
        router_scores = torch.sigmoid(gate_logits)
        sel = router_scores + raw['ffn.router_biases']
        if getattr(self, '_pf_soft_collect', False):
            if getattr(self, '_pf_soft_acc', None) is None:
                self._pf_soft_acc = torch.zeros((self.n_layers, N_EXPERTS), dtype=torch.float32, device=dev)
            self._pf_soft_acc[int(lay['L'])].add_(sel.sum(dim=0))
        topk_idx = torch.topk(sel, k=int(cfg.moe_num_experts_per_tok), dim=-1).indices
        topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
        if getattr(self, '_pf_routes_collect', False):
            self._pf_routes_list.append((int(lay['L']), topk_idx.detach().cpu().numpy().astype(np.int16)))
        if getattr(self, '_pf_w_collect', False):
            if getattr(self, '_pf_w_acc', None) is None:
                self._pf_w_acc = torch.zeros((self.n_layers, N_EXPERTS), dtype=torch.float32, device=dev)
                self._pf_sel_acc = torch.zeros((self.n_layers, N_EXPERTS), dtype=torch.float32, device=dev)
            flat_e = topk_idx.reshape(-1)
            self._pf_w_acc[int(lay['L'])].index_add_(0, flat_e, topk_w.reshape(-1).float())
            sel_top = torch.gather(sel, 1, topk_idx).reshape(-1).float()
            self._pf_sel_acc[int(lay['L'])].index_add_(0, flat_e, sel_top)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * float(cfg.moe_routed_scale)
        z_in = self._pf_linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc)
        del gate_logits, router_scores, sel
        flat_eid = topk_idx.reshape(-1)
        order = torch.argsort(flat_eid, stable=True)
        A = int(T) * int(cfg.moe_num_experts_per_tok)
        inv = self._pf_inv_order[:A]
        inv[order] = torch.arange(A, dtype=torch.int32, device=dev)
        order_e = torch.argsort(topk_idx, dim=-1, stable=True)
        pos_order = self._pf_reduce_order[:A].view(T, int(cfg.moe_num_experts_per_tok))
        pos_order.copy_(inv.view(T, int(cfg.moe_num_experts_per_tok)).gather(1, order_e))
        sorted_tok = (order // int(cfg.moe_num_experts_per_tok)).to(torch.int32).contiguous()
        sorted_w = topk_w.reshape(-1)[order].to(torch.float32).contiguous()
        counts = torch.zeros(N_EXPERTS, dtype=torch.int32, device=dev)
        counts.scatter_add_(0, flat_eid, torch.ones_like(flat_eid, dtype=torch.int32))
        offsets = torch.zeros(N_EXPERTS + 1, dtype=torch.int32, device=dev)
        offsets[1:] = torch.cumsum(counts, 0, dtype=torch.int32)
        counts_np = counts.cpu().numpy()
        if getattr(self, '_pf_collect_counts', False):
            cc = getattr(self, '_pf_counts_acc', None)
            if cc is None:
                cc = np.zeros((self.n_layers, N_EXPERTS), dtype=np.int32)
                self._pf_counts_acc = cc
            cc[int(lay['L'])] += counts_np
            rec_max = int(os.environ.get('WELQ_PF_RECENCY_MAX', '512'))
            if int(T) <= rec_max:
                wg = getattr(self, '_pf_wcounts_gpu', None)
                if wg is None:
                    wg = torch.zeros((self.n_layers, N_EXPERTS), dtype=torch.float32, device=dev)
                    self._pf_wcounts_gpu = wg
                    half_life = float(os.environ.get('WELQ_PF_RECENCY_HL', '16.0'))
                    pos = torch.arange(int(T) - 1, -1, -1, dtype=torch.float32, device=dev)
                    wt = torch.exp2(-pos / max(1e-6, half_life))
                    wt = wt * (float(T) / wt.sum().clamp_min(1e-20))
                    self._pf_tok_w = wt
                wt = self._pf_tok_w
                wflat = wt.unsqueeze(1).expand(int(T), int(cfg.moe_num_experts_per_tok)).reshape(-1)
                cw = torch.zeros(N_EXPERTS, dtype=torch.float32, device=dev)
                cw.scatter_add_(0, flat_eid, wflat)
                wg[int(lay['L'])].add_(cw)
        del flat_eid, order, topk_idx, topk_w
        moe_li = self.scan['layer_to_moe'][lay['L']]
        rates = self.scan['rates_of_layer'][moe_li]
        combos = self.scan['combos']
        tiered = bool(getattr(self.offload, 'tiered', False))
        if tiered:
            pl = self._tier_placement
            tier_row = pl['tier_of'][moe_li]
            cache = None; owner = None
        else:
            cache = self.offload.cache
            owner = cache.owner_slot[moe_li]
            tier_row = None
        # Deterministic batches depend only on active experts/counts, never on
        # cache residency: mixing resident cache slots and cold ring slots must
        # not change rocBLAS shapes or FP accumulation order across runs.
        active = [(int(eid), int(counts_np[eid]), int(rates[eid]))
                  for eid in np.flatnonzero(counts_np > 0).tolist()]
        active.sort(key=lambda it: -it[1])
        batches = []
        i = 0
        bratio = float(os.environ.get('WELQ_PF_BATCH_RATIO', '0.8'))
        while i < len(active):
            mc = int(active[i][1])
            bmax = min(self._pf_bmax, max(1, 4096 // max(1, mc)))
            j = i + 1
            while (j < len(active) and j - i < bmax and
                   (bratio <= 0.0 or int(active[j][1]) >= bratio * mc)):
                j += 1
            batches.append((active[i:j], mc))
            i = j
        if tiered:
            n_res = sum(1 for it in active if int(tier_row[it[0]]) == TIER_T1)
        else:
            n_res = sum(1 for it in active if owner[it[0]] >= 0)
        st = getattr(self, '_pf_stats', None)
        if st is not None:
            st['active'] += len(active)
            st['resident'] += n_res
            st['cold'] += len(active) - n_res
            st['batches_res'] += len(batches)
            st['batches_cold'] += len(batches)
        max_rows = 0
        for batch, mc in batches:
            max_rows = max(max_rows, len(batch) * mc)
        self._pf_ensure_rows(max_rows)
        if (getattr(self, '_pf_yassigned', None) is not None
                and self._pf_yassigned.numel() >= int(A) * 768):
            y_assigned = self._pf_yassigned[:A]
        else:
            y_assigned = torch.empty((A, 768), dtype=torch.float32, device=dev)
        exp = lay['exp']
        gemv = self.gemv[10]
        ext = self.ext
        mag7 = self.luts_u16[128]; mag10 = self.luts_u16[1024]
        ring_ptr = int(self._pf_ring.data_ptr())
        t1_bufs = None; t1_delta_w = None; t1_off_arr = None; t1_bid_arr = None
        if tiered:
            t1_bufs = self._tier_ctx['t1_bufs']
            t1_off_arr = pl['t1_byte_off']; t1_bid_arr = pl['t1_buf_id']
            cands = [b for b in t1_bufs if b is not None] + [self._pf_ring]
            base_t = min(cands, key=lambda t: int(t.data_ptr()))
            base_ptr = int(base_t.data_ptr())
            base_tensor = self._pf_ring_words if base_t is self._pf_ring else base_t.view(torch.uint32)
            ring_delta_w = (ring_ptr - base_ptr) // 4
            t1_delta_w = [(int(b.data_ptr()) - base_ptr) // 4 for b in t1_bufs]
        else:
            cache_base = self.offload.cache_words
            cache_ptr = int(cache.cache.data_ptr())
            if cache_ptr <= ring_ptr:
                base_tensor = cache_base
                cache_delta_w = 0
                ring_delta_w = (ring_ptr - cache_ptr) // 4
            else:
                base_tensor = self._pf_ring_words
                cache_delta_w = (cache_ptr - ring_ptr) // 4
                ring_delta_w = 0
        def run_batch(batch, mc, ring_slot):
            B = len(batch)
            slot = self._pf_meta_slot
            if slot >= self._pf_meta_pin.shape[0]:
                torch.cuda.current_stream().synchronize()
                slot = 0
            self._pf_meta_slot = slot + 1
            mv = self._pf_meta_np[slot]
            base_b = ring_slot * self._pf_ring_slot_bytes
            for j in range(B):
                eid = int(batch[j][0]); r = int(batch[j][2])
                if tiered:
                    if int(tier_row[eid]) == TIER_T1:
                        bid = int(t1_bid_arr[moe_li, eid])
                        w1w = t1_delta_w[bid] + int(t1_off_arr[moe_li, eid]) // 4
                        gu = int(combos[r]['gu_bytes'])
                        mv[0, j] = eid; mv[1, j] = w1w; mv[2, j] = w1w + gu // 4
                    else:
                        gu = int(combos[r]['gu_bytes'])
                        w1w = ring_delta_w + (base_b + j * self._pf_pair_stride) // 4
                        mv[0, j] = eid; mv[1, j] = w1w; mv[2, j] = w1w + gu // 4
                elif owner[eid] >= 0:
                    sl = int(owner[eid])
                    mv[0, j] = eid
                    mv[1, j] = int(cache.gu_word_offset(r, sl)) + cache_delta_w
                    mv[2, j] = int(cache.dn_word_offset(r, sl)) + cache_delta_w
                else:
                    gu = int(combos[r]['gu_bytes'])
                    w1w = ring_delta_w + (base_b + j * self._pf_pair_stride) // 4
                    mv[0, j] = eid; mv[1, j] = w1w; mv[2, j] = w1w + gu // 4
            self._pf_meta_dev.copy_(self._pf_meta_pin[slot], non_blocking=True)
            eids_t = self._pf_meta_dev[0]; w1_t = self._pf_meta_dev[1]; w2_t = self._pf_meta_dev[2]
            rows = B * mc
            X = self._pf_Xhi[:rows]
            H = self._pf_Hhi[:rows]
            D1 = self._pf_D1[:rows]; D2 = self._pf_D2[:rows]
            pmode = int(getattr(self, '_pf_expert_mode', 2))
            if pmode >= 1:
                Xlo = self._pf_Xlo[:rows]; Hlo = self._pf_Hlo[:rows]
                ext.prefill_moe_gather_prewht_f16_pair(
                    z_in, sorted_tok, counts, offsets, eids_t, self.signs[768], X, Xlo,
                    mc, 768, B, 256)
                n1 = B * 768 * 4096
                W1hi = self._pf_wslab_hi[:n1].view(B, 768, 4096)
                if pmode == 2:
                    W1lo = self._pf_wslab_lo[:n1].view(B, 768, 4096)
                    gemv.prefill_dequant_experts(
                        base_tensor, w1_t, exp['su1'], exp['sv1'], eids_t, exp['cls1'],
                        self.signs[4096], W1hi, W1lo, mag7, mag10, 4096, 768, B, True)
                    gemv.prefill_gemm_f16_f32_sb3(W1hi, W1lo, X, Xlo, D1, 4096, 768, mc, B)
                else:
                    gemv.prefill_dequant_experts(
                        base_tensor, w1_t, exp['su1'], exp['sv1'], eids_t, exp['cls1'],
                        self.signs[4096], W1hi, W1hi, mag7, mag10, 4096, 768, B, False)
                    gemv.prefill_gemm_f16_f32_sb2(W1hi, X, Xlo, D1, 4096, 768, mc, B)
                ext.prefill_act_prewht_f16_pair(
                    D1, self.signs[4096], H, Hlo, rows, 4096, 2048, clamp)
                n2 = B * 4096 * 768
                W2hi = self._pf_wslab_hi[:n2].view(B, 4096, 768)
                if pmode == 2:
                    W2lo = self._pf_wslab_lo[:n2].view(B, 4096, 768)
                    gemv.prefill_dequant_experts(
                        base_tensor, w2_t, exp['su2'], exp['sv2'], eids_t, exp['cls2'],
                        self.signs[768], W2hi, W2lo, mag7, mag10, 768, 4096, B, True)
                    gemv.prefill_gemm_f16_f32_sb3(W2hi, W2lo, H, Hlo, D2, 768, 4096, mc, B)
                else:
                    gemv.prefill_dequant_experts(
                        base_tensor, w2_t, exp['su2'], exp['sv2'], eids_t, exp['cls2'],
                        self.signs[768], W2hi, W2hi, mag7, mag10, 768, 4096, B, False)
                    gemv.prefill_gemm_f16_f32_sb2(W2hi, H, Hlo, D2, 768, 4096, mc, B)
            else:
                # legacy-faithful FP16 expert arithmetic: raw exact codebook weights,
                # half-rounded xp=HadCols(x*din)*sv, FP32 H128/su/dout epilogues.
                ext.prefill_moe_gather_prewht_sv_f16(
                    z_in, sorted_tok, counts, offsets, eids_t, self.signs[768],
                    exp['sv1'], X, mc, 768, B)
                n1 = B * 768 * 4096
                W1 = self._pf_wslab_hi[:n1].view(B, 768, 4096)
                gemv.prefill_dequant_experts_raw(
                    base_tensor, w1_t, eids_t, exp['cls1'], W1, mag7, mag10, 4096, 768, B)
                gemv.prefill_gemm_f16_f32_sb(W1, X, D1, 4096, 768, mc, B)
                ext.prefill_moe_epi1_h128_clamp(
                    D1, exp['su1'], self.signs[4096], eids_t, rows, mc, clamp)
                ext.prefill_moe_act_prewht_sv_had2048(
                    D1, self.signs[4096], exp['sv2'], eids_t, H, rows, mc, 4096)
                n2 = B * 4096 * 768
                W2 = self._pf_wslab_hi[:n2].view(B, 4096, 768)
                gemv.prefill_dequant_experts_raw(
                    base_tensor, w2_t, eids_t, exp['cls2'], W2, mag7, mag10, 768, 4096, B)
                gemv.prefill_gemm_f16_f32_sb(W2, H, D2, 768, 4096, mc, B)
                ext.prefill_moe_epi2_h128(
                    D2, exp['su2'], self.signs[768], eids_t, rows, mc)
            ext.prefill_moe_scatter_store(
                D2, sorted_w, counts, offsets, eids_t, y_assigned, mc, 768, B)
        if batches:
            self._pf_launch_cold_copy(batches[0][0], 0, moe_li)
            if len(batches) > 1:
                self._pf_launch_cold_copy(batches[1][0], 1, moe_li)
        comp = torch.cuda.current_stream()
        for bi, (batch, mc) in enumerate(batches):
            slot = bi & 1
            comp.wait_event(self._pf_copy_done[slot])
            run_batch(batch, mc, slot)
            self._pf_comp_done[slot].record(comp)
            if bi + 2 < len(batches):
                self._pf_launch_cold_copy(batches[bi + 2][0], slot, moe_li)
        z_out = torch.empty((T, 768), dtype=torch.float32, device=dev)
        self.ext.prefill_moe_reduce10(y_assigned, self._pf_reduce_order[:A], z_out, T, 768,
                                      int(cfg.moe_num_experts_per_tok))
        del y_assigned
        zr = self._pf_rmsnorm(z_out, raw['ffn.routed_expert_norm.weight'], eps)
        u_routed = self._pf_linear(lay, 'ffn.routed_expert_up_proj.weight', zr)
        del zr, z_out, z_in, sorted_tok, sorted_w, counts, offsets
        # Shared expert computed after routed block (FP32 add commutative: identical bits)
        hsh = self._pf_linear(lay, 'ffn.shared_w1.weight', x_ffn)
        self._pf_clamp_inplace(hsh, clamp)
        u_ffn = self._pf_linear(lay, 'ffn.shared_w2.weight', hsh.contiguous())
        del hsh
        u_routed.add_(u_ffn)
        del u_ffn
        return u_routed

    @torch.no_grad()
    def _prefill_layer_major_fast(self, ids, capture_taps: bool = False,
                                 image_embeds=None, image_token_id: int = 10):
        ids = [int(x) for x in ids]
        if len(ids) == 0:
            raise ValueError('empty prefill')
        if len(ids) > self.max_ctx:
            raise ValueError(f'prefill length {len(ids)} > max_ctx {self.max_ctx}')
        t0 = time.time()
        cfg = self.cfg; eps = cfg.rms_norm_eps; dev = self.dev; T = len(ids)
        pair_layers = None
        mode = os.environ.get('WELQ_PREFILL_PAIR_MODE', 'auto').lower()
        if mode == 'pair':
            self._pf_pair_mode = 2; self._pf_expert_mode = 2
        elif mode == 'apair':
            self._pf_pair_mode = 1; self._pf_expert_mode = 2
        elif mode == 'welqpair':
            self._pf_pair_mode = 5; self._pf_expert_mode = 0
        elif mode == 'single':
            self._pf_pair_mode = 0; self._pf_expert_mode = 0
        else:
            if T > int(cfg.dsa_topk):
                self._pf_pair_mode = 2; self._pf_expert_mode = 2
            else:
                self._pf_pair_mode = 5; self._pf_expert_mode = 0
                pair_layers = set(range(0, self.n_layers, 2))
        if getattr(self, '_head_alias', False):
            self._release_lm_gpu()
        self.reset_state()
        self.begin_prefill_state()
        self.offload_begin_prefill = True
        self._pf_ensure_scratch()
        self._pf_meta_slot = 0
        ktop = int(cfg.moe_num_experts_per_tok)
        self._pf_yassigned = None
        self._pf_inv_order = torch.empty((T * ktop,), dtype=torch.int32, device=dev)
        self._pf_reduce_order = torch.empty((T * ktop,), dtype=torch.int32, device=dev)
        self._pf_stats = dict(active=0, resident=0, cold=0, batches_res=0,
                              batches_cold=0, h2d_bytes=0)
        tap_map = {0: 0, 10: 1, 19: 2, 29: 3, 39: 4}
        taps_ring = self.ensure_taps_ring() if capture_taps else None
        streams = torch.empty((T, 3, HIDDEN), dtype=torch.float32, device=dev)
        idx = torch.tensor(ids, dtype=torch.long)
        for c0 in range(0, T, 2048):
            c1 = min(T, c0 + 2048)
            e = self.embed_cpu.index_select(0, idx[c0:c1]).to(dev, dtype=torch.float32)
            streams[c0:c1] = e.unsqueeze(1).expand(c1 - c0, 3, HIDDEN)
            del e
        del idx
        if image_embeds is not None:
            im_pos = torch.tensor([i for i, tid in enumerate(ids) if int(tid) == int(image_token_id)],
                                  dtype=torch.long)
            ie = image_embeds.to(device=dev, dtype=torch.float32).contiguous()
            if int(ie.shape[0]) != int(im_pos.numel()):
                raise ValueError(f'image_embeds rows {ie.shape[0]} != [IMG] count {im_pos.numel()}')
            if im_pos.numel() > 0:
                streams[im_pos.to(device=dev)] = ie.unsqueeze(1).expand(-1, 3, -1)
            del im_pos, ie

        long_pf = (T > int(os.environ.get('WELQ_PF_LONG_MIN_T', '4096') or 4096))
        self._pf_long_active = bool(long_pf)
        if not long_pf:
            self._pf_yassigned = torch.empty((T * ktop, 768), dtype=torch.float32, device=dev)
        CT = max(512, int(os.environ.get('WELQ_PF_LONG_CT', '2048') or 2048))
        for lay in self.layers:
            if pair_layers is not None:
                self._pf_pair_mode = 5 if int(lay['L']) in pair_layers else 0
            spec = lay['spec']; raw = lay['raw']
            if not long_pf:
                x_mix = self._pf_rmsnorm(
                    self._pf_wide_read(streams, raw['attention_connection.reader.read_logit']),
                    raw['attention_norm.weight'], eps)
                x_sc = None
                if spec['ffn_type'] == 'moe':
                    x_sc = self._pf_rmsnorm(
                        self._pf_wide_read(streams, raw['ffn.shortcut_moe_reader.read_logit']),
                        raw['ffn.shortcut_moe_pre_norm.weight'], eps)
                if spec['mixer_type'] == 'gdp':
                    u_mix = self._pf_gdp_mixer(lay, x_mix, T)
                else:
                    u_mix = self._pf_sparse_mixer(lay, x_mix, T)
                del x_mix
                self._pf_wide_write_inplace(
                    streams, u_mix, raw['attention_connection.writer.write_logit'],
                    raw['attention_connection.writer.retention_logit'],
                    cfg.wide_residual_max_forget)
                del u_mix
                if spec['ffn_type'] == 'none':
                    if taps_ring is not None and int(lay['L']) in tap_map:
                        taps_ring[tap_map[int(lay['L'])], :T].copy_(
                            self._tap_block_readout_batch(streams, int(lay['L'])))
                    continue
                x_ffn = self._pf_rmsnorm(
                    self._pf_wide_read(streams, raw['ffn_connection.reader.read_logit']),
                    raw['ffn_norm.weight'], eps)
                if spec['ffn_type'] == 'dense':
                    u_ffn = self._pf_dense_ffn(lay, x_ffn, T)
                    del x_ffn
                else:
                    u_ffn = self._pf_moe(lay, x_ffn, x_sc, T)
                    del x_ffn, x_sc
            else:
                # Long-context (16K) hybrid: token-chunked mixer (bounded activation peak)
                # + full-T MoE FFN once per layer (no repeated expert weight H2D).
                x_sc_all = None
                if spec['ffn_type'] == 'moe':
                    x_sc_all = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
                for mc0 in range(0, T, CT):
                    mc1 = min(T, mc0 + CT); tc = mc1 - mc0
                    sv = streams[mc0:mc1]
                    xm = self._pf_rmsnorm(
                        self._pf_wide_read(sv, raw['attention_connection.reader.read_logit']),
                        raw['attention_norm.weight'], eps)
                    if spec['ffn_type'] == 'moe':
                        xsc_c = self._pf_rmsnorm(
                            self._pf_wide_read(sv, raw['ffn.shortcut_moe_reader.read_logit']),
                            raw['ffn.shortcut_moe_pre_norm.weight'], eps)
                        x_sc_all[mc0:mc1].copy_(xsc_c)
                        del xsc_c
                    if spec['mixer_type'] == 'gdp':
                        um = self._pf_gdp_mixer(lay, xm, tc)
                    else:
                        um = self._pf_sparse_mixer(lay, xm, tc, pos0=mc0)
                    self._pf_wide_write_inplace(
                        sv, um, raw['attention_connection.writer.write_logit'],
                        raw['attention_connection.writer.retention_logit'],
                        cfg.wide_residual_max_forget)
                    del xm, um
                if spec['ffn_type'] == 'none':
                    del x_sc_all
                    if taps_ring is not None and int(lay['L']) in tap_map:
                        taps_ring[tap_map[int(lay['L'])], :T].copy_(
                            self._tap_block_readout_batch(streams, int(lay['L'])))
                    continue
                x_ffn = self._pf_rmsnorm(
                    self._pf_wide_read(streams, raw['ffn_connection.reader.read_logit']),
                    raw['ffn_norm.weight'], eps)
                if spec['ffn_type'] == 'dense':
                    u_ffn = self._pf_dense_ffn(lay, x_ffn, T)
                    del x_ffn
                else:
                    u_ffn = self._pf_moe(lay, x_ffn, x_sc_all, T)
                    del x_ffn, x_sc_all
            self._pf_wide_write_inplace(
                streams, u_ffn, raw['ffn_connection.writer.write_logit'],
                raw['ffn_connection.writer.retention_logit'],
                cfg.wide_residual_max_forget)
            del u_ffn
            if long_pf and (int(lay['L']) % 8 == 7) and os.environ.get('WELQ_PF_POOL_TRIM', '1') != '0':
                torch.cuda.empty_cache()
            if taps_ring is not None and int(lay['L']) in tap_map:
                taps_ring[tap_map[int(lay['L'])], :T].copy_(
                    self._tap_block_readout_batch(streams, int(lay['L'])))
        hidden = self._pf_rmsnorm(
            self._pf_wide_read(streams[-1:].contiguous(), self.readout_logit),
            self.final_norm, eps)
        del streams
        self._pf_release()
        self._ensure_lm_gpu()
        out = torch.empty(VOCAB, dtype=torch.float32, device=dev)
        self._lm_gemv_1d(hidden[0], out)
        self.logits.copy_(out)
        self.offload_begin_prefill = False
        self.pos = T
        self.last_prefill_s = time.time() - t0
        return self.logits.clone(), None

    # ------------------------------------------------------------- prefill path
    def _prefill_chunk_torch(self, token_ids: List[int], pos0: int, compute_logits: bool,
                             return_all_logits: bool = False):
        self._sync_gdp_canon()
        if compute_logits:
            self._ensure_lm_gpu()
        cfg = self.cfg; eps = cfg.rms_norm_eps
        T = len(token_ids)
        dev = self.dev
        ids_cpu = torch.tensor(token_ids, dtype=torch.long)
        emb = self.embed_cpu.index_select(0, ids_cpu).to(dev, dtype=torch.float32)  # [T,H]
        streams = emb.unsqueeze(1).expand(T, 3, HIDDEN).contiguous()
        self.offload_begin_prefill = True
        for lay in self.layers:
            spec = lay['spec']; raw = lay['raw']
            streams_pre = streams
            x_mix = self._rms_norm(self._wide_read(streams_pre, raw['attention_connection.reader.read_logit']),
                                   raw['attention_norm.weight'], eps)
            if spec['mixer_type'] == 'gdp':
                q0 = self._linear(lay, 'mixer.q_proj.weight', x_mix)
                k0 = self._linear(lay, 'mixer.k_proj.weight', x_mix)
                v0 = self._linear(lay, 'mixer.v_proj.weight', x_mix)
                z = self._linear(lay, 'mixer.o_gate_proj.weight', x_mix)
                a = self._linear(lay, 'mixer.decay_proj.weight', x_mix)
                b = self._linear(lay, 'mixer.beta_proj.weight', x_mix)
                qkv = torch.cat([q0, k0, v0], dim=-1)  # [T,DTOT]
                x_ch = qkv.transpose(0, 1).unsqueeze(0)  # [1,DTOT,T]
                cs = lay['conv_state'].unsqueeze(0)  # [1,DTOT,3]
                x_full = torch.cat([cs, x_ch], dim=2)
                w_conv = lay['w_conv']
                conv_out = F.conv1d(x_full, w_conv.unsqueeze(1), bias=None, stride=1,
                                    padding=0, groups=DTOT)
                conv_out = F.silu(conv_out).transpose(1, 2)[0]  # [T,DTOT]
                pad = 3
                # in-place copy preserves the static buffer pointer captured by decode graphs
                lay['conv_state'].copy_(x_full[0, :, -pad:].contiguous())
                qt, kt, vt = torch.split(conv_out, [DQ, DK, DV], dim=-1)
                qt = qt.contiguous(); kt = kt.contiguous(); vt = vt.contiguous()
                u0 = torch.empty((T, DO), dtype=torch.float32, device=dev)
                lb = cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None else -1e30
                self.ext.gdp_scan(qt, kt, vt, z.contiguous(), a.contiguous(), b.contiguous(),
                                  raw['mixer.A_log'], raw['mixer.dt_bias'], raw['mixer.o_norm'],
                                  lay['recur_state'], u0, T, float(eps), float(lb))
                u_mix = self._linear(lay, 'mixer.o_proj.weight', u0)
            else:
                q = self._linear(lay, 'mixer.q_proj.weight', x_mix)  # [T,4096]
                kk = self._linear(lay, 'mixer.k_proj.weight', x_mix)  # [T,256]
                vv = self._linear(lay, 'mixer.v_proj.weight', x_mix)  # [T,256]
                wk = F.linear(x_mix, raw['mixer.indexer_wk.weight'])  # [T,128]
                k_idx = F.layer_norm(wk, (128,), raw['mixer.indexer_k_norm.weight'],
                                     raw['mixer.indexer_k_norm.bias'], cfg.dsa_norm_eps)
                self._kv_store_chunk(lay, kk, vv, k_idx, pos0)
                kv_len = pos0 + T
                K, V = self._kv_read_all(lay, kv_len)
                qh = q.view(T, 16, 256).permute(1, 0, 2).contiguous()  # [16,T,256]
                if kv_len <= cfg.dsa_topk:
                    # dense causal attention over current chunk queries vs all cached keys (query-chunked)
                    attn = torch.empty((16, T, 256), dtype=torch.float32, device=dev)
                    QS = 256
                    kpos = torch.arange(kv_len, device=dev)[None, :]
                    for a0 in range(0, T, QS):
                        a1 = min(T, a0 + QS)
                        qh_s = qh[:, a0:a1, :]
                        scores = torch.matmul(qh_s, K.t()) * (256 ** -0.5)
                        qpos = torch.arange(pos0 + a0, pos0 + a1, device=dev)[:, None]
                        allowed = (kpos <= qpos).unsqueeze(0)
                        scores = scores.masked_fill(~allowed, float('-inf'))
                        probs = torch.softmax(scores, dim=-1)
                        attn[:, a0:a1, :] = torch.matmul(probs, V)
                        del scores, probs
                else:
                    # DSA top-2048 sparse attention in query subchunks
                    q_in = F.layer_norm(x_mix, (HIDDEN,), raw['mixer.indexer_q_input_norm.weight'],
                                        raw['mixer.indexer_q_input_norm.bias'], cfg.dsa_norm_eps)
                    q_idx_all = F.linear(q_in, raw['mixer.indexer_wq_b.weight']).view(T, 4, 128)
                    w_idx_all = (F.linear(x_mix, raw['mixer.indexer_weights_proj.weight'])
                                 * ((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5))
                    k_idx_all = lay['idxk'][:kv_len]
                    attn_buf = torch.empty((16, T, 256), dtype=torch.float32, device=dev)
                    QS = 32
                    kk = min(cfg.dsa_topk, kv_len)
                    kpos = torch.arange(kv_len, device=dev)
                    for a0 in range(0, T, QS):
                        a1 = min(T, a0 + QS)
                        qs = a1 - a0
                        qs_idx = q_idx_all[a0:a1]
                        dots = torch.einsum('qhd,kd->qhk', qs_idx, k_idx_all)
                        s_idx = (F.relu(dots) * w_idx_all[a0:a1].unsqueeze(-1)).sum(dim=1)
                        qpos_sub = torch.arange(pos0 + a0, pos0 + a1, device=dev)
                        causal = kpos.unsqueeze(0) <= qpos_sub.unsqueeze(1)
                        s_idx = s_idx.masked_fill(~causal, float('-inf'))
                        topk = torch.topk(s_idx, k=kk, dim=-1).indices  # [qs, kk]
                        valid = torch.gather(causal, 1, topk)  # bool [qs, kk]
                        flat = topk.reshape(-1)
                        Ksel = K.index_select(0, flat).view(qs, kk, 256)
                        Vsel = V.index_select(0, flat).view(qs, kk, 256)
                        qsub = qh[:, a0:a1, :].permute(1, 0, 2)  # [qs,16,256]
                        sc = torch.einsum('qhd,qkd->qhk', qsub, Ksel) * (256 ** -0.5)
                        sc = sc.masked_fill(~valid.unsqueeze(1), float('-inf'))
                        pr = torch.softmax(sc, dim=-1)
                        osub = torch.einsum('qhk,qkd->qhd', pr, Vsel)  # [qs,16,256]
                        attn_buf[:, a0:a1, :] = osub.permute(1, 0, 2)
                        del dots, s_idx, topk, valid, flat, Ksel, Vsel, qsub, sc, pr, osub
                    attn = attn_buf
                attn_t = attn.permute(1, 0, 2).reshape(T, 4096).contiguous()
                u_mix = self._linear(lay, 'mixer.o_proj.weight', attn_t)
            streams_mid = self._wide_write(
                streams_pre, u_mix,
                raw['attention_connection.writer.write_logit'],
                raw['attention_connection.writer.retention_logit'],
                cfg.wide_residual_max_forget)
            if spec['ffn_type'] == 'none':
                streams = streams_mid
                continue
            x_ffn = self._rms_norm(self._wide_read(streams_mid, raw['ffn_connection.reader.read_logit']),
                                   raw['ffn_norm.weight'], eps)
            if spec['ffn_type'] == 'dense':
                h = self._clamped_relu2(self._linear(lay, 'ffn.w1.weight', x_ffn),
                                        cfg.squared_relu_tanh_clamp_scale)
                u_ffn = self._linear(lay, 'ffn.w2.weight', h)
            else:
                u_ffn = self._moe_prefill(lay, streams_pre, x_ffn, pos0)
            streams = self._wide_write(
                streams_mid, u_ffn,
                raw['ffn_connection.writer.write_logit'],
                raw['ffn_connection.writer.retention_logit'],
                cfg.wide_residual_max_forget)
        if compute_logits and T > 0:
            if return_all_logits:
                hidden_all = self._rms_norm(self._wide_read(streams, self.readout_logit),
                                            self.final_norm, eps)  # [T,H]
                out_all = torch.empty((T, VOCAB), dtype=torch.float32, device=dev)
                for _i in range(T):
                    self._lm_gemv_1d(hidden_all[_i], out_all[_i])
                return out_all
            hidden = self._rms_norm(self._wide_read(streams[-1:], self.readout_logit),
                                    self.final_norm, eps)
            out = torch.empty(VOCAB, dtype=torch.float32, device=dev)
            self._lm_gemv_1d(hidden[0], out)
            self.logits.copy_(out)
            return self.logits.clone()
        return None

    def _moe_prefill(self, lay, streams_pre: torch.Tensor, x_ffn: torch.Tensor, pos0: int):
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps
        T = int(x_ffn.shape[0])
        x_sc = self._rms_norm(self._wide_read(streams_pre, raw['ffn.shortcut_moe_reader.read_logit']),
                              raw['ffn.shortcut_moe_pre_norm.weight'], eps)
        router_logits = F.linear(x_sc, raw['ffn.gate.weight'])
        router_scores = torch.sigmoid(router_logits)
        sel = router_scores + raw['ffn.router_biases']
        k = cfg.moe_num_experts_per_tok
        topk_idx = torch.topk(sel, k=k, dim=-1).indices  # [T,k]
        topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * cfg.moe_routed_scale
        z_in = self._linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc)  # [T,768]
        fi = topk_idx.detach().cpu().numpy()
        fw = topk_w.detach().cpu().numpy()
        groups = {}
        for t in range(T):
            for s in range(k):
                eid = int(fi[t, s])
                groups.setdefault(eid, []).append((t, float(fw[t, s])))
        z_out = torch.zeros((T, cfg.moe_expert_latent_dim), dtype=torch.float32, device=self.dev)
        tasks = []
        for eid in sorted(groups):
            items = groups[eid]
            toks = [x[0] for x in items]
            wts = torch.tensor([x[1] for x in items], dtype=torch.float32, device=self.dev)
            tok_idx = torch.tensor(toks, dtype=torch.long, device=self.dev)
            x1 = z_in.index_select(0, tok_idx)
            tasks.append(dict(eid=eid, tok_idx=tok_idx, wts=wts, x1=x1))
        if self._offload_active and len(tasks) > 0 and os.environ.get('WELQ_PREFILL_NO_RING', '0') != '1':
            moe_li = self.scan['layer_to_moe'][lay['L']]
            self.offload.cache.stats['prefill_accesses'] += len(tasks)
            def _compute(task, pv1, pv2):
                eid = int(task['eid'])
                h1 = self._expert_gemv(lay, 'w1', eid, task['x1'], packed_view=pv1)
                h = self._clamped_relu2(h1, cfg.squared_relu_tanh_clamp_scale)
                y = self._expert_gemv(lay, 'w2', eid, h, packed_view=pv2)
                z_out.index_add_(0, task['tok_idx'], y * task['wts'][:, None])
            self.offload.ring_prefill_layer(moe_li, tasks, _compute)
        else:
            for task in tasks:
                eid = int(task['eid'])
                pv1 = self._expert_packed_view_prefill(lay, 'w1', eid)
                pv2 = self._expert_packed_view_prefill(lay, 'w2', eid)
                h1 = self._expert_gemv(lay, 'w1', eid, task['x1'], packed_view=pv1)
                h = self._clamped_relu2(h1, cfg.squared_relu_tanh_clamp_scale)
                y = self._expert_gemv(lay, 'w2', eid, h, packed_view=pv2)
                z_out.index_add_(0, task['tok_idx'], y * task['wts'][:, None])
        zr = self._rms_norm(z_out, raw['ffn.routed_expert_norm.weight'], eps)
        u_routed = self._linear(lay, 'ffn.routed_expert_up_proj.weight', zr)
        hsh = self._clamped_relu2(self._linear(lay, 'ffn.shared_w1.weight', x_ffn),
                                  cfg.squared_relu_tanh_clamp_scale)
        u_shared = self._linear(lay, 'ffn.shared_w2.weight', hsh)
        return u_routed + u_shared

    # ------------------------------------------- exp157 fast batched verify helpers
    def _ver_mr_for(self, M: int) -> int:
        return 2 if M <= 2 else (4 if M <= 4 else 8)

    def _ver_partials_buf(self):
        buf = getattr(self, '_ver_partials', None)
        if buf is None:
            maxp = 1
            for lay in self.layers:
                for e in lay['dense'].values():
                    if e is not None and e.get('kind') == 'welq':
                        maxp = max(maxp, 8 * int(e['splitk']) * int(e['M']))
            buf = torch.empty(maxp, dtype=torch.float32, device=self.dev)
            self._ver_partials = buf
        return buf

    def _ver_moe_scratch(self):
        if getattr(self, '_ver_moe_ready', False):
            return
        dev = self.dev
        max_sk1 = max(int(c['w1']['sk1']) for c in self.scan['combos'])
        max_sk2 = max(int(c['w2']['sk1']) for c in self.scan['combos'])
        R = 80
        self._ver_moe_h = torch.empty((R, 4096), dtype=torch.float32, device=dev)
        self._ver_moe_x2 = torch.empty((R, 4096), dtype=torch.float32, device=dev)
        self._ver_moe_y = torch.empty((R, 768), dtype=torch.float32, device=dev)
        self._ver_moe_p1 = torch.empty((R, max_sk1, 4096), dtype=torch.float32, device=dev)
        self._ver_moe_p2 = torch.empty((R, max_sk2, 768), dtype=torch.float32, device=dev)
        self._ver_moe_h_base = int(self._ver_moe_h.data_ptr())
        self._ver_moe_x2_base = int(self._ver_moe_x2.data_ptr())
        self._ver_moe_y_base = int(self._ver_moe_y.data_ptr())
        self._ver_moe_p1_base = int(self._ver_moe_p1.data_ptr())
        self._ver_moe_p2_base = int(self._ver_moe_p2.data_ptr())
        self._ver_moe_p1_stride = max_sk1 * 4096 * 4
        self._ver_moe_p2_stride = max_sk2 * 768 * 4
        self._ver_xrot_w1 = torch.empty((8, 768), dtype=torch.float32, device=dev)
        self._ver_xrot_w1_base = int(self._ver_xrot_w1.data_ptr())
        self._ver_route_ids_dev = torch.zeros((8, 10), dtype=torch.int64, device=dev)
        self._ver_route_wts_dev = torch.zeros((8, 10), dtype=torch.float32, device=dev)
        self._ver_route_ids_pin = torch.zeros((8, 10), dtype=torch.int64).pin_memory()
        self._ver_route_wts_pin = torch.zeros((8, 10), dtype=torch.float32).pin_memory()
        self._ver_route_np_i = self._ver_route_ids_pin.numpy()
        self._ver_route_np_w = self._ver_route_wts_pin.numpy()
        self._ver_route_evt = torch.cuda.Event()
        self._ver_gate_logits = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self._ver_gdp_pw = torch.empty((8, DO), dtype=torch.float32, device=dev)
        self._ver_moe_ready = True

    def _ver_pad(self, x: torch.Tensor, mr: int) -> torch.Tensor:
        M = int(x.shape[0])
        if M == mr:
            return x.contiguous() if not x.is_contiguous() else x
        out = torch.zeros((mr, x.shape[1]), dtype=torch.float32, device=self.dev)
        out[:M].copy_(x)
        return out

    def _ver_prewht(self, x: torch.Tensor, din: torch.Tensor, blk: int) -> torch.Tensor:
        M, N = int(x.shape[0]), int(x.shape[1])
        mr = self._ver_mr_for(M)
        xp = self._ver_pad(x, mr)
        out = torch.empty((mr, N), dtype=torch.float32, device=self.dev)
        self.ext.prewht_sign(xp, din, out, mr, N, int(blk))
        return out

    def _ver_int8_mr(self, q, scale, xp, out, Mout, N, mr):
        """Dispatch MR int8 verify GEMV (all variants bit-identical accumulation order)."""
        mode = getattr(self, '_ver_int8_kernel', 'v1')
        if getattr(self, '_ver_tiled', False):
            mode = 'tiled'
        if mode == 'tiled' and N % 8 == 0:
            self.ext.int8_gemv_v2_mr_tiled(q, scale, xp, out, Mout, N, mr)
        elif mode == 'r2s':
            self.ext.int8_gemv_v2_mr_r2s(q, scale, xp, out, Mout, N, mr)
        elif mode == 'r2s512' or (mode == 'auto' and mr >= 8
                                  and Mout >= 1024 and N >= 1024):
            # R=2 row kernel with block-shared LDS staging of each x tile
            # (16 warps/block, 512 threads: half the x staging traffic vs the
            # 256-thread variant; bit-identical FMA order to r2/v1).
            self.ext.int8_gemv_v2_mr_r2s512(q, scale, xp, out, Mout, N, mr)
        elif mode == 'r2' or (mode == 'auto' and (
                (mr >= 8 and Mout >= 3072) or
                (mr == 4 and Mout >= 1536) or
                (mr == 2 and Mout >= 3072 and Mout < 262144))):
            # Register-tiled R=2 row kernel halves x L1 traffic for the
            # regular dense spine shapes and lm_head; per-bin FMA order is
            # bit-identical to the R=1 kernel.
            self.ext.int8_gemv_v2_mr_r2(q, scale, xp, out, Mout, N, mr)
        elif mode == 'v2r2':
            self.ext.int8_gemv_v2_mr_v2(q, scale, xp, out, Mout, N, mr, 2)
        elif mode == 'v2r4':
            self.ext.int8_gemv_v2_mr_v2(q, scale, xp, out, Mout, N, mr, 4)
        else:
            self.ext.int8_gemv_v2_mr(q, scale, xp, out, Mout, N, mr)

    def _ver_linear(self, lay: dict, rel: str, x: torch.Tensor, xrot=None) -> torch.Tensor:
        e = lay['dense'].get(rel)
        M = int(x.shape[0])
        if e is None:
            W = lay['raw'][rel]
            if x.dim() == 1:
                return torch.mv(W, x)
            if W.dim() == 2:
                return torch.stack([torch.mv(W, x[t]) for t in range(M)], dim=0)
            return F.linear(x, W)
        kind = e['kind']
        mr = self._ver_mr_for(M) if kind in ('welq', 'int8', 'int6') else 0
        if kind == 'welq':
            Mout, N = int(e['M']), int(e['N'])
            if xrot is None or int(xrot.shape[0]) != mr or int(xrot.shape[1]) != N:
                xrot = self._ver_prewht(x, e['din'], int(e['blk']))
            out = torch.empty((mr, Mout), dtype=torch.float32, device=self.dev)
            partials = self._ver_partials_buf()
            self.gemv[10].launch_dense_fused_mr(
                e['packed'], e['su'], xrot, e['sv'], e['dout'], out, partials,
                e['lut_signed'], self._dense_counters, int(e['k']), int(e['L']),
                int(e['logn']), Mout, N, int(e['splitk']), mr)
            return out[:M]
        if kind == 'int8':
            Mout, N = int(e['M']), int(e['N'])
            xp = self._ver_pad(x, mr)
            out = torch.empty((mr, Mout), dtype=torch.float32, device=self.dev)
            self._ver_int8_mr(e['q'], e['scale'], xp, out, Mout, N, mr)
            return out[:M]
        if kind == 'int6':
            Mout, N = int(e['M']), int(e['N'])
            xp = self._ver_pad(x, mr)
            out = torch.empty((mr, Mout), dtype=torch.float32, device=self.dev)
            if mr == 8 and N % 256 == 0:
                self.ext.int6_gemv_mr_var(e['payload'], e['scale'], xp, out, Mout, N, mr,
                                          8 if Mout >= 1024 else 4, 4)
            elif getattr(self, '_ver_tiled', False) and N % 8 == 0:
                self.ext.int6_gemv_mr_tiled(e['payload'], e['scale'], xp, out, Mout, N, mr)
            else:
                self.ext.int6_gemv_mr(e['payload'], e['scale'], xp, out, Mout, N, mr)
            return out[:M]
        raise ValueError(kind)

    def _ver_lmhead(self, hidden: torch.Tensor) -> torch.Tensor:
        self._ensure_lm_gpu()
        M = int(hidden.shape[0])
        mr = self._ver_mr_for(M)
        xp = self._ver_pad(hidden, mr)
        out = torch.empty((mr, VOCAB), dtype=torch.float32, device=self.dev)
        self._lm_gemv_mr(xp, out, mr)
        return out[:M]

    def _ver_moe_stt(self, lay: dict, eid: int):
        mc = lay.get('_ver_stt')
        if mc is None:
            mc = {}; lay['_ver_stt'] = mc
        stt = mc.get(eid)
        if stt is not None:
            return stt
        m1 = self._expert_meta(lay, 'w1', eid)
        m2 = self._expert_meta(lay, 'w2', eid)
        moe_li = self.scan['layer_to_moe'][lay['L']]
        r = int(self.scan['rates_of_layer'][moe_li, eid])
        combo = self.scan['combos'][r]
        w1m = combo['w1']; w2m = combo['w2']
        stt = (r, int(m1['k']), int(m1['L']), int(m1['M']), int(m1['N']),
               int(w1m['sk1']), int(w1m['grid1']),
               int(m1['su'].data_ptr()), int(m1['sv'].data_ptr()),
               int(m1['dout'].data_ptr()), m1['tab'],
               int(m2['k']), int(m2['L']), int(m2['M']), int(m2['N']),
               int(w2m['sk1']), int(w2m['grid1']),
               int(m2['su'].data_ptr()), int(m2['sv'].data_ptr()),
               int(m2['dout'].data_ptr()), m2['tab'],
               int(m2['din'].data_ptr()), int(m2['blk']),
               int(m1['logn']), int(m2['logn']))
        mc[eid] = stt
        return stt

    def _ver_gdp_bufs(self, lay: dict):
        bufs = lay.get('_ver_gdp_bufs')
        if bufs is None:
            c0 = lay['conv_state']; r0 = lay['recur_state']
            c1 = torch.empty_like(c0); r1 = torch.empty_like(r0)
            bufs = (c0, r0, c1, r1)
            lay['_ver_gdp_bufs'] = bufs
            lay['_ver_conv_canon'] = c0
            lay['_ver_recur_canon'] = r0
        return bufs

    def _sync_gdp_canon(self):
        """Restore GDP active pointers to the canonical tensors used by decode graphs."""
        if getattr(self, '_ver_syncing_gdp', False):
            return
        changed = False
        for lay in self.layers:
            if 'conv_state' not in lay:
                continue
            bufs = lay.get('_ver_gdp_bufs')
            if bufs is None:
                continue
            c0, r0, c1, r1 = bufs
            if lay['conv_state'] is not c0:
                c0.copy_(lay['conv_state'])
                r0.copy_(lay['recur_state'])
                lay['conv_state'] = c0
                lay['recur_state'] = r0
                changed = True
            elif lay['recur_state'] is not r0:
                r0.copy_(lay['recur_state'])
                lay['recur_state'] = r0
                changed = True
        return changed

    def _ver_gdp_mixer(self, lay: dict, x_mix: torch.Tensor, M: int, xrot_mix=None,
                       io=None, save=None, clone_xi: bool = True) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps; dev = self.dev
        L = int(lay['L'])
        if io is None:
            c0, r0, c1, r1 = self._ver_gdp_bufs(lay)
            cur_c = lay['conv_state']; cur_r = lay['recur_state']
            if cur_c is c0:
                in_c, in_r, out_c, out_r = c0, r0, c1, r1
            else:
                in_c, in_r, out_c, out_r = cur_c, cur_r, (c0 if cur_c is c1 else c1), (r0 if cur_r is r1 else r1)
        else:
            in_c, in_r, out_c, out_r = io
        def lin(rel):
            e = lay['dense'].get(rel)
            xr = xrot_mix if (e is not None and e['kind'] == 'welq') else None
            return self._ver_linear(lay, rel, x_mix, xrot=xr)
        q = lin('mixer.q_proj.weight')
        k = lin('mixer.k_proj.weight')
        v = lin('mixer.v_proj.weight')
        z = lin('mixer.o_gate_proj.weight')
        u0 = torch.empty((M, DO), dtype=torch.float32, device=dev)
        lb = cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None else -1e30
        o_e = lay['dense'].get('mixer.o_proj.weight')
        o_pw = (o_e is not None and o_e['kind'] == 'welq')
        self.ext.gdp_step_fused_opt512_m_io(
            q, k, v, z, raw['mixer.decay_proj.weight'], raw['mixer.beta_proj.weight'],
            x_mix, lay['w_conv'], in_c, out_c, raw['mixer.A_log'],
            raw['mixer.dt_bias'], raw['mixer.o_norm'], in_r, out_r, u0,
            float(eps), float(lb), HIDDEN, M)
        if io is None:
            lay['_ver_gdp_old'] = (in_c, in_r)
            lay['conv_state'] = out_c; lay['recur_state'] = out_r
        xi = x_mix.clone() if clone_xi else x_mix
        tgt = self._ver_gdp_saved if save is None else save
        if tgt is not None:
            tgt[L] = dict(q=q, k=k, v=v, z=z, xi=xi)
        u_mix = self._ver_linear(lay, 'mixer.o_proj.weight', u0)
        return u_mix

    def _ver_sparse_mixer(self, lay: dict, x_mix: torch.Tensor, M: int, pos0: int, xrot_mix=None,
                          pos_rows=None) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; dev = self.dev
        def lin(rel):
            e = lay['dense'].get(rel)
            xr = xrot_mix if (e is not None and e['kind'] == 'welq') else None
            return self._ver_linear(lay, rel, x_mix, xrot=xr)
        q = lin('mixer.q_proj.weight')
        kk = lin('mixer.k_proj.weight')
        vv = lin('mixer.v_proj.weight')
        Wwk = raw['mixer.indexer_wk.weight']
        wk = torch.stack([torch.mv(Wwk, x_mix[t]) for t in range(M)], dim=0)
        k_idx = torch.stack([F.layer_norm(wk[t], (128,), raw['mixer.indexer_k_norm.weight'],
                                          raw['mixer.indexer_k_norm.bias'], cfg.dsa_norm_eps)
                             for t in range(M)], dim=0)
        attn_t = torch.empty((M, 4096), dtype=torch.float32, device=dev)
        if pos_rows is not None:
            if int(self.kv_mode) not in (0, 3):
                raise RuntimeError('verify graph supports kv_mode 0/3')
            for t in range(M):
                self.ext.kv_store_decode(
                    kk[t:t + 1].contiguous(), vv[t:t + 1].contiguous(),
                    k_idx[t:t + 1].contiguous(), lay['kc'], lay['vc'], lay['idxk'],
                    pos_rows[t:t + 1], int(self.kv_mode))
            if hasattr(self.ext, 'sparse_mqa_attn_batch'):
                self.ext.sparse_mqa_attn_batch(
                    q.contiguous(), lay['kc'], lay['vc'],
                    self._empty_f32, self._empty_f32, self._empty_u8,
                    attn_t, pos_rows, M, int(self.kv_mode))
            else:
                for t in range(M):
                    self.ext.sparse_mqa_attn_dyn(
                        q[t].contiguous(), lay['kc'], lay['vc'],
                        self._empty_f32, self._empty_f32, self._empty_u8,
                        attn_t[t], pos_rows[t:t + 1], int(self.kv_mode))
            return self._ver_linear(lay, 'mixer.o_proj.weight', attn_t)
        self._kv_store_chunk(lay, kk, vv, k_idx, int(pos0))
        scale = float((cfg.dsa_head_dim * cfg.dsa_n_heads) ** -0.5)
        for t in range(M):
            p = int(pos0) + t
            kv_len = p + 1
            if kv_len > int(cfg.dsa_topk):
                q_in = F.layer_norm(x_mix[t], (HIDDEN,),
                                    raw['mixer.indexer_q_input_norm.weight'],
                                    raw['mixer.indexer_q_input_norm.bias'], cfg.dsa_norm_eps)
                q_idx = F.linear(q_in, raw['mixer.indexer_wq_b.weight']).view(4, 128).contiguous()
                w_idx = (F.linear(x_mix[t], raw['mixer.indexer_weights_proj.weight']) * scale).contiguous()
                scores = self.sa_scores[:kv_len]
                self.ext.dsa_scores(q_idx.view(-1), w_idx, lay['idxk'], scores, kv_len, p)
                keep = self.sa_keep[:kv_len]
                self.ext.dsa_topk_mask(scores, keep, kv_len, int(cfg.dsa_topk))
            else:
                keep = self._empty_u8
            self.ext.sparse_mqa_attn(
                q[t].contiguous(), lay['kc'], lay['vc'],
                lay['ksc'] if lay['ksc'] is not None else self._empty_f32,
                lay['vsc'] if lay['vsc'] is not None else self._empty_f32,
                keep, attn_t[t], kv_len, int(self.kv_mode))
        return self._ver_linear(lay, 'mixer.o_proj.weight', attn_t)

    def _keep_tap_buf(self, *bufs):
        # CUDA graphs capture raw pointers to tap scratch buffers.  Never free an
        # old scratch buffer after growth: keep it alive for already-captured graphs.
        keep = getattr(self, '_dflash_tap_keepalive', None)
        if keep is None:
            keep = []; self._dflash_tap_keepalive = keep
        for b in bufs:
            if b is not None and all(b is not k for k in keep):
                keep.append(b)

    def ensure_taps_ring(self):
        ring = getattr(self, '_dflash_taps_ring', None)
        if ring is None or int(ring.shape[1]) != int(self.max_ctx):
            ring = torch.zeros((5, int(self.max_ctx), HIDDEN), dtype=torch.bfloat16, device=self.dev)
            self._dflash_taps_ring = ring
        return ring

    def _tap_readout_batch(self, streams: torch.Tensor) -> torch.Tensor:
        """Collapse wide residual streams through the final readout (raw; legacy helper)."""
        T = int(streams.shape[0])
        buf = getattr(self, '_dflash_tap_out', None)
        if buf is None or int(buf.shape[0]) < T:
            self._keep_tap_buf(buf)
            buf = torch.empty((max(T, 16), HIDDEN), dtype=torch.float32, device=self.dev)
            self._dflash_tap_out = buf
        out = buf[:T]
        self.ext.prefill_wide_read_batch(streams.contiguous(), self.readout_logit.reshape(-1).contiguous(),
                                         out, T, HIDDEN)
        return out

    def _tap_block_readout_batch(self, streams: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """DFlash block_readout tap: normalized input of the next block (or output head after layer 39)."""
        T = int(streams.shape[0])
        if layer_idx >= self.n_layers - 1:
            logit = self.readout_logit
            weight = self.final_norm
        else:
            nxt = self.layers[int(layer_idx) + 1]['raw']
            logit = nxt['attention_connection.reader.read_logit']
            weight = nxt['attention_norm.weight']
        buf = getattr(self, '_dflash_tap_out', None)
        nbuf = getattr(self, '_dflash_tap_norm', None)
        if buf is None or int(buf.shape[0]) < T:
            self._keep_tap_buf(buf)
            buf = torch.empty((max(T, 16), HIDDEN), dtype=torch.float32, device=self.dev)
            self._dflash_tap_out = buf
        if nbuf is None or int(nbuf.shape[0]) < T:
            self._keep_tap_buf(nbuf)
            nbuf = torch.empty((max(T, 16), HIDDEN), dtype=torch.float32, device=self.dev)
            self._dflash_tap_norm = nbuf
        wout = buf[:T]; nout = nbuf[:T]
        self.ext.prefill_wide_read_batch(streams.contiguous(), logit.reshape(-1).contiguous(),
                                         wout, T, HIDDEN)
        self.ext.prefill_rmsnorm_batch(wout, weight.reshape(-1).contiguous(), nout, T, HIDDEN,
                                       float(self.cfg.rms_norm_eps))
        return nout

    def _ver_ensure_graph_tables(self):
        if not getattr(self, '_moe_graph_tables_ready', False):
            self._init_moe_graph_tables()
        if getattr(self, '_ver_routes_all_dev', None) is None:
            n = len(self._moe_graph_layers)
            dev = self.dev
            self._ver_routes_all_dev = torch.zeros((n, 80), dtype=torch.int64, device=dev)
            self._ver_routes_all_pin = torch.zeros((n, 80), dtype=torch.int64).pin_memory()
            self._ver_routes_all_np = self._ver_routes_all_pin.numpy()
            self._ver_routes_evt = torch.cuda.Event()
            self._ver_desc_gpu = torch.zeros((80, 16), dtype=torch.int64, device=dev)
            self._ver_gate_x_pad = torch.zeros((8, HIDDEN), dtype=torch.float32, device=dev)
            self._ver_moe_zr = torch.empty((8, 768), dtype=torch.float32, device=dev)
            self._ver_g_rank = torch.zeros((80, 8), dtype=torch.int32, device=dev)
            self._ver_ngroups = torch.zeros(1, dtype=torch.int32, device=dev)

    def _ver_update_cache(self, M: int):
        off = self.offload
        if off is None:
            return
        cache = off.cache
        routes = self._ver_routes_all_np
        n = int(self._ver_routes_all_dev.shape[0])
        cols = M * 10
        E = int(cache.E)
        nrates = cache.nrates
        adaptive = bool(cache.adaptive and cache.decode_mode)
        enc = (np.arange(n, dtype=np.int64)[:, None] * E
               + routes[:n, :cols].astype(np.int64)).ravel()
        uenc = np.unique(enc)
        if uenc.size == 0:
            return
        ul = uenc // E
        ue = uenc % E
        rates_all = cache.rates_of_layer[ul, ue]
        slots = cache.owner_slot[ul, ue]
        hit = slots >= 0
        K = int(uenc.size); nhit = int(hit.sum()); nmiss = K - nhit
        st = cache.stats; rst = cache.rate_stats
        st['accesses'] += K; st['hits'] += nhit; st['misses'] += nmiss
        st['gpu_misses'] += nmiss
        for r in range(nrates):
            mr = rates_all == r
            cnt = int(mr.sum())
            if cnt:
                h = int((mr & hit).sum())
                rr = rst[r]
                rr['accesses'] += cnt; rr['hits'] += h; rr['misses'] += cnt - h
        if adaptive:
            cache.scores[ul, ue] += 1.0
            if nhit:
                for r in range(nrates):
                    m = hit & (rates_all == r)
                    if m.any():
                        np.add.at(cache.slot_score[r], slots[m], np.float32(1.0))
        off._cur_copy_slots = []
        any_copy = False
        if nmiss:
            bounds = np.searchsorted(uenc, np.arange(n + 1, dtype=np.int64) * E, side='left')
            min_admit = float(getattr(cache, 'min_admit_score', 0.0) or 0.0)
            margin = cache.admit_margin
            miss_layers = np.unique(ul[~hit])
            for li in miss_layers.tolist():
                a = int(bounds[li]); b = int(bounds[li + 1])
                l_ids = ue[a:b]; l_slots = slots[a:b]; l_hit = hit[a:b]
                l_rates = rates_all[a:b]
                used = [set() for _ in range(nrates)]
                if adaptive and l_hit.any():
                    for r_, s_ in zip(l_rates[l_hit].tolist(), l_slots[l_hit].tolist()):
                        used[r_].add(s_)
                for j in np.nonzero(~l_hit)[0].tolist():
                    eid = int(l_ids[j]); r = int(l_rates[j])
                    admitted = False
                    if adaptive:
                        ns = int(cache.n_slots[r])
                        can_swap = ns > len(used[r])
                        new = float(cache.scores[li, eid])
                        if can_swap and min_admit > 0.0 and (new - 1.0) < min_admit:
                            can_swap = False
                        if can_swap:
                            sv = cache.slot_score[r]
                            if used[r]:
                                tmp = sv.copy()
                                for u in used[r]:
                                    tmp[u] = 1e30
                                dst = int(np.argmin(tmp)); best = float(tmp[dst])
                            else:
                                dst = int(np.argmin(sv)); best = float(sv[dst])
                            if new > best + margin:
                                admitted = True
                                used[r].add(dst)
                                oldL = int(cache.slot_L[r][dst]); oldE = int(cache.slot_E[r][dst])
                                if oldL >= 0:
                                    cache.owner_slot[oldL, oldE] = -1
                                    cache.scores[oldL, oldE] = 0.0
                                    st['evicted'] += 1
                                cache.owner_slot[li, eid] = dst
                                cache.slot_L[r][dst] = li
                                cache.slot_E[r][dst] = eid
                                cache.slot_score[r][dst] = new
                                st['admitted'] += 1
                                g = cache.rate_geoms[r]
                                src = off._src_off(li, eid, 'w1')
                                cs = off.copy_stream.cuda_stream
                                off.source.copy_range_to_gpu(
                                    cache.cache, cache.gu_word_offset(r, dst) * 4, src,
                                    int(g['gu_bytes']) + int(g['dn_bytes']), cs)
                                off._cur_copy_slots.append((r, dst))
                                any_copy = True
                    if not admitted:
                        st['scratch_uses'] += 1
        st['hit_rate'] = st['hits'] / max(1, st['accesses'])
        cache._parity ^= (n & 1)
        if any_copy:
            ev = torch.cuda.Event()
            ev.record(off.copy_stream)
            slots_set = set(off._cur_copy_slots)
            off._cur_copy_slots = []
            if slots_set:
                off._pending_batches.append((ev, slots_set))
                off._pending_slots.update(slots_set)
                off._ver_copy_version += 1
            off._ver_copy_pending = True
        else:
            off._cur_copy_slots = []

    def _ver_moe(self, lay: dict, x_ffn: torch.Tensor, x_sc: torch.Tensor, M: int,
                 xrot_ffn=None, xrot_sc=None) -> torch.Tensor:
        if getattr(self, '_ver_use_gpu_moe', True) and self._offload_active and self._moe_full_graph_capable():
            cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps; dev = self.dev
            self._ver_moe_scratch(); self._ver_ensure_graph_tables()
            de = lay['dense'].get('ffn.routed_expert_down_proj.weight')
            xr_sc = xrot_sc if (de is not None and de['kind'] == 'welq') else None
            z_in = self._ver_linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc, xrot=xr_sc)
            mr = self._ver_mr_for(M)
            xp = x_sc if (M == mr and x_sc.is_contiguous()) else None
            if xp is None:
                pad = self._ver_gate_x_pad
                xp = pad[:mr]
                xp[:M].copy_(x_sc)
                if M < mr:
                    xp[M:].zero_()
            gate_w = raw['ffn.gate.weight']; biases = raw['ffn.router_biases']
            gl = self._ver_gate_logits
            self.ext.raw_gemv_mr(xp, gate_w, gl, 512, HIDDEN, mr)
            L = int(lay['L'])
            li = int(self._moe_graph_layer_index[L])
            ids_dev = self._ver_routes_all_dev[li, :M * 10].view(M, 10)
            wts_dev = self._ver_route_wts_dev
            self.ext.router_topk10_m(gl, biases, ids_dev, wts_dev,
                                     float(cfg.moe_routed_scale), M)
            n_exp = M * 10
            xrot_w1 = self._ver_xrot_w1[:M]
            self.ext.prewht_sign(z_in.contiguous(), self.signs[768], xrot_w1, M, 768, 256)
            ver_tbl = (self._ver_expert_tbl_dev
                       if (getattr(self, '_ver_t2_prefetch', False)
                           and getattr(self, '_ver_expert_tbl_dev', None) is not None)
                       else self._moe_expert_tbl_dev)
            self.ext.ver_moe_gather_desc(
                self._moe_rows_tpl_dev, ver_tbl, ids_dev,
                self._ver_desc_gpu, li, M,
                int(self._ver_xrot_w1_base),
                int(self._ver_moe_p1_base), int(self._ver_moe_h_base),
                int(self._ver_moe_x2_base), int(self._ver_moe_p2_base),
                int(self._ver_moe_y_base), int(self._ver_moe_p1_stride),
                int(self._ver_moe_p2_stride))
            desc_gpu = self._ver_desc_gpu
            clamp = float(cfg.squared_relu_tanh_clamp_scale)
            t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
            gridn = int(getattr(self, '_ver_gridn', 0) or 0) or 8
            if getattr(self, '_ver_group_moe', True):
                self.ext.ver_moe_make_groups(ids_dev, M, self._ver_g_rank, self._ver_ngroups)
                if (getattr(self, '_ver_t2_prefetch', False)
                        and getattr(self, '_ver_t2_scratch', None) is not None):
                    self.ext.ver_moe_t2_prefetch(
                        desc_gpu, self._ver_g_rank, self._ver_ngroups,
                        self._ver_t2_scratch, int(self._ver_t2_stride), 64)
                self._ver_group_row(lay, desc_gpu, self._ver_g_rank, self._ver_ngroups,
                                0, n_exp, 4096, 768, gridn, t7, t10)
                self.ext.nemo_lds64_w1_epi_batched_all(desc_gpu, n_exp, 4096, clamp)
                self.ext.prewht_batched_w2(desc_gpu, n_exp, self.signs[4096], 4096, 2048)
                self._ver_group_row(lay, desc_gpu, self._ver_g_rank, self._ver_ngroups,
                                8, n_exp, 768, 4096, gridn, t7, t10)
                self.ext.nemo_lds64_w2_epi_batched_all(desc_gpu, n_exp, 768)
            else:
                self._moe_row_batched_all(lay, desc_gpu, 0, n_exp, 4096, 768, gridn, t7, t10)
                self.ext.nemo_lds64_w1_epi_batched_all(desc_gpu, n_exp, 4096, clamp)
                self.ext.prewht_batched_w2(desc_gpu, n_exp, self.signs[4096], 4096, 2048)
                self._moe_row_batched_all(lay, desc_gpu, 8, n_exp, 768, 4096, gridn, t7, t10)
                self.ext.nemo_lds64_w2_epi_batched_all(desc_gpu, n_exp, 768)
            norm_w = lay.get('_moe_norm_w_flat')
            if norm_w is None:
                norm_w = raw['ffn.routed_expert_norm.weight'].reshape(-1).contiguous()
                lay['_moe_norm_w_flat'] = norm_w
            zr = self._ver_moe_zr
            self.ext.moe_reduce_rmsnorm_multi(desc_gpu, M, 10, 768, wts_dev,
                                              norm_w, zr, float(eps))
            u_routed = self._ver_linear(lay, 'ffn.routed_expert_up_proj.weight', zr[:M])
            sw1 = lay['dense'].get('ffn.shared_w1.weight')
            xr_ff = xrot_ffn if (sw1 is not None and sw1['kind'] == 'welq') else None
            hsh = self._ver_linear(lay, 'ffn.shared_w1.weight', x_ffn, xrot=xr_ff)
            self._pf_clamp_inplace(hsh, clamp)
            u_shared = self._ver_linear(lay, 'ffn.shared_w2.weight', hsh.contiguous())
            return u_routed + u_shared
        return self._ver_moe_host(lay, x_ffn, x_sc, M, xrot_ffn=xrot_ffn, xrot_sc=xrot_sc)

    def _ver_moe_host(self, lay: dict, x_ffn: torch.Tensor, x_sc: torch.Tensor, M: int,
                 xrot_ffn=None, xrot_sc=None) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps; dev = self.dev
        self._ver_moe_scratch()
        de = lay['dense'].get('ffn.routed_expert_down_proj.weight')
        xr_sc = xrot_sc if (de is not None and de['kind'] == 'welq') else None
        z_in = self._ver_linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc, xrot=xr_sc)
        gl = self._ver_gate_logits[:M]
        gate_w = raw['ffn.gate.weight']; biases = raw['ffn.router_biases']
        for t in range(M):
            self.ext.raw_gemv(x_sc[t].contiguous(), gate_w, gl[t], 512, HIDDEN)
        ids_dev = self._ver_route_ids_dev[:M]
        wts_dev = self._ver_route_wts_dev[:M]
        for t in range(M):
            self.ext.router_topk10(gl[t], biases, ids_dev[t], wts_dev[t],
                                   float(cfg.moe_routed_scale))
        self._ver_route_ids_pin[:M].copy_(ids_dev, non_blocking=True)
        self._ver_route_wts_pin[:M].copy_(wts_dev, non_blocking=True)
        self._ver_route_evt.record()
        self._ver_route_evt.synchronize()
        ids_np = self._ver_route_np_i[:M]
        wts_np = self._ver_route_np_w[:M]
        rt = getattr(self, '_ver_route_trace', None)
        if rt is not None:
            rt[int(lay['L']), :M].copy_(torch.from_numpy(ids_np.copy()))
        if '_ver_desc_t' not in lay:
            lay['_ver_desc_t'] = torch.zeros((80, 16), dtype=torch.int64).pin_memory()
            lay['_ver_desc_np'] = lay['_ver_desc_t'].numpy()
            lay['_ver_desc_dev'] = torch.zeros((80, 16), dtype=torch.int64, device=dev)
        arr = lay['_ver_desc_np']
        # prewht z_in (MR=M rows, <8 supported)
        xrot_w1 = self._ver_xrot_w1[:M]
        self.ext.prewht_sign(z_in.contiguous(), self.signs[768], xrot_w1, M, 768, 256)
        h_base = self._ver_moe_h_base; x2_base = self._ver_moe_x2_base; y_base = self._ver_moe_y_base
        p1_base = self._ver_moe_p1_base; p2_base = self._ver_moe_p2_base
        p1_stride = self._ver_moe_p1_stride; p2_stride = self._ver_moe_p2_stride
        uniq = sorted({int(e) for e in ids_np.reshape(-1).tolist()})
        tiered = bool(getattr(self.offload, 'tiered', False)
                      and getattr(getattr(self.offload, 'source', None), 'kind', None) == 'tiered')
        off_map = None; ptr_map = None
        if tiered:
            src = self.offload.source
            moe_li = int(self.offload.layer_to_moe[int(lay['L'])])
            base_full = int(self.offload.layout.layer_off_gu[moe_li])
            off_w1 = self.offload.scan['off_w1'][moe_li]
            t3buf = self.offload._t3_buf
            stride = int(self.offload._t3_stride)
            stream = torch.cuda.current_stream().cuda_stream
            ptr_map = {}; t3n = 0
            for eid in uniq:
                r = int(self.offload.rates_of_layer[moe_li, eid])
                g = self.offload.combos[r]
                t, gp, dp = src.expert_ptrs(moe_li, eid)
                if t == 2:
                    if t3n >= int(self.offload._t3_slots):
                        raise RuntimeError('Tier-3 verify staging overflow')
                    nb = int(g['gu_bytes']) + int(g['dn_bytes'])
                    dst_off = t3n * stride
                    src.copy_range_to_gpu(t3buf, dst_off, base_full + int(off_w1[eid]),
                                          nb, stream)
                    gp = int(t3buf.data_ptr()) + dst_off
                    dp = gp + int(g['gu_bytes'])
                    t3n += 1
                ptr_map[eid] = (int(gp), int(dp))
        else:
            off_map = {}
            for ck in range(0, len(uniq), 16):
                part = uniq[ck:ck + 16]
                ol, _prep = self.offload.prepare_decode_layer(lay['L'], part)
                for i, e in enumerate(part):
                    off_map[int(e)] = ol[i]
        base_cache = int(self.offload.cache_words.data_ptr())
        for t in range(M):
            for s in range(10):
                rank = t * 10 + s
                eid = int(ids_np[t, s])
                stt = self._ver_moe_stt(lay, eid)
                if tiered:
                    pv1_ptr, pv2_ptr = ptr_map[eid]
                else:
                    goff, doff = off_map[eid]
                    pv1_ptr = base_cache + int(goff) * 4
                    pv2_ptr = base_cache + int(doff) * 4
                row = arr[rank]
                row[0] = pv1_ptr
                row[1] = stt[8]
                row[2] = self._ver_xrot_w1_base + t * 768 * 4
                row[3] = p1_base + rank * p1_stride
                row[4] = stt[7]
                row[5] = stt[9]
                row[6] = h_base + rank * 16384
                row[7] = int(stt[1]) | (int(stt[2]) << 4) | (int(stt[23]) << 8) | (int(stt[5]) << 16)
                row[8] = pv2_ptr
                row[9] = stt[18]
                row[10] = x2_base + rank * 16384
                row[11] = p2_base + rank * p2_stride
                row[12] = stt[17]
                row[13] = stt[19]
                row[14] = y_base + rank * 3072
                row[15] = int(stt[11]) | (int(stt[12]) << 4) | (int(stt[24]) << 8) | (int(stt[15]) << 16)
        desc_dev = lay['_ver_desc_dev']
        desc_dev.copy_(lay['_ver_desc_t'], non_blocking=True)
        clamp = float(cfg.squared_relu_tanh_clamp_scale)
        t7 = self.tabs_direct[128]; t10 = self.tabs_direct[1024]
        gridn = int(getattr(self, '_ver_gridn', 0) or 0) or max(1, 64 // max(1, n_exp))
        desc_gpu = desc_dev
        self._moe_row_batched_all(lay, desc_gpu, 0, n_exp, 4096, 768, gridn, t7, t10)
        self.ext.nemo_lds64_w1_epi_batched_all(desc_gpu, n_exp, 4096, clamp)
        st0 = self._ver_moe_stt(lay, int(ids_np[0, 0]))
        self.ext.prewht_batched_w2(desc_gpu, n_exp, self.signs[4096], 4096, 2048)
        self._moe_row_batched_all(lay, desc_gpu, 8, n_exp, 768, 4096, gridn, t7, t10)
        self.ext.nemo_lds64_w2_epi_batched_all(desc_gpu, n_exp, 768)
        norm_w = lay.get('_moe_norm_w_flat')
        if norm_w is None:
            norm_w = raw['ffn.routed_expert_norm.weight'].reshape(-1).contiguous()
            lay['_moe_norm_w_flat'] = norm_w
        zr = torch.empty((M, 768), dtype=torch.float32, device=dev)
        self.ext.moe_reduce_rmsnorm_multi(desc_gpu, M, 10, 768, wts_dev.contiguous(),
                                          norm_w, zr, float(eps))
        u_routed = self._ver_linear(lay, 'ffn.routed_expert_up_proj.weight', zr)
        sw1 = lay['dense'].get('ffn.shared_w1.weight')
        xr_ff = xrot_ffn if (sw1 is not None and sw1['kind'] == 'welq') else None
        hsh = self._ver_linear(lay, 'ffn.shared_w1.weight', x_ffn, xrot=xr_ff)
        self._pf_clamp_inplace(hsh, clamp)
        u_shared = self._ver_linear(lay, 'ffn.shared_w2.weight', hsh.contiguous())
        return u_routed + u_shared

    def _verify_tokens_layers(self, M: int, pos0: int, streams, taps, taps_ring,
                              use_gpu_moe: bool, graph_mode: bool = False,
                              gd_bufs=None, io_map=None, pos_rows=None,
                              want_taps: bool = True):
        cfg = self.cfg; eps = cfg.rms_norm_eps; dev = self.dev
        T = M
        mr = self._ver_mr_for(M)
        tap_layers = {0: 0, 10: 1, 19: 2, 29: 3, 39: 4}
        x_mix = torch.empty((M, HIDDEN), dtype=torch.float32, device=dev)
        x_sc = torch.empty((M, HIDDEN), dtype=torch.float32, device=dev)
        x_ffn = torch.empty((M, HIDDEN), dtype=torch.float32, device=dev)
        pw_mix = torch.zeros((mr, HIDDEN), dtype=torch.float32, device=dev)
        pw_sc = torch.zeros((mr, HIDDEN), dtype=torch.float32, device=dev)
        pw_ffn = torch.zeros((mr, HIDDEN), dtype=torch.float32, device=dev)
        blk_h = choose_blk(HIDDEN)
        last_moe_L = int(self._moe_graph_layers[-1]) if use_gpu_moe else -1
        for lay in self.layers:
            L = int(lay['L']); spec = lay['spec']; raw = lay['raw']
            streams_pre = streams
            x_mix_l = x_mix
            if graph_mode and spec['mixer_type'] == 'gdp':
                x_mix_l = torch.empty((M, HIDDEN), dtype=torch.float32, device=dev)
            if spec['ffn_type'] == 'moe':
                self.ext.ver_wide_read_rmsnorm2_pw(
                    streams_pre, raw['attention_connection.reader.read_logit'],
                    raw['attention_norm.weight'], raw['ffn.shortcut_moe_reader.read_logit'],
                    raw['ffn.shortcut_moe_pre_norm.weight'], x_mix_l, x_sc,
                    self.signs[HIDDEN], pw_mix, pw_sc, M, HIDDEN, float(eps), int(blk_h))
            else:
                self.ext.ver_wide_read_rmsnorm_pw(
                    streams_pre, raw['attention_connection.reader.read_logit'],
                    raw['attention_norm.weight'], x_mix_l, self.signs[HIDDEN], pw_mix,
                    M, HIDDEN, float(eps), int(blk_h))
            dbg = (getattr(self, '_ver_dbg', None) if (not graph_mode and L == 4) else None)
            if dbg is not None:
                dbg['x_mix'] = x_mix_l[:].clone(); dbg['pw_mix'] = pw_mix[:T].clone()
                if x_sc is not None: dbg['x_sc'] = x_sc[:].clone(); dbg['pw_sc'] = pw_sc[:T].clone()
            if spec['mixer_type'] == 'gdp':
                if graph_mode:
                    u_mix = self._ver_gdp_mixer(
                        lay, x_mix_l, T, xrot_mix=pw_mix, io=io_map[L],
                        save=gd_bufs, clone_xi=False)
                else:
                    u_mix = self._ver_gdp_mixer(lay, x_mix_l, T, xrot_mix=pw_mix)
            else:
                u_mix = self._ver_sparse_mixer(
                    lay, x_mix_l, T, pos0, xrot_mix=pw_mix,
                    pos_rows=(pos_rows if graph_mode else None))
            if dbg is not None: dbg['u_mix'] = u_mix[:].clone()
            if spec['ffn_type'] == 'none':
                self._pf_wide_write_inplace(
                    streams_pre, u_mix, raw['attention_connection.writer.write_logit'],
                    raw['attention_connection.writer.retention_logit'],
                    cfg.wide_residual_max_forget)
            else:
                self.ext.ver_wide_write_read_norm_pw(
                    streams_pre, u_mix.contiguous(), raw['attention_connection.writer.write_logit'],
                    raw['attention_connection.writer.retention_logit'],
                    raw['ffn_connection.reader.read_logit'], raw['ffn_norm.weight'],
                    x_ffn, self.signs[HIDDEN], pw_ffn, M, HIDDEN,
                    float(cfg.wide_residual_max_forget), float(eps), int(blk_h))
                if dbg is not None:
                    dbg['streams_mid'] = streams_pre[:].clone(); dbg['x_ffn'] = x_ffn[:].clone()
                    dbg['pw_ffn'] = pw_ffn[:T].clone()
                if spec['ffn_type'] == 'dense':
                    e1 = lay['dense'].get('ffn.w1.weight')
                    xr = pw_ffn if (e1 is not None and e1['kind'] == 'welq') else None
                    h = self._ver_linear(lay, 'ffn.w1.weight', x_ffn, xrot=xr)
                    self._pf_clamp_inplace(h, float(cfg.squared_relu_tanh_clamp_scale))
                    u_ffn = self._ver_linear(lay, 'ffn.w2.weight', h.contiguous())
                else:
                    u_ffn = self._ver_moe(lay, x_ffn, x_sc, T, xrot_ffn=pw_ffn, xrot_sc=pw_sc)
                if dbg is not None: dbg['u_ffn'] = u_ffn[:].clone()
                self._pf_wide_write_inplace(
                    streams_pre, u_ffn, raw['ffn_connection.writer.write_logit'],
                    raw['ffn_connection.writer.retention_logit'],
                    cfg.wide_residual_max_forget)
                del u_ffn
            del u_mix
            if not graph_mode:
                tr = getattr(self, '_ver_trace_buf', None)
                if tr is not None:
                    tr[L].copy_(streams[:, 0, :])
            if want_taps and L in tap_layers:
                ti = tap_layers[L]
                tapv = self._tap_block_readout_batch(streams, L)
                if taps is taps_ring and taps_ring is not None:
                    taps_ring[ti, pos0:pos0 + M].copy_(tapv)
                else:
                    taps[ti].copy_(tapv)
            if (not graph_mode) and use_gpu_moe and L == last_moe_L and not getattr(self.offload, 'tiered', False):
                self._ver_routes_all_pin.copy_(self._ver_routes_all_dev, non_blocking=True)
                self._ver_routes_evt.record()
        if (not graph_mode) and use_gpu_moe and last_moe_L < 0 and not getattr(self.offload, 'tiered', False):
            self._ver_routes_all_pin.copy_(self._ver_routes_all_dev, non_blocking=True)
            self._ver_routes_evt.record()
        hidden_all = torch.empty((M, HIDDEN), dtype=torch.float32, device=dev)
        self.ext.ver_wide_read_rmsnorm(streams, self.readout_logit, self.final_norm,
                                       hidden_all, M, HIDDEN, float(eps))
        logits = self._ver_lmhead(hidden_all)
        return logits, hidden_all

    def _ver_graphs_ensure(self):
        gsets = getattr(self, '_ver_graphs', None)
        if gsets is None:
            gsets = {}; self._ver_graphs = gsets
        if gsets:
            return gsets
        if getattr(self, '_ver_graph_disabled', False):
            return None
        self._ensure_ver_t2_scratch()
        for lay in self.layers:
            if 'conv_state' in lay:
                self._ver_gdp_bufs(lay)
        if (getattr(self, '_dflash_tap_out', None) is None or
                int(self._dflash_tap_out.shape[0]) < 8):
            self._keep_tap_buf(getattr(self, '_dflash_tap_out', None),
                               getattr(self, '_dflash_tap_norm', None))
            self._dflash_tap_out = torch.empty((16, HIDDEN), dtype=torch.float32, device=self.dev)
            self._dflash_tap_norm = torch.empty((16, HIDDEN), dtype=torch.float32, device=self.dev)
        self._ver_graph_pool = torch.cuda.graph_pool_handle()
        inputs = {}
        ver_ms = tuple(int(x) for x in
                       os.environ.get('WELQ_VERIFY_MS', '4,8').split(',') if x.strip())
        if int(os.environ.get('WELQ_VERIFY_M2', '0') or 0):
            ver_ms = tuple(sorted(set(ver_ms) | {2}))
        for M in ver_ms:
            streams = torch.empty((M, 3, HIDDEN), dtype=torch.float32, device=self.dev)
            pos_rows = torch.empty((M,), dtype=torch.int32, device=self.dev)
            streams_pin = torch.empty((M, 3, HIDDEN), dtype=torch.float32).pin_memory()
            pos_pin = torch.empty((M,), dtype=torch.int32).pin_memory()
            inputs[M] = dict(streams=streams, pos_rows=pos_rows,
                             streams_pin=streams_pin, pos_pin=pos_pin)
            gset = {}
            for parity in (0, 1):
                io_map = {}
                for lay in self.layers:
                    if 'conv_state' not in lay:
                        continue
                    L = int(lay['L'])
                    c0, r0, c1, r1 = lay['_ver_gdp_bufs']
                    io_map[L] = (c0, r0, c1, r1) if parity == 0 else (c1, r1, c0, r0)
                taps_g = torch.empty((5, M, HIDDEN), dtype=torch.bfloat16, device=self.dev)
                gd_bufs = {}
                graph = torch.cuda.CUDAGraph()
                s = torch.cuda.Stream()
                cur = torch.cuda.current_stream()
                s.wait_stream(cur)
                try:
                    torch.cuda.synchronize()
                    with torch.cuda.stream(s):
                        with torch.cuda.graph(graph, pool=self._ver_graph_pool):
                            logits_g, hidden_g = self._verify_tokens_layers(
                                M, 0, streams, taps_g, None, True,
                                graph_mode=True, gd_bufs=gd_bufs, io_map=io_map,
                                pos_rows=pos_rows, want_taps=True)
                    cur.wait_stream(s)
                    torch.cuda.synchronize()
                except Exception:
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    for gl in list(gsets.values()):
                        for gg in gl.values():
                            try: gg['graph'].reset()
                            except Exception: pass
                    gsets.clear()
                    self._ver_graph_disabled = True
                    return None
                gset[parity] = dict(graph=graph, io=io_map, taps=taps_g,
                                    logits=logits_g, hidden=hidden_g, gd_bufs=gd_bufs)
            gsets[M] = gset
        self._ver_g_inputs = inputs
        return gsets

    def _ver_t3_check_and_stats(self, M: int):
        off = self.offload
        n_moe = len(self._moe_graph_layers)
        ids = self._ver_routes_all_np[:n_moe, :M * 10].astype(np.int64)
        row = np.arange(n_moe, dtype=np.int64)[:, None]
        tiers = self._tier_of_np[row, ids]
        counts = np.bincount(tiers.ravel(), minlength=3)
        ta = off.tier_access
        ta[0] += int(counts[0]); ta[1] += int(counts[1]); ta[2] += int(counts[2])
        st = off.cache.stats
        k = int(tiers.size)
        st['accesses'] += k; st['hits'] += int(counts[0])
        st['misses'] += int(counts[1] + counts[2])
        st['gpu_misses'] += int(counts[1]); st['scratch_uses'] += int(counts[2])
        st['hit_rate'] = st['hits'] / max(1, st['accesses'])
        return int(counts[2]) > 0

    def _verify_tokens_graph_call(self, inputs, pos0: int, capture_taps: bool,
                                  use_gpu_moe: bool):
        M = len(inputs)
        ver_ms = tuple(int(x) for x in
                       os.environ.get('WELQ_VERIFY_MS', '4,8').split(',') if x.strip())
        if int(os.environ.get('WELQ_VERIFY_M2', '0') or 0):
            ver_ms = tuple(sorted(set(ver_ms) | {2}))
        if M not in ver_ms or not use_gpu_moe:
            return None
        if int(self.kv_mode) not in (0, 3):
            return None
        if int(pos0) + M > int(self.cfg.dsa_topk):
            return None
        if os.environ.get('WELQ_VERIFY_GRAPH', '1') == '0':
            return None
        warm = self.__dict__.setdefault('_ver_g_warm', {})
        if not warm.get(M):
            warm[M] = True
            return None
        gsets = self._ver_graphs_ensure()
        if not gsets or M not in gsets:
            return None
        lay0 = None
        for lay in self.layers:
            if 'conv_state' in lay:
                lay0 = lay; break
        if lay0 is None:
            return None
        c0 = lay0['_ver_gdp_bufs'][0]
        parity = 0 if lay0['conv_state'] is c0 else 1
        g = gsets[M][parity]
        inp = self._ver_g_inputs[M]
        ids_t = torch.tensor(inputs, dtype=torch.long)
        vals = self.embed_cpu[ids_t].to(dtype=torch.float32)
        sp = inp['streams_pin']
        for si in range(3):
            sp[:M, si, :].copy_(vals)
        pp = inp['pos_pin']
        pp[:M].copy_(torch.arange(int(pos0), int(pos0) + M, dtype=torch.int32))
        inp['streams'].copy_(sp[:M], non_blocking=True)
        inp['pos_rows'].copy_(pp[:M], non_blocking=True)
        g['graph'].replay()
        want_taps = bool(capture_taps or getattr(self, 'capture_dflash_taps', False))
        tiered = bool(getattr(self.offload, 'tiered', False))
        has_t3 = bool(getattr(self, '_tier_has_t3', False))
        refit_on = (os.environ.get('WELQ_DYN_REFIT', '0') == '1'
                    and getattr(self, '_dyn_t1_slab', None) is not None)
        if tiered and (has_t3 or self._ver_tier_stats or refit_on):
            self._ver_routes_all_pin.copy_(self._ver_routes_all_dev, non_blocking=True)
            self._ver_routes_evt.record()
            if refit_on:
                self._ver_routes_pending = True
        if tiered and (has_t3 or self._ver_tier_stats):
            self._ver_routes_evt.synchronize()
            _is_t3 = self._ver_t3_check_and_stats(M)
            if has_t3 and _is_t3:
                # Tier-3 expert selected: replay exactly with host/tiered MoE path.
                emb = self.embed_cpu[ids_t].to(dtype=torch.float32, device=self.dev)
                streams = emb.view(M, 1, HIDDEN).expand(M, 3, HIDDEN).contiguous()
                taps_ring = getattr(self, '_dflash_taps_ring', None)
                if want_taps and taps_ring is None:
                    taps_ring = self.ensure_taps_ring()
                taps = taps_ring if (taps_ring is not None and pos0 + M <= int(taps_ring.shape[1])) else (
                    torch.empty((5, M, HIDDEN), dtype=torch.bfloat16, device=self.dev) if want_taps else None)
                old = getattr(self, '_ver_use_gpu_moe', True)
                self._ver_use_gpu_moe = False
                try:
                    logits, hidden_all = self._verify_tokens_layers(
                        M, pos0, streams, taps, taps_ring, False,
                        graph_mode=False, want_taps=want_taps)
                finally:
                    self._ver_use_gpu_moe = old
                self._ver_last_state = dict(pos0=pos0, inputs=list(inputs), M=M,
                                            taps=(taps[:, pos0:pos0 + M] if (taps is not None and taps is taps_ring) else taps),
                                            hidden=hidden_all)
                if taps is not None:
                    self.last_verify_taps = (taps_ring[:, pos0:pos0 + M, :]
                                             if taps is taps_ring else taps)
                    self.last_verify_hidden = hidden_all
                self._ver_pending_update = None
                return logits
        taps_ref = None
        if want_taps:
            taps_ring = getattr(self, '_dflash_taps_ring', None)
            if taps_ring is None:
                taps_ring = self.ensure_taps_ring()
            if pos0 + M <= int(taps_ring.shape[1]):
                taps_ring[:, pos0:pos0 + M, :].copy_(g['taps'][:, :M, :])
                taps_ref = taps_ring[:, pos0:pos0 + M, :]
            else:
                taps_ref = g['taps'][:, :M, :]
        for L, io in g['io'].items():
            lay = self.layers[L]
            in_c, in_r, out_c, out_r = io
            lay['conv_state'] = out_c; lay['recur_state'] = out_r
            lay['_ver_gdp_old'] = (in_c, in_r)
        self._ver_gdp_saved = g['gd_bufs']
        if use_gpu_moe and not tiered:
            self._ver_routes_all_pin.copy_(self._ver_routes_all_dev, non_blocking=True)
            self._ver_routes_evt.record()
        self._ver_last_state = dict(pos0=pos0, inputs=list(inputs), M=M,
                                    taps=taps_ref, hidden=g['hidden'])
        if taps_ref is not None:
            self.last_verify_taps = taps_ref
            self.last_verify_hidden = g['hidden']
        if use_gpu_moe and not tiered:
            if getattr(self, '_ver_defer_update', False):
                self._ver_pending_update = M
            else:
                self._ver_routes_evt.synchronize()
                self._ver_update_cache(M)
        elif tiered:
            self._ver_pending_update = None
        logits = g['logits'].clone()
        return logits

    def _ver_finish_cache_update(self):
        """Apply the deferred verify cache update (after routes D2H has completed)."""
        M = getattr(self, '_ver_pending_update', None)
        if M is None:
            return
        self._ver_pending_update = None
        if not self._offload_active or self.offload is None:
            return
        if hasattr(self, '_ver_routes_evt'):
            self._ver_routes_evt.synchronize()
        self._ver_update_cache(int(M))

    @torch.no_grad()
    def _verify_tokens_fast(self, inputs, pos0: int, return_all: bool = True, capture_taps: bool = False):
        inputs = [int(x) for x in inputs]
        M = len(inputs); pos0 = int(pos0)
        if M < 1 or M > 8:
            raise ValueError('verify fast supports 1..8 tokens')
        cfg = self.cfg; eps = cfg.rms_norm_eps; dev = self.dev
        self._ensure_lm_gpu()
        self._ver_moe_scratch()
        use_gpu_moe = bool(getattr(self, '_ver_use_gpu_moe', True) and self._offload_active
                           and self._moe_full_graph_capable())
        if getattr(self, '_ver_pending_update', None) is not None:
            self._ver_finish_cache_update()
        if use_gpu_moe:
            self._ver_ensure_graph_tables()
            self._ensure_moe_table_current()
        self._ver_gdp_saved = {}
        self._ver_last_state = None
        if self.offload is not None:
            self.offload.begin_decode_token()
        glog = self._verify_tokens_graph_call(inputs, pos0, capture_taps, use_gpu_moe)
        if glog is not None:
            return glog if return_all else glog[-1]
        emb = self.embed_cpu[torch.tensor(inputs, dtype=torch.long)].to(dev, dtype=torch.float32)
        streams = emb.view(M, 1, HIDDEN).expand(M, 3, HIDDEN).contiguous()
        want_taps = bool(capture_taps or getattr(self, 'capture_dflash_taps', False))
        taps_ring = getattr(self, '_dflash_taps_ring', None)
        if want_taps and taps_ring is None:
            taps_ring = self.ensure_taps_ring()
        taps = taps_ring if (taps_ring is not None and pos0 + M <= int(taps_ring.shape[1])) else None
        if want_taps and taps is None:
            taps = torch.empty((5, M, HIDDEN), dtype=torch.bfloat16, device=dev)
        logits, hidden_all = self._verify_tokens_layers(
            M, pos0, streams, taps, taps_ring, use_gpu_moe,
            graph_mode=False, want_taps=want_taps)
        if use_gpu_moe and not getattr(self.offload, 'tiered', False):
            if getattr(self, '_ver_defer_update', False):
                self._ver_pending_update = M
            else:
                self._ver_routes_evt.synchronize()
                self._ver_update_cache(M)
        self._ver_last_state = dict(pos0=pos0, inputs=list(inputs), M=M,
                                    taps=(taps[:, pos0:pos0 + M] if (taps is not None and taps is taps_ring) else taps),
                                    hidden=hidden_all)
        if taps is not None:
            if taps is taps_ring:
                self.last_verify_taps = taps_ring[:, pos0:pos0 + M, :]
            else:
                self.last_verify_taps = taps
            self.last_verify_hidden = hidden_all
        return logits if return_all else logits[-1]

    # ------------------------------------------------ exp153 M=2..8 verify helpers
    def snapshot_recurrent(self):
        return [(lay['L'], lay['conv_state'].clone(), lay['recur_state'].clone())
                for lay in self.layers if 'conv_state' in lay]

    def restore_recurrent(self, snap):
        for lay in self.layers:
            if 'conv_state' in lay:
                for L, cs, rs in snap:
                    if lay['L'] == L:
                        lay['conv_state'].copy_(cs); lay['recur_state'].copy_(rs)
                        break

    def verify_needs_snapshot(self, M: int) -> bool:
        """True when verify_tokens may take the legacy path without gdp replay state."""
        if os.environ.get('WELQ_VERIFY_LEGACY', '0') == '1':
            return True
        if int(self.kv_mode) != 0:
            return True
        if not (getattr(self, '_offload_active', False) and self.offload is not None):
            return True
        if not (1 <= int(M) <= 8):
            return True
        # Tier-3 replay keeps its own state snapshot path.
        return bool(getattr(self, '_tier_has_t3', False))

    @torch.no_grad()
    def verify_tokens(self, inputs, pos0, return_all=True, capture_taps=False):
        """Run M>=1 candidate tokens in one layer-major pass; returns [M,V] logits."""
        inputs = [int(x) for x in inputs]
        if (self._offload_active and self.offload is not None and self.kv_mode == 0
                and 1 <= len(inputs) <= 8 and os.environ.get('WELQ_VERIFY_LEGACY', '0') != '1'):
            return self._verify_tokens_fast(inputs, int(pos0), return_all=bool(return_all),
                                            capture_taps=bool(capture_taps))
        self.begin_prefill_state()
        self.offload_begin_prefill = True
        out = self._prefill_chunk_torch(inputs, int(pos0), compute_logits=True,
                                       return_all_logits=bool(return_all))
        if self.offload is not None:
            self.offload.cache.set_decode(True)
        self.offload_begin_prefill = False
        return out

    @torch.no_grad()
    def rollback_verify(self, inputs, pos0, P, snap):
        """Rollback verify state to P accepted tokens (fast GDP replay when available)."""
        P = int(P); inputs = [int(x) for x in inputs]
        st = getattr(self, '_ver_last_state', None)
        if st is not None and st.get('inputs') == inputs and int(st.get('pos0')) == int(pos0):
            if P == len(inputs):
                # verify already advanced the GDP conv/recurrent state through all M rows
                for lay in self.layers:
                    if 'conv_state' in lay:
                        lay.pop('_ver_gdp_old', None)
                self.pos = int(pos0) + P
                return
            for lay in self.layers:
                if 'conv_state' not in lay:
                    continue
                L = int(lay['L'])
                gd = self._ver_gdp_saved.get(L)
                if gd is None:
                    continue
                old = lay.pop('_ver_gdp_old', None)
                if old is None:
                    continue
                old_c, old_r = old
                if P == 0:
                    cur_c = lay['conv_state']; cur_r = lay['recur_state']
                    lay['conv_state'] = old_c; lay['recur_state'] = old_r
                    lay['_ver_conv_alt'] = cur_c; lay['_ver_recur_alt'] = cur_r
                else:
                    raw = lay['raw']; cfg = self.cfg
                    lb = cfg.gdp_decay_lower_bound if cfg.gdp_decay_lower_bound is not None else -1e30
                    tmp = torch.empty((P, DO), dtype=torch.float32, device=self.dev)
                    self.ext.gdp_step_fused_opt512_m_io(
                        gd['q'], gd['k'], gd['v'], gd['z'],
                        raw['mixer.decay_proj.weight'], raw['mixer.beta_proj.weight'],
                        gd['xi'], lay['w_conv'], old_c, lay['conv_state'],
                        raw['mixer.A_log'], raw['mixer.dt_bias'], raw['mixer.o_norm'],
                        old_r, lay['recur_state'], tmp,
                        float(cfg.rms_norm_eps), float(lb), HIDDEN, P)
                    lay['_ver_conv_alt'] = old_c; lay['_ver_recur_alt'] = old_r
            self.pos = int(pos0) + P
            return
        if P == len(inputs):
            self.pos = int(pos0) + P
            return
        self.restore_recurrent(snap)
        if P > 0:
            self.begin_prefill_state()
            self.offload_begin_prefill = True
            self._prefill_chunk_torch([int(x) for x in inputs[:P]], int(pos0), compute_logits=False)
            if self.offload is not None:
                self.offload.cache.set_decode(True)
            self.offload_begin_prefill = False
        self.pos = int(pos0) + P

    def prefill_layer_major(self, ids, capture_taps=False, image_embeds=None, image_token_id: int = 10):
        """Layer-major prefill updating KV/GDP caches; returns (last_logits, None)."""
        ids = [int(x) for x in ids]
        if len(ids) == 0:
            raise ValueError('empty prefill')
        if len(ids) > self.max_ctx:
            raise ValueError(f'prefill length {len(ids)} > max_ctx {self.max_ctx}')
        self._pf_next_bmax = 8 if len(ids) <= 512 else 16
        if os.environ.get('WELQ_PF_EMPTY_CACHE', '0') != '0':
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        seed_max = int(os.environ.get('WELQ_PF_SEED_MAX', '32768'))
        seed_cache = bool(getattr(self, '_pf_seed_cache', False)) and len(ids) <= seed_max
        if seed_cache:
            self._pf_counts_acc = None
            self._pf_wcounts_gpu = None
            self._pf_tok_w = None
            self._pf_collect_counts = True
            self._pf_seed_cur_sig = (len(ids), hash(tuple(ids)))
        try:
            if self._offload_active and self.offload is not None:
                # drain any in-flight async cache-fill copies before prefill reads
                # cache slots (prefill is never in the speculative timing window)
                try:
                    self.offload.wait_ver_copies()
                except Exception:
                    pass
            if self._offload_active and self.offload is not None and self.kv_mode in (0, 3):
                out = self._prefill_layer_major_fast(ids, capture_taps=bool(capture_taps),
                                                    image_embeds=image_embeds,
                                                    image_token_id=image_token_id)
            else:
                out = self.prefill_layer_major_legacy(ids)
            if seed_cache:
                try:
                    self._apply_prompt_cache_seed()
                except Exception:
                    pass
            try:
                self._maybe_expand_t1_short(len(ids))
            except Exception:
                pass
            return out
        finally:
            self._pf_collect_counts = False

    def _drop_dynamic_t1(self):
        """Release the optional short-prompt extra GPU T1 slab, restoring base placement."""
        slab = getattr(self, '_dyn_t1_slab', None)
        if slab is None:
            return
        ctx = getattr(self, '_tier_ctx', None)
        if ctx is None:
            self._dyn_t1_slab = None; self._dyn_t1_promoted = None
            return
        pl = ctx['placement']
        prom = getattr(self, '_dyn_t1_promoted', None) or []
        t1 = TIER_T1
        for li, e, bid, off, nb in prom:
            pl['tier_of'][li, e] = TIER_T2
            pl['t1_buf_id'][li, e] = -1
            pl['t1_byte_off'][li, e] = -1
        bufs = ctx.get('t1_bufs') or []
        if bufs and bufs[-1] is slab:
            bufs.pop()
            caps = pl.get('t1_caps')
            if caps:
                pl['t1_caps'] = caps[:-1]
        moved = int(sum(int(it[4]) for it in prom))
        pl['n_t1'] = int(pl['n_t1']) - len(prom)
        pl['n_t2'] = int(pl['n_t2']) + len(prom)
        pl['bytes_t1'] = int(pl['bytes_t1']) - moved
        pl['bytes_t2'] = int(pl['bytes_t2']) + moved
        self._tier_of_np = pl['tier_of']
        self._tier_placement = pl
        self._tier_has_t3 = bool(int(pl['n_t3']) > 0)
        src = self._source
        if src is not None and hasattr(src, 'set_t1_bufs'):
            src.set_t1_bufs(bufs)
        self._dyn_t1_slab = None
        self._dyn_t1_promoted = None
        self._dyn_t1_bytes = 0
        self._dyn_slot_caps = None
        self._dyn_refit_scores = None
        self._dyn_refit_calls = 0
        self._ver_routes_pending = False
        if getattr(self, '_moe_graph_tables_ready', False):
            self._refresh_tiered_expert_table()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        try:
            # Release the underlying CUDA storage immediately; a lingering
            # replay/view reference must not keep ~0.5 GiB alive across the
            # next prompt's prefill scratch allocation.
            slab.untyped_storage().resize_(0)
        except Exception:
            pass
        del slab
        try:
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        if self.verbose:
            print(f"[nemochonk.tiered] dropped dynamic slab; reserved={torch.cuda.memory_reserved()/2**30:.3f}GiB "
                  f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GiB", flush=True)

    def _maybe_expand_t1_short(self, prompt_len: int):
        """After short-prompt prefill, use spare VRAM as an extra global T1 slab.

        Promoted experts are copied from the pinned T2 arena into the new slab;
        their original T2 copies stay intact, so the slab can be released on the
        next reset_state() with zero host copies."""
        if prompt_len > int(os.environ.get('WELQ_DYN_T1_MAX_PROMPT', '512')):
            return
        budget_gib = float(os.environ.get('WELQ_DYN_T1_BUDGET_GIB', '0') or 0.0)
        if budget_gib <= 0.0:
            return
        ctx = getattr(self, '_tier_ctx', None)
        src = self._source
        if ctx is None or src is None or getattr(src, 'kind', None) != 'tiered':
            return
        if getattr(self, '_dyn_t1_slab', None) is not None:
            self._drop_dynamic_t1()
        pl = ctx['placement']
        comp = getattr(self, '_pf_last_comp', None)
        if comp is None:
            comp = np.asarray(ctx.get('freq'), dtype=np.float32)
        comp = np.asarray(comp, dtype=np.float64).reshape(-1)
        pb = np.asarray(pl['pair_bytes'], dtype=np.int64).reshape(-1)
        tiers = pl['tier_of'].reshape(-1)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        cur_res = int(torch.cuda.memory_reserved())
        budget = int(budget_gib * 2**30)
        safety = int(float(os.environ.get('WELQ_DYN_T1_SAFETY_MB', '32')) * 1024 * 1024)
        extra = budget - cur_res - safety
        free_b = -1
        try:
            free_b, _tot_b = torch.cuda.mem_get_info()
            extra = min(extra, int(free_b) - safety - 16 * 1024 * 1024)
        except Exception:
            pass
        if extra < 64 * 1024 * 1024:
            if self.verbose:
                print(f"[nemochonk.tiered] dyn skip extra={extra/2**20:.1f}MiB "
                      f"reserved={cur_res/2**30:.3f}GiB free={free_b/2**30:.3f}GiB "
                      f"budget={budget/2**30:.3f}GiB", flush=True)
            return
        order = np.argsort(-comp)
        sel = []; used = 0
        for fi in order.tolist():
            if int(tiers[fi]) != TIER_T2:
                continue
            sz = int(pb[fi])
            need = ((sz + 15) // 16) * 16
            if used + need <= extra:
                sel.append((int(fi), int(used), sz))
                used += need
        if not sel:
            return
        slab = torch.empty(int(used), dtype=torch.uint8, device=self.dev)
        t2 = ctx.get('t2_arena')
        if t2 is None:
            return
        E = int(pl['tier_of'].shape[1])
        st = torch.cuda.current_stream().cuda_stream
        bid = len(ctx['t1_bufs'])
        prom = []; moved = 0
        for fi, off, sz in sel:
            li, e = divmod(fi, E)
            src_off = int(pl['t2_pair_off'][li, e])
            if src_off < 0:
                continue
            t2.copy_h2d(slab, off, src_off, sz, st)
            pl['tier_of'][li, e] = TIER_T1
            pl['t1_buf_id'][li, e] = bid
            pl['t1_byte_off'][li, e] = off
            prom.append((li, e, bid, off, int(sz)))
            moved += int(sz)
        if not prom:
            del slab
            return
        torch.cuda.current_stream().synchronize()
        ctx['t1_bufs'].append(slab)
        pl.setdefault('t1_caps', []).append(int(used))
        pl['n_t1'] = int(pl['n_t1']) + len(prom)
        pl['n_t2'] = int(pl['n_t2']) - len(prom)
        pl['bytes_t1'] = int(pl['bytes_t1']) + moved
        pl['bytes_t2'] = int(pl['bytes_t2']) - moved
        self._dyn_t1_slab = slab
        self._dyn_t1_promoted = prom
        self._dyn_t1_bytes = moved
        self._dyn_slot_caps = [int(t[4]) for t in prom]
        self._dyn_refit_scores = None
        self._dyn_refit_calls = 0
        src.set_t1_bufs(ctx['t1_bufs'])
        self._tier_of_np = pl['tier_of']
        self._tier_placement = pl
        self._tier_has_t3 = bool(int(pl['n_t3']) > 0)
        if getattr(self, '_moe_graph_tables_ready', False):
            self._refresh_tiered_expert_table()
        if self.verbose:
            print(f"[nemochonk.tiered] dynamic T1 +{len(prom)}exp/{moved/2**30:.3f}GiB "
                  f"total={pl['bytes_t1']/2**30:.3f}GiB", flush=True)

    def dyn_refit_observe(self, M: int):
        """Refit the dynamic T1 slab from actual verify routes (T2 copies persist)."""
        if os.environ.get('WELQ_DYN_REFIT', '0') != '1':
            return 0
        if not getattr(self, '_ver_routes_pending', False):
            return 0
        self._ver_routes_pending = False
        slab = getattr(self, '_dyn_t1_slab', None)
        prom = getattr(self, '_dyn_t1_promoted', None)
        caps = getattr(self, '_dyn_slot_caps', None)
        ctx = getattr(self, '_tier_ctx', None)
        pl = getattr(self, '_tier_placement', None)
        if slab is None or not prom or not caps or ctx is None or pl is None:
            return 0
        t2 = ctx.get('t2_arena')
        src = self._source
        if t2 is None or src is None or getattr(src, 'kind', None) != 'tiered':
            return 0
        try:
            if not self._ver_routes_evt.query():
                self._ver_routes_evt.synchronize()
        except Exception:
            return 0
        n_moe = len(self._moe_graph_layers); E = int(N_EXPERTS)
        cols = int(M) * 10
        routes = self._ver_routes_all_np[:n_moe, :cols]
        if routes.size == 0:
            return 0
        scores = getattr(self, '_dyn_refit_scores', None)
        if scores is None or scores.shape != (n_moe, E):
            scores = np.zeros((n_moe, E), dtype=np.float32)
        decay = float(os.environ.get('WELQ_DYN_REFIT_DECAY', '0.7') or 0.7)
        scores *= decay
        flat = (np.arange(n_moe, dtype=np.int64)[:, None] * E
                + routes.astype(np.int64)).ravel()
        u = np.unique(flat)
        sf = scores.reshape(-1)
        sf[u] += 1.0
        self._dyn_refit_scores = scores
        self._dyn_refit_calls = int(getattr(self, '_dyn_refit_calls', 0)) + 1
        every = int(os.environ.get('WELQ_DYN_REFIT_EVERY', '1') or 1)
        if self._dyn_refit_calls != 1 and (self._dyn_refit_calls % every) != 0:
            return 0
        pair_off = pl['t2_pair_off']
        cand_flat = np.flatnonzero(pair_off.reshape(-1) >= 0)
        if cand_flat.size == 0:
            return 0
        comp = getattr(self, '_pf_last_comp', None)
        if comp is not None and tuple(comp.shape) == (n_moe, E):
            cv = np.asarray(comp, dtype=np.float32).reshape(-1).copy()
            cm = float(cv.max())
            if cm > 0.0:
                cv /= cm
        else:
            cv = np.zeros(n_moe * E, dtype=np.float32)
        vals = sf + 0.05 * cv
        curr = [(int(it[0]), int(it[1])) for it in prom]
        curr_idx = {k: i for i, k in enumerate(curr)}
        nslots = len(caps)
        order = cand_flat[np.lexsort((cand_flat, -vals[cand_flat]))]
        free_slots = sorted(range(nslots), key=lambda i: int(caps[i]))
        assigned = [None] * nslots
        used_slot = [False] * nslots
        assigned_keys = set()
        rates = self.scan['rates_of_layer']
        combos = self.scan['combos']
        nassigned = 0
        for scal in order.tolist():
            li, e = divmod(int(scal), E)
            key = (li, e)
            if key in assigned_keys:
                continue
            r = int(rates[li, e]); g = combos[r]
            nb = int(g['gu_bytes']) + int(g['dn_bytes'])
            pick = -1
            ci = curr_idx.get(key)
            if ci is not None and not used_slot[ci] and int(caps[ci]) >= nb:
                pick = ci
            else:
                for i in free_slots:
                    if not used_slot[i] and int(caps[i]) >= nb:
                        pick = i; break
            if pick < 0:
                continue
            assigned[pick] = key; used_slot[pick] = True
            assigned_keys.add(key); nassigned += 1
            if nassigned == nslots:
                break
        if nassigned == 0:
            return 0
        # keep any slot that could not be matched (should be rare)
        for i in range(nslots):
            if assigned[i] is None:
                assigned[i] = curr[i]
        changed = []
        for i in range(nslots):
            if assigned[i] != curr[i]:
                changed.append(i)
        max_swap = int(os.environ.get('WELQ_DYN_REFIT_MAX_SWAP', '0') or 0)
        if max_swap > 0 and len(changed) > max_swap:
            # only commit the highest-value swaps (keep slot assignment for others)
            rank_sw = sorted(changed,
                             key=lambda i: -float(vals[assigned[i][0] * E + assigned[i][1]]))
            keep = set(rank_sw[:max_swap])
            for i in changed:
                if i not in keep:
                    assigned[i] = curr[i]
            changed = [i for i in changed if i in keep]
        if not changed:
            return 0
        tier = pl['tier_of']; t1_bid = pl['t1_buf_id']; t1_off = pl['t1_byte_off']
        delta_b = 0
        stream = torch.cuda.current_stream().cuda_stream
        changed_keys = set()
        # demote all replaced occupants first
        for i in changed:
            oli, oe = curr[i]
            changed_keys.add((oli, oe))
            if tier[oli, oe] == TIER_T1:
                tier[oli, oe] = TIER_T2
                t1_bid[oli, oe] = -1
                t1_off[oli, oe] = -1
        for i in changed:
            nli, ne = assigned[i]
            changed_keys.add((nli, ne))
            r_new = int(rates[nli, ne]); g_new = combos[r_new]
            nb = int(g_new['gu_bytes']) + int(g_new['dn_bytes'])
            cap = int(caps[i])
            if nb > cap:
                # rollback this slot to its old occupant (cannot happen with assignment check)
                continue
            off = int(prom[i][3]); bid = int(prom[i][2])
            src_off = int(pair_off[nli, ne])
            t2.copy_h2d(slab, off, src_off, nb, stream)
            old_nb = int(prom[i][4])
            delta_b += nb - old_nb
            tier[nli, ne] = TIER_T1
            t1_bid[nli, ne] = bid
            t1_off[nli, ne] = off
            prom[i] = (nli, ne, bid, off, nb)
        # table entries for changed experts
        flag = -(1 << 63)
        has_ver = getattr(self, '_ver_expert_tbl_np', None) is not None
        for (li, e) in changed_keys:
            t, gp, dp = src.expert_ptrs(li, e)
            gpi, dpi = int(gp), int(dp)
            self._tier_expert_tbl_np[li, e, 0] = gpi
            self._tier_expert_tbl_np[li, e, 1] = dpi
            self._moe_expert_tbl_np[li, e, 0] = gpi
            self._moe_expert_tbl_np[li, e, 1] = dpi
            if has_ver:
                vg, vd = gpi, dpi
                if int(t) == TIER_T2:
                    vg += flag; vd += flag
                self._ver_expert_tbl_np[li, e, 0] = vg
                self._ver_expert_tbl_np[li, e, 1] = vd
        pl['bytes_t1'] = int(pl['bytes_t1']) + delta_b
        pl['bytes_t2'] = int(pl['bytes_t2']) - delta_b
        self._dyn_t1_promoted = prom
        self._dyn_t1_bytes = int(sum(int(it[4]) for it in prom))
        self._tier_placement = pl
        self._tier_of_np = tier
        if getattr(self, '_moe_graph_tables_ready', False):
            self._moe_expert_tbl_dev.copy_(self._moe_expert_tbl_cpu, non_blocking=True)
            if has_ver:
                self._ver_expert_tbl_dev.copy_(self._ver_expert_tbl_cpu, non_blocking=True)
        if self.verbose:
            print(f"[nemochonk.tiered] dyn refit swaps={len(changed)} "
                  f"dyn_bytes={self._dyn_t1_bytes/2**30:.3f}GiB", flush=True)
        return int(len(changed))

    def _apply_prompt_cache_seed_tiered(self, C):
        """Prompt-adaptive same-size T1 reseeding for the flat tiered store.

        Each rate class has a fixed number of GPU slots (sized by model byte
        share at load).  We pick the top prompt experts within every class and
        swap them with any selected T2 experts of the same class, exchanging
        their GPU and T2 byte ranges.  No layout changes/fragmentation occur."""
        off = self.offload
        ctx = getattr(self, '_tier_ctx', None)
        if off is None or ctx is None:
            return
        pl = ctx['placement']
        tier = pl['tier_of']
        E = int(tier.shape[1]); L = int(tier.shape[0])
        moe_Ls = self.scan['moe_Ls']
        scores = np.zeros((L, E), dtype=np.float64)
        for li, Ly in enumerate(moe_Ls):
            if int(Ly) < C.shape[0]:
                scores[li] = C[int(Ly)]
        if float(scores.max()) <= 0.0:
            return
        tokens = float(scores.sum()) / max(1.0, 10.0 * L)
        env_alpha = os.environ.get('WELQ_PF_PRIOR_ALPHA')
        # Short prompts have sparse but highly relevant router counts; the old
        # 24/tokens cap let the calibration prior swamp them (g=0.75 at ~16 tok).
        g = float(env_alpha) if env_alpha is not None else min(0.75, 0.25 / max(tokens, 1.0))
        pC = scores / max(float(scores.sum()), 1e-30)
        freq = np.asarray(ctx.get('freq', np.ones((L, E))), dtype=np.float64)
        pF = freq / max(float(freq.sum()), 1e-30)
        comp = (1.0 - g) * pC + g * pF
        self._pf_last_comp = comp.reshape(L, E).copy()
        rates = self.scan['rates_of_layer']
        nrates = len(self.scan['combos'])
        # Only same-class swaps keep offsets/sizes fixed.
        inc_list = []
        for r in range(nrates):
            old_rows, old_cols = np.nonzero((rates == r) & (tier == TIER_T1))
            if old_rows.size == 0:
                continue
            nslots = int(old_rows.size)
            cand_rows, cand_cols = np.nonzero((rates == r) & (tier != TIER_T3))
            if cand_rows.size == 0:
                continue
            c_vals = comp[cand_rows, cand_cols]
            c_res = (tier[cand_rows, cand_cols] == TIER_T1).astype(np.int8)
            order = np.lexsort((cand_cols, cand_rows, -c_res, -c_vals))[:min(nslots, cand_rows.size)]
            sel_rows = cand_rows[order]; sel_cols = cand_cols[order]
            # Current T1 slots for this class, keyed by expert slot order.
            res = {}
            for li, eid in zip(old_rows.tolist(), old_cols.tolist()):
                res[li * E + eid] = (int(pl['t1_buf_id'][li, eid]), int(pl['t1_byte_off'][li, eid]))
            used = set()
            incoming = []
            for li, eid in zip(sel_rows.tolist(), sel_cols.tolist()):
                key = li * E + eid
                if key in res:
                    used.add(key)
                else:
                    incoming.append((li, eid))
            free_slots = []
            for li, eid in zip(old_rows.tolist(), old_cols.tolist()):
                key = li * E + eid
                if key not in used:
                    free_slots.append((li, eid, res[key][0], res[key][1]))
            if not incoming:
                continue
            for (old_li, old_eid, bid, off), (new_li, new_eid) in zip(free_slots, incoming):
                new_t2off = int(pl['t2_pair_off'][new_li, new_eid])
                if new_t2off < 0:
                    continue
                g_r = self.scan['combos'][int(rates[old_li, old_eid])]
                nb = int(g_r['gu_bytes']) + int(g_r['dn_bytes'])
                inc_list.append(dict(old_li=old_li, old_eid=old_eid, bid=bid, off=off,
                                     new_li=new_li, new_eid=new_eid, t2off=new_t2off, nb=nb))
        if not inc_list:
            self._tier_of_np = tier
            return
        bufs = ctx['t1_bufs']
        t2 = ctx.get('t2_arena')
        if t2 is None:
            return
        torch.cuda.current_stream().synchronize()
        stream = torch.cuda.current_stream().cuda_stream
        chunk_cap = 128 * 1024 * 1024
        tmp = PinnedArena(chunk_cap)
        try:
            pos = 0
            while pos < len(inc_list):
                chunk = []
                buf_b = 0
                while pos < len(inc_list):
                    it = inc_list[pos]
                    nb_a = (it['nb'] + 15) & ~15
                    if chunk and buf_b + nb_a > chunk_cap:
                        break
                    it2 = dict(it); it2['tmp_off'] = buf_b
                    chunk.append(it2); buf_b += nb_a; pos += 1
                # 1) old T1 slot -> pinned staging
                for it in chunk:
                    tmp.copy_d2h(bufs[it['bid']], it['off'], it['tmp_off'], it['nb'], stream)
                torch.cuda.current_stream().synchronize()
                # 2) incoming T2 expert -> GPU slot
                for it in chunk:
                    t2.copy_h2d(bufs[it['bid']], it['off'], it['t2off'], it['nb'], stream)
                torch.cuda.current_stream().synchronize()
                # 3) old T1 bytes -> vacated T2 slot + update placement
                for it in chunk:
                    np.copyto(t2.np[it['t2off']:it['t2off'] + it['nb']],
                              tmp.np[it['tmp_off']:it['tmp_off'] + it['nb']])
                    ol, oe = it['old_li'], it['old_eid']
                    nl, ne = it['new_li'], it['new_eid']
                    tier[ol, oe] = TIER_T2
                    pl['t2_pair_off'][ol, oe] = it['t2off']
                    pl['t1_buf_id'][ol, oe] = -1
                    pl['t1_byte_off'][ol, oe] = -1
                    tier[nl, ne] = TIER_T1
                    pl['t2_pair_off'][nl, ne] = -1
                    pl['t1_buf_id'][nl, ne] = it['bid']
                    pl['t1_byte_off'][nl, ne] = it['off']
        finally:
            try: tmp.free()
            except Exception: pass
        src = self._source
        if src is not None:
            src.tier_of = tier
            src.t1_buf_id = pl['t1_buf_id']
            src.t1_off = pl['t1_byte_off']
            src.t2_off = pl['t2_pair_off']
        self._tier_placement = pl
        self._tier_of_np = tier
        self._tier_has_t3 = bool(int(pl['n_t3']) > 0)
        if getattr(self, '_moe_graph_tables_ready', False):
            self._refresh_tiered_expert_table()
        if self.verbose:
            print(f"[nemochonk.tiered] prompt reseed swaps={len(inc_list)} prior={g:.3f}", flush=True)

    def _apply_prompt_cache_seed(self):
        """Seed the hot expert cache from this prefill's per-layer expert counts.

        The prompt's own router histogram predicts the decode working set far
        better than the static rank seed (38% -> 73-93% hit on the first decode
        rounds), so move the resident set to the top prompt experts per rate.
        Only changed slots are copied from the host arena."""
        C = getattr(self, '_pf_counts_acc', None)
        if C is None or self.offload is None or not self._offload_active:
            return
        if getattr(self.offload, 'tiered', False):
            W = getattr(self, '_pf_wcounts_gpu', None)
            if W is not None:
                try:
                    C = W.cpu().numpy()
                except Exception:
                    pass
            self._apply_prompt_cache_seed_tiered(C)
            return
        off = self.offload; cache = off.cache
        if hasattr(off, 'wait_ver_copies'):
            off.wait_ver_copies()
        sig = getattr(self, '_pf_seed_cur_sig', None)
        gen = int(getattr(cache, 'reset_generation', 0))
        if (sig is not None and getattr(self, '_pf_seed_last_sig', None) == sig
                and getattr(self, '_pf_seed_gen', None) == gen):
            return  # same prompt already seeded; keep adaptive decode state
        Lm = int(cache.L); E = int(cache.E)
        scores = np.zeros((Lm, E), dtype=np.float32)
        for li, L in enumerate(self.scan['moe_Ls']):
            if int(L) < C.shape[0]:
                scores[li] = C[int(L)]
        if float(scores.max()) <= 0.0:
            return
        rates = cache.rates_of_layer
        old_owner = cache.owner_slot.copy()
        new_owner = np.full((Lm, E), -1, dtype=np.int32)
        changed = []
        for r in range(int(cache.nrates)):
            ns = int(cache.n_slots[r])
            if ns <= 0:
                continue
            idx = np.flatnonzero(rates.reshape(-1) == r)
            if idx.size == 0:
                continue
            vals = scores.reshape(-1)[idx]
            cur = old_owner.reshape(-1)[idx] >= 0
            nsel = min(ns, idx.size)
            order = np.lexsort((idx, ~cur, -vals))[:nsel]
            sel = idx[order]
            # Keep selected experts already resident in their existing slot if possible.
            free = []
            used = np.zeros(ns, dtype=bool)
            for fi in sel.tolist():
                li, e = fi // E, fi % E
                s = int(old_owner[li, e])
                if 0 <= s < ns and not used[s]:
                    new_owner[li, e] = s; used[s] = True
                else:
                    free.append((li, e))
            free_slots = [s for s in range(ns) if not used[s]]
            for (li, e), s in zip(free, free_slots):
                new_owner[li, e] = s
                g = off.combos[r]
                src_u = off._src_off(li, e, 'w1')
                src_d = off._src_off(li, e, 'w2')
                dst_u = cache.gu_word_offset(r, s) * 4
                dst_d = cache.dn_word_offset(r, s) * 4
                changed.append((dst_u, src_u, int(g['gu_bytes'])))
                changed.append((dst_d, src_d, int(g['dn_bytes'])))
        if not changed:
            return
        torch.cuda.synchronize()
        st = torch.cuda.current_stream().cuda_stream
        for dst, src, nb in changed:
            off.source.copy_range_to_gpu(cache.cache, dst, src, nb, st)
        torch.cuda.current_stream().synchronize()
        # Install the new owner/slot mapping and seed adaptive scores from the
        # prompt's own router histogram (high-count prompt experts resist early eviction).
        cache.owner_slot[:, :] = new_owner
        for r in range(int(cache.nrates)):
            cache.slot_L[r].fill(-1); cache.slot_E[r].fill(-1)
            cache.slot_score[r].fill(1.0)
        alpha = float(getattr(self, '_pf_seed_alpha', 1.0))
        if alpha > 0.0:
            mx = float(scores.max()) or 1.0
            cache.scores[:, :] = 1.0 + alpha * (scores / mx).astype(np.float32)
        else:
            cache.scores.fill(1.0)
        for r in range(int(cache.nrates)):
            ns = int(cache.n_slots[r])
            if ns <= 0:
                continue
            m = (rates == r) & (new_owner >= 0)
            ls, es = np.nonzero(m)
            if ls.size:
                sl = new_owner[ls, es]
                cache.slot_L[r][sl] = ls
                cache.slot_E[r][sl] = es
                if alpha > 0.0:
                    cache.slot_score[r][sl] = cache.scores[ls, es]
        self._rebuild_moe_expert_table(copy_to_gpu=True, blocking=True)
        self._moe_tbl_sig = self._moe_cache_sig()
        if sig is not None:
            self._pf_seed_last_sig = sig
            self._pf_seed_gen = gen

    def prefill_layer_major_legacy(self, ids, capture_taps=False):
        """Exact chunked FP32 prefill reference path; returns (last_logits, None)."""
        ids = [int(x) for x in ids]
        if len(ids) == 0:
            raise ValueError('empty prefill')
        if len(ids) > self.max_ctx:
            raise ValueError(f'prefill length {len(ids)} > max_ctx {self.max_ctx}')
        t0 = time.time()
        self.reset_state()
        self.begin_prefill_state()
        cs = max(1, int(self.prefill_chunk_size))
        pos = 0
        logits = None
        while pos < len(ids):
            chunk = ids[pos:pos + cs]
            is_last = (pos + len(chunk) >= len(ids))
            logits = self._prefill_chunk_torch(chunk, pos, compute_logits=is_last)
            pos += len(chunk)
            if self.verbose:
                print(f'[nemochonk.prefill] {pos}/{len(ids)} tokens wall {time.time()-t0:.1f}s', flush=True)
        self.pos = len(ids)
        self.last_prefill_s = time.time() - t0
        return logits, None

    # ------------------------------------------------------------------ public
    def pre_step(self, token_id: int):
        self._pending_tok = int(token_id)
        self._tok_buf.fill_(int(token_id))

    @torch.no_grad()
    def step(self, token_id, use_graph=None):
        if use_graph is None:
            use_graph = bool(self.captured)
        if use_graph and self.graph is not None:
            self.pre_step(int(token_id))
            self.graph.replay()
            return self
        self._forward_token(int(token_id), compute_logits=True)
        return self

    def _can_step_graph_device(self):
        off = getattr(self, 'offload', None)
        tiered_ok = (off is None or (getattr(off, 'tiered', False)
                                     and not getattr(self, '_tier_has_t3', False)))
        return (bool(getattr(self, '_moe_full_graph', False))
                and self.graph is not None
                and self.graph is getattr(self, '_graph_bundle', None)
                and bool(tiered_ok))

    def _ensure_embed_pin_bf16(self):
        t = getattr(self, '_embed_pin_bf16', None)
        if t is None:
            t = torch.empty_like(self.embed_cpu, memory_format=torch.contiguous_format).pin_memory()
            t.copy_(self.embed_cpu)
            self._embed_pin_bf16 = t
        return t

    def step_graph_device_pos(self, tok_gpu, pos_here):
        """Replay full-MoE decode graph for one step with GPU-resident token + host-known pos."""
        from welq.engine.nemochonk_prefill16 import get_prefill16_ext
        embp = self._ensure_embed_pin_bf16()
        ext16 = get_prefill16_ext()
        ext16.gather_embed_pin_pos(embp.data_ptr(), tok_gpu.reshape(1), self._g_emb,
                                   self._pos_buf, int(pos_here))
        b = self._graph_bundle
        long_dsa = (int(pos_here) + 1) > int(self.cfg.dsa_topk)
        g = b.layers_long if (long_dsa and b.layers_long is not None) else b.layers_short
        g.replay()
        b.final_graph.replay()
        self._graph_argmax_valid = True

    @torch.no_grad()
    def step_token_device(self, token_gpu, use_graph=None):
        """Advance one decode step using a GPU-resident token id (no .item() sync on graph path)."""
        if use_graph is None:
            use_graph = bool(self.captured)
        if use_graph and self.graph is not None and self._can_step_graph_device():
            pos_here = int(self.pos)
            self._sync_gdp_canon()
            self.step_graph_device_pos(token_gpu, pos_here)
            self.pos = pos_here + 1
            return self
        t = token_gpu.to(device=self.dev, dtype=torch.int32).reshape(1)
        tok_id = int(t.item())
        if use_graph and self.graph is not None:
            self.step(tok_id, use_graph=True)
            return self
        self._pending_tok = tok_id
        self._tok_buf.fill_(tok_id)
        self._forward_token(tok_id, compute_logits=True)
        return self

    def forward(self):
        self._forward_token(int(self._pending_tok), compute_logits=True)

    def capture_graph(self):
        """Capture static dense segments, MoE pre-trunks and final norm+lm_head."""
        self._sync_gdp_canon()
        self._ensure_lm_gpu()
        if self.captured and self._graph_bundle is not None:
            return self.graph
        if self.kv_mode not in (0, 3):
            class _EagerGraph:
                def __init__(self, eng):
                    self.eng = eng
                def replay(self):
                    self.eng._forward_ops(compute_logits=True)
            self.graph = _EagerGraph(self)
            self.captured = True
            self.reset_state()
            return self.graph
        self._init_graph_static()
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())

        def _cap(fn):
            with torch.cuda.stream(s):
                torch.cuda.current_blas_handle()
                fn()
                fn()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._graph_pool, stream=s):
                fn()
            torch.cuda.synchronize()
            return g

        self._moe_full_graph = self._moe_full_graph_capable()
        dense_graphs = {}
        moe_pre = {}
        layers_short = None
        layers_long = None
        if self._moe_full_graph:
            self._init_moe_graph_tables()
            has_sparse = any(lay['spec']['mixer_type'] == 'sparse_mqa' for lay in self.layers)
            def layers_fn(long_sparse: bool):
                self.ext.broadcast3(self._g_emb, self._g_streams, HIDDEN)
                for lay in self.layers:
                    if lay['spec']['ffn_type'] == 'moe':
                        self._graph_moe_pre(lay, bool(long_sparse), fuse_gather=True)
                        self._graph_moe_post_capture(lay)
                    else:
                        self._layer_step(lay, self._g_streams, 0)
            self._graph_capture = True
            try:
                self._pos_buf.zero_()
                layers_short = _cap(lambda: layers_fn(False))
                if has_sparse and int(self.max_ctx) > int(self.cfg.dsa_topk):
                    self._pos_buf.fill_(int(self.cfg.dsa_topk))
                    layers_long = _cap(lambda: layers_fn(True))
            finally:
                self._graph_capture = False
            self._pos_buf.zero_()
        else:
            # maximal consecutive non-MoE layer segments (empty/full dense small layers)
            segs = []
            i = 0
            while i < len(self.layers):
                if self.layers[i]['spec']['ffn_type'] == 'moe':
                    i += 1; continue
                a = i
                while i < len(self.layers) and self.layers[i]['spec']['ffn_type'] != 'moe':
                    i += 1
                segs.append((a, i))
            self._graph_capture = True
            try:
                for (a, b) in segs:
                    self._pos_buf.zero_()
                    fn = lambda a=a, b=b: self._run_dense_segment(a, b, a == 0)
                    g = _cap(fn)
                    dense_graphs[a] = (b, g)
            finally:
                self._graph_capture = False
            for L in self.scan['moe_Ls']:
                lay = self.layers[L]
                self._pos_buf.zero_()
                fn = lambda lay=lay: self._graph_moe_pre(lay, False)
                gs = _cap(fn)
                gl = None
                if (lay['spec']['mixer_type'] == 'sparse_mqa'
                        and int(self.max_ctx) > int(self.cfg.dsa_topk)):
                    self._pos_buf.fill_(int(self.cfg.dsa_topk))
                    fnl = lambda lay=lay: self._graph_moe_pre(lay, True)
                    gl = _cap(fnl)
                moe_pre[L] = {'short': gs, 'long': gl, 'full': False}
            self._pos_buf.zero_()

        def final_fn():
            hidden = self._wide_read_norm(self._g_streams, self.readout_logit,
                                          self.final_norm, self.cfg.rms_norm_eps)
            self._lm_gemv_1d(hidden[0], self.logits)
            torch.max(self.logits, 0, out=(self._max_val, self._argmax_buf))
        final_graph = _cap(final_fn)
        bundle = _NemoGraphBundle(self, dense_graphs, moe_pre, final_graph,
                                  layers_short=layers_short, layers_long=layers_long)
        self._graph_bundle = bundle
        self.graph = bundle
        self.captured = True
        self.reset_state()
        return self.graph

    def release_decode_graph(self):
        """Free the single-token decode CUDA graph and its private memory pool.

        DFlash-2 speculative verification uses the separate M=4/M=8 verify
        graphs, so the K=0 decode graph is dead weight while a DFlash session
        is attached.  Releasing it before short-prompt prefill lets the dynamic
        T1 slab reuse the graph-pool VRAM; calling capture_graph() later can
        rebuild the decode graph if needed.
        """
        b = getattr(self, '_graph_bundle', None)
        graphs = []
        if b is not None:
            for g in (getattr(b, 'layers_short', None), getattr(b, 'layers_long', None),
                      getattr(b, 'final_graph', None)):
                if g is not None:
                    graphs.append(g)
            for ent in (getattr(b, 'dense_graphs', {}) or {}).values():
                if isinstance(ent, (tuple, list)) and len(ent) >= 2 and ent[1] is not None:
                    graphs.append(ent[1])
            for ent in (getattr(b, 'moe_pre', {}) or {}).values():
                if isinstance(ent, dict):
                    for g in (ent.get('short'), ent.get('long')):
                        if g is not None:
                            graphs.append(g)
        for g in graphs:
            try:
                g.reset()
            except Exception:
                pass
        self._graph_bundle = None
        self.graph = None
        self.captured = False
        self._graph_capture = False
        gc.collect()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
        return True

    def _ensure_ver_t2_scratch(self):
        if getattr(self, '_ver_t2_scratch', None) is not None:
            return bool(getattr(self, '_ver_t2_prefetch', False))
        if (not getattr(self, '_offload_active', False)
                or getattr(self, '_source', None) is None
                or getattr(self._source, 'kind', None) != 'tiered'
                or os.environ.get('WELQ_VER_T2_PREFETCH', '0') != '1'):
            return False
        max_pair = max(int(c['gu_bytes']) + int(c['dn_bytes']) for c in self.scan['combos'])
        stride = ((max_pair + 4095) // 4096) * 4096
        # M=1..8 verify has at most 80 route groups per layer; one scratch slot
        # per group stores the T2 packed pair after a coalesced host->GPU copy.
        nslots = 80
        self._ver_t2_stride = int(stride)
        self._ver_t2_scratch = torch.empty(nslots * stride, dtype=torch.uint8, device=self.dev)
        self._ver_t2_prefetch = bool(getattr(self, '_ver_group_moe', True))
        return self._ver_t2_prefetch

    def warm_verify_graphs(self):
        """Capture the configured M-token verify graphs before dynamic T1 sizing.

        Capturing lazily during the first verify competes with the short-prompt
        dynamic T1 slab for VRAM.  Pre-capturing (and dropping the warmup
        allocator cache) leaves the graph pools resident, so short-prompt prefill
        can fill the remaining budget with an exact T1 slab once and every
        subsequent prompt gets the same T1 capacity without OOM."""
        if not getattr(self, '_moe_full_graph_capable', lambda: False)():
            return False
        try:
            self._ensure_ver_t2_scratch()
            gsets = self._ver_graphs_ensure()
            if gsets:
                self._ver_g_warm = {int(m): True for m in gsets}
            gc.collect()
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:
                pass
            return bool(gsets)
        except Exception:
            return False

    @torch.no_grad()
    def get_argmax(self):
        if getattr(self, '_graph_argmax_valid', False):
            return int(self._argmax_buf.item())
        return int(self.logits.argmax().item())

    @torch.no_grad()
    def generate_greedy(self, ids, n_tokens=32, use_graph=False):
        logits, _ = self.prefill_layer_major(ids, capture_taps=False)
        cur = int(logits.argmax().item())
        gen = []
        for i in range(int(n_tokens)):
            if cur in (self.cfg.eos_token_id,):
                break
            gen.append(cur)
            if i + 1 < int(n_tokens):
                self.step(cur, use_graph=use_graph)
                cur = self.get_argmax()
        return gen

    @torch.no_grad()
    def logits_for_ids(self, ids, use_graph=False):
        self.reset_state()
        self.begin_prefill_state()
        out = []
        for tok in ids:
            self._forward_token(int(tok), compute_logits=True)
            out.append(self.logits.clone())
        return torch.stack(out, dim=0)

    @torch.no_grad()
    def sample_next(self, temperature=0.0, top_p=1.0, top_k=0, generator=None):
        if temperature is None or float(temperature) <= 0.0:
            return int(self.logits.argmax().item())
        x = self.logits.detach().float() / float(temperature)
        if top_k and int(top_k) > 0:
            k = min(int(top_k), x.numel())
            vv, ii = torch.topk(x, k)
            y = torch.full_like(x, float('-inf')); y[ii] = vv; x = y
        if top_p and 0.0 < float(top_p) < 1.0:
            vv, ii = torch.sort(x, descending=True)
            pr = torch.softmax(vv, -1); cum = torch.cumsum(pr, -1)
            mask = cum > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
            y = torch.full_like(x, float('-inf')); y[ii[keep]] = vv[keep]; x = y
        probs = torch.softmax(x, -1)
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def vram_gib(self):
        return dict(alloc=round(torch.cuda.memory_allocated() / 2**30, 4),
                    reserved=round(torch.cuda.memory_reserved() / 2**30, 4),
                    peak_alloc=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                    peak_reserved=round(torch.cuda.max_memory_reserved() / 2**30, 4))

    def offload_stats(self):
        s = dict(offload_mode=self.offload_mode,
                 vram_gib=round(torch.cuda.memory_allocated() / 2**30, 4),
                 reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 4),
                 peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                 rss_gib=round(_rss_gib(), 3),
                 kv_dtype=self.kv_dtype, max_ctx=self.max_ctx)
        if self.offload is not None:
            s.update(self.offload.stats_summary())
        else:
            s.update(n_hits=0, n_misses=0, adaptive_hit_pct=0.0)
        return s

    # ---------------------------------------------------- FP32 reference helper
    @torch.no_grad()
    def forward_fp32_reference(self, ids, layers: Optional[List[int]] = None,
                               device: Optional[str] = None):
        """Exact FP32 decoded-WELQ reference over layers (memory-heavy, small test prompts).

        Reads layer files lazily (one layer at a time) and decodes WELQ dense entries with
        decode_welq_packed_float; routed experts are decoded on demand per selected expert.
        Returns logits for every input position [T, VOCAB] (FP32) using the INT6-decoded
        BF16-rounded lm_head weights cast to FP32, matching the exp146 evaluator.
        """
        from welq.models.nemochonk import (
            rms_norm as _rn, wide_read as _wr, wide_write as _ww, clamped_relu2 as _cr,
            gdp_forward as _gdp, sparse_mqa_forward as _sqa, dense_ffn_forward as _dffn,
            NemoChonkKVCache,
        )
        dev = torch.device(device) if device else self.dev
        self._ensure_lm_gpu()
        cfg = self.cfg
        ids_t = torch.tensor(ids, dtype=torch.long, device=dev).unsqueeze(0)
        emb = self.embed_cpu[torch.tensor(ids, dtype=torch.long)].to(dev, dtype=torch.float32).unsqueeze(0)
        T = int(ids_t.shape[1])
        streams = emb.unsqueeze(2).expand(1, T, 3, HIDDEN).contiguous()  # [1,T,3,H]
        layer_list = list(range(self.n_layers)) if layers is None else list(layers)
        for L in layer_list:
            raw, dense_entries, expert_groups, _info = read_layer_file(self.ckpt / f'layer_{L:02d}.safetensors')
            w = {}
            for rel, t in raw.items():
                w[rel] = t.to(dev, dtype=torch.float32).contiguous()
            for rel, e in dense_entries.items():
                kind = e['kind']
                if kind == 'welq':
                    W = decode_welq_packed_float(e['packed'], e['su'], e['sv'], e['Delta'],
                                                 int(e['M']), int(e['N']), int(e['k']),
                                                 int(e['L']), int(e['n_lut']), device=dev)
                    if W.shape[0] == 1:
                        W = W[0]
                    w[rel] = W.float().contiguous()
                elif kind == 'int8':
                    w[rel] = decode_int8_packed(e['q'], e['scale'], out_device=dev).float().contiguous()
                elif kind == 'int6':
                    w[rel] = decode_int6_packed(e['payload'], e['scale'], out_device=dev).float().contiguous()
            spec = self.specs[L]
            streams_pre = streams
            x_mix = _rn(_wr(streams_pre, w['attention_connection.reader.read_logit']),
                        w['attention_norm.weight'], cfg.rms_norm_eps)
            if spec['mixer_type'] == 'gdp':
                u_mix = _gdp(x_mix, w, cfg, cache=None, layer_idx=0)
            elif spec['mixer_type'] == 'sparse_mqa':
                u_mix = _sqa(x_mix, w, cfg, cache=None, layer_idx=0, attention_mask=None)
            else:
                raise ValueError(spec['mixer_type'])
            streams_mid = _ww(streams_pre, u_mix, w['attention_connection.writer.write_logit'],
                              w['attention_connection.writer.retention_logit'],
                              cfg.wide_residual_max_forget)
            if spec['ffn_type'] == 'none':
                streams = streams_mid
            else:
                x_ffn = _rn(_wr(streams_mid, w['ffn_connection.reader.read_logit']),
                            w['ffn_norm.weight'], cfg.rms_norm_eps)
                if spec['ffn_type'] == 'dense':
                    u_ffn = _dffn(x_ffn, w, cfg)
                else:
                    u_ffn = _moe_fp32_reference(streams_pre, x_ffn, w, cfg, expert_groups,
                                                _rn, _wr, _cr, dev)
                streams = _ww(streams_mid, u_ffn, w['ffn_connection.writer.write_logit'],
                              w['ffn_connection.writer.retention_logit'],
                              cfg.wide_residual_max_forget)
            del w, raw, dense_entries, expert_groups
            gc.collect()
            if dev.type == 'cuda':
                torch.cuda.empty_cache()
        hidden = _rn(_wr(streams, self.readout_logit.to(dev)), self.final_norm.to(dev), cfg.rms_norm_eps)
        self._ensure_lm_gpu()
        if getattr(self, 'lm_format', 'int6') == 'int8':
            lm_w = decode_int8_packed(self.lm_q, self.lm_scale, out_device=dev).float()
        else:
            lm_w = decode_int6_packed(self.lm_payload, self.lm_scales, out_device=dev).float()
        logits = F.linear(hidden[0].float(), lm_w)
        del lm_w
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        return logits

    def close(self):
        if self.offload is not None:
            try:
                self.offload.wait_ver_copies()
                torch.cuda.synchronize()
            except Exception:
                pass
            self.offload.close()
            self.offload = None
        if self._arena is not None:
            try:
                self._arena.free()
            except Exception:
                pass
            self._arena = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _int4_pack_rows(x: torch.Tensor):
    # x [T,256] -> packed uint8 [T,128] (low nibble even dim, high nibble odd dim) + scale [T]
    amax = x.abs().amax(dim=-1)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    q = torch.round(x / scale[:, None].clamp_min(1e-12)).clamp(-8, 7).to(torch.int16)
    u = (q & 0xF).to(torch.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
    return packed, scale.float().contiguous()


def _int4_unpack_rows(packed: torch.Tensor, scale: torch.Tensor):
    lo = (packed & 0xF).to(torch.int8)
    hi = ((packed >> 4) & 0xF).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo).float()
    hi = torch.where(hi >= 8, hi - 16, hi).float()
    out = torch.empty((packed.shape[0], packed.shape[1] * 2), dtype=torch.float32, device=packed.device)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    return out * scale[:, None]


def _offload_config(offload, vram_budget_gb, ram_budget_gb, cpu_threads, prefill_head_alias,
                    engram_direct_io, experts_path, admit_margin, policy):
    from welq.engine.offload.config import OffloadConfig
    return OffloadConfig(mode=str(offload or 'none').lower(), vram_budget_gb=vram_budget_gb,
                         ram_budget_gb=ram_budget_gb, cpu_threads=int(cpu_threads or 0),
                         prefill_head_alias=bool(prefill_head_alias),
                         engram_direct_io=bool(engram_direct_io),
                         experts_path=experts_path,
                         admit_margin=float(admit_margin or 0.0), policy=policy)


def _offload_exp_path(cfg, ckpt: Path) -> Path:
    p = cfg.experts_path or os.environ.get('WELQ_OFFLOAD_EXPERTS')
    if p:
        return Path(p)
    return Path.cwd() / 'welq_nemochonk.experts'


# ---- FP32 reference MoE helper ----
def _decode_group_subset(grp, pos_list, dev):
    """Decode selected positions of one expert group to FP32 [n,M,N] on dev."""
    if not pos_list:
        return None
    idx = torch.tensor(pos_list, dtype=torch.long)
    pk = grp['packed'][idx]
    su = grp['su'][idx]; sv = grp['sv'][idx]; dl = grp['Delta'][idx]
    W = decode_welq_packed_float(pk, su, sv, dl, int(grp['M']), int(grp['N']),
                                 int(grp['k']), int(grp['L']), int(grp['n_lut']), device=dev)
    return W.float().contiguous()


def _moe_fp32_reference(streams_pre, x_shared, w, cfg, expert_groups, rn, wr, cr, dev, chunk=24):
    from welq.quant.nemochonk_packed import decode_welq_packed_float
    x_sc = rn(wr(streams_pre, w['ffn.shortcut_moe_reader.read_logit']),
              w['ffn.shortcut_moe_pre_norm.weight'], cfg.rms_norm_eps)
    bsz, T, H = x_sc.shape
    dtype = x_sc.dtype
    router_logits = F.linear(x_sc.float(), w['ffn.gate.weight'].float())
    router_scores = torch.sigmoid(router_logits)
    sel = router_scores + w['ffn.router_biases'].float()
    topk_idx = torch.topk(sel, k=cfg.moe_num_experts_per_tok, dim=-1).indices
    topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * cfg.moe_routed_scale
    z_in = F.linear(x_sc, w['ffn.routed_expert_down_proj.weight']).reshape(-1, cfg.moe_expert_latent_dim)
    flat_idx = topk_idx.reshape(-1, cfg.moe_num_experts_per_tok)
    flat_w = topk_w.reshape(-1, cfg.moe_num_experts_per_tok)
    z_out = torch.zeros_like(z_in, dtype=torch.float32)
    # maps from eid -> (rate_s, row index within group)
    gmap = {'w1': {}, 'w2': {}}; idxmap = {'w1': {}, 'w2': {}}
    for d in ('w1', 'w2'):
        for rate_s, grp in expert_groups[d].items():
            for j, eid in enumerate(grp['expert_ids']):
                gmap[d][int(eid)] = (rate_s, grp); idxmap[d][int(eid)] = j
    # token assignments per eid
    asg = {}
    for eid in torch.unique(flat_idx).tolist():
        tok_pos, slot_pos = torch.where(flat_idx == eid)
        asg[int(eid)] = (tok_pos, slot_pos)
    uniq = sorted(asg)
    for c0 in range(0, len(uniq), chunk):
        cids = uniq[c0:c0 + chunk]
        # batch decode w1 and w2 for this chunk grouped by rate string
        W = {'w1': {}, 'w2': {}}
        for d in ('w1', 'w2'):
            by_rate = {}
            for eid in cids:
                rate_s, grp = gmap[d][eid]
                by_rate.setdefault(rate_s, []).append(eid)
            for rate_s, eids in by_rate.items():
                grp = expert_groups[d][rate_s]
                pos_list = [idxmap[d][eid] for eid in eids]
                Wd = _decode_group_subset(grp, pos_list, dev)
                for k, eid in enumerate(eids):
                    W[d][eid] = Wd[k]
        for eid in cids:
            tok_pos, slot_pos = asg[eid]
            w1 = W['w1'][eid]; w2 = W['w2'][eid]
            h = cr(F.linear(z_in[tok_pos], w1), cfg.squared_relu_tanh_clamp_scale)
            out = F.linear(h, w2).float() * flat_w[tok_pos, slot_pos].unsqueeze(-1)
            z_out.index_add_(0, tok_pos, out)
            del w1, w2, h, out
        del W, Wd
    z_out = rn(z_out.to(dtype).view(bsz, T, cfg.moe_expert_latent_dim),
               w['ffn.routed_expert_norm.weight'], cfg.rms_norm_eps)
    u_routed = F.linear(z_out, w['ffn.routed_expert_up_proj.weight'])
    u_shared = F.linear(cr(F.linear(x_shared, w['ffn.shared_w1.weight']),
                           cfg.squared_relu_tanh_clamp_scale), w['ffn.shared_w2.weight'])
    return u_routed + u_shared


def _decode_expert_fp32(grp, j, decode_welq_packed_float, dev):
    W = decode_welq_packed_float(grp['packed'][j:j + 1], grp['su'][j:j + 1],
                                 grp['sv'][j:j + 1], grp['Delta'][j:j + 1],
                                 int(grp['M']), int(grp['N']), int(grp['k']),
                                 int(grp['L']), int(grp['n_lut']), device=dev)
    return W[0].float().contiguous()


__all__ = ['NemoChonkEngine', 'NemoChonkOffload', 'get_nemochonk_ext']
