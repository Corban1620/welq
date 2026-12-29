"""Exclusive 3-tier routed-expert store for NemoChonk (T1 GPU / T2 pinned DDR5 / T3 SSD tail).

Each routed expert pair (layer, eid) lives in exactly one tier:
  * T1: GPU resident slot of the pre-built static PerRateCache (hottest by calibration freq)
  * T2: contiguous slice of one pinned host arena (next-warmest, direct device-visible pointer)
  * T3: sparse full-layout .experts file on NVMe/SSD; only the cold tail pages exist on disk
         and are fetched with O_DIRECT into a one-token GPU staging buffer on miss.
No host copy is kept for T1 experts (zero RAM duplication).
"""
from __future__ import annotations
import json, os, hashlib
from pathlib import Path
import numpy as np
import torch

from .arena import LayerLayout, PinnedArena, DiskPackWriter
from .backend import DiskExpertSource
from .hip_ext import get_offload_ext

TIER_T1, TIER_T2, TIER_T3 = 0, 1, 2


def load_expert_freq(path, moe_Ls, n_layers=None, n_experts=512, verbose=False):
    """Load calibration/live expert routing frequencies as [n_moe, n_experts] float32."""
    z = None
    if path:
        p = Path(path)
        if p.exists():
            if p.suffix == '.npy':
                z = np.load(p)
            elif p.suffix == '.npz':
                d = np.load(p)
                if 'freq' in d: z = d['freq']
                elif 'counts' in d: z = d['counts']
                else: z = d[d.files[0]]
            elif p.suffix == '.json':
                obj = json.loads(p.read_text())
                if isinstance(obj, dict):
                    if 'counts' in obj: obj = obj['counts']
                    elif 'freq' in obj: obj = obj['freq']
                z = np.asarray(obj, dtype=np.float64)
            if verbose:
                print(f'[nemochonk.tiered] loaded freq {p} shape={None if z is None else np.asarray(z).shape}', flush=True)
    if z is None:
        return np.ones((len(moe_Ls), n_experts), dtype=np.float32)
    z = np.asarray(z, dtype=np.float32)
    if z.ndim == 1 and z.size == len(moe_Ls) * n_experts:
        z = z.reshape(len(moe_Ls), n_experts)
    if z.shape[0] != len(moe_Ls):
        if n_layers is None:
            n_layers = int(max(moe_Ls)) + 1
        if z.shape[0] >= n_layers:
            z = z[np.asarray(moe_Ls, dtype=np.int64)]
        else:
            raise ValueError(f'expert freq shape {z.shape} does not cover layers {max(moe_Ls)}')
    if z.shape[1] != n_experts:
        raise ValueError(f'expert freq width {z.shape[1]} != {n_experts}')
    z = np.where(np.isfinite(z) & (z > 0), z, 0.0).astype(np.float32)
    if float(z.max()) <= 0:
        z[:] = 1.0
    return z


def build_tier_partition(scan, cache, freq, ram_budget_bytes, align=4096, owner_slot=None):
    """Assign T1 (owner_slot>=0), T2 (pinned fill by freq), T3 (rest)."""
    L, E = int(cache.L), int(cache.E)
    rates = scan['rates_of_layer']
    combos = scan['combos']
    tier = np.full((L, E), TIER_T3, dtype=np.int8)
    owner = cache.owner_slot if owner_slot is None else owner_slot
    tier[owner >= 0] = TIER_T1
    rem = []
    pair_bytes = np.zeros((L, E), dtype=np.int64)
    for li in range(L):
        for eid in range(E):
            g = combos[int(rates[li, eid])]
            pair_bytes[li, eid] = int(g['gu_bytes']) + int(g['dn_bytes'])
            if tier[li, eid] != TIER_T1:
                rem.append((float(freq[li, eid]) if freq is not None else 0.0,
                            -int(li), -int(eid), li, eid))
    # hottest first; deterministic tie-break
    rem.sort(reverse=True)
    t2_off = np.full((L, E), -1, dtype=np.int64)
    cur = 0
    n_t1 = int((tier == TIER_T1).sum()); n_t2 = 0; b1 = 0; b2 = 0; b3 = 0
    for li in range(L):
        for eid in range(E):
            if tier[li, eid] == TIER_T1:
                b1 += int(pair_bytes[li, eid])
    for _f, _nl, _ne, li, eid in rem:
        pb = int(pair_bytes[li, eid])
        start = (cur + align - 1) & ~(align - 1)
        if start + pb <= int(ram_budget_bytes):
            t2_off[li, eid] = start
            cur = start + pb
            tier[li, eid] = TIER_T2
            n_t2 += 1; b2 += pb
        else:
            tier[li, eid] = TIER_T3; b3 += pb
    t2_total = (cur + align - 1) & ~(align - 1) if cur > 0 else 0
    return dict(tier_of=tier, t2_pair_off=t2_off, t2_total_bytes=int(t2_total),
                pair_bytes=pair_bytes,
                n_t1=n_t1, n_t2=n_t2, n_t3=L * E - n_t1 - n_t2,
                bytes_t1=b1, bytes_t2=b2, bytes_t3=b3)


class TieredPackWriter:
    """Sparse full-layout .experts writer for the T3 cold tail only."""
    def __init__(self, path: Path, total_bytes: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.path.with_suffix(self.path.suffix + '.tmp')
        self.fd = os.open(str(self.tmp), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
        os.ftruncate(self.fd, int(total_bytes))
        self.total_bytes = int(total_bytes)
        self.written_bytes = 0
        self.writes = 0

    def write_range(self, off: int, arr_np):
        mv = memoryview(np.ascontiguousarray(arr_np)).cast('B')
        pos = 0; n = mv.nbytes
        while pos < n:
            w = os.pwrite(self.fd, mv[pos:pos + 64 * 1024 * 1024], int(off) + pos)
            if w <= 0:
                raise IOError('short pwrite building Tier-3 pack')
            pos += w
        self.written_bytes += n; self.writes += 1

    def flush(self):
        if self.fd is None:
            return
        try:
            os.fdatasync(self.fd)
            if hasattr(os, 'posix_fadvise'):
                os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass

    def close(self, remove_partial=False):
        if self.fd is not None:
            try:
                if remove_partial:
                    os.close(self.fd); self.fd = None
                    self.tmp.unlink(missing_ok=True); return
                os.fsync(self.fd)
            finally:
                if self.fd is not None:
                    os.close(self.fd); self.fd = None
        if not remove_partial:
            os.replace(self.tmp, self.path)


def check_tiered_pack(path: Path, layout, tier_of, freq=None):
    """Existing pack reusable only if size matches and tier layout signature matches."""
    p = Path(path); meta = p.with_suffix(p.suffix + '.meta.json')
    if not p.exists() or p.stat().st_size != int(layout.total_bytes):
        return False
    if not meta.exists():
        return False
    try:
        m = json.loads(meta.read_text())
        sig = hashlib.sha256(np.ascontiguousarray(tier_of, dtype=np.int8).tobytes()).hexdigest()[:16]
        return int(m.get('total_bytes', -1)) == int(layout.total_bytes) and m.get('tier_sig') == sig
    except Exception:
        return False


def write_tiered_pack_meta(path: Path, layout, tier_of):
    p = Path(path); meta = p.with_suffix(p.suffix + '.meta.json')
    sig = hashlib.sha256(np.ascontiguousarray(tier_of, dtype=np.int8).tobytes()).hexdigest()[:16]
    meta.write_text(json.dumps(dict(total_bytes=int(layout.total_bytes), tier_sig=sig,
                                    format='nemochonk-tier3-sparse-v1'), sort_keys=True))


class RangeAllocator:
    """Best-fit free-range allocator with coalescing (byte offsets)."""
    def __init__(self):
        self.free = []

    def add(self, start, size):
        start = int(start); size = int(size)
        if size <= 0:
            return
        self.free.append([start, size])
        self.free.sort(key=lambda z: z[0])
        merged = []
        for s, n in self.free:
            if merged and merged[-1][0] + merged[-1][1] >= s:
                end = max(merged[-1][0] + merged[-1][1], s + n)
                merged[-1][1] = end - merged[-1][0]
            else:
                merged.append([s, n])
        self.free = merged

    def alloc_best(self, size):
        size = int(size)
        best = None
        for i, (s, n) in enumerate(self.free):
            if n >= size and (best is None or n < best[2]):
                best = (i, s, n)
        if best is None:
            return None
        i, s, n = best
        self.free.pop(i)
        if n > size:
            self.free.insert(i, [s + size, n - size])
        return s

    def alloc_first(self, size):
        size = int(size)
        for i, (s, n) in enumerate(self.free):
            if n >= size:
                self.free.pop(i)
                if n > size:
                    self.free.insert(i, [s + size, n - size])
                return s
        return None

    def total_free(self):
        return int(sum(n for _, n in self.free))

    def snapshot(self):
        return [[int(s), int(n)] for s, n in self.free]


def plan_flat_tier(scan, freq, main_bytes, extra_bytes, ram_budget_bytes, align=16):
    """Plan an exclusive flat T1 (two GPU slabs) / T2 pinned / T3 SSD partition.

    The hottest calibration experts are selected globally by routing frequency
    under the combined T1 byte budget (each slab packed by first-fit), which
    maximizes the host bytes saved per GPU byte across all rate classes.
    Prompt-time reseeding later swaps same-size experts within each class, so
    the layout never fragments and no slab resize is needed."""
    rates = scan['rates_of_layer']
    combos = scan['combos']
    L, E = int(rates.shape[0]), int(rates.shape[1])
    pair = np.zeros((L, E), dtype=np.int64)
    for li in range(L):
        for eid in range(E):
            g = combos[int(rates[li, eid])]
            pair[li, eid] = int(g['gu_bytes']) + int(g['dn_bytes'])
    ft = np.asarray(freq, dtype=np.float64)
    if ft.shape != (L, E):
        raise ValueError(f'freq shape {ft.shape} != {(L, E)}')
    caps = [int(main_bytes), int(extra_bytes)]
    fflat = ft.reshape(-1)
    pflat = pair.reshape(-1)
    tier = np.full((L, E), TIER_T2, dtype=np.int8)
    t1_bid = np.full((L, E), -1, dtype=np.int8)
    t1_off = np.full((L, E), -1, dtype=np.int64)
    t2_off = np.full((L, E), -1, dtype=np.int64)
    used_buf = [0, 0]
    mode = os.environ.get('WELQ_TIER_PLAN', 'mass').lower()
    rflat = rates.reshape(-1)
    nrates = len(combos)
    cap_total = caps[0] + caps[1]
    max_pair = int(pflat.max()) if pflat.size else 0
    usable = max(0, cap_total - 2 * max_pair)
    if mode == 'global':
        # Hotness knapsack ordered by freq (maximizes static host bytes saved).
        order = np.lexsort((np.arange(pflat.size), -fflat))
    elif mode == 'even':
        # Even expert fraction from every rate class, hottest within class.
        frac = usable / max(1, int(pflat.sum()))
        counts = np.bincount(rflat, minlength=nrates).astype(np.float64)
        nr = np.floor(counts * frac).astype(np.int64)
        chosen = np.zeros(pflat.size, dtype=bool)
        for r in range(nrates):
            idx = np.flatnonzero(rflat == r)
            if idx.size == 0:
                continue
            k = int(min(nr[r], idx.size))
            if k > 0:
                ord_idx = idx[np.lexsort((idx, -fflat[idx]))]
                chosen[ord_idx[:k]] = True
        sel_idx = np.flatnonzero(chosen)
        order = sel_idx[np.lexsort((sel_idx, -fflat[sel_idx]))]
    else:
        # Mass-balanced class quota: give each rate class a T1 byte share
        # proportional to its calibration routing mass (optionally raised to
        # alpha).  This preserves same-class prompt reseeding capacity in every
        # class while spending most GPU bytes on hot classes.
        alpha = float(os.environ.get('WELQ_TIER_MASS_ALPHA', '1.0'))
        masses = np.zeros(nrates, dtype=np.float64)
        pcls = np.zeros(nrates, dtype=np.float64)
        for r in range(nrates):
            m = rflat == r
            masses[r] = float(fflat[m].sum())
            if np.any(m):
                pcls[r] = float(pflat[m][0])
        w = np.power(np.maximum(masses, 0.0), max(0.0, alpha))
        if float(w.sum()) <= 0.0:
            w = np.ones(nrates, dtype=np.float64)
        target = usable * (w / float(w.sum()))
        counts = np.bincount(rflat, minlength=nrates).astype(np.int64)
        nr = np.zeros(nrates, dtype=np.int64)
        for r in range(nrates):
            if pcls[r] > 0:
                nr[r] = int(min(counts[r], np.floor(target[r] / pcls[r])))
        # Fill leftover capacity slot-by-slot with the class furthest below
        # its target byte quota.
        used_b = float((nr * pcls).sum())
        while True:
            best = None
            rem = usable - used_b
            for r in range(nrates):
                if nr[r] >= counts[r] or pcls[r] <= 0 or pcls[r] > rem:
                    continue
                short = (target[r] - nr[r] * pcls[r]) / pcls[r]
                if best is None or short > best[0]:
                    best = (short, r)
            if best is None:
                break
            r = best[1]; nr[r] += 1; used_b += pcls[r]
        chosen = np.zeros(pflat.size, dtype=bool)
        for r in range(nrates):
            idx = np.flatnonzero(rflat == r)
            if idx.size == 0 or nr[r] <= 0:
                continue
            k = int(min(nr[r], idx.size))
            ord_idx = idx[np.lexsort((idx, -fflat[idx]))]
            chosen[ord_idx[:k]] = True
        sel_idx = np.flatnonzero(chosen)
        order = sel_idx[np.lexsort((sel_idx, -fflat[sel_idx]))]
    placed = []
    for fi in order.tolist():
        sz = int(pflat[fi])
        need = ((sz + align - 1) // align) * align
        for bid in (0, 1):
            if used_buf[bid] + need <= caps[bid]:
                li, eid = divmod(int(fi), E)
                tier[li, eid] = TIER_T1
                t1_bid[li, eid] = bid
                t1_off[li, eid] = used_buf[bid]
                used_buf[bid] += need
                placed.append(int(fi))
                break
    bytes_t1 = int(sum(int(pflat[i]) for i in placed))
    n_t1 = len(placed)
    placed_set = set(placed)
    rem = [i for i in range(pflat.size) if i not in placed_set]
    rem.sort(key=lambda i: (-float(fflat[i]), i))
    cur = 0; b2 = 0; n_t2 = 0; b3 = 0; n_t3 = 0
    for fi in rem:
        li, eid = divmod(int(fi), E)
        sz = int(pflat[fi])
        start = (cur + 4095) & ~4095
        if start + sz <= int(ram_budget_bytes):
            t2_off[li, eid] = start
            tier[li, eid] = TIER_T2
            cur = start + sz
            b2 += sz; n_t2 += 1
        else:
            tier[li, eid] = TIER_T3
            b3 += sz; n_t3 += 1
    t2_total = (cur + 4095) & ~4095 if cur > 0 else 0
    return dict(tier_of=tier, t2_pair_off=t2_off,
                t1_buf_id=t1_bid, t1_byte_off=t1_off,
                pair_bytes=pair,
                t1_caps=[int(c) for c in caps],
                t1_used=[int(u) for u in used_buf],
                n_t1=int(n_t1), n_t2=int(n_t2), n_t3=int(n_t3),
                bytes_t1=int(bytes_t1), bytes_t2=int(b2), bytes_t3=int(b3),
                t2_total_bytes=int(t2_total))


class FlatTierCache:
    """Minimal cache-shaped statistics/interface object for flat tiered T1.

    Expert addressing lives in the placement arrays and TieredExpertSource;
    this object only carries the counters/API surface expected by NemoChonkOffload."""
    def __init__(self, rate_geoms, n_layers, n_experts, rates_of_layer, total_bytes,
                 device='cuda:0'):
        self.rate_geoms = []
        for g in rate_geoms:
            g = dict(g)
            g['slot_bytes'] = ((int(g['gu_bytes']) + int(g['dn_bytes']) + 7) // 8) * 8
            self.rate_geoms.append(g)
        self.nrates = len(self.rate_geoms)
        self.L = int(n_layers); self.E = int(n_experts)
        self.rates_of_layer = np.asarray(rates_of_layer, dtype=np.int32)
        self.total_bytes = int(total_bytes)
        self.device = torch.device(device)
        self.cache = torch.zeros(4, dtype=torch.uint8, device=self.device)
        self.owner_slot = np.full((self.L, self.E), -1, dtype=np.int32)
        self.n_slots = np.zeros(self.nrates, dtype=np.int64)
        self.stats = dict(accesses=0, hits=0, misses=0, gpu_misses=0, cpu_misses=0,
                          admitted=0, evicted=0, scratch_uses=0, swaps_events=0,
                          prefill_accesses=0, prefill_evictions=0, prefill_swaps=0,
                          hit_rate=0.0, prefill_thrash=0)
        self.rate_stats = [dict(accesses=0, hits=0, misses=0) for _ in range(self.nrates)]
        self.decode_mode = True
        self.min_admit_score = 0.0
        self._parity = 0
        self.reset_generation = 0
    def set_decode(self, flag):
        self.decode_mode = bool(flag)
    def begin_decode_token(self):
        pass
    def summary(self):
        st = dict(self.stats)
        st['total_bytes'] = self.total_bytes
        st['scratch_bytes'] = 0
        st['rate_slots'] = {str(r): int(self.n_slots[r]) for r in range(self.nrates)}
        st['rate_slot_bytes'] = {str(r): int(self.rate_geoms[r]['slot_bytes']) for r in range(self.nrates)}
        st['rate_hit_rate'] = {str(r): round(self.rate_stats[r]['hits'] /
                                  max(1, self.rate_stats[r]['accesses']), 4)
                               for r in range(self.nrates)}
        return st
    def reset_stats(self):
        self.stats.update(accesses=0, hits=0, misses=0, gpu_misses=0, cpu_misses=0,
                          admitted=0, evicted=0, scratch_uses=0, swaps_events=0,
                          prefill_accesses=0, prefill_evictions=0, prefill_swaps=0,
                          hit_rate=0.0, prefill_thrash=0)
        for r in self.rate_stats:
            r.update(accesses=0, hits=0, misses=0)


class TieredExpertSource:
    """Range-copy source over flat T1 GPU slabs, T2 pinned arena and T3 SSD pack."""
    kind = 'tiered'
    def __init__(self, layout: LayerLayout, scan: dict, placement: dict, cache,
                 t2_arena: PinnedArena, disk_source: DiskExpertSource | None,
                 verbose=False, t1_bufs=None):
        self.layout = layout
        self.scan = scan
        self.placement = placement
        self.cache = cache
        self.t2 = t2_arena
        self.disk = disk_source
        self.tier_of = placement['tier_of']
        self.t2_off = placement['t2_pair_off']
        self.t1_buf_id = placement['t1_buf_id']
        self.t1_off = placement['t1_byte_off']
        self.t1_bufs = list(t1_bufs) if t1_bufs is not None else []
        self.t1_caps = list(placement.get('t1_caps', []))
        self.L = self.tier_of.shape[0]
        self.E = self.tier_of.shape[1]
        self.combos = scan['combos']
        self.rates = scan['rates_of_layer']
        self.off_w1 = scan['off_w1']
        self.n_reads = 0; self.n_bytes = 0
        self.tier_reads = [0, 0, 0]; self.tier_bytes = [0, 0, 0]
        self.tier_misses = [0, 0, 0]
        # map full-layout pair/gu/dn offsets -> (li, eid, delta)
        self._map = {}
        for li in range(self.L):
            base = int(layout.layer_off_gu[li])
            ow = self.off_w1[li]
            for eid in range(self.E):
                r = int(self.rates[li, eid]); g = self.combos[r]
                full = base + int(ow[eid]); gb = int(g['gu_bytes']); db = int(g['dn_bytes'])
                self._map[full] = (li, eid, 0)
                self._map[full + gb] = (li, eid, gb)
        self.t3_path = None if disk_source is None else Path(disk_source.path)
        self._t1_base = [int(b.data_ptr()) if b is not None else 0 for b in self.t1_bufs]
        self._arena_ptr = int(t2_arena.ptr) if t2_arena is not None else 0
        self._max_pair = max((int(c['gu_bytes']) + int(c['dn_bytes']) for c in self.combos), default=0)

    def set_t1_bufs(self, bufs):
        self.t1_bufs = list(bufs)
        self._t1_base = [int(b.data_ptr()) if b is not None else 0 for b in self.t1_bufs]

    def expert_ptrs(self, li: int, eid: int):
        """Return (tier, gu_ptr, dn_ptr). T3 returns tier=2 and ptrs=None."""
        t = int(self.tier_of[li, eid]); r = int(self.rates[li, eid])
        g = self.combos[r]
        if t == TIER_T1:
            bid = int(self.t1_buf_id[li, eid])
            if bid < 0 or bid >= len(self._t1_base):
                raise RuntimeError(f'T1 expert ({li},{eid}) has invalid slab {bid}')
            gu = self._t1_base[bid] + int(self.t1_off[li, eid])
            return t, gu, gu + int(g['gu_bytes'])
        if t == TIER_T2:
            gu = self._arena_ptr + int(self.t2_off[li, eid])
            return t, gu, gu + int(g['gu_bytes'])
        return t, None, None

    def _resolve_full_off(self, src_byte_off: int):
        z = self._map.get(int(src_byte_off))
        if z is None:
            raise KeyError(f'unmapped expert byte offset {src_byte_off}')
        return z

    def copy_range_to_gpu(self, dst: torch.Tensor, dst_byte_off: int,
                          src_byte_off: int, nbytes: int, stream_ptr: int = 0):
        nbytes = int(nbytes)
        if nbytes <= 0:
            return
        li, eid, delta = self._resolve_full_off(src_byte_off)
        t = int(self.tier_of[li, eid])
        self.n_reads += 1; self.n_bytes += nbytes; self.tier_reads[t] += 1; self.tier_bytes[t] += nbytes
        if t == TIER_T2:
            src = int(self.t2_off[li, eid]) + int(delta)
            self.t2.copy_h2d(dst, int(dst_byte_off), src, nbytes, int(stream_ptr))
            return
        if t == TIER_T3:
            if self.disk is None:
                raise RuntimeError('T3 expert accessed without disk source')
            self.disk.copy_range_to_gpu(dst, int(dst_byte_off), int(src_byte_off), nbytes, int(stream_ptr))
            return
        # T1: GPU -> GPU slice copy (eager/verify fallback and prompt reads)
        bid = int(self.t1_buf_id[li, eid])
        src_buf = self.t1_bufs[bid]
        base = int(self.t1_off[li, eid]) + int(delta)
        d = dst.view(torch.uint8).reshape(-1)
        s = src_buf.view(torch.uint8).reshape(-1)
        d[int(dst_byte_off):int(dst_byte_off) + nbytes].copy_(s[base:base + nbytes])

    def write_meta(self, path):
        write_tiered_pack_meta(path, self.layout, self.tier_of)

    def close(self):
        if self.disk is not None:
            try: self.disk.close()
            except Exception: pass
        if self.t2 is not None:
            try: self.t2.free()
            except Exception: pass
            self.t2 = None


class TieredLayerWriter:
    """Stream packed expert groups into flat T1 GPU slabs, T2 arena, T3 sparse pack."""
    def __init__(self, engine, placement, t1_bufs, t2_arena, pack_path: Path | None,
                 writer: TieredPackWriter | None):
        self.eng = engine
        self.scan = engine.scan
        self.layout = engine.scan['layout']
        self.placement = placement
        self.t1_bufs = list(t1_bufs) if t1_bufs is not None else []
        self.t2 = t2_arena
        self.tier_of = placement['tier_of']
        self.t2_off = placement['t2_pair_off']
        self.t1_bid = placement['t1_buf_id']
        self.t1_off = placement['t1_byte_off']
        self.writer = writer
        self.pack_path = pack_path
        self.stats = {'t1_bytes': 0, 't2_bytes': 0, 't3_bytes': 0,
                      't1_pairs': 0, 't2_pairs': 0, 't3_pairs': 0}
        self.ext = get_offload_ext()
        max_layer_t1 = 0
        for li in range(int(self.tier_of.shape[0])):
            tot = 0
            for eid in range(int(self.tier_of.shape[1])):
                if int(self.tier_of[li, eid]) == TIER_T1:
                    g = self.scan['combos'][int(self.scan['rates_of_layer'][li, eid])]
                    tot += int(g['gu_bytes']) + int(g['dn_bytes'])
            if tot > max_layer_t1:
                max_layer_t1 = tot
        self._stage = PinnedArena(max(4096, ((max_layer_t1 + 16 * int(self.tier_of.shape[1]) + 4095) // 4096) * 4096)) if max_layer_t1 else None
        self._stage_ptr = int(self._stage.ptr) if self._stage is not None else 0

    def write_layer_blob(self, mi: int, blob_np):
        base = int(self.layout.layer_off_gu[mi])
        ow = self.scan['off_w1'][mi]
        combos = self.scan['combos']; rates = self.scan['rates_of_layer']
        gpu_copies = []
        spos = 0
        st_np = self._stage.np if self._stage is not None else None
        for eid in range(int(self.tier_of.shape[1])):
            r = int(rates[mi, eid]); g = combos[r]
            gb = int(g['gu_bytes']); db = int(g['dn_bytes']); nb = gb + db
            local = int(ow[eid]); full = base + local
            t = int(self.tier_of[mi, eid])
            if t == TIER_T1:
                bid = int(self.t1_bid[mi, eid]); dst = int(self.t1_off[mi, eid])
                off = (spos + 15) & ~15
                np.copyto(st_np[off:off + nb], blob_np[local:local + nb])
                gpu_copies.append((self.t1_bufs[bid], dst, off, nb))
                spos = off + nb
                self.stats['t1_bytes'] += nb; self.stats['t1_pairs'] += 1
            elif t == TIER_T2:
                o = int(self.t2_off[mi, eid])
                np.copyto(self.t2.np[o:o + nb], blob_np[local:local + nb])
                self.stats['t2_bytes'] += nb; self.stats['t2_pairs'] += 1
            else:
                if self.writer is not None:
                    self.writer.write_range(full, blob_np[local:local + nb])
                self.stats['t3_bytes'] += nb; self.stats['t3_pairs'] += 1
        if gpu_copies:
            stream = torch.cuda.current_stream().cuda_stream
            for dst_t, dst_off, src_off, nb in gpu_copies:
                self.ext.hip_copy_h2d(dst_t, int(dst_off), self._stage_ptr + int(src_off),
                                      int(nb), int(stream))
            torch.cuda.current_stream().synchronize()

    def write_groups(self, mi: int, exp: dict):
        """Stream permuted packed group tensors directly into T1/T2/T3."""
        base = int(self.layout.layer_off_gu[mi])
        ow1 = self.scan['off_w1'][mi]; ow2 = self.scan['off_w2'][mi]
        rates = self.scan['rates_of_layer'][mi]; combos = self.scan['combos']
        gpu_copies = []
        spos = 0
        st_np = self._stage.np if self._stage is not None else None
        for d in ('w1', 'w2'):
            gid = exp['gid'][d]
            for rk in [k for k in exp.keys() if k.startswith(f'_pk_{d}_')]:
                rate_s = rk[len(f'_pk_{d}_'):]
                pk_perm = exp[rk]
                arr = pk_perm.view(torch.uint8).reshape(int(pk_perm.shape[0]), -1).numpy()
                for eid in range(int(self.tier_of.shape[1])):
                    rs_e, j_e = gid[eid]
                    if str(rs_e) != str(rate_s):
                        continue
                    r = int(rates[eid]); g = combos[r]
                    nb = arr.shape[1]
                    if nb != (int(g['gu_bytes']) if d == 'w1' else int(g['dn_bytes'])):
                        raise RuntimeError(f'group byte mismatch {d} {rate_s} {nb}')
                    local = int(ow1[eid] if d == 'w1' else ow2[eid])
                    full = base + local
                    t = int(self.tier_of[mi, eid]); row = arr[int(j_e)]
                    if t == TIER_T1:
                        bid = int(self.t1_bid[mi, eid])
                        dst = int(self.t1_off[mi, eid]) + (0 if d == 'w1' else int(g['gu_bytes']))
                        off = (spos + 15) & ~15
                        np.copyto(st_np[off:off + nb], row)
                        gpu_copies.append((self.t1_bufs[bid], dst, off, nb))
                        spos = off + nb
                        self.stats['t1_bytes'] += nb; self.stats['t1_pairs'] += 1
                    elif t == TIER_T2:
                        pair0 = int(ow1[eid])
                        o = int(self.t2_off[mi, eid]) + (local - pair0)
                        np.copyto(self.t2.np[o:o + nb], row)
                        self.stats['t2_bytes'] += nb; self.stats['t2_pairs'] += 1
                    else:
                        if self.writer is not None:
                            self.writer.write_range(full, row)
                        self.stats['t3_bytes'] += nb; self.stats['t3_pairs'] += 1
        if self.writer is not None:
            self.writer.flush()
        if gpu_copies:
            stream = torch.cuda.current_stream().cuda_stream
            for dst_t, dst_off, src_off, nb in gpu_copies:
                self.ext.hip_copy_h2d(dst_t, int(dst_off), self._stage_ptr + int(src_off),
                                      int(nb), int(stream))
            torch.cuda.current_stream().synchronize()

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            write_tiered_pack_meta(self.pack_path, self.layout, self.tier_of)
        if self._stage is not None:
            self._stage.free(); self._stage = None
