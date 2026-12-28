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


def build_tier_partition(scan, cache, freq, ram_budget_bytes, align=4096):
    """Assign T1 (cache.owner_slot>=0), T2 (pinned fill by freq), T3 (rest)."""
    L, E = int(cache.L), int(cache.E)
    rates = scan['rates_of_layer']
    combos = scan['combos']
    tier = np.full((L, E), TIER_T3, dtype=np.int8)
    owner = cache.owner_slot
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


class TieredExpertSource:
    """Range-copy source over T1 GPU cache, T2 pinned arena and T3 sparse disk pack."""
    kind = 'tiered'
    def __init__(self, layout: LayerLayout, scan: dict, placement: dict, cache,
                 t2_arena: PinnedArena, disk_source: DiskExpertSource | None,
                 verbose=False):
        self.layout = layout
        self.scan = scan
        self.placement = placement
        self.cache = cache
        self.t2 = t2_arena
        self.disk = disk_source
        self.tier_of = placement['tier_of']
        self.t2_off = placement['t2_pair_off']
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
        self._cache_base = int(cache.cache.data_ptr())
        self._arena_ptr = int(t2_arena.ptr) if t2_arena is not None else 0
        self._max_pair = max((int(c['gu_bytes']) + int(c['dn_bytes']) for c in self.combos), default=0)

    def expert_ptrs(self, li: int, eid: int):
        """Return (tier, gu_ptr, dn_ptr). T3 returns tier=2 and ptrs=None."""
        t = int(self.tier_of[li, eid]); r = int(self.rates[li, eid])
        g = self.combos[r]
        if t == TIER_T1:
            slot = int(self.cache.owner_slot[li, eid])
            gu = self._cache_base + self.cache.gu_word_offset(r, slot) * 4
            dn = self._cache_base + self.cache.dn_word_offset(r, slot) * 4
            return t, gu, dn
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
        # T1: GPU -> GPU slice copy (used by verify/eager fallback only)
        r = int(self.rates[li, eid]); slot = int(self.cache.owner_slot[li, eid])
        base = self.cache.gu_word_offset(r, slot) * 4 + int(delta)
        d = dst.view(torch.uint8)
        src = self.cache.cache[base:base + nbytes]
        d[int(dst_byte_off):int(dst_byte_off) + nbytes].copy_(src)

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
    """Split one packed layer blob into T1 GPU cache, T2 pinned arena, T3 sparse pack."""
    def __init__(self, engine, placement, cache, t2_arena, pack_path: Path | None,
                 writer: TieredPackWriter | None):
        self.eng = engine
        self.scan = engine.scan
        self.layout = engine.scan['layout']
        self.placement = placement
        self.cache = cache
        self.t2 = t2_arena
        self.tier_of = placement['tier_of']
        self.t2_off = placement['t2_pair_off']
        self.reader = engine._tier_reader if hasattr(engine, '_tier_reader') else None
        self.writer = writer
        self.pack_path = pack_path
        self.stats = {'t1_bytes': 0, 't2_bytes': 0, 't3_bytes': 0,
                      't1_pairs': 0, 't2_pairs': 0, 't3_pairs': 0}
        self._buf = None
        self.ext = get_offload_ext()
        # one reusable pinned staging buffer sized for the largest layer's T1 payload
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
                slot = int(self.cache.owner_slot[mi, eid])
                dg = self.cache.gu_word_offset(r, slot) * 4
                dd = self.cache.dn_word_offset(r, slot) * 4
                off = (spos + 15) & ~15
                np.copyto(st_np[off:off + nb], blob_np[local:local + nb])
                gpu_copies.append((dg, off, gb)); gpu_copies.append((dd, off + gb, db))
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
            for dst_off, src_off, nb in gpu_copies:
                self.ext.hip_copy_h2d(self.cache.cache, int(dst_off), self._stage_ptr + int(src_off),
                                      int(nb), int(stream))
            torch.cuda.current_stream().synchronize()

    def write_groups(self, mi: int, exp: dict):
        """Stream permuted packed group tensors directly into T1/T2/T3 (no full layer blob)."""
        base = int(self.layout.layer_off_gu[mi])
        ow1 = self.scan['off_w1'][mi]; ow2 = self.scan['off_w2'][mi]
        rates = self.scan['rates_of_layer'][mi]; combos = self.scan['combos']
        gpu_copies = []
        spos = 0
        st_np = self._stage.np if self._stage is not None else None
        for d in ('w1', 'w2'):
            gid = exp['gid'][d]
            # group tensors are stored under _pk_{d}_{rate_s}; iterate keys
            for rk in [k for k in exp.keys() if k.startswith(f'_pk_{d}_')]:
                rate_s = rk[len(f'_pk_{d}_'):]
                pk_perm = exp[rk]
                arr = pk_perm.view(torch.uint8).reshape(int(pk_perm.shape[0]), -1).numpy()
                # find eids for this rate from exp gid / rate arrays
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
                        slot = int(self.cache.owner_slot[mi, eid])
                        dst = (self.cache.gu_word_offset(r, slot) if d == 'w1'
                               else self.cache.dn_word_offset(r, slot)) * 4
                        off = (spos + 15) & ~15
                        np.copyto(st_np[off:off + nb], row)
                        gpu_copies.append((dst, off, nb))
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
            for dst_off, src_off, nb in gpu_copies:
                self.ext.hip_copy_h2d(self.cache.cache, int(dst_off), self._stage_ptr + int(src_off),
                                      int(nb), int(stream))
            torch.cuda.current_stream().synchronize()

    def close(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            write_tiered_pack_meta(self.pack_path, self.layout, self.tier_of)
        if self._stage is not None:
            self._stage.free(); self._stage = None
