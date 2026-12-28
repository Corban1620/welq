from __future__ import annotations
import math
import numpy as np
import torch
from .hip_ext import get_offload_ext


class PerRateCache:
    """Per-rate adaptive indirect GPU cache.

    owner_table[L,E] maps each expert to GPU(pool,slot) or -1 (RAM/NVMe backing).
    Slot pools have exact per-rate slot sizes (gateup bytes + down bytes contiguous).
    Decode-only decaying scores (decay=0.97) drive score-margin fetch-and-admit swaps.
    Misses never admitted live in a double-buffered miss scratchpad; all copies are
    gated by stream events. Prefill bypasses scoring/swaps (0 thrashing)."""

    def __init__(self, rate_geoms, n_layers: int, n_experts: int,
                 rates_of_layer: np.ndarray, cache_budget_bytes: int,
                 seed_scores: np.ndarray | None = None, device='cuda:0',
                 adaptive: bool = True, decay: float = 0.97, admit_margin: float = 0.0,
                 scratch_per_dir: int = 8, rate_scores=None, slot_counts=None):
        self.ext = get_offload_ext()
        self.rate_geoms = []
        for g in rate_geoms:
            g = dict(g)
            g['gu_bytes'] = int(g['gu_bytes'])
            g['dn_bytes'] = int(g['dn_bytes'])
            g['slot_bytes'] = ((g['gu_bytes'] + g['dn_bytes'] + 7) // 8) * 8
            self.rate_geoms.append(g)
        self.nrates = len(self.rate_geoms)
        self.L = int(n_layers)
        self.E = int(n_experts)
        self.rates_of_layer = np.asarray(rates_of_layer, dtype=np.int32)
        assert self.rates_of_layer.shape == (self.L, self.E)
        self.device = torch.device(device)
        self.adaptive = bool(adaptive)
        self.decay = float(decay)
        self.admit_margin = float(admit_margin)
        self.scratch_per_dir = int(scratch_per_dir)
        self.max_gu = max((g['gu_bytes'] for g in self.rate_geoms), default=0)
        self.max_dn = max((g['dn_bytes'] for g in self.rate_geoms), default=0)
        self.scratch_stride = ((self.max_gu + self.max_dn + 4095) // 4096) * 4096
        # 2 double-buffered sets of 8 scratch slots + 1 persistent zero dummy slot
        self.n_scratch = 2 * self.scratch_per_dir + 1
        self.dummy_slot = self.n_scratch - 1
        self.scratch_region = self.n_scratch * self.scratch_stride
        self.cache_budget = int(cache_budget_bytes)
        if self.cache_budget <= self.scratch_region:
            raise ValueError(f'cache budget {self.cache_budget} <= scratch {self.scratch_region}')
        avail = self.cache_budget - self.scratch_region
        # per-rate total backing bytes
        rate_counts = np.zeros(self.nrates, dtype=np.int64)
        for r in range(self.nrates):
            rate_counts[r] = int((self.rates_of_layer == r).sum())
        # Demand-aware pool sizing: higher-precision/higher-traffic rate groups
        # receive more slots than their expert-count share (2.25/2.5 bpw experts
        # carry ~30% of decode routing weight while being only 20%/8% of experts).
        min_slot = min((self.rate_geoms[r]['slot_bytes'] for r in range(self.nrates)
                        if rate_counts[r] > 0), default=1)
        demand_w = np.array([(float(self.rate_geoms[r]['slot_bytes']) / float(min_slot)) ** 3
                             for r in range(self.nrates)], dtype=np.float64)
        if rate_scores is not None:
            rs = np.asarray(rate_scores, dtype=np.float64).reshape(-1)
            assert rs.size == self.nrates, (rs.size, self.nrates)
            rs = np.where(np.isfinite(rs) & (rs > 0), rs, 0.0)
            rate_total = np.array([rs[r] * self.rate_geoms[r]['slot_bytes']
                                   for r in range(self.nrates)], dtype=np.float64)
        else:
            rate_total = np.array([rate_counts[r] * demand_w[r] * self.rate_geoms[r]['slot_bytes']
                                   for r in range(self.nrates)], dtype=np.float64)
        tot = float(rate_total.sum()) or 1.0
        self.n_slots = np.zeros(self.nrates, dtype=np.int64)
        if slot_counts is not None:
            sc = np.asarray(slot_counts, dtype=np.int64).reshape(-1)
            assert sc.size == self.nrates, (sc.size, self.nrates)
            self.n_slots = np.minimum(sc, rate_counts)
            used = int(sum(self.n_slots[r] * self.rate_geoms[r]['slot_bytes'] for r in range(self.nrates)))
            if used > avail:
                raise ValueError(f'explicit slot counts use {used} > avail {avail}')
        else:
            # fractional allocation with largest-remainder / one-slot minimum if possible
            for r in range(self.nrates):
                if rate_counts[r] == 0:
                    continue
                want = avail * (rate_total[r] / tot)
                self.n_slots[r] = int(math.floor(want / self.rate_geoms[r]['slot_bytes']))
                if self.n_slots[r] == 0 and avail >= self.rate_geoms[r]['slot_bytes']:
                    self.n_slots[r] = 1
            # greedily add slots while budget remains (cheapest-first gives max capacity)
            used = int(sum(self.n_slots[r] * self.rate_geoms[r]['slot_bytes'] for r in range(self.nrates)))
            order = sorted([r for r in range(self.nrates) if rate_counts[r] > 0],
                           key=lambda r: self.rate_geoms[r]['slot_bytes'])
            changed = True
            while changed:
                changed = False
                for r in order:
                    sb = self.rate_geoms[r]['slot_bytes']
                    if used + sb <= avail and self.n_slots[r] < rate_counts[r]:
                        self.n_slots[r] += 1
                        used += sb
                        changed = True
        self.pool_base = [0] * self.nrates
        cur = self.scratch_region
        cur = (cur + 4095) & ~4095
        for r in range(self.nrates):
            self.pool_base[r] = cur
            cur += int(self.n_slots[r]) * self.rate_geoms[r]['slot_bytes']
        self.total_bytes = (cur + 4095) & ~4095
        self.used_bytes = self.total_bytes
        self.cache = torch.empty(self.total_bytes, dtype=torch.uint8, device=self.device)
        # persistent zero dummy scratch slot (used for CPU-computed misses / safe padding)
        d0 = self.dummy_slot * self.scratch_stride
        self.cache[d0:d0 + self.scratch_stride].zero_()
        # owner table: slot index within rate pool, or -1
        self.owner_slot = np.full((self.L, self.E), -1, dtype=np.int32)
        self.slot_L = [np.full(int(self.n_slots[r]), -1, dtype=np.int32) for r in range(self.nrates)]
        self.slot_E = [np.full(int(self.n_slots[r]), -1, dtype=np.int32) for r in range(self.nrates)]
        self.slot_score = [np.zeros(int(self.n_slots[r]), dtype=np.float32) for r in range(self.nrates)]
        if seed_scores is None:
            seed = np.zeros((self.L, self.E), dtype=np.float32)
        else:
            seed = np.asarray(seed_scores, dtype=np.float32).copy()
            mx = float(seed.max()) if seed.size else 0.0
            if mx > 0:
                seed /= mx
        self.scores = seed
        self._seed_owner = None
        self._seed_scores = None
        # seed mapping: top score experts per rate fill each pool
        for r in range(self.nrates):
            ns = int(self.n_slots[r])
            if ns <= 0:
                continue
            idx = np.flatnonzero(self.rates_of_layer.reshape(-1) == r)
            if idx.size == 0:
                continue
            flat = self.scores.reshape(-1)[idx]
            # deterministic tie break: larger score first, lower flat index first
            order = np.lexsort((idx, -flat))[:min(ns, idx.size)]
            chosen = idx[order]
            for s, fi in enumerate(chosen):
                L = int(fi // self.E); E = int(fi % self.E)
                self.owner_slot[L, E] = s
                self.slot_L[r][s] = L
                self.slot_E[r][s] = E
                self.slot_score[r][s] = self.scores[L, E]
        self._seed_owner = self.owner_slot.copy()
        self._seed_scores = self.scores.copy()
        # stats
        self.stats = dict(accesses=0, hits=0, misses=0, gpu_misses=0, cpu_misses=0,
                          admitted=0, evicted=0, scratch_uses=0, swaps_events=0,
                          prefill_accesses=0, prefill_evictions=0, prefill_swaps=0,
                          hit_rate=0.0, prefill_thrash=0)
        self.rate_stats = [dict(accesses=0, hits=0, misses=0) for _ in range(self.nrates)]
        self._parity = 0
        self.decode_mode = True
        self._last_misses = []
        self.reset_generation = 0

    # ---- offsets ----
    def gu_word_offset(self, r: int, slot: int) -> int:
        return (self.pool_base[r] + slot * self.rate_geoms[r]['slot_bytes']) // 4

    def dn_word_offset(self, r: int, slot: int) -> int:
        g = self.rate_geoms[r]
        return (self.pool_base[r] + slot * g['slot_bytes'] + g['gu_bytes']) // 4

    def gu_elem_offset_u16(self, r: int, slot: int) -> int:
        return (self.pool_base[r] + slot * self.rate_geoms[r]['slot_bytes']) // 2

    def dn_elem_offset_u16(self, r: int, slot: int) -> int:
        g = self.rate_geoms[r]
        return (self.pool_base[r] + slot * g['slot_bytes'] + g['gu_bytes']) // 2

    def scratch_gu_word_offset(self, parity: int, ae: int) -> int:
        return (self.scratch_stride * (parity * self.scratch_per_dir + ae)) // 4

    def scratch_dn_word_offset(self, parity: int, ae: int) -> int:
        base = self.scratch_stride * (parity * self.scratch_per_dir + ae)
        return (base + self.max_gu) // 4

    def dummy_gu_word_offset(self) -> int:
        return (self.dummy_slot * self.scratch_stride) // 4

    def dummy_dn_word_offset(self) -> int:
        return (self.dummy_slot * self.scratch_stride + self.max_gu) // 4

    def _scratch_byte(self, parity, ae, r):
        base = self.scratch_stride * (parity * self.scratch_per_dir + ae)
        return base, base + self.max_gu

    # ---- GPU owner offset table seeding ----
    def fill_owner_i32(self):
        off_gu = np.zeros((self.L, self.E), dtype=np.int32)
        off_dn = np.zeros((self.L, self.E), dtype=np.int32)
        for L in range(self.L):
            for E in range(self.E):
                s = int(self.owner_slot[L, E])
                if s >= 0:
                    r = int(self.rates_of_layer[L, E])
                    off_gu[L, E] = self.gu_word_offset(r, s)
                    off_dn[L, E] = self.dn_word_offset(r, s)
        return (torch.from_numpy(off_gu).to(self.device).contiguous(),
                torch.from_numpy(off_dn).to(self.device).contiguous())

    def fill_owner_i64_u16(self):
        offs = np.zeros((self.L, self.E), dtype=np.int64)
        for L in range(self.L):
            for E in range(self.E):
                s = int(self.owner_slot[L, E])
                if s >= 0:
                    r = int(self.rates_of_layer[L, E])
                    offs[L, E] = self.gu_elem_offset_u16(r, s)
        return torch.from_numpy(offs).to(self.device).contiguous()

    def fill_owner_i64_pair_u16(self):
        up = np.zeros((self.L, self.E), dtype=np.int64)
        dn = np.zeros((self.L, self.E), dtype=np.int64)
        for L in range(self.L):
            for E in range(self.E):
                s = int(self.owner_slot[L, E])
                if s >= 0:
                    r = int(self.rates_of_layer[L, E])
                    up[L, E] = self.gu_elem_offset_u16(r, s)
                    dn[L, E] = self.dn_elem_offset_u16(r, s)
        return (torch.from_numpy(up).to(self.device).contiguous(),
                torch.from_numpy(dn).to(self.device).contiguous())

    # ---- decode score lifecycle ----
    def set_decode(self, flag: bool):
        self.decode_mode = bool(flag)

    def begin_decode_token(self):
        if self.adaptive:
            self.scores *= np.float32(self.decay)
            for r in range(self.nrates):
                if self.slot_score[r].size:
                    self.slot_score[r] *= np.float32(self.decay)

    def note_prefill_access(self, layer, ids):
        self.stats['prefill_accesses'] += len(ids)
        # prefill never updates scores, never swaps, never evicts: zero thrashing
        self.stats['prefill_thrash'] = 0

    # ---- lookup/prepare ----
    def prepare_layer(self, layer: int, ids, cpu_mask=None, allow_swap=True, cpu_cap=0):
        """ids: sequence of K selected expert ids.
        Returns dict with:
          decisions: list per ae (0 hit, 1 gpu miss, 2 cpu miss)
          misses: list of dicts {ae, eid, rate, gu_byte, dn_byte, nbytes_gu, nbytes_dn, admitted, slot}
          patch_ids, patch_gu, patch_dn: lists for incremental GPU owner-table patch (int32 words)
          patch_nem: list of (id, elem_offset_u16) for Nemotron owner table
        """
        ids = [int(x) for x in ids]
        K = len(ids)
        if cpu_mask is None:
            cpu_mask = [False] * K
        cpu_left = int(cpu_cap or 0)
        track = bool(self.decode_mode)
        if not track:
            self.note_prefill_access(layer, ids)
        if track:
            self.stats['accesses'] += K
        decisions = []
        misses = []
        patch_ids = []; patch_gu = []; patch_dn = []; patch_nem = []
        parity = self._parity
        self._parity ^= 1
        used_slots = [set() for _ in range(self.nrates)]
        # never evict a slot whose current owner is selected (hit) in this same layer
        if self.adaptive and self.decode_mode:
            for e in ids:
                sl0 = int(self.owner_slot[layer, e])
                if sl0 >= 0:
                    r0 = int(self.rates_of_layer[layer, e])
                    used_slots[r0].add(sl0)
        for ae, eid in enumerate(ids):
            r = int(self.rates_of_layer[layer, eid])
            g = self.rate_geoms[r]
            if track:
                self.rate_stats[r]['accesses'] += 1
            slot = int(self.owner_slot[layer, eid])
            if slot >= 0:
                decisions.append(0)
                if track:
                    self.stats['hits'] += 1
                    self.rate_stats[r]['hits'] += 1
                if self.adaptive and self.decode_mode:
                    self.scores[layer, eid] += 1.0
                    self.slot_score[r][slot] += 1.0
                continue
            # miss
            if track:
                self.stats['misses'] += 1
                self.rate_stats[r]['misses'] += 1
            if self.adaptive and self.decode_mode:
                self.scores[layer, eid] += 1.0
            # gpu miss: adaptive fetch-and-admit with score margin first
            admitted = False
            dst_slot = -1
            can_swap = (self.adaptive and self.decode_mode and allow_swap and
                        self.n_slots[r] > len(used_slots[r]))
            min_admit = float(getattr(self, 'min_admit_score', 0.0) or 0.0)
            if can_swap and min_admit > 0.0:
                # Require a prior (decayed) miss/hit score before admitting a
                # newcomer, avoiding copy churn from one-off experts.
                if float(self.scores[layer, eid]) - 1.0 < min_admit:
                    can_swap = False
            if can_swap:
                ns = int(self.n_slots[r])
                if ns > len(used_slots[r]):
                    sv = self.slot_score[r]
                    if used_slots[r]:
                        tmp = sv.copy()
                        for u in used_slots[r]:
                            tmp[u] = 1e30
                        best_s = int(np.argmin(tmp)); best_score = float(tmp[best_s])
                    else:
                        best_s = int(np.argmin(sv)); best_score = float(sv[best_s])
                else:
                    best_s = -1; best_score = 0.0
                new_score = float(self.scores[layer, eid])
                if best_s >= 0 and new_score > (best_score + self.admit_margin):
                    admitted = True
                    dst_slot = best_s
                    used_slots[r].add(dst_slot)
                    old_L = int(self.slot_L[r][dst_slot]); old_E = int(self.slot_E[r][dst_slot])
                    if old_L >= 0:
                        self.owner_slot[old_L, old_E] = -1
                        self.scores[old_L, old_E] = 0.0
                        self.stats['evicted'] += 1
                    self.owner_slot[layer, eid] = dst_slot
                    self.slot_L[r][dst_slot] = layer
                    self.slot_E[r][dst_slot] = eid
                    self.slot_score[r][dst_slot] = new_score
                    self.stats['admitted'] += 1
                    gu_w = self.gu_word_offset(r, dst_slot)
                    dn_w = self.dn_word_offset(r, dst_slot)
                    gu_b = gu_w * 4; dn_b = dn_w * 4
            if not admitted:
                if (cpu_left > 0 and not g.get('k2', 0) and not g.get('cpu_disabled', False)):
                    cpu_left -= 1
                    decisions.append(2)
                    if track:
                        self.stats['cpu_misses'] += 1
                    g_w = self.dummy_gu_word_offset(); d_w = self.dummy_dn_word_offset()
                    patch_ids.append(eid); patch_gu.append(g_w); patch_dn.append(d_w)
                    patch_nem.append((eid, int(g_w * 2)))
                    continue
                self.stats['scratch_uses'] += 1
                gu_b, dn_b = self._scratch_byte(parity, ae, r)
                gu_w = gu_b // 4; dn_w = dn_b // 4
            decisions.append(1)
            if track:
                self.stats['gpu_misses'] += 1
            misses.append(dict(ae=ae, eid=eid, rate=r, gu_byte=gu_b, dn_byte=dn_b,
                               nbytes_gu=g['gu_bytes'], nbytes_dn=g['dn_bytes'],
                               admitted=admitted, slot=dst_slot))
            patch_ids.append(eid); patch_gu.append(gu_w); patch_dn.append(dn_w)
            patch_nem.append((eid, int(gu_b // 2)))
        if track:
            self.stats['hit_rate'] = (self.stats['hits'] / max(1, self.stats['accesses']))
        return dict(decisions=decisions, misses=misses, patch_ids=patch_ids,
                    patch_gu=patch_gu, patch_dn=patch_dn, patch_nem=patch_nem,
                    parity=parity)

    def patch_qwen_i32(self, off_gu_t, off_dn_t, layer, patch):
        if not patch['patch_ids']:
            return
        idx = torch.tensor(patch['patch_ids'], dtype=torch.int32, device=self.device)
        vg = torch.tensor(patch['patch_gu'], dtype=torch.int32, device=self.device)
        vd = torch.tensor(patch['patch_dn'], dtype=torch.int32, device=self.device)
        self.ext.patch_i32(off_gu_t, int(layer), idx, vg, self.E)
        self.ext.patch_i32(off_dn_t, int(layer), idx, vd, self.E)

    def patch_nem_i64(self, offs_t, layer, patch):
        if not patch['patch_ids']:
            return
        idx = torch.tensor(patch['patch_ids'], dtype=torch.int32, device=self.device)
        vals = torch.tensor([v for _, v in patch['patch_nem']], dtype=torch.int64,
                            device=self.device)
        self.ext.patch_i64(offs_t, int(layer), idx, vals, self.E)

    def patch_nem_i64_pair(self, up_t, dn_t, layer, patch):
        if not patch['patch_ids']:
            return
        idx = torch.tensor(patch['patch_ids'], dtype=torch.int32, device=self.device)
        vu = torch.tensor([int(v) * 2 for v in patch['patch_gu']], dtype=torch.int64,
                          device=self.device)
        vd = torch.tensor([int(v) * 2 for v in patch['patch_dn']], dtype=torch.int64,
                          device=self.device)
        self.ext.patch_i64(up_t, int(layer), idx, vu, self.E)
        self.ext.patch_i64(dn_t, int(layer), idx, vd, self.E)

    def reset_to_seed(self):
        self.reset_generation = int(getattr(self, 'reset_generation', 0)) + 1
        self.owner_slot[:, :] = self._seed_owner
        self.scores[:, :] = self._seed_scores
        for r in range(self.nrates):
            self.slot_L[r].fill(-1); self.slot_E[r].fill(-1); self.slot_score[r].fill(0.0)
        for L in range(self.L):
            for E in range(self.E):
                s = int(self.owner_slot[L, E])
                if s >= 0:
                    r = int(self.rates_of_layer[L, E])
                    self.slot_L[r][s] = L; self.slot_E[r][s] = E
                    self.slot_score[r][s] = self.scores[L, E]
        self.reset_stats()
        self._parity = 0

    def reset_stats(self):
        self.stats.update(accesses=0, hits=0, misses=0, gpu_misses=0, cpu_misses=0,
                          admitted=0, evicted=0, scratch_uses=0, swaps_events=0,
                          prefill_accesses=0, prefill_evictions=0, prefill_swaps=0,
                          hit_rate=0.0, prefill_thrash=0)
        for r in self.rate_stats:
            r.update(accesses=0, hits=0, misses=0)

    def summary(self):
        st = dict(self.stats)
        st['total_bytes'] = int(self.total_bytes)
        st['scratch_bytes'] = int(self.scratch_region)
        st['rate_slots'] = {str(r): int(self.n_slots[r]) for r in range(self.nrates)}
        st['rate_slot_bytes'] = {str(r): int(self.rate_geoms[r]['slot_bytes'])
                                 for r in range(self.nrates)}
        st['rate_hit_rate'] = {
            str(r): round(self.rate_stats[r]['hits'] /
                          max(1, self.rate_stats[r]['accesses']), 4)
            for r in range(self.nrates)}
        return st
