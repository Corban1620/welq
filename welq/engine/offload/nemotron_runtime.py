from __future__ import annotations
import os
import time
from pathlib import Path
import numpy as np
import torch

from .config import OffloadConfig
from .arena import LayerLayout, HostArena, DiskPackWriter
from .backend import RamExpertSource, DiskExpertSource
from .cache import PerRateCache
from .hip_ext import get_offload_ext
from .cpu_avx2 import cpu_plan, col128_dot_raw


def prescan_nemotron(wcfg: dict):
    """Derive Col128 per-(up_rate,down_rate) exact-byte slot pools from expert_meta."""
    layer_types = wcfg['layer_types']
    em = wcfg['expert_meta']
    moe_Ls = [i for i, t in enumerate(layer_types) if t == 'moe']
    combos = []
    key_to_combo = {}
    rates_of_layer = []
    spans = []
    seed_rows = []
    for L in moe_Ls:
        row = []
        up_b = 0; dn_b = 0
        for e in range(128):
            info = em[str(L)][str(e)]
            ru = round(float(info['up']['rate']), 2)
            rd = round(float(info['down']['rate']), 2)
            ub = int(info['up']['packed_bytes'])
            db = int(info['down']['packed_bytes'])
            key = (ru, rd, ub, db)
            if key not in key_to_combo:
                key_to_combo[key] = len(combos)
                combos.append(dict(name=f'{ru}/{rd}', gu_bytes=ub, dn_bytes=db,
                                   up_rate=ru, down_rate=rd))
            row.append(key_to_combo[key])
            up_b += ub; dn_b += db
        rates_of_layer.append(row)
        spans.append((up_b, dn_b))
        seed_rows.append(np.ones(128, dtype=np.float32))
    layout = LayerLayout(spans)
    return dict(moe_Ls=moe_Ls, combos=combos, layout=layout,
                rates_of_layer=np.asarray(rates_of_layer, dtype=np.int32),
                seed_scores=np.stack(seed_rows), spans=spans)


class NemotronOffloadStore:
    def __init__(self, cfg: OffloadConfig, mode: str, layout: LayerLayout, log=None):
        self.cfg = cfg; self.mode = mode; self.layout = layout
        self.log = log or (lambda s: None)
        self.arena = None; self.writer = None; self.experts_path = None
        if mode == 'disk':
            path = cfg.experts_path or os.environ.get('WELQ_OFFLOAD_EXPERTS') or str(Path.cwd() / 'welq_experts.pack')
            path = Path(path)
            self.experts_path = path
            if not (path.exists() and path.stat().st_size == layout.total_bytes):
                self.writer = DiskPackWriter(layout, path)
        else:
            self.arena = HostArena(list(layout.layer_spans))

    def store_layer(self, L: int, up_np, dn_np):
        if self.writer is not None:
            self.writer.write_layer(L, up_np, dn_np)
        elif self.arena is not None:
            self.arena.write_packed(L, up_np, dn_np)

    def finish(self):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
            p = self.cfg.experts_path or os.environ.get('WELQ_OFFLOAD_EXPERTS') or 'welq_experts.pack'
            self.experts_path = Path(p)


class NemotronOffload:
    def __init__(self, eng, cfg: OffloadConfig, mode: str, scan: dict, store: NemotronOffloadStore,
                 up_offs_list, dn_offs_list, base_reserved_bytes: int,
                 verbose=False, log=None):
        self.eng = eng
        self.cfg = cfg
        self.mode = str(mode)
        self.device = eng.dev
        self.scan = scan
        self.layout = scan['layout']
        self.combos = scan['combos']
        self.rates_of_layer = scan['rates_of_layer']
        self.n_layers = self.rates_of_layer.shape[0]
        self.n_experts = 128
        self.layer_to_moe = {int(L): i for i, L in enumerate(scan['moe_Ls'])}
        self.up_offs = [np.asarray(x, dtype=np.int64) for x in up_offs_list]
        self.dn_offs = [np.asarray(x, dtype=np.int64) for x in dn_offs_list]
        self.log = log or (lambda s: None)
        if verbose:
            self.log = print
        self.ext = get_offload_ext()
        self.verbose = bool(verbose)
        self.arena = store.arena
        if self.mode == 'disk':
            self.source = DiskExpertSource(store.experts_path,
                                           max_chunk_bytes=max(c['gu_bytes'] for c in self.combos),
                                           ring_slots=32)
            # disk range ring for any range copies / seed
            self.source.ensure_range_ring(self.layout.max_layer_bytes + 4096)
            self.backing = 'nvme'
        else:
            self.source = RamExpertSource(self.arena)
            self.backing = 'ram'
        budget = cfg.budget_bytes
        if budget is None:
            props = torch.cuda.get_device_properties(self.device)
            budget = int(props.total_memory * 0.80)
        margin = 192 * 1024 * 1024
        cache_budget = int(budget - base_reserved_bytes - margin)
        self.budget_bytes = int(budget)
        self.base_reserved_bytes = int(base_reserved_bytes)
        self.cache_budget = cache_budget
        pol = str(getattr(cfg, 'policy', None) or os.environ.get('WELQ_OFFLOAD_POLICY', 'adaptive')).lower()
        self.policy = 'static' if pol == 'static' else 'adaptive'
        self.cache = PerRateCache(
            self.combos, self.n_layers, self.n_experts, self.rates_of_layer,
            cache_budget, seed_scores=scan['seed_scores'], device=self.device,
            adaptive=(self.policy != 'static'), decay=cfg.decay, admit_margin=cfg.admit_margin)
        self.off_up_gpu, self.off_dn_gpu = self.cache.fill_owner_i64_pair_u16()
        self.copy_stream = torch.cuda.Stream()
        self.copy_event = torch.cuda.Event()
        self._idx_host = torch.empty(6, dtype=torch.int32, pin_memory=True)
        self._wts_host = torch.empty(6, dtype=torch.float32, pin_memory=True)
        self._preload_seed_slots()
        # hybrid CPU setup (raw Col128 dot for misses)
        self.cpu = None
        self._exec = None
        self.cpu_miss_cap = 0
        if self.mode == 'hybrid':
            self.cpu = cpu_plan(int(cfg.cpu_threads or 0))
            from welq.codebooks.col256 import make_emit
            e14, _ = make_emit(6, 8, 1024)
            e15, _ = make_emit(7, 8, 1024)
            e16, _ = make_emit(8, 8, 1024)
            self._tabf = np.ascontiguousarray(np.concatenate([
                e14.astype(np.float32).reshape(-1),
                e15.astype(np.float32).reshape(-1),
                e16.astype(np.float32).reshape(-1)]))
            import concurrent.futures
            self._exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            cap_env = os.environ.get('WELQ_OFFLOAD_CPU_MISSES')
            self.cpu_miss_cap = max(0, int(cap_env)) if cap_env is not None else 1
        self.cpu_expert_times = {}
        self.stats = dict(mode=self.mode, policy=self.policy, backing=self.backing,
                          budget_bytes=self.budget_bytes,
                          base_reserved_bytes=self.base_reserved_bytes,
                          cache_bytes=int(self.cache.total_bytes),
                          cache_fraction=round(self.cache.total_bytes / float(self.layout.total_bytes), 4),
                          cpu_threads=(self.cpu.nthreads if self.cpu else 0),
                          cpu_miss_cap=self.cpu_miss_cap)
        if self.verbose:
            print(f'[offload.nem] mode={self.mode} policy={self.policy} backing={self.backing} '
                  f'budget={self.budget_bytes/2**30:.2f}GiB base={self.base_reserved_bytes/2**30:.2f}GiB '
                  f'cache={self.cache.total_bytes/2**30:.2f}GiB slots={self.cache.n_slots.tolist()}', flush=True)

    def _preload_seed_slots(self):
        st = self.copy_stream.cuda_stream
        cnt = 0
        for r in range(self.cache.nrates):
            g = self.combos[r]
            for sl in range(int(self.cache.n_slots[r])):
                L = int(self.cache.slot_L[r][sl]); E = int(self.cache.slot_E[r][sl])
                if L < 0:
                    continue
                src_u = self.layout.layer_off_gu[L] + int(self.up_offs[L][E]) * 2
                src_d = self.layout.layer_off_dn[L] + int(self.dn_offs[L][E]) * 2
                dst_u = self.cache.gu_elem_offset_u16(r, sl) * 2
                dst_d = self.cache.dn_elem_offset_u16(r, sl) * 2
                self.source.copy_expert_to_gpu(self.cache.cache, dst_u, src_u,
                                               g['gu_bytes'], st)
                self.source.copy_expert_to_gpu(self.cache.cache, dst_d, src_d,
                                               g['dn_bytes'], st)
                cnt += 1
                if self.mode == 'disk' and (cnt % 8) == 0:
                    self.copy_stream.synchronize()
        self.copy_stream.synchronize()

    def begin_token(self):
        self.cache.set_decode(True)
        self.cache.begin_decode_token()

    def _cpu_dot_host(self, moe_li, eid, slot, packed_lo, nbytes, xrot_host, M, N, k, k2, L):
        raw = np.zeros(M, dtype=np.float32)
        if self.arena is not None:
            base_off = self.layout.layer_off_gu[moe_li] if packed_lo == 'up' else self.layout.layer_off_dn[moe_li]
            offs = int(self.up_offs[moe_li][eid]) * 2 if packed_lo == 'up' else int(self.dn_offs[moe_li][eid]) * 2
            raw_np = np.ndarray((nbytes // 2,), dtype=np.uint16, buffer=self.arena.raw,
                                offset=base_off + offs)
            t0 = time.perf_counter()
            col128_dot_raw(self.cpu, raw_np, xrot_host, self._tabf, M, N, k, k2, L, raw)
            dt = (time.perf_counter() - t0) * 1e6
            self.cpu_expert_times.setdefault(str(moe_li), []).append(round(dt, 1))
            return raw
        # disk hybrid not used in gates; read expert bytes into host buffer
        buf = np.empty(nbytes, dtype=np.uint8)
        base_off = self.layout.layer_off_gu[moe_li] if packed_lo == 'up' else self.layout.layer_off_dn[moe_li]
        offs = int(self.up_offs[moe_li][eid]) * 2 if packed_lo == 'up' else int(self.dn_offs[moe_li][eid]) * 2
        self.source.read_bytes(buf, base_off + offs, nbytes)
        raw_np = buf.view(np.uint16)
        t0 = time.perf_counter()
        col128_dot_raw(self.cpu, raw_np, xrot_host, self._tabf, M, N, k, k2, L, raw)
        dt = (time.perf_counter() - t0) * 1e6
        self.cpu_expert_times.setdefault(str(moe_li), []).append(round(dt, 1))
        return raw

    def moe_forward(self, li_lay, d, eng):
        from welq.models.nemotron_h import HIDDEN, MOE_INTER, SHARED_INTER
        e = eng.ext
        e.router_logits(d['gate_w'], eng.hnorm, eng.router_logits, HIDDEN)
        e.router_topk(eng.router_logits, d['gate_b'], eng.top_idx, eng.top_w)
        # shared expert path identical to full engine
        if d.get('spine_int6'):
            e.int6_gemv(d['shared_up_q'], d['shared_up_s'], eng.hnorm, eng.su_out, SHARED_INTER, HIDDEN)
            e.relu2(eng.su_out, SHARED_INTER)
            e.int6_gemv(d['shared_down_q'], d['shared_down_s'], eng.su_out, eng.moe_shared, HIDDEN, SHARED_INTER)
        else:
            e.int8_gemv(d['shared_up_q'], d['shared_up_s'], eng.hnorm, eng.su_out, SHARED_INTER, HIDDEN, 0)
            e.relu2(eng.su_out, SHARED_INTER)
            e.int8_gemv(d['shared_down_q'], d['shared_down_s'], eng.su_out, eng.moe_shared, HIDDEN, SHARED_INTER, 0)
        # top-k ids/weights host sync
        self._idx_host.copy_(eng.top_idx, non_blocking=True)
        self._wts_host.copy_(eng.top_w, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        ids = [int(x) for x in self._idx_host.tolist()]
        wts = [float(x) for x in self._wts_host.tolist()]
        moe_li = self.layer_to_moe[int(li_lay)]
        prep = self.cache.prepare_layer(moe_li, ids,
                                        cpu_cap=(self.cpu_miss_cap if self.mode == 'hybrid' else 0))
        self.cache.patch_nem_i64_pair(self.off_up_gpu, self.off_dn_gpu, moe_li, prep)
        cpu_slots = [s for s, dec in enumerate(prep['decisions']) if dec == 2]
        # enqueue GPU miss copies (up+down) on copy stream
        misses = prep['misses']
        if misses:
            st = self.copy_stream.cuda_stream
            for m in misses:
                eid = m['eid']
                src_u = self.layout.layer_off_gu[moe_li] + int(self.up_offs[moe_li][eid]) * 2
                src_d = self.layout.layer_off_dn[moe_li] + int(self.dn_offs[moe_li][eid]) * 2
                self.source.copy_expert_to_gpu(self.cache.cache, m['gu_byte'], src_u,
                                               m['nbytes_gu'], st)
                self.source.copy_expert_to_gpu(self.cache.cache, m['dn_byte'], src_d,
                                               m['nbytes_dn'], st)
            self.copy_event.record(self.copy_stream)
            torch.cuda.current_stream().wait_event(self.copy_event)
        # make sure patches are visible before kernels; current stream ordered
        e.col128_prep_x(eng.hnorm, eng.din_up, d['up_sv'], eng.top_idx, eng.xrot_up, HIDDEN, 0)
        xup_host = None
        if cpu_slots:
            xup_gpu = eng.xrot_up.view(6, HIDDEN)
            xup_host = np.ascontiguousarray(xup_gpu.detach().cpu().numpy())
        e.col128_dot(self.cache.cache, self.off_up_gpu[moe_li], eng.top_idx,
                     d['up_k'], d['up_k2'], d['up_l'],
                     eng.xrot_up, eng.part_up, 15, HIDDEN // 8, 1920, 8, HIDDEN,
                     eng.tab, eng.lut)
        if cpu_slots:
            for slot in cpu_slots:
                eid = ids[slot]
                k = int(d['up_k_list'][eid]); k2 = int(d['up_k2_list'][eid]); L = int(d['up_l_list'][eid])
                nbytes = int(1920 * HIDDEN * (k + k2) // 32 if k2 else 1920 * HIDDEN * k // 16)
                raw = self._cpu_dot_host(moe_li, eid, slot, 'up', nbytes,
                                         xup_host[slot], 1920, HIDDEN, k, k2, L)
                buf = np.zeros(8 * 1920, dtype=np.float32)
                buf[:1920] = raw
                eng.part_up[slot * 8 * 1920:(slot + 1) * 8 * 1920].copy_(
                    torch.from_numpy(buf).to(eng.dev), non_blocking=True)
        e.col128_row_transform(eng.part_up, d['up_su'], d['up_delta'], eng.top_idx,
                               eng.dout_up, eng.dummy_w, eng.x_down, 1920, 8, 0, 1856, 1920)
        e.col128_prep_x(eng.x_down, eng.din_down, d['down_sv'], eng.top_idx,
                        eng.xrot_down, 1920, 1)
        xdn_host = None
        if cpu_slots:
            xdn_gpu = eng.xrot_down.view(6, 1920)
            xdn_host = np.ascontiguousarray(xdn_gpu.detach().cpu().numpy())
        e.col128_dot(self.cache.cache, self.off_dn_gpu[moe_li], eng.top_idx,
                     d['down_k'], d['down_k2'], d['down_l'],
                     eng.xrot_down, eng.part_down, HIDDEN // 128, 1920 // 8, HIDDEN, 8, 1920,
                     eng.tab, eng.lut)
        if cpu_slots:
            for slot in cpu_slots:
                eid = ids[slot]
                k = int(d['down_k_list'][eid]); k2 = int(d['down_k2_list'][eid]); L = int(d['down_l_list'][eid])
                nbytes = int(HIDDEN * 1920 * (k + k2) // 32 if k2 else HIDDEN * 1920 * k // 16)
                raw = self._cpu_dot_host(moe_li, eid, slot, 'down', nbytes,
                                         xdn_host[slot], HIDDEN, 1920, k, k2, L)
                buf = np.zeros(8 * HIDDEN, dtype=np.float32)
                buf[:HIDDEN] = raw
                eng.part_down[slot * 8 * HIDDEN:(slot + 1) * 8 * HIDDEN].copy_(
                    torch.from_numpy(buf).to(eng.dev), non_blocking=True)
        e.col128_row_transform(eng.part_down, d['down_su'], d['down_delta'], eng.top_idx,
                               eng.dout_down, eng.dummy_w, eng.moe_ye, HIDDEN, 8, 1, HIDDEN, HIDDEN)
        e.moe_reduce(eng.moe_shared, eng.moe_ye, eng.top_w, eng.moe_out, HIDDEN)
        e.add_inplace(eng.hidden, eng.moe_out, HIDDEN)

    def stats_summary(self):
        s = dict(self.stats)
        s.update(self.cache.summary())
        s['cpu_expert_times'] = self.cpu_expert_times
        if self.source is not None:
            s['source_reads'] = int(self.source.n_reads)
            s['source_bytes'] = int(self.source.n_bytes)
        return s
