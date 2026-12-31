from __future__ import annotations
import os
import time
import concurrent.futures
from pathlib import Path
import numpy as np
import torch

from .config import OffloadConfig
from .arena import LayerLayout, HostArena, DiskPackWriter
from .backend import RamExpertSource, DiskExpertSource
from .cache import PerRateCache
from .hip_ext import get_offload_ext
from .cpu_avx2 import cpu_plan, emit_tab_float, col256_expert, get_cpu_lib


# Qwen4 WELQ expert geometries (rate index order matches engine EXP_CFG).
RATE_GEOMS = [
    dict(name='2.0', gu_bytes=524288, dn_bytes=262144, k=4, L=10, logn=7),
    dict(name='2.5', gu_bytes=655360, dn_bytes=327680, k=5, L=9, logn=10),
    dict(name='3.0', gu_bytes=786432, dn_bytes=393216, k=6, L=8, logn=10),
    dict(name='2.75', gu_bytes=720896, dn_bytes=360448, k=5, k2=6, L=10, logn=10),
]
_RATE_VALUE_TO_IDX = {2.0: 0, 2.5: 1, 3.0: 2, 2.75: 3}


def prescan_qwen4_layers(ckpt_dir, layer_indices, log=None):
    """Fast metadata-only scan (mmap) for per-layer rate maps, packed spans and seed counts."""
    ckpt = Path(ckpt_dir)
    rates_list = []
    seed_list = []
    spans = []
    for L in layer_indices:
        p = ckpt / f'layer_{int(L):02d}.safetensors'
        if not p.exists():
            raise FileNotFoundError(f'offload prescan expects safetensors layer files: missing {p}')
        from safetensors import safe_open
        import json as _json
        with safe_open(str(p), framework='pt', device='cpu') as _sf:
            md = dict(_sf.metadata() or {})
        sk = _json.loads(md.get('welq_skeleton', '{}'))
        meta = sk.get('meta') or {}
        rraw = meta.get('rates')
        if rraw is None:
            rraw = [2.5] * 256
        rarr = np.asarray(rraw, dtype=np.float32)
        rmap = np.full(256, -1, dtype=np.int32)
        for val, idx in _RATE_VALUE_TO_IDX.items():
            rmap[np.isclose(rarr, val, atol=1e-4)] = idx
        if (rmap < 0).any():
            raise ValueError(f'layer {L}: unknown rates in meta: {sorted(set(rarr.tolist()))}')
        rates_list.append(rmap)
        cnt = meta.get('counts_t')
        if cnt is None:
            cnt = meta.get('counts_q')
        if cnt is None:
            seed_list.append(np.zeros(256, dtype=np.float32))
        else:
            seed_list.append(np.asarray(cnt, dtype=np.float32))
        gu_b = int(sum((rmap == r).sum() * RATE_GEOMS[r]['gu_bytes'] for r in range(len(RATE_GEOMS))))
        dn_b = int(sum((rmap == r).sum() * RATE_GEOMS[r]['dn_bytes'] for r in range(len(RATE_GEOMS))))
        spans.append((gu_b, dn_b))
    rates_of_layer = np.stack(rates_list).astype(np.int32)
    seed_scores = np.stack(seed_list).astype(np.float32)
    return dict(rates_of_layer=rates_of_layer, seed_scores=seed_scores,
                layer_spans=spans, layout=LayerLayout(spans))


class Qwen4OffloadStore:
    """Builds the pinned host arena or the temporary Tier-3 .experts pack during load."""

    def __init__(self, cfg: OffloadConfig, mode: str, layout: LayerLayout, log=None):
        self.cfg = cfg; self.mode = mode; self.layout = layout
        self.log = log or (lambda s: None)
        self.arena = None; self.writer = None
        self.experts_path = None
        if mode == 'disk':
            path = cfg.experts_path or os.environ.get('WELQ_OFFLOAD_EXPERTS')
            if not path:
                path = str(Path.cwd() / 'welq_experts.pack')
            path = Path(path)
            self.experts_path = path
            reuse = path.exists() and path.stat().st_size == layout.total_bytes
            if reuse:
                self.log(f'[offload.disk] reusing Tier-3 pack {path} ({layout.total_bytes} B)')
            else:
                if path.exists():
                    self.log(f'[offload.disk] existing pack size mismatch; rebuilding {path}')
                self.log(f'[offload.disk] building Tier-3 pack {path} ({layout.total_bytes/2**30:.2f} GiB)')
                self.writer = DiskPackWriter(layout, path)
        else:
            t0 = time.time()
            self.arena = HostArena(list(layout.layer_spans))
            self.log(f'[offload.arena] pinned host arena {self.arena.total_bytes/2**30:.2f} GiB '
                     f'in {time.time()-t0:.2f}s')

    def store_layer(self, L: int, gu_np, dn_np):
        if self.writer is not None:
            self.writer.write_layer(L, gu_np, dn_np)
        elif self.arena is not None:
            self.arena.write_packed(L, gu_np, dn_np)

    def finish(self):
        if self.writer is not None:
            t0 = time.time()
            self.writer.close()
            self.log(f'[offload.disk] pack written in {time.time()-t0:.1f}s')
            self.writer = None
            self.experts_path = self.cfg.experts_path or os.environ.get('WELQ_OFFLOAD_EXPERTS')
            if not self.experts_path:
                self.experts_path = str(Path.cwd() / 'welq_experts.pack')
            self.experts_path = Path(self.experts_path)


class Qwen4Offload:
    """Decode/prefill offload runtime for Qwen4 (pcie / hybrid / disk, static/adaptive)."""

    def __init__(self, eng, cfg: OffloadConfig, mode: str, scan: dict,
                 store: Qwen4OffloadStore, gu_offs, dn_offs,
                 base_reserved_bytes: int, staged_bytes: int,
                 verbose=False, log=None):
        self.eng = eng
        self.cfg = cfg
        self.mode = str(mode)
        self.device = eng.device
        self.layout = scan['layout']
        self.rates_of_layer = np.asarray(scan['rates_of_layer'], dtype=np.int32)
        self.seed_scores = np.asarray(scan['seed_scores'], dtype=np.float32)
        self.gu_offs = [np.asarray(x, dtype=np.int64) for x in gu_offs]
        self.dn_offs = [np.asarray(x, dtype=np.int64) for x in dn_offs]
        self.n_layers = len(self.rates_of_layer)
        self.n_experts = 256
        self.log = log or (lambda s: None)
        if verbose:
            self.log = print
        self.ext = get_offload_ext()
        self.verbose = bool(verbose)
        # budget accounting / cache sizing
        budget = cfg.budget_bytes
        if budget is None:
            props = torch.cuda.get_device_properties(self.device)
            budget = int(props.total_memory * 0.80)
        staging = 2 * ((self.layout.max_layer_bytes + 4095) & ~4095)
        prefill_extra = 1216 * 1024 * 1024  # chunked prefill activation/scratch headroom
        margin = 128 * 1024 * 1024
        cache_budget = int(budget - base_reserved_bytes - staging - prefill_extra - margin)
        self.budget_bytes = int(budget)
        self.base_reserved_bytes = int(base_reserved_bytes)
        self.staging_bytes = int(staging)
        self.prefill_extra = int(prefill_extra)
        self.margin_bytes = int(margin)
        self.staged_bytes_meta = int(staged_bytes)
        # backing source
        self.arena = store.arena
        if self.mode == 'disk':
            self.source = DiskExpertSource(store.experts_path, max_chunk_bytes=786432,
                                           ring_slots=32)
            # bounded pinned range ring for large layer prefetch
            self.source.ensure_range_ring(self.layout.max_layer_bytes + 4096)
            self.backing = 'nvme'
        else:
            self.source = RamExpertSource(self.arena)
            self.backing = 'ram'
        # policy
        pol = str(getattr(cfg, 'policy', None) or os.environ.get('WELQ_OFFLOAD_POLICY', 'adaptive')).lower()
        self.policy = 'static' if pol == 'static' else 'adaptive'
        adaptive = self.policy != 'static'
        self.cache = PerRateCache(
            RATE_GEOMS, self.n_layers, self.n_experts, self.rates_of_layer,
            cache_budget, seed_scores=self.seed_scores, device=self.device,
            adaptive=adaptive, decay=cfg.decay, admit_margin=cfg.admit_margin)
        self.off_gu_gpu, self.off_dn_gpu = self.cache.fill_owner_i32()
        # stats / streams
        self.copy_stream = torch.cuda.Stream()
        self.copy_event = torch.cuda.Event()
        # populate seeded resident slots before any decode hit reads them
        self._seed_preload_s = 0.0
        t_seed = time.perf_counter()
        self._preload_seed_slots()
        self._seed_preload_s = time.perf_counter() - t_seed
        self._seed_reads = int(self.source.n_reads); self._seed_bytes = int(self.source.n_bytes)
        self.source.n_reads = 0; self.source.n_bytes = 0
        self._ids_host = torch.empty(8, dtype=torch.int32, pin_memory=True)
        self._wts_host = torch.empty(8, dtype=torch.float32, pin_memory=True)
        self._xrot_host = torch.empty(2048, dtype=torch.float32, pin_memory=True)
        self._xrot_np = self._xrot_host.numpy()
        self._ypart_host = torch.zeros((8, 2048), dtype=torch.float32, pin_memory=True)
        self._ypart_np = self._ypart_host.numpy()
        self._ypart_fut = [None] * 8
        self._exec = None
        # hybrid CPU path
        self.cpu = None
        if self.mode == 'hybrid':
            self.cpu = cpu_plan(int(cfg.cpu_threads or 0))
            self._tab7 = emit_tab_float(128)
            self._tab10 = emit_tab_float(1024)
            self._exec = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            self._sg1024 = eng.signs[1024].detach().cpu().numpy().astype(np.float32)
            self._sg512 = eng.signs[512].detach().cpu().numpy().astype(np.float32)
            self._sg2048 = eng.signs[2048].detach().cpu().numpy().astype(np.float32)
            self._host_scales = []
            self._scale_base_ptrs = []
            self._k_scale_ptrs = []
            for lay in eng.layers:
                ex = lay['experts']
                arrs = (
                    np.ascontiguousarray(ex['gu_su_cpu'].detach().numpy().astype(np.float32)),
                    np.ascontiguousarray(ex['gu_sv_cpu'].detach().numpy().astype(np.float32)),
                    np.ascontiguousarray(ex['dn_su_cpu'].detach().numpy().astype(np.float32)),
                    np.ascontiguousarray(ex['dn_sv_cpu'].detach().numpy().astype(np.float32)),
                )
                self._host_scales.append(arrs)
                self._scale_base_ptrs.append(tuple(a.ctypes.data for a in arrs))
                self._k_scale_ptrs.append((1024 * 4, 2048 * 4, 2048 * 4, 512 * 4))
            self._cpu_lib = get_cpu_lib('cpu_col256')
            self._xrot_np_ptr = int(self._xrot_np.ctypes.data)
            self._sg_ptrs = (int(self._sg1024.ctypes.data), int(self._sg512.ctypes.data),
                             int(self._sg2048.ctypes.data))
            self._tab_ptrs = {7: int(self._tab7.ctypes.data), 10: int(self._tab10.ctypes.data)}
            self._ypart_ptrs = [int(self._ypart_np.ctypes.data) + a * 2048 * 4 for a in range(8)]
            # calibrated split: CPU handles only misses while host compute stays hidden
            # under GPU layer time; cap=1 by default, overridden by env if measured.
            cap_env = os.environ.get('WELQ_OFFLOAD_CPU_MISSES')
            if cap_env is not None:
                self.cpu_miss_cap = max(0, int(cap_env))
            else:
                self.cpu_miss_cap = 1
            self.cpu_expert_times = {}
        else:
            self.host_scales = None
            self.cpu_miss_cap = 0
        self.cpu_expert_times = {}
        self._prefill_active = False
        self._stage = None
        self._stage_views = None
        self._stage_backup = {}
        self._prefill_layer_done = [None, None]
        self._prefill_copy_done = [None, None]
        self._head_gpu_ready = False
        self.stats = dict(
            mode=self.mode, policy=self.policy, backing=self.backing,
            budget_bytes=self.budget_bytes, base_reserved_bytes=self.base_reserved_bytes,
            cache_bytes=int(self.cache.total_bytes), staging_bytes=self.staging_bytes,
            prefill_extra=self.prefill_extra, margin_bytes=self.margin_bytes,
            cache_fraction_of_payload=round(self.cache.total_bytes / float(self.layout.total_bytes), 4),
            cpu_threads=(self.cpu.nthreads if self.cpu else 0),
            cpu_miss_cap=self.cpu_miss_cap,
        )
        self.decode_steps = 0
        if self.verbose:
            print(f'[offload] mode={self.mode} policy={self.policy} backing={self.backing} '
                  f'budget={self.budget_bytes/2**30:.2f}GiB base={self.base_reserved_bytes/2**30:.2f}GiB '
                  f'cache={self.cache.total_bytes/2**30:.2f}GiB staging={self.staging_bytes/2**30:.2f}GiB '
                  f'slots={self.cache.n_slots.tolist()}', flush=True)

    def _preload_seed_slots(self):
        st = self.copy_stream.cuda_stream
        cnt = 0
        for r in range(self.cache.nrates):
            g = RATE_GEOMS[r]
            for sl in range(int(self.cache.n_slots[r])):
                L = int(self.cache.slot_L[r][sl]); E = int(self.cache.slot_E[r][sl])
                if L < 0:
                    continue
                src_gu = self.layout.layer_off_gu[L] + int(self.gu_offs[L][E]) * 4
                src_dn = self.layout.layer_off_dn[L] + int(self.dn_offs[L][E]) * 4
                dst_gu = self.cache.gu_word_offset(r, sl) * 4
                dst_dn = self.cache.dn_word_offset(r, sl) * 4
                self.source.copy_expert_to_gpu(self.cache.cache, dst_gu, src_gu,
                                               g['gu_bytes'], st)
                self.source.copy_expert_to_gpu(self.cache.cache, dst_dn, src_dn,
                                               g['dn_bytes'], st)
                cnt += 1
                if self.mode == 'disk' and (cnt % 8) == 0:
                    self.copy_stream.synchronize()
        self.copy_stream.synchronize()

    def reset_cache_seed(self):
        torch.cuda.synchronize()
        self.cache.reset_to_seed()
        self.cache.set_decode(True)
        t0 = time.time()
        g, d = self.cache.fill_owner_i32()
        self.off_gu_gpu.copy_(g); self.off_dn_gpu.copy_(d)
        torch.cuda.synchronize()
        self._preload_seed_slots()
        self._seed_preload_s = time.time() - t0
        self._seed_reads = int(self.source.n_reads); self._seed_bytes = int(self.source.n_bytes)
        self.source.n_reads = 0; self.source.n_bytes = 0
        self.decode_steps = 0
        self.cpu_expert_times = {}
        for f in self._ypart_fut:
            pass
        self._ypart_fut = [None] * 8

    # ---- head alias (embed + lm_head) ----
    def ensure_head_gpu(self):
        if self._head_gpu_ready:
            return
        eng = self.eng
        if getattr(eng, 'embed', None) is None and getattr(eng, '_embed_pin', None) is not None:
            ep = eng._embed_pin
            emb = torch.empty((ep.nbytes // 4096, 2048), dtype=torch.int16, device=self.device)
            self.ext.hip_copy_h2d(emb, 0, ep.ptr, ep.nbytes,
                                  torch.cuda.current_stream().cuda_stream)
            eng.embed = emb
        if getattr(eng, 'lm_payload', None) is None and getattr(eng, '_lm_pin', None) is not None:
            lp = eng._lm_pin
            pb = int(eng._lm_payload_bytes)
            sb = int(eng.V) * 2
            pay = torch.empty(pb, dtype=torch.uint8, device=self.device)
            scl = torch.empty(eng.V, dtype=torch.float16, device=self.device)
            st = torch.cuda.current_stream().cuda_stream
            self.ext.hip_copy_h2d(pay, 0, lp.ptr, pb, st)
            self.ext.hip_copy_h2d(scl, 0, lp.ptr + pb, sb, st)
            eng.lm_payload = pay; eng.lm_scales = scl
        self._head_gpu_ready = True

    def prefill_embed_ids(self, id_t):
        eng = self.eng
        if getattr(eng, 'embed', None) is not None:
            return eng.embed.view(torch.bfloat16)[id_t].float()
        ep = eng._embed_pin
        ids = id_t.detach().cpu().numpy().astype(np.int64)
        u16 = np.ctypeslib.as_array((__import__('ctypes').c_uint16 * (ep.nbytes // 2)).from_address(ep.ptr))
        rows = u16.reshape(-1, 2048)[ids]
        f32 = (rows.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(f32)).to(self.device)

    def prefill_lmhead(self, lm_xrot):
        eng = self.eng
        if getattr(eng, 'lm_payload', None) is not None:
            eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, lm_xrot, eng.logits,
                                     eng.V, 1024, eng.argmax_pv, eng.argmax_pi)
            return
        lp = eng._lm_pin
        flat = self._stage_flat
        if flat is None:
            raise RuntimeError('prefill head alias requires active prefill staging buffer')
        pb = int(eng._lm_payload_bytes); sb = int(eng.V) * 2
        total = pb + sb
        assert total <= flat.numel() * 4, (total, flat.numel() * 4)
        st = torch.cuda.current_stream().cuda_stream
        self.ext.hip_copy_h2d(flat, 0, lp.ptr, total, st)
        u8 = flat.view(torch.uint8)
        pay = u8[:pb]
        scl = u8[pb:pb + sb].view(torch.float16)
        eng.ext.lmhead_int6_fast(pay, scl, lm_xrot, eng.logits, eng.V, 1024,
                                 eng.argmax_pv, eng.argmax_pi)

    # ---- offloaded prefill staging ----
    def prefill_begin(self):
        eng = self.eng
        align_bytes = (self.layout.max_layer_bytes + 4095) & ~4095
        words = (2 * align_bytes) // 4
        self._stage_flat = torch.empty(words, dtype=torch.int32, device=self.device)
        self._stage_align_bytes = align_bytes
        self._stage_layer = [-1, -1]
        self._prefill_layer_done = [None, None]
        self._prefill_copy_done = [torch.cuda.Event() for _ in range(2)]
        self._prefill_active = True
        self.prefill_prefetch(0)
        if self.verbose:
            print(f'[offload.prefill] staging {align_bytes/2**30:.2f}GiB x2 aligned', flush=True)

    def _stage_buf(self, parity):
        start_w = parity * (self._stage_align_bytes // 4)
        end_w = start_w + (self._stage_align_bytes // 4)
        return self._stage_flat[start_w:end_w]

    def prefill_prefetch(self, L):
        if not self._prefill_active or L >= self.n_layers:
            return
        parity = L & 1
        # before overwriting parity buffer, wait until compute finished using it
        ev_done = self._prefill_layer_done[parity]
        if ev_done is not None:
            self.copy_stream.wait_event(ev_done)
        buf = self._stage_buf(parity)
        gu_bytes, dn_bytes = self.layout.layer_spans[L]
        dn_dst = ((gu_bytes + 3) // 4) * 4
        self.source.copy_range_to_gpu(buf, 0, self.layout.layer_off_gu[L], gu_bytes,
                                      self.copy_stream.cuda_stream)
        self.source.copy_range_to_gpu(buf, dn_dst, self.layout.layer_off_dn[L], dn_bytes,
                                      self.copy_stream.cuda_stream)
        self._prefill_copy_done[parity].record(self.copy_stream)
        self._stage_layer[parity] = L

    def prefill_activate(self, L, lay):
        parity = L & 1
        torch.cuda.current_stream().wait_event(self._prefill_copy_done[parity])
        buf = self._stage_buf(parity)
        gu_bytes, dn_bytes = self.layout.layer_spans[L]
        gu_words = gu_bytes // 4
        dn_off_words = ((gu_bytes + 3) // 4)
        dn_words = dn_bytes // 4
        ex = lay['experts']
        self._stage_backup[L] = (ex.get('gu_packed'), ex.get('dn_packed'))
        ex['gu_packed'] = buf[:gu_words]
        ex['dn_packed'] = buf[dn_off_words:dn_off_words + dn_words]

    def prefill_release(self, L, lay):
        ex = lay['experts']
        bk = self._stage_backup.pop(L, None)
        if bk is not None:
            ex['gu_packed'], ex['dn_packed'] = bk
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._prefill_layer_done[L & 1] = ev

    def prefill_end(self):
        self._prefill_active = False
        self._stage_flat = None
        self._stage_backup.clear()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        if self.mode == 'disk' and self.source is not None:
            try:
                self.source.release_range_ring()
            except Exception:
                pass

    # ---- decode offload MLP stage ----
    def _compute_cpu_miss(self, li, ae, eid, rate, weight):
        if self.mode != 'hybrid' or self.arena is None:
            return
        g = RATE_GEOMS[rate]
        if g.get('k2', 0):
            return
        gu_off = int(self.gu_offs[li][eid]); dn_off = int(self.dn_offs[li][eid])
        base = int(self.arena.ptr)
        gu_ptr = base + self.layout.layer_off_gu[li] + gu_off * 4
        dn_ptr = base + self.layout.layer_off_dn[li] + dn_off * 4
        sb = self._scale_base_ptrs[li]
        sk = self._k_scale_ptrs[li]
        su_g_p = sb[0] + eid * sk[0]; sv_g_p = sb[1] + eid * sk[1]
        su_d_p = sb[2] + eid * sk[2]; sv_d_p = sb[3] + eid * sk[3]
        tab_p = self._tab_ptrs[g['logn']]
        out_p = self._ypart_ptrs[ae]
        t0c = time.perf_counter()
        self._cpu_lib.cpu_col256_expert(
            gu_ptr, dn_ptr, su_g_p, sv_g_p, su_d_p, sv_d_p, self._xrot_np_ptr,
            self._sg_ptrs[0], self._sg_ptrs[1], self._sg_ptrs[2], tab_p,
            int(g['k']), int(g['L']), float(weight), out_p,
            int(self.cpu.nthreads), self.cpu.ptr, int(self.cpu.nthreads))
        dt_us = (time.perf_counter() - t0c) * 1e6
        self.cpu_expert_times.setdefault(str(rate), []).append(round(dt_us, 1))

    def mlp_layer_forward(self, li, lay, eng):
        ext = eng.ext; ex = lay['experts']; sg = eng.signs
        # start xrot D2H early; sync at router sync below
        self._xrot_host.copy_(eng.xrot_mixed, non_blocking=True)
        ext.dense_multi2_shared_router(lay['shared_gate']['packed'], lay['shared_gate']['su'],
                                       lay['shared_gate']['sv'], sg[512], eng.part_views['shared_gate'],
                                       lay['shared_up']['packed'], lay['shared_up']['su'],
                                       lay['shared_up']['sv'], sg[512], eng.part_views['shared_up'],
                                       eng.xrot_mixed, eng.lut10, 2048,
                                       eng.mixed, lay['router_gate_w'], eng.router_gate_out,
                                       eng.tb_mode, lay['shared_gate']['sk'])
        ext.router_topk(eng.router_logits, eng.top8_ids, eng.top8_w)
        self._ids_host.copy_(eng.top8_ids, non_blocking=True)
        self._wts_host.copy_(eng.top8_w, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        ids = [int(x) for x in self._ids_host.tolist()]
        wts = [float(x) for x in self._wts_host.tolist()]
        # hybrid: cache admits hot misses first; remaining scratch misses can run on CPU
        prep = self.cache.prepare_layer(li, ids, cpu_cap=(self.cpu_miss_cap if self.mode == 'hybrid' else 0))
        self.cache.patch_qwen_i32(self.off_gu_gpu, self.off_dn_gpu, li, prep)
        cpu_ae = [a for a, dec in enumerate(prep['decisions']) if dec == 2]
        # shared MLP epilogue + down (overlaps copy stream)
        ext.mlp_shared_epi_act(eng.part_views['shared_gate'], lay['shared_gate']['su'],
                               eng.part_views['shared_up'], lay['shared_up']['su'],
                               sg[512], sg[512], eng.xrot_act,
                               lay['shared_gate']['sk'], lay['shared_up']['sk'])
        eng._dense_kernel(lay['shared_down'], eng.xrot_act, eng.shared_down,
                          eng.part_views['shared_down'])
        # enqueue GPU miss copies on copy stream, event-gated before gateup kernel
        misses = prep['misses']
        if misses:
            st = self.copy_stream.cuda_stream
            if self.mode == 'disk' and hasattr(self.source, 'copy_batch_to_gpu'):
                items = []
                for m in misses:
                    li_e = m['eid']
                    src_gu = self.layout.layer_off_gu[li] + int(self.gu_offs[li][li_e]) * 4
                    src_dn = self.layout.layer_off_dn[li] + int(self.dn_offs[li][li_e]) * 4
                    items.append((m['gu_byte'], src_gu, m['nbytes_gu']))
                    items.append((m['dn_byte'], src_dn, m['nbytes_dn']))
                self.source.copy_batch_to_gpu(self.cache.cache, items, st)
            else:
                for m in misses:
                    li_e = m['eid']
                    src_gu = self.layout.layer_off_gu[li] + int(self.gu_offs[li][li_e]) * 4
                    src_dn = self.layout.layer_off_dn[li] + int(self.dn_offs[li][li_e]) * 4
                    self.source.copy_expert_to_gpu(self.cache.cache, m['gu_byte'], src_gu,
                                                   m['nbytes_gu'], st)
                    self.source.copy_expert_to_gpu(self.cache.cache, m['dn_byte'], src_dn,
                                                   m['nbytes_dn'], st)
            self.copy_event.record(self.copy_stream)
            torch.cuda.current_stream().wait_event(self.copy_event)
        ext.moe_gateup_split_off(self.cache.cache, self.off_gu_gpu[li], ex['gu_sv'],
                                 eng.xrot_mixed, eng.top8_ids, ex['rate_of'],
                                 eng.y_gu_part, eng.lut7, eng.lut10, eng.tb_mode)
        ext.moe_gateup_epi_prep(eng.y_gu_part, ex['gu_su'], ex['dn_sv'],
                                sg[1024], sg[512], eng.top8_ids, eng.y_gu, eng.xr_down)
        ext.moe_down_fast_off(self.cache.cache, self.off_dn_gpu[li], ex['dn_su'],
                              sg[2048], eng.xr_down, eng.top8_ids, eng.top8_w,
                              ex['rate_of'], eng.y_part, eng.lut7, eng.lut10,
                              eng.tb_mode)
        if cpu_ae:
            for a in cpu_ae:
                self._compute_cpu_miss(li, a, ids[a],
                                       int(self.cache.rates_of_layer[li, ids[a]]), wts[a])
                eng.y_part[a * 2048:(a + 1) * 2048].copy_(self._ypart_host[a], non_blocking=True)
        ext.moe_shared_epi_combine(eng.part_views['shared_down'], lay['shared_down']['su'],
                                   sg[2048], eng.y_part, eng.shared_gate_logit,
                                   eng.h, eng.inj, 2048, lay['shared_down']['sk'])

    # ---- decode token lifecycle / stats ----
    def begin_token(self):
        self.cache.set_decode(True)
        self.cache.begin_decode_token()
        self.decode_steps += 1

    def stats_summary(self):
        s = dict(self.stats)
        s.update(self.cache.summary())
        s['decode_steps'] = self.decode_steps
        s['cpu_expert_times'] = self.cpu_expert_times
        s['seed_preload_s'] = round(float(self._seed_preload_s), 4)
        s['seed_reads'] = int(getattr(self, '_seed_reads', 0))
        s['seed_bytes'] = int(getattr(self, '_seed_bytes', 0))
        if self.source is not None:
            s['source_reads'] = int(self.source.n_reads)
            s['source_bytes'] = int(self.source.n_bytes)
        return s
