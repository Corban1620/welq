"""Speculative decode session for NemoChonk using TensorFold DFlash-2 INT8 + suffix lookup.

Greedy and sampled paths are lossless relative to target greedy / filtered sampling
(T, top_p, top_k, min_p).  Drafts are either strong suffix-lookup point masses or
DFlash-2 distributional proposals over its 65,536-token shortlist; verification uses
the existing NemoChonk batch verify path with GDP rollback and target tap ingestion.
"""
from __future__ import annotations
import os
import time
import gc
import torch


def _filtered_probs_row(logits, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    x = logits.float()
    if float(temperature) != 1.0:
        x = x / float(temperature)
    if top_k and int(top_k) > 0 and int(top_k) < int(x.numel()):
        vals, inds = torch.topk(x, int(top_k))
        xf = torch.full_like(x, float('-inf')); xf[inds] = vals
    else:
        xf = x
    p = torch.softmax(xf, -1)
    if min_p and float(min_p) > 0:
        thr = p.amax() * float(min_p)
        p = torch.where(p >= thr, p, torch.zeros_like(p))
        p = p / p.sum().clamp_min(1e-30)
    if top_p and 0.0 < float(top_p) < 1.0:
        vals, order = torch.sort(p, descending=True)
        cum = torch.cumsum(vals, -1)
        keep = (cum - vals) <= float(top_p)
        pv = torch.where(keep, vals, torch.zeros_like(vals))
        pv = pv / pv.sum().clamp_min(1e-30)
        p = torch.zeros_like(p); p.scatter_(-1, order, pv)
    return p


def _filtered_probs_rows(logits, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    if (top_k and int(top_k) > 0) or (top_p and 0.0 < float(top_p) < 1.0):
        return torch.stack([_filtered_probs_row(logits[i], temperature, top_p, top_k, min_p)
                            for i in range(logits.shape[0])], 0)
    x = logits.float()
    if float(temperature) != 1.0:
        x = x / float(temperature)
    p = torch.softmax(x, dim=-1)
    if min_p and float(min_p) > 0:
        thr = p.amax(dim=-1, keepdim=True) * float(min_p)
        p.masked_fill_(p < thr, 0.0)
        p.div_(p.sum(dim=-1, keepdim=True).clamp_min(1e-30))
    return p


def _install_host_verify_fix(eng):
    """Fix multi-chunk scratch overwrite in NemoChonkEngine._ver_moe_host for disk/high-BPW verify.

    The stock host fallback prepares up to 16 unique experts per prepare_decode_layer call into a
    2x16 double-buffered scratch ring; when a verify batch selects >32 unique experts (ordinary for
    M=8, top-10 routing) later chunks overwrite earlier scratch slots while descriptors still point
    at them.  This replacement stages all selected experts (<=80) into bounded GPU ping-pong buffers
    via the offload source and leaves the engine cache untouched, preserving exact target logits.
    """
    if getattr(eng, '_dflash_host_verify_fixed', False):
        return
    import types

    def _ver_moe_host_fixed(self, lay: dict, x_ffn: torch.Tensor, x_sc: torch.Tensor, M: int,
                            xrot_ffn=None, xrot_sc=None) -> torch.Tensor:
        cfg = self.cfg; raw = lay['raw']; eps = cfg.rms_norm_eps; dev = self.dev
        H = 3072
        self._ver_moe_scratch()
        de = lay['dense'].get('ffn.routed_expert_down_proj.weight')
        xr_sc = xrot_sc if (de is not None and de['kind'] == 'welq') else None
        z_in = self._ver_linear(lay, 'ffn.routed_expert_down_proj.weight', x_sc, xrot=xr_sc)
        gl = self._ver_gate_logits[:M]
        gate_w = raw['ffn.gate.weight']; biases = raw['ffn.router_biases']
        for t in range(M):
            self.ext.raw_gemv(x_sc[t].contiguous(), gate_w, gl[t], 512, H)
        ids_dev = self._ver_route_ids_dev[:M]
        wts_dev = self._ver_route_wts_dev[:M]
        for t in range(M):
            self.ext.router_topk10(gl[t], biases, ids_dev[t], wts_dev[t],
                                   float(cfg.moe_routed_scale))
        self._ver_route_ids_pin[:M].copy_(ids_dev, non_blocking=True)
        self._ver_route_wts_pin[:M].copy_(wts_dev, non_blocking=True)
        self._ver_route_evt.record(); self._ver_route_evt.synchronize()
        ids_np = self._ver_route_np_i[:M]
        uniq = sorted({int(e) for e in ids_np.reshape(-1).tolist()})
        assert len(uniq) <= 80
        max_gu = max((int(c['gu_bytes']) for c in self.offload.combos), default=0)
        max_dn = max((int(c['dn_bytes']) for c in self.offload.combos), default=0)
        gu_stride = ((max_gu + 3) // 4) * 4
        dn_stride = ((max_dn + 3) // 4) * 4
        need_gu = len(uniq) * gu_stride
        need_dn = len(uniq) * dn_stride
        gu_buf = getattr(self, '_dflash_host_gu', None)
        dn_buf = getattr(self, '_dflash_host_dn', None)
        if gu_buf is None or gu_buf.numel() < need_gu:
            gu_buf = torch.empty(max(need_gu, 80 * gu_stride), dtype=torch.uint8, device=dev)
            self._dflash_host_gu = gu_buf
        if dn_buf is None or dn_buf.numel() < need_dn:
            dn_buf = torch.empty(max(need_dn, 80 * dn_stride), dtype=torch.uint8, device=dev)
            self._dflash_host_dn = dn_buf
        moe_li = int(self.offload.layer_to_moe[int(lay['L'])])
        stream = torch.cuda.current_stream().cuda_stream
        idx_map = {}
        ncopy = 0
        gu_ptr = {}; dn_ptr = {}
        gu_base = int(gu_buf.data_ptr()); dn_base = int(dn_buf.data_ptr())
        tiered = bool(getattr(self.offload, 'tiered', False))
        for i, eid in enumerate(uniq):
            idx_map[eid] = i
            r = int(self.offload.rates_of_layer[moe_li, eid])
            g = self.offload.combos[r]
            if tiered:
                t, gp, dp = self.offload.source.expert_ptrs(moe_li, eid)
                if t == 2:
                    src_u = self.offload._src_off(moe_li, eid, 'w1')
                    src_d = self.offload._src_off(moe_li, eid, 'w2')
                    self.offload.source.copy_range_to_gpu(gu_buf, i * gu_stride, src_u,
                                                          int(g['gu_bytes']), stream)
                    self.offload.source.copy_range_to_gpu(dn_buf, i * dn_stride, src_d,
                                                          int(g['dn_bytes']), stream)
                    gp = gu_base + i * gu_stride; dp = dn_base + i * dn_stride
                    ncopy += 2
                gu_ptr[eid] = gp; dn_ptr[eid] = dp
            else:
                src_u = self.offload._src_off(moe_li, eid, 'w1')
                src_d = self.offload._src_off(moe_li, eid, 'w2')
                self.offload.source.copy_range_to_gpu(gu_buf, i * gu_stride, src_u,
                                                      int(g['gu_bytes']), stream)
                self.offload.source.copy_range_to_gpu(dn_buf, i * dn_stride, src_d,
                                                      int(g['dn_bytes']), stream)
                ncopy += 2
                if ncopy >= 4:
                    torch.cuda.current_stream().synchronize(); ncopy = 0
        if ncopy:
            torch.cuda.current_stream().synchronize()
        n_exp = M * 10
        if '_ver_desc_t' not in lay:
            lay['_ver_desc_t'] = torch.zeros((80, 16), dtype=torch.int64).pin_memory()
            lay['_ver_desc_np'] = lay['_ver_desc_t'].numpy()
            lay['_ver_desc_dev'] = torch.zeros((80, 16), dtype=torch.int64, device=dev)
        arr = lay['_ver_desc_np']
        xrot_w1 = self._ver_xrot_w1[:M]
        self.ext.prewht_sign(z_in.contiguous(), self.signs[768], xrot_w1, M, 768, 256)
        h_base = self._ver_moe_h_base; x2_base = self._ver_moe_x2_base; y_base = self._ver_moe_y_base
        p1_base = self._ver_moe_p1_base; p2_base = self._ver_moe_p2_base
        p1_stride = self._ver_moe_p1_stride; p2_stride = self._ver_moe_p2_stride
        for t in range(M):
            for s in range(10):
                rank = t * 10 + s
                eid = int(ids_np[t, s]); idx = idx_map[eid]
                stt = self._ver_moe_stt(lay, eid)
                if tiered:
                    pv1_ptr = gu_ptr[eid]; pv2_ptr = dn_ptr[eid]
                else:
                    pv1_ptr = gu_base + idx * gu_stride
                    pv2_ptr = dn_base + idx * dn_stride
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

    eng._ver_moe_host = types.MethodType(_ver_moe_host_fixed, eng)
    eng._dflash_host_verify_fixed = True


SPEC_MODES = ('auto', 'dflash', 'lookup', 'off')
DFLASH_FOOTPRINT_GIB = 0.95
# exp162: trim the speculative dynamic-T1 slab by 32 MiB relative to the
# engine default (32 -> 64 MiB safety) so lookup/dflash/auto sessions stay
# strictly <= 14.800 GiB peak reserved on all three 16 GB tiers.
SPEC_SESSION_SAFETY_MB = 64
SPEC_SESSION_DYN_T1_BUDGET_GIB = '14.80'
SPEC_AUTO_LOOKUP_HEADROOM_GIB = 1.0


def install_spec_session_vram_defaults(env=None, requested='auto'):
    """Install tuned dynamic-T1 budget/safety defaults without overriding explicit env.

    The engine disables dynamic T1 when WELQ_DYN_T1_BUDGET_GIB is unset/0; for
    speculative sessions we default it to 14.80 GiB and the safety margin to
    64 MiB (32 MiB more than the engine default) to keep peak reserved VRAM
    <=14.800 GiB during auto/lookup/dflash runs.
    """
    env = os.environ if env is None else env
    req = str(requested or 'auto').strip().lower()
    if req in ('auto', 'lookup', 'dflash'):
        if not env.get('WELQ_DYN_T1_BUDGET_GIB'):
            env['WELQ_DYN_T1_BUDGET_GIB'] = SPEC_SESSION_DYN_T1_BUDGET_GIB
        if not env.get('WELQ_DYN_T1_SAFETY_MB'):
            env['WELQ_DYN_T1_SAFETY_MB'] = str(SPEC_SESSION_SAFETY_MB)
    return env


def install_spec_runtime_defaults(env=None, requested='auto'):
    """Apply canonical 16 GB speculative runtime defaults before engine construction.

    The v1.0 16 GB spec configuration places T1 at the 6.60 GiB runtime
    reserve and enables the 14.80 GiB dynamic-T1 budget with the 64 MiB safety
    clamp, so the raw post-DFlash headroom on all three tiers is ~0.90 GiB
    (< 1.0 GiB -> auto resolves to lookup).  Explicit environment values win.
    """
    env = os.environ if env is None else env
    req = str(requested or 'auto').strip().lower()
    if req in ('auto', 'lookup', 'dflash'):
        env.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
        env.setdefault('WELQ_DYN_T1_BUDGET_GIB', SPEC_SESSION_DYN_T1_BUDGET_GIB)
        env.setdefault('WELQ_DYN_T1_SAFETY_MB', str(SPEC_SESSION_SAFETY_MB))
        env.setdefault('WELQ_PF_RECENCY_MAX', '0')
        env.setdefault('WELQ_DFLASH_RESERVE', '0')
    return env


def _model_mean_expert_bpw(engine):
    """Mean expert bits-per-weight from checkpoint metadata (no tier names)."""
    try:
        wcfg = getattr(engine, 'wcfg', None) or {}
        lr = wcfg.get('layer_rate_counts') or {}
        num = 0.0; den = 0.0
        for _L, dd in lr.items():
            for d in ('w1', 'w2'):
                for rate_s, cnt in (dd.get(d) or {}).items():
                    num += float(rate_s) * float(cnt); den += float(cnt)
        if den > 0:
            return num / den
    except Exception:
        pass
    return 2.5


def project_post_dflash_dyn_t1_gib(engine, dflash_footprint_gib=None):
    """Return raw projected post-DFlash dynamic-T1 VRAM headroom (GiB).

    raw = max(0, DYN_T1_BUDGET_GIB - current_reserved_GiB - safety_GiB - dflash_footprint_GiB)

    No bitrate/tier normalisation is applied: auto policy is based purely on
    physical post-DFlash headroom.  A previous prompt's dynamic T1 slab is
    excluded from current reservation because it is dropped on reset_state.
    """
    try:
        import torch as _torch
        budget = float(os.environ.get('WELQ_DYN_T1_BUDGET_GIB', '14.80') or 14.80)
        safety = float(os.environ.get('WELQ_DYN_T1_SAFETY_MB',
                                      str(SPEC_SESSION_SAFETY_MB)) or SPEC_SESSION_SAFETY_MB) / 1024.0
        if budget <= 0.0:
            return 0.0
        try:
            _torch.cuda.empty_cache()
        except Exception:
            pass
        cur = float(_torch.cuda.memory_reserved()) / float(2 ** 30)
        dyn_b = float(getattr(engine, '_dyn_t1_bytes', 0.0) or 0.0) / float(2 ** 30)
        if dyn_b > 0.0:
            cur = max(0.0, cur - dyn_b)
        fp = float(DFLASH_FOOTPRINT_GIB if dflash_footprint_gib is None
                   else dflash_footprint_gib)
        return max(0.0, budget - cur - safety - fp)
    except Exception:
        return 0.0


# Explicit descriptive alias for new telemetry/consumers.
raw_post_dflash_headroom_gib = project_post_dflash_dyn_t1_gib


def resolve_spec_mode(engine, requested='auto', dflash_factory=None, projected=None):
    """Resolve clean session-level spec_mode (auto/dflash/lookup/off)."""
    req = str(requested or 'auto').strip().lower()
    if req not in SPEC_MODES:
        raise ValueError(f'unsupported spec_mode {requested!r}; expected one of {SPEC_MODES}')
    if req != 'auto':
        return req
    if dflash_factory is None:
        return 'lookup' if getattr(engine, 'lookup_engine', None) is not None or True else 'dflash'
    threshold = float(os.environ.get('WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB', str(SPEC_AUTO_LOOKUP_HEADROOM_GIB)) or SPEC_AUTO_LOOKUP_HEADROOM_GIB)
    if projected is None:
        projected = project_post_dflash_dyn_t1_gib(engine)
    return 'lookup' if float(projected) < threshold else 'dflash'


class NemoChonkDFlashSession:
    def __init__(self, engine, dflash=None, max_draft=7, lookup=True, verbose=False,
                 dflash_factory=None, spec_mode=None):
        self.eng = engine
        if spec_mode is None:
            # Preserve legacy direct callers: a supplied DFlash/factory means
            # dflash mode; lookup-only sessions can opt in explicitly or via
            # spec_mode='lookup'/'auto'.
            requested = 'dflash' if (dflash is not None or dflash_factory is not None) else (
                'lookup' if lookup else 'off')
        else:
            requested = str(spec_mode).strip().lower()
        if requested not in SPEC_MODES:
            raise ValueError(f'unsupported spec_mode {spec_mode!r}; expected one of {SPEC_MODES}')
        # Production tuned defaults: when unset, use the full 14.80 GiB
        # dynamic-T1 budget and 64 MiB safety clamp; explicit environment
        # values are preserved for reproducible benchmarks.
        install_spec_session_vram_defaults(os.environ, requested)
        self._startup_projected_t1_gib = project_post_dflash_dyn_t1_gib(engine)
        self._startup_raw_headroom_gib = self._startup_projected_t1_gib
        self.spec_mode_requested = requested
        self.requested_spec_mode = requested
        self._dflash_factory = dflash_factory
        self._explicit_dflash = dflash
        self._startup_lookup = bool(lookup)
        self.dflash = dflash if requested != 'lookup' and requested != 'off' else None
        self._lookup_heavy = False
        self._probation_left = 0
        self._dflash_disabled = requested in ('lookup', 'off')
        self._pending_auto = (requested == 'auto')
        self.spec_mode = 'lookup' if requested == 'auto' else requested
        self.resolved_spec_mode = self.spec_mode
        self._lazy_mode = bool(self.spec_mode == 'dflash'
                               and self.dflash is None and dflash_factory is not None)
        # exp160: Lookup burst gating (confirm M4 before M8, cooldown after a
        # rejected M8, exact-anchor requirement for fuzzy drafts) and a rolling
        # break-even M=1 guard that unloads a net-negative DFlash drafter and
        # hands its VRAM to the dynamic T1 slab while keeping Lookup armed.
        self._lookup_confirm = os.environ.get('WELQ_DFLASH_LOOKUP_CONFIRM', '1') != '0'
        self._m8_cooldown_steps = max(0, int(os.environ.get('WELQ_DFLASH_M8_COOLDOWN', '8') or 0))
        self._fuzzy_min_anchor = max(3, int(os.environ.get('WELQ_DFLASH_FUZZY_MIN_ANCHOR', '6') or 6))
        self._m8_cooldown_left = 0
        self._lookup_confirmed = False
        self._force_m1_env = os.environ.get('WELQ_DFLASH_FALLBACK_M1', '0') == '1'
        self._breakeven_enabled = os.environ.get('WELQ_DFLASH_BREAKEVEN', '1') != '0'
        self._breakeven_win = max(2, int(os.environ.get('WELQ_DFLASH_BREAKEVEN_WIN', '12') or 12))
        self._breakeven_margin = float(os.environ.get('WELQ_DFLASH_BREAKEVEN_MARGIN', '1.15') or 1.15)
        self._dflash_hist = []
        self._m1_step_hist = []
        self._m1_step_ms = None
        self._fallback_active = False
        self._m1_calib_done = False
        self.requested_max_draft = max(1, min(7, int(max_draft)))
        off = getattr(engine, 'offload', None)
        self.tiered_offload = bool(getattr(off, 'tiered', False) or
                                   getattr(engine, 'offload_mode', '') == 'tiered')
        # exp158: tiered/host-UVA T2 offload defaults to M=4 (3 draft tokens) and
        # bursts to M=8 (7 drafts) only on strong Lookup NSTRONG>=6 or T1 hit>=92%.
        if self.tiered_offload:
            bd = int(os.environ.get('WELQ_DFLASH_BASE_DRAFT', '3') or 3)
            self.base_draft = max(1, min(bd, 3, self.requested_max_draft))
            self.burst_draft = self.requested_max_draft
        else:
            self.base_draft = self.burst_draft = self.requested_max_draft
        self._initial_base_draft = self.base_draft
        self.adaptive_width = (self.tiered_offload and self.requested_max_draft >= 7
                               and os.environ.get('WELQ_DFLASH_ADAPT', '1') != '0')
        self.agree_burst = os.environ.get('WELQ_DFLASH_AGREE_BURST', '0') == '1'
        self._acc_hist = []
        self._adaptive_ok = False
        self.max_draft = self.burst_draft
        self.verbose = verbose
        if not engine._moe_full_graph_capable():
            _install_host_verify_fix(engine)
        self.lookup = None
        _want_lookup = bool(lookup) or requested in ('lookup', 'auto')
        if _want_lookup:
            from .lookup import LookupEngine
            _nsm_default = 3 if requested in ('lookup', 'auto') else 6
            _nsm = int(os.environ.get('WELQ_DFLASH_NSTRONG_MIN', str(_nsm_default)) or _nsm_default)
            self.lookup = lookup if isinstance(lookup, LookupEngine) else LookupEngine(
                mode='on', nstrong_min=_nsm, medium_min=3,
                base_width=self.base_draft, abs_width=self.burst_draft,
                burst_width=self.burst_draft,
                offloaded=bool(getattr(engine, '_offload_active', True)))
        self.pending = None
        self.pos = 0
        self.prompt_ids = []
        self._seq = []
        self.stats = []
        self._ingest_pending = None
        engine.capture_dflash_taps = bool(dflash is not None)
        self._lookup_heavy = False
        # The speculative session verifies through the M=4/M=8 verify graphs;
        # the single-token decode graph is unused here.  Drop it (and its private
        # graph-pool cache) so the short-prompt dynamic T1 slab can use that VRAM.
        if os.environ.get('WELQ_DFLASH_RELEASE_K0', '0') != '0' and hasattr(engine, 'release_decode_graph'):
            try:
                engine.release_decode_graph()
            except Exception:
                pass
        if (os.environ.get('WELQ_DFLASH_PREWARM_VERIFY', '1') != '0'
                and hasattr(engine, 'warm_verify_graphs')):
            try:
                engine.warm_verify_graphs()
            except Exception:
                pass
        if self._pending_auto:
            resolved = resolve_spec_mode(engine, 'auto', dflash_factory=dflash_factory,
                                         projected=self._startup_projected_t1_gib)
            if resolved == 'dflash' and dflash_factory is None and self._explicit_dflash is None:
                resolved = 'lookup'
            self.spec_mode = resolved
            self.resolved_spec_mode = resolved
            self.dflash = self._explicit_dflash if resolved == 'dflash' else None
            self._dflash_disabled = resolved != 'dflash'
            self._lazy_mode = bool(resolved == 'dflash' and self.dflash is None
                                   and dflash_factory is not None)
            self._pending_auto = False
            engine.capture_dflash_taps = bool(self.dflash is not None)
        self.raw_post_dflash_headroom_gib = self._startup_raw_headroom_gib
        self.projected_post_dflash_t1_gib = self._startup_raw_headroom_gib
        self.model_mean_expert_bpw = _model_mean_expert_bpw(engine)
        # Warm the neural-draft graph for the configured base width before the
        # first timed fallback round (avoids first-use graph capture latency).
        self._recent_strong = []
        self._adapt_base_strong = (self.tiered_offload
                                   and os.environ.get('WELQ_DFLASH_ADAPT_STRONG', '1') != '0')
        if self.dflash is not None and hasattr(self.dflash, 'prewarm_graph'):
            self._prewarm_dflash_graphs()
        # Load the rare point-mass rejection / multinomial kernels once, before
        # the timed decode loop, so the first Lookup burst does not pay HIP's
        # lazy module-load latency.  Use the full vocab shape (the 4K dummy used
        # to miss a one-time ~7 ms large-vocab kernel load on the first round).
        try:
            V = int(engine.cfg.vocab_size)
            rows = torch.randn((8, V), dtype=torch.float32, device=engine.dev)
            pp = _filtered_probs_rows(rows, 1.0, 1.0, 0, 0.005)
            di = torch.zeros((7,), dtype=torch.long, device=engine.dev)
            _ = pp[:7].gather(1, di[:, None]).squeeze(1)
            gen_w = torch.Generator(device=engine.dev).manual_seed(7)
            usd = torch.zeros((7,), dtype=torch.float32, device=engine.dev)
            _ = (usd <= pp[0]).all().item()
            _ = torch.multinomial(pp[7], 1, generator=gen_w).item()
            rz = pp[7].clone(); rz[0] = 0.0
            if float(rz.sum().item()) <= 1e-12:
                _ = torch.argmax(pp[7]).item()
            else:
                _ = torch.multinomial(rz, 1, generator=gen_w).item()
            del rows, pp, di, usd, rz
        except Exception:
            pass
        # Pre-capture the B=8 (need=7) draft graph and ingest graphs via a dummy call is
        # deferred until first draft so prefill can set the live context first.
        self._draft_graph_warm = False

    def spec_telemetry(self):
        """Consistent speculation metadata for CLI/server/bench telemetry."""
        req = getattr(self, 'requested_spec_mode', getattr(self, 'spec_mode_requested', None))
        res = getattr(self, 'resolved_spec_mode', None)
        if res is None:
            res = getattr(self, 'spec_mode', None)
        return dict(
            requested_spec_mode=req,
            resolved_spec_mode=res,
            spec_mode_requested=req,
            spec_mode=res,
            raw_post_dflash_headroom_gib=float(getattr(self, 'raw_post_dflash_headroom_gib', 0.0)),
            projected_post_dflash_t1_gib=float(getattr(self, 'projected_post_dflash_t1_gib', 0.0)),
            lookup_enabled=bool(getattr(self, 'lookup', None) is not None),
            dflash_loaded=bool(getattr(self, 'dflash', None) is not None),
        )

    def _prewarm_dflash_graphs(self):
        if self.dflash is None or not hasattr(self.dflash, 'prewarm_graph'):
            return
        try:
            self.dflash.prewarm_graph(self.base_draft)
            if self._adapt_base_strong and self.base_draft < 3:
                self.dflash.prewarm_graph(3)
        except Exception:
            pass

    def _free_taps_ring(self):
        try:
            self.eng._dflash_taps_ring = None
        except Exception:
            pass

    def _unload_dflash(self):
        """Free DFlash-2 weights/graphs/taps so a Lookup-heavy prompt gets their VRAM as T1."""
        self.dflash = None
        self._ingest_pending = None
        self._free_taps_ring()
        # Keep eng._graph_pool alive: it is shared with the retained decode
        # graph, and reuse lets a later prompt's DFlash reload reuse pool memory.
        self.eng.capture_dflash_taps = False
        self._ingest_pending = None
        self._probation_left = 0
        self._dflash_disabled = True
        gc.collect()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass

    def _create_dflash_only(self):
        if self.dflash is not None:
            return True
        if (self._dflash_factory is None or getattr(self, '_dflash_disabled', False)
                or getattr(self, 'spec_mode', 'dflash') != 'dflash'):
            return False
        # Reclaim the expendable base T1 slab (~0.9 GiB) into the pinned T2
        # arena before loading DFlash so retained decode/verify graphs plus a
        # prompt reload fit under the 16 GB budget; dynamic T1 regrows after
        # prefill/session unload.
        need_reserve = (os.environ.get('WELQ_DFLASH_KEEP_RESIDENT', '1') == '0'
                        or bool(getattr(self.eng, '_dflash_needs_reserve', False)))
        if need_reserve:
            try:
                if hasattr(self.eng, 'reserve_for_dflash'):
                    self.eng.reserve_for_dflash(False)
            except Exception:
                pass
            try:
                self.eng._dflash_needs_reserve = False
            except Exception:
                pass
        self.dflash = self._dflash_factory()
        self._prewarm_dflash_graphs()
        self.eng.capture_dflash_taps = True
        return True

    def _load_dflash_for_prompt(self, ids):
        """(Re)create DFlash-2 for a non-Lookup-heavy prompt inside its free T1 budget."""
        if self.dflash is not None:
            return True
        if (self._dflash_factory is None or getattr(self, '_dflash_disabled', False)
                or getattr(self, 'spec_mode', 'dflash') != 'dflash'):
            return False
        try:
            self.eng._drop_dynamic_t1()
        except Exception:
            pass
        gc.collect()
        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass
        if not self._create_dflash_only():
            return False
        try:
            if hasattr(self.dflash, 'reset'):
                self.dflash.reset(0)
            self.dflash.ingest_ring(0, len(ids))
        except Exception:
            pass
        try:
            self.eng._maybe_expand_t1_short(len(ids))
        except Exception:
            pass
        return True

    def _reset_guard_state(self):
        self._m8_cooldown_left = 0
        self._lookup_confirmed = False
        self._dflash_hist = []
        self._m1_step_hist = []
        self._m1_step_ms = None
        self._fallback_active = False
        self._m1_calib_done = False

    def reset_state(self):
        self.eng.reset_state()
        self._dflash_disabled = getattr(self, 'spec_mode', 'dflash') != 'dflash'
        if self.dflash is not None and hasattr(self.dflash, 'reset'):
            self.dflash.reset(0)
        self.pending = None; self.pos = 0; self.prompt_ids = []; self._seq = []
        self._ingest_pending = None
        if hasattr(self, '_initial_base_draft'):
            self.base_draft = self._initial_base_draft
        self._acc_hist = []
        self._recent_strong = []
        self._adaptive_ok = False
        self._lookup_heavy = False
        self._probation_left = 0
        if hasattr(self, '_m1_step_ms'):
            self._reset_guard_state()
        if self.lookup is not None:
            self.lookup.reset([])
        return self

    @torch.no_grad()
    def prefill_cached(self, ids, sample=False, temperature=1.0, top_p=1.0, top_k=0,
                       min_p=0.0, generator=None, capture_taps=True, **kw):
        ids = [int(x) for x in ids]
        self.eng.reset_state()
        if (not getattr(self.eng, 'captured', False)
                and hasattr(self.eng, 'capture_graph')):
            try:
                self.eng.capture_graph()
            except Exception:
                pass
        if hasattr(self, '_initial_base_draft'):
            self.base_draft = self._initial_base_draft
        if self.lookup is not None:
            from .lookup import LookupEngine
            _nsm_default = 3 if getattr(self, 'spec_mode', 'dflash') == 'lookup' else 6
            nsm_env = int(os.environ.get('WELQ_DFLASH_NSTRONG_MIN', str(_nsm_default)) or _nsm_default)
            self.lookup = LookupEngine(
                mode='on', nstrong_min=nsm_env, medium_min=3,
                base_width=max(1, self.base_draft), abs_width=self.burst_draft,
                burst_width=self.burst_draft,
                ngram_sizes=(32, 24, 16, 8, 6, 4, 3, 2, 1),
                offloaded=bool(getattr(self.eng, '_offload_active', True)))
            self.agree_burst = os.environ.get('WELQ_DFLASH_AGREE_BURST', '0') == '1'
        self._acc_hist = []
        self._recent_strong = []
        self._adaptive_ok = bool(self.adaptive_width and len(ids) <= 64)
        short_prompt = len(ids) <= int(os.environ.get('WELQ_DFLASH_LAZY_SHORT', '64') or 64)
        self._lookup_heavy = False
        self._probation_left = 0
        self._dflash_disabled = getattr(self, 'spec_mode', 'dflash') != 'dflash'
        if hasattr(self, '_m1_step_ms'):
            self._reset_guard_state()
        if self._lazy_mode:
            # Keep the draft model resident through prefill and warmup so the
            # measured trajectory/RNG is identical to a normal DFlash session.
            if self.dflash is None:
                try:
                    self.eng._drop_dynamic_t1()
                except Exception:
                    pass
                self._create_dflash_only()
            self.eng.capture_dflash_taps = bool(self.dflash is not None)
            if not short_prompt:
                # After 4 warmup rounds, switch a Lookup-heavy long prompt to
                # DFlash-free decode and hand the draft VRAM to the T1 slab.
                self._probation_left = int(os.environ.get('WELQ_DFLASH_PROBATION', '4') or 4)
        else:
            if self.dflash is not None:
                self.eng.capture_dflash_taps = True
            else:
                self.eng.capture_dflash_taps = False
        logits, _ = self.eng.prefill_layer_major(
            ids, capture_taps=bool(self.dflash is not None or self._probation_left > 0))
        if sample:
            p = _filtered_probs_row(logits.detach(), temperature, top_p, top_k, min_p)
            self.pending = int(torch.multinomial(p, 1, generator=generator).item())
        else:
            self.pending = int(logits.argmax().item())
        self.pos = len(ids); self.prompt_ids = ids; self._seq = list(ids)
        if self.lookup is not None:
            self.lookup.reset(ids)
        if self.dflash is not None:
            if hasattr(self.dflash, 'reset'):
                self.dflash.reset(0)
            try:
                self.dflash.ingest_ring(0, len(ids))
            except Exception:
                pass
            if os.environ.get('WELQ_DFLASH_PREWARM_DRAFT', '1') != '0' and self._probation_left <= 0:
                try:
                    self.dflash.draft_distribution(self.pending, self.pos, need=self.base_draft,
                                                   qtemp=1.0, generator=None)
                except Exception:
                    pass
        self._ingest_pending = None
        # Measure target M=1 decode time for the break-even guard without
        # advancing the sampled trajectory or consuming generator RNG.
        if self.dflash is not None and hasattr(self, '_m1_step_ms'):
            self._calibrate_m1_step(self.pos, self.pending if self.pending is not None else 0)
        return self.pending

    def prefill(self, ids, **kw):
        return self.prefill_cached(ids, sample=False, **kw)

    def _t1_hit_pct(self):
        if not self.tiered_offload:
            return 100.0
        off = getattr(self.eng, 'offload', None)
        ta = getattr(off, 'tier_access', None) if off is not None else None
        if not ta:
            return 0.0
        tot = sum(int(x) for x in ta)
        return (100.0 * float(ta[0]) / float(tot)) if tot > 0 else 0.0

    def _snap(self, M: int):
        if hasattr(self.eng, 'verify_needs_snapshot') and not self.eng.verify_needs_snapshot(int(M)):
            return None
        return self.eng.snapshot_recurrent()

    def _fit_width(self, drafts, width):
        """Pad short Lookup drafts to the scheduled M=4/M=8 width with padding token 0.

        Padding is lossless: every padded token is still a valid target-verified draft
        (greedy accepts only matching argmax tokens; sampled point-mass rejection uses
        the same target residual), while keeping the captured M=4/M=8 verify graph on
        the fast path instead of an eager M=5..7 fallback.  The burst condition itself
        is still decided solely by NSTRONG>=6 or T1 hit>=92%."""
        out = [int(x) for x in drafts[:int(width)]]
        if len(out) < int(width):
            out.extend([0] * (int(width) - len(out)))
        return out

    def _lookup_probe(self, pending, neural_draft=None, max_k=None):
        """Query Lookup and decide dynamic draft width.

        Returns (LookupInfo|None, width, strong_nstrong6, t1_burst, matched)."""
        if self.lookup is None:
            t1_burst = bool(self.tiered_offload and self._t1_hit_pct() >= 92.0)
            width = self.burst_draft if ((not self.tiered_offload) or t1_burst) else self.base_draft
            return None, int(width), False, t1_burst, 0
        mk = int(max_k if max_k is not None else self.burst_draft)
        li = self.lookup.propose(pending, neural_draft=neural_draft, max_k=mk)
        if (li is None and (getattr(self, '_lookup_heavy', False)
                            or getattr(self, '_fallback_active', False)
                            or getattr(self, 'spec_mode', '') == 'lookup')
                and self.dflash is None and self.lookup is not None
                and os.environ.get('WELQ_DFLASH_RELAX_LOOKUP', '0') == '1'):
            # Lookup-heavy prompt with no resident drafter: fall back to 1-2
            # token suffix matches as lossless point-mass drafts (verified by
            # the same target residual, so any match quality is safe).
            old_ns = self.lookup.nstrong_min; old_mm = self.lookup.medium_min
            try:
                self.lookup.nstrong_min = 1; self.lookup.medium_min = 1
                li = self.lookup.propose(pending, neural_draft=None, max_k=mk)
            except Exception:
                li = None
            finally:
                self.lookup.nstrong_min = old_ns; self.lookup.medium_min = old_mm
        if (li is None and (getattr(self, '_lookup_heavy', False)
                            or getattr(self, '_fallback_active', False)
                            or getattr(self, 'spec_mode', '') == 'lookup')
                and self.dflash is None and self.lookup is not None
                and os.environ.get('WELQ_DFLASH_FUZZY', '1') == '1'):
            # Edit-tolerant suffix lookup: if the exact suffix including pending
            # fails (e.g. one substituted digit in repeated code), match the
            # suffix BEFORE pending and skip the prompt's substituted token.
            # exp160: require a longer exact anchor and never burst straight to
            # M=8 from a fuzzy match (drafts stay point-mass target-verified).
            try:
                seq = self.lookup._seq
                rr = self.lookup.matcher.query_raw(seq, int(mk) + 1)
            except Exception:
                rr = None
            fuzzy_anchor = max(3, int(getattr(self, '_fuzzy_min_anchor', 3) or 3))
            if rr is not None:
                toks, mlen = rr
                if int(mlen) >= fuzzy_anchor and len(toks) >= 2:
                    fz = [int(x) for x in toks[1:1 + int(mk)]]
                    if fz:
                        from .lookup import LookupInfo
                        self.lookup.last_info = dict(
                            n=int(mlen), cont=len(fz) + 1, strength='strong',
                            fused='lookup', k=int(mk), tokens=list(fz), fuzzy=True)
                        li = LookupInfo(tokens=list(fz), matched=int(mlen),
                                        strength='strong', fused='lookup', width=len(fz))
        info = self.lookup.last_info or {}
        matched = int(info.get('n', 0) or 0)
        strength = getattr(li, 'strength', None) if li is not None else None
        # LookupEngine already applied its nstrong_min threshold.  Full >=6
        # suffix matches justify the M=8 burst; 3-5 matches use the M=4 rung.
        is_fuzzy = bool(info.get('fuzzy'))
        strong6 = bool(li is not None and strength == 'strong' and matched >= 6)
        strong_small = bool(li is not None and strength == 'strong' and matched >= 3)
        if (getattr(self, 'agree_burst', False) and li is not None
                and strength == 'medium_agree' and matched >= 3):
            strong_small = True
        strong = bool(strong6 or strong_small)
        t1_burst = bool(self.tiered_offload and self._t1_hit_pct() >= 92.0)
        cold = int(getattr(self, '_m8_cooldown_left', 0) or 0)
        confirm = bool(getattr(self, '_lookup_confirm', False))
        confirmed = bool(getattr(self, '_lookup_confirmed', False))
        # exp160: M=2 -> M=4 -> M=8 ladder.  A >=6 exact suffix anchor is a
        # confirmed hit and may burst to M=8; a fuzzy match never jumps to M8
        # (capped at M=4, or M8 only after a confirmed M=4 hit), and a rejected
        # M=8 (accepted <= 1) arms a cooldown that suppresses M8.
        cold_ok = cold <= 0
        if not self.tiered_offload:
            width = self.burst_draft
        elif t1_burst:
            width = self.burst_draft
        elif is_fuzzy:
            width = (self.burst_draft
                     if (cold_ok and confirm and confirmed and strong6)
                     else min(3, self.burst_draft))
        elif strong6:
            width = self.burst_draft if cold_ok else min(3, self.burst_draft)
        elif strong_small:
            width = min(3, self.burst_draft)
        else:
            width = self.base_draft
        return li, int(width), strong, t1_burst, matched

    def _calibrate_m1_step(self, pos0, token=0):
        """Measure steady target-only M=1 decode step time without RNG use.

        Used by the rolling break-even guard as step_ms(M=1).  The retained
        decode graph is replayed for a few dummy tokens (first replay is cold);
        snapshot/restore keeps GDP state and position unchanged, and later real
        tokens overwrite the causal KV slots before they are ever attended.
        """
        eng = self.eng
        if not (getattr(eng, 'captured', False)
                and getattr(eng, 'graph', None) is not None):
            return None
        snap = None
        try:
            if hasattr(eng, 'snapshot_recurrent'):
                snap = eng.snapshot_recurrent()
        except Exception:
            snap = None
        try:
            tok = int(token)
            times = []
            for i in range(4):
                t0 = time.perf_counter()
                eng.step(tok, use_graph=True)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if i > 0:
                    times.append(dt)
            if snap is not None and hasattr(eng, 'restore_recurrent'):
                eng.restore_recurrent(snap)
            try:
                eng.pos = int(pos0)
            except Exception:
                pass
            val = float(sum(times) / max(1, len(times))) if times else float(dt)
            self._m1_step_ms = val
            self._m1_step_hist = [val]
            self._m1_calib_done = True
            return val
        except Exception:
            return None

    def _m1_needs_calib(self):
        return bool(getattr(self, '_breakeven_enabled', False)
                    and self.dflash is not None
                    and not getattr(self, '_fallback_active', False)
                    and not getattr(self, '_m1_calib_done', False))

    def _should_force_m1(self, strong, t1_burst):
        if strong or t1_burst:
            return False
        if getattr(self, '_fallback_active', False):
            return True
        if (getattr(self, '_force_m1_env', False)
                and os.environ.get('WELQ_DFLASH_FALLBACK_M1', '0') == '1'):
            return True
        return self._m1_needs_calib()

    def _run_target_m1_sampled(self, pending, pos0, temperature, top_p, top_k, min_p,
                               generator):
        """One exact target-only sampled step (pending token -> next bonus)."""
        t0 = time.perf_counter()
        eng = self.eng
        fallback = bool(getattr(self, '_fallback_active', False))
        cap_taps = bool((self.dflash is not None and not fallback)
                        or self._probation_left > 0)
        use_fast = ((self.dflash is None or fallback)
                    and self._probation_left <= 0
                    and not cap_taps
                    and getattr(eng, 'captured', False)
                    and getattr(eng, 'graph', None) is not None)
        if use_fast:
            ev0 = getattr(self, '_m1_ev0', None)
            if ev0 is None:
                try:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    self._m1_ev0 = ev0; self._m1_ev1 = ev1
                except Exception:
                    ev0 = None; ev1 = None
            else:
                ev1 = self._m1_ev1
            if ev0 is not None:
                ev0.record()
            eng.step(int(pending), use_graph=True)
            if ev0 is not None:
                ev1.record()
            ts = time.perf_counter()
            p = _filtered_probs_row(eng.logits.detach(), temperature, top_p, top_k, min_p)
            bonus = int(torch.multinomial(p, 1, generator=generator).item())
            wall_sample = (time.perf_counter() - ts) * 1000.0
            if ev0 is not None:
                try:
                    verify_ms = float(ev0.elapsed_time(ev1))
                except Exception:
                    verify_ms = 0.0
            else:
                verify_ms = 0.0
            sample_ms = max(0.0, wall_sample - verify_ms)
            return self._finish_round([pending], pos0, 1, bonus, None, 0, 0,
                                      0.0, verify_ms,
                                      (time.perf_counter() - t0) * 1000.0,
                                      'target_m1', True, sample_ms=sample_ms)
        snap = self._snap(1)
        tv = time.perf_counter()
        rows = eng.verify_tokens([pending], pos0, return_all=True, capture_taps=cap_taps)
        if hasattr(eng, 'dyn_refit_observe'):
            try:
                eng.dyn_refit_observe(1)
            except Exception:
                pass
        verify_wall = (time.perf_counter() - tv) * 1000.0
        ts = time.perf_counter()
        p = _filtered_probs_row(rows[0], temperature, top_p, top_k, min_p)
        bonus = int(torch.multinomial(p, 1, generator=generator).item())
        sample_ms = (time.perf_counter() - ts) * 1000.0
        verify_ms = max(0.0, verify_wall - 0.0)
        eng.rollback_verify([pending], pos0, 1, snap)
        return self._finish_round([pending], pos0, 1, bonus, None, 0, 0,
                                  0.0, verify_ms, (time.perf_counter() - t0) * 1000.0,
                                  'target_m1', True, sample_ms=sample_ms)

    def _trigger_m1_fallback(self):
        self._fallback_active = True
        self._dflash_hist = []
        self._probation_left = 0
        if os.environ.get('WELQ_DFLASH_KEEP_RESIDENT', '1') != '0':
            # Stop using DFlash for the rest of this prompt but keep its
            # weights/graphs resident to avoid graph-pool churn and OOM on the
            # next prompt's prefill; the next prompt resets and may use it again.
            self.eng.capture_dflash_taps = False
            return
        if self.dflash is not None:
            self._unload_dflash()
        self._dflash_disabled = True
        try:
            self.eng._drop_dynamic_t1()
        except Exception:
            pass
        try:
            self.eng._maybe_expand_t1_short(self.pos)
        except Exception:
            pass

    def _update_guard(self, rec, suffix_source, acc, drafted, emitted):
        """Update M8 cooldown/confirmation and the rolling M=1 break-even guard."""
        # The rolling M=1 fallback targets the T=1 sampled regression; greedy
        # decoding keeps the locked M=2 DFlash path (parity only, no RNG).
        if not bool(rec.get('sampled', True)):
            return
        verify_ms = float(rec.get('verify_ms', 0.0) or 0.0)
        step_ms = float(rec.get('step_ms', 0.0) or 0.0)
        if suffix_source == 'target_m1' and step_ms > 0.0:
            hist = getattr(self, '_m1_step_hist', None)
            if hist is None:
                hist = []; self._m1_step_hist = hist
            hist.append(step_ms)
            if len(hist) > 8:
                del hist[:-8]
            self._m1_step_ms = sum(hist) / float(len(hist))
            if self.dflash is not None and not getattr(self, '_fallback_active', False):
                self._m1_calib_done = True
            return
        if (suffix_source == 'dflash2' and int(drafted) > 0
                and not getattr(self, '_fallback_active', False)):
            hist = getattr(self, '_dflash_hist', None)
            if hist is None:
                hist = []; self._dflash_hist = hist
            hist.append((verify_ms, float(rec.get('draft_ms', 0.0) or 0.0),
                         step_ms, float(emitted), int(acc), int(drafted)))
            win = max(2, int(getattr(self, '_breakeven_win', 8) or 8))
            if len(hist) > max(win, 16):
                del hist[:-max(win, 16)]
            if (getattr(self, '_breakeven_enabled', False)
                    and self.dflash is not None
                    and self._m1_step_ms is not None
                    and len(hist) >= win):
                recent = hist[-win:]
                mean_verify = sum(h[0] for h in recent) / float(win)
                mean_tau = sum(h[3] for h in recent) / float(win)
                margin = float(getattr(self, '_breakeven_margin', 1.0) or 1.0)
                threshold = (mean_verify / max(self._m1_step_ms, 1e-6)) * margin
                if mean_tau < threshold:
                    self._trigger_m1_fallback()

    def _flush_dflash_ingest(self):
        """Feed deferred target-tap tokens into the DFlash draft context."""
        if self.dflash is None:
            self._ingest_pending = None
            return
        p = getattr(self, '_ingest_pending', None)
        if p is None:
            return
        start, end = p
        if end > start:
            self.dflash.ingest_ring(int(start), int(end - start))
        self._ingest_pending = None

    def _after_round_regime(self):
        if not self._lazy_mode or self._probation_left <= 0:
            return
        self._probation_left -= 1
        if self._probation_left > 0:
            return
        heavy = False
        if self.lookup is not None:
            try:
                li = self.lookup.propose(int(self.pending), max_k=self.burst_draft)
                heavy = bool(li is not None
                             and getattr(li, 'strength', None) in ('strong', 'medium_agree'))
            except Exception:
                heavy = False
        # Also treat a strong recent Lookup run as lookup-heavy.
        if sum(self._recent_strong[-4:]) >= 3:
            heavy = True
        self._lookup_heavy = heavy
        if heavy:
            self.base_draft = 3
            if self.lookup is not None:
                self.lookup.base_width = 3
            if self.dflash is not None:
                self._unload_dflash()
            else:
                self._free_taps_ring()
            self.eng.capture_dflash_taps = False
            # Lookup-heavy copy prompt: also release the retained single-token
            # decode graph so the dynamic T1 slab grows into that VRAM; the next
            # prompt's prefill recaptures the graph before reloading DFlash.
            try:
                if hasattr(self.eng, 'release_decode_graph') and getattr(self.eng, 'captured', False):
                    self.eng.release_decode_graph()
                    self.eng._dflash_needs_reserve = True
            except Exception:
                pass
            # Hand the freed draft weights/ring VRAM to a larger dynamic T1 slab.
            try:
                self.eng._drop_dynamic_t1()
                self.eng._maybe_expand_t1_short(self.pos)
            except Exception:
                pass
        else:
            if self.dflash is None:
                self._load_dflash_for_prompt(self._seq)
            self.eng.capture_dflash_taps = bool(self.dflash is not None)

    def _finish_round(self, inputs, pos0, P, bonus, lookup, acc, drafted, draft_ms,
                      verify_ms, step_ms, suffix_source, sampled, conf=1.0, sample_ms=0.0):
        emitted = inputs[:P]
        if self.lookup is not None:
            self.lookup.update_round(accepted=int(acc), proposed=int(drafted))
            self.lookup.append(emitted)
        p = getattr(self, '_ingest_pending', None)
        if self.dflash is None:
            self._ingest_pending = None
        elif p is None:
            self._ingest_pending = [int(pos0), int(pos0) + int(P)]
        else:
            # emitted positions are contiguous across accepted rounds
            if int(p[1]) == int(pos0):
                p[1] = int(pos0) + int(P)
            else:
                self._flush_dflash_ingest()
                self._ingest_pending = [int(pos0), int(pos0) + int(P)]
        if (self.dflash is not None and p is not None and self._ingest_pending
                and self._ingest_pending[1] - self._ingest_pending[0] >= 4096):
            self._flush_dflash_ingest()
        self.pos = pos0 + P
        self.pending = int(bonus)
        self._seq.extend(emitted)
        lk = self.lookup.stats() if self.lookup is not None else {}
        lr = int(lk.get('rounds', 0)); lh = int(lk.get('copy_hits', 0))
        rec = dict(accepted_drafts=int(acc), emitted=len(emitted), bonus=int(bonus),
                   K_drafted=int(drafted), M=len(inputs), rows_round=P, conf=float(conf),
                   draft_ms=round(float(draft_ms), 4), verify_ms=round(float(verify_ms), 4),
                   sample_ms=round(float(sample_ms), 4), step_ms=round(float(step_ms), 4),
                   tau=len(emitted), sampled=bool(sampled), suffix_source=suffix_source,
                   lookup_rounds=lr, lookup_copy_hits=lh, lookup_misses=max(0, lr - lh),
                   lookup_accepted=int(lk.get('accepted', 0)),
                   lookup_calls=int(lk.get('lookup_calls', 0)))
        off = getattr(self.eng, 'offload', None)
        if off is not None:
            cs = off.cache.stats
            rec['cache_hits'] = int(cs.get('hits', 0))
            rec['cache_misses'] = int(cs.get('misses', 0))
        if off is not None and hasattr(off, 'tier_access'):
            ta = off.tier_access
            rec['tier_access'] = [int(ta[0]), int(ta[1]), int(ta[2])]
        self.stats.append(rec)
        # Code-Edit / repeated-copy prompts hit strong Lookup nearly every
        # round; promote the fallback base width from M=2 to M=4 so the rare
        # neural gap rounds pay one wider verify instead of two M=2 rounds.
        if getattr(self, '_adapt_base_strong', False):
            is_strong = (int(drafted) >= 3 and suffix_source in ('lookup', 'agree'))
            self._recent_strong.append(1 if is_strong else 0)
            if len(self._recent_strong) > 6:
                self._recent_strong = self._recent_strong[-6:]
            if (len(self._recent_strong) >= 4 and self.base_draft < 3
                    and sum(self._recent_strong[-4:]) >= 4):
                self.base_draft = 3
                if self.lookup is not None:
                    self.lookup.base_width = 3
        if (getattr(self, '_adaptive_ok', False) and suffix_source == 'dflash2'
                and int(drafted) > 0 and self.base_draft == 2):
            self._acc_hist.append(int(acc))
            if len(self._acc_hist) >= 4:
                avg = sum(self._acc_hist) / float(len(self._acc_hist))
                if avg < 0.85:
                    self.base_draft = 1
                    if self.lookup is not None:
                        self.lookup.base_width = 1
                    self._acc_hist = []
                elif len(self._acc_hist) >= 12:
                    self._acc_hist = self._acc_hist[-8:]
        # exp160: update Lookup confirmation/cooldown and the rolling M=1 guard.
        confirm_mode = bool(getattr(self, '_lookup_confirm', False))
        if confirm_mode:
            if int(getattr(self, '_m8_cooldown_left', 0) or 0) > 0:
                self._m8_cooldown_left = int(self._m8_cooldown_left) - 1
            is_lk = suffix_source in ('lookup', 'agree')
            if is_lk and int(drafted) > 0:
                if int(acc) >= int(drafted):
                    self._lookup_confirmed = True
                elif int(drafted) >= 7 and int(acc) <= 1:
                    self._lookup_confirmed = False
                    self._m8_cooldown_left = int(getattr(self, '_m8_cooldown_steps', 8) or 0)
                elif int(acc) == 0:
                    self._lookup_confirmed = False
        if hasattr(self, '_dflash_hist'):
            self._update_guard(rec, suffix_source, int(acc), int(drafted), len(emitted))
        self._after_round_regime()
        return emitted, rec

    @torch.no_grad()
    def _propose_greedy(self, pending):
        pos0 = self.pos
        li, width, strong, t1_burst, matched = self._lookup_probe(pending)
        if self._should_force_m1(strong, t1_burst):
            return [], None, None, 0.0, 'target_m1'
        df_drafts = None; confs = None; draft_ms = 0.0; suffix = 'lookup'
        if li is None and self.dflash is None:
            if self._probation_left <= 0 and not self._lookup_heavy:
                self._load_dflash_for_prompt(self._seq)
            if self.dflash is None:
                return [], None, None, 0.0, 'target_m1'
        if li is None:
            self._flush_dflash_ingest()
            t0 = time.perf_counter()
            handle = self.dflash.draft_launch(pending, pos0, need=width, selector=False)
            df_drafts, confs, timing = self.dflash.draft_finish(handle)
            draft_ms = (time.perf_counter() - t0) * 1000.0
            if self.lookup is not None:
                li2, w2, strong2, t1b2, m2 = self._lookup_probe(
                    pending, neural_draft=df_drafts, max_k=self.burst_draft)
                if li2 is not None:
                    li = li2; width = min(width, w2) if self.tiered_offload and not (strong2 or t1b2) else w2
                    suffix = li2.fused
                else:
                    suffix = 'dflash2'
            else:
                suffix = 'dflash2'
        if li is not None:
            drafts = self._fit_width(li.tokens, width)
        else:
            drafts = self._fit_width(df_drafts or [], width)
        K = len(drafts)
        return drafts, df_drafts, confs, draft_ms, suffix

    @torch.no_grad()
    def step_greedy(self):
        t0 = time.perf_counter()
        pending = int(self.pending); pos0 = self.pos
        drafts, df_drafts, confs, draft_ms, suffix = self._propose_greedy(pending)
        K = len(drafts)
        if (K == 0 and self.dflash is None
                and self._probation_left <= 0
                and getattr(self.eng, 'captured', False)
                and getattr(self.eng, 'graph', None) is not None):
            tv = time.perf_counter()
            self.eng.step(pending, use_graph=True)
            bonus = int(self.eng.get_argmax())
            verify_ms = (time.perf_counter() - tv) * 1000.0
            em, rec = self._finish_round([pending], pos0, 1, bonus, None, 0, 0,
                                         draft_ms, verify_ms,
                                         (time.perf_counter() - t0) * 1000.0,
                                         'target_m1', False, 1.0)
            return em, rec
        inputs = [pending] + drafts
        snap = self._snap(len(inputs))
        tv = time.perf_counter()
        cap_taps = bool((self.dflash is not None and not getattr(self, '_fallback_active', False)) or self._probation_left > 0)
        rows = self.eng.verify_tokens(inputs, pos0, return_all=True, capture_taps=cap_taps)
        torch.cuda.synchronize()
        if hasattr(self.eng, 'dyn_refit_observe'):
            self.eng.dyn_refit_observe(len(inputs))
        verify_ms = (time.perf_counter() - tv) * 1000.0
        targ = [int(x) for x in rows.argmax(dim=-1).tolist()]
        acc = 0
        for r in range(K):
            if targ[r] == drafts[r]:
                acc += 1
            else:
                break
        if acc == K:
            P = K + 1; bonus = targ[K]
        else:
            P = acc + 1; bonus = targ[acc]
        self.eng.rollback_verify(inputs, pos0, P, snap)
        conf = float(confs[K - 1]) if confs is not None and len(confs) >= max(1, K) else 1.0
        return self._finish_round(inputs, pos0, P, bonus, None, acc, K, draft_ms, verify_ms,
                                  (time.perf_counter() - t0) * 1000.0, suffix, False, conf)

    @torch.no_grad()
    def step_sampled(self, temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=None,
                     max_new=None):
        t0 = time.perf_counter()
        pending = int(self.pending); pos0 = self.pos
        if max_new is not None and int(max_new) <= 1:
            # The pending token was already sampled by the previous round.
            # Emitting it as the final requested output needs no next-token
            # verification or bonus draw.
            if self.lookup is not None:
                self.lookup.append([pending])
            self._seq.append(pending)
            self.pos = pos0 + 1
            rec = dict(accepted_drafts=0, emitted=1, bonus=0, K_drafted=0, M=0,
                       draft_ms=0.0, verify_ms=0.0, sample_ms=0.0, step_ms=0.0,
                       tau=1, sampled=True, suffix_source='pending')
            self.stats.append(rec)
            return [pending], rec
        draft_ms = 0.0; ql = None; loc = None; sl = None; suffix = 'dflash2'
        li, width, strong, t1_burst, matched = self._lookup_probe(pending)
        if self._should_force_m1(strong, t1_burst):
            # Calibration / rolling break-even fallback: one exact target-only
            # step.  When DFlash is gone this uses the retained decode graph.
            return self._run_target_m1_sampled(pending, pos0, temperature, top_p,
                                              top_k, min_p, generator)
        if li is None and self.dflash is None:
            if (getattr(self, 'spec_mode', 'dflash') == 'dflash'
                    and self._probation_left <= 0 and not self._lookup_heavy):
                self._load_dflash_for_prompt(self._seq)
        if li is None and self.dflash is None:
            return self._run_target_m1_sampled(pending, pos0, temperature, top_p,
                                              top_k, min_p, generator)
        if li is not None:
            drafts = self._fit_width(li.tokens, width)
            suffix = li.fused
        else:
            self._flush_dflash_ingest()
            td = time.perf_counter()
            handle = self.dflash.draft_distribution_launch(
                pending, pos0, need=width, qtemp=1.0, generator=generator)
            df_drafts, ql, loc, sl = self.dflash.draft_distribution_finish(handle)
            draft_ms = (time.perf_counter() - td) * 1000.0
            if self.lookup is not None:
                li2, w2, strong2, t1b2, m2 = self._lookup_probe(
                    pending, neural_draft=df_drafts, max_k=self.burst_draft)
                if li2 is not None:
                    # if second probe with neural draft escapes to a strong match, w2 may burst
                    if strong2 or t1b2:
                        width = w2
                    drafts = self._fit_width(li2.tokens, width)
                    suffix = li2.fused; ql = None
                else:
                    drafts = self._fit_width(df_drafts, width)
            else:
                drafts = self._fit_width(df_drafts, width)
        K = len(drafts)
        if max_new is not None:
            rem = int(max_new)
            cap = 7 if rem >= 8 else (3 if rem >= 4 else 1)
            if K > cap:
                drafts = drafts[:cap]
                K = cap
        inputs = [pending] + drafts
        M = len(inputs)
        snap = self._snap(len(inputs))
        tv = time.perf_counter()
        ev0 = getattr(self, '_ver_ev0', None)
        if ev0 is None:
            try:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                self._ver_ev0 = ev0; self._ver_ev1 = ev1
            except Exception:
                ev0 = None; ev1 = None
        else:
            ev1 = self._ver_ev1
        cap_taps = bool((self.dflash is not None and not getattr(self, '_fallback_active', False)) or self._probation_left > 0)
        if ev0 is not None:
            ev0.record()
        rows = self.eng.verify_tokens(inputs, pos0, return_all=True, capture_taps=cap_taps)
        if ev0 is not None:
            ev1.record()
        if hasattr(self.eng, 'dyn_refit_observe'):
            self.eng.dyn_refit_observe(len(inputs))
        verify_ms = (time.perf_counter() - tv) * 1000.0
        tsample = time.perf_counter()
        p = _filtered_probs_rows(rows, temperature, top_p, top_k, min_p)
        # Keep the uniform draws on device: tolist() would add an extra full
        # GPU->CPU sync before the acceptance check on every round.
        us_dev = torch.rand(K + 1, generator=generator,
                            device=generator.device if generator is not None else p.device)
        accepted = 0; bonus = None; rejected = False
        if ql is None:
            # point-mass lookup proposals: accept draft d_i with prob p_i[d_i].
            # Check all K acceptances in one tiny gather/all so the common
            # strong-Lookup all-accept round costs one sync instead of K syncs.
            draft_idx = torch.tensor(drafts[:K], dtype=torch.long, device=p.device)
            pvals = p[:K].gather(1, draft_idx[:, None]).squeeze(1)
            accmask = us_dev[:K] <= pvals
            if K == 0 or bool(accmask.all().item()):
                accepted = K
                bonus = int(torch.multinomial(p[K], 1, generator=generator).item())
            else:
                mask_host = accmask.tolist()
                bad = next(i for i, ok in enumerate(mask_host) if not ok)
                accepted = bad
                rejected = True
                pi = p[bad]
                resid = pi.clone(); resid[drafts[bad]] = 0.0
                # torch.multinomial accepts unnormalized non-negative weights;
                # avoid an extra division kernel on the rejection path.
                if float(resid.sum().item()) <= 1e-12:
                    bonus = int(torch.argmax(pi).item())
                else:
                    bonus = int(torch.multinomial(resid, 1, generator=generator).item())
        else:
            # distributional DFlash-2 shortlist proposals q_i over sl
            us = us_dev.tolist()
            qsc = ql.float()
            qprob = torch.softmax(qsc, dim=-1)
            sl_ids = sl.to(device=p.device, dtype=torch.long)
            for i in range(K):
                pi = p[i]
                d = int(drafts[i])
                loc_i = int(loc[i].item())
                qi = float(qprob[i, loc_i].item())
                pd = float(pi[d].item())
                ratio = min(1.0, pd / max(qi, 1e-30)) if qi > 0 else (1.0 if pd > 0 else 0.0)
                if float(us[i]) <= ratio:
                    accepted += 1; continue
                # exact residual (p_i - q_i)_+ normalized
                qfull = torch.zeros_like(pi)
                qfull.index_copy_(0, sl_ids, qprob[i])
                resid = (pi - qfull).clamp_min(0.0)
                tot = float(resid.sum().item())
                if tot <= 1e-12:
                    resid = pi; tot = float(resid.sum().item())
                bonus = int(torch.multinomial(resid / max(tot, 1e-30), 1, generator=generator).item())
                rejected = True; break
            if not rejected:
                bonus = int(torch.multinomial(p[K], 1, generator=generator).item())
        if rejected:
            P = accepted + 1
        else:
            P = K + 1
        wall_sample = (time.perf_counter() - tsample) * 1000.0
        if ev0 is not None:
            try:
                verify_ms = float(ev0.elapsed_time(ev1))
            except Exception:
                pass
        sample_ms = max(0.0, wall_sample - verify_ms)
        self.eng.rollback_verify(inputs, pos0, P, snap)
        return self._finish_round(inputs, pos0, P, bonus, None, accepted, K, draft_ms,
                                  verify_ms, (time.perf_counter() - t0) * 1000.0, suffix, True,
                                  sample_ms=sample_ms)


__all__ = ['NemoChonkDFlashSession']
