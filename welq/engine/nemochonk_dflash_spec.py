"""Speculative decode session for NemoChonk using TensorFold DFlash-2 INT8 + suffix lookup.

Greedy and sampled paths are lossless relative to target greedy / filtered sampling
(T, top_p, top_k, min_p).  Drafts are either strong suffix-lookup point masses or
DFlash-2 distributional proposals over its 65,536-token shortlist; verification uses
the existing NemoChonk batch verify path with GDP rollback and target tap ingestion.
"""
from __future__ import annotations
import time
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
        p = torch.where(p >= thr, p, torch.zeros_like(p))
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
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


class NemoChonkDFlashSession:
    def __init__(self, engine, dflash, max_draft=7, lookup=True, verbose=False):
        self.eng = engine
        self.dflash = dflash
        self.max_draft = max(1, min(7, int(max_draft)))
        self.verbose = verbose
        if not engine._moe_full_graph_capable():
            _install_host_verify_fix(engine)
        self.lookup = None
        if lookup:
            from .lookup import LookupEngine
            self.lookup = lookup if isinstance(lookup, LookupEngine) else LookupEngine(
                mode='on', base_width=self.max_draft, abs_width=self.max_draft,
                burst_width=self.max_draft, offloaded=bool(getattr(engine, '_offload_active', True)))
        self.pending = None
        self.pos = 0
        self.prompt_ids = []
        self._seq = []
        self.stats = []
        engine.capture_dflash_taps = True
        # Pre-capture the B=8 (need=7) draft graph and ingest graphs via a dummy call is
        # deferred until first draft so prefill can set the live context first.
        self._draft_graph_warm = False

    def reset_state(self):
        self.eng.reset_state()
        if hasattr(self.dflash, 'reset'):
            self.dflash.reset(0)
        self.pending = None; self.pos = 0; self.prompt_ids = []; self._seq = []
        if self.lookup is not None:
            self.lookup.reset([])
        return self

    @torch.no_grad()
    def prefill_cached(self, ids, sample=False, temperature=1.0, top_p=1.0, top_k=0,
                       min_p=0.0, generator=None, capture_taps=True, **kw):
        ids = [int(x) for x in ids]
        self.eng.reset_state()
        logits, _ = self.eng.prefill_layer_major(ids, capture_taps=bool(capture_taps))
        if hasattr(self.dflash, 'reset'):
            self.dflash.reset(0)
        if capture_taps:
            self.dflash.ingest_ring(0, len(ids))
        if sample:
            p = _filtered_probs_row(logits.detach(), temperature, top_p, top_k, min_p)
            self.pending = int(torch.multinomial(p, 1, generator=generator).item())
        else:
            self.pending = int(logits.argmax().item())
        self.pos = len(ids); self.prompt_ids = ids; self._seq = list(ids)
        if self.lookup is not None:
            self.lookup.reset(ids)
        return self.pending

    def prefill(self, ids, **kw):
        return self.prefill_cached(ids, sample=False, **kw)

    def _finish_round(self, inputs, pos0, P, bonus, lookup, acc, drafted, draft_ms,
                      verify_ms, step_ms, suffix_source, sampled, conf=1.0, sample_ms=0.0):
        emitted = inputs[:P]
        if self.lookup is not None:
            self.lookup.update_round(accepted=int(acc), proposed=int(drafted))
            self.lookup.append(emitted)
        self.dflash.ingest_ring(pos0, P)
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
        return emitted, rec

    @torch.no_grad()
    def _propose_greedy(self, pending):
        pos0 = self.pos
        li = self.lookup.propose(pending) if self.lookup is not None else None
        df_drafts = None; confs = None; draft_ms = 0.0; suffix = 'lookup'
        if li is None:
            t0 = time.perf_counter()
            handle = self.dflash.draft_launch(pending, pos0, need=self.max_draft, selector=False)
            df_drafts, confs, timing = self.dflash.draft_finish(handle)
            draft_ms = (time.perf_counter() - t0) * 1000.0
            if self.lookup is not None:
                li = self.lookup.propose(pending, neural_draft=df_drafts, max_k=self.max_draft)
            if li is not None:
                suffix = li.fused
            else:
                suffix = 'dflash2'
        if li is not None:
            drafts = [int(x) for x in li.tokens][:self.max_draft]
        else:
            K = min(self.max_draft, len(df_drafts))
            drafts = [int(x) for x in df_drafts[:K]]
        K = len(drafts)
        return drafts, df_drafts, confs, draft_ms, suffix

    @torch.no_grad()
    def step_greedy(self):
        t0 = time.perf_counter()
        pending = int(self.pending); pos0 = self.pos
        drafts, df_drafts, confs, draft_ms, suffix = self._propose_greedy(pending)
        K = len(drafts)
        inputs = [pending] + drafts
        snap = self.eng.snapshot_recurrent()
        tv = time.perf_counter()
        rows = self.eng.verify_tokens(inputs, pos0, return_all=True, capture_taps=True)
        torch.cuda.synchronize()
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
    def step_sampled(self, temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=None):
        t0 = time.perf_counter()
        pending = int(self.pending); pos0 = self.pos
        draft_ms = 0.0; ql = None; loc = None; sl = None; suffix = 'dflash2'
        li = self.lookup.propose(pending) if self.lookup is not None else None
        if li is not None:
            drafts = [int(x) for x in li.tokens][:self.max_draft]
            suffix = li.fused
        else:
            td = time.perf_counter()
            handle = self.dflash.draft_distribution_launch(
                pending, pos0, need=self.max_draft, qtemp=1.0, generator=generator)
            df_drafts, ql, loc, sl = self.dflash.draft_distribution_finish(handle)
            draft_ms = (time.perf_counter() - td) * 1000.0
            if self.lookup is not None:
                li = self.lookup.propose(pending, neural_draft=df_drafts, max_k=self.max_draft)
            if li is not None:
                drafts = [int(x) for x in li.tokens][:self.max_draft]
                suffix = li.fused; ql = None
            else:
                drafts = [int(x) for x in df_drafts][:self.max_draft]
        K = len(drafts)
        inputs = [pending] + drafts
        M = len(inputs)
        snap = self.eng.snapshot_recurrent()
        tv = time.perf_counter()
        rows = self.eng.verify_tokens(inputs, pos0, return_all=True, capture_taps=True)
        torch.cuda.synchronize()
        verify_ms = (time.perf_counter() - tv) * 1000.0
        tsample = time.perf_counter()
        p = _filtered_probs_rows(rows, temperature, top_p, top_k, min_p)
        us = torch.rand(K + 1, generator=generator, device=generator.device if generator is not None else p.device).tolist()
        accepted = 0; bonus = None; rejected = False
        if ql is None:
            # point-mass lookup proposals: accept draft d_i with prob p_i[d_i]
            for i in range(K):
                pi = p[i]
                pd = float(pi[drafts[i]].item())
                if float(us[i]) <= pd:
                    accepted += 1; continue
                resid = pi.clone(); resid[drafts[i]] = 0.0
                tot = float(resid.sum().item())
                if tot <= 1e-12:
                    bonus = int(torch.argmax(pi).item())
                else:
                    bonus = int(torch.multinomial(resid / tot, 1, generator=generator).item())
                rejected = True; break
            if not rejected:
                bonus = int(torch.multinomial(p[K], 1, generator=generator).item())
        else:
            # distributional DFlash-2 shortlist proposals q_i over sl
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
        sample_ms = (time.perf_counter() - tsample) * 1000.0
        self.eng.rollback_verify(inputs, pos0, P, snap)
        return self._finish_round(inputs, pos0, P, bonus, None, accepted, K, draft_ms,
                                  verify_ms, (time.perf_counter() - t0) * 1000.0, suffix, True,
                                  sample_ms=sample_ms)


__all__ = ['NemoChonkDFlashSession']
