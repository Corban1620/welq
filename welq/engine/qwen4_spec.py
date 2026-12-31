"""Speculative decode session: native MTP drafting + small-M fused verify + exact rollback.

exp130 adds lossless stochastic speculative sampling (Leviathan-Chen) at any
(temperature>0, top_p, top_k), an optional PrefixStateCache path with split
history/generation-prompt prefill, and startup prewarm support.
"""
from __future__ import annotations
import time, torch
from .qwen4_verify import Qwen4Verify
from .spec_sampling import (filter_probs_logits, spec_accept_and_sample,
                            spec_accept_and_sample_fast, sample_next_token)


class Qwen4SpecSession:
    def __init__(self, engine, mtp, K=2, verbose=False, conf_thresh=None,
                 suffix_draft=False, kmax=None):
        self.eng = engine
        self.mtp = mtp
        self.K = int(K)
        assert 1 <= self.K <= 5
        self.kmax = int(kmax) if kmax is not None else max(self.K, 1)
        assert 1 <= self.kmax <= 5
        self.conf_thresh = None if conf_thresh is None else float(conf_thresh)
        self.conf_schedule = None
        self.suffix_draft = bool(suffix_draft)
        self.suffix = None
        self._seq = []
        if self.suffix_draft:
            from welq.spec.lookup import LookupEngine
            self.suffix = LookupEngine(mode='on', base_width=self.kmax, abs_width=self.kmax,
                                       burst_width=self.kmax, offloaded=False)
        self._fixed = (self.conf_thresh is None and not self.suffix_draft)
        self.M = self.K + 1
        self.verbose = verbose
        self.eng.capture_h_stack = True
        self.verify = {}
        v = Qwen4Verify(engine, self.M, verbose=verbose)
        v.capture_graph()
        v.release_backup_buffers()
        self.ver = v
        self.verify[self.M] = v
        self._graphs_ready = False
        self._defer_tokens = []
        self._defer_h = None
        try:
            from .native_sampling import NativeSampler
            self.sampler = NativeSampler(engine.ext, engine.device)
        except Exception:
            self.sampler = None
        engine.reset_state()
        self.prompt_ids = []
        self.pending = None
        self.stats = []

    @torch.no_grad()
    def _get_ver(self, M):
        M = int(M)
        assert 2 <= M <= 6, M
        v = self.verify.get(M)
        if v is None:
            v = Qwen4Verify(self.eng, M, verbose=False)
            v.capture_graph()
            v.release_backup_buffers()
            self.verify[M] = v
        return v

    @torch.no_grad()
    def _clear_deferred_mtp(self):
        self._defer_tokens = []

    @torch.no_grad()
    def _defer_mtp_front(self, committed_tokens, h_before, ver):
        eng = self.eng
        c = len(committed_tokens)
        if c == 0:
            return
        total = len(self._defer_tokens) + c
        # Bound deferred VRAM: flush in long verbatim-copy runs.
        if total > 512:
            self._flush_deferred_mtp_front()
            total = c
        if self._defer_h is None or self._defer_h.shape[0] < total:
            cap = 512
            old = self._defer_h
            self._defer_h = torch.empty((cap, 8192), dtype=eng.h.dtype, device=eng.device)
            if old is not None and len(self._defer_tokens) > 0:
                self._defer_h[:len(self._defer_tokens)].copy_(old[:len(self._defer_tokens)])
        base = len(self._defer_tokens)
        self._defer_h[base].copy_(h_before.reshape(8192))
        for j in range(1, c):
            self._defer_h[base + j].copy_(ver.h_m[j - 1].reshape(8192))
        self._defer_tokens.extend(int(x) for x in committed_tokens)

    @torch.no_grad()
    def _flush_deferred_mtp_front(self):
        if not self._defer_tokens:
            return
        mtp = self.mtp
        mtp.ensure_cache()
        if mtp.front_graph is None:
            mtp.capture_front_graph()
        n = len(self._defer_tokens)
        for j in range(n):
            mtp.stack.copy_(self._defer_h[j])
            mtp.tok_id.fill_(self._defer_tokens[j])
            mtp.front_graph.replay()
        mtp.stack.copy_(self.eng.h.reshape(8192))
        self._defer_tokens = []

    @torch.no_grad()
    def _sync_mtp_front(self, committed_tokens, h_before, ver):
        mtp = self.mtp
        mtp.ensure_cache()
        if mtp.front_graph is None:
            mtp.capture_front_graph()
        for j, tok in enumerate(committed_tokens):
            if j == 0:
                mtp.stack.copy_(h_before.reshape(8192))
            else:
                mtp.stack.copy_(ver.h_m[j - 1])
            mtp.tok_id.fill_(int(tok))
            mtp.front_graph.replay()
        mtp.stack.copy_(self.eng.h.reshape(8192))

    @torch.no_grad()
    def _ensure_all_vers(self):
        if self._fixed:
            return
        for M in range(2, max(3, self.kmax + 2)):
            self._get_ver(M)

    @torch.no_grad()
    def prewarm(self):
        """Allocate verify backup and capture/prepare MTP graphs (no engine state change)."""
        self._ensure_all_vers()
        self.ver.ensure_backup_buffers()
        self.mtp.ensure_cache()
        self.mtp.prepare_graphs((1, 2, 3, 4, 5))
        self._graphs_ready = True
        self.eng.reset_state()
        self.mtp.reset_state()
        return self

    @torch.no_grad()
    def _ensure_mtp_graphs(self):
        # exp133: verify backup buffers are ensured in step()/prewarm only, so
        # prefill (and vision-offload staging) does not carry ~63 MB of dead backups.
        if not self._graphs_ready:
            self.mtp.prepare_graphs((1, 2, 3, 4, 5))
            self._graphs_ready = True
        else:
            self.mtp.ensure_cache()
        return self

    @torch.no_grad()
    def _cold_segment(self, seg, chunk_size, sync=True):
        eng = self.eng
        mtp = self.mtp
        offload = len(seg) >= 4096 and hasattr(mtp, 'offload_weights')
        if offload:
            mtp.offload_weights()
        eng.prefill_chunked(seg, chunk_size=chunk_size, resume=False)
        if sync:
            torch.cuda.synchronize()
        if offload:
            mtp.reload_weights()
        self._ensure_mtp_graphs()
        assert hasattr(eng, 'last_h_stack') and eng.last_h_stack is not None
        mtp.prefill_prompt(eng.last_h_stack, seg, sync=sync)
        eng.last_h_stack = None
        return self

    @torch.no_grad()
    def _resume_segment(self, seg, chunk_size, sync=True):
        if len(seg) == 0:
            return self
        eng = self.eng
        mtp = self.mtp
        assert self._graphs_ready, 'graphs not ready for cache-hit prefill'
        pos0 = int(eng.pos.item())
        h_prev = eng.h.detach().to(torch.bfloat16).clone()
        eng.prefill_chunked(seg, chunk_size=chunk_size, resume=True)
        if sync:
            torch.cuda.synchronize()
        assert eng.last_h_stack is not None
        mtp.extend_prompt(h_prev, eng.last_h_stack, seg, base_pos=pos0, sync=sync)
        eng.last_h_stack = None
        return self

    @torch.no_grad()
    def _cold_segmented_deferred(self, ids, chunk_size, seg, sync=True):
        """Cold segmented engine prefill with MTP weights offloaded, capturing the full
        trunk h_stack in pinned CPU memory, then one MTP prompt-context prefill pass."""
        eng = self.eng; mtp = self.mtp; L = len(ids)
        offload = L >= 4096 and hasattr(mtp, 'offload_weights')
        if offload:
            mtp.offload_weights()
        h_all = torch.empty((L, 8192), dtype=torch.bfloat16, pin_memory=True)
        pos = 0
        while pos < L:
            end = min(L, pos + seg)
            eng.prefill_chunked(ids[pos:end], chunk_size=chunk_size, resume=(pos > 0))
            hs = eng.last_h_stack
            assert hs is not None
            if hs.device.type == 'cpu':
                h_all[pos:end].copy_(hs)
            else:
                h_all[pos:end].copy_(hs.detach().to('cpu'))
            eng.last_h_stack = None
            del hs
            torch.cuda.synchronize()
            pos = end
        if offload:
            mtp.reload_weights()
            self._ensure_mtp_graphs()
            if hasattr(mtp, 'rebuild_graphs'):
                mtp.rebuild_graphs((self.K,))
        else:
            self._ensure_mtp_graphs()
        mtp.prefill_prompt(h_all, ids, sync=sync)
        eng.last_h_stack = None
        del h_all
        return self

    @torch.no_grad()
    def prefill_cached(self, token_ids, chunk_size=256, cache=None,
                       snapshot_split=None, sync=True, sample=False,
                       temperature=0.6, top_p=0.95, top_k=0, generator=None,
                       segment_size=None, mm=None):
        ids = [int(x) for x in token_ids]
        L = len(ids)
        if L == 0:
            raise ValueError('empty prompt')
        if not self._fixed:
            self._ensure_all_vers()
        self.prompt_ids = ids
        self._clear_deferred_mtp()
        eng = self.eng
        mtp = self.mtp
        mm_on = mm is not None
        if mm_on:
            # multimodal prompt: no prefix-cache reuse (image content is not in ids)
            cache = None
        seg = None if segment_size is None else int(segment_size)
        if mm_on:
            seg = None
        if seg is not None:
            assert seg > 0
        if cache is None:
            split = L
        else:
            split = L if snapshot_split is None or int(snapshot_split) <= 0 else int(snapshot_split)
            assert 1 <= split <= L, (split, L)

        def resume_range(start, end):
            pos = start
            while pos < end:
                nxt = end if seg is None else min(end, pos + seg)
                self._resume_segment(ids[pos:nxt], chunk_size, sync=sync)
                pos = nxt
            return pos

        slot = None
        prefix_len = 0
        if cache is not None:
            slot = cache.find(ids, mtp=mtp)
            if slot is not None:
                prefix_len = int(slot['tokens'].shape[0])
                cache.restore(slot, mtp=mtp)
                cache.hits += 1
            else:
                cache.misses += 1
        if prefix_len == 0:
            eng.reset_state()
            if self._graphs_ready:
                mtp.ensure_cache()
                mtp.reset_state()
            if mm_on:
                eng.prepare_multimodal(ids, **mm)
            if seg is not None and split == L and L >= 4096:
                self._cold_segmented_deferred(ids, chunk_size, seg, sync=sync)
                if cache is not None:
                    cache.save(ids[:L], mtp=mtp, kind='latest')
            else:
                first_end = split if seg is None else min(split, seg)
                self._cold_segment(ids[:first_end], chunk_size, sync=sync)
                cur = first_end
                if cur < split:
                    cur = resume_range(cur, split)
                if cache is not None:
                    cache.save(ids[:split], mtp=mtp,
                               kind=('anchor' if split < L else 'latest'))
                if split < L:
                    resume_range(split, L)
                    if cache is not None:
                        cache.save(ids[:L], mtp=mtp, kind='latest')
        else:
            cur = prefix_len
            if split < L:
                if cur < split:
                    cur = resume_range(cur, split)
                if cur == split and cache is not None:
                    cache.save(ids[:split], mtp=mtp, kind='anchor')
                if cur < L:
                    resume_range(cur, L)
                if cache is not None:
                    cache.save(ids[:L], mtp=mtp, kind='latest')
            else:
                if cur < L:
                    resume_range(cur, L)
                if cache is not None:
                    cache.save(ids[:L], mtp=mtp, kind='latest')
        if sample:
            tok = None
            if self.sampler is not None:
                tok = self.sampler.sample_row(
                    eng.logits, temperature=temperature, top_p=top_p, top_k=top_k,
                    generator=generator)
            if tok is None:
                tok = sample_next_token(
                    eng.logits, temperature=temperature, top_p=top_p, top_k=top_k,
                    generator=generator)
            self.pending = int(tok)
        else:
            self.pending = int(eng.get_argmax())
        self._seq = list(ids)
        if self.suffix is not None:
            self.suffix.reset(ids)
        return self.pending

    @torch.no_grad()
    def prefill(self, token_ids, chunk_size=256, sync=True):
        return self.prefill_cached(token_ids, chunk_size=chunk_size, cache=None,
                                   snapshot_split=None, sync=sync, sample=False)

    @torch.no_grad()
    def step(self):
        if not self._fixed:
            return self._step_hybrid_greedy()
        eng = self.eng; mtp = self.mtp; K = self.K
        self.ver.ensure_backup_buffers()
        mtp.ensure_cache()
        t0 = time.perf_counter()
        mtp.stack.copy_(eng.h.reshape(8192))
        mtp.tok_id.fill_(int(self.pending))
        drafts = mtp.draft_chain(K, sync=True)
        draft_ms = (time.perf_counter() - t0) * 1000.0
        tokens = [int(self.pending)] + [int(x) for x in drafts]
        t1 = time.perf_counter()
        r = self.ver.verify(tokens, sync=True)
        verify_ms = (time.perf_counter() - t1) * 1000.0
        emitted = r['committed']
        bonus = int(r['bonus'])
        t2 = time.perf_counter()
        mtp.post_verify_update(r['accepted_drafts'], K, eng.h, bonus, tokens,
                               verify_h_m=self.ver.h_m, sync=True)
        mtp_ms = (time.perf_counter() - t2) * 1000.0
        self.pending = bonus
        rec = dict(accepted_drafts=int(r['accepted_drafts']), emitted=len(emitted),
                   bonus=bonus, rollback=bool(r['rollback']), draft_ms=round(draft_ms, 4),
                   verify_ms=round(verify_ms, 4), mtp_update_ms=round(mtp_ms, 4),
                   pre_us=r['pre_us'], rollback_us=r['rollback_us'],
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4))
        self.stats.append(rec)
        return emitted, rec

    @torch.no_grad()
    def step_sampled(self, temperature=0.6, top_p=0.95, top_k=0,
                     generator=None, sync=True):
        if not self._fixed:
            return self._step_hybrid_sampled(temperature, top_p, top_k, generator, sync)
        eng = self.eng; mtp = self.mtp; K = self.K
        self.ver.ensure_backup_buffers()
        mtp.ensure_cache()
        t0 = time.perf_counter()
        mtp.stack.copy_(eng.h.reshape(8192))
        mtp.tok_id.fill_(int(self.pending))
        drafts = mtp.draft_sampled_chain(K, temperature=temperature, top_p=top_p,
                                         top_k=top_k, generator=generator, sync=True,
                                         sampler=self.sampler)
        draft_ms = (time.perf_counter() - t0) * 1000.0
        tokens = [int(self.pending)] + [int(x) for x in drafts]
        t1 = time.perf_counter()
        pre_us = self.ver.replay(tokens, sync=False)
        r = None; bonus = None
        if self.sampler is not None and getattr(mtp, 'last_draft_native', False):
            # All kernels below are stream-ordered after the verify graph; the single
            # accept_bonus .tolist() D2H read provides the synchronisation point.
            self.sampler.filter_rows_async(self.ver.logits_m[:self.M], temperature=temperature,
                                           top_p=top_p, top_k=top_k)
            res = self.sampler.accept_bonus(
                self.ver.logits_m, mtp.q_logits[:K], mtp.draft_ids[:K], K,
                temperature=temperature, generator=generator)
            if res is not None:
                r, bonus = res
        if r is None:
            r, bonus = spec_accept_and_sample_fast(
                self.ver.logits_m, mtp.q_logits[:K], drafts, temperature=temperature,
                top_p=top_p, top_k=top_k, generator=generator)
        commit_res = self.ver.commit(tokens, r, bonus, sync=sync)
        verify_ms = (time.perf_counter() - t1) * 1000.0
        emitted = commit_res['committed']
        t2 = time.perf_counter()
        mtp.post_verify_update(r, K, eng.h, bonus, tokens,
                               verify_h_m=self.ver.h_m, sync=True)
        mtp_ms = (time.perf_counter() - t2) * 1000.0
        self.pending = bonus
        rec = dict(accepted_drafts=int(r), emitted=len(emitted), bonus=bonus,
                   rollback=bool(commit_res['rollback']), sampled=True,
                   draft_ms=round(draft_ms, 4), verify_ms=round(verify_ms, 4),
                   mtp_update_ms=round(mtp_ms, 4), pre_us=round(pre_us, 3),
                   rollback_us=commit_res['rollback_us'],
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4))
        self.stats.append(rec)
        return emitted, rec

    @torch.no_grad()
    def _step_hybrid_greedy(self):
        eng = self.eng; mtp = self.mtp
        v0 = self._get_ver(max(2, self.K + 1))
        v0.ensure_backup_buffers()
        mtp.ensure_cache()
        t0 = time.perf_counter()
        mtp.stack.copy_(eng.h.reshape(8192))
        mtp.tok_id.fill_(int(self.pending))
        suffix_used = False; drafts = None; h_before = None
        if self.suffix is not None:
            sd = self.suffix.propose(int(self.pending), max_k=self.kmax)
            if sd:
                drafts = list(sd.tokens); suffix_used = True
        if drafts is None:
            if self._defer_tokens:
                self._flush_deferred_mtp_front()
            if self.conf_thresh is not None:
                drafts = mtp.draft_adaptive(self.kmax, self.conf_thresh, sampled=False,
                                            conf_schedule=getattr(self, 'conf_schedule', None))
            else:
                drafts = mtp.draft_chain(self.K, sync=True)
        draft_ms = (time.perf_counter() - t0) * 1000.0
        Kd = len(drafts)
        tokens = [int(self.pending)] + [int(x) for x in drafts]
        ver = self._get_ver(Kd + 1)
        ver.ensure_backup_buffers()
        if suffix_used:
            h_before = eng.h.detach().clone()
        t1 = time.perf_counter()
        r = ver.verify(tokens, sync=True)
        verify_ms = (time.perf_counter() - t1) * 1000.0
        emitted = r['committed']; bonus = int(r['bonus'])
        t2 = time.perf_counter()
        if suffix_used:
            self._defer_mtp_front(tokens[:len(emitted)], h_before, ver)
        else:
            mtp.post_verify_update(r['accepted_drafts'], Kd, eng.h, bonus, tokens,
                                   verify_h_m=ver.h_m, sync=True)
        mtp_ms = (time.perf_counter() - t2) * 1000.0
        self.pending = bonus
        if self.suffix is not None:
            self.suffix.update_round(accepted=int(r['accepted_drafts']), proposed=int(Kd))
            self.suffix.append(emitted)
            self._seq.extend(emitted)
        rec = dict(accepted_drafts=int(r['accepted_drafts']), emitted=len(emitted),
                   bonus=bonus, rollback=bool(r['rollback']), draft_ms=round(draft_ms, 4),
                   verify_ms=round(verify_ms, 4), mtp_update_ms=round(mtp_ms, 4),
                   pre_us=round(r['pre_us'], 3), rollback_us=round(r['rollback_us'], 1),
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                   K_drafted=int(Kd), suffix_used=bool(suffix_used),
                   suffix_info=(dict(self.suffix.last_info) if (suffix_used and self.suffix is not None and self.suffix.last_info) else None),
                   conf=round(float(getattr(mtp, 'last_conf', 1.0)), 4))
        self.stats.append(rec)
        return emitted, rec

    @torch.no_grad()
    def _step_hybrid_sampled(self, temperature, top_p, top_k, generator, sync):
        eng = self.eng; mtp = self.mtp
        v0 = self._get_ver(max(2, self.K + 1))
        v0.ensure_backup_buffers()
        mtp.ensure_cache()
        t0 = time.perf_counter()
        mtp.stack.copy_(eng.h.reshape(8192))
        mtp.tok_id.fill_(int(self.pending))
        suffix_used = False; drafts = None; h_before = None
        if self.suffix is not None:
            sd = self.suffix.propose(int(self.pending), max_k=self.kmax)
            if sd:
                drafts = list(sd.tokens); suffix_used = True
        if drafts is None:
            if self._defer_tokens:
                self._flush_deferred_mtp_front()
            if self.conf_thresh is not None:
                drafts = mtp.draft_adaptive(self.kmax, self.conf_thresh, sampled=True,
                                            temperature=temperature, top_p=top_p, top_k=top_k,
                                            generator=generator, sampler=self.sampler, sync=True,
                                            conf_schedule=getattr(self, 'conf_schedule', None))
            else:
                drafts = mtp.draft_sampled_chain(self.K, temperature=temperature, top_p=top_p,
                                                 top_k=top_k, generator=generator, sync=True,
                                                 sampler=self.sampler)
        draft_ms = (time.perf_counter() - t0) * 1000.0
        Kd = len(drafts)
        tokens = [int(self.pending)] + [int(x) for x in drafts]
        ver = self._get_ver(Kd + 1)
        ver.ensure_backup_buffers()
        if suffix_used:
            # Deterministic guess proposal: lossless because every emitted token is a direct
            # draw from the target filtered distribution; guesses only decide how many verify
            # rows are sampled/emitted in one round.
            h_before = eng.h.detach().clone()
            t1 = time.perf_counter()
            pre_us = ver.replay(tokens, sync=False)
            M = Kd + 1
            vals = [-1] * M
            if self.sampler is not None:
                buf = self.sampler.tok_buf[:M]
                for j in range(M):
                    self.sampler.sample_row_into_conf(
                        ver.logits_m[j], buf[j:j + 1], desc_idx=j,
                        temperature=temperature, top_p=top_p, top_k=top_k,
                        generator=generator)
                vals = [int(x) for x in buf.tolist()]
            if any(x < 0 for x in vals):
                from .spec_sampling import sample_filtered_logits_tensor
                vals = [int(sample_filtered_logits_tensor(
                    ver.logits_m[j], temperature=temperature, top_p=top_p, top_k=top_k,
                    generator=generator).item()) for j in range(M)]
            r = 0
            while r < Kd and int(vals[r]) == int(drafts[r]):
                r += 1
            bonus = int(vals[r]) if r < Kd else int(vals[Kd])
            commit_res = ver.commit(tokens, r, bonus, sync=False)
            verify_ms = (time.perf_counter() - t1) * 1000.0
            emitted = commit_res['committed']
            t2 = time.perf_counter()
            self._defer_mtp_front(tokens[:len(emitted)], h_before, ver)
            mtp_ms = (time.perf_counter() - t2) * 1000.0
            self.pending = bonus
            self.suffix.update_round(accepted=int(r), proposed=int(Kd))
            self.suffix.append(emitted); self._seq.extend(emitted)
            rec = dict(accepted_drafts=int(r), emitted=len(emitted), bonus=bonus,
                       rollback=bool(commit_res['rollback']), sampled=True,
                       draft_ms=round(draft_ms, 4), verify_ms=round(verify_ms, 4),
                       mtp_update_ms=round(mtp_ms, 4), pre_us=round(pre_us, 3),
                       rollback_us=commit_res['rollback_us'],
                       step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                       K_drafted=int(Kd), suffix_used=True,
                       suffix_info=(dict(self.suffix.last_info) if (self.suffix is not None and self.suffix.last_info) else None),
                       conf=round(float(getattr(mtp, 'last_conf', 1.0)), 4))
            self.stats.append(rec)
            return emitted, rec
        t1 = time.perf_counter()
        pre_us = ver.replay(tokens, sync=False)
        r = None; bonus = None
        if self.sampler is not None and getattr(mtp, 'last_draft_native', False):
            self.sampler.filter_rows_async(ver.logits_m[:Kd + 1], temperature=temperature,
                                           top_p=top_p, top_k=top_k)
            res = self.sampler.accept_bonus(ver.logits_m, mtp.q_logits[:Kd],
                                            mtp.draft_ids[:Kd], Kd,
                                            temperature=temperature, generator=generator)
            if res is not None:
                r, bonus = res
        if r is None:
            r, bonus = spec_accept_and_sample_fast(
                ver.logits_m, mtp.q_logits[:Kd], drafts, temperature=temperature,
                top_p=top_p, top_k=top_k, generator=generator)
        commit_res = ver.commit(tokens, r, bonus, sync=sync)
        verify_ms = (time.perf_counter() - t1) * 1000.0
        emitted = commit_res['committed']
        t2 = time.perf_counter()
        mtp.post_verify_update(int(r), Kd, eng.h, bonus, tokens,
                               verify_h_m=ver.h_m, sync=True)
        mtp_ms = (time.perf_counter() - t2) * 1000.0
        self.pending = bonus
        if self.suffix is not None:
            self.suffix.append(emitted); self._seq.extend(emitted)
        rec = dict(accepted_drafts=int(r), emitted=len(emitted), bonus=bonus,
                   rollback=bool(commit_res['rollback']), sampled=True,
                   draft_ms=round(draft_ms, 4), verify_ms=round(verify_ms, 4),
                   mtp_update_ms=round(mtp_ms, 4), pre_us=round(pre_us, 3),
                   rollback_us=commit_res['rollback_us'],
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                   K_drafted=int(Kd), suffix_used=False,
                   conf=round(float(getattr(mtp, 'last_conf', 1.0)), 4))
        self.stats.append(rec)
        return emitted, rec

    @torch.no_grad()
    def generate(self, n_tokens, max_tokens=None):
        n_target = int(n_tokens) if max_tokens is None else int(max_tokens)
        out = []
        while len(out) < n_target:
            emitted, rec = self.step()
            out.extend(emitted)
        return out[:n_target], self.stats

    @torch.no_grad()
    def generate_sampled(self, n_tokens, temperature=0.6, top_p=0.95, top_k=0,
                         generator=None):
        out = []
        while len(out) < int(n_tokens):
            emitted, rec = self.step_sampled(temperature=temperature, top_p=top_p,
                                             top_k=top_k, generator=generator)
            out.extend(emitted)
        return out[:int(n_tokens)], self.stats
