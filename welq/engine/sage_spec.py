"""Lossless speculative decode session for Sage-A1.5 (exp168).

Modes:
  off    - K=0 graph decode only
  lookup - deterministic suffix lookup (point-mass drafts) only
  mtp    - native Sage-A1.5 MTP layer drafts only
  auto   - lookup when a >=2-token exact suffix proposal exists, otherwise MTP

All verification is exact: greedy uses target argmax over the MR target forward;
sampled uses Leviathan-Chen exact point-mass acceptance (`welq.spec.lookup.point_mass_accept`).
GDN/attention state rolls back to the accepted prefix with recorded GDN inputs.
"""
from __future__ import annotations
import time, math
import torch
from welq.spec.lookup import (LookupEngine, point_mass_accept, _filtered_probs,
                              _sample_from_probs)


class SageSpecSession:
    def __init__(self, engine, mode='auto', K=4, max_k=8, verbose=False, seed=1234):
        self.eng = engine
        self.mode = str(mode or 'auto').lower()
        assert self.mode in ('off', 'lookup', 'mtp', 'auto'), self.mode
        self.K = max(2, min(int(K), int(engine.max_mr)))
        self.max_k = max(2, min(int(max_k), int(engine.max_mr)))
        self.verbose = bool(verbose)
        self.generator = torch.Generator(device=engine.device)
        self.generator.manual_seed(int(seed))
        self.lookup = LookupEngine(mode='on' if self.mode in ('lookup', 'auto') else 'off',
                                   base_width=min(4, self.max_k), abs_width=self.max_k,
                                   burst_width=self.max_k, offloaded=False)
        self._pending = None
        self._prompt = []
        self.last_hnorm = engine.last_hnorm_spec
        self.stats = dict(rounds=0, drafted=0, accepted=0, k0_steps=0, emitted=0,
                          verify_ms=0.0, draft_ms=0.0)
        self._draft_dev = torch.empty(self.max_k, dtype=torch.int32, device=engine.device)
        self._tok_dev0 = torch.zeros(1, dtype=torch.int32, device=engine.device)
        self._drafts_dev = torch.empty(self.max_k, dtype=torch.int32, device=engine.device)
        self.sampler = None
        self.grammar_session = None

    def set_grammar(self, spec, tokenizer=None, initial_mode='think'):
        if spec is None or spec is False:
            self.grammar_session = None
            return None
        from welq.spec.grammar import GrammarSession
        if isinstance(spec, GrammarSession):
            self.grammar_session = spec
        else:
            self.grammar_session = GrammarSession(
                spec, tokenizer=tokenizer, vocab_size=int(self.eng.V),
                initial_mode=initial_mode,
                think_open_id=248068, think_close_id=248069,
                args_id=248058, tool_calls_id=248058,
                eos_token_ids=(248044, 248046))
        return self.grammar_session

    def _gm(self):
        gs = getattr(self, 'grammar_session', None)
        return gs if (gs is not None and getattr(gs, 'enabled', False)) else None

    def _masked_row(self, logits_row):
        gs = self._gm()
        if gs is None:
            return logits_row
        mask = gs.token_mask(device=self.eng.device)
        if mask is None:
            return logits_row
        return logits_row.masked_fill(~mask, float('-inf'))

    @torch.no_grad()
    def reset(self):
        self.eng.reset_state()
        self._pending = None
        self._prompt = []
        self.lookup.reset([])
        self.stats = dict(rounds=0, drafted=0, accepted=0, k0_steps=0, emitted=0,
                          verify_ms=0.0, draft_ms=0.0)
        return self

    @torch.no_grad()
    def prefill(self, token_ids, chunk_size=128, sync=True):
        ids = [int(t) for t in token_ids]
        assert ids
        self.eng.reset_state()
        self.eng.prefill_chunked(ids, chunk_size=chunk_size,
                                 mtp_prefill=(self.mode in ('auto', 'mtp') and
                                              getattr(self.eng, 'mtp', None) is not None))
        self._prompt = list(ids)
        self.lookup.reset(ids)
        self._pending = None
        self.last_hnorm.copy_(self.eng.hnorm)
        return self

    @torch.no_grad()
    def prefill_embeds(self, token_ids, embeds, chunk_size=8):
        ids = [int(t) for t in token_ids]
        assert ids and embeds.shape[0] == len(ids)
        self.eng.reset_state()
        self.eng.prefill_embeds(ids, embeds, chunk_size=chunk_size)
        self._prompt = list(ids)
        self.lookup.reset(ids)
        self._pending = None
        self.last_hnorm.copy_(self.eng.hnorm)
        return self

    # ---------------- sampling helpers ----------------
    def _sample_from_logits_row(self, logits_row, temperature, top_p, top_k, min_p=0.0):
        p = _filtered_probs(logits_row, temperature=temperature, top_p=top_p, top_k=top_k,
                            min_p=float(min_p or 0.0))
        return int(_sample_from_probs(p, generator=self.generator))

    def _ensure_pending_greedy(self):
        if self._pending is None:
            gs = self._gm()
            if gs is None:
                self._pending = int(self.eng.get_argmax())
            else:
                row = self._masked_row(self.eng.logits)
                self._pending = int(torch.argmax(row).item())
        return self._pending

    def _ensure_pending_sampled(self, temperature, top_p, top_k, min_p=0.0):
        if self._pending is None:
            self._pending = self._sample_from_logits_row(self._masked_row(self.eng.logits),
                                                         temperature, top_p, top_k, min_p=min_p)
        return self._pending

    def _k0_fallback(self, x0, sampled, temperature, top_p, top_k, min_p=0.0):
        self.eng.run_token(x0, use_graph=True, sync=True)
        self.last_hnorm.copy_(self.eng.hnorm)
        gs = self._gm()
        if gs is not None:
            gs.commit_tokens([x0])
            row = self._masked_row(self.eng.logits)
            if sampled:
                self._pending = self._sample_from_logits_row(row, temperature, top_p, top_k,
                                                             min_p=min_p)
            else:
                self._pending = int(torch.argmax(row).item())
        elif sampled:
            self._pending = self._sample_from_logits_row(self.eng.logits, temperature, top_p,
                                                         top_k, min_p=min_p)
        else:
            self._pending = int(self.eng.get_argmax())
        if self.lookup.mode != 'off':
            self.lookup.append([x0])
        self.stats['k0_steps'] += 1
        self.stats['emitted'] += 1
        return [x0], dict(accepted_drafts=0, proposed=0, drafted=0, emitted=1,
                          mode='k0', fused='k0', K=0)

    # ---------------- MTP drafting ----------------
    @torch.no_grad()
    def _draft_mtp(self, x0, K):
        eng = self.eng
        assert eng.mtp is not None, 'MTP checkpoint not loaded'
        K = max(2, min(int(K), self.max_k, eng.max_mr))
        if eng.mtp_graph is None:
            eng.capture_mtp_graph()
        eng.mtp_reset_local()
        eng.mtp_hin.copy_(self.last_hnorm)
        tok = int(x0)
        drafts = []
        for j in range(K):
            eng.set_mtp_emb(tok)
            eng.mtp_graph.replay()
            tok = int(eng.mtp_argmax.item())
            drafts.append(int(tok))
            if j + 1 < K:
                eng.mtp_hin.copy_(eng.mtp_h)
        return drafts

    @torch.no_grad()
    def _round(self, sampled, temperature, top_p, top_k):
        eng = self.eng
        if sampled:
            x0 = self._ensure_pending_sampled(temperature, top_p, top_k)
        else:
            x0 = self._ensure_pending_greedy()
        # select drafts
        drafts = None; fused = 'k0'; proposed = 0
        if self.mode != 'off':
            t_lk = time.perf_counter()
            lk_info = None
            if self.mode in ('lookup', 'auto'):
                if not (self.mode == 'auto' and self._gm() is not None and eng.mtp is not None):
                    lk_info = self.lookup.propose(pending=x0)
            if lk_info is not None and len(lk_info.tokens) >= 2:
                K = min(len(lk_info.tokens), self.max_k, 8)
                drafts = [int(x) for x in lk_info.tokens[:K]]
                fused = lk_info.fused
            elif self.mode in ('mtp', 'auto') and eng.mtp is not None:
                drafts = self._draft_mtp(x0, self.K)
                fused = 'mtp'
            if drafts is not None:
                proposed = len(drafts)
                # need K>=2 rows for forward_batch; drafts always >=2
        gs = self._gm()
        row_masks = None
        if gs is not None and drafts is not None:
            plan = gs.speculative_plan(drafts, pending=x0, device=eng.device)
            drafts = list(plan['drafts'])
            row_masks = plan['row_masks']
            if not plan.get('pending_valid', True):
                drafts = []
        if drafts is None or len(drafts) < 2:
            return self._k0_fallback(x0, sampled, temperature, top_p, top_k)
        K = len(drafts)
        # verify batch tokens [x0, d1 .. d_{K-1}], logits rows predict d1..dK
        batch = [x0] + drafts[:K - 1]
        tv0 = time.perf_counter()
        res = eng.forward_batch(batch, backup=True, use_graph=True)
        logits_rows = res['logits']
        base = res['base']
        if gs is not None and row_masks is not None:
            from welq.spec.grammar import apply_mask_to_logits
            for r_i in range(K):
                if r_i < len(row_masks) and row_masks[r_i] is not None:
                    logits_rows[r_i].masked_fill_(~row_masks[r_i], float('-inf'))
        if not sampled:
            arg = torch.argmax(logits_rows, dim=-1).tolist()
            r = 0
            while r < K and int(arg[r]) == int(drafts[r]):
                r += 1
            if r >= K:
                k_process = K
                emitted = [x0] + drafts[:K - 1]
                pending = drafts[K - 1]
                accepted = K
            else:
                k_process = r + 1
                emitted = [x0] + drafts[:r]
                pending = int(arg[r])
                accepted = r
        else:
            pr = point_mass_accept(logits_rows, drafts, temperature=temperature,
                                   top_p=top_p, top_k=top_k, generator=self.generator)
            if pr.rejected:
                r = int(pr.accepted)
                accepted = r
                k_process = min(r + 1, K)
                emitted = [x0] + drafts[:r]
                pending = int(pr.emitted[-1])
            else:
                accepted = K
                k_process = K
                emitted = [x0] + drafts[:K - 1]
                pending = drafts[K - 1]
        tv1 = time.perf_counter()
        # save hidden of last accepted/processed token before buffers are reused
        kk = max(1, min(k_process, K))
        self.last_hnorm.copy_(res['hnorm'][kk - 1])
        eng.rollback(base, k_process, K)
        self._pending = int(pending)
        if gs is not None:
            gs.commit_tokens([int(x) for x in emitted])
        if self.lookup.mode != 'off':
            self.lookup.append(emitted)
        self.stats['rounds'] += 1
        self.stats['drafted'] += K
        self.stats['accepted'] += accepted
        self.stats['emitted'] += len(emitted)
        self.stats['verify_ms'] += (tv1 - tv0) * 1000.0
        return emitted, dict(accepted_drafts=int(accepted), proposed=int(K), drafted=int(K),
                             emitted=len(emitted), mode=self.mode, fused=fused, K=int(K),
                             rolled=int(k_process))

    @torch.no_grad()
    def step(self, max_tokens=None):
        em, rec = self._round(False, 0.0, 1.0, 0)
        if max_tokens is not None and len(em) > max_tokens:
            em = em[:max_tokens]
        return em, rec

    def _ensure_sampler(self):
        if self.sampler is None:
            from welq.engine.native_sampling import NativeSampler
            self.sampler = NativeSampler(self.eng.ext_q4, self.eng.device)
        return self.sampler

    @torch.no_grad()
    def _torch_sample_row(self, logits_row, temperature, top_p, top_k):
        from welq.engine.spec_sampling import sample_filtered_logits_tensor
        return int(sample_filtered_logits_tensor(logits_row, temperature=temperature,
                                                 top_p=top_p, top_k=top_k,
                                                 generator=self.generator).item())

    @torch.no_grad()
    def _draft_mtp_sampled(self, x0, K, temperature, top_p, top_k):
        eng = self.eng
        sampler = self._ensure_sampler()
        if eng.mtp_graph is None:
            eng.capture_mtp_graph()
        eng.mtp_reset_local()
        eng.mtp_hin.copy_(self.last_hnorm)
        qlog = eng.mtp_qlogits
        drafts = []
        tok = int(x0)
        for j in range(K):
            eng.set_mtp_emb(tok)
            eng.mtp_graph.replay()
            qlog[j].copy_(eng.mtp_logits)
            sampler.sample_row_into_conf(eng.mtp_logits, sampler.tok_buf[j:j + 1],
                                         desc_idx=j, temperature=temperature,
                                         top_p=top_p, top_k=top_k,
                                         generator=self.generator)
            tk = int(sampler.tok_buf[j].item())
            if tk < 0:
                tk = self._torch_sample_row(qlog[j], temperature, top_p, top_k)
            drafts.append(int(tk))
            tok = int(tk)
            if j + 1 < K:
                eng.mtp_hin.copy_(eng.mtp_h)
        return drafts

    @torch.no_grad()
    def _round_sampled_fast(self, temperature, top_p, top_k):
        eng = self.eng
        x0 = self._ensure_pending_sampled(temperature, top_p, top_k)
        gs = self._gm()
        if gs is not None:
            return self._k0_fallback(x0, True, temperature, top_p, top_k)
        sampler = self._ensure_sampler()
        mode = self.mode
        if mode == 'off':
            return self._k0_fallback(x0, True, temperature, top_p, top_k)
        t_lk = time.perf_counter()
        lk_info = None
        if mode in ('lookup', 'auto'):
            lk_info = self.lookup.propose(pending=x0)
        if lk_info is not None and len(lk_info.tokens) >= 2:
            K = min(len(lk_info.tokens), 7)
            drafts = [int(x) for x in lk_info.tokens[:K]]
            fused = lk_info.fused
            # Deterministic guess proposals: sample each target row independently.
            batch = [x0] + drafts
            M = len(batch)
            tv0 = time.perf_counter()
            res = eng.forward_batch(batch, backup=True, use_graph=True)
            logits_rows = res['logits']
            base = res['base']
            buf = sampler.tok_buf[:M]
            for j in range(M):
                sampler.sample_row_into_conf(logits_rows[j], buf[j:j + 1], desc_idx=j,
                                             temperature=temperature, top_p=top_p,
                                             top_k=top_k, generator=self.generator)
            vals = [int(x) for x in buf.tolist()]
            for j in range(M):
                if vals[j] < 0:
                    vals[j] = self._torch_sample_row(logits_rows[j], temperature, top_p, top_k)
            r = 0
            while r < K and int(vals[r]) == int(drafts[r]):
                r += 1
            k_process = r + 1
            emitted = [x0] + drafts[:r]
            pending = int(vals[r])
            tv1 = time.perf_counter()
            self.last_hnorm.copy_(res['hnorm'][r])
            eng.rollback(base, k_process, M)
            self._pending = pending
            if self.lookup.mode != 'off':
                self.lookup.append(emitted)
            self.stats['rounds'] += 1
            self.stats['drafted'] += K
            self.stats['accepted'] += r
            self.stats['emitted'] += len(emitted)
            self.stats['verify_ms'] += (tv1 - tv0) * 1000.0
            return emitted, dict(accepted_drafts=int(r), proposed=int(K), drafted=int(K),
                                 emitted=len(emitted), mode=self.mode, fused=fused, K=int(K),
                                 rolled=k_process, sampled=True)
        if mode in ('mtp', 'auto') and eng.mtp is not None:
            K = self.K
            drafts = self._draft_mtp_sampled(x0, K, temperature, top_p, top_k)
            fused = 'mtp'
            batch = [x0] + drafts
            M = K + 1
            tv0 = time.perf_counter()
            res = eng.forward_batch(batch, backup=True, use_graph=True)
            logits_rows = res['logits']
            base = res['base']
            self._drafts_dev[:K].copy_(torch.tensor(drafts, dtype=torch.int32,
                                                    device=eng.device))
            r = None; bonus = None
            qsts = sampler.q_status[:K].tolist()
            if all(int(x) == 0 for x in qsts):
                sampler.filter_rows_async(logits_rows[:M], temperature=temperature,
                                          top_p=top_p, top_k=top_k)
                rb = sampler.accept_bonus(logits_rows, eng.mtp_qlogits[:K],
                                          self._drafts_dev[:K], K,
                                          temperature=temperature,
                                          generator=self.generator)
                if rb is not None:
                    r, bonus = rb
            if r is None:
                from welq.engine.spec_sampling import spec_accept_and_sample_fast
                r, bonus = spec_accept_and_sample_fast(
                    logits_rows, eng.mtp_qlogits[:K], drafts,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    generator=self.generator)
            r = int(r); bonus = int(bonus)
            tv1 = time.perf_counter()
            k_process = r + 1
            emitted = [x0] + drafts[:r]
            self.last_hnorm.copy_(res['hnorm'][r])
            eng.rollback(base, k_process, M)
            self._pending = bonus
            if self.lookup.mode != 'off':
                self.lookup.append(emitted)
            self.stats['rounds'] += 1
            self.stats['drafted'] += K
            self.stats['accepted'] += r
            self.stats['emitted'] += len(emitted)
            self.stats['verify_ms'] += (tv1 - tv0) * 1000.0
            return emitted, dict(accepted_drafts=int(r), proposed=int(K), drafted=int(K),
                                 emitted=len(emitted), mode=self.mode, fused=fused, K=int(K),
                                 rolled=k_process, sampled=True)
        return self._k0_fallback(x0, True, temperature, top_p, top_k)

    @torch.no_grad()
    def step_sampled(self, temperature=1.0, top_p=1.0, top_k=0, max_tokens=None,
                     min_p=0.0, generator=None):
        if generator is not None:
            self.generator = generator
        mp = float(min_p or 0.0)
        if mp > 0.0:
            # Exact torch min_p path (native sampler has no min_p); K0 lossless step.
            x0 = self._ensure_pending_sampled(float(temperature), float(top_p),
                                             int(top_k or 0), min_p=mp)
            em, rec = self._k0_fallback(x0, True, float(temperature), float(top_p),
                                        int(top_k or 0), min_p=mp)
        else:
            em, rec = self._round_sampled_fast(float(temperature), float(top_p), int(top_k or 0))
        if max_tokens is not None and len(em) > max_tokens:
            em = em[:max_tokens]
        return em, rec
