"""Speculative decode session for DFlash-2 / DMTP (exp137).

Modes:
  dflash2 : one parallel 7-token DFlash-2 draft block per round (or DSpark-truncated
            to M in 2..8 via cumulative selector confidence survival).
  dmtp    : one native mtp_welq.pt step proposes T1, DFlash-2 proposes T2..T7
            (conditioned on predecessor T1), verified by the same M-row graph.

Both greedy (T=0) and sampled (T>0, top_p) paths are lossless: greedy accepts
token-for-token target argmax; sampled uses Leviathan-Chen rejection with q from
the filtered MTP distribution for T1 and deterministic delta proposals for DFlash
rows, plus exact delta/residual sampling for the bonus token.
"""
from __future__ import annotations
import math, time
from pathlib import Path
import torch
from .qwen4_verify import Qwen4Verify
from .spec_sampling import (filter_probs_logits, sample_next_token,
                            sample_filtered_logits_tensor)


class Qwen4DFlashSession:
    def __init__(self, engine, dflash2, mtp=None, spec_mode='dflash2',
                 dspark_thresh=None, verbose=False):
        self.eng = engine
        self.dflash = dflash2
        self.mtp = mtp
        self.spec_mode = str(spec_mode).lower()
        assert self.spec_mode in ('dflash2', 'dmtp')
        if self.spec_mode == 'dmtp':
            assert mtp is not None, 'dmtp requires mtp_welq.pt'
        self.verbose = verbose
        self.dspark_thresh = None if dspark_thresh is None else float(dspark_thresh)
        self.max_draft = int(self.dflash.draft_len)
        assert self.max_draft == 7
        self.verify = {}
        self.ver = None
        self.pending = None
        self.prompt_ids = []
        self.stats = []
        self._seq = []
        self._draft_cpu = torch.zeros(8, dtype=torch.int32).pin_memory()
        self._draft_np = self._draft_cpu.numpy()
        self._draft_dev = torch.zeros(8, dtype=torch.int32, device=engine.device)
        self._fixed = False
        self.eng.capture_dflash_taps = True
        if self.mtp is not None:
            self.eng.capture_h_stack = True
        self._graphs_ready = False
        try:
            from .native_sampling import NativeSampler
            self.sampler = NativeSampler(engine.ext, engine.device, max_rows=8)
        except Exception:
            self.sampler = None
        engine.reset_state()

    # ---------------- verify graphs ----------------
    @torch.no_grad()
    def _get_ver(self, M):
        M = int(M)
        assert 2 <= M <= 8, M
        v = self.verify.get(M)
        if v is None:
            v = Qwen4Verify(self.eng, M, verbose=False, capture_taps=True)
            v.capture_graph()
            v.release_backup_buffers()
            self.verify[M] = v
        return v

    @torch.no_grad()
    def prewarm(self, all_m=True):
        Ms = range(2, 9) if all_m else (8,)
        for M in Ms:
            v = self._get_ver(M)
            v.ensure_backup_buffers()
        self.dflash.capture_graph()
        if self.mtp is not None:
            self.mtp.ensure_cache()
            self.mtp.prepare_graphs((1,))
        self._graphs_ready = True
        self.eng.reset_state()
        if self.mtp is not None:
            self.mtp.reset_state()
        return self

    def _ensure_mtp_graphs(self):
        if self.mtp is None:
            return
        self.mtp.ensure_cache()
        if 1 not in self.mtp.chain_graphs or self.mtp.graph is None:
            self.mtp.prepare_graphs((1,))
        if self.mtp.front_graph is None:
            self.mtp.capture_front_graph()

    # ---------------- prefill ----------------
    @torch.no_grad()
    def prefill_cached(self, token_ids, chunk_size=256, cache=None,
                       snapshot_split=None, sync=True, sample=False,
                       temperature=0.6, top_p=0.95, top_k=0, generator=None,
                       segment_size=None, mm=None):
        ids = [int(x) for x in token_ids]
        if not ids:
            raise ValueError('empty prompt')
        # All verify graphs must be captured before prefill: Qwen4Verify.capture_graph()
        # resets engine state for warmup/capture and must not run mid-generation.
        if self.dspark_thresh is None:
            self._get_ver(8).ensure_backup_buffers()
        else:
            for M in range(2, 9):
                self._get_ver(M).ensure_backup_buffers()
        if hasattr(self.eng, 'ensure_head_gpu'):
            self.eng.ensure_head_gpu()  # DFlash draft graph needs target INT6 lm_head
        self.dflash.capture_graph()
        if cache is not None:
            # DFlash context cache is not part of PrefixStateCache; always cold prefill.
            cache = None
        eng = self.eng
        eng.reset_state()
        if self.mtp is not None:
            self.mtp.ensure_cache()
            self.mtp.reset_state()
        if mm is not None:
            eng.prepare_multimodal(ids, **mm)
        self.dflash.reset_context()
        eng.last_dflash_taps = None
        # Long-context prefill: temporarily offload draft weights (~0.79 GiB) so the
        # 32K INT4 engine prefill fits headroom; reload + recapture draft graph after.
        long_prefill = len(ids) >= 4096 or bool(getattr(self.eng, '_dflash_prefill_offload', False))
        seg_eff = None
        if self.mtp is None:
            seg_eff = int(segment_size) if segment_size else (1024 if long_prefill else None)
        if long_prefill:
            self.dflash.offload_weights()
        if seg_eff and len(ids) > seg_eff:
            tap_tail = None; tap_tail_start = 0; win = int(self.dflash.window)
            pos = 0; L = len(ids)
            while pos < L:
                end = min(L, pos + seg_eff)
                eng.prefill_chunked(ids[pos:end], chunk_size=chunk_size, resume=(pos > 0))
                if sync:
                    torch.cuda.synchronize()
                t = getattr(eng, 'last_dflash_taps', None)
                if t is not None:
                    tp0 = int(getattr(eng, 'last_dflash_taps_pos0', pos))
                    tc = t.detach().to('cpu') if t.is_cuda else t.detach().clone()
                    if tap_tail is None:
                        tap_tail = tc; tap_tail_start = tp0
                    else:
                        tap_tail = torch.cat((tap_tail, tc), dim=0)
                    n_tail = int(tap_tail.shape[0])
                    if n_tail > win:
                        drop = n_tail - win
                        tap_tail = tap_tail[drop:].contiguous(); tap_tail_start += drop
                eng.last_dflash_taps = None
                pos = end
            taps = tap_tail; pos0 = tap_tail_start
            if sync:
                torch.cuda.synchronize()
            if long_prefill and getattr(self.dflash, '_weights_offloaded', False):
                self.dflash.reload_weights()
                self.dflash.capture_graph()
            eng.last_dflash_taps = None
            self.dflash.append_context(taps, pos0)
        else:
            # Prefill trunk (captures target taps; h_stack too when DMTP needs MTP prefill)
            eng.prefill_chunked(ids, chunk_size=chunk_size, resume=False)
            if sync:
                torch.cuda.synchronize()
            if long_prefill and getattr(self.dflash, '_weights_offloaded', False):
                self.dflash.reload_weights()
                self.dflash.capture_graph()
            taps = getattr(eng, 'last_dflash_taps', None)
            pos0 = int(getattr(eng, 'last_dflash_taps_pos0', 0))
            self.dflash.append_context(taps, pos0)
            eng.last_dflash_taps = None
        if self.mtp is not None:
            if getattr(eng, 'last_h_stack', None) is None:
                raise RuntimeError('DMTP prefill requires engine h_stack capture')
            self._ensure_mtp_graphs()
            self.mtp.prefill_prompt(eng.last_h_stack, ids, sync=sync)
            eng.last_h_stack = None
        if sample:
            tok = None
            if self.sampler is not None:
                tok = self.sampler.sample_row(eng.logits, temperature=temperature,
                                              top_p=top_p, top_k=top_k, generator=generator)
            if tok is None:
                tok = sample_next_token(eng.logits, temperature=temperature, top_p=top_p,
                                        top_k=top_k, generator=generator)
            self.pending = int(tok)
        else:
            self.pending = int(eng.get_argmax())
        self.prompt_ids = ids
        self._seq = list(ids)
        return self.pending

    @torch.no_grad()
    def prefill(self, token_ids, chunk_size=256, sync=True):
        return self.prefill_cached(token_ids, chunk_size=chunk_size, cache=None,
                                   sync=sync, sample=False)

    # ---------------- draft helpers ----------------
    def _select_k(self, confs):
        if self.dspark_thresh is None:
            return self.max_draft
        # cumulative survival: keep extending while prod_{i<=j} c_i >= thresh
        k = 1
        prod = float(confs[0])
        for j in range(1, self.max_draft):
            nxt = prod * float(confs[j])
            if nxt >= self.dspark_thresh:
                prod = nxt
                k = j + 1
            else:
                break
        return max(1, min(self.max_draft, k))

    @torch.no_grad()
    def _mtp_first_greedy(self, pending):
        mtp = self.mtp
        self._ensure_mtp_graphs()
        mtp.ensure_cache()
        mtp.stack.copy_(self.eng.h.reshape(8192))
        mtp.tok_id.fill_(int(pending))
        tok = int(mtp.draft_chain(1, sync=True)[0])
        mtp.last_conf = 1.0
        return tok

    @torch.no_grad()
    def _mtp_first_sampled(self, pending, temperature, top_p, top_k, generator):
        mtp = self.mtp
        self._ensure_mtp_graphs()
        mtp.ensure_cache()
        mtp.stack.copy_(self.eng.h.reshape(8192))
        mtp.tok_id.fill_(int(pending))
        tok = int(mtp.draft_sampled_chain(1, temperature=temperature, top_p=top_p,
                                          top_k=top_k, generator=generator, sync=True,
                                          sampler=self.sampler)[0])
        return tok

    @torch.no_grad()
    def _mtp_catchup(self, ver, tokens, c, sync=True):
        """Extend MTP prefix KV state by the c-1 accepted continuation tokens after
        the single MTP draft step (keeps mtp.pos == engine.pos - 1)."""
        mtp = self.mtp
        if mtp is None:
            return
        mtp.ensure_cache()
        if mtp.front_graph is None:
            mtp.capture_front_graph()
        for j in range(1, int(c)):
            mtp.stack.copy_(ver.h_m[j - 1].reshape(8192))
            mtp.tok_id.fill_(int(tokens[j]))
            mtp.front_graph.replay()
        if sync:
            torch.cuda.synchronize()

    # ---------------- exact torch sampled fallback ----------------
    @torch.no_grad()
    def _torch_accept_mixed(self, logits_rows, q_logits, drafts, n_q,
                            temperature, top_p, top_k, generator):
        dev = logits_rows.device
        K = len(drafts)
        for j in range(K):
            p = filter_probs_logits(logits_rows[j], temperature, top_p, top_k).reshape(-1)
            d = int(drafts[j])
            if j < n_q:
                q = filter_probs_logits(q_logits[j], temperature, top_p, top_k).reshape(-1)
                pd = float(p[d].item()); qd = float(q[d].item())
                ratio = min(1.0, pd / qd) if qd > 0 else (1.0 if pd > 0 else 0.0)
            else:
                ratio = min(1.0, float(p[d].item()))
            u = float(torch.rand(1, device=dev, generator=generator).item())
            if u < ratio:
                continue
            if j < n_q:
                res = torch.clamp(p - q, min=0)
            else:
                res = p.clone()
                res[d] = 0.0
            s = float(res.sum().item())
            if s > 0:
                res = res / s
            else:
                res = p
            bonus = int(torch.multinomial(res, 1, generator=generator).item())
            return j, bonus
        p = filter_probs_logits(logits_rows[K], temperature, top_p, top_k).reshape(-1)
        bonus = int(torch.multinomial(p, 1, generator=generator).item())
        return K, bonus

    @torch.no_grad()
    def _accept_sampled(self, ver, drafts, Kd, n_q, temperature, top_p, top_k, generator):
        M = Kd + 1
        logits_m = ver.logits_m[:M]
        if self.sampler is not None:
            self.sampler.filter_rows_async(logits_m, temperature, top_p, top_k)
            if n_q > 0:
                q_logits = self.mtp.q_logits
            else:
                q_logits = logits_m[:1]
            self._draft_np[:Kd] = drafts[:Kd]
            dt = self._draft_dev[:Kd]
            dt.copy_(self._draft_cpu[:Kd], non_blocking=True)
            res = self.sampler.accept_bonus_mixed(
                ver.logits_m, q_logits, dt, Kd, n_q=n_q, temperature=temperature,
                generator=generator)
            if res is not None:
                return res
        return self._torch_accept_mixed(logits_m, self.mtp.q_logits if n_q > 0 else None,
                                        drafts[:Kd], n_q, temperature, top_p, top_k, generator)

    # ---------------- greedy step ----------------
    @torch.no_grad()
    def step(self):
        eng = self.eng; pending = int(self.pending); pos0 = int(eng.pos.item())
        t0 = time.perf_counter()
        mtp_draft_ms = 0.0
        if self.spec_mode == 'dmtp':
            tm = time.perf_counter()
            t1 = self._mtp_first_greedy(pending)
            mtp_draft_ms = (time.perf_counter() - tm) * 1000.0
            td = time.perf_counter()
            drafts_all, confs = self.dflash.draft(pending, pos0, forced_first=t1,
                                                  use_graph=True)
            df_draft_ms = (time.perf_counter() - td) * 1000.0
            confs = [1.0] + list(confs[1:])
        else:
            td = time.perf_counter()
            drafts_all, confs = self.dflash.draft(pending, pos0, use_graph=True)
            df_draft_ms = (time.perf_counter() - td) * 1000.0
        draft_ms = (time.perf_counter() - t0) * 1000.0
        Kd = self._select_k(confs)
        drafts = drafts_all[:Kd]
        tokens = [pending] + drafts
        M = Kd + 1
        ver = self._get_ver(M)
        ver.ensure_backup_buffers()
        tv = time.perf_counter()
        r = ver.verify(tokens, sync=True)
        verify_ms = (time.perf_counter() - tv) * 1000.0
        emitted = r['committed']; bonus = int(r['bonus']); acc = int(r['accepted_drafts'])
        c = len(emitted)
        tc = time.perf_counter()
        self.dflash.append_context(ver.dflash_taps[:c], pos0)
        context_ms = (time.perf_counter() - tc) * 1000.0
        tm = time.perf_counter()
        if self.spec_mode == 'dmtp':
            self._mtp_catchup(ver, tokens, c, sync=True)
        mtp_ms = (time.perf_counter() - tm) * 1000.0
        self.pending = bonus
        self._seq.extend(emitted)
        rec = dict(accepted_drafts=acc, emitted=c, bonus=bonus,
                   rollback=bool(r['rollback']), draft_ms=round(draft_ms, 4),
                   df_draft_ms=round(df_draft_ms, 4), mtp_draft_ms=round(mtp_draft_ms, 4),
                   verify_ms=round(verify_ms, 4), context_ms=round(context_ms, 4),
                   mtp_update_ms=round(mtp_ms, 4), pre_us=round(float(r.get('pre_us', 0.0)), 3),
                   rollback_us=round(float(r.get('rollback_us', 0.0)), 3),
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                   K_drafted=int(Kd), M=int(M), conf=round(float(confs[Kd - 1]), 5),
                   spec_mode=self.spec_mode)
        self.stats.append(rec)
        return emitted, rec

    # ---------------- sampled step ----------------
    @torch.no_grad()
    def step_sampled(self, temperature=0.6, top_p=0.95, top_k=0, generator=None, sync=True):
        eng = self.eng; pending = int(self.pending); pos0 = int(eng.pos.item())
        t0 = time.perf_counter()
        mtp_draft_ms = 0.0
        n_q = 0
        if self.spec_mode == 'dmtp':
            tm = time.perf_counter()
            t1 = self._mtp_first_sampled(pending, temperature, top_p, top_k, generator)
            mtp_draft_ms = (time.perf_counter() - tm) * 1000.0
            td = time.perf_counter()
            drafts_all, confs = self.dflash.draft(pending, pos0, forced_first=t1,
                                                  use_graph=True)
            df_draft_ms = (time.perf_counter() - td) * 1000.0
            confs = [1.0] + list(confs[1:])
            n_q = 1
        else:
            td = time.perf_counter()
            drafts_all, confs = self.dflash.draft(pending, pos0, use_graph=True)
            df_draft_ms = (time.perf_counter() - td) * 1000.0
        draft_ms = (time.perf_counter() - t0) * 1000.0
        Kd = self._select_k(confs)
        drafts = drafts_all[:Kd]
        tokens = [pending] + drafts
        M = Kd + 1
        ver = self._get_ver(M)
        ver.ensure_backup_buffers()
        tv = time.perf_counter()
        ver.replay(tokens, sync=False)
        r, bonus = self._accept_sampled(ver, drafts, Kd, n_q, temperature, top_p, top_k, generator)
        r = int(r); bonus = int(bonus)
        commit_res = ver.commit(tokens, r, bonus, sync=sync)
        verify_ms = (time.perf_counter() - tv) * 1000.0
        emitted = commit_res['committed']; c = len(emitted)
        tc = time.perf_counter()
        self.dflash.append_context(ver.dflash_taps[:c], pos0)
        context_ms = (time.perf_counter() - tc) * 1000.0
        tm = time.perf_counter()
        if self.spec_mode == 'dmtp':
            self._mtp_catchup(ver, tokens, c, sync=sync)
        mtp_ms = (time.perf_counter() - tm) * 1000.0
        self.pending = bonus
        self._seq.extend(emitted)
        rec = dict(accepted_drafts=r, emitted=c, bonus=bonus,
                   rollback=bool(commit_res['rollback']), sampled=True,
                   draft_ms=round(draft_ms, 4), df_draft_ms=round(df_draft_ms, 4),
                   mtp_draft_ms=round(mtp_draft_ms, 4), verify_ms=round(verify_ms, 4),
                   context_ms=round(context_ms, 4), mtp_update_ms=round(mtp_ms, 4),
                   pre_us=round(float(ver.pre_us), 3),
                   rollback_us=round(float(commit_res['rollback_us']), 3),
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                   K_drafted=int(Kd), M=int(M), conf=round(float(confs[Kd - 1]), 5),
                   spec_mode=self.spec_mode)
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
