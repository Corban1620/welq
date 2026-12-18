"""Speculative decode session: native MTP drafting + small-M fused verify + exact rollback."""
from __future__ import annotations
import time, torch
from .qwen4_verify import Qwen4Verify


class Qwen4SpecSession:
    def __init__(self, engine, mtp, K=2, verbose=False):
        self.eng = engine
        self.mtp = mtp
        self.K = int(K)
        assert 1 <= self.K <= 3
        self.M = self.K + 1
        self.verbose = verbose
        self.eng.capture_h_stack = True
        # capture fixed-M verify graph + MTP front/chain graphs on a reset engine
        self.verify = {}
        v = Qwen4Verify(engine, self.M, verbose=verbose)
        v.capture_graph()
        v.release_backup_buffers()
        self.ver = v
        self.verify[self.M] = v
        # MTP KV-cache allocation and MTP graph preparation are deferred until after
        # the engine prefill; the verify backup slot is also reallocated post-prefill.
        engine.reset_state()
        self.prompt_ids = []
        self.pending = None
        self.stats = []

    @torch.no_grad()
    def prefill(self, token_ids, chunk_size=256, sync=True):
        ids = [int(x) for x in token_ids]
        self.prompt_ids = ids
        eng = self.eng
        offload_mtp = len(ids) >= 4096 and hasattr(self.mtp, 'offload_weights')
        if offload_mtp:
            self.mtp.offload_weights()
        eng.reset_state()
        eng.prefill_chunked(ids, chunk_size=chunk_size)
        if sync:
            torch.cuda.synchronize()
        if offload_mtp:
            self.mtp.reload_weights()
        self.ver.ensure_backup_buffers()
        self.mtp.prepare_graphs((self.K,))
        # MTP cache rows 0..L-2 via front-only graph
        assert hasattr(eng, 'last_h_stack') and eng.last_h_stack is not None
        self.mtp.prefill_prompt(eng.last_h_stack, ids, sync=sync)
        # prompt prefill consumed the trunk stacks; release the large [L,8192] bf16 buffer
        eng.last_h_stack = None
        self.pending = int(eng.get_argmax())
        return self.pending

    @torch.no_grad()
    def step(self):
        eng = self.eng; mtp = self.mtp; K = self.K
        self.ver.ensure_backup_buffers()
        mtp.ensure_cache()
        t0 = time.perf_counter()
        # draft K tokens from current base (last committed hidden + pending token)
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
        # update MTP cache/tail to committed history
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
    def generate(self, n_tokens, max_tokens=None):
        n_target = int(n_tokens) if max_tokens is None else int(max_tokens)
        out = []
        while len(out) < n_target:
            emitted, rec = self.step()
            out.extend(emitted)
        return out[:n_target], self.stats
