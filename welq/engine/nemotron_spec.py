"""Cascade-3 (Nemotron-H) universal Lookup fast-verify session (v1.0 shared spec core)."""
from __future__ import annotations
import os
import time
import torch

from welq.spec.policy import (CASCADE3_POLICY, normalize_spec_mode, resolve_spec_mode,
                              project_post_dflash_headroom_gib, spec_telemetry,
                              install_spec_session_vram_defaults)
from welq.spec.lookup import LookupEngine


class NemotronLookupSession:
    """Lossless exact-anchor Lookup fast-verify session for NemotronEngine.

    Uses the shared ``welq.spec`` policy/lookup engine and the engine's
    ``snapshot_recurrent`` / ``verify_greedy_tokens`` / ``rollback_verify`` path,
    preserving the strict >16384 64-split graph gate untouched.
    """
    def __init__(self, engine, spec_mode='auto', lookup=None, max_k=7, width=8, verbose=False):
        self.eng = engine
        req = normalize_spec_mode(spec_mode if spec_mode is not None else 'auto', CASCADE3_POLICY)
        install_spec_session_vram_defaults(os.environ, req, CASCADE3_POLICY)
        self.raw_post_dflash_headroom_gib = round(
            project_post_dflash_headroom_gib(engine, CASCADE3_POLICY), 4)
        resolved = resolve_spec_mode(engine, req, dflash_factory=None,
                                     projected=self.raw_post_dflash_headroom_gib,
                                     policy=CASCADE3_POLICY)
        self.requested_spec_mode = req
        self.resolved_spec_mode = resolved
        self.spec_mode = resolved
        self.dflash_loaded = False
        self.max_k = int(max_k)
        self.width = int(width)
        self.verbose = bool(verbose)
        if resolved == 'lookup':
            if isinstance(lookup, LookupEngine):
                self.lookup = lookup
            else:
                self.lookup = LookupEngine(mode='on', nstrong_min=3, medium_min=3,
                                           base_width=self.width, abs_width=self.width,
                                           burst_width=self.width, offloaded=False)
        else:
            self.lookup = None
        self.pending = None
        self.pos = 0
        self.stats = []

    def reset_state(self):
        self.eng.reset_state()
        self.pending = None
        self.pos = 0
        if self.lookup is not None:
            self.lookup.reset([])

    def telemetry(self):
        return spec_telemetry(
            requested_spec_mode=self.requested_spec_mode,
            resolved_spec_mode=self.resolved_spec_mode,
            raw_post_dflash_headroom_gib=self.raw_post_dflash_headroom_gib,
            lookup_enabled=bool(self.lookup is not None),
            dflash_loaded=False,
            lookup_stats=(self.lookup.stats() if self.lookup is not None else None))

    def health_fields(self):
        return dict(family='nemotron_h', version=_welq_version(),
                    requested_spec_mode=self.requested_spec_mode,
                    resolved_spec_mode=self.resolved_spec_mode,
                    raw_post_dflash_headroom_gib=self.raw_post_dflash_headroom_gib,
                    lookup_enabled=bool(self.lookup is not None),
                    dflash_loaded=False,
                    lookup_stats=(self.lookup.stats() if self.lookup is not None else None))

    @torch.no_grad()
    def prefill(self, ids, **kw):
        ids = [int(x) for x in ids]
        self.eng.reset_state()
        self.pending = int(self.eng.prefill(ids, use_graph=True))
        self.pos = int(self.eng.pos)
        if self.lookup is not None:
            self.lookup.reset(ids)
        return self.pending

    @torch.no_grad()
    def step_greedy(self):
        if self.lookup is None:
            return self._step_k0()
        pending = int(self.pending)
        pos0 = int(self.eng.pos)
        info = self.lookup.propose(pending, max_k=self.max_k)
        drafts = list(info.tokens)[:self.max_k] if (info is not None and info.tokens) else []
        if not drafts:
            self.eng.step(pending, use_graph=True)
            bonus = int(self.eng.get_argmax())
            self.lookup.append([pending])
            self.lookup.update_round(accepted=0, proposed=0)
            self.pos = int(self.eng.pos); self.pending = bonus
            emitted = [pending]
            rec = dict(accepted_drafts=0, emitted=1, bonus=int(bonus), K_drafted=0,
                       M=1, rows_batch=1, tau=1, suffix_source='k0',
                       step_ms=0.0, lookup_stats=self.lookup.stats())
            self.stats.append(rec)
            return emitted, rec
        inputs = [pending] + drafts
        snap = self.eng.snapshot_recurrent()
        lg = self.eng.verify_greedy_tokens(inputs)
        outs = lg.tolist()
        r = 0
        while r < len(drafts) and int(outs[r]) == int(drafts[r]):
            r += 1
        bonus = int(outs[r])
        P = r + 1
        emitted = inputs[:P]
        if P < len(inputs):
            self.eng.rollback_verify(inputs, pos0, P, snap)
        else:
            self.eng.pos = pos0 + P
        self.lookup.append(emitted)
        self.lookup.update_round(accepted=r, proposed=len(drafts))
        self.pos = pos0 + P
        self.pending = bonus
        rec = dict(accepted_drafts=int(r), emitted=len(emitted), bonus=int(bonus),
                   K_drafted=len(drafts), M=len(inputs), rows_batch=len(inputs),
                   tau=len(emitted), suffix_source='lookup',
                   step_ms=0.0, lookup_stats=self.lookup.stats())
        self.stats.append(rec)
        return emitted, rec

    def _step_k0(self):
        pending = int(self.pending)
        self.eng.step(pending, use_graph=True)
        bonus = int(self.eng.get_argmax())
        self.pos = int(self.eng.pos); self.pending = bonus
        rec = dict(accepted_drafts=0, emitted=1, bonus=int(bonus), K_drafted=0,
                   M=1, rows_batch=1, tau=1, suffix_source='k0', step_ms=0.0,
                   lookup_stats=None)
        self.stats.append(rec)
        return [pending], rec


def _welq_version():
    try:
        from welq import __version__
        return __version__
    except Exception:
        return '1.0.0'


__all__ = ['NemotronLookupSession']
