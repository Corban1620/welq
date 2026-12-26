"""exp152 universal zero-VRAM suffix lookup (C++ matcher + NSTRONG/AGREE fusion).

Shared across Qwen4, Muse-Glimmer-1.5, Cascade 3 and NemoChonk-95B.  The matcher
indexes the active prompt/generated history in C++ (no VRAM, no torch ops).
Strong matches (>=6 tokens) are taken directly; medium matches (3-5) require
explicit neural-drafter agreement on the first 1-2 tokens when a drafter exists.
Offloaded-MoE models use a rolling cost governor and start at width 3-4; burst
width 8-12 is enabled only after two consecutive full-block copy hits.
"""
from __future__ import annotations
import ctypes, os, subprocess, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SRC = ROOT / 'welq' / 'kernels' / 'lookup_matcher.cpp'
_BLD = Path(os.environ.get('WELQ_LOOKUP_BUILD', str(ROOT / '.welq_build' / 'lookup')))
_LIB = None

def _get_lib():
    global _LIB
    if _LIB is None:
        _BLD.mkdir(parents=True, exist_ok=True)
        so = _BLD / 'lookup_matcher.so'
        if (not so.exists()) or so.stat().st_mtime < _SRC.stat().st_mtime:
            subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','-o',str(so),str(_SRC)], check=True)
        lib = ctypes.CDLL(str(so))
        P = ctypes.c_void_p; I = ctypes.c_int
        lib.lookup_new.argtypes=[ctypes.POINTER(I),I,I]; lib.lookup_new.restype=P
        lib.lookup_free.argtypes=[P]; lib.lookup_free.restype=None
        lib.lookup_reset.argtypes=[P,ctypes.POINTER(I),I]; lib.lookup_reset.restype=None
        lib.lookup_append.argtypes=[P,ctypes.POINTER(I),I]; lib.lookup_append.restype=None
        lib.lookup_query.argtypes=[P,ctypes.POINTER(I),I,I,ctypes.POINTER(I),ctypes.POINTER(I)]; lib.lookup_query.restype=I
        lib.lookup_seq_len.argtypes=[P]; lib.lookup_seq_len.restype=I
        _LIB = lib
    return _LIB

def _to_c(tokens):
    a = (ctypes.c_int * max(1, len(tokens)))()
    for i,t in enumerate(tokens): a[i]=int(t)
    return a

class FastSuffixMatcher:
    def __init__(self, ngram_sizes=(32,24,16,8,6,4,3), keep=8):
        self.lib = _get_lib()
        self.sizes = tuple(int(s) for s in sorted(set(ngram_sizes), reverse=True))
        arr = (ctypes.c_int * len(self.sizes))(*self.sizes)
        self.ptr = self.lib.lookup_new(arr, len(self.sizes), int(keep))
        self._seq = []

    def __del__(self):
        try:
            if getattr(self, 'ptr', None): self.lib.lookup_free(self.ptr); self.ptr = None
        except Exception: pass

    def reset(self, tokens):
        toks = [int(x) for x in tokens]
        self.lib.lookup_reset(self.ptr, _to_c(toks), len(toks))
        self._seq = toks
        return self

    def append(self, tokens):
        if isinstance(tokens, int): tokens = [tokens]
        toks = [int(x) for x in tokens]
        if not toks: return
        self.lib.lookup_append(self.ptr, _to_c(toks), len(toks))
        self._seq.extend(toks)

    def query_raw(self, context, k):
        ctx = [int(x) for x in context]
        if not ctx or not self._seq: return None
        out = (ctypes.c_int * max(1, int(k)))()
        matched = ctypes.c_int(0)
        n = self.lib.lookup_query(self.ptr, _to_c(ctx), len(ctx), int(k), out, ctypes.byref(matched))
        if n <= 0: return None
        return [int(out[i]) for i in range(n)], int(matched.value)

@dataclass
class LookupInfo:
    tokens: list
    matched: int
    strength: str
    fused: str = 'lookup'
    width: int = 0

class LookupEngine:
    """NSTRONG/AGREE hybrid suffix lookup with lossless point-mass semantics."""
    def __init__(self, mode='auto', nstrong_min=6, medium_min=3, base_width=4,
                 abs_width=10, burst_width=10, offloaded=False, keep=8,
                 ngram_sizes=(32,24,16,8,6,4,3), agree_tokens=2):
        assert mode in ('auto','on','off')
        self.mode = mode
        self.nstrong_min = int(nstrong_min); self.medium_min = int(medium_min)
        self.base_width = int(base_width); self.abs_width = int(abs_width)
        self.burst_width = int(burst_width); self.offloaded = bool(offloaded)
        self.agree_tokens = int(agree_tokens)
        self.matcher = FastSuffixMatcher(ngram_sizes, keep)
        self._seq = []
        self.full_hit_streak = 0
        self.width = self._initial_width()
        self.total_rounds = 0; self.copy_hits = 0; self.accepted = 0
        self.throttled = 0; self.miss_bytes = 0
        self.burst_active = False
        self.last_info = None
        self.lookup_ms_total = 0.0; self.lookup_calls = 0

    def _initial_width(self):
        return max(3, min(self.base_width, 3)) if self.offloaded else self.base_width

    def reset(self, prompt):
        self._seq = [int(x) for x in prompt]
        self.matcher.reset(self._seq)
        self.full_hit_streak = 0; self.width = self._initial_width()
        self.total_rounds = 0; self.copy_hits = 0; self.accepted = 0
        self.throttled = 0; self.miss_bytes = 0; self.burst_active = False
        self.last_info = None
        return self

    def append(self, tokens):
        if isinstance(tokens, int): tokens = [tokens]
        toks = [int(x) for x in tokens]
        if not toks: return
        self._seq.extend(toks); self.matcher.append(toks)

    def lookup(self, context=None, max_k=None):
        """Backwards-compatible raw lookup used by legacy suffix paths."""
        if self.mode == 'off': return None
        ctx = self._seq if context is None else [int(x) for x in context]
        k = self.abs_width if max_k is None else min(int(max_k), self.abs_width)
        r = self.matcher.query_raw(ctx, k)
        if r is None: return None
        toks, matched = r
        self.last_info = dict(n=matched, cont=len(toks), k=k, tokens=list(toks))
        return toks

    def propose(self, pending, context=None, max_k=None, neural_draft=None,
                min_match=None):
        """Return LookupInfo or None. pending is the next input token not yet in history."""
        if self.mode == 'off':
            self.last_info = None; return None
        t0 = time.perf_counter()
        # Query with history + pending token as the suffix context.
        ctx = list(self._seq if context is None else context)
        if pending is not None: ctx = ctx + [int(pending)]
        if max_k is None:
            width = self.width
            if self.burst_active:
                width = max(width, self.burst_width)
        else:
            width = int(max_k)
        r = self.matcher.query_raw(ctx, width)
        self.lookup_calls += 1
        self.lookup_ms_total += (time.perf_counter() - t0) * 1000.0
        if r is None:
            self.last_info = None; return None
        toks, matched = r
        if matched < self.medium_min or not toks:
            self.last_info = None; return None
        mm = self.nstrong_min if min_match is None else int(min_match)
        if matched >= mm:
            strength = 'strong'; fused = 'lookup'
            out = toks
        elif matched >= self.medium_min:
            if neural_draft is not None and len(neural_draft) > 0:
                ag = min(self.agree_tokens, len(toks), len(neural_draft))
                if ag > 0 and list(toks[:ag]) == [int(x) for x in neural_draft[:ag]]:
                    strength = 'medium_agree'; fused = 'agree'
                    out = toks
                else:
                    self.last_info = dict(n=matched, cont=len(toks), strength='medium_disagree',
                                          fused='neural', k=width, tokens=list(toks))
                    return None
            else:
                # strict AGREE rule: 3-5 token matches require neural-drafter agreement
                self.last_info = dict(n=matched, cont=len(toks), strength='medium_no_drafter',
                                      fused='none', k=width, tokens=list(toks))
                return None
        else:
            self.last_info = None; return None
        info = LookupInfo(tokens=list(out), matched=int(matched), strength=strength,
                          fused=fused, width=len(out))
        self.last_info = dict(n=matched, cont=len(out), strength=strength,
                              fused=fused, k=width, tokens=list(out))
        return info

    def penalize(self):
        """Legacy suffix-path compatibility: reset burst/cooldown after a weak round."""
        self.full_hit_streak = 0; self.burst_active = False
        self.width = max(3 if self.offloaded else self.base_width, self.width - 1)
        self.throttled += 1

    def update_round(self, accepted=0, proposed=0, miss_bytes=0):
        """Rolling cost governor + burst promotion after 2 consecutive full hits."""
        acc = int(accepted); prop = int(proposed)
        self.total_rounds += 1; self.accepted += max(0, acc)
        self.miss_bytes += int(miss_bytes)
        full = (prop > 0 and acc >= prop)
        if full:
            self.copy_hits += 1; self.full_hit_streak += 1
            if self.full_hit_streak >= 2:
                self.burst_active = True
        else:
            self.full_hit_streak = 0; self.burst_active = False
        if self.offloaded:
            if prop > 0 and acc == 0:
                self.throttled += 1
                self.width = max(3, self.width - (1 if self.throttled < 4 else 2))
            elif acc >= max(1, prop // 2):
                self.width = min(self.abs_width, max(3, self.width + 1))
            # miss overhead throttles burst when accepted/token gain is weak
            if prop > 0 and acc * 2 < prop and miss_bytes > 0:
                self.width = 3; self.throttled += 1
        else:
            if prop > 0 and acc == 0:
                self.throttled += 1
            elif full:
                self.width = min(self.abs_width, max(self.base_width, self.width + 1))

    def stats(self):
        return dict(mode=self.mode, offloaded=self.offloaded, width=self.width,
                    burst_active=self.burst_active, rounds=self.total_rounds,
                    copy_hits=self.copy_hits, accepted=self.accepted,
                    throttled=self.throttled, miss_bytes=self.miss_bytes,
                    lookup_calls=self.lookup_calls,
                    mean_lookup_ms=(self.lookup_ms_total / max(1, self.lookup_calls)))

@dataclass
class PointMassResult:
    accepted: int
    emitted: list
    rejected: bool
    bonus: int | None = None

def _filtered_probs(logits, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    import torch
    x = logits.float() / float(temperature)
    if top_k and int(top_k) > 0 and int(top_k) < int(x.numel()):
        vals, inds = torch.topk(x, int(top_k)); p = torch.softmax(vals, -1)
        xf = torch.full_like(x, float('-inf')); xf[inds] = torch.log(p)
    else:
        xf = x
    p = torch.softmax(xf, -1)
    if min_p and float(min_p) > 0:
        pm = p.amax() * float(min_p)
        p = torch.where(p >= pm, p, torch.zeros_like(p)); p = p / p.sum().clamp_min(1e-30)
    if top_p and 0.0 < float(top_p) < 1.0:
        vals, order = torch.sort(p, descending=True)
        cum = torch.cumsum(vals, -1)
        keep = (cum - vals) <= float(top_p)
        pv = torch.where(keep, vals, torch.zeros_like(vals))
        pv = pv / pv.sum().clamp_min(1e-30)
        p = torch.zeros_like(p); p.scatter_(-1, order, pv)
    return p

def _sample_from_probs(p, u=None, generator=None):
    """Inverse-CDF sample from probability vector p (exact for supplied u in [0,1))."""
    import torch
    if u is None:
        return int(torch.multinomial(p, 1, generator=generator).item())
    c = torch.cumsum(p, dim=-1)
    uu = float(u) * float(c[-1].item())
    idx = int(torch.searchsorted(c, torch.tensor(uu, device=p.device, dtype=c.dtype), right=True).item())
    return min(idx, int(p.numel()) - 1)

def point_mass_accept(logits_m, draft_tokens, temperature=1.0, top_p=1.0,
                      top_k=0, min_p=0.0, generator=None, u=None):
    """Exact Leviathan-Chen verification of deterministic (point-mass) lookup drafts.

    logits_m: [R,V] target logits rows for the R proposed positions.  Row i predicts
    proposal token draft_tokens[i]; if R = len(draft)+1, the last row supplies the
    bonus token after all drafts are accepted.  u may be a scalar or sequence of
    uniforms in [0,1); when supplied, rejection samples from the residual
    p\\{d} by exact inverse-CDF using the conditionalised same uniform.
    """
    import torch
    d = [int(x) for x in draft_tokens]
    R = int(logits_m.shape[0]); K = len(d)
    emitted = []
    for i in range(K):
        if i >= R: return PointMassResult(i, emitted, False, None)
        p = _filtered_probs(logits_m[i], temperature, top_p, top_k, min_p)
        pi = float(p[d[i]].item())
        if u is None:
            ui = float(torch.rand((), generator=generator, device=p.device).item())
        else:
            ui = float(u[i]) if hasattr(u, '__len__') else float(u)
        if ui <= pi:
            emitted.append(d[i]); continue
        resid = p.clone(); resid[d[i]] = 0.0
        tot = float(resid.sum().item())
        if tot <= 1e-12:
            # degenerate p[d]==1 (should always accept); safely sample exact p
            tok = _sample_from_probs(p, None if u is None else (ui - pi) / max(1e-12, 1.0 - pi),
                                     generator)
        else:
            r = resid / tot
            uu = ui if u is None else (ui - pi) / max(1e-12, 1.0 - pi)
            tok = _sample_from_probs(r, None if u is None else min(0.999999999, max(0.0, uu)),
                                     generator)
        emitted.append(tok)
        return PointMassResult(i, emitted, True, tok)
    bonus = None
    if R >= K + 1:
        p = _filtered_probs(logits_m[K], temperature, top_p, top_k, min_p)
        if u is None:
            bonus = _sample_from_probs(p, None, generator)
        else:
            uu = float(u[K]) if hasattr(u, '__len__') else float(u)
            bonus = _sample_from_probs(p, min(0.999999999, max(0.0, uu)), None)
    return PointMassResult(K, emitted, False, bonus)

def fuse_with_neural_draft(lookup: LookupEngine, pending, neural_draft, max_k=None):
    """NSTRONG/AGREE fusion: never hijack MTP/DFlash/DSpine/DMTP.
    Returns (draft_tokens, source, info) where source in ('lookup','neural')."""
    info = lookup.propose(pending, max_k=max_k, neural_draft=neural_draft)
    if info is not None:
        return info.tokens, info.fused, info
    return ([int(x) for x in neural_draft] if neural_draft is not None else []), 'neural', None

__all__ = ['FastSuffixMatcher','LookupEngine','LookupInfo','PointMassResult',
           'point_mass_accept','fuse_with_neural_draft']
