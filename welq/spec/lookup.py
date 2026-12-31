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

_ACCEPT_SCRATCH = {}

def _dev_long_tensor(values, device):
    """Cached small long tensor on device (draft indices repeat across rounds)."""
    import torch
    key = (str(device), tuple(int(v) for v in values))
    cache = _ACCEPT_SCRATCH.setdefault('didx', {})
    t = cache.get(key)
    if t is None:
        if len(cache) > 4096:
            cache.clear()
        t = torch.tensor(key[1], dtype=torch.long, device=device)
        cache[key] = t
    return t

def _dev_arange(n, device):
    cache = _ACCEPT_SCRATCH.setdefault('arange', {})
    key = (str(device), int(n))
    t = cache.get(key)
    if t is None:
        import torch
        t = torch.arange(int(n), device=device)
        cache[key] = t
    return t

def _scalar_like(ref, value):
    import torch
    cache = _ACCEPT_SCRATCH.setdefault('scalar', {})
    key = (str(ref.device), ref.dtype)
    t = cache.get(key)
    if t is None:
        t = torch.empty((), dtype=ref.dtype, device=ref.device)
        cache[key] = t
    t.fill_(float(value))
    return t

def _search_scalar(cdf, uu):
    import torch
    uu = min(0.999999999, max(0.0, float(uu)))
    return int(torch.searchsorted(cdf, _scalar_like(cdf, uu), right=True)
               .clamp_max(cdf.numel() - 1).item())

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
    idx = _search_scalar(c, uu)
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

def point_mass_accept_fast(logits_m, draft_tokens, temperature=1.0, top_p=1.0,
                           top_k=0, min_p=0.0, u=None, generator=None):
    """Batched GPU point-mass accept for the common T=1, top_p=1 path.

    Returns the same PointMassResult as point_mass_accept; only a few host syncs.
    Falls back to the reference implementation for top_p<1/top_k>0.
    """
    import numpy as np, torch
    if (top_p is not None and 0.0 < float(top_p) < 1.0) or (top_k and int(top_k) > 0):
        return point_mass_accept(logits_m, draft_tokens, temperature, top_p, top_k,
                                 min_p, generator, u)
    d = [int(x) for x in draft_tokens]
    K = len(d); R = int(logits_m.shape[0])
    if K == 0:
        if R >= 1:
            p = _filtered_probs(logits_m[0], temperature, top_p, top_k, min_p)
            return PointMassResult(0, [], False,
                                   _sample_from_probs(p, None if u is None else (float(u[0]) if hasattr(u,'__len__') else float(u)), generator))
        return PointMassResult(0, [], False, None)
    use_rows = min(R, K + 1)
    x = logits_m[:use_rows].float()
    if float(temperature) != 1.0:
        x = x / float(temperature)
    p = torch.softmax(x, dim=-1)
    if min_p and float(min_p) > 0:
        thr = p.amax(dim=-1, keepdim=True) * float(min_p)
        p = torch.where(p >= thr, p, torch.zeros_like(p))
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    dev = p.device
    didx = _dev_long_tensor(d, dev)
    pd = p[_dev_arange(K, dev), didx]
    if u is None:
        us = torch.rand(K + 1, device=dev).tolist()
    elif hasattr(u, '__len__') and not isinstance(u, (float, int)):
        us = [float(x) for x in u]
    else:
        us = [float(u)] * (K + 1)
    p_list = pd.tolist()
    a = K
    for i in range(K):
        if not (float(np.float32(us[i])) <= float(np.float32(p_list[i]))):
            a = i; break
    emitted = [int(d[i]) for i in range(a)]
    if a < K:
        pk = float(p_list[a])
        row = p[a]
        denom = max(1e-12, 1.0 - pk)
        if denom <= 1e-12 + 1e-12:
            cdf = torch.cumsum(row, -1)
            uu = (float(us[a]) - pk) / denom
        else:
            resid = row.clone()
            resid[d[a]] = 0.0
            cdf = torch.cumsum(resid * (1.0 / denom), -1)
            uu = (float(us[a]) - pk) / denom
        tok = _search_scalar(cdf, uu)
        emitted.append(tok)
        return PointMassResult(a, emitted, True, tok)
    bonus = None
    if R >= K + 1:
        row = p[K]
        cdf = torch.cumsum(row, -1)
        uu = min(0.999999999, max(0.0, float(us[K])))
        bonus = _search_scalar(cdf, uu)
    return PointMassResult(K, emitted, False, bonus)


def _target_probs_dist(logits_x, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    """Filtered target distribution [R,V] (matches _filtered_probs bit-for-bit in fp32)."""
    import torch
    x = logits_x.float()
    if float(temperature) != 1.0:
        x = x / float(temperature)
    if top_k and int(top_k) > 0 and int(top_k) < int(x.shape[-1]):
        vals, inds = torch.topk(x, int(top_k), dim=-1)
        xf = torch.full_like(x, float('-inf'))
        xf.scatter_(-1, inds, vals)
        p = torch.softmax(xf, -1)
    else:
        p = torch.softmax(x, -1)
    if min_p and float(min_p) > 0:
        pm = p.amax(dim=-1, keepdim=True) * float(min_p)
        p = torch.where(p >= pm, p, torch.zeros_like(p))
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    if top_p and 0.0 < float(top_p) < 1.0:
        vals, order = torch.sort(p, dim=-1, descending=True)
        cum = torch.cumsum(vals, -1)
        keep = (cum - vals) <= float(top_p)
        pv = torch.where(keep, vals, torch.zeros_like(vals))
        pv = pv / pv.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        p = torch.zeros_like(p)
        p.scatter_(-1, order, pv)
    return p


def _sample_cdf(cdf, uu):
    return _search_scalar(cdf, uu)


def spec_accept_dist(logits_m, draft_tokens, q_logits_scaled, q_ids, loc,
                     temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
                     u=None, generator=None):
    """Exact speculative verification for i.i.d. distributional drafts.

    q_i = softmax(q_logits_scaled[i]) over q_ids (shortlist), sampled via loc[i].
    Accepts x_i with probability min(1, p_i(x_i)/q_i(x_i)); on rejection samples
    the exact residual (p_i - q_i)_+ and stops.  Returns a PointMassResult with
    accepted=a, emitted=draft[:a] (+ residual token on rejection), rejected flag,
    bonus=next token (residual on rejection, p_K sample when all accepted).
    """
    import torch
    d = [int(x) for x in draft_tokens]
    K = len(d); R = int(logits_m.shape[0])
    dev = logits_m.device
    if K == 0:
        p = _target_probs_dist(logits_m[:1], temperature, top_p, top_k, min_p)
        if R >= 1:
            cdf = torch.cumsum(p[0], -1)
            uu = float(u[0]) if (u is not None and hasattr(u, '__len__')) else float(u if u is not None else torch.rand((), device=dev, generator=generator).item())
            return PointMassResult(0, [], False, _sample_cdf(cdf, uu))
        return PointMassResult(0, [], False, None)
    use_rows = min(R, K + 1)
    p = _target_probs_dist(logits_m[:use_rows], temperature, top_p, top_k, min_p)
    if u is None:
        us = torch.rand(use_rows, device=dev, generator=generator).tolist()
    elif hasattr(u, '__len__') and not isinstance(u, (float, int)):
        us = [float(x) for x in u[:use_rows]]
    else:
        us = [float(u)] * use_rows
    q_ids = q_ids.to(device=dev, dtype=torch.long)
    qsc = q_logits_scaled[:K].float()
    qlse = torch.logsumexp(qsc, dim=-1)
    q_tok = torch.exp(qsc.gather(1, loc[:K, None]).squeeze(1) - qlse).clamp_min(1e-30)
    didx = _dev_long_tensor(d, dev)
    rows = _dev_arange(K, dev)
    p_tok = p[rows, didx]
    ratio = torch.clamp(p_tok / q_tok, max=1.0).tolist()
    a = K
    for i in range(K):
        if not (float(np.float32(us[i])) <= float(np.float32(ratio[i]))):
            a = i; break
    emitted = d[:a]
    if a < K:
        qrow = torch.exp(qsc[a] - qlse[a])
        qfull = torch.zeros(p.shape[1], dtype=torch.float32, device=dev)
        qfull.index_copy_(0, q_ids, qrow)
        resid = (p[a] - qfull).clamp_min(0.0)
        tot = float(resid.sum().item())
        if tot > 1e-12:
            cdf = torch.cumsum(resid, -1)
            uu = us[K] if len(us) > K else float(torch.rand((), device=dev, generator=generator).item())
            tok = _sample_cdf(cdf, min(0.999999999, max(0.0, uu)) * tot)
        else:
            cdf = torch.cumsum(p[a], -1)
            uu = us[K] if len(us) > K else float(torch.rand((), device=dev, generator=generator).item())
            tok = _sample_cdf(cdf, uu)
        emitted.append(tok)
        return PointMassResult(a, emitted, True, tok)
    bonus = None
    if R >= K + 1:
        cdf = torch.cumsum(p[K], -1)
        uu = us[K] if len(us) > K else float(torch.rand((), device=dev, generator=generator).item())
        bonus = _sample_cdf(cdf, uu)
    return PointMassResult(K, emitted, False, bonus)


def fuse_with_neural_draft(lookup: LookupEngine, pending, neural_draft, max_k=None):
    """NSTRONG/AGREE fusion: never hijack MTP/DFlash/DSpine/DMTP.
    Returns (draft_tokens, source, info) where source in ('lookup','neural')."""
    info = lookup.propose(pending, max_k=max_k, neural_draft=neural_draft)
    if info is not None:
        return info.tokens, info.fused, info
    return ([int(x) for x in neural_draft] if neural_draft is not None else []), 'neural', None

@dataclass
class LookupLadderConfig:
    """Universal exact-anchor lookup ladder / guard configuration."""
    strong_min: int = 6
    short_cap: int = 3
    fuzzy_min_anchor: int = 6
    fuzzy_cap: int = 3
    confirm: bool = True
    cooldown_steps: int = 8
    fail_suppress: int = 2
    efficiency_window: int = 3
    min_eff_ratio: float = 0.95
    break_even_win: int = 4
    break_even_margin: float = 1.05
    confirm_cooldown_min_drafted: int = 7
    confirm_cooldown_max_acc: int = 1


class LookupGuard:
    """Family-agnostic lookup ladder state: fuzzy fallback, confirmation/cooldown,
    fail suppression, efficiency guard and rolling break-even M=1 guard."""

    def __init__(self, config=None, **kw):
        if config is None:
            config = LookupLadderConfig(**kw)
        self.cfg = config
        self.reset()

    def reset(self):
        self.confirmed = False
        self.m8_cooldown_left = 0
        self.lookup_cooldown_left = 0
        self.fail_streak = 0
        self.emit_hist = []
        self.step_hist = []
        self.dflash_hist = []
        self.m1_step_ms = None

    def cold(self):
        return int(self.m8_cooldown_left or 0) > 0

    def suppressed(self):
        return int(self.lookup_cooldown_left or 0) > 0

    def fuzzy_probe(self, lookup, pending, max_k, enabled=True):
        """Edit-tolerant fallback: exact anchor before pending, skip one substituted token."""
        if not enabled or lookup is None:
            return None, None
        try:
            seq = lookup._seq
            rr = lookup.matcher.query_raw(seq, int(max_k) + 1)
        except Exception:
            rr = None
        if rr is None:
            return None, None
        toks, mlen = rr
        if int(mlen) < int(self.cfg.fuzzy_min_anchor) or len(toks) < 2:
            return None, None
        fz = [int(x) for x in toks[1:1 + int(max_k)]]
        if not fz:
            return None, None
        info = dict(n=int(mlen), cont=len(fz) + 1, strength='strong',
                    fused='lookup', k=int(max_k), tokens=list(fz), fuzzy=True)
        lookup.last_info = info
        return LookupInfo(tokens=list(fz), matched=int(mlen), strength='strong',
                          fused='lookup', width=len(fz)), info

    def choose_width(self, matched, *, strong6=False, strong_small=False, fuzzy=False,
                     confirmed=None, base_draft=3, burst_draft=7, tiered=False,
                     t1_burst=False, confirm_mode=None):
        if confirmed is None:
            confirmed = self.confirmed
        if confirm_mode is None:
            confirm_mode = self.cfg.confirm
        if not tiered or t1_burst:
            return int(burst_draft)
        cold_ok = not self.cold()
        short = min(int(self.cfg.short_cap), int(burst_draft))
        fuzzy_cap = min(int(self.cfg.fuzzy_cap), int(burst_draft))
        if fuzzy:
            if cold_ok and confirm_mode and confirmed and strong6:
                return int(burst_draft)
            return fuzzy_cap
        if strong6:
            return int(burst_draft) if cold_ok else short
        if strong_small:
            return short
        return int(base_draft)

    def update_round(self, suffix_source, acc, drafted, emitted=0, step_ms=0.0,
                     m1_step_ms=None, confirm_mode=None, fail_suppress=None,
                     efficiency_window=None, lookup_confirmed=None):
        """Update cooldown/confirmation/fail/efficiency state; returns event flags."""
        if confirm_mode is None:
            confirm_mode = self.cfg.confirm
        if fail_suppress is None:
            fail_suppress = self.cfg.fail_suppress
        if efficiency_window is None:
            efficiency_window = self.cfg.efficiency_window
        if lookup_confirmed is not None:
            self.confirmed = bool(lookup_confirmed)
        if int(self.m8_cooldown_left or 0) > 0:
            self.m8_cooldown_left -= 1
        if int(self.lookup_cooldown_left or 0) > 0:
            self.lookup_cooldown_left -= 1
        is_lk = suffix_source in ('lookup', 'agree')
        events = dict(fail_triggered=False, efficiency_triggered=False,
                      confirm_lost=False, cooldown_set=False)
        if is_lk and int(drafted) > 0:
            self.emit_hist.append(int(emitted))
            self.step_hist.append(float(step_ms))
            if len(self.emit_hist) > 8:
                del self.emit_hist[:-8]
            if len(self.step_hist) > 8:
                del self.step_hist[:-8]
            if fail_suppress and int(acc) == 0:
                self.fail_streak += 1
                if self.fail_streak >= int(fail_suppress):
                    self.fail_streak = 0
                    self.lookup_cooldown_left = int(self.cfg.cooldown_steps or 8)
                    self.confirmed = False
                    events['fail_triggered'] = True
                    events['cooldown_set'] = True
            elif fail_suppress:
                self.fail_streak = 0
            if efficiency_window and len(self.emit_hist) >= int(efficiency_window) and m1_step_ms:
                avg_e = sum(self.emit_hist[-int(efficiency_window):]) / float(efficiency_window)
                avg_s = sum(self.step_hist[-int(efficiency_window):]) / float(efficiency_window)
                eff_tps = 1000.0 * avg_e / max(avg_s, 1e-6)
                m1_tps = 1000.0 / float(m1_step_ms)
                if eff_tps < m1_tps * float(self.cfg.min_eff_ratio or 0.95):
                    self.lookup_cooldown_left = max(int(self.cfg.cooldown_steps or 8), 12)
                    self.emit_hist = []
                    self.step_hist = []
                    self.confirmed = False
                    self.fail_streak = 0
                    events['efficiency_triggered'] = True
                    events['cooldown_set'] = True
        if confirm_mode and is_lk and int(drafted) > 0:
            if int(acc) >= int(drafted):
                self.confirmed = True
            elif (int(drafted) >= int(self.cfg.confirm_cooldown_min_drafted)
                  and int(acc) <= int(self.cfg.confirm_cooldown_max_acc)):
                self.confirmed = False
                self.m8_cooldown_left = int(self.cfg.cooldown_steps or 8)
                events['confirm_lost'] = True
                events['cooldown_set'] = True
            elif int(acc) == 0:
                self.confirmed = False
                events['confirm_lost'] = True
        return events

    def break_even_update(self, step_ms, emitted, m1_step_ms, win=None, margin=None):
        """Rolling break-even guard: True when M=1 target is faster than speculative step."""
        if not m1_step_ms:
            return False
        self.dflash_hist.append((float(step_ms), int(emitted)))
        w = max(2, int(win or self.cfg.break_even_win or 4))
        if len(self.dflash_hist) > max(w, 16):
            del self.dflash_hist[:-max(w, 16)]
        if len(self.dflash_hist) < w:
            return False
        recent = self.dflash_hist[-w:]
        mean_step = sum(x[0] for x in recent) / float(w)
        mean_emit = sum(x[1] for x in recent) / float(w)
        m = float(margin or self.cfg.break_even_margin or 1.05)
        return bool(mean_step > mean_emit * float(m1_step_ms) * m)


class BreakEvenGuard:
    """Small standalone rolling break-even guard shared by speculative sessions."""
    def __init__(self, win=4, margin=1.05):
        self.win = max(2, int(win)); self.margin = float(margin)
        self.hist = []

    def reset(self):
        self.hist = []

    def record(self, step_ms, emitted, m1_step_ms):
        if not m1_step_ms:
            return False
        self.hist.append((float(step_ms), int(emitted)))
        if len(self.hist) > max(self.win, 16):
            del self.hist[:-max(self.win, 16)]
        if len(self.hist) < self.win:
            return False
        rec = self.hist[-self.win:]
        mean_step = sum(x[0] for x in rec) / float(self.win)
        mean_emit = sum(x[1] for x in rec) / float(self.win)
        return bool(mean_step > mean_emit * float(m1_step_ms) * self.margin)


__all__ = ['FastSuffixMatcher','LookupEngine','LookupInfo','PointMassResult',
           'point_mass_accept','point_mass_accept_fast','spec_accept_dist',
           'fuse_with_neural_draft','LookupLadderConfig','LookupGuard','BreakEvenGuard']
