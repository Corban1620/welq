"""Lossless speculative-sampling primitives for Qwen4 WELQ (exp130).

Distribution filtering matches welq/server.py greedy/sampled semantics:
temperature scaling -> optional top_k -> optional top_p (nucleus over the
remaining support) -> softmax.  All tensors stay on the caller's device; no
host synchronisation occurs inside filter_probs_logits or sample_probs_from_probs.
"""
from __future__ import annotations

import torch

__all__ = [
    "filter_probs_logits",
    "filtered_prob_at_tokens",
    "sample_probs_from_probs",
    "sample_filtered_logits_tensor",
    "sample_next_token",
    "sample_cdf_many",
    "direct_sample_many",
    "rejection_sample_many",
    "spec_accept_and_sample",
    "spec_accept_and_sample_fast",
]


@torch.no_grad()
def filter_probs_logits(logits, temperature=1.0, top_p=1.0, top_k=0):
    if temperature is None or float(temperature) <= 0.0:
        raise ValueError("temperature must be > 0 for stochastic filtering")
    orig = tuple(logits.shape)
    z = logits.float().reshape(-1, logits.shape[-1]) / float(temperature)
    V = z.shape[-1]
    k = int(top_k or 0)
    p = float(1.0 if top_p is None else top_p)
    if k > 0 and k < V:
        vals, inds = torch.topk(z, k, dim=-1)
        if 0.0 < p < 1.0:
            vs, order = torch.sort(vals, dim=-1, descending=True)
            ps = torch.softmax(vs, dim=-1)
            cum = torch.cumsum(ps, dim=-1)
            keep = (cum - ps) <= p
            ps = torch.where(keep, ps, torch.zeros_like(ps))
            ps = ps / ps.sum(dim=-1, keepdim=True)
            ps = torch.zeros_like(ps).scatter(-1, order, ps)
        else:
            ps = torch.softmax(vals, dim=-1)
        out = torch.zeros_like(z).scatter(-1, inds, ps)
    elif 0.0 < p < 1.0:
        vals, inds = torch.sort(z, dim=-1, descending=True)
        ps = torch.softmax(vals, dim=-1)
        cum = torch.cumsum(ps, dim=-1)
        keep = (cum - ps) <= p
        ps = torch.where(keep, ps, torch.zeros_like(ps))
        ps = ps / ps.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(z).scatter(-1, inds, ps)
    else:
        out = torch.softmax(z, dim=-1)
    return out.reshape(orig)


@torch.no_grad()
def filtered_prob_at_tokens(logits_rows, tokens, temperature=1.0, top_p=1.0, top_k=0):
    """Exact filtered normalised probability of specific tokens.

    logits_rows: [R, V]; tokens: [R].  Uses logsumexp + small top-k probe for the
    common top_k=0 nucleus path, with exact fallback to filter_probs_logits for
    rows whose nucleus extends beyond the probe or when top_k>0.
    """
    R = int(logits_rows.shape[0])
    z = logits_rows.float() / float(temperature)
    idx = tokens.long().reshape(-1, 1)
    k = int(top_k or 0)
    p = float(1.0 if top_p is None else top_p)
    V = z.shape[-1]
    lse = torch.logsumexp(z, dim=-1, keepdim=True)
    if k > 0 and k < V:
        probs = filter_probs_logits(logits_rows, temperature=temperature, top_p=p, top_k=k)
        return probs.gather(-1, idx).squeeze(-1)
    raw_target = torch.exp(z.gather(-1, idx).squeeze(-1) - lse.squeeze(-1))
    if not (0.0 < p < 1.0):
        return raw_target
    kp = min(128, V)
    vals, inds = torch.topk(z, kp, dim=-1)
    vs, order = torch.sort(vals, dim=-1, descending=True)
    ps_sorted = torch.exp(vs - lse)
    cum = torch.cumsum(ps_sorted, dim=-1)
    keep_sorted = (cum - ps_sorted) <= p
    keep = torch.zeros_like(keep_sorted).scatter(1, order, keep_sorted)
    ps_top = torch.exp(vals - lse)
    kept_mass = (ps_top * keep.to(ps_top.dtype)).sum(dim=-1)
    total_top = ps_top.sum(dim=-1)
    fallback = total_top <= p
    match = (inds == idx)
    in_top = match.any(dim=-1)
    pos = match.to(torch.int64).argmax(dim=-1)
    keep_at = keep.gather(1, pos.unsqueeze(1)).squeeze(1) & in_top
    out = torch.where(keep_at & (~fallback), raw_target / kept_mass.clamp_min(1e-30),
                      torch.zeros_like(raw_target))
    if bool(fallback.any().item()):
        fb = torch.nonzero(fallback, as_tuple=False).squeeze(1)
        full = filter_probs_logits(logits_rows[fb], temperature=temperature, top_p=p, top_k=0)
        vals_fb = full.gather(-1, idx[fb])
        out[fb] = vals_fb.squeeze(-1)
    return out


@torch.no_grad()
def sample_probs_from_probs(probs, generator=None):
    orig = tuple(probs.shape[:-1])
    V = probs.shape[-1]
    flat = probs.float().reshape(-1, V)
    tok = torch.multinomial(flat, 1, generator=generator)
    if len(orig) == 0:
        return tok.reshape(())
    return tok.reshape(*orig)


@torch.no_grad()
def sample_next_token(logits, temperature=1.0, top_p=1.0, top_k=0,
                      generator=None, presence_penalty=0.0, seen=None):
    x = logits.float()
    if presence_penalty and seen:
        x = x.clone()
        idx = torch.tensor(sorted(int(t) for t in seen), dtype=torch.long, device=x.device)
        x.index_add_(0, idx, torch.full((idx.numel(),), -float(presence_penalty),
                                        dtype=x.dtype, device=x.device))
    probs = filter_probs_logits(x, temperature=temperature, top_p=top_p, top_k=top_k)
    return int(sample_probs_from_probs(probs, generator=generator).item())


@torch.no_grad()
def sample_filtered_logits_tensor(logits, temperature=1.0, top_p=1.0, top_k=0, generator=None):
    """Sample one token from filtered logits without materialising zeros over V."""
    z = logits.float().reshape(-1) / float(temperature)
    k = int(top_k or 0); p = float(1.0 if top_p is None else top_p)
    if k > 0 and k < z.numel():
        probs = filter_probs_logits(z, temperature=1.0, top_p=p, top_k=k)
        return torch.multinomial(probs.reshape(1, -1), 1, generator=generator).reshape(())
    if 0.0 < p < 1.0:
        vals, inds = torch.sort(z, dim=-1, descending=True)
        ps = torch.softmax(vals, dim=-1)
        cum = torch.cumsum(ps, dim=-1)
        before = cum - ps
        keep = before <= p
        ps = torch.where(keep, ps, torch.zeros_like(ps))
        ps = ps / ps.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(ps.reshape(1, -1), 1, generator=generator)
        return inds.reshape(-1)[idx].reshape(())
    probs = torch.softmax(z, dim=-1)
    return torch.multinomial(probs.reshape(1, -1), 1, generator=generator).reshape(())


@torch.no_grad()
def sample_cdf_many(probs_row, n, generator=None):
    p = probs_row.float()
    V = p.numel()
    if int(n) <= 0:
        return torch.empty((0,), dtype=torch.long, device=p.device)
    cdf = torch.cumsum(p, dim=0)
    cdf[-1] = 1.0
    u = torch.rand(int(n), device=p.device, dtype=torch.float32, generator=generator)
    idx = torch.searchsorted(cdf, u.contiguous(), right=True)
    return idx.clamp_max(V - 1)


@torch.no_grad()
def direct_sample_many(probs_row, n, generator=None):
    return sample_cdf_many(probs_row, n, generator=generator)


@torch.no_grad()
def rejection_sample_many(p_row, q_row, n, generator=None):
    p = p_row.float()
    q = q_row.float()
    dev = p.device
    draft = sample_cdf_many(q, n, generator=generator)
    pv = p[draft]
    qv = q[draft]
    q_safe = torch.where(qv > 0, qv, torch.ones_like(qv))
    ratio = torch.where(qv > 0, torch.clamp(pv / q_safe, max=1.0),
                        torch.where(pv > 0, torch.ones_like(pv), torch.zeros_like(pv)))
    u = torch.rand(int(n), device=dev, dtype=torch.float32, generator=generator)
    out = draft.clone()
    rej = ~(u < ratio)
    if bool(rej.any().item()):
        res = torch.clamp(p - q, min=0)
        s = res.sum()
        m = int(rej.sum().item())
        if float(s.item()) > 0.0:
            res = res / s
        else:
            res = p
        out[rej] = sample_cdf_many(res, m, generator=generator)
    return out


@torch.no_grad()
def spec_accept_and_sample(p_probs, q_probs, draft_tokens, generator=None):
    """Vectorised Leviathan-Chen acceptance for one speculative step.

    p_probs: [M=K+1, V] target filtered probabilities
    q_probs: [K, V] draft filtered probabilities
    draft_tokens: K draft token ids
    Returns (accepted_prefix_len r, bonus_token_int).
    """
    K = int(q_probs.shape[0])
    dev = p_probs.device
    d = torch.as_tensor(list(draft_tokens), dtype=torch.long, device=dev)
    if K == 0:
        probs = p_probs[0]
        return 0, int(sample_probs_from_probs(probs, generator=generator).item())
    idx = torch.arange(K, device=dev)
    pv = p_probs[idx, d]
    qv = q_probs[idx, d]
    q_safe = torch.where(qv > 0, qv, torch.ones_like(qv))
    ratio = torch.where(qv > 0, torch.clamp(pv / q_safe, max=1.0),
                        torch.where(pv > 0, torch.ones_like(pv), torch.zeros_like(pv)))
    u = torch.rand(K, device=dev, dtype=torch.float32, generator=generator)
    ok = (u < ratio).tolist()
    r = 0
    for b in ok:
        if b:
            r += 1
        else:
            break
    if r < K:
        res = torch.clamp(p_probs[r] - q_probs[r], min=0)
        s = res.sum()
        if float(s.item()) > 0.0:
            probs = res / s
        else:
            probs = p_probs[r]
    else:
        probs = p_probs[K]
    bonus = int(torch.multinomial(probs.reshape(1, -1), 1, generator=generator).item())
    return r, bonus


@torch.no_grad()
def spec_accept_and_sample_fast(logits_m, q_logits, draft_tokens, temperature=0.6,
                                top_p=0.95, top_k=0, generator=None):
    """Fast exact-acceptance Leviathan-Chen step using target logits_m [M,V] and
    captured draft logits q_logits [K,V] (only the selected bonus/rejection row is
    fully sorted)."""
    K = len(draft_tokens)
    dev = logits_m.device
    if K == 0:
        probs = filter_probs_logits(logits_m[0], temperature=temperature, top_p=top_p, top_k=top_k)
        return 0, int(torch.multinomial(probs.reshape(1, -1), 1, generator=generator).item())
    d = torch.as_tensor(list(draft_tokens), dtype=torch.long, device=dev)
    rows = torch.cat((logits_m[:K].float(), q_logits[:K].float()), dim=0)
    toks = torch.cat((d, d), dim=0)
    at = filtered_prob_at_tokens(rows, toks, temperature=temperature, top_p=top_p, top_k=top_k)
    p_at = at[:K]; q_at = at[K:]
    q_safe = torch.where(q_at > 0, q_at, torch.ones_like(q_at))
    ratio = torch.where(q_at > 0, torch.clamp(p_at / q_safe, max=1.0),
                        torch.where(p_at > 0, torch.ones_like(p_at), torch.zeros_like(p_at)))
    u = torch.rand(K, device=dev, dtype=torch.float32, generator=generator)
    ok = (u < ratio).tolist()
    r = 0
    for b in ok:
        if b:
            r += 1
        else:
            break
    if r < K:
        p_row = filter_probs_logits(logits_m[r], temperature=temperature, top_p=top_p, top_k=top_k)
        q_row = filter_probs_logits(q_logits[r], temperature=temperature, top_p=top_p, top_k=top_k)
        res = torch.clamp(p_row - q_row, min=0)
        s = res.sum()
        probs = torch.where(s > 0, res / s.clamp_min(1e-30), p_row)
    else:
        probs = filter_probs_logits(logits_m[K], temperature=temperature, top_p=top_p, top_k=top_k)
    bonus = int(torch.multinomial(probs.reshape(1, -1), 1, generator=generator).item())
    return r, bonus
