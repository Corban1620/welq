"""GPU-resident exact filtered sampling and speculative rejection helpers.

Zero host transfers inside the filter/rejection math (except an optional tiny
candidate-bound scalar query when top_p and min_p are both active).  Discrete
outputs are sampled via inverse-CDF on device weights and returned as a single
2-element int64 tensor so callers can batch one pinned D2H readback per round.
"""
from __future__ import annotations
import os

import torch


def _apply_grammar_logits(x: torch.Tensor, grammar_mask) -> torch.Tensor:
    if grammar_mask is None:
        return x
    mask = grammar_mask if grammar_mask.dtype == torch.bool else unpack_bitmask(grammar_mask, x.shape[-1])
    return x.masked_fill(~mask, float('-inf'))


def unpack_bitmask(bits, vocab_size: int):
    """Expand uint32/int32 bitmask words [num_words] or [rows, num_words] to bool [.., vocab_size]."""
    words = bits.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, device=bits.device, dtype=torch.int64)
    b = ((words.unsqueeze(-1) >> shifts) & 1).bool()
    flat = b.reshape(*bits.shape[:-1], bits.shape[-1] * 32)
    return flat[..., :vocab_size].contiguous()


def filtered_probs_rows(logits: torch.Tensor, temperature=1.0, top_p=1.0, top_k=0,
                        min_p=0.0, grammar_mask=None) -> torch.Tensor:
    """Batched exact filtered categorical probabilities (reference formula per row).

    Returns shape [M, V] float32 on logits.device.  Matches the sequential reference
    filter (temperature -> top_k -> softmax -> min_p -> top_p) bit-for-bit on rows.
    """
    ndim = logits.ndim
    lg = logits.unsqueeze(0) if ndim == 1 else logits
    if grammar_mask is not None:
        lg = _apply_grammar_logits(lg.float(), grammar_mask)
    M = int(lg.shape[0])
    rows = [_exact_probs_1d(lg[i], temperature, top_p, top_k, min_p) for i in range(M)]
    out = torch.stack(rows, 0)
    return out[0] if ndim == 1 else out

def draw_from_row_weights(w: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Sample one categorical token index on GPU from 1D non-negative weights w and uniform scalar u."""
    c = torch.cumsum(w, dim=0)
    tot = c[-1]
    # searchsorted boundary: first index with c >= u*tot
    idx = torch.searchsorted(c, (u * tot).clamp_(min=0.0))
    # searchsorted 'left' (default) returns first >= value; for uniform continuous u this is exact
    return idx.clamp(max=int(w.numel()) - 1)


def _u_rand(n: int, device, generator):
    gdev = getattr(generator, 'device', device) if generator is not None else device
    u = torch.rand(n, device=gdev, generator=generator)
    if str(u.device) != str(device):
        u = u.to(device)
    return u


@torch.no_grad()
def sample_logits_token(logits: torch.Tensor, temperature=1.0, top_p=1.0, top_k=0,
                        min_p=0.0, generator=None, grammar_mask=None) -> int:
    """Filtered target-only sample (one scalar host readback on the fast path).

    Fast path (``WELQ_FAST_SAMPLE!=0``, top_p in (0,1), no grammar mask here):
    GPU softmax -> min_p -> sorted top-C shortlist -> exact top_p cumulative cutoff
    -> single packed scalar readback of (token, bad_flag).  If the top_p cutoff
    falls past the shortlist or lands on a probability tie, falls back to the
    exact full-vocab reference filter.  Distribution matches the reference filter.
    """
    lg = logits if logits.ndim == 1 else logits[0]
    if float(temperature or 0.0) <= 0.0:
        lg2 = _apply_grammar_logits(lg.float(), grammar_mask) if grammar_mask is not None else lg
        return int(lg2.argmax().item())
    if (os.environ.get('WELQ_FAST_SAMPLE', '1') != '0' and grammar_mask is None
            and top_p and 0.0 < float(top_p) < 1.0):
        dev = lg.device
        x = lg.float()
        if float(temperature) != 1.0:
            x = x / float(temperature)
        V = int(x.numel())
        if top_k and int(top_k) > 0 and int(top_k) < V:
            vals, inds = torch.topk(x, int(top_k))
            xf = torch.full_like(x, float('-inf')); xf[inds] = vals
            p = torch.softmax(xf, -1)
        else:
            p = torch.softmax(x, -1)
        if min_p and float(min_p) > 0:
            thr = p.amax() * float(min_p)
            p = torch.where(p >= thr, p, torch.zeros_like(p))
            p = p / p.sum().clamp_min(1e-30)
        C = min(V, max(4096, int(top_k or 0) + 2))
        cv, ci = torch.topk(p, C, dim=-1, sorted=True)
        ccum = torch.cumsum(cv, -1)
        keep = (ccum - cv) <= float(top_p)
        kt = keep.to(torch.int64).sum()
        prev_v = cv.gather(0, (kt - 1).clamp(min=0).reshape(1)).squeeze(0)
        next_v = cv.gather(0, kt.clamp(max=C - 1).reshape(1)).squeeze(0)
        bad = (kt >= C) | ((kt >= 1) & (prev_v == next_v)) | (kt < 1)
        pv = torch.where(keep, cv, torch.zeros_like(cv))
        pv = pv / pv.sum().clamp_min(1e-30)
        u = _u_rand(1, dev, generator)[0]
        cdf = torch.cumsum(pv, 0)
        idx = torch.searchsorted(cdf, (u * cdf[-1]).clamp(min=0.0)).clamp(max=C - 1)
        tok = ci[idx].to(torch.int64)
        packed = tok | (bad.to(torch.int64) << 32)
        v = int(packed.item())
        if (v >> 32) & 1:
            p2 = _exact_probs_1d(logits, temperature, top_p, top_k, min_p)
            u2 = _u_rand(1, dev, generator)[0]
            return int(draw_from_row_weights(p2, u2).item())
        return int(v & 0xFFFFFFFF)
    p = filtered_probs_rows(lg, temperature, top_p, top_k, min_p, grammar_mask=grammar_mask)
    u = _u_rand(1, lg.device, generator)[0]
    tok = draw_from_row_weights(p, u)
    return int(tok.item())


def pointmass_reject_pair(p: torch.Tensor, drafts_t: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact point-mass lookup speculative rejection on GPU.

    p: [K+1, V] normalized target probs; drafts_t: [K] int64; u: [K+1] uniforms.
    Returns GPU int64 tensor [accepted_drafts, bonus_token] with zero host syncs.
    Residual weights are materialized only for the first rejected row.
    """
    K = int(drafts_t.numel())
    dev = p.device
    if K == 0:
        tok = draw_from_row_weights(p[0], u[0])
        return torch.stack([torch.zeros((), dtype=torch.int64, device=dev), tok])
    d1 = drafts_t.to(device=dev, dtype=torch.long).reshape(K)
    dv = d1[:, None]
    pvals = p[:K].gather(1, dv).squeeze(1)
    acc = (u[:K] <= pvals)
    accepted = acc.to(torch.int32).cumprod(0).sum().to(torch.int64)
    r_idx = accepted.clamp(max=K - 1)
    pr = p.index_select(0, r_idx.reshape(1))[0].clone()
    # zero out residual mass at rejected draft token d_r (exact (p - delta_d)+ up to norm)
    pr.scatter_(0, d1.index_select(0, r_idx.reshape(1)), torch.zeros(1, dtype=torch.float32, device=dev))
    all_acc = (accepted >= K)
    wsel = torch.where(all_acc, p[K], pr)
    bonus = draw_from_row_weights(wsel, u[K])
    return torch.stack([accepted, bonus.to(torch.int64)])


def dflash_reject_pair(p: torch.Tensor, ql: torch.Tensor, loc: torch.Tensor,
                       sl_ids: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Exact distributional DFlash rejection on GPU with a single final pair output.

    p: [K+1, V] normalized target probs; ql: [K, S] draft logits; loc: [K] sampled
    shortlist indices; sl_ids: [S] global token ids for shortlist entries.
    Residual weights are materialized only for the first rejected row.
    """
    K = int(loc.numel())
    dev = p.device
    if K == 0:
        tok = draw_from_row_weights(p[0], u[0])
        return torch.stack([torch.zeros((), dtype=torch.int64, device=dev), tok])
    loc_t = loc.to(device=dev, dtype=torch.long).reshape(K)
    sl_t = sl_ids.to(device=dev, dtype=torch.long)
    drafts_t = sl_t[loc_t]
    qprob = torch.softmax(ql.float(), dim=-1)
    pd = p[:K].gather(1, drafts_t[:, None]).squeeze(1)
    qi = qprob.gather(1, loc_t[:, None]).squeeze(1)
    ratio = torch.where(qi > 0, torch.minimum(pd / qi.clamp_min(1e-30), torch.ones_like(pd)),
                        torch.where(pd > 0, torch.ones_like(pd), torch.zeros_like(pd)))
    acc = (u[:K] <= ratio)
    accepted = acc.to(torch.int32).cumprod(0).sum().to(torch.int64)
    r_idx = accepted.clamp(max=K - 1).reshape(1)
    pr = p.index_select(0, r_idx)[0]
    qrow = torch.zeros_like(pr)
    qrow.index_copy_(0, sl_t, qprob.index_select(0, r_idx)[0])
    resid = (pr - qrow).clamp_min(0.0)
    rsum = resid.sum()
    resid = torch.where(rsum <= 1e-12, pr, resid / rsum.clamp_min(1e-30))
    wsel = torch.where(accepted >= K, p[K], resid)
    bonus = draw_from_row_weights(wsel, u[K])
    return torch.stack([accepted, bonus.to(torch.int64)])


class PairReader:
    """Single pinned-buffer D2H readback + one event sync per round."""

    def __init__(self):
        self.pin = torch.empty(2, dtype=torch.int64, pin_memory=True)
        self.ev = torch.cuda.Event(enable_timing=False)

    def read(self, pair_gpu: torch.Tensor):
        self.pin.copy_(pair_gpu, non_blocking=True)
        self.ev.record(torch.cuda.current_stream())
        self.ev.synchronize()
        return int(self.pin[0]), int(self.pin[1])


def _exact_probs_1d(logits, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0):
    """Exact sequential reference filter formula (1D logits)."""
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


@torch.no_grad()
def pipelined_k0_tokens(eng, start_token_gpu, n_new: int, temperature=1.0, top_p=1.0,
                        top_k=0, min_p=0.005, generator=None, chunk: int = 32):
    """Run n_new sequential target decode graph steps with GPU-resident sampling.

    Uses GPU-embedding gather from pinned host BF16 table and direct CUDA graph replays
    (no per-step host token sync or CPU embedding indexing). Consumes the exact same
    multinomial draws per step as the synchronous reference loop. Returns Python list
    of n_new emitted tokens [t_0, ..., t_{n_new-1}] identical to synchronous stepping.
    """
    from welq.engine.nemochonk_prefill16 import get_prefill16_ext
    dev = eng.logits.device
    n_new = int(n_new)
    if not eng._can_step_graph_device() or int(eng.pos) + n_new > int(eng.max_ctx):
        cur = int(start_token_gpu.reshape(1)[0].item())
        out = []
        for _ in range(n_new):
            out.append(cur)
            eng.step(cur, use_graph=True)
            cur = int(torch.multinomial(_exact_probs_1d(eng.logits.detach(), temperature, top_p, top_k, min_p),
                                        1, generator=generator).reshape(-1)[0].item())
        return out
    eng._sync_gdp_canon()
    eng._ensure_moe_table_current()
    embp = eng._ensure_embed_pin_bf16()
    embp_ptr = embp.data_ptr()
    ext16 = get_prefill16_ext()
    gather = ext16.gather_embed_pin_pos
    g_emb = eng._g_emb; pos_buf = eng._pos_buf
    b = eng._graph_bundle
    g_short = b.layers_short
    g_long = b.layers_long if b.layers_long is not None else b.layers_short
    fg = b.final_graph
    dsa_lim = int(eng.cfg.dsa_topk)
    pos0 = int(eng.pos)
    cur_t = start_token_gpu.to(device=dev, dtype=torch.int64).reshape(1).squeeze(0)
    gen = generator if generator is not None else None
    out_cpu = []
    out_gpu = []
    step_i = 0
    for i in range(n_new):
        pos_i = pos0 + i
        out_gpu.append(cur_t)
        gather(embp_ptr, cur_t.reshape(1), g_emb, pos_buf, pos_i)
        (g_long if (pos_i + 1) > dsa_lim else g_short).replay()
        fg.replay()
        if os.environ.get('WELQ_FAST_SAMPLE_FILTER', '0') == '1' and top_p and 0.0 < float(top_p) < 1.0:
            p = fast_filtered_probs(eng.logits.detach(), temperature, top_p, top_k, min_p, check_ties=False)
        else:
            p = _exact_probs_1d(eng.logits.detach(), temperature, top_p, top_k, min_p)
        cur_t = torch.multinomial(p, 1, generator=gen).squeeze(0)
        step_i += 1
        if step_i >= max(1, int(chunk)):
            out_cpu.extend(int(x) for x in torch.stack(out_gpu).cpu().tolist())
            out_gpu = []
            step_i = 0
    eng.pos = pos0 + n_new
    eng._graph_argmax_valid = True
    if out_gpu:
        out_cpu.extend(int(x) for x in torch.stack(out_gpu).cpu().tolist())
    return out_cpu




def fast_filtered_probs(logits, temperature=1.0, top_p=1.0, top_k=0, min_p=0.0,
                        cand_cap=4096, check_ties=True):
    """Batched exact reference filter (temperature, top_k, softmax, min_p, top_p).

    Avoids full 262K-vocab sort for top_p via top-C candidates with exact cumulative
    cutoff; falls back per-row to reference full sort on boundary ties or flat
    distributions (one combined host check per call when check_ties=True).
    """
    ndim = logits.ndim
    lg = logits.unsqueeze(0) if ndim == 1 else logits
    M, V = int(lg.shape[0]), int(lg.shape[-1])
    x = lg.float()
    if float(temperature) != 1.0:
        x = x / float(temperature)
    if top_k and int(top_k) > 0 and int(top_k) < V:
        vals, inds = torch.topk(x, int(top_k), dim=-1)
        xf = torch.full_like(x, float('-inf'))
        xf.scatter_(1, inds, vals)
    else:
        xf = x
    p = torch.softmax(xf, dim=-1)
    if min_p and float(min_p) > 0:
        thr = p.amax(dim=-1, keepdim=True) * float(min_p)
        p = torch.where(p >= thr, p, torch.zeros_like(p))
        p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    if top_p and 0.0 < float(top_p) < 1.0:
        C = min(V, max(int(cand_cap), int(top_k or 0) + 2))
        cv, ci = torch.topk(p, C, dim=-1, sorted=True)
        ccum = torch.cumsum(cv, dim=-1)
        ckeep = (ccum - cv) <= float(top_p)
        nkeep = ckeep.to(torch.int64).sum(dim=-1)
        bad = (nkeep >= C)
        # boundary tie: cv[nkeep-1] == cv[nkeep] (guard nkeep==0 -> no tie)
        nk1 = (nkeep - 1).clamp(min=0)
        nk = nkeep.clamp(max=C - 1)
        prev_v = cv.gather(1, nk1.unsqueeze(1)).squeeze(1)
        next_v = cv.gather(1, nk.unsqueeze(1)).squeeze(1)
        bad = bad | ((nkeep >= 1) & (prev_v == next_v))
        if check_ties and bool(bad.any().item()):
            bad_idx = bad.nonzero(as_tuple=True)[0].cpu().tolist()
            out = torch.zeros_like(p)
            pv = torch.where(ckeep, cv, torch.zeros_like(cv))
            pv = pv / pv.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            out.scatter_(1, ci, pv)
            for r in bad_idx:
                out[r] = _exact_probs_1d(lg[r], temperature, top_p, top_k, min_p)
            return out.squeeze(0) if ndim == 1 else out
        pv = torch.where(ckeep, cv, torch.zeros_like(cv))
        pv = pv / pv.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        out = torch.zeros_like(p)
        out.scatter_(1, ci, pv)
        return out.squeeze(0) if ndim == 1 else out
    return p.squeeze(0) if ndim == 1 else p
