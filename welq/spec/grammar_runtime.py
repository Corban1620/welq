"""Runtime glue between GrammarSession (llguidance) and speculative/K0 loops.

Exactness contract:
  * GrammarSession committed tokens are always EMITTED tokens only.  ``pending``
    (the uncommitted bonus token from the previous round) is committed only when
    a round emits it inside ``inputs[:P]``.
  * Target verify row ``r`` predicts the token AFTER ``inputs[:r+1]``; therefore
    its grammar mask is the state after ``inputs[:r+1]`` (target_masks / plan).
  * Draft tokens are restricted to grammar-valid proposals.  Padding on the
    point-mass lookup path uses grammar-valid filler tokens so proposal tokens
    remain valid and verify graph widths M in {2,4,8} are preserved; padded
    proposals are ordinary deterministic point-mass drafts (accept prob p[d]).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


def grammar_active(gs) -> bool:
    return bool(gs is not None and getattr(gs, 'enabled', False))


def grammar_mask_prefill_logits(gs, logits):
    if not grammar_active(gs):
        return logits
    return gs.apply_mask(logits, inplace=True)


def _first_allowed_id(mask_tensor, exclude_ids=()) -> int:
    import torch
    ex = set(int(x) for x in exclude_ids)
    ids = torch.nonzero(mask_tensor.detach().cpu(), as_tuple=False).reshape(-1).tolist()
    for i in ids:
        if int(i) not in ex:
            return int(i)
    # all remaining allowed entries are EOS
    return int(ids[0]) if ids else int(exclude_ids[0] if exclude_ids else 0)


def grammar_plan_lookup(gs, drafts: Sequence[int], pending: int, width: int):
    """Point-mass lookup proposal plan with optional grammar-valid width padding.

    Returns (final_drafts, verify_inputs, row_masks_on_cpu).
    """
    vd = [int(x) for x in drafts]
    if not grammar_active(gs):
        vd = vd[:max(0, int(width))]
        return vd, [int(pending)] + vd, None
    plan = gs.speculative_plan(vd[:max(0, int(width))], pending=int(pending))
    vd = [int(x) for x in plan['drafts']]
    import os
    pad_enabled = os.environ.get('WELQ_GRAMMAR_PAD_WIDTH', '1') != '0'
    target_w = max(0, int(width)) if pad_enabled else len(vd)
    # Pad up to requested graph width with valid proposals (never exceed width).
    eos = set(int(x) for x in gs.eos_token_ids)
    while 0 < target_w and len(vd) < target_w:
        cur_masks = gs.target_masks([int(pending)] + vd, device='cpu')
        last_m = cur_masks[-1] if cur_masks else None
        if last_m is None:
            break
        fill = _first_allowed_id(last_m, exclude_ids=eos)
        # stop padding if only EOS allowed at this hypothetical position
        if fill in eos:
            break
        vd.append(int(fill))
    inputs = [int(pending)] + vd
    row_masks = gs.target_masks(inputs, device='cpu')
    return vd, inputs, row_masks


def grammar_plan_dflash(gs, drafts: Sequence[int], pending: int):
    """Distributional draft truncation plan (no extra padding so ql/loc align).

    Returns (final_drafts, verify_inputs, row_masks_on_cpu).
    """
    vd = [int(x) for x in drafts]
    if not grammar_active(gs):
        return vd, [int(pending)] + vd, None
    plan = gs.speculative_plan(vd, pending=int(pending))
    tvd = [int(x) for x in plan['drafts']]
    return tvd, list(plan['verify_inputs']), plan['row_masks']


def grammar_apply_verify_masks(gs, row_masks, rows):
    if not grammar_active(gs) or row_masks is None:
        return rows
    return gs.apply_row_masks(row_masks, rows, inplace=True)


def grammar_commit_emitted(gs, inputs: Sequence[int], P: int) -> None:
    if not grammar_active(gs):
        return
    P = max(0, min(int(P), len(inputs)))
    if P > 0:
        gs.commit_tokens([int(x) for x in inputs[:P]])


def grammar_mask_after(gs, tokens: Sequence[int]):
    """Mask governing the token AFTER ``tokens`` (non-mutating; None = unconstrained).

    For a single uncommitted ``pending`` token this returns the mask for the
    next token to be sampled from logits produced by consuming ``pending`` —
    matching the exactness contract that masks are for the state after the
    consumed prefix, while ``pending`` itself is committed only when emitted.
    """
    if not grammar_active(gs):
        return None
    seq = [int(x) for x in tokens]
    if not seq:
        return gs.token_mask()
    ms = gs.target_masks(seq)
    return ms[-1] if ms else None


def grammar_apply_mask_tensor(gs, logits, mask):
    """Apply a precomputed mask (or None) to logits in place; returns logits."""
    if not grammar_active(gs) or mask is None:
        return logits
    from welq.spec.grammar import apply_mask_to_logits
    return apply_mask_to_logits(logits, mask, inplace=True)
