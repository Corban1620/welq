"""Raw-headroom spec_mode discipline for the Muse-Glimmer WELQ family (exp165).

Mirrors the NemoChonk exp163 production policy at family scope:
  * modes: auto | dflash | lookup | off (legacy dflash2/dmtp/none aliases accepted)
  * auto resolves from physical post-DFlash VRAM headroom, never tier names:
        raw = max(0, budget_gib - reserved_gib - safety_gib - dflash_footprint_gib)
    auto -> lookup iff raw < WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB (default 1.0)
"""
from __future__ import annotations
import os

SPEC_MODES = ('auto', 'dflash', 'lookup', 'off')
SPEC_DYN_T1_BUDGET_GIB = 14.80
SPEC_SAFETY_GIB = 64.0 / 1024.0
SPEC_DFLASH_FOOTPRINT_GIB = 2.30
SPEC_AUTO_LOOKUP_HEADROOM_GIB = 1.0
_ALIASES = {'dflash2': 'dflash', 'dmtp': 'dflash', 'none': 'off', '': 'off'}


def normalize_spec_mode(requested='auto'):
    req = str(requested if requested is not None else 'off').strip().lower()
    req = _ALIASES.get(req, req)
    if req not in SPEC_MODES:
        raise ValueError(f'unsupported spec_mode {requested!r}; expected one of {SPEC_MODES}')
    return req


def project_post_dflash_headroom_gib(engine=None, dflash_footprint_gib=None):
    """Raw projected post-DFlash headroom (GiB), no bitrate/tier normalisation."""
    try:
        budget = float(os.environ.get('WELQ_MUSE_DYN_T1_BUDGET_GIB',
                                      str(SPEC_DYN_T1_BUDGET_GIB)) or SPEC_DYN_T1_BUDGET_GIB)
        safety = float(os.environ.get('WELQ_MUSE_SPEC_SAFETY_GIB',
                                      str(SPEC_SAFETY_GIB)) or SPEC_SAFETY_GIB)
        fp = float(os.environ.get('WELQ_MUSE_DFLASH_FOOTPRINT_GIB',
                                  str(SPEC_DFLASH_FOOTPRINT_GIB if dflash_footprint_gib is None
                                      else dflash_footprint_gib)))
        if budget <= 0.0:
            return 0.0
        if engine is not None and hasattr(engine, 'vram_gib'):
            reserved = float(engine.vram_gib().get('reserved', 0.0))
        else:
            import torch
            reserved = float(torch.cuda.memory_reserved()) / float(2 ** 30)
        return max(0.0, budget - reserved - safety - fp)
    except Exception:
        return 0.0


def resolve_spec_mode(engine, requested='auto', dflash_factory=None, projected=None):
    """Resolve clean session-level spec_mode (auto/dflash/lookup/off)."""
    req = normalize_spec_mode(requested)
    if req != 'auto':
        return req
    if dflash_factory is None:
        return 'lookup'
    threshold = float(os.environ.get('WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB',
                                     str(SPEC_AUTO_LOOKUP_HEADROOM_GIB)) or SPEC_AUTO_LOOKUP_HEADROOM_GIB)
    if projected is None:
        projected = project_post_dflash_headroom_gib(engine)
    return 'lookup' if float(projected) < threshold else 'dflash'


__all__ = ['SPEC_MODES', 'normalize_spec_mode', 'project_post_dflash_headroom_gib',
           'resolve_spec_mode', 'SPEC_AUTO_LOOKUP_HEADROOM_GIB']
