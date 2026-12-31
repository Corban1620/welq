"""Compatibility wrapper for Muse-Glimmer ``spec_mode`` policy (v1.0 shared core).

All policy logic lives in :mod:`welq.spec.policy`; Muse uses ``MUSE_POLICY``
(raw post-DFlash headroom, footprint 2.30 GiB, WELQ_MUSE_* env overrides).
"""
from __future__ import annotations
from welq.spec.policy import (
    SPEC_MODES, SPEC_DYN_T1_BUDGET_GIB, SPEC_SAFETY_GIB, SPEC_DFLASH_FOOTPRINT_GIB,
    SPEC_AUTO_LOOKUP_HEADROOM_GIB, MUSE_POLICY, normalize_spec_mode,
    project_post_dflash_headroom_gib as _project, resolve_spec_mode as _resolve,
)


def project_post_dflash_headroom_gib(engine=None, dflash_footprint_gib=None, env=None):
    return _project(engine, policy=MUSE_POLICY, dflash_footprint_gib=dflash_footprint_gib, env=env)


def resolve_spec_mode(engine, requested='auto', dflash_factory=None, projected=None, env=None):
    return _resolve(engine, requested, dflash_factory=dflash_factory, projected=projected,
                    policy=MUSE_POLICY, env=env)


__all__ = ['SPEC_MODES', 'normalize_spec_mode', 'project_post_dflash_headroom_gib',
           'resolve_spec_mode', 'SPEC_AUTO_LOOKUP_HEADROOM_GIB', 'MUSE_POLICY']
