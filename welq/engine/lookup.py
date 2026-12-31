"""Compatibility shim: the universal suffix lookup engine lives in welq.spec.lookup."""
from __future__ import annotations
from welq.spec.lookup import (
    FastSuffixMatcher, LookupEngine, LookupInfo, PointMassResult,
    point_mass_accept, point_mass_accept_fast, spec_accept_dist,
    fuse_with_neural_draft, LookupGuard, LookupLadderConfig, BreakEvenGuard,
    __all__ as _spec_all,
)
__all__ = list(_spec_all)
