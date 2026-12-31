"""Shared, family-agnostic WELQ speculation core (lookup + raw-headroom policy)."""
from .lookup import (
    FastSuffixMatcher, LookupEngine, LookupInfo, PointMassResult,
    point_mass_accept, point_mass_accept_fast, spec_accept_dist,
    fuse_with_neural_draft, LookupGuard, LookupLadderConfig, BreakEvenGuard,
)
from .policy import (
    SPEC_MODES, normalize_spec_mode, project_post_dflash_headroom_gib,
    resolve_spec_mode, install_spec_session_vram_defaults,
    install_spec_runtime_defaults, spec_telemetry, spec_health_fields,
    NEMOCHONK_POLICY, MUSE_POLICY, CASCADE3_POLICY,
)
__all__ = [
    'FastSuffixMatcher', 'LookupEngine', 'LookupInfo', 'PointMassResult',
    'point_mass_accept', 'point_mass_accept_fast', 'spec_accept_dist',
    'fuse_with_neural_draft', 'LookupGuard', 'LookupLadderConfig', 'BreakEvenGuard',
    'SPEC_MODES', 'normalize_spec_mode', 'project_post_dflash_headroom_gib',
    'resolve_spec_mode', 'install_spec_session_vram_defaults',
    'install_spec_runtime_defaults', 'spec_telemetry', 'spec_health_fields',
    'NEMOCHONK_POLICY', 'MUSE_POLICY', 'CASCADE3_POLICY',
]
