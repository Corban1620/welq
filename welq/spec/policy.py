"""Universal raw-headroom ``spec_mode`` policy for all WELQ families (v1.0).

Single policy formula::

    raw = max(0, budget_gib - reserved_gib - safety_gib - dflash_footprint_gib)
    auto -> lookup iff raw < threshold_gib (default 1.0), else dflash

Each family supplies a :class:`SpecPolicy` with its VRAM env names/defaults and
dflash footprint.  The resolver accepts the uniform modes
``auto | dflash | lookup | off`` plus aliases ``dflash2/dmtp -> dflash`` and
``none/None/'' -> off``.
"""
from __future__ import annotations
from dataclasses import dataclass
import os

SPEC_MODES = ('auto', 'dflash', 'lookup', 'off')
_ALIASES = {'dflash2': 'dflash', 'dmtp': 'dflash', 'none': 'off', '': 'off'}
SPEC_DYN_T1_BUDGET_GIB = 14.80
SPEC_SAFETY_MB = 64.0
SPEC_SAFETY_GIB = SPEC_SAFETY_MB / 1024.0
SPEC_AUTO_LOOKUP_HEADROOM_GIB = 1.0
SPEC_SESSION_SAFETY_MB = 64
SPEC_SESSION_DYN_T1_BUDGET_GIB = '14.80'
SPEC_DFLASH_FOOTPRINT_GIB = 0.95


@dataclass(frozen=True)
class SpecPolicy:
    family: str
    budget_env: str = 'WELQ_DYN_T1_BUDGET_GIB'
    safety_env: str = 'WELQ_DYN_T1_SAFETY_MB'
    footprint_env: str = 'WELQ_DFLASH_FOOTPRINT_GIB'
    threshold_env: str = 'WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB'
    default_budget_gib: float = 14.80
    default_safety_gib: float = 64.0 / 1024.0
    default_footprint_gib: float = 0.95
    default_threshold_gib: float = 1.0
    safety_in_gib: bool = False
    subtract_dyn_t1: bool = False
    call_empty_cache: bool = False
    supports_dflash: bool = True
    supports_lookup: bool = True
    allowed_modes: tuple = SPEC_MODES

    def default_safety(self):
        return float(self.default_safety_gib)

    def safety_from_env(self, env):
        val = env.get(self.safety_env)
        if val in (None, ''):
            return self.default_safety()
        x = float(val)
        return x if self.safety_in_gib else x / 1024.0


NEMOCHONK_POLICY = SpecPolicy(
    family='nemochonk',
    budget_env='WELQ_DYN_T1_BUDGET_GIB',
    safety_env='WELQ_DYN_T1_SAFETY_MB',
    footprint_env='WELQ_DFLASH_FOOTPRINT_GIB',
    threshold_env='WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB',
    default_budget_gib=14.80, default_safety_gib=64.0 / 1024.0,
    default_footprint_gib=0.95, default_threshold_gib=1.0,
    subtract_dyn_t1=True, call_empty_cache=True, supports_dflash=True)

MUSE_POLICY = SpecPolicy(
    family='muse_glimmer_dense',
    budget_env='WELQ_MUSE_DYN_T1_BUDGET_GIB',
    safety_env='WELQ_MUSE_SPEC_SAFETY_GIB',
    footprint_env='WELQ_MUSE_DFLASH_FOOTPRINT_GIB',
    threshold_env='WELQ_MUSE_SPEC_AUTO_LOOKUP_HEADROOM_GIB',
    default_budget_gib=14.80, default_safety_gib=64.0 / 1024.0,
    default_footprint_gib=2.30, default_threshold_gib=1.0,
    safety_in_gib=True, subtract_dyn_t1=False, call_empty_cache=False,
    supports_dflash=True)

SAGE_SPEC_MODES = ('auto', 'mtp', 'lookup', 'off')

SAGE_POLICY = SpecPolicy(
    family='sage_a15',
    budget_env='WELQ_SAGE_DYN_T1_BUDGET_GIB',
    safety_env='WELQ_SAGE_SPEC_SAFETY_GIB',
    footprint_env='WELQ_SAGE_MTP_FOOTPRINT_GIB',
    threshold_env='WELQ_SAGE_SPEC_AUTO_LOOKUP_HEADROOM_GIB',
    default_budget_gib=14.80, default_safety_gib=64.0 / 1024.0,
    default_footprint_gib=0.45, default_threshold_gib=1.0,
    safety_in_gib=True, subtract_dyn_t1=False, call_empty_cache=False,
    supports_dflash=False, supports_lookup=True, allowed_modes=SAGE_SPEC_MODES)

CASCADE3_POLICY = SpecPolicy(
    family='nemotron_h',
    budget_env='WELQ_DYN_T1_BUDGET_GIB',
    safety_env='WELQ_DYN_T1_SAFETY_MB',
    footprint_env='WELQ_CASCADE_DFLASH_FOOTPRINT_GIB',
    threshold_env='WELQ_SPEC_AUTO_LOOKUP_HEADROOM_GIB',
    default_budget_gib=14.80, default_safety_gib=64.0 / 1024.0,
    default_footprint_gib=0.0, default_threshold_gib=1.0,
    subtract_dyn_t1=False, call_empty_cache=True, supports_dflash=False)


def _policy(policy=None):
    return policy if policy is not None else NEMOCHONK_POLICY


def normalize_spec_mode(requested='auto', policy=None, env=None):
    """Normalize mode aliases and validate against a family policy's allowed modes."""
    pol = _policy(policy)
    req = str(requested if requested is not None else 'off').strip().lower()
    req = _ALIASES.get(req, req)
    allowed = tuple(pol.allowed_modes or SPEC_MODES)
    if req not in allowed:
        raise ValueError(f'unsupported spec_mode {requested!r} for {pol.family}; expected one of {allowed}')
    return req


def project_post_dflash_headroom_gib(engine=None, policy=None, dflash_footprint_gib=None,
                                     env=None):
    """Raw projected post-DFlash VRAM headroom (GiB); no bitrate/tier normalization."""
    pol = _policy(policy)
    env = os.environ if env is None else env
    try:
        budget = float(env.get(pol.budget_env) or pol.default_budget_gib)
        safety = pol.safety_from_env(env)
        fpval = env.get(pol.footprint_env)
        if fpval not in (None, ''):
            fp = float(fpval)
        elif dflash_footprint_gib is not None:
            fp = float(dflash_footprint_gib)
        else:
            fp = float(pol.default_footprint_gib)
        if budget <= 0.0:
            return 0.0
        if pol.call_empty_cache:
            try:
                import torch as _torch
                _torch.cuda.empty_cache()
            except Exception:
                pass
        reserved = None
        if engine is not None and hasattr(engine, 'vram_gib'):
            try:
                reserved = float(engine.vram_gib().get('reserved', 0.0))
            except Exception:
                reserved = None
        if reserved is None:
            import torch as _torch
            reserved = float(_torch.cuda.memory_reserved()) / float(2 ** 30)
        if pol.subtract_dyn_t1 and engine is not None:
            try:
                dyn_b = float(getattr(engine, '_dyn_t1_bytes', 0.0) or 0.0)
                if dyn_b > 0.0:
                    reserved = max(0.0, reserved - dyn_b / float(2 ** 30))
            except Exception:
                pass
        return max(0.0, float(budget) - reserved - float(safety) - float(fp))
    except Exception:
        return 0.0


def resolve_spec_mode(engine, requested='auto', dflash_factory=None, projected=None,
                      policy=None, env=None):
    """Resolve session-level spec_mode using the single raw-headroom policy."""
    pol = _policy(policy)
    env = os.environ if env is None else env
    req = normalize_spec_mode(requested, pol)
    if req == 'off' or req == 'lookup':
        return req
    if req == 'dflash':
        if not pol.supports_dflash:
            return 'lookup'
        return 'dflash'
    # auto
    if (not pol.supports_dflash) or (not pol.supports_lookup):
        return 'lookup' if pol.supports_lookup else 'off'
    if dflash_factory is None:
        return 'lookup'
    threshold = float(env.get(pol.threshold_env) or pol.default_threshold_gib)
    if projected is None:
        projected = project_post_dflash_headroom_gib(engine, pol, env=env)
    return 'lookup' if float(projected) < threshold else 'dflash'


def install_spec_session_vram_defaults(env=None, requested='auto', policy=None):
    """Install family session VRAM defaults without overriding explicit env values."""
    pol = _policy(policy)
    env = os.environ if env is None else env
    req = str(requested if requested is not None else 'auto').strip().lower()
    req = _ALIASES.get(req, req)
    if req in ('auto', 'lookup', 'dflash') and pol.supports_dflash:
        env.setdefault(pol.budget_env, SPEC_SESSION_DYN_T1_BUDGET_GIB)
        env.setdefault(pol.safety_env, str(SPEC_SESSION_SAFETY_MB))
    elif req in ('auto', 'lookup'):
        env.setdefault(pol.budget_env, SPEC_SESSION_DYN_T1_BUDGET_GIB)
        env.setdefault(pol.safety_env, str(SPEC_SESSION_SAFETY_MB))
    return env


def install_spec_runtime_defaults(env=None, requested='auto', policy=None):
    """Apply canonical 16 GB speculative runtime defaults (NemoChonk v1.0 contract)."""
    pol = _policy(policy)
    env = os.environ if env is None else env
    req = str(requested if requested is not None else 'auto').strip().lower()
    req = _ALIASES.get(req, req)
    if req in ('auto', 'lookup', 'dflash') or req == 'auto':
        env.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
        env.setdefault('WELQ_DYN_T1_BUDGET_GIB', SPEC_SESSION_DYN_T1_BUDGET_GIB)
        env.setdefault('WELQ_DYN_T1_SAFETY_MB', str(SPEC_SESSION_SAFETY_MB))
        env.setdefault('WELQ_PF_RECENCY_MAX', '0')
        env.setdefault('WELQ_DFLASH_RESERVE', '0')
    return env


def spec_telemetry(*, requested_spec_mode, resolved_spec_mode, raw_post_dflash_headroom_gib,
                   lookup_enabled=False, dflash_loaded=False, lookup_stats=None,
                   projected_post_dflash_t1_gib=None, extra=None):
    """Uniform speculation telemetry payload used by all family adapters."""
    req = requested_spec_mode
    res = resolved_spec_mode
    payload = dict(
        requested_spec_mode=req,
        resolved_spec_mode=res,
        spec_mode_requested=req,
        spec_mode=res,
        raw_post_dflash_headroom_gib=(None if raw_post_dflash_headroom_gib is None
                                      else float(raw_post_dflash_headroom_gib)),
        lookup_enabled=bool(lookup_enabled),
        dflash_loaded=bool(dflash_loaded),
        lookup_stats=lookup_stats,
    )
    if projected_post_dflash_t1_gib is not None:
        payload['projected_post_dflash_t1_gib'] = float(projected_post_dflash_t1_gib)
    if extra:
        payload.update(extra)
    return payload


def spec_health_fields(*, family, version='1.0.0', requested_spec_mode, resolved_spec_mode,
                       raw_post_dflash_headroom_gib, lookup_enabled=False,
                       dflash_loaded=False, lookup_stats=None, **extra):
    """Standard /health speculation fields shared by NemoChonk/Cascade-3/Muse servers."""
    payload = dict(
        family=family,
        version=str(version),
        requested_spec_mode=requested_spec_mode,
        resolved_spec_mode=resolved_spec_mode,
        raw_post_dflash_headroom_gib=raw_post_dflash_headroom_gib,
        lookup_enabled=bool(lookup_enabled),
        dflash_loaded=bool(dflash_loaded),
        lookup_stats=lookup_stats,
    )
    payload.update(extra)
    return payload


__all__ = [
    'SPEC_MODES', 'SPEC_DYN_T1_BUDGET_GIB', 'SPEC_SAFETY_MB', 'SPEC_SAFETY_GIB',
    'SPEC_AUTO_LOOKUP_HEADROOM_GIB', 'SPEC_SESSION_SAFETY_MB',
    'SPEC_SESSION_DYN_T1_BUDGET_GIB', 'SPEC_DFLASH_FOOTPRINT_GIB',
    'SpecPolicy', 'NEMOCHONK_POLICY', 'MUSE_POLICY', 'CASCADE3_POLICY', 'SAGE_POLICY', 'SAGE_SPEC_MODES',
    'normalize_spec_mode', 'project_post_dflash_headroom_gib', 'resolve_spec_mode',
    'install_spec_session_vram_defaults', 'install_spec_runtime_defaults',
    'spec_telemetry', 'spec_health_fields',
]


def resolve_sage_spec_mode(engine, requested='auto', env=None):
    """Resolve Sage spec_mode among auto|mtp|lookup|off.

    Returns (resolved_mode, lookup_enabled).  auto uses MTP+Lookup when the
    checkpoint carries an MTP layer, otherwise lookup; explicit mtp/lookup/off
    are preserved (mtp falls back to lookup when no MTP layer exists).
    """
    env = os.environ if env is None else env
    req = normalize_spec_mode(requested, SAGE_POLICY)
    has_mtp = bool(getattr(engine, 'mtp', None) is not None)
    if req == 'off':
        return 'off', False
    if req == 'lookup':
        return 'lookup', True
    if req == 'mtp':
        return ('mtp', False) if has_mtp else ('lookup', True)
    # auto: MTP+Lookup fused when MTP exists, else lookup
    return ('mtp', True) if has_mtp else ('lookup', True)
