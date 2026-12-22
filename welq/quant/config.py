"""WELQ QUANTIZER V2 configuration and mode presets (Phase 13A).

Modes:
  fast  : off-policy balanced calibration (~128-256k), proxy-sensitivity
          allocator, 32-step TB_circ + P2B16, H_seq=0.80 H_q + 0.20 H_t, no Stage3.
  hq    : on-policy self-calibration (>=85% self-sampled + <=15% anchors),
          true-MSE global Lagrangian allocator (cold floor, <=2 MB slack),
          32-step TB_circ + P4aB16, optional INT8 LDLQ+BCD spine, H-weighted
          residual lm_head, no Stage3.
  ultra : hq + propagated block output-matching scale/norm tuning (Stage3) +
          end-to-end logit-KL tail polish.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple

BLOCK_MODES = ('col256', 'col128')
SPINE_MODES = ('trellis', 'int8_ldlq')
MODES = ('fast', 'hq', 'ultra')

# Locked Qwen3-4B geometry helpers are generic; model shapes come from config.
MATRIX_NAMES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


@dataclass
class QuantConfig:
    mode: str = 'hq'
    model_dir: Optional[str] = None
    output_dir: Optional[str] = None
    calibration_dir: Optional[str] = None
    prompts_file: Optional[str] = None
    eval_manifest: Optional[str] = None
    tail_manifest: Optional[str] = None
    teacher_dir: Optional[str] = None
    target_bpw: float = 2.25
    target_bytes: Optional[int] = None
    block_mode: str = 'col256'
    cold_floor_bpw: float = 2.0
    spine_mode: str = 'trellis'
    scale_tune_steps: int = 0
    tail_polish_steps: int = 0
    resume: bool = False

    # calibration / allocator / solver presets
    calibration_kind: str = 'onpolicy_selfcal'
    allocator: str = 'lagrangian_mse'
    gamma_tag: str = 'P4aB16'
    gammas: Tuple[float, ...] = (0.45, 0.20, 0.08, 0.03)
    tb_mode: int = 2
    tb_wrap_steps: int = 32
    h_seq_q: float = 0.80
    h_seq_t: float = 0.20
    mult: float = 1.08
    su_mode: str = 'blend05'
    n_lut: int = 1024
    blk_out: int = 128
    hessian_windows: int = 16
    noise_curve: Optional[dict] = None
    calibration_tokens: int = 196608
    lm_head_format: str = 'col128_res1_hweighted'
    lm_head_base_bpw: float = 4.0
    lm_head_residual_cols: int = 2560
    # Stage3
    block_scale_lr: float = 0.002
    tail_lr: float = 0.002
    seed: int = 144

    def validate(self):
        if self.mode not in MODES:
            raise ValueError(f'mode must be one of {MODES}, got {self.mode!r}')
        if self.block_mode not in BLOCK_MODES:
            raise ValueError(f'block_mode must be one of {BLOCK_MODES}')
        if self.spine_mode not in SPINE_MODES:
            raise ValueError(f'spine_mode must be one of {SPINE_MODES}')
        if self.scale_tune_steps < 0 or self.tail_polish_steps < 0:
            raise ValueError('stage3 step counts must be non-negative')
        return self

    def to_dict(self):
        d = asdict(self)
        d['gammas'] = list(self.gammas)
        return d


def preset(mode: str, **overrides) -> QuantConfig:
    """Return a validated QuantConfig for fast | hq | ultra."""
    mode = str(mode).lower()
    if mode == 'fast':
        cfg = QuantConfig(
            mode=mode, calibration_kind='offpolicy_balanced', allocator='proxy_sensitivity',
            gamma_tag='P2B16', gammas=(0.45, 0.20), tb_mode=2, tb_wrap_steps=32,
            h_seq_q=0.80, h_seq_t=0.20, mult=1.08, su_mode='blend05',
            lm_head_format='int6_row_symmetric', scale_tune_steps=0, tail_polish_steps=0,
            calibration_tokens=131072, hessian_windows=16, noise_curve=None)
    elif mode in ('hq', 'ultra'):
        cfg = QuantConfig(
            mode=mode, calibration_kind='onpolicy_selfcal', allocator='lagrangian_mse',
            gamma_tag='P4aB16', gammas=(0.45, 0.20, 0.08, 0.03), tb_mode=2, tb_wrap_steps=32,
            h_seq_q=0.80, h_seq_t=0.20, mult=1.08, su_mode='blend05',
            lm_head_format='int6_res1_hweighted', scale_tune_steps=0, tail_polish_steps=0,
            calibration_tokens=196608, hessian_windows=96, noise_curve=None)
        if mode == 'ultra':
            cfg.scale_tune_steps = 200
            cfg.tail_polish_steps = 200
    else:
        raise ValueError(f'unknown mode {mode!r}')
    for k, v in overrides.items():
        if v is not None:
            if not hasattr(cfg, k):
                raise ValueError(f'unknown config field {k!r}')
            setattr(cfg, k, v)
    return cfg.validate()


def layer_shapes(cfg_json: dict):
    """Return {matrix_name: (M_rows, N_cols)} for a Qwen3 dense layer."""
    h = int(cfg_json['hidden_size'])
    nh = int(cfg_json['num_attention_heads'])
    nkv = int(cfg_json['num_key_value_heads'])
    hd = int(cfg_json['head_dim'])
    inter = int(cfg_json['intermediate_size'])
    return {
        'q_proj': (nh * hd, h),
        'k_proj': (nkv * hd, h),
        'v_proj': (nkv * hd, h),
        'o_proj': (h, nh * hd),
        'gate_proj': (inter, h),
        'up_proj': (inter, h),
        'down_proj': (h, inter),
    }


def exact_bpw_ceiling(shapes: dict, target_bpw: float) -> int:
    """Exact integer byte ceiling for the linear-matrix payloads of one layer."""
    params = sum(int(M) * int(N) for M, N in shapes.values())
    bits = params * float(target_bpw)
    assert abs(bits - round(bits)) < 1e-6, (params, target_bpw, bits)
    return int(round(bits)) // 8


def fixed_norm_bytes(cfg_json: dict) -> int:
    h = int(cfg_json['hidden_size'])
    hd = int(cfg_json['head_dim'])
    return 2 * h * 2 + 2 * hd * 2


def layer_tensor_ceiling(shapes: dict, cfg_json: dict, target_bpw: float) -> int:
    return exact_bpw_ceiling(shapes, target_bpw) + fixed_norm_bytes(cfg_json)
