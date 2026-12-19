"""Shared paths/helpers for exp_opt131 (Phase 7C)."""
from __future__ import annotations
import os, sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt131/results'
SCRIPTS = ROOT / 'exp_opt/exp_opt131/scripts'
WORK = ROOT / 'exp_opt/exp_opt131/work'
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
SMOKE_INPUTS = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'

for p in (str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)


def setup_torch():
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    import torch
    return torch


def load_tok():
    from welq.engine.qwen4_engine import resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps()
    md = resolve_model_dir(None)
    return load_qwen4_tokenizer(md), md


def cmp_logits(a, b):
    import torch
    a = a.detach().float().reshape(-1)
    b = b.detach().float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    diff = a - b
    return dict(cos=cos, rel_l2=float(diff.norm() / (b.norm() + 1e-30)),
                max_abs=float(diff.abs().max()))
