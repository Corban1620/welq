"""Audited model registry and metadata-only inventory helpers for Qwen4 / Mia EXL3 v2."""
from __future__ import annotations
import math, re

QWEN4_REPO = 'Qwen/Qwen4-35B-A3B'
MIA_REPOS = {
    '12GB': 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB',
    '16GB': 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB',
}
MIA_GPU_TEXT_BUDGET_GIB = {'12GB': 10.15, '16GB': 12.03}
QWEN4_FAMILIES = [
    'GDN attn', 'QSA attn', 'QSA indexer', 'MoE routed experts',
    'MoE shared experts', 'routers', 'Gated Residual / HyperConnections',
    'Engram / ngram_embedding', 'embed_tokens', 'lm_head', 'MTP', 'vision_tower',
]
DTYPE_BYTES = {'BF16': 2, 'F16': 2, 'BF16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1}


def classify_qwen4_tensor(name: str) -> str:
    """Map a Qwen4 parameter name to one of QWEN4_FAMILIES."""
    if name.startswith('model.visual.'):
        return 'vision_tower'
    if name.startswith('mtp.'):
        return 'MTP'
    if name == 'model.language_model.embed_tokens.weight':
        return 'embed_tokens'
    if name == 'lm_head.weight':
        return 'lm_head'
    if '.ple.' in name:
        return 'Engram / ngram_embedding'
    if 'hyper_connection' in name:
        return 'Gated Residual / HyperConnections'
    if 'linear_attn' in name:
        return 'GDN attn'
    if '.self_attn.indexer' in name:
        return 'QSA indexer'
    if '.self_attn' in name:
        return 'QSA attn'
    if '.mlp.experts.' in name:
        return 'MoE routed experts'
    if '.mlp.shared_expert' in name:
        return 'MoE shared experts'
    if '.mlp.gate.' in name:
        return 'routers'
    return 'other:' + name


def col256_compatible(shape) -> bool:
    """Col256 requires the last two dims (per-projection M,N) divisible by 256."""
    if len(shape) < 2:
        return False
    return int(shape[-2]) % 256 == 0 and int(shape[-1]) % 256 == 0


def tensor_meta(header_entry: dict) -> dict:
    shape = [int(x) for x in header_entry['shape']]
    dtype = header_entry['dtype']
    params = math.prod(shape) if shape else 1
    nbytes = params * DTYPE_BYTES[dtype]
    return dict(shape=shape, dtype=dtype, params=params, bf16_bytes=nbytes,
                col256_compatible=col256_compatible(shape))
