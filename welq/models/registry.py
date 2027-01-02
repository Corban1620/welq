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


# ---------------- multi-architecture runtime dispatch (exp138) ----------------
MODEL_FAMILIES = ('qwen4_moe', 'muse_glimmer_dense', 'nemotron_h', 'sage_a15', 'qwen3_5_moe')
_EXTRA_MODEL_FAMILIES = ('nemochonk',)


def detect_model_family(checkpoint_dir) -> str:
    """Read welq_config.json model_family; legacy checkpoints default to qwen4_moe."""
    import json
    from pathlib import Path
    p = Path(checkpoint_dir) / 'welq_config.json'
    if p.exists():
        fam = json.loads(p.read_text()).get('model_family')
        if fam:
            if fam not in MODEL_FAMILIES and fam not in _EXTRA_MODEL_FAMILIES:
                raise ValueError(f'unknown model_family {fam!r} in {p}')
            return str(fam)
    cp = Path(checkpoint_dir) / 'config.json'
    if cp.exists():
        try:
            mt = json.loads(cp.read_text()).get('model_type')
            if mt in ('nemochonk', 'nemochonk_text'):
                return 'nemochonk'
            if mt in ('qwen3_5_moe', 'qwen3_5_moe_text'):
                return 'sage_a15'
        except Exception:
            pass
    return 'qwen4_moe'


def load_family_tokenizer(checkpoint_dir, model_dir=None):
    import json
    from pathlib import Path
    fam = detect_model_family(checkpoint_dir)
    if fam in ('muse_glimmer_dense', 'nemotron_h'):
        from transformers import AutoTokenizer
        cfg = json.loads((Path(checkpoint_dir) / 'welq_config.json').read_text())
        tdir = Path(model_dir) if model_dir else (Path(checkpoint_dir) / cfg.get('tokenizer_subdir', 'tokenizer'))
        return AutoTokenizer.from_pretrained(str(tdir), trust_remote_code=True), tdir
    if fam in ('sage_a15', 'qwen3_5_moe'):
        from welq.chat.sage_a15 import load_sage_tokenizer
        tdir = Path(model_dir) if model_dir else Path(checkpoint_dir)
        return load_sage_tokenizer(tdir), tdir
    if fam == 'nemochonk':
        from transformers import AutoTokenizer
        if model_dir:
            tdir = Path(model_dir)
        else:
            cand = Path(checkpoint_dir) / 'tokenizer'
            tdir = cand if cand.exists() else Path(checkpoint_dir)
        return AutoTokenizer.from_pretrained(str(tdir), trust_remote_code=True), tdir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_engine import resolve_model_dir
    md = resolve_model_dir(Path(checkpoint_dir), model_dir)
    return load_qwen4_tokenizer(md), md


def create_engine(checkpoint_dir, **kwargs):
    fam = detect_model_family(checkpoint_dir)
    if fam in ('sage_a15', 'qwen3_5_moe'):
        from welq.engine.sage_engine import SageEngine
        return SageEngine(checkpoint_dir, **kwargs), 'sage_a15'
    if fam == 'muse_glimmer_dense':
        from welq.engine.muse_engine import MuseEngine
        return MuseEngine(checkpoint_dir, **kwargs), fam
    if fam == 'nemotron_h':
        from welq.engine.nemotron_engine import NemotronEngine
        return NemotronEngine(checkpoint_dir, **kwargs), fam
    if fam == 'nemochonk':
        from welq.engine.nemochonk_engine import NemoChonkEngine
        return NemoChonkEngine(checkpoint_dir, **kwargs), fam
    from welq.engine.qwen4_engine import Qwen4Engine
    return Qwen4Engine(checkpoint_dir, **kwargs), fam
