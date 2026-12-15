"""Qwen4 official tokenizer / chat encoder helpers (uses custom Qwen4Tokenizer + Qwen4ChatEncoder)."""
from __future__ import annotations
import hashlib, json, sys, importlib.util
from pathlib import Path


def load_qwen4_tokenizer(model_dir, extra_deps=None):
    model_dir = Path(model_dir)
    if extra_deps:
        sys.path.insert(0, str(extra_deps))
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    return tok


def _load_encoder(tok):
    # Qwen4 tokenizer dynamic module ships encoding_qwen4.py alongside tokenization_qwen4.py.
    mod = sys.modules.get(type(tok).__module__)
    search = []
    if mod is not None and getattr(mod, '__file__', None):
        search.append(Path(mod.__file__).resolve().parent)
    # prefer the module already loaded by tokenization_qwen4
    if mod is not None and getattr(mod, '__package__', None):
        loaded = sys.modules.get(mod.__package__ + '.encoding_qwen4')
        if loaded is not None:
            return loaded.Qwen4ChatEncoder(tok), loaded.IGNORE_INDEX
    for p in search:
        f = p / 'encoding_qwen4.py'
        if f.exists():
            name = '_qwen4_encoding_local'
            spec = importlib.util.spec_from_file_location(name, str(f))
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m
            spec.loader.exec_module(m)
            return m.Qwen4ChatEncoder(tok), m.IGNORE_INDEX
    raise ImportError('encoding_qwen4.py not found next to Qwen4 tokenizer module')


def encode_conversation_qwen4(tok, messages):
    """Return (input_ids, assistant_mask, prompt_sha256) using official Qwen4 chat encoder.

    Trainable labels from Qwen4ChatEncoder include assistant body and closing <|im_end|>,
    exclude prefilled think tags and all context; mask = labels != IGNORE_INDEX.
    """
    enc, ignore = _load_encoder(tok)
    ids, labels = enc.render_tokens_and_labels(messages)
    ids = [int(x) for x in ids]
    mask = [1 if int(x) != int(ignore) else 0 for x in labels]
    if mask and mask[0]:
        mask[0] = 0
    if sum(mask) == 0:
        raise ValueError('no assistant tokens scored')
    ph = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
    return ids, mask, ph
