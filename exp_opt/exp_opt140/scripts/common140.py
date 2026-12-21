"""Shared paths/helpers for exp140 (Phase 11B Nemotron-Cascade-3 closeout)."""
from __future__ import annotations
import os, json, time, hashlib, re, math, struct, urllib.request
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt140'
EXP139 = ROOT / 'exp_opt/exp_opt139'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
META = WORK / 'meta'
META139 = EXP139 / 'work' / 'meta'
TOKDIR = META / 'bf16'
CKPT = WORK / 'welq_nemotron_cascade3_30b_3.0bpw'
EVAL = EXP139 / 'work' / 'eval_suite'
CAL = WORK / 'cal_bal_nemotron'
CAL139 = EXP139 / 'work' / 'cal_bal_nemotron'
TEACHER = EXP139 / 'work' / 'teacher_logprobs'
OLD_CKPT = EXP139 / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'
HFHUB = ROOT / 'hf_cache' / 'hub'
BF16_REPO = 'nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
HONK_REPO = 'Honkware/Nemotron-Labs-Cascade-3-30B-A3B-exl3-3.0bpw'
HONKSC_REPO = 'Honkware/Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-3.0bpw-H5'
BF16_SNAP = HFHUB / 'models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B' / 'snapshots'
HONK_SNAP = HFHUB / 'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-3.0bpw' / 'snapshots'
HONKSC_SNAP = HFHUB / 'models--Honkware--Nemotron-Labs-Cascade-3-30B-A3B-exl3-SC-3.0bpw-H5' / 'snapshots'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
DEV = 'cuda:0'
for d in (RES, WORK, META, CAL):
    d.mkdir(parents=True, exist_ok=True)


def append(path, rec, quiet=False):
    s = json.dumps(rec, sort_keys=True)
    if not quiet:
        print(s[:2000] + ('...' if len(s) > 2000 else ''), flush=True)
    with open(path, 'a') as f:
        f.write(s + '\n')


def sha(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def sha256_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def disk_free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def find_snap(root: Path):
    if not root.exists():
        return None
    snaps = sorted(p for p in root.iterdir() if p.is_dir())
    return snaps[-1] if snaps else None


def load_tok(path=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(path or TOKDIR), trust_remote_code=True)


def config_dict():
    return json.load(open(META / 'bf16/config.json'))


def layer_types():
    p = config_dict()['hybrid_override_pattern']
    m = {'M': 'mamba', 'E': 'moe', '*': 'attention', '-': 'mlp'}
    return [m[c] for c in p]


def render_nemotron(tok, messages, add_generation_prompt=False, **kw):
    kw.setdefault('add_generation_prompt', add_generation_prompt)
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def encode_nemotron_conversation(tok, messages, **kw):
    """Tokenize ChatML conversation; mask assistant content tokens (including final <|im_end|>? no).

    Returns (ids, mask, prompt_sha256, n_assistant, rendered_text).
    Target token at position i is predicted from logits at i-1 (assistant positions have p>=1).
    """
    text = render_nemotron(tok, messages, add_generation_prompt=False, **kw)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc['input_ids']]
    offs = enc['offset_mapping']
    spans = []
    search = 0
    for m in messages:
        role = m.get('role')
        c = m.get('content', '')
        if not isinstance(c, str):
            c = str(c)
        if not c:
            continue
        # template trims assistant content and adds a  thinking</think> prefix if absent
        variants = [c.strip(), c, c.replace('<|', ' <|')]
        idx = -1; c_eff = None
        for v in variants:
            if not v:
                continue
            idx = text.find(v, search)
            if idx >= 0:
                c_eff = v
                break
        if idx < 0:
            for v in variants:
                if not v:
                    continue
                idx = text.find(v)
                if idx >= 0:
                    c_eff = v
                    break
        if idx < 0:
            raise ValueError(f'message content not found in Nemotron template text: role={role} content={c[:80]!r}')
        end = idx + len(c_eff)
        if role == 'assistant':
            spans.append((idx, end))
        search = end
    mask = [0] * len(ids)
    for i, (s, e) in enumerate(offs):
        for a, b in spans:
            if s >= a and s <= b and e > s:
                mask[i] = 1
                break
    if mask and mask[0]:
        mask[0] = 0
    ph = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return ids, mask, ph, sum(mask), text


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def char64_set(s: str):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def honk_ceilings(tag='honk'):
    """Exact Honkware tensor byte ceilings by bucket from range-fetched safetensors headers."""
    tensors = json.load(open(META / tag / 'headers.json'))
    cats = {}
    for n, info in tensors.items():
        b = int(info[2])
        if n.startswith('lm_head'):
            k = 'lm_head'
        elif n.startswith('backbone.embeddings'):
            k = 'embed_tokens'
        elif n.startswith('backbone.layers.'):
            k = 'text_layers'
        elif n == 'backbone.norm_f.weight':
            k = 'final_norm'
        else:
            k = 'other'
        cats[k] = cats.get(k, 0) + b
    total = sum(cats.values())
    return dict(cats, total=total,
                text_all_excl_vision=cats['text_layers'] + cats.get('final_norm', 0) + cats['lm_head'] + cats['embed_tokens'])


def bf16_shapes():
    return json.load(open(META / 'bf16/headers.json'))
