"""Shared paths/helpers for exp144 (Phase 13A WELQ QUANTIZER V2 pipeline)."""
from __future__ import annotations
import os, json, time, hashlib, re, glob
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt144'
RES = EXP / 'results'; WORK = EXP / 'work'; SCRIPTS = EXP / 'scripts'
DATA = WORK / 'data'
EVAL = WORK / 'eval_suite'
TAIL = WORK / 'tail_set'
CAL = WORK / 'cal_sc'
CAL_OFF = WORK / 'cal_offpolicy'
TEACHER = WORK / 'teacher_logprobs'
CKPTS = WORK / 'checkpoints'
HESS = WORK / 'hessians'
META = WORK / 'meta'
SNAP = None
MODEL_REPO = 'Qwen/Qwen3-4B-Instruct-2507'
BF16_SNAP_GLOB = str(ROOT / 'hf_cache/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/*')
for d in (RES, WORK, DATA, EVAL, TAIL, CAL, CAL_OFF, TEACHER, CKPTS, HESS, META):
    d.mkdir(parents=True, exist_ok=True)


def append(path, rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def find_snap():
    snaps = sorted(glob.glob(BF16_SNAP_GLOB))
    assert snaps, 'Qwen3-4B BF16 snapshot missing'
    return Path(snaps[-1])


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def char64_set(s: str):
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def load_tok(snap=None):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(snap or find_snap()))


def load_model(snap=None):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(
        str(snap or find_snap()), torch_dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map='cuda:0')
    m.eval()
    return m


def render_qwen3(tok, messages, add_generation_prompt=False):
    return tok.apply_chat_template(messages, tokenize=False,
                                   add_generation_prompt=add_generation_prompt)


def encode_qwen3_conversation(tok, messages, add_generation_prompt=False):
    """Return ids, assistant mask (target positions), prompt_sha, assistant_tokens, rendered text.

    Uses fast tokenizer offset mapping over native Qwen3 chat template spans; the
    target position i is scored with logits at i-1.
    """
    text = render_qwen3(tok, messages, add_generation_prompt=add_generation_prompt)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = [int(x) for x in enc['input_ids']]
    offs = enc['offset_mapping']
    spans = []
    search = 0
    for m in messages:
        c = m.get('content', '')
        if not isinstance(c, str):
            c = str(c)
        if not c:
            continue
        idx = text.find(c, search)
        if idx < 0:
            idx = text.find(c)
        if idx < 0:
            raise ValueError(f'content not found in Qwen3 template: {c[:40]!r}')
        end = idx + len(c)
        if m.get('role') == 'assistant' and not add_generation_prompt:
            spans.append((idx, end))
        search = end
    mask = [0] * len(ids)
    for i, (s, e) in enumerate(offs):
        if e <= s:
            continue
        for a, b in spans:
            if s >= a and s < b:
                mask[i] = 1
                break
    if mask:
        mask[0] = 0
    ph = hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return ids, mask, ph, sum(mask), text


def split_prompt_for_selfcal(tok, messages, max_prompt_tokens=1024):
    """Render a conversation up to just after the last user message (generate prompt)."""
    last_user = None
    for i, m in enumerate(messages):
        if m.get('role') == 'user':
            last_user = i
    if last_user is None:
        return None, None
    prefix = messages[:last_user + 1]
    try:
        text = render_qwen3(tok, prefix, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False)['input_ids']
    except Exception:
        return None, None
    if not ids or len(ids) > max_prompt_tokens:
        return None, None
    return [int(x) for x in ids], text


def bucket_of_domain(domain: str):
    d = domain.lower()
    if 'code' in d or 'agentic' in d:
        return 0
    if 'math' in d:
        return 1
    if 'tools' in d:
        return 2
    return 3


BUCKET_NAMES = ['B1_code', 'B2_math', 'B3_tools', 'B4_chat']


def matrix_stored_bytes(M, N, bpw, block='col256'):
    """Exact stored bytes for one packed matrix tile payload + fp16 su/sv + fp32 Delta."""
    if block == 'col256':
        assert M % 256 == 0 and N % 8 == 0
        payload = (M // 256) * (N // 8) * 32 * (8 * int(round(bpw * 2)) if False else 0)
    # Exact payload formula from codebooks: M*N*bpw bits / 8 = M*N*bpw/8 bytes,
    # including fractional alternating-k (Col256 2.25/2.75; Col128 2.25/2.75).
    num = M * N * float(bpw) / 8.0
    assert abs(num - round(num)) < 1e-6, (M, N, bpw, num)
    return int(round(num)) + 2 * (M + N) + 4
