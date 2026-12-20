"""Shared paths/helpers for exp138 (Phase 10A Muse-Glimmer-1.5-30B)."""
from __future__ import annotations
import os, json, time, hashlib, re, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt138'
RES = EXP / 'results'
WORK = EXP / 'work'
SCRIPTS = EXP / 'scripts'
META = WORK / 'meta'
TOKDIR = WORK / 'muse_tokenizer'
CKPT = WORK / 'welq_muse_glimmer_30b_2.5bpw'
EVAL = WORK / 'eval_suite'
CAL = WORK / 'cal_bal_muse'
TEACHER = WORK / 'teacher_logprobs'
HFHUB = ROOT / 'hf_cache' / 'hub'
BF16_REPO = 'meta-models/Muse-Glimmer-1.5-30B'
ASSIST_REPO = 'meta-models/Muse-Glimmer-1.5-30B-assistant'
HONK_REPO = 'Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw'
BF16_SNAP = HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B' / 'snapshots'
ASSIST_SNAP = HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B-assistant' / 'snapshots'
HONK_SNAP = HFHUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-2.5bpw' / 'snapshots'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
PYDEPS = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
Q4_MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
CAL_QWEN = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt127_work/cal_bal_qwen4.pt')
V127 = ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'
V128 = ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
MTP = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
VISION = ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt'
V95 = ROOT / 'exp_opt/exp_opt95/work/welq_sphere_v95.pt'
DEV = 'cuda:0'
for d in (RES, WORK, META, TOKDIR):
    d.mkdir(parents=True, exist_ok=True)


def append(path, rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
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
    return AutoTokenizer.from_pretrained(str(path or TOKDIR))


def render_muse(tok, messages, **kw):
    """Render Muse chat template with frozen date (zero-leak / reproducibility)."""
    kw.setdefault('current_date', '2026-12-20')
    kw.setdefault('add_generation_prompt', False)
    return tok.apply_chat_template(messages, tokenize=False, **kw)


def encode_muse_conversation(tok, messages, **kw):
    """Return (ids, assistant_mask, prompt_sha, assistant_tokens, rendered_text).

    Assistant token mask marks fast-tokenizer tokens overlapping rendered assistant content
    spans; target token at position i is predicted from logits at i-1. Includes the trailing
    <|eot|> special token only if explicitly requested by keep_eot (default False).
    """
    text = render_muse(tok, messages, **kw)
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
        # Muse template escapes '<|' as '< |' and media placeholders
        variants = [c, c.replace('<|', '< |'), c.replace('<|', '< |').replace('<image>', '< image>').replace('<video>', '< video>')]
        idx = -1
        for v in variants:
            idx = text.find(v, search)
            if idx >= 0:
                c_eff = v
                break
        if idx < 0:
            for v in variants:
                idx = text.find(v)
                if idx >= 0:
                    c_eff = v
                    break
        if idx < 0:
            raise ValueError('message content not found in Muse template text')
        end = idx + len(c_eff)
        if m.get('role') == 'assistant':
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


def model_meta():
    m = json.load(open(META / 'muse_config.json'))
    return m, m['text_config']


def honk_meta():
    return json.load(open(META / 'honk_header_summary.json')), json.load(open(META / 'honk_tensor_meta.json'))


def config_bytes(shape):
    # WELQ exact stored bytes for a linear [M,N] matrix at each rate
    M, N = int(shape[0]), int(shape[1])
    out = {}
    for r in (2.0, 2.25, 2.5, 2.75, 3.0, 4.0):
        out[r] = int(M * N * r / 8) + 2 * (M + N) + 4
    return out


def make_ctx(x, pos):
    """Pad/trim prompt ids to requested context using repeated neutral filler text ids."""
    return list(x)[-pos:]
