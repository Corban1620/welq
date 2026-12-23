"""Shared paths/helpers for exp146 (Phase 14A NemoChonk-Nano-95B-A7B WELQ + native engine)."""
from __future__ import annotations
import os, json, time, hashlib, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
import numpy as np

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt146'
WORK = EXP / 'work'; RES = EXP / 'results'; SCRIPTS = EXP / 'scripts'
SRC = WORK / 'src_shards'; META = WORK / 'meta_src'; ABMETA = WORK / 'meta_ab'; ABROOT = WORK / 'ab_root'
EVAL = WORK / 'eval_suite'; WT2 = WORK / 'wt2'; CAL = WORK / 'cal_nemochonk'
TEACHER = WORK / 'teacher_logprobs'; WT2_TEACHER = WORK / 'teacher_logprobs_wt2'
HESS = WORK / 'hessians'; CKPT = WORK / 'welq_nemochonk_v146'; TMP = WORK / 'tmp'
AB_SHARDS = WORK / 'ab_shards'
for d in (RES, WORK, TMP, HESS): d.mkdir(parents=True, exist_ok=True)

N_LAYERS = 40
HIDDEN = 3072
VOCAB = 262144
N_EXPERTS = 512
EXPERTS_W1 = (4096, 768)   # [M,N]
EXPERTS_W2 = (768, 4096)   # [M,N]
EXPERT_MATRIX_ELEMS = 4096 * 768
UPGRADE_UNIT = 196608     # bytes for 2.0 -> 2.5 or 2.5 -> 3.0 (exact WELQ overhead)
WELQ_RATE_STORED = {
    2.0: 796164, 2.5: 992772, 3.0: 1189380, 3.5: 1385988, 4.0: 1589892,
}

def append(path, rec):
    s = json.dumps(rec, sort_keys=True)
    print(s, flush=True)
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'a') as f: f.write(s + '\n')

def sha256_file(path, chunk=32 * 2**20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def disk_free_gib(path=None):
    p = str(path or WORK)
    st = os.statvfs(p)
    return st.f_bavail * st.f_frsize / 2**30

def load_meta():
    return json.load(open(RES / 'step0_meta146.jsonl').readline())

def load_abliter8_budgets():
    """Exact per-layer/tensor bytes from abliter8 safetensors headers (all tensors)."""
    info = json.load(open(ABMETA / 'headers_info.json'))['tensors']
    layer_bytes = [0] * N_LAYERS
    exact_bytes = [0] * N_LAYERS
    quant_bytes = [0] * N_LAYERS
    expert_bytes = [0] * N_LAYERS
    embed = lm = final = other = 0
    for k, v in info.items():
        nb = int(v['nbytes'])
        if k.startswith('model.language_model.layers.'):
            L = int(k.split('.')[3])
            layer_bytes[L] += nb
            if '.ffn.experts.' in k: expert_bytes[L] += nb
            elif any(k.endswith(x) for x in ('.trellis', '.suh', '.svh', '.mul1')): quant_bytes[L] += nb
            else: exact_bytes[L] += nb
        elif k.startswith('model.language_model.embed_tokens'): embed += nb
        elif k.startswith('lm_head'): lm += nb
        elif k.startswith('model.language_model.'): final += nb
        else: other += nb
    return dict(layer=layer_bytes, exact=exact_bytes, dense=quant_bytes, expert=expert_bytes,
                embed=embed, lm_head=lm, final=final, other=other,
                text_layers=sum(layer_bytes), text_final=final,
                text_excl_embed=sum(layer_bytes) + final + lm,
                text_total_excl_vision_mtp=sum(layer_bytes) + final + lm + embed)

def load_cal():
    z = np.load(CAL / 'cal_nemochonk.npz')
    return z['tokens'].astype(np.int32)   # [4,32,2048]

def load_eval():
    man = json.load(open(EVAL / 'manifest146.json'))
    convs = [json.loads(l) for l in open(EVAL / 'eval_nemochonk.jsonl') if l.strip()]
    return man, convs

def load_wt2():
    man = json.load(open(WT2 / 'manifest146.json'))
    z = np.load(WT2 / 'wt2_slice.npz')
    return man, z

def disk_check(min_gib=15.0, tag=''):
    f = disk_free_gib(ROOT)
    assert f >= min_gib, f'disk free {f:.2f} GiB < {min_gib} {tag}'
    return f
