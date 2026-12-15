"""Adapter for the existing q4_35b patched ExLlamaV3 Qwen4 runtime.

exp115 uses the already-built Qwen4 ExLlamaV3 fork (including EXL3 v2.12GB
support, streaming ngram table and Qwen4 architecture) instead of writing a
separate EXL3 dequantizer. Run this module under the q4_35b tabby-venv and with
its runtime environment (HSA_OVERRIDE_GFX_VERSION=12.0.0, LD_PRELOAD
aligned_new.so, PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False).
"""
from __future__ import annotations
import sys, gc, argparse
from pathlib import Path
from typing import Sequence
import numpy as np
import torch

DEFAULT_EXLLAMA_REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')


def load_exllamav3_model(model_dir, exllama_repo=DEFAULT_EXLLAMA_REPO, device='cuda:0', cache_tokens=256):
    repo = Path(exllama_repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from exllamav3 import model_init
    parser = argparse.ArgumentParser()
    model_init.add_args(parser, cache=True)
    a = parser.parse_args(['-m', str(Path(model_dir)), '-cs', str(cache_tokens), '-nw'])
    res = model_init.init(a, quiet=True, progress=False, device=torch.device(device))
    model, config, cache, tokenizer = res[:4]
    return model, config, cache, tokenizer


def forward_logprobs(model, ids: Sequence[int], tpos: Sequence[int], dtype=np.float16):
    """Cacheless full-sequence forward; return log_softmax at target token positions."""
    inp = torch.tensor([list(map(int, ids))], dtype=torch.long, device='cuda:0')
    with torch.inference_mode():
        out = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
    idx = torch.tensor([int(p) - 1 for p in tpos], dtype=torch.long, device=out.device)
    sel = out[0].index_select(0, idx).float()
    lp = torch.log_softmax(sel, dim=-1)
    lp = lp.to(torch.float16 if dtype == np.float16 else torch.float32).cpu().numpy()
    del out, sel, inp
    gc.collect()
    torch.cuda.empty_cache()
    return lp
