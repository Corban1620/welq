"""exp135 Step 2: v127 32K FP8 MTP session peak reserved VRAM gate (<=15.2 GiB)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt135/scripts')]
import torch
from common135 import RES, V127, MTP, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_vram135.jsonl'

@torch.no_grad()
def main():
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
            "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 1000
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)]
    ctx = 32768; assert len(ids) >= ctx; ids = ids[:ctx]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(str(V127), max_ctx=ctx, kv_dtype='fp8', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, MTP, max_ctx=ctx, kv_mode=1, verbose=False)
    sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False, conf_thresh=0.94,
                            suffix_draft=True, kmax=5)
    sess.prewarm(); load_s = time.time() - t0
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    sess.prefill_cached(ids, chunk_size=512, cache=None, sync=True, sample=False)
    prefill_s = time.perf_counter() - t1
    a1 = torch.cuda.max_memory_allocated() / 2**30
    r1 = torch.cuda.max_memory_reserved() / 2**30
    em, rec = sess.step()
    a2 = torch.cuda.max_memory_allocated() / 2**30
    r2 = torch.cuda.max_memory_reserved() / 2**30
    peak_a = max(a1, a2); peak_r = max(r1, r2)
    out = dict(kind='vram135', ckpt='v127', ctx=ctx, kv_dtype='fp8', draft_k=2,
               conf_thresh=0.94, suffix_draft=True, kmax=5, load_s=round(load_s, 2),
               prefill_s=round(prefill_s, 3), peak_alloc_gib=round(peak_a, 4),
               peak_reserved_gib=round(peak_r, 4),
               peak_alloc_after_step_gib=round(a2, 4), peak_reserved_after_step_gib=round(r2, 4),
               budget_gib=15.2, pass_vram=bool(peak_r <= 15.2 and peak_a <= 15.2),
               step_rec={k: rec[k] for k in ('accepted_drafts','emitted','K_drafted','rollback')})
    append(OUT, out)
    print('VRAM135 peak reserved', round(peak_r, 4), 'pass', out['pass_vram'], flush=True)
    if not out['pass_vram']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
