"""Pinpoint head_alias logits difference: embed vs chunked lm_head."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115/work/pydeps'))
import torch
import torch.nn.functional as F

CK = ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra'


def cmp(a, b, name):
    a = a.detach().float().cpu().reshape(-1); b = b.detach().float().cpu().reshape(-1)
    cos = float(F.cosine_similarity(a, b, dim=0).item())
    md = float((a - b).abs().max().item())
    print(f'[alias diag] {name}: cos={cos:.8f} maxdiff={md:.5f} am={int(a.argmax()==b.argmax())}', flush=True)
    return dict(name=name, cos=round(cos, 8), maxdiff=round(md, 5), am=int(a.argmax() == b.argmax()))


@torch.no_grad()
def main():
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    md = resolve_model_dir(str(CK)); tok = load_qwen4_tokenizer(md)
    text = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
            "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 4
    ids = [int(x) for x in tok.encode(text, add_special_tokens=False)][:512]
    res = []
    eng = Qwen4Engine(str(CK), max_ctx=2048, kv_dtype='bf16', verbose=False, model_dir=str(md),
                      engram_offload='ram', prefill_head_alias=False, kv_vram_fraction=1.0)
    eng.prefill_chunked(ids[:128], chunk_size=256); torch.cuda.synchronize(); eng.reset_state()
    eng.prefill_chunked(ids, chunk_size=256, resume=False); torch.cuda.synchronize()
    xrot_ref = eng.lm_xrot.detach().float().cpu().clone()
    logits_ref = eng.logits.detach().float().cpu().clone()
    emb_ref = eng.embed.view(torch.bfloat16)[torch.tensor(ids, device='cuda:0')].float().cpu().clone()
    del eng; gc.collect(); torch.cuda.empty_cache()

    eng = Qwen4Engine(str(CK), max_ctx=2048, kv_dtype='bf16', verbose=False, model_dir=str(md),
                      engram_offload='ram', prefill_head_alias=True, kv_vram_fraction=1.0)
    hrt = eng.head_alias_rt
    eng.prefill_chunked(ids, chunk_size=256, resume=False); torch.cuda.synchronize()
    xrot_al = eng.lm_xrot.detach().float().cpu().clone()
    logits_al = eng.logits.detach().float().cpu().clone()
    ids_t = torch.tensor(ids, dtype=torch.long, device=eng.device)
    emb_al = hrt.prefill_embed_ids(ids_t).cpu().clone()
    res.append(cmp(emb_ref, emb_al, 'embed_ref_vs_alias'))
    res.append(cmp(xrot_ref, xrot_al, 'xrot_ref_vs_alias'))
    res.append(cmp(logits_ref, logits_al, 'logits_ref_vs_alias_full'))
    # On alias engine: run chunked lmhead and full lmhead on xrot_ref_gpu (need head gpu)
    xr = xrot_ref.to(eng.device).contiguous()
    lg_chunk = torch.empty_like(eng.logits)
    hrt._chunked_lmhead(xr)
    lg_chunk.copy_(eng.logits)
    hrt.ensure_head_gpu()
    lg_full = torch.empty_like(eng.logits)
    eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, xr, lg_full, eng.V, 1024,
                             eng.argmax_pv, eng.argmax_pi)
    torch.cuda.synchronize()
    res.append(cmp(logits_ref, lg_full, 'logits_ref_vs_alias_full_lmhead_on_xrot_ref'))
    res.append(cmp(logits_ref, lg_chunk, 'logits_ref_vs_alias_chunked_lmhead_on_xrot_ref'))
    res.append(cmp(lg_full, lg_chunk, 'full_vs_chunked_lmhead_same_engine'))
    # Also re-run alias prefill with chunk_size=2048 on a fresh reset (same as ref call)
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=2048, resume=False); torch.cuda.synchronize()
    res.append(cmp(xrot_ref, eng.lm_xrot.detach().float().cpu(), 'xrot_ref_vs_alias_cs2048'))
    res.append(cmp(logits_ref, eng.logits.detach().float().cpu(), 'logits_ref_vs_alias_cs2048'))
    (ROOT / 'exp_opt/exp_opt167/results/diag_head_alias167.json').write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
