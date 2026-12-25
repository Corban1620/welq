"""exp150: unit parity of long INT4 chunked prefill vs sequential native decode-prefill.

Runs on frozen exp138 2.5bpw (INT6 head) with kv_dtype=int4 for a short 384-token
prompt; compares final-position logits from fast_layer_major_prefill_long against the
engine's exact sequential decode path. Gate: logit cosine >= 0.9999 and top-8 overlap."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import torch
import common150 as C
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_prefill import fast_layer_major_prefill_long


@torch.no_grad()
def main():
    out = C.RES / 'step4_prefill_long_unit150.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_tok()
    base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog while noting technical details. ', add_special_tokens=False)['input_ids']]
    ids = (base * 30)[:384]
    eng = MuseEngine(str(C.FROZEN138), max_ctx=1024, kv_dtype='int4', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=False, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD), wmma_build_dir=str(C.WH))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    # sequential exact decode prefill
    for tv in ids:
        eng.pre_step(int(tv)); eng.graph.replay()
    torch.cuda.synchronize()
    lg_seq = eng.logits.detach().float().clone()
    # long chunked prefill
    eng.reset_state()
    lg_long, _ = fast_layer_major_prefill_long(eng, ids, capture_taps=False)
    torch.cuda.synchronize()
    cos = float(torch.nn.functional.cosine_similarity(lg_seq[None], lg_long[None]).item())
    md = float((lg_seq - lg_long).abs().max().item())
    top_seq = set(int(x) for x in torch.topk(lg_seq, 8).indices.tolist())
    top_long = set(int(x) for x in torch.topk(lg_long, 8).indices.tolist())
    overlap = len(top_seq & top_long)
    rec = dict(kind='prefill_long_unit150', prompt_tokens=len(ids), kv_dtype='int4',
               logit_cos=round(cos, 8), max_abs_diff=round(md, 6),
               argmax_equal=bool(int(lg_seq.argmax()) == int(lg_long.argmax())),
               top8_overlap=overlap, pass_all=bool(cos >= 0.9999 and overlap >= 7))
    C.append(out, rec)
    print('[prefill_long_unit150]', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']: raise SystemExit(1)


if __name__ == '__main__':
    main()
