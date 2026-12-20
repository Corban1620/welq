"""exp138b prefill unit: fast FP16 layer-major prefill vs sequential native decode."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138b/scripts')]
import torch, common138b as C
from welq.engine.muse_engine import MuseEngine


@torch.no_grad()
def main():
    out = C.RES / 'step2_prefill_unit138b.jsonl'
    if out.exists(): out.unlink()
    dev = torch.device('cuda:0')
    eng = MuseEngine(str(C.CKPT), max_ctx=1024, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    tok = C.load_tok()
    ids = [int(x) for x in tok('The quick brown fox jumps over the lazy dog.', add_special_tokens=False)['input_ids']][:4]
    eng.reset_state()
    logits_fast, taps = eng.prefill_layer_major(ids, capture_taps=True)
    torch.cuda.synchronize()
    cur_f = int(logits_fast.argmax().item()); seq_f = []
    eng.pos.fill_(len(ids))
    for _ in range(8):
        seq_f.append(cur_f); eng.step(cur_f, use_graph=True); cur_f = eng.get_argmax()
    eng.reset_state(); cur_s = eng.prefill(ids); logits_seq = eng.logits.detach().float().clone()
    seq_s = []
    for _ in range(8):
        seq_s.append(int(cur_s)); eng.step(int(cur_s), use_graph=True); cur_s = eng.get_argmax()
    cos = float(torch.nn.functional.cosine_similarity(logits_fast[None], logits_seq[None]).item())
    md = float((logits_fast - logits_seq).abs().max())
    match = sum(int(a == b) for a, b in zip(seq_f, seq_s))
    # sequential layer-major worker must also capture all taps without NaN
    rec = dict(kind='prefill_unit138b', prompt_tokens=len(ids),
               fast_vs_seq_logit_cos=round(cos, 8), fast_vs_seq_logit_max_abs=round(md, 6),
               next8_match=match, next8_fast=seq_f, next8_seq=seq_s,
               taps_shape=list(taps.shape), taps_finite=bool(torch.isfinite(taps.float()).all().item()),
               pass_all=bool(cos >= 0.9999 and match >= 6 and torch.isfinite(taps.float()).all().item()))
    C.append(out, rec)
    print('PREFILL UNIT138B', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']: raise SystemExit(1)


if __name__ == '__main__':
    main()
