"""exp138 unit check: fast GPU dequant + layer-major prefill vs reference decode path."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import torch
import common138 as C
from welq.io.checkpoint import load_struct_safetensors
from welq.quant.muse_packed import decode_welq_matrix_bf16
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_prefill import _fast_dequant_matrix
from welq.models.muse_glimmer import PROJ_KEYS


@torch.no_grad()
def main():
    out = C.RES / 'step3_prefill_unit138.jsonl'
    if out.exists():
        out.unlink()
    dev = torch.device('cuda:0')
    eng = MuseEngine(str(C.CKPT), max_ctx=1024, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.WORK / 'extbuild_muse138'),
                     gemv_build_root=str(C.WORK / 'extbuild_gemv138'),
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(C.WORK / 'extbuild_muse_mr138'),
                     viterbi_build_dir=str(C.WORK / 'extbuild_viterbi138'))
    scratch = torch.empty(19968 * 6656, dtype=torch.float16, device=dev)
    # compare fast dequant vs exact reference decode on layer0 and layer4 matrices
    max_diff = 0.0; rows = []
    for L in (0, 4):
        ld = load_struct_safetensors(C.CKPT / f'layer_{L:02d}.safetensors')
        for name in PROJ_KEYS:
            Wf = _fast_dequant_matrix(ld['matrices'][name], dev, eng.gemv[10], scratch)
            Wr = decode_welq_matrix_bf16(ld['matrices'][name], device=dev,
                                         build_dir=str(C.WORK / 'extbuild_viterbi138'),
                                         out_dtype=torch.bfloat16)
            d = float((Wf.float() - Wr.float()).abs().max().item())
            max_diff = max(max_diff, d)
            rows.append(dict(layer=L, matrix=name, max_abs_bf16_diff=round(d, 8)))
            del Wf, Wr
        del ld
        gc.collect(); torch.cuda.empty_cache()
    print('[prefill_unit138] fast dequant max abs diff', max_diff, flush=True)
    # layer-major prefill vs sequential single-row prefill on a 4-token prompt
    tok = C.load_tok()
    ids = [int(x) for x in tok('The quick brown fox jumps over the lazy dog.', add_special_tokens=False)['input_ids']][:4]
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    logits_lm, taps = eng.prefill_layer_major(ids, capture_taps=True)
    torch.cuda.synchronize()
    # collect next 8 greedy tokens from layer-major state using single-row graph
    seq_lm = []; cur = int(logits_lm.argmax().item())
    eng.pos.fill_(len(ids))
    for _ in range(8):
        seq_lm.append(cur)
        eng.step(cur, use_graph=True); cur = eng.get_argmax()
    # sequential single-row reference
    eng.reset_state()
    cur_s = eng.prefill(ids)
    logits_s = eng.logits.detach().float().clone()
    seq_s = []
    for _ in range(8):
        seq_s.append(int(cur_s))
        eng.step(int(cur_s), use_graph=True); cur_s = eng.get_argmax()
    cos = float(torch.nn.functional.cosine_similarity(logits_lm[None], logits_s[None]).item())
    match = sum(int(a == b) for a, b in zip(seq_lm, seq_s))
    rec = dict(kind='prefill_unit138', dequant_max_abs_diff=round(max_diff, 8),
               dequant_pass=bool(max_diff <= 1e-2), prompt_tokens=len(ids),
               first_logit_cos=round(cos, 8), next8_match=match,
               next8_lm=seq_lm, next8_seq=seq_s,
               pass_all=bool(max_diff <= 1e-2 and cos >= 0.9999 and match >= 6))
    C.append(out, rec)
    print('PREFILL UNIT138', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
