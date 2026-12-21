"""exp140 Step 0: prefill fix parity + speed benchmark (T=32/2048/8192)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import torch
import torch.nn.functional as F
import common140 as C
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_forward


@torch.no_grad()
def main():
    out = C.RES / 'step0_prefill140.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_tok()
    base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
                                add_special_tokens=False)['input_ids']]
    filler = (base * (8448 // len(base) + 2))[:8192]
    eng = NemotronEngine(str(C.OLD_CKPT), max_ctx=8448, verbose=False)
    eng.capture_graph(); eng.reset_state()
    # parity: T=32 short route (native decode graph per T<=48 policy) and T=128 BF16 prefill
    for T, mode in ((32, 'short_decode_route'), (128, 'bf16_prefill_forward')):
        ids = filler[:T]
        eng.reset_state()
        if mode == 'short_decode_route':
            for tid in ids: eng.step(int(tid), use_graph=True)
            lg_pre = eng.logits.detach().clone()
        else:
            lg_pre, _h, _t = prefill_forward(eng, ids, write_state=True, return_logits=True)
            lg_pre = lg_pre.detach().clone()
        torch.cuda.synchronize()
        pre = [int(lg_pre.argmax())]
        cur = pre[0]
        for _ in range(31):
            eng.step(cur, use_graph=True); cur = eng.get_argmax(); pre.append(cur)
        # sequential eager decode reference (FP32 engine)
        eng.reset_state()
        for tid in ids: eng.step(tid, use_graph=False)
        lgs = [eng.logits.detach().clone()]
        dec = [int(eng.logits.argmax())]
        for _ in range(31):
            eng.step(dec[-1], use_graph=False)
            lgs.append(eng.logits.detach().clone())
            dec.append(int(eng.logits.argmax()))
        cos = float(F.cosine_similarity(lgs[0], lg_pre, dim=0).item())
        pm = sum(int(a == b) for a, b in zip(pre, dec))
        rec = dict(kind='prefill_parity140', T=T, mode=mode, logits_cos=cos,
                   argmax_match=int(lg_pre.argmax() == lgs[0].argmax()),
                   greedy32=pm, greedy_total=32, prefill_vs_decode_cos=cos)
        C.append(out, rec)
        print('[prefill140] parity', rec, flush=True)
    # speed at T=32, 2048, 8192
    for T in (32, 2048, 8192):
        eng.reset_state()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        prefill_forward(eng, filler[:T], write_state=False, return_logits=False)
        torch.cuda.synchronize(); wall = time.perf_counter() - t0
        rec = dict(kind='prefill_speed140', T=T, wall_s=round(wall, 4),
                   tok_s=round(T / wall, 2), ms_per_tok=round(wall / T * 1000, 3),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 3))
        C.append(out, rec)
        print('[prefill140] speed', rec, flush=True)
        gc.collect(); torch.cuda.empty_cache()
    print('PREFILL140 DONE', flush=True)


if __name__ == '__main__':
    main()
