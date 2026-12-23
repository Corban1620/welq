"""exp147 Step 3: NemoChonk offload-hybrid 2K/8K prefill before/after ring + 32-token parity."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C
os.environ.update({k: v for k, v in C.run_env().items() if k != 'PATH'})
import torch


@torch.no_grad()
def run_one(eng, tok, ids, use_ring, n_gen=32):
    os.environ['WELQ_PREFILL_NO_RING'] = '0' if use_ring else '1'
    eng.reset_state(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
    pre_s = time.perf_counter() - t0
    lg = logits.detach().float().cpu().clone()
    peak = torch.cuda.max_memory_reserved() / 2**30
    cur = int(lg.argmax()); gen = []
    for i in range(n_gen):
        gen.append(cur)
        if i + 1 < n_gen:
            eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize()
    return dict(prefill_s=round(pre_s, 4), prefill_tok_s=round(len(ids) / max(pre_s, 1e-9), 2),
                peak_reserved_gib=round(peak, 4), logits=lg, gen=[int(x) for x in gen],
                ring=bool(use_ring))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(C.RES / 'step3_nemo_ring.jsonl'))
    ap.add_argument('--gen', type=int, default=32)
    args = ap.parse_args()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    base = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
            'records every token latency across the long formatted prompt stream. ')
    bid = tok(base, add_special_tokens=False)['input_ids']
    while len(bid) < 8192:
        bid = bid + bid
    eng = NemoChonkEngine(C.CKPT146, max_ctx=8320, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0, prefill_chunk_size=2048)
    try:
        for nctx in (2048, 8192):
            ids = list(bid[:nctx])
            a = run_one(eng, tok, ids, use_ring=False, n_gen=args.gen)
            b = run_one(eng, tok, ids, use_ring=True, n_gen=args.gen)
            dmax = float((a['logits'] - b['logits']).abs().max())
            cos = float(torch.nn.functional.cosine_similarity(
                a['logits'].float().flatten(), b['logits'].float().flatten(), dim=0))
            gm = sum(int(x == y) for x, y in zip(a['gen'], b['gen']))
            rec = dict(kind='nemo_ring_prefill147', ctx=nctx, gen_tokens=args.gen,
                       no_ring_prefill_s=a['prefill_s'], ring_prefill_s=b['prefill_s'],
                       no_ring_tok_s=a['prefill_tok_s'], ring_tok_s=b['prefill_tok_s'],
                       speedup=round(b['prefill_tok_s'] / max(a['prefill_tok_s'], 1e-9), 3),
                       logits_max_abs=dmax, logits_cos=cos,
                       gen_match=gm, gen_total=args.gen,
                       ring_peak_reserved_gib=b['peak_reserved_gib'],
                       status='PASS' if (gm == args.gen and cos >= 0.99995) else 'FAIL')
            C.append(Path(args.out), rec)
            print('[nemo_ring147]', {k: rec[k] for k in ('ctx','no_ring_tok_s','ring_tok_s','speedup','logits_max_abs','logits_cos','gen_match','ring_peak_reserved_gib','status')}, flush=True)
    finally:
        eng.close()


if __name__ == '__main__':
    main()
