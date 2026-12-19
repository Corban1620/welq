"""exp134 Step 1: hard B=1 vs concurrent B=2/4 greedy parity proof (4 distinct real
prompts, 64 greedy tokens each, staggered prompt lengths) on BOTH v127 and v128.
Asserts 64/64 exact tokens per slot (256/256 at B=4) and min/step0 logit cos >=0.99999."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt134/scripts')]
import torch
import torch.nn.functional as F
from common134 import RES, V127, V128, PROMPTS, append, encode_chat
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_batch import Qwen4Batch
from welq.cli import _load_tok, _ensure_tokenizer_deps
from welq.eval.qwen4_chat import _load_encoder

OUT = RES / 'step1_parity134.jsonl'
CKPTS = {'v127': V127, 'v128': V128}


@torch.no_grad()
def single_run(eng, ids, n):
    eng.reset_state()
    eng.prefill_chunked(ids, chunk_size=256)
    torch.cuda.synchronize()
    prefill_logits = eng.logits.detach().float().cpu().clone()
    tok = int(eng.get_argmax())
    toks = [tok]; logits = []
    for i in range(n - 1):
        eng.pre_step(tok); eng.graph.replay(); torch.cuda.synchronize()
        logits.append(eng.logits.detach().float().cpu().clone())
        tok = int(eng.get_argmax()); toks.append(tok)
    return toks, logits, prefill_logits


@torch.no_grad()
def batch_run(eng, batch, idss, n, slot_logits):
    M = len(idss)
    cur = []
    for slot, ids in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        pl = eng.logits.detach().float().cpu()
        cos_pre = F.cosine_similarity(pl, slot_logits[slot], dim=0).item()
        assert cos_pre >= 0.999999, (slot, 'prefill cos', cos_pre)
        batch.copy_engine_to_slot(slot)
        batch.hist_slots[slot] = list(eng.hist)
        tok0 = int(eng.get_argmax())
        cur.append(tok0)
    toks = [[t] for t in cur]
    blevels = []
    for step in range(n - 1):
        batch.step(cur)
        args = batch.argmax_m[:M].detach().cpu().tolist()
        lg = batch.logits_m[:M].detach().float().cpu()
        blevels.append(lg)
        for s in range(M):
            toks[s].append(int(args[s]))
        cur = [int(x) for x in args]
    return toks, blevels


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--n', type=int, default=64)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None)
    tok = _load_tok(md); enc, _ = _load_encoder(tok)
    idss_all = [encode_chat(enc, PROMPTS[k]) for k in ('coding', 'json_tool', 'math', 'chat')]
    lens = [len(x) for x in idss_all]
    assert len(set(lens)) >= 3, ('prompts not staggered', lens)
    rows = []
    for name in args.ckpts.split(','):
        ck = CKPTS[name]
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='int4', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        batch = Qwen4Batch(eng, max_batch=4)
        batch.capture_graphs((2, 3, 4))
        load_s = round(time.time() - t0, 2)
        singles = [single_run(eng, ids, args.n) for ids in idss_all]
        for pair in ([0, 1], [2, 3]):
            idss = [idss_all[i] for i in pair]
            plog = [singles[i][2] for i in pair]
            btoks, blogs = batch_run(eng, batch, idss, args.n, plog)
            matched = 0; total = 0; mincos = 1.0; step0cos = None
            for s, gi in enumerate(pair):
                stoks, slog, _ = singles[gi]
                assert len(btoks[s]) == len(stoks) == args.n
                for k in range(args.n):
                    total += 1
                    matched += int(btoks[s][k] == stoks[k])
                for k in range(args.n - 1):
                    c = F.cosine_similarity(blogs[k][s], slog[k], dim=0).item()
                    if step0cos is None:
                        step0cos = c
                    mincos = min(mincos, c)
            rec = dict(kind='parity134', ckpt=name, B=2, slot_pair=pair, n_per_slot=args.n,
                       prompt_lens=[lens[i] for i in pair], matched=matched, total=total,
                       exact=bool(matched == total), step0_cos=round(step0cos, 9),
                       min_cos=round(mincos, 9), load_s=load_s)
            append(OUT, rec); rows.append(rec)
            assert rec['exact'] and rec['step0_cos'] >= 0.99999, rec
        btoks, blogs = batch_run(eng, batch, idss_all, args.n, [s[2] for s in singles])
        matched = 0; total = 0; mincos = 1.0; step0cos = None
        per_slot = []
        for s in range(4):
            stoks, slog, _ = singles[s]
            m = sum(int(btoks[s][k] == stoks[k]) for k in range(args.n))
            per_slot.append(m); matched += m; total += args.n
            for k in range(args.n - 1):
                c = F.cosine_similarity(blogs[k][s], slog[k], dim=0).item()
                if step0cos is None:
                    step0cos = c
                mincos = min(mincos, c)
        rec = dict(kind='parity134', ckpt=name, B=4, n_per_slot=args.n,
                   prompt_lens=lens, per_slot_matched=per_slot,
                   matched=matched, total=total, exact=bool(matched == total),
                   step0_cos=round(step0cos, 9), min_cos=round(mincos, 9), load_s=load_s)
        append(OUT, rec); rows.append(rec)
        assert rec['exact'] and rec['step0_cos'] >= 0.99999, rec
        summary = dict(kind='parity_summary134', ckpt=name, n_per_slot=args.n,
                       b2_matched=sum(r['matched'] for r in rows if r['ckpt'] == name and r['B'] == 2),
                       b2_total=sum(r['total'] for r in rows if r['ckpt'] == name and r['B'] == 2),
                       b4_matched=rec['matched'], b4_total=rec['total'],
                       min_cos=min(r['min_cos'] for r in rows if r['ckpt'] == name),
                       step0_cos=rec['step0_cos'], pass_all=True)
        append(OUT, summary)
        del batch, eng; torch.cuda.empty_cache()
    print('STEP1 PARITY DONE', flush=True)

if __name__ == '__main__':
    main()
