"""exp144 Step 0: BF16 Qwen3-4B teacher logprobs on frozen eval suite and tail subset."""
from __future__ import annotations
import os, sys, json, time, math, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import common144 as C


@torch.no_grad()
def logprobs_at(model, ids, targets=None, chunk=128):
    """Return fp16 [n_targets, vocab] logprob rows for target positions.

    If targets is None, score all positions 1..L-1 (target position p uses logits p-1).
    """
    dev = 'cuda:0'
    inp = torch.tensor([list(map(int, ids))], dtype=torch.long, device=dev)
    out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0]  # [L, V]
    if targets is None:
        targets = list(range(1, len(ids)))
    rows = []
    for a in range(0, len(targets), chunk):
        tp = targets[a:a + chunk]
        idx = torch.tensor([int(p) - 1 for p in tp], dtype=torch.long, device=dev)
        sel = logits.index_select(0, idx).float()
        lp = torch.log_softmax(sel, dim=-1).to(torch.float16).cpu()
        rows.append(lp)
        del sel, lp
    del out, logits, inp
    return torch.cat(rows, dim=0) if len(rows) > 1 else rows[0]


@torch.no_grad()
def main():
    t0 = time.time(); out = C.RES / 'step0_teacher144.jsonl'
    if out.exists(): out.unlink()
    snap = C.find_snap(); model = C.load_model(snap)
    ev_man = json.load(open(C.EVAL / 'manifest144.json'))
    epath = C.EVAL / ev_man['suite_file']
    assert C.sha256_file(epath) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(epath) if l.strip()]
    if C.TEACHER.exists():
        for p in C.TEACHER.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
    C.TEACHER.mkdir(parents=True, exist_ok=True)
    total_tok = 0; total_bytes = 0
    t_eval = time.time()
    for i, c in enumerate(convs):
        lp = logprobs_at(model, c['ids'], c['tpos'])
        assert tuple(lp.shape) == (len(c['tpos']), 151936)
        fn = f'{c["id"]}.npy'
        np.save(str(C.TEACHER / fn), lp.numpy())
        total_tok += len(c['tpos']); total_bytes += lp.numel() * 2
        meta = dict(id=c['id'], domain=c['domain'], shape=list(lp.shape), dtype='float16',
                    n_tokens=len(c['tpos']), tokens_sha256=c['ids_sha256'],
                    prompt_sha256=c['prompt_sha256'], teacher='Qwen/Qwen3-4B-Instruct-2507 BF16')
        (C.TEACHER / f'{c["id"]}.json').write_text(json.dumps(meta, sort_keys=True))
        del lp
        gc.collect(); torch.cuda.empty_cache()
        if i % 5 == 0 or i == len(convs) - 1:
            print(f'[teacher144] eval {i+1}/{len(convs)} tokens {total_tok} wall {time.time()-t_eval:.1f}s', flush=True)
    # tail calibration subset teacher logprobs (positions 1..2047 per window)
    tail_man = json.load(open(C.TAIL / 'manifest144.json'))
    tail_tokens = np.load(C.TAIL / 'tail_qwen3.npz')['tokens']
    assert tail_tokens.shape == (tail_man['windows'], tail_man['window_len'])
    tail_rows = []; tail_pos = []
    for wi in range(tail_tokens.shape[0]):
        ids = [int(x) for x in tail_tokens[wi].tolist()]
        lp = logprobs_at(model, ids, None)
        assert tuple(lp.shape) == (len(ids) - 1, 151936)
        tail_rows.append(lp)
        tail_pos.extend([(wi, p) for p in range(1, len(ids))])
    tail_lp = torch.cat(tail_rows, dim=0)
    np.save(str(C.TEACHER / 'tail_logprobs.npy'), tail_lp.numpy())
    tmeta = dict(kind='tail_teacher144', shape=list(tail_lp.shape), dtype='float16',
                 n_tokens=int(tail_lp.shape[0]), raw_bytes=int(tail_lp.numel() * 2),
                 tail_raw_ids_sha256=tail_man['raw_ids_sha256'],
                 tokens_sha256=tail_man['tokens_sha256'],
                 teacher='Qwen/Qwen3-4B-Instruct-2507 BF16')
    (C.TEACHER / 'tail_meta.json').write_text(json.dumps(tmeta, sort_keys=True))
    del tail_lp, tail_rows
    rec = dict(kind='teacher_cache144', n_conversations=len(convs), eval_assistant_tokens=total_tok,
               eval_raw_bytes=total_bytes, tail_tokens=int(tmeta['n_tokens']),
               tail_raw_bytes=int(tmeta['raw_bytes']), vocab=151936, dtype='float16',
               eval_suite_sha256=ev_man['suite_sha256'], tail_raw_ids_sha256=tail_man['raw_ids_sha256'],
               tail_logprobs_sha256=C.sha256_file(C.TEACHER / 'tail_logprobs.npy'),
               wall_s=round(time.time() - t0, 1), status='PASS')
    (C.TEACHER / 'CACHE_MANIFEST.json').write_text(json.dumps(rec, indent=2, sort_keys=True))
    C.append(out, rec)
    print('TEACHER144 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
