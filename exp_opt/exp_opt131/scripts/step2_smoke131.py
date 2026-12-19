"""exp131 Step 2: Mia-11 --smoke (15,766 tokens) engine evaluation on v128 with
bf16 / fp8 / int4 KV caches; checks |KL_int4 - KL_bf16| <= 0.0030 and records
Top-1%, PPL, KL and peak VRAM for each KV dtype."""
from __future__ import annotations
import os, sys, time, json, math, gc, argparse, hashlib
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import numpy as np
import torch
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt131/scripts')]
from common131 import V128, RES
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.chat_kl_bench import (load_manifest, select_convs, load_input_cache,
                                     DOMAINS, DEFAULT_MANIFEST)
from welq.engine.qwen4_engine import resolve_model_dir

IN_SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
TC_SMOKE = ROOT / 'exp_opt/exp_opt115/work/tcache_qwen4_smoke'
OUT = RES / 'step2_smoke131.jsonl'


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def run_kv(kv, sel, encoded, manifest_path, model_dir):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(V128, verbose=False, kv_dtype=kv, model_dir=str(model_dir))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    load_s = time.time() - t0
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0)
           for d in DOMAINS}
    for it in encoded:
        cid = it['conv']['id']; dom = it['conv']['domain']
        ids = [int(x) for x in it['ids']]; tpos = [int(x) for x in it['tpos']]
        assert len(ids) <= eng.max_ctx
        t_np = np.load(TC_SMOKE / f'{cid}.npy', mmap_mode='r')
        tset = set(tpos); p0, p1 = tpos[0], tpos[-1]
        rows = []; eng.reset_state()
        if p0 > 0:
            eng.prefill_chunked(ids[:p0], chunk_size=256)
        else:
            eng.run_token(ids[0], use_graph=True, sync=True)
        for p in range(p0, p1 + 1):
            if p in tset:
                lp = torch.log_softmax(eng.logits.float(), dim=-1).to(torch.float16).cpu().numpy()
                rows.append(lp)
            if p < p1:
                eng.run_token(ids[p], use_graph=True, sync=True)
        lp_item = np.stack(rows, axis=0); del rows
        nt = len(tpos); tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        for a in range(0, nt, 128):
            b = min(nt, a + 128)
            ql = torch.from_numpy(np.ascontiguousarray(lp_item[a:b])).float()
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl); tt = tgt[a:b]
            kl = float((tp * (tl - ql)).sum()); nll_t = float(-tl.gather(1, tt.unsqueeze(1)).sum())
            nll_q = float(-ql.gather(1, tt.unsqueeze(1)).sum())
            top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum())
            d = acc[dom]; d['tokens'] += b - a; d['kl_sum'] += kl
            d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
        del lp_item, tgt
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0:
            continue
        bf = math.exp(d['nll_teacher'] / d['tokens']); q = math.exp(d['nll_quant'] / d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0 * (q / bf - 1.0),
                               kl_nats_per_token=d['kl_sum'] / d['tokens'],
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    ov = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t / toks),
              quant_ppl=math.exp(nll_q / toks),
              delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0),
              kl_nats_per_token=kl_sum / toks, top1_agreement_pct=100.0 * top1 / toks)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    rec = dict(kind='step2_smoke131', ckpt='v128', kv_dtype=kv, split='smoke',
               n_conversations=len(sel), per_domain=per_domain, overall=ov,
               load_s=round(load_s, 2), wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(peak_alloc, 4),
               peak_reserved_gib=round(peak_res, 4),
               manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest())
    del eng, acc
    gc.collect(); torch.cuda.empty_cache()
    return rec


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--kvs', default='bf16,fp8,int4')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    OUT = Path(args.out); OUT.parent.mkdir(parents=True, exist_ok=True)
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = select_convs(m, convs, smoke=True)
    if args.limit:
        sel = sel[:args.limit]
    raw, encoded = load_input_cache(str(IN_SMOKE), sel)
    model_dir = resolve_model_dir(None)
    res = {}
    for kv in args.kvs.split(','):
        r = run_kv(kv, sel, encoded, str(DEFAULT_MANIFEST), model_dir)
        append(r); res[kv] = r['overall']
    if 'bf16' in res:
        for kv in ('fp8', 'int4'):
            if kv in res:
                d = abs(res[kv]['kl_nats_per_token'] - res['bf16']['kl_nats_per_token'])
                append(dict(kind='step2_smoke_delta131', ckpt='v128', kv=kv,
                            kl_bf16=res['bf16']['kl_nats_per_token'],
                            kl_kv=res[kv]['kl_nats_per_token'], abs_delta_kl=d,
                            pass_delta=bool(d <= 0.0030 if kv == 'int4' else d <= 0.001)))


if __name__ == '__main__':
    main()
