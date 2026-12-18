"""exp126 Step3: Mia-11 smoke evaluation of native engine with bf16 vs fp8 KV cache.
Scores assistant tokens via prefill_chunked(prompt prefix) + graph decode loop and compares
to cached BF16 teacher logprobs (exp115 tcache_qwen4_smoke)."""
import sys, os, argparse, time, json, math
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.chat_kl_bench import (load_manifest, select_convs, load_input_cache, DOMAINS,
                                      DEFAULT_MANIFEST)
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
IN_SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
TC_SMOKE = ROOT / 'exp_opt/exp_opt115/work/tcache_qwen4_smoke'
OUT = ROOT / 'exp_opt/exp_opt126/results/step3_smoke126.jsonl'

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8'], required=True)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()
    m, convs, df = load_manifest(args.manifest, None)
    if args.ids:
        sel = select_convs(m, convs, ids=args.ids)
    else:
        sel = select_convs(m, convs, smoke=True)
        if args.limit: sel = sel[:args.limit]
    raw, encoded = load_input_cache(str(IN_SMOKE), sel)
    t0 = time.time()
    eng = Qwen4Engine(V125, verbose=False, kv_dtype=args.kv_dtype)
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    load_s = time.time() - t0
    max_ctx = eng.max_ctx
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}
    for it in encoded:
        cid = it['conv']['id']; dom = it['conv']['domain']
        ids = [int(x) for x in it['ids']]; tpos = [int(x) for x in it['tpos']]
        assert len(ids) <= max_ctx, (cid, len(ids), max_ctx)
        t_np = np.load(TC_SMOKE / f'{cid}.npy', mmap_mode='r')
        assert t_np.shape[0] == len(tpos), (cid, t_np.shape, len(tpos))
        tset = set(tpos)
        p0, p1 = tpos[0], tpos[-1]
        rows = []
        eng.reset_state()
        if p0 > 0:
            eng.prefill_chunked(ids[:p0], chunk_size=256)
        else:
            eng.run_token(ids[0], use_graph=True, sync=True)
        ti = 0
        t_item = time.time()
        for p in range(p0, p1 + 1):
            if p in tset:
                lp = torch.log_softmax(eng.logits.float(), dim=-1).to(torch.float16).cpu().numpy()
                rows.append(lp); ti += 1
            if p < p1:
                eng.run_token(ids[p], use_graph=True, sync=True)
        lp_item = np.stack(rows, axis=0)
        del rows
        nt = len(tpos)
        tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        CH = max(16, min(128, nt))
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            ql = torch.from_numpy(np.ascontiguousarray(lp_item[a:b])).float()
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl); tt = tgt[a:b]
            kl = float((tp * (tl - ql)).sum())
            nll_t = float(-tl.gather(1, tt.unsqueeze(1)).sum())
            nll_q = float(-ql.gather(1, tt.unsqueeze(1)).sum())
            top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum())
            d = acc[dom]; d['tokens'] += b - a; d['kl_sum'] += kl
            d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
        del lp_item, tgt
        print(f'[{args.kv_dtype}] {cid} {dom} nt {nt} wall {time.time()-t_item:.1f}s total {time.time()-t0:.1f}s', flush=True)
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_teacher'] / d['tokens']); q = math.exp(d['nll_quant'] / d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0 * (q / bf - 1.0),
                               kl_nats_per_token=d['kl_sum'] / d['tokens'],
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    ov = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
              delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0),
              kl_nats_per_token=kl_sum / toks, top1_agreement_pct=100.0 * top1 / toks)
    rec = dict(kind='step3_smoke126', ckpt='v125', kv_dtype=args.kv_dtype, mode='smoke' if not args.limit and not args.ids else 'subset',
               n_conversations=len(sel), per_domain=per_domain, overall=ov,
               load_s=round(load_s, 2), wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec['overall'], sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
