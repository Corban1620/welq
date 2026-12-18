"""exp118 Step2: full Mia-11 streaming Mia EXL3-v2-12GB evaluator (q4_35b ExLlamaV3 runtime).
Avoids holding all per-conversation logprob arrays in RAM (streams accumulation against teacher cache)."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DOMAINS, DEFAULT_MANIFEST

def new_acc():
    return {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}

def accumulate_item(acc, item, lp_item, teacher_cache):
    import math
    c = item['conv']; cid = c['id']; tpos = item['tpos']; ids = item['ids']; nt = len(tpos)
    t_np = np.load(Path(teacher_cache) / f'{cid}.npy', mmap_mode='r')
    assert t_np.shape[0] == nt, (cid, t_np.shape, nt)
    tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
    CH = max(16, min(128, nt))
    for a in range(0, nt, CH):
        b = min(nt, a + CH)
        ql = torch.from_numpy(np.asarray(lp_item[a:b]).astype(np.float32))
        tl = torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float32))
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        tp = torch.exp(tl); tt = tgt[a:b]
        kl = float((tp * (tl - ql)).sum())
        nll_t = float(-tl.gather(1, tt.unsqueeze(1)).sum())
        nll_q = float(-ql.gather(1, tt.unsqueeze(1)).sum())
        top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum())
        d = acc[c['domain']]; d['tokens'] += b-a; d['kl_sum'] += kl; d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
    del ql, tl, tp, tgt

def finalize_acc(acc):
    import math
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_teacher']/d['tokens']); q = math.exp(d['nll_quant']/d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0*(q/bf-1.0), kl_nats_per_token=d['kl_sum']/d['tokens'],
                               top1_agreement_pct=100.0*d['top1']/d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    overall = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t/toks), quant_ppl=math.exp(nll_q/toks),
                   delta_ppl_pct=100.0*(math.exp(nll_q/toks)/math.exp(nll_t/toks)-1.0),
                   kl_nats_per_token=kl_sum/toks, top1_agreement_pct=100.0*top1/toks)
    return per_domain, overall
EXP = ROOT / 'exp_opt/exp_opt123'; WORK = EXP / 'work'; RES = EXP / 'results'
IN_SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
IN_FULL = Path('/home/corba/exp118_work/qwen4_full_inputs.json')
MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-16GB')
REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['smoke','full'], default='full')
    ap.add_argument('--model-label', default='mia_v2_16gb')
    ap.add_argument('--model', default=str(MIA))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    ap.add_argument('--input-cache', default=None)
    ap.add_argument('--teacher-cache', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache-size', type=int, default=256)
    args = ap.parse_args()
    m, convs, df = load_manifest(args.manifest, None)
    sel = select_convs(m, convs, smoke=(args.split == 'smoke'))
    if args.limit: sel = sel[:args.limit]
    in_cache = args.input_cache or (IN_SMOKE if args.split == 'smoke' else IN_FULL)
    raw_in, encoded = load_input_cache(in_cache, sel)
    if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
    import argparse as _argparse
    import exllamav3
    from exllamav3 import model_init
    parser = _argparse.ArgumentParser(); model_init.add_args(parser, cache=True)
    a = parser.parse_args(['-m', str(args.model), '-cs', str(args.cache_size), '-nw'])
    t0 = time.time()
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    model, config, cache, ex_tok = res[:4]
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()
    acc = new_acc()
    lm = model.modules[model.logit_layer_idx]
    orig_lm_forward = lm.forward
    try:
        for idx, it in enumerate(encoded):
            cid = it['conv']['id']; ids = it['ids']; tpos = it['tpos']
            inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
            captured = {}
            def capture_lm(x, params, out_dtype=None):
                captured['x'] = x.detach()
                return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)
            lm.forward = capture_lm
            try:
                with torch.inference_mode():
                    dummy_out = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
            finally:
                lm.forward = orig_lm_forward
            del dummy_out
            hidden = captured.pop('x')
            idx_t = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=hidden.device)
            lp_chunks = []
            CH = 256
            for a0 in range(0, len(idx_t), CH):
                ic = idx_t[a0:a0 + CH]
                h_sel = hidden[:, ic, :].contiguous() if hidden.dim() == 3 else hidden[ic, :].contiguous()
                with torch.inference_mode():
                    lg = orig_lm_forward(h_sel, {})
                if lg.dim() == 3: lg = lg[0]
                lp_c = torch.log_softmax(lg.float(), dim=-1).to(torch.float16).cpu().numpy()
                lp_chunks.append(lp_c)
                del ic, h_sel, lg, lp_c
            lp = np.concatenate(lp_chunks, axis=0) if lp_chunks else np.zeros((0, 248320), dtype=np.float16)
            del hidden, idx_t, inp, lp_chunks
            accumulate_item(acc, it, lp, args.teacher_cache)
            del lp
            gc.collect(); torch.cuda.empty_cache()
            if idx % 10 == 0 or idx == len(encoded)-1:
                print('MIA', idx+1, '/', len(encoded), cid, it['conv']['domain'], 'nt', len(tpos), '%.0fs' % (time.time()-t0), flush=True)
    finally:
        peak = torch.cuda.max_memory_allocated() / 2**30
        try: model.unload()
        except Exception: pass
        gc.collect(); torch.cuda.empty_cache()
    pd, ov = finalize_acc(acc)
    rec = dict(kind='model_run', model=args.model_label, model_path=str(args.model), model_format='exllamav3',
               mode=args.split, n_conversations=len(sel), manifest=args.manifest,
               manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
               data_sha256=m['data_sha256'], teacher_cache=args.teacher_cache, is_teacher=False,
               per_domain=pd, overall=ov, wall_s=round(time.time()-t0,1),
               peak_vram_gib=round(float(peak),3), load_s=round(load_s,2),
               input_cache=str(in_cache), qwen4_assistant_tokens=sum(x['qwen4_tokens'] for x in encoded),
               canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
               backend='exllamav3-q4_35b')
    with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: rec[k] for k in ('model','mode','overall','wall_s','peak_vram_gib')}, indent=1), flush=True)
if __name__ == '__main__': main()
