"""exp139 Step 2: Honkware EXL3 3.0bpw / SC-3.0bpw-H5 evaluator + live B=1 speed."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
sys.path[:0] = [str(ROOT), str(REPO), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import numpy as np, torch
import common139 as C


def load_honk(honk_dir, cache_size):
    import argparse as _ap
    from exllamav3 import model_init
    ap = _ap.ArgumentParser()
    model_init.add_args(ap, cache=True)
    a = ap.parse_args(['-m', str(honk_dir), '-cs', str(cache_size), '-nw'])
    t0 = time.time()
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    return res, time.time() - t0


@torch.inference_mode()
def score_model(honk_dir, out_path, label):
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    DOMAINS = list(ev_man['per_domain'].keys())
    tc_man = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tc_man['status'] == 'PASS'
    maxlen = max(len(c['ids']) for c in convs)
    cache_size = max(4096, ((maxlen + 256) // 256) * 256)
    res, load_s = load_honk(honk_dir, cache_size)
    model, config, cache, ex_tok = res[:4]
    torch.cuda.reset_peak_memory_stats()
    lm = model.modules[model.logit_layer_idx]
    orig_lm_forward = lm.forward
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl_list=[]) for d in DOMAINS}
    t0 = time.time()
    for ci, c in enumerate(convs):
        ids = c['ids']; tpos = c['tpos']; nt = len(tpos)
        inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        captured = {}
        def capture_lm(x, params, out_dtype=None):
            captured['x'] = x.detach()
            return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)
        lm.forward = capture_lm
        try:
            _ = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
        finally:
            lm.forward = orig_lm_forward
        hidden = captured.pop('x')
        idx_t = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=hidden.device)
        t_np = np.load(C.TEACHER / f'{c["id"]}.npy', mmap_mode='r')
        assert t_np.shape[0] == nt
        tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        CH = 256
        V_unpadded = int(np.asarray(t_np[:1]).shape[-1])
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            ic = idx_t[a:b]
            hsel = hidden[:, ic, :].contiguous() if hidden.dim() == 3 else hidden[ic, :].contiguous()
            lg = orig_lm_forward(hsel, {})
            if lg.dim() == 3:
                lg = lg[0]
            if lg.shape[-1] > V_unpadded:
                lg = lg[..., :V_unpadded]
            ql = torch.log_softmax(lg.float(), dim=-1).cpu()
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl)
            per_kl = (tp * (tl - ql)).sum(-1)
            tt = tgt[a:b]
            d = acc[c['domain']]
            d['tokens'] += b - a; d['kl_sum'] += float(per_kl.sum())
            d['kl_list'].extend([float(v) for v in per_kl.tolist()])
            d['nll_t'] += float(-tl.gather(1, tt.unsqueeze(1)).sum())
            d['nll_q'] += float(-ql.gather(1, tt.unsqueeze(1)).sum())
            d['top1'] += int((ql.argmax(-1) == tl.argmax(-1)).sum())
            del hsel, lg, ql, tl, tp, per_kl
        del captured, hidden, inp, idx_t
        gc.collect(); torch.cuda.empty_cache()
        if ci % 8 == 0 or ci == len(convs) - 1:
            print(f'[{label}_eval139] {ci+1}/{len(convs)} tokens {sum(v["tokens"] for v in acc.values())} wall {time.time()-t0:.1f}s', flush=True)
    per_domain = []; all_kl = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0:
            continue
        bf = math.exp(d['nll_t'] / d['tokens']); qp = math.exp(d['nll_q'] / d['tokens'])
        all_kl.extend(d['kl_list'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf,
                               quant_ppl=qp, delta_ppl_pct=100.0 * (qp / bf - 1.0),
                               kl_nats_per_token=d['kl_sum'] / d['tokens'],
                               median_kl=float(np.median(d['kl_list'])),
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(v['tokens'] for v in acc.values()); kl_sum = sum(v['kl_sum'] for v in acc.values())
    nll_t = sum(v['nll_t'] for v in acc.values()); nll_q = sum(v['nll_q'] for v in acc.values())
    top1 = sum(v['top1'] for v in acc.values())
    overall = dict(assistant_tokens=toks, mean_kl=kl_sum / toks,
                   median_kl=float(np.median(all_kl)), kl_nats_per_token=kl_sum / toks,
                   top1_agreement_pct=100.0 * top1 / toks,
                   bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0))
    peak = torch.cuda.max_memory_allocated() / 2**30
    try:
        model.unload()
    except Exception:
        pass
    gc.collect(); torch.cuda.empty_cache()
    rec = dict(kind='eval_model139', model_label=label, model_path=str(honk_dir),
               backend='exllamav3-q4_35b', eval_suite_sha256=ev_man['suite_sha256'],
               teacher_cache_sha256=tc_man.get('raw_bytes'),
               n_conversations=len(convs), assistant_tokens=toks,
               per_domain=per_domain, overall=overall, wall_s=round(time.time() - t0, 1),
               load_s=round(load_s, 2), peak_vram_gib=round(peak, 3))
    C.append(out_path, rec)
    print('HONK EVAL139 DONE', label, json.dumps(overall, sort_keys=True), flush=True)


@torch.inference_mode()
def bench_speed(honk_dir, out_path, label, ctxs=(128, 2048)):
    from exllamav3 import Config, Model, Cache, Generator, Job, ArgmaxSampler, Tokenizer
    tok = C.load_tok()
    base = tok('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
               'records every token latency across the long formatted prompt stream. ',
               add_special_tokens=False)['input_ids']
    ids_all = [int(x) for x in base]
    while len(ids_all) < 8192:
        ids_all = ids_all + ids_all
    for ctx in ctxs:
        tl = time.time()
        cfg = Config.from_directory(str(honk_dir))
        ex_tok = Tokenizer.from_config(cfg)
        model = Model.from_config(cfg)
        cache_tokens = max(4096, ((ctx + 128 + 255) // 256) * 256)
        cache = Cache(model, max_num_tokens=cache_tokens, max_batch_size=1)
        model.load(progressbar=False)
        load_s = time.time() - tl
        gen = Generator(model=model, cache=cache, tokenizer=ex_tok)
        prompt_ids = torch.tensor(ids_all[:ctx], dtype=torch.long).view(1, -1).contiguous()
        def run(max_new):
            job = Job(input_ids=prompt_ids, max_new_tokens=max_new, sampler=ArgmaxSampler())
            gen.enqueue(job)
            n = 0; t_first = None; t_start = time.time()
            while gen.num_remaining_jobs():
                for r in gen.iterate():
                    if r.get('stage') == 'streaming':
                        if r.get('token_ids') is not None:
                            n += int(r['token_ids'].numel())
                        if t_first is None and n > 0:
                            t_first = time.time()
            return n, t_start, t_first, time.time()
        run(16)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        n, ts, tf, te = run(128)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        decoded = max(1, n - 1)
        dec_s = max(1e-9, te - tf)
        tok_s = decoded / dec_s
        rec = dict(kind='honk_speed139', model=label, model_path=str(honk_dir),
                   engine='q4_35b exllamav3', ctx=ctx, kv_dtype='bf16', cache_tokens=cache_tokens,
                   generated_tokens=n, max_new_tokens=128, tokens=decoded,
                   heated_tok_s=round(tok_s, 2), tok_s=round(tok_s, 2),
                   ms_per_tok=round(1000.0 / tok_s, 3), ttft_s=round((tf or te) - ts, 4),
                   decode_wall_s=round(te - (tf or ts), 4), wall_s=round(te - ts, 4),
                   peak_vram_gib=round(float(peak), 3), load_s=round(load_s, 2),
                   prompt_tokens=int(prompt_ids.numel()))
        C.append(out_path, rec)
        print('[honk_speed139]', label, 'ctx', ctx, rec['tok_s'], 'tok/s peak', rec['peak_vram_gib'], flush=True)
        del gen, cache, model; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--which', default='honk')
    ap.add_argument('--mode', default='eval,speed')
    args = ap.parse_args()
    if args.which == 'honk':
        snap = C.find_snap(C.HONK_SNAP); label = 'honkware_exl3_3.0bpw'
    else:
        snap = C.find_snap(C.HONKSC_SNAP); label = 'honkware_exl3_SC_3.0bpw_H5'
    assert snap is not None and (snap / 'model.safetensors.index.json').exists(), 'Honkware not downloaded'
    if 'eval' in args.mode:
        out = C.RES / f'step2_eval_{args.which}139.jsonl'
        if out.exists(): out.unlink()
        score_model(snap, out, label)
    if 'speed' in args.mode:
        sp = C.RES / f'step2_speed_{args.which}139.jsonl'
        if sp.exists(): sp.unlink()
        bench_speed(snap, sp, label)


if __name__ == '__main__':
    main()
