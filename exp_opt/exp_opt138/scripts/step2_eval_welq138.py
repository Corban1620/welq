"""exp138 Step 2: score WELQ Muse-Glimmer 2.5bpw checkpoint on frozen 11-domain eval suite.

Layer-major streaming evaluation with exact packed weights dequantized to BF16 per layer
(zero-pickle safetensors + WELQ decode), INT6 head dequantized to BF16 for fast batched
lm_head, identical Muse tokenizer/masks and cached BF16 teacher logprobs. Reports Overall
and per-domain Mean KL, Median KL, Top-1 %, PPL and domain wins.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import numpy as np, torch
import common138 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, layer_forward, rms_norm_weightless,
    final_norm, logits_from_hidden, EMBED_KEY, NORM_KEY, NORM_KEYS)
from welq.quant.muse_packed import dequantize_layer, decode_welq_mat_padded
from welq.io.checkpoint import load_struct_safetensors

DOMAINS = None


@torch.no_grad()
def main():
    global DOMAINS
    t_all = time.time()
    out = C.RES / 'step2_eval_welq138.jsonl'
    if out.exists():
        out.unlink()
    ev_man = json.load(open(C.EVAL / 'manifest138.json'))
    ev_path = C.EVAL / 'eval_muse_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    DOMAINS = ev_man['per_domain'].keys()
    tc_man = json.load(open('/dev/shm/exp138_teacher/CACHE_MANIFEST.json'))
    assert tc_man['kind'] == 'teacher_cache138' and tc_man['status'] == 'PASS'
    build_dir = str(C.WORK / 'extbuild_viterbi138')
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    wcfg = json.load(open(C.CKPT / 'welq_config.json'))
    cfg = MuseConfig.from_dict(wcfg['config'])
    # initialize hidden states from BF16 embed_tokens + weightless embed norm
    nl = load_struct_safetensors(C.CKPT / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16)
    hidden = []
    for c in convs:
        ids = torch.tensor(c['ids'], dtype=torch.long, device=dev)
        x = torch.nn.functional.embedding(ids, emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps)
        hidden.append(x.cpu())
    del emb, nl
    t0 = time.time()
    for L in range(cfg.n_layers):
        tl = time.time()
        ld = load_struct_safetensors(C.CKPT / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, device=dev, build_dir=build_dir)
        assert w['q'].dtype == torch.bfloat16
        del ld
        for i, c in enumerate(convs):
            x = hidden[i].to(dev)
            pos = torch.arange(len(c['ids']), device=dev, dtype=torch.long)
            y = layer_forward(x, w, cfg, L, pos)
            hidden[i] = y.cpu()
            del x, y, pos
        del w
        gc.collect(); torch.cuda.empty_cache()
        print(f'[eval_welq138] L{L+1}/52 wall {time.time()-t0:.1f}s (L {time.time()-tl:.1f}s)', flush=True)
    # final norm (BF16) + INT6 head dequantized to BF16
    nl = load_struct_safetensors(C.CKPT / 'lm_head_int6.safetensors')
    payload = nl['payload'].to(dev); scales = nl['scales'].to(dev)
    from welq.models.muse_glimmer import unpack_int6_rows
    head = torch.empty((cfg.vocab, cfg.hidden), dtype=torch.bfloat16, device=dev)
    CHR = 8192
    for r0 in range(0, cfg.vocab, CHR):
        r1 = min(cfg.vocab, r0 + CHR)
        deq = unpack_int6_rows(payload[r0:r1], scales[r0:r1]).to(torch.bfloat16)
        head[r0:r1].copy_(deq)
        del deq
    del payload, scales, nl
    fw = load_struct_safetensors(C.CKPT / 'non_layer.safetensors')['final_norm'].to(dev, dtype=torch.bfloat16)
    # score
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl_list=[]) for d in DOMAINS}
    for i, c in enumerate(convs):
        x = hidden[i].to(dev)
        x = final_norm(x, fw, cfg)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
        xsel = x.index_select(0, idx)
        nt = len(tpos)
        t_np = np.load(Path('/dev/shm/exp138_teacher') / f'{c["id"]}.npy', mmap_mode='r')
        assert t_np.shape[0] == nt
        tgt = torch.tensor([c['ids'][p] for p in tpos], dtype=torch.long)
        CH = 256
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            lg = logits_from_hidden(xsel[a:b], head, cfg, out_dtype=torch.float32)
            ql = torch.log_softmax(lg.float(), -1).cpu()
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl)
            per_kl = (tp * (tl - ql)).sum(-1)
            tt = tgt[a:b]
            d = acc[c['domain']]
            d['tokens'] += b - a
            d['kl_sum'] += float(per_kl.sum())
            d['kl_list'].extend([float(v) for v in per_kl.tolist()])
            d['nll_t'] += float(-tl.gather(1, tt.unsqueeze(1)).sum())
            d['nll_q'] += float(-ql.gather(1, tt.unsqueeze(1)).sum())
            d['top1'] += int((ql.argmax(-1) == tl.argmax(-1)).sum())
            del lg, ql, tl, tp, per_kl
        del x, xsel, idx
        gc.collect(); torch.cuda.empty_cache()
        if i % 10 == 0 or i == len(convs) - 1:
            print(f'[eval_welq138] scored {i+1}/{len(convs)} tokens {sum(v["tokens"] for v in acc.values())}', flush=True)
    per_domain = []; all_kl = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0:
            continue
        bf = math.exp(d['nll_t'] / d['tokens']); qp = math.exp(d['nll_q'] / d['tokens'])
        all_kl.extend(d['kl_list'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'],
                               bf16_ppl=bf, quant_ppl=qp,
                               delta_ppl_pct=100.0 * (qp / bf - 1.0),
                               kl_nats_per_token=d['kl_sum'] / d['tokens'],
                               median_kl=float(np.median(d['kl_list'])),
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(v['tokens'] for v in acc.values())
    kl_sum = sum(v['kl_sum'] for v in acc.values())
    nll_t = sum(v['nll_t'] for v in acc.values()); nll_q = sum(v['nll_q'] for v in acc.values())
    top1 = sum(v['top1'] for v in acc.values())
    overall = dict(assistant_tokens=toks,
                   mean_kl=kl_sum / toks, median_kl=float(np.median(all_kl)),
                   kl_nats_per_token=kl_sum / toks,
                   top1_agreement_pct=100.0 * top1 / toks,
                   bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0))
    rec = dict(kind='eval_model138', model_label='welq_muse_glm30b_2.5bpw',
               model_path=str(C.CKPT), backend='welq_packed_bf16_layer_major',
               eval_suite_sha256=ev_man['suite_sha256'],
               teacher_cache_sha256=tc_man.get('raw_bytes'),
               n_conversations=len(convs), assistant_tokens=toks,
               per_domain=per_domain, overall=overall,
               wall_s=round(time.time() - t_all, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
               checkpoint_bytes=int(wcfg['bucket_tensor_bytes']['text_all_excl_vision']))
    C.append(out, rec)
    print('EVAL WELQ138 DONE', json.dumps(overall, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
