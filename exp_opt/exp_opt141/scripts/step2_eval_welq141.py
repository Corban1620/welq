"""exp140 Step 2: score WELQ-Nemotron-Cascade-3-30B-A3B exp140 on frozen 11-domain suite."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common141 as C
from welq.models.nemotron_h import (NemotronConfig, rms_norm, mamba_prefill, attention_prefill,
                                    router_topk, layer_forward, final_norm, logits_from_hidden,
                                    HIDDEN, N_EXPERTS, VOCAB)
from welq.quant.nemotron_packed import (dequantize_layer, set_layer_meta, unpack_int5_rows, unpack_int6_rows, decode_welq_col128)
from welq.io.checkpoint import load_struct_safetensors


@torch.no_grad()
def main():
    t_all = time.time()
    out_path = C.RES / 'step2_eval_welq141.jsonl'
    if out_path.exists():
        out_path.unlink()
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    DOMAINS = list(ev_man['per_domain'].keys())
    tc_man = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tc_man['status'] == 'PASS'
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    wcfg = json.load(open(C.CKPT / 'welq_config.json'))
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    set_layer_meta(wcfg)
    build_dir = str(C.WORK / 'extbuild_viterbi140')
    nl = load_struct_safetensors(C.CKPT / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16)
    hidden = [F.embedding(torch.tensor(c['ids'], dtype=torch.long, device=dev), emb).to(torch.bfloat16)
              for c in convs]
    del emb, nl
    torch.cuda.empty_cache()
    t0 = time.time()
    for L in range(cfg.n_layers):
        tl = time.time()
        ld = load_struct_safetensors(C.CKPT / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, L, cfg, device=dev, build_dir=build_dir)
        del ld
        typ = cfg.layer_types[L]
        if typ in ('mamba', 'attention'):
            for i, x in enumerate(hidden):
                h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                if typ == 'mamba':
                    y = mamba_prefill(h, w, cfg)
                    hidden[i] = x + y
                    del h, y
                else:
                    y = attention_prefill(h, w, cfg)
                    hidden[i] = x + y
                    del h, y
        else:
            hs = [rms_norm(x, w['block_norm'], cfg.rms_norm_eps) for x in hidden]
            lens = [h.shape[0] for h in hs]
            hcat = torch.cat(hs, dim=0)
            del hs
            ti, tw = router_topk(hcat, w['gate_w'], w['gate_b'], cfg)
            out_flat = torch.zeros(hcat.shape[0], HIDDEN, dtype=torch.float32, device=dev)
            for e in range(N_EXPERTS):
                rows, ranks = torch.where(ti == e)
                if rows.numel() == 0:
                    continue
                he = hcat.index_select(0, rows)
                a = F.relu(F.linear(he, w['expert_up'][e])).square()
                ye = F.linear(a, w['expert_down'][e])
                ew = tw[rows, ranks].unsqueeze(1)
                out_flat.index_add_(0, rows, ye.float() * ew)
                del he, a, ye, ew
            a_s = F.relu(F.linear(hcat, w['shared_up'])).square()
            ys = F.linear(a_s, w['shared_down'])
            del a_s
            out = out_flat.to(torch.bfloat16) + ys
            del out_flat, ys, hcat, ti, tw
            off = 0
            for i, n in enumerate(lens):
                hidden[i] = hidden[i] + out[off:off + n]
                off += n
            del out
        del w
        gc.collect(); torch.cuda.empty_cache()
        print(f'[eval_welq139] L{L+1}/52 wall {time.time()-t0:.1f}s (L {time.time()-tl:.1f}s)', flush=True)
    # final norm + int5 lm_head
    nl = load_struct_safetensors(C.CKPT / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.bfloat16)
    del nl
    lm_meta = wcfg.get('lm_head', {})
    fmt = str(lm_meta.get('format', 'int5_row_symmetric'))
    lm = load_struct_safetensors(C.CKPT / lm_meta.get('file', 'lm_head_int5.safetensors'))
    if fmt == 'int5_row_symmetric':
        head = unpack_int5_rows(lm['payload'], lm['scales']).to(dev, dtype=torch.bfloat16)
    elif fmt == 'int6_row_symmetric':
        head = unpack_int6_rows(lm['payload'], lm['scales']).to(dev, dtype=torch.bfloat16)
    elif fmt == 'col128_trellis':
        meta = dict(M=VOCAB, N=HIDDEN, k=int(lm_meta['k']), k_alt=int(lm_meta.get('k_alt', 0) or 0),
                    L=int(lm_meta['L']), n_lut=1024, bpw=float(lm_meta['rate']), blk=128, blk_out=128)
        head = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta, dev, build_dir,
                                  out_dtype=torch.bfloat16)
        if 'signs' in lm:
            signs = lm['signs'].to(dev); rscale = lm['rscale'].to(dev)
            Nres = int(lm_meta.get('residual_cols', 2672)); shifts = torch.arange(8, device=dev, dtype=torch.uint8)
            for r0 in range(0, VOCAB, 4096):
                r1 = min(VOCAB, r0 + 4096)
                sg = signs[r0:r1]
                bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1-r0, Nres).bool()
                sc = rscale[r0:r1].float()[:, None]
                res = torch.where(bits, sc, -sc)
                head[r0:r1, :Nres] = (head[r0:r1, :Nres].float() + res).to(torch.bfloat16)
                del sg, bits, res
            del signs, rscale
    else:
        raise ValueError(fmt)
    del lm
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl_list=[]) for d in DOMAINS}
    for i, c in enumerate(convs):
        x = rms_norm(hidden[i], fw, cfg.rms_norm_eps)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
        xsel = x.index_select(0, idx)
        nt = len(tpos)
        t_np = np.load(C.TEACHER / f'{c["id"]}.npy', mmap_mode='r')
        assert t_np.shape[0] == nt
        tgt = torch.tensor([c['ids'][p] for p in tpos], dtype=torch.long)
        CH = 256
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            lg = F.linear(xsel[a:b].to(head.dtype), head).float()
            ql = torch.log_softmax(lg, -1).cpu()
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
            print(f'[eval_welq139] scored {i+1}/{len(convs)} tokens {sum(v["tokens"] for v in acc.values())}', flush=True)
    per_domain = []; all_kl = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0:
            continue
        bf = math.exp(d['nll_t'] / d['tokens']); qp = math.exp(d['nll_q'] / d['tokens'])
        all_kl.extend(d['kl_list'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=qp,
                               delta_ppl_pct=100.0 * (qp / bf - 1.0),
                               kl_nats_per_token=d['kl_sum'] / d['tokens'],
                               median_kl=float(np.median(d['kl_list'])),
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(v['tokens'] for v in acc.values()); kl_sum = sum(v['kl_sum'] for v in acc.values())
    nll_t = sum(v['nll_t'] for v in acc.values()); nll_q = sum(v['nll_q'] for v in acc.values())
    top1 = sum(v['top1'] for v in acc.values())
    overall = dict(assistant_tokens=toks, mean_kl=kl_sum / toks, median_kl=float(np.median(all_kl)),
                   kl_nats_per_token=kl_sum / toks, top1_agreement_pct=100.0 * top1 / toks,
                   bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0))
    rec = dict(kind='eval_model141', model_label='welq_nemotron_cascade3_30b_3.0bpw_exp141',
               model_path=str(C.CKPT), backend='welq_packed_bf16_layer_major',
               eval_suite_sha256=ev_man['suite_sha256'], teacher_cache_sha256=tc_man.get('raw_bytes'),
               n_conversations=len(convs), assistant_tokens=toks,
               per_domain=per_domain, overall=overall, wall_s=round(time.time() - t_all, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
               checkpoint_bytes=int(wcfg['bucket_tensor_bytes']['text_all_excl_vision']), lm_head_format=fmt)
    C.append(out_path, rec)
    print('EVAL WELQ141 DONE', json.dumps(overall, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
