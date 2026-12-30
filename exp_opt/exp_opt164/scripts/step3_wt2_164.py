"""exp164 WT2 BF16-teacher slice eval (packed checkpoints; 10x2048; no source needed)."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, layer_forward, rms_norm, HIDDEN, VOCAB)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta, decode_welq_col128
from welq.io.checkpoint import load_struct_safetensors

DEV = 'cuda:0'


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt-dir', required=True)
    ap.add_argument('--label', required=True); ap.add_argument('--out-tag', required=True)
    args = ap.parse_args(); ckpt = Path(args.ckpt_dir)
    out_path = C.RES / 'step3_wt2_164.jsonl'
    t0 = time.time(); dev = torch.device(DEV); torch.set_grad_enabled(False)
    man = json.load(open(C.WT2_TEACHER_MAN))
    assert C.sha256_file(C.WT2_TEACHER_LP) == man['logprobs_sha256']
    lp = np.load(C.WT2_TEACHER_LP, mmap_mode='r')
    wt = np.load(C.WT2_NPZ)['tokens']
    assert wt.shape == (10, 2048)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    wcfg = json.load(open(ckpt / 'welq_config.json')); set_layer_meta(wcfg)
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16)
    hidden = [F.embedding(torch.from_numpy(wt[i].astype(np.int64)).to(dev), emb).to(torch.bfloat16)
              for i in range(wt.shape[0])]
    del emb, nl; torch.cuda.empty_cache()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(ckpt / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(C.VBUILD)); del ld
        if cfg.layer_types[L] == 'moe':
            lens = [x.shape[0] for x in hidden]
            y = layer_forward(torch.cat(hidden, 0), w, cfg, L)
            out = []; off = 0
            for n in lens:
                out.append(y[off:off + n].to(torch.bfloat16).contiguous()); off += n
            hidden = out; del y, out
        else:
            hidden = [layer_forward(x, w, cfg, L).to(torch.bfloat16).contiguous() for x in hidden]
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[wt2_164:{args.out_tag}] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.bfloat16); del nl
    lm_meta = wcfg.get('lm_head', {})
    lm = load_struct_safetensors(ckpt / lm_meta.get('file', 'lm_head_col128_res.safetensors'))
    meta = dict(M=VOCAB, N=HIDDEN, k=int(lm_meta['k']), k_alt=int(lm_meta.get('k_alt', 0) or 0),
                L=int(lm_meta['L']), n_lut=1024, bpw=float(lm_meta['rate']),
                blk=int(lm_meta.get('blk', 128)), blk_out=int(lm_meta.get('blk_out', 128)))
    head = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta, dev,
                              str(C.VBUILD), out_dtype=torch.bfloat16)
    if 'signs' in lm:
        signs = lm['signs'].to(dev); rscale = lm['rscale'].to(dev)
        Nres = int(lm_meta.get('residual_cols', C.HEAD_RES_COLS))
        shifts = torch.arange(8, device=dev, dtype=torch.uint8)
        for r0 in range(0, VOCAB, 4096):
            r1 = min(VOCAB, r0 + 4096); sg = signs[r0:r1]
            bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1 - r0, Nres).bool()
            sc = rscale[r0:r1].float()[:, None]
            head[r0:r1, :Nres] = (head[r0:r1, :Nres].float() + torch.where(bits, sc, -sc)).to(torch.bfloat16)
            del sg, bits, sc
        del signs, rscale
    del lm
    kl_sum = 0.0; nll_q = 0.0; nll_t = 0.0; top1 = 0; rows = 0; kl_list = []
    offsets = man['offsets']
    for wi in range(wt.shape[0]):
        h = hidden[wi][:2047]
        hn_all = rms_norm(h, fw, cfg.rms_norm_eps)
        t_off = int(offsets[wi]['offset'])
        for a in range(0, 2047, 64):
            b = min(2047, a + 64)
            lg = F.linear(hn_all[a:b].to(head.dtype), head).float()
            ql = torch.log_softmax(lg, -1).cpu()
            tl = torch.from_numpy(np.asarray(lp[t_off + a:t_off + b])).float()
            tl = tl - torch.logsumexp(tl, 1, keepdim=True)
            tp = torch.exp(tl); per = (tp * (tl - ql)).sum(-1)
            tgt = torch.from_numpy(wt[wi, a + 1:b + 1].astype(np.int64))
            kl_sum += float(per.sum()); kl_list.extend([float(v) for v in per.tolist()])
            nll_t += float(-tl.gather(1, tgt[:, None]).sum()); nll_q += float(-ql.gather(1, tgt[:, None]).sum())
            top1 += int((ql.argmax(-1) == tl.argmax(-1)).sum()); rows += b - a
            del lg, ql, tl, tp, per
        del h, hn_all; gc.collect(); torch.cuda.empty_cache()
        print(f'[wt2_164:{args.out_tag}] win {wi+1}/10 rows {rows} wall {time.time()-t0:.1f}s', flush=True)
    rec = dict(kind='eval_wt2_164', model_label=args.label, model_path=str(ckpt), backend='welq_packed_bf16',
               rows=int(rows), nll_teacher=float(nll_t / rows), nll_quant=float(nll_q / rows),
               bf16_ppl=float(math.exp(nll_t / rows)), quant_ppl=float(math.exp(nll_q / rows)),
               delta_ppl_pct=float(100.0 * (math.exp(nll_q / rows) / math.exp(nll_t / rows) - 1.0)),
               mean_kl=float(kl_sum / rows), median_kl=float(np.median(kl_list)),
               top1_agreement_pct=float(100.0 * top1 / rows),
               wt2_tokens_sha256=man['tokens_sha256'], teacher_sha256=man['logprobs_sha256'],
               wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    C.append(out_path, rec)
    print('WT2_164 DONE', args.out_tag, json.dumps({k: rec[k] for k in
          ('model_label', 'quant_ppl', 'delta_ppl_pct', 'mean_kl', 'median_kl', 'top1_agreement_pct')}), flush=True)


if __name__ == '__main__':
    main()
