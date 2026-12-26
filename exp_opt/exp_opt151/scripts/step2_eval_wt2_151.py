"""exp151 Step 2: evaluate all six models + BF16 teacher on frozen WT2 10x2048 slice."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
sys.path[:0] = [str(ROOT), str(REPO), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common151 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    layer_forward, rms_norm, HIDDEN, VOCAB)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta, decode_welq_col128
from welq.io.checkpoint import load_struct_safetensors

DEV = 'cuda:0'


def teacher_rows():
    man = json.load(open(C.TEACHER_WT2 / 'manifest151.json'))
    lp = np.load(C.TEACHER_WT2 / 'wt2_logprobs.npy', mmap_mode='r')
    wt = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    return man, lp, wt


def accumulate(wi, ql_rows, lp, wt, target_off, acc):
    # ql_rows: [n,V] float32 log-softmax CPU/GPU
    n = ql_rows.shape[0]
    off = int(lp_offsets[wi]) if False else None


@torch.inference_mode()
def eval_packed(ckpt: Path, label: str, out_tag: str):
    t0 = time.time(); dev = torch.device(DEV); torch.set_grad_enabled(False)
    man = json.load(open(C.TEACHER_WT2 / 'manifest151.json'))
    import hashlib
    assert hashlib.sha256((C.WT2 / 'wt2_slice.npz').read_bytes()).hexdigest() == man['tokens_sha256']
    lp = np.load(C.TEACHER_WT2 / 'wt2_logprobs.npy', mmap_mode='r')
    wt = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    wcfg = json.load(open(ckpt / 'welq_config.json')); set_layer_meta(wcfg)
    snap = C.find_snap(C.BF16_SNAP); store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16); store.close_files()
    hidden = [F.embedding(torch.from_numpy(wt[i].astype(np.int64)).to(dev), emb).to(torch.bfloat16)
              for i in range(wt.shape[0])]
    del emb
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
            print(f'[wt2_eval:{out_tag}] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.bfloat16); del nl
    lm_meta = wcfg.get('lm_head', {}); lm = load_struct_safetensors(ckpt / lm_meta.get('file', 'lm_head_col128_res.safetensors'))
    meta = dict(M=VOCAB, N=HIDDEN, k=int(lm_meta['k']), k_alt=int(lm_meta.get('k_alt', 0) or 0),
                L=int(lm_meta['L']), n_lut=1024, bpw=float(lm_meta['rate']), blk=128, blk_out=128)
    head = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta, dev,
                              str(C.VBUILD), out_dtype=torch.bfloat16)
    if 'signs' in lm:
        signs = lm['signs'].to(dev); rscale = lm['rscale'].to(dev)
        Nres = int(lm_meta.get('residual_cols', 2672)); shifts = torch.arange(8, device=dev, dtype=torch.uint8)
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
        print(f'[wt2_eval:{out_tag}] win {wi+1}/10 rows {rows} wall {time.time()-t0:.1f}s', flush=True)
    rec = dict(kind='eval_wt2_151', model_label=label, model_path=str(ckpt), backend='welq_packed_bf16',
               rows=int(rows), nll_teacher=float(nll_t / rows), nll_quant=float(nll_q / rows),
               bf16_ppl=float(math.exp(nll_t / rows)), quant_ppl=float(math.exp(nll_q / rows)),
               delta_ppl_pct=float(100.0 * (math.exp(nll_q / rows) / math.exp(nll_t / rows) - 1.0)),
               mean_kl=float(kl_sum / rows), median_kl=float(np.median(kl_list)),
               top1_agreement_pct=float(100.0 * top1 / rows),
               wt2_tokens_sha256=man['tokens_sha256'], teacher_sha256=man['logprobs_sha256'],
               wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    C.append(C.RES / f'step2_eval_wt2_{out_tag}.jsonl', rec)
    print('WT2 EVAL DONE', out_tag, json.dumps({k: rec[k] for k in
          ('model_label', 'quant_ppl', 'delta_ppl_pct', 'mean_kl', 'top1_agreement_pct')}), flush=True)


@torch.inference_mode()
def eval_honk(tag: str, out_tag: str):
    t0 = time.time(); dev = torch.device(DEV)
    from exllamav3 import model_init
    import argparse as _ap
    snap = C.find_snap(C.HONK20_SNAP if tag == '20' else C.HONK25_SNAP)
    man = json.load(open(C.TEACHER_WT2 / 'manifest151.json'))
    lp = np.load(C.TEACHER_WT2 / 'wt2_logprobs.npy', mmap_mode='r')
    wt = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    ap = _ap.ArgumentParser(); model_init.add_args(ap, cache=True)
    a = ap.parse_args(['-m', str(snap), '-cs', '4096', '-nw'])
    res = model_init.init(a, quiet=True, progress=False, device=dev)
    model, config, cache, ex_tok = res[:4]
    lm = model.modules[model.logit_layer_idx]; orig_lm_forward = lm.forward
    kl_sum = 0.0; nll_q = 0.0; nll_t = 0.0; top1 = 0; rows = 0; kl_list = []
    offsets = man['offsets']
    for wi in range(wt.shape[0]):
        inp = torch.tensor([wt[wi].astype(np.int64)], dtype=torch.long, device=dev)
        captured = {}
        def capture_lm(x, params, out_dtype=None):
            captured['x'] = x.detach(); return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)
        lm.forward = capture_lm
        try:
            _ = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
        finally:
            lm.forward = orig_lm_forward
        hidden = captured.pop('x')
        t_off = int(offsets[wi]['offset'])
        for aa in range(0, 2047, 256):
            bb = min(2047, aa + 256); ic = torch.arange(aa, bb, dtype=torch.long, device=hidden.device)
            hsel = hidden[:, ic, :].contiguous() if hidden.dim() == 3 else hidden[ic, :].contiguous()
            lg = orig_lm_forward(hsel, {})
            if lg.dim() == 3: lg = lg[0]
            if lg.shape[-1] > VOCAB: lg = lg[..., :VOCAB]
            ql = torch.log_softmax(lg.float(), -1).cpu()
            tl = torch.from_numpy(np.asarray(lp[t_off + aa:t_off + bb])).float()
            tl = tl - torch.logsumexp(tl, 1, keepdim=True); tp = torch.exp(tl)
            per = (tp * (tl - ql)).sum(-1)
            tgt = torch.from_numpy(wt[wi, aa + 1:bb + 1].astype(np.int64))
            kl_sum += float(per.sum()); kl_list.extend([float(v) for v in per.tolist()])
            nll_t += float(-tl.gather(1, tgt[:, None]).sum()); nll_q += float(-ql.gather(1, tgt[:, None]).sum())
            top1 += int((ql.argmax(-1) == tl.argmax(-1)).sum()); rows += bb - aa
            del hsel, lg, ql, tl, tp, per
        del captured, hidden, inp; gc.collect(); torch.cuda.empty_cache()
        print(f'[wt2_eval:{out_tag}] win {wi+1}/10 rows {rows} wall {time.time()-t0:.1f}s', flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    try: model.unload()
    except Exception: pass
    rec = dict(kind='eval_wt2_151', model_label=f'honkware_sc_{2.0 if tag=="20" else 2.5}bpw_h4',
               model_path=str(snap), backend='exllamav3-q4_35b', rows=int(rows),
               nll_teacher=float(nll_t / rows), nll_quant=float(nll_q / rows),
               bf16_ppl=float(math.exp(nll_t / rows)), quant_ppl=float(math.exp(nll_q / rows)),
               delta_ppl_pct=float(100.0 * (math.exp(nll_q / rows) / math.exp(nll_t / rows) - 1.0)),
               mean_kl=float(kl_sum / rows), median_kl=float(np.median(kl_list)),
               top1_agreement_pct=float(100.0 * top1 / rows),
               wt2_tokens_sha256=man['tokens_sha256'], teacher_sha256=man['logprobs_sha256'],
               wall_s=round(time.time() - t0, 1), peak_vram_gib=round(peak, 3))
    C.append(C.RES / f'step2_eval_wt2_{out_tag}.jsonl', rec)
    print('WT2 EVAL HONK DONE', out_tag, json.dumps({k: rec[k] for k in
          ('model_label', 'quant_ppl', 'delta_ppl_pct', 'mean_kl')}), flush=True)


def eval_bf16():
    man = json.load(open(C.TEACHER_WT2 / 'manifest151.json'))
    lp = np.load(C.TEACHER_WT2 / 'wt2_logprobs.npy', mmap_mode='r')
    wt = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    nll = 0.0; rows = 0
    for wi, rec in enumerate(man['offsets']):
        off = int(rec['offset'])
        for a in range(0, 2047, 128):
            b = min(2047, a + 128)
            tl = torch.from_numpy(np.asarray(lp[off + a:off + b])).float()
            tgt = torch.from_numpy(wt[wi, a + 1:b + 1].astype(np.int64))
            nll += float(-tl.gather(1, tgt[:, None]).sum()); rows += b - a
    rec = dict(kind='eval_wt2_151', model_label='bf16_teacher', rows=rows,
               bf16_ppl=float(math.exp(nll / rows)), quant_ppl=float(math.exp(nll / rows)),
               delta_ppl_pct=0.0, mean_kl=0.0, median_kl=0.0, top1_agreement_pct=100.0,
               wt2_tokens_sha256=man['tokens_sha256'], teacher_sha256=man['logprobs_sha256'])
    C.append(C.RES / 'step2_eval_wt2_bf16.jsonl', rec)
    print('WT2 EVAL BF16', rec['bf16_ppl'], flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True)
    args = ap.parse_args(); m = args.model
    if m == 'bf16': eval_bf16(); return
    if m == 'frozen141':
        out = C.RES / 'step2_eval_wt2_frozen141.jsonl'
        if out.exists(): out.unlink()
        eval_packed(C.FROZEN141, 'welq_cascade3_30b_3.0bpw_frozen141', 'frozen141'); return
    if m in ('2.0', '2.25', '2.5'):
        out = C.RES / f'step2_eval_wt2_welq{m}.jsonl'
        if out.exists(): out.unlink()
        eval_packed(C.CKPT[m], f'welq_cascade3_30b_{m}bpw_ultra', f'welq{m}'); return
    if m in ('honk20', 'honk25'):
        out = C.RES / f'step2_eval_wt2_{m}.jsonl'
        if out.exists(): out.unlink()
        eval_honk('20' if m == 'honk20' else '25', m); return
    raise SystemExit(m)


if __name__ == '__main__':
    main()
