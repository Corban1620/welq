"""exp150 Step 3: same-harness 11-domain + WikiText-2 evaluator on cached BF16 teacher.

Modes:
  welq     : exact layer-major packed safetensors decode (zero-pickle reload) + dense head
             (H-weighted residual INT4 or legacy INT6), scores frozen eval suite + WT2.
  honkware : clean layer-streaming exllamav3 runtime on Honkware SC-2.0 / SC-3.0 / 2.5
             snapshots using the identical cached BF16 teacher logprobs.
All models share exact same eval conversations, WT2 32x2048 slice, target positions and
cached BF16 teacher log-prob distribution.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, layer_forward, rms_norm_weightless,
    final_norm, logits_from_hidden, dequant_hwres_head, unpack_int6_rows)
from welq.quant.muse_packed import dequantize_layer
from welq.io.checkpoint import load_struct_safetensors

OUT = C.RES / 'step3_eval150.jsonl'


class ScoreAcc:
    def __init__(self, domains, wt=False):
        self.dom = {d: dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl_list=[]) for d in domains}
        self.wt = dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl_list=[])
    def add(self, bucket, qlog, target, tlp, chunk=128):
        # qlog [N,V] float32 already log-softmax; tlp [N,V] fp16/float raw logprob
        N = qlog.shape[0]
        d = self.wt if bucket == 'wt2' else self.dom[bucket]
        tl = tlp.float()
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        tp = tl.exp()
        per_kl = (tp * (tl - qlog)).sum(-1)
        d['tokens'] += N; d['kl_sum'] += float(per_kl.sum().item())
        d['kl_list'].extend([float(v) for v in per_kl.tolist()])
        tgt = target.long()
        d['nll_t'] += float(-tl.gather(1, tgt[:, None]).sum().item())
        d['nll_q'] += float(-qlog.gather(1, tgt[:, None]).sum().item())
        d['top1'] += int((qlog.argmax(-1) == tl.argmax(-1)).sum().item())
        del tl, tp, per_kl
    def summary(self, label, kind, extra):
        per = []; allkl = []
        for dom, d in self.dom.items():
            if d['tokens'] == 0: continue
            bf = math.exp(d['nll_t'] / d['tokens']); qp = math.exp(d['nll_q'] / d['tokens'])
            allkl.extend(d['kl_list'])
            per.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=qp,
                            delta_ppl_pct=100.0 * (qp / bf - 1.0),
                            kl_nats_per_token=d['kl_sum'] / d['tokens'],
                            median_kl=float(np.median(d['kl_list'])),
                            top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
        toks = sum(v['tokens'] for v in self.dom.values()); kls = sum(v['kl_sum'] for v in self.dom.values())
        nll_t = sum(v['nll_t'] for v in self.dom.values()); nll_q = sum(v['nll_q'] for v in self.dom.values())
        top1 = sum(v['top1'] for v in self.dom.values())
        overall = dict(assistant_tokens=toks, mean_kl=kls / toks, kl_nats_per_token=kls / toks,
            median_kl=float(np.median(allkl)), top1_agreement_pct=100.0 * top1 / toks,
            bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
            delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0))
        d = self.wt
        bf = math.exp(d['nll_t'] / d['tokens']); qp = math.exp(d['nll_q'] / d['tokens'])
        wt2 = dict(tokens=d['tokens'], mean_kl=d['kl_sum'] / d['tokens'],
                   median_kl=float(np.median(d['kl_list'])),
                   top1_agreement_pct=100.0 * d['top1'] / d['tokens'],
                   bf16_ppl=bf, quant_ppl=qp, delta_ppl_pct=100.0 * (qp / bf - 1.0))
        extra = dict(extra)
        backend = extra.pop('backend', kind)
        rec = dict(kind='eval_model150', model_label=label, backend=backend,
                   per_domain=per, overall=overall, wt2=wt2, **extra)
        return rec


def load_teacher_memmaps():
    tc = json.load(open(C.TEACHER / 'CACHE_MANIFEST.json'))
    assert tc['status'] == 'PASS'
    ev = np.load(str(C.TEACHER / 'eval_logprobs.npy'), mmap_mode='r')
    wt = np.load(str(C.TEACHER / 'wt2_logprobs.npy'), mmap_mode='r')
    return tc, ev, wt


@torch.no_grad()
def eval_welq(ckpt, label, dev, acc, max_tokens=None):
    t0 = time.time()
    wcfg = json.load(open(Path(ckpt) / 'welq_config.json'))
    cfg = MuseConfig.from_dict(wcfg['config'])
    tc, ev_lp, wt_lp = load_teacher_memmaps()
    man = json.load(open(C.EVAL / 'manifest150.json'))
    convs = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    wt = np.load(C.EVAL / 'wt2_slice.npz')['tokens']
    # build all sequences: 57 eval + 32 wt2 windows
    jobs = []
    for c in convs:
        jobs.append(dict(kind='eval', id=c['id'], domain=c['domain'], ids=[int(x) for x in c['ids']],
                         tpos=[int(x) for x in c['tpos']]))
    for wi in range(32):
        jobs.append(dict(kind='wt2', idx=wi, ids=[int(x) for x in wt[wi].tolist()]))
    nl = load_struct_safetensors(Path(ckpt) / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16)
    final_norm_w = nl['final_norm']
    hidden = []
    for j in jobs:
        ids = torch.tensor(j['ids'], dtype=torch.long, device=dev)
        x = torch.nn.functional.embedding(ids, emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps)
        hidden.append(x.cpu())
        del ids, x
    del emb
    bdir = str(C.VBUILD)
    t1 = time.time()
    for L in range(cfg.n_layers):
        tl = time.time()
        ld = load_struct_safetensors(Path(ckpt) / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, device=dev, build_dir=bdir)
        del ld
        for ji, j in enumerate(jobs):
            x = hidden[ji].to(dev)
            pos = torch.arange(x.shape[0], device=dev, dtype=torch.long)
            y = layer_forward(x, w, cfg, L, pos)
            hidden[ji] = y.cpu()
            del x, y, pos
        del w
        gc.collect(); torch.cuda.empty_cache()
        if (L + 1) % 8 == 0 or L == cfg.n_layers - 1:
            print(f'[eval150:{label}] L{L+1}/52 wall {time.time()-t1:.1f}s (L {time.time()-tl:.1f}s)', flush=True)
    # dense head decode exact
    hp = Path(ckpt) / 'lm_head_hwres_int4.safetensors'
    if os.environ.get('WELQ_EVAL_BF16_HEAD') == '1':
        from safetensors import safe_open
        snap = C.find_snap(C.BF16_SNAP)
        idx = json.load(open(snap / 'model.safetensors.index.json'))['weight_map']
        key='lm_head.weight'
        with safe_open(str(snap/idx[key]), framework='pt', device='cpu') as f:
            head = f.get_tensor(key).to(dev, dtype=torch.bfloat16).contiguous()
        head_fmt = 'exact_bf16_diag'
    elif hp.exists():
        ho = load_struct_safetensors(hp)
        head = dequant_hwres_head(ho, device=dev, chunk=4096, out_dtype=torch.bfloat16)
        del ho
        head_fmt = 'int4_res1_hweighted'
    else:
        ho = load_struct_safetensors(Path(ckpt) / 'lm_head_int6.safetensors')
        payload = ho['payload'].to(dev); scales = ho['scales'].to(dev)
        head = torch.empty((cfg.vocab, cfg.hidden), dtype=torch.bfloat16, device=dev)
        for r0 in range(0, cfg.vocab, 8192):
            r1 = min(cfg.vocab, r0 + 8192)
            head[r0:r1].copy_(unpack_int6_rows(payload[r0:r1], scales[r0:r1]).to(torch.bfloat16))
        del ho, payload, scales
        head_fmt = 'int6_row_symmetric'
    fw = final_norm_w.to(dev, dtype=torch.bfloat16)
    # offsets to teacher rows
    ev_offsets = {o['id']: int(o['offset']) for o in tc['eval_offsets']}
    # score eval convs
    for ji, j in enumerate(jobs):
        if j['kind'] != 'eval': continue
        x = hidden[ji].to(dev)
        x = final_norm(x, fw, cfg)
        tpos = j['tpos']; nt = len(tpos)
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
        xsel = x.index_select(0, idx)
        tgt = torch.tensor([j['ids'][p] for p in tpos], dtype=torch.long)
        off = ev_offsets[j['id']]
        CH = 128
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            lg = logits_from_hidden(xsel[a:b], head, cfg, out_dtype=torch.float32)
            ql = torch.log_softmax(lg.float(), -1).cpu()
            tlp = torch.from_numpy(np.asarray(ev_lp[off + a:off + b])).float()
            acc.add(j['domain'], ql, tgt[a:b], tlp)
            del lg, ql, tlp
        del x, xsel, idx
        gc.collect(); torch.cuda.empty_cache()
    print(f'[eval150:{label}] eval convs scored wall {time.time()-t1:.1f}s', flush=True)
    # score wt2 32 windows
    wt_off = {int(o['window']): int(o['offset']) for o in tc['wt2_offsets']}
    for ji, j in enumerate(jobs):
        if j['kind'] != 'wt2': continue
        wi = j['idx']
        x = hidden[ji].to(dev)
        x = final_norm(x, fw, cfg)
        T = x.shape[0]
        tgt = torch.tensor([int(v) for v in wt[wi, 1:].tolist()], dtype=torch.long)
        off = wt_off[wi]
        CH = 128
        for a in range(0, T - 1, CH):
            b = min(T - 1, a + CH)
            lg = logits_from_hidden(x[a:b], head, cfg, out_dtype=torch.float32)
            ql = torch.log_softmax(lg.float(), -1).cpu()
            tlp = torch.from_numpy(np.asarray(wt_lp[off + a:off + b])).float()
            acc.add('wt2', ql, tgt[a:b], tlp)
            del lg, ql, tlp
        del x
        if wi % 8 == 7:
            print(f'[eval150:{label}] wt2 {wi+1}/32 wall {time.time()-t1:.1f}s', flush=True)
        gc.collect(); torch.cuda.empty_cache()
    del hidden, head, fw
    gc.collect(); torch.cuda.empty_cache()
    extra = dict(checkpoint=str(ckpt), head_format=head_fmt,
        checkpoint_text_excl_vision_bytes=int(wcfg['bucket_tensor_bytes']['text_all_excl_vision']),
        checkpoint_exact_ceiling=int(wcfg.get('exact_ceiling_text_all_excl_vision', 0)),
        checkpoint_slack_bytes=int(wcfg.get('exact_ceiling_slack_bytes', 0)),
        eval_suite_sha256=man['eval_sha256'], wt2_sha256=man['wt2_sha256'],
        teacher_cache_sha256=tc['eval_sha256'], teacher_wt2_sha256=tc['wt2_sha256'],
        n_conversations=len(convs), wall_s=round(time.time() - t0, 1),
        peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    return extra


@torch.inference_mode()
def eval_honkware(honk_dir, label, dev, acc, max_tokens=None):
    t0 = time.time()
    REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
    if str(REPO) not in sys.path: sys.path.insert(0, str(REPO))
    import argparse as _ap
    from exllamav3 import model_init
    ap = _ap.ArgumentParser(); model_init.add_args(ap, cache=True)
    a = ap.parse_args(['-m', str(honk_dir), '-cs', '4096', '-nw'])
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    model, config, cache, ex_tok = res[:4]
    lm = model.modules[model.logit_layer_idx]
    orig_lm_forward = lm.forward
    tc, ev_lp, wt_lp = load_teacher_memmaps()
    convs = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    wt = np.load(C.EVAL / 'wt2_slice.npz')['tokens']
    ev_offsets = {o['id']: int(o['offset']) for o in tc['eval_offsets']}
    wt_off = {int(o['window']): int(o['offset']) for o in tc['wt2_offsets']}
    man = json.load(open(C.EVAL / 'manifest150.json'))
    t1 = time.time()

    def capture_hidden(ids):
        captured = {}
        def capture_lm(x, params, out_dtype=None):
            captured['x'] = x.detach()
            return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)
        lm.forward = capture_lm
        try:
            inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
            _ = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
        finally:
            lm.forward = orig_lm_forward
        return captured.pop('x')

    # eval convs
    for ci, c in enumerate(convs):
        ids = c['ids']; tpos = c['tpos']; nt = len(tpos)
        hidden = capture_hidden(ids)
        idx_t = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=hidden.device)
        off = ev_offsets[c['id']]
        tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        t_np = ev_lp
        CH = 128
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            ic = idx_t[a:b]
            hsel = hidden[:, ic, :].contiguous() if hidden.dim() == 3 else hidden[ic, :].contiguous()
            lg = orig_lm_forward(hsel, {})
            if lg.dim() == 3: lg = lg[0]
            if lg.shape[-1] > cfg_vocab(man): lg = lg[..., :cfg_vocab(man)]
            ql = torch.log_softmax(lg.float(), dim=-1).cpu()
            tlp = torch.from_numpy(np.asarray(t_np[off + a:off + b])).float()
            acc.add(c['domain'], ql, tgt[a:b], tlp)
            del hsel, lg, ql, tlp
        del hidden, idx_t, tgt
        gc.collect(); torch.cuda.empty_cache()
        if ci % 8 == 0 or ci == len(convs) - 1:
            print(f'[eval150:{label}] honk conv {ci+1}/{len(convs)} wall {time.time()-t1:.1f}s', flush=True)
    # wt2 windows
    V = 202048
    for wi in range(32):
        ids = [int(x) for x in wt[wi].tolist()]
        hidden = capture_hidden(ids)
        T = len(ids); off = wt_off[wi]
        tgt = torch.tensor(ids[1:], dtype=torch.long)
        CH = 128
        for a in range(0, T - 1, CH):
            b = min(T - 1, a + CH)
            ic = torch.arange(a, b, dtype=torch.long, device=hidden.device)
            hsel = hidden[:, ic, :].contiguous() if hidden.dim() == 3 else hidden[ic, :].contiguous()
            lg = orig_lm_forward(hsel, {})
            if lg.dim() == 3: lg = lg[0]
            if lg.shape[-1] > V: lg = lg[..., :V]
            ql = torch.log_softmax(lg.float(), dim=-1).cpu()
            tlp = torch.from_numpy(np.asarray(wt_lp[off + a:off + b])).float()
            acc.add('wt2', ql, tgt[a:b], tlp)
            del hsel, lg, ql, tlp
        del hidden, tgt
        if wi % 4 == 3:
            print(f'[eval150:{label}] honk wt2 {wi+1}/32 wall {time.time()-t1:.1f}s', flush=True)
        gc.collect(); torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    try: model.unload()
    except Exception: pass
    gc.collect(); torch.cuda.empty_cache()
    extra = dict(checkpoint=str(honk_dir), head_format='exl3_head',
        eval_suite_sha256=man['eval_sha256'], wt2_sha256=man['wt2_sha256'],
        teacher_cache_sha256=tc['eval_sha256'], teacher_wt2_sha256=tc['wt2_sha256'],
        n_conversations=len(convs), wall_s=round(time.time() - t0, 1),
        peak_vram_gib=round(peak, 3), backend='exllamav3-q4_35b')
    return extra


def cfg_vocab(man):
    return 202048


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True,
        help='comma-separated label=kind:path entries, e.g. welq_3.0=welq:/path,honk_sc_3.0=honkware:/path')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    existing = {r['model_label']: r for r in C.rows(OUT)} if OUT.exists() else {}
    for entry in args.spec.split(','):
        label, rest = entry.split('=', 1)
        kind, path = rest.split(':', 1)
        if label in existing and not args.force:
            print(f'[eval150] skip existing {label}', flush=True)
            continue
        domains = list(json.load(open(C.EVAL138 / 'manifest138.json'))['per_domain'].keys())
        acc = ScoreAcc(domains, wt=True)
        if kind == 'welq':
            extra = eval_welq(path, label, dev, acc)
        elif kind == 'honkware':
            extra = eval_honkware(path, label, dev, acc)
        else:
            raise ValueError(kind)
        rec = acc.summary(label, kind, extra)
        C.append(OUT, rec)
        print('[eval150] DONE', label, json.dumps({k: rec[k] for k in ('overall','wt2')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
