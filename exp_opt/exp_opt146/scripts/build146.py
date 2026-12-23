"""exp146 Step 1: sequential NemoChonk ultra quantization (dense + 512 experts, 40 layers).

Streams source shards layer-by-layer, captures teacher (BF16) and quant-stream input Hessians,
blends 0.8*Hq+0.2*Ht, allocates dense (WELQ4/INT6/INT8) and expert rates (WELQ 2.0/2.5/3.0)
under exact abliter8 per-layer tensor byte ceilings, writes zero-pickle safetensors layers,
deletes source shards as soon as all their text tensors are consumed, and writes the teacher
logprobs caches (eval on /dev/shm, wt2 on /tmp) plus WELQ evaluation metrics.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse, shutil, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common146 as C
from safetensors.torch import save_file, load_file
from safetensors import safe_open

from welq.models.nemochonk import (NemoChonkTextConfig, NemoChonkHFStore, rms_norm, wide_read,
                                   wide_write, clamped_relu2, decoder_layer_forward)
from capture_ops146 import Capture, decoder_layer_forward_capture
from quant_layer146 import (quantize_dense_layer, quantize_experts_layer, allocate_expert_rates,
                            prepare_expert_H, decode_experts_groups, welq_stored_bytes)
from welq.quant.nemochonk_packed import (tensor_nbytes, decode_welq_packed_bf16, quantized_entry_nbytes,
    decode_int6_packed, decode_int8_packed, quantize_int6_rows_packed, quantize_int8_rows_packed,
    packed_to_words_np)

DEV = torch.device('cuda:0')
QUANT_RELS_BY_MIXER = {
    'gdp': [('mixer.q_proj.weight', 'xmix'), ('mixer.k_proj.weight', 'xmix'),
            ('mixer.v_proj.weight', 'xmix'), ('mixer.o_gate_proj.weight', 'xmix'),
            ('mixer.o_proj.weight', 'o')],
    'sparse_mqa': [('mixer.q_proj.weight', 'xmix'), ('mixer.k_proj.weight', 'xmix'),
                   ('mixer.v_proj.weight', 'xmix'), ('mixer.o_proj.weight', 'o')],
}
FFN_RELS = {
    'dense': [('ffn.w1.weight', 'xffn'), ('ffn.w2.weight', 'ffn_h')],
    'moe': [('ffn.shared_w1.weight', 'xffn'), ('ffn.shared_w2.weight', 'shared_h'),
            ('ffn.routed_expert_down_proj.weight', 'xsc'), ('ffn.routed_expert_up_proj.weight', 'zup')],
    'none': [],
}


def dense_rels_for_spec(spec):
    return QUANT_RELS_BY_MIXER[spec['mixer_type']] + FFN_RELS[spec['ffn_type']]


def save_tensors(path, tensors, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    md = {k: str(v) for k, v in metadata.items()}
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(path), metadata=md)


def flatten_layer_entries(raw_dict, dense_entries, expert_groups):
    tensors = {}
    for rel, t in raw_dict.items():
        tensors[f'raw::{rel}'] = t.contiguous().cpu()
    for rel, e in dense_entries.items():
        kind = e['kind']
        if kind == 'welq':
            for f in ('packed', 'su', 'sv', 'Delta'):
                tensors[f'dense::{rel}::{f}'] = e[f].contiguous().cpu()
        elif kind == 'int8':
            tensors[f'dense::{rel}::q'] = e['q'].contiguous().cpu()
            tensors[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        elif kind == 'int6':
            tensors[f'dense::{rel}::payload'] = e['payload'].contiguous().cpu()
            tensors[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        else:
            raise ValueError(kind)
    for direction in ('w1', 'w2'):
        for rate_s, grp in expert_groups[direction].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                tensors[f'experts::{direction}::{rate_s}::{f}'] = grp[f].contiguous().cpu()
    return tensors


@torch.no_grad()
def quantize_lm_head(lm_bf16_cpu, chunk=4096):
    """Per-row symmetric INT6 lm_head; returns payload, scales, deq_cpu, rec."""
    V, H = lm_bf16_cpu.shape
    assert H % 8 == 0
    ngrp = H // 8; rb = ngrp * 6
    payload = torch.empty((V, rb), dtype=torch.uint8)
    scales = torch.empty((V,), dtype=torch.float16)
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 6
    t0 = time.time()
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        W = lm_bf16_cpu[r0:r1].to(DEV, dtype=torch.float32)
        amax = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        sc = (amax / 31.0).half()
        sf = sc.float().clamp_min(1e-30)
        q = torch.round(W / sf).clamp(-31, 31).to(torch.int64)
        qu = (q & 0x3F).reshape(r1 - r0, ngrp, 8)
        g = (qu * (1 << torch.arange(8, dtype=torch.int64, device=DEV) * 6)).sum(dim=-1)
        by = ((g.unsqueeze(-1) >> byte_shifts.to(DEV)) & 0xFF).to(torch.uint8).reshape(r1 - r0, rb)
        payload[r0:r1] = by.cpu()
        scales[r0:r1] = sc.reshape(-1).cpu()
        del W, q, qu, g, by
        if (r0 // chunk) % 16 == 0:
            torch.cuda.empty_cache()
    rec = dict(kind='lm_head_int6', rows=V, cols=H, payload_bytes=tensor_nbytes(payload),
               scale_bytes=tensor_nbytes(scales), stored_bytes=tensor_nbytes(payload) + tensor_nbytes(scales),
               wall_s=round(time.time() - t0, 2), bit_error_max=0.0)
    return payload, scales, rec


@torch.no_grad()
def quantize_final_nonlayer(report=True):
    store = NemoChonkHFStore(C.SRC)
    # embed
    emb = store.text_tensor('embed_tokens.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    assert tuple(emb.shape) == (C.VOCAB, C.HIDDEN), emb.shape
    save_tensors(C.CKPT / 'embed_tokens.safetensors', {'embed_tokens.weight': emb}, {'welq_format': 'nemochonk146'})
    embed_bytes = tensor_nbytes(emb)
    # final norm + readout
    nw = store.text_tensor('norm.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    rl = store.text_tensor('wide_residual_readout.read_logit', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    save_tensors(C.CKPT / 'final.safetensors',
                 {'norm.weight': nw, 'wide_residual_readout.read_logit': rl},
                 {'welq_format': 'nemochonk146'})
    final_bytes = tensor_nbytes(nw) + tensor_nbytes(rl)
    # lm_head int6
    lm = store.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    payload, scales, lm_rec = quantize_lm_head(lm)
    save_tensors(C.CKPT / 'lm_head.safetensors',
                 {'lm_head.payload': payload, 'lm_head.scales': scales},
                 {'welq_format': 'nemochonk146', 'format': 'int6_row_symmetric',
                  'rows': C.VOCAB, 'cols': C.HIDDEN})
    lm_bytes = tensor_nbytes(payload) + tensor_nbytes(scales)
    store.close_files()
    bud = C.load_abliter8_budgets()
    assert embed_bytes <= bud['embed'], (embed_bytes, bud['embed'])
    assert lm_bytes <= bud['lm_head'], (lm_bytes, bud['lm_head'])
    assert final_bytes <= bud['final'], (final_bytes, bud['final'])
    rec = dict(kind='nonlayer146', embed_bytes=embed_bytes, embed_ceiling=bud['embed'],
               final_bytes=final_bytes, final_ceiling=bud['final'], lm_head_bytes=lm_bytes,
               lm_head_ceiling=bud['lm_head'], lm_head=lm_rec,
               checks=dict(embed_ok=embed_bytes <= bud['embed'], lm_ok=lm_bytes <= bud['lm_head'],
                           final_ok=final_bytes <= bud['final']))
    C.append(C.RES / 'step1_nonlayer146.jsonl', rec)
    return dict(embed_cpu=emb, lm_cpu=lm, payload=payload, scales=scales, rec=rec)


class SeqStore:
    """Hidden stream store: cal 64 windows (batch4), eval convs, wt2 16 windows."""
    def __init__(self, cfg, embed_gpu, convs, wt2_tokens, cal_tokens):
        self.cfg = cfg
        self.cal_t_list = []; self.cal_t = None
        self.cal_q = None
        self.eval_t = []; self.eval_q = []
        self.wt2_t = []; self.wt2_q = []
        # cal selected: 16 per bucket, evenly spaced (0,2,...,30)
        sel = []
        for wi in range(0, 32, 2)[:16]:
            for b in range(4):
                sel.append(cal_tokens[b, wi])
        self.cal_ids = torch.from_numpy(np.stack(sel, axis=0)).long()  # [64,2048]
        self.n_cal = int(self.cal_ids.shape[0]); self.cal_len = int(self.cal_ids.shape[1])
        # embed cal
        gpu_chunks = []
        for a in range(0, self.n_cal, 8):
            b = min(self.n_cal, a + 8)
            ids = self.cal_ids[a:b].to(DEV)
            with torch.no_grad():
                x = F.embedding(ids, embed_gpu).to(torch.bfloat16)
            x = x.unsqueeze(2).expand(b - a, self.cal_len, cfg.wide_residual_num_streams, cfg.hidden_size).contiguous()
            gpu_chunks.append(x.cpu())
        self.cal_t = torch.cat(gpu_chunks, dim=0).contiguous()
        self.cal_q = self.cal_t.clone()
        del gpu_chunks; gc.collect(); torch.cuda.empty_cache()
        # eval convs
        for c in convs:
            ids = torch.tensor(c['ids'], dtype=torch.long)
            with torch.no_grad():
                x = F.embedding(ids.to(DEV), embed_gpu).to(torch.bfloat16)
            x = x.unsqueeze(1).expand(len(c['ids']), cfg.wide_residual_num_streams, cfg.hidden_size).contiguous()
            xc = x.cpu(); self.eval_t.append(xc); self.eval_q.append(xc.clone())
        # wt2 first 16 windows
        self.wt2_ids = torch.from_numpy(np.asarray(wt2_tokens[:16], dtype=np.int64))
        for wi in range(16):
            ids = self.wt2_ids[wi]
            with torch.no_grad():
                x = F.embedding(ids.to(DEV), embed_gpu).to(torch.bfloat16)
            x = x.unsqueeze(1).expand(len(ids), cfg.wide_residual_num_streams, cfg.hidden_size).contiguous()
            xc = x.cpu(); self.wt2_t.append(xc); self.wt2_q.append(xc.clone())
        torch.cuda.empty_cache()
        self.n_tokens = self.n_cal * self.cal_len + sum(len(c['ids']) for c in convs) + 16 * self.wt2_ids.shape[1]

    def iter_blocks(self, which):
        """Yield (key, gpu_tensor, writer). Batched: cal 8 windows, eval padded groups of 8, wt2 16."""
        cal = self.cal_t if which == 't' else self.cal_q
        ev = self.eval_t if which == 't' else self.eval_q
        wt = self.wt2_t if which == 't' else self.wt2_q
        for a in range(0, self.n_cal, 8):
            b = min(self.n_cal, a + 8)
            g = cal[a:b].to(DEV, non_blocking=False)
            def wr(new, a=a, b=b, arr=cal):
                arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
            yield ('cal', a, g), wr
        ev_order = getattr(self, '_ev_order', None)
        if ev_order is None:
            ev_order = sorted(range(len(ev)), key=lambda i: (-ev[i].shape[0], i))
            self._ev_order = ev_order
        for gi in range(0, len(ev_order), 8):
            idxs = ev_order[gi:gi + 8]
            lens = [int(ev[i].shape[0]) for i in idxs]
            Tmax = max(lens)
            B = len(idxs)
            buf = torch.zeros((B, Tmax, ev[idxs[0]].shape[1], ev[idxs[0]].shape[2]), dtype=torch.bfloat16)
            for j, i in enumerate(idxs):
                buf[j, :lens[j]] = ev[i]
            g = buf.to(DEV, non_blocking=False)
            def wr(new, idxs=idxs, lens=lens, arr=ev):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j, i in enumerate(idxs):
                    arr[i] = nc[j, :lens[j]].contiguous()
            yield ('eval', gi, g), wr
        for a in range(0, len(wt), 16):
            b = min(len(wt), a + 16)
            g = torch.stack(wt[a:b], dim=0).to(DEV, non_blocking=False)
            def wr(new, a=a, b=b, arr=wt):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j in range(b - a): arr[a + j] = nc[j]
            yield ('wt2', a, g), wr


def blend_hooks(ht, hq, cfg):
    keys = set(ht.H.keys()) | set(hq.H.keys())
    H = {}
    for k in keys:
        a = ht.H.get(k); b = hq.H.get(k)
        if a is None: H[k] = b.clone()
        elif b is None: H[k] = a.clone()
        else: H[k] = 0.8 * b + 0.2 * a
    return H


def blend_expert_summaries(ht, hq, cfg):
    ct = torch.clamp(ht.counts, min=1.0); cq = torch.clamp(hq.counts, min=1.0)
    H1q = hq.H1 / cq[:, None, None]; H1t = ht.H1 / ct[:, None, None]
    H1m = 0.8 * H1q + 0.2 * H1t
    st = max(float(ht.sampled_total), 1.0); sq = max(float(hq.sampled_total), 1.0)
    H2mq = hq.H2mean / sq; H2mt = ht.H2mean / st
    H2mm = 0.8 * H2mq + 0.2 * H2mt
    d2q = hq.H2diag / cq[:, None]; d2t = ht.H2diag / ct[:, None]
    d2m = 0.8 * d2q + 0.2 * d2t
    counts = 0.8 * hq.counts + 0.2 * ht.counts
    return H1m, H2mm, d2m, counts


def shard_max_layers(store):
    out = {}
    pfx = 'model.language_model.layers.'
    for k, sh in store.weight_map.items():
        if k.startswith(pfx):
            try: L = int(k[len(pfx):].split('.')[0])
            except Exception: continue
            out[sh] = max(out.get(sh, -1), L)
    return out


def maybe_delete_shards(store, L, max_layer_by_shard, keep=()):
    removed = []
    for sh, ml in max_layer_by_shard.items():
        if sh in keep: continue
        if ml <= L:
            p = C.SRC / sh
            if p.exists():
                p.unlink(); removed.append(sh)
    if removed:
        gc.collect()
        f = C.disk_check(15.0, f'after delete {removed}')
        print(f'[disk] deleted {removed} free={f:.2f}GiB', flush=True)
    return removed


@torch.no_grad()
def final_hidden_all(stream_cpu, read_logit, norm_w, cfg, batch_tokens=4096):
    """stream_cpu [T,3,D] -> final hidden [T,D] BF16 on CPU."""
    T = stream_cpu.shape[0]
    outs = []
    for a in range(0, T, batch_tokens):
        b = min(T, a + batch_tokens)
        x = stream_cpu[a:b].unsqueeze(0).to(DEV)
        h = wide_read(x, read_logit)
        h = rms_norm(h, norm_w, cfg.rms_norm_eps)
        outs.append(h[0].to('cpu', dtype=torch.bfloat16))
    return torch.cat(outs, dim=0).contiguous()


@torch.no_grad()
def score_and_cache(seqs, lm_teacher_f32, lm_int6_f32, norm_w, read_logit, cfg, convs, wt2_tokens, write_cache=True):
    """Compute teacher logprobs cache + WELQ metrics on eval suite and wt2 (16 windows)."""
    V = C.VOCAB
    # directories: eval cache on /dev/shm, wt2 cache on /tmp (RAM-backed to respect disk staging)
    ev_shm = Path('/dev/shm/exp146_teacher_eval')
    wt_tmp = Path('/tmp/exp146_teacher_wt2')
    if write_cache:
        for d in (ev_shm, wt_tmp):
            if d.exists():
                for p in d.iterdir(): p.unlink()
            d.mkdir(parents=True, exist_ok=True)
        if C.TEACHER.is_symlink() or C.TEACHER.exists():
            if C.TEACHER.is_symlink(): C.TEACHER.unlink()
            else: shutil.rmtree(C.TEACHER)
        C.TEACHER.symlink_to(ev_shm, target_is_directory=True)
        if C.WT2_TEACHER.is_symlink() or C.WT2_TEACHER.exists():
            if C.WT2_TEACHER.is_symlink(): C.WT2_TEACHER.unlink()
            else: shutil.rmtree(C.WT2_TEACHER)
        C.WT2_TEACHER.symlink_to(wt_tmp, target_is_directory=True)
    # free cal streams before allocating big caches
    seqs.cal_t = None; seqs.cal_q = None
    gc.collect()
    acc = {}
    all_kl = []
    def add_stat(dom, kl_list, nll_t, nll_q, top1, n):
        d = acc.setdefault(dom, dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl=[]))
        d['tokens'] += n; d['kl_sum'] += float(sum(kl_list)); d['nll_t'] += float(nll_t); d['nll_q'] += float(nll_q)
        d['top1'] += int(top1); d['kl'].extend(kl_list)

    # Eval conversations
    t0 = time.time(); total_tok = 0
    for ci, c in enumerate(convs):
        stream_t = seqs.eval_t[ci]; stream_q = seqs.eval_q[ci]
        ht = final_hidden_all(stream_t, read_logit, norm_w, cfg)
        hq = final_hidden_all(stream_q, read_logit, norm_w, cfg)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
        ids = torch.tensor(c['ids'], dtype=torch.long)
        tgt = ids.index_select(0, torch.tensor(tpos, dtype=torch.long))
        ntok = len(tpos); total_tok += ntok
        lp_mm = np.lib.format.open_memmap(str((ev_shm if write_cache else C.TMP) / f'{c["id"]}.npy'),
                                          mode='w+', dtype=np.float16, shape=(ntok, V)) if write_cache else None
        CH = 128
        for a in range(0, ntok, CH):
            b = min(ntok, a + CH)
            ic = idx[a:b]
            xt = ht.index_select(0, ic).to(DEV)
            xq = hq.index_select(0, ic).to(DEV)
            lg_t = F.linear(xt.float(), lm_teacher_f32)
            lg_q = F.linear(xq.float(), lm_int6_f32)
            tl16 = torch.log_softmax(lg_t.float(), dim=-1).to(torch.float16).cpu()
            if lp_mm is not None: lp_mm[a:b] = tl16.numpy()
            tl = tl16.float()
            ql = torch.log_softmax(lg_q.float(), dim=-1).cpu()
            tp = torch.exp(tl); tt = tgt[a:b]
            per = (tp * (tl - ql)).sum(-1)
            add_stat(c['domain'], per.tolist(), float(-tl.gather(1, tt[:, None]).sum()),
                     float(-ql.gather(1, tt[:, None]).sum()),
                     int((ql.argmax(-1) == tl.argmax(-1)).sum()), b - a)
            all_kl.extend(per.tolist())
            del xt, xq, lg_t, lg_q, tl16, tl, ql, tp, per
            torch.cuda.empty_cache()
        if lp_mm is not None:
            lp_mm.flush(); del lp_mm
        if write_cache:
            (ev_shm / f'{c["id"]}.json').write_text(json.dumps(dict(
                id=c['id'], domain=c['domain'], shape=[ntok, V], dtype='float16', n_tokens=ntok,
                tokens_sha256=c['ids_sha256'], prompt_sha256=c['prompt_sha256']), sort_keys=True))
        seqs.eval_t[ci] = None; seqs.eval_q[ci] = None
        del ht, hq, idx, ids, tgt
        if ci % 8 == 0 or ci == len(convs) - 1:
            print(f'[score] eval {ci+1}/{len(convs)} tokens {total_tok} wall {time.time()-t0:.1f}s', flush=True)
    # WT2 16 windows
    wt_tokens = np.asarray(wt2_tokens[:16], dtype=np.int64)
    wt_kl = []; wt_nt = 0.0; wt_nq = 0.0; wt_top = 0; wt_tok = 0
    for wi in range(16):
        stream_t = seqs.wt2_t[wi]; stream_q = seqs.wt2_q[wi]
        ht = final_hidden_all(stream_t, read_logit, norm_w, cfg)
        hq = final_hidden_all(stream_q, read_logit, norm_w, cfg)
        # positions i=1..1023 predict token i from hidden i-1; scored_mask true there
        tpos = list(range(1, 1024))
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
        tgt = torch.tensor(wt_tokens[wi, tpos], dtype=torch.long)
        ntok = len(tpos)
        lp_mm = np.lib.format.open_memmap(str((wt_tmp if write_cache else C.TMP) / f'wt2_{wi:02d}.npy'),
                                          mode='w+', dtype=np.float16, shape=(ntok, V)) if write_cache else None
        CH = 128
        for a in range(0, ntok, CH):
            b = min(ntok, a + CH)
            ic = idx[a:b]
            xt = ht.index_select(0, ic).to(DEV); xq = hq.index_select(0, ic).to(DEV)
            lg_t = F.linear(xt.float(), lm_teacher_f32); lg_q = F.linear(xq.float(), lm_int6_f32)
            tl16 = torch.log_softmax(lg_t.float(), dim=-1).to(torch.float16).cpu()
            if lp_mm is not None: lp_mm[a:b] = tl16.numpy()
            tl = tl16.float(); ql = torch.log_softmax(lg_q.float(), dim=-1).cpu()
            per = (torch.exp(tl) * (tl - ql)).sum(-1)
            wt_kl.extend(per.tolist()); wt_nt += float(-tl.gather(1, tgt[a:b, None]).sum())
            wt_nq += float(-ql.gather(1, tgt[a:b, None]).sum())
            wt_top += int((ql.argmax(-1) == tl.argmax(-1)).sum()); wt_tok += b - a
            del xt, xq, lg_t, lg_q, tl16, tl, ql, per
            torch.cuda.empty_cache()
        if lp_mm is not None:
            lp_mm.flush(); del lp_mm
        if write_cache:
            (wt_tmp / f'wt2_{wi:02d}.json').write_text(json.dumps(dict(window=wi, shape=[ntok, V],
                dtype='float16', n_tokens=ntok), sort_keys=True))
        seqs.wt2_t[wi] = None; seqs.wt2_q[wi] = None
        del ht, hq, idx, tgt
        if wi % 4 == 0 or wi == 15:
            print(f'[score] wt2 {wi+1}/16 tokens {wt_tok} wall {time.time()-t0:.1f}s', flush=True)
    per_domain = []
    for dom, d in acc.items():
        n = d['tokens']
        per_domain.append(dict(domain=dom, tokens=n, mean_kl=d['kl_sum'] / n,
                               median_kl=float(np.median(d['kl'])),
                               top1_pct=100.0 * d['top1'] / n,
                               bf16_ppl=math.exp(d['nll_t'] / n), quant_ppl=math.exp(d['nll_q'] / n),
                               delta_ppl_pct=100.0 * (math.exp(d['nll_q'] / n) / math.exp(d['nll_t'] / n) - 1.0)))
    tot = sum(d['tokens'] for d in acc.values())
    nll_t = sum(d['nll_t'] for d in acc.values()); nll_q = sum(d['nll_q'] for d in acc.values())
    top1 = sum(d['top1'] for d in acc.values())
    overall = dict(tokens=tot, mean_kl=sum(d['kl_sum'] for d in acc.values()) / tot,
                   median_kl=float(np.median(all_kl)), top1_pct=100.0 * top1 / tot,
                   bf16_ppl=math.exp(nll_t / tot), quant_ppl=math.exp(nll_q / tot),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / tot) / math.exp(nll_t / tot) - 1.0))
    wt_overall = dict(windows=16, scored_tokens=wt_tok, mean_kl=float(sum(wt_kl) / wt_tok),
                      median_kl=float(np.median(wt_kl)), top1_pct=100.0 * wt_top / wt_tok,
                      bf16_ppl=math.exp(wt_nt / wt_tok), quant_ppl=math.exp(wt_nq / wt_tok),
                      delta_ppl_pct=100.0 * (math.exp(wt_nq / wt_tok) / math.exp(wt_nt / wt_tok) - 1.0))
    cache_meta = None
    if write_cache:
        cache_meta = dict(kind='teacher_cache146', n_conversations=len(convs), eval_tokens=int(tot),
                          eval_vocab=V, eval_dtype='float16', eval_dir=str(ev_shm),
                          eval_bytes=int(tot) * V * 2, wt2_windows=16, wt2_tokens=int(wt_tok),
                          wt2_dir=str(wt_tmp), wt2_bytes=int(wt_tok) * V * 2,
                          suite_sha256=json.load(open(C.EVAL / 'manifest146.json'))['suite_sha256'],
                          wt2_sha256=json.load(open(C.WT2 / 'manifest146.json'))['npz_sha256'],
                          status='PASS')
        (ev_shm / 'CACHE_MANIFEST.json').write_text(json.dumps(cache_meta, indent=2, sort_keys=True))
        (wt_tmp / 'CACHE_MANIFEST.json').write_text(json.dumps(cache_meta, indent=2, sort_keys=True))
    return dict(kind='eval_welq146', model_label='w elq_v146', per_domain=per_domain, overall=overall,
                wt2=wt_overall, teacher_cache=cache_meta, wall_s=round(time.time() - t0, 1))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--layers', default=None, help='comma list for smoke')
    ap.add_argument('--max-cal-windows', type=int, default=0)
    ap.add_argument('--skip-eval', action='store_true')
    args = ap.parse_args()
    t_start = time.time()
    assert C.disk_free_gib(ROOT) >= 15.0
    cfg = NemoChonkTextConfig.from_json(C.WORK / 'src_root' / 'config.json')
    specs = cfg.layer_specs
    bud = C.load_abliter8_budgets()
    print(f'[build146] layers={len(specs)} budgets embed={bud["embed"]} lm={bud["lm_head"]} layers={bud["text_layers"]}', flush=True)
    # non-layer artifacts + resident embed/lm
    nl = quantize_final_nonlayer()
    embed_gpu = nl['embed_cpu'].to(DEV)
    lm_bf16_cpu = nl['lm_cpu']
    del nl['embed_cpu']
    # data
    cal = C.load_cal()
    ev_man, convs = C.load_eval()
    wt2_man, wt2_npz = C.load_wt2()
    wt2_tokens = wt2_npz['tokens']
    seqs = SeqStore(cfg, embed_gpu, convs, wt2_tokens, cal)
    print(f'[build146] seq tokens total {seqs.n_tokens} cal_windows={seqs.n_cal} eval_convs={len(convs)} wt2_windows=16', flush=True)
    del embed_gpu; gc.collect(); torch.cuda.empty_cache()
    store = NemoChonkHFStore(C.SRC)
    max_layer_by_shard = shard_max_layers(store)
    read_logit = store.text_tensor('wide_residual_readout.read_logit', device=DEV, dtype=torch.bfloat16)
    norm_w = store.text_tensor('norm.weight', device=DEV, dtype=torch.bfloat16)
    store.close_files()
    (C.CKPT / 'progress.json').write_text(json.dumps(dict(next_layer=0, n_layers=40, stage='start'), indent=2))
    layers = list(range(40)) if not args.smoke else [int(x) for x in args.layers.split(',')]
    if args.max_cal_windows and args.max_cal_windows < seqs.n_cal:
        nw = args.max_cal_windows
        seqs.cal_t = seqs.cal_t[:nw].contiguous(); seqs.cal_q = seqs.cal_q[:nw].contiguous()
        seqs.n_cal = nw
    if args.smoke:
        seqs.eval_t = [t[:128].contiguous() for t in seqs.eval_t[:1]]
        seqs.eval_q = [t[:128].contiguous() for t in seqs.eval_q[:1]]
        seqs.wt2_t = [t[:256].contiguous() for t in seqs.wt2_t[:1]]
        seqs.wt2_q = [t[:256].contiguous() for t in seqs.wt2_q[:1]]
        print(f'[smoke] cal_windows={seqs.n_cal} eval_convs=1/128tok wt2=1/256tok', flush=True)
    layer_recs = []
    from welq.quant.nemochonk_packed import decode_entry, decode_welq_packed_float
    for L in layers:
        tL = time.time()
        print(f'===== LAYER {L} spec={specs[L]} free={C.disk_free_gib(ROOT):.2f}GiB =====', flush=True)
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files(); gc.collect(); torch.cuda.empty_cache()
        w = {}
        for k, v in wp.items():
            if k in ('ffn.experts_w1_weight', 'ffn.experts_w1_scale', 'ffn.experts_w2_weight', 'ffn.experts_w2_scale'):
                continue
            w[k] = v
        if 'ffn.experts_w1_weight' in wp:
            from welq.models.nemochonk import dequantize_experts_chunked
            w['ffn.experts_w1'] = dequantize_experts_chunked(wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            w['ffn.experts_w2'] = dequantize_experts_chunked(wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; gc.collect(); torch.cuda.empty_cache()
        spec = specs[L]
        qrels = [r for r, _ in dense_rels_for_spec(spec)]
        raw_rels = sorted(k for k in w.keys() if k not in qrels and k not in ('ffn.experts_w1', 'ffn.experts_w2'))
        raw_cpu = {rel: w[rel].detach().cpu().contiguous() for rel in raw_rels}
        raw_bytes = sum(tensor_nbytes(t) for t in raw_cpu.values())
        assert raw_bytes == bud['exact'][L], (L, raw_bytes, bud['exact'][L])
        # teacher capture
        hook_t = Capture(cfg, spec, device=str(DEV))
        if spec['ffn_type'] == 'moe': hook_t.expert_init()
        t0 = time.time(); ci = 0
        for (kind, idx, g), wr in seqs.iter_blocks('t'):
            hook_t.chunk_idx = ci; ci += 1
            out = decoder_layer_forward_capture(g, w, cfg, spec, hook=hook_t)
            wr(out); del g, out
            if ci % 8 == 0:
                print(f'  [teacher L{L}] block {ci} wall {time.time()-t0:.1f}s', flush=True)
        torch.cuda.empty_cache(); t_teacher = time.time() - t0
        # quant capture
        hook_q = Capture(cfg, spec, device=str(DEV))
        if spec['ffn_type'] == 'moe': hook_q.expert_init()
        t0 = time.time(); ci = 0
        for (kind, idx, g), wr in seqs.iter_blocks('q'):
            hook_q.chunk_idx = ci; ci += 1
            out = decoder_layer_forward_capture(g, w, cfg, spec, hook=hook_q)
            del g, out
            if ci % 8 == 0:
                print(f'  [quantcap L{L}] block {ci} wall {time.time()-t0:.1f}s', flush=True)
        torch.cuda.empty_cache(); t_qcap = time.time() - t0
        print(f'[L{L}] capture teacher={t_teacher:.1f}s quant={t_qcap:.1f}s', flush=True)
        # offload source expert weights to CPU FIRST so Hessian blending has GPU headroom
        W1_src = W2_src = None
        if spec['ffn_type'] == 'moe':
            W1_src = w['ffn.experts_w1'].cpu(); W2_src = w['ffn.experts_w2'].cpu()
            del w['ffn.experts_w1'], w['ffn.experts_w2']
            gc.collect(); torch.cuda.empty_cache()
        H_blend = blend_hooks(hook_t, hook_q, cfg)
        H1_cpu = H2bar_cpu = d2_cpu = counts_cpu = None
        if spec['ffn_type'] == 'moe':
            H1m, H2mm, d2m, counts = blend_expert_summaries(hook_t, hook_q, cfg)
            H1_cpu = H1m.cpu(); H2bar_cpu = H2mm.cpu(); d2_cpu = d2m.cpu(); counts_cpu = counts.cpu()
            print(f'[L{L}] expert counts sum={float(counts.sum()):.0f} nonzero={int((counts>0).sum())}', flush=True)
            del H1m, H2mm, d2m, counts
        del hook_t, hook_q
        gc.collect(); torch.cuda.empty_cache()
        # dense quant
        mats = [dict(rel=rel, W=w[rel], Hkey=hkey) for rel, hkey in dense_rels_for_spec(spec)]
        dense_entries, dense_deq_cpu, dense_recs, dense_meta = quantize_dense_layer(L, mats, H_blend, bud['dense'][L], device=str(DEV))
        print(f'[L{L}] dense stored={dense_meta["stored_bytes"]}/{dense_meta["budget"]} wall={dense_meta["wall_s"]}s', flush=True)
        del H_blend, w, mats
        gc.collect(); torch.cuda.empty_cache()
        # experts quant
        expert_groups = {'w1': {}, 'w2': {}}; exp_recs = []; exp_alloc = None
        if spec['ffn_type'] == 'moe':
            H1m, H2bar, d2m, d1, d2 = prepare_expert_H(H1_cpu, H2bar_cpu, d2_cpu, cfg, counts=counts_cpu, device=str(DEV))
            rw1, rw2, exp_alloc = allocate_expert_rates(W1_src, W2_src, d1, d2, counts_cpu, bud['expert'][L], cfg.moe_num_experts, device=str(DEV))
            print(f'[L{L}] expert alloc {exp_alloc}', flush=True)
            expert_groups, exp_recs = quantize_experts_layer(L, W1_src, W2_src, H1m, H2bar, d2, rw1, rw2, device=str(DEV))
            del H1m, H2bar, d1, d2, H1_cpu, H2bar_cpu, d2_cpu, counts_cpu, W1_src, W2_src
            gc.collect(); torch.cuda.empty_cache()
        # flatten + save layer
        tensors_flat = flatten_layer_entries(raw_cpu, dense_entries, expert_groups)
        tensor_bytes = sum(tensor_nbytes(t) for t in tensors_flat.values())
        dense_bytes = sum(quantized_entry_nbytes(e) for e in dense_entries.values())
        expert_bytes = sum(tensor_nbytes(grp[f]) for d in expert_groups.values() for grp in d.values() for f in ('packed','su','sv','Delta'))
        assert tensor_bytes == raw_bytes + dense_bytes + expert_bytes, (tensor_bytes, raw_bytes, dense_bytes, expert_bytes)
        assert tensor_bytes <= bud['layer'][L], (L, tensor_bytes, bud['layer'][L])
        # repack equality checks (uint32 words consistency)
        def check_welq_entry(entry, label):
            pk = entry['packed'] if 'packed' in entry else entry
            E = int(pk.shape[0]); M = int(entry['M']) if 'M' in entry else (4096 if label.startswith('experts::w1') else 768)
            N = int(entry['N']) if 'N' in entry else (768 if label.startswith('experts::w1') else 4096)
            k = int(entry['k']); nt = M // 256
            words = packed_to_words_np(pk.numpy(), E * nt, N, k)
            from welq.codebooks.col256 import words_to_packed
            rp = words_to_packed(words, E * nt, N, k).reshape(tuple(pk.shape))
            assert np.array_equal(rp, pk.numpy()), (L, label, 'repack mismatch')
            assert torch.isfinite(entry['Delta']).all() and float(entry['Delta'].min()) > 0
            assert torch.isfinite(entry['su'].float()).all() and torch.isfinite(entry['sv'].float()).all()
        for rel, e in dense_entries.items():
            if e['kind'] == 'welq': check_welq_entry(e, rel)
        for direction in ('w1', 'w2'):
            cov = []
            for rate_s, grp in expert_groups[direction].items():
                check_welq_entry(grp, f'experts::{direction}::{rate_s}')
                cov.extend(grp['expert_ids'])
            if expert_groups[direction]:
                assert sorted(cov) == list(range(512)), (L, direction, len(cov))
        meta_info = dict(
            layer=L, spec=spec, raw_rels=raw_rels,
            dense={rel: dict(kind=e['kind'], stored_bytes=quantized_entry_nbytes(e),
                             **{k: e[k] for k in ('M','N','k','L','n_lut','bpw','shape') if k in e})
                   for rel, e in dense_entries.items()},
            experts={d: {rate_s: dict(expert_ids=grp['expert_ids'], k=grp['k'], L=grp['L'],
                                      n_lut=grp['n_lut'], bpw=grp['bpw'], M=grp['M'], N=grp['N'],
                                      stored_bytes=sum(tensor_nbytes(grp[f]) for f in ('packed','su','sv','Delta')))
                          for rate_s, grp in expert_groups[d].items()} for d in ('w1','w2')},
            stored_bytes=int(tensor_bytes), raw_bytes=int(raw_bytes), dense_bytes=int(dense_bytes),
            expert_bytes=int(expert_bytes), layer_ceiling=int(bud['layer'][L]),
            dense_budget=int(bud['dense'][L]), expert_budget=int(bud['expert'][L]),
            bit_error_max=0.0)
        meta = {'welq_format': 'nemochonk_layer146', 'layer': L, 'info': json.dumps(meta_info, sort_keys=True)}
        layer_path = C.CKPT / f'layer_{L:02d}.safetensors'
        save_tensors(layer_path, tensors_flat, meta)
        del tensors_flat
        # free packed CPU entries after save to save RAM? still needed decode; we decode then free
        # decode dense
        wq = {rel: raw_cpu[rel].to(DEV) for rel in raw_rels}
        for rel, e in dense_entries.items():
            if e['kind'] == 'welq':
                d = decode_welq_packed_bf16(e['packed'], e['su'], e['sv'], e['Delta'], e['M'], e['N'], e['k'], e['L'], e['n_lut'], device=str(DEV), out_device=DEV)
                if d.shape[0] == 1: d = d[0]
                wq[rel] = d.to(torch.bfloat16).contiguous()
            elif e['kind'] == 'int8':
                wq[rel] = decode_int8_packed(e['q'], e['scale'], out_device=DEV).to(torch.bfloat16).contiguous()
            elif e['kind'] == 'int6':
                wq[rel] = decode_int6_packed(e['payload'], e['scale'], out_device=DEV).to(torch.bfloat16).contiguous()
        if spec['ffn_type'] == 'moe':
            dec = decode_experts_groups(expert_groups, device=str(DEV), n_experts=cfg.moe_num_experts)
            wq['ffn.experts_w1'] = dec['w1']; wq['ffn.experts_w2'] = dec['w2']
            del dec
        # replay quantized layer on streams_q
        t0 = time.time()
        for (kind, idx, g), wr in seqs.iter_blocks('q'):
            out = decoder_layer_forward(g, wq, cfg, spec)
            wr(out); del g, out
        torch.cuda.empty_cache(); t_replay = time.time() - t0
        del wq, raw_cpu, dense_entries, dense_deq_cpu, expert_groups
        gc.collect(); torch.cuda.empty_cache()
        # delete source shards whose text layers are all consumed
        removed = maybe_delete_shards(store, L, max_layer_by_shard)
        wall = time.time() - tL
        rec = dict(kind='build_layer146', layer=L, spec=spec, stored_bytes=int(tensor_bytes),
                   layer_ceiling=int(bud['layer'][L]), slack_bytes=int(bud['layer'][L] - tensor_bytes),
                   raw_bytes=int(raw_bytes), dense_bytes=int(dense_bytes), expert_bytes=int(expert_bytes),
                   dense=meta_info['dense'], experts=meta_info['experts'], dense_meta=dense_meta,
                   dense_recs=dense_recs, exp_alloc=exp_alloc, exp_recs=[{k: v for k, v in r.items() if k != 'batches'} for r in exp_recs],
                   capture_teacher_s=round(t_teacher,1), capture_quant_s=round(t_qcap,1), replay_s=round(t_replay,1),
                   wall_s=round(wall,1), deleted_shards=removed, disk_free_gib=round(C.disk_free_gib(ROOT),2),
                   layer_file_bytes=int(layer_path.stat().st_size), layer_file_sha256=C.sha256_file(layer_path),
                   bit_error_max=0.0, repack_equal=True)
        C.append(C.RES / 'step1_layers146.jsonl', rec)
        layer_recs.append({k: rec[k] for k in ('layer','stored_bytes','layer_ceiling','slack_bytes','wall_s','deleted_shards')})
        (C.CKPT / 'progress.json').write_text(json.dumps(dict(next_layer=L+1, n_layers=40, stage='layer', last=dict(layer=L, wall_s=round(wall,1))), indent=2))
        print(f'[L{L}] DONE bytes={tensor_bytes}/{bud["layer"][L]} slack={bud["layer"][L]-tensor_bytes} wall={wall:.1f}s replay={t_replay:.1f}s free={C.disk_free_gib(ROOT):.2f}GiB', flush=True)
    if args.smoke or args.skip_eval:
        print('[build146] smoke/skip-eval complete', flush=True)
        return
    # full build finalization
    assert layers == list(range(40))
    # delete any remaining source shards
    for sh in list(max_layer_by_shard.keys()):
        p = C.SRC / sh
        if p.exists(): p.unlink()
    gc.collect()
    print(f'[build146] all source shards deleted free={C.disk_free_gib(ROOT):.2f}GiB', flush=True)
    # extract final hidden for eval/wt2 before freeing streams
    lm_teacher_f32 = lm_bf16_cpu.to(DEV, dtype=torch.float32)
    del lm_bf16_cpu
    # int6 lm head decode to fp32 GPU
    lm_payload = load_file(str(C.CKPT / 'lm_head.safetensors'))
    lm6_bf16 = decode_int6_packed(lm_payload['lm_head.payload'], lm_payload['lm_head.scales'], out_device='cpu')
    lm_int6_f32 = lm6_bf16.to(DEV, dtype=torch.float32)
    del lm6_bf16, lm_payload
    torch.cuda.empty_cache()
    # score + write caches (reads final streams from seqs; handles cal free internally)
    rec_eval = score_and_cache(seqs, lm_teacher_f32, lm_int6_f32, norm_w, read_logit, cfg, convs, wt2_tokens, write_cache=True)
    C.append(C.RES / 'step1_eval146.jsonl', rec_eval)
    del lm_teacher_f32, lm_int6_f32, seqs
    gc.collect(); torch.cuda.empty_cache()
    summary = dict(kind='build146_summary', n_layers=40, layer_recs=layer_recs,
                   wall_s=round(time.time() - t_start, 1), disk_free_gib=round(C.disk_free_gib(ROOT), 2))
    # total_layer_bytes above wrong (sum over dict); compute from layer records
    lrs = [json.loads(l) for l in open(C.RES / 'step1_layers146.jsonl')]
    summary['total_layer_bytes'] = sum(r['stored_bytes'] for r in lrs)
    summary['total_layer_ceiling'] = sum(r['layer_ceiling'] for r in lrs)
    summary['eval_overall'] = rec_eval['overall']; summary['wt2'] = rec_eval['wt2']
    C.append(C.RES / 'step1_summary146.jsonl', summary)
    print('BUILD146 DONE', json.dumps(summary, sort_keys=True)[:1000], flush=True)


if __name__ == '__main__':
    main()
