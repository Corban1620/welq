"""exp159 Step 3 evaluator: same-harness 11-domain + WT2 scoring against exact BF16 teacher.

Teacher target logprobs are recomputed exactly on the fly from cached exact BF16 final hidden
(work/teacher_hidden/eval_hidden.npy / wt2_hidden.npy) and exact BF16 lm_head (scratch <4GB).
Supports WELQ/v146 zero-pickle checkpoints and streaming EXL3 competitor snapshots.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, struct
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt159/scripts'),
                '/home/corba/.cache/torch_extensions/py314_rocm1020_hip71726434/exllamav3_ext']
import numpy as np
import torch
import torch.nn.functional as F
import common159 as C
from safetensors import safe_open
from safetensors.torch import load_file
from welq.models.nemochonk import (NemoChonkTextConfig, rms_norm, wide_read, wide_write,
                                   decoder_layer_forward, clamped_relu2)
from welq.quant.nemochonk_packed import (read_layer_file, decode_layer_state, decode_int6_packed,
                                         decode_int8_packed)

DEV = torch.device('cuda:0')


def load_teacher_head():
    p = C.TEACHER / 'lm_head_bf16.safetensors'
    from safetensors import safe_open as _so
    with _so(str(p), framework='pt', device='cpu') as f:
        t = f.get_tensor('lm_head.weight')
    return t.to(DEV, dtype=torch.float32).contiguous()


class EvalSeq:
    def __init__(self, cfg, embed_lookup, convs, wt2_tokens):
        H = cfg.hidden_size
        self.H = H
        self.eval_t = []
        for c in convs:
            ids = torch.tensor(c['ids'], dtype=torch.long)
            x = embed_lookup(ids)
            self.eval_t.append(x.unsqueeze(1).expand(len(c['ids']), 3, H).contiguous().cpu())
        self._ev_order = sorted(range(len(self.eval_t)), key=lambda i: (-self.eval_t[i].shape[0], i))
        self.wt2_t = []
        for wi in range(wt2_tokens.shape[0]):
            ids = torch.tensor(wt2_tokens[wi], dtype=torch.long)
            x = embed_lookup(ids)
            self.wt2_t.append(x.unsqueeze(1).expand(len(ids), 3, H).contiguous().cpu())
        torch.cuda.empty_cache()

    def iter_blocks(self):
        ev = self.eval_t
        for gi in range(0, len(self._ev_order), 8):
            idxs = self._ev_order[gi:gi + 8]
            lens = [int(ev[i].shape[0]) for i in idxs]; Tmax = max(lens); B = len(idxs)
            buf = torch.zeros((B, Tmax, 3, self.H), dtype=torch.bfloat16)
            for j, i in enumerate(idxs): buf[j, :lens[j]] = ev[i]
            g = buf.to(DEV)
            def wr(new, idxs=idxs, lens=lens, arr=ev):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j, i in enumerate(idxs): arr[i] = nc[j, :lens[j]].contiguous()
            yield ('eval', gi, g), wr
        wt = self.wt2_t
        for a in range(0, len(wt), 4):
            b = min(len(wt), a + 4)
            buf = torch.stack(wt[a:b], dim=0).to(DEV)
            def wr(new, a=a, b=b, arr=wt):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j in range(b - a): arr[a + j] = nc[j]
            yield ('wt2', a, buf), wr


def make_embed_lookup_welq(ckpt, needed_ids):
    emb = load_file(str(Path(ckpt) / 'embed_tokens.safetensors'))['embed_tokens.weight']
    u = torch.unique(torch.tensor(sorted(needed_ids), dtype=torch.long))
    tab = emb.index_select(0, u).to(DEV, dtype=torch.bfloat16).contiguous()
    pos = {int(v): i for i, v in enumerate(u.tolist())}
    def lookup(ids):
        idx = torch.tensor([pos[int(x)] for x in ids.tolist()], dtype=torch.long, device=DEV)
        return torch.index_select(tab, 0, idx).to(torch.bfloat16)
    return lookup


def make_embed_lookup_exl3(emb_table_gpu, needed_ids, pos_map):
    def lookup(ids):
        idx = torch.tensor([pos_map[int(x)] for x in ids.tolist()], dtype=torch.long, device=DEV)
        return torch.index_select(emb_table_gpu, 0, idx).to(torch.bfloat16)
    return lookup


def read_exl3_tensor(dirp, shard, key, dtype=None):
    with safe_open(str(Path(dirp) / shard), framework='pt', device='cpu') as f:
        t = f.get_tensor(key)
    if dtype is not None: t = t.to(dtype)
    return t


def decode_exl3_matrix(trellis, suh, svh, K, device=DEV):
    in_f = int(trellis.shape[0]) * 16; out_f = int(trellis.shape[1]) * 16
    tr = trellis.to(device, non_blocking=False).contiguous()
    su = suh.to(device=device, dtype=torch.float16).contiguous()
    sv = svh.to(device=device, dtype=torch.float16).contiguous()
    unp = torch.empty((in_f, out_f), dtype=torch.float16, device=device)
    import exllamav3_ext as exl3_ext
    exl3_ext.reconstruct_had_slice(unp, tr, su, sv, float(K), False, True, 0)
    w = unp.T.contiguous().to(torch.bfloat16)
    del tr, su, sv, unp
    return w


def load_layer_exl3(L, keys_by_layer, cfg, dirp, device=DEV):
    keys = keys_by_layer[L]
    by_shard = {}
    for k, sh in keys:
        by_shard.setdefault(sh, []).append(k)
    data = {}
    for sh, ks in by_shard.items():
        with safe_open(str(Path(dirp) / sh), framework='pt', device='cpu') as f:
            present = set(f.keys())
            for k in ks:
                if k in present:
                    data[k] = f.get_tensor(k)
    w = {}
    prefix = f'model.language_model.layers.{L}.'
    bases = {}
    for k in data:
        if k.endswith('.trellis'):
            bases[k[:-len('.trellis')]] = True
    for k, t in data.items():
        if any(k.endswith(x) for x in ('.trellis', '.suh', '.svh', '.mul1')):
            continue
        local = k[len(prefix):]
        if local == 'mixer.conv1d.weight':
            tc = t.squeeze(1) if t.dim() == 3 else t
            assert tc.shape[0] == 16896, tc.shape
            w['mixer.q_conv1d'] = tc[:3072].to(device=device, dtype=torch.bfloat16).contiguous()
            w['mixer.k_conv1d'] = tc[3072:3072 + 9216].to(device=device, dtype=torch.bfloat16).contiguous()
            w['mixer.v_conv1d'] = tc[3072 + 9216:].to(device=device, dtype=torch.bfloat16).contiguous()
        else:
            if local == 'ffn.router_biases':
                w[local] = t.to(device=device, dtype=torch.float32).contiguous()
            elif local == 'mixer.o_norm.weight':
                w['mixer.o_norm'] = t.to(device=device, dtype=torch.bfloat16).contiguous()
            else:
                w[local] = t.to(device=device, dtype=torch.bfloat16).contiguous()
    W1 = W2 = None
    is_moe = cfg.layer_specs[L]['ffn_type'] == 'moe'
    if is_moe:
        W1 = torch.empty((cfg.moe_num_experts, cfg.moe_expert_hidden_dim, cfg.moe_expert_latent_dim),
                         dtype=torch.bfloat16, device=device)
        W2 = torch.empty((cfg.moe_num_experts, cfg.moe_expert_latent_dim, cfg.moe_expert_hidden_dim),
                         dtype=torch.bfloat16, device=device)
    for base in bases:
        suf = base[len(prefix):]
        tr = data[base + '.trellis']; su = data[base + '.suh']; sv = data[base + '.svh']
        K = tr.shape[-1] / 16.0
        if '.ffn.experts.' in ('.' + suf):
            parts = suf.split('.')
            eid = int(parts[2]); which = parts[3]
            W = decode_exl3_matrix(tr, su, sv, K, device=device)
            if which == 'w1':
                assert tuple(W.shape) == (4096, 768), (suf, W.shape)
                W1[eid].copy_(W)
            else:
                assert tuple(W.shape) == (768, 4096), (suf, W.shape)
                W2[eid].copy_(W)
            del W
        else:
            local = suf + '.weight'
            w[local] = decode_exl3_matrix(tr, su, sv, K, device=device)
        del data[base + '.trellis'], data[base + '.suh'], data[base + '.svh']
    if is_moe:
        w['ffn.experts_w1'] = W1; w['ffn.experts_w2'] = W2
    del data
    torch.cuda.empty_cache()
    return w


def add_stat(acc, dom, kl_list, nll_t, nll_q, top1, n):
    d = acc.setdefault(dom, dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl=[]))
    d['tokens'] += n; d['kl_sum'] += float(sum(kl_list)); d['nll_t'] += float(nll_t)
    d['nll_q'] += float(nll_q); d['top1'] += int(top1); d['kl'].extend(kl_list)


@torch.no_grad()
def score_sequences(seqs, convs, wt2_tokens, cfg, read_logit, norm_w, lm_q_f32, lm_t_f32, t_student_pre=None):
    """Score eval convs + wt2 windows against exact cached teacher hidden; returns full record."""
    tc_man = json.load(open(C.TEACHER / 'manifest159.json'))
    ev_h = np.load(C.TEACHER / 'eval_hidden.npy', mmap_mode='r')
    wt_h = np.load(C.TEACHER / 'wt2_hidden.npy', mmap_mode='r')
    ev_off = {o['id']: int(o['offset']) for o in tc_man['eval_offsets']}
    V = C.VOCAB
    acc = {}; all_kl = []
    diag = {}
    tok = C.load_tok(C.SRC_ROOT)
    TOPN = 20
    t0 = time.time()

    def final_hidden(stream):
        T = stream.shape[0]; outs = []
        for a in range(0, T, 2048):
            x = stream[a:a + 2048].unsqueeze(0).to(DEV)
            h = rms_norm(wide_read(x, read_logit), norm_w, cfg.rms_norm_eps)
            outs.append(h[0].to('cpu', dtype=torch.bfloat16))
        return torch.cat(outs, 0).contiguous()

    def score_positions(xq_all, idx, tgt, tl_hidden_np, dom, label_offset=0):
        ntok = int(idx.numel())
        CH = 128; t0 = time.time()
        for a in range(0, ntok, CH):
            b = min(ntok, a + CH)
            ic = idx[a:b]
            xq = xq_all.index_select(0, ic).to(DEV).float()
            th = tl_hidden_np[a:b]
            if isinstance(th, np.ndarray):
                tb = torch.from_numpy(np.ascontiguousarray(th).view(np.int16)).view(torch.bfloat16)
            else:
                tb = th
            xt = tb.to(DEV).float()
            lg_t = F.linear(xt, lm_t_f32).float()
            lg_q = F.linear(xq, lm_q_f32).float()
            tl = torch.log_softmax(lg_t, dim=-1)
            ql = torch.log_softmax(lg_q, dim=-1)
            per = (tl.exp() * (tl - ql)).sum(-1)
            tg = tgt[a:b].to(DEV)
            nll_t = float(-tl.gather(1, tg[:, None]).sum().item())
            nll_q = float(-ql.gather(1, tg[:, None]).sum().item())
            top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum().item())
            klv = per.tolist()
            add_stat(acc, dom, klv, nll_t, nll_q, top1, b - a)
            if dom != 'WT2': all_kl.extend(klv)
            del xq, xt, lg_t, lg_q, tl, ql, per
            if (a // CH) % 8 == 0:
                print(f'[eval159:{dom}] pos {min(b,ntok)}/{ntok} wall={time.time()-t0:.1f}s', flush=True)
            torch.cuda.empty_cache()

    # eval conversations
    for ci, c in enumerate(convs):
        h = final_hidden(seqs.eval_t[ci])
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
        ids = torch.tensor(c['ids'], dtype=torch.long)
        tgt = ids.index_select(0, torch.tensor(tpos, dtype=torch.long))
        off = ev_off[c['id']]
        th = ev_h[off:off + len(tpos)]
        # convert uint16 view per chunk inside score_positions
        def _sub(a, b, th=th):
            return th[a:b]
        # score in chunks while passing memmap slice (np.memmap)
        ntok = len(tpos); CH = 128
        for a in range(0, ntok, CH):
            b = min(ntok, a + CH)
            ic = idx[a:b]
            xq = h.index_select(0, ic).to(DEV).float()
            tb = torch.from_numpy(np.ascontiguousarray(th[a:b]).view(np.int16)).view(torch.bfloat16)
            xt = tb.to(DEV).float()
            lg_t = F.linear(xt, lm_t_f32).float(); lg_q = F.linear(xq, lm_q_f32).float()
            tl = torch.log_softmax(lg_t, dim=-1); ql = torch.log_softmax(lg_q, dim=-1)
            per = (tl.exp() * (tl - ql)).sum(-1)
            tg = tgt[a:b].to(DEV)
            klv = per.tolist()
            nllv = (-tl.gather(1, tg[:, None]).squeeze(1)).tolist()
            t1v = tl.argmax(-1).tolist(); q1v = ql.argmax(-1).tolist()
            tgv = tg.tolist(); tpos_list = c['tpos']
            for j in range(b - a):
                tid = int(tgv[j])
                diag.setdefault(c['domain'], []).append(dict(
                    row_id=c['id'], pos=int(tpos_list[a + j]), token_id=tid,
                    token_str=tok.decode([tid], skip_special_tokens=False),
                    teacher_nll=float(nllv[j]), kl=float(klv[j]),
                    teacher_top1=int(t1v[j]), student_top1=int(q1v[j])))
            add_stat(acc, c['domain'], klv,
                     float(-tl.gather(1, tg[:, None]).sum().item()),
                     float(-ql.gather(1, tg[:, None]).sum().item()),
                     int((ql.argmax(-1) == tl.argmax(-1)).sum().item()), b - a)
            all_kl.extend(klv)
            del xq, xt, lg_t, lg_q, tl, ql, per, tg, nllv, t1v, q1v
            torch.cuda.empty_cache()
        del h
        if ci % 4 == 0 or ci == len(convs) - 1:
            print(f'[eval159] conv {ci+1}/{len(convs)} {c["id"]} {c["domain"]} wall={time.time()-t0:.1f}s', flush=True)
    # wt2 32 windows
    t0 = time.time()
    for wi in range(wt2_tokens.shape[0]):
        h = final_hidden(seqs.wt2_t[wi])
        T = C.WINDOW_LEN - 1
        th = wt_h[wi * T:(wi + 1) * T]
        tgt = torch.tensor(wt2_tokens[wi, 1:].tolist(), dtype=torch.long)
        CH = 128
        for a in range(0, T, CH):
            b = min(T, a + CH)
            ic = torch.arange(a, b, dtype=torch.long)
            xq = h.index_select(0, ic).to(DEV).float()
            tb = torch.from_numpy(np.ascontiguousarray(th[a:b]).view(np.int16)).view(torch.bfloat16)
            xt = tb.to(DEV).float()
            lg_t = F.linear(xt, lm_t_f32).float(); lg_q = F.linear(xq, lm_q_f32).float()
            tl = torch.log_softmax(lg_t, dim=-1); ql = torch.log_softmax(lg_q, dim=-1)
            per = (tl.exp() * (tl - ql)).sum(-1)
            tg = tgt[a:b].to(DEV)
            add_stat(acc, 'WT2', per.tolist(),
                     float(-tl.gather(1, tg[:, None]).sum().item()),
                     float(-ql.gather(1, tg[:, None]).sum().item()),
                     int((ql.argmax(-1) == tl.argmax(-1)).sum().item()), b - a)
            del xq, xt, lg_t, lg_q, tl, ql, per
            torch.cuda.empty_cache()
        del h
        if wi % 4 == 3 or wi == wt2_tokens.shape[0] - 1:
            print(f'[eval159] wt2 {wi+1}/{wt2_tokens.shape[0]} wall={time.time()-t0:.1f}s', flush=True)
    per_domain = []
    for dom in sorted(acc):
        if dom == 'WT2': continue
        d = acc[dom]; n = d['tokens']
        per_domain.append(dict(domain=dom, tokens=n, mean_kl=d['kl_sum'] / n,
                               median_kl=float(np.median(d['kl'])),
                               p90_kl=float(np.percentile(d['kl'], 90)),
                               top1_pct=100.0 * d['top1'] / n,
                               bf16_ppl=math.exp(d['nll_t'] / n),
                               quant_ppl=math.exp(d['nll_q'] / n),
                               delta_ppl_pct=100.0 * (math.exp(d['nll_q'] / n) / math.exp(d['nll_t'] / n) - 1.0)))
    ev_doms = [d for dom, d in acc.items() if dom != 'WT2']
    tot = sum(d['tokens'] for d in ev_doms)
    nll_t = sum(d['nll_t'] for d in ev_doms); nll_q = sum(d['nll_q'] for d in ev_doms)
    top1 = sum(d['top1'] for d in ev_doms)
    overall = dict(tokens=tot, mean_kl=sum(d['kl_sum'] for d in ev_doms) / tot,
                   median_kl=float(np.median(all_kl)),
                   p90_kl=float(np.percentile(all_kl, 90)),
                   top1_pct=100.0 * top1 / tot,
                   bf16_ppl=math.exp(nll_t / tot), quant_ppl=math.exp(nll_q / tot),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / tot) / math.exp(nll_t / tot) - 1.0))
    wd = acc['WT2']; wn = wd['tokens']
    wt2 = dict(tokens=wn, mean_kl=wd['kl_sum'] / wn,
               median_kl=float(np.median(wd['kl'])), p90_kl=float(np.percentile(wd['kl'], 90)),
               top1_pct=100.0 * wd['top1'] / wn,
               bf16_ppl=math.exp(wd['nll_t'] / wn), quant_ppl=math.exp(wd['nll_q'] / wn),
               delta_ppl_pct=100.0 * (math.exp(wd['nll_q'] / wn) / math.exp(wd['nll_t'] / wn) - 1.0))
    top_kl_by_domain = {}
    for dom, entries in diag.items():
        entries.sort(key=lambda x: (-x['kl'], -x['teacher_nll']))
        top_kl_by_domain[dom] = entries[:TOPN]
    return per_domain, overall, wt2, top_kl_by_domain


def load_teacher_scores_head():
    return load_teacher_head()


@torch.no_grad()
def eval_welq(path, label, kind, out_path):
    t_all = time.time()
    ckpt = Path(path)
    cfg = NemoChonkTextConfig.from_json(ckpt / 'config.json')
    specs = cfg.layer_specs
    ev_man, convs = C.load_eval(); wt2_man, wt2_npz = C.load_wt2()
    wt2_tokens = wt2_npz['tokens']
    needed = set()
    for c in convs: needed.update(int(x) for x in c['ids'])
    needed.update(int(x) for x in wt2_tokens.reshape(-1).tolist())
    lookup = make_embed_lookup_welq(ckpt, needed)
    seqs = EvalSeq(cfg, lookup, convs, wt2_tokens)
    print(f'[eval159:{label}] eval seqs ready n_tokens={sum(x.shape[0] for x in seqs.eval_t)+sum(x.shape[0] for x in seqs.wt2_t)} '
          f'convs={len(convs)} wt2={len(seqs.wt2_t)}', flush=True)
    for L in range(C.N_LAYERS):
        tl = time.time()
        raw, dense, exp, info = read_layer_file(ckpt / f'layer_{L:02d}.safetensors')
        w = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=True)
        spec = specs[L]
        for (kind_b, idx, g), wr in seqs.iter_blocks():
            out = decoder_layer_forward(g, w, cfg, spec)
            wr(out); del g, out
        del w, raw, dense, exp, info
        gc.collect(); torch.cuda.empty_cache()
        if (L + 1) % 4 == 0 or L == 39:
            print(f'[eval159:{label}] L{L:02d} wall={time.time()-tl:.1f}s total={time.time()-t_all:.1f}s', flush=True)
    fin = load_file(str(ckpt / 'final.safetensors'))
    read_logit = fin['wide_residual_readout.read_logit'].to(DEV, dtype=torch.bfloat16)
    norm_w = fin['norm.weight'].to(DEV, dtype=torch.bfloat16)
    lm = load_file(str(ckpt / 'lm_head.safetensors'))
    if 'lm_head.weight' in lm:
        lm_q = decode_int8_packed(lm['lm_head.weight'], lm['lm_head.scales'], out_device='cpu')
    else:
        lm_q = decode_int6_packed(lm['lm_head.payload'], lm['lm_head.scales'], out_device='cpu')
    lm_q_f32 = lm_q.to(DEV, dtype=torch.float32); del lm_q, lm
    lm_t_f32 = load_teacher_scores_head()
    per_dom, overall, wt2, top_kl_by_domain = score_sequences(seqs, convs, wt2_tokens, cfg, read_logit, norm_w, lm_q_f32, lm_t_f32)
    # exact checkpoint tensor bytes from welq_config
    wcfg = json.load(open(ckpt / 'welq_config.json'))
    bytes_text = int(wcfg['total_text_bytes'])
    rec = dict(kind='eval_model159', model_label=label, model_kind=kind, checkpoint=str(ckpt),
               checkpoint_text_bytes=bytes_text,
               checkpoint_text_ceiling=int(C.CEIL.get(kind, 0)) if kind in C.CEIL else None,
               eval_assistant_tokens=int(overall['tokens']), wt2_tokens=int(wt2['tokens']),
               per_domain=per_dom, overall=overall, wt2=wt2,
               top_kl_by_domain=top_kl_by_domain,
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wt2_man['npz_sha256'],
               teacher_hidden_manifest_sha256=C.sha256_file(C.TEACHER / 'manifest159.json'),
               wall_s=round(time.time() - t_all, 1))
    C.append(Path(out_path), rec)
    print(f'[eval159:{label}] DONE overall={json.dumps(overall, sort_keys=True)} wt2={json.dumps(wt2, sort_keys=True)}', flush=True)
    del seqs, lm_q_f32, lm_t_f32, read_logit, norm_w
    gc.collect(); torch.cuda.empty_cache()
    return rec


@torch.no_grad()
def eval_exl3(dirp, label, tag, out_path):
    t_all = time.time()
    dirp = Path(dirp)
    cfg = NemoChonkTextConfig.from_json(dirp / 'config.json')
    specs = cfg.layer_specs
    idx = json.load(open(dirp / 'model.safetensors.index.json'))
    wm = idx['weight_map']
    by_layer = {}; other = {}
    pfx = 'model.language_model.layers.'
    for k, sh in wm.items():
        if k.startswith(pfx):
            try: L = int(k[len(pfx):].split('.')[0])
            except Exception: continue
            by_layer.setdefault(L, []).append((k, sh))
        else:
            other.setdefault(k, []).append(sh)
    # exclude vision/mtp keys
    other = {k: v[0] for k, v in other.items() if not (k.startswith('mtp') or k.startswith('model.vision') or k.startswith('model.multi_modal'))}
    ev_man, convs = C.load_eval(); wt2_man, wt2_npz = C.load_wt2()
    wt2_tokens = wt2_npz['tokens']
    needed = set()
    for c in convs: needed.update(int(x) for x in c['ids'])
    needed.update(int(x) for x in wt2_tokens.reshape(-1).tolist())
    needed_sorted = sorted(needed)
    u = torch.tensor(needed_sorted, dtype=torch.long)
    pos_map = {int(v): i for i, v in enumerate(needed_sorted)}
    quant_embed = ('model.language_model.embed_tokens.trellis' in other)
    if quant_embed:
        sys.path.insert(0, str(Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/Strata-EXL3-fork/tools')))
        from exl3.reconstruct import dequant_embedding_rows
        tr_sh = other['model.language_model.embed_tokens.trellis']
        sg_sh = other['model.language_model.embed_tokens.signs']
        with safe_open(str(dirp / tr_sh), framework='pt', device='cpu') as f:
            tr = f.get_tensor('model.language_model.embed_tokens.trellis')
        with safe_open(str(dirp / sg_sh), framework='pt', device='cpu') as f:
            sg = f.get_tensor('model.language_model.embed_tokens.signs')
        # decode only unique rows (numpy path); pass raw uint16 bit patterns for I16 trellis / F16 signs
        tr_sel = tr[u.numpy()].contiguous()
        if tr_sel.dtype != torch.int16:
            tr_sel = tr_sel.view(torch.int16)
        sg_i16 = sg.contiguous()
        if sg_i16.dtype != torch.int16:
            sg_i16 = sg_i16.view(torch.int16)
        tr_np = tr_sel.numpy().view(np.uint16)
        sg_np = sg_i16.numpy().view(np.uint16)
        emb_u = dequant_embedding_rows(tr_np, sg_np, K=6, group_dim=256, hidden_size=3072)
        emb_tab = torch.from_numpy(emb_u).to(DEV, dtype=torch.bfloat16).contiguous()
        del tr, sg, tr_sel, sg_i16, tr_np, sg_np, emb_u
    else:
        k_embed = 'model.language_model.embed_tokens.weight'
        sh = other[k_embed]
        with safe_open(str(dirp / sh), framework='pt', device='cpu') as f:
            emb_all = f.get_tensor(k_embed)
        emb_tab = emb_all.index_select(0, u).to(DEV, dtype=torch.bfloat16).contiguous()
        del emb_all
    lookup = make_embed_lookup_exl3(emb_tab, needed, pos_map)
    seqs = EvalSeq(cfg, lookup, convs, wt2_tokens)
    del emb_tab; torch.cuda.empty_cache()
    def load_other(k, dtype=torch.bfloat16):
        sh = other[k]
        with safe_open(str(dirp / sh), framework='pt', device='cpu') as f:
            t = f.get_tensor(k)
        return t.to(DEV, dtype=dtype).contiguous()
    read_logit = load_other('model.language_model.wide_residual_readout.read_logit', torch.bfloat16)
    norm_w = load_other('model.language_model.norm.weight', torch.bfloat16)
    print(f'[eval159:{label}] exl3 eval start convs={len(convs)} wt2={len(seqs.wt2_t)}', flush=True)
    for L in range(C.N_LAYERS):
        tl = time.time()
        w = load_layer_exl3(L, by_layer, cfg, dirp)
        spec = specs[L]
        for (kind_b, idx_b, g), wr in seqs.iter_blocks():
            out = decoder_layer_forward(g, w, cfg, spec)
            wr(out); del g, out
        del w; gc.collect(); torch.cuda.empty_cache()
        if (L + 1) % 4 == 0 or L == 39:
            print(f'[eval159:{label}] L{L:02d} wall={time.time()-tl:.1f}s total={time.time()-t_all:.1f}s', flush=True)
    # lm_head EXL3 decode
    with safe_open(str(dirp / other['lm_head.trellis']), framework='pt', device='cpu') as f:
        tr = f.get_tensor('lm_head.trellis')
    with safe_open(str(dirp / other['lm_head.suh']), framework='pt', device='cpu') as f:
        su = f.get_tensor('lm_head.suh')
    with safe_open(str(dirp / other['lm_head.svh']), framework='pt', device='cpu') as f:
        sv = f.get_tensor('lm_head.svh')
    ht = int(tr.shape[0]) * 16; vt = int(tr.shape[1]) * 16
    assert (ht, vt) == (3072, 262144), (ht, vt)
    import exllamav3_ext as exl3_ext
    unp = torch.empty((ht, vt), dtype=torch.float16, device=DEV)
    exl3_ext.reconstruct_had_slice(unp, tr.to(DEV), su.to(DEV, torch.float16), sv.to(DEV, torch.float16),
                                   float(tr.shape[-1] / 16.0), False, True, 0)
    lm_q = unp.T.contiguous().to(torch.bfloat16)
    lm_q_f32 = lm_q.to(DEV, dtype=torch.float32).contiguous()
    del unp, lm_q, tr, su, sv; torch.cuda.empty_cache()
    lm_t_f32 = load_teacher_scores_head()
    per_dom, overall, wt2, top_kl_by_domain = score_sequences(seqs, convs, wt2_tokens, cfg, read_logit, norm_w, lm_q_f32, lm_t_f32)
    # exact competitor text bytes from actual safetensors headers (keys model.language_model.* + lm_head.*)
    tot = 0
    for shard in sorted(dirp.glob('model-*.safetensors')):
        with open(shard, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            hdr = json.loads(fh.read(n).decode('utf-8'))
        for k, v in hdr.items():
            if k == '__metadata__':
                continue
            if k.startswith('lm_head') or k.startswith('model.language_model'):
                if 'vision' in k.lower() or 'multi_modal' in k.lower():
                    continue
                tot += int(v['data_offsets'][1]) - int(v['data_offsets'][0])
    bytes_text = int(tot)
    # cross-check against exp156 metadata-only text ceiling if available
    try:
        for line in open(ROOT / 'exp_opt/exp_opt156/results/step0_ceilings156.jsonl'):
            rr = json.loads(line)
            if rr.get('kind') == 'meta_competitor' and rr.get('tag') == tag:
                if bytes_text != int(rr['text_excl_vision_mtp_bytes']):
                    raise RuntimeError(f'competitor text bytes mismatch {tag}: scan {bytes_text} != meta {rr["text_excl_vision_mtp_bytes"]}')
                break
    except FileNotFoundError:
        pass
    rec = dict(kind='eval_model159', model_label=label, model_kind=tag, checkpoint=str(dirp),
               checkpoint_text_bytes=bytes_text, checkpoint_text_ceiling=None,
               eval_assistant_tokens=int(overall['tokens']), wt2_tokens=int(wt2['tokens']),
               per_domain=per_dom, overall=overall, wt2=wt2,
               top_kl_by_domain=top_kl_by_domain,
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wt2_man['npz_sha256'],
               teacher_hidden_manifest_sha256=C.sha256_file(C.TEACHER / 'manifest159.json'),
               wall_s=round(time.time() - t_all, 1))
    C.append(Path(out_path), rec)
    print(f'[eval159:{label}] DONE overall={json.dumps(overall, sort_keys=True)} wt2={json.dumps(wt2, sort_keys=True)}', flush=True)
    del seqs, lm_q_f32, lm_t_f32, read_logit, norm_w
    gc.collect(); torch.cuda.empty_cache()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', choices=['welq', 'v146', 'exl3'], required=True)
    ap.add_argument('--path', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = args.out or str(C.RES / 'step3_eval159.jsonl')
    if args.kind == 'exl3':
        eval_exl3(args.path, args.label, args.tag or args.label, out)
    else:
        eval_welq(args.path, args.label, args.kind, out)


if __name__ == '__main__':
    main()
