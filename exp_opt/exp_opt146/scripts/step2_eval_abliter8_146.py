"""exp146 Step 2: streaming EXL3-dequant evaluation of abliter8 2.18bpw against cached teacher."""
from __future__ import annotations
import os, sys, json, time, gc, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts'),
                '/home/corba/.cache/torch_extensions/py314_rocm1020_hip71726434/exllamav3_ext']
import numpy as np, torch
import torch.nn.functional as F
import common146 as C
import exllamav3_ext as exl3_ext
from safetensors import safe_open
from welq.models.nemochonk import (NemoChonkTextConfig, rms_norm, wide_read, wide_write,
                                   decoder_layer_forward, clamped_relu2)

DEV = torch.device('cuda:0')
AB_PREFIX = 'model.language_model.layers.'


def load_all_ab_keys():
    idx = json.load(open(C.AB_SHARDS / 'model.safetensors.index.json'))
    wm = idx['weight_map']
    by_layer = {}
    other = {}
    for k, sh in wm.items():
        if k.startswith(AB_PREFIX):
            try: L = int(k[len(AB_PREFIX):].split('.')[0])
            except Exception: continue
            by_layer.setdefault(L, []).append((k, sh))
        else:
            other.setdefault(k, sh)
    return by_layer, other


@torch.no_grad()
def decode_exl3_matrix(trellis, suh, svh, K, device=DEV):
    """Return BF16 PyTorch Linear weight [out,in] from EXL3 trellis."""
    in_f = int(trellis.shape[0]) * 16; out_f = int(trellis.shape[1]) * 16
    tr = trellis.to(device, non_blocking=False).contiguous()
    su = suh.to(device=device, dtype=torch.float16).contiguous()
    sv = svh.to(device=device, dtype=torch.float16).contiguous()
    unp = torch.empty((in_f, out_f), dtype=torch.float16, device=device)
    exl3_ext.reconstruct_had_slice(unp, tr, su, sv, float(K), False, True, 0)
    w = unp.T.contiguous().to(torch.bfloat16)
    del tr, su, sv, unp
    return w


@torch.no_grad()
def load_layer_abliter8(L, keys_by_layer, cfg, device=DEV):
    keys = keys_by_layer[L]
    by_shard = {}
    for k, sh in keys:
        by_shard.setdefault(sh, []).append(k)
    # collect tensors needed per shard with handles closed after use
    data = {}
    for sh, ks in by_shard.items():
        with safe_open(str(C.AB_SHARDS / sh), framework='pt', device='cpu') as f:
            present = set(f.keys())
            for k in ks:
                if k in present:
                    data[k] = f.get_tensor(k)
    w = {}
    prefix = f'{AB_PREFIX}{L}.'
    # group trellis modules
    bases = {}
    for k in data:
        if k.endswith('.trellis'):
            bases[k[:-len('.trellis')]] = True
    # exact tensors
    for k, t in data.items():
        if any(k.endswith(x) for x in ('.trellis', '.suh', '.svh', '.mul1')):
            continue
        local = k[len(prefix):]
        if local == 'mixer.conv1d.weight':
            tc = t.squeeze(1) if t.dim() == 3 else t  # [16896,4]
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
    # decode quantized modules
    W1 = W2 = None
    is_moe = cfg.layer_specs[L]['ffn_type'] == 'moe'
    if is_moe:
        W1 = torch.empty((cfg.moe_num_experts, cfg.moe_expert_hidden_dim, cfg.moe_expert_latent_dim), dtype=torch.bfloat16, device=device)
        W2 = torch.empty((cfg.moe_num_experts, cfg.moe_expert_latent_dim, cfg.moe_expert_hidden_dim), dtype=torch.bfloat16, device=device)
    for base in bases:
        suf = base[len(prefix):]
        tr = data[base + '.trellis']
        su = data[base + '.suh']; sv = data[base + '.svh']
        K = tr.shape[-1] / 16.0
        if '.ffn.experts.' in ('.' + suf):
            # suf like ffn.experts.12.w1
            parts = suf.split('.')
            eid = int(parts[2]); which = parts[3]
            in_f = int(tr.shape[0]) * 16; out_f = int(tr.shape[1]) * 16
            unp = torch.empty((in_f, out_f), dtype=torch.float16, device=device)
            exl3_ext.reconstruct_had_slice(unp, tr.to(device), su.to(device, torch.float16), sv.to(device, torch.float16), float(K), False, True, 0)
            if which == 'w1':
                assert (out_f, in_f) == (4096, 768), (suf, tr.shape)
                W1[eid].copy_(unp.T)
            else:
                assert (out_f, in_f) == (768, 4096), (suf, tr.shape)
                W2[eid].copy_(unp.T)
            del unp
        else:
            local = suf + '.weight'
            w[local] = decode_exl3_matrix(tr, su, sv, K, device=device)
        del data[base + '.trellis'], data[base + '.suh'], data[base + '.svh']
    if is_moe:
        w['ffn.experts_w1'] = W1; w['ffn.experts_w2'] = W2
    del data
    torch.cuda.empty_cache()
    return w


@torch.no_grad()
def load_tensor_other(other_map, key, dtype=torch.bfloat16, device=DEV):
    sh = other_map[key]
    with safe_open(str(C.AB_SHARDS / sh), framework='pt', device='cpu') as f:
        t = f.get_tensor(key)
    return t.to(device=device, dtype=dtype).contiguous()


class EvalSeqStore:
    def __init__(self, cfg, embed_gpu, convs, wt2_tokens):
        self.cfg = cfg
        self.eval_t = []
        for c in convs:
            ids = torch.tensor(c['ids'], dtype=torch.long)
            x = F.embedding(ids.to(DEV), embed_gpu).to(torch.bfloat16)
            x = x.unsqueeze(1).expand(len(c['ids']), cfg.wide_residual_num_streams, cfg.hidden_size).contiguous()
            self.eval_t.append(x.cpu())
        self.wt2_t = []
        for wi in range(16):
            ids = torch.tensor(wt2_tokens[wi], dtype=torch.long)
            x = F.embedding(ids.to(DEV), embed_gpu).to(torch.bfloat16)
            x = x.unsqueeze(1).expand(len(ids), cfg.wide_residual_num_streams, cfg.hidden_size).contiguous()
            self.wt2_t.append(x.cpu())
        self._ev_order = sorted(range(len(self.eval_t)), key=lambda i: (-self.eval_t[i].shape[0], i))
        torch.cuda.empty_cache()

    def iter_blocks(self):
        ev = self.eval_t
        for gi in range(0, len(self._ev_order), 8):
            idxs = self._ev_order[gi:gi + 8]
            lens = [int(ev[i].shape[0]) for i in idxs]; Tmax = max(lens)
            buf = torch.zeros((len(idxs), Tmax, ev[idxs[0]].shape[1], ev[idxs[0]].shape[2]), dtype=torch.bfloat16)
            for j, i in enumerate(idxs): buf[j, :lens[j]] = ev[i]
            g = buf.to(DEV)
            def wr(new, idxs=idxs, lens=lens):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j, i in enumerate(idxs): ev[i] = nc[j, :lens[j]].contiguous()
            yield ('eval', gi, g), wr
        wt = self.wt2_t
        for a in range(0, len(wt), 16):
            b = min(len(wt), a + 16)
            g = torch.stack(wt[a:b], dim=0).to(DEV)
            def wr(new, a=a, b=b):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j in range(b - a): wt[a + j] = nc[j]
            yield ('wt2', a, g), wr


@torch.no_grad()
def final_hidden_all(stream_cpu, read_logit, norm_w, cfg, batch_tokens=4096):
    T = stream_cpu.shape[0]; outs = []
    for a in range(0, T, batch_tokens):
        b = min(T, a + batch_tokens)
        x = stream_cpu[a:b].unsqueeze(0).to(DEV)
        h = rms_norm(wide_read(x, read_logit), norm_w, cfg.rms_norm_eps)
        outs.append(h[0].to('cpu', dtype=torch.bfloat16))
    return torch.cat(outs, dim=0).contiguous()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.RES / 'step2_eval_abliter8_146.jsonl'))
    args = ap.parse_args()
    t_all = time.time()
    cfg = NemoChonkTextConfig.from_json(C.AB_SHARDS / 'config.json')
    _, convs = C.load_eval()
    wt2_man, wt2_npz = C.load_wt2()
    wt2_tokens = wt2_npz['tokens']
    keys_by_layer, other = load_all_ab_keys()
    embed = load_tensor_other(other, 'model.language_model.embed_tokens.weight', torch.bfloat16)
    seqs = EvalSeqStore(cfg, embed, convs, wt2_tokens)
    del embed; gc.collect(); torch.cuda.empty_cache()
    read_logit = load_tensor_other(other, 'model.language_model.wide_residual_readout.read_logit', torch.bfloat16)
    norm_w = load_tensor_other(other, 'model.language_model.norm.weight', torch.bfloat16)
    print(f'[abliter8] {len(convs)} convs wt2=16 windows layers={len(cfg.layer_specs)}', flush=True)
    for L in range(len(cfg.layer_specs)):
        tL = time.time()
        w = load_layer_abliter8(L, keys_by_layer, cfg)
        spec = cfg.layer_specs[L]
        for (kind, idx, g), wr in seqs.iter_blocks():
            out = decoder_layer_forward(g, w, cfg, spec)
            wr(out); del g, out
        del w; gc.collect(); torch.cuda.empty_cache()
        print(f'[abliter8] L{L:02d} wall {time.time()-tL:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    # teacher caches dirs
    ev_dir = Path('/dev/shm/exp146_teacher_eval'); wt_dir = Path('/tmp/exp146_teacher_wt2')
    assert Path(C.TEACHER).exists() and Path(C.WT2_TEACHER).exists(), 'teacher caches missing'
    # lm_head EXL3 decode
    lm_base = 'lm_head'
    sh = other[lm_base + '.trellis']
    with safe_open(str(C.AB_SHARDS / sh), framework='pt', device='cpu') as f:
        tr = f.get_tensor(lm_base + '.trellis'); su = f.get_tensor(lm_base + '.suh'); sv = f.get_tensor(lm_base + '.svh')
    vt = int(tr.shape[1]) * 16; ht = int(tr.shape[0]) * 16
    assert (ht, vt) == (3072, 262144), (ht, vt)
    unp = torch.empty((ht, vt), dtype=torch.float16, device=DEV)
    exl3_ext.reconstruct_had_slice(unp, tr.to(DEV), su.to(DEV, torch.float16), sv.to(DEV, torch.float16), float(tr.shape[-1] / 16.0), False, True, 0)
    lm_w = unp.T.contiguous().to(torch.bfloat16); del unp, tr, su, sv
    lm_f32 = lm_w.to(DEV, dtype=torch.float32); del lm_w; torch.cuda.empty_cache()
    V = C.VOCAB; acc = {}; all_kl = []
    def add_stat(dom, kl_list, nll_t, nll_q, top1, n):
        d = acc.setdefault(dom, dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0, kl=[]))
        d['tokens'] += n; d['kl_sum'] += float(sum(kl_list)); d['nll_t'] += float(nll_t); d['nll_q'] += float(nll_q)
        d['top1'] += int(top1); d['kl'].extend(kl_list)
    t0 = time.time()
    for ci, c in enumerate(convs):
        ht = final_hidden_all(seqs.eval_t[ci], read_logit, norm_w, cfg)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
        ids = torch.tensor(c['ids'], dtype=torch.long)
        tgt = ids.index_select(0, torch.tensor(tpos, dtype=torch.long))
        ntok = len(tpos)
        tl_mm = np.load(str(ev_dir / f'{c["id"]}.npy'), mmap_mode='r')
        assert tl_mm.shape == (ntok, V), (c['id'], tl_mm.shape)
        CH = 128
        for a in range(0, ntok, CH):
            b = min(ntok, a + CH)
            xq = ht.index_select(0, idx[a:b]).to(DEV)
            lg_q = F.linear(xq.float(), lm_f32)
            ql = torch.log_softmax(lg_q.float(), dim=-1).cpu()
            tl = torch.from_numpy(np.asarray(tl_mm[a:b], dtype=np.float32))
            per = (torch.exp(tl) * (tl - ql)).sum(-1)
            add_stat(c['domain'], per.tolist(), float(-tl.gather(1, tgt[a:b, None]).sum()),
                     float(-ql.gather(1, tgt[a:b, None]).sum()),
                     int((ql.argmax(-1) == tl.argmax(-1)).sum()), b - a)
            all_kl.extend(per.tolist())
            del xq, lg_q, ql, tl, per
            torch.cuda.empty_cache()
        del ht, tl_mm
        if ci % 8 == 0 or ci == len(convs) - 1:
            print(f'[abliter8 score] eval {ci+1}/{len(convs)} wall {time.time()-t0:.1f}s', flush=True)
    per_domain = []
    for dom, d in acc.items():
        n = d['tokens']
        per_domain.append(dict(domain=dom, tokens=n, mean_kl=d['kl_sum'] / n, median_kl=float(np.median(d['kl'])),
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
    wt_kl = []; wt_nt = wt_nq = 0.0; wt_top = 0; wt_tok = 0
    for wi in range(16):
        ht = final_hidden_all(seqs.wt2_t[wi], read_logit, norm_w, cfg)
        tpos = list(range(1, 1024))
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
        tgt = torch.tensor(wt2_tokens[wi, tpos], dtype=torch.long)
        tl_mm = np.load(str(wt_dir / f'wt2_{wi:02d}.npy'), mmap_mode='r')
        CH = 128
        for a in range(0, len(tpos), CH):
            b = min(len(tpos), a + CH)
            xq = ht.index_select(0, idx[a:b]).to(DEV)
            lg_q = F.linear(xq.float(), lm_f32)
            ql = torch.log_softmax(lg_q.float(), dim=-1).cpu()
            tl = torch.from_numpy(np.asarray(tl_mm[a:b], dtype=np.float32))
            per = (torch.exp(tl) * (tl - ql)).sum(-1)
            wt_kl.extend(per.tolist())
            wt_nt += float(-tl.gather(1, tgt[a:b, None]).sum()); wt_nq += float(-ql.gather(1, tgt[a:b, None]).sum())
            wt_top += int((ql.argmax(-1) == tl.argmax(-1)).sum()); wt_tok += b - a
            del xq, lg_q, ql, tl, per
            torch.cuda.empty_cache()
        del ht, tl_mm
    wt_overall = dict(windows=16, scored_tokens=wt_tok, mean_kl=float(sum(wt_kl) / wt_tok),
                      median_kl=float(np.median(wt_kl)), top1_pct=100.0 * wt_top / wt_tok,
                      bf16_ppl=math.exp(wt_nt / wt_tok), quant_ppl=math.exp(wt_nq / wt_tok),
                      delta_ppl_pct=100.0 * (math.exp(wt_nq / wt_tok) / math.exp(wt_nt / wt_tok) - 1.0))
    rec = dict(kind='eval_abliter8_146', model_label='abliter8_exl3_2.18bpw', per_domain=per_domain,
               overall=overall, wt2=wt_overall, wall_s=round(time.time() - t_all, 1))
    C.append(Path(args.out), rec)
    print('ABLITER8 EVAL DONE', json.dumps(dict(overall=overall, wt2=wt_overall), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
