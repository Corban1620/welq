"""exp149 Step 3 evaluator: frozen Mia-11 160-conv / 116,007-token + sparse>2051.

Supports zero-pickle safetensors checkpoints (no torch.load weight shards) and
legacy .pt checkpoints (v127/v128 compatibility). Uses frozen BF16 teacher cache
exp118 tcache_qwen4_full (43 GiB, exact full-vocab logprobs). Reports Mean KL,
Median KL, Top-1%, PPL, sparse >2051 KL/Top-1, per-domain KL and domain wins.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt118/scripts'),
                str(ROOT / 'exp_opt/exp_opt127/scripts'),
                str(ROOT / 'exp_opt/exp_opt125/scripts')]
import numpy as np
import torch
import common149 as C
import eval_packed118 as E
import packed118
import qwen4_packed118
from decode_v2_127 import decode_layer_state_v2
from qwen4_packed118 import make_layer_from_packed
from welq.io.checkpoint import (is_safetensors_dir, load_struct_safetensors,
                                load_lm_head_safe)
from welq.models.qwen4_stream import SparseNGramEmbedding
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST

# monkeypatch decoder so fractional 2.25/2.75 + 3.5/4.0 rates decode
qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)
packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)


def load_embed_tokens_any(ckpt, device='cuda:0', dtype=torch.bfloat16):
    ckpt = Path(ckpt)
    if is_safetensors_dir(ckpt):
        nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
        w = nl['embed_tokens'].to(torch.uint16).view(torch.bfloat16).to(device=device, dtype=dtype)
        del nl
        return w.contiguous()
    p = ckpt / 'embed_tokens.bin'
    arr = np.memmap(str(p), dtype=np.uint16, mode='r', shape=(248320, 2048))
    w = torch.from_numpy(np.ascontiguousarray(arr)).view(torch.bfloat16).to(device=device, dtype=dtype)
    del arr
    return w


def load_fixed_text_any(ckpt, device='cuda:0', dtype=torch.bfloat16):
    ckpt = Path(ckpt)
    if is_safetensors_dir(ckpt):
        nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
        d = nl['fixed_text']
        tensors = d['tensors']
        out = {k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
               for k, v in tensors.items()}
        del nl
        return out
    d = torch.load(str(ckpt / 'fixed_text.pt'), map_location='cpu', weights_only=False)
    return {k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
            for k, v in d['tensors'].items()}


def load_lm_head_any(ckpt, device='cuda:0', dtype=torch.bfloat16):
    ckpt = Path(ckpt)
    if is_safetensors_dir(ckpt):
        meta, payload, scales = load_lm_head_safe(ckpt)
        meta = dict(meta)
    else:
        meta = json.load(open(ckpt / 'lm_head_meta.json'))
        p = Path(meta['file']) if Path(meta['file']).exists() else (ckpt / 'lm_head_int6.bin')
        V, N = int(meta['rows']), int(meta['cols'])
        payload_bytes = int(meta['payload_bytes']); scales_offset = int(meta['scales_offset'])
        mm = np.memmap(str(p), dtype=np.uint8, mode='r')
        payload = torch.from_numpy(np.asarray(mm[:payload_bytes]).reshape(V, N * 6 // 8).copy())
        scales = torch.from_numpy(np.asarray(mm[scales_offset:scales_offset + V * 2].copy()).view(np.float16).reshape(V))
        del mm
    V, N = int(meta['rows']), int(meta['cols'])
    W = torch.empty((V, N), dtype=dtype, device=device)
    chunk = 8192
    payload = payload.to(torch.uint8)
    for a in range(0, V, chunk):
        b = min(V, a + chunk); r = b - a
        g = payload[a:b].reshape(r, N // 4, 3).to(torch.int16)
        b0, b1, b2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
        c0 = b0 & 63
        c1 = ((b0 >> 6) & 3) | ((b1 & 15) << 2)
        c2 = ((b1 >> 4) & 15) | ((b2 & 3) << 4)
        c3 = (b2 >> 2) & 63
        q = torch.stack([c0, c1, c2, c3], dim=-1).reshape(r, N).to(torch.int16) - 32
        sf = scales[a:b].float().clamp_min(1e-30)[:, None]
        deq = (q.float() * sf).to(torch.bfloat16)
        if meta.get('had2048') or meta.get('transform') == 'had2048':
            H = torch.ones((1, 1), dtype=torch.float32)
            while H.shape[0] < 2048:
                H = torch.cat([torch.cat([H, H], 0), torch.cat([H, -H], 0)], 1)
            H = (H / math.sqrt(2048.0)).to(device=device)
            deq = (deq.to(device).float() @ H).to(torch.bfloat16)
        elif meta.get('had128') or meta.get('transform') == 'had128':
            from welq.quant.engram_codec import had128_matrix
            H = had128_matrix(device, torch.float32)
            deq = (deq.to(device).float().reshape(-1, 16, 128) @ H).reshape(-1, 2048).to(torch.bfloat16)
        W[a:b] = deq.to(device=device)
    del payload, scales
    return W, meta


def load_layer_any(ckpt, L):
    ckpt = Path(ckpt)
    sp = ckpt / f'layer_{L:02d}.safetensors'
    if sp.exists():
        return load_struct_safetensors(sp)
    return torch.load(str(ckpt / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)


def apply_mixer_from_fixed(config, hidden, fixed, dev):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    missing, unexpected = mixer.load_state_dict(fixed, strict=False, assign=True)
    assert not unexpected and not missing, (missing, unexpected)
    for bi in range(len(hidden)):
        h = hidden[bi].to(dev)
        with torch.no_grad():
            out = mixer(h)
        hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
    del mixer; gc.collect(); torch.cuda.empty_cache()


def new_acc(domains):
    return {d: dict(tokens=0, kl_sum=0.0, nll_tt=0.0, nll_qq=0.0, top1=0,
                    kl_list=[], sparse_tokens=0, sparse_kl_sum=0.0, sparse_top1=0,
                    sparse_kl_list=[]) for d in domains}


@torch.no_grad()
def accumulate_item(acc, item, lp_item, teacher_cache):
    c = item['conv']; cid = c['id']; tpos = item['tpos']; ids = item['ids']; nt = len(tpos)
    t_np = np.load(Path(teacher_cache) / f'{cid}.npy', mmap_mode='r')
    assert t_np.shape[0] == nt, (cid, t_np.shape, nt)
    tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
    pos = np.asarray(tpos, dtype=np.int64)
    CH = max(16, min(128, nt))
    for a in range(0, nt, CH):
        b = min(nt, a + CH)
        ql = torch.from_numpy(np.asarray(lp_item[a:b]).astype(np.float32))
        tl = torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float32))
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        tp = torch.exp(tl); tt = tgt[a:b]
        per_kl = (tp * (tl - ql)).sum(-1)
        kl = float(per_kl.sum())
        nll_t = float(-tl.gather(1, tt.unsqueeze(1)).sum())
        nll_q = float(-ql.gather(1, tt.unsqueeze(1)).sum())
        top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum())
        d = acc[c['domain']]
        d['tokens'] += b - a; d['kl_sum'] += kl; d['nll_tt'] += nll_t; d['nll_qq'] += nll_q
        d['top1'] += top1
        d['kl_list'].extend(per_kl.cpu().tolist())
        smask = pos[a:b] > 2051
        if smask.any():
            sk = per_kl[smask]
            d['sparse_tokens'] += int(smask.sum())
            d['sparse_kl_sum'] += float(sk.sum())
            d['sparse_kl_list'].extend(sk.cpu().tolist())
            d['sparse_top1'] += int((ql[smask].argmax(-1) == tl[smask].argmax(-1)).sum())
        del ql, tl, tp, tt, per_kl


def finalize_acc(acc, domains):
    per_domain = []
    all_kl = []; all_sp = []
    toks = kl_sum = nll_t = nll_q = top1 = 0
    sp_toks = sp_kl = sp_top1 = 0
    for dom in domains:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_tt'] / d['tokens']); q = math.exp(d['nll_qq'] / d['tokens'])
        sp_mean = (d['sparse_kl_sum'] / d['sparse_tokens']) if d['sparse_tokens'] else None
        sp_top = (100.0 * d['sparse_top1'] / d['sparse_tokens']) if d['sparse_tokens'] else None
        per_domain.append(dict(
            domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
            delta_ppl_pct=100.0 * (q / bf - 1.0),
            kl_nats_per_token=d['kl_sum'] / d['tokens'],
            median_kl=float(np.median(d['kl_list'])) if d['kl_list'] else 0.0,
            top1_agreement_pct=100.0 * d['top1'] / d['tokens'],
            sparse_tokens=d['sparse_tokens'], sparse_kl_nats_per_token=sp_mean,
            sparse_top1_agreement_pct=sp_top))
        all_kl.extend(d['kl_list']); all_sp.extend(d['sparse_kl_list'])
        toks += d['tokens']; kl_sum += d['kl_sum']; nll_t += d['nll_tt']; nll_q += d['nll_qq']; top1 += d['top1']
        sp_toks += d['sparse_tokens']; sp_kl += d['sparse_kl_sum']; sp_top1 += d['sparse_top1']
    overall = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t / toks),
                   quant_ppl=math.exp(nll_q / toks),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0),
                   kl_nats_per_token=kl_sum / toks,
                   median_kl=float(np.median(all_kl)) if all_kl else 0.0,
                   top1_agreement_pct=100.0 * top1 / toks,
                   sparse_tokens=sp_toks,
                   sparse_kl_nats_per_token=(sp_kl / sp_toks if sp_toks else None),
                   sparse_top1_agreement_pct=(100.0 * sp_top1 / sp_toks if sp_toks else None),
                   sparse_threshold=2051)
    return per_domain, overall


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--engram-dir', default=str(C.COMPACT_FULL_V2))
    ap.add_argument('--split', default='full', choices=['full', 'smoke'])
    ap.add_argument('--model-label', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--append', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-padded', type=int, default=16000)
    ap.add_argument('--max-batch', type=int, default=8)
    args = ap.parse_args()
    ckpt = Path(args.ckpt)
    safe = is_safetensors_dir(ckpt)
    assert safe or (ckpt / 'layer_00.pt').exists(), ckpt
    compact = Path(args.engram_dir); assert (compact / 'table.npy').exists()
    out_path = Path(args.out)
    if out_path.exists() and not args.append:
        out_path.unlink()
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = select_convs(m, convs, smoke=(args.split == 'smoke'))
    if args.limit: sel = sel[:args.limit]
    in_cache = E.IN_SMOKE if args.split == 'smoke' else E.IN_FULL
    raw_in, encoded = load_input_cache(str(in_cache), sel)
    t0 = time.time()
    from qwen4_stream117 import Qwen4StreamModel
    model = Qwen4StreamModel(str(C.BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=1)
    dev = 'cuda:0'
    weight_map = json.load(open(C.BASE / 'model.safetensors.index.json'))['weight_map']
    E.CKPT = ckpt; packed118.CKPT = ckpt; qwen4_packed118.CKPT = ckpt
    Wemb = load_embed_tokens_any(ckpt, device=dev, dtype=torch.bfloat16)
    binfo, hidden = E.prepare_batches(model, encoded, Wemb, dev, args.max_padded, args.max_batch)
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for li in range(40):
        ld = load_layer_any(ckpt, li)
        layer, lds = make_layer_from_packed(model.config, str(C.BASE), weight_map, li, ld,
                                            str(compact), device=dev, dtype=torch.bfloat16)
        del ld
        for bi, info in enumerate(binfo):
            h = hidden[bi].to(dev)
            out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                        conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
        del layer; gc.collect(); torch.cuda.empty_cache()
        print(f'[eval149] {args.model_label} layer {li} load {lds:.1f}s wall {time.time()-t0:.0f}s', flush=True)
    fixed = load_fixed_text_any(ckpt, device=dev, dtype=torch.bfloat16)
    apply_mixer_from_fixed(model.config, hidden, fixed, dev)
    del fixed
    Wlm, lm_meta = load_lm_head_any(ckpt, device=dev, dtype=torch.bfloat16)
    acc = new_acc(E.DOMAINS)
    for bi, info in enumerate(binfo):
        batch = info['batch']; tpos_b = [it['tpos'] for it in batch]
        lps = E.logprobs_hidden_batch(hidden[bi], tpos_b, Wlm, dev)
        for it, lp in zip(batch, lps):
            accumulate_item(acc, it, lp, C.TCACHE_FULL)
        del lps
    pd, ov = finalize_acc(acc, E.DOMAINS)
    rec = dict(kind='model_run149', model=args.model_label, model_path=str(ckpt),
               model_format=('welq_qwen4_safetensors_v1' if safe else 'qwen4_packed_pt'),
               zero_pickle_runtime=bool(safe), mode=args.split,
               n_conversations=len(sel), manifest=str(DEFAULT_MANIFEST),
               manifest_sha256=hashlib.sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
               data_sha256=m['data_sha256'], teacher_cache=str(C.TCACHE_FULL),
               is_teacher=False, per_domain=pd, overall=ov,
               wall_s=round(time.time() - t0, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
               input_cache=str(in_cache), compact_engram=str(compact),
               lm_head=lm_meta.get('chosen'), backend='qwen4_packed_layermajor149',
               sparse_rule='tpos > 2051')
    C.append(out_path, rec)
    print('EVAL149 DONE', args.model_label, json.dumps(ov, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
