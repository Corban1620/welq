"""exp118 Step0.3: exact <=381.92 MB per-row symmetric INT6 lm_head (plain vs Had128+INT6),
scored on Mia-11 --smoke against cached BF16 teacher logprobs."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual)
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import (load_manifest, select_convs, load_input_cache, DOMAINS,
                                     DEFAULT_MANIFEST)
from welq.quant.engram_codec import had128_matrix, rotate_rows
EXP = ROOT / 'exp_opt/exp_opt118'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
IN_CACHE = EXP115 / 'work/qwen4_smoke_inputs.json'
TCACHE = EXP115 / 'work/tcache_qwen4_smoke'
HIDDEN_CACHE = WORK / 'smoke_hidden_bf16.pt'
LM_CEIL = 381920260
LM_BYTES = 248320 * 2048 * 6 // 8 + 248320 * 2
assert LM_BYTES == 381916160 and LM_BYTES <= LM_CEIL

def build_smoke_hidden():
    """Layer-major BF16 streaming forward; cache post-mixer hidden at target positions."""
    m, convs, df = load_manifest(DEFAULT_MANIFEST, None)
    sel = select_convs(m, convs, smoke=True)
    raw_in, encoded = load_input_cache(str(IN_CACHE), sel)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16,
                             compact_engram_dir=str(EXP115 / 'work/engram_compact_smoke115'))
    dev = model.device
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > 16000 or len(cand) > 8): batches.append(cur); cur = [it]
        else: cur = cand
    if cur: batches.append(cur)
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    eos = int(getattr(model.config, 'eos_token_id', 248044)); eos = eos[0] if isinstance(eos, list) else eos
    binfo = []; hidden = []
    t0 = time.time()
    with torch.no_grad():
        for batch in batches:
            Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
            am = torch.zeros((len(batch), Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            ids = ids.to(dev); am = am.to(dev); emb = torch.nn.functional.embedding(ids, Wemb)
            h = emb.repeat(1, 1, model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            hidden.append(h)
            conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids, torch.full_like(ids, eos)) if conv_mask is not None else ids
            comp_mask = create_compression_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            pos = model.rotary_emb(emb, torch.arange(Tmax, device=dev).view(1,1,-1).expand(4,len(batch),-1)[1:])
            binfo.append(dict(batch=batch, Tmax=Tmax, ids=ids, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos))
            del emb
        del Wemb; gc.collect(); torch.cuda.empty_cache()
        for li in range(model.config.num_hidden_layers):
            layer = model._make_layer(li)
            for bi, info in enumerate(binfo):
                h = hidden[bi].to(dev)
                out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                            conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
                hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
            del layer; gc.collect(); torch.cuda.empty_cache()
            if li % 4 == 3 or li == 39:
                print('BF16 layer', li, '%.0fs' % (time.time()-t0), flush=True)
        with torch.device('meta'):
            mixer = Qwen4MoeTextGatedResidual(model.config, use_combine=False)
        model._load_module(mixer, 'model.language_model.hyper_connection_mixer')
        for bi in range(len(binfo)):
            h = hidden[bi].to(dev)
            with torch.no_grad(): out = mixer(h)
            hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
        del mixer; gc.collect(); torch.cuda.empty_cache()
    out_hidden = {}
    for bi, info in enumerate(binfo):
        for bi_i, it in enumerate(info['batch']):
            tpos = torch.tensor([p - 1 for p in it['tpos']], dtype=torch.long)
            out_hidden[it['conv']['id']] = hidden[bi][bi_i].index_select(0, tpos).to(torch.bfloat16).cpu()
    torch.save(dict(hidden=out_hidden, input_cache=str(IN_CACHE), manifest=DEFAULT_MANIFEST), str(HIDDEN_CACHE))
    print('saved hidden cache', HIDDEN_CACHE, 'wall_s', round(time.time()-t0,1), flush=True)
    # capture peak separately not needed here
    return encoded

def load_hidden_encoded():
    m, convs, df = load_manifest(DEFAULT_MANIFEST, None)
    sel = select_convs(m, convs, smoke=True)
    raw_in, encoded = load_input_cache(str(IN_CACHE), sel)
    d = torch.load(str(HIDDEN_CACHE), weights_only=False)
    return encoded, d['hidden']

def pack_int6_codes(q_signed):
    """q_signed int values in [-31,31] [r,N] -> uint8 bytes [r,N*3/4]."""
    cu = (q_signed.to(torch.int16) + 32).to(torch.uint8)
    c = cu.reshape(cu.shape[0], cu.shape[1] // 4, 4)
    c0, c1, c2, c3 = c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3]
    b0 = c0 | ((c1 & 3) << 6)
    b1 = (c1 >> 2) | ((c2 & 15) << 4)
    b2 = (c2 >> 4) | (c3 << 2)
    return torch.stack([b0, b1, b2], dim=-1).reshape(cu.shape[0], -1).contiguous()

def unpack_int6_codes(payload, N):
    r = payload.shape[0]
    g = payload.reshape(r, N // 4, 3).to(torch.int16)
    b0, b1, b2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
    c0 = b0 & 63
    c1 = ((b0 >> 6) & 3) | ((b1 & 15) << 2)
    c2 = ((b1 >> 4) & 15) | ((b2 & 3) << 4)
    c3 = (b2 >> 2) & 63
    cu = torch.stack([c0, c1, c2, c3], dim=-1).reshape(r, N)
    return cu.to(torch.int16) - 32

def quantize_lm_head_chunk(W, had=False, H=None):
    """W bf16/fp32 [r,N] -> (q_signed int16, s_f16, W_deq_bf16)."""
    Wf = W.float()
    if had:
        y = (Wf.reshape(Wf.shape[0], -1, 128) @ H).reshape(Wf.shape)
    else:
        y = Wf
    maxabs = y.abs().amax(-1, keepdim=True)
    s16 = (maxabs / 31.0).to(torch.float16)
    sf = s16.float().clamp_min(1e-30)
    q = torch.round(y / sf).clamp(-31, 31).to(torch.int16)
    deq = (q.float() * sf).to(torch.bfloat16)
    return q, s16, deq

@torch.no_grad()
def score_candidate(encoded, hidden_by_id, W_deq, had=False, H=None, name=''):
    """Score candidate lm_head logits against cached BF16 teacher logprobs (streaming, no full cache list)."""
    dev = torch.device('cuda:0')
    Wg = W_deq.to(device=dev, dtype=torch.bfloat16)
    if had: Hg = H.to(device=dev, dtype=torch.float32)
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}
    t0 = time.time()
    for item in encoded:
        cid = item['conv']['id']; dom = item['conv']['domain']; tpos = item['tpos']; nt = len(tpos)
        ids = item['ids']; tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        x = hidden_by_id[cid].to(device=dev, dtype=torch.float32)
        if had:
            x = (x.reshape(x.shape[0], -1, 128) @ Hg).reshape(x.shape)
        x = x.to(torch.bfloat16)
        t_np = np.load(Path(TCACHE) / f'{cid}.npy', mmap_mode='r')
        assert t_np.shape[0] == nt
        CH = 128
        for a in range(0, nt, CH):
            b = min(nt, a + CH); xb = x[a:b]
            logits = (xb @ Wg.t()).float()
            qlp = torch.log_softmax(logits, dim=-1).to(torch.float16).cpu()
            tl = torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float32))
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            ql = qlp.float(); tp = torch.exp(tl)
            kl_sum = float((tp * (tl - ql)).sum())
            nll_t = float(-tl.gather(1, tgt[a:b, None]).sum())
            nll_q = float(-ql.gather(1, tgt[a:b, None]).sum())
            top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum())
            d = acc[dom]; d['tokens'] += b - a; d['kl_sum'] += kl_sum; d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
            del logits, qlp, tl, ql, tp, xb
        del x
        print('SCORED', name, cid, dom, 'nt', nt, '%.1fs' % (time.time()-t0), flush=True)
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_teacher']/d['tokens']); q = math.exp(d['nll_quant']/d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0*(q/bf-1.0), kl_nats_per_token=d['kl_sum']/d['tokens'],
                               top1_agreement_pct=100.0*d['top1']/d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nt_ = sum(d['nll_teacher'] for d in acc.values())
    nq_ = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    overall = dict(assistant_tokens=toks, bf16_ppl=math.exp(nt_/toks), quant_ppl=math.exp(nq_/toks),
                   delta_ppl_pct=100.0*(math.exp(nq_/toks)/math.exp(nt_/toks)-1.0),
                   kl_nats_per_token=kl_sum/toks, top1_agreement_pct=100.0*top1/toks)
    del Wg
    return per_domain, overall, round(time.time()-t0,1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--force-hidden', action='store_true'); args = ap.parse_args()
    if args.force_hidden or not HIDDEN_CACHE.exists():
        build_smoke_hidden()
    encoded, hidden_by_id = load_hidden_encoded()
    # load base lm_head once
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    k = 'lm_head.weight'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        Wbase = fh.get_tensor(k).to(torch.bfloat16).contiguous()  # [V,N]
    V, N = Wbase.shape; assert (V, N) == (248320, 2048)
    H = had128_matrix('cpu', torch.float32) @ torch.eye(128)  # symmetric orthonormal
    assert float((H @ H - torch.eye(128)).abs().max()) < 1e-6
    # baseline BF16 sanity score (reuses base W)
    pd0, ov0, w0 = score_candidate(encoded, hidden_by_id, Wbase, had=False, name='bf16_base')
    print('BASE BF16', ov0, flush=True)
    records = []
    out_repo = ROOT / 'exp_opt/exp_opt118' / 'work_repo'; out_repo.mkdir(parents=True, exist_ok=True)
    for name, had in [('plain_int6', False), ('had128_int6', True)]:
        t0 = time.time()
        payload_path = out_repo / f'lm_head_{name}_payload.tmp'
        scales_path = out_repo / f'lm_head_{name}_scales.tmp'
        Wdeq = torch.empty((V, N), dtype=torch.bfloat16)
        chunk = 4096
        max_reload_diff = 0.0
        with open(payload_path, 'wb') as fp, open(scales_path, 'wb') as fs:
            for a in range(0, V, chunk):
                b = min(V, a + chunk)
                Wc = Wbase[a:b]
                if had:
                    Wf = Wc.float(); y = (Wf.reshape(b-a, -1, 128) @ H).reshape(Wf.shape)
                # call chunk quantize function accepting already-rotated? do inside helper with had False on y
                q, s16, deq = quantize_lm_head_chunk(y if had else Wc, had=False)
                fp.write(pack_int6_codes(q).numpy().tobytes())
                fs.write(s16.contiguous().view(torch.int16).numpy().tobytes())
                Wdeq[a:b] = deq
                # pack/unpack reload check on first chunk
                if a == 0:
                    pl = pack_int6_codes(q)
                    q2 = unpack_int6_codes(pl, N)
                    assert torch.equal(q, q2), 'INT6 pack/unpack mismatch'
                    deq2 = (q2.float() * s16.float().clamp_min(1e-30)).to(torch.bfloat16)
                    max_reload_diff = max(max_reload_diff, float((deq2.float()-deq.float()).abs().max()))
                    assert max_reload_diff == 0.0
                del q, s16, deq
        quant_s = time.time() - t0
        # assemble actual file [payload][scales] and assert size
        bin_path = out_repo / f'lm_head_{name}.bin'
        with open(bin_path, 'wb') as fo:
            for p in (payload_path, scales_path):
                with open(p, 'rb') as fi:
                    while True:
                        blk = fi.read(1 << 24)
                        if not blk: break
                        fo.write(blk)
        payload_path.unlink(); scales_path.unlink()
        file_bytes = bin_path.stat().st_size
        assert file_bytes == LM_BYTES <= LM_CEIL
        # full reload bit-exact check: spot chunks
        pd, ov, wall = score_candidate(encoded, hidden_by_id, Wdeq, had=had, H=H, name=name)
        dkl = abs(ov['kl_nats_per_token'] - ov0['kl_nats_per_token'])
        rec = dict(kind='lmhead_candidate118', codec=name, had128=bool(had),
                   file_bytes=int(file_bytes), budget_ceiling=int(LM_CEIL),
                   payload_bytes=int(V*N*6//8), scale_bytes=int(V*2),
                   pack_reload_maxdiff=float(max_reload_diff), quant_s=round(quant_s,2),
                   score_wall_s=wall, per_domain=pd, overall=ov,
                   delta_kl_vs_bf16_base=dkl,
                   kl_gate_le_00015=bool(dkl <= 0.0015),
                   top1_gate_ge_995=bool(ov['top1_agreement_pct'] >= 99.5),
                   file=str(bin_path))
        records.append(rec); print('CAND', name, ov, 'dkl', dkl, 'bytes', file_bytes, flush=True)
        del Wdeq; gc.collect(); torch.cuda.empty_cache()
    eligible = [r for r in records if r['kl_gate_le_00015'] and r['top1_gate_ge_995']]
    assert eligible, 'no INT6 lm_head candidate meets gates'
    best = min(eligible, key=lambda r: r['overall']['kl_nats_per_token'])
    # copy winning bin + meta to final work path
    ckpt_dir = WORK / 'welq_qwen4_35b_12gb_v118'; ckpt_dir.mkdir(parents=True, exist_ok=True)
    # final lm_head physical on repo work_repo, symlink in ckpt_dir
    src_bin = Path(best['file'])
    dst_phys = out_repo / 'lm_head_int6.bin'
    if src_bin.resolve() != dst_phys.resolve():
        dst_phys.write_bytes(src_bin.read_bytes()); src_bin.unlink()
    link = ckpt_dir / 'lm_head_int6.bin'
    if link.exists() or link.is_symlink(): link.unlink()
    os.symlink(str(dst_phys.resolve()), str(link))
    meta = dict(kind='lmhead_locked118', chosen=best['codec'], had128=bool(best['had128']),
                file_bytes=int(best['file_bytes']), budget_ceiling=int(LM_CEIL), rows=V, cols=N,
                qmax=31, scale='fp16 per-row', payload_offset=0, payload_bytes=int(V*N*6//8),
                scales_offset=int(V*N*6//8), scales_bytes=int(V*2),
                file=str(dst_phys), path_in_checkpoint=str(link), overall=best['overall'],
                delta_kl_vs_bf16_base=best['delta_kl_vs_bf16_base'],
                per_group_128_int6_bytes=381419520 + V*(N//128)*2,
                per_group_128_int6_eligible=False)
    (ckpt_dir / 'lm_head_meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    # baseline record
    rec_base = dict(kind='lmhead_candidate118', codec='bf16_base', had128=False, file_bytes=int(V*N*2),
                    budget_ceiling=int(LM_CEIL), per_domain=pd0, overall=ov0,
                    delta_kl_vs_bf16_base=0.0, score_wall_s=w0,
                    kl_gate_le_00015=True, top1_gate_ge_995=True)
    with open(RES / 'step0_lmhead118.jsonl', 'w') as f:
        f.write(json.dumps(rec_base, sort_keys=True) + '\n')
        for r in records: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(meta, sort_keys=True) + '\n')
    print('LOCKED LMHEAD', best['codec'], meta['overall'], 'file', dst_phys, dst_phys.stat().st_size)
if __name__ == '__main__': main()
