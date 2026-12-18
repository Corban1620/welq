"""exp118 Step2 evaluator: layermajor streaming Qwen4 BF16 teacher cache / WELQ packed v118 eval."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DOMAINS, DEFAULT_MANIFEST
from packed118 import CKPT, BASE, WORK, RES
from qwen4_packed118 import make_layer_from_packed, load_embed_tokens, load_fixed_text, decode_lm_head_int6
EXP = ROOT / 'exp_opt/exp_opt118'; EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
IN_SMOKE = EXP115 / 'work/qwen4_smoke_inputs.json'
IN_FULL = WORK / 'qwen4_full_inputs.json'
TC_SMOKE = EXP115 / 'work/tcache_qwen4_smoke'
TC_FULL = WORK / 'tcache_qwen4_full'
CE_SMOKE_BF16 = EXP115 / 'work/engram_compact_smoke115'
CE_SMOKE_NF4 = EXP116 / 'work/welq_engram_nf4_smoke'
CE_FULL_BF16 = Path('/dev/shm/engram_compact_full_bf16')
CE_FULL_NF4 = Path('/dev/shm/engram_compact_full_nf4')

def build_batches(encoded, max_padded, max_batch):
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > max_padded or len(cand) > max_batch):
            batches.append(cur); cur = [it]
        else: cur = cand
    if cur: batches.append(cur)
    return batches

def prepare_batches(model, encoded, Wemb, dev, max_padded, max_batch):
    batches = build_batches(encoded, max_padded, max_batch)
    eos = int(getattr(model.config, 'eos_token_id', 248044)); eos = eos[0] if isinstance(eos, list) else eos
    binfo = []; hidden = []
    with torch.no_grad():
        for batch in batches:
            Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
            am = torch.zeros((len(batch), Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            ids = ids.to(dev); am = am.to(dev)
            emb = torch.nn.functional.embedding(ids, Wemb)
            h = emb.repeat(1, 1, model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            hidden.append(h)
            conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids, torch.full_like(ids, eos)) if conv_mask is not None else ids
            comp_mask = create_compression_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            pos = model.rotary_emb(emb, torch.arange(Tmax, device=dev).view(1,1,-1).expand(4,len(batch),-1)[1:])
            binfo.append(dict(batch=batch, Tmax=Tmax, ids=ids, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos))
            del emb
    return binfo, hidden

def apply_mixer_teacher(model, hidden, dev):
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(model.config, use_combine=False)
    model._load_module(mixer, 'model.language_model.hyper_connection_mixer')
    for bi in range(len(hidden)):
        h = hidden[bi].to(dev)
        with torch.no_grad(): out = mixer(h)
        hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
    del mixer; gc.collect(); torch.cuda.empty_cache()

def apply_mixer_packed(config, hidden, dev):
    fixed = load_fixed_text(CKPT, device=dev)
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    # load fixed mixer tensors by relative key
    sd = {k: v for k, v in fixed.items()}
    missing, unexpected = mixer.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and not missing, (missing, unexpected)
    for bi in range(len(hidden)):
        h = hidden[bi].to(dev)
        with torch.no_grad(): out = mixer(h)
        hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
    del mixer, fixed; gc.collect(); torch.cuda.empty_cache()

@torch.no_grad()
def logprobs_hidden_batch(hidden_cpu, tpos_b, Wlm, dev, chunk=128):
    B = hidden_cpu.shape[0]; outs = []
    for b in range(B):
        pos = tpos_b[b]
        if not pos:
            outs.append(np.zeros((0, Wlm.shape[0]), dtype=np.float16)); continue
        idx = torch.tensor([p-1 for p in pos], dtype=torch.long)
        rows = []
        for a in range(0, len(idx), chunk):
            ii = idx[a:a+chunk]
            h = hidden_cpu[b].index_select(0, ii).to(device=dev, dtype=torch.bfloat16)
            logits = (h @ Wlm.t()).float()
            lp = torch.log_softmax(logits, dim=-1).to(torch.float16).cpu().numpy()
            rows.append(lp)
            del h, logits, lp
        outs.append(np.concatenate(rows, axis=0) if rows else np.zeros((0, Wlm.shape[0]), dtype=np.float16))
    return outs

def write_teacher_cache(cache_dir, cid, lp, ph, meta_extra, top1):
    d = Path(cache_dir); d.mkdir(parents=True, exist_ok=True)
    np.save(d / f'{cid}.npy', lp)
    np.save(d / f'{cid}.top1.npy', top1.astype(np.int32))
    meta = dict(id=cid, prompt_sha256=ph, n_tokens=int(lp.shape[0]), shape=list(lp.shape),
                dtype=str(lp.dtype), **meta_extra)
    (d / f'{cid}.json').write_text(json.dumps(meta, sort_keys=True))

def new_acc():
    return {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}

def accumulate_item(acc, item, lp_item, teacher_cache):
    c = item['conv']; cid = c['id']; tpos = item['tpos']; ids = item['ids']; nt = len(tpos)
    t_np = np.load(Path(teacher_cache) / f'{cid}.npy', mmap_mode='r')
    assert t_np.shape[0] == nt, (cid, t_np.shape, nt)
    tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
    CH = max(16, min(128, nt))
    for a in range(0, nt, CH):
        b = min(nt, a + CH)
        ql = torch.from_numpy(np.asarray(lp_item[a:b]).astype(np.float32))
        tl = torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float32))
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        tp = torch.exp(tl); tt = tgt[a:b]
        kl = float((tp * (tl - ql)).sum())
        nll_t = float(-tl.gather(1, tt.unsqueeze(1)).sum())
        nll_q = float(-ql.gather(1, tt.unsqueeze(1)).sum())
        top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum())
        d = acc[c['domain']]; d['tokens'] += b-a; d['kl_sum'] += kl; d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
    del ql, tl, tp, tgt

def finalize_acc(acc):
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_teacher']/d['tokens']); q = math.exp(d['nll_quant']/d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0*(q/bf-1.0), kl_nats_per_token=d['kl_sum']/d['tokens'],
                               top1_agreement_pct=100.0*d['top1']/d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    overall = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t/toks), quant_ppl=math.exp(nll_q/toks),
                   delta_ppl_pct=100.0*(math.exp(nll_q/toks)/math.exp(nll_t/toks)-1.0),
                   kl_nats_per_token=kl_sum/toks, top1_agreement_pct=100.0*top1/toks)
    return per_domain, overall

def accumulate_stream(encoded, get_lp_fn, teacher_cache, out_dtype=np.float16):
    acc = new_acc()
    for item in encoded:
        lp_q = get_lp_fn(item)
        accumulate_item(acc, item, lp_q, teacher_cache)
        del lp_q
    return finalize_acc(acc)

@torch.no_grad()
def run_teacher_cache(args):
    m, convs, df = load_manifest(args.manifest, None)
    sel = select_convs(m, convs, smoke=(args.split == 'smoke'))
    in_cache = IN_SMOKE if args.split == 'smoke' else IN_FULL
    compact = CE_SMOKE_BF16 if args.split == 'smoke' else CE_FULL_BF16
    raw, encoded = load_input_cache(str(in_cache), sel)
    tc = TC_SMOKE if args.split == 'smoke' else TC_FULL
    t0 = time.time()
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, compact_engram_dir=str(compact))
    dev = 'cuda:0'
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    binfo, hidden = prepare_batches(model, encoded, Wemb, dev, args.max_padded, args.max_batch)
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for li in range(model.config.num_hidden_layers):
        layer = model._make_layer(li)
        for bi, info in enumerate(binfo):
            h = hidden[bi].to(dev)
            with torch.no_grad():
                out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                            conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
        del layer; gc.collect(); torch.cuda.empty_cache()
        if li % 4 == 3 or li == 39:
            print('TEACHER layer', li, '%.0fs' % (time.time()-t0), flush=True)
    apply_mixer_teacher(model, hidden, dev)
    SW = 'lm_head.weight'
    with safe_open(str(model.model_dir / model.weight_map[SW]), framework='pt', device='cpu') as fh:
        Wlm = fh.get_tensor(SW).to(device=dev, dtype=torch.bfloat16)
    acc = {d: dict(tokens=0, nll=0.0) for d in DOMAINS}
    manifest_sha = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    for bi, info in enumerate(binfo):
        batch = info['batch']; tpos_b = [it['tpos'] for it in batch]
        lps = logprobs_hidden_batch(hidden[bi], tpos_b, Wlm, dev)
        for it, lp in zip(batch, lps):
            c = it['conv']; cid = c['id']; tpos = it['tpos']; ids = it['ids']
            lp16 = lp.astype(np.float16)
            top1 = np.argmax(lp16.astype(np.float32), axis=-1) if lp16.shape[0] else np.zeros((0,), dtype=np.int32)
            write_teacher_cache(tc, cid, lp16, c['prompt_sha256'], dict(
                manifest_sha256=manifest_sha, teacher_model=str(BASE), tokenizer_kind='qwen4',
                tokens_sha256=hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest(),
                top1_npy=f'{cid}.top1.npy'), top1)
            tgt = np.array([ids[p] for p in tpos], dtype=np.int64)
            nll = -float(lp16[np.arange(len(tpos)), tgt].astype(np.float32).sum()) if len(tpos) else 0.0
            acc[c['domain']]['tokens'] += len(tpos); acc[c['domain']]['nll'] += nll
            print('TEACHER_CACHED', cid, c['domain'], 'nt', len(tpos), '%.0fs' % (time.time()-t0), flush=True)
            del lp16, top1
        del lps
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        ppl = math.exp(d['nll']/d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=ppl, quant_ppl=ppl,
                               delta_ppl_pct=0.0, kl_nats_per_token=0.0, top1_agreement_pct=100.0))
    toks = sum(d['tokens'] for d in acc.values()); nll = sum(d['nll'] for d in acc.values())
    ppl = math.exp(nll/toks)
    ov = dict(assistant_tokens=toks, bf16_ppl=ppl, quant_ppl=ppl, delta_ppl_pct=0.0,
              kl_nats_per_token=0.0, top1_agreement_pct=100.0)
    rec = dict(kind='model_run', model=args.model_label, model_path=str(BASE), model_format='qwen4_stream',
               mode=args.split, n_conversations=len(sel), manifest=args.manifest,
               manifest_sha256=manifest_sha, data_sha256=m['data_sha256'], teacher_cache=str(tc),
               is_teacher=True, per_domain=per_domain, overall=ov, wall_s=round(time.time()-t0,1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
               input_cache=str(in_cache), qwen4_assistant_tokens=sum(x['qwen4_tokens'] for x in encoded),
               canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
               n_batches=len(binfo), top1_ids_cached=True, backend='qwen4_stream_layermajor_v118')
    with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: rec[k] for k in ('model','mode','overall','wall_s','peak_vram_gib')}, indent=2), flush=True)

@torch.no_grad()
def run_welq(args):
    m, convs, df = load_manifest(args.manifest, None)
    sel = select_convs(m, convs, smoke=(args.split == 'smoke'))
    in_cache = IN_SMOKE if args.split == 'smoke' else IN_FULL
    compact = CE_SMOKE_NF4 if args.split == 'smoke' else CE_FULL_NF4
    tc = TC_SMOKE if args.split == 'smoke' else TC_FULL
    raw, encoded = load_input_cache(str(in_cache), sel)
    t0 = time.time()
    # use Qwen4StreamModel config/rotary only (no layer weights loaded from base)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16)
    dev = 'cuda:0'
    Wemb = load_embed_tokens(CKPT, device=dev, dtype=torch.bfloat16)
    binfo, hidden = prepare_batches(model, encoded, Wemb, dev, args.max_padded, args.max_batch)
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    weight_map = json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    for li in range(40):
        ld = torch.load(str(CKPT / f'layer_{li:02d}.pt'), map_location='cpu', weights_only=False)
        layer, lds = make_layer_from_packed(model.config, str(BASE), weight_map, li, ld, str(compact), device=dev, dtype=torch.bfloat16)
        del ld
        for bi, info in enumerate(binfo):
            h = hidden[bi].to(dev)
            out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                        conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
        del layer; gc.collect(); torch.cuda.empty_cache()
        print('WELQ layer', li, 'load %.1fs %.0fs' % (lds, time.time()-t0), flush=True)
    apply_mixer_packed(model.config, hidden, dev)
    lm_meta = json.load(open(CKPT / 'lm_head_meta.json'))
    Wlm = decode_lm_head_int6(CKPT, meta=lm_meta, device=dev, dtype=torch.bfloat16)
    acc = new_acc()
    hidden_by_id = {}
    for bi, info in enumerate(binfo):
        batch = info['batch']; tpos_b = [it['tpos'] for it in batch]
        lps = logprobs_hidden_batch(hidden[bi], tpos_b, Wlm, dev)
        for bi_i, (it, lp) in enumerate(zip(batch, lps)):
            accumulate_item(acc, it, lp, tc)
            if args.save_hidden:
                cid = it['conv']['id']; tpos = it['tpos']
                if tpos:
                    idx = torch.tensor([p-1 for p in tpos], dtype=torch.long)
                    hidden_by_id[cid] = hidden[bi][bi_i].index_select(0, idx).to(torch.bfloat16).cpu()
                else:
                    hidden_by_id[cid] = torch.zeros((0,2048), dtype=torch.bfloat16)
        del lps
    if args.save_hidden:
        torch.save(dict(hidden=hidden_by_id, input_cache=str(in_cache), split=args.split), str(WORK / f'hidden_{args.split}_welq118.pt'))
    pd, ov = finalize_acc(acc)
    rec = dict(kind='model_run', model=args.model_label, model_path=str(CKPT), model_format='qwen4_packed',
               mode=args.split, n_conversations=len(sel), manifest=args.manifest,
               manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
               data_sha256=m['data_sha256'], teacher_cache=str(tc), is_teacher=False,
               per_domain=pd, overall=ov, wall_s=round(time.time()-t0,1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
               input_cache=str(in_cache), qwen4_assistant_tokens=sum(x['qwen4_tokens'] for x in encoded),
               canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
               n_batches=len(binfo), compact_engram=str(compact), lm_head=lm_meta['chosen'],
               backend='qwen4_packed_layermajor118')
    with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: rec[k] for k in ('model','mode','overall','wall_s','peak_vram_gib')}, indent=2), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['teacher_cache','welq'], required=True)
    ap.add_argument('--split', choices=['smoke','full'], default='smoke')
    ap.add_argument('--model-label', default=None)
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-padded', type=int, default=16000)
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--save-hidden', action='store_true')
    args = ap.parse_args()
    if args.task == 'teacher_cache':
        run_teacher_cache(args)
    else:
        run_welq(args)
if __name__ == '__main__': main()
