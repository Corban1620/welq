#!/usr/bin/env python3
"""WELQ public deterministic zero-leakage 11-domain assistant-token KL benchmark.

Mia-protocol metrics on scored assistant tokens:
  * full-vocab teacher-forced KL(P_bf16 || P_quant) in nats/token
  * Top-1 agreement % against BF16 teacher
  * BF16 PPL, Quant PPL, delta PPL % (quant relative to BF16)
  * token-weighted overall across 11 domains
Dataset is frozen in welq/eval/MANIFEST.json + data/mia11_full.jsonl with source
dataset IDs/splits/revisions/SHA256 and per-prompt SHA256 hashes.

Two-pass execution avoids loading two 8B models in 16 GB VRAM:
  1) --cache-teacher --smoke|--full     writes per-conversation teacher logprobs
  2) --model <path|name> --teacher-cache <dir> --smoke|--full  scores any model
A model named teacher_bf16 can also be run directly without cache (PPL only).
"""
from __future__ import annotations
import sys, os, json, argparse, time, math, hashlib, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from welq.eval.chat_format import load_tokenizer, encode_conversation

EVAL_DIR = ROOT / 'welq' / 'eval'
DEFAULT_MANIFEST = EVAL_DIR / 'MANIFEST.json'
DEFAULT_MODELS = {
    'teacher_bf16': Path(os.environ.get('WELQ_TEACHER_BF16', str(ROOT / 'models' / 'Qwen3-8B-BF16'))),
    'welq_v113': Path(os.environ.get('WELQ_V113_MODEL', str(ROOT / 'models' / 'model_v113'))),
    'stock_exl3': Path(os.environ.get('WELQ_STOCK_EXL3', str(ROOT / 'models' / 'model_exl3_hf'))),
}
DOMAINS = ['Tools (Parallel)', 'Tools (Single)', 'Code Generation', 'Mathematics', 'Code Editing',
           'Tools (Multi-Step)', 'General Chat', 'Tools (No-Call)', 'Multi-Turn Chat',
           'Agentic Coding', 'Short Chat']


def load_manifest(manifest_path, data_path=None):
    mp = Path(manifest_path)
    m = json.loads(mp.read_text())
    df = (ROOT / m['data_file']) if data_path is None else Path(data_path)
    raw = df.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != m['data_sha256']:
        raise RuntimeError(f'data SHA256 mismatch: manifest {m["data_sha256"]} != file {sha}')
    convs = [json.loads(l) for l in raw.decode('utf-8').splitlines() if l.strip()]
    assert len(convs) == m['n_conversations']
    for c in convs:
        assert m['prompt_hashes'][c['id']] == c['prompt_sha256']
    return m, convs, df


def select_convs(m, convs, smoke=False, limit=None, ids=None):
    if ids:
        want = set(ids.split(',')) if isinstance(ids, str) else set(ids)
        sel = [c for c in convs if c['id'] in want]
    elif smoke:
        want = set(m['smoke_ids'])
        sel = [c for c in convs if c['id'] in want]
    else:
        sel = list(convs)
    if limit:
        sel = sel[:limit]
    return sel


def resolve_model(name):
    p = Path(name)
    if p.exists():
        return p
    if name in DEFAULT_MODELS:
        return DEFAULT_MODELS[name]
    return Path(name)


def load_model(path):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16,
                                                  device_map='auto', low_cpu_mem_usage=True)
    model.eval()
    return model


def model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device('cuda:0')


def target_logits_for_conv(model, ids, tpos):
    dev = model_device(model)
    inp = torch.tensor([ids], dtype=torch.long, device=dev)
    with torch.inference_mode():
        out = model(input_ids=inp, use_cache=False)
    logits = out.logits[0]
    idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=logits.device)
    sel = logits.index_select(0, idx).float()
    del out, logits, inp
    gc.collect()
    torch.cuda.empty_cache()
    return sel


def cache_teacher(args):
    m, convs, df = load_manifest(args.manifest, args.data)
    sel = select_convs(m, convs, smoke=args.smoke, limit=args.limit, ids=args.ids)
    tok = load_tokenizer(args.tokenizer, use_fast=True)
    cache_dir = Path(args.teacher_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmodel = resolve_model(args.teacher_model or str(DEFAULT_MODELS['teacher_bf16']))
    model = load_model(tmodel)
    t00 = time.time()
    ntok = 0
    done = 0
    np_dtype = np.float32 if args.teacher_cache_dtype == 'float32' else np.float16
    for c in sel:
        ids, mask, ph = encode_conversation(tok, c['messages'])
        assert ph == c['prompt_sha256'], (c['id'], 'prompt hash mismatch')
        tpos = [i for i, x in enumerate(mask) if x]
        assert len(tpos) == c['assistant_tokens'], (c['id'], len(tpos), c['assistant_tokens'])
        npz = cache_dir / f'{c["id"]}.npy'
        meta = cache_dir / f'{c["id"]}.json'
        if npz.exists() and meta.exists() and not args.overwrite_teacher_cache:
            mm = np.load(npz, mmap_mode='r')
            if mm.shape[0] == len(tpos):
                ntok += len(tpos)
                done += 1
                print('cache exists', c['id'], mm.shape, '%.0fs' % (time.time() - t00), flush=True)
                continue
        sel_logits = target_logits_for_conv(model, ids, tpos)
        lp = torch.log_softmax(sel_logits, -1)
        lp = lp.to(torch.float32 if np_dtype == np.float32 else torch.float16).cpu().numpy()
        np.save(npz, lp)
        meta.write_text(json.dumps(dict(
            id=c['id'], prompt_sha256=ph, n_tokens=len(tpos), shape=list(lp.shape),
            dtype=str(np_dtype), manifest_sha256=args.manifest_sha or '',
            teacher_model=str(tmodel),
            tokens_sha256=hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest())))
        ntok += len(tpos)
        done += 1
        print('CACHED', c['id'], c['domain'], 'tokens', len(tpos), 'seq', len(ids),
              '%.0fs' % (time.time() - t00), flush=True)
        del sel_logits, lp
        gc.collect()
        torch.cuda.empty_cache()
    print('TEACHER CACHE DONE convs', done, 'tokens', ntok, 'wall_s %.0f' % (time.time() - t00), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def score_model(args):
    m, convs, df = load_manifest(args.manifest, args.data)
    sel = select_convs(m, convs, smoke=args.smoke, limit=args.limit, ids=args.ids)
    tok = load_tokenizer(args.tokenizer, use_fast=True)
    mpath = resolve_model(args.model)
    cache_dir = Path(args.teacher_cache) if args.teacher_cache else None
    is_teacher = ('teacher' in str(args.model).lower() and
                  ('bf16' in str(args.model).lower() or args.model == 'teacher_bf16'))
    if not is_teacher and (cache_dir is None or not cache_dir.exists()):
        raise SystemExit('Non-teacher scoring requires --teacher-cache directory from --cache-teacher pass')
    model = load_model(mpath)
    t00 = time.time()
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}
    for c in sel:
        ids, mask, ph = encode_conversation(tok, c['messages'])
        assert ph == c['prompt_sha256'], (c['id'], 'prompt hash mismatch')
        tpos = [i for i, x in enumerate(mask) if x]
        assert len(tpos) == c['assistant_tokens'], (c['id'], len(tpos), c['assistant_tokens'])
        tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        sel_q = target_logits_for_conv(model, ids, tpos)
        q_lp = torch.log_softmax(sel_q, -1).cpu()
        if is_teacher:
            t_np = q_lp.numpy()
        else:
            npz = cache_dir / f'{c["id"]}.npy'
            assert npz.exists(), f'missing teacher cache {npz}'
            t_np = np.load(npz, mmap_mode='r')
            assert t_np.shape[0] == len(tpos), (c['id'], t_np.shape, len(tpos))
        nt = len(tpos)
        kl_sum = 0.0
        nll_t = 0.0
        nll_q = 0.0
        top1 = 0
        CH = max(16, min(128, nt))
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            if not is_teacher:
                # re-normalise fp16-rounded teacher logprobs to a valid distribution
                tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            ql = q_lp[a:b].float()
            tp = torch.exp(tl)
            kl_sum += float((tp * (tl - ql)).sum())
            tt = tgt[a:b]
            nll_t += float(-tl.gather(1, tt.unsqueeze(1)).sum())
            nll_q += float(-ql.gather(1, tt.unsqueeze(1)).sum())
            top1 += int((ql.argmax(-1) == tl.argmax(-1)).sum())
        d = acc[c['domain']]
        d['tokens'] += nt
        d['kl_sum'] += kl_sum
        d['nll_teacher'] += nll_t
        d['nll_quant'] += nll_q
        d['top1'] += top1
        del sel_q, q_lp
        gc.collect()
        torch.cuda.empty_cache()
        print('SCORED', c['id'], c['domain'], 'nt', nt, 'kl/tok %.5f' % (kl_sum / nt),
              '%.0fs' % (time.time() - t00), flush=True)
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0:
            continue
        bf_ppl = math.exp(d['nll_teacher'] / d['tokens'])
        q_ppl = math.exp(d['nll_quant'] / d['tokens'])
        per_domain.append(dict(
            domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf_ppl, quant_ppl=q_ppl,
            delta_ppl_pct=100.0 * (q_ppl / bf_ppl - 1.0),
            kl_nats_per_token=d['kl_sum'] / d['tokens'],
            top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values())
    nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values())
    top1 = sum(d['top1'] for d in acc.values())
    overall = dict(
        assistant_tokens=toks, bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
        delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0),
        kl_nats_per_token=kl_sum / toks, top1_agreement_pct=100.0 * top1 / toks)
    rec = dict(
        kind='model_run', model=str(args.model), model_path=str(mpath),
        mode='smoke' if args.smoke else 'full', n_conversations=len(sel),
        manifest=str(args.manifest),
        manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        data_sha256=m['data_sha256'], teacher_cache=str(cache_dir) if cache_dir else None,
        is_teacher=is_teacher, per_domain=per_domain, overall=overall,
        wall_s=round(time.time() - t00, 1))
    if args.out:
        oe = Path(args.out)
        oe.parent.mkdir(parents=True, exist_ok=True)
        with open(oe, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=2, sort_keys=True), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()



# ---------------- Qwen4 / ExLlamaV3 validation backends (exp115+) ----------------
def load_input_cache(path, sel):
    """Load pre-tokenized inputs (official Qwen4 chat template) and verify prompt hashes."""
    raw = json.loads(Path(path).read_text())
    items = {x['id']: x for x in raw['items']}
    out = []
    for c in sel:
        assert c['id'] in items, f'missing input cache for {c["id"]}'
        x = items[c['id']]
        assert x['prompt_sha256'] == c['prompt_sha256'], (c['id'], 'input cache prompt hash mismatch')
        out.append(dict(conv=c, ids=list(x['ids']), tpos=list(x['tpos']),
                        canonical_tokens=x.get('canonical_assistant_tokens'),
                        qwen4_tokens=x.get('qwen4_assistant_tokens', len(x['tpos']))))
    return raw, out


def _cache_paths(cache_dir, cid):
    d = Path(cache_dir)
    return d / f'{cid}.npy', d / f'{cid}.json'


def _save_teacher_cache(cache_dir, cid, lp, ph, meta_extra):
    d = Path(cache_dir); d.mkdir(parents=True, exist_ok=True)
    npz, meta = _cache_paths(cache_dir, cid)
    np.save(npz, lp)
    m = dict(id=cid, prompt_sha256=ph, n_tokens=int(lp.shape[0]), shape=list(lp.shape),
             dtype=str(lp.dtype), **meta_extra)
    meta.write_text(json.dumps(m, sort_keys=True))


def _accumulate_scores(encoded, q_logprobs_list, teacher_logprobs_list, is_teacher, out_dtype):
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}
    for item, q_np, t_np in zip(encoded, q_logprobs_list, teacher_logprobs_list):
        c = item['conv']; tpos = item['tpos']; ids = item['ids']; nt = len(tpos)
        q_lp = torch.from_numpy(np.asarray(q_np).astype(np.float32 if out_dtype == np.float32 else np.float16)).float()
        t_lp = torch.from_numpy(np.asarray(t_np).astype(np.float32 if out_dtype == np.float32 else np.float16)).float()
        if not is_teacher:
            t_lp = t_lp - torch.logsumexp(t_lp, dim=1, keepdim=True)
        tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        kl_sum = 0.0; nll_t = 0.0; nll_q = 0.0; top1 = 0
        CH = max(16, min(128, nt))
        tp = torch.exp(t_lp)
        for a in range(0, nt, CH):
            b = min(nt, a + CH)
            tl = t_lp[a:b]; ql = q_lp[a:b]; tt = tgt[a:b]
            kl_sum += float((tp[a:b] * (tl - ql)).sum())
            nll_t += float(-tl.gather(1, tt.unsqueeze(1)).sum())
            nll_q += float(-ql.gather(1, tt.unsqueeze(1)).sum())
            top1 += int((ql.argmax(-1) == tl.argmax(-1)).sum())
        d = acc[c['domain']]
        d['tokens'] += nt; d['kl_sum'] += kl_sum; d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_teacher'] / d['tokens']); q = math.exp(d['nll_quant'] / d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0 * (q / bf - 1.0),
                               kl_nats_per_token=d['kl_sum'] / d['tokens'],
                               top1_agreement_pct=100.0 * d['top1'] / d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    overall = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t / toks), quant_ppl=math.exp(nll_q / toks),
                   delta_ppl_pct=100.0 * (math.exp(nll_q / toks) / math.exp(nll_t / toks) - 1.0),
                   kl_nats_per_token=kl_sum / toks, top1_agreement_pct=100.0 * top1 / toks)
    return per_domain, overall


def _write_run_record(args, m, sel, per_domain, overall, model_path, is_teacher, cache_dir, wall_s, extra):
    rec = dict(kind='model_run', model=args.model_label or str(args.model), model_path=str(model_path),
               model_format=args.model_format, mode='smoke' if args.smoke else 'full',
               n_conversations=len(sel), manifest=str(args.manifest),
               manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
               data_sha256=m['data_sha256'], teacher_cache=str(cache_dir) if cache_dir else None,
               is_teacher=is_teacher, per_domain=per_domain, overall=overall,
               wall_s=round(wall_s, 1), **extra)
    if args.out:
        oe = Path(args.out); oe.parent.mkdir(parents=True, exist_ok=True)
        with open(oe, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=2, sort_keys=True), flush=True)
    return rec


def score_qwen4_stream(args):
    """BF16 teacher/student via layer-at-a-time streaming Qwen4 evaluator (<=12 GB VRAM)."""
    from welq.models.qwen4_stream import Qwen4StreamModel
    m, convs, df = load_manifest(args.manifest, args.data)
    sel = select_convs(m, convs, smoke=args.smoke, limit=args.limit, ids=args.ids)
    raw_in, encoded = load_input_cache(args.input_cache, sel)
    mpath = resolve_model(args.model)
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    model = Qwen4StreamModel(str(mpath), device='cuda:0', dtype=torch.bfloat16,
                             override_dir=getattr(args, 'override_safetensors', None),
                             engram_int4=bool(getattr(args, 'engram_int4', False)),
                             compact_engram_dir=getattr(args, 'compact_engram', None))
    t0 = time.time()
    is_teacher = bool(getattr(args, 'is_teacher', False) or args.cache_teacher or ('bf16' in str(args.model).lower()))
    # group into padded batches by length
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []; max_pad = int(getattr(args, 'max_padded_tokens', 20000)); max_b = int(getattr(args, 'max_batch', 8))
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > max_pad or len(cand) > max_b):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur: batches.append(cur)
    torch.cuda.reset_peak_memory_stats()
    eos = int(getattr(model.config, 'eos_token_id', 248044) or 248044)
    if isinstance(eos, list): eos = eos[0]
    q_all = []; t_all = []
    by_id = {}
    for batch in batches:
        Tmax = max(len(it['ids']) for it in batch)
        ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
        am = torch.zeros((len(batch), Tmax), dtype=torch.long)
        for bi, it in enumerate(batch):
            L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
        hidden = model.forward_hidden(ids, attention_mask=am, return_hidden_states=False)
        tpos_b = [it['tpos'] for it in batch]
        lps = model.lm_head_logprobs(hidden, tpos_b, dtype=np.float16)
        for it, lp in zip(batch, lps):
            cid = it['conv']['id']; ph = it['conv']['prompt_sha256']
            if args.cache_teacher:
                _save_teacher_cache(args.teacher_cache, cid, lp, ph, dict(
                    manifest_sha256=args.manifest_sha or '', teacher_model=str(mpath),
                    tokenizer_kind='qwen4', tokens_sha256=hashlib.sha256(
                        np.asarray(it['ids'], dtype=np.int64).tobytes()).hexdigest()))
            by_id[cid] = dict(q_np=lp, t_np=lp if is_teacher else None)
            print('STREAMED', cid, it['conv']['domain'], 'nt', len(it['tpos']), 'seq', len(it['ids']),
                  '%.0fs' % (time.time() - t0), flush=True)
        del hidden, lps
    peak = torch.cuda.max_memory_allocated() / 2**30
    wall = time.time() - t0
    # assemble in selected order, reading teacher cache when student
    q_list = []; t_list = []
    for it in encoded:
        cid = it['conv']['id']; d = by_id[cid]
        q_list.append(d['q_np'])
        if is_teacher:
            t_list.append(d['t_np'])
        else:
            npz = Path(args.teacher_cache) / f'{cid}.npy'
            assert npz.exists(), f'missing teacher cache {npz}'
            t_list.append(np.load(npz, mmap_mode='r'))
    pd, ov = _accumulate_scores(encoded, q_list, t_list, is_teacher, np.float16)
    _write_run_record(args, m, sel, pd, ov, mpath, is_teacher, args.teacher_cache if args.cache_teacher else None,
                      wall, dict(peak_vram_gib=round(peak, 3), input_cache=str(args.input_cache),
                                 qwen4_assistant_tokens=sum(x['qwen4_tokens'] for x in encoded),
                                 canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
                                 n_batches=len(batches)))
    del model; gc.collect(); torch.cuda.empty_cache()


def score_exllamav3(args):
    """Score Mia EXL3 checkpoint using the existing q4_35b patched ExLlamaV3 Qwen4 fork."""
    m, convs, df = load_manifest(args.manifest, args.data)
    sel = select_convs(m, convs, smoke=args.smoke, limit=args.limit, ids=args.ids)
    raw_in, encoded = load_input_cache(args.input_cache, sel)
    mpath = resolve_model(args.model)
    repo = Path(getattr(args, 'exllama_repo', '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3'))
    if str(repo) not in sys.path: sys.path.insert(0, str(repo))
    import argparse as _argparse
    import exllamav3
    from exllamav3 import model_init
    parser = _argparse.ArgumentParser(); model_init.add_args(parser, cache=True)
    a = parser.parse_args(['-m', str(mpath), '-cs', str(getattr(args, 'exllama_cache_size', 256)), '-nw'])
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    model, config, cache, ex_tok = res[:4]
    t0 = time.time()
    is_teacher = bool(getattr(args, 'is_teacher', False))
    torch.cuda.reset_peak_memory_stats()
    q_all = []; t_all = []
    try:
        for it in encoded:
            cid = it['conv']['id']; ids = it['ids']; tpos = it['tpos']
            inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
            with torch.inference_mode():
                out = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
            idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=out.device)
            sel_logits = out[0].index_select(0, idx).float()
            lp = torch.log_softmax(sel_logits, dim=-1).to(torch.float16).cpu().numpy()
            del out, sel_logits, inp
            gc.collect(); torch.cuda.empty_cache()
            if args.cache_teacher:
                _save_teacher_cache(args.teacher_cache, cid, lp, it['conv']['prompt_sha256'], dict(
                    manifest_sha256=args.manifest_sha or '', teacher_model=str(mpath),
                    tokenizer_kind='qwen4', tokens_sha256=hashlib.sha256(
                        np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()))
            q_all.append(lp)
            if is_teacher:
                t_all.append(lp)
            else:
                npz = Path(args.teacher_cache) / f'{cid}.npy'
                assert npz.exists(), f'missing teacher cache {npz}'
                t_all.append(np.load(npz, mmap_mode='r'))
            print('EXL3', cid, it['conv']['domain'], 'nt', len(tpos), 'seq', len(ids), '%.0fs' % (time.time() - t0), flush=True)
    finally:
        peak = torch.cuda.max_memory_allocated() / 2**30
        try: model.unload()
        except Exception: pass
        gc.collect(); torch.cuda.empty_cache()
    pd, ov = _accumulate_scores(encoded, q_all, t_all, is_teacher, np.float16)
    _write_run_record(args, m, sel, pd, ov, mpath, is_teacher, args.teacher_cache if args.cache_teacher else None,
                      time.time() - t0, dict(peak_vram_gib=round(peak, 3), input_cache=str(args.input_cache),
                                             qwen4_assistant_tokens=sum(x['qwen4_tokens'] for x in encoded),
                                             canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
                                             backend='exllamav3-q4_35b'))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    ap.add_argument('--data', default=None)
    ap.add_argument('--tokenizer', default=str(DEFAULT_MODELS['welq_v113']))
    ap.add_argument('--smoke', action='store_true', help='use manifest smoke subset (~15k assistant tokens)')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--cache-teacher', action='store_true')
    ap.add_argument('--teacher-cache', default=None)
    ap.add_argument('--teacher-cache-dtype', default='float16', choices=['float16', 'float32'])
    ap.add_argument('--overwrite-teacher-cache', action='store_true')
    ap.add_argument('--teacher-model', default=str(DEFAULT_MODELS['teacher_bf16']))
    ap.add_argument('--model', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--manifest-sha', default=None)
    ap.add_argument('--input-cache', default=None)
    ap.add_argument('--model-format', default='transformers', choices=['transformers', 'exllamav3', 'qwen4_stream'])
    ap.add_argument('--model-label', default=None)
    ap.add_argument('--exllama-repo', default='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
    ap.add_argument('--is-teacher', action='store_true')
    ap.add_argument('--max-padded-tokens', type=int, default=20000)
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--override-safetensors', default=None)
    ap.add_argument('--engram-int4', action='store_true')
    ap.add_argument('--compact-engram', default=None)
    ap.add_argument('--exllama-cache-size', type=int, default=256)
    args = ap.parse_args()
    if args.model_format == 'qwen4_stream':
        if not args.model: raise SystemExit('--model required')
        score_qwen4_stream(args)
    elif args.model_format == 'exllamav3':
        if not args.model: raise SystemExit('--model required')
        score_exllamav3(args)
    elif args.cache_teacher:
        cache_teacher(args)
    else:
        if not args.model:
            raise SystemExit('--model is required unless --cache-teacher')
        score_model(args)


if __name__ == '__main__':
    main()
