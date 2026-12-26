"""CLI helpers for the NemoChonk-Nano-95B WELQ engine (exp146)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch


def load_tok(ckpt):
    try:
        from welq.models.registry import load_family_tokenizer
        tok, _tdir = load_family_tokenizer(ckpt)
        return tok
    except Exception:
        from transformers import AutoTokenizer
        ck = Path(ckpt)
        for cand in (ck / 'tokenizer', ck):
            if (cand / 'tokenizer.json').exists() or (cand / 'tokenizer_config.json').exists():
                return AutoTokenizer.from_pretrained(str(cand), trust_remote_code=True)
        return AutoTokenizer.from_pretrained(str(ck), trust_remote_code=True)


def encode_chat(tok, messages, add_generation_prompt=True):
    msgs = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = str(m.get('role', 'user'))
        content = m.get('content')
        if not isinstance(content, str):
            content = str(content if content is not None else '')
        msgs.append({'role': role, 'content': content})
    try:
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)
        return [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
    except Exception:
        lines = [f"{m['role']}: {m['content']}" for m in msgs]
        if add_generation_prompt:
            lines.append('assistant:')
        txt = '\n'.join(lines)
        return [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]


def sample_tok(logits, temperature=0.0, top_p=0.95, top_k=0, generator=None):
    if temperature is None or float(temperature) <= 0.0:
        return int(logits.argmax().item())
    x = logits.detach().float() / float(temperature)
    if top_k and int(top_k) > 0:
        k = min(int(top_k), x.numel())
        vv, ii = torch.topk(x, k)
        y = torch.full_like(x, float('-inf')); y[ii] = vv; x = y
    if top_p and 0.0 < float(top_p) < 1.0:
        vv, ii = torch.sort(x, descending=True)
        pr = torch.softmax(vv, -1); cum = torch.cumsum(pr, -1)
        mask = cum > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
        y = torch.full_like(x, float('-inf')); y[ii[keep]] = vv[keep]; x = y
    probs = torch.softmax(x, -1)
    return int(torch.multinomial(probs, 1, generator=generator).item())


@torch.no_grad()
def prompt_logits(eng, ids):
    logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
    return logits


@torch.no_grad()
def generate_text(eng, tok, ids, max_tokens, temperature=0.0, top_p=0.95, top_k=0,
                  graph=None, stop_ids=()):
    logits = prompt_logits(eng, ids)
    gen_seed = None
    generator = None
    if temperature and float(temperature) > 0.0:
        generator = torch.Generator(device=eng.dev)
        generator.manual_seed(int(time.time() * 1000) % (2 ** 31))
    cur = sample_tok(logits, temperature, top_p, top_k, generator)
    out = []
    for i in range(int(max_tokens)):
        if cur in stop_ids:
            break
        out.append(cur)
        if i + 1 >= int(max_tokens):
            break
        eng.step(cur, use_graph=bool(eng.captured if graph is None else graph))
        cur = sample_tok(eng.logits, temperature, top_p, top_k, generator)
    return out


def _make_engine(a, oc):
    from welq.engine.nemochonk_engine import NemoChonkEngine
    return NemoChonkEngine(
        a.checkpoint, max_ctx=a.max_ctx, kv_dtype=a.kv_dtype, verbose=False,
        offload=oc.mode, vram_budget_gb=oc.vram_budget_gb, ram_budget_gb=oc.ram_budget_gb,
        offload_cpu_threads=oc.cpu_threads, prefill_head_alias=oc.prefill_head_alias,
        engram_direct_io=oc.engram_direct_io, offload_experts=oc.experts_path,
        offload_admit_margin=oc.admit_margin, offload_policy=oc.policy,
        tokenizer_dir=getattr(a, 'model_dir', None) or None)


def run_main(argv=None):
    import argparse
    from welq.engine.offload.config import add_offload_args, config_from_args
    ap = argparse.ArgumentParser(prog='welq run (nemochonk)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--prompt', default='Hello')
    ap.add_argument('--max-tokens', type=int, default=32)
    ap.add_argument('--max-ctx', type=int, default=32768)
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4', 'fp32'], default='bf16')
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--raw-prompt', action='store_true',
                    help='Tokenize --prompt directly instead of applying a chat template')
    add_offload_args(ap)
    a = ap.parse_args(argv)
    oc = config_from_args(a)
    tok = load_tok(a.model_dir or a.checkpoint)
    t_load = time.perf_counter()
    eng = _make_engine(a, oc)
    eng.capture_graph(); eng.reset_state()
    load_s = time.perf_counter() - t_load
    if a.raw_prompt:
        ids = [int(x) for x in tok(a.prompt, add_special_tokens=True)['input_ids']]
    else:
        ids = encode_chat(tok, [{'role': 'user', 'content': a.prompt}], add_generation_prompt=True)
    if not ids:
        raise SystemExit('prompt encoded to zero tokens')
    if len(ids) > a.max_ctx:
        raise SystemExit(f'prompt is {len(ids)} tokens > --max-ctx {a.max_ctx}')
    eos = int(getattr(tok, 'eos_token_id', None) or 2)
    t0 = time.perf_counter()
    logits = prompt_logits(eng, ids)
    tok0 = int(logits.argmax().item())
    prefill_s = time.perf_counter() - t0
    gen = []
    cur = tok0
    decode_s = 0.0
    for i in range(a.max_tokens):
        if cur == eos:
            break
        gen.append(cur)
        if i + 1 < a.max_tokens:
            td = time.perf_counter()
            eng.step(cur, use_graph=eng.captured)
            decode_s += time.perf_counter() - td
            cur = eng.get_argmax()
    text = tok.decode(gen, skip_special_tokens=True)
    print(f'checkpoint: {a.checkpoint}')
    print(f'family: nemochonk  kv_dtype: {a.kv_dtype}  max_ctx: {a.max_ctx}  prompt_tokens: {len(ids)}')
    print(f'response: {text}')
    print(f'prefill: {len(ids) / max(prefill_s, 1e-9):.1f} tok/s ({len(ids)} tokens in {prefill_s:.3f} s)')
    if decode_s > 0:
        print(f'decode: {max(1, len(gen) - 1) / decode_s:.1f} tok/s ({len(gen)} tokens in {decode_s:.3f} s)')
    v = eng.vram_gib()
    print(f"vram: {v['alloc']:.3f} GiB allocated, {v['reserved']:.3f} GiB reserved, "
          f"{v['peak_alloc']:.3f} GiB peak alloc, {v['peak_reserved']:.3f} GiB peak reserved")
    st = eng.offload_stats()
    print('offload: ' + json.dumps({k: st[k] for k in st if k in (
        'offload_mode', 'adaptive_hit_pct', 'n_hits', 'n_misses', 'vram_gib', 'rss_gib')},
        sort_keys=True))
    if a.bench:
        n = 16
        cur = tok0
        tw = time.perf_counter()
        for _ in range(n):
            eng.step(cur, use_graph=eng.captured)
            cur = eng.get_argmax()
        torch.cuda.synchronize()
        bw = time.perf_counter() - tw
        print(f'bench: decode wall {n / bw:.2f} tok/s  load {load_s:.2f} s')
        print(f"bench: peak_vram {torch.cuda.max_memory_allocated() / 2**30:.3f} GiB alloc / "
              f"{torch.cuda.max_memory_reserved() / 2**30:.3f} GiB reserved")
    return 0


def serve_main(argv=None):
    import argparse
    from welq.engine.offload.config import add_offload_args, config_from_args
    from welq.engine.nemochonk_server import run_nemochonk_server
    ap = argparse.ArgumentParser(prog='welq serve (nemochonk)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--model-dir', default=None)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8080)
    ap.add_argument('--max-ctx', type=int, default=32768)
    ap.add_argument('--kv-dtype', choices=['bf16', 'fp8', 'int4', 'fp32'], default='bf16')
    ap.add_argument('--default-max-tokens', type=int, default=512)
    ap.add_argument('--max-tokens', type=int, default=4096)
    ap.add_argument('--lookup', action='store_true', help='Enable exp152 universal suffix lookup hooks')
    add_offload_args(ap)
    a, _unknown = ap.parse_known_args(argv)
    return run_nemochonk_server(a)
