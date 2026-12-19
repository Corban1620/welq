"""exp133 Step 2C: Dual-Anchor PrefixStateCache 3-branch OpenCode-style test
(system+tools anchor + latest Turn-1 end state) with server TTFT and direct logits parity."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt133/scripts')]
import torch
from common133 import (V127, MTP, RES, ServerHandle, append)
from welq.engine.qwen4_engine import Qwen4Engine, PrefixStateCache, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer, _load_encoder
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_dual_anchor133.jsonl'
TOOLS = [
    {'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file',
     'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}},
                    'required': ['path']}}},
    {'type': 'function', 'function': {'name': 'apply_patch', 'description': 'Apply a unified diff',
     'parameters': {'type': 'object', 'properties': {'patch': {'type': 'string'}},
                    'required': ['patch']}}},
]


def sys_prompt():
    base = ("You are OpenCode, an agentic coding assistant. Follow instructions carefully. "
            "Inspect files before editing, prefer minimal safe diffs, and report tests. ")
    return base + ("Maintain accurate context, inspect repository structure, avoid speculative changes, "
                   "and keep responses concise while explaining important decisions. ") * 75


def messages_for(user_text, prev=None):
    msgs = [{'role': 'system', 'content': sys_prompt()}]
    if prev:
        msgs.extend(prev)
    msgs.append({'role': 'user', 'content': user_text})
    return msgs


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=18952)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps()
    md = resolve_model_dir(V127)
    tok = load_qwen4_tokenizer(md)
    enc, _ign = _load_encoder(tok)
    sys_text = sys_prompt()
    u_turn1 = ('Turn 1: Describe a clear five-step workflow for benchmarking a Python function. '
               'Use a numbered plain-prose answer without code fences.')
    u_edit = ('Turn 1 edited: Describe a clear five-step workflow for setting up a new Python project. '
              'Use a numbered plain-prose answer without code fences.')
    u_turn2 = 'Turn 2: In one concise sentence, summarize the first two steps above.'
    msgs_sys = [{'role': 'system', 'content': sys_text}]
    segs_s = enc.encode(msgs_sys, TOOLS, add_generation_prompt=False, reasoning_effort='off')
    ids_s = [int(x) for x in enc.to_tokens(segs_s)]
    fullA = enc.render_tokens(messages_for(u_turn1), tools=TOOLS, add_generation_prompt=True,
                              reasoning_effort='off')
    fullB = enc.render_tokens(messages_for(u_edit), tools=TOOLS, add_generation_prompt=True,
                              reasoning_effort='off')
    lcp = 0
    while lcp < min(len(ids_s), len(fullA)) and ids_s[lcp] == fullA[lcp]:
        lcp += 1
    anchor_len = lcp if 64 <= lcp < len(fullA) else 0
    append(OUT, dict(kind='dual_anchor_setup133',
                     system_tools_tokens=len(ids_s), turn1_tokens=len(fullA),
                     edited_turn1_tokens=len(fullB), anchor_len=anchor_len,
                     tools_count=len(TOOLS)))
    srv = ServerHandle(args.port, [], log_name='step2_dual_anchor133_server.log')
    try:
        base = dict(model='qwen4-35b-welq', tools=TOOLS, messages=None, reasoning_effort='off',
                    temperature=0.0, max_tokens=32, stream=True)
        def ask(msgs):
            b = dict(base); b['messages'] = msgs
            r = srv.post_sse(b)
            return r
        # 1) cold edited-Turn1 reference (no cache yet)
        r_ref = ask(messages_for(u_edit))
        # 2) Turn 1 original -> creates system+tools anchor + latest
        r_t1 = ask(messages_for(u_turn1))
        # 3) edited/retried Turn 1 -> must hit the system+tools anchor
        r_edit = ask(messages_for(u_edit))
        # 4) Turn 2 -> latest Turn-1 end state
        prev = [{'role': 'user', 'content': u_edit},
                {'role': 'assistant', 'content': r_edit['content']}]
        r_t2 = ask(messages_for(u_turn2, prev))
        h = srv.health()
        ct_ref = int((r_ref.get('usage') or {}).get('completion_tokens', 0))
        ct_edit = int((r_edit.get('usage') or {}).get('completion_tokens', 0))
        cached_edit = int((r_edit.get('usage') or {}).get('cached_tokens', 0))
        cached_t1 = int((r_t1.get('usage') or {}).get('cached_tokens', 0))
        cached_t2 = int((r_t2.get('usage') or {}).get('cached_tokens', 0))
        # exact greedy token parity: server outputs should be identical text + 32 tokens
        match_tokens = 32 if (r_edit['content'] == r_ref['content'] and ct_edit == ct_ref == 32) else 0
        speedup = (r_ref['ttft_ms'] / max(r_edit['ttft_ms'], 1e-6)) if r_ref.get('ttft_ms') and r_edit.get('ttft_ms') else 0.0
        rec_srv = dict(kind='dual_anchor_server133', cold_edited_ttft_ms=r_ref.get('ttft_ms'),
                       turn1_ttft_ms=r_t1.get('ttft_ms'),
                       edited_retry_ttft_ms=r_edit.get('ttft_ms'),
                       turn2_ttft_ms=r_t2.get('ttft_ms'),
                       cold_edited_cached_tokens=int((r_ref.get('usage') or {}).get('cached_tokens', 0)),
                       turn1_cached_tokens=cached_t1,
                       edited_retry_cached_tokens=cached_edit,
                       turn2_cached_tokens=cached_t2,
                       edited_ttft_speedup=round(speedup, 3),
                       edited_match_tokens=match_tokens, edited_total_tokens=32,
                       edited_content_equal=bool(r_edit['content'] == r_ref['content']),
                       turn1_completion_tokens=int((r_t1.get('usage') or {}).get('completion_tokens', 0)),
                       turn2_completion_tokens=int((r_t2.get('usage') or {}).get('completion_tokens', 0)),
                       prompt_tokens=len(fullA), anchor_len=anchor_len,
                       health={k: h.get(k) for k in ('prefix_cache_hits', 'prefix_cache_misses',
                                                     'prefix_cache_saves', 'prefix_cache_anchor_hits',
                                                     'prefix_cache_latest_hits', 'prefix_last_hit_kind',
                                                     'prefix_last_hit_tokens')},
                       pass_all=bool(cached_edit >= 1400 and speedup >= 4.0 and
                                     match_tokens == 32 and r_edit['content'] == r_ref['content'] and
                                     cached_t2 > cached_edit))
        append(OUT, rec_srv)
        print('[dual133] server', {k: rec_srv[k] for k in ('cold_edited_ttft_ms','edited_retry_ttft_ms',
              'edited_ttft_speedup','edited_retry_cached_tokens','turn2_cached_tokens','edited_match_tokens')}, flush=True)
    finally:
        srv.stop()

    # ---- direct engine logits max_abs == 0.0 + 32/32 greedy parity on anchor retry ----
    gc.collect(); torch.cuda.empty_cache()
    eng = Qwen4Engine(str(V127), max_ctx=4096, kv_dtype='int4', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, MTP, max_ctx=4096, kv_mode=3, verbose=False)
    sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
    sess.prewarm(); sess.ver.release_backup_buffers(); torch.cuda.empty_cache()
    cache = PrefixStateCache(eng, max_slots=2)
    # cold reference for edited prompt uses the same cold split prefill path as the server
    ref_cache = PrefixStateCache(eng, max_slots=2)
    eng.reset_state(); mtp.reset_state(); sess.pending = None
    sess.prefill_cached(fullB, chunk_size=256, cache=ref_cache, snapshot_split=anchor_len,
                        sync=True, sample=False)
    logits_ref = eng.get_logits_cpu().clone()
    toks_ref = []; cur = int(eng.get_argmax())
    for _ in range(32):
        toks_ref.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
    # cold Turn 1 populates anchor + latest via MTP session cache
    eng.reset_state(); mtp.reset_state(); sess.pending = None; cache.clear()
    sess.prefill_cached(fullA, chunk_size=256, cache=cache, snapshot_split=anchor_len,
                        sync=True, sample=False)
    slot_find = cache.find(fullB, mtp=mtp)
    cached_len = int(slot_find['tokens'].shape[0]) if slot_find is not None else 0
    sess.prefill_cached(fullB, chunk_size=256, cache=cache, snapshot_split=anchor_len,
                        sync=True, sample=False)
    logits_cached = eng.get_logits_cpu().clone()
    max_abs = float((logits_cached - logits_ref).abs().max())
    cos = float(torch.nn.functional.cosine_similarity(logits_cached, logits_ref, dim=0))
    # greedy 32 tokens after cached prefill (engine K=0 graph)
    eng.capture_h_stack = False
    toks_cached = []; cur = int(eng.get_argmax())
    for _ in range(32):
        toks_cached.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
    match = int(sum(1 for a, b in zip(toks_ref, toks_cached) if a == b))
    rec_dir = dict(kind='dual_anchor_direct133', ckpt='v127', max_ctx=4096, kv_dtype='int4',
                   anchor_len=anchor_len, cached_tokens=cached_len,
                   logits_cos=cos, logits_max_abs=max_abs,
                   greedy_match_tokens=match, greedy_total_tokens=32,
                   pass_all=bool(cached_len >= 1400 and max_abs == 0.0 and match == 32 and cos >= 1.0 - 1e-12))
    append(OUT, rec_dir)
    print('[dual133] direct', {k: rec_dir[k] for k in ('cached_tokens','logits_max_abs','greedy_match_tokens')}, flush=True)
    del sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
