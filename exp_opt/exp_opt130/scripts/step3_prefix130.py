"""exp130 Step 3: PrefixStateCache equivalence + TTFT on v127 bf16 & fp8, and
v127+MTP+PrefixStateCache ctx32768 fp8 VRAM gate (<=15.2 GiB)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt130/scripts')]
import torch
from common130 import V127, MTP, RES, cmp_logits
from welq.engine.qwen4_engine import Qwen4Engine, PrefixStateCache, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step3_prefix130.jsonl'


def dialogue_ids(tok, min_len=9000):
    parts = []
    for i in range(120):
        parts.append(
            f"User: Please review function step_{i} in module tools/agent.py. It reads a JSON config, "
            f"validates paths, and calls the retry helper when the HTTP response is not successful. "
            f"Suggest a concise fix.\n"
            f"Assistant: In step_{i}, check the status code before parsing JSON, ensure the temporary "
            f"directory exists, and return an explicit error when the schema version is unsupported. "
            f"Add a unit test covering timeout and malformed payload cases.\n")
    ids = [int(x) for x in tok.encode(''.join(parts), add_special_tokens=False)]
    assert len(ids) >= min_len, len(ids)
    return ids


@torch.no_grad()
def run_proof(ids, out, ckpts):
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    ids = dialogue_ids(tok)
    for kv in ('bf16', 'fp8'):
        t0 = time.time()
        eng = Qwen4Engine(str(V127), max_ctx=12288, kv_dtype=kv, verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        mtp = Qwen4MTP(eng, MTP, max_ctx=12288, kv_mode=1, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        cache = PrefixStateCache(eng, max_slots=2)
        # one-time warmup of graphs/allocations (does not populate cache)
        sess.prefill_cached(ids[:300], chunk_size=256, cache=None, segment_size=256)
        print(f'[step3] v127 {kv} ready {time.time()-t0:.1f}s slot_bytes={cache.slot_bytes}', flush=True)
        cache.clear()
        turns = []
        cached_logits = {}; cached_gens = {}; cached_ms = {}
        # Turn 1 (cold, creates snapshot at 2048)
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:2048], chunk_size=256, cache=cache, segment_size=256)
        cached_ms[1] = (time.perf_counter() - t0) * 1000.0
        cached_logits[1] = eng.logits.clone()
        cached_gens[1] = sess.generate(32)[0]
        h1 = cache.hits; m1 = cache.misses; s1 = cache.saves
        # Turn 2 (cache hit at 2048, +256)
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:2304], chunk_size=256, cache=cache, segment_size=256)
        cached_ms[2] = (time.perf_counter() - t0) * 1000.0
        cached_logits[2] = eng.logits.clone()
        cached_gens[2] = sess.generate(32)[0]
        hit2 = cache.hits - h1
        # Turn 3 (cache hit at 2304, +256)
        h1b = cache.hits
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:2560], chunk_size=256, cache=cache, segment_size=256)
        cached_ms[3] = (time.perf_counter() - t0) * 1000.0
        cached_logits[3] = eng.logits.clone()
        cached_gens[3] = sess.generate(32)[0]
        hit3 = cache.hits - h1b
        # Cold full re-prefill references for each turn
        rows = []
        for turn, L in ((1, 2048), (2, 2304), (3, 2560)):
            t0 = time.perf_counter()
            sess.prefill_cached(ids[:L], chunk_size=256, cache=None, segment_size=256)
            cold_ms = (time.perf_counter() - t0) * 1000.0
            ref_log = eng.logits.clone()
            ref_gen = sess.generate(32)[0]
            cm = cmp_logits(cached_logits[turn], ref_log)
            gm = sum(int(a == b) for a, b in zip(cached_gens[turn], ref_gen))
            rec = dict(kind='step3_turns130', ckpt='v127', kv_dtype=kv, turn=turn,
                       prompt_tokens=L, cache_hit=bool(turn > 1),
                       hit_prefix_tokens=(2048 if turn == 2 else (2304 if turn == 3 else 0)),
                       cache_hits_delta=int(hit2 if turn == 2 else (hit3 if turn == 3 else 0)),
                       cold_ms=round(cold_ms, 2), cached_ms=round(cached_ms[turn], 2),
                       speedup=round(cold_ms / max(1e-6, cached_ms[turn]), 3),
                       cos=cm['cos'], rel_l2=cm['rel_l2'], max_abs=cm['max_abs'],
                       greedy_match=gm, greedy_total=32,
                       pass_cos=bool(cm['cos'] >= 0.999999), pass_greedy=bool(gm == 32),
                       slot_bytes=cache.slot_bytes, cache_slots=len(cache._slots),
                       cache_hits=cache.hits, cache_misses=cache.misses, cache_saves=cache.saves)
            rows.append(rec)
            print(json.dumps(rec, sort_keys=True), flush=True)
            with open(out, 'a') as f:
                f.write(json.dumps(rec, sort_keys=True) + '\n')
        # 8192 -> +128 case (segment 512 so both 8192 and 8320 align: 16*512 + 128)
        cache.clear()
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:8192], chunk_size=256, cache=cache, segment_size=512)
        cold8192_ms = (time.perf_counter() - t0) * 1000.0
        hh = cache.hits
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:8320], chunk_size=256, cache=cache, segment_size=512)
        cached8_ms = (time.perf_counter() - t0) * 1000.0
        hit8 = cache.hits - hh
        log_c = eng.logits.clone()
        gen_c = sess.generate(32)[0]
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:8320], chunk_size=256, cache=None, segment_size=512)
        cold8_ms = (time.perf_counter() - t0) * 1000.0
        ref_log = eng.logits.clone()
        ref_gen = sess.generate(32)[0]
        cm = cmp_logits(log_c, ref_log)
        gm = sum(int(a == b) for a, b in zip(gen_c, ref_gen))
        rec = dict(kind='step3_8k130', ckpt='v127', kv_dtype=kv,
                   prefix_tokens=8192, suffix_tokens=128, prompt_tokens=8320,
                   cache_hits_delta=int(hit8), hit_prefix_tokens=8192,
                   cold_prefix8192_ms=round(cold8192_ms, 2),
                   cold_ms=round(cold8_ms, 2), cached_ms=round(cached8_ms, 2),
                   speedup=round(cold8_ms / max(1e-6, cached8_ms), 3),
                   cos=cm['cos'], rel_l2=cm['rel_l2'], max_abs=cm['max_abs'],
                   greedy_match=gm, greedy_total=32,
                   pass_cos=bool(cm['cos'] >= 0.999999), pass_greedy=bool(gm == 32),
                   pass_cached_450ms=bool(cached8_ms <= 450.0),
                   pass_speedup10=bool(cold8_ms / max(1e-6, cached8_ms) >= 10.0),
                   slot_bytes=cache.slot_bytes, cache_slots=len(cache._slots))
        print(json.dumps(rec, sort_keys=True), flush=True)
        with open(out, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        del cache, sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def run_vram(out):
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
            "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 1000
    ids = [int(x) for x in tok.encode(TEXT, add_special_tokens=False)]
    ctx = 32768
    assert len(ids) >= ctx
    ids = ids[:ctx]
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(str(V127), max_ctx=ctx, kv_dtype='fp8', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, MTP, max_ctx=ctx, kv_mode=1, verbose=False)
    sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
    cache = PrefixStateCache(eng, max_slots=2)
    load_s = time.time() - t0
    # allocate slot1 with a disjoint tiny snapshot so both LRU slots are resident at peak
    alt_text = ("Warmup cache slot for a different conversation about compilers and graph optimization. " * 40)
    alt_ids = [int(x) for x in tok.encode(alt_text, add_special_tokens=False)][:256]
    assert alt_ids[:16] != ids[:16]
    sess.prefill_cached(alt_ids, chunk_size=256, cache=cache, segment_size=256)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    sess.prefill_cached(ids, chunk_size=512, cache=cache, segment_size=512)
    prefill_s = time.perf_counter() - t1
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30
    em, rec = sess.step()
    peak_alloc2 = torch.cuda.max_memory_allocated() / 2**30
    peak_res2 = torch.cuda.max_memory_reserved() / 2**30
    mtp_cache_bytes = int(mtp.kcache.numel() * mtp.kcache.element_size() + mtp.vcache.numel() * mtp.vcache.element_size()
                          + mtp.kscale.numel() * 2 + mtp.vscale.numel() * 2)
    rec_out = dict(kind='step3_vram130', ckpt='v127', ctx=ctx, kv_dtype='fp8', draft_k=2,
                   load_s=round(load_s, 2), prefill_s=round(prefill_s, 3),
                   peak_alloc_gib=round(peak_alloc, 4), peak_reserved_gib=round(peak_res, 4),
                   peak_alloc_after_step_gib=round(peak_alloc2, 4),
                   peak_reserved_after_step_gib=round(peak_res2, 4),
                   prefix_cache_slots=len(cache._slots),
                   prefix_cache_slot_bytes=cache.slot_bytes,
                   prefix_cache_total_bytes=cache.total_alloc_bytes(),
                   verify_backup_bytes=int(sess.ver.backup_bytes),
                   mtp_cache_bytes=mtp_cache_bytes, budget_gib=15.2,
                   pass_vram=bool(max(peak_alloc, peak_alloc2, peak_res, peak_res2) <= 15.2),
                   step_rec=rec)
    print(json.dumps(rec_out, sort_keys=True), flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(rec_out, sort_keys=True) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--mode', default='proof', choices=['proof', 'vram'])
    ap.add_argument('--ckpts', default='v127')
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == 'proof':
        run_proof(None, out, args.ckpts)
    else:
        run_vram(out)


if __name__ == '__main__':
    main()
