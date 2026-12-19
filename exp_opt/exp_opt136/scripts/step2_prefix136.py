"""exp136 Step 2: PrefixStateCache 8192 -> +128 cached resume parity (32/32 greedy,
cos>=0.999999) on v127 bf16 KV, exercising prefill resume + h_stack export with the
fused pure-BF16 prefill."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts')]
import torch
from common136 import RES, V127, V128, MTP, append
from welq.engine.qwen4_engine import Qwen4Engine, PrefixStateCache, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_prefix136.jsonl'
CKPTS = {'v127': V127, 'v128': V128}


def cmp_logits(a, b):
    a = a.detach().float().reshape(-1); b = b.detach().float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    d = a - b
    return dict(cos=round(cos, 9), rel_l2=round(float(d.norm() / (b.norm() + 1e-30)), 9),
                max_abs=round(float(d.abs().max()), 9))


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
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    args = ap.parse_args()
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    ids = dialogue_ids(tok)
    for name in args.ckpts.split(','):
        torch.cuda.empty_cache(); gc.collect()
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=12288, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        mtp = Qwen4MTP(eng, MTP, max_ctx=12288, kv_mode=1, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        cache = PrefixStateCache(eng, max_slots=2)
        sess.prefill_cached(ids[:300], chunk_size=256, cache=None, segment_size=256)
        cache.clear()
        # cold 8192 with snapshot into cache
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:8192], chunk_size=256, cache=cache, segment_size=512)
        cold8_ms = (time.perf_counter() - t0) * 1000.0
        h0 = cache.hits
        # cached +128 suffix
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:8320], chunk_size=256, cache=cache, segment_size=512)
        cached_ms = (time.perf_counter() - t0) * 1000.0
        hit_delta = cache.hits - h0
        log_c = eng.logits.clone(); gen_c = sess.generate(32)[0]
        # cold full reference
        t0 = time.perf_counter()
        sess.prefill_cached(ids[:8320], chunk_size=256, cache=None, segment_size=512)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        log_r = eng.logits.clone(); gen_r = sess.generate(32)[0]
        cm = cmp_logits(log_c, log_r)
        gm = sum(int(a == b) for a, b in zip(gen_c, gen_r))
        rec = dict(kind='prefix136', ckpt=name, kv_dtype='bf16', prefix_tokens=8192,
                   suffix_tokens=128, prompt_tokens=8320,
                   cache_hits_delta=int(hit_delta), hit_prefix_tokens=8192,
                   cached_ms=round(cached_ms, 2), cold_ms=round(cold_ms, 2),
                   cold_prefix8192_ms=round(cold8_ms, 2),
                   cos=cm['cos'], rel_l2=cm['rel_l2'], max_abs=cm['max_abs'],
                   greedy_match=gm, greedy_total=32,
                   pass_cached=bool(hit_delta > 0),
                   pass_cos=bool(cm['cos'] >= 0.999999 and cm['rel_l2'] <= 1e-4),
                   pass_greedy=bool(gm == 32),
                   pass_all=bool(hit_delta > 0 and cm['cos'] >= 0.999999 and cm['rel_l2'] <= 1e-4 and gm == 32))
        append(OUT, rec)
        print(json.dumps(rec, sort_keys=True), flush=True)
        del cache, sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    print('PREFIX136 DONE all_pass', all(r['pass_all'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
