"""exp153 Step 4: Qwen4 + Muse lookup verification (Cascade/NemoChonk from step3_*153)."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import torch
import common153 as C

def prompts(tok):
    code = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
    def e(t):
        r = tok.encode(t, add_special_tokens=False)
        if isinstance(r, dict): r = r['input_ids']
        return [int(x) for x in r]
    return {'Code-Edit': e((code * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"),
            'Chat': e("Write a concise explanation of why the sky appears blue at noon and red at sunset, then list three practical photography tips.")}

def sample(logits, sampled, temp, top_p, top_k, gen):
    if not sampled: return int(logits.argmax().item())
    p = __import__('welq.engine.lookup', fromlist=['_filtered_probs'])._filtered_probs(
        logits, temperature=temp, top_p=top_p, top_k=top_k, min_p=0.0)
    return int(torch.multinomial(p, 1, generator=gen).item())

@torch.no_grad()
def main():
    out = C.RES / 'step4_universal153.jsonl'; out.unlink(missing_ok=True)
    # ---- Qwen4 ----
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.engine.qwen4_mtp import Qwen4MTP
    from welq.engine.qwen4_spec import Qwen4SpecSession
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); md = resolve_model_dir(str(C.CKPT_QWEN4), None)
    tok = load_qwen4_tokenizer(md); pr = prompts(tok)
    t0 = time.time()
    eng = Qwen4Engine(str(C.CKPT_QWEN4), max_ctx=4096, kv_dtype='bf16', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt', max_ctx=4096, kv_mode=1, verbose=False)
    s0 = Qwen4SpecSession(eng, mtp, K=1, verbose=False, suffix_draft=False)
    s1 = Qwen4SpecSession(eng, mtp, K=1, verbose=False, suffix_draft=True)
    load_s = time.time() - t0
    def qwen_k0(ids, sampled, temp, seed, n=64):
        g = torch.Generator(device=eng.device).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        t0 = time.perf_counter(); out = []; cur = sample(eng.logits, sampled, temp, 0.95, 64, g)
        for i in range(n):
            out.append(cur)
            if i + 1 >= n: break
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            cur = sample(eng.logits, sampled, temp, 0.95, 64, g)
        return out, n / max(time.perf_counter() - t0, 1e-9)
    def qwen_sess(sess, ids, sampled, temp, seed, n=64):
        g = torch.Generator(device=eng.device).manual_seed(seed) if sampled else None
        s0i = len(sess.stats)
        sess.prefill_cached(ids, chunk_size=256, sync=True, sample=sampled, temperature=temp,
                            top_p=0.95, top_k=64, generator=g)
        t0 = time.perf_counter()
        if sampled: o, _ = sess.generate_sampled(n, temperature=temp, top_p=0.95, top_k=64, generator=g)
        else: o, _ = sess.generate(n)
        wall = time.perf_counter() - t0
        return [int(x) for x in o], n / max(wall, 1e-9), sess.stats[s0i:]
    for pn, ids in pr.items():
        for tm in ('T0', 'T1.0'):
            sampled = tm == 'T1.0'; temp = 1.0 if sampled else 0.0; seed = 153400 + (0 if pn == 'Code-Edit' else 500)
            rk, sk = qwen_k0(ids, sampled, temp, seed)
            r0, off_s, _ = qwen_sess(s0, ids, sampled, temp, seed)
            r1, on_s, st = qwen_sess(s1, ids, sampled, temp, seed)
            rec = dict(kind='universal153', model='qwen4', prompt=pn, temp=tm, n=64,
                       k0_tok_s=round(sk, 2), off_tok_s=round(off_s, 2), on_tok_s=round(on_s, 2),
                       speedup_vs_k0=round(on_s / max(sk, 1e-9), 3), speedup_vs_off=round(on_s / max(off_s, 1e-9), 3),
                       lossless_off=bool(r1 == r0), lossless_k0=bool(r1 == rk),
                       hit_pct=round(100.0 * sum(1 for x in st if x.get('suffix_used')) / max(1, len(st)), 1),
                       lookup_stats=s1.suffix.stats(), load_s=round(load_s, 1))
            C.append(out, rec); print('[universal153][qwen4]', rec, flush=True)
    del eng, mtp, s0, s1; torch.cuda.empty_cache()
    # ---- Muse ----
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt148/work/wmma_build')
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'))
    pr = prompts(tok); w = ROOT / 'exp_opt/exp_opt138/work'; t0 = time.time()
    eng = MuseEngine(str(C.CKPT_MUSE), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(w / 'extbuild_muse138'),
                     gemv_build_root=str(ROOT / 'exp_opt/exp_opt148/work/gemv_build142'),
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(w / 'extbuild_muse_mr138'), viterbi_build_dir=str(w / 'extbuild_viterbi138'))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST_MUSE), build_dir=str(w / 'extbuild_viterbi138'), verbose=False)
    s0 = MuseDFlashSession(eng, df, spec_mode='dflash2', max_draft=7, lookup=None)
    s1 = MuseDFlashSession(eng, df, spec_mode='dflash2', max_draft=7, lookup=True)
    load_s = time.time() - t0
    def muse_k0(ids, sampled, temp, seed, n=64):
        g = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.prefill(ids); torch.cuda.synchronize()
        t0 = time.perf_counter(); out = []; cur = sample(eng.logits, sampled, temp, 0.95, 64, g)
        for i in range(n):
            out.append(cur)
            if i + 1 >= n: break
            eng.step(cur, use_graph=True); torch.cuda.synchronize()
            cur = sample(eng.logits, sampled, temp, 0.95, 64, g)
        return out, n / max(time.perf_counter() - t0, 1e-9)
    def muse_sess(sess, ids, sampled, temp, seed, n=64):
        g = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        sess.prefill_cached(ids, sample=sampled, temperature=temp, top_p=0.95, top_k=64, generator=g, sync=True)
        t0 = time.perf_counter(); out = []; st0 = len(sess.stats)
        while len(out) < n:
            em, _ = sess.step(temperature=temp if sampled else 0.0, top_p=0.95, top_k=64 if sampled else 0, generator=g)
            out.extend(int(x) for x in em)
        wall = time.perf_counter() - t0
        return out[:n], n / max(wall, 1e-9), sess.stats[st0:]
    for pn, ids in pr.items():
        for tm in ('T0', 'T1.0'):
            sampled = tm == 'T1.0'; temp = 1.0 if sampled else 0.0; seed = 153500 + (0 if pn == 'Code-Edit' else 500)
            rk, sk = muse_k0(ids, sampled, temp, seed)
            r0, off_s, _ = muse_sess(s0, ids, sampled, temp, seed)
            r1, on_s, st = muse_sess(s1, ids, sampled, temp, seed)
            rec = dict(kind='universal153', model='muse', prompt=pn, temp=tm, n=64,
                       k0_tok_s=round(sk, 2), off_tok_s=round(off_s, 2), on_tok_s=round(on_s, 2),
                       speedup_vs_k0=round(on_s / max(sk, 1e-9), 3), speedup_vs_off=round(on_s / max(off_s, 1e-9), 3),
                       lossless_off=bool(r1 == r0), lossless_k0=bool(r1 == rk),
                       hit_pct=round(100.0 * sum(1 for x in st if x.get('suffix_source') is not None) / max(1, len(st)), 1),
                       lookup_stats=s1.lookup.stats(), load_s=round(load_s, 1))
            C.append(out, rec); print('[universal153][muse]', rec, flush=True)

if __name__ == '__main__': main()
