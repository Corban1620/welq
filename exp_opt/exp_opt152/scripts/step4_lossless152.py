"""exp152 Step 4: greedy lossless lookup parity 128/128 for Qwen4, Muse and Cascade3."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt152/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import torch
import common152 as C
from welq.engine.lookup import LookupEngine


def code_ids(tok, reps=5):
    code = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
    txt = (code * reps) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
    r = tok.encode(txt, add_special_tokens=False)
    if isinstance(r, dict): r = r['input_ids']
    return [int(x) for x in r]


@torch.no_grad()
def run_qwen4(out, n=128):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.engine.qwen4_mtp import Qwen4MTP
    from welq.engine.qwen4_spec import Qwen4SpecSession
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); md = resolve_model_dir(str(C.CKPT_QWEN4), None)
    tok = load_qwen4_tokenizer(md); ids = code_ids(tok)
    t0 = time.time()
    eng = Qwen4Engine(str(C.CKPT_QWEN4), max_ctx=4096, kv_dtype='bf16', verbose=False, model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt', max_ctx=4096, kv_mode=1, verbose=False)
    s0 = Qwen4SpecSession(eng, mtp, K=1, verbose=False, suffix_draft=False)
    s1 = Qwen4SpecSession(eng, mtp, K=1, verbose=False, suffix_draft=True)
    def gen(sess):
        sess.prefill_cached(ids, chunk_size=256, sync=True)
        g, _ = sess.generate(n); return [int(x) for x in g]
    a = gen(s0); b = gen(s1)
    m = sum(int(x == y) for x, y in zip(a, b))
    rec = dict(kind='lossless152', model='qwen4', n=n, matches=m, total=n,
               pass_exact=bool(m == n), suffix_stats=s1.suffix.stats(), load_s=round(time.time() - t0, 1))
    C.append(out, rec); print('[lossless152]', rec, flush=True)


@torch.no_grad()
def run_muse(out, n=128):
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt148/work/wmma_build')
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'))
    ids = code_ids(tok)
    w = ROOT / 'exp_opt/exp_opt138/work'; t0 = time.time()
    eng = MuseEngine(str(C.CKPT_MUSE), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(w / 'extbuild_muse138'),
                     gemv_build_root=str(ROOT / 'exp_opt/exp_opt148/work/gemv_build142'),
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(w / 'extbuild_muse_mr138'),
                     viterbi_build_dir=str(w / 'extbuild_viterbi138'))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST_MUSE), build_dir=str(w / 'extbuild_viterbi138'), verbose=False)
    s0 = MuseDFlashSession(eng, df, max_draft=7, lookup=None)
    s1 = MuseDFlashSession(eng, df, max_draft=7, lookup=True)
    def gen(sess):
        sess.prefill_cached(ids, sync=True, sample=False); res = []
        while len(res) < n:
            em, _ = sess.step(temperature=0.0); res.extend(int(x) for x in em)
        return res[:n]
    a = gen(s0); b = gen(s1)
    m = sum(int(x == y) for x, y in zip(a, b))
    rec = dict(kind='lossless152', model='muse', n=n, matches=m, total=n,
               pass_exact=bool(m == n), suffix_stats=s1.lookup.stats(), load_s=round(time.time() - t0, 1))
    C.append(out, rec); print('[lossless152]', rec, flush=True)


@torch.no_grad()
def run_cascade(out, n=128):
    from welq.engine.nemotron_engine import NemotronEngine
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_engine import resolve_model_dir
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); tok = load_qwen4_tokenizer(resolve_model_dir(str(C.CKPT_QWEN4), None))
    ids = code_ids(tok); t0 = time.time()
    eng = NemotronEngine(str(C.FROZEN141), max_ctx=8192, verbose=False, lookup=True,
                         build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
    eng.capture_graph(); eng.reset_state()
    def gen(use_lookup):
        eng.reset_state()
        if use_lookup: eng.lookup_reset(ids)
        eng.prefill(ids, use_graph=True)
        cur = eng.get_argmax(); res = []; le = LookupEngine(mode='on', offloaded=False)
        if use_lookup: le = eng.lookup_engine
        for i in range(n):
            res.append(cur)
            if use_lookup: le.propose(cur); le.append([cur])
            eng.step(cur, use_graph=True); cur = eng.get_argmax()
        return res
    a = gen(False); b = gen(True)
    m = sum(int(x == y) for x, y in zip(a, b))
    rec = dict(kind='lossless152', model='cascade3', n=n, matches=m, total=n,
               pass_exact=bool(m == n), lookup_stats=eng.lookup_stats(), load_s=round(time.time() - t0, 1))
    C.append(out, rec); print('[lossless152]', rec, flush=True)


def main():
    out = C.RES / 'step4_lossless152.jsonl'; out.unlink(missing_ok=True)
    run_qwen4(out, 128); gc.collect(); torch.cuda.empty_cache()
    run_muse(out, 128); gc.collect(); torch.cuda.empty_cache()
    run_cascade(out, 128); gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__': main()
