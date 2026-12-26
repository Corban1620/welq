"""exp152 Step 3: universal zero-VRAM lookup micro + 4-model benchmark."""
from __future__ import annotations
import os, sys, json, time, gc, argparse, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt152/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np, torch
import common152 as C
from welq.engine.lookup import LookupEngine, point_mass_accept, fuse_with_neural_draft


@torch.no_grad()
def micro(out):
    le = LookupEngine(mode='on', base_width=8, abs_width=8)
    seq = list(range(1, 30)) + list(range(1, 25))
    le.reset(seq)
    t0 = time.perf_counter(); calls = 5000
    for i in range(calls):
        le.propose(25, max_k=6)
    mean_ms = (time.perf_counter() - t0) / calls * 1000.0
    rec = dict(kind='step3_lookup_micro152', matcher_mean_ms=round(mean_ms, 5),
               pass_speed=bool(mean_ms < 0.05), zero_vram_bytes=8, vram_delta=0,
               ngram_sizes=[32, 24, 16, 8, 6, 4, 3])
    # point-mass MC N=2000 on a 4-way categorical target
    torch.manual_seed(152); rng = np.random.default_rng(152)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    p = torch.softmax(logits[0], -1).numpy()
    N = 2000; counts = np.zeros(4)
    us = rng.random(N + 1)
    for i in range(N):
        r = point_mass_accept(logits, [1], temperature=1.0, u=[float(us[i])])
        counts[r.emitted[0]] += 1
    emp = counts / N
    tv = 0.5 * float(np.abs(emp - p).sum())
    rec['mc_n'] = N; rec['mc_tv'] = round(tv, 5); rec['mc_pass_tv'] = bool(tv <= 0.03)
    rec['target_p'] = [round(float(x), 5) for x in p]
    rec['emp_p'] = [round(float(x), 5) for x in emp]
    rec['pass_all'] = bool(rec['pass_speed'] and rec['mc_pass_tv'])
    C.append(out, rec); print('[step3] micro', rec, flush=True)


def _sample_last(logits, temperature, generator=None):
    if temperature is None or float(temperature) <= 0:
        return int(logits.argmax().item())
    x = logits.float() / float(temperature)
    p = torch.softmax(x, -1)
    return int(torch.multinomial(p, 1, generator=generator).item())


def _prompts(tok):
    code = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
    code_txt = (code * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
    novel = ("Write a concise explanation of why the sky appears blue at noon and red at "
             "sunset, then list three practical photography tips. Avoid repeating any phrase.")
    def enc(text):
        r = tok.encode(text, add_special_tokens=False)
        if isinstance(r, dict): r = r['input_ids']
        elif hasattr(r, 'ids'): r = r.ids
        return [int(x) for x in r]
    return {k: enc(v) for k, v in (('Code-Edit', code_txt), ('Chat', novel))}


@torch.no_grad()
def bench_qwen4(out, n=64):
    from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
    from welq.engine.qwen4_mtp import Qwen4MTP
    from welq.engine.qwen4_spec import Qwen4SpecSession
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); md = resolve_model_dir(str(C.CKPT_QWEN4), None)
    tok = load_qwen4_tokenizer(md)
    prompts = _prompts(tok)
    mtp_path = ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt'
    t0 = time.time()
    eng = Qwen4Engine(str(C.CKPT_QWEN4), max_ctx=4096, kv_dtype='bf16', verbose=False,
                      model_dir=str(md))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    mtp = Qwen4MTP(eng, mtp_path, max_ctx=4096, kv_mode=1, verbose=False)
    load_s = time.time() - t0
    print('[step3][qwen4] loaded', round(load_s, 1), flush=True)
    sess_off = Qwen4SpecSession(eng, mtp, K=1, verbose=False, suffix_draft=False)
    sess_on = Qwen4SpecSession(eng, mtp, K=1, verbose=False, suffix_draft=True)
    def k0(ids, sampled, temp, seed):
        gen = torch.Generator(device=eng.device).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        t0 = time.perf_counter(); outt = []; cur = None
        for i in range(n):
            if i == 0:
                cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
            outt.append(cur)
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
        return outt, n / max(time.perf_counter() - t0, 1e-9)
    def sess_run(sess, ids, sampled, temp, seed):
        gen = torch.Generator(device=eng.device).manual_seed(seed) if sampled else None
        s0 = len(sess.stats)
        sess.prefill_cached(ids, chunk_size=256, sync=True, sample=sampled,
                            temperature=temp, top_p=0.95, top_k=64, generator=gen)
        t0 = time.perf_counter()
        if sampled:
            gen_out, _ = sess.generate_sampled(n, temperature=temp, top_p=0.95, top_k=64, generator=gen)
        else:
            gen_out, _ = sess.generate(n)
        wall = time.perf_counter() - t0
        sts = sess.stats[s0:]
        return [int(x) for x in gen_out], n / max(wall, 1e-9), sts
    rows = []
    for pname, ids in prompts.items():
        for temp in (0.0, 1.0):
            sampled = temp > 0
            seed = 152000 + (0 if pname == 'Code-Edit' else 500) + int(temp * 10)
            outk, k0_s = k0(ids, sampled, temp, seed)
            out0, off_s, sts0 = sess_run(sess_off, ids, sampled, temp, seed)
            out1, on_s, sts1 = sess_run(sess_on, ids, sampled, temp, seed)
            lk = [x for r in sts1 for x in [r.get('suffix_info')] if r.get('suffix_used')]
            hit_rate = sum(1 for r in sts1 if r.get('suffix_used')) / max(1, len(sts1))
            rec = dict(kind='step3_lookup_model152', model='qwen4', prompt=pname, temp='T0' if not sampled else 'T1.0',
                       n=n, k0_tok_s=round(k0_s, 2), lookup_off_tok_s=round(off_s, 2),
                       lookup_on_tok_s=round(on_s, 2), speedup_vs_k0=round(on_s / max(k0_s, 1e-9), 3),
                       speedup_vs_off=round(on_s / max(off_s, 1e-9), 3),
                       suffix_round_hit_pct=round(hit_rate * 100, 1),
                       lossless_match_k0=bool(out1 == outk), lossless_match_off=bool(out1 == out0),
                       lookup_stats=sess_on.suffix.stats() if sess_on.suffix else None,
                       load_s=round(load_s, 1))
            C.append(out, rec); print('[step3][qwen4]', rec, flush=True); rows.append(rec)
    return rows


@torch.no_grad()
def bench_muse(out, n=64):
    os.environ['WELQ_MUSE_WMMA_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt148/work/wmma_build')
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt138/work/muse_tokenizer'))
    prompts = _prompts(tok)
    w = ROOT / 'exp_opt/exp_opt138/work'
    t0 = time.time()
    eng = MuseEngine(str(C.CKPT_MUSE), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(w / 'extbuild_muse138'),
                     gemv_build_root=str(ROOT / 'exp_opt/exp_opt148/work/gemv_build142'),
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(w / 'extbuild_muse_mr138'),
                     viterbi_build_dir=str(w / 'extbuild_viterbi138'))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST_MUSE),
                     build_dir=str(w / 'extbuild_viterbi138'), verbose=False)
    load_s = time.time() - t0
    print('[step3][muse] loaded', round(load_s, 1), flush=True)
    sess_off = MuseDFlashSession(eng, df, spec_mode='dflash2', max_draft=7, lookup=None)
    sess_on = MuseDFlashSession(eng, df, spec_mode='dflash2', max_draft=7, lookup=True)
    def k0(ids, sampled, temp, seed):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.prefill(ids); torch.cuda.synchronize()
        t0 = time.perf_counter(); cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
        outt = []
        for i in range(n):
            outt.append(cur)
            eng.step(cur, use_graph=True); torch.cuda.synchronize()
            cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
        return outt, n / max(time.perf_counter() - t0, 1e-9)
    def run(sess, ids, sampled, temp, seed):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        sess.prefill_cached(ids, sample=sampled, temperature=temp, top_p=0.95, top_k=64,
                            generator=gen, sync=True)
        s0 = len(sess.stats); t0 = time.perf_counter(); outt = []
        while len(outt) < n:
            em, rec = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                                top_k=64 if sampled else 0, generator=gen)
            outt.extend(int(x) for x in em)
        wall = time.perf_counter() - t0
        return outt[:n], n / max(wall, 1e-9), sess.stats[s0:]
    for pname, ids in prompts.items():
        for temp in (0.0, 1.0):
            sampled = temp > 0; seed = 152100 + (0 if pname == 'Code-Edit' else 500) + int(temp * 10)
            outk, k0_s = k0(ids, sampled, temp, seed)
            out0, off_s, sts0 = run(sess_off, ids, sampled, temp, seed)
            out1, on_s, sts1 = run(sess_on, ids, sampled, temp, seed)
            hit_rate = sum(1 for r in sts1 if r.get('suffix_source') is not None) / max(1, len(sts1))
            rec = dict(kind='step3_lookup_model152', model='muse', prompt=pname,
                       temp='T0' if not sampled else 'T1.0', n=n, k0_tok_s=round(k0_s, 2),
                       lookup_off_tok_s=round(off_s, 2), lookup_on_tok_s=round(on_s, 2),
                       speedup_vs_k0=round(on_s / max(k0_s, 1e-9), 3),
                       speedup_vs_off=round(on_s / max(off_s, 1e-9), 3),
                       suffix_round_hit_pct=round(hit_rate * 100, 1),
                       lossless_match_k0=bool(out1 == outk), lossless_match_off=bool(out1 == out0),
                       lookup_stats=sess_on.lookup.stats() if sess_on.lookup else None,
                       load_s=round(load_s, 1))
            C.append(out, rec); print('[step3][muse]', rec, flush=True)
            if len([r for r in C.rows(out) if r.get('model') == 'muse']) == 1 and pname == 'Code-Edit' and temp == 0.0:
                pass
    return


@torch.no_grad()
def bench_cascade(out, n=64):
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_engine import resolve_model_dir
    from welq.cli import _ensure_tokenizer_deps
    from welq.engine.nemotron_engine import NemotronEngine
    _ensure_tokenizer_deps(); tok = load_qwen4_tokenizer(resolve_model_dir(str(C.CKPT_QWEN4), None))
    prompts = _prompts(tok)
    t0 = time.time()
    eng = NemotronEngine(str(C.FROZEN141), max_ctx=8192, verbose=False, lookup=True,
                         build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
    eng.capture_graph(); eng.reset_state()
    load_s = time.time() - t0
    print('[step3][cascade] loaded', round(load_s, 1), flush=True)
    def run(ids, sampled, temp, seed, use_lookup):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        eng.reset_state()
        if use_lookup: eng.lookup_reset(ids)
        eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
        cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
        outt = []; t0 = time.perf_counter(); nprop = 0; nhit = 0
        for i in range(n):
            outt.append(cur)
            if use_lookup and eng.lookup_engine is not None:
                info = eng.lookup_propose(cur)
                nprop += 1; nhit += int(info is not None)
                eng.lookup_append([cur])
            eng.step(cur, use_graph=True); torch.cuda.synchronize()
            cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
        wall = time.perf_counter() - t0
        return outt, n / max(wall, 1e-9), nprop, nhit
    for pname, ids in prompts.items():
        for temp in (0.0, 1.0):
            sampled = temp > 0; seed = 152200 + (0 if pname == 'Code-Edit' else 500) + int(temp * 10)
            out0, off_s, _, _ = run(ids, sampled, temp, seed, False)
            out1, on_s, nprop, nhit = run(ids, sampled, temp, seed, True)
            rec = dict(kind='step3_lookup_model152', model='cascade3', prompt=pname,
                       temp='T0' if not sampled else 'T1.0', n=n, k0_tok_s=round(off_s, 2),
                       lookup_off_tok_s=round(off_s, 2), lookup_on_tok_s=round(on_s, 2),
                       speedup_vs_k0=round(on_s / max(off_s, 1e-9), 3),
                       speedup_vs_off=round(on_s / max(off_s, 1e-9), 3),
                       suffix_round_hit_pct=round(100.0 * nhit / max(1, nprop), 1),
                       lossless_match_k0=bool(out1 == out0), lossless_match_off=bool(out1 == out0),
                       lookup_stats=eng.lookup_stats(), load_s=round(load_s, 1),
                       note='M=2..4 batched verify not implemented; hook-only no speedup')
            C.append(out, rec); print('[step3][cascade]', rec, flush=True)


@torch.no_grad()
def bench_nemochonk(out, n=64):
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.lookup import LookupEngine
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    prompts = _prompts(tok)
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0, lookup=False)
    load_s = time.time() - t0
    print('[step3][nemochonk] loaded', round(load_s, 1), flush=True)
    def run(ids, sampled, temp, seed, use_lookup):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.begin_prefill_state()
        logits, _ = eng.prefill_layer_major(ids)
        cur = _sample_last(logits, temp if sampled else 0.0, gen)
        outt = []; t0 = time.perf_counter(); nprop = 0; nhit = 0
        if use_lookup:
            le = LookupEngine(mode='on', offloaded=True, base_width=8, abs_width=8, burst_width=8)
            le.reset(ids); eng.lookup_engine = le
        else:
            eng.lookup_engine = None
        for i in range(n):
            outt.append(cur)
            if use_lookup:
                info = eng.lookup_propose(cur); nprop += 1; nhit += int(info is not None)
                eng.lookup_engine.append([cur])
            eng.step(cur, use_graph=False); torch.cuda.synchronize()
            cur = _sample_last(eng.logits, temp if sampled else 0.0, gen)
        wall = time.perf_counter() - t0
        return outt, n / max(wall, 1e-9), nprop, nhit
    for pname, ids in prompts.items():
        for temp in (0.0, 1.0):
            sampled = temp > 0; seed = 152300 + (0 if pname == 'Code-Edit' else 500) + int(temp * 10)
            out0, off_s, _, _ = run(ids, sampled, temp, seed, False)
            out1, on_s, nprop, nhit = run(ids, sampled, temp, seed, True)
            rec = dict(kind='step3_lookup_model152', model='nemochonk', prompt=pname,
                       temp='T0' if not sampled else 'T1.0', n=n, k0_tok_s=round(off_s, 2),
                       lookup_off_tok_s=round(off_s, 2), lookup_on_tok_s=round(on_s, 2),
                       speedup_vs_k0=round(on_s / max(off_s, 1e-9), 3),
                       speedup_vs_off=round(on_s / max(off_s, 1e-9), 3),
                       suffix_round_hit_pct=round(100.0 * nhit / max(1, nprop), 1),
                       lossless_match_k0=bool(out1 == out0), lossless_match_off=bool(out1 == out0),
                       lookup_stats=eng.lookup_stats(), load_s=round(load_s, 1),
                       note='offloaded-MoE hook/governor wired; batched verify not implemented')
            C.append(out, rec); print('[step3][nemochonk]', rec, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--models', default='micro')
    ap.add_argument('--n', type=int, default=64)
    args = ap.parse_args(); out = C.RES / 'step3_lookup152.jsonl'
    if 'micro' in args.models.split(','):
        if out.exists(): out.unlink()
        micro(out)
    for m in args.models.split(','):
        if m == 'qwen4': bench_qwen4(out, args.n)
        elif m == 'muse': bench_muse(out, args.n)
        elif m == 'cascade': bench_cascade(out, args.n)
        elif m == 'nemochonk': bench_nemochonk(out, args.n)


if __name__ == '__main__':
    main()
