"""exp167 Part E core NemoChonk regression gates (writes only to exp167 results)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
os.environ.setdefault('WELQ_PF_RECENCY_MAX', '0')
for _k, _v in (('WELQ_ATTN_SPLITS', '8'), ('WELQ_PF_BATCH_RATIO', '0.8'),
               ('WELQ_PF_DENSE8_PAIR', '0'), ('WELQ_VER_GRIDN', '8'),
               ('WELQ_DYN_T1_MAX_PROMPT', '512')):
    os.environ.setdefault(_k, _v)

import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partE_core167.jsonl'
CKPT = {
    '2.50': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
    '2.80': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
    '3.00': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
}
FROZEN146 = ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'

CODE_EDIT_REPEAT = (
    'Edit the file below by changing ONLY the retries line from 3 to 5. Output the complete edited file verbatim.\n\n'
    'def load_config(path):\n    cfg = {}\n    with open(path) as f:\n        for line in f:\n'
    "            if '=' in line:\n                k, v = line.split('=', 1)\n                cfg[k.strip()] = v.strip()\n"
    '    return cfg\n\ndef save_config(path, cfg):\n    with open(path, "w") as f:\n'
    "        for k in sorted(cfg):\n            f.write(f'{k}={cfg[k]}\\n')\n\n"
    "DEFAULTS = {\n    'retries': 3,\n    'timeout': 30,\n    'backoff': 2,\n    'verbose': False,\n}\n\n"
    'def merge(a, b):\n    out = dict(a)\n    out.update(b)\n    return out\n')


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def install_spec_env():
    os.environ.setdefault('WELQ_DFLASH_RESERVE', '0')
    os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
    os.environ.setdefault('WELQ_PF_RECENCY_MAX', '0')
    os.environ.setdefault('WELQ_DYN_T1_BUDGET_GIB', '14.80')
    os.environ.setdefault('WELQ_VERIFY_MS', '2,4,8')
    os.environ.setdefault('WELQ_DFLASH_BASE_DRAFT', '1')
    os.environ.setdefault('WELQ_DFLASH_NSTRONG_MIN', '3')
    os.environ.setdefault('WELQ_DFLASH_ADAPT', '0')
    os.environ.setdefault('WELQ_DFLASH_LAZY', '1')
    os.environ.setdefault('WELQ_DFLASH_PROBATION', '4')
    os.environ.setdefault('WELQ_DFLASH_LAZY_SHORT', '64')
    os.environ.setdefault('WELQ_DFLASH_FUZZY', '1')


@torch.no_grad()
def graph_vs_eager(eng, ids, n=64):
    def run(use_graph):
        eng.reset_state()
        logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        cur = int(logits.argmax().item())
        outs = []
        for i in range(n):
            eng.step(cur, use_graph=use_graph)
            lg = eng.logits.detach().float().clone()
            outs.append(lg)
            cur = int(lg.argmax().item())
        return torch.stack(outs, 0)
    e = run(False); g = run(True)
    md = float((e - g).abs().max().item()); eq = bool(torch.equal(e, g))
    del e, g; torch.cuda.empty_cache()
    return dict(tokens=n, max_abs_diff=md, exact_equal=eq)


@torch.no_grad()
def run_spec_parity(tier):
    install_spec_env()
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    prompts = [('capital', 'The capital of France is'),
               ('code', CODE_EDIT_REPEAT)]
    gve = graph_vs_eager(eng, tok('The quick brown fox jumps over the lazy dog.', add_special_tokens=False)['input_ids'][:16], 64)
    append(dict(kind='partE_graph_eager167', tier=tier, **gve, pass_all=bool(gve['max_abs_diff'] == 0.0)))
    base = {}
    for pname, text in prompts:
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        gen = eng.generate_greedy(ids, n_tokens=64, use_graph=False)
        base[pname] = dict(ids=ids, gen=gen)
    modes = [('lookup', None), ('auto', lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)),
             ('dflash', lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False))]
    mode_peaks = {}
    for mode, factory in modes:
        try:
            eng.reset_state()
        except Exception:
            pass
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        sess = NemoChonkDFlashSession(eng, None, max_draft=7, lookup=True, verbose=False,
                                      dflash_factory=factory, spec_mode=mode)
        total = 0; matches = 0
        for pname, _ in prompts:
            ids = base[pname]['ids']; want = base[pname]['gen']
            sess.reset_state(); sess.prefill_cached(ids, sample=False)
            gen = []
            while len(gen) < 64:
                em, _ = sess.step_greedy()
                gen.extend(int(x) for x in em)
            gen = gen[:64]
            m = sum(int(a == b) for a, b in zip(want, gen))
            total += 64; matches += m
        append(dict(kind='partE_spec_parity167', tier=tier, mode=mode, resolved=sess.spec_mode,
                    matches=int(matches), total=int(total),
                    pass_all=bool(matches == total and total >= 128)))
        print(f'[partE parity {tier}] {mode} {matches}/{total}', flush=True)
        sess.grammar_session = None
        try:
            sess._unload_dflash()
        except Exception:
            pass
        del sess; gc.collect(); torch.cuda.empty_cache()
        _vr = eng.vram_gib()
        mode_peaks[mode] = (float(_vr['peak_reserved']), float(_vr['peak_alloc']))
    peak_r = max(v[0] for v in mode_peaks.values())
    peak_a = max(v[1] for v in mode_peaks.values())
    append(dict(kind='partE_spec_vram167', tier=tier, peak_reserved_gib=peak_r,
                peak_alloc_gib=peak_a, mode_peaks={k: [round(v[0], 4), round(v[1], 4)] for k, v in mode_peaks.items()},
                t3_zero=not bool(getattr(eng, '_tier_has_t3', False)),
                pass_all=bool(peak_r <= 14.800)))


@torch.no_grad()
def run_k0(tier):
    os.environ.pop('WELQ_TIER1_GIB', None)
    os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '7.30'
    os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.58'
    os.environ.pop('WELQ_DYN_T1_SAFETY_MB', None)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=8448, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    base_text = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                 'records every token latency across the long formatted prompt stream. ')
    base_ids = [int(x) for x in tok(base_text, add_special_tokens=False)['input_ids']]
    while len(base_ids) < 8448:
        base_ids = base_ids + base_ids
    base_ids = base_ids[:8448]
    ks = {}
    max_pk = 0.0
    for ctx in (128, 2048, 8192):
        ids = base_ids[:ctx]
        eng.reset_state(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        tpre = time.perf_counter(); logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize(); pre_s = time.perf_counter() - tpre
        cur = int(logits.argmax().item())
        for _ in range(8):
            eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
        torch.cuda.synchronize(); st = time.perf_counter(); gen = []
        for _ in range(128):
            gen.append(cur); eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - st
        ts = 128.0 / wall; ks[str(ctx)] = round(ts, 2)
        pk = torch.cuda.max_memory_reserved() / 2**30; max_pk = max(max_pk, pk)
        append(dict(kind='partE_k0_ctx167', tier=tier, ctx=ctx, tok_s=round(ts, 2), prefill_tok_s=round(ctx / pre_s, 2),
                    peak_reserved_gib=round(pk, 4)))
    # fresh 2K prefill
    eng.reset_state(); torch.cuda.synchronize()
    tpre = time.perf_counter(); eng.prefill_layer_major(base_ids[:2048], capture_taps=False)
    torch.cuda.synchronize(); p2k = 2048.0 / (time.perf_counter() - tpre)
    stt = eng.offload_stats()
    kmin = min(ks.values())
    gates = {'2.50': (78.0, 1755.0), '2.80': (68.0, 1687.0), '3.00': (65.0, 1394.0)}[tier]
    append(dict(kind='partE_k0_summary167', tier=tier, k0=ks, k0_min=kmin, prefill2k_tok_s=round(p2k, 2),
                k0_target=gates[0], prefill2k_target=gates[1],
                peak_reserved_gib=round(max_pk, 4), rss_gib=stt.get('rss_gib'),
                t3_zero=not bool(getattr(eng, '_tier_has_t3', False)),
                pass_all=bool(kmin >= gates[0] and p2k >= gates[1] and max_pk <= 14.800
                              and float(stt.get('rss_gib') or 0) <= 27.0)))
    print(f'[partE K0 {tier}] {ks} p2k {p2k:.1f} peakR {max_pk:.3f}', flush=True)


@torch.no_grad()
def run_v146():
    os.environ.pop('WELQ_TIER1_GIB', None)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    ckpt = FROZEN146
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=8448, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    base = [int(x) for x in tok('The quick brown fox jumps over the lazy dog and runs through the field. ', add_special_tokens=False)['input_ids']]
    while len(base) < 8448: base = base + base
    ks = {}
    for ctx in (128, 8192):
        ids = base[:ctx]
        eng.reset_state(); logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
        cur = int(logits.argmax().item())
        for _ in range(8):
            eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(128):
            eng.step(cur, use_graph=eng.captured); cur = eng.get_argmax()
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        ks[str(ctx)] = round(128.0 / dt, 2)
    append(dict(kind='partE_v146167', k0=ks, pass_all=bool(ks['128'] >= 88.0 and ks['8192'] >= 78.0)))
    print('[partE v146]', ks, flush=True)


@torch.no_grad()
def run_fp32(tier):
    os.environ.pop('WELQ_TIER1_GIB', None)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='fp32', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    prompt = 'The capital of France is'
    ids = tok(prompt, add_special_tokens=False)['input_ids']
    gen = eng.generate_greedy(ids, n_tokens=64, use_graph=False)
    full = list(ids) + list(gen)
    eng_logits = eng.logits_for_ids(full)
    try:
        eng.offload.close()
    except Exception:
        pass
    ctx = getattr(eng, '_tier_ctx', None)
    if ctx is not None:
        ctx['t1_bufs'] = []; ctx['t2_arena'] = None; ctx['layer_writer'] = None
    src = getattr(eng, '_source', None)
    if src is not None and hasattr(src, 't1_bufs'):
        src.t1_bufs = []; src._t1_base = []
    for lay in getattr(eng, 'layers', []):
        lay['dense'] = {}; lay['raw'] = {}; lay['exp'] = None
    eng._tier_ctx = None; eng._source = None
    gc.collect(); torch.cuda.empty_cache()
    ref_logits = eng.forward_fp32_reference(full)
    e_np = eng_logits.float().cpu().numpy(); r_np = ref_logits.float().cpu().numpy()
    min_cos = 1.0; gm = 0; max_err = 0.0
    for k in range(64):
        p = len(ids) - 1 + k; a = e_np[p]; b = r_np[p]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        min_cos = min(min_cos, cos); max_err = max(max_err, float(np.abs(a - b).max()))
        ok = (int(r_np[p].argmax()) == int(e_np[p].argmax()) == int(gen[k])); gm += int(ok)
    append(dict(kind='partE_fp32_parity167', tier=tier, matches=int(gm), total=64, min_cos=min_cos,
                max_logit_err=max_err, pass_all=bool(gm == 64 and min_cos >= 0.99999)))
    print(f'[partE FP32 {tier}] {gm}/64 cos {min_cos:.8f}', flush=True)


@torch.no_grad()
def run_niah():
    os.environ.pop('WELQ_TIER1_GIB', None)
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tier = '2.50'
    ckpt = CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=32768, kv_dtype='int4', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    NEEDLE = 'The secret passkey is 739184.'
    filler_sentence = ('The archive catalog records many ordinary paragraphs about rivers, libraries, seasons, '
                       'machines, markets and distant places with no hidden instructions in this sentence. ')
    filler = tok(filler_sentence, add_special_tokens=False)['input_ids']
    needle_ids = tok(' ' + NEEDLE, add_special_tokens=False)['input_ids']
    q_ids = tok('\nWhat is the secret passkey mentioned in the text? Answer with digits only.', add_special_tokens=False)['input_ids']
    max_ctx = 32768; target = max_ctx - 64
    ok_n = 0
    max_niah_pk = 0.0
    for depth in (0.1, 0.5, 0.9):
        n_body = target - len(needle_ids) - len(q_ids)
        body = []
        while len(body) < n_body: body.extend(filler)
        body = body[:n_body]; pos = int(len(body) * depth)
        ids = (body[:pos] + needle_ids + body[pos:] + q_ids)[-target:]
        eng.reset_state(); torch.cuda.empty_cache()
        t0 = time.perf_counter(); logits, _ = eng.prefill_layer_major(ids)
        torch.cuda.synchronize(); ps = time.perf_counter() - t0
        cur = int(logits.argmax().item()); gen = []
        for _ in range(24):
            gen.append(cur); eng.step(cur); cur = eng.get_argmax()
        text = tok.decode(gen, skip_special_tokens=True)
        found = '739184' in text.replace(' ', '')
        vr = eng.vram_gib()
        max_niah_pk = max(max_niah_pk, float(vr['peak_reserved']))
        # exp163 canonical NIAH peak ceiling is 15.0 GiB (same 15.92 GiB card);
        # 32K INT4 NIAH gate is answer correctness 3/3.
        ok = bool(found and vr['peak_reserved'] <= 15.0
                  and float(eng.offload_stats().get('rss_gib') or 0) <= 27.0)
        ok_n += int(ok)
        append(dict(kind='partE_niah167', tier=tier, depth=depth, found=found,
                    text=text[:120], prefill_tok_s=round(target / max(ps, 1e-9), 1),
                    peak_reserved_gib=vr['peak_reserved'], pass_=bool(ok)))
        print(f'[partE NIAH] depth {depth} found={found} peakR={vr["peak_reserved"]:.3f}', flush=True)
    append(dict(kind='partE_niah_summary167', passed=ok_n, total=3,
                max_peak_reserved_gib=round(max_niah_pk, 4), pass_all=bool(ok_n == 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', required=True, choices=['spec_parity', 'k0', 'v146', 'fp32', 'niah'])
    ap.add_argument('--tier', default='2.50')
    a = ap.parse_args()
    if a.task == 'spec_parity': run_spec_parity(a.tier)
    elif a.task == 'k0': run_k0(a.tier)
    elif a.task == 'v146': run_v146()
    elif a.task == 'fp32': run_fp32(a.tier)
    elif a.task == 'niah': run_niah()


if __name__ == '__main__':
    main()
