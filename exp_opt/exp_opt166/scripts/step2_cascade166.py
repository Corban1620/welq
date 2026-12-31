"""exp166 Cascade-3 fresh tier gate: >16K strict graph parity, K0 regression, lossless lookup 128/128."""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import torch
import common166 as C

COPY_SRC = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
BASE_TEXT = ("The quick brown fox jumps over the lazy dog while noting technical details. ")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', required=True, choices=list(C.CAS_TIERS))
    ap.add_argument('--out', default=str(C.RES / 'step2_cascade166.jsonl'))
    a = ap.parse_args(); tier = a.tier; out = Path(a.out)
    from welq.engine.nemotron_engine import NemotronEngine
    from welq.engine.nemotron_spec import NemotronLookupSession
    from transformers import AutoTokenizer
    ckpt = C.CAS_CKPT[tier]
    tok = AutoTokenizer.from_pretrained(str(ckpt / 'tokenizer'), trust_remote_code=True)
    t0 = time.time()
    eng = NemotronEngine(str(ckpt), max_ctx=33280, verbose=False,
                         build_dir=str(C.CAS_VBUILD), kernel_build_dir=str(C.CAS_VBUILD))
    eng.capture_graph(); eng.reset_state()
    load_s = time.time() - t0
    print(f'[cascade166:{tier}] loaded {load_s:.1f}s', flush=True)
    src = (ROOT / 'welq/engine/nemotron_engine.py').read_text()
    C.append(out, dict(kind='cas_source166', tier=tier,
                       strict_gt_16k=bool('if self.pos > 16384:' in src),
                       no_ge_16384=bool('if self.pos >= 16384:' not in src),
                       two_graph_replay=bool('self.graph_long if (self.pos > 16384' in src),
                       capture_16385=bool('_capture_one_graph(16385)' in src),
                       pass_=bool('if self.pos > 16384:' in src and 'if self.pos >= 16384:' not in src and
                                  'self.graph_long if (self.pos > 16384' in src and '_capture_one_graph(16385)' in src)))
    # boundary graph-vs-eager exactness
    for pos in (128, 2048, 8192, 16384, 16385, 32768):
        eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
        eng.step(1784, use_graph=True); torch.cuda.synchronize()
        lg_g = eng.logits.detach().float().cpu().clone()
        eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
        eng.step(1784, use_graph=False); torch.cuda.synchronize()
        lg_e = eng.logits.detach().float().cpu().clone()
        md = float((lg_g - lg_e).abs().max().item())
        C.append(out, dict(kind='cas_gve166', tier=tier, pos=pos,
                           branch='ns64' if pos > 16384 else 'ns32',
                           max_abs_diff=md, exact_equal=bool(torch.equal(lg_g, lg_e)),
                           pass_=bool(md == 0.0 and torch.equal(lg_g, lg_e))))
        print(f'[cascade166:{tier}] gve pos {pos} diff {md}', flush=True)
    # K0 decode regression at 128/2K/8K and >16K gate speed/VRAM 16K/24K/32K
    base_ids = [int(x) for x in tok(BASE_TEXT, add_special_tokens=False)['input_ids']]
    while len(base_ids) < 4096:
        base_ids = base_ids + base_ids
    base_ids = base_ids[:4096]
    for ctx in (128, 2048, 8192, 16384, 24576, 32768):
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; eng.tok_buf[0] = 1784
        tw = time.time()
        while time.time() - tw < 0.8:
            eng.step(1784, use_graph=True)
        torch.cuda.synchronize()
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
        for _ in range(16):
            eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
        n = 128; reps = 3 if ctx <= 16384 else 1
        walls = []
        for _rep in range(reps):
            eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
            for _ in range(8):
                eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
            eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
            torch.cuda.synchronize(); tt = time.perf_counter()
            for _ in range(n):
                eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
            torch.cuda.synchronize(); walls.append(time.perf_counter() - tt)
        wall = sorted(walls)[len(walls)//2]
        tok_s = n / max(wall, 1e-9)
        rec = dict(kind='cas_k0_166', tier=tier, ctx=ctx, tok_s=round(tok_s, 2),
                   ms_per_tok=round(wall / n * 1000.0, 3),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated()/2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved()/2**30, 4),
                   t3_zero=not bool(getattr(eng, '_tier_has_t3', False)))
        C.append(out, rec); print('[cascade166] K0', rec, flush=True)
    # lossless lookup fast-verify 128/128 vs target K0 (copy prompt)
    ids = [int(x) for x in tok((COPY_SRC * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n",
                               add_special_tokens=False)['input_ids']]

    def run_k0(n=128):
        eng.reset_state(); eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
        cur = eng.get_argmax(); res = []
        torch.cuda.synchronize(); tt = time.perf_counter()
        for _ in range(n):
            res.append(cur); eng.step(cur, use_graph=True); cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - tt
        return res, wall

    want, wall0 = run_k0(128)
    k0_tps = 128 / max(wall0, 1e-9)
    parities = {}
    for mode in ('auto', 'lookup', 'off'):
        sess = NemotronLookupSession(eng, spec_mode=mode, max_k=7, width=8)
        sess.prefill(ids); got = []
        torch.cuda.synchronize(); tt = time.perf_counter()
        while len(got) < 128:
            em, _rec = sess.step_greedy()
            if not em:
                break
            got.extend(int(x) for x in em)
        torch.cuda.synchronize(); wall = time.perf_counter() - tt
        got = got[:128]
        m = sum(int(x == y) for x, y in zip(want, got))
        tps = 128 / max(wall, 1e-9)
        tel = sess.telemetry()
        parities[mode] = dict(matches=int(m), total=128, match_full=bool(want == got),
                              tok_s=round(tps, 2), speedup=round(tps / max(k0_tps, 1e-9), 4),
                              requested=tel['requested_spec_mode'],
                              resolved=tel['resolved_spec_mode'],
                              lookup_enabled=tel['lookup_enabled'],
                              raw=tel['raw_post_dflash_headroom_gib'])
        C.append(out, dict(kind='cas_parity166', tier=tier, mode=mode, **parities[mode]))
        print('[cascade166] parity', mode, parities[mode], flush=True)
    k_rows = [r for r in C.rows(out) if r.get('kind') == 'cas_k0_166' and r.get('tier') == tier]
    kmin = min(r['tok_s'] for r in k_rows if r['ctx'] in (128, 2048, 8192))
    C.append(out, dict(kind='cas_summary166', tier=tier,
                       parity_pass=bool(parities['lookup']['match_full'] and parities['auto']['match_full']),
                       parity_128=bool(parities['lookup']['matches'] == 128 and parities['auto']['matches'] == 128),
                       k0_min=round(kmin, 2), load_s=round(load_s, 2)))
    try: eng.close()
    except Exception: pass
    print(f'[cascade166:{tier}] DONE', flush=True)


if __name__ == '__main__':
    main()
