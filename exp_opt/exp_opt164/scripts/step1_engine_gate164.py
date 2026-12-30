"""exp164 Part A: strict >16K ns64 gate, boundary graph/eager parity, short/long bench, fast verify.

Runs on the existing exp151 2.0 checkpoint (pre-rebuild reference) so engine changes are
isolated from checkpoint rebuild. Records:
  * source gate assertion (strict >16384, two-graph replay switch);
  * graph-vs-eager max|diff| == 0.0 at 128/2K/8K/16384/16385/20K/32K;
  * K0 decode speed at 128/2K/8K/16K vs exp151 logged baseline; 16K ns32-vs-ns64 speed;
  * >16K 24K/32K decode VRAM/T3;
  * lossless lookup fast-verify 128/128 greedy + speedup vs K0 using verify_greedy_tokens.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import torch
import common164 as C
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.lookup import LookupEngine

DEV = 'cuda:0'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', default='2.0')
    ap.add_argument('--ckpt-dir', default=None); ap.add_argument('--out', default=str(C.RES / 'step1_engine_gate164.jsonl'))
    args = ap.parse_args(); tier = args.tier; ckpt = Path(args.ckpt_dir) if args.ckpt_dir else C.OLD_CKPT[tier]
    out = Path(args.out)
    if out.exists(): out.unlink()
    t0 = time.time(); torch.set_grad_enabled(False)
    src = (ROOT / 'welq/engine/nemotron_engine.py').read_text()
    gate_ok = ('if self.pos > 16384:' in src and 'e.attention_ns64(' in src and
               'self.graph_long if (self.pos > 16384' in src)
    C.append(out, dict(kind='engine_gate_source164', strict_gt_16k=bool('if self.pos > 16384:' in src),
                       two_graph_replay=bool('self.graph_long if (self.pos > 16384' in src),
                       pass_=bool(gate_ok)))
    eng = NemotronEngine(str(ckpt), max_ctx=33280, kv_dtype='fp32', verbose=False,
                         build_dir=str(C.VBUILD), kernel_build_dir=str(EXP_KERNEL_DIR()))
    eng.capture_graph(); eng.reset_state()
    print(f'[engine164] loaded {time.time()-t0:.1f}s vram={torch.cuda.memory_allocated()/2**30:.3f}GiB', flush=True)
    # ---- boundary graph-vs-eager parity ----
    for pos in (128, 2048, 8192, 16384, 16385, 20480, 32768):
        tl = time.time()
        eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
        eng.step(1784, use_graph=True); torch.cuda.synchronize()
        lg_g = eng.logits.detach().float().cpu().clone()
        eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
        eng.step(1784, use_graph=False); torch.cuda.synchronize()
        lg_e = eng.logits.detach().float().cpu().clone()
        md = float((lg_g - lg_e).abs().max().item())
        rec = dict(kind='boundary_parity164', pos=int(pos),
                   branch='ns64' if pos > 16384 else 'ns32',
                   graph_vs_eager_max_abs_diff=md, exact_equal=bool(torch.equal(lg_g, lg_e)),
                   pass_=bool(md == 0.0 and torch.equal(lg_g, lg_e)),
                   wall_s=round(time.time() - tl, 2))
        C.append(out, rec); print('[boundary164]', rec, flush=True)
    # cross-kernel numerical handoff diagnostic at 16384/16385 (ns32 vs ns64, same state)
    for pos in (16384, 16385):
        eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
        eng.pre_step(1784); eng.graph.replay(); torch.cuda.synchronize(); a = eng.logits.detach().float().cpu().clone()
        eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
        eng.pre_step(1784); eng.graph_long.replay(); torch.cuda.synchronize(); b = eng.logits.detach().float().cpu().clone()
        C.append(out, dict(kind='handoff_cross_kernel164', pos=int(pos),
                           ns32_vs_ns64_max_abs_diff=float((a - b).abs().max().item()),
                           note='diagnostic only; graph/eager exactness uses same selected branch'))
    # ---- short-context K0 decode benchmark + 16K ns32 vs ns64 ----
    base_rows = C.rows(C.EXP151 / 'results/step3_engine_bench_2.0.jsonl')
    base_t0 = {int(r['ctx']): float(r['tok_s']) for r in base_rows if r.get('kind') == 'speed_k0_151'}
    base_speed = {128: base_t0.get(128), 2048: base_t0.get(2048), 8192: base_t0.get(8192)}
    for ctx in (128, 2048, 8192, 16384, 24576, 32768):
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; eng.tok_buf[0] = 1784
        t0w = time.time()
        while time.time() - t0w < 1.0:
            eng.step(1784, use_graph=True)
        torch.cuda.synchronize()
        eng.reset_state(); eng.pos = ctx; eng.pos_buf[0] = ctx; tokv = 1784
        for _ in range(16):
            eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
        n = 128; reps = 3 if ctx <= 16384 else 1; walls = []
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
        rec = dict(kind='k0_bench164', tier=tier, ctx=int(ctx), tokens=n, tok_s=round(tok_s, 2),
                   ms_per_tok=round(wall / n * 1000.0, 3),
                   baseline_exp151_tok_s=base_speed.get(ctx),
                   faster_than_exp151=(None if ctx not in base_speed else bool(tok_s > base_speed[ctx])),
                   peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                   peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                   t3_zero=not bool(getattr(eng, '_tier_has_t3', False)),
                   gate_128_2k_8k_min_124_8=bool(min(tok_s for _ in [0]) >= 124.8) if ctx in (128, 2048, 8192) else None,
                   wall_s=round(wall, 4))
        C.append(out, rec); print('[k0_bench164]', rec, flush=True)
    # 16K pre-fix simulated ns64 vs new ns32 first-step (fixed pos=16384, 128 reps)
    def bench_single_graph(g, pos):
        walls = []
        for _rep in range(3):
            eng.reset_state(); eng.pos = pos; eng.pos_buf[0] = pos; eng.tok_buf[0] = 1784
            for _ in range(16):
                eng.pre_step(1784); g.replay()
            torch.cuda.synchronize(); tt = time.perf_counter(); n = 128
            for _ in range(n):
                eng.pre_step(1784); g.replay()
            torch.cuda.synchronize(); walls.append(n / max(time.perf_counter() - tt, 1e-9))
        return sorted(walls)[1]
    sp32 = bench_single_graph(eng.graph, 16384)
    sp64 = bench_single_graph(eng.graph_long, 16384)
    C.append(out, dict(kind='ctx16k_gate164', pos=16384, ns32_tok_s=round(sp32, 2),
                       ns64_pre_fix_tok_s=round(sp64, 2),
                       speedup_vs_pre_fix=round(sp32 / max(sp64, 1e-9), 4),
                       pass_faster_than_pre_fix=bool(sp32 > sp64)))
    # ---- fast-verify lossless lookup + speedup ----
    tok_txt = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
               "    while i < len(a) and j < len(b):\n"
               "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
               "        else:\n            out.append(b[j]); j += 1\n"
               "    return out + a[i:] + b[j:]\n\n")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ckpt / 'tokenizer'), trust_remote_code=True)
    ids = tok((tok_txt * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n", add_special_tokens=False)['input_ids']
    ids = [int(x) for x in ids]
    max_ctx_step = 4096; eng.reset_state(); eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
    # K0 128 token greedy
    def run_k0(n=128):
        eng.reset_state(); eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
        cur = eng.get_argmax(); res = []
        torch.cuda.synchronize(); t = time.perf_counter()
        for i in range(n):
            res.append(cur)
            eng.step(cur, use_graph=True)
            cur = eng.get_argmax()
        torch.cuda.synchronize(); wall = time.perf_counter() - t
        return res, wall
    out0, wall0 = run_k0(128)
    k0_tps = 128 / max(wall0, 1e-9)
    # Lookup fast verify using verify_greedy_tokens (device argmax, one sync/round)
    def run_lookup_fast(n=128, max_k=7, width=8):
        eng.reset_state(); eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
        cur = eng.get_argmax()
        le = LookupEngine(mode='on', offloaded=False, base_width=width, abs_width=width, burst_width=width, nstrong_min=3)
        le.reset(ids)
        res = []; rounds = hits = drafted = accepted = rollbacks = 0
        torch.cuda.synchronize(); t = time.perf_counter()
        pending = cur
        while len(res) < n:
            rounds += 1
            info = le.propose(pending, max_k=max_k)
            if info is None or not info.tokens:
                drafts = []
            else:
                drafts = list(info.tokens)[:max_k]
            if not drafts:
                # still consume pending with fast graph path (no snapshot)
                eng.reset_state if False else None
                eng.step(pending, use_graph=True)
                res.append(pending)
                le.append([pending])
                pending = eng.get_argmax() if len(res) < n else 0
                continue
            hits += 1
            inputs = [pending] + drafts
            pos0 = int(eng.pos)
            snap = eng.snapshot_recurrent()
            Lgen = eng.verify_greedy_tokens(inputs)  # GPU int64 tensor
            # one host sync per round
            outs = Lgen.tolist()
            r = 0
            while r < len(drafts) and int(outs[r]) == int(drafts[r]):
                r += 1
            bonus = int(outs[r]); P = r + 1
            emitted = inputs[:P]
            res.extend(emitted)
            if P < len(inputs):
                rollbacks += 1
            eng.rollback_verify(inputs, pos0, P, snap)
            le.append(emitted); le.update_round(accepted=r, proposed=len(drafts))
            accepted += r; drafted += len(drafts)
            pending = bonus
        torch.cuda.synchronize(); wall = time.perf_counter() - t
        return res[:n], wall, dict(rounds=rounds, hits=hits, accepted=accepted, drafted=drafted,
                                   rollbacks=rollbacks, lookup=le.stats())
    out1, wall1, st1 = run_lookup_fast()
    m = sum(int(a == b) for a, b in zip(out0, out1))
    lk_tps = 128 / max(wall1, 1e-9)
    rec = dict(kind='fast_verify164', n=128, matches=int(m), total=128,
               lossless_exact=bool(m == 128 and out0 == out1),
               k0_tok_s=round(k0_tps, 2), lookup_tok_s=round(lk_tps, 2),
               speedup=round(lk_tps / max(k0_tps, 1e-9), 4),
               net_speedup=bool(lk_tps > k0_tps),
               stats=st1, wall_k0_s=round(wall0, 4), wall_lookup_s=round(wall1, 4))
    C.append(out, rec); print('[fast_verify164]', rec, flush=True)
    # note candidate vs exp151 logged baseline verdict
    k0rows = [r for r in C.rows(out) if r.get('kind') == 'k0_bench164']
    C.append(out, dict(kind='engine_gate_summary164', tier=tier,
                       source_gate=bool(gate_ok),
                       boundary_all_zero=all(r['pass_'] for r in C.rows(out) if r.get('kind') == 'boundary_parity164'),
                       short_ctx_pass=all((r['ctx'] not in (128, 2048, 8192) or r['tok_s'] >= 124.8)
                                          for r in k0rows if r['ctx'] in (128, 2048, 8192)),
                       faster_than_exp151_all=all(r['faster_than_exp151'] for r in k0rows
                                                  if r['baseline_exp151_tok_s'] is not None),
                       long_ctx_peak_ok=all(r['peak_reserved_gib'] <= 14.80 for r in k0rows if r['ctx'] >= 16384),
                       long_ctx_t3_zero=all(r['t3_zero'] for r in k0rows),
                       fast_verify_lossless=bool(rec['lossless_exact']),
                       fast_verify_net_speedup=bool(rec['net_speedup']),
                       wall_s=round(time.time() - t0, 1)))
    try: eng.close()
    except Exception: pass
    print('[engine164] DONE', json.dumps(C.rows(out)[-1], sort_keys=True), flush=True)


def EXP_KERNEL_DIR():
    return C.WORK / 'extbuild_nemotron164'


if __name__ == '__main__':
    main()
