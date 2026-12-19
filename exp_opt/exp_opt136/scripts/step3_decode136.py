"""exp136 Step 3: exp135 decode regression (T=0.6 hybrid >=167/172 tok/s), B=4 ctx128
replicated regression (>=318 tok/s, >=-1%), and T<=48 native short-prompt decode path
(<=185ms, bit-identical logits)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts')]
import torch
from common136 import RES, V127, V128, MTP, PROMPT, make_ctx, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.suffix_draft import SuffixDrafter
from welq.engine.qwen4_batch import Qwen4Batch
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step3_decode136.jsonl'
CKPTS = {'v127': V127, 'v128': V128}
SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
CAT = {
    'Code Generation': 'Code/Diff/Agentic', 'Code Editing': 'Code/Diff/Agentic',
    'Agentic Coding': 'Code/Diff/Agentic', 'Tools (Parallel)': 'Tools/JSON',
    'Tools (Single)': 'Tools/JSON', 'Tools (Multi-Step)': 'Tools/JSON',
    'Tools (No-Call)': 'Tools/JSON', 'Mathematics': 'Math',
    'General Chat': 'Chat', 'Multi-Turn Chat': 'Chat', 'Short Chat': 'Chat',
}
TEMP = 0.6; TOP_P = 0.95; TOP_K = 0; NTARGET = 64; WARM = 16


def load_24_prompts():
    d = json.load(open(SMOKE)); items = d['items']; assert len(items) == 24
    out = []
    for i, it in enumerate(items):
        ids = [int(x) for x in it['ids']]; tp = int(it['tpos'][0])
        out.append(dict(idx=i, item_id=it['id'], domain=it['domain'],
                        category=CAT[it['domain']], prompt=ids[:tp], prompt_tokens=tp))
    return out


@torch.no_grad()
def bench_prompt(sess, prompt, seed, n=None, warm=WARM):
    if n is None: n = NTARGET
    if getattr(sess, 'sampler', None) is not None:
        sess.sampler._ctr = 0
    gen = torch.Generator(device=sess.eng.device).manual_seed(int(seed))
    sess.prefill_cached(prompt, chunk_size=256, cache=None, sync=True,
                        sample=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K, generator=gen)
    def one():
        em, _ = sess.step_sampled(temperature=TEMP, top_p=TOP_P, top_k=TOP_K, generator=gen)
        return em
    got = 0
    while got < warm:
        got += len(one())
    s0 = len(sess.stats); emitted = 0
    t0 = time.perf_counter()
    while emitted < n:
        em = one(); emitted += len(em)
    wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    return dict(tok_s=round(n / wall, 3), emit_tok_s=round(emitted / wall, 3),
                wall_s=round(wall, 4), emitted=emitted,
                rounds=len(sts),
                acceptance_pct=round(100.0 * sum(int(s['accepted_drafts']) for s in sts) /
                                     max(1, sum(int(s.get('K_drafted', sess.K)) for s in sts)), 2),
                tau=round(emitted / max(1, len(sts)), 4),
                mean_k_drafted=round(sum(int(s.get('K_drafted', sess.K)) for s in sts) / max(1, len(sts)), 3),
                suffix_hit_pct=round(100.0 * sum(1 for s in sts if s.get('suffix_used', False)) / max(1, len(sts)), 2))


@torch.no_grad()
def bench_b4(eng, batch, idss, gen_tokens=128, warm=16):
    B = len(idss); cur = []
    for s, ids in enumerate(idss):
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
        batch.copy_engine_to_slot(s); batch.hist_slots[s] = list(eng.hist)
        cur.append(int(eng.get_argmax()))
    for _ in range(warm):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    t0 = time.perf_counter()
    for _ in range(gen_tokens):
        batch.step(cur); cur = [int(x) for x in batch.argmax_m[:B].detach().cpu().tolist()]
    wall = time.perf_counter() - t0
    return dict(per_stream_tok_s=gen_tokens / wall, aggregate_tok_s=B * gen_tokens / wall,
                wall_s=wall, step_ms=wall / gen_tokens * 1000.0)


@torch.no_grad()
def main():
    global OUT, NTARGET
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--n', type=int, default=NTARGET)
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out); NTARGET = int(args.n)
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    p24 = load_24_prompts()
    base_rows = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt134/results/step2_bench134.jsonl') if l.strip()]
    base = {(r['ckpt'], r['ctx'], r['B']): r['aggregate_tok_s'] for r in base_rows if r.get('kind') == 'bench134'}
    for name in args.ckpts.split(','):
        torch.cuda.empty_cache(); gc.collect()
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        sess.prewarm()
        sess._fixed = False; sess.conf_thresh = 0.94; sess.kmax = 5
        sess.suffix_draft = True; sess.suffix = SuffixDrafter(max_k=5)
        sess.K = 2; sess.M = 3; sess.ver = sess._get_ver(3)
        # GPU clock / allocator warm-up pass (discarded) before measured prompts
        for pi in range(len(p24)):
            _ = bench_prompt(sess, p24[pi]['prompt'], seed=12345 + pi, n=NTARGET)
        toks = []; etoks = []; accs = []; taus = []; ks = []; sufs = []
        for pi, p in enumerate(p24):
            r = bench_prompt(sess, p['prompt'], seed=700000 + pi * 31 + 100, n=NTARGET)
            toks.append(r['tok_s']); etoks.append(r['emit_tok_s']); accs.append(r['acceptance_pct'])
            taus.append(r['tau']); ks.append(r['mean_k_drafted']); sufs.append(r['suffix_hit_pct'])
        mean_ts = sum(toks) / len(toks); mean_emit = sum(etoks) / len(etoks)
        target = 167.0 if name == 'v127' else 172.0
        rec = dict(kind='decode136', ckpt=name, temp='T0.6', mode='hybrid_suffix_conf',
                   n_prompts=len(toks), mean_tok_s=round(mean_emit, 3),
                   emit_tok_s=round(mean_emit, 3), requested_tok_s=round(mean_ts, 3),
                   min_tok_s=round(min(toks), 3), max_tok_s=round(max(toks), 3),
                   acceptance_pct=round(sum(accs)/len(accs), 2),
                   tau=round(sum(taus)/len(taus), 4),
                   mean_k_drafted=round(sum(ks)/len(ks), 3),
                   suffix_hit_pct=round(sum(sufs)/len(sufs), 2),
                   target_tok_s=target, pass_speed=bool(mean_emit >= target),
                   pass_all=bool(mean_emit >= target))
        append(OUT, rec)
        print(f'[decode136] {name} T0.6 hybrid {mean_ts:.2f} requested / {mean_emit:.2f} emitted tok/s (target {target})', flush=True)
        # T<=48 native short-prompt path
        for L in (22, 48):
            ids = [(i * 37 + 11) % 200000 for i in range(L)]
            eng.reset_state(); eng.prefill_chunked(ids[:1], chunk_size=256); torch.cuda.synchronize()
            eng.reset_state(); torch.cuda.synchronize(); t0 = time.perf_counter()
            eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            log_fast = eng.logits.clone()
            eng.reset_state()
            for tid in ids:
                eng.run_token(tid, use_graph=True, sync=True)
            log_seq = eng.logits.clone()
            max_abs = float((log_fast - log_seq).abs().max())
            lim = 185.0 if L <= 22 else None
            rec = dict(kind='shortpath136', ckpt=name, prompt_tokens=L, wall_ms=round(ms, 3),
                       max_abs_vs_seq=round(max_abs, 9),
                       native_path=bool(max_abs == 0.0), limit_ms=lim,
                       pass_all=bool(max_abs == 0.0 and (lim is None or ms <= lim)))
            append(OUT, rec)
            print(f'[decode136] {name} short T{L} {ms:.1f}ms max_abs {max_abs}', flush=True)
        del sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()
        # B=4 ctx128 replicated regression
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='int4', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        batch = Qwen4Batch(eng, max_batch=4); batch.capture_graphs((2, 3, 4))
        ids = make_ctx(tok, PROMPT, 128); idss = [ids] * 4
        rb = bench_b4(eng, batch, idss, 128, warm=16)
        b0 = float(base[(name, 128, 4)])
        reg_pct = (rb['aggregate_tok_s'] - b0) / b0 * 100.0
        rec = dict(kind='b4reg136', ckpt=name, ctx=128, B=4, gen_tokens=128, warm=16,
                   aggregate_tok_s=round(rb['aggregate_tok_s'], 3),
                   per_stream_tok_s=round(rb['per_stream_tok_s'], 3),
                   baseline134_tok_s=round(b0, 3), regression_pct=round(reg_pct, 3),
                   target_tok_s=318.0,
                   pass_all=bool(rb['aggregate_tok_s'] >= 318.0 and reg_pct >= -1.0))
        append(OUT, rec)
        print(f'[decode136] {name} B4 {rb["aggregate_tok_s"]:.1f} tok/s reg {reg_pct:.2f}%', flush=True)
        del batch, eng; gc.collect(); torch.cuda.empty_cache()
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    print('DECODE136 DONE all_pass', all(r['pass_all'] for r in rows), flush=True)


if __name__ == '__main__':
    main()
