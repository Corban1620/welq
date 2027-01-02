"""exp168 engine lossless greedy parity (auto/mtp/lookup vs K0) + graph-vs-eager."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import torch
import common168 as C
import gates168_lib as G

PROMPTS = [
    ('natural', 'Write a concise Python function that merges two sorted integer lists into one '
                'sorted list without using itertools. Include two example calls.'),
    ('repeat', 'Repeat the following sequence exactly and then explain each step briefly: '
               'alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta.'),
]


@torch.no_grad()
def graph_vs_eager(eng, ids, out):
    eng.reset_state(); eng.prefill_chunked(list(ids))
    snap = G.snapshot_state(eng, kv_rows=8)
    tok = 200
    # graph path
    eng.run_token(tok, use_graph=True, sync=True)
    lg_graph = eng.logits.detach().clone()
    arg_graph = eng.get_argmax()
    G.restore_state(eng, snap)
    eng.pre_step(tok)
    eng._forward_ops()
    torch.cuda.synchronize()
    lg_eager = eng.logits.detach().clone()
    arg_eager = eng.get_argmax()
    diff = float((lg_graph - lg_eager).abs().max().item())
    ok = bool(diff == 0.0 and arg_graph == arg_eager)
    C.append(out, dict(kind='gve168', token=tok, max_abs_diff=diff, graph_argmax=arg_graph,
                       eager_argmax=arg_eager, exact_equal=bool(diff == 0.0), pass_=ok))
    print('[gve168] max_abs_diff', diff, 'arg', arg_graph, arg_eager, 'PASS' if ok else 'FAIL', flush=True)
    return ok


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--ntok', type=int, default=128)
    ap.add_argument('--max-ctx', type=int, default=2048)
    ap.add_argument('--kv-dtype', default='fp32')
    ap.add_argument('--skip-mc', action='store_true')
    args = ap.parse_args()
    out = C.RES / f'step4_lossless168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    tok = G.load_tokenizer(args.tier)
    t0 = time.time()
    eng = G.make_engine(args.tier, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, load_mtp=True)
    eng.capture_graph(); eng.reset_state()
    print('[lossless168] loaded', args.tier, round(time.time() - t0, 1), flush=True)
    gve_ok = True
    # graph vs eager on first prompt after prefill
    ids0 = G.render_ids(tok, PROMPTS[0][1], True)
    gve_ok = graph_vs_eager(eng, ids0, out)
    # greedy references
    prompt_ids = []
    refs = []
    for name, text in PROMPTS:
        ids = G.render_ids(tok, text, True)
        prompt_ids.append(ids)
        ref = G.k0_generate(eng, ids, args.ntok)
        refs.append(ref)
        print(f'[lossless168] {args.tier} {name} K0 ref {len(ref)}', flush=True)
    all_ok = bool(gve_ok)
    for mode in ('auto', 'mtp', 'lookup'):
        tot_match = 0; tot_tok = 0; per = []
        for (name, text), ids, ref in zip(PROMPTS, prompt_ids, refs):
            got, recs, sess = G.spec_generate(eng, ids, args.ntok, mode=mode, K=4, seed=1234)
            m = sum(int(a == b) for a, b in zip(got, ref[:len(got)]))
            ok_p = (len(got) == len(ref) and got == ref)
            fused = {}
            for r in recs:
                fused[r.get('fused', '?')] = fused.get(r.get('fused', '?'), 0) + 1
            per.append(dict(prompt=name, n=len(got), ref_n=len(ref), match=m, pass_exact=bool(ok_p),
                            rounds=len(recs), fused=fused,
                            stats={k: round(v, 3) if isinstance(v, float) else v
                                   for k, v in sess.stats.items()}))
            tot_match += m; tot_tok += len(ref)
            if not ok_p:
                print(f'[lossless168] {args.tier} {mode} {name} MISMATCH {m}/{len(ref)}', flush=True)
        res = dict(kind='lossless168', tier=args.tier, mode=mode, tokens_per_prompt=args.ntok,
                   prompts=len(PROMPTS), match=tot_match, total=tot_tok,
                   pass_all=all(x['pass_exact'] for x in per), per_prompt=per)
        C.append(out, res)
        all_ok = all_ok and res['pass_all']
        print(f"[lossless168] {args.tier} {mode} {tot_match}/{tot_tok}",
              'PASS' if res['pass_all'] else 'FAIL', flush=True)
    C.append(out, dict(kind='lossless168_summary', tier=args.tier, gve_pass=bool(gve_ok),
                       all_pass=bool(all_ok), wall_s=round(time.time() - t0, 1)))
    print('[lossless168] SUMMARY', args.tier, 'PASS' if all_ok else 'FAIL',
          round(time.time() - t0, 1), flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
