"""exp131 Step 1 CPU post-process: aggregate 24-prompt after rows and exp130 before
baseline into summary rows with speed targets and T=0.6-vs-T=0 overhead reduction."""
from __future__ import annotations
import json, statistics, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt131/results'
BEFORE = ROOT / 'exp_opt/exp_opt130/results/step2_bench130.jsonl'
OUT = RES / 'step1_summary131.jsonl'
TARGETS = {('v127', 0): 121.0, ('v127', 2): 152.0, ('v128', 0): 123.0, ('v128', 2): 160.0}
MTP_TARGETS = {'v127': 150.0, 'v128': 158.0}
CATS = ['Code/Diff/Agentic', 'Tools/JSON', 'Math', 'Chat']


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(1, len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    after = [json.loads(l) for l in open(RES / 'step1_bench131.jsonl') if l.strip()]
    after = [r for r in after if r.get('kind') == 'step1_bench131']
    before_rows = [json.loads(l) for l in open(BEFORE) if l.strip()]
    rows = []
    gate = True
    for ck in ('v127', 'v128'):
        for K in (0, 2):
            ar = [r for r in after if r['ckpt'] == ck and r['K'] == K]
            assert len(ar) == 24, (ck, K, len(ar))
            br = [r for r in before_rows if r.get('kind') == 'step2_bench130' and r['ckpt'] == ck
                  and r['mode'] == 'sampled' and r['K'] == K]
            gr = [r for r in before_rows if r.get('kind') == 'step2_bench130' and r['ckpt'] == ck
                  and r['mode'] == 'greedy' and r['K'] == K]
            assert len(br) == 24 and len(gr) == 24
            after_tps = mean(r['tok_s'] for r in ar)
            before_tps = mean(r['tok_s'] for r in br)
            greedy_tps = mean(r['tok_s'] for r in gr)
            before_ov = (greedy_tps - before_tps) / greedy_tps * 100.0
            after_ov_raw = (greedy_tps - after_tps) / greedy_tps * 100.0
            after_ov = max(0.0, after_ov_raw)
            red = (1.0 - after_ov / before_ov) * 100.0 if before_ov > 0 else 0.0
            target = TARGETS[(ck, K)]
            pass_target = after_tps >= target
            pass_overhead = red >= 60.0
            if not (pass_target and pass_overhead):
                gate = False
            cat = {}
            for c in CATS:
                cr = [r for r in ar if r['category'] == c]
                cat[c] = round(mean(r['tok_s'] for r in cr), 3)
            rec = dict(kind='step1_summary131', ckpt=ck, K=K, n_prompts=len(ar),
                       after_tok_s=round(after_tps, 3), before_tok_s=round(before_tps, 3),
                       greedy_tok_s=round(greedy_tps, 3), target_tok_s=target,
                       before_overhead_pct=round(before_ov, 3),
                       after_overhead_pct=round(after_ov, 3),
                       overhead_reduction_pct=round(red, 2),
                       pass_target=bool(pass_target), pass_overhead=bool(pass_overhead),
                       pass_all=bool(pass_target and pass_overhead),
                       mtp_release_target=MTP_TARGETS[ck] if K == 2 else None,
                       pass_mtp_release=bool(after_tps >= MTP_TARGETS[ck]) if K == 2 else None,
                       fallbacks_total=sum(int(r.get('fallbacks', 0)) for r in ar),
                       native_calls_total=sum(int(r.get('native_calls', 0)) for r in ar),
                       category_tok_s=cat,
                       mean_tau=round(mean(r['tau'] for r in ar), 4),
                       mean_acceptance_pct=round(mean(r['acceptance_pct'] for r in ar), 2),
                       mean_draft_ms=round(mean(r['draft_ms'] for r in ar), 4),
                       mean_verify_ms=round(mean(r['verify_ms'] for r in ar), 4))
            rows.append(rec)
            print(json.dumps(rec, sort_keys=True), flush=True)
    rows.append(dict(kind='step1_summary_gate131', pass_all=bool(gate)))
    with open(args.out, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('STEP1_SUMMARY gate', gate)


if __name__ == '__main__':
    main()
