"""exp119 Step A.1 analysis: sequence-length stats, top-5 contributing conversations,
and swap/baseline summary tables from forensic119 JSONL outputs."""
from __future__ import annotations
import sys, json, math, argparse, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np

IN_FULL = ROOT / 'exp_opt/exp_opt118/work/qwen4_full_inputs.json'
MANIFEST = ROOT / 'welq/eval/MANIFEST.json'
DOMAINS = ['Tools (Parallel)', 'Tools (Single)', 'Code Generation', 'Mathematics', 'Code Editing',
           'Tools (Multi-Step)', 'General Chat', 'Tools (No-Call)', 'Multi-Turn Chat',
           'Agentic Coding', 'Short Chat']


def load_runs(p):
    out = {}
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        out[r['run']] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=str(ROOT / 'exp_opt/exp_opt119/results'))
    ap.add_argument('--prefix', default='stepA1')
    args = ap.parse_args()
    od = Path(args.out_dir); od.mkdir(parents=True, exist_ok=True)
    raw = json.load(open(IN_FULL))
    items = raw['items']
    # ---- sequence length stats per domain + target per-conversation table ----
    by = {d: [] for d in DOMAINS}
    for it in items:
        by[it['domain']].append(it)
    seq_rows = []
    target_items = sorted(by['Agentic Coding'], key=lambda x: len(x['ids']))
    for d in DOMAINS:
        xs = by[d]
        L = [len(x['ids']) for x in xs]
        A = [len(x['tpos']) for x in xs]
        seq_rows.append(dict(domain=d, conversations=len(xs), assistant_tokens=sum(A),
                             seq_tokens=sum(L), seq_min=min(L),
                             seq_median=float(statistics.median(L)), seq_max=max(L),
                             seq_mean=round(sum(L) / len(L), 2),
                             asst_min=min(A), asst_median=float(statistics.median(A)),
                             asst_max=max(A), asst_mean=round(sum(A) / len(A), 2)))
    other = [row for row in seq_rows if row['domain'] != 'Agentic Coding']
    tgt = [row for row in seq_rows if row['domain'] == 'Agentic Coding'][0]
    seq_rec = dict(kind='agentic_seqlen119', target=tgt, others=seq_rows,
                   other_seq_min=min(r['seq_min'] for r in other),
                   other_seq_median_range=[min(r['seq_median'] for r in other),
                                           max(r['seq_median'] for r in other)],
                   other_seq_max=max(r['seq_max'] for r in other),
                   other_seq_mean_range=[min(r['seq_mean'] for r in other),
                                         max(r['seq_mean'] for r in other)],
                   target_conversations=[dict(id=x['id'], seq_len=len(x['ids']),
                                              assistant_tokens=len(x['tpos']),
                                              total_tokens=x.get('total_tokens')) for x in target_items])
    with open(od / f'{args.prefix}_seqlen119.jsonl', 'w') as f:
        f.write(json.dumps(seq_rec, sort_keys=True) + '\n')
    # ---- runs ----
    runs = load_runs(od / f'{args.prefix}_runs.jsonl')
    assert 'mia_base' in runs and 'welq118_base' in runs, sorted(runs)
    base = runs['welq118_base']; mia = runs['mia_base']
    # per-conv join by id
    def per_conv_map(r):
        return {c['id']: c for c in r['per_conv']}
    bc = per_conv_map(base); mc = per_conv_map(mia)
    seq_by_id = {x['id']: len(x['ids']) for x in target_items}
    rows = []
    for cid in sorted(bc):
        b = bc[cid]; m = mc[cid]
        assert b.get('tokens', b.get('assistant_tokens')) == m.get('tokens', m.get('assistant_tokens'))
        nt = b.get('tokens', b.get('assistant_tokens'))
        klb = b['kl_sum'] / nt; klm = m['kl_sum'] / nt
        contrib = b['kl_sum'] - m['kl_sum']
        rows.append(dict(id=cid, domain=b['domain'], tokens=nt, seq_len=seq_by_id.get(cid),
                         kl_v118=klb, kl_mia=klm, delta_kl=klb - klm,
                         excess_nats=contrib,
                         excess_share_pct=None,
                         top1_v118=100.0 * b['top1'] / nt,
                         top1_mia=100.0 * m['top1'] / nt,
                         bf16_ppl=math.exp(b['nll_t'] / nt),
                         v118_ppl=math.exp(b['nll_q'] / nt),
                         mia_ppl=math.exp(m['nll_q'] / nt)))
    total_excess = sum(r['excess_nats'] for r in rows)
    for r in rows:
        r['excess_share_pct'] = 100.0 * r['excess_nats'] / total_excess if total_excess else 0.0
    rows.sort(key=lambda r: r['excess_nats'], reverse=True)
    for i, r in enumerate(rows):
        r['rank'] = i + 1
    top5 = rows[:5]
    with open(od / f'{args.prefix}_top5_119.jsonl', 'w') as f:
        f.write(json.dumps(dict(kind='agentic_top5_excess119', overall_excess_kl_nats=total_excess,
                                overall_delta_kl=base['overall']['kl_nats_per_token'] - mia['overall']['kl_nats_per_token'],
                                per_conv=rows, top5=top5), sort_keys=True) + '\n')
    # ---- swap summary ----
    swap_names = ['welq118_base', 'swap_engram', 'swap_spine_all', 'swap_GDN_only', 'swap_QSA_only',
                  'swap_routed_all', 'swap_L0_9', 'swap_L10_19', 'swap_L20_29', 'swap_L30_39', 'swap_lm_head']
    base_kl = base['overall']['kl_nats_per_token']
    swap_rows = []
    for nm in swap_names:
        if nm not in runs:
            continue
        r = runs[nm]; ov = r['overall']
        swap_rows.append(dict(run=nm, model=r.get('model'), kl=ov['kl_nats_per_token'],
                              delta_kl_vs_v118=ov['kl_nats_per_token'] - base_kl,
                              top1=ov['top1_agreement_pct'],
                              delta_top1_vs_v118=ov['top1_agreement_pct'] - base['overall']['top1_agreement_pct'],
                              delta_ppl_pct=ov['delta_ppl_pct'],
                              quant_ppl=ov['quant_ppl'],
                              wall_s=r.get('wall_s'),
                              lm_head=r.get('lm_head')))
    summary = dict(kind='agentic_swaps119', mia_overall=mia['overall'],
                   v118_overall=base['overall'], v118_minus_mia_kl=
                   base['overall']['kl_nats_per_token'] - mia['overall']['kl_nats_per_token'],
                   v118_minus_mia_kl_pct=100.0 * (base['overall']['kl_nats_per_token'] /
                                                  mia['overall']['kl_nats_per_token'] - 1.0),
                   v118_minus_mia_top1_pp=base['overall']['top1_agreement_pct'] - mia['overall']['top1_agreement_pct'],
                   per_conv=rows, top5=top5, swap_rows=swap_rows)
    with open(od / f'{args.prefix}_summary119.jsonl', 'w') as f:
        f.write(json.dumps(summary, sort_keys=True) + '\n')
    print(json.dumps(dict(mia=mia['overall'], v118=base['overall'],
                          v118_minus_mia_kl_pct=summary['v118_minus_mia_kl_pct'],
                          top5=[(r['id'], round(r['seq_len'] or 0), round(r['delta_kl'], 5),
                                 round(r['excess_share_pct'], 1)) for r in top5],
                          swaps=[(r['run'], round(r['kl'], 6), round(r['delta_kl_vs_v118'], 6),
                                  round(r['delta_top1_vs_v118'], 3)) for r in swap_rows]),
                     indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
