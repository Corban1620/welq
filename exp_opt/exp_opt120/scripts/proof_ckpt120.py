"""exp120 proof checkpoint directory assembly and R1/R2 gate evaluation."""
from __future__ import annotations
import sys, os, json, shutil, math, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
EXP = ROOT / 'exp_opt/exp_opt120'; WORK = EXP / 'work'; RES = EXP / 'results'
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'

def link_file(src, dst):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    os.link(os.path.realpath(src), dst)

def symlink_file(src, dst):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    os.symlink(os.path.realpath(src), dst)

def assemble(tag, Lstar):
    cand = WORK / f'proof_{tag}_L{Lstar:02d}.pt'
    assert cand.exists(), cand
    out = WORK / f'proof_ckpt_{tag}'
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for L in range(40):
        name = f'layer_{L:02d}.pt'
        if L == Lstar:
            link_file(cand, out / name)
        else:
            link_file(V118 / name, out / name)
    for name in ['fixed_text.pt', 'lm_head_meta.json', 'engram_nf4_lut.bin', 'progress.json', 'checkpoint_meta.json']:
        if (V118 / name).exists():
            shutil.copyfile(V118 / name, out / name)
    for name in ['embed_tokens.bin', 'engram_had128_nf4.bin', 'lm_head_int6.bin']:
        symlink_file(V118 / name, out / name)
    assert not (out / 'delta_scale_sidecar.json').exists()
    print('assembled', tag, out, flush=True)
    return out

def gate(Lstar):
    cap = [json.loads(l) for l in open(RES / 'proof_capture120.jsonl') if l.strip()][0]
    qrecs = {}
    for l in open(RES / 'proof_quant120.jsonl'):
        if not l.strip(): continue
        r = json.loads(l)
        if r['layer'] == Lstar: qrecs[r['candidate'].split('_')[0]] = r
    ev = {}
    for l in open(RES / 'proof_eval120.jsonl'):
        if not l.strip(): continue
        r = json.loads(l)
        ev[(r['label'], r['split'])] = r
    v118_agentic = None
    p = RES / 'check_eval118.jsonl'
    if p.exists() and p.stat().st_size > 0:
        v118_agentic = json.loads(open(p).readline())['overall']['kl_nats_per_token']
    else:
        v118_agentic = 0.22553046940298827
    v118_smoke = json.loads(open(ROOT / 'exp_opt/exp_opt118/results/step2_welq_smoke118.jsonl').readline())['overall']['kl_nats_per_token']
    thresh_smoke = 0.0845
    rows = {}
    for tag in ('R1', 'R2'):
        ea = ev.get((tag, 'agentic'))
        es = ev.get((tag, 'smoke'))
        assert ea is not None and es is not None, (tag, sorted(ev))
        kl_a = ea['overall']['kl_nats_per_token']
        kl_s = es['overall']['kl_nats_per_token']
        rows[tag] = dict(tag=tag, agentic_kl=kl_a, agentic_delta_vs_v118=kl_a - v118_agentic,
                         agentic_top1=ea['overall']['top1_agreement_pct'],
                         smoke_kl=kl_s, smoke_delta_vs_v118=kl_s - v118_smoke,
                         smoke_top1=es['overall']['top1_agreement_pct'],
                         passes_agentic=bool(kl_a < v118_agentic),
                         passes_smoke=bool(kl_s <= v118_smoke and kl_s <= thresh_smoke),
                         qrec=qrecs.get(tag))
        rows[tag]['passes'] = bool(rows[tag]['passes_agentic'] and rows[tag]['passes_smoke'])
    passing = [t for t in ('R1', 'R2') if rows[t]['passes']]
    passed = len(passing) > 0
    if passed:
        winner = min(passing, key=lambda t: rows[t]['agentic_kl'])
        wq = rows[winner]['qrec']
        winner_n_prior = float(wq['n_prior'])
        winner_alloc = 'v118_rates' if winner == 'R1' else 'error_proxy_realloc'
        print('PROOF GATE PASS winner', winner, 'n_prior', winner_n_prior, 'alloc', winner_alloc, flush=True)
    else:
        winner = None; winner_n_prior = None; winner_alloc = None
        print('PROOF GATE FAIL', json.dumps(rows, sort_keys=True), flush=True)
    rec = dict(kind='proof_gate120', layer=Lstar, pass_=bool(passed),
               winner=winner, winner_n_prior=winner_n_prior, winner_alloc=winner_alloc,
               v118_agentic_kl=v118_agentic, v118_smoke_kl=v118_smoke,
               smoke_threshold=thresh_smoke, rows=rows, capture=cap,
               gate_rule='strictly lower Agentic KL vs v118 AND smoke KL <= v118 (<=0.0845)')
    with open(RES / 'proof_gate120.jsonl', 'w') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: rec[k] for k in ('layer','pass_','winner','winner_n_prior','winner_alloc','v118_agentic_kl','v118_smoke_kl')}, sort_keys=True), flush=True)
    for t in ('R1','R2'):
        r = rows[t]
        print(t, 'agentic %.6f delta %+.6f top1 %.3f smoke %.6f delta %+.6f passes %s' %
              (r['agentic_kl'], r['agentic_delta_vs_v118'], r['agentic_top1'], r['smoke_kl'],
               r['smoke_delta_vs_v118'], r['passes']), flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['dirs','gate'], required=True)
    ap.add_argument('--layer', type=int, default=25)
    args = ap.parse_args()
    if args.stage == 'dirs':
        assemble('R1', args.layer); assemble('R2', args.layer)
    else:
        gate(args.layer)

if __name__ == '__main__':
    main()
