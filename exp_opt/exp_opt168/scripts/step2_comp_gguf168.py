"""exp168 Step 2: score a GGUF competitor with libllama exact token sequences and
compare full-vocab logprobs against the frozen BF16 Sage teacher cache.
Streams metrics per task (no logits written to disk)."""
from __future__ import annotations
import os, sys, json, time, math, subprocess, argparse, gc, struct
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import common168 as C

HELPER = ROOT / 'exp_opt/exp_opt168/scripts/llama_eval168'
TOK_REC = struct.Struct('<ifiii')


def run_and_score(gguf, work, label, n_ctx=4096, out_path=None, keep_tasks=False):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    tokdir = work / 'tok'; tokdir.mkdir(exist_ok=True)
    recs = [json.loads(l) for l in open(C.EVAL / 'eval_sage_a15_11domain.jsonl') if l.strip()]
    wz = np.load(C.WT2 / 'wt2_slice.npz')['tokens']
    tasks = work / 'tasks.tsv'
    with open(tasks, 'w') as f:
        f.write(f'MODEL\t{gguf}\n')
        for i, r in enumerate(recs):
            pred = [p - 1 for p in r['tpos']]
            assert all(p >= 0 for p in pred)
            f.write(f"{i}\t{C.TEACHER / 'eval' / (r['id'] + '.npy')}\t0\t{tokdir / f'e{i}.bin'}\t"
                    f"{','.join(str(int(x)) for x in r['ids'])}\t{','.join(str(x) for x in pred)}\n")
        for w in range(32):
            pred = list(range(2047))
            f.write(f"{1000 + w}\t{C.TEACHER / 'wt2_logprobs.f16.npy'}\t{w * 2047}\t{tokdir / f'w{w:02d}.bin'}\t"
                    f"{','.join(str(int(x)) for x in wz[w].tolist())}\t{','.join(str(x) for x in pred)}\n")
    env = os.environ.copy()
    # the system llama.cpp HIP package targets gfx1200; expose gfx1200 to it only
    env['HSA_OVERRIDE_GFX_VERSION'] = '12.0.0'
    t0 = time.time()
    with open(work / 'helper.stdout', 'w') as so, open(work / 'helper.stderr', 'w') as se:
        r = subprocess.run([str(HELPER), str(tasks), str(n_ctx)], env=env, stdout=so, stderr=se)
    print(f'[gguf {label}] helper rc={r.returncode} wall={time.time()-t0:.1f}s stderr_tail='
          f'{Path(work / "helper.stderr").read_text()[-250:]}', flush=True)
    if r.returncode != 0:
        raise RuntimeError(f'llama eval failed rc={r.returncode}: {Path(work / "helper.stderr").read_text()[-1000:]}')
    sums = {}
    for ln in open(work / 'helper.stdout'):
        ln = ln.strip()
        if not ln.startswith('{'): continue
        d = json.loads(ln); sums[int(d['idx'])] = d
    assert len(sums) == len(recs) + 32, len(sums)
    domains = sorted({rec['domain'] for rec in recs})
    dom = {d: dict(tokens=0, kl_sum=0.0, top1=0, nll_t=0.0, nll_q=0.0, kls=[], worst=[]) for d in domains}
    all_kl = []; ttok = 0; tkl = 0.0; ttop = 0; tnt = 0.0; tnq = 0.0
    for i, rec in enumerate(recs):
        d = sums[i]; n = int(d['n']); assert n == len(rec['tpos'])
        dd = dom[rec['domain']]
        dd['tokens'] += n; dd['kl_sum'] += float(d['sum_kl']); dd['top1'] += int(d['top1'])
        dd['nll_t'] += float(d['sum_nll_t']); dd['nll_q'] += float(d['sum_nll_q'])
        raw = (tokdir / f'e{i}.bin').read_bytes()
        assert len(raw) == n * TOK_REC.size, (i, len(raw), n)
        kls = []
        for j in range(n):
            pos, kl, tgt, t_top, q_top = TOK_REC.unpack_from(raw, j * TOK_REC.size)
            kls.append(float(kl))
            if kl > 0:
                item = dict(conv=rec['id'], pos=int(pos), kl=float(kl), target=int(tgt),
                            t_top=int(t_top), q_top=int(q_top))
                if len(dd['worst']) < 20: dd['worst'].append(item)
                elif item['kl'] > dd['worst'][-1]['kl']:
                    dd['worst'][-1] = item
                dd['worst'].sort(key=lambda x: -x['kl']); dd['worst'] = dd['worst'][:20]
        dd['kls'].extend(kls); all_kl.extend(kls)
        ttok += n; tkl += float(d['sum_kl']); ttop += int(d['top1'])
        tnt += float(d['sum_nll_t']); tnq += float(d['sum_nll_q'])
        (tokdir / f'e{i}.bin').unlink()
    per_domain = []
    for domname in domains:
        dd = dom[domname]
        if dd['tokens'] == 0: continue
        per_domain.append(dict(domain=domname, tokens=dd['tokens'], mean_kl=dd['kl_sum'] / dd['tokens'],
                               median_kl=float(np.median(dd['kls'])),
                               p90_kl=float(np.percentile(dd['kls'], 90)),
                               top1_pct=100.0 * dd['top1'] / dd['tokens'],
                               bf16_ppl=math.exp(dd['nll_t'] / dd['tokens']),
                               quant_ppl=math.exp(dd['nll_q'] / dd['tokens']),
                               top20_worst=dd['worst'][:20]))
    overall = dict(tokens=ttok, mean_kl=tkl / ttok, median_kl=float(np.median(all_kl)),
                   p90_kl=float(np.percentile(all_kl, 90)), top1_pct=100.0 * ttop / ttok,
                   bf16_ppl=math.exp(tnt / ttok), quant_ppl=math.exp(tnq / ttok),
                   delta_ppl_pct=100.0 * (math.exp(tnq / ttok) / math.exp(tnt / ttok) - 1.0))
    wt_kls = []; wt_top = 0; wt_n = 0; wt_nt = 0.0; wt_nq = 0.0
    for w in range(32):
        d = sums[1000 + w]; n = int(d['n'])
        wt_kls.append((float(d['sum_kl']), n)); wt_top += int(d['top1'])
        wt_n += n; wt_nt += float(d['sum_nll_t']); wt_nq += float(d['sum_nll_q'])
        raw = (tokdir / f'w{w:02d}.bin').read_bytes()
        assert len(raw) == n * TOK_REC.size
        # collect per-token KL for median/p90
        for j in range(n):
            _, kl, *_ = TOK_REC.unpack_from(raw, j * TOK_REC.size)
            wt_kls.append(float(kl))
        (tokdir / f'w{w:02d}.bin').unlink()
    wt_vals = [x for x in wt_kls if isinstance(x, float)]
    wt2 = dict(windows=32, scored_tokens=wt_n, mean_kl=sum(x[0] for x in wt_kls if isinstance(x, tuple)) / wt_n,
               median_kl=float(np.median(wt_vals)), p90_kl=float(np.percentile(wt_vals, 90)),
               top1_pct=100.0 * wt_top / wt_n, bf16_ppl=math.exp(wt_nt / wt_n),
               quant_ppl=math.exp(wt_nq / wt_n),
               delta_ppl_pct=100.0 * (math.exp(wt_nq / wt_n) / math.exp(wt_nt / wt_n) - 1.0))
    rec_out = dict(kind='eval168_comp', label=label, eval_overall=overall,
                   per_domain=per_domain, wt2=wt2, wall_s=round(time.time() - t0, 1),
                   disk_free_gib=C.disk_free_gib())
    out_path = Path(out_path or (C.RES / 'step2_eval168.jsonl'))
    with open(out_path, 'a') as f: f.write(json.dumps(rec_out, sort_keys=True) + '\n')
    print('[comp score]', label, json.dumps(dict(overall={k: round(v, 6) for k, v in overall.items()},
          wt2={k: round(v, 6) for k, v in wt2.items()}), sort_keys=True), flush=True)
    return rec_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--work', required=True)
    ap.add_argument('--n-ctx', type=int, default=4096)
    a = ap.parse_args()
    run_and_score(a.gguf, a.work, a.label, n_ctx=a.n_ctx)


if __name__ == '__main__':
    main()
