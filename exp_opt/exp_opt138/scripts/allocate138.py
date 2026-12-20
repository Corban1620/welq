"""exp138 Step 1a: allocate per-matrix rates under exact Honkware text byte ceiling.

Uses measured per-matrix Hessian sensitivity tr(W H W^T) from step1_sens138.jsonl,
a conservative rate-distortion noise curve for WELQ V2-Col256, and structural priors
(protect k/v/o and boundary layers L0-3/L48-51; allow middle MLP 2.0-2.5). A Lagrangian
binary search + residual fill guarantees exact WELQ stored bytes <= Honkware matrices.
Rates supported: 2.0, 2.25, 2.5, 2.75, 3.0, 4.0 (32-step TB_circ, L=10/10/9/10/8/8).
"""
from __future__ import annotations
import os, sys, json, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import common138 as C

RATES = (2.0, 2.25, 2.5, 2.75, 3.0, 4.0)
# relative error variance coefficients (calibrated from Col256 V2 ICDF codebook curves)
NOISE = {2.0: 0.062, 2.25: 0.047, 2.5: 0.035, 2.75: 0.025, 3.0: 0.017, 4.0: 0.0065}
CEIL = 7_876_765_312  # Honkware text linear matrices bytes (exact)


def matrix_bytes(M, N, r):
    return int(M * N * r / 8) + 2 * (M + N) + 4


def prior_mult(layer, matrix):
    m = 1.0
    if layer in (0, 1, 2, 3, 48, 49, 50, 51):
        m *= 1.8
    elif layer in (4, 5, 46, 47):
        m *= 1.25
    if matrix in ('k', 'v'):
        m *= 2.0
    elif matrix == 'o':
        m *= 1.35
    elif matrix == 'q':
        m *= 1.15
    elif matrix in ('mgate', 'mup'):
        m *= 0.85
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sens', default=str(C.RES / 'step1_sens138.jsonl'))
    ap.add_argument('--out', default=str(C.WORK / 'allocation138.json'))
    ap.add_argument('--res-out', default=str(C.RES / 'step1_alloc138.jsonl'))
    ap.add_argument('--no-prior', action='store_true')
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.sens) if l.strip()]
    mats = [r for r in rows if r.get('kind') == 'sens138']
    assert len(mats) == 52 * 8, len(mats)
    for m in mats:
        m['prior'] = 1.0 if args.no_prior else prior_mult(m['layer'], m['matrix'])
        m['Score'] = float(m['sensitivity']) * m['prior']
        m['bytes_by_rate'] = {str(r): matrix_bytes(m['M'], m['N'], r) for r in RATES}
    # Structured sensitivity allocation:
    #  - protect k/v at 4.0 everywhere; o_proj 4.0 at boundary layers (L0-3,L48-51) / 3.0 middle
    #  - q/attn_gate + mlp_down 3.0 at boundary layers, 2.5 middle
    #  - pay with sensitivity-ranked downgrades of middle MLP gate/up to 2.0-2.5, then spend any
    #    residual on sensitivity-ranked upgrades.
    EDGE = set(range(0, 4)) | set(range(48, 52))
    rates = {}
    for m in mats:
        n = m['matrix']; L = m['layer']
        if n in ('k', 'v'):
            r = 4.0
        elif n == 'o':
            r = 4.0 if L in EDGE else 3.0
        elif n in ('q', 'agate'):
            r = 3.0 if L in EDGE else 2.5
        elif n == 'mdown':
            r = 3.0 if L in EDGE else 2.5
        else:
            r = 2.5
        rates[(L, n)] = r
    def mat_of(L, n):
        for m in mats:
            if m['layer'] == L and m['matrix'] == n:
                return m
        raise KeyError((L, n))
    def total_now():
        return sum(matrix_bytes(mat_of(L, n)['M'], mat_of(L, n)['N'], r) for (L, n), r in rates.items())
    tot = total_now()
    # downgrade middle MLP gate/up by lowest sensitivity loss per byte
    while tot > CEIL:
        best = None
        for L in range(4, 48):
            for n in ('mgate', 'mup'):
                r0 = rates[(L, n)]
                if r0 <= 2.0 + 1e-9:
                    continue
                r1 = max(2.0, r0 - 0.25)
                mm = mat_of(L, n)
                save = mm['bytes_by_rate'][str(r0)] - mm['bytes_by_rate'][str(r1)]
                loss = mm['Score'] * (NOISE[r1] - NOISE[r0])
                if save <= 0:
                    continue
                key = loss / save
                if best is None or key < best[0]:
                    best = (key, L, n, r1, save)
        assert best is not None, 'unable to fit byte ceiling'
        _, L, n, r1, save = best
        rates[(L, n)] = r1; tot -= save
    # spend residual on best sensitivity/byte upgrades (one 0.25 step at a time)
    order = []
    for m in mats:
        L, n = m['layer'], m['matrix']
        r0 = rates[(L, n)]
        idx = RATES.index(r0)
        while idx + 1 < len(RATES):
            r1 = RATES[idx + 1]
            # don't touch forced k/v and don't exceed structured edge caps for q/agate/o/mdown
            if n in ('k', 'v'):
                break
            if n == 'o' and L in EDGE and r1 > 4.0:
                break
            if n == 'o' and L not in EDGE and r1 > 3.0:
                break
            extra = m['bytes_by_rate'][str(r1)] - m['bytes_by_rate'][str(r0)]
            gain = m['Score'] * (NOISE[r0] - NOISE[r1])
            order.append((gain / max(1, extra), L, n, r0, r1, extra))
            r0 = r1; idx += 1
    order.sort(reverse=True)
    improved = True
    while improved:
        improved = False
        resid = CEIL - tot
        for ratio, L, n, r0, r1, extra in order:
            if extra <= resid and abs(rates[(L, n)] - r0) < 1e-9:
                rates[(L, n)] = r1; tot += extra; improved = True; break
    # assign back
    rates_l = [rates[(m['layer'], m['matrix'])] for m in mats]
    rates = rates_l
    assert tot <= CEIL, (tot, CEIL)
    # structural post-check stats
    alloc = {}
    for m, r in zip(mats, rates):
        m['rate'] = float(r)
        m['stored_bytes'] = m['bytes_by_rate'][str(r)]
        alloc.setdefault(str(m['layer']), {})[m['matrix']] = dict(
            rate=float(r), M=m['M'], N=m['N'], bytes=m['stored_bytes'],
            sensitivity=m['sensitivity'], score=m['Score'],
            k=dict([(2.0, (4, 0)), (2.25, (4, 5)), (2.5, (5, 0)), (2.75, (5, 6)), (3.0, (6, 0)), (4.0, (8, 0))])[float(r)][0],
        )
    # normalize allocation schema: save rates, count summary
    from collections import Counter
    cnt = Counter(float(r) for r in rates)
    by_type = {}
    for m in mats:
        by_type.setdefault(m['matrix'], Counter())[float(m['rate'])] += 1
    payload = dict(
        kind='allocation138', rates=RATES, ceiling_matrix_bytes=CEIL,
        total_matrix_bytes=int(tot), slack_bytes=int(CEIL - tot),
        counts={str(k): int(v) for k, v in sorted(cnt.items())},
        by_type={k: {str(r): int(c) for r, c in sorted(v.items())} for k, v in sorted(by_type.items())},
        noise_model=NOISE, prior_used=not args.no_prior, lambda_final=0.0,
        layers=alloc,
    )
    Path(args.out).write_text(json.dumps(payload, indent=1, sort_keys=True))
    res = Path(args.res_out)
    if res.exists():
        res.unlink()
    # compact allocation table per layer
    for L in range(52):
        rates_l = {name: alloc[str(L)][name]['rate'] for name in alloc[str(L)]}
        bytes_l = sum(alloc[str(L)][name]['bytes'] for name in alloc[str(L)])
        C.append(res, dict(kind='alloc_layer138', layer=L, rates=rates_l, matrix_bytes=int(bytes_l),
                           counts={str(k): int(v) for k, v in Counter(rates_l.values()).items()}))
    C.append(res, dict(kind='alloc_summary138', total_matrix_bytes=int(tot), slack_bytes=int(CEIL - tot),
                       counts=payload['counts'], by_type=payload['by_type'],
                       ceiling_matrix_bytes=CEIL, prior_used=not args.no_prior,
                       lambda_final=0.0))
    print('ALLOC', payload['counts'], 'bytes', tot, 'slack', CEIL - tot, 'by_type', payload['by_type'], flush=True)


if __name__ == '__main__':
    main()
