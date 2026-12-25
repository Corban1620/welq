"""exp150 final per-matrix rate allocator for all three ultra tiers.

Rates are restricted to {2.0, 2.5, 3.0, 4.0} -- the integer set natively supported by
both K=0 and MR kernels. Every tier's matrix bytes fit the exact locked text ceiling
(embed + final norm + layer norms + 737,889,536 B head fixed) with <=2,000,000 B slack.

Tier structures (quality evidence from Honkware SC-2.0/SC-3.0 allocation and frozen
exp138 2.5 allocation; sensitivity = tr(W H W^T) from cal_sc_muse, used only for
tie-breaking/downgrade choice inside structural families):
  * 2.0  : structured floors/caps (k/v 4.0; o >=2.5; H-sensitivity marginal fill).
  * 2.25 : frozen-2.5 structure (edge L0-3/L48-51 high; middle o 3.0; q/agate/mdown
           2.5; k/v 4.0) with middle MLP gate mostly 2.0, plus sensitivity-ranked
           middle mdown/q trims to land exactly under the 2.25 ceiling.
  * 3.0  : Honkware-SC-3.0-informed structure: o 4.0 all; full-attention q/k/v/agate
           plus Honkware 3.5 sliding layers upgraded to 4.0; k/v 4.0; late mdown 4.0;
           early MLP gate/up/down 2.5 (matching Honkware); one 3.0 k/v trim to fit.
"""
from __future__ import annotations
import json, sys, collections
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C

NOISE = {2.0: 0.062, 2.5: 0.035, 3.0: 0.017, 4.0: 0.0065}
RATES = [2.0, 2.5, 3.0, 4.0]
HEAD = 737889536
MATS = ['q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown']

# ---- 2.0 structured solve (identical recipe used to build the retained 2.0 ckpt) ----
PRIOR20 = {'k': 2.0, 'v': 2.0, 'o': 2.5, 'mdown': 2.0, 'q': 1.5, 'agate': 1.5,
           'mgate': 0.8, 'mup': 0.8}
FLOORS20 = {'k': 4.0, 'v': 4.0, 'q': 2.0, 'agate': 2.0, 'o': 2.5, 'mdown': 2.0,
            'mgate': 2.0, 'mup': 2.0}
CAPS20 = {'k': 4.0, 'v': 4.0, 'q': 3.0, 'agate': 3.0, 'o': 2.5, 'mdown': 2.5,
          'mgate': 2.0, 'mup': 2.0}


def solve20(tier, sens):
    ceil = C.TEXT_CEIL_20
    budget = ceil - (C.EMBED_BYTES + C.FINAL_NORM_BYTES + C.LAYER_NORM_BYTES + HEAD)
    mats = []
    for r in sens:
        nm = r['matrix']; L = r['layer']; M, N = r['M'], r['N']
        pr = PRIOR20[nm] * (1.5 if (L < 4 or L >= 48) else 1.0)
        sc = float(r['sensitivity']) * pr
        b = {rt: C.matrix_bytes(M, N, rt) for rt in RATES}
        mats.append(dict(L=L, nm=nm, M=M, N=N, layer_type=r['layer_type'],
                         sensitivity=float(r['sensitivity']),
                         true_mse_energy=float(r['true_mse_energy']), prior=pr, score=sc,
                         b=b, rate=float(FLOORS20[nm]), cap=float(CAPS20[nm])))
    total = sum(m['b'][m['rate']] for m in mats)
    assert total <= budget, (tier, total, budget)
    while True:
        resid = budget - total; best = None
        for m in mats:
            cur = m['rate']; j = RATES.index(cur)
            for k in range(j + 1, len(RATES)):
                nr = RATES[k]
                if nr > m['cap'] + 1e-9:
                    break
                extra = m['b'][nr] - m['b'][cur]
                if extra <= 0 or extra > resid:
                    continue
                gain = m['score'] * (NOISE[cur] - NOISE[nr])
                if gain <= 0:
                    continue
                gpb = gain / extra
                if best is None or gpb > best[0]:
                    best = (gpb, m, nr, extra)
        if best is None:
            break
        _, m, nr, extra = best
        m['rate'] = nr; total += extra
    rates = {(m['L'], m['nm']): float(m['rate']) for m in mats}
    ledger = ('structured floors + H-weighted sensitivity tr(W H W^T) priors; '
              'marginal true output-MSE gain per byte fill')
    prior_rules = 'floors: k/v4, o2.5, rest2.0; caps: k/v4, o2.5, q/agate3, mdown/mgate/mup2.0+; priors ' + json.dumps(PRIOR20)
    return build_info(tier, sens, rates, ledger, prior_rules, priors=PRIOR20)


def plan225(sens):
    D = {(r['layer'], r['matrix']): r for r in sens}
    EDGE = {0, 1, 2, 3, 48, 49, 50, 51}
    rates = {}
    for L in range(52):
        e = L in EDGE
        for n in MATS:
            if n in ('k', 'v'):
                r = 4.0
            elif n == 'o':
                r = 4.0 if e else 3.0
            elif n in ('q', 'agate'):
                r = 3.0 if e else 2.5
            elif n == 'mdown':
                r = 3.0 if e else 2.5
            elif n == 'mgate':
                r = 2.5 if e else 2.0
            else:  # mup
                r = 2.5 if e else 2.0
            rates[(L, n)] = r
    # trim 8 middle mdown matrices to 2.0: the 7 Honkware-SC-3.0 early-down layers plus
    # the lowest-sensitivity middle mdown (L33)
    md_cut = [9, 10, 12, 13, 15, 16, 17, 33]
    for L in md_cut:
        rates[(L, 'mdown')] = 2.0
    # trim 4 lowest-sensitivity middle q/agate matrices to 2.0 to satisfy <=2MB slack
    cands = sorted((float(D[(L, n)]['sensitivity']), L, n)
                   for L in range(4, 48) for n in ('q', 'agate'))
    qg_cut = [(L, n) for _, L, n in cands[:4]]
    for L, n in qg_cut:
        rates[(L, n)] = 2.0
    ledger = ('frozen-exp138-2.5 structural body (edge L0-3/L48-51 high; middle o3, '
              'q/agate/mdown2.5, k/v4) with middle SwiGLU gate/up at 2.0, 7 Honkware early '
              'mdown trims + lowest-sensitivity middle mdown L33, and 4 lowest-sensitivity '
              'middle q trims to fill the locked 2.25 ceiling')
    prior_rules = ('EDGE={0,1,2,3,48,49,50,51}: o4,q/agate/mdown3,mgate/mup2.5; middle: '
                   'o3,q/agate/mdown2.5,mgate/mup2.0; k/v4; mdown trims=' + str(md_cut) +
                   '; q/agate trims=' + str(qg_cut))
    return build_info('2.25', sens, rates, ledger, prior_rules,
                      priors={'source': 'exp138_allocation_structure + sensitivity trims'})


def plan30(sens):
    FULL = [L for L in range(52) if L % 4 == 3]
    extra_q = {8, 17, 28, 29, 32, 33, 34}   # Honkware SC-3.0 q/agate 3.5 sliding layers
    early_mlp = {0, 1, 2, 3, 9, 10, 11, 12, 14, 15, 16, 17, 18}
    early_down = {9, 10, 12, 13, 15, 16, 17}
    late_down_hi = {22, 23, 24, 25, 26, 27, 41, 42, 43}
    rates = {}
    for L in range(52):
        for n in MATS:
            if n in ('k', 'v'):
                r = 4.0
            elif n == 'o':
                r = 4.0
            elif n in ('q', 'agate'):
                r = 4.0 if (L in FULL or L in extra_q) else 3.0
            elif n == 'mdown':
                if L in early_down:
                    r = 2.5
                elif L in late_down_hi:
                    r = 4.0
                else:
                    r = 3.0
            else:  # mgate, mup
                r = 2.5 if L in early_mlp else 3.0
            rates[(L, n)] = r
    rates[(36, 'agate')] = 4.0   # Honkware L36 3.5 sliding layer (one extra matrix)
    rates[(30, 'v')] = 3.0       # lowest-sensitivity sliding v trim to fit <=2MB slack
    ledger = ('Honkware-SC-3.0-informed integer structure: o4 all; full-attention q/k/v/'
              'agate4 + 7 Honkware 3.5 sliding layers (L8,17,28,29,32,33,34) 4.0; k/v4 '
              '(one v L30 3.0 trim); mdown 4.0 on L22-27/41-43, 2.5 on Honkware early-down '
              'layers L9,10,12,13,15,16,17; early MLP gate/up 2.5 on Honkware low layers; '
              'one extra agate L36 4.0')
    prior_rules = ('full=' + str(FULL) + '; extra_q=' + str(sorted(extra_q)) + '; '
                   'early_mlp=' + str(sorted(early_mlp)) + '; early_down=' + str(sorted(early_down)) +
                   '; late_down_hi=' + str(sorted(late_down_hi)) + '; extras=agate36=4,v30=3')
    return build_info('3.0', sens, rates, ledger, prior_rules,
                      priors={'source': 'honkware_sc_3.0_structure_mapped_to_integer_rates'})


def build_info(tier, sens, rates, ledger, prior_rules, priors=None):
    ceil = {'2.0': C.TEXT_CEIL_20, '2.25': C.TEXT_CEIL_225, '3.0': C.TEXT_CEIL_30}[tier]
    budget = ceil - (C.EMBED_BYTES + C.FINAL_NORM_BYTES + C.LAYER_NORM_BYTES + HEAD)
    layers = {}
    rate_counts = collections.Counter()
    pred = 0.0
    tot = 0
    for r in sens:
        L = int(r['layer']); nm = r['matrix']; M, N = int(r['M']), int(r['N'])
        rt = float(rates[(L, nm)])
        assert rt in RATES, (tier, L, nm, rt)
        nb = C.matrix_bytes(M, N, rt)
        pr = 1.0
        if priors is not None and isinstance(priors, dict) and nm in priors:
            pr = float(priors[nm])
        sc = float(r['sensitivity']) * pr
        layers.setdefault(str(L), {})[nm] = dict(
            rate=rt, bpw=rt, bytes=int(nb), M=M, N=N, sensitivity=float(r['sensitivity']),
            true_mse_energy=float(r['true_mse_energy']), prior=pr, score=sc,
            predicted_mse=float(sc * NOISE[rt]))
        rate_counts[rt] += 1
        pred += float(sc * NOISE[rt])
        tot += nb
    per_layer = {}
    for L in range(52):
        assert set(layers[str(L)].keys()) == set(MATS)
        per_layer[str(L)] = int(sum(v['bytes'] for v in layers[str(L)].values()))
    slack = int(budget - tot)
    assert 0 <= slack <= 2_000_000, (tier, budget, tot, slack)
    return dict(
        kind='allocation150', tier=tier, rates=RATES,
        noise_curve={str(k): v for k, v in NOISE.items()},
        ledger=ledger, prior_rules=prior_rules,
        ceiling_text_excl_vision=int(ceil),
        fixed_bytes=dict(embed=C.EMBED_BYTES, final_norm=C.FINAL_NORM_BYTES,
                         layer_norms=C.LAYER_NORM_BYTES, lm_head=HEAD,
                         total=C.EMBED_BYTES + C.FINAL_NORM_BYTES + C.LAYER_NORM_BYTES + HEAD),
        matrix_budget_bytes=int(budget), total_matrix_bytes=int(tot),
        allocated_matrix_bytes=int(tot), slack_bytes=slack, slack_ok=True,
        predicted_mse=float(pred), lambda_=0.0,
        rate_counts={str(float(k)): int(v) for k, v in sorted(rate_counts.items())},
        layers=layers, per_layer_matrix_bytes=per_layer)


def main():
    sens = [json.loads(l) for l in open(C.RES / 'step0_sens150.jsonl')
            if l.strip() and '"sens150"' in l]
    assert len(sens) == 416
    infos = {
        '2.0': solve20('2.0', sens),
        '2.25': plan225(sens),
        '3.0': plan30(sens),
    }
    out = C.RES / 'allocate150.jsonl'
    if out.exists():
        out.unlink()
    for tier in ('2.0', '2.25', '3.0'):
        info = infos[tier]
        (C.WORK / f'allocation150_{tier}.json').write_text(json.dumps(info, indent=1, sort_keys=True))
        rec = {k: v for k, v in info.items() if k not in ('layers', 'per_layer_matrix_bytes')}
        C.append(out, rec)
        by = collections.defaultdict(collections.Counter)
        for L in range(52):
            for k, v in info['layers'][str(L)].items():
                by[k][v['rate']] += 1
        print('ALLOC', tier, info['rate_counts'], 'budget', info['matrix_budget_bytes'],
              'used', info['allocated_matrix_bytes'], 'slack', info['slack_bytes'], flush=True)
        print('   ', {k: dict(sorted(v.items())) for k, v in by.items()}, flush=True)


if __name__ == '__main__':
    main()
