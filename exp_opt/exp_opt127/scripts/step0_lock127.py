"""exp127 Step 0.3 lock: score all L25 candidates + v125 L25 + Mia v2-16GB L25 on
smoke and Code+Math Probe with J_bal = 0.50*smoke_KL + 0.50*code_math_KL and apply
the hard lock rule:
  * J_bal(B*) < J_bal(v125 L25)
  * code_math_KL(B*) < code_math_KL(v125 L25)
  * max RMS <= 30.0%
  * bit_error == 0.0 and exact bytes <= 296,781,208
If no candidate passes all, outcome=stop_no_pass (no v127 build).
"""
from __future__ import annotations
import sys, json, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from common127 import RES, WORK, V125, L25_BUDGET, FAIR_ALLOCS, sha256_file


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    prep = load(RES / 'step0_l25_prep127.jsonl')
    ev = [r for r in load(RES / 'step0_l25_eval127.jsonl') if r.get('kind') == 'l25_eval127']
    by_model = {}
    for r in ev:
        by_model[(r['label'], r['split'])] = r
    quant = {r['tag']: r for r in prep if r.get('kind') == 'l25_quant127'}
    sq = {r['tag']: r for r in prep if r.get('kind') == 'l25_sqnr127'}
    assert set(quant) == set(FAIR_ALLOCS), (set(quant), set(FAIR_ALLOCS))
    for name in ['B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem', 'v125_L25', 'Mia_v2_16GB_L25']:
        assert (name, 'smoke') in by_model and (name, 'code_math_probe') in by_model, name
    import torch
    ld_v = torch.load(str(V125 / 'layer_25.pt'), map_location='cpu', weights_only=False)
    vmax_rms = float(ld_v['meta']['max_rms']); vstored = int(ld_v['meta']['stored_bytes'])
    v_base_smoke = by_model[('v125_L25', 'smoke')]['overall']
    v_base_probe = by_model[('v125_L25', 'code_math_probe')]['overall']
    def jbal(s, p):
        return 0.5 * float(s['kl_nats_per_token']) + 0.5 * float(p['kl_nats_per_token'])
    J_base = jbal(v_base_smoke, v_base_probe)
    mia_s = by_model[('Mia_v2_16GB_L25', 'smoke')]['overall']
    mia_p = by_model[('Mia_v2_16GB_L25', 'code_math_probe')]['overall']
    J_mia = jbal(mia_s, mia_p)
    rows = []
    for name in ['B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem', 'v125_L25', 'Mia_v2_16GB_L25']:
        es = by_model[(name, 'smoke')]; ep = by_model[(name, 'code_math_probe')]
        so, po = es['overall'], ep['overall']
        J = jbal(so, po)
        if name in quant:
            q = quant[name]; sqr = sq[name]
            stored = int(q['stored_bytes']); max_rms = float(q['max_rms_pct'])
            bit_err = float(q['bit_error']); rate_counts = q['rate_counts']; units = int(q['units'])
            cand_file = q['cand_file']; cand_md5 = q['cand_md5']
            preq = 'candidate'
        elif name == 'v125_L25':
            stored = vstored; max_rms = 100.0 * vmax_rms; bit_err = 0.0
            rate_counts = {k: int(ld_v['meta'][k]) for k in ('n_2_0', 'n_2_5', 'n_3_0')}
            max_rms = float(max_rms); units = int(ld_v['meta']['target_units'])
            cand_file = str((V125 / 'layer_25.pt').relative_to(ROOT)); cand_md5 = ''
            preq = 'v125_baseline'; sqr = {}
        else:
            stored = None; max_rms = None; bit_err = None; rate_counts = None; units = None
            cand_file = str((ROOT / 'exp_opt/exp_opt124/work/mia_v2_16gb_L25_sd.pt').relative_to(ROOT)); cand_md5 = ''
            preq = 'mia_baseline'; sqr = {}
        pass_budget = bool(name not in quant or stored <= L25_BUDGET)
        pass_rms = bool(name not in quant or max_rms <= 30.0)
        pass_bit = bool(name not in quant or bit_err == 0.0)
        pass_J = bool(name in quant and J < J_base)
        pass_cm = bool(name in quant and float(po['kl_nats_per_token']) < float(v_base_probe['kl_nats_per_token']))
        pass_all = bool(name in quant and pass_budget and pass_rms and pass_bit and pass_J and pass_cm)
        rows.append(dict(kind='l25_bakeoff127', label=name, kind_of=preq,
                         smoke_kl=float(so['kl_nats_per_token']), code_math_kl=float(po['kl_nats_per_token']),
                         J_bal=float(J),
                         smoke_top1=float(so['top1_agreement_pct']), code_math_top1=float(po['top1_agreement_pct']),
                         smoke_ppl=float(so['quant_ppl']), code_math_ppl=float(po['quant_ppl']),
                         smoke_tokens=int(so['assistant_tokens']), code_math_tokens=int(po['assistant_tokens']),
                         stored_bytes=stored, budget_l25=L25_BUDGET, pass_budget=pass_budget,
                         max_rms_pct=max_rms, mean_rms_pct=(float(quant[name]['mean_rms_pct']) if name in quant else None),
                         bit_error=bit_err, pass_rms=pass_rms, pass_bit_error=pass_bit,
                         rate_counts=rate_counts, units=units,
                         hidden_sqnr_db=(sqr.get('sqnr_db') if name in quant else None),
                         hidden_rms_pct=(sqr.get('hidden_rms_pct') if name in quant else None),
                         pass_J=pass_J, pass_code_math=pass_cm, pass_all=pass_all,
                         cand_file=cand_file, cand_md5=cand_md5,
                         vs_v125_delta_J=float(J - J_base),
                         vs_v125_delta_code_math_kl=float(po['kl_nats_per_token'] - v_base_probe['kl_nats_per_token']),
                         vs_mia_delta_J=float(J - J_mia)))
    rows.sort(key=lambda x: (not x['pass_all'], x['J_bal'], x['label']))
    passing = [r for r in rows if r['pass_all']]
    winner = passing[0] if passing else None
    lock = dict(kind='lock127',
                v125_L25_J_bal_ref=float(J_base),
                v125_L25_smoke_kl=float(v_base_smoke['kl_nats_per_token']),
                v125_L25_code_math_kl=float(v_base_probe['kl_nats_per_token']),
                Mia_v2_16GB_L25_J_bal_ref=float(J_mia),
                Mia_v2_16GB_L25_smoke_kl=float(mia_s['kl_nats_per_token']),
                Mia_v2_16GB_L25_code_math_kl=float(mia_p['kl_nats_per_token']),
                rule='J_bal<v125 L25 and code_math_KL<v125 L25 and max_RMS<=30% and bit_error==0 and bytes<=296781208',
                outcome=('locked' if winner else 'stop_no_pass'),
                winner=(winner['label'] if winner else None),
                policy=(winner['label'] if winner else None),
                tag=(winner['label'] if winner else None),
                J_bal=(winner['J_bal'] if winner else None),
                code_math_kl=(winner['code_math_kl'] if winner else None),
                smoke_kl=(winner['smoke_kl'] if winner else None),
                max_rms_pct=(winner['max_rms_pct'] if winner else None),
                stored_bytes=(winner['stored_bytes'] if winner else None),
                cand_file=(winner['cand_file'] if winner else None),
                cand_md5=(winner['cand_md5'] if winner else None),
                n_candidates=len(quant), n_pass=len(passing))
    with open(RES / 'step0_l25_bakeoff127.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
    with open(RES / 'step0_lock127.jsonl', 'w') as f:
        f.write(json.dumps(lock, sort_keys=True) + '\n')
    print(json.dumps(lock, indent=1, sort_keys=True))
    for r in rows:
        print(r['label'], 'J', round(r['J_bal'], 6), 'smoke', round(r['smoke_kl'], 6),
              'code_math', round(r['code_math_kl'], 6), 'rmsmax', r['max_rms_pct'],
              'pass', r['pass_all'], flush=True)


if __name__ == '__main__':
    main()
