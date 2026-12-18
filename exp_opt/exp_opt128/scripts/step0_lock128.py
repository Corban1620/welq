"""exp128 Step 0.2 lock: score C1/C2/C3 + v121 L25 + Mia v2-12GB L25 on
Mia-11 smoke (15,766 tokens) and 20-conv Code+Math Probe with
J_bal = 0.50*smoke_KL + 0.50*code_math_KL and apply the hard lock:
  * J_bal(C*) < J_bal(v121 L25)
  * max RMS <= 31.0%
  * wall <= 260 s/layer (expert+spine quantization work_s)
  * bit_error == 0.0 and exact stored bytes <= 246,449,560
Among passing candidates take argmin J_bal, then apply the P2 preference:
if the argmin is P4 (C3_25only_P4) and its J_bal gain over the best P2
candidate is < 0.00015 with > 40 s/layer extra wall, lock the best P2.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt127/scripts', ROOT/'exp_opt/exp_opt128/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from common128 import RES, WORK, V121, L25_BUDGET, ALLOC12, sha256_file

MODELS = ['C1_25only_P2', 'C2_25_30_P2', 'C3_25only_P4', 'v121_L25', 'Mia_v2_12GB_L25']


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    prep = load(RES / 'step0_l25_prep128.jsonl')
    ev = [r for r in load(RES / 'step0_l25_eval128.jsonl') if r.get('kind') == 'l25_eval128']
    by_model = {}
    for r in ev:
        by_model[(r['label'], r['split'])] = r
    quant = {r['tag']: r for r in prep if r.get('kind') == 'l25_quant128'}
    sq = {r['tag']: r for r in prep if r.get('kind') == 'l25_sqnr128'}
    assert set(quant) == set(ALLOC12), (set(quant), set(ALLOC12))
    for name in MODELS:
        assert (name, 'smoke') in by_model and (name, 'code_math_probe') in by_model, name
    import torch
    ld_v = torch.load(str(V121 / 'layer_25.pt'), map_location='cpu', weights_only=False)
    vmax_rms = float(ld_v['meta']['max_rms']); vstored = int(ld_v['meta']['stored_bytes'])
    v_base_smoke = by_model[('v121_L25', 'smoke')]['overall']
    v_base_probe = by_model[('v121_L25', 'code_math_probe')]['overall']
    def jbal(s, p):
        return 0.5 * float(s['kl_nats_per_token']) + 0.5 * float(p['kl_nats_per_token'])
    J_base = jbal(v_base_smoke, v_base_probe)
    mia_s = by_model[('Mia_v2_12GB_L25', 'smoke')]['overall']
    mia_p = by_model[('Mia_v2_12GB_L25', 'code_math_probe')]['overall']
    J_mia = jbal(mia_s, mia_p)
    rows = []
    for name in MODELS:
        es = by_model[(name, 'smoke')]; ep = by_model[(name, 'code_math_probe')]
        so, po = es['overall'], ep['overall']
        J = jbal(so, po)
        if name in quant:
            q = quant[name]; sqr = sq[name]
            stored = int(q['stored_bytes']); max_rms = float(q['max_rms_pct'])
            work_s = float(q['work_s']); quant_wall_s = float(q['quant_wall_s'])
            spine_wall_s = float(q['spine_wall_s'])
            bit_err = float(q['bit_error']); rate_counts = q['rate_counts']; units = int(q['units'])
            cand_file = q['cand_file']; cand_md5 = q['cand_md5']
            preq = 'candidate'
        elif name == 'v121_L25':
            stored = vstored; max_rms = 100.0 * vmax_rms; bit_err = 0.0
            rate_counts = {'2.0': int(ld_v['meta']['n_2_0']), '2.5': int(ld_v['meta']['n_2_5']), '3.0': int(ld_v['meta']['n_3_0'])}
            units = int(ld_v['meta']['target_units'])
            work_s = None; quant_wall_s = None; spine_wall_s = None
            cand_file = str((V121 / 'layer_25.pt').relative_to(ROOT)); cand_md5 = ''
            preq = 'v121_baseline'; sqr = {}
        else:
            stored = None; max_rms = None; bit_err = None; rate_counts = None; units = None
            work_s = None; quant_wall_s = None; spine_wall_s = None
            cand_file = str(ROOT / 'exp_opt/exp_opt124/work/mia_v2_12gb_L25_sd.pt'); cand_md5 = ''
            preq = 'mia_baseline'; sqr = {}
        pass_budget = bool(name not in quant or stored <= L25_BUDGET)
        pass_rms = bool(name not in quant or max_rms <= 31.0)
        pass_wall = bool(name not in quant or work_s <= 260.0)
        pass_bit = bool(name not in quant or bit_err == 0.0)
        pass_J = bool(name in quant and J < J_base)
        pass_all = bool(name in quant and pass_budget and pass_rms and pass_wall and pass_bit and pass_J)
        rows.append(dict(kind='l25_bakeoff128', label=name, kind_of=preq,
                         gamma_tag=(ALLOC12[name]['gamma_tag'] if name in quant else None),
                         smoke_kl=float(so['kl_nats_per_token']), code_math_kl=float(po['kl_nats_per_token']),
                         J_bal=float(J),
                         smoke_top1=float(so['top1_agreement_pct']), code_math_top1=float(po['top1_agreement_pct']),
                         smoke_ppl=float(so['quant_ppl']), code_math_ppl=float(po['quant_ppl']),
                         smoke_tokens=int(so['assistant_tokens']), code_math_tokens=int(po['assistant_tokens']),
                         stored_bytes=stored, budget_l25=L25_BUDGET, pass_budget=pass_budget,
                         max_rms_pct=max_rms, mean_rms_pct=(float(quant[name]['mean_rms_pct']) if name in quant else None),
                         bit_error=bit_err, pass_rms=pass_rms, pass_wall=pass_wall, pass_bit_error=pass_bit,
                         work_s=work_s, quant_wall_s=quant_wall_s, spine_wall_s=spine_wall_s,
                         rate_counts=rate_counts, units=units,
                         hidden_sqnr_db=(sqr.get('sqnr_db') if name in quant else None),
                         hidden_rms_pct=(sqr.get('hidden_rms_pct') if name in quant else None),
                         pass_J=pass_J, pass_all=pass_all,
                         cand_file=cand_file, cand_md5=cand_md5,
                         vs_v121_delta_J=float(J - J_base),
                         vs_v121_delta_code_math_kl=float(po['kl_nats_per_token'] - v_base_probe['kl_nats_per_token']),
                         vs_mia_delta_J=float(J - J_mia)))
    passing = sorted([r for r in rows if r['pass_all']], key=lambda x: (x['J_bal'], x['label']))
    argmin = passing[0] if passing else None
    winner = argmin
    pref_applied = False
    if argmin is not None and argmin['gamma_tag'] == 'P4aB16':
        p2 = [r for r in passing if r['gamma_tag'] == 'P2B16']
        if p2:
            best_p2 = sorted(p2, key=lambda x: (x['J_bal'], x['label']))[0]
            gain = float(best_p2['J_bal'] - argmin['J_bal'])
            extra_wall = float(argmin['work_s'] - best_p2['work_s'])
            if gain < 0.00015 and extra_wall > 40.0:
                winner = best_p2; pref_applied = True
    rows.sort(key=lambda x: (not x['pass_all'], x['J_bal'], x['label']))
    lock = dict(kind='lock128',
                v121_L25_J_bal_ref=float(J_base),
                v121_L25_smoke_kl=float(v_base_smoke['kl_nats_per_token']),
                v121_L25_code_math_kl=float(v_base_probe['kl_nats_per_token']),
                Mia_v2_12GB_L25_J_bal_ref=float(J_mia),
                Mia_v2_12GB_L25_smoke_kl=float(mia_s['kl_nats_per_token']),
                Mia_v2_12GB_L25_code_math_kl=float(mia_p['kl_nats_per_token']),
                rule='J_bal<v121 L25 and max_RMS<=31% and work_s<=260 and bit_error==0 and bytes<=246449560; prefer P2 if P4 gain<0.00015 for >40s/layer',
                outcome=('locked' if winner else 'stop_no_pass'),
                winner=(winner['label'] if winner else None),
                policy=(winner['label'] if winner else None),
                tag=(winner['label'] if winner else None),
                gamma_tag=(winner['gamma_tag'] if winner else None),
                argmin_J_bal_candidate=(argmin['label'] if argmin else None),
                p2_preference_applied=bool(pref_applied),
                J_bal=(winner['J_bal'] if winner else None),
                code_math_kl=(winner['code_math_kl'] if winner else None),
                smoke_kl=(winner['smoke_kl'] if winner else None),
                max_rms_pct=(winner['max_rms_pct'] if winner else None),
                work_s=(winner['work_s'] if winner else None),
                stored_bytes=(winner['stored_bytes'] if winner else None),
                cand_file=(winner['cand_file'] if winner else None),
                cand_md5=(winner['cand_md5'] if winner else None),
                n_candidates=len(quant), n_pass=len(passing))
    with open(RES / 'step0_l25_bakeoff128.jsonl', 'w') as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
    with open(RES / 'step0_lock128.jsonl', 'w') as f:
        f.write(json.dumps(lock, sort_keys=True) + '\n')
    print(json.dumps(lock, indent=1, sort_keys=True))
    for r in rows:
        print(r['label'], 'J', round(r['J_bal'], 6), 'smoke', round(r['smoke_kl'], 6),
              'code_math', round(r['code_math_kl'], 6), 'wall', r['work_s'],
              'rmsmax', r['max_rms_pct'], 'pass', r['pass_all'], flush=True)


if __name__ == '__main__':
    main()
