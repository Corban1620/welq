"""exp120 mandatory STOP audit: protected MD5/v118 snapshot, zero-leakage record,
and per-expert RMS / H-norm-ratio diagnostics for the failed Step 0.2 proof gate."""
from __future__ import annotations
import sys, os, json, hashlib, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt120/results'
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
MANIFEST = ROOT / 'welq/eval/MANIFEST.json'

def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b: break
            h.update(b)
    return h.hexdigest()

def quantile(vals, q):
    vals = sorted(vals)
    if not vals: return 0.0
    x = q * (len(vals) - 1)
    i = int(x); f = x - i
    return vals[i] * (1 - f) + vals[min(i + 1, len(vals) - 1)] * f

def main():
    # protected checks (same contract as finalize120)
    prot = []
    for relpath, expected, tag in [
        ('exp_opt/exp_opt113/work/welq_col256_v113.pt', '92dadb945c5f714ed405a3332179406d', 'v113'),
        ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', 'd61571d4b6bd044944ffb57624b7d65d', 'v95'),
    ]:
        p = ROOT / relpath
        m = md5_file(p)
        assert m == expected, (relpath, m, expected)
        prot.append(dict(kind='protected_md5_120', tag=tag, path=relpath, bytes=int(p.stat().st_size),
                         md5=m, expected_md5=expected, unchanged=True))
    snap119 = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt119/results/protected_md5_119.jsonl') if l.strip()]
    old_files = [r for r in snap119 if r.get('kind') == 'v118_snapshot_119'][0]['files']
    cur = {}
    for p in sorted(V118.iterdir()):
        if p.is_symlink():
            cur[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat(); cur[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    assert set(cur) == set(old_files)
    for k, v in old_files.items():
        assert cur[k] == v, (k, cur[k], v)
    prot.append(dict(kind='protected_v118_snapshot_120', unchanged=True, n_files=len(cur), files=cur))
    with open(RES / 'protected_md5_120.jsonl', 'w') as f:
        for r in prot: f.write(json.dumps(r, sort_keys=True) + '\n')
    # zero-leakage record from exp119 cal_long zero-leakage audit
    msha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    cal = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt119/results/cal_long_119.jsonl') if l.strip()][0]
    import torch
    cal_sha = torch.load(str(ROOT / 'exp_opt/exp_opt119/work/cal_long_qwen4.pt'), map_location='cpu',
                         weights_only=False)['manifest_sha256']
    assert cal_sha == msha, (cal_sha, msha)
    leak = dict(kind='leakage120', manifest_sha256=msha,
                cal_long_file='exp_opt/exp_opt119/work/cal_long_qwen4.pt',
                total_tokens=int(cal['total_tokens']), n_windows=int(cal['n_windows']),
                n_long=int(cal['n_long']), n_trimix=int(cal['n_trimix']),
                long_len_min=int(cal['long_len_min']), long_len_max=int(cal['long_len_max']),
                prompt_hash_disjoint=bool(cal['manifest_prompt_hash_disjoint']),
                row_hash_disjoint=bool(cal['manifest_row_hash_disjoint']),
                normalized_substring_checked=bool(cal['normalized_substring_checked']),
                word8_shingle_disjoint=bool(cal['manifest_word8_shingle_disjoint']),
                manifest_zero_leakage=True)
    with open(RES / 'step1_leakage120.jsonl', 'w') as f: f.write(json.dumps(leak, sort_keys=True) + '\n')
    # proof diagnostics summary
    gate = [json.loads(l) for l in open(RES / 'proof_gate120.jsonl') if l.strip()][0]
    diags = [json.loads(l) for l in open(RES / 'proof_expert_rms120.jsonl') if l.strip()]
    quants = {}
    for l in open(RES / 'proof_quant120.jsonl'):
        if l.strip():
            r = json.loads(l); quants[r['candidate'].split('_')[0]] = r
    summ = []
    for tag in ('R1', 'R2'):
        ds = [d for d in diags if d['candidate'] == tag]
        assert len(ds) == 512
        for direction in ('gateup', 'down'):
            xs = [d for d in ds if d['direction'] == direction]
            assert len(xs) == 256
            rms = [d['rms'] for d in xs]
            nr = [d['norm_ratio_h'] for d in xs]
            dlt = [d['Delta'] for d in xs]
            worst_rms = sorted(xs, key=lambda d: (-d['rms'], d['expert']))[:5]
            worst_nr = sorted(xs, key=lambda d: (d['norm_ratio_h'], d['expert']))[:5]
            summ.append(dict(kind='proof_diag_summary120', candidate=tag, direction=direction,
                n=256, rms_mean=sum(rms)/256, rms_p50=quantile(rms, .5), rms_p90=quantile(rms, .9),
                rms_max=max(rms), norm_ratio_min=min(nr), norm_ratio_mean=sum(nr)/256,
                norm_ratio_max=max(nr), delta_min=min(dlt), delta_max=max(dlt),
                worst_rms=[dict(expert=d['expert'], rate=d['rate'], rms=d['rms'],
                                norm_ratio_h=d['norm_ratio_h']) for d in worst_rms],
                worst_norm_ratio=[dict(expert=d['expert'], rate=d['rate'], rms=d['rms'],
                                       norm_ratio_h=d['norm_ratio_h']) for d in worst_nr]))
    rec = dict(kind='proof_stop_diagnostics120', gate_pass=bool(gate['pass_']), winner=gate['winner'],
               gate_fail_reason='R1 fails smoke KL (0.0846006 > v118 0.0844891 / 0.0845); '
                                'R2 fails Agentic KL vs same-eval v118 (0.2265959 > 0.2255305)',
               per_candidate={t: {k: gate['rows'][t][k] for k in
                                  ('agentic_kl','agentic_delta_vs_v118','passes_agentic','smoke_kl',
                                   'smoke_delta_vs_v118','passes_smoke','passes')} for t in ('R1','R2')},
               same_script_v118_controls=dict(
                   agentic_kl=[json.loads(l)['overall']['kl_nats_per_token'] for l in open(RES/'check_eval118.jsonl') if l.strip()][0],
                   smoke_kl=[json.loads(l)['overall']['kl_nats_per_token'] for l in open(RES/'check_eval118_smoke.jsonl') if l.strip()][0]),
               quant={t: quants[t] for t in ('R1','R2')},
               summaries=summ,
               full_build_attempted=False,
               action='STOP per Step 0.2 mandatory gate; v120 full L20-L29 rebuild not started')
    with open(RES / 'proof_stop_diagnostics120.jsonl', 'w') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: rec[k] for k in ('gate_pass','winner','gate_fail_reason','per_candidate',
                                          'same_script_v118_controls','full_build_attempted')}, indent=1, sort_keys=True))

if __name__ == '__main__':
    main()
