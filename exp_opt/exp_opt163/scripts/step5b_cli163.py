"""exp163 v1.0 CLI audit: --version, info all tiers, run auto, bench lookup."""
from __future__ import annotations
import os, sys, json, subprocess, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C


def clean_env():
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    env['MALLOC_ARENA_MAX'] = '1'
    for k in ('WELQ_TIER_RUNTIME_RESERVE_GIB', 'WELQ_DYN_T1_BUDGET_GIB',
              'WELQ_DYN_T1_SAFETY_MB', 'WELQ_PF_RECENCY_MAX', 'WELQ_DFLASH_RESERVE',
              'WELQ_VERIFY_MS', 'WELQ_DFLASH_BASE_DRAFT', 'WELQ_DFLASH_NSTRONG_MIN',
              'WELQ_DFLASH_ADAPT', 'WELQ_DFLASH_LAZY', 'WELQ_DFLASH_PROBATION',
              'WELQ_DFLASH_LAZY_SHORT', 'WELQ_DFLASH_FUZZY'):
        env.pop(k, None)
    return env


def run_cmd(args, timeout=900):
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'welq.cli'] + args, cwd=str(ROOT),
                       env=clean_env(), capture_output=True, text=True, timeout=timeout)
    return dict(rc=r.returncode, stdout=r.stdout, stderr=r.stderr,
                wall_s=round(time.time() - t0, 2))


def main():
    out = C.RES / 'step5b_cli163.jsonl'
    out.unlink(missing_ok=True)
    # version
    r = run_cmd(['--version'], timeout=60)
    ok = bool(r['rc'] == 0 and 'welq 1.0.0' in r['stdout'])
    C.append(out, dict(kind='cli_audit163', test='version', pass_=ok, result=r))
    # info all tiers (json + text)
    for t in C.TIERS:
        r = run_cmd(['info', str(C.CKPT[t]), '--json'], timeout=120)
        try:
            j = json.loads(r['stdout'])
        except Exception:
            j = {}
        want_bytes = {2.50: 31002134974, 2.80: 34383792574, 3.00: 36839033278}[float(t)]
        ok = bool(r['rc'] == 0 and j.get('tier') == t and j.get('text_bytes') == want_bytes
                  and j.get('sha256sums_entries', 0) > 0
                  and j.get('welq_version') == '1.0.0' and j.get('model_family') == 'nemochonk'
                  and j.get('expert_rate_counts'))
        C.append(out, dict(kind='cli_audit163', test='info_json', tier=t, pass_=ok,
                           summary={k: j.get(k) for k in ('tier', 'text_bytes',
                                   'total_text_ceiling', 'total_text_slack', 'file_count',
                                   'sha256sums_entries', 'expert_rate_counts', 'welq_version')},
                           stderr_tail=r['stderr'][-500:]))
    # run auto on 2.50 (production defaults, short prompt)
    r = run_cmd(['run', '--checkpoint', str(C.CKPT['2.50']), '--model-dir', str(C.CKPT['2.50']),
                 '--offload', 'tiered', '--vram-budget-gb', '14', '--ram-budget-gb', '32',
                 '--spec-mode', 'auto', '--max-ctx', '1024', '--max-tokens', '8',
                 '--prompt', 'What is 2 + 2? Answer briefly.'], timeout=1200)
    txt = r['stdout']
    spec_line = [ln for ln in txt.splitlines() if ln.startswith('spec: ')]
    spec = json.loads(spec_line[-1][6:]) if spec_line else {}
    banner = [ln for ln in txt.splitlines() if ln.startswith('startup: ')]
    ok = bool(r['rc'] == 0 and banner and spec
              and spec.get('requested_spec_mode') == 'auto'
              and spec.get('resolved_spec_mode') == 'lookup'
              and spec.get('raw_post_dflash_headroom_gib') is not None
              and float(spec['raw_post_dflash_headroom_gib']) < 1.0
              and spec.get('lookup_enabled') is True and spec.get('dflash_loaded') is False
              and 'response:' in txt and 'prefill:' in txt)
    C.append(out, dict(kind='cli_audit163', test='run_auto_250', pass_=ok,
                       spec=spec, banner_tail=banner[-1] if banner else '',
                       rc=r['rc'], wall_s=r['wall_s'], stderr_tail=r['stderr'][-800:],
                       stdout_tail=txt[-1200:]))
    # bench lookup on 2.50
    r = run_cmd(['bench', '--checkpoint', str(C.CKPT['2.50']), '--model-dir', str(C.CKPT['2.50']),
                 '--offload', 'tiered', '--vram-budget-gb', '14', '--ram-budget-gb', '32',
                 '--spec-mode', 'lookup', '--max-ctx', '1024', '--max-tokens', '4',
                 '--prompt', 'Hi'], timeout=1200)
    txt = r['stdout']
    spec_line = [ln for ln in txt.splitlines() if ln.startswith('spec: ')]
    spec = json.loads(spec_line[-1][6:]) if spec_line else {}
    ok = bool(r['rc'] == 0 and 'bench:' in txt and spec
              and spec.get('requested_spec_mode') == 'lookup'
              and spec.get('resolved_spec_mode') == 'lookup')
    C.append(out, dict(kind='cli_audit163', test='bench_lookup_250', pass_=ok,
                       spec=spec, rc=r['rc'], wall_s=r['wall_s'],
                       stderr_tail=r['stderr'][-800:], stdout_tail=txt[-1200:]))
    rows = C.rows(out)
    tests = [x for x in rows if x.get('kind') == 'cli_audit163']
    all_ok = bool(tests) and all(x.get('pass_') for x in tests)
    C.append(out, dict(kind='cli_audit_summary163', tests=len(tests), pass_all=bool(all_ok)))
    print('CLI_AUDIT163', 'PASS' if all_ok else 'FAIL', len(tests), flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
