"""exp134 Step 3: run fast pytest suite and @pytest.mark.gpu suite, record counts."""
from __future__ import annotations
import json, os, re, subprocess, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt134/results'; OUT = RES / 'step3_pytest134.jsonl'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')


def parse(out):
    txt = out
    passed = failed = skipped = 0
    m = re.search(r'(\d+) passed', txt)
    if m: passed = int(m.group(1))
    m = re.search(r'(\d+) failed', txt)
    if m: failed = int(m.group(1))
    m = re.search(r'(\d+) skipped', txt)
    if m: skipped = int(m.group(1))
    m = re.search(r'in ([0-9.]+)s', txt)
    dur = float(m.group(1)) if m else None
    return passed, failed, skipped, dur


def run(args, env_extra=None):
    env = os.environ.copy(); env['PYTHONPATH'] = str(ROOT)
    env.pop('WELQ_RUN_GPU_TESTS', None)
    if env_extra:
        env.update(env_extra)
    t0 = time.time()
    r = subprocess.run([PY, '-m', 'pytest', '-q', *args, 'tests'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=600)
    wall = time.time() - t0
    p, f, s, dur = parse(r.stdout + r.stderr)
    return dict(returncode=r.returncode, passed=p, failed=f, skipped=s,
                duration_s=round(dur if dur is not None else wall, 3),
                wall_s=round(wall, 3), stdout_tail=(r.stdout + r.stderr)[-1200:],
                pass_all=bool(r.returncode == 0 and f == 0 and p > 0))


def main():
    if OUT.exists():
        OUT.unlink()
    rows = []
    fast = run([], None)
    rows.append(dict(kind='pytest_fast134', **fast))
    gpu = run(['-m', 'gpu'], {'WELQ_RUN_GPU_TESTS': '1'})
    rows.append(dict(kind='pytest_gpu134', **gpu))
    summary = dict(kind='pytest_summary134',
                   fast_passed=fast['passed'], fast_failed=fast['failed'], fast_skipped=fast['skipped'],
                   fast_duration_s=fast['duration_s'],
                   gpu_passed=gpu['passed'], gpu_failed=gpu['failed'],
                   gpu_duration_s=gpu['duration_s'],
                   total_passed=fast['passed'] + gpu['passed'],
                   total_failed=fast['failed'] + gpu['failed'],
                   fast_under_30s=bool(fast['duration_s'] < 30.0),
                   pass_all=bool(fast['pass_all'] and gpu['pass_all'] and
                                 fast['duration_s'] < 30.0 and fast['skipped'] == gpu['passed']))
    rows.append(summary)
    with open(OUT, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    for r in rows:
        if r['kind'] != 'pytest_summary134':
            print({k: r[k] for k in ('kind','passed','failed','skipped','duration_s','pass_all')}, flush=True)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if not summary['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
