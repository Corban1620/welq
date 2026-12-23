"""exp146 Step 5: run tests/test_exp146.py and full pytest suite, record results."""
from __future__ import annotations
import os, sys, json, subprocess, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt146/results'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')


def run(label, args, timeout=3600):
    t0 = time.time()
    env = os.environ.copy()
    env['MALLOC_ARENA_MAX'] = '1'
    r = subprocess.run([PY, '-m', 'pytest', '-q'] + args, cwd=str(ROOT),
                       capture_output=True, text=True, timeout=timeout, env=env)
    tail = (r.stdout + '\n' + r.stderr).splitlines()[-12:]
    rec = dict(kind='pytest146', label=label, rc=r.returncode, pass_=bool(r.returncode == 0),
               wall_s=round(time.time() - t0, 2), tail=tail)
    with open(RES / 'step5_pytest146.jsonl', 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(label, 'rc', r.returncode, 'wall', rec['wall_s'], tail[-2:], flush=True)
    return bool(r.returncode == 0)


def main():
    out = RES / 'step5_pytest146.jsonl'
    if out.exists(): out.unlink()
    ok1 = run('exp146', ['tests/test_exp146.py'])
    ok2 = run('full', ['tests'])
    rec = dict(kind='pytest_summary146', exp146_pass=ok1, full_pass=ok2, all_pass=bool(ok1 and ok2))
    with open(out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print('PYTEST146', rec, flush=True)
    if not rec['all_pass']: raise SystemExit(1)


if __name__ == '__main__':
    main()
