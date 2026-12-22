"""exp145 full pytest runner + result record."""
from __future__ import annotations
import os, sys, json, re, subprocess, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT)]
from exp_opt.exp_opt145.scripts.common145 import RES, append


def main():
    out = RES / 'step9_pytest145.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    env = dict(os.environ); env.pop('WELQ_RUN_GPU_TESTS', None)
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    r = subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=str(ROOT), capture_output=True,
                       text=True, env=env, timeout=2400)
    txt = (r.stdout or '') + '\n' + (r.stderr or '')
    passed = sum(int(x) for x in re.findall(r'(\d+) passed', txt))
    failed = sum(int(x) for x in re.findall(r'(\d+) failed', txt))
    errors = sum(int(x) for x in re.findall(r'(\d+) errors?', txt))
    skipped = sum(int(x) for x in re.findall(r'(\d+) skipped', txt))
    rec = dict(kind='pytest145', returncode=int(r.returncode), passed=int(passed),
               failed=int(failed), errors=int(errors), skipped=int(skipped),
               passed_all=bool(r.returncode == 0 and failed == 0 and errors == 0 and passed > 0),
               summary='\n'.join(txt.strip().splitlines()[-16:]),
               wall_s=round(time.time() - t0, 1))
    append(out, rec)
    print('[pytest145] rc', r.returncode, 'passed', passed, 'failed', failed,
          'skipped', skipped, flush=True)
    if not rec['passed_all']:
        print(txt[-6000:], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
