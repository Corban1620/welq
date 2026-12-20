"""exp137 Step 3: run fast and GPU-marked tests/test_exp137.py plus full tests/ fast suite."""
from __future__ import annotations
import os, sys, json, time, subprocess, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt137/scripts')]
from common137 import RES, PY, PYDEPS, append

OUT = RES / 'step3_pytest137.jsonl'
ENV = os.environ.copy()
ENV['PYTORCH_CUDA_ALLOC_CONF'] = ''
ENV['WELQ_TOKENIZER_DEPS'] = PYDEPS
ENV['WELQ_Q4_DECODE_BUILD'] = str(ROOT/'exp_opt/exp_opt137/work/extbuild_qwen4_decode137')
ENV['WELQ_GEMV_BUILD_DIR'] = str(ROOT/'exp_opt/exp_opt137/work/extbuild_gemv137')
ENV['HF_HUB_OFFLINE'] = '1'; ENV['TRANSFORMERS_OFFLINE'] = '1'

MOD = re.compile(r'(\d+) (passed|failed|skipped|deselected)')


def parse(txt):
    out = {}
    for n, k in MOD.findall(txt):
        out[k] = int(n)
    return out


def run_case(kind, cmd, env):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1200)
    wall = time.perf_counter() - t0
    tail = '\n'.join((r.stdout + '\n' + r.stderr).strip().splitlines()[-8:])
    c = parse(r.stdout + '\n' + r.stderr)
    return dict(kind=kind, returncode=r.returncode, wall_s=round(wall, 3),
                passed=c.get('passed', 0), failed=c.get('failed', 0), skipped=c.get('skipped', 0),
                duration_s=None, stdout_tail=tail,
                pass_all=bool(r.returncode == 0 and c.get('failed', 0) == 0 and c.get('passed', 0) > 0))


def main():
    if OUT.exists(): OUT.unlink()
    fast = run_case('pytest_fast137', [PY, '-m', 'pytest', '-q', 'tests/test_exp137.py'], ENV)
    fast['timestamp'] = time.strftime('%Y-%m-%dT%H:%M:%S'); append(OUT, fast)
    genv = ENV.copy(); genv['WELQ_RUN_GPU_TESTS'] = '1'
    gpu = run_case('pytest_gpu137', [PY, '-m', 'pytest', '-q', '-m', 'gpu', 'tests/test_exp137.py'], genv)
    gpu['timestamp'] = time.strftime('%Y-%m-%dT%H:%M:%S'); append(OUT, gpu)
    # full existing suite fast run (skips @gpu)
    allf = run_case('pytest_allfast137', [PY, '-m', 'pytest', '-q', 'tests/'], ENV)
    allf['timestamp'] = time.strftime('%Y-%m-%dT%H:%M:%S'); append(OUT, allf)
    summ = dict(kind='pytest_summary137', pass_all=bool(fast['pass_all'] and gpu['pass_all'] and allf['pass_all']),
                fast_passed=fast['passed'], fast_failed=fast['failed'], gpu_passed=gpu['passed'],
                gpu_failed=gpu['failed'], allfast_passed=allf['passed'], allfast_failed=allf['failed'],
                fast_duration_s=fast['wall_s'], gpu_duration_s=gpu['wall_s'],
                allfast_duration_s=allf['wall_s'])
    append(OUT, summ)
    print(json.dumps(summ, sort_keys=True), flush=True)
    if not summ['pass_all']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
