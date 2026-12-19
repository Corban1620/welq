"""exp136 Step 3: run fast pytest suite and @pytest.mark.gpu suite with explicit
empty PYTORCH_CUDA_ALLOC_CONF, record counts and 100% PASS."""
from __future__ import annotations
import json, os, re, subprocess, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt136/results'; OUT = RES / 'step3_pytest136.jsonl'
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
WORK = ROOT / 'exp_opt/exp_opt136/work'


def parse(out):
    passed = failed = skipped = 0
    m = re.search(r'(\d+) passed', out); passed = int(m.group(1)) if m else 0
    m = re.search(r'(\d+) failed', out); failed = int(m.group(1)) if m else 0
    m = re.search(r'(\d+) skipped', out); skipped = int(m.group(1)) if m else 0
    m = re.search(r'in ([0-9.]+)s', out); dur = float(m.group(1)) if m else None
    return passed, failed, skipped, dur


def env_for(extra=None):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['WELQ_TOKENIZER_DEPS'] = str(ROOT/'exp_opt/exp_opt115/work/pydeps')
    env['WELQ_GEMV_BUILD_DIR'] = str(WORK/'extbuild136')
    env['WELQ_Q4_DECODE_BUILD'] = str(ROOT/'exp_opt/exp_opt135/work/extbuild_qwen4_decode135')
    env['HF_HUB_OFFLINE'] = '1'; env['TRANSFORMERS_OFFLINE'] = '1'
    env.pop('WELQ_RUN_GPU_TESTS', None)
    if extra:
        env.update(extra)
    return env


def run(args, env_extra=None):
    env = env_for(env_extra)
    t0 = time.time()
    r = subprocess.run([PY, '-m', 'pytest', '-q', *args, 'tests'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=900)
    wall = time.time() - t0
    p, f, s, dur = parse(r.stdout + r.stderr)
    return dict(returncode=r.returncode, passed=p, failed=f, skipped=s,
                duration_s=round(dur if dur is not None else wall, 3),
                wall_s=round(wall, 3), stdout_tail=(r.stdout + r.stderr)[-1500:],
                pass_all=bool(r.returncode == 0 and f == 0 and p > 0))


def main():
    if OUT.exists(): OUT.unlink()
    rows = []
    fast = run([], None); rows.append(dict(kind='pytest_fast136', **fast))
    gpu = run(['-m', 'gpu'], {'WELQ_RUN_GPU_TESTS': '1'})
    rows.append(dict(kind='pytest_gpu136', **gpu))
    summary = dict(kind='pytest_summary136',
                   fast_passed=fast['passed'], fast_failed=fast['failed'], fast_skipped=fast['skipped'],
                   fast_duration_s=fast['duration_s'],
                   gpu_passed=gpu['passed'], gpu_failed=gpu['failed'], gpu_skipped=gpu['skipped'],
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
        if r['kind'] != 'pytest_summary136':
            print({k: r[k] for k in ('kind','passed','failed','skipped','duration_s','pass_all')}, flush=True)
    print(json.dumps(summary, sort_keys=True), flush=True)
    if not summary['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
