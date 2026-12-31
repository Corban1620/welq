"""exp165: fast exp165 tests + GPU exp165 test + full fast pytest suite."""
from __future__ import annotations
import os, sys, json, time, subprocess, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import common165 as C

OUT = C.RES / 'step4_pytest165.jsonl'
ENV = os.environ.copy()
ENV['PYTORCH_CUDA_ALLOC_CONF'] = ''; ENV['MALLOC_ARENA_MAX'] = '1'
ENV['WELQ_TOKENIZER_DEPS'] = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
ENV['WELQ_MUSE_MR_BUILD_DIR'] = str(C.MR_BUILD)
ENV['WELQ_MUSE_BUILD_DIR'] = str(C.MUSE_BUILD)
ENV['WELQ_MUSE_WMMA_BUILD_DIR'] = str(C.WMAA_BUILD)
ENV['WELQ_GEMV_BUILD_DIR'] = str(C.GEMV_BUILD)
ENV['WELQ_VITERBI_BUILD_DIR'] = str(C.VBUILD)
ENV['WELQ_NEMOTRON_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt164/work/extbuild_nemotron164')
ENV['HF_HUB_OFFLINE'] = '1'; ENV['TRANSFORMERS_OFFLINE'] = '1'
MOD = re.compile(r'(\d+) (passed|failed|skipped|deselected|error)')


def parse(txt):
    out = {}
    for n, k in MOD.findall(txt): out[k] = int(n)
    return out


def run_case(kind, cmd, env):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1800)
    wall = time.perf_counter() - t0
    txt = r.stdout + '\n' + r.stderr
    tail = '\n'.join(txt.strip().splitlines()[-12:])
    c = parse(txt)
    return dict(kind=kind, returncode=r.returncode, wall_s=round(wall, 3),
                passed=c.get('passed', 0), failed=c.get('failed', 0) + c.get('error', 0),
                skipped=c.get('skipped', 0), stdout_tail=tail,
                pass_all=bool(r.returncode == 0 and c.get('failed', 0) == 0 and
                              c.get('error', 0) == 0 and c.get('passed', 0) > 0))


def main():
    if OUT.exists(): OUT.unlink()
    fast = run_case('pytest_fast165', [C.PY, '-m', 'pytest', '-q', 'tests/test_exp165.py', '-m', 'not gpu'], ENV)
    C.append(OUT, fast)
    genv = ENV.copy(); genv['WELQ_RUN_GPU_TESTS'] = '1'
    gpu = run_case('pytest_gpu165', [C.PY, '-m', 'pytest', '-q', 'tests/test_exp165.py', '-m', 'gpu'], genv)
    C.append(OUT, gpu)
    allf = run_case('pytest_allfast165', [C.PY, '-m', 'pytest', '-q', 'tests/'], ENV)
    C.append(OUT, allf)
    summ = dict(kind='pytest_summary165',
                pass_all=bool(fast['pass_all'] and gpu['pass_all'] and allf['pass_all']),
                fast_passed=fast['passed'], fast_failed=fast['failed'],
                gpu_passed=gpu['passed'], gpu_failed=gpu['failed'],
                allfast_passed=allf['passed'], allfast_failed=allf['failed'],
                allfast_skipped=allf['skipped'],
                fast_duration_s=fast['wall_s'], gpu_duration_s=gpu['wall_s'],
                allfast_duration_s=allf['wall_s'])
    C.append(OUT, summ)
    print(json.dumps(summ, sort_keys=True), flush=True)
    if not summ['pass_all']:
        print('FAST TAIL:', fast['stdout_tail'][-1500:])
        print('GPU TAIL:', gpu['stdout_tail'][-1500:])
        print('ALL TAIL:', allf['stdout_tail'][-3000:])
        raise SystemExit(1)


if __name__ == '__main__':
    main()
