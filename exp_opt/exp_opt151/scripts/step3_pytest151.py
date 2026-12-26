"""exp151: run full pytest suite (fast + GPU markers) and record summary."""
from __future__ import annotations
import os, sys, json, time, subprocess, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import common151 as C

OUT = C.RES / 'step3_pytest151.jsonl'
ENV = os.environ.copy()
ENV['PYTORCH_CUDA_ALLOC_CONF'] = ''
ENV['WELQ_TOKENIZER_DEPS'] = str(ROOT / 'exp_opt/exp_opt115/work/pydeps')
ENV['WELQ_NEMOTRON_BUILD_DIR'] = str(C.NEMO_BUILD)
ENV['WELQ_VITERBI_BUILD_DIR'] = str(C.VBUILD)
ENV['WELQ_GEMV_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt138/work/extbuild_gemv138')
ENV['WELQ_MUSE_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt138/work/extbuild_muse138')
ENV['WELQ_MUSE_MR_BUILD_DIR'] = str(ROOT / 'exp_opt/exp_opt138/work/extbuild_muse_mr138')
ENV['HF_HUB_OFFLINE'] = '1'; ENV['TRANSFORMERS_OFFLINE'] = '1'
ENV['WELQ_RUN_GPU_TESTS'] = '1'
MOD = re.compile(r'(\d+) (passed|failed|skipped|deselected|error)')


def parse(txt):
    out = {}
    for n, k in MOD.findall(txt):
        out[k] = int(n)
    return out


def main():
    if OUT.exists(): OUT.unlink()
    t0 = time.perf_counter()
    r = subprocess.run([C.PY, '-m', 'pytest', '-q', 'tests/'], cwd=str(ROOT), env=ENV,
                       capture_output=True, text=True, timeout=7200)
    wall = time.perf_counter() - t0
    txt = r.stdout + '\n' + r.stderr
    tail = '\n'.join(txt.strip().splitlines()[-20:])
    c = parse(txt)
    rec = dict(kind='pytest_run151', returncode=r.returncode, wall_s=round(wall, 3),
               passed=c.get('passed', 0), failed=c.get('failed', 0) + c.get('error', 0),
               skipped=c.get('skipped', 0), deselected=c.get('deselected', 0),
               stdout_tail=tail,
               pass_all=bool(r.returncode == 0 and c.get('failed', 0) == 0 and
                             c.get('error', 0) == 0 and c.get('passed', 0) > 0))
    C.append(OUT, rec)
    summ = dict(kind='pytest_summary151', pass_all=rec['pass_all'], passed=rec['passed'],
                failed=rec['failed'], skipped=rec['skipped'], wall_s=rec['wall_s'])
    C.append(OUT, summ)
    print('PYTEST151', json.dumps(summ, sort_keys=True), flush=True)
    if not summ['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
