"""exp159 pytest wrapper (full suite) -> results jsonl."""
from __future__ import annotations
import os, sys, re, json, time, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import common162 as C


def main():
    out = C.RES / 'step4_pytest162.jsonl'; out.unlink(missing_ok=True)
    env = os.environ.copy(); env['PYTORCH_CUDA_ALLOC_CONF'] = ''; env['MALLOC_ARENA_MAX'] = '1'
    env['WELQ_RUN_GPU_TESTS'] = '1'
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'pytest', '-q', 'tests'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=3600)
    wall = time.time() - t0
    txt = r.stdout + '\n' + r.stderr
    (C.WORK / 'pytest162.log').write_text(txt)
    m = re.search(r'(\d+) passed(?:, (\d+) failed)?(?:, (\d+) skipped)?', txt)
    passed = int(m.group(1)) if m else 0
    failed = int(m.group(2) or 0) if m else -1
    skipped = int(m.group(3) or 0) if m else -1
    rec = dict(kind='pytest162', rc=r.returncode, passed=passed, failed=failed, skipped=skipped,
               wall_s=round(wall, 1), tail=txt.splitlines()[-12:],
               pass_all=bool(r.returncode == 0 and failed == 0))
    C.append(out, rec); print('[pytest162]', rec, flush=True)
    if not rec['pass_all']:
        print(txt[-3000:], flush=True); raise SystemExit(1)


if __name__ == '__main__':
    main()
