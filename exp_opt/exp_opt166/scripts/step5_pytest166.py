"""exp166 full pytest suite wrapper -> results jsonl."""
from __future__ import annotations
import os, sys, re, json, time, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import common166 as C


def main():
    out = C.RES / 'step5_pytest166.jsonl'
    if out.exists(): out.unlink()
    env = os.environ.copy()
    env.update(PYTORCH_CUDA_ALLOC_CONF='', MALLOC_ARENA_MAX='1', WELQ_RUN_GPU_TESTS='1',
               PYTHONPATH=str(ROOT), WELQ_TOKENIZER_DEPS=str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
               WELQ_MUSE_WMMA_BUILD_DIR=str(C.WMAA_BUILD),
               WELQ_MUSE_BUILD_DIR=str(C.MUSE_BUILD),
               WELQ_MUSE_MR_BUILD_DIR=str(C.MUSE_MR_BUILD),
               WELQ_GEMV_BUILD_DIR=str(C.GEMV_BUILD),
               WELQ_VITERBI_BUILD_DIR=str(C.MUSE_VBUILD),
               WELQ_NEMOTRON_BUILD_DIR=str(C.CAS_VBUILD),
               WELQ_MUSE_ASSISTANT_PATH=str(C.MUSE_ASSIST),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'pytest', '-q', 'tests'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=3600)
    wall = time.time() - t0
    txt = r.stdout + '\n' + r.stderr
    (C.WORK / 'pytest166.log').write_text(txt)
    m = re.search(r'(\d+) passed(?:, (\d+) failed)?(?:, (\d+) skipped)?', txt)
    passed = int(m.group(1)) if m else 0
    failed = int(m.group(2) or 0) if m else -1
    skipped = int(m.group(3) or 0) if m else -1
    rec = dict(kind='pytest166', rc=r.returncode, passed=passed, failed=failed,
               skipped=skipped, wall_s=round(wall, 1),
               tail=txt.splitlines()[-12:], pass_all=bool(r.returncode == 0 and failed == 0))
    C.append(out, rec)
    print('[pytest166]', rec, flush=True)
    if not rec['pass_all']:
        print(txt[-4000:], flush=True)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
