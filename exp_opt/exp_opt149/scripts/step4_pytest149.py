"""exp149 Step 4 pytest: full suite, record pass/fail/skip counts."""
from __future__ import annotations
import os, sys, json, subprocess, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt149/scripts'))
import common149 as C


def main():
    env = os.environ.copy(); env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env.pop('HSA_OVERRIDE_GFX_VERSION', None)
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'pytest', '-q', 'tests'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=3600)
    txt = r.stdout + '\n' + r.stderr
    (C.WORK / 'pytest149.log').write_text(txt)
    import re
    m = re.search(r'(\d+) passed(?:, (\d+) skipped)?', txt)
    passed = int(m.group(1)) if m else -1
    skipped = int(m.group(2) or 0) if m else -1
    rec = dict(kind='pytest149', returncode=r.returncode, passed=passed, skipped=skipped,
               all_pass=bool(r.returncode == 0 and passed > 0), wall_s=round(time.time() - t0, 1),
               tail='\n'.join(txt.splitlines()[-5:]))
    C.append(C.RES / 'step4_pytest149.jsonl', rec)
    print('[pytest149]', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['all_pass']: raise SystemExit(1)


if __name__ == '__main__':
    main()
