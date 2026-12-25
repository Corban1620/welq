"""exp150 Step 4: full pytest -q suite must pass 100%."""
from __future__ import annotations
import os, sys, json, subprocess, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C

def main():
    out = C.RES / 'step4_pytest150.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    env = os.environ.copy(); env['MALLOC_ARENA_MAX'] = '1'; env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    r = subprocess.run([C.PY, '-m', 'pytest', '-q'], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=2400)
    tail = (r.stdout + '\n' + r.stderr).strip().splitlines()[-8:]
    import re
    txt = r.stdout + r.stderr
    m = re.search(r'(\d+) passed', txt)
    passed = int(m.group(1)) if m else 0
    ms = re.search(r'(\d+) skipped', txt)
    skipped = int(ms.group(1)) if ms else 0
    rec = dict(kind='pytest150', returncode=int(r.returncode), passed=passed, skipped=skipped,
               all_pass=bool(r.returncode == 0 and passed > 0), tail='\n'.join(tail),
               wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('PYTEST150', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['all_pass']: raise SystemExit(1)

if __name__ == '__main__':
    main()
