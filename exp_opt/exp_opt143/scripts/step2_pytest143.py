"""exp143 Step2: run full pytest suite and record summary JSONL."""
from __future__ import annotations
import os, sys, subprocess, re, time
ROOT = '/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'
sys.path[:0] = [ROOT, ROOT + '/exp_opt/exp_opt143/scripts']
import common143 as C


def main():
    out = C.RES / 'step2_pytest143.jsonl'
    if out.exists():
        out.unlink()
    env = os.environ.copy(); env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['WELQ_TOKENIZER_DEPS'] = str(C.ROOT / 'exp_opt/exp_opt115/work/pydeps')
    env.pop('HSA_OVERRIDE_GFX_VERSION', None)
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'pytest', '-q'], cwd=str(C.ROOT), env=env,
                       capture_output=True, text=True, timeout=1800)
    txt = r.stdout + '\n' + r.stderr
    (C.WORK / 'pytest143.log').write_text(txt)
    tail = [l for l in txt.strip().splitlines() if l.strip()][-8:]
    passed = sum(int(x) for x in re.findall(r'(\d+)\s+passed', txt))
    failed = sum(int(x) for x in re.findall(r'(\d+)\s+failed', txt))
    errors = sum(int(x) for x in re.findall(r'(\d+)\s+error', txt))
    rec = dict(kind='pytest_summary143', rc=r.returncode, passed=passed, failed=failed,
               errors=errors, wall_s=round(time.time() - t0, 2), pass_all=bool(r.returncode == 0 and failed == 0 and errors == 0),
               tail=tail)
    C.append(out, rec)
    print('PYTEST143', rec, flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
