"""exp167 cross-family CLI smoke checks (Cascade-3 2.0 and Muse-Glimmer 2.5)."""
from __future__ import annotations
import os, subprocess, json, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
PY = str(ROOT / 'exp_opt/exp_opt1/.venv/bin/python')
OUT = ROOT / 'exp_opt/exp_opt167/results/partE_cross_smoke167.jsonl'


def run_cli(args, timeout=600):
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    env['MALLOC_ARENA_MAX'] = '1'
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    env['OPENBLAS_NUM_THREADS'] = '1'
    t0 = time.perf_counter()
    r = subprocess.run([PY, '-m', 'welq.cli'] + args, cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or '') + '\n' + (r.stderr or ''), time.perf_counter() - t0


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def main():
    cas = ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.0bpw'
    mus = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'
    cases = [
        ('cascade3_2.0', cas, ['--offload', 'none', '--spec-mode', 'auto', '--max-ctx', '2048', '--max-tokens', '16']),
        ('muse_2.5', mus, ['--max-ctx', '2048', '--max-tokens', '16']),
    ]
    all_ok = True
    for name, ck, extra in cases:
        rc, out, wall = run_cli(['run', str(ck), '--prompt', 'Hello, say a short greeting.'] + extra)
        ok = (rc == 0 and len(out.strip()) > 0)
        all_ok = all_ok and ok
        append(dict(kind='partE_cross_smoke167', family=name, rc=rc, wall_s=round(wall, 1),
                    ok=bool(ok), tail='\n'.join(out.strip().splitlines()[-10:])))
        print('[cross smoke]', name, 'rc', rc, 'ok', ok, flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
