"""exp168 zero-config CLI audit: info/run/bench/chat on both tiers."""
from __future__ import annotations
import os, sys, json, subprocess, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C


def clean_env():
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT)
    env['MALLOC_ARENA_MAX'] = '1'
    env['PYTORCH_CUDA_ALLOC_CONF'] = ''
    return env


def run_cmd(args, timeout=900):
    t0 = time.time()
    r = subprocess.run([C.PY, '-m', 'welq.cli'] + args, cwd=str(ROOT), env=clean_env(),
                       capture_output=True, text=True, timeout=timeout)
    return dict(rc=r.returncode, stdout=r.stdout, stderr=r.stderr,
                wall_s=round(time.time() - t0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    args = ap.parse_args()
    out = C.RES / f'step4_cli168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    ckpt = str(C.CKPT[args.tier])
    all_ok = True
    r = run_cmd(['--version'], timeout=60)
    ok = bool(r['rc'] == 0 and 'welq 1.0.0' in r['stdout'])
    C.append(out, dict(kind='cli168', test='version', pass_=ok, result=r)); all_ok &= ok
    r = run_cmd(['info', ckpt, '--json'], timeout=120)
    try:
        j = json.loads(r['stdout'])
    except Exception:
        j = {}
    meta = json.loads((C.CKPT[args.tier] / 'checkpoint_meta.json').read_text())
    ok = bool(r['rc'] == 0 and j.get('tier') == args.tier and
              j.get('model_family') == 'sage_a15' and j.get('format') == 'welq_sage_a15_v1' and
              j.get('text_bytes') == meta['text_bytes'] and
              j.get('total_text_ceiling') == meta['competitor_file_bytes'] and
              j.get('welq_version') == '1.0.0' and j.get('mtp_included') is True)
    C.append(out, dict(kind='cli168', test='info_json', pass_=ok,
                       summary={k: j.get(k) for k in ('tier', 'model_family', 'format', 'text_bytes',
                               'total_text_ceiling', 'total_text_slack', 'file_count',
                               'sha256sums_entries', 'welq_version', 'mtp_included')},
                       stderr_tail=r['stderr'][-400:]))
    all_ok &= ok
    # zero-config run
    r = run_cmd(['run', ckpt, '--max-ctx', '512', '--max-tokens', '4',
                 '--prompt', 'What is 2 + 2? Answer briefly.'], timeout=600)
    txt = r['stdout']
    spec_line = [ln for ln in txt.splitlines() if ln.startswith('spec: ')]
    ok = bool(r['rc'] == 0 and 'prefill:' in txt and 'decode:' in txt and 'vram:' in txt and
              spec_line)
    C.append(out, dict(kind='cli168', test='run_zero_config', pass_=ok, rc=r['rc'],
                       wall_s=r['wall_s'], stdout_tail=txt[-1200:], stderr_tail=r['stderr'][-500:]))
    all_ok &= ok
    # zero-config bench
    r = run_cmd(['bench', ckpt, '--max-ctx', '512', '--max-tokens', '4', '--prompt', 'Hi'],
                timeout=600)
    txt = r['stdout']
    ok = bool(r['rc'] == 0 and 'bench:' in txt and 'prefill:' in txt and 'decode:' in txt)
    C.append(out, dict(kind='cli168', test='bench_zero_config', pass_=ok, rc=r['rc'],
                       wall_s=r['wall_s'], stdout_tail=txt[-1200:], stderr_tail=r['stderr'][-500:]))
    all_ok &= ok
    # zero-config chat
    r = run_cmd(['chat', ckpt, '--max-ctx', '512', '--max-tokens', '4', '--prompt', 'Hi'],
                timeout=600)
    ok = bool(r['rc'] == 0 and len(r['stdout'].strip()) > 0)
    C.append(out, dict(kind='cli168', test='chat_zero_config', pass_=ok, rc=r['rc'],
                       wall_s=r['wall_s'], stdout_tail=r['stdout'][-800:],
                       stderr_tail=r['stderr'][-500:]))
    all_ok &= ok
    C.append(out, dict(kind='cli168_summary', tier=args.tier, pass_all=bool(all_ok)))
    print('[cli168]', args.tier, 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
