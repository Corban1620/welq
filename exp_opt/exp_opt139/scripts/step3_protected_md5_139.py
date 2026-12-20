"""exp139 protected-asset MD5/integrity re-assertion vs step0 baseline."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import common139 as C

PROTECTED = {
    'v127': ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127',
    'v128': ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128',
    'welq_engram_v2': ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin',
    'lm_head_int6_v127': ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127/lm_head_int6.bin',
    'lm_head_int6_v128': ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128/lm_head_int6.bin',
    'mtp_welq': ROOT / 'exp_opt/exp_opt129/work/mtp_welq.pt',
    'vision_welq': ROOT / 'exp_opt/exp_opt132/work/vision_welq.pt',
    'muse_30b': ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw',
    'muse_assistant': ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw',
    'v95': ROOT / 'exp_opt/exp_opt95/work/welq_sphere_v95.pt',
}


def md5_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snapshot():
    out = {}
    for tag, p in PROTECTED.items():
        if p.is_dir():
            out[tag] = {str(f.relative_to(p)): md5_file(f) for f in sorted(p.rglob('*'))
                        if f.is_file() and not f.is_symlink()}
        else:
            out[tag] = md5_file(p)
    return out


def main():
    out = C.RES / 'step3_protected_md5_139.jsonl'
    if out.exists(): out.unlink()
    rows0 = [json.loads(l) for l in open(C.RES / 'step0_disk139.jsonl') if l.strip()]
    before = [r for r in rows0 if r['kind'] == 'protected_before'][-1]['md5s']
    now = snapshot()
    all_ok = True
    for tag in PROTECTED:
        ok = bool(before[tag] == now[tag])
        all_ok = all_ok and ok
        C.append(out, dict(kind='protected_md5_139', tag=tag, unchanged=ok,
                           md5=(now[tag] if not isinstance(now[tag], dict) else None),
                           n_files=(len(now[tag]) if isinstance(now[tag], dict) else None)))
    C.append(out, dict(kind='protected_summary139', tags=len(PROTECTED), all_unchanged=all_ok))
    print('PROTECTED139', 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
