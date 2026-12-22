"""exp144 protected-asset snapshot/audit (all frozen assets must remain byte-identical)."""
from __future__ import annotations
import os, sys, json, hashlib, subprocess, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import common144 as C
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
    'exp141_cascade3': ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw',
    'exp139_teacher_cache': ROOT / 'exp_opt/exp_opt139/work/teacher_logprobs',
}


def md5_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def snapshot():
    out = {}
    for tag, p in PROTECTED.items():
        if tag in ('v127', 'v128'):
            out[tag] = {str(f.relative_to(p)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
                        for f in sorted(p.rglob('*')) if f.is_file()}
        elif p.is_dir():
            files = sorted(f for f in p.rglob('*') if f.is_file())
            m = {str(f.relative_to(p)): md5_file(f) for f in files}
            h = hashlib.md5()
            for k in sorted(m):
                h.update(k.encode()); h.update(m[k].encode())
            out[tag] = {'files_md5': h.hexdigest(), 'n_files': len(files), 'md5': m}
        elif p.exists():
            out[tag] = md5_file(p)
        else:
            out[tag] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline', action='store_true', help='write protected baseline snapshot')
    args = ap.parse_args()
    base_p = C.RES / 'protected_baseline144.json'
    if args.baseline:
        now = snapshot()
        # compact representation
        comp = {}
        for tag, val in now.items():
            if isinstance(val, dict):
                if 'files_md5' in val:
                    comp[tag] = dict(kind='tree', md5=val['files_md5'], n_files=val['n_files'])
                else:
                    comp[tag] = dict(kind='snapshot', n_files=len(val),
                                     files={k: v for k, v in val.items()})
            else:
                comp[tag] = dict(kind='file', md5=val, n_files=1)
        base_p.write_text(json.dumps(comp, indent=2, sort_keys=True))
        print('[protected144] baseline written', base_p, 'tags', len(comp), flush=True)
        return
    assert base_p.exists(), 'baseline missing'
    base = json.load(open(base_p)); now = snapshot()
    out = C.RES / 'step1_protected_md5_144.jsonl'
    if out.exists(): out.unlink()
    ok_all = True
    for tag, val in now.items():
        b = base[tag]
        if b['kind'] == 'tree':
            cur = val['files_md5']; ok = bool(cur == b['md5'] and val['n_files'] == int(b['n_files']))
            rec = dict(md5=cur, n_files=val['n_files'])
        elif b['kind'] == 'snapshot':
            ok = bool(len(val) == int(b['n_files']) and val == b['files'])
            rec = dict(n_files=len(val))
        else:
            ok = bool(val == b['md5']); rec = dict(md5=val)
        ok_all = ok_all and ok
        C.append(out, dict(kind='protected_md5_144', tag=tag, unchanged=ok, **rec))
    # independent exp141 SHA256SUMS verification
    r = subprocess.run(['sha256sum', '-c', str(PROTECTED['exp141_cascade3'] / 'SHA256SUMS')],
                       cwd=str(PROTECTED['exp141_cascade3']), capture_output=True, text=True)
    ok_sums = bool(r.returncode == 0)
    ok_all = ok_all and ok_sums
    C.append(out, dict(kind='protected_summary144', tags=len(now), exp141_sha256sum_ok=ok_sums,
                       all_unchanged=ok_all))
    print('[protected144]', 'PASS' if ok_all else 'FAIL', 'tags', len(now), flush=True)
    if not ok_all: raise SystemExit(1)


if __name__ == '__main__':
    main()
