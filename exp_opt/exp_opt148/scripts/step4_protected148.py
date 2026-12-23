"""exp147 protected-asset audit: 12 frozen exp146 tags + exp146 NemoChonk anchor snapshot."""
from __future__ import annotations
import os, sys, json, hashlib, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt148/scripts'))
import common148 as C

PROTECTED12 = {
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


def snapshot12():
    out = {}
    for tag, p in PROTECTED12.items():
        if tag in ('v127', 'v128'):
            out[tag] = {str(f.relative_to(p)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
                        for f in sorted(p.rglob('*')) if f.is_file()}
        elif p.is_dir():
            files = sorted(f for f in p.rglob('*') if f.is_file())
            m = {str(f.relative_to(p)): md5_file(f) for f in files}
            h = hashlib.md5()
            for k in sorted(m): h.update(k.encode()); h.update(m[k].encode())
            out[tag] = {'files_md5': h.hexdigest(), 'n_files': len(files), 'md5': m}
        elif p.exists():
            out[tag] = md5_file(p)
        else:
            out[tag] = None
    return out


def snapshot146(path):
    return {str(f.relative_to(path)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
            for f in sorted(path.rglob('*')) if f.is_file()}


def main():
    out = C.RES / 'step4_protected_md5_148.jsonl'
    base12 = json.load(open(ROOT / 'exp_opt/exp_opt144/results/protected_baseline144.json'))
    b146_p = ROOT / 'exp_opt/exp_opt147/results/protected_baseline147.json'
    now12 = snapshot12()
    now146 = snapshot146(ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146')
    base146 = json.load(open(b146_p))['exp146_nemochonk']
    if out.exists(): out.unlink()
    ok_all = True
    for tag, val in now12.items():
        b = base12[tag]
        if b['kind'] == 'tree':
            cur = val['files_md5']; ok = bool(cur == b['md5'] and val['n_files'] == int(b['n_files']))
            rec = dict(md5=cur, n_files=val['n_files'])
        elif b['kind'] == 'snapshot':
            ok = bool(len(val) == int(b['n_files']) and val == b['files'])
            rec = dict(n_files=len(val))
        else:
            ok = bool(val == b['md5']); rec = dict(md5=val)
        ok_all = ok_all and ok
        C.append(out, dict(kind='protected_md5_148', tag=tag, unchanged=ok, **rec))
    ok146 = bool(now146 == base146)
    ok_all = ok_all and ok146
    C.append(out, dict(kind='protected_md5_148', tag='exp146_nemochonk', unchanged=ok146,
                       n_files=len(now146)))
    r = subprocess.run(['sha256sum', '-c', str(PROTECTED12['exp141_cascade3'] / 'SHA256SUMS')],
                       cwd=str(PROTECTED12['exp141_cascade3']), capture_output=True, text=True)
    ok_sums = bool(r.returncode == 0); ok_all = ok_all and ok_sums
    dsp = ROOT / 'exp_opt/exp_opt147/work/dspine2_welq_int8/dspine2_int8.safetensors'
    sha = subprocess.run(['sha256sum', str(dsp)], capture_output=True, text=True).stdout.split()[0] if dsp.exists() else ''
    ok_dsp = bool(sha == '9d906bdaa46255cde2b3755de76f9804715639ec5e76cda5fb412290d5c56216')
    ok_all = ok_all and ok_dsp
    C.append(out, dict(kind='protected_md5_148', tag='dspine2_welq_int8', unchanged=ok_dsp, sha256=sha))
    C.append(out, dict(kind='protected_summary148', tags=14, exp141_sha256sum_ok=ok_sums,
                       all_unchanged=ok_all))
    print('[protected148]', 'PASS' if ok_all else 'FAIL', 'tags', 13, 'exp146_files', len(now146), flush=True)
    if not ok_all: raise SystemExit(1)

if __name__ == '__main__':
    main()
