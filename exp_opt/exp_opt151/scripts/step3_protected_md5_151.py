"""exp151 protected-asset baseline/audit (add-only)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import sys, json, hashlib, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt151/results'; RES.mkdir(parents=True, exist_ok=True)
BASE = RES / 'protected_baseline151.json'

PROTECTED = {
    'v127': ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127',
    'v128': ROOT / 'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128',
    'exp149_225': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_2.25bpw_ultra',
    'exp149_30': ROOT / 'exp_opt/exp_opt149/work/ckpt/welq_qwen4_35b_3.0bpw_ultra',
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
    'exp146_nemochonk': ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146',
    'exp150_20': ROOT / 'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_2.0bpw',
    'exp150_225': ROOT / 'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_2.25bpw',
    'exp150_30': ROOT / 'exp_opt/exp_opt150/work/ckpt/welq_muse_glimmer_30b_3.0bpw',
}
DSP = ROOT / 'exp_opt/exp_opt147/work/dspine2_welq_int8/dspine2_int8.safetensors'
DSP_SHA = '9d906bdaa46255cde2b3755de76f9804715639ec5e76cda5fb412290d5c56216'
SNAPSHOT_TAGS = {'v127', 'v128', 'exp149_225', 'exp149_30', 'exp146_nemochonk',
                 'exp141_cascade3', 'exp150_20', 'exp150_225', 'exp150_30'}


def md5_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def snap_tree_meta(p):
    return {str(f.relative_to(p)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
            for f in sorted(p.rglob('*')) if f.is_file() and not f.is_symlink()}


def snapshot_one(tag, p):
    if not p.exists(): return dict(kind='missing')
    if tag in SNAPSHOT_TAGS:
        files = snap_tree_meta(p)
        return dict(kind='snapshot', n_files=len(files), files=files)
    if p.is_dir():
        files = sorted(f for f in p.rglob('*') if f.is_file() and not f.is_symlink())
        m = {str(f.relative_to(p)): md5_file(f) for f in files}
        h = hashlib.md5()
        for k in sorted(m): h.update(k.encode()); h.update(m[k].encode())
        return dict(kind='tree', n_files=len(files), files_md5=h.hexdigest(), md5=m)
    return dict(kind='file', md5=md5_file(p))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--write-baseline', action='store_true')
    args = ap.parse_args()
    out = RES / 'step3_protected_md5_151.jsonl'
    if args.write_baseline:
        base = {}
        for tag, p in PROTECTED.items():
            base[tag] = snapshot_one(tag, p)
            print('[protected151] baseline', tag, base[tag].get('kind'), base[tag].get('n_files', base[tag].get('md5')), flush=True)
        base['dspine2_welq_int8'] = dict(kind='file', sha256=DSP_SHA)
        BASE.write_text(json.dumps(base, indent=1, sort_keys=True))
        print('BASELINE WRITTEN', BASE, flush=True); return
    base = json.load(open(BASE))
    if out.exists(): out.unlink()
    all_ok = True; tags = 0
    for tag, b in base.items():
        tags += 1
        if tag == 'dspine2_welq_int8':
            now = hashlib.sha256(DSP.read_bytes()).hexdigest() if DSP.exists() else ''
            ok = bool(now == b['sha256'] == DSP_SHA)
            rec = dict(kind='protected_md5_151', tag=tag, unchanged=ok, sha256=now)
        else:
            now = snapshot_one(tag, PROTECTED[tag]); ok = bool(now == b)
            rec = dict(kind='protected_md5_151', tag=tag, unchanged=ok,
                       kind_asset=b.get('kind'), n_files=now.get('n_files'),
                       md5=now.get('files_md5', now.get('md5')))
        all_ok = all_ok and ok
        with open(out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('[protected151]', tag, 'unchanged' if ok else 'CHANGED!', flush=True)
    with open(out, 'a') as f:
        f.write(json.dumps(dict(kind='protected_summary151', tags=tags, all_unchanged=all_ok), sort_keys=True) + '\n')
    print('PROTECTED151', 'PASS' if all_ok else 'FAIL', 'tags', tags, flush=True)
    if not all_ok: raise SystemExit(1)


if __name__ == '__main__':
    main()
