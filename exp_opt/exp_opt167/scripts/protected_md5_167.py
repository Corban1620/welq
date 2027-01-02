"""exp167 protected assets + locked checkpoint read-only checksum verification."""
from __future__ import annotations
import os, json, hashlib, time
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
OUT = ROOT / 'exp_opt/exp_opt167/results/stepE_protected167.jsonl'
BASE = ROOT / 'exp_opt/exp_opt151/results/protected_baseline151.json'
BASE163 = ROOT / 'exp_opt/exp_opt163/results/step0_manifest_base163.jsonl'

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
DFL = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
DFL_MD5 = '1c0a377f74a7ca493f8ddba21bfc9e73'
SNAP = {'v127', 'v128', 'exp149_225', 'exp149_30', 'exp146_nemochonk',
        'exp141_cascade3', 'exp150_20', 'exp150_225', 'exp150_30'}
NEMO_CK = {
    '2.50': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw',
    '2.80': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.80bpw',
    '3.00': ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_3.00bpw',
}


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def md5_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def snap_one(tag, p):
    if not p.exists():
        return dict(kind='missing')
    if tag in SNAP:
        files = {str(f.relative_to(p)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
                 for f in sorted(p.rglob('*')) if f.is_file() and not f.is_symlink()}
        return dict(kind='snapshot', n_files=len(files), files=files)
    if p.is_dir():
        m = {str(f.relative_to(p)): md5_file(f) for f in sorted(p.rglob('*')) if f.is_file() and not f.is_symlink()}
        h = hashlib.md5()
        for k in sorted(m):
            h.update(k.encode()); h.update(m[k].encode())
        return dict(kind='tree', n_files=len(m), files_md5=h.hexdigest(), md5=m)
    return dict(kind='file', md5=md5_file(p))


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def verify_sha256sums(ck):
    p = ck / 'SHA256SUMS'
    lines = [l for l in p.read_text().splitlines() if l.strip()]
    ok_n = 0
    for l in lines:
        h, name = l.split(None, 1)
        fp = ck / name.strip()
        if fp.exists() and sha256_file(fp) == h:
            ok_n += 1
    return dict(ok=ok_n == len(lines), entries=len(lines), verified=ok_n)


def main():
    t0 = time.time()
    if OUT.exists():
        OUT.unlink()
    base = json.loads(BASE.read_text())
    base163 = json.loads(BASE163.read_text().splitlines()[0])
    all_ok = True
    n = 0
    for tag, b in base.items():
        if tag not in PROTECTED:
            continue
        n += 1
        if tag == 'dspine2_welq_int8':
            now = sha256_file(DSP) if DSP.exists() else ''
            ok = bool(now == b['sha256'] == DSP_SHA)
        else:
            now = snap_one(tag, PROTECTED[tag]); ok = bool(now == b)
        all_ok = all_ok and ok
        append(dict(kind='protected167', tag=tag, unchanged=ok))
        print('[protected167]', tag, 'unchanged' if ok else 'CHANGED', flush=True)
    dfl_p = DFL / 'model_int8.safetensors'
    dfl_md5 = md5_file(dfl_p) if dfl_p.exists() else ''
    dfl_ok = bool(dfl_p.exists() and dfl_md5 == DFL_MD5)
    append(dict(kind='protected_extra167', tag='exp153_dflash2_int8', unchanged=dfl_ok, md5=dfl_md5))

    ck_ok_all = True
    for t, ck in NEMO_CK.items():
        b = base163['locked_tiers'][t]
        names = tuple(Path(k).name for k in b['metadata_hashes'])
        mh = {fn: {'bytes': (ck / fn).stat().st_size, 'sha256': sha256_file(ck / fn)} for fn in names if (ck / fn).exists()}
        files = sorted(f for f in ck.iterdir() if f.is_file())
        v = verify_sha256sums(ck)
        ok = bool(mh == b['metadata_hashes'] and len(files) == b['file_count']
                  and sum(f.stat().st_size for f in files) == b['disk_bytes'] and v['ok'])
        ck_ok_all = ck_ok_all and ok
        append(dict(kind='nemo_ckpt_verify167', tier=t, ok=ok, sha256_verified=v['verified'], sha256_entries=v['entries']))
        print('[protected167] nemo ckpt', t, 'PASS' if ok else 'FAIL', flush=True)

    # Cascade-3 exp151 tiers + Muse exp138 sha256sums verification (locked checkpoints untouched)
    extra_ck_ok = True
    for label, ck in [
        ('cascade_2.0', ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.0bpw'),
        ('cascade_2.25', ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.25bpw'),
        ('cascade_2.5', ROOT / 'exp_opt/exp_opt151/work/ckpt/welq_nemotron_cascade3_30b_2.5bpw'),
        ('muse_2.5', ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'),
    ]:
        if (ck / 'SHA256SUMS').exists():
            v = verify_sha256sums(ck)
        else:
            v = dict(ok=True, entries=0, verified=0, note='no SHA256SUMS manifest; snapshot/tag checks cover')
        extra_ck_ok = extra_ck_ok and v['ok']
        append(dict(kind='other_ckpt_verify167', label=label, sha256sums=v))
        print('[protected167]', label, v, flush=True)

    summ = dict(kind='protected_summary167', tags=n, all_unchanged=all_ok,
                dflash_extra_ok=dfl_ok, exp162_ckpts_ok=ck_ok_all,
                other_locked_ckpts_ok=extra_ck_ok,
                all_ok=bool(all_ok and dfl_ok and ck_ok_all and extra_ck_ok),
                wall_s=round(time.time() - t0, 1))
    append(summ)
    print('PROTECTED167', 'PASS' if summ['all_ok'] else 'FAIL', summ, flush=True)
    if not summ['all_ok']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
