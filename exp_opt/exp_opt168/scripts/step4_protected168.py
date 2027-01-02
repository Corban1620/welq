"""exp168 protected/locked asset checks (baseline151 + exp163 locked exp162 checkpoints)."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C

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


def md5_file(p, chunk=32 * 2**20):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def sha256_file(p, chunk=32 * 2**20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def snap_one(tag, p):
    if not p.exists(): return dict(kind='missing')
    if tag in SNAP:
        files = {str(f.relative_to(p)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
                 for f in sorted(p.rglob('*')) if f.is_file() and not f.is_symlink()}
        return dict(kind='snapshot', n_files=len(files), files=files)
    if p.is_dir():
        m = {str(f.relative_to(p)): md5_file(f) for f in sorted(p.rglob('*'))
             if f.is_file() and not f.is_symlink()}
        h = hashlib.md5()
        for k in sorted(m):
            h.update(k.encode()); h.update(m[k].encode())
        return dict(kind='tree', n_files=len(m), files_md5=h.hexdigest(), md5=m)
    return dict(kind='file', md5=md5_file(p))


def verify_sha256sums(ck):
    lines = [l for l in (Path(ck) / 'SHA256SUMS').read_text().splitlines() if l.strip()]
    bad = []; ver = 0
    for ln in lines:
        h, name = ln.split(None, 1)
        p = Path(ck) / name.strip()
        if not p.exists() or sha256_file(p) != h:
            bad.append(name)
        else:
            ver += 1
    return dict(entries=len(lines), verified=ver, bad=bad, ok=bool(not bad and ver == len(lines)))


def main():
    t0 = time.time()
    out = C.RES / 'step4_protected168.jsonl'; out.unlink(missing_ok=True)
    base = json.load(open(BASE))
    base163 = json.loads(BASE163.read_text().splitlines()[0])
    all_ok = True
    # exp162 locked checkpoints metadata + sha256sums
    ckpt_ok = True; ckpts = {}
    for tier in base163.get('locked_tiers', {}):
        ck = ROOT / 'exp_opt/exp_opt162/work/ckpt' / f'welq_nemochonk_95b_{tier}bpw'
        b = base163['locked_tiers'][tier]
        if not ck.exists():
            rec = dict(tier=tier, ok=False, error='missing'); ckpts[tier] = rec
            C.append(out, dict(kind='exp162_ckpt168', **rec)); ckpt_ok = False; continue
        names = ('welq_config.json', 'SHA256SUMS', 'config.json', 'generation_config.json',
                 'tokenizer.json', 'tekken.json', 'tokenizer_config.json', 'chat_template.jinja',
                 'configuration_nemochonk.py')
        mh = {}
        for fn in names:
            p = ck / fn
            if p.exists():
                mh[fn] = dict(bytes=int(p.stat().st_size), sha256=sha256_file(p))
        files = sorted(f for f in ck.iterdir() if f.is_file())
        bytes_now = sum(int(f.stat().st_size) for f in files)
        v = verify_sha256sums(ck)
        ok = bool(mh == b['metadata_hashes'] and len(files) == b['file_count'] and
                  bytes_now == b['disk_bytes'] and v['ok'] and
                  v['entries'] == b['sha256sums_entries'])
        rec = dict(tier=tier, ok=bool(ok), metadata_match=bool(mh == b['metadata_hashes']),
                   file_count=len(files), bytes_now=bytes_now, sha256sums=v)
        ckpts[tier] = rec
        C.append(out, dict(kind='exp162_ckpt168', **rec)); ckpt_ok &= ok
        print('[protected168] exp162 ckpt', tier, 'PASS' if ok else 'FAIL',
              f"{v['verified']}/{v['entries']}", flush=True)
    # exp153 DFlash model
    dfl_p = DFL / 'model_int8.safetensors'
    dfl_md5 = md5_file(dfl_p) if dfl_p.exists() else ''
    dfl_ok = bool(dfl_p.exists() and dfl_md5 == DFL_MD5)
    C.append(out, dict(kind='protected168_extra', tag='exp153_dflash2_int8',
                       unchanged=bool(dfl_ok), md5=dfl_md5))
    all_ok &= dfl_ok
    # baseline151
    n = 0
    for tag, b in base.items():
        n += 1
        if tag == 'dspine2_welq_int8':
            now = sha256_file(DSP) if DSP.exists() else ''
            ok = bool(now == b['sha256'] == DSP_SHA)
            rec = dict(kind='protected168', tag=tag, unchanged=ok, sha256=now)
        else:
            now = snap_one(tag, PROTECTED[tag]); ok = bool(now == b)
            rec = dict(kind='protected168', tag=tag, unchanged=bool(ok),
                       kind_asset=b.get('kind'), n_files=now.get('n_files'),
                       md5=now.get('files_md5', now.get('md5')))
        all_ok &= ok
        C.append(out, rec)
        print('[protected168]', tag, 'unchanged' if ok else 'CHANGED!', flush=True)
    all_ok &= ckpt_ok
    C.append(out, dict(kind='protected168_summary', n_assets=n, dflash_ok=bool(dfl_ok),
                       exp162_ckpt_ok=bool(ckpt_ok), pass_all=bool(all_ok),
                       wall_s=round(time.time() - t0, 1)))
    print('[protected168] SUMMARY', 'PASS' if all_ok else 'FAIL',
          round(time.time() - t0, 1), flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
