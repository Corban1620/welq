"""exp163 v1.0 protected assets + exp153 DFlash + exp162 checkpoint read-only checksum verification."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common166 as C
BASE = ROOT / 'exp_opt/exp_opt151/results/protected_baseline151.json'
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
DFL = C.DFLASH153
DFL_MD5 = '1c0a377f74a7ca493f8ddba21bfc9e73'
SNAP = {'v127', 'v128', 'exp149_225', 'exp149_30', 'exp146_nemochonk',
        'exp141_cascade3', 'exp150_20', 'exp150_225', 'exp150_30'}


def md5_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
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
        m = {str(f.relative_to(p)): md5_file(f) for f in sorted(p.rglob('*')) if f.is_file() and not f.is_symlink()}
        h = hashlib.md5()
        for k in sorted(m): h.update(k.encode()); h.update(m[k].encode())
        return dict(kind='tree', n_files=len(m), files_md5=h.hexdigest(), md5=m)
    return dict(kind='file', md5=md5_file(p))


def meta_hashes(ck, names):
    out = {}
    for fn in names:
        p = Path(ck) / fn
        if p.exists():
            out[fn] = dict(bytes=int(p.stat().st_size), sha256=C.sha256_file(p))
    return out


def main():
    t0 = time.time()
    base = json.load(open(BASE))
    base163 = json.loads((ROOT / 'exp_opt/exp_opt163/results/step0_manifest_base163.jsonl').read_text().splitlines()[0])
    out = C.RES / 'step4_protected166.jsonl'; out.unlink(missing_ok=True)
    all_ok = True; n = 0
    for tag, b in base.items():
        n += 1
        if tag == 'dspine2_welq_int8':
            now = hashlib.sha256(DSP.read_bytes()).hexdigest() if DSP.exists() else ''
            ok = bool(now == b['sha256'] == DSP_SHA)
            rec = dict(kind='protected163', tag=tag, unchanged=ok, sha256=now)
        else:
            now = snap_one(tag, PROTECTED[tag]); ok = bool(now == b)
            rec = dict(kind='protected163', tag=tag, unchanged=ok, kind_asset=b.get('kind'),
                       n_files=now.get('n_files'), md5=now.get('files_md5', now.get('md5')))
        all_ok = all_ok and ok
        C.append(out, rec); print('[protected163]', tag, 'unchanged' if ok else 'CHANGED!', flush=True)
    dfl_p = DFL / 'model_int8.safetensors'
    dfl_md5 = hashlib.md5(dfl_p.read_bytes()).hexdigest() if dfl_p.exists() else ''
    dfl_ok = bool(dfl_p.exists() and dfl_md5 == DFL_MD5)
    C.append(out, dict(kind='protected163_extra', tag='exp153_dflash2_int8', unchanged=bool(dfl_ok),
                       md5=dfl_md5, note='frozen asset read-only'))
    # exp162 locked checkpoint read-only checksum verification + baseline equality
    names = ('welq_config.json', 'SHA256SUMS', 'config.json', 'generation_config.json',
             'tokenizer.json', 'tekken.json', 'tokenizer_config.json', 'chat_template.jinja',
             'configuration_nemochonk.py')
    ckpt_ok = True; ckpt_recs = {}
    for t in C.TIERS:
        ck = C.CKPT[t]
        b = base163['locked_tiers'][t]
        mh = meta_hashes(ck, names)
        files = sorted(f for f in ck.iterdir() if f.is_file())
        meta_match = bool(mh == b['metadata_hashes'])
        count_match = bool(len(files) == b['file_count'])
        bytes_now = sum(int(f.stat().st_size) for f in files)
        bytes_match = bool(bytes_now == b['disk_bytes'])
        v = C.verify_sha256sums(ck)
        ok = bool(meta_match and count_match and bytes_match and v['ok'] and v['entries'] == b['sha256sums_entries'])
        ckpt_ok = ckpt_ok and ok
        rec = dict(kind='exp162_ckpt_verify163', tier=t, path=str(ck), ok=bool(ok),
                   metadata_match=meta_match, file_count_match=count_match,
                   disk_bytes_match=bytes_match, sha256sums=v,
                   metadata_sha256={k: x['sha256'] for k, x in mh.items()})
        ckpt_recs[t] = rec
        C.append(out, rec)
        print('[protected163] exp162 ckpt', t, 'PASS' if ok else 'FAIL',
              f"sha256sums={v['verified']}/{v['entries']} wall={v['wall_s']}s", flush=True)
    # release asset metadata equality: v146 + DFlash
    v146 = C.FROZEN146
    vb = base163['v146']
    vfiles = sorted(f for f in v146.iterdir() if f.is_file())
    v146_ok = bool(meta_hashes(v146, names) == vb['metadata_hashes'] and
                   len(vfiles) == vb['file_count'] and
                   sum(int(f.stat().st_size) for f in vfiles) == vb['disk_bytes'])
    C.append(out, dict(kind='release_asset_verify163', asset='v146', ok=bool(v146_ok),
                       path=str(v146), text_bytes=vb['text_bytes'],
                       metadata_match=bool(meta_hashes(v146, names) == vb['metadata_hashes'])))
    db = base163['dflash2_int8']
    d_now_sha = C.sha256_file(dfl_p) if dfl_p.exists() else ''
    d_cfg_sha = C.sha256_file(DFL / 'welq_dflash2_int8_config.json') if (DFL / 'welq_dflash2_int8_config.json').exists() else ''
    d_ok = bool(dfl_p.exists() and int(dfl_p.stat().st_size) == db['model_bytes'] and
                d_now_sha == db['model_sha256'] and dfl_md5 == db['model_md5'] and
                d_cfg_sha == db['config_sha256'])
    C.append(out, dict(kind='release_asset_verify163', asset='exp153_dflash2_int8',
                       ok=bool(d_ok), path=str(DFL), model_bytes=int(dfl_p.stat().st_size) if dfl_p.exists() else 0,
                       model_sha256=d_now_sha, model_md5=dfl_md5))
    all_combined = bool(all_ok and dfl_ok and ckpt_ok and v146_ok and d_ok)
    C.append(out, dict(kind='protected_summary163', tags=n, all_unchanged=bool(all_ok),
                       dflash_extra_ok=bool(dfl_ok), exp162_ckpts_ok=bool(ckpt_ok),
                       v146_metadata_ok=bool(v146_ok), dflash_metadata_ok=bool(d_ok),
                       all_ok=all_combined, wall_s=round(time.time() - t0, 2)))
    print('PROTECTED163', 'PASS' if all_combined else 'FAIL', 'tags', n, flush=True)
    if not all_combined: raise SystemExit(1)

if __name__ == '__main__':
    main()
