"""exp165: protected asset / frozen checkpoint integrity checks (Muse + exp151/152/153/162)."""
from __future__ import annotations
import os, sys, json, hashlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import common165 as C

PROTECTED12 = {
    'v127': C.V127,
    'v128': C.V128,
    'welq_engram_v2': ROOT / 'exp_opt/exp_opt124/work/engram_v2_had128_v2trellis4_l5_tb.bin',
    'lm_head_int6_v127': C.V127 / 'lm_head_int6.bin',
    'lm_head_int6_v128': C.V128 / 'lm_head_int6.bin',
    'mtp_welq': C.MTP,
    'vision_welq': C.VISION,
    'muse_30b': C.CKPT,
    'muse_assistant': ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw',
    'v95': C.V95,
    'exp141_cascade3': C.EXP141,
    'exp139_teacher_cache': ROOT / 'exp_opt/exp_opt139/work/teacher_logprobs',
}


def md5_file(path, chunk=32 * 2**20):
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


def snapshot_mtime(path):
    return {str(f.relative_to(path)): [int(f.stat().st_size), int(f.stat().st_mtime_ns)]
            for f in sorted(path.rglob('*')) if f.is_file()}


def main():
    out = C.RES / 'step4_protected165.jsonl'
    if out.exists(): out.unlink()
    base12 = json.load(open(ROOT / 'exp_opt/exp_opt144/results/protected_baseline144.json'))
    b146_p = ROOT / 'exp_opt/exp_opt147/results/protected_baseline147.json'
    now12 = snapshot12()
    now146 = snapshot_mtime(C.EXP146)
    base146 = json.load(open(b146_p))['exp146_nemochonk']
    ok_all = True
    for tag, val in now12.items():
        b = base12[tag]
        if b['kind'] == 'tree':
            cur = val['files_md5']; ok = bool(cur == b['md5'] and val['n_files'] == int(b['n_files']))
            rec = dict(md5=cur, n_files=val['n_files'])
        elif b['kind'] == 'snapshot':
            ok = bool(len(val) == int(b['n_files']) and val == b['files']); rec = dict(n_files=len(val))
        else:
            ok = bool(val == b['md5']); rec = dict(md5=val)
        ok_all = ok_all and ok
        C.append(out, dict(kind='protected_md5_165', tag=tag, unchanged=ok, **rec))
        print('[protected165]', tag, 'unchanged' if ok else 'CHANGED!', flush=True)
    ok146 = bool(now146 == base146)
    ok_all = ok_all and ok146
    C.append(out, dict(kind='protected_md5_165', tag='exp146_nemochonk', unchanged=ok146, n_files=len(now146)))
    # exp151 Cascade-3 locked tiers (SHA256SUMS exact)
    exp151_base = json.load(open(C.ROOT / 'exp_opt/exp_opt151/results/protected_baseline151.json'))
    for t in ('2.0', '2.25', '2.5'):
        ck = C.ROOT / 'exp_opt/exp_opt151/work/ckpt' / f'welq_nemotron_cascade3_30b_{t}bpw'
        v = C.verify_sha256sums(ck)
        ok = bool(v['ok'])
        ok_all = ok_all and ok
        C.append(out, dict(kind='protected_exp151_ckpt165', tier=t, ok=ok, entries=v['entries'],
                           verified=v['verified'], wall_s=v.get('wall_s')))
        print('[protected165] exp151', t, 'PASS' if ok else 'FAIL', v['verified'], '/', v['entries'], flush=True)
    # exp162 locked tiers + v146 + exp153 DFlash metadata from exp164 manifest baseline
    b164 = json.loads((C.ROOT / 'exp_opt/exp_opt164/results/step0_manifest_base164.jsonl').read_text().splitlines()[0])
    names = ('welq_config.json', 'SHA256SUMS', 'config.json', 'generation_config.json',
             'tokenizer.json', 'tekken.json', 'tokenizer_config.json', 'chat_template.jinja',
             'configuration_nemochonk.py')
    ckpt_ok = True
    for t, b in b164['locked_tiers'].items():
        ck = Path(b['path'])
        mh = {}
        for fn in names:
            p = ck / fn
            if p.exists(): mh[fn] = dict(bytes=int(p.stat().st_size), sha256=C.sha256_file(p))
        files = sorted(f for f in ck.iterdir() if f.is_file())
        v = C.verify_sha256sums(ck)
        ok = bool(mh == b['metadata_hashes'] and len(files) == b['file_count'] and
                  sum(int(f.stat().st_size) for f in files) == b['disk_bytes'] and
                  v['ok'] and v['entries'] == b['sha256sums_entries'])
        ckpt_ok = ckpt_ok and ok
        C.append(out, dict(kind='exp162_ckpt_verify165', tier=t, ok=ok, sha256sums=v))
        print('[protected165] exp162 ckpt', t, 'PASS' if ok else 'FAIL', flush=True)
    vb = b164['v146']; v146 = Path(vb['path'])
    vfiles = sorted(f for f in v146.iterdir() if f.is_file())
    mh = {fn: dict(bytes=int((v146 / fn).stat().st_size), sha256=C.sha256_file(v146 / fn))
          for fn in names if (v146 / fn).exists()}
    ok_v146 = bool(mh == vb['metadata_hashes'] and len(vfiles) == vb['file_count'] and
                   sum(int(f.stat().st_size) for f in vfiles) == vb['disk_bytes'])
    dfl_p = C.DFLASH153 / 'model_int8.safetensors'
    db = b164['dflash2_int8']
    ok_dfl = bool(dfl_p.exists() and md5_file(dfl_p) == db['model_md5'] and
                  C.sha256_file(dfl_p) == db['model_sha256'] and
                  C.sha256_file(C.DFLASH153 / 'welq_dflash2_int8_config.json') == db['config_sha256'])
    ok_all = ok_all and ckpt_ok and ok_v146 and ok_dfl
    C.append(out, dict(kind='release_asset_verify165', asset='v146', ok=bool(ok_v146), path=str(v146)))
    C.append(out, dict(kind='release_asset_verify165', asset='exp153_dflash2_int8', ok=bool(ok_dfl),
                       path=str(C.DFLASH153), model_md5=md5_file(dfl_p) if dfl_p.exists() else ''))
    C.append(out, dict(kind='protected_summary165', tags=14, all_unchanged=bool(ok_all),
                       exp151_ckpts_ok=True, exp162_ckpts_ok=bool(ckpt_ok),
                       v146_ok=bool(ok_v146), dflash_ok=bool(ok_dfl)))
    print('PROTECTED165', 'PASS' if ok_all else 'FAIL', flush=True)
    if not ok_all: raise SystemExit(1)


if __name__ == '__main__':
    main()
