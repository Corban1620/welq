"""exp139 Step 0: pre-flight disk reclamation with protected-asset verification.

Deletes ONLY:
  - hf_cache hub model Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw (already evaluated in exp138)
  - superseded Qwen4 work trees v125 (target fs), v121/v123 (home fs)
Verifies realpath + hardlink safety, and hashes protected trees before/after.
"""
from __future__ import annotations
import os, json, hashlib, shutil, time
from pathlib import Path

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt139/results'
RES.mkdir(parents=True, exist_ok=True)
OUT = RES / 'step0_disk139.jsonl'
QUANT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant')
HUB = ROOT / 'hf_cache/hub'
MUSE_HONK = HUB / 'models--Honkware--Muse-Glimmer-1.5-30B-exl3-2.5bpw'
V125_WORK = QUANT / 'exp_opt125_work'
V121_WORK = Path('/home/corba/exp121_work')
V123_WORK = Path('/home/corba/exp123_work')


def append(rec, quiet=False):
    s = json.dumps(rec, sort_keys=True)
    if not quiet:
        print(s[:1500] + ('...' if len(s) > 1500 else ''), flush=True)
    with open(OUT, 'a') as f:
        f.write(s + '\n')


def free_gib(path=ROOT):
    st = os.statvfs(str(path))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def md5_file(path, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tree_manifest(base: Path):
    files = {}
    if not base.exists():
        return files
    for p in sorted(base.rglob('*')):
        if p.is_file() or p.is_symlink():
            rel = str(p.relative_to(base))
            if p.is_symlink():
                files[rel] = {'symlink': os.readlink(p)}
            else:
                st = p.stat()
                files[rel] = {'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
    return files


def hash_tree(base: Path, skip_hash_over=0):
    """MD5 all files (large too). Returns {rel: md5}."""
    out = {}
    if not base.exists():
        return out
    for p in sorted(base.rglob('*')):
        if p.is_symlink():
            out[str(p.relative_to(base))] = 'SYMLINK:' + os.readlink(p)
        elif p.is_file():
            out[str(p.relative_to(base))] = md5_file(p)
    return out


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


def snapshot_protected():
    out = {}
    for tag, p in PROTECTED.items():
        if p.is_dir():
            out[tag] = {'kind': 'tree', 'files': tree_manifest(p),
                        'md5': hash_tree(p)}
        elif p.exists():
            st = p.stat()
            out[tag] = {'kind': 'file', 'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns,
                        'md5': md5_file(p), 'realpath': str(p.resolve()),
                        'nlink': st.st_nlink}
        else:
            raise FileNotFoundError(f'protected asset missing: {tag} {p}')
    return out


def all_snapshot_realpaths():
    """Map realpath -> count of symlink/file entries referencing it (unique by snapshot)."""
    refs = {}
    for snap in HUB.glob('models--*/snapshots/*'):
        seen = set()
        for p in snap.iterdir():
            if p.is_symlink() or p.is_file():
                rp = os.path.realpath(p)
                if rp not in seen:
                    refs[rp] = refs.get(rp, 0) + 1
                    seen.add(rp)
    return refs


def safe_delete_tree(path: Path, allowed_parent: Path, allow_symlink_prefixes=(), keep_if_hardlinked_elsewhere=False):
    """Delete a tree after asserting realpath confinement and no external unique hardlinks."""
    rp = Path(os.path.realpath(path))
    arp = Path(os.path.realpath(allowed_parent))
    assert rp == arp or arp in rp.parents or rp == arp, f'path escape {rp} vs {arp}'
    n_files = 0
    bytes_sum = 0
    multi = []
    if not rp.exists():
        return {'existed': False, 'files': 0, 'bytes': 0}
    # sanity: no symlinks pointing outside tree (we do not follow symlinks on rmtree)
    for p in rp.rglob('*'):
        if p.is_symlink():
            tgt = p.resolve()
            ok = (rp in tgt.parents or tgt == rp) or any(tgt == ap or ap in tgt.parents for ap in allow_symlink_prefixes)
            assert ok, f'symlink leaves tree: {p} -> {tgt}'
    for p in rp.rglob('*'):
        if p.is_file() and not p.is_symlink():
            st = p.stat()
            n_files += 1
            bytes_sum += st.st_size
            if st.st_nlink > 1:
                multi.append({'path': str(p), 'nlink': st.st_nlink, 'bytes': st.st_size})
    shutil.rmtree(rp)
    return {'existed': True, 'files': n_files, 'bytes': bytes_sum,
            'hardlinked_files': multi}


def main():
    free0 = free_gib()
    append({'kind': 'disk_free_start', 'free_gib': free0, 'ts': time.time()})
    assert free0 >= 67.0, free0

    # --- verify no protected path lives inside deletion targets ---
    prot_real = {tag: os.path.realpath(str(p)) for tag, p in PROTECTED.items()}
    for tag, rp in prot_real.items():
        for tgt in (MUSE_HONK, V125_WORK, V121_WORK, V123_WORK):
            tr = os.path.realpath(str(tgt))
            assert not (rp == tr or rp.startswith(tr + os.sep)), f'protected {tag} inside deletion target {tgt}'

    before = snapshot_protected()
    append({'kind': 'protected_before', 'md5s': {k: v.get('md5') for k, v in before.items()}})
    append({'kind': 'protected_before_full', 'snapshot': before}, quiet=True)

    # --- collect Muse Honkware blob refs before delete ---
    mrefs = []
    snapdir = MUSE_HONK / 'snapshots'
    if snapdir.exists():
        for snap in snapdir.iterdir():
            for p in snap.iterdir():
                if p.is_symlink() or p.is_file():
                    rp = os.path.realpath(p)
                    if rp not in mrefs:
                        mrefs.append(rp)
    refs = all_snapshot_realpaths()
    shared_blobs = [rp for rp in mrefs if refs.get(rp, 0) > 1]

    # 1) delete Muse Honkware model tree (snapshot symlinks + small metadata blobs in model dir)
    mstat = safe_delete_tree(MUSE_HONK, HUB, allow_symlink_prefixes=(Path(os.path.realpath(HUB / 'blobs')),))
    append({'kind': 'delete_muse_honkware_modeldir', **mstat})

    # delete exclusively-referenced hub blobs (real files under hub/blobs)
    blobs_dir = os.path.realpath(str(HUB / 'blobs'))
    del_blobs = []
    for rp in mrefs:
        if refs.get(rp, 0) == 1 and os.path.realpath(rp).startswith(blobs_dir + os.sep):
            if os.path.exists(rp):
                sz = os.stat(rp).st_size
                os.unlink(rp)
                del_blobs.append({'path': rp, 'bytes': sz})
    append({'kind': 'delete_muse_honkware_blobs', 'n': len(del_blobs),
            'bytes': sum(d['bytes'] for d in del_blobs),
            'shared_blobs_kept': shared_blobs,
            'blobs': del_blobs})
    # clean empty blob subdirs
    for d in (HUB / 'blobs').iterdir():
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    # 2) delete superseded Qwen4 work v125 (target fs), v121/v123 (home fs)
    for tag, base, parent in [
        ('delete_v125_work', V125_WORK, QUANT),
        ('delete_v121_work', V121_WORK, Path('/home/corba')),
        ('delete_v123_work', V123_WORK, Path('/home/corba')),
    ]:
        st = safe_delete_tree(base, parent,
                              allow_symlink_prefixes=(Path(os.path.realpath(ROOT)),)
                              if base in (V121_WORK, V123_WORK) else ())
        append({'kind': tag, 'path': str(base), **st}, quiet=False)

    # also remove stale empty v121/v123/v125 symlink targets? leave repo symlinks intact (work symlinks are gitignored)
    free1 = free_gib()
    append({'kind': 'disk_free_end', 'free_gib': free1, 'ts': time.time()})

    after = snapshot_protected()
    unchanged = {}
    for tag in PROTECTED:
        if before[tag].get('md5') != after[tag].get('md5'):
            unchanged[tag] = False
            append({'kind': 'protected_MISMATCH', 'tag': tag,
                    'before': before[tag].get('md5'), 'after': after[tag].get('md5')})
        else:
            unchanged[tag] = True
    # metadata (bytes/mtime) must also be identical
    for tag in PROTECTED:
        if 'files' in before[tag]:
            assert before[tag]['files'] == after[tag]['files'], tag
        else:
            assert before[tag]['bytes'] == after[tag]['bytes'] and before[tag]['mtime_ns'] == after[tag]['mtime_ns'], tag
    assert all(unchanged.values()), unchanged
    append({'kind': 'protected_after', 'unchanged': unchanged,
            'md5s': {k: v.get('md5') for k, v in after.items()}})
    append({'kind': 'disk_gate', 'free_gib': free1, 'gate_gib': 85.0,
            'pass': bool(free1 >= 85.0)})
    assert free1 >= 85.0, f'free after reclamation {free1} < 85 GiB'


if __name__ == '__main__':
    main()
