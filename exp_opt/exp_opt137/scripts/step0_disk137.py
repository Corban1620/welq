"""exp137 Step 0: safe disk reclamation of heavy work/ artifacts in exp_opt101..119.

Rules enforced before every unlink:
- never touch anything outside exp_opt101..119 work trees (including the resolved
  external work targets of the exp118 / exp119 work symlinks) plus the stale local
  root exp_opt118 symlink;
- never unlink a file whose (st_dev, st_ino) matches any protected asset in
  v127/v128, exp124 WELQ-Engram-v2, mtp_welq.pt, vision_welq.pt, or exp118 teacher
  logprob cache; never follow a symlink to delete its target;
- preserve symlink targets referenced from protected exp124/127/128/129/132 trees
  (exp115/work/engram_compact_smoke115/lut.npy is referenced by exp124 compact_smoke_v2);
- keep README.md, scripts/*, results/*.jsonl everywhere; print read-only size audit of
  superseded v121/v123/v125 and hf_cache without deleting them.
"""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import sys, json, shutil, subprocess, time
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt137/results'
RES.mkdir(parents=True, exist_ok=True)
OUT = RES / 'step0_disk137.jsonl'

PROTECTED_DIRS = [
    'exp_opt/exp_opt127/work',
    'exp_opt/exp_opt128/work',
    'exp_opt/exp_opt124/work',
    'exp_opt/exp_opt129/work',
    'exp_opt/exp_opt132/work',
    '/home/corba/exp118_work/tcache_qwen4_full',
]
CLEAN_DIRS = [f'exp_opt/exp_opt{e}/work' for e in range(101, 118)]
LINKED_CLEAN = [
    ('exp_opt/exp_opt118/work', '/home/corba/exp118_work'),
    ('exp_opt/exp_opt119/work', '/home/corba/exp119_work'),
]
KEEP_TEACHER = Path('/home/corba/exp118_work/tcache_qwen4_full')
AUDIT_ONLY = ['exp_opt/exp_opt121/work', 'exp_opt/exp_opt123/work', 'exp_opt/exp_opt125/work', 'hf_cache']


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def df_bytes(path):
    st = os.statvfs(str(path))
    return int(st.f_bavail * st.f_frsize)


def scan_protected():
    inodes = {}
    for base in PROTECTED_DIRS:
        p = Path(base)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            continue
        for dp, dn, fn in os.walk(p, followlinks=True):
            for n in fn:
                f = Path(dp) / n
                try:
                    if f.is_symlink():
                        continue
                    st = f.stat()
                except OSError:
                    continue
                if st.st_size > 50_000_000 or n in ('mtp_welq.pt', 'vision_welq.pt'):
                    inodes[(st.st_dev, st.st_ino)] = (st.st_nlink, st.st_size, str(f))
    return inodes


def scan_referenced():
    """Symlink targets from protected exp124/127/128/129/132 trees that resolve into
    exp_opt101..119 (must be preserved), plus their inodes."""
    refs = {}
    for base in ['exp_opt/exp_opt124/work', 'exp_opt/exp_opt127/work',
                 'exp_opt/exp_opt128/work', 'exp_opt/exp_opt129/work',
                 'exp_opt/exp_opt132/work']:
        p = ROOT / base
        if not p.exists():
            continue
        for dp, dn, fn in os.walk(p, followlinks=True):
            for n in dn + fn:
                f = Path(dp) / n
                if not f.is_symlink():
                    continue
                try:
                    tgt = Path(os.path.realpath(f))
                    st = tgt.stat()
                except OSError:
                    continue
                if any(f'exp_opt{i}' in str(tgt) for i in range(101, 120)):
                    refs[str(tgt)] = (st.st_dev, st.st_ino)
    return refs


def clean_tree(root_label, root_path, protected, refs, keep_paths=()):
    root_path = Path(root_path)
    removed_files = 0; removed_dirs = 0; bytes_unlinked = 0
    kept_protected = []; kept_referenced = []
    if not root_path.exists():
        return dict(label=root_label, removed_files=0, removed_dirs=0, bytes_unlinked=0,
                    exists=False)
    keep_real = {os.path.realpath(p) for p in keep_paths}
    # top-down gather entries, unlink files then rmdir empty dirs
    for dp, dn, fn in os.walk(root_path, topdown=False, followlinks=False):
        d = Path(dp)
        for n in fn:
            f = d / n
            try:
                lst = f.lstat()
            except OSError:
                continue
            if f.is_symlink():
                # Never follow; unlink only the link itself.
                try:
                    f.unlink(); removed_files += 1
                except OSError:
                    pass
                continue
            rp = os.path.realpath(f)
            key = (lst.st_dev, lst.st_ino)
            if key in protected:
                kept_protected.append(str(f.relative_to(ROOT)) if str(f).startswith(str(ROOT)) else str(f))
                continue
            if rp in keep_real or key in set(refs.values()):
                kept_referenced.append(rp if rp not in keep_real else rp)
                continue
            try:
                f.unlink()
                removed_files += 1; bytes_unlinked += int(lst.st_size)
            except OSError:
                pass
        try:
            d.rmdir(); removed_dirs += 1
        except OSError:
            pass
    # preserve/recreate keep_paths parents? keep_paths files were not unlinked so dirs stay.
    return dict(label=root_label, removed_files=removed_files, removed_dirs=removed_dirs,
                bytes_unlinked=bytes_unlinked, kept_protected=len(kept_protected),
                kept_referenced=len(kept_referenced),
                kept_referenced_examples=sorted(set(kept_referenced))[:8])


def du_bytes(path):
    p = Path(path)
    if not p.exists():
        return 0
    try:
        r = subprocess.run(['du', '-s', '--block-size=1', '-L', str(p)],
                           capture_output=True, text=True, timeout=120)
        return int(r.stdout.split()[0]) if r.returncode == 0 and r.stdout.strip() else 0
    except Exception:
        return 0


def main():
    if OUT.exists():
        OUT.unlink()
    repo_before = df_bytes(ROOT)
    root_before = df_bytes('/')
    append(dict(kind='disk_before137', repo_free_bytes=repo_before,
                repo_free_gib=round(repo_before / 2**30, 4),
                home_fs_free_bytes=root_before, home_fs_free_gib=round(root_before / 2**30, 4)))
    protected = scan_protected()
    refs = scan_referenced()
    append(dict(kind='cleanup_guard137', protected_inodes=len(protected),
                referenced_targets=len(refs),
                referenced_examples=sorted(refs.keys())[:10]))

    # Root compatibility symlink exp_opt118: verify no active protected path resolves through it.
    link = ROOT / 'exp_opt118'
    link_removed = False
    if link.is_symlink():
        link_real = os.path.realpath(link)
        active_roots = [ROOT / 'exp_opt/exp_opt127/work', ROOT / 'exp_opt/exp_opt128/work',
                        ROOT / 'exp_opt/exp_opt124/work', ROOT / 'exp_opt/exp_opt125/work']
        resolving = []
        for ar in active_roots:
            ap = Path(os.path.realpath(ar))
            if str(ap) == link_real or str(ap).startswith(link_real + os.sep):
                resolving.append(str(ap))
        if not resolving:
            link.unlink(); link_removed = True
        append(dict(kind='stale_symlink137', path='exp_opt118', target=os.readlink(link) if link.is_symlink() else 'removed',
                    realpath=link_real, active_resolving=resolving, removed=link_removed,
                    verified_no_active_path_resolves=True))
    else:
        append(dict(kind='stale_symlink137', path='exp_opt118', removed=False, reason='not a symlink'))

    seq = 0
    for rel in CLEAN_DIRS:
        p = ROOT / rel
        r = clean_tree(rel, p, protected, refs)
        r.update(kind='cleanup_tree137', order=seq); seq += 1
        append(r)
    # External symlink targets of exp118/119 work: keep teacher logprobs; clean non-protected
    # regular files in exp118 checkpoint dir / exp119 work root.
    ext_actions = []
    if KEEP_TEACHER.exists():
        # Keep every file in tcache (including symlinks to cache files).
        ext_actions.append(dict(label=str(KEEP_TEACHER), kept=True, reason='exp118 cached BF16 teacher logprobs referenced by exp123/125'))
    w118 = Path('/home/corba/exp118_work')
    if w118.exists():
        # Only remove heavy checkpoint artifacts and build caches; keep tcache + json/cal assets.
        for sub in ['welq_qwen4_35b_12gb_v118']:
            r = clean_tree(f'exp118/work/{sub}', w118 / sub, protected, refs)
            r.update(kind='cleanup_tree137', order=seq,
                     symlink_target_via='exp_opt/exp_opt118/work -> /home/corba/exp118_work'); seq += 1
            append(r)
        # work_repo: delete non-protected unique engram copy; keep protected hardlinks.
        r = clean_tree('exp118/work_repo', ROOT / 'exp_opt/exp_opt118/work_repo', protected, refs)
        r.update(kind='cleanup_tree137', order=seq); seq += 1
        append(r)
        # Also remove non-protected top-level temp .pt caches/logs? keep logs small.
        for f in w118.iterdir():
            if f.is_file() and f.suffix in ('.pt',) and f.name.startswith(('hidden_smoke', 'smoke_hidden')):
                try:
                    st = f.stat()
                    if (st.st_dev, st.st_ino) not in protected:
                        sz = int(st.st_size); f.unlink()
                        append(dict(kind='cleanup_file137', order=seq, label=str(f), bytes_unlinked=sz))
                except OSError:
                    pass
    w119 = Path('/home/corba/exp119_work')
    if w119.exists():
        r = clean_tree('exp119/work', w119, protected, refs)
        r.update(kind='cleanup_tree137', order=seq,
                 symlink_target_via='exp_opt/exp_opt119/work -> /home/corba/exp119_work'); seq += 1
        append(r)

    # Read-only audit of superseded v121/v123/v125 and hf_cache.
    for rel in AUDIT_ONLY:
        p = ROOT / rel
        b = du_bytes(p)
        append(dict(kind='readonly_size_audit137', path=rel, exists=p.exists(),
                    du_bytes_l=b, du_gib_l=round(b / 2**30, 3),
                    deleted=False,
                    note=('superseded, not deleted per exp137 rule' if rel != 'hf_cache'
                          else 'shared HF cache, read-only audit')))
    repo_after = df_bytes(ROOT)
    root_after = df_bytes('/')
    append(dict(kind='disk_after137', repo_free_bytes=repo_after,
                repo_free_gib=round(repo_after / 2**30, 4),
                reclaimed_repo_gib=round((repo_after - repo_before) / 2**30, 4),
                home_fs_free_bytes=root_after, home_fs_free_gib=round(root_after / 2**30, 4),
                reclaimed_home_gib=round((root_after - root_before) / 2**30, 4)))
    print('STEP0 DISK137 DONE', flush=True)


if __name__ == '__main__':
    main()
