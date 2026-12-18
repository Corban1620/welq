"""One-off repo layout cleanup: move stray root exp_opt114..exp_opt128 folders
into exp_opt/ and update path constants in their scripts (+ welq/quant/codec.py
default build dir) so they resolve the same files from the new location.
Does not touch results JSONL, README files (root README is rewritten separately),
work directories, or protected assets."""
from __future__ import annotations
import os, re, sys
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
IDS = list(range(114, 129))
DEST = ROOT / 'exp_opt'
assert DEST.is_dir()


def move_dirs():
    moved = []
    for i in IDS:
        src = ROOT / f'exp_opt{i}'
        dst = DEST / f'exp_opt{i}'
        if src.exists() and not dst.exists():
            os.rename(src, dst)
            moved.append((src.name, str(dst.relative_to(ROOT))))
        elif src.exists() and dst.exists():
            raise RuntimeError(f'both source and destination exist: {src} {dst}')
    print('moved', len(moved), moved)


def patch_files():
    pat_path = re.compile(r'(?<!exp_opt/)exp_opt(' + '|'.join(map(str, IDS)) + r')/')
    pat_join = re.compile(r'(/\s*)([\'\"])exp_opt(' + '|'.join(map(str, IDS)) + r')\2')
    files = []
    for i in IDS:
        d = DEST / f'exp_opt{i}'
        for p in d.rglob('*.py'):
            if '/work/' in str(p.relative_to(ROOT)):
                continue
            files.append(p)
        for p in d.rglob('*.sh'):
            if '/work/' in str(p.relative_to(ROOT)):
                continue
            files.append(p)
    changed = 0
    for p in files:
        s = p.read_text(errors='ignore')
        old = s
        s = pat_path.sub(lambda m: f'exp_opt/exp_opt{m.group(1)}/', s)
        s = pat_join.sub(lambda m: f'{m.group(1)}{m.group(2)}exp_opt/exp_opt{m.group(3)}{m.group(2)}', s)
        if p.suffix == '.py':
            # Files under exp_opt/exp_optNNN/... are now one directory deeper.
            # Shift the exact parents[k] depth that used to point at repo root.
            old_distance = len(p.relative_to(ROOT).parts) - 2  # old parent depth below repo root (new parts minus exp_opt)
            for m in list(re.finditer(r'Path\(__file__\)(?:\.resolve\(\))?\.parents\[(\d+)\]', s)):
                d = int(m.group(1))
                if d == old_distance:
                    s = s.replace(m.group(0), m.group(0).replace(f'parents[{d}]', f'parents[{d+1}]'))
        if s != old:
            p.write_text(s)
            changed += 1
    wc = ROOT / 'welq/quant/codec.py'
    s = wc.read_text()
    old = s
    s = s.replace("ROOT/'exp_opt/exp_opt114'/'work'/'extbuild_viterbi'",
                  "ROOT/'exp_opt'/'exp_opt/exp_opt114'/'work'/'extbuild_viterbi'")
    if s != old:
        wc.write_text(s)
        print('patched welq/quant/codec.py')
    print('patched files', changed, '/', len(files))
    leftovers = []
    for p in files:
        s = p.read_text(errors='ignore')
        for m in re.finditer(r'(?<!exp_opt/)exp_opt(1(?:1[4-9]|2[0-8]))(?![0-9_])', s):
            pre = s[max(0, m.start() - 8):m.start()]
            if pre.endswith('exp_opt/'):
                continue
            a = max(0, m.start() - 28); b = min(len(s), m.end() + 28)
            leftovers.append((str(p.relative_to(ROOT)), s[a:b].replace('\n', ' ')))
    print('remaining non-path-like standalone references:', len(leftovers))
    for x in leftovers[:20]:
        print('  ', x)


if __name__ == '__main__':
    move_dirs()
    patch_files()
    print('ROOT_ENTRIES', sorted(p.name for p in ROOT.iterdir()))
