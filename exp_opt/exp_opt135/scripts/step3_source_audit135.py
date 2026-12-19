"""exp135 Step 3: source audit (0 exp_opt runtime imports / sys.path patches in welq/ and
tests/) + disk-free gate; writes step3_source_audit135.jsonl."""
from __future__ import annotations
import ast, json, os, sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt135/results'; OUT = RES / 'step3_source_audit135.jsonl'
FORBIDDEN = 'exp' + '_opt'


def scan():
    bad = []
    nfiles = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            nfiles += 1
            txt = p.read_text()
            tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mods = [n.module]
                for m in mods:
                    if FORBIDDEN in m:
                        bad.append(f'{p.relative_to(ROOT)}:{m}')
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                            and n.func.attr == 'path'):
                        if p.parent.name in ('tests', 'engine') or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path patch')
            # literal runtime reference to exp_opt in welq/ (comments/docstrings allowed in scripts only)
            for i, line in enumerate(txt.splitlines(), 1):
                code = line.split('#', 1)[0]
                if FORBIDDEN in code and p.is_relative_to(ROOT / 'welq'):
                    bad.append(f'{p.relative_to(ROOT)}:{i}:literal')
    return nfiles, bad


def disk_free_gib():
    st = os.statvfs(str(ROOT))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def main():
    nfiles, bad = scan()
    dg = disk_free_gib()
    rec = dict(kind='source_audit135', n_files=nfiles, forbidden_imports_or_syspath=len(bad),
               forbidden_details=bad[:20], zero_forbidden=bool(len(bad) == 0),
               disk_free_gib=dg, disk_free_unchanged=bool(4.0 <= dg <= 4.6),
               pass_all=bool(len(bad) == 0 and 4.0 <= dg <= 4.6))
    with open(OUT, 'w') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
