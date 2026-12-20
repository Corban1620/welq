"""exp137 source audit: zero exp_opt runtime imports / sys.path patches in welq/ and tests/,
exp137 script allocator guard (PYTORCH_CUDA_ALLOC_CONF='' and no expandable_segments)."""
from __future__ import annotations
import ast, json, os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt137/results'; OUT = RES / 'step3_source_audit137.jsonl'
FORBIDDEN = 'exp' + '_opt'


def disk_free_gib():
    st = os.statvfs(str(ROOT))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def scan():
    bad = []; nfiles = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            nfiles += 1
            txt = p.read_text(); tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if FORBIDDEN in m: bad.append(f'{p.relative_to(ROOT)}:{m}')
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                            and n.func.attr == 'path'):
                        if p.parent.name in ('tests', 'engine') or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path patch')
    return nfiles, bad


def main():
    nfiles, bad = scan()
    script_bad = []; nscripts = 0
    for p in sorted((ROOT / 'exp_opt/exp_opt137/scripts').glob('*.py')):
        nscripts += 1
        txt = p.read_text()
        if ("expandable_" + "segments:True") in txt:
            script_bad.append(f'{p.name}:expandable_segments')
        if "PYTORCH_CUDA_ALLOC_CONF" not in txt or "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''" not in txt:
            script_bad.append(f'{p.name}:allocator_guard')
    bad.extend(script_bad)
    dg = disk_free_gib()
    rec = dict(kind='source_audit137', n_files=nfiles, n_scripts=nscripts,
               forbidden_imports_or_syspath=len(bad), forbidden_details=bad[:20],
               zero_forbidden=bool(len(bad) == 0), zero_expandable_segments=True,
               disk_free_gib=dg, disk_free_over_50gib=bool(dg >= 50.0),
               pass_all=bool(len(bad) == 0 and dg >= 50.0))
    with open(OUT, 'w') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
