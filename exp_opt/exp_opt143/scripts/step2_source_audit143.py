"""exp143 source/runtime purity + disk/forbidden-import audit."""
from __future__ import annotations
import os, sys, ast, json, re, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt143/scripts')]
import common143 as C


def main():
    out = C.RES / 'step2_source_audit143.jsonl'
    if out.exists():
        out.unlink()
    FORB = 'exp' + '_opt'
    XSEG = 'expandable' + '_segments'
    bad = []; xseg = []; n_files = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            n_files += 1
            txt = p.read_text()
            tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mods = [n.module]
                for m in mods:
                    if FORB in m:
                        bad.append(f'{p.relative_to(ROOT)}:{m}')
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                            and n.func.attr == 'path'):
                        bad.append(f'{p.relative_to(ROOT)}:sys.path')
            if FORB in txt and p.parent.name == 'offload':
                bad.append(f'{p.relative_to(ROOT)}:literal')
            if XSEG in txt:
                xseg.append(str(p.relative_to(ROOT)))
    # source files (.hip/.cpp) under welq must also not set expandable allocator flags
    for ext in ('*.hip', '*.cpp', '*.cu'):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            if XSEG in p.read_text():
                xseg.append(str(p.relative_to(ROOT)))
    # verify scripts in exp143 don't contain forbidden env flag string
    scripts = sorted(C.SCRIPTS.glob('*.py'))
    sbad = []
    for p in scripts:
        txt = p.read_text()
        if XSEG + ':True' in txt:
            sbad.append(p.name)
    prot = []
    pp = C.RES / 'step2_protected_md5_143.jsonl'
    if pp.exists():
        rows = [json.loads(l) for l in open(pp) if l.strip()]
        ok = all(r.get('unchanged') for r in rows if 'unchanged' in r) and any('unchanged' in r for r in rows)
        prot.append(dict(file=str(pp.relative_to(ROOT)), unchanged=bool(ok), n=len(rows)))
    df = C.disk_free_gib()
    rec = dict(kind='source_audit143', n_files=n_files, n_scripts=len(scripts),
               forbidden_details=bad, forbidden_imports_or_syspath=len(bad),
               xseg_literal_files=xseg,
               zero_xseg_flags=bool(len(xseg) == 0 and not sbad),
               script_guard_missing=sbad,
               zero_forbidden=bool(not bad),
               disk_free_gib=df,
               disk_free_over_75gib=bool(df >= 75.0),
               protected_prior=prot,
               pass_all=bool(not bad and not xseg and not sbad))
    C.append(out, rec)
    print('SOURCE AUDIT143', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
