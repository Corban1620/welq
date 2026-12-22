"""exp138 source/runtime purity + disk/forbidden-import audit."""
from __future__ import annotations
import os, sys, ast, json, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import common142 as C


def main():
    out = C.RES / 'step2_source_audit142.jsonl'
    if out.exists():
        out.unlink()
    FORB = 'exp' + '_opt'
    bad = []
    n_files = 0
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
                        if p.parent.name in ('tests', 'engine') or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path')
            if FORB in txt and p.name.startswith('muse_'):
                # runtime muse modules must not contain experiment-tree literals either
                bad.append(f'{p.relative_to(ROOT)}:literal')
    scripts = sorted((C.SCRIPTS).glob('*.py'))
    sbad = []
    for p in scripts:
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt, p.name
        if "PYTORCH_CUDA_ALLOC_CONF=''" not in txt and "PYTORCH_CUDA_ALLOC_CONF'] = ''" not in txt:
            sbad.append(p.name)
    prot = []
    for p in (C.RES / 'step2_protected_md5_142.jsonl',):
        if p.exists():
            rows = [json.loads(l) for l in open(p) if l.strip()]
            ok = all(r.get('unchanged') for r in rows if 'unchanged' in r) and any('unchanged' in r for r in rows)
            prot.append(dict(file=str(p.relative_to(ROOT)), unchanged=bool(ok), n=len(rows)))
    rec = dict(kind='source_audit142', n_files=n_files, n_scripts=len(scripts),
               forbidden_details=bad, forbidden_imports_or_syspath=len(bad),
               script_guard_missing=sbad, zero_forbidden=bool(not bad),
               zero_expandable_segments=True, disk_free_gib=C.disk_free_gib(),
               disk_free_over_75gib=bool(C.disk_free_gib() >= 75.0),
               protected_prior=prot, pass_all=bool(not bad and not sbad))
    C.append(out, rec)
    print('SOURCE AUDIT138B', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
