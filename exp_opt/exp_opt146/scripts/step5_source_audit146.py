"""exp146 source/runtime purity, allocator, stream-bound and touched-HIP audit."""
from __future__ import annotations
import os, sys, ast, json, subprocess, importlib, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import common146 as C
FORB = 'exp' + '_opt'
XSEG = 'expandable' + '_segments'


def main():
    out = C.RES / 'step5_source_audit146.jsonl'
    if out.exists(): out.unlink()
    bad_imports = []; bad_syspath = []; xseg = []; n_py = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            n_py += 1
            txt = p.read_text(); tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if FORB in m: bad_imports.append(f'{p.relative_to(ROOT)}:{m}')
                if isinstance(n, ast.Attribute) and n.attr == 'path' and isinstance(n.value, ast.Name) and n.value.id == 'sys':
                    bad_syspath.append(f'{p.relative_to(ROOT)}:{getattr(n, "lineno", "?")}')
    for ext in ('*.py', '*.cpp', '*.hip', '*.h'):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            if XSEG in p.read_text(): xseg.append(str(p.relative_to(ROOT)))
    # new engine modules must not create >2 HIP streams
    stream_mods = []
    creates = 0
    for p in sorted((ROOT / 'welq/engine').glob('nemochonk*.py')):
        txt = p.read_text()
        c = txt.count('torch.cuda.Stream(') + txt.count('hipStreamCreate')
        creates += c
        if c: stream_mods.append((p.name, c))
    # runtime import cleanliness + compile
    py_compile_ok = True; bad_compile = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        try: ast.parse(p.read_text())
        except Exception as e:
            py_compile_ok = False; bad_compile.append(f'{p.name}:{e}')
    mods = ['welq.engine.nemochonk_engine', 'welq.engine.nemochonk_kernels',
            'welq.engine.nemochonk_cli', 'welq.engine.nemochonk_server',
            'welq.models.registry', 'welq.models.nemochonk', 'welq.cli', 'welq.server',
            'welq.quant.nemochonk_packed']
    import_ok = True; bad_import = []
    for m in mods:
        try: importlib.import_module(m)
        except Exception as e:
            import_ok = False; bad_import.append(f'{m}:{type(e).__name__}:{e}')
    exp_loaded = [m for m in sys.modules if FORB in m]
    # touched/new HIP files
    changed = subprocess.run(['git', 'diff', '--name-only', '--', 'welq/kernels'], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    untracked = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'welq/kernels'], cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    touched = sorted(set([x.strip() for x in changed + untracked if x.strip()]))
    rec = dict(kind='source_audit146', n_py=n_py, forbidden_imports=bad_imports,
               sys_path_patches=bad_syspath, xseg_files=sorted(set(xseg)),
               zero_forbidden=bool(not bad_imports), zero_syspath=bool(not bad_syspath),
               zero_xseg=bool(not xseg), compile_ok=py_compile_ok, compile_errors=bad_compile,
               import_ok=import_ok, import_errors=bad_import,
               exp_runtime_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
               stream_creates=creates, stream_mods=stream_mods,
               stream_bound_ok=bool(creates <= 2), touched_kernels=touched,
               pass_all=bool(not bad_imports and not bad_syspath and not xseg and py_compile_ok
                             and import_ok and not exp_loaded and creates <= 2))
    C.append(out, rec)
    print('[source_audit146]', 'PASS' if rec['pass_all'] else 'FAIL', 'py', n_py,
          'streams', creates, stream_mods, 'touched', touched, flush=True)
    if not rec['pass_all']: raise SystemExit(1)


if __name__ == '__main__':
    main()
