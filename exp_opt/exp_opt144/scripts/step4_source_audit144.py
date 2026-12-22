"""exp144 source/runtime purity, zero-sys.path, zero-forbidden-import, HIP-untouched audit."""
from __future__ import annotations
import os, sys, ast, json, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import common144 as C


def sys_path_attr(node):
    # returns True for any `sys.path` Attribute node
    return isinstance(node, ast.Attribute) and node.attr == 'path' and isinstance(node.value, ast.Name) and node.value.id == 'sys'


def main():
    out = C.RES / 'step4_source_audit144.jsonl'
    if out.exists(): out.unlink()
    FORB = 'exp' + '_opt'
    XSEG = 'expandable' + '_segments'
    bad_imports = []; bad_syspath = []; xseg = []; n_py = 0; n_welq = 0; n_tests = 0
    for base, label in ((ROOT / 'welq', 'welq'), (ROOT / 'tests', 'tests')):
        for p in sorted(base.rglob('*.py')):
            n_py += 1
            if label == 'welq': n_welq += 1
            else: n_tests += 1
            txt = p.read_text(); tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if FORB in m:
                        bad_imports.append(f'{p.relative_to(ROOT)}:{m}')
                if sys_path_attr(n):
                    bad_syspath.append(f'{p.relative_to(ROOT)}:{getattr(n, "lineno", "?")}')
            if XSEG in txt:
                xseg.append(str(p.relative_to(ROOT)))
    # scan all runtime/hybrid sources for expandable allocator flags
    for ext in ('*.py', '*.cpp', '*.hip', '*.cu', '*.h'):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            if XSEG in p.read_text():
                xseg.append(str(p.relative_to(ROOT)))
    # exp144 scripts must not contain expandable flag literal
    script_x = []
    for p in sorted(C.SCRIPTS.glob('*.py')):
        txt = p.read_text()
        if XSEG in txt:
            script_x.append(p.name)
    # HIP kernel edits since exp143 commit 50cae2d
    r = subprocess.run(['git', 'diff', '--name-only', '50cae2d', '--', 'welq/kernels'],
                       cwd=str(ROOT), capture_output=True, text=True)
    changed_kernels = [x for x in r.stdout.splitlines() if x.strip()]
    untracked_kernels = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'welq/kernels'],
                                       cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    touched_kernels = changed_kernels + [x for x in untracked_kernels if x.strip()]
    # audit touched kernel spills only if any
    kernel_audit = dict(touched=touched_kernels, n_touched=len(touched_kernels),
                        zero_spills_priv=(len(touched_kernels) == 0),
                        note='no HIP kernel edits in exp144' if not touched_kernels else 'see kernel audit')
    # compile check all new quant modules
    import py_compile
    compile_ok = True
    for name in ('config', 'self_cal', 'allocator', 'quantizer', 'scale_tune'):
        try:
            py_compile.compile(str(ROOT / 'welq/quant' / f'{name}.py'), doraise=True)
        except Exception:
            compile_ok = False
    # runtime import cleanliness
    import importlib
    for mod in ('welq.quant.config', 'welq.quant.self_cal', 'welq.quant.allocator',
                'welq.quant.quantizer', 'welq.quant.scale_tune', 'welq.cli'):
        importlib.import_module(mod)
    exp_loaded = [m for m in sys.modules if FORB in m]
    rec = dict(kind='source_audit144', n_py_files=n_py, n_welq=n_welq, n_tests=n_tests,
               forbidden_imports=bad_imports, sys_path_patches=bad_syspath,
               xseg_literal_files=sorted(set(xseg + script_x)),
               zero_forbidden=bool(not bad_imports), zero_syspath=bool(not bad_syspath),
               zero_xseg=bool(not (xseg or script_x)), compile_ok=compile_ok,
               exp_modules_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
               kernel_audit=kernel_audit,
               pass_all=bool(not bad_imports and not bad_syspath and not (xseg or script_x)
                             and compile_ok and not exp_loaded))
    C.append(out, rec)
    print('SOURCE_AUDIT144', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
