"""exp147 source/runtime purity, allocator, stream-bound audit."""
from __future__ import annotations
import os, sys, ast, json, subprocess, importlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt148/scripts'))
import common148 as C
FORB = 'exp' + '_opt'
XSEG = 'expandable' + '_segments'


def main():
    out = C.RES / 'step4_source_audit148.jsonl'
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
    # touched modules new stream creations
    touched_mods = ['welq/engine/qwen4_engine.py', 'welq/engine/qwen4_kv_tiered.py',
                    'welq/engine/qwen4_prefill.py', 'welq/engine/qwen4_verify.py',
                    'welq/engine/qwen4_dspine2.py', 'welq/engine/dspine2_packed.py',
                    'welq/engine/qwen4_dspine2_spec.py', 'welq/engine/nemochonk_engine.py']
    creates = 0; stream_mods = []
    for rel in touched_mods:
        p = ROOT / rel
        if p.exists():
            txt = p.read_text()
            import re as _re
            c = len(_re.findall(r'self\.\w+\s*=\s*torch\.cuda\.Stream\(', txt)) + txt.count('hipStreamCreate')
            if c: stream_mods.append((rel, c)); creates += c
    py_compile_ok = True; bad_compile = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        try: ast.parse(p.read_text())
        except Exception as e:
            py_compile_ok = False; bad_compile.append(f'{p.name}:{e}')
    mods = ['welq.engine.qwen4_engine', 'welq.engine.qwen4_kv_tiered',
            'welq.engine.qwen4_prefill', 'welq.engine.qwen4_verify',
            'welq.engine.qwen4_dspine2', 'welq.engine.dspine2_packed',
            'welq.engine.qwen4_dspine2_spec', 'welq.engine.nemochonk_engine',
            'welq.cli', 'welq.server']
    import_ok = True; bad_import = []
    for m in mods:
        try: importlib.import_module(m)
        except Exception as e:
            import_ok = False; bad_import.append(f'{m}:{type(e).__name__}:{e}')
    exp_loaded = [m for m in sys.modules if FORB in m]
    rec = dict(kind='source_audit148', n_py=n_py, forbidden_imports=bad_imports,
               sys_path_patches=bad_syspath, xseg_files=sorted(set(xseg)),
               zero_forbidden=bool(not bad_imports), zero_syspath=bool(not bad_syspath),
               zero_xseg=bool(not xseg), compile_ok=py_compile_ok, compile_errors=bad_compile,
               import_ok=import_ok, import_errors=bad_import,
               exp_runtime_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
               stream_creates=creates, stream_mods=stream_mods,
               stream_bound_ok=bool(creates <= 2),
               pass_all=bool(not bad_imports and not bad_syspath and not xseg and py_compile_ok
                             and import_ok and not exp_loaded and creates <= 2))
    C.append(out, rec)
    print('[source_audit148]', 'PASS' if rec['pass_all'] else 'FAIL', 'py', n_py,
          'streams', creates, stream_mods, flush=True)
    if not rec['pass_all']: raise SystemExit(1)

if __name__ == '__main__':
    main()
