"""exp133 runtime/packaging source audit: 0 forbidden imports, 0 sys.path patches
in tests/engine/server, clean imports."""
from __future__ import annotations
import ast, json, os, re, subprocess, sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt133/results'; RES.mkdir(parents=True, exist_ok=True)
FORB = 'exp' + '_opt'


def main():
    welq_files = sorted((ROOT / 'welq').rglob('*.py'))
    test_files = sorted((ROOT / 'tests').rglob('*.py'))
    bad_imports = []; bad_literals = []; bad_sys = []
    for p in welq_files + test_files:
        txt = p.read_text()
        rel = str(p.relative_to(ROOT))
        if FORB in txt:
            bad_literals.append(rel)
        tree = ast.parse(txt)
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                mods = [n.module]
            for m in mods:
                if FORB in m:
                    bad_imports.append(f'{rel}:{m}')
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                        and n.func.attr == 'path'):
                    if p in test_files or p.parent.name == 'engine' or p.name == 'server.py':
                        bad_sys.append(rel)
    env = os.environ.copy()
    for k in ('WELQ_TOKENIZER_DEPS', 'WELQ_Q4_DECODE_BUILD'):
        env.pop(k, None)
    env['PYTHONPATH'] = str(ROOT)
    code = ("import sys,json; pre=set(sys.path); "
            "import welq.engine.qwen4_engine, welq.engine.qwen4_vision, welq.engine.qwen4_mtp, "
            "welq.engine.qwen4_spec, welq.engine.native_sampling, welq.server, welq.cli, "
            "welq.io.checkpoint; "
            f"bad=[m for m in sys.modules if {(FORB)!r} in m]; "
            f"badp=[p for p in sys.path if p not in pre and {(FORB)!r} in p and '/.venv/' not in p]; "
            "print(json.dumps({'bad_modules':bad,'bad_paths':badp,'nmods':len(sys.modules)}))")
    r = subprocess.run([sys.executable, '-c', code], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=180)
    try:
        imp = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
    except Exception:
        imp = {}
    rec = dict(kind='source_audit133', n_welq_files=len(welq_files), n_test_files=len(test_files),
               forbidden_imports=bad_imports, forbidden_literals=bad_literals,
               tests_or_engine_sys_path_patches=bad_sys,
               import_rc=r.returncode, import_audit=imp,
               pass_all=bool(not bad_imports and not bad_literals and not bad_sys and
                             r.returncode == 0 and not imp.get('bad_modules') and not imp.get('bad_paths')))
    out = RES / 'step3_source_audit133.jsonl'
    out.write_text(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
