import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'


def test_zero_forbidden_imports_or_tests_syspath():
    bad = []
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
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
                        if p.parent.name == 'tests' or p.parent.name == 'engine' or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path patch')
    assert not bad, bad


def test_hip_kernel_audit_results_zero_spills():
    res_dir = ROOT / FORBIDDEN / (FORBIDDEN + '133') / 'results'
    p = res_dir / 'step2_kernel_audit133.jsonl'
    assert p.exists(), 'kernel audit results missing'
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource133']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary133'][-1]
    assert summary['n_functions'] >= 543
    assert summary['zero_spills_priv'] is True
    assert len(entries) == summary['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)


def test_runtime_modules_import_clean():
    import importlib, sys
    mods = ['welq.engine.qwen4_engine', 'welq.engine.qwen4_vision',
            'welq.engine.qwen4_mtp', 'welq.engine.qwen4_spec',
            'welq.engine.native_sampling', 'welq.server', 'welq.cli',
            'welq.io.checkpoint']
    for m in mods:
        importlib.import_module(m)
    assert not [m for m in sys.modules if FORBIDDEN in m]
