"""exp145 source/runtime purity, allocator, stream-bound and touched-HIP audit."""
from __future__ import annotations
import os, sys, ast, json, subprocess, importlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT)]
RES = ROOT / 'exp_opt/exp_opt145/results'; RES.mkdir(parents=True, exist_ok=True)
EXP = ROOT / 'exp_opt/exp_opt145'
def append(path, rec):
    import json
    with open(path, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')

FORB = 'exp' + '_opt'
XSEG = 'expandable' + '_segments'


def sys_path_attr(node):
    return isinstance(node, ast.Attribute) and node.attr == 'path' and isinstance(node.value, ast.Name) and node.value.id == 'sys'


def main():
    out = RES / 'step8_source_audit145.jsonl'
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
                if sys_path_attr(n):
                    bad_syspath.append(f'{p.relative_to(ROOT)}:{getattr(n, "lineno", "?")}')
    for ext in ('*.py', '*.cpp', '*.hip', '*.cu', '*.h'):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            if XSEG in p.read_text(): xseg.append(str(p.relative_to(ROOT)))
    script_x = [p.name for p in sorted((EXP / 'scripts').glob('*.py')) if XSEG in p.read_text()]
    # touched/new kernels from git diff vs HEAD + untracked
    changed = subprocess.run(['git', 'diff', '--name-only', '--', 'welq/kernels'], cwd=str(ROOT),
                             capture_output=True, text=True).stdout.splitlines()
    untracked = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'welq/kernels'],
                               cwd=str(ROOT), capture_output=True, text=True).stdout.splitlines()
    touched = sorted(set([x for x in changed if x.strip()] + [x for x in untracked if x.strip()]))
    # GPU_MAX_HW_QUEUES must never be set to 16 in new scripts/env helpers
    hwq = []
    for p in [EXP / 'scripts' / 'common145.py'] + sorted((EXP / 'scripts').glob('step*.py')):
        if p.name == Path(__file__).name: continue
        if 'GPU_MAX_HW_QUEUES' in p.read_text(): hwq.append(p.name)
    # allocator env: run_env explicitly clears expandable and sets MALLOC_ARENA_MAX=1
    env_ok = ('MALLOC_ARENA_MAX' in (EXP / 'scripts' / 'common145.py').read_text()
              and "PYTORCH_CUDA_ALLOC_CONF'] = ''" in (EXP / 'scripts' / 'common145.py').read_text())
    # runtime import cleanliness + protected production modules compile
    import py_compile
    mods = ['welq.engine.dspine2_packed', 'welq.engine.dspine2_config', 'welq.engine.dspine2_kernels',
            'welq.engine.dspine2_tail', 'welq.engine.qwen4_dspine2', 'welq.engine.qwen4_dspine2_spec',
            'welq.engine.qwen4_kv_tiered', 'welq.engine.qwen4_verify', 'welq.engine.qwen4_engine',
            'welq.cli', 'welq.server']
    compile_ok = True; bad_compile = []
    for f in sorted((ROOT / 'welq').rglob('*.py')):
        if f.name in ('qwen4_engine.py', 'qwen4_prefill.py', 'qwen4_verify.py', 'qwen4_dspine2.py',
                      'qwen4_dspine2_spec.py', 'qwen4_kv_tiered.py', 'dspine2_packed.py',
                      'dspine2_config.py', 'dspine2_kernels.py', 'dspine2_tail.py', 'cli.py', 'server.py'):
            try: py_compile.compile(str(f), doraise=True)
            except Exception as e:
                compile_ok = False; bad_compile.append(f'{f.name}:{e}')
    for m in mods:
        importlib.import_module(m)
    exp_loaded = [m for m in sys.modules if FORB in m]
    # stream creation: only engine side_stream allowed; new dspine/tiered modules must not create streams
    stream_mods = []
    for name in ('qwen4_dspine2.py', 'qwen4_dspine2_spec.py', 'qwen4_kv_tiered.py', 'dspine2_packed.py'):
        txt = (ROOT / 'welq/engine' / name).read_text()
        if 'torch.cuda.Stream' in txt or 'cuda.Stream' in txt or 'hipStreamCreate' in txt:
            stream_mods.append(name)
    hip_sources = sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'welq/kernels').glob('*.hip'))
    rec = dict(kind='source_audit145', n_py=n_py, forbidden_imports=bad_imports,
               sys_path_patches=bad_syspath, xseg_files=sorted(set(xseg + script_x)),
               zero_forbidden=bool(not bad_imports), zero_syspath=bool(not bad_syspath),
               zero_xseg=bool(not (xseg or script_x)), gpu_max_hw_queues_files=hwq,
               allocator_env_ok=bool(env_ok), compile_ok=bool(compile_ok), compile_errors=bad_compile,
               exp_runtime_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
               touched_kernels=touched, new_module_streams=stream_mods,
               stream_bound_ok=bool(not stream_mods),
               pass_all=bool(not bad_imports and not bad_syspath and not (xseg or script_x)
                             and not hwq and env_ok and compile_ok and not exp_loaded
                             and not stream_mods))
    append(out, rec)
    print('[source_audit145]', 'PASS' if rec['pass_all'] else 'FAIL',
          'py', n_py, 'kernels', touched, 'stream_mods', stream_mods, flush=True)
    if not rec['pass_all']: raise SystemExit(1)


if __name__ == '__main__':
    main()
