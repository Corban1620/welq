"""exp165 source/runtime purity, allocator, .pt scan, disk >=280 GiB, clean imports."""
from __future__ import annotations
import os, sys, ast, re, json, importlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import common165 as C


def main():
    out = C.RES / 'step4_source_audit165.jsonl'
    if out.exists(): out.unlink()
    FORB = 'exp' + '_opt'; XSEG = 'expandable' + '_segments'
    bad = []; n_files = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            n_files += 1
            txt = p.read_text(errors='ignore'); tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if FORB in m: bad.append(f'{p.relative_to(ROOT)}:{m}')
                if isinstance(n, ast.Call):
                    f = n.func
                    if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute)
                            and isinstance(f.value.value, ast.Name) and f.value.value.id == 'sys'
                            and f.value.attr == 'path'):
                        bad.append(f'{p.relative_to(ROOT)}:sys.path.{f.attr}')
                if isinstance(n, ast.Assign):
                    for tg in n.targets:
                        if (isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Attribute)
                                and isinstance(tg.value.value, ast.Name) and tg.value.value.id == 'sys'
                                and tg.value.attr == 'path'):
                            bad.append(f'{p.relative_to(ROOT)}:sys.path[]')
    scripts = sorted(C.SCRIPTS.glob('*.py')); sbad = []; expbad = []
    for p in scripts:
        txt = p.read_text(errors='ignore')
        if XSEG in txt: expbad.append(p.name)
        if "PYTORCH_CUDA_ALLOC_CONF=''" not in txt and "PYTORCH_CUDA_ALLOC_CONF'] = ''" not in txt:
            sbad.append(p.name)
    xseg = []
    for ext in ('*.py', '*.cpp', '*.hip', '*.h'):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            if XSEG in p.read_text(errors='ignore'): xseg.append(str(p.relative_to(ROOT)))
    pt_files = []
    for root in (C.EXP, C.WORK, ROOT / 'welq'):
        if root.exists():
            for pat in ('*.pt', '*.pth'):
                pt_files.extend(str(p.relative_to(ROOT)) for p in root.rglob(pat) if p.is_file())
    ck = (ROOT / 'welq/io/checkpoint.py').read_text(errors='ignore')
    try:
        sl = ck[ck.index('def load_struct_safetensors'):ck.index('def tensor_map')]
    except Exception:
        sl = ck
    safe_tl = bool(re.search(r'torch\.load\s*\(', sl))
    free = C.disk_free_gib()
    mods = ['welq.engine.muse_engine', 'welq.engine.muse_dflash2', 'welq.engine.muse_spec',
            'welq.engine.muse_cli', 'welq.engine.muse_server', 'welq.engine.lookup',
            'welq.cli', 'welq.server']
    imp_ok = True; imp_err = []
    for m in mods:
        try: importlib.import_module(m)
        except Exception as e:
            imp_ok = False; imp_err.append(f'{m}:{type(e).__name__}:{e}')
    exp_loaded = [m for m in sys.modules if FORB in m]
    rec = dict(kind='source_audit165', n_files=n_files, n_scripts=len(scripts),
               forbidden_details=bad[:20], forbidden_imports_or_syspath=len(bad),
               script_guard_missing=sbad, zero_forbidden=bool(not bad),
               zero_xseg=bool(not xseg and not expbad),
               safe_loader_zero_torch_load=bool(not safe_tl),
               pt_files=pt_files[:20], zero_pt_files=bool(not pt_files),
               import_ok=imp_ok, import_errors=imp_err,
               exp_runtime_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
               malloc_arena_max=os.environ.get('MALLOC_ARENA_MAX'),
               disk_free_gib=free, disk_free_over_280gib=bool(free >= 280.0),
               pass_all=bool(not bad and not sbad and not expbad and not xseg and not safe_tl
                             and imp_ok and not exp_loaded and not pt_files and free >= 280.0))
    C.append(out, rec)
    print('[source_audit165]', 'PASS' if rec['pass_all'] else 'FAIL',
          'py', n_files, 'scripts', len(scripts), 'forbidden', len(bad), 'pt', len(pt_files),
          'free', free, flush=True)
    if not rec['pass_all']: raise SystemExit(1)


if __name__ == '__main__':
    main()
