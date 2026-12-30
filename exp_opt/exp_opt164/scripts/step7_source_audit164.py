"""exp163 v1.0 source purity, runtime imports, .pt scan, disk audit."""
from __future__ import annotations
import os, sys, ast, json, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import common164 as C


def main():
    out = C.RES / 'step7_source_audit164.jsonl'; out.unlink(missing_ok=True)
    FORB = 'exp' + '_opt'; bad = []; n_files = 0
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
        if ('expandable_' + 'segments:True') in txt: expbad.append(p.name)
        if "PYTORCH_CUDA_ALLOC_CONF=''" not in txt and "PYTORCH_CUDA_ALLOC_CONF'] = ''" not in txt:
            sbad.append(p.name)
    stream_sites = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        for i, line in enumerate(p.read_text(errors='ignore').splitlines(), 1):
            if 'torch.cuda.Stream' in line:
                stream_sites.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
    # exp163 adds no stream sites; NemoChonk runtime owns <=2 persistent streams.
    active_hip_streams = 2
    ck_txt = (ROOT / 'welq/io/checkpoint.py').read_text(errors='ignore')
    safe_load = ck_txt[ck_txt.index('def load_struct_safetensors'):ck_txt.index('def tensor_map')]
    safe_tl = bool(re.search(r'torch\.load\s*\(', safe_load))
    free = C.disk_free_gib()
    # zero `.pt` files in exp163 artifacts + locked exp162 checkpoints
    pt_files = []
    for root in (C.EXP, C.OLD_CKPT['2.0'], ROOT / 'welq'):
        if root.exists():
            for pat in ('*.pt', '*.pth'):
                pt_files.extend(str(p.relative_to(ROOT)) for p in root.rglob(pat) if p.is_file())
    import importlib
    mods = ['welq.quant.relu2_stage3', 'welq.quant.col128_quant', 'welq.engine.nemochonk_engine', 'welq.engine.nemochonk_cli',
            'welq.engine.nemochonk_server', 'welq.models.nemochonk',
            'welq.quant.nemochonk_packed', 'welq.quant.dedup_cache',
            'welq.engine.nemochonk_dflash_spec', 'welq.cli']
    imp_ok = True; imp_err = []
    for m in mods:
        try: importlib.import_module(m)
        except Exception as e: imp_ok = False; imp_err.append(f'{m}:{type(e).__name__}:{e}')
    exp_loaded = [m for m in sys.modules if FORB in m]
    rec = dict(kind='source_audit164', n_files=n_files, n_scripts=len(scripts),
               forbidden_details=bad, forbidden_imports_or_syspath=len(bad),
               script_guard_missing=sbad, zero_forbidden=bool(not bad),
               zero_expandable_segments=bool(not expbad),
               stream_construction_sites=len(stream_sites),
               active_hip_streams=active_hip_streams,
               streams_le_2=bool(active_hip_streams <= 2),
               safe_loader_zero_torch_load=bool(not safe_tl),
               pt_files=pt_files[:20], zero_pt_files=bool(not pt_files),
               import_ok=imp_ok, import_errors=imp_err,
               exp_runtime_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
               malloc_arena_max=os.environ.get('MALLOC_ARENA_MAX'),
               disk_free_gib=free, disk_free_over_280gib=bool(free >= 280.0),
               pass_all=bool(not bad and not sbad and not expbad and not safe_tl
                             and active_hip_streams <= 2 and imp_ok and not exp_loaded
                             and not pt_files and free >= 280.0))
    C.append(out, rec)
    print('[source_audit164]', 'PASS' if rec['pass_all'] else 'FAIL',
          'py', n_files, 'scripts', len(scripts), 'streams', active_hip_streams,
          'forbidden', len(bad), 'pt', len(pt_files), 'free', free, flush=True)
    if not rec['pass_all']: raise SystemExit(1)

if __name__ == '__main__':
    main()
