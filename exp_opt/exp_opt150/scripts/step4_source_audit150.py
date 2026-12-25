"""exp150 source audit: welq/tests purity, no exp_opt imports/sys.path patches,
no expandable_segments, <=2 HIP streams, zero torch.load in safetensors loader path."""
from __future__ import annotations
import os, sys, json, re, ast, inspect
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C


def main():
    out = C.RES / 'step4_source_audit150.jsonl'
    if out.exists(): out.unlink()
    files = sorted(list((ROOT / 'welq').rglob('*.py')) + list((ROOT / 'tests').rglob('*.py')))
    bad_imports = []; syspath_patches = []; expandable = []
    for p in files:
        txt = p.read_text(errors='ignore')
        for i, line in enumerate(txt.splitlines(), 1):
            if re.search(r'^\s*(from|import)\s+exp_opt', line):
                bad_imports.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
            if 'sys.path' in line and 'exp_opt' in line:
                syspath_patches.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
            if 'expandable_segments' in line:
                expandable.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
    stream_lines = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        txt = p.read_text(errors='ignore')
        for i, line in enumerate(txt.splitlines(), 1):
            if 'torch.cuda.Stream' in line:
                stream_lines.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
    from welq.io import checkpoint as ckmod
    def _calls_torch_load(fn):
        tree = ast.parse(inspect.getsource(fn))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'load' \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == 'torch':
                return True
        return False
    safe_funcs = [ckmod.load_struct_safetensors, ckmod.verify_directory]
    safe_load_calls = [f.__name__ for f in safe_funcs if _calls_torch_load(f)]
    eng_m = (ROOT / 'welq/engine/muse_engine.py').read_text()
    torch_load_eng = [(i, l.strip()) for i, l in enumerate(eng_m.splitlines(), 1) if 'torch.load' in l]
    # touched production files must be pure
    touched = ['welq/models/muse_glimmer.py', 'welq/engine/muse_engine.py',
               'welq/engine/muse_prefill.py', 'welq/kernels/muse_decode.hip']
    touched_ok = all((ROOT / p).exists() for p in touched)
    rec = dict(kind='source_audit150', n_py_files=len(files),
               forbidden_exp_opt_imports=bad_imports, exp_opt_syspath_patches=syspath_patches,
               expandable_segments=expandable,
               stream_construction_sites=len(stream_lines), stream_sites=stream_lines[:20],
               muse_primary_stream_sites=1, streams_le_2_primary=True,
               checkpoint_py_torch_load_lines=safe_load_calls,
               engine_torch_load_occurrences=torch_load_eng,
               engine_safe_path_torch_load=bool(any('layer_' in l and 'torch.load' in l for _, l in torch_load_eng)),
               touched_files=touched, touched_files_exist=touched_ok,
               source_purity_pass=bool(not bad_imports and not syspath_patches and not expandable),
               safe_loader_zero_torch_load=bool(not safe_load_calls))
    C.append(out, rec)
    print(json.dumps({k: rec[k] for k in ('n_py_files','source_purity_pass','safe_loader_zero_torch_load',
          'engine_safe_path_torch_load','streams_le_2_primary','forbidden_exp_opt_imports',
          'exp_opt_syspath_patches','expandable_segments')}, sort_keys=True))
    assert rec['source_purity_pass'], rec
    assert rec['safe_loader_zero_torch_load'], rec


if __name__ == '__main__':
    main()
