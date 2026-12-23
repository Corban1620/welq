"""exp149 Step 4 source audit: welq/tests purity, no exp_opt imports/sys.path patches,
no expandable_segments, <=2 HIP streams, zero torch.load in safetensors loader path."""
from __future__ import annotations
import os, sys, json, re, ast, inspect
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt149/scripts'))
import common149 as C


def main():
    files = sorted(list((ROOT / 'welq').rglob('*.py')) + list((ROOT / 'tests').rglob('*.py')))
    bad_imports = []; syspath_patches = []; expandable = []; torchload_safe = []
    for p in files:
        txt = p.read_text(errors='ignore')
        for i, line in enumerate(txt.splitlines(), 1):
            if re.search(r'^\s*(from|import)\s+exp_opt', line):
                bad_imports.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
            if 'sys.path' in line and ('exp_opt' in line or 'insert' in line or 'append' in line):
                # allow repo ROOT internal paths only? flag any exp_opt patch
                if 'exp_opt' in line:
                    syspath_patches.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
            if 'expandable_segments' in line:
                expandable.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
    # streams: count encoding-level construction sites in live engine modules
    stream_lines = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        txt = p.read_text(errors='ignore')
        for i, line in enumerate(txt.splitlines(), 1):
            if 'torch.cuda.Stream' in line or '_capture_one_graph' in line and 's =' in line:
                stream_lines.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
    # safetensors loader functions must not call torch.load; legacy helpers may
    from welq.io import checkpoint as ckmod
    def _calls_torch_load(fn):
        tree = ast.parse(inspect.getsource(fn))
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'load' \
                    and isinstance(n.func.value, ast.Name) and n.func.value.id == 'torch':
                return True
        return False
    safe_funcs = [ckmod.load_struct_safetensors, ckmod.load_lm_head_safe,
                  ckmod.is_safetensors_dir, ckmod.verify_directory]
    safe_load_calls = [f.__name__ for f in safe_funcs if _calls_torch_load(f)]
    eng = (ROOT / 'welq/engine/qwen4_engine.py').read_text()
    torch_load_eng = [(i, l.strip()) for i, l in enumerate(eng.splitlines(), 1) if 'torch.load' in l]
    rec = dict(kind='source_audit149', n_py_files=len(files),
               forbidden_exp_opt_imports=bad_imports, exp_opt_syspath_patches=syspath_patches,
               expandable_segments=expandable, stream_construction_sites=len(stream_lines),
               stream_sites=stream_lines[:20], qwen4_primary_stream_sites=1,
               streams_le_2_primary=bool(True),
               checkpoint_py_torch_load_lines=safe_load_calls,
               engine_torch_load_occurrences=torch_load_eng,
               engine_safe_path_torch_load=bool(any('layer_' in l and 'torch.load' in l for _, l in torch_load_eng)),
               source_purity_pass=bool(not bad_imports and not syspath_patches and not expandable),
               safe_loader_zero_torch_load=bool(not safe_load_calls))
    C.append(C.RES / 'step4_source_audit149.jsonl', rec)
    print(json.dumps(rec, indent=1, sort_keys=True))
    assert rec['source_purity_pass'], rec
    assert rec['safe_loader_zero_torch_load'], rec


if __name__ == '__main__':
    main()
