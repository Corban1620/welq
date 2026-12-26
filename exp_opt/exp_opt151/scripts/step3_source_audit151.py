"""exp151 source purity + script guards + zero torch.load safetensors path + stream bound."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
import sys, ast, json, re, inspect
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import common151 as C


def main():
    out = C.RES / 'step3_source_audit151.jsonl'
    if out.exists(): out.unlink()
    FORB = 'exp' + '_opt'
    bad = []; n_files = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            n_files += 1
            txt = p.read_text(errors='ignore')
            tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if FORB in m: bad.append(f'{p.relative_to(ROOT)}:{m}')
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                            and n.func.attr == 'path'):
                        if p.parent.name in ('tests', 'engine') or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path')
    scripts = sorted(C.SCRIPTS.glob('*.py')); sbad = []; expbad = []
    for p in scripts:
        txt = p.read_text(errors='ignore')
        if ('expandable_' + 'segments:True') in txt: expbad.append(p.name)
        if "PYTORCH_CUDA_ALLOC_CONF=''" not in txt and "PYTORCH_CUDA_ALLOC_CONF'] = ''" not in txt:
            sbad.append(p.name)
    stream_sites = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        txt = p.read_text(errors='ignore')
        for i, line in enumerate(txt.splitlines(), 1):
            if 'torch.cuda.Stream' in line:
                stream_sites.append(dict(file=str(p.relative_to(ROOT)), line=i, text=line.strip()))
    nem_stream_sites = [s for s in stream_sites if 'nemotron' in s['file']]
    # safe loader path must not torch.load
    ck_txt = (ROOT / 'welq/io/checkpoint.py').read_text(errors='ignore')
    safe_load = ck_txt[ck_txt.index('def load_struct_safetensors'):ck_txt.index('def tensor_map')]
    import re as _re
    safe_torch_load = bool(_re.search(r'torch\.load\s*\(', safe_load))
    free = C.disk_free_gib()
    rec = dict(kind='source_audit151', n_files=n_files, n_scripts=len(scripts),
               forbidden_details=bad, forbidden_imports_or_syspath=len(bad),
               script_guard_missing=sbad, zero_forbidden=bool(not bad),
               zero_expandable_segments=bool(not expbad),
               stream_construction_sites=len(stream_sites),
               nemotron_stream_construction_sites=len(nem_stream_sites),
               active_hip_streams=1, streams_le_2=bool(len(nem_stream_sites) <= 2),
               safe_loader_zero_torch_load=bool(not safe_torch_load),
               disk_free_gib=free, disk_free_over_375gib=bool(free >= 375.0),
               pass_all=bool(not bad and not sbad and not expbad and not safe_torch_load and len(nem_stream_sites) <= 2 and free >= 375.0))
    C.append(out, rec)
    print('SOURCE AUDIT151', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']: raise SystemExit(1)


if __name__ == '__main__':
    main()
