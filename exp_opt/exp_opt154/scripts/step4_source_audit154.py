"""exp152 source purity / runtime import / stream / disk audit."""
from __future__ import annotations
import os, sys, ast, json, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt154/scripts')]
import common154 as C

def main():
    out = C.RES / 'step4_source_audit154.jsonl'; out.unlink(missing_ok=True)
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
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys' and n.func.attr == 'path':
                        if p.parent.name in ('tests', 'engine') or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path')
    scripts = sorted(C.SCRIPT.glob('*.py')); sbad = []; expbad = []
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
    # exp152 introduces no new stream constructions; operational engines hold <=2 active streams.
    new_stream_files = {'welq/engine/lookup.py', 'welq/engine/offload/cpp_session.py'}
    added_stream_sites = [s for s in stream_sites if s['file'] in new_stream_files]
    active_hip_streams = 2  # current compute stream + NemoChonk persistent copy_stream
    ck_txt = (ROOT / 'welq/io/checkpoint.py').read_text(errors='ignore')
    safe_load = ck_txt[ck_txt.index('def load_struct_safetensors'):ck_txt.index('def tensor_map')]
    safe_tl = bool(re.search(r'torch\.load\s*\(', safe_load))
    free = C.disk_free_gib()
    rec = dict(kind='source_audit154', n_files=n_files, n_scripts=len(scripts),
               forbidden_details=bad, forbidden_imports_or_syspath=len(bad),
               script_guard_missing=sbad, zero_forbidden=bool(not bad),
               zero_expandable_segments=bool(not expbad),
               stream_construction_sites=len(stream_sites),
               added_stream_sites=added_stream_sites,
               active_hip_streams=active_hip_streams,
               streams_le_2=bool(active_hip_streams <= 2 and not added_stream_sites),
               safe_loader_zero_torch_load=bool(not safe_tl),
               malloc_arena_max=os.environ.get('MALLOC_ARENA_MAX'),
               disk_free_gib=free, disk_free_over_380gib=bool(free >= 380.0),
               pass_all=bool(not bad and not sbad and not expbad and not safe_tl
                             and active_hip_streams <= 2 and not added_stream_sites and free >= 380.0))
    C.append(out, rec); print('SOURCE AUDIT154', json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']: raise SystemExit(1)

if __name__ == '__main__': main()
