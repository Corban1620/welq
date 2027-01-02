"""exp168 source hygiene audit: zero pickle/load/save, zero exp_opt runtime imports,
<=2 HIP streams, zero expandable_segments, no .pt/.bak in Sage checkpoints."""
from __future__ import annotations
import os, sys, json, ast, re
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C


def main():
    out = C.RES / 'step5_source_audit168.jsonl'
    out.unlink(missing_ok=True)
    new_files = [
        ROOT / 'welq/chat/sage_a15.py',
        ROOT / 'welq/models/sage_a15_stream.py',
        ROOT / 'welq/engine/sage_engine.py',
        ROOT / 'welq/engine/sage_spec.py',
        ROOT / 'welq/engine/sage_cli.py',
        ROOT / 'welq/engine/sage_server.py',
        ROOT / 'welq/engine/sage_vision.py',
        ROOT / 'welq/kernels/sage_decode.hip',
        ROOT / 'tests/test_exp168.py',
    ]
    bad_load = []; bad_exp = []; bad_xseg = []; missing = []
    for f in new_files:
        if not f.exists(): missing.append(str(f.relative_to(ROOT))); continue
        txt = f.read_text(errors='ignore')
        if f.suffix == '.py':
            tree = ast.parse(txt)
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == 'torch' and n.func.attr in ('load','save'):
                    bad_load.append(f'{f.relative_to(ROOT)}:{n.lineno}')
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if m.startswith('exp_opt') or '.exp_opt' in m:
                        bad_exp.append(f'{f.relative_to(ROOT)}:{m}')
        if '/welq/' in str(f) and ('expandable' + '_segments') in txt:
            bad_xseg.append(str(f.relative_to(ROOT)))
    # global production check: no torch.load/torch.save anywhere in welq/
    all_load = []
    for p in sorted((ROOT/'welq').rglob('*.py')):
        txt = p.read_text(errors='ignore')
        if 'torch.load(' in txt or 'torch.save(' in txt:
            all_load.append(str(p.relative_to(ROOT)))
    # streams in sage engine modules
    streams = 0
    for p in sorted((ROOT/'welq/engine').glob('sage_*.py')):
        streams += len(re.findall(r'cuda\.Stream\(', p.read_text()))
    # .pt files in checkpoints and welq
    pt_files = [str(p.relative_to(ROOT)) for p in (ROOT/'welq').rglob('*.pt')]
    bak_files = []
    for tier, d in C.CKPT.items():
        if d.exists():
            pt_files += [str(p.relative_to(ROOT)) for p in d.rglob('*.pt')]
            bak_files += [str(p.relative_to(ROOT)) for p in d.rglob('*.bak')]
    # .pt literals in new python files (outside docs/comments? flag string '.pt')
    pt_literals = []
    for f in new_files:
        if f.suffix == '.py' and f.exists() and "'.pt'" in f.read_text():
            pt_literals.append(str(f.relative_to(ROOT)))
    rec = dict(kind='source_audit168', new_files=len(new_files), missing=missing,
               forbidden_torch_load=bad_load, forbidden_torch_save=all_load,
               forbidden_exp_opt_imports=bad_exp, expandable_segments=bad_xseg,
               sage_hip_streams=streams, pt_files=pt_files, bak_files=bak_files,
               pt_literals=pt_literals,
               zero_pickle=(not all_load and not pt_files and not pt_literals),
               ok=(not missing and not bad_load and not all_load and not bad_exp and
                   not bad_xseg and streams <= 2 and not pt_files and not bak_files and not pt_literals))
    C.append(out, rec)
    print('SOURCE_AUDIT168', json.dumps(rec, sort_keys=True), flush=True)
    assert rec['ok'], rec


if __name__ == '__main__':
    main()
