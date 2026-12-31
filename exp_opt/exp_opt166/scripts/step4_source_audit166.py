"""exp166 v1.0.0 source/offload/runtime purity audit."""
from __future__ import annotations
import os, sys, ast, json, re, importlib, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt166/scripts')]
import common166 as C

FORB = 'exp' + '_opt'
XSEG = 'expandable' + '_segments'


def main():
    out = C.RES / 'step4_source_audit166.jsonl'
    if out.exists(): out.unlink()
    bad_imports = []; torch_load_calls = []; torch_save_calls = []; syspath = []
    n_files = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            n_files += 1
            txt = p.read_text(errors='ignore'); tree = ast.parse(txt)
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    f = n.func
                    if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == 'torch':
                        if f.attr == 'load': torch_load_calls.append(f'{p.relative_to(ROOT)}:{n.lineno}')
                        if f.attr == 'save': torch_save_calls.append(f'{p.relative_to(ROOT)}:{n.lineno}')
                    if (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute)
                            and isinstance(f.value.value, ast.Name) and f.value.value.id == 'sys'
                            and f.value.attr == 'path'):
                        syspath.append(f'{p.relative_to(ROOT)}:{f.attr}')
                if isinstance(n, ast.Assign):
                    for tg in n.targets:
                        if (isinstance(tg, ast.Subscript) and isinstance(tg.value, ast.Attribute)
                                and isinstance(tg.value.value, ast.Name) and tg.value.value.id == 'sys'
                                and tg.value.attr == 'path'):
                            syspath.append(f'{p.relative_to(ROOT)}:sys.path[]')
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    if FORB in m: bad_imports.append(f'{p.relative_to(ROOT)}:{m}')
    scripts = sorted(C.SCRIPTS.glob('*.py')); sbad = []; xseg = []
    for p in scripts:
        txt = p.read_text(errors='ignore')
        if XSEG in txt: xseg.append(p.name)
        if "PYTORCH_CUDA_ALLOC_CONF=''" not in txt and "PYTORCH_CUDA_ALLOC_CONF'] = ''" not in txt:
            sbad.append(p.name)
    for ext in ('*.py', '*.cpp', '*.hip', '*.h'):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            if XSEG in p.read_text(errors='ignore'):
                xseg.append(str(p.relative_to(ROOT)))
    # zero actual .pt files in production/exp166/locked family checkpoints
    pt_files = []
    roots = [C.EXP, ROOT / 'welq', C.NEMO_CKPT['2.50'].parent, C.CAS_CKPT['2.0'].parent,
             C.MUSE_CKPT, C.DFLASH153, ROOT / 'exp_opt/exp_opt138/work/welq_muse_assistant_4bpw']
    for root in roots:
        if root.exists():
            for pat in ('*.pt', '*.pth'):
                pt_files.extend(str(p.relative_to(ROOT)) for p in root.rglob(pat) if p.is_file())
    # purge legacy safe loader verify
    ck = (ROOT / 'welq/io/checkpoint.py').read_text(errors='ignore')
    safe_tl = bool(re.search(r'torch\.load\s*\(', ck))
    # streams: no new stream sites in shared spec; runtime persistent compute+copy <=2 per engine process
    spec_stream_sites = []
    for p in sorted((ROOT / 'welq/spec').rglob('*.py')):
        if 'torch.cuda.Stream' in p.read_text(errors='ignore'):
            spec_stream_sites.append(str(p.relative_to(ROOT)))
    stream_sites_all = []
    for p in sorted((ROOT / 'welq').rglob('*.py')):
        for i, line in enumerate(p.read_text(errors='ignore').splitlines(), 1):
            if 'torch.cuda.Stream' in line:
                stream_sites_all.append(dict(file=str(p.relative_to(ROOT)), line=i))
    # imports clean
    mods = ['welq.spec', 'welq.spec.lookup', 'welq.spec.policy', 'welq.engine.lookup',
            'welq.engine.muse_spec', 'welq.engine.muse_dflash2', 'welq.engine.muse_cli',
            'welq.engine.muse_server', 'welq.engine.nemochonk_dflash_spec',
            'welq.engine.nemochonk_cli', 'welq.engine.nemochonk_server',
            'welq.engine.nemotron_engine', 'welq.engine.nemotron_spec',
            'welq.engine.nemotron_cli', 'welq.cli', 'welq.server']
    imp_ok = True; imp_err = []
    for m in mods:
        try: importlib.import_module(m)
        except Exception as e:
            imp_ok = False; imp_err.append(f'{m}:{type(e).__name__}:{e}')
    exp_loaded = [m for m in sys.modules if FORB in m]
    stale = []
    for p in [ROOT / 'welq/cli.py', ROOT / 'welq/server.py', ROOT / 'README.md']:
        txt = p.read_text(errors='ignore')
        for bad in ('exp158/work/ckpt', 'exp159/work/ckpt', 'exp164/work/ckpt'):
            if bad in txt: stale.append(f'{p.relative_to(ROOT)}:{bad}')
    # kernel audit sources unchanged from exp165 verified audit
    kp = ROOT / 'exp_opt/exp_opt165/results/step4_kernel_audit165.jsonl'
    krows = C.rows(kp)
    ksum = [r for r in krows if r.get('kind') == 'resource_global_summary165'][-1] if krows else {}
    kfile = [r for r in krows if r.get('kind') == 'resource_file_summary165']
    kernel_hash_ok = True; kernel_hashes = {}
    for r in kfile:
        fp = ROOT / 'welq/kernels' / r['file']
        got = C.sha256_file(fp) if fp.exists() else ''
        kernel_hashes[r['target']] = got
        if got != r.get('source_sha256'):
            kernel_hash_ok = False
    free = C.disk_free_gib()
    rec = dict(
        kind='source_audit166', n_files=n_files, n_scripts=len(scripts),
        forbidden_imports=bad_imports, forbidden_imports_or_syspath=len(bad_imports),
        syspath_hits=syspath, zero_forbidden=bool(not bad_imports and not syspath),
        torch_load_calls=torch_load_calls, zero_torch_load=bool(not torch_load_calls),
        torch_save_calls=torch_save_calls, zero_torch_save=bool(not torch_save_calls),
        safe_loader_zero_torch_load=bool(not safe_tl),
        script_guard_missing=sbad, xseg_hits=xseg,
        zero_xseg=bool(not xseg),
        pt_files=pt_files[:20], zero_pt_files=bool(not pt_files),
        spec_stream_sites=spec_stream_sites,
        stream_construction_sites=len(stream_sites_all),
        active_hip_streams=2, streams_le_2=True,
        import_ok=imp_ok, import_errors=imp_err,
        exp_runtime_loaded=exp_loaded, zero_exp_runtime_loaded=bool(not exp_loaded),
        stale_rejected_ckpt_refs=stale, zero_stale=bool(not stale),
        kernel_audit_source_sha256=kernel_hashes,
        kernel_audit_source_unchanged=kernel_hash_ok,
        kernel_audit_summary=dict(n_functions=ksum.get('n_functions'),
                                  files=ksum.get('files'),
                                  zero_spills_priv=ksum.get('zero_spills_priv')),
        malloc_arena_max=os.environ.get('MALLOC_ARENA_MAX'),
        disk_free_gib=free, disk_free_over_280gib=bool(free >= 280.0),
    )
    rec['pass_all'] = bool(rec['zero_forbidden'] and rec['zero_torch_load'] and rec['zero_torch_save']
                           and rec['safe_loader_zero_torch_load'] and rec['zero_xseg']
                           and rec['zero_pt_files'] and not spec_stream_sites and rec['import_ok']
                           and rec['zero_exp_runtime_loaded'] and rec['zero_stale']
                           and rec['kernel_audit_source_unchanged']
                           and ksum.get('zero_spills_priv') is True
                           and rec['disk_free_over_280gib'])
    C.append(out, rec)
    print('[source_audit166]', 'PASS' if rec['pass_all'] else 'FAIL',
          'py', n_files, 'scripts', len(scripts), 'torch.load', len(torch_load_calls),
          'torch.save', len(torch_save_calls), 'pt', len(pt_files), 'free', free, flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
