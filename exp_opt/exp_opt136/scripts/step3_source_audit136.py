"""exp136 Step 3: source audit (0 exp_opt runtime imports / sys.path patches in welq/ and
tests/, pure-BF16 prefill path check) + disk-free gate."""
from __future__ import annotations
import ast, json, os
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt136/results'; OUT = RES / 'step3_source_audit136.jsonl'
FORBIDDEN = 'exp' + '_opt'


def scan():
    bad = []
    nfiles = 0
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            nfiles += 1
            txt = p.read_text(); tree = ast.parse(txt)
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
                        if p.parent.name in ('tests', 'engine') or p.name == 'server.py':
                            bad.append(f'{p.relative_to(ROOT)}:sys.path patch')
            for i, line in enumerate(txt.splitlines(), 1):
                code = line.split('#', 1)[0]
                if FORBIDDEN in code and p.is_relative_to(ROOT / 'welq'):
                    bad.append(f'{p.relative_to(ROOT)}:{i}:literal')
    return nfiles, bad


def disk_free_gib():
    st = os.statvfs(str(ROOT))
    return round(st.f_bavail * st.f_frsize / 2**30, 4)


def main():
    nfiles, bad = scan()
    src = (ROOT / 'welq/engine/qwen4_prefill.py').read_text()
    # active final path must use BF16 pre-wht/dequant/GEMM kernels; no FP16 activation GEMM.
    fp16_calls = [k for k in ('prefill_gemm_f16_f32', 'prefill_prewht_fp16_scaled',
                              'prefill_gather_scale_fp16_scaled') if k in src]
    # inspect only the main prefill path definitions for half()/to(torch.float16) calls
    tree = ast.parse(src)
    fp16_activation_casts = []
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in (
                'lin_chunk', 'lin_chunk_dm', 'gated_residual', 'gated_residual_into',
                'gdn_chunk', '_gdn_delta_fast', 'qsa_chunk', 'mlp_stage', '_run_low_pairs'):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    is_bad = (n.func.attr == 'half')
                    if n.func.attr == 'to':
                        for a in list(n.args) + [kw.value for kw in n.keywords]:
                            if isinstance(a, ast.Attribute) and a.attr == 'float16':
                                is_bad = True
                    if is_bad:
                        fp16_activation_casts.append(f'{fn.name}:{n.lineno}')
    dg = disk_free_gib()
    pure_bf16 = (len(fp16_calls) == 0 and len(fp16_activation_casts) == 0 and
                 'prefill_hc_rmsnorm_add' in src and '_DENSE_TERMS = 3' in src)
    rec = dict(kind='source_audit136', n_files=nfiles, forbidden_imports_or_syspath=len(bad),
               forbidden_details=bad[:20], zero_forbidden=bool(len(bad) == 0),
               prefill_fp16_kernel_calls=fp16_calls, prefill_fp16_activation_casts=fp16_activation_casts,
               pure_bf16_prefill=bool(pure_bf16),
               disk_free_gib=dg, disk_free_unchanged=bool(3.8 <= dg <= 4.6),
               pass_all=bool(len(bad) == 0 and pure_bf16 and 3.8 <= dg <= 4.6))
    with open(OUT, 'w') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, sort_keys=True), flush=True)
    if not rec['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
