"""exp159 final deliverable/audit status aggregator."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt159/scripts')]
import common159 as C


def first(name, kind=None):
    r = C.rows(C.RES / name)
    if kind is not None: r = [x for x in r if x.get('kind') == kind]
    return r[-1] if r else None


def main():
    out = C.RES / 'step4_status159.jsonl'
    if out.exists(): out.unlink()
    present = {t: bool(C.CKPT[t].exists() and
                       len(list(C.CKPT[t].glob('layer_*.safetensors'))) == 40) for t in C.TIERS}
    integ = {r['tier']: r for r in C.rows(C.RES / 'step1_integrity159.jsonl')
             if r.get('kind') == 'integrity_summary159'}
    cmp_rec = first('step3_compare159.jsonl', 'compare159') or {}
    par = {r['tier']: r for r in C.rows(C.RES / 'step4_parity159.jsonl')
           if r.get('kind') == 'parity_summary159'}
    dpar = {r['tier']: r for r in C.rows(C.RES / 'step4_dflash159.jsonl')
            if r.get('kind') == 'dflash_parity_summary159'}
    bench = {r['tier']: r for r in C.rows(C.RES / 'step4_bench159.jsonl')
             if r.get('kind') == 'bench_summary159'}
    niah = [r for r in C.rows(C.RES / 'step4_niah159.jsonl') if r.get('kind') == 'niah159']
    server = [r for r in C.rows(C.RES / 'step4_server159.jsonl') if r.get('kind') == 'server159']
    ka = first('step4_kernel_audit159.jsonl', 'resource_global_summary159') or {}
    pyt = first('step4_pytest159.jsonl', 'pytest159') or {}
    prot = first('step4_protected159.jsonl', 'protected_summary159') or {}
    sa = first('step4_source_audit159.jsonl', 'source_audit159') or {}
    free = C.disk_free_gib()
    rec = dict(kind='status159', tiers_present=present, tiers_built=int(sum(present.values())),
               integrity={t: dict(bytes=integ[t]['total_text_bytes'], ceiling=integ[t]['text_ceiling'],
                                  slack=integ[t]['text_slack'], expert_pairs=integ[t]['expert_pairs'])
                          for t in integ},
               quality_pass=bool(cmp_rec.get('quality_pass', False)),
               gate_300_beats_both=bool(cmp_rec.get('gate_300_beats_both', False)),
               gate_250_beats_sc260=bool(cmp_rec.get('gate_250_beats_sc260', False)),
               gate_ladder=bool(cmp_rec.get('gate_ladder', False)),
               parity={t: dict(status=par.get(t, {}).get('status'), matches=par.get(t, {}).get('matches'),
                               total=par.get(t, {}).get('total_tokens'), min_cos=par.get(t, {}).get('min_cos'))
                       for t in C.TIERS},
               dflash_parity={t: dict(status=dpar.get(t, {}).get('status'), matches=dpar.get(t, {}).get('matches'),
                                      total=dpar.get(t, {}).get('total')) for t in C.TIERS},
               bench={t: {k: bench[t].get(k) for k in ('k0', 'k0_min', 'prefill2k_tok_s',
                                                       'peak_reserved_gib', 'rss_gib')} for t in bench},
               niah={r['tier']: r.get('status') for r in niah},
               server={r['tier']: r.get('status') for r in server},
               hip_functions=int(ka.get('n_functions', 0)), hip_ok=bool(ka.get('zero_spills_priv', False)),
               pytest_passed=int(pyt.get('passed', 0)), pytest_failed=int(pyt.get('failed', -1)),
               pytest_skipped=int(pyt.get('skipped', -1)), pytest_ok=bool(pyt.get('pass_all', False)),
               protected_tags=int(prot.get('tags', 0)), protected_ok=bool(prot.get('all_unchanged', False)),
               source_audit_ok=bool(sa.get('pass_all', False)),
               disk_free_gib=free, disk_ok=bool(free >= 280.0))
    C.append(out, rec)
    print('STATUS159', json.dumps({k: rec[k] for k in ('tiers_built','quality_pass','hip_functions',
          'pytest_passed','protected_tags','disk_free_gib')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
