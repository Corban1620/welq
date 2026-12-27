"""exp156 Step 4 status aggregator: honest deliverable presence and audit gates."""
from __future__ import annotations
import os, sys, json, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt156/scripts')]
import common156 as C


def rows(name):
    return C.rows(C.RES / name)


def main():
    out = C.RES / 'step4_status156.jsonl'; out.unlink(missing_ok=True)
    tier_dirs = {
        '2.50': C.WORK / 'ckpt' / 'welq_nemochonk_95b_2.50bpw',
        '2.80': C.WORK / 'ckpt' / 'welq_nemochonk_95b_2.80bpw',
        '3.00': C.WORK / 'ckpt' / 'welq_nemochonk_95b_3.00bpw',
    }
    present = {t: bool(p.exists() and len(list(p.glob('layer_*.safetensors'))) == 40)
               for t, p in tier_dirs.items()}
    probe = rows('step0_probe156.jsonl')
    rate = [r for r in probe if r.get('kind') == 'engine_rate_support156'][0]
    qt = [r for r in probe if r.get('kind') == 'quant_probe156'][0]
    src = [r for r in probe if r.get('kind') == 'source_probe156'][0]
    ceilings = rows('step0_ceilings156.jsonl')
    lock = [r for r in ceilings if r.get('kind') == 'locked_ceilings156'][0]
    ka = [r for r in rows('step4_kernel_audit156.jsonl')
          if r.get('kind') == 'resource_global_summary156'][0]
    pyt = rows('step4_pytest156.jsonl')[0]
    prot = [r for r in rows('step4_protected156.jsonl')
            if r.get('kind') == 'protected_summary156'][0]
    sa = rows('step4_source_audit156.jsonl')[0]
    src_shards = sorted((C.WORK / 'src_shards').glob('*.safetensors'))
    bf16_deleted = len(src_shards) == 0
    tier_list = []
    for t in C.TIERS:
        tier_list.append(dict(tier=t, checkpoint_present=present[t],
                              bit_error_ok=False, repack_ok=False, stage3_ok=False))
    rec = dict(kind='status156', tiers_built=int(sum(present.values())),
               tiers_total=3, tier_status=tier_list,
               ceiling_lock_pass=bool(lock['ceil_250_text_bytes'] < lock['ceil_280_text_bytes'] < lock['ceil_300_text_bytes']),
               ceiling_250=int(lock['ceil_250_text_bytes']),
               ceiling_280=int(lock['ceil_280_text_bytes']),
               ceiling_300=int(lock['ceil_300_text_bytes']),
               source_shards_remaining=len(src_shards), bf16_source_deleted=bool(bf16_deleted),
               fractional_expert_rates_supported=bool(rate['fractional_supported']),
               missing_expert_rates=[m['bpw'] for m in rate['missing_rates']],
               measured_per_expert_s=float(qt['per_expert_s']),
               extrapolated_hours_3tiers_experts=float(qt['extrapolated_quant_hours_3_tiers_all_experts']),
               exp146_single_tier_wall_s=float(qt['exp146_single_tier_build_wall_s']),
               gates=dict(
                   integrity_format_disk=bool(all(present.values())),
                   quality_dominance=False,
                   live_engine=bool(all(present.values())),
                   parity_64=False,
                   niah_32k=False,
                   hip_zero_spills=bool(ka['zero_spills_priv']),
                   pytest=bool(pyt['pass_all']),
                   protected_assets=bool(prot['all_unchanged']),
                   source_purity=bool(sa['pass_all']),
                   disk_free_ge_280gib=bool(C.disk_free_gib() >= 280.0),
                   bf16_source_deleted=bool(bf16_deleted)),
               status='HONEST_FAIL_UNIMPLEMENTED_BUILD_AND_SHOWDOWN',
               disk_free_gib=C.disk_free_gib(),
               hip_functions=int(ka['n_functions']),
               hip_all_ok=bool(ka['zero_spills_priv']),
               pytest_passed=int(pyt['passed']), pytest_failed=int(pyt['failed']),
               protected_tags=int(prot['tags']),
               source_text_params=int(lock['source_text_params']),
               source_packed_gib=round(src['source_index_total_bytes'] / 2**30, 2))
    C.append(out, rec)
    print('STATUS156', rec['status'], 'tiers_built', rec['tiers_built'],
          'hip', rec['hip_functions'], 'pytest', rec['pytest_passed'],
          'free', rec['disk_free_gib'], flush=True)


if __name__ == '__main__': main()
