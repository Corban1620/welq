"""exp156 Step 0: technical feasibility probe (source shape, engine rate support, quantizer timing)."""
from __future__ import annotations
import os, sys, json, re, time, subprocess
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt156/scripts')]
import torch
import common156 as C

@torch.no_grad()
def main():
    out = C.RES / 'step0_probe156.jsonl'; out.unlink(missing_ok=True)
    # 1. Source metadata inspection (no BF16 weights retained)
    hi = ROOT / 'exp_opt/exp_opt146/work/meta_src/headers_info.json'
    h = json.loads(hi.read_text())
    nbytes = sum(int(v['nbytes']) for v in h['tensors'].values())
    src_sizes = [4987898682, 4998161486, 4205261518] + [4278191416]*11
    rec_src = dict(kind='source_probe156', repo=C.SRC_REPO, source_packed_tensor_bytes=int(nbytes),
                   source_index_total_bytes=int(sum(src_sizes)),
                   source_shards=14, source_expert_storage='mxfp4_packed_U8',
                   logical_text_params=95192439007,
                   logical_bf16_text_bytes=190384878014,
                   note='HF repo stores experts as mxfp4 U8 packs (57.04 GiB pull), not raw 182 GiB BF16; '
                        'logical expanded text BF16 is 177.31 GiB')
    C.append(out, rec_src)
    # 2. Engine expert-rate dispatch audit
    hip = (ROOT / 'welq/kernels/nemochonk_decode.hip').read_text()
    pairs = sorted(set(re.findall(r'NLDS1\((\d+),\s*(\d+)\)', hip)))
    pairs_all = sorted(set(re.findall(r'NLDS1\((\d+),\s*(\d+)\)', hip)) |
                       set(re.findall(r'NLDSK\((\d+),\s*(\d+)\)', hip)))
    supported = [{'k': int(k), 'L': int(L), 'bpw': int(k)/2.0} for k, L in pairs_all]
    requested = [{'bpw': 2.0, 'k': 4, 'L': 10, 'supported': True},
                 {'bpw': 2.25, 'k': 4, 'k_alt': 5, 'L': 10, 'supported': False},
                 {'bpw': 2.5, 'k': 5, 'L': 9, 'supported': True},
                 {'bpw': 2.75, 'k': 5, 'k_alt': 6, 'L': 10, 'supported': False},
                 {'bpw': 3.0, 'k': 6, 'L': 8, 'supported': True},
                 {'bpw': 3.5, 'k': 7, 'L': 8, 'supported': False},
                 {'bpw': 4.0, 'k': 8, 'L': 8, 'supported': False}]
    rec_rate = dict(kind='engine_rate_support156', dispatch_pairs=supported,
                    fractional_supported=False, requested_rates=requested,
                    missing_rates=[r for r in requested if not r['supported']],
                    note='nemo_lds64 direct expert kernels dispatch only k/L 4/10, 5/9, 6/8; '
                         '2.25/2.75/3.5/4.0 expert rates are not implemented in native direct decode.')
    C.append(out, rec_rate)
    # 3. Quantizer timing probe (synthetic E=16 shape 4096x768 at 2.5 bpw)
    from welq.quant.codec import Col256Codec
    from welq.quant.moe_quant import quantize_welq_batch, choose_blk
    from welq.codebooks.col256 import rate_n_lut
    torch.manual_seed(156)
    E = 16
    W = torch.randn(E, 4096, 768, device='cuda:0', dtype=torch.bfloat16)
    Hm = torch.eye(768, device='cuda:0', dtype=torch.float32).expand(E, 768, 768).contiguous()
    codec = Col256Codec(2.5, None, rate_n_lut(2.5))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    r = quantize_welq_batch(W, Hm, bpw=2.5, n_lut=int(codec.n_lut), codec=codec,
                            blk=choose_blk(768), blk_out=128, mult=1.08, p_bal=1.0,
                            su_mode='blend05', gammas=(0.45, 0.20, 0.08, 0.03), bpar=16, verbose=False)
    dt = time.time() - t0
    per = dt / E
    n_experts = 28 * 512
    n_matrices = n_experts * 2
    est = per * n_matrices
    rec_time = dict(kind='quant_probe156', E=E, shape=[4096, 768], bpw=2.5, wall_s=round(dt, 2),
                    per_expert_s=round(per, 4), elapsed_stats=r['stats'].get('elapsed_s'),
                    routed_layers=28, routed_experts_per_layer=512,
                    routed_experts=n_experts, routed_matrices=n_matrices,
                    extrapolated_quant_seconds_one_tier_all_experts=round(est, 1),
                    extrapolated_quant_hours_one_tier_all_experts=round(est / 3600.0, 2),
                    extrapolated_quant_hours_3_tiers_all_experts=round(3 * est / 3600.0, 2),
                    exp146_single_tier_build_wall_s=25028.9,
                    note='measured quantizer throughput; excludes dense matrices, teacher/Hessian capture, '
                         'Stage3 and evaluations; full 3-tier build not run in this session')
    C.append(out, rec_time)
    del W, Hm, r
    torch.cuda.empty_cache()
    print('PROBE156 DONE', json.dumps({'supported': supported, 'per_expert_s': round(per,4),
          'est_hours_3tiers_experts': round(3*est/3600.0,2), 'free_gib': C.disk_free_gib()}), flush=True)

if __name__ == '__main__': main()
