"""exp139 Step 0: lock Nemotron-Cascade-3-30B-A3B geometry + exact Honkware 3.0bpw byte ceilings."""
from __future__ import annotations
import os, sys, json, time, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import common139 as C


def main():
    out = C.RES / 'step0_meta139.jsonl'
    if out.exists():
        out.unlink()
    cfg = C.config_dict()
    pat = cfg['hybrid_override_pattern']
    lt = C.layer_types()
    assert len(pat) == cfg['num_hidden_layers'] == 52
    counts = collections.Counter(lt)
    assert counts == {'mamba': 23, 'moe': 23, 'attention': 6}, counts
    # geometry
    hid = cfg['hidden_size']; inter = cfg['moe_intermediate_size']
    shared = cfg['moe_shared_expert_intermediate_size']; vocab = cfg['vocab_size']
    mh = cfg['mamba_num_heads']; md = cfg['mamba_head_dim']; ss = cfg['ssm_state_size']
    ng = cfg['n_groups']; dconv = cfg['conv_kernel']
    assert hid == 2688 == 21 * 128
    assert inter == 1856 == 29 * 64
    assert shared == 3712 == 29 * 128
    assert vocab == 131072 == 1024 * 128
    assert mh * md == 4096
    conv_dim = mh * md + 2 * ng * ss  # 6144
    in_proj_out = mh * md + conv_dim + mh  # 10304 = 10240 + 64 dt
    assert conv_dim == 6144 and in_proj_out == 10304
    assert in_proj_out - mh == 10240 == 80 * 128
    # BF16 total params + matrix parameter counts
    hdr = C.bf16_shapes()
    total_bytes = sum(int(v['bytes']) for v in hdr.values())
    assert total_bytes == 63_155_886_464
    coeff = dict(embeddings=1, lm_head=1)
    matrix_params = {
        'mamba_in_proj_qrow': 23 * 10240 * 2688,
        'mamba_in_proj_dt_exact': 23 * 64 * 2688,
        'mamba_out_proj': 23 * 2688 * 4096,
        'attn_q': 6 * 4096 * 2688,
        'attn_k': 6 * 256 * 2688,
        'attn_v': 6 * 256 * 2688,
        'attn_o': 6 * 2688 * 4096,
        'shared_up': 23 * 3712 * 2688,
        'shared_down': 23 * 2688 * 3712,
        'routed_up_padded': 23 * 128 * 1920 * 2688,
        'routed_down_padded': 23 * 128 * 2688 * 1920,
        'routed_up_active': 23 * 128 * 1856 * 2688,
        'routed_down_active': 23 * 128 * 2688 * 1856,
        'lm_head': vocab * hid,
    }
    hc = C.honk_ceilings('honk')
    sc = C.honk_ceilings('honksc')
    # fixed exact in layers (same as Honkware): norms + Mamba A_log/D/conv/dt_bias/mixer.norm + routers
    fixed_layers = (52 * 2688 * 2 + 23 * (128 + 128 + 6144 * 2 + 6144 * 2 * 2 // 2 + 128 + 4096 * 2)
                    + 23 * (128 * 2688 * 2 + 128 * 4))
    # explicit: conv weight 6144*4*2=49152, bias 12288, A/D/dt 3*128, mixer.norm 8192, layer norm 5376
    fixed_layers = 52 * 5376 + 23 * (128 * 3 + 12288 + 49152 + 8192) + 23 * (688128 + 512)
    assert fixed_layers == 17_728_640, fixed_layers
    dt_rows_bytes = 23 * 64 * 2688 * 2
    our_matrix_budget = hc['text_layers'] - fixed_layers - dt_rows_bytes
    rec = dict(
        kind='meta139', bf16_repo=C.BF16_REPO, honk_repo=C.HONK_REPO, honksc_repo=C.HONKSC_REPO,
        n_layers=52, counts=dict(counts), pattern=pat,
        mamba_layer_ids=[i for i, x in enumerate(lt) if x == 'mamba'],
        moe_layer_ids=[i for i, x in enumerate(lt) if x == 'moe'],
        attn_layer_ids=[i for i, x in enumerate(lt) if x == 'attention'],
        hidden_size=hid, moe_intermediate_size=inter, moe_intermediate_padded=1920,
        moe_shared_intermediate_size=shared, n_routed_experts=cfg['n_routed_experts'],
        num_experts_per_tok=cfg['num_experts_per_tok'],
        routed_scaling_factor=cfg['routed_scaling_factor'], norm_topk_prob=cfg['norm_topk_prob'],
        n_group=cfg['n_group'], topk_group=cfg['topk_group'], n_shared=cfg['n_shared_experts'],
        vocab_size=vocab, mamba_num_heads=mh, mamba_head_dim=md, ssm_state_size=ss,
        n_groups=ng, conv_kernel=dconv, conv_dim=conv_dim, in_proj_out=in_proj_out,
        mamba_dt_rows_exact=mh, chunk_size=cfg['chunk_size'],
        attn_heads=cfg['num_attention_heads'], attn_kv_heads=cfg['num_key_value_heads'],
        attn_head_dim=cfg['head_dim'], rope_theta=cfg['rope_theta'],
        max_position_embeddings=cfg['max_position_embeddings'],
        bf16_total_params_approx=int(round(total_bytes / 2)),
        bf16_total_bytes=total_bytes,
        matrix_params=matrix_params,
        geometry_col128=dict(hidden=hid, hidden_tiles=hid // 128,
                             shared=shared, shared_tiles=shared // 128,
                             moe_active=inter, moe_padded=1920, moe_tiles_padded=1920 // 128,
                             in_proj_qrows=10240, in_proj_qrows_tiles=10240 // 128,
                             mamba_out=2688, attn_q=4096, attn_kv=256, attn_o_in=4096),
        honk_ceilings=hc, honksc_ceilings=sc,
        fixed_layers_exact_bytes=fixed_layers, dt_rows_exact_bytes=dt_rows_bytes,
        our_matrix_budget_bytes=our_matrix_budget,
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
        disk_free_gib=C.disk_free_gib(),
        timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'),
    )
    C.append(out, rec, quiet=True)
    print(json.dumps({k: rec[k] for k in ('n_layers', 'counts', 'honk_ceilings', 'honksc_ceilings',
                                          'our_matrix_budget_bytes', 'fixed_layers_exact_bytes')}, indent=2))
    print('STEP0 META139 DONE', flush=True)


if __name__ == '__main__':
    main()
