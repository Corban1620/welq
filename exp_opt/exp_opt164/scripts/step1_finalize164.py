"""exp164 Step 1f: strict zero-pickle safetensors reload/repack/ceilings/config finalizer."""
from __future__ import annotations
import os, sys, json, time, shutil, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import common164 as C
from welq.io.checkpoint import load_struct_safetensors, compare_structs, save_struct_safetensors, _sha256_file
from welq.models.nemotron_h import (NemotronConfig, LAYER_TYPES, N_EXPERTS, HIDDEN, MAMBA_DIM,
                                    SHARED_INTER, MOE_INTER, IN_PROJ_OUT, DT_ROWS, VOCAB, NemotronHFStore)
from welq.codebooks.col128 import words_to_packed_col128, packed_to_words_col128, lane_params
from welq.quant.nemotron_packed import set_layer_meta, decode_welq_col128, decode_int8

SPINE_NAMES = {
    'mamba': ['in_proj_q', 'out_proj'],
    'attention': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
    'moe': ['shared_up', 'shared_down'],
}
ALLOC_KEY = {
    'in_proj_q': 'mamba_in_proj', 'out_proj': 'mamba_out_proj',
    'q_proj': 'attn_q_proj', 'k_proj': 'attn_k_proj', 'v_proj': 'attn_v_proj', 'o_proj': 'attn_o_proj',
    'shared_up': 'shared_up', 'shared_down': 'shared_down',
}


def repack_equal(mat, meta):
    pk = mat['packed'].cpu().numpy().astype(np.uint16)
    M, N = int(meta['M']), int(meta['N'])
    k, k2 = int(meta['k']), int(meta.get('k_alt', 0) or 0)
    nt = M // 128
    words = packed_to_words_col128(pk[None], nt, N, k, k2)
    rp = words_to_packed_col128(words, nt, N, k, k2).reshape(pk.shape)
    return bool(np.array_equal(rp.astype(np.uint16), pk.astype(np.uint16)))


def mat_bytes(obj):
    return int(obj['packed'].numel() * obj['packed'].element_size() +
               obj['su'].numel() * 2 + obj['sv'].numel() * 2 + obj['Delta'].numel() * 4)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--skip-decode-check', action='store_true')
    args = ap.parse_args(); tier = args.tier; ckpt = C.CKPT[tier]
    t0 = time.time(); out = C.RES / f'step1_finalize164_{tier}.jsonl'
    if out.exists(): out.unlink()
    alloc = json.load(open(C.WORK / f'allocation164_{tier}.json'))
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    st = NemotronHFStore(snap)
    emb = st.tensor('backbone.embeddings.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    fnorm_bf = st.tensor('backbone.norm_f.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    st.close_files()
    assert tuple(emb.shape) == (VOCAB, HIDDEN) and tuple(fnorm_bf.shape) == (HIDDEN,)
    dst_nl = ckpt / 'non_layer.safetensors'
    if dst_nl.exists():
        got = load_struct_safetensors(dst_nl)
        assert torch.equal(got['embed_tokens'].view(torch.uint8), emb.view(torch.uint8)), 'embed changed'
        fnorm = got['final_norm'].to('cpu').contiguous()
        assert fnorm.dtype == torch.bfloat16 and tuple(fnorm.shape) == (HIDDEN,)
        del got
    else:
        fnorm = fnorm_bf
        obj_nl = dict(embed_tokens=emb, final_norm=fnorm,
                      meta=dict(vocab=VOCAB, hidden=HIDDEN, embed_bytes=C.EMBED_BYTES,
                                final_norm_bytes=C.FNORM_BYTES))
        tmp = ckpt / '.non_layer.safetensors.tmp'
        save_struct_safetensors(tmp, obj_nl, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, dst_nl)
        got = load_struct_safetensors(dst_nl); assert compare_structs(obj_nl, got)['pass_all']
        del got, obj_nl
    del emb, fnorm_bf
    # lm_head
    head_rec = C.rows(C.EXP151 / 'results/step1_head151.jsonl')[-1]
    assert int(head_rec['tensor_bytes']) == C.HEAD_BYTES == 176_428_292
    src_lm = C.HEAD_FILE; assert src_lm.exists()
    dst_lm = ckpt / 'lm_head_col128_res.safetensors'
    tmp_lm = ckpt / '.lm_head.copy.tmp'
    shutil.copy2(src_lm, tmp_lm)
    os.replace(tmp_lm, dst_lm)
    lm = load_struct_safetensors(dst_lm)
    packed, su, sv, Delta = lm['packed'], lm['su'], lm['sv'], lm['Delta']
    signs, rscale = lm['signs'], lm['rscale']
    assert packed.dtype == torch.uint16 and su.dtype == torch.float16 and sv.dtype == torch.float16
    _sb, _lw = lane_params(6, 0)
    assert tuple(packed.shape) == (VOCAB // 128, HIDDEN // 8, 16, _lw), packed.shape
    assert tuple(su.shape) == (VOCAB,) and tuple(sv.shape) == (HIDDEN,) and Delta.numel() == 1
    assert signs.dtype == torch.uint8 and tuple(signs.shape) == (VOCAB, C.HEAD_RES_COLS // 8)
    assert rscale.dtype == torch.float16 and tuple(rscale.shape) == (VOCAB,)
    lm_bytes = int(packed.numel()*2 + su.numel()*2 + sv.numel()*2 + 4 + signs.numel() + rscale.numel()*2)
    assert lm_bytes == C.HEAD_BYTES, lm_bytes
    meta_lm = dict(M=VOCAB, N=HIDDEN, k=6, k_alt=0, L=8, n_lut=1024, bpw=3.0, blk=128, blk_out=128)
    assert repack_equal(lm, meta_lm), 'lm_head repack mismatch'
    if not args.skip_decode_check:
        Wh = decode_welq_col128(packed, su, sv, Delta, meta_lm, 'cuda:0', str(C.VBUILD), out_dtype=torch.bfloat16)
        assert torch.isfinite(Wh).all(); del Wh
    lm_meta = dict(format='col128_trellis', residual_1bit=True, residual_cols=C.HEAD_RES_COLS,
                   rows=VOCAB, cols=HIDDEN, rate=3.0, k=6, k_alt=0, L=8, n_lut=1024,
                   bpw=3.0, blk=128, blk_out=128, payload_bytes=int(packed.numel()*2),
                   su_bytes=int(su.numel()*2), sv_bytes=int(sv.numel()*2), delta_bytes=4,
                   signs_bytes=int(signs.numel()), rscale_bytes=int(rscale.numel()*2),
                   tensor_bytes=lm_bytes, file=dst_lm.name, effective_bpw=round(3.0 + C.HEAD_RES_COLS/HIDDEN, 6))
    lm2 = load_struct_safetensors(dst_lm); assert compare_structs(lm, lm2)['pass_all']
    del lm, lm2
    total_layers = total_fixed = total_int8 = total_spine_col = total_welq = 0
    n_int8 = n_spine_col = n_welq = repack_checks = 0; rate_counts = {}; rms_max_by_rate = {}
    expert_meta = {}; layer_meta_out = {}
    for L in range(cfg.n_layers):
        bm_path = C.WORK / f'build_meta164_{tier}' / f'layer_{L:02d}.json'; assert bm_path.exists(), bm_path
        bm = json.load(open(bm_path))
        if bm['type'] == 'moe':
            expert_meta[str(L)] = bm['expert_meta']
        layer_meta_out[str(L)] = dict(type=bm['type'], rates=bm['rates'],
                                      spine_formats=bm.get('spine_formats', {}),
                                      file=f'layer_{L:02d}.safetensors')
        p = ckpt / f'layer_{L:02d}.safetensors'; assert p.exists(), p
        ld = load_struct_safetensors(p); typ = LAYER_TYPES[L]; assert typ == bm['type']
        al = alloc['layers'][str(L)]; fixed = ld['fixed']; sp8 = ld.get('int8', {}); spc = ld.get('welq_spine', {})
        fixed_bytes = sum(int(v.numel() * v.element_size()) for v in fixed.values())
        if typ == 'mamba':
            assert fixed_bytes == 419456, fixed_bytes
        elif typ == 'attention':
            assert fixed_bytes == 5376, fixed_bytes
        else:
            assert fixed_bytes == 694016, fixed_bytes
        int8_bytes = 0; spine_col_bytes = 0
        for name in SPINE_NAMES[typ]:
            ak = ALLOC_KEY[name]; a = al[ak]; M, N = int(a['M']), int(a['N'])
            if name in sp8:
                assert a['kind'] == 'int8'
                ent = sp8[name]; qq = ent['q']; sc = ent['scale']
                assert qq.dtype == torch.int8 and tuple(qq.shape) == (M, N)
                assert sc.dtype == torch.float16 and tuple(sc.shape) == (M,)
                nb = int(qq.numel() + sc.numel()*2); assert nb == int(a['bytes']), (L, name, nb, a['bytes'])
                int8_bytes += nb; n_int8 += 1
                if not args.skip_decode_check and L in (0, 1, 51):
                    W = decode_int8(qq, sc, 'cuda:0'); assert torch.isfinite(W).all(); del W
            elif name in spc:
                assert a['kind'] == 'col128'
                ent = spc[name]; pk = ent['packed']; su2 = ent['su']; sv2 = ent['sv']; dl = ent['Delta']
                k = int(ent['k']); k2 = int(ent.get('k_alt', 0) or 0); Lc = int(ent['L'])
                sb, lw = lane_params(k, k2)
                assert pk.dtype == torch.uint16 and tuple(pk.shape) == (M//128, N//8, 16, lw), (L, name, pk.shape)
                assert su2.dtype == torch.float16 and tuple(su2.shape) == (M,)
                assert sv2.dtype == torch.float16 and tuple(sv2.shape) == (N,)
                assert dl.numel() == 1 and float(dl.float().min()) > 0
                assert float(ent['bpw']) == float(a['rate'])
                nb = mat_bytes(ent); assert nb == int(a['bytes']), (L, name, nb, a['bytes'])
                assert repack_equal(ent, dict(M=M, N=N, k=k, k_alt=k2)), (L, name, 'repack')
                repack_checks += 1; spine_col_bytes += nb; n_spine_col += 1
                if not args.skip_decode_check and L in (0, 1, 51):
                    meta = dict(M=M, N=N, k=k, k_alt=k2, L=Lc, n_lut=1024, bpw=float(a['rate']), blk=128, blk_out=128)
                    W = decode_welq_col128(pk, su2, sv2, dl, meta, 'cuda:0', str(C.VBUILD), out_dtype=torch.bfloat16)
                    assert torch.isfinite(W).all(); del W
            else:
                raise AssertionError((tier, L, name, 'missing spine', sorted(sp8), sorted(spc)))
        welq_bytes = 0
        if typ == 'moe':
            assert set(ld['welq'].keys()) == {'expert_up', 'expert_down'}
            for direction, dname in (('up', 'expert_up'), ('down', 'expert_down')):
                for e in range(N_EXPERTS):
                    a = al[f'{direction}.{e}']; em = expert_meta[str(L)][str(e)][direction]
                    rate = float(a['rate']); assert rate in C.EXPERT_RATES, (L, direction, e, rate)
                    assert abs(float(em['rate']) - rate) < 1e-9
                    meta = dict(M=em['M'], N=em['N'], k=em['k'], k_alt=em['k_alt'], L=em['L'],
                                n_lut=1024, bpw=rate, blk=128, blk_out=128, tb_mode=2)
                    mat = ld['welq'][dname][str(e)]
                    assert mat['packed'].dtype == torch.uint16
                    _sb, lw = lane_params(int(em['k']), int(em['k_alt']))
                    assert tuple(mat['packed'].shape) == (int(em['M'])//128, int(em['N'])//8, 16, lw), (L, direction, e)
                    assert tuple(mat['su'].shape) == (int(em['M']),) and tuple(mat['sv'].shape) == (int(em['N']),)
                    nb = mat_bytes(mat); assert nb == int(a['bytes']), (L, direction, e, nb, a['bytes'])
                    assert repack_equal(mat, meta), (L, direction, e, 'repack mismatch')
                    repack_checks += 1; welq_bytes += nb; n_welq += 1
                    rk = f'{rate:g}'; rate_counts[rk] = rate_counts.get(rk, 0) + 1
                    rms = float(em['rms']); rms_max_by_rate[rk] = max(rms_max_by_rate.get(rk, 0.0), rms)
                    assert bool(em['p4a16']) is True
                    if (not args.skip_decode_check) and e in (0, 127) and L in (1, 51):
                        W = decode_welq_col128(mat['packed'], mat['su'], mat['sv'], mat['Delta'], meta,
                                               'cuda:0', str(C.VBUILD), out_dtype=torch.bfloat16)
                        assert torch.isfinite(W).all(), (L, direction, e); del W
        layer_bytes = fixed_bytes + int8_bytes + spine_col_bytes + welq_bytes
        exp_layer = fixed_bytes + sum(int(al[k]['bytes']) for k in al if k in ALLOC_KEY.values() or
                                      k.startswith(('up.', 'down.')))
        assert layer_bytes == exp_layer, (L, layer_bytes, exp_layer)
        total_fixed += fixed_bytes; total_int8 += int8_bytes; total_spine_col += spine_col_bytes; total_welq += welq_bytes
        total_layers += layer_bytes
        C.append(out, dict(kind='reload_layer164', tier=tier, layer=L, type=typ, tensor_bytes=int(layer_bytes),
                           fixed_bytes=int(fixed_bytes), int8_bytes=int(int8_bytes),
                           spine_col_bytes=int(spine_col_bytes), welq_bytes=int(welq_bytes),
                           bit_error_max=0.0, repack_equal=True, n_welq=(N_EXPERTS*2 if typ == 'moe' else 0),
                           file_bytes=int(p.stat().st_size)))
        del ld
        if L % 8 == 7:
            print(f'[finalize164] {tier} reloaded L{L+1}/52 bytes {total_layers}', flush=True)
    assert n_welq == 5888 and n_int8 + n_spine_col == 116, (n_welq, n_int8, n_spine_col)
    assert sum(int(v) for v in rate_counts.values()) == 5888
    # LM head and fixed budget checks
    buckets = C.BUCKETS[tier]
    fixed_all = total_fixed  # 17,728,640 exact
    assert fixed_all == C.FIXED_LAYERS, (fixed_all, C.FIXED_LAYERS)
    total_with_embed_lm = int(total_layers + C.EMBED_BYTES + C.FNORM_BYTES + lm_bytes)
    assert total_with_embed_lm <= buckets['total'], (total_with_embed_lm, buckets['total'])
    assert total_layers <= buckets['text_layers'], (total_layers, buckets['text_layers'])
    slack_text = int(buckets['text_layers'] - total_layers)
    assert 0 <= slack_text <= 2_000_000, slack_text
    assert lm_bytes <= buckets['lm_head']
    # config
    wcfg = dict(kind=f'welq_nemotron_cascade3_30b_{tier}bpw_exp164',
                format='welq_nemotron_cascade3_ultra_v164', model_family='nemotron_h',
                tier=tier, mode='ultra', config=json.load(open(C.META / 'bf16/config.json')),
                layer_types=LAYER_TYPES, layers=int(cfg.n_layers),
                allocation={k: v for k, v in alloc.items() if k != 'layers'},
                layer_meta=layer_meta_out, expert_meta=expert_meta, lm_head=lm_meta,
                non_layer=dict(file='non_layer.safetensors', embed_bytes=C.EMBED_BYTES,
                               final_norm_bytes=C.FNORM_BYTES, embed_dtype='bfloat16'),
                bucket_tensor_bytes=dict(text_layers=int(total_layers), final_norm=C.FNORM_BYTES,
                                         embed_tokens=C.EMBED_BYTES, lm_head=int(lm_bytes),
                                         text_all_excl_vision=int(total_layers + C.EMBED_BYTES + C.FNORM_BYTES + lm_bytes)),
                ceilings=dict(embed_tokens=C.EMBED_BYTES, final_norm=C.FNORM_BYTES,
                              lm_head=C.LM_HEAD_BUCKET, text_layers=int(buckets['text_layers']),
                              total=int(buckets['total'])),
                slack_bytes=dict(text_layers=int(slack_text),
                                 total=int(buckets['total'] - total_with_embed_lm),
                                 max=int(max(slack_text, buckets['total'] - total_with_embed_lm))),
                spine_buckets=dict(int8_matrices=int(n_int8), col128_4_0_matrices=int(n_spine_col),
                                   int8_bytes=int(total_int8), col128_4_0_bytes=int(total_spine_col),
                                   fixed_layer_bytes=int(total_fixed)),
                expert_rates=list(C.EXPERT_RATES), rate_counts=rate_counts,
                bit_error_max=0.0, repack_checks=int(repack_checks + 1), zero_pickle=True,
                zero_sidecars=True, hadamard2d=dict(expert_up=dict(blk=128,blk_out=128), expert_down=dict(blk=128,blk_out=128), spine=dict(blk=128,blk_out=128), lm_head=dict(blk=128,blk_out=128)),
                recipe=dict(block_mode='col128', tb_mode=2, tb_wrap=64, hadamard2d='zero-padding-exact-2D-WHT kernels shipped; surgical ckpts retain exp151 1D-block-128 bitstreams', relu2_stage3_kl_guard=True, kl_weighted_allocation=True,
                    gamma_tag='P4aB16', gammas=list(C.GAMMAS), mult=C.MULT, su_mode='blend05',
                    hseq='0.80*Hq + 0.20*Ht', spine_options=['int8_ldlq_bcd', 'col128_4.0'],
                    expert_rates=list(C.EXPERT_RATES), lm_head_format='col128_3.0_res1_hweighted',
                    calibration='cal_sc_cascade3 zero-leakage 516,096 tokens (87.3% on-policy)',
                    allocator='true-MSE global Lagrangian', stage3=True),
                calibration=json.load(open(C.CAL_MANIFEST)),
                tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
                template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'))
    # stage3 summaries (present after Stage3 runs)
    sc_p = C.RES / f'step3_scales_{tier}.jsonl'; tl_p = C.RES / f'step3_tail_nll164_{tier}.jsonl'
    if sc_p.exists():
        scs = [r for r in C.rows(sc_p) if r.get('kind') == 'block_scale_summary164']
        if scs: wcfg['stage3_scales'] = scs[-1]
    if tl_p.exists():
        tls = [r for r in C.rows(tl_p) if r.get('kind') == 'tail_nll164']
        if tls: wcfg['stage3_tail_nll'] = tls[-1]
    tmp_cfg = ckpt / '.welq_config.tmp'
    tmp_cfg.write_text(json.dumps(wcfg, sort_keys=True))
    os.replace(tmp_cfg, ckpt / 'welq_config.json')
    tok_dst = ckpt / 'tokenizer'
    if tok_dst.exists(): shutil.rmtree(tok_dst)
    tok_dst.mkdir(parents=True)
    for fn in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'special_tokens_map.json',
               'generation_config.json', 'config.json', 'configuration_nemotron_h.py', 'modeling_nemotron_h.py'):
        srcf = C.TOKDIR / fn
        if srcf.exists(): shutil.copy2(srcf, tok_dst / fn)
    lines = []
    for p in sorted(ckpt.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS':
            lines.append(f'{_sha256_file(p)}  {p.relative_to(ckpt)}')
    tmp_sha = ckpt / '.SHA256SUMS.tmp'
    tmp_sha.write_text('\n'.join(lines) + '\n')
    os.replace(tmp_sha, ckpt / 'SHA256SUMS')
    allowed_top = {f'layer_{L:02d}.safetensors' for L in range(cfg.n_layers)} | {
        'non_layer.safetensors', dst_lm.name, 'welq_config.json', 'SHA256SUMS', 'tokenizer'}
    extras = sorted(p.name for p in ckpt.iterdir() if p.name not in allowed_top and not p.name.startswith('.'))
    assert not extras, extras
    assert not [p for p in ckpt.iterdir() if p.name.startswith('.')]
    summ = dict(kind='finalize164', tier=tier, layers=int(cfg.n_layers), expert_matrices=int(n_welq),
                spine_int8_matrices=int(n_int8), spine_col128_matrices=int(n_spine_col),
                fixed_layer_bytes=int(total_fixed), int8_bytes=int(total_int8),
                spine_col_bytes=int(total_spine_col), welq_bytes=int(total_welq),
                repack_checks=int(repack_checks + 1), repack_equal_all=True, zero_sidecars=True,
                zero_pickle=True, bit_error_max=0.0, rate_counts=rate_counts,
                rms_max_by_rate=rms_max_by_rate,
                lm_head_bytes=int(lm_bytes), lm_head_ceiling=C.LM_HEAD_BUCKET,
                embed_tokens_bytes=C.EMBED_BYTES, final_norm_bytes=C.FNORM_BYTES,
                text_layers_bytes=int(total_layers), text_layers_ceiling=int(buckets['text_layers']),
                total_tensor_bytes=int(total_with_embed_lm), total_ceiling=int(buckets['total']),
                text_slack_bytes=int(slack_text), total_file_bytes=int(sum(p.stat().st_size for p in ckpt.glob('*.safetensors'))),
                stage3_scales_present=bool(sc_p.exists()), stage3_tail_nll_present=bool(tl_p.exists()),
                wall_s=round(time.time() - t0, 1), ckpt_dir=str(ckpt))
    summ['pass_all'] = bool(summ['bit_error_max'] == 0.0 and summ['repack_equal_all'] and summ['zero_sidecars'] and
        summ['text_layers_bytes'] <= summ['text_layers_ceiling'] and
        summ['total_tensor_bytes'] <= summ['total_ceiling'] and summ['lm_head_bytes'] <= C.LM_HEAD_BUCKET and
        summ['text_slack_bytes'] <= 2_000_000 and summ['zero_pickle'])
    C.append(out, summ)
    print('FINALIZE164', tier, json.dumps({k: summ[k] for k in
          ('layers', 'expert_matrices', 'spine_int8_matrices', 'spine_col128_matrices',
           'rate_counts', 'text_slack_bytes', 'total_tensor_bytes', 'total_ceiling', 'pass_all')}), flush=True)
    assert summ['pass_all']


if __name__ == '__main__':
    main()
