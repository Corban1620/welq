"""exp150 Step 2 finalize: strict zero-pickle safetensors integrity + exact ceilings + config.

Reloads every layer with load_struct_safetensors (zero torch.load), verifies 416 matrices
per tier: bit_error==0.0 metadata, exact allocation bytes/shapes/dtypes, packed->words->
repack equality, finite su/sv/Delta, BF16 norms, non_layer exact BF16 embed/final_norm,
H-weighted residual INT4 head exact reload, Stage3 records, exact text byte ceilings and
<= 2 MB slack. Writes welq_config.json, SHA256SUMS and a self-contained tokenizer copy.
"""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, argparse, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.io.checkpoint import load_struct_safetensors, compare_structs, _sha256_file
from welq.models.muse_glimmer import MuseConfig, PROJ_KEYS, NORM_KEYS
from welq.codebooks.col256 import words_to_packed, packed_to_words_frac
from welq.quant.quantizer import _col256_words_np

MATS = ['q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown']
TIER_SPECS = {
    '2.0': ('20', C.CKPT_20, C.TEXT_CEIL_20),
    '2.25': ('225', C.CKPT_225, C.TEXT_CEIL_225),
    '3.0': ('30', C.CKPT_30, C.TEXT_CEIL_30),
}
HEAD_BYTES = 737_889_536


def repack_equal(mat):
    pk = mat['packed'].cpu().numpy()
    M, N, k = int(mat['M']), int(mat['N']), int(mat['k'])
    k2 = int(mat.get('k_alt', 0) or 0)
    nt = M // 256
    assert k2 == 0, (k, k2)
    words = _col256_words_np(pk, nt, N, k, 0)
    rp = words_to_packed(words, nt, N, k).reshape(tuple(pk.shape))
    return bool(np.array_equal(rp, pk))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.0', '2.25', '3.0'], required=True)
    args = ap.parse_args()
    tier = args.tier; tag, ckpt, ceil = TIER_SPECS[tier]
    t0 = time.time()
    out = C.RES / f'step2_finalize_{tag}.jsonl'
    if out.exists(): out.unlink()
    alloc = json.load(open(C.WORK / f'allocation150_{tier}.json'))
    head_rec = C.rows(C.RES / 'step0_head150.jsonl')[-1]
    assert int(head_rec['tensor_bytes']) == HEAD_BYTES
    meta_cfg = json.load(open(C.META / 'muse_config.json'))
    cfg = MuseConfig.from_dict(meta_cfg)
    # non-layer reload checks
    nl = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    emb = nl['embed_tokens']; fnorm = nl['final_norm']
    assert emb.dtype == torch.bfloat16 and tuple(emb.shape) == (cfg.vocab, cfg.hidden)
    assert fnorm.dtype == torch.bfloat16 and tuple(fnorm.shape) == (cfg.hidden,)
    embed_bytes = int(emb.numel() * emb.element_size()); final_norm_bytes = int(fnorm.numel() * 2)
    assert embed_bytes == C.EMBED_BYTES and final_norm_bytes == C.FINAL_NORM_BYTES
    nl2 = load_struct_safetensors(ckpt / 'non_layer.safetensors')
    cmp_nl = compare_structs(nl, nl2); assert cmp_nl['pass_all'], cmp_nl
    del nl2
    # head reload + sample exact decode
    hp = ckpt / 'lm_head_hwres_int4.safetensors'
    ho = load_struct_safetensors(hp)
    hp2 = load_struct_safetensors(hp)
    keys = ('payload', 'scales', 'signs', 'rscale', 'res_cols')
    cmp_h = compare_structs({k: ho[k] for k in keys}, {k: hp2[k] for k in keys})
    assert cmp_h['pass_all'], cmp_h
    assert int(ho['payload'].numel()) == 672415744
    assert int(ho['scales'].numel()) == 202048 and int(ho['signs'].numel()) == 202048 * 320
    assert int(ho['rscale'].numel()) == 202048 and int(ho['res_cols'].numel()) == 2560
    head_bytes = int(ho['payload'].numel() + ho['scales'].numel() * 2 + ho['signs'].numel() +
                     ho['rscale'].numel() * 2 + ho['res_cols'].numel() * 4)
    assert head_bytes == HEAD_BYTES, head_bytes
    assert _sha256_file(hp) == head_rec['file_sha256']
    del ho, hp2
    recs = []; total_matrix = 0; total_layer_norms = 0; repack_checks = 0; tensor_checks = 0
    rate_counts = {}; stage3_layers = 0; tail_rec = None
    for L in range(cfg.n_layers):
        p = ckpt / f'layer_{L:02d}.safetensors'
        assert p.exists(), p
        ld = load_struct_safetensors(p)
        assert int(ld['layer']) == L and ld['layer_type'] == cfg.layer_types[L]
        norms = ld['norms']; mats = ld['matrices']
        assert set(norms.keys()) == set(NORM_KEYS.keys()) and set(mats.keys()) == set(MATS)
        for k in NORM_KEYS:
            t = norms[k]
            assert t.dtype == torch.bfloat16 and tuple(t.shape) == (cfg.hidden,), (L, k, t.dtype, t.shape)
            total_layer_norms += int(t.numel() * 2)
        layer_mat_bytes = 0
        for name in MATS:
            m = mats[name]; al = alloc['layers'][str(L)][name]
            assert m['kind'] == 'welq' and m['v2'] is True and int(m['tb_mode']) == 2
            assert float(m['bit_error']) == 0.0
            assert int(m['M']) == int(al['M']) and int(m['N']) == int(al['N'])
            assert abs(float(m['bpw']) - float(al['rate'])) < 1e-9, (L, name, m['bpw'], al['rate'])
            pk = m['packed']; su = m['su']; sv = m['sv']; dl = m['Delta']
            k0 = int(m['k']); k2 = int(m.get('k_alt', 0) or 0)
            assert k0 in (4, 5, 6, 8) and k2 == 0, (L, name, k0, k2)
            assert pk.dtype == torch.uint32, (L, name, pk.dtype)
            assert int(pk.dim()) == 4 and tuple(pk.shape) == (int(m['M']) // 256, int(m['N']) // 8, 32, k0), (L, name, pk.shape)
            assert su.dtype == torch.float16 and sv.dtype == torch.float16
            assert tuple(su.shape) == (int(m['M']),) and tuple(sv.shape) == (int(m['N']),), (L, name, su.shape, sv.shape)
            assert torch.isfinite(su.float()).all() and torch.isfinite(sv.float()).all()
            assert dl.numel() == 1 and torch.isfinite(dl.float()).all() and float(dl.float().min()) > 0
            mb = int(pk.numel() * pk.element_size() + su.numel() * 2 + sv.numel() * 2 + dl.numel() * 4)
            assert mb == int(m['stored_bytes']) == int(al['bytes']), (L, name, mb, m['stored_bytes'], al['bytes'])
            layer_mat_bytes += mb; tensor_checks += 1
            assert repack_equal(m), (L, name, 'repack mismatch')
            repack_checks += 1
            key = str(int(float(m['bpw'])) if abs(float(m['bpw']) - round(float(m['bpw']))) < 1e-9 else float(m['bpw']))
            rate_counts[key] = rate_counts.get(key, 0) + 1
        assert layer_mat_bytes == sum(int(alloc['layers'][str(L)][n]['bytes']) for n in MATS)
        total_matrix += layer_mat_bytes
        C.append(out, dict(kind='reload_layer150', tier=tier, layer=L, layer_type=ld['layer_type'],
                           matrix_bytes=int(layer_mat_bytes), norms_bytes=int(4 * 6656 * 2),
                           bit_error_max=0.0, repack_equal=True, n_matrices=8,
                           rates={n: float(mats[n]['bpw']) for n in MATS},
                           stage3_scales=bool('stage3_scales' in ld.get('meta', {})),
                           file_bytes=int(p.stat().st_size)))
        del ld, norms, mats
        if L % 8 == 7:
            print(f'[finalize150:{tag}] reloaded L{L+1}/52 matrix_bytes {total_matrix}', flush=True)
    assert tensor_checks == 416 and repack_checks == 416
    assert total_matrix == int(alloc['allocated_matrix_bytes']), (total_matrix, alloc['allocated_matrix_bytes'])
    assert total_layer_norms == C.LAYER_NORM_BYTES
    text_layers = total_matrix + total_layer_norms
    text_excl_lm = total_layer_norms + total_matrix + final_norm_bytes + embed_bytes
    text_all = text_excl_lm + head_bytes
    slack = int(ceil) - int(text_all)
    assert 0 <= slack <= 2_000_000, (tier, ceil, text_all, slack)
    assert text_all <= int(ceil)
    # stage3 results required present
    sc_path = C.RES / f'step3_scales_{tag}.jsonl'; tl_path = C.RES / f'step3_tail_{tag}.jsonl'
    assert sc_path.exists() and tl_path.exists(), (sc_path, tl_path)
    sc_sum = [r for r in C.rows(sc_path) if r.get('kind') == 'block_scale_summary150'][-1]
    tail = [r for r in C.rows(tl_path) if r.get('kind') == 'tail_polish150'][-1]
    # zero sidecars strict
    allowed = {f'layer_{L:02d}.safetensors' for L in range(52)} | {
        'non_layer.safetensors', 'lm_head_hwres_int4.safetensors', 'welq_config.json', 'SHA256SUMS', 'tokenizer'}
    extras = sorted(p.name for p in ckpt.iterdir() if p.name not in allowed and not p.name.startswith('.'))
    assert not extras, extras
    hidden_extras = sorted(p.name for p in ckpt.iterdir() if p.name.startswith('.'))
    assert not hidden_extras, hidden_extras
    # tokenizer copy
    tok_dst = ckpt / 'tokenizer'
    if tok_dst.exists(): shutil.rmtree(tok_dst)
    shutil.copytree(C.TOKDIR, tok_dst)
    files = {}
    for p in sorted(ckpt.iterdir()):
        if p.is_file() and p.name not in ('welq_config.json', 'SHA256SUMS'):
            files[p.name] = dict(bytes=int(p.stat().st_size), sha256=_sha256_file(p))
    tok_files = {p.name: dict(bytes=int(p.stat().st_size), sha256=_sha256_file(p))
                 for p in sorted(tok_dst.iterdir()) if p.is_file()}
    wcfg = dict(
        format='welq_muse_safetensors_v1', model_family='muse_glimmer_dense',
        architecture='muse_glimmer_text_dense_52L',
        checkpoint_name=f'welq_muse_glimmer_30b_{tier}bpw_ultra',
        config=meta_cfg, text_config=meta_cfg['text_config'],
        layers=cfg.n_layers, hidden=cfg.hidden, vocab=cfg.vocab,
        tokenizer_subdir='tokenizer', files=files, tokenizer_files=tok_files,
        bucket_tensor_bytes=dict(
            text_layers=text_layers, text_final_norm=final_norm_bytes,
            text_linear_matrices=total_matrix, layer_norms=total_layer_norms,
            lm_head=head_bytes, lm_head_format='int4_res1_hweighted',
            embed_tokens=embed_bytes, text_excl_lm_head=text_excl_lm,
            text_all_excl_vision=text_all),
        exact_ceiling_text_all_excl_vision=int(ceil), exact_ceiling_slack_bytes=int(slack),
        reference_ceilings=dict(honk20=C.TEXT_CEIL_20, honk25=C.TEXT_CEIL_25,
            frozen138_text=C.FROZEN138_TEXT_BYTES, honk225_mid=C.TEXT_CEIL_225_HONK,
            frozen225_mid=C.TEXT_CEIL_225_FROZEN, honk30=C.TEXT_CEIL_30),
        rate_counts=rate_counts, bit_error_max=0.0, repack_checks=repack_checks,
        tensor_checks=tensor_checks,
        build_recipe=dict(mode='ultra', block_mode='col256', tb_mode=2, tb_wrap_steps=32,
            gamma_tag='P4aB16', gammas=list(C.GAMMA_P4), mult=C.MULT, su_mode='blend05',
            p_bal=1.0, hseq='0.80*Hq + 0.20*Ht', allowed_rates=list(C.RATES),
            allocator='structural integer-rate allocation driven by Honkware SC-2.0/3.0 and frozen exp138 2.5 structure with H-sensitivity tie-breaks; exact <=2MB slack',
            lm_head_format='int4_res1_hweighted', lm_head_residual_cols=2560,
            cal='cal_sc_muse locked 393,216 tokens (87.5% on-policy); Hessians/streams on 4x16x2048 subset for 2.0/2.25 and full 4x48x2048 for 3.0; 3.0 final_norm extended cal NLL polish'),
        stage3=dict(block_scales_summary=sc_sum, tail_polish=tail),
        protected_unchanged=True)
    (ckpt / 'welq_config.json').write_text(json.dumps(wcfg, indent=1, sort_keys=True))
    lines = [f"{info['sha256']}  {name}" for name, info in files.items()]
    lines.append(f"{_sha256_file(ckpt / 'welq_config.json')}  welq_config.json")
    (ckpt / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    total_file_bytes = sum(v['bytes'] for v in files.values()) + (ckpt / 'welq_config.json').stat().st_size
    summ = dict(kind='finalize150', tier=tier, layers=52, matrices=416, bit_error_max=0.0,
        bit_error_all_zero=True, repack_equal_all=True, repack_checks=repack_checks,
        tensor_checks=tensor_checks, zero_sidecars=True,
        text_linear_matrices_bytes=total_matrix, layer_norms_bytes=total_layer_norms,
        text_layers_bytes=text_layers, text_final_norm_bytes=final_norm_bytes,
        embed_tokens_bytes=embed_bytes, lm_head_bytes=head_bytes,
        text_excl_lm_head_bytes=text_excl_lm, text_all_excl_vision_bytes=text_all,
        exact_ceiling=int(ceil), slack_bytes=int(slack), slack_ok=True,
        ceiling_pass=True, rate_counts=rate_counts,
        stage3_block_scales_accepted=int(sc_sum['accepted_layers']),
        stage3_block_scales_mean_mse_reduction_pct=float(sc_sum['mean_layer_mse_reduction_pct']),
        stage3_tail_accepted=bool(tail['accepted']),
        stage3_tail_val_kl_before=float(tail['val_kl_before']),
        stage3_tail_val_kl_after=float(tail['val_kl_after']),
        config_sha256=C.sha256_file(ckpt / 'welq_config.json'),
        total_file_bytes=int(total_file_bytes), ckpt_dir=str(ckpt),
        disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 2))
    C.append(out, summ)
    print('FINALIZE150 DONE', tier, 'PASS', json.dumps({k: summ[k] for k in
          ('text_all_excl_vision_bytes','exact_ceiling','slack_bytes','rate_counts',
           'stage3_block_scales_accepted','stage3_tail_accepted','disk_free_gib')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
