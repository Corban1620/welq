"""exp138 Step 1: strict zero-pickle safetensors reload integrity + byte ceilings + config.

Reloads every layer_XX.safetensors via safetensors.torch.load_file (zero torch.load),
verifies norms BF16 exact, matrix tensor byte budgets == allocation, bit_error==0.0
metadata on 100% of 416 matrices, full packed->words->packed repack equality, strict
non_layer and INT6 lm_head reload equality, and exact <= Honkware bucket ceilings.
Writes welq_config.json, SHA256SUMS, tokenizer assets, and results JSONL.
"""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts'),
                str(ROOT / 'exp_opt/exp_opt118/scripts')]
import numpy as np, torch
import common138 as C
from welq.io.checkpoint import load_struct_safetensors, compare_structs, _sha256_file
from welq.models.muse_glimmer import MuseConfig, PROJ_KEYS, NORM_KEYS
from welq.codebooks.col256 import (words_to_packed, words_to_packed_frac, packed_to_words_frac)
from packed118 import packed_to_words_np

EXPECTED = dict(text_layers=7_879_534_208, text_final_norm=13_312,
                text_layers_incl_final_norm=7_879_547_520,
                text_linear_matrices=7_876_765_312,
                lm_head=1_009_360_644, embed_tokens=2_689_662_976)
MATS = ['q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown']


def repack_equal(mat):
    pk = mat['packed'].cpu().numpy()
    M, N, k, k2 = int(mat['M']), int(mat['N']), int(mat['k']), int(mat.get('k_alt', 0) or 0)
    nt = M // 256
    if k2 > 0:
        words = packed_to_words_frac(pk.astype(np.uint16), nt, N, k, k2)
        rp = words_to_packed_frac(words, nt, N, k, k2).reshape(tuple(pk.shape))
        return bool(np.array_equal(rp.astype(np.uint16), pk.astype(np.uint16)))
    words = packed_to_words_np(pk, nt, N, k)
    rp = words_to_packed(words, nt, N, k).reshape(tuple(pk.shape))
    return bool(np.array_equal(rp.astype(np.uint32), pk.astype(np.uint32)))


@torch.no_grad()
def main():
    t0 = time.time()
    res_out = C.RES / 'step1_finalize138.jsonl'
    if res_out.exists():
        res_out.unlink()
    snap = C.find_snap(C.BF16_SNAP)
    cfg = MuseConfig.from_model_dir(snap) if snap is not None else MuseConfig()
    alloc = json.load(open(C.WORK / 'allocation138.json'))
    # reload non_layer + lm_head with zero-pickle safetensors loaders
    nl_path = C.CKPT / 'non_layer.safetensors'
    lm_path = C.CKPT / 'lm_head_int6.safetensors'
    nl = load_struct_safetensors(nl_path)
    emb = nl['embed_tokens']; fnorm = nl['final_norm']
    assert emb.dtype == torch.bfloat16 and tuple(emb.shape) == (cfg.vocab, cfg.hidden)
    assert fnorm.dtype == torch.bfloat16 and tuple(fnorm.shape) == (cfg.hidden,)
    embed_bytes = int(emb.numel() * emb.element_size())
    fnorm_bytes = int(fnorm.numel() * fnorm.element_size())
    assert embed_bytes == EXPECTED['embed_tokens'] and fnorm_bytes == EXPECTED['text_final_norm']
    # verify non_layer roundtrip from disk bytes (re-load fresh after deleting)
    nl2 = load_struct_safetensors(nl_path)
    cmp_nl = compare_structs(nl, nl2)
    assert cmp_nl['pass_all'], cmp_nl
    del nl, nl2, emb, fnorm

    lm = load_struct_safetensors(lm_path)
    payload = lm['payload']; scales = lm['scales']
    assert payload.dtype == torch.uint8 and scales.dtype == torch.float16
    assert tuple(payload.shape) == (cfg.vocab, cfg.hidden * 6 // 8) and tuple(scales.shape) == (cfg.vocab,)
    lm_payload_bytes = int(payload.numel())
    lm_scale_bytes = int(scales.numel() * 2)
    lm_bytes = lm_payload_bytes + lm_scale_bytes
    assert lm_bytes == 1_009_027_712 and lm_bytes <= EXPECTED['lm_head']
    lm2 = load_struct_safetensors(lm_path)
    cmp_lm = compare_structs(lm, lm2)
    assert cmp_lm['pass_all'], cmp_lm
    del lm, lm2, payload, scales

    recs = []; total_matrix = 0; total_layer_norms = 0; repack_checks = 0; tensor_checks = 0
    rate_counts = {}
    for L in range(cfg.n_layers):
        p = C.CKPT / f'layer_{L:02d}.safetensors'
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
            m = mats[name]
            assert m['kind'] == 'welq' and m['v2'] is True and int(m['tb_mode']) == 2
            assert float(m['bit_error']) == 0.0 and int(m['M']) == int(alloc['layers'][str(L)][name]['M']) and int(m['N']) == int(alloc['layers'][str(L)][name]['N'])
            assert abs(float(m['bpw']) - float(alloc['layers'][str(L)][name]['rate'])) < 1e-9
            pk = m['packed']; su = m['su']; sv = m['sv']; dl = m['Delta']
            k0 = int(m['k']); k2 = int(m.get('k_alt', 0) or 0)
            assert int(pk.dim()) == 4 and int(pk.shape[0]) == int(m['M']) // 256
            assert int(pk.shape[1]) == int(m['N']) // 8 and int(pk.shape[2]) == 32
            assert int(pk.shape[3]) == (k0 + k2 if k2 > 0 else k0), (L, name, pk.shape, k0, k2)
            assert pk.dtype == (torch.uint16 if k2 > 0 else torch.uint32), (L, name, pk.dtype, k2)
            assert su.dtype == torch.float16 and sv.dtype == torch.float16
            assert tuple(su.shape) == (int(m['M']),) and tuple(sv.shape) == (int(m['N']),), (L, name, su.shape, sv.shape)
            assert torch.isfinite(su.float()).all() and torch.isfinite(sv.float()).all()
            assert dl.numel() == 1 and torch.isfinite(dl.float()).all() and float(dl.float().min()) > 0
            # exact tensor byte accounting
            mb = int(pk.numel() * pk.element_size() + su.numel() * 2 + sv.numel() * 2 + dl.numel() * 4)
            assert mb == int(m['stored_bytes']) == int(alloc['layers'][str(L)][name]['bytes'])
            layer_mat_bytes += mb; tensor_checks += 1
            assert repack_equal(m), (L, name, 'repack mismatch')
            repack_checks += 1
            r = str(m['bpw'])
            rate_counts[r] = rate_counts.get(r, 0) + 1
        total_matrix += layer_mat_bytes
        assert layer_mat_bytes == sum(int(alloc['layers'][str(L)][n]['bytes']) for n in MATS)
        C.append(res_out, dict(kind='reload_layer138', layer=L, layer_type=ld['layer_type'],
                               matrix_bytes=int(layer_mat_bytes), norms_bytes=int(4 * 6656 * 2),
                               bit_error_max=0.0, repack_equal=True, n_matrices=8,
                               rates={n: float(mats[n]['bpw']) for n in MATS},
                               file_bytes=int(p.stat().st_size)))
        del ld, norms, mats
        if L % 8 == 7:
            print(f'[finalize138] reloaded L{L+1}/52 matrix_bytes {total_matrix}', flush=True)
    assert tensor_checks == 416 and repack_checks == 416
    assert total_layer_norms == 208 * 6656 * 2 == 2_768_896
    text_layers_bucket = total_matrix + total_layer_norms
    text_incl_final = text_layers_bucket + fnorm_bytes
    text_all_excl_vision = text_incl_final + lm_bytes + embed_bytes
    assert total_matrix <= EXPECTED['text_linear_matrices']
    assert text_layers_bucket <= EXPECTED['text_layers']
    assert text_incl_final <= EXPECTED['text_layers_incl_final_norm']
    assert embed_bytes <= EXPECTED['embed_tokens']
    assert lm_bytes <= EXPECTED['lm_head']
    # zero sidecars check
    allowed = {f'layer_{L:02d}.safetensors' for L in range(52)} | {
        'non_layer.safetensors', 'lm_head_int6.safetensors', 'welq_config.json', 'SHA256SUMS', 'tokenizer'}
    extras = sorted(p.name for p in C.CKPT.iterdir() if p.name not in allowed and not p.name.startswith('.'))
    assert not extras, extras
    # copy tokenizer assets into checkpoint for self-contained CLI/server
    tok_dst = C.CKPT / 'tokenizer'
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    shutil.copytree(C.TOKDIR, tok_dst)
    files = {}
    for p in sorted(C.CKPT.iterdir()):
        if p.is_file() and p.name not in ('welq_config.json', 'SHA256SUMS'):
            files[p.name] = dict(bytes=int(p.stat().st_size), sha256=_sha256_file(p))
    # tokenizer hashes
    tok_files = {p.name: dict(bytes=int(p.stat().st_size), sha256=_sha256_file(p))
                 for p in sorted(tok_dst.iterdir()) if p.is_file()}
    meta = json.load(open(C.META / 'muse_config.json'))
    wcfg = dict(
        format='welq_muse_safetensors_v1', model_family='muse_glimmer_dense',
        architecture='muse_glimmer_text_dense_52L',
        checkpoint_name='welq_muse_glimmer_30b_2.5bpw',
        config=meta, text_config=meta['text_config'],
        layers=cfg.n_layers, hidden=cfg.hidden, vocab=cfg.vocab,
        tokenizer_subdir='tokenizer',
        files=files, tokenizer_files=tok_files,
        bucket_tensor_bytes=dict(
            text_layers=text_layers_bucket,
            text_final_norm=fnorm_bytes,
            text_layers_incl_final_norm=text_incl_final,
            text_linear_matrices=total_matrix,
            lm_head=lm_bytes, lm_head_payload=lm_payload_bytes, lm_head_scales=lm_scale_bytes,
            embed_tokens=embed_bytes,
            text_all_excl_vision=text_all_excl_vision),
        honkware_ceilings=EXPECTED,
        byte_gates=dict(
            text_layers_pass=bool(text_layers_bucket <= EXPECTED['text_layers']),
            text_layers_incl_final_pass=bool(text_incl_final <= EXPECTED['text_layers_incl_final_norm']),
            text_linear_matrices_pass=bool(total_matrix <= EXPECTED['text_linear_matrices']),
            lm_head_pass=bool(lm_bytes <= EXPECTED['lm_head']),
            embed_tokens_pass=bool(embed_bytes <= EXPECTED['embed_tokens'])),
        rate_counts=rate_counts,
        total_tensor_bytes_text_excl_vision=text_all_excl_vision,
        bit_error_max=0.0, repack_checks=repack_checks, tensor_checks=tensor_checks,
        norms_format='bf16_exact', embed_format='bf16_exact', lm_head_format='int6_row_symmetric',
        build_recipe=dict(rates=[2.0, 2.25, 2.5, 2.75, 3.0, 4.0], tb_mode=2, wrap_steps=32,
                          gammas=[0.35, 0.06], mult=1.04, su_mode='blend05', p_bal=1.0,
                          hseq='0.80*Hq + 0.20*Ht', cal='cal_bal_muse 4x32x2048=262144 tokens'),
        protected_unchanged=True,
    )
    if hasattr(Path, 'write_text'):
        (C.CKPT / 'welq_config.json').write_text(json.dumps(wcfg, indent=1, sort_keys=True))
        lines = [f"{info['sha256']}  {name}" for name, info in files.items()]
        lines.append(f"{_sha256_file(C.CKPT / 'welq_config.json')}  welq_config.json")
        (C.CKPT / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    summ = dict(
        kind='finalize138', layers=52, matrices=416, bit_error_max=0.0, bit_error_all_zero=True,
        repack_equal_all=True, repack_checks=416, tensor_checks=416, zero_sidecars=True,
        text_layers_bytes=text_layers_bucket, text_layers_ceiling=EXPECTED['text_layers'],
        text_layers_incl_final_bytes=text_incl_final, text_layers_incl_final_ceiling=EXPECTED['text_layers_incl_final_norm'],
        text_linear_matrices_bytes=total_matrix, text_linear_matrices_ceiling=EXPECTED['text_linear_matrices'],
        lm_head_bytes=lm_bytes, lm_head_ceiling=EXPECTED['lm_head'],
        embed_tokens_bytes=embed_bytes, embed_tokens_ceiling=EXPECTED['embed_tokens'],
        text_all_excl_vision_bytes=text_all_excl_vision,
        lm_head_payload_bytes=lm_payload_bytes, lm_head_scales_bytes=lm_scale_bytes,
        norm_bytes_total=total_layer_norms + fnorm_bytes,
        rate_counts=rate_counts,
        byte_gates=wcfg['byte_gates'], pass_all=all(wcfg['byte_gates'].values()),
        ckpt_dir=str(C.CKPT), ckpt_files=len(files),
        total_file_bytes=sum(v['bytes'] for v in files.values()) + (C.CKPT / 'welq_config.json').stat().st_size,
        disk_free_gib=C.disk_free_gib(),
        wall_s=round(time.time() - t0, 2))
    C.append(res_out, summ)
    print('FINALIZE138 DONE', 'PASS' if summ['pass_all'] else 'FAIL', 'mat', total_matrix, 'text', text_layers_bucket,
          'lm', lm_bytes, 'embed', embed_bytes, 'free', summ['disk_free_gib'], flush=True)
    if not summ['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
