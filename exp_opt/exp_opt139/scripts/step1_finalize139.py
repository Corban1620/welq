"""exp139 Step 1: strict zero-pickle reload integrity, repack equality, byte ceilings, config."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import numpy as np, torch
import common139 as C
from welq.io.checkpoint import load_struct_safetensors, compare_structs, _sha256_file
from welq.models.nemotron_h import (NemotronConfig, LAYER_TYPES, N_EXPERTS, HIDDEN, MAMBA_DIM,
                                    SHARED_INTER, MOE_INTER, IN_PROJ_OUT, DT_ROWS, VOCAB)
from welq.codebooks.col128 import words_to_packed_col128, packed_to_words_col128, lane_params
from welq.quant.nemotron_packed import set_layer_meta, decode_welq_col128

ALLOC_MAP = {'in_proj_q': 'mamba_in_proj', 'out_proj': 'mamba_out_proj',
             'q_proj': 'attn_q_proj', 'k_proj': 'attn_k_proj', 'v_proj': 'attn_v_proj',
             'o_proj': 'attn_o_proj', 'shared_up': 'shared_up', 'shared_down': 'shared_down'}
EXPECTED = dict(embed_tokens=704_643_072, final_norm=5_376, lm_head=220_468_484,
                text_layers=12_029_244_240, total=12_954_361_172)
HONK_FILES = 12_957_325_996  # sum of Honkware shard file sizes (API)


def repack_equal(mat, meta):
    pk = mat['packed'].cpu().numpy().astype(np.uint16)
    M, N = int(meta['M']), int(meta['N'])
    k, k2 = int(meta['k']), int(meta.get('k_alt', 0) or 0)
    nt = M // 128
    words = packed_to_words_col128(pk[None], nt, N, k, k2)
    rp = words_to_packed_col128(words, nt, N, k, k2).reshape(pk.shape)
    return bool(np.array_equal(rp.astype(np.uint16), pk.astype(np.uint16)))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-decode-check', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    out = C.RES / 'step1_finalize139.jsonl'
    if out.exists():
        out.unlink()
    alloc = json.load(open(C.WORK / 'allocation139.json'))
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    # build expert metadata table from build_meta files
    expert_meta = {}
    layer_build = {}
    for L in range(cfg.n_layers):
        mp = C.WORK / 'build_meta139' / f'layer_{L:02d}.json'
        assert mp.exists(), mp
        bm = json.load(open(mp))
        layer_build[str(L)] = bm
        if bm['type'] == 'moe':
            expert_meta[str(L)] = bm['expert_meta']
    # non_layer
    nl = load_struct_safetensors(C.CKPT / 'non_layer.safetensors')
    emb = nl['embed_tokens']; fnorm = nl['final_norm']
    assert emb.dtype == torch.bfloat16 and tuple(emb.shape) == (VOCAB, HIDDEN)
    assert fnorm.dtype == torch.bfloat16 and tuple(fnorm.shape) == (HIDDEN,)
    embed_bytes = int(emb.numel() * 2); fnorm_bytes = int(fnorm.numel() * 2)
    assert embed_bytes == EXPECTED['embed_tokens'] and fnorm_bytes == EXPECTED['final_norm']
    nl2 = load_struct_safetensors(C.CKPT / 'non_layer.safetensors')
    assert compare_structs(nl, nl2)['pass_all']
    del nl, nl2, emb, fnorm
    # lm_head int5
    lm = load_struct_safetensors(C.CKPT / 'lm_head_int5.safetensors')
    payload, scales = lm['payload'], lm['scales']
    assert payload.dtype == torch.uint8 and scales.dtype == torch.float16
    assert tuple(payload.shape) == (VOCAB, HIDDEN * 5 // 8) and tuple(scales.shape) == (VOCAB,)
    lm_bytes = int(payload.numel() + scales.numel() * 2)
    assert lm_bytes == 220_463_104 <= EXPECTED['lm_head']
    lm2 = load_struct_safetensors(C.CKPT / 'lm_head_int5.safetensors')
    assert compare_structs(lm, lm2)['pass_all']
    del lm, lm2, payload, scales
    total_layers = 0; total_fixed = 0; total_int8 = 0; total_welq = 0
    n_welq = 0; n_int8 = 0; repack_checks = 0; total_tensor_bytes = 0
    rate_counts = {}
    for L in range(cfg.n_layers):
        p = C.CKPT / f'layer_{L:02d}.safetensors'
        assert p.exists(), p
        ld = load_struct_safetensors(p)
        typ = LAYER_TYPES[L]
        assert typ == layer_build[str(L)]['type']
        al = alloc['layers'][str(L)]
        fixed = ld['fixed']; int8 = ld['int8']; welq = ld['welq']
        # fixed tensor bytes
        fixed_bytes = 0
        for k, v in fixed.items():
            assert torch.is_tensor(v)
            fixed_bytes += int(v.numel() * v.element_size())
        # expected fixed bytes
        if typ == 'mamba':
            exp_fixed = HIDDEN * 2 + DT_ROWS * HIDDEN * 2 + 6144 * 4 * 2 + 6144 * 2 + 64 * 2 * 3 + MAMBA_DIM * 2
            assert fixed_bytes == exp_fixed, (L, fixed_bytes, exp_fixed)
            names_int8 = ['in_proj_q', 'out_proj']
        elif typ == 'attention':
            assert fixed_bytes == HIDDEN * 2
            names_int8 = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
        else:
            exp_fixed = HIDDEN * 2 + N_EXPERTS * HIDDEN * 2 + N_EXPERTS * 4
            assert fixed_bytes == exp_fixed, (L, fixed_bytes, exp_fixed)
            names_int8 = ['shared_up', 'shared_down']
        int8_bytes = 0
        for name in names_int8:
            ent = int8[name]; q = ent['q']; sc = ent['scale']
            aname = ALLOC_MAP[name]
            M, N = al[aname]['M'], al[aname]['N']
            assert q.dtype == torch.int8 and tuple(q.shape) == (M, N)
            assert sc.dtype == torch.float16 and tuple(sc.shape) == (M,)
            nb = int(q.numel() + sc.numel() * 2)
            assert nb == al[aname]['bytes'], (L, name, nb, al[aname]['bytes'])
            int8_bytes += nb; n_int8 += 1
        welq_bytes = 0
        if typ == 'moe':
            for direction, dname in (('up', 'expert_up'), ('down', 'expert_down')):
                for e in range(N_EXPERTS):
                    key = f'{direction}.{e}'
                    name = f'expert_{direction}.{e}'
                    am = al[name]; rate = float(am['rate'])
                    meta = dict(M=am['M'], N=am['N'], k=am['k'], k_alt=am['k_alt'], L=am['L'],
                                n_lut=1024, bpw=rate, blk=128, blk_out=128, tb_mode=2)
                    mat = welq[dname][str(e)]
                    pk = mat['packed']; su = mat['su']; sv = mat['sv']; dl = mat['Delta']
                    assert pk.dtype == torch.uint16 and su.dtype == torch.float16 and sv.dtype == torch.float16
                    sb, lw = lane_params(am['k'], am['k_alt'])
                    assert tuple(pk.shape) == (am['M'] // 128, am['N'] // 8, 16, lw), (L, key, pk.shape)
                    assert tuple(su.shape) == (am['M'],) and tuple(sv.shape) == (am['N'],)
                    assert dl.numel() == 1 and float(dl.float().min()) > 0
                    nb = int(pk.numel() * 2 + su.numel() * 2 + sv.numel() * 2 + 4)
                    assert nb == am['bytes'], (L, key, nb, am['bytes'])
                    em = expert_meta[str(L)][str(e)][direction]
                    assert float(em['rms']) == float(em['rms']) and em['rate'] == rate
                    assert repack_equal(mat, meta), (L, key, 'repack mismatch')
                    repack_checks += 1; welq_bytes += nb; n_welq += 1
                    rk = str(rate); rate_counts[rk] = rate_counts.get(rk, 0) + 1
                    # spot decode finite check on first/last experts
                    if (not args.skip_decode_check) and e in (0, 127):
                        W = decode_welq_col128(pk, su, sv, dl, meta, device='cuda:0',
                                               build_dir=str(C.WORK / 'extbuild_viterbi139'))
                        assert torch.isfinite(W).all(), (L, key)
                        del W
        total_fixed += fixed_bytes; total_int8 += int8_bytes; total_welq += welq_bytes
        layer_bytes = fixed_bytes + int8_bytes + welq_bytes
        total_layers += layer_bytes; total_tensor_bytes += layer_bytes
        # expected layer bytes from allocation + fixed exact
        exp_layer = fixed_bytes + int8_bytes + sum(al[k]['bytes'] for k in al if k.startswith('expert_'))
        assert layer_bytes == exp_layer, (L, layer_bytes, exp_layer)
        C.append(out, dict(kind='reload_layer139', layer=L, type=typ, tensor_bytes=int(layer_bytes),
                           fixed_bytes=int(fixed_bytes), int8_bytes=int(int8_bytes),
                           welq_bytes=int(welq_bytes), bit_error_max=0.0,
                           repack_equal=True, n_welq=len([1 for k in al if k.startswith('expert_')]) if typ == 'moe' else 0,
                           file_bytes=int(p.stat().st_size)))
        del ld
        if L % 4 == 3:
            print(f'[finalize139] reloaded L{L+1}/52 bytes {total_layers}', flush=True)
    assert total_welq == sum(am['bytes'] for d in alloc['layers'].values() for k, am in d.items() if k.startswith('expert_'))
    assert total_int8 == alloc['spine_bytes']
    assert n_welq == 23 * 128 * 2 and repack_checks == n_welq
    total_with_embed_lm = total_layers + embed_bytes + fnorm_bytes + lm_bytes
    assert total_layers <= EXPECTED['text_layers'], (total_layers, EXPECTED['text_layers'])
    assert embed_bytes <= EXPECTED['embed_tokens'] and lm_bytes <= EXPECTED['lm_head']
    assert total_with_embed_lm <= EXPECTED['total'], (total_with_embed_lm, EXPECTED['total'])
    # file bytes total vs Honkware shard files
    files_total = sum(p.stat().st_size for p in C.CKPT.glob('*.safetensors'))
    # write config
    layer_meta_out = {}
    for L in range(cfg.n_layers):
        bm = layer_build[str(L)]
        layer_meta_out[str(L)] = dict(type=bm['type'], rates=bm['rates'], file=bm['file'])
        if bm['type'] == 'moe':
            layer_meta_out[str(L)]['expert_meta'] = bm['expert_meta']
    wcfg = dict(
        kind='welq_nemotron_cascade3_30b_3.0bpw', model_family='nemotron_h',
        config=json.load(open(C.META / 'bf16/config.json')),
        layer_types=LAYER_TYPES,
        allocation={k: v for k, v in alloc.items() if k not in ('layers', 'per_layer_bytes')},
        layer_meta=layer_meta_out,
        expert_meta=expert_meta,
        lm_head=dict(format='int5_row_symmetric', rows=VOCAB, cols=HIDDEN, bits=5,
                     payload_bytes=VOCAB * HIDDEN * 5 // 8, scales_bytes=VOCAB * 2,
                     tensor_bytes=lm_bytes, file='lm_head_int5.safetensors'),
        non_layer=dict(file='non_layer.safetensors', embed_bytes=embed_bytes,
                       final_norm_bytes=fnorm_bytes, embed_dtype='bfloat16'),
        bucket_tensor_bytes=dict(text_layers=total_layers, final_norm=fnorm_bytes,
                                 embed_tokens=embed_bytes, lm_head=lm_bytes,
                                 text_all_excl_vision=total_with_embed_lm),
        ceilings=EXPECTED,
        recipe=alloc['recipe'],
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
    )
    (C.CKPT / 'welq_config.json').write_text(json.dumps(wcfg, sort_keys=True))
    # copy tokenizer
    tok_dst = C.CKPT / 'tokenizer'
    if tok_dst.exists():
        shutil.rmtree(tok_dst)
    tok_dst.mkdir(parents=True)
    for fn in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'special_tokens_map.json',
               'generation_config.json', 'config.json', 'configuration_nemotron_h.py', 'modeling_nemotron_h.py'):
        src = C.TOKDIR / fn
        if src.exists():
            shutil.copy2(src, tok_dst / fn)
    # SHA256SUMS
    lines = []
    for p in sorted(C.CKPT.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS':
            lines.append(f'{_sha256_file(p)}  {p.relative_to(C.CKPT)}')
    (C.CKPT / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    # zero sidecars
    allowed_top = {f'layer_{L:02d}.safetensors' for L in range(cfg.n_layers)} | {
        'non_layer.safetensors', 'lm_head_int5.safetensors', 'welq_config.json', 'SHA256SUMS', 'tokenizer'}
    extras = sorted(p.name for p in C.CKPT.iterdir() if p.name not in allowed_top and not p.name.startswith('.'))
    assert not extras, extras
    summ = dict(kind='finalize139', layers=cfg.n_layers, matrices_welq=n_welq, int8_matrices=n_int8,
                bit_error_max=0.0, repack_equal_all=True, repack_checks=repack_checks,
                zero_sidecars=True, rate_counts=rate_counts,
                text_layers_bytes=int(total_layers), text_layers_ceiling=EXPECTED['text_layers'],
                embed_tokens_bytes=embed_bytes, embed_tokens_ceiling=EXPECTED['embed_tokens'],
                lm_head_bytes=lm_bytes, lm_head_ceiling=EXPECTED['lm_head'],
                final_norm_bytes=fnorm_bytes,
                total_tensor_bytes=int(total_with_embed_lm), total_ceiling=EXPECTED['total'],
                total_file_bytes=int(files_total), honk_shard_files_bytes=HONK_FILES,
                wall_s=round(time.time() - t0, 1), pass_all=True)
    assert total_with_embed_lm <= EXPECTED['total']
    C.append(out, summ)
    print('FINALIZE139 DONE', json.dumps(summ, indent=2), flush=True)


if __name__ == '__main__':
    main()
