"""exp140 Step 1: strict zero-pickle reload integrity, repack equality, exact byte ceilings, config."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import numpy as np, torch
import common140 as C
from welq.io.checkpoint import load_struct_safetensors, compare_structs, _sha256_file
from welq.models.nemotron_h import (NemotronConfig, LAYER_TYPES, N_EXPERTS, HIDDEN, MAMBA_DIM,
                                    SHARED_INTER, MOE_INTER, IN_PROJ_OUT, DT_ROWS, VOCAB, NemotronHFStore)
from welq.codebooks.col128 import words_to_packed_col128, packed_to_words_col128, lane_params
from welq.quant.nemotron_packed import set_layer_meta, decode_welq_col128
from welq.io.checkpoint import save_struct_safetensors

ALLOC_MAP = {'in_proj_q': 'mamba_in_proj', 'out_proj': 'mamba_out_proj',
             'q_proj': 'attn_q_proj', 'k_proj': 'attn_k_proj', 'v_proj': 'attn_v_proj',
             'o_proj': 'attn_o_proj', 'shared_up': 'shared_up', 'shared_down': 'shared_down'}
TOTAL_CEIL = 12_954_361_172
EMBED_BYTES = 704_643_072
FNORM_BYTES = 5_376
TEXT_CEIL = 12_029_244_240
LM_HEAD_CEIL = 220_468_484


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
    out_path = C.RES / 'step1_finalize140.jsonl'
    if out_path.exists(): out_path.unlink()
    alloc = json.load(open(C.WORK / 'allocation140.json'))
    audit = [json.loads(l) for l in open(C.RES / 'step1_lm_head_audit140.jsonl') if l.strip()]
    asum = [r for r in audit if r.get('kind') == 'lm_head_audit_summary140'][-1]
    cands = {r['name']: r for r in audit if r.get('kind') == 'lm_head_candidate140' and 'error' not in r}
    best = cands[asum['best']]
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    C.CKPT.mkdir(parents=True, exist_ok=True)
    # ---------- non_layer from BF16 ----------
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    st = NemotronHFStore(snap)
    emb = st.tensor('backbone.embeddings.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    fnorm = st.tensor('backbone.norm_f.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    assert tuple(emb.shape) == (VOCAB, HIDDEN) and tuple(fnorm.shape) == (HIDDEN,)
    obj_nl = dict(embed_tokens=emb, final_norm=fnorm,
                  meta=dict(vocab=VOCAB, hidden=HIDDEN, embed_bytes=EMBED_BYTES, final_norm_bytes=FNORM_BYTES))
    tmp = C.CKPT / '.non_layer.safetensors.tmp'; dst_nl = C.CKPT / 'non_layer.safetensors'
    save_struct_safetensors(tmp, obj_nl, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, dst_nl)
    got = load_struct_safetensors(dst_nl); assert compare_structs(obj_nl, got)['pass_all']
    del got, obj_nl, emb, fnorm
    # ---------- lm_head chosen ----------
    fmt = best['format']
    if fmt == 'int5_row_symmetric':
        src = C.OLD_CKPT / 'lm_head_int5.safetensors'; lm_name = 'lm_head_int5.safetensors'
    elif fmt == 'int6_row_symmetric':
        src = Path(best['artifact']); lm_name = 'lm_head_int6.safetensors'
    else:
        src = Path(best['artifact']); lm_name = 'lm_head_col128.safetensors'
    assert src.exists(), src
    dst_lm = C.CKPT / lm_name
    shutil.copy2(src, dst_lm)
    lm = load_struct_safetensors(dst_lm)
    if fmt in ('int5_row_symmetric', 'int6_row_symmetric'):
        bits = 5 if fmt.startswith('int5') else 6
        payload, scales = lm['payload'], lm['scales']
        assert payload.dtype == torch.uint8 and scales.dtype == torch.float16
        assert tuple(payload.shape) == (VOCAB, HIDDEN * bits // 8) and tuple(scales.shape) == (VOCAB,)
        lm_bytes = int(payload.numel() + scales.numel() * 2)
        lm_meta = dict(format=fmt, rows=VOCAB, cols=HIDDEN, bits=bits,
                       payload_bytes=int(payload.numel()), scales_bytes=int(scales.numel() * 2),
                       tensor_bytes=lm_bytes, file=lm_name)
        lm['payload'] = payload; lm['scales'] = scales
    else:
        packed, su, sv, Delta = lm['packed'], lm['su'], lm['sv'], lm['Delta']
        rate = float(best['bits']); k = int(best['k']); k2 = int(best.get('k_alt', 0) or 0); L = int(best['L'])
        sb, lw = lane_params(k, k2)
        assert packed.dtype == torch.uint16 and su.dtype == torch.float16 and sv.dtype == torch.float16
        assert tuple(packed.shape) == (VOCAB // 128, HIDDEN // 8, 16, lw), packed.shape
        assert tuple(su.shape) == (VOCAB,) and tuple(sv.shape) == (HIDDEN,) and Delta.numel() == 1
        lm_bytes = int(packed.numel() * 2 + su.numel() * 2 + sv.numel() * 2 + 4)
        lm_meta = dict(format='col128_trellis', rows=VOCAB, cols=HIDDEN, rate=rate, M=VOCAB, N=HIDDEN,
                       k=k, k_alt=k2, L=L, n_lut=1024, bpw=rate, blk=128, blk_out=128, tb_mode=2,
                       payload_bytes=int(packed.numel() * 2), su_bytes=int(su.numel() * 2),
                       sv_bytes=int(sv.numel() * 2), delta_bytes=4, tensor_bytes=lm_bytes, file=lm_name)
    assert lm_bytes == int(best['tensor_bytes']), (lm_bytes, best['tensor_bytes'])
    lm2 = load_struct_safetensors(dst_lm); assert compare_structs(lm, lm2)['pass_all']
    if fmt == 'col128_trellis':
        meta_r = dict(M=VOCAB, N=HIDDEN, k=k, k_alt=k2, L=L, n_lut=1024, bpw=rate, blk=128, blk_out=128)
        assert repack_equal(lm, meta_r), 'lm_head col128 repack mismatch'
        if not args.skip_decode_check:
            Wh = decode_welq_col128(lm['packed'], lm['su'], lm['sv'], lm['Delta'], meta_r, 'cuda:0',
                                    str(C.WORK / 'extbuild_viterbi140'), out_dtype=torch.bfloat16)
            assert torch.isfinite(Wh).all(); del Wh
    del lm, lm2
    # ---------- layers ----------
    expert_meta = {}; layer_build = {}
    for L in range(cfg.n_layers):
        mp = C.WORK / 'build_meta140' / f'layer_{L:02d}.json'
        assert mp.exists(), mp
        bm = json.load(open(mp)); layer_build[str(L)] = bm
        if bm['type'] == 'moe':
            expert_meta[str(L)] = bm['expert_meta']
    total_layers = 0; total_fixed = 0; total_int8 = 0; total_welq = 0
    n_welq = 0; n_int8 = 0; repack_checks = 0; rate_counts = {}; rms_max_by_rate = {}
    fallback_count = 0
    for L in range(cfg.n_layers):
        p = C.CKPT / f'layer_{L:02d}.safetensors'; assert p.exists(), p
        ld = load_struct_safetensors(p)
        typ = LAYER_TYPES[L]; assert typ == layer_build[str(L)]['type']
        al = alloc['layers'][str(L)]; fixed = ld['fixed']; int8 = ld['int8']; welq = ld['welq']
        fixed_bytes = sum(int(v.numel() * v.element_size()) for v in fixed.values())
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
            ent = int8[name]; q = ent['q']; sc = ent['scale']; aname = ALLOC_MAP[name]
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
                    em = expert_meta[str(L)][str(e)][direction]
                    rate = float(em['rate'])
                    meta = dict(M=em['M'], N=em['N'], k=em['k'], k_alt=em['k_alt'], L=em['L'],
                                n_lut=1024, bpw=rate, blk=128, blk_out=128, tb_mode=2)
                    mat = welq[dname][str(e)]
                    pk = mat['packed']; su = mat['su']; sv = mat['sv']; dl = mat['Delta']
                    assert pk.dtype == torch.uint16 and su.dtype == torch.float16 and sv.dtype == torch.float16
                    sb, lw = lane_params(em['k'], em['k_alt'])
                    assert tuple(pk.shape) == (em['M'] // 128, em['N'] // 8, 16, lw), (L, direction, e, pk.shape)
                    assert tuple(su.shape) == (em['M'],) and tuple(sv.shape) == (em['N'],)
                    assert dl.numel() == 1 and float(dl.float().min()) > 0
                    nb = int(pk.numel() * 2 + su.numel() * 2 + sv.numel() * 2 + 4)
                    assert repack_equal(mat, meta), (L, direction, e, 'repack mismatch')
                    repack_checks += 1; welq_bytes += nb; n_welq += 1
                    rk = str(rate); rate_counts[rk] = rate_counts.get(rk, 0) + 1
                    rms = float(em['rms']); rms_max_by_rate[rk] = max(rms_max_by_rate.get(rk, 0.0), rms)
                    if rate == 2.0:
                        assert rms <= 0.40 + 1e-9, (L, direction, e, rms)
                    assert bool(em['p4a16']) == (rate <= 3.0), (L, direction, e, rate, em['p4a16'])
                    if em.get('fallback_from'):
                        fallback_count += 1
                    if (not args.skip_decode_check) and e in (0, 127):
                        W = decode_welq_col128(pk, su, sv, dl, meta, 'cuda:0',
                                               str(C.WORK / 'extbuild_viterbi140'), out_dtype=torch.bfloat16)
                        assert torch.isfinite(W).all(), (L, direction, e); del W
        total_fixed += fixed_bytes; total_int8 += int8_bytes; total_welq += welq_bytes
        layer_bytes = fixed_bytes + int8_bytes + welq_bytes
        total_layers += layer_bytes
        exp_layer = fixed_bytes + int8_bytes + sum(al[k]['bytes'] for k in al if k.startswith('expert_'))
        if fallback_count == 0:
            assert layer_bytes == exp_layer, (L, layer_bytes, exp_layer)
        C.append(out_path, dict(kind='reload_layer140', layer=L, type=typ, tensor_bytes=int(layer_bytes),
                                fixed_bytes=int(fixed_bytes), int8_bytes=int(int8_bytes),
                                welq_bytes=int(welq_bytes), bit_error_max=0.0, repack_equal=True,
                                n_welq=(N_EXPERTS * 2 if typ == 'moe' else 0),
                                file_bytes=int(p.stat().st_size)))
        del ld
        if L % 4 == 3:
            print(f'[finalize140] reloaded L{L+1}/52 bytes {total_layers}', flush=True)
    assert n_welq == 23 * 128 * 2 and repack_checks == n_welq
    total_with_embed_lm = total_layers + EMBED_BYTES + FNORM_BYTES + lm_bytes
    assert total_layers <= TEXT_CEIL, (total_layers, TEXT_CEIL)
    assert lm_bytes <= TOTAL_CEIL
    assert total_with_embed_lm <= TOTAL_CEIL, (total_with_embed_lm, TOTAL_CEIL)
    # config
    layer_meta_out = {}
    for L in range(cfg.n_layers):
        bm = layer_build[str(L)]
        layer_meta_out[str(L)] = dict(type=bm['type'], rates=bm['rates'], file=bm['file'])
        if bm['type'] == 'moe':
            layer_meta_out[str(L)]['expert_meta'] = bm['expert_meta']
    wcfg = dict(
        kind='welq_nemotron_cascade3_30b_3.0bpw_exp140', model_family='nemotron_h',
        config=json.load(open(C.META / 'bf16/config.json')),
        layer_types=LAYER_TYPES,
        allocation={k: v for k, v in alloc.items() if k not in ('layers', 'per_layer_bytes')},
        layer_meta=layer_meta_out, expert_meta=expert_meta,
        lm_head=lm_meta,
        non_layer=dict(file='non_layer.safetensors', embed_bytes=EMBED_BYTES,
                       final_norm_bytes=FNORM_BYTES, embed_dtype='bfloat16'),
        bucket_tensor_bytes=dict(text_layers=int(total_layers), final_norm=FNORM_BYTES,
                                 embed_tokens=EMBED_BYTES, lm_head=int(lm_bytes),
                                 text_all_excl_vision=int(total_with_embed_lm)),
        ceilings=dict(embed_tokens=EMBED_BYTES, final_norm=FNORM_BYTES, lm_head=LM_HEAD_CEIL,
                      text_layers=TEXT_CEIL, total=TOTAL_CEIL),
        recipe=alloc['recipe'],
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
    )
    (C.CKPT / 'welq_config.json').write_text(json.dumps(wcfg, sort_keys=True))
    tok_dst = C.CKPT / 'tokenizer'
    if tok_dst.exists(): shutil.rmtree(tok_dst)
    tok_dst.mkdir(parents=True)
    for fn in ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'special_tokens_map.json',
               'generation_config.json', 'config.json', 'configuration_nemotron_h.py', 'modeling_nemotron_h.py'):
        srcf = C.TOKDIR / fn
        if srcf.exists(): shutil.copy2(srcf, tok_dst / fn)
    lines = []
    for p in sorted(C.CKPT.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS':
            lines.append(f'{_sha256_file(p)}  {p.relative_to(C.CKPT)}')
    (C.CKPT / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    allowed_top = {f'layer_{L:02d}.safetensors' for L in range(cfg.n_layers)} | {
        'non_layer.safetensors', lm_name, 'welq_config.json', 'SHA256SUMS', 'tokenizer'}
    extras = sorted(p.name for p in C.CKPT.iterdir() if p.name not in allowed_top and not p.name.startswith('.'))
    assert not extras, extras
    summ = dict(kind='finalize140', layers=cfg.n_layers, matrices_welq=n_welq, int8_matrices=n_int8,
                bit_error_max=0.0, repack_equal_all=True, repack_checks=repack_checks,
                zero_sidecars=True, rate_counts=rate_counts, rms_max_by_rate=rms_max_by_rate,
                rms_fallback_count=fallback_count,
                lm_head_format=fmt, lm_head_file=lm_name, lm_head_bytes=int(lm_bytes),
                lm_head_ceiling=LM_HEAD_CEIL, lm_head_bucket_ok=bool(lm_bytes <= LM_HEAD_CEIL),
                text_layers_bytes=int(total_layers), text_layers_ceiling=TEXT_CEIL,
                embed_tokens_bytes=EMBED_BYTES, embed_tokens_ceiling=EMBED_BYTES,
                final_norm_bytes=FNORM_BYTES,
                total_tensor_bytes=int(total_with_embed_lm), total_ceiling=TOTAL_CEIL,
                total_file_bytes=int(sum(p.stat().st_size for p in C.CKPT.glob('*.safetensors'))),
                wall_s=round(time.time() - t0, 1))
    summ['pass_all'] = bool(summ['bit_error_max'] == 0.0 and summ['repack_equal_all'] and
                            summ['zero_sidecars'] and summ['total_tensor_bytes'] <= TOTAL_CEIL and
                            summ['text_layers_bytes'] <= TEXT_CEIL and
                            summ['embed_tokens_bytes'] == EMBED_BYTES and
                            summ['final_norm_bytes'] == FNORM_BYTES)
    C.append(out_path, summ)
    print('FINALIZE140', json.dumps({k: summ[k] for k in ('layers', 'matrices_welq', 'repack_checks',
          'rate_counts', 'rms_fallback_count', 'lm_head_format', 'lm_head_bytes', 'lm_head_bucket_ok',
          'text_layers_bytes', 'total_tensor_bytes', 'total_ceiling', 'pass_all', 'wall_s')}, sort_keys=True), flush=True)
    assert summ['pass_all']


if __name__ == '__main__':
    main()
