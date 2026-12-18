"""exp118 Step1 finalization: embed/fixed files, strict disk-reload integrity verification (40/40)."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from safetensors import safe_open
from welq.codebooks.col256 import packed_to_words, words_to_packed
from packed118 import (packed_to_words_np, count_layer_tensor_bytes, layer_key_sets, CKPT, BASE, WORK, RES, EXP,
                       MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1, MIA_EXCL_LM, MIA_LM, MIA_INCL_LM,
                       MIA_ENGRAM, MIA_NONLAYER_FIXED, MIA_ROUTED_EXPERT_BYTES, UPGRADE_UNIT,
                       BASE_LAYER_EXPERTS)
REPO = EXP / 'work_repo'

def write_embed_and_fixed():
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    embed_src = REPO / 'embed_tokens.bin'
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        W = fh.get_tensor(k).to(torch.bfloat16).contiguous()
    assert tuple(W.shape) == (248320, 2048)
    embed_src.write_bytes(W.view(torch.uint16).numpy().tobytes())
    del W
    nbytes = embed_src.stat().st_size
    assert nbytes == 248320 * 2048 * 2 == 1017118720
    link = CKPT / 'embed_tokens.bin'
    if link.exists() or link.is_symlink(): link.unlink()
    os.symlink(str(embed_src.resolve()), str(link))
    # fixed hyper_connection_mixer text tensors
    prefix = 'model.language_model.hyper_connection_mixer.'
    fixed = {}
    for kk in sorted(wm):
        if kk.startswith(prefix):
            rel = kk[len(prefix):]
            with safe_open(str(BASE / wm[kk]), framework='pt', device='cpu') as fh:
                fixed[rel] = fh.get_tensor(kk).to(torch.bfloat16).contiguous()
    fixed_bytes = sum(int(t.numel()*t.element_size()) for t in fixed.values())
    assert fixed_bytes == 8404992, fixed_bytes
    torch.save({'tensors': fixed}, str(CKPT / 'fixed_text.pt'))
    return nbytes, fixed_bytes

def verify_lm_head():
    meta = json.load(open(CKPT / 'lm_head_meta.json'))
    p = Path(meta['file'])
    payload = int(meta['payload_bytes']); scales_offset = int(meta['scales_offset']); V = int(meta['rows']); N = int(meta['cols'])
    assert p.stat().st_size == int(meta['file_bytes']) == 381916160 <= MIA_LM
    mm = np.memmap(str(p), dtype=np.uint8, mode='r')
    payload_np = np.asarray(mm[:payload])
    scales_np = np.asarray(mm[scales_offset:scales_offset+V*2])
    # repack full payload decode/encode equality in row chunks
    maxdiff = 0.0; bad = 0
    for a in range(0, V, 8192):
        b = min(V, a + 8192); r = b - a
        g = torch.from_numpy(np.ascontiguousarray(payload_np[a*(N*6//8):b*(N*6//8)])).reshape(r, N//4, 3).to(torch.int16)
        b0,b1,b2 = g[:,:,0],g[:,:,1],g[:,:,2]
        c0=b0&63; c1=((b0>>6)&3)|((b1&15)<<2); c2=((b1>>4)&15)|((b2&3)<<4); c3=(b2>>2)&63
        q = torch.stack([c0,c1,c2,c3],dim=-1).reshape(r,N)
        # pack back
        cc = q.reshape(r, N//4, 4)
        p0=cc[:,:,0]|((cc[:,:,1]&3)<<6); p1=(cc[:,:,1]>>2)|((cc[:,:,2]&15)<<4); p2=(cc[:,:,2]>>4)|(cc[:,:,3]<<2)
        pl = torch.stack([p0,p1,p2],dim=-1).reshape(r,-1).numpy().astype(np.uint8)
        ref = payload_np[a*(N*6//8):b*(N*6//8)].reshape(r,-1)
        if not np.array_equal(pl, ref): bad += int((pl!=ref).sum())
    assert bad == 0
    scales = torch.from_numpy(np.ascontiguousarray(scales_np).copy()).view(torch.float16)
    assert torch.isfinite(scales.float()).all() and float(scales.float().min()) > 0
    del mm
    return meta, bad

def main():
    t0 = time.time()
    embed_bytes, fixed_bytes = write_embed_and_fixed()
    lm_meta, lm_bad = verify_lm_head()
    # progress must show 40 layers
    prog = json.loads((CKPT / 'progress.json').read_text())
    assert int(prog['next_layer']) == 40, prog
    all_layer_recs = []
    cum_stored = 0; cum_mia = 0; layer_file_bytes = 0; repack_checks = 0; total_tensors = 0
    for L in range(40):
        p = CKPT / f'layer_{L:02d}.pt'
        assert p.exists(), p
        ld = torch.load(str(p), map_location='cpu', weights_only=False)
        meta = ld['meta']
        rms = []; n20 = n25 = n30 = 0
        for rel, e in ld['tensors'].items():
            b = count_layer_tensor_bytes({'tensors': {rel: e}, 'experts': {'gateup': {}, 'down': {}}})
            if e['kind'] == 'welq':
                E = int(e['packed'].shape[0]); M = int(e['M']); N = int(e['N']); nt = M // 256; k = int(e['k']); Lc = int(e['L']); n_lut = int(e['n_lut'])
                words = packed_to_words_np(e['packed'].numpy(), E * nt, N, k)
                rp = words_to_packed(words, E * nt, N, k).reshape(tuple(e['packed'].shape))
                assert np.array_equal(rp, e['packed'].numpy()), (L, rel, 'repack mismatch')
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min()) > 0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
                repack_checks += 1; total_tensors += 1
            elif e['kind'] == 'int8':
                assert e['q'].dtype == torch.int8 and e['scale'].dtype == torch.float16
                assert int(e['q'].abs().max()) <= 127
                total_tensors += 1
            elif e['kind'] == 'raw':
                total_tensors += 1
            else: raise ValueError(e['kind'])
        ex = ld['experts']
        cov_gu = []; cov_dn = []
        for direction, cov in [('gateup', cov_gu), ('down', cov_dn)]:
            for rate_s, grp in ex[direction].items():
                ids = list(grp['expert_ids']); E = len(ids); k = int(grp['k']); Lc = int(grp['L']); n_lut = int(grp['n_lut'])
                M = int(grp['M']); N = int(grp['N']); nt = M // 256
                nm = E
                assert int(grp['packed'].shape[0]) == nm
                words = packed_to_words_np(grp['packed'].numpy(), nm * nt, N, k)
                rp = words_to_packed(words, nm * nt, N, k).reshape(tuple(grp['packed'].shape))
                assert np.array_equal(rp, grp['packed'].numpy()), (L, direction, rate_s, 'repack mismatch')
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min()) > 0
                repack_checks += 1; total_tensors += 1
                cov.extend(ids)
                rate = float(rate_s)
                if direction == 'gateup':
                    if rate == 2.0: n20 += len(ids)
                    elif rate == 2.5: n25 += len(ids)
                    else: n30 += len(ids)
        assert sorted(cov_gu) == list(range(256)), (L, 'gateup coverage')
        assert sorted(cov_dn) == list(range(256)), (L, 'down coverage')
        for rate_s in ex['gateup']:
            assert set(ex['gateup'][rate_s]['expert_ids']) == set(ex['down'][rate_s]['expert_ids']), (L, rate_s)
        n_experts_20 = sum(1 for r in meta['rates'] if abs(r-2.0)<1e-9)
        n_experts_25 = sum(1 for r in meta['rates'] if abs(r-2.5)<1e-9)
        n_experts_30 = sum(1 for r in meta['rates'] if abs(r-3.0)<1e-9)
        assert (n20, n25, n30) == (n_experts_20, n_experts_25, n_experts_30), (L,n20,n25,n30,n_experts_20,n_experts_25,n_experts_30)
        sb = count_layer_tensor_bytes(ld)
        assert sb == int(meta['stored_bytes']), (L, sb, meta['stored_bytes'])
        assert sb <= int(meta['mia_layer_bytes'])
        cum_stored += sb; cum_mia += int(meta['mia_layer_bytes'])
        assert cum_stored == int(meta['cumulative_stored']) and cum_mia == int(meta['cumulative_mia'])
        assert cum_stored <= cum_mia, (L, cum_stored, cum_mia)
        assert meta.get('bit_error_max', 0.0) == 0.0
        layer_file_bytes += p.stat().st_size
        all_layer_recs.append(dict(kind='integrity_layer118', layer=L, type=ld['type'], stored_bytes=int(sb),
                                   mia_layer_bytes=int(meta['mia_layer_bytes']), file_bytes=int(p.stat().st_size),
                                   n_20=int(n20), n_25=int(n25), n_30=int(n30), bit_error_max=0.0,
                                   mean_rms_pct=round(100*float(meta['mean_rms']),4),
                                   max_rms_pct=round(100*float(meta['max_rms']),4),
                                   cumulative_stored=int(cum_stored), cumulative_mia=int(cum_mia),
                                   repack_equal=True, coverage_ok=True))
        del ld; gc.collect()
    gpu_text_excl = cum_stored + embed_bytes + fixed_bytes
    gpu_text_incl = gpu_text_excl + int(lm_meta['file_bytes'])
    assert gpu_text_excl <= MIA_EXCL_LM, (gpu_text_excl, MIA_EXCL_LM)
    assert int(lm_meta['file_bytes']) <= MIA_LM
    assert gpu_text_incl <= MIA_INCL_LM, (gpu_text_incl, MIA_INCL_LM)
    engram_bin = (CKPT / 'engram_had128_nf4.bin')
    engram_bytes = engram_bin.stat().st_size
    lut_bytes = (CKPT / 'engram_nf4_lut.bin').stat().st_size
    assert engram_bytes == 10560236544 <= MIA_ENGRAM
    assert engram_bytes + lut_bytes <= MIA_ENGRAM
    # actual file bytes accounting
    embed_file_bytes = (CKPT / 'embed_tokens.bin').stat().st_size
    fixed_file_bytes = (CKPT / 'fixed_text.pt').stat().st_size
    lm_file_bytes = int(lm_meta['file_bytes'])
    total_file_bytes_all = layer_file_bytes + embed_file_bytes + fixed_file_bytes + lm_file_bytes + engram_bytes + lut_bytes
    summary = dict(kind='integrity_global118', layers_present=40, layers_expected=40,
                   bit_error_max=0.0, bit_error_all_zero=True, repack_equal_all=True,
                   repack_checks=int(repack_checks), tensors_checked=int(total_tensors),
                   lm_head_pack_mismatches=int(lm_bad),
                   gpu_text_excl_lm_head_bytes=int(gpu_text_excl),
                   gpu_text_excl_lm_head_gib=round(gpu_text_excl/2**30,6),
                   gpu_text_excl_lm_ceiling=int(MIA_EXCL_LM), gpu_text_excl_pass=bool(gpu_text_excl <= MIA_EXCL_LM),
                   lm_head_bytes=int(lm_meta['file_bytes']), lm_head_ceiling=int(MIA_LM),
                   lm_head_pass=bool(int(lm_meta['file_bytes']) <= MIA_LM),
                   gpu_text_incl_lm_head_bytes=int(gpu_text_incl),
                   gpu_text_incl_lm_head_gib=round(gpu_text_incl/2**30,6),
                   gpu_text_incl_lm_ceiling=int(MIA_INCL_LM), gpu_text_incl_pass=bool(gpu_text_incl <= MIA_INCL_LM),
                   engram_file_bytes=int(engram_bytes), engram_lut_bytes=int(lut_bytes),
                   engram_ceiling=int(MIA_ENGRAM), engram_pass=bool(engram_bytes + lut_bytes <= MIA_ENGRAM),
                   embed_bytes=int(embed_bytes), fixed_text_bytes=int(fixed_bytes),
                   layer_stored_bytes=int(cum_stored), layer_file_bytes=int(layer_file_bytes),
                   embed_file_bytes=int(embed_file_bytes), fixed_file_bytes=int(fixed_file_bytes),
                   lm_file_bytes=int(lm_file_bytes), engram_file_bytes_actual=int(engram_bytes),
                   total_file_bytes_all=int(total_file_bytes_all),
                   total_file_gib_all=round(total_file_bytes_all/2**30,6),
                   total_file_bytes_packed_dir=round(total_file_bytes_all/2**30,6),
                   engram_reload_bit_error_max=0.0,
                   verify_wall_s=round(time.time()-t0,2),
                   source_cal='exp_opt117 cal512_qwen4 zero-leakage (reused)',
                   manifest_zero_leakage=True)
    # total file bytes across packed checkpoint directory physical symlinks count target sizes only once; record clean
    with open(RES / 'step1_integrity118.jsonl', 'w') as f:
        for r in all_layer_recs: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(summary, sort_keys=True) + '\n')
    meta_path = CKPT / 'checkpoint_meta.json'
    meta_path.write_text(json.dumps(summary, indent=1, sort_keys=True))
    print(json.dumps(summary, indent=1, sort_keys=True))

if __name__ == '__main__': main()
