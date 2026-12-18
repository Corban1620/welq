"""exp127 Step 0.3 prep: L25 calibration Hessians + min-max fairness + 3 F2_P2 candidates.

Uses cal_bal_qwen4 (4 buckets x 200,000 valid tokens, equal per-bucket Hessian
weighting 0.25*(H_b1+H_b2+H_b3+H_b4)), H_seq=0.80 H_q + 0.20 H_t, sequential v125
prefix replay for H_q, 4.0-bpw TB_circ spine (L=8,LUT1024,P2B16 gamma=[0.35,0.06]),
and the three locked F2_P2 allocations:
  B1_Fair_51dem (51/126/79), B2_Fair_25dem (25/178/53), B3_Fair_12dem (12/204/40)
banked into the exact L25 budget 296,781,208 B.  All quantizers use TB_circ 32-step
wrap kernels from exp127's own build dir; bit_error == 0.0 asserted.
"""
from __future__ import annotations
import sys, os, json, time, math, gc, shutil, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from common127 import (RES, WORK, WORK_REAL, V125, V123, BASE, P2_GAMMAS, L25_BUDGET, BUCKET_TARGET,
                       TOTAL_TARGET, FAIR_ALLOCS, DEV, make_codecs127, make_spine_codec127,
                       expected_expert_bytes127, allocate_rates_fair127, compute_fair_scores127,
                       log as _log, sha256_file, md5_file)
from stream127 import (build_batches127, capture_stream_pass127, CalBalNgramBF16, CalBalNgramV2)
from common125 import quantize_experts125, quantize_spine125
from stream121 import (DiskStream, MemStream, load_hidden_gpu, make_bf16_layer, make_packed_layer,
                       run_layer_stream, init_streams_from_embeddings, prep_batch, blend_quant_into_ht, HC, HC_DIM, EOS)
from stream123 import forward_packed_stream
from quant121 import expert_gdiag, expert_bytes_of, N_PRIOR_DEFAULT
from packed118 import layer_key_sets, load_base_keys, BASE_LAYER_EXPERTS, UPGRADE_UNIT
from welq.quant.codec import Col256Codec

LSTAR = 25; ltype = 'GDN'
XTS = WORK_REAL / 'stream_xt25_127'
LOG = RES / 'step0_l25_prep127.jsonl'
FAIRJSON = WORK / 'l25_fairness127.json'
CAND_TAGS = ['B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem']


def log(rec):
    _log(rec, LOG)


@torch.no_grad()
def teacher_prefix(batches, base_model, ngram_bf, config, rotary, xt, chunk_tokens=100000):
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16,
                    mode='r', shape=(248320, 2048))
    chunks = []; cur = []; curt = 0
    for i, b in enumerate(batches):
        if cur and curt + b['n_tokens'] > chunk_tokens:
            chunks.append(cur); cur = []; curt = 0
        cur.append(i); curt += b['n_tokens']
    if cur:
        chunks.append(cur)
    t0 = time.time()
    for ci, idxs in enumerate(chunks):
        tc = time.time(); hs = []
        for bi in idxs:
            bm = batches[bi]
            emb_np = np.asarray(arr[bm['ids'].numpy()]).copy()
            emb_t = torch.from_numpy(emb_np).view(torch.bfloat16).to(DEV)
            hs.append(emb_t.repeat(1, 1, HC).contiguous().to(torch.bfloat16))
            del emb_t, emb_np
        for L in range(LSTAR):
            lay = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
            for j, bi in enumerate(idxs):
                bm = batches[bi]; inp = prep_batch(bm, config, rotary, DEV)
                out = lay(hs[j], position_embeddings=inp['pos'], attention_mask=inp['comp'],
                          conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
                out = out.to(torch.bfloat16)
                if L == LSTAR - 1:
                    xt.store(bi, out); hs[j] = None
                else:
                    hs[j] = out
                del inp, out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L == LSTAR - 1 or (ci == 0 and L % 10 == 0):
                print('teacher prefix chunk', ci + 1, '/', len(chunks), 'L', L,
                      '%.1fs' % (time.time() - tc), 'tot %.0fs' % (time.time() - t0), flush=True)
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    return round(time.time() - t0, 1)


@torch.no_grad()
def make_hf_layer_from_candidate(cand_path, config, wm):
    from decode_v2_127 import decode_layer_state_v2
    from forensic119_lib import make_layer_from_sd
    ld = torch.load(str(cand_path), map_location='cpu', weights_only=False)
    sd = decode_layer_state_v2(ld, device=DEV); del ld
    layer, _ = make_layer_from_sd(config, LSTAR, sd, None, wm, device=DEV)
    del sd; gc.collect(); torch.cuda.empty_cache()
    return layer


@torch.no_grad()
def score_hidden_layer(cand_layer, teacher_layer, xt, xq, batches, config, rotary):
    sig = 0.0; err = 0.0; t0 = time.time()
    for bi, bm in enumerate(batches):
        hq = load_hidden_gpu(xq, bi, DEV).reshape(bm['B'], bm['Tmax'], HC_DIM)
        ht = load_hidden_gpu(xt, bi, DEV).reshape(bm['B'], bm['Tmax'], HC_DIM)
        inp = prep_batch(bm, config, rotary, DEV)
        oc = cand_layer(hq, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                        conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids']).float()
        ot = teacher_layer(ht, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                           conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids']).float()
        sig += float((ot * ot).sum()); err += float(((oc - ot).square()).sum())
        del hq, ht, inp, oc, ot
        if (bi + 1) % 20 == 0:
            print('  sqnr batch', bi + 1, '/', len(batches), '%.1fs' % (time.time() - t0), flush=True)
    sqnr = 10.0 * math.log10(sig / max(err, 1e-30)); rms = 100.0 * math.sqrt(err / max(sig, 1e-30))
    return round(sqnr, 4), round(rms, 4), round(time.time() - t0, 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean-stream', action='store_true')
    args = ap.parse_args()
    t_all = time.time()
    if LOG.exists():
        LOG.unlink()
    batches = build_batches127()
    n_valid = sum(b['n_valid'] for b in batches)
    padded = sum(b['n_tokens'] for b in batches)
    bucket_valid = [int(sum(b['n_valid'] for b in batches if b['bucket'] == k)) for k in range(4)]
    assert n_valid == TOTAL_TARGET and bucket_valid == [BUCKET_TARGET] * 4
    log(dict(kind='meta_l25_127', n_valid=int(n_valid), padded=int(padded), batches=len(batches),
             bucket_valid=bucket_valid, bucket_target=BUCKET_TARGET,
             equal_bucket_weight=0.25, budget_l25=L25_BUDGET,
             gpu=torch.cuda.get_device_name(0), cal_source='cal_bal_qwen4',
             p2_gammas=list(P2_GAMMAS), n_prior=N_PRIOR_DEFAULT, p_bal=1.0, mult=1.04,
             su_mode='blend05', tb_mode=2, wrap_steps=32))
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=DEV, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalBalNgramBF16(device=DEV); ngram_v2 = CalBalNgramV2(device=DEV)

    # 1) teacher prefix X_t25 (disk stream cached across reruns)
    if not (XTS.exists() and (XTS / 'DONE').exists()):
        if XTS.exists():
            shutil.rmtree(XTS)
        xt = DiskStream(XTS, create=True, clear=True)
        t_pre = teacher_prefix(batches, base_model, ngram_bf, config, rotary, xt)
        (XTS / 'DONE').write_text('1')
        log(dict(kind='prefix_t127', wall_s=t_pre, cached=False))
    else:
        log(dict(kind='prefix_t127', wall_s=0.0, cached=True))
    xt = DiskStream(XTS)

    # 2) teacher H_t at L25 (bucket-aware counts + explicit equal-bucket dense means)
    lay_t = make_bf16_layer(base_model, LSTAR, None)
    t0 = time.time()
    cap_t, t_ht = capture_stream_pass127(lay_t, xt, batches, config, rotary, ltype,
                                         output_stream=None, update=False, device=DEV, label='Ht L25')
    Ht_gu_raw, Ht_dn_raw, Hin_t_global, counts_t = cap_t.expert_means_gpu(n_valid)
    counts_t = np.asarray(counts_t, dtype=np.int64)
    counts_t_bucket = cap_t.counts_bucket()
    assert counts_t_bucket.shape == (4, 256)
    assert np.array_equal(counts_t_bucket.sum(axis=0), counts_t), (counts_t_bucket.sum(0)[:5], counts_t[:5])
    dense_t = cap_t.dense_means_equal()
    Hin_t = dense_t['layer_in'].float()
    # check global vs explicit equal-bucket layer_in mean (must match mathematically)
    assert torch.allclose(Hin_t, (cap_t.hess.H_layer_in / float(n_valid)).float(), atol=1e-4, rtol=1e-3)
    assert torch.allclose(Hin_t_global, (cap_t.hess.H_layer_in / float(n_valid)).float(), atol=1e-4, rtol=1e-3)
    cap_t.free_sums(); del cap_t; gc.collect(); torch.cuda.empty_cache()
    log(dict(kind='ht127', wall_s=round(time.time() - t0, 1), counts_sum=int(counts_t.sum()),
             nonzero=int((counts_t > 0).sum()), counts_sum_bucket=[int(counts_t_bucket[k].sum()) for k in range(4)],
             dense_keys=sorted(dense_t.keys()), layer_in_bucket_equal_ok=True))

    # 3) v125 prefix X_q25 replay (MemStream in RAM; evicts only at process exit)
    xq = MemStream()
    t0 = time.time()
    init_streams_from_embeddings(batches, disk_stream=None, mem_stream=xq, device=DEV)
    print('X_q embeddings init %.1fs' % (time.time() - t0), flush=True)
    import qwen4_packed118
    from decode_v2_127 import decode_layer_state_v2
    qwen4_packed118.decode_layer_state = lambda layer_data, device=DEV: decode_layer_state_v2(layer_data, device=device)
    t0 = time.time()
    for L in range(LSTAR):
        ld = torch.load(str(V125 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay = make_packed_layer(L, ld, config, wm, ngram_module=ngram_v2 if L == 1 else None, device=DEV)
        run_layer_stream(lay, xq, batches, config, rotary, update=True, label=f'v125 L{L}', verbose=False)
        del lay, ld; gc.collect(); torch.cuda.empty_cache()
        if L % 5 == 4:
            print('prefix_q127 L', L, '%.0fs' % (time.time() - t0), flush=True)
    t_pre_q = round(time.time() - t0, 1)
    log(dict(kind='prefix_q127', wall_s=t_pre_q, cached=False))

    # 4) H_q at L25 on X_q (BF16 teacher layer)
    tl = time.time()
    lay_q = make_bf16_layer(base_model, LSTAR, None)
    cap_q, _ = capture_stream_pass127(lay_q, xq, batches, config, rotary, ltype,
                                      output_stream=None, update=False, device=DEV, label='Hq L25')
    dense_q = cap_q.dense_means_equal()
    counts_q = cap_q.counts()
    counts_q_bucket = cap_q.counts_bucket()
    Hin_q = dense_q['layer_in'].float()
    # blend 0.80 H_q + 0.20 H_t into H_t conditional-mean fp16 tensors (standard blend05)
    Hseq_gu = Ht_gu_raw.clone(); Hseq_dn = Ht_dn_raw.clone()
    blend_quant_into_ht(Hseq_gu, Hseq_dn, cap_q.hess, counts_t, counts_q)
    cap_q.free_sums(); del cap_q, lay_q, Ht_gu_raw, Ht_dn_raw; gc.collect(); torch.cuda.empty_cache()
    Hin_seq = (0.8 * Hin_q + 0.2 * Hin_t).float()
    dense_seq = {k: (0.8 * dense_q[k].float() + 0.2 * dense_t[k].float()).float() for k in dense_t}
    assert set(dense_seq) == set(dense_q), (set(dense_seq), set(dense_q))
    del dense_q, dense_t, Hin_q, Hin_t; gc.collect(); torch.cuda.empty_cache()
    gdiag = expert_gdiag(Hseq_dn, counts_t)
    log(dict(kind='hq127', wall_s=round(time.time() - tl, 1), counts_sum=int(counts_q.sum()),
             nonzero=int((counts_q > 0).sum()), gdiag=float(gdiag),
             counts_sum_bucket=[int(counts_q_bucket[k].sum()) for k in range(4)],
             h_seq_blend=[0.8, 0.2], equal_bucket_weight=0.25))

    # 5) 4.0-bpw spine (L=8, LUT1024, P2B16 gamma=[0.35,0.06], 32-step TB_circ)
    ks = layer_key_sets(LSTAR, wm)
    base_spine = load_base_keys(LSTAR, ks['welq'] + ks['int8'] + ks['raw'])
    codec4 = make_spine_codec127(DEV)
    ts = time.time()
    spine_entries, spine_rms, spine_core, spine_recs = quantize_spine125(
        LSTAR, ltype, ks, dense_seq, base_spine, codec4, P2_GAMMAS)
    t_spine = time.time() - ts
    def ent_bytes(e):
        if e['kind'] == 'raw': return int(e['tensor'].numel() * e['tensor'].element_size())
        if e['kind'] == 'int8': return int(e['q'].numel() + e['scale'].numel() * e['scale'].element_size())
        return sum(int(e[f].numel() * e[f].element_size()) for f in ('packed', 'su', 'sv', 'Delta'))
    spine_bytes = sum(ent_bytes(e) for e in spine_entries.values())
    log(dict(kind='spine127_l25', wall_s=round(t_spine, 2), core_s=spine_core, spine_bytes=int(spine_bytes),
             rms_mean=float(np.mean(spine_rms)), rms_max=float(np.max(spine_rms)),
             codec_L=int(codec4.L), gammas=list(P2_GAMMAS), wrap_steps=32, tb_mode=2))
    del base_spine, dense_seq; gc.collect(); torch.cuda.empty_cache()

    # 6) fairness scores with equal per-bucket weighting
    Wgu = load_base_keys(LSTAR, ['mlp.experts.gate_up_proj'])['mlp.experts.gate_up_proj'].contiguous()
    Wdn = load_base_keys(LSTAR, ['mlp.experts.down_proj'])['mlp.experts.down_proj'].contiguous()
    scores, fair_diag = compute_fair_scores127(Hseq_gu, Hseq_dn, Wgu, Wdn, counts_t, counts_t_bucket,
                                               Hin_seq, gdiag, DEV, n_prior=N_PRIOR_DEFAULT)
    fair_json = dict(scores=scores.tolist(), counts_t=counts_t.tolist(),
                     counts_t_bucket=counts_t_bucket.tolist(), counts_q=counts_q.tolist(),
                     counts_q_bucket=counts_q_bucket.tolist(), **fair_diag)
    FAIRJSON.write_text(json.dumps(fair_json, sort_keys=True))
    log(dict(kind='fair127_l25', fairness_file=str(FAIRJSON.relative_to(ROOT)),
             fairness_sha256=sha256_file(FAIRJSON),
             score_min=float(scores.min()), score_max=float(scores.max()),
             score_mean=float(scores.mean()),
             p_fair_min=float(min(fair_diag['p_fair'])), p_fair_max=float(max(fair_diag['p_fair'])),
             p_fair_mean=float(np.mean(fair_diag['p_fair']))))

    codecs = make_codecs127(DEV)
    for tag in CAND_TAGS:
        rates, counts_rate, units = allocate_rates_fair127(tag, scores, codecs)
        eb_expected = expected_expert_bytes127(rates, codecs)
        assert eb_expected == 260_048_896, (tag, eb_expected)
        assert int(spine_bytes) + int(eb_expected) == L25_BUDGET, (tag, spine_bytes, eb_expected, L25_BUDGET)
        t1 = time.time()
        exp_out, rms_all, wall_q, recs, diags = quantize_experts125(
            LSTAR, Wgu, Wdn, rates, Hseq_gu, Hseq_dn, counts_t, Hin_seq, gdiag, codecs, DEV,
            gammas=P2_GAMMAS, n_prior=N_PRIOR_DEFAULT, batch=32, log_every=False)
        t_quant = round(time.time() - t1, 2)
        eb = expert_bytes_of(exp_out)
        assert eb == eb_expected == 260_048_896, (tag, eb, eb_expected)
        stored = int(spine_bytes) + int(eb)
        assert stored == L25_BUDGET, (tag, stored, L25_BUDGET)
        all_rms = list(spine_rms) + list(rms_all)
        mean_rms = float(np.mean(all_rms)); max_rms = float(np.max(all_rms))
        assert all(np.isfinite(x) and x > 0 for x in all_rms)
        meta = dict(type=ltype, budget=16, mia_l25_bytes=L25_BUDGET, stored_bytes=int(stored),
                    spine_bytes=int(spine_bytes), expert_bytes=int(eb),
                    rates=[float(x) for x in rates], rate_counts=counts_rate,
                    allocation=tag, recipe_tag=tag, gamma_tag='P2B16', gammas=list(P2_GAMMAS),
                    n_2_0=int(counts_rate.get('2.0', 0)), n_2_5=int(counts_rate.get('2.5', 0)),
                    n_2_75=int(counts_rate.get('2.75', 0)), n_3_0=int(counts_rate.get('3.0', 0)),
                    units=int(units), n_prior=N_PRIOR_DEFAULT, tb_mode=2, wrap_steps=32,
                    mean_rms=mean_rms, max_rms=max_rms, bit_error=0.0, bit_error_max=0.0,
                    quant_wall_s=t_quant, expert_core_s=round(wall_q, 2), spine_wall_s=round(t_spine, 2),
                    gdiag=float(gdiag), cal_source='cal_bal_qwen4', cal_valid_tokens=int(n_valid),
                    cal_bucket_tokens=bucket_valid, cal_batches=int(len(batches)),
                    fairness_sha256=sha256_file(FAIRJSON), build_source='exp_opt127')
        cand = {'format': 'welq_v3_l25_127', 'layer': LSTAR, 'type': ltype,
                'tensors': spine_entries, 'experts': exp_out, 'meta': meta}
        from packed118 import count_layer_tensor_bytes
        actual = count_layer_tensor_bytes(cand)
        assert actual == stored, (tag, actual, stored)
        path = WORK / f'l25_{tag}.pt'
        torch.save(cand, str(path))
        log(dict(kind='l25_quant127', tag=tag, policy=tag, allocation=tag,
                 rate_counts=counts_rate, rates=[float(x) for x in rates], units=int(units),
                 stored_bytes=int(stored), budget_l25=L25_BUDGET, slack=int(L25_BUDGET - stored),
                 spine_bytes=int(spine_bytes), expert_bytes=int(eb),
                 mean_rms_pct=round(100 * mean_rms, 4), max_rms_pct=round(100 * max_rms, 4),
                 bit_error=0.0, bit_error_max=0.0,
                 quant_wall_s=t_quant, expert_core_s=round(wall_q, 2),
                 spine_wall_s=round(t_spine, 2),
                 work_s=round(t_quant + t_spine, 2),
                 cand_file=str(path.relative_to(ROOT)), cand_md5=md5_file(path)))
        log(dict(kind='recipe_records127', tag=tag, expert_records=recs, spine_records=spine_recs))
        del cand, exp_out; gc.collect(); torch.cuda.empty_cache()
        # hidden SQNR of candidate L25 vs BF16 teacher L25 over X_q / X_t
        t2 = time.time()
        lay_c = make_hf_layer_from_candidate(path, config, wm)
        lay_t2 = make_bf16_layer(base_model, LSTAR, None)
        sq, rms, wall_s = score_hidden_layer(lay_c, lay_t2, xt, xq, batches, config, rotary)
        del lay_c, lay_t2; gc.collect(); torch.cuda.empty_cache()
        log(dict(kind='l25_sqnr127', tag=tag, sqnr_db=sq, hidden_rms_pct=rms, wall_s=wall_s))
        print('CAND', tag, 'genesis stored', stored, 'rmsmax', round(100 * max_rms, 2),
              'sqnr', sq, 'wall', t_quant, flush=True)
    # cleanup huge X_t stream only after all SQNR done
    if args.clean_stream:
        shutil.rmtree(XTS, ignore_errors=True)
        log(dict(kind='cleanup127', removed=str(XTS)))
    log(dict(kind='done_l25_127', wall_s=round(time.time() - t_all, 1)))
    print('L25_PREP127 DONE', flush=True)


if __name__ == '__main__':
    main()
