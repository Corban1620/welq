"""exp120 Step 0.2: one-layer real V2-Col256 requant proof on worst L20-29 layer (L*=25).

Teacher H_t: chunk-major BF16 layers 0..L*-1 and Hessian capture at L* directly on GPU
(no full X_t disk stream; hidden chunk resident on GPU, base layer loaded once per chunk).
Quant H_q: layer-major v118 packed prefix 0..L*-1 on compressed X_q MemStream, then
capture H_q at L* using the BF16 teacher layer.  H_seq = 0.8 H_q + 0.2 H_t.
Quantizes L* experts twice (R1 n_prior=2048 same rates; R2 n_prior=4096 error-proxy
allocation same units); v118 spine copied unchanged; zero sidecars.
"""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts'))
import numpy as np, torch
from stream120 import (build_batches, MemStream, init_streams_from_embeddings, load_hidden_gpu,
                       make_bf16_layer, make_packed_layer, run_layer_stream, HessCapture,
                       blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       V118, BASE, WORK, RES, chk_tensor_bytes, prep_batch, EOS, HC)
from quant120 import (make_codecs_exp, expert_gdiag, compute_scores, allocate_rates,
                      quantize_experts, expert_bytes_of, N_PRIOR_DEFAULT)

EXPKEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']

@torch.no_grad()
def teacher_prefix_capture_chunked(Lstar, batches, base_model, ngram_bf, config, rotary, dev='cuda:0',
                                   chunk_tokens=150000):
    """Chunk-major teacher layers 0..Lstar-1 writing X_t(Lstar) to a compressed RAM
    MemStream (single stream ~11.5GB, available RAM fits), then layer-major H_t capture
    from that stream with the Hessian accumulator resident on GPU."""
    from stream120 import ROOT
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16,
                    mode='r', shape=(248320, 2048))
    xmem = MemStream()
    chunks = []; cur = []; curt = 0
    for i, b in enumerate(batches):
        if cur and curt + b['n_tokens'] > chunk_tokens:
            chunks.append(cur); cur = []; curt = 0
        cur.append(i); curt += b['n_tokens']
    if cur: chunks.append(cur)
    t0 = time.time()
    for ci, idxs in enumerate(chunks):
        tc = time.time()
        hs = []
        for bi in idxs:
            bm = batches[bi]
            emb_np = np.asarray(arr[bm['ids'].numpy()]).copy()
            emb_t = torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
            hs.append(emb_t.repeat(1, 1, HC).contiguous().to(torch.bfloat16))
            del emb_t, emb_np
        for L in range(Lstar):
            lay = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
            for j, bi in enumerate(idxs):
                bm = batches[bi]
                inp = prep_batch(bm, config, rotary, dev)
                out = lay(hs[j], position_embeddings=inp['pos'], attention_mask=inp['comp'],
                          conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
                out = out.to(torch.bfloat16)
                if L == Lstar - 1:
                    xmem.store(bi, out)
                    hs[j] = None
                else:
                    hs[j] = out
                del inp, out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L == Lstar - 1 or (ci == 0 and L % 5 == 0):
                print('  teacher prefix chunk %d/%d L%d done chunk %.1fs total %.0fs' %
                      (ci + 1, len(chunks), L, time.time() - tc, time.time() - t0), flush=True)
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    print('teacher X_t(L*) compressed RAM stream built %.1fs; capturing H_t at L%d' %
          (time.time() - t0, Lstar), flush=True)
    n_valid = sum(b['n_valid'] for b in batches)
    acc = HessCapture(device=dev)
    lay = make_bf16_layer(base_model, Lstar, None)
    acc.attach(lay)
    for bi, bm in enumerate(batches):
        h = load_hidden_gpu(xmem, bi, dev).reshape(bm['B'], bm['Tmax'], 8192)
        inp = prep_batch(bm, config, rotary, dev)
        lay.mlp.experts._valid_t = bm['valid'].to(dev)
        out = lay(h, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                  conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
        del h, out, inp
        if (bi + 1) % 20 == 0:
            print('  H_t capture batch %d/%d %.1fs' % (bi + 1, len(batches), time.time() - t0), flush=True)
    acc.detach(); del lay, xmem
    Ht_gu, Ht_dn, Hin_t, counts_t = acc.finish_means_gpu(n_valid)
    acc.free_sums(); del acc; gc.collect(); torch.cuda.empty_cache()
    return Ht_gu, Ht_dn, Hin_t, counts_t, round(time.time() - t0, 2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', type=int, default=None)
    ap.add_argument('--out-prefix', default='proof')
    args = ap.parse_args()
    t_all = time.time(); dev = 'cuda:0'
    runs = [json.loads(l) for l in open(RES / 'step0_swaps120.jsonl') if l.strip()]
    by = {r['run']: r for r in runs}
    base_kl = by['welq118_base']['overall']['kl_nats_per_token']
    contrib = {L: base_kl - by[f'swap_L{L}']['overall']['kl_nats_per_token'] for L in range(20, 30)}
    Lstar = int(max(contrib, key=lambda k: contrib[k])) if args.layer is None else int(args.layer)
    print('Lstar', Lstar, 'contrib', {k: round(v, 6) for k, v in contrib.items()}, flush=True)
    batches = build_batches()
    n_valid = sum(b['n_valid'] for b in batches)
    print('batches', len(batches), 'valid', n_valid, 'padded', sum(b['n_tokens'] for b in batches), flush=True)
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalLongNgramBF16(device=dev)
    ngram_nf = CalLongNgramNF4(device=dev)
    # ---- Teacher H_t via chunk-major prefix + capture at Lstar ----
    Ht_gu, Ht_dn, Hin_t, counts_t, t_teacher = teacher_prefix_capture_chunked(
        Lstar, batches, base_model, ngram_bf, config, rotary, dev=dev, chunk_tokens=300000)
    print('teacher prefix+capture done %.1fs counts sum %d nonzero %d' %
          (t_teacher, int(counts_t.sum()), int((counts_t > 0).sum())), flush=True)
    # ---- Quant H_q via v118 layer-major MemStream X_q ----
    tl = time.time()
    xq = MemStream()
    init_streams_from_embeddings(batches, disk_stream=None, mem_stream=xq, device=dev)
    print('X_q init %.1fs' % (time.time() - tl), flush=True)
    for L in range(Lstar):
        tl = time.time()
        ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay = make_packed_layer(L, ld, config, wm, ngram_module=ngram_nf if L == 1 else None, device=dev)
        run_layer_stream(lay, xq, batches, config, rotary, update=True, label=f'v118 L{L}', verbose=True)
        del lay, ld; gc.collect(); torch.cuda.empty_cache()
        rec = dict(kind='proof_prefix120', layer=L, quant_layer_s=round(time.time() - tl, 2),
                   elapsed=round(time.time() - t_all, 1))
        with open(RES / 'proof_progress120.jsonl', 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('X_q PREFIX L', L, 'wall %.1fs elapsed %.0fs' % (time.time() - tl, time.time() - t_all), flush=True)
    tl = time.time()
    lay = make_bf16_layer(base_model, Lstar, None)
    acc_q = HessCapture(device=dev); acc_q.attach(lay)
    run_layer_stream(lay, xq, batches, config, rotary, update=False, valid_t=True,
                     label=f'Hq L{Lstar}', verbose=True)
    acc_q.detach()
    counts_q = acc_q.counts.astype(np.int64).copy()
    print('captured H_q %.1fs counts sum %d nonzero %d' %
          (time.time() - tl, int(counts_q.sum()), int((counts_q > 0).sum())), flush=True)
    vt = torch.from_numpy(counts_t > 0).to(dev); vq = torch.from_numpy(counts_q > 0).to(dev)
    both = vt & vq
    def rel_rms(Ht, Hq_sum, counts_q, both):
        cq = torch.from_numpy(counts_q.astype(np.float32)).to(dev).clamp_min(1.0)[:, None, None]
        rel_sq = 0.0; rel_n = 0
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16); m = both[e0:e1]
            if not m.any(): continue
            ht = Ht[e0:e1][m].float(); hq = (Hq_sum[e0:e1] / cq[e0:e1])[m]
            num = (hq - ht).square().sum(dim=(1, 2)).sqrt()
            den = ht.square().sum(dim=(1, 2)).sqrt().clamp_min(1e-30)
            r = num / den
            rel_sq += float(r.square().sum()); rel_n += int(r.numel())
        return round((rel_sq / max(rel_n, 1)) ** 0.5, 6), rel_n
    hq_ht_gu_rel, n_rel = rel_rms(Ht_gu, acc_q.H_ex, counts_q, both)
    hq_ht_dn_rel, _ = rel_rms(Ht_dn, acc_q.H_exd, counts_q, both)
    Hin_q = (acc_q.H_layer_in / float(n_valid)).float()
    Hin_seq = (0.8 * Hin_q + 0.2 * Hin_t).float()
    blend_quant_into_ht(Ht_gu, Ht_dn, acc_q, counts_t, counts_q)
    acc_q.free_sums(); del acc_q, lay, xq; gc.collect(); torch.cuda.empty_cache()
    Hgu, Hdn = Ht_gu, Ht_dn
    # ---- quantize R1 / R2 ----
    v118_ld = torch.load(str(V118 / f'layer_{Lstar:02d}.pt'), map_location='cpu', weights_only=False)
    vmeta = v118_ld['meta']
    from packed118 import load_base_keys
    ex = load_base_keys(Lstar, EXPKEYS)
    Wgu = ex[EXPKEYS[0]].contiguous(); Wdn = ex[EXPKEYS[1]].contiguous(); del ex
    gdiag = expert_gdiag(Hdn, counts_t)
    print('gdiag', gdiag, 'Hin_seq norm', float(Hin_seq.norm()), flush=True)
    codecs = make_codecs_exp()
    tl = time.time()
    scores1, eg1, ed1 = compute_scores(Hgu, Hdn, Wgu, Wdn, counts_t, Hin_seq, gdiag, dev,
                                       n_prior=N_PRIOR_DEFAULT, return_components=True)
    units_v118 = int(vmeta['n_2_5']) + 2 * int(vmeta['n_3_0'])
    assert units_v118 == len(vmeta['increments'])
    scores2, eg2, ed2 = compute_scores(Hgu, Hdn, Wgu, Wdn, counts_t, Hin_seq, gdiag, dev,
                                       n_prior=4096.0, return_components=True)
    print('scores done %.1fs units_v118 %d' % (time.time() - tl, units_v118), flush=True)
    results = {}
    for tag, n_prior, rates, inc_recs in [
        ('R1_calLong_sameScore', 2048.0, [float(r) for r in vmeta['rates']], list(vmeta['increments'])),
        ('R2_calLong_tailPrior', 4096.0, None, None),
    ]:
        tq = time.time()
        if tag.startswith('R2'):
            rates, inc_recs = allocate_rates(scores2, units_v118)
        rates = [float(r) for r in rates]
        n20 = sum(1 for r in rates if abs(r - 2.0) < 1e-9)
        n25 = sum(1 for r in rates if abs(r - 2.5) < 1e-9)
        n30 = sum(1 for r in rates if abs(r - 3.0) < 1e-9)
        print('QUANT', tag, 'n20/25/30', n20, n25, n30, 'elapsed %.0fs' % (time.time() - t_all), flush=True)
        experts_new, rms_all, wall_q, recs, diag = quantize_experts(
            Lstar, Wgu, Wdn, rates, Hgu, Hdn, counts_t, Hin_seq, gdiag, codecs, dev, n_prior=n_prior)
        eb = expert_bytes_of(experts_new)
        assert eb == int(vmeta['expert_bytes']), (tag, eb, vmeta['expert_bytes'], units_v118)
        cand = {
            'format': v118_ld['format'], 'layer': Lstar, 'type': v118_ld['type'],
            'tensors': v118_ld['tensors'], 'experts': experts_new,
            'meta': dict(vmeta,
                         rates=rates, increments=inc_recs,
                         n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                         spine_bytes=int(vmeta['spine_bytes']), expert_bytes=int(eb),
                         stored_bytes=int(vmeta['spine_bytes']) + int(eb),
                         counts_t=[int(x) for x in counts_t],
                         counts_q=[int(x) for x in counts_q],
                         mean_rms=round(float(np.mean(rms_all)), 6) if rms_all else 0.0,
                         max_rms=round(float(np.max(rms_all)), 6) if rms_all else 0.0,
                         bit_error_max=0.0,
                         cal_source='cal_long_qwen4', cal_valid_tokens=int(n_valid),
                         cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                         cal_batches=int(len(batches)),
                         n_prior=float(n_prior),
                         hq_ht_gu_rel_rms=hq_ht_gu_rel, hq_ht_dn_rel_rms=hq_ht_dn_rel,
                         gdiag=float(gdiag), proof_tag=tag,
                         expert_wall_s=round(time.time() - tq, 2),
                         expert_core_s=round(wall_q, 2),
                         norm_ratio_h_min=float(min(d['norm_ratio_h'] for d in diag)),
                         norm_ratio_h_max=float(max(d['norm_ratio_h'] for d in diag)),
                         rms_min=float(min(d['rms'] for d in diag)),
                         rms_max=float(max(d['rms'] for d in diag)))
        }
        actual = chk_tensor_bytes(cand)
        assert actual == int(vmeta['stored_bytes']), (tag, actual, vmeta['stored_bytes'])
        assert cand['meta']['n_2_0'] + cand['meta']['n_2_5'] + cand['meta']['n_3_0'] == 256
        assert sorted(sum([list(g['expert_ids']) for g in experts_new['gateup'].values()], [])) == list(range(256))
        assert sorted(sum([list(g['expert_ids']) for g in experts_new['down'].values()], [])) == list(range(256))
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids'] == experts_new['down'][r]['expert_ids']
        assert all(d['rms'] > 0 for d in diag)
        out_path = WORK / f'{args.out_prefix}_{tag.split("_")[0]}_L{Lstar:02d}.pt.tmp'
        torch.save(cand, str(out_path))
        final_path = WORK / f'{args.out_prefix}_{tag.split("_")[0]}_L{Lstar:02d}.pt'
        os.replace(out_path, final_path)
        with open(RES / f'{args.out_prefix}_expert_rms120.jsonl', 'a') as f:
            for d in diag:
                d = dict(d); d.update(candidate=tag.split('_')[0], layer=Lstar); f.write(json.dumps(d, sort_keys=True) + '\n')
        rec_q = dict(kind='proof_quant120', candidate=tag, layer=Lstar, n_prior=float(n_prior),
                     rates=rates, increments=inc_recs, n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                     expert_bytes=int(eb), stored_bytes=int(cand['meta']['stored_bytes']),
                     mean_rms=float(cand['meta']['mean_rms']), max_rms=float(cand['meta']['max_rms']),
                     norm_ratio_h_min=cand['meta']['norm_ratio_h_min'],
                     norm_ratio_h_max=cand['meta']['norm_ratio_h_max'],
                     wall_s=round(time.time() - tq, 2), expert_core_s=round(wall_q, 2),
                     candidate_file=str(final_path), scores_sum=float(np.sum(scores2 if tag.startswith('R2') else scores1)),
                     gdiag=float(gdiag), hq_ht_gu_rel_rms=hq_ht_gu_rel, hq_ht_dn_rel_rms=hq_ht_dn_rel,
                     cal_valid_tokens=int(n_valid), cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                     cal_batches=int(len(batches)), bit_error_max=0.0)
        with open(RES / f'{args.out_prefix}_quant120.jsonl', 'a') as f:
            f.write(json.dumps(rec_q, sort_keys=True) + '\n')
        results[tag] = final_path
        del experts_new, cand, recs, diag, rms_all; gc.collect(); torch.cuda.empty_cache()
        print('QUANT DONE', tag, 'bytes', eb, 'mean_rms', rec_q['mean_rms'], 'elapsed %.0fs' % (time.time() - t_all), flush=True)
    cap = dict(kind='proof_capture120', layer=Lstar, contrib=contrib,
               counts_t_sum=int(counts_t.sum()), counts_q_sum=int(counts_q.sum()),
               counts_t_nonzero=int((counts_t > 0).sum()), counts_q_nonzero=int((counts_q > 0).sum()),
               counts_t_min=int(counts_t.min()), counts_t_max=int(counts_t.max()),
               counts_q_min=int(counts_q.min()), counts_q_max=int(counts_q.max()),
               cal_valid_tokens=int(n_valid), cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
               cal_batches=int(len(batches)),
               hq_ht_gu_rel_rms=hq_ht_gu_rel, hq_ht_dn_rel_rms=hq_ht_dn_rel,
               gdiag=float(gdiag), teacher_prefix_s=t_teacher,
               wall_s=round(time.time() - t_all, 1),
               scores1_sum=float(np.sum(scores1)), scores2_sum=float(np.sum(scores2)),
               candidates={k: str(v) for k, v in results.items()})
    with open(RES / f'{args.out_prefix}_capture120.jsonl', 'w') as f:
        f.write(json.dumps(cap, sort_keys=True) + '\n')
    print('PROOF BUILD DONE', Lstar, 'wall %.0fs' % (time.time() - t_all), flush=True)

if __name__ == '__main__':
    main()
