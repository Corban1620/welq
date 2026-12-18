"""exp120 Step 1: sequential real V2-Col256 expert requantization of L20-L29 on
cal_long_qwen4 with exact compressed hidden streams (X_t BF16 teacher prefix on disk,
X_q v118/v120 quantized prefix in RAM), v118 spine unchanged, zero sidecars,
+1 free 2.5bpw upgrade per layer (10 units = 1,966,080 B <= 1,978,384 B slack).
Recipe (n_prior, allocation mode) is taken from the Step 0.2 proof gate winner."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts'))
import numpy as np, torch
from stream120 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
                       load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream, HessCapture,
                       blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       V118, V120, BASE, WORK, RES, chk_tensor_bytes, prep_batch, HC)
from quant120 import (make_codecs_exp, expert_gdiag, compute_scores, allocate_rates,
                      rates_v118_plus_one, quantize_experts, expert_bytes_of,
                      N_PRIOR_DEFAULT)
from packed118 import (MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1, UPGRADE_UNIT,
                       BASE_LAYER_EXPERTS, load_base_keys)
from welq.quant.moe_quant import GAM_R0

EXPKEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']

@torch.no_grad()
def teacher_prefix_to_disk_l20(batches, base_model, ngram_bf, config, rotary, xt, dev='cuda:0',
                               chunk_batches=12, target_layer=20):
    """Chunk-major BF16 teacher layers 0..target_layer-1; write final hidden (L20 input)
    once to disk stream xt. Avoids 20x full-stream disk rewrite."""
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16,
                    mode='r', shape=(248320, 2048))
    t0 = time.time()
    chunks = []; cur = []; curt = 0
    for i, b in enumerate(batches):
        if cur and curt + b['n_tokens'] > chunk_batches * 12500:
            chunks.append(cur); cur = []; curt = 0
        cur.append(i); curt += b['n_tokens']
    if cur: chunks.append(cur)
    for ci, idxs in enumerate(chunks):
        tc = time.time()
        hs = []
        for bi in idxs:
            bm = batches[bi]
            emb_np = np.asarray(arr[bm['ids'].numpy()]).copy()
            emb_t = torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
            hs.append(emb_t.repeat(1, 1, HC).contiguous().to(torch.bfloat16))
            del emb_t, emb_np
        for L in range(target_layer):
            lay = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
            for j, bi in enumerate(idxs):
                bm = batches[bi]
                inp = prep_batch(bm, config, rotary, dev)
                out = lay(hs[j], position_embeddings=inp['pos'], attention_mask=inp['comp'],
                          conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
                out = out.to(torch.bfloat16)
                if L == target_layer - 1:
                    xt.store(bi, out)
                    hs[j] = None
                else:
                    hs[j] = out
                del inp, out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L == target_layer - 1:
                print('  teacher prefix chunk %d/%d L%d forward+store done chunk %.1fs total %.0fs' %
                      (ci + 1, len(chunks), L, time.time() - tc, time.time() - t0), flush=True)
            elif ci == 0 and (L % 5 == 0):
                print('  teacher prefix chunk 1/%d L%d done %.1fs total %.0fs' %
                      (len(chunks), L, time.time() - tc, time.time() - t0), flush=True)
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    return round(time.time() - t0, 2)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='20-29')
    args = ap.parse_args()
    t_all = time.time(); dev = 'cuda:0'
    gate = [json.loads(l) for l in open(RES / 'proof_gate120.jsonl') if l.strip()][0]
    assert gate['pass_'], 'proof gate failed; refusing full build'
    n_prior = float(gate['winner_n_prior'])
    winner = gate['winner']
    alloc_mode = 'v118_plus1' if winner == 'R1' else 'realloc_plus1'
    print('BUILD120 gate winner', winner, 'n_prior', n_prior, 'alloc_mode', alloc_mode, flush=True)
    # parse layers
    layers = []
    for part in args.layers.split(','):
        if '-' in part:
            a, b = part.split('-'); layers.extend(range(int(a), int(b) + 1))
        else:
            layers.append(int(part))
    assert layers == list(range(20, 30)), layers
    batches = build_batches()
    n_valid = sum(b['n_valid'] for b in batches)
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalLongNgramBF16(device=dev)
    ngram_nf = CalLongNgramNF4(device=dev)
    # ensure v120 dir assembled
    from make_v120_dir120 import V120 as VD
    if not (V120 / 'layer_00.pt').exists():
        import subprocess
        subprocess.check_call([sys.executable, str(ROOT / 'exp_opt/exp_opt120/scripts/make_v120_dir120.py')])
    xt_dir = WORK / 'stream_xt_full'
    xt = DiskStream(xt_dir, create=True, clear=True)
    xq = MemStream()
    # 1) teacher prefix layers 0..19 chunk-major; write X_t(20) once to disk
    t_tpre = teacher_prefix_to_disk_l20(batches, base_model, ngram_bf, config, rotary, xt, dev=dev,
                                        chunk_batches=24)
    print('teacher prefix L0-19 -> X_t(20) %.1fs' % t_tpre, flush=True)
    # 2) quant prefix layers 0..19 layer-major on compressed X_q MemStream
    tl = time.time()
    init_streams_from_embeddings(batches, disk_stream=None, mem_stream=xq, device=dev)
    print('X_q init %.1fs' % (time.time() - tl), flush=True)
    for L in range(20):
        tl = time.time()
        ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay = make_packed_layer(L, ld, config, wm, ngram_module=ngram_nf if L == 1 else None, device=dev)
        run_layer_stream(lay, xq, batches, config, rotary, update=True, label=f'v118 L{L}', verbose=True)
        del lay, ld; gc.collect(); torch.cuda.empty_cache()
        tq = time.time() - tl
        rec = dict(kind='build120_prefix', layer=L, teacher_s=None, quant_layer_s=round(tq, 2),
                   wall_s=round(tq, 2), elapsed=round(time.time() - t_all, 1))
        with open(RES / 'build120_progress.jsonl', 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('X_q PREFIX L', L, 'quant %.1fs elapsed %.0fs' % (tq, time.time() - t_all), flush=True)
    codecs = make_codecs_exp()
    cum_extra = 0
    cum_stored = 0; cum_budget = 0
    # compute prefix cumulative from v118 meta (layers 0..19) for logging
    for L in range(20):
        vld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        vm = vld['meta']; cum_stored += int(vm['stored_bytes']); cum_budget += int(vm['mia_layer_bytes']); del vld
    # build layers 20..29
    for L in range(20, 30):
        tl0 = time.time()
        ltype = 'GDN' if (L % 4 != 3) else 'QSA'
        v118_ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        vmeta = v118_ld['meta']
        mia_budget = int(vmeta['mia_layer_bytes'])
        units_v118 = int(vmeta['n_2_5']) + 2 * int(vmeta['n_3_0'])
        print('=== BUILD LAYER', L, ltype, 'units_v118', units_v118, 'elapsed %.0fs' % (time.time() - t_all), flush=True)
        # load base BF16 layer once for both captures
        tl = time.time(); lay = make_bf16_layer(base_model, L, None)
        acc_t = HessCapture(lay, device=dev); acc_t.attach()
        run_layer_stream(lay, xt, batches, config, rotary, update=(L < 29), valid_t=True,
                         label=f'Ht L{L}', verbose=True)
        acc_t.detach()
        Ht_gu, Ht_dn, Hin_t, counts_t = acc_t.finish_means_gpu(n_valid)
        acc_t.free_sums(); del acc_t; gc.collect(); torch.cuda.empty_cache()
        t_ht = time.time() - tl
        print('  H_t captured %.1fs counts sum %d nonzero %d' %
              (t_ht, int(counts_t.sum()), int((counts_t > 0).sum())), flush=True)
        tl = time.time()
        acc_q = HessCapture(lay, device=dev); acc_q.attach()
        run_layer_stream(lay, xq, batches, config, rotary, update=False, valid_t=True,
                         label=f'Hq L{L}', verbose=True)
        acc_q.detach()
        counts_q = acc_q.counts.astype(np.int64).copy()
        Hin_q = (acc_q.H_layer_in / float(n_valid)).float()
        Hin_seq = (0.8 * Hin_q + 0.2 * Hin_t).float()
        blend_quant_into_ht(Ht_gu, Ht_dn, acc_q, counts_t, counts_q)
        acc_q.free_sums(); del acc_q, lay; gc.collect(); torch.cuda.empty_cache()
        t_hq = time.time() - tl
        print('  H_q captured + blended %.1fs counts sum %d nonzero %d' %
              (t_hq, int(counts_q.sum()), int((counts_q > 0).sum())), flush=True)
        # load base expert weights
        ex = load_base_keys(L, EXPKEYS)
        Wgu = ex[EXPKEYS[0]].contiguous(); Wdn = ex[EXPKEYS[1]].contiguous()
        del ex
        gdiag = expert_gdiag(Ht_dn, counts_t)
        scores = compute_scores(Ht_gu, Ht_dn, Wgu, Wdn, counts_t, Hin_seq, gdiag, dev, n_prior=n_prior)
        if alloc_mode == 'v118_plus1':
            rates, inc_recs, e_star = rates_v118_plus_one(vmeta['rates'], scores)
        else:
            rates, inc_recs = allocate_rates(scores, units_v118 + 1)
            e_star = None
        n20 = sum(1 for r in rates if abs(r - 2.0) < 1e-9)
        n25 = sum(1 for r in rates if abs(r - 2.5) < 1e-9)
        n30 = sum(1 for r in rates if abs(r - 3.0) < 1e-9)
        units_new = n25 + 2 * n30
        assert units_new == units_v118 + 1, (L, units_new, units_v118)
        expected_expert_bytes = BASE_LAYER_EXPERTS + units_new * UPGRADE_UNIT
        tq = time.time()
        experts_new, rms_all, wall_q, qrecs, diag = quantize_experts(
            L, Wgu, Wdn, rates, Ht_gu, Ht_dn, counts_t, Hin_seq, gdiag, codecs, dev, n_prior=n_prior)
        eb = expert_bytes_of(experts_new)
        assert eb == expected_expert_bytes, (L, eb, expected_expert_bytes)
        spine_bytes_var = int(vmeta['spine_bytes'])
        v118_stored_var = int(vmeta['stored_bytes'])
        stored_meta = spine_bytes_var + int(eb)
        mean_rms_meta = round(float(np.mean(rms_all)), 6) if rms_all else 0.0
        max_rms_meta = round(float(np.max(rms_all)), 6) if rms_all else 0.0
        cand = {
            'format': v118_ld['format'], 'layer': L, 'type': v118_ld['type'],
            'tensors': v118_ld['tensors'], 'experts': experts_new,
            'meta': dict(vmeta,
                         rates=rates, increments=inc_recs,
                         n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                         counts_t=[int(x) for x in counts_t],
                         counts_q=[int(x) for x in counts_q],
                         spine_bytes=int(vmeta['spine_bytes']), expert_bytes=int(eb),
                         stored_bytes=stored_meta,
                         mean_rms=mean_rms_meta,
                         max_rms=max_rms_meta,
                         bit_error_max=0.0,
                         cal_source='cal_long_qwen4', cal_valid_tokens=int(n_valid),
                         cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                         cal_batches=int(len(batches)),
                         n_prior=float(n_prior), allocation_mode=alloc_mode,
                         winner=winner, gdiag=float(gdiag),
                         build_source='exp_opt120',
                         hq_ht_gu_rel_rms=None,
                         expert_wall_s=round(time.time() - tq, 2),
                         expert_core_s=round(wall_q, 2),
                         gammas=list(GAM_R0), p2b16_chosen=vmeta.get('p2b16_chosen', 'P2B16'))
        }
        actual = chk_tensor_bytes(cand)
        assert actual == int(cand['meta']['stored_bytes']), (L, actual, cand['meta']['stored_bytes'])
        assert actual == int(vmeta['stored_bytes']) + UPGRADE_UNIT, (L, actual, vmeta['stored_bytes'])
        cum_stored_next = cum_stored + int(cand['meta']['stored_bytes'])
        cum_budget_next = cum_budget + int(mia_budget)
        cand['meta'].update(cumulative_stored=int(cum_stored_next), cumulative_mia=int(cum_budget_next),
                            carry_after=int(cum_budget_next - cum_stored_next))
        assert sorted(sum([list(g['expert_ids']) for g in experts_new['gateup'].values()], [])) == list(range(256))
        assert sorted(sum([list(g['expert_ids']) for g in experts_new['down'].values()], [])) == list(range(256))
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids'] == experts_new['down'][r]['expert_ids']
        # save atomically to v120 dir
        tsave = time.time()
        dst = V120 / f'layer_{L:02d}.pt'
        tmp = V120 / f'layer_{L:02d}.pt.tmp'
        torch.save(cand, str(tmp)); os.replace(tmp, dst)
        t_save = time.time() - tsave
        file_bytes = dst.stat().st_size
        extra_layer = int(stored_meta) - int(v118_stored_var)
        # free quant/candidate CPU+GPU buffers before reloading saved layer & propagating X_q
        del cand, experts_new, v118_ld, Wgu, Wdn, Ht_gu, Ht_dn, Hin_t, Hin_q, Hin_seq, qrecs, diag, inc_recs
        gc.collect(); torch.cuda.empty_cache()
        # reload saved file and propagate X_q through the new packed layer
        t_rel = time.time()
        ld_saved = torch.load(str(dst), map_location='cpu', weights_only=False)
        t_load = time.time() - t_rel
        t_pf = 0.0
        if L < 29:
            t_pf0 = time.time()
            layp = make_packed_layer(L, ld_saved, config, wm, ngram_module=None, device=dev)
            run_layer_stream(layp, xq, batches, config, rotary, update=True, label=f'v120 L{L}', verbose=True)
            del layp, ld_saved; gc.collect(); torch.cuda.empty_cache()
            t_pf = time.time() - t_pf0
        else:
            del ld_saved
        # cumulative accounting
        cum_stored = cum_stored_next; cum_budget = cum_budget_next
        cum_extra += extra_layer
        wall = time.time() - tl0
        rec = dict(kind='build_layer120', layer=L, type=ltype, stored_bytes=int(stored_meta),
                   mia_layer_bytes=int(mia_budget), spine_bytes=spine_bytes_var,
                   expert_bytes=int(eb), extra_vs_v118=int(extra_layer),
                   n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                   mean_rms=round(100.0 * mean_rms_meta if mean_rms_meta < 1.0 else mean_rms_meta, 4),
                   max_rms=round(100.0 * max_rms_meta if max_rms_meta < 1.0 else max_rms_meta, 4),
                   bit_error=0.0, bit_error_max=0.0,
                   cal_valid_tokens=int(n_valid), cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                   gdiag=float(gdiag), n_prior=float(n_prior), allocation_mode=alloc_mode,
                   e_star=e_star, winner=winner,
                   t_ht=round(t_ht, 2), t_hq=round(t_hq, 2), t_quant=round(time.time() - tq, 2),
                   expert_core_s=round(wall_q, 2), t_save=round(t_save, 2),
                   reload_load_s=round(t_load, 2), reload_fwd_s=round(t_pf, 2),
                   wall_s=round(wall, 2), file_bytes=int(file_bytes),
                   cumulative_stored=int(cum_stored), cumulative_mia=int(cum_budget),
                   carry_after=int(cum_budget - cum_stored), cumulative_extra=int(cum_extra),
                   elapsed=round(time.time() - t_all, 1))
        with open(RES / 'step1_build120.jsonl', 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        with open(RES / 'cal_long_counts120.jsonl', 'a') as f:
            f.write(json.dumps(dict(kind='cal_long_counts120', layer=L,
                                    counts_t=[int(x) for x in counts_t],
                                    counts_q=[int(x) for x in counts_q],
                                    counts_t_sum=int(counts_t.sum()), counts_q_sum=int(counts_q.sum()),
                                    counts_t_nonzero=int((counts_t > 0).sum()),
                                    counts_q_nonzero=int((counts_q > 0).sum())), sort_keys=True) + '\n')
        print('LAYER', L, 'DONE stored', stored_meta, 'n20/25/30', n20, n25, n30,
              'mean_rms', rec['mean_rms'], 'wall %.0fs elapsed %.0fs' % (wall, time.time() - t_all), flush=True)
        gc.collect(); torch.cuda.empty_cache()
    # free X_t disk stream (no longer needed)
    if xt_dir.exists(): shutil.rmtree(str(xt_dir))
    xq.chunks.clear(); del xq, ngram_bf, ngram_nf; gc.collect(); torch.cuda.empty_cache()
    print('BUILD120 DONE extra_units_bytes', cum_extra, 'cum_stored', cum_stored, 'cum_budget', cum_budget,
          'final_slack', cum_budget - cum_stored, 'wall %.0fs' % (time.time() - t_all), flush=True)

if __name__ == '__main__':
    main()
