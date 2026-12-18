"""exp121 Step 1: crash-resumable sequential real V2-Col256 requantization of L20-L29
on zero-leakage cal_long_qwen4 with locked Step 0 R* recipe, v118 spines unchanged,
v118 1,978,384 B carry slack distributed as +2 extra 2.5-bpw experts on the top-5
worst Agentic Coding layers (total +10 units = 1,966,080 B; final slack 12,304 B).
Every layer saved atomically and reloaded for sequential X_q propagation."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt121/scripts'))
import numpy as np, torch
from stream121 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
                       load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream, HessCapture,
                       blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       V118, V121, BASE, WORK, RES, chk_tensor_bytes, prep_batch, HC)
from quant121 import (make_codecs_exp, expert_gdiag, compute_scores, allocate_rates,
                      quantize_experts, expert_bytes_of, rates_v118_plus_k, N_PRIOR_DEFAULT)
from packed118 import (MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1, UPGRADE_UNIT,
                       BASE_LAYER_EXPERTS, load_base_keys)
from welq.quant.moe_quant import GAM_R0

EXPKEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']

def log(msg, **kw):
    print('[build121]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)

@torch.no_grad()
def teacher_prefix_to_disk_l20(batches, base_model, ngram_bf, config, rotary, xt, dev='cuda:0',
                               chunk_batches=24, target_layer=20):
    from stream121 import ROOT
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
                    xt.store(bi, out); hs[j] = None
                else:
                    hs[j] = out
                del inp, out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L == target_layer - 1 or (ci == 0 and L % 5 == 0):
                log(f'teacher prefix chunk {ci+1}/{len(chunks)} L{L} chunk_s={time.time()-tc:.1f} total_s={time.time()-t0:.0f}')
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    return round(time.time() - t0, 2)

@torch.no_grad()
def calc_hq_ht_rel(Ht_gu, Ht_dn, acc_q, counts_t, counts_q, dev):
    vt = torch.from_numpy(counts_t > 0).to(dev); vq = torch.from_numpy(counts_q > 0).to(dev)
    both = vt & vq
    def rel_rms(Ht, Hq_sum, cq_arr):
        cq = torch.from_numpy(cq_arr.astype(np.float32)).to(dev).clamp_min(1.0)[:, None, None]
        rel_sq = 0.0; rel_n = 0
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16); m = both[e0:e1]
            if not m.any(): continue
            ht = Ht[e0:e1][m].float(); hq = (Hq_sum[e0:e1] / cq[e0:e1])[m]
            num = (hq - ht).square().sum(dim=(1,2)).sqrt()
            den = ht.square().sum(dim=(1,2)).sqrt().clamp_min(1e-30)
            r = num / den
            rel_sq += float(r.square().sum()); rel_n += int(r.numel())
        return round((rel_sq / max(rel_n, 1)) ** 0.5, 6)
    return rel_rms(Ht_gu, acc_q.H_ex, counts_q), rel_rms(Ht_dn, acc_q.H_exd, counts_q)

def progress_path(): return WORK / 'build_progress121.json'

def completed_layers():
    p = progress_path()
    if not p.exists(): return []
    try:
        d = json.loads(p.read_text()); comp = [int(x) for x in d.get('completed_layers', [])]
    except Exception:
        return []
    out = []
    for L in sorted(comp):
        if 20 <= L <= 29 and (V121 / f'layer_{L:02d}.pt').exists():
            out.append(L)
    return out

def save_progress(comp, cum_stored, cum_budget, next_layer):
    tmp = progress_path().with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(completed_layers=sorted(int(x) for x in comp), next_layer=int(next_layer),
                                   cumulative_stored=int(cum_stored), cumulative_mia=int(cum_budget),
                                   carry_bytes=int(cum_budget-cum_stored)), indent=1, sort_keys=True))
    os.replace(tmp, progress_path())

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='20-29')
    args = ap.parse_args()
    t_all = time.time(); dev = 'cuda:0'
    gate = [json.loads(l) for l in open(RES / 'step0_gate121.jsonl') if l.strip()][0]
    winner = gate['winner']; assert winner in ('R1','R1b','R1c') and gate['eligible']
    n_prior = float(gate['winner_n_prior'])
    alloc_mode = gate['winner_alloc']  # 'v118_rates' or 'score_alloc'
    log('locked Step0 winner', winner=winner, n_prior=n_prior, allocation_mode=alloc_mode,
        J_proxy=gate['rows'][winner]['J_proxy'], v118_J=gate['v118_J_proxy'])
    # top-5 worst Agentic Coding layers from exp120 Step0.1 gains
    runs = {json.loads(l)['run']: json.loads(l) for l in open(ROOT/'exp_opt/exp_opt120/results/step0_swaps120.jsonl') if l.strip()}
    base_ag = runs['welq118_base']['overall']['kl_nats_per_token']
    gains = {L: base_ag - runs[f'swap_L{L}']['overall']['kl_nats_per_token'] for L in range(20, 30)}
    top5 = sorted(gains, key=lambda L: gains[L], reverse=True)[:5]
    assert 25 in top5 and 29 in top5, (top5, gains)
    log('carry slack bonus layers (+2 units each)', top5=top5, gains={L: round(gains[L],6) for L in top5})
    # ensure target dir linked/copied from v118
    from make_v121_dir121 import main as make_dir
    if not (V121 / 'layer_00.pt').exists():
        make_dir()
    batches = build_batches()
    n_valid = sum(b['n_valid'] for b in batches)
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalLongNgramBF16(device=dev)
    ngram_nf = CalLongNgramNF4(device=dev)
    # resume point: contiguous completed fresh layers from L20
    comp_all = completed_layers()
    start = 20
    while start in comp_all: start += 1
    log('resume scan', completed=comp_all, start_layer=start)
    # cumulative accounting up to start using v118 (0-19) and fresh v121 (20..start-1)
    cum_stored = 0; cum_budget = 0
    for L in range(start):
        p = (V121 / f'layer_{L:02d}.pt') if L >= 20 else (V118 / f'layer_{L:02d}.pt')
        m = torch.load(str(p), map_location='cpu', weights_only=False)['meta']
        if L >= 20:
            assert m.get('build_source') == 'exp_opt121', (L, m.get('build_source'))
        cum_stored += int(m['stored_bytes']); cum_budget += int(m['mia_layer_bytes'])
    log('accounting start', start=start, cum_stored=cum_stored, cum_budget=cum_budget,
        carry=int(cum_budget-cum_stored))
    # Build / rebuild streams up to start
    xt = DiskStream(WORK / 'stream_xt_full', create=True, clear=True)
    t_pre = teacher_prefix_to_disk_l20(batches, base_model, ngram_bf, config, rotary, xt, dev=dev, chunk_batches=24)
    log('teacher prefix L0-19 -> X_t(20) done', wall_s=t_pre)
    if start > 20:
        for L in range(20, start):
            tl = time.time()
            lay = make_bf16_layer(base_model, L, None)
            run_layer_stream(lay, xt, batches, config, rotary, update=True, valid_t=False,
                             label=f'teacher replay L{L}', verbose=True)
            del lay; gc.collect(); torch.cuda.empty_cache()
            log(f'teacher replay L{L} done', wall_s=round(time.time()-tl,1))
    tl = time.time()
    xq = MemStream()
    init_streams_from_embeddings(batches, disk_stream=None, mem_stream=xq, device=dev)
    log('X_q init done', wall_s=round(time.time()-tl,1))
    for L in range(20):
        tl = time.time()
        ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay = make_packed_layer(L, ld, config, wm, ngram_module=ngram_nf if L == 1 else None, device=dev)
        run_layer_stream(lay, xq, batches, config, rotary, update=True, label=f'v118 L{L}', verbose=True)
        del lay, ld; gc.collect(); torch.cuda.empty_cache()
        log(f'X_q v118 prefix L{L} done', wall_s=round(time.time()-tl,1), elapsed=round(time.time()-t_all,1))
    for L in range(20, start):
        tl = time.time()
        ld = torch.load(str(V121 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay = make_packed_layer(L, ld, config, wm, ngram_module=None, device=dev)
        run_layer_stream(lay, xq, batches, config, rotary, update=True, label=f'v121 replay L{L}', verbose=True)
        del lay, ld; gc.collect(); torch.cuda.empty_cache()
        log(f'X_q v121 replay L{L} done', wall_s=round(time.time()-tl,1))
    codecs = make_codecs_exp()
    # main layers
    for L in range(start, 30):
        tl0 = time.time()
        ltype = 'GDN' if (L % 4 != 3) else 'QSA'
        v118_ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        vmeta = v118_ld['meta']; mia_budget = int(vmeta['mia_layer_bytes'])
        units_v118 = int(vmeta['n_2_5']) + 2 * int(vmeta['n_3_0'])
        bonus = 2 if L in top5 else 0
        log(f'=== LAYER {L} {ltype}', units_v118=units_v118, bonus=bonus, elapsed=round(time.time()-t_all,1))
        # 1) teacher capture + update X_t
        tl = time.time(); lay = make_bf16_layer(base_model, L, None)
        acc_t = HessCapture(lay, device=dev); acc_t.attach()
        run_layer_stream(lay, xt, batches, config, rotary, update=(L < 29), valid_t=True,
                         label=f'Ht L{L}', verbose=True)
        acc_t.detach()
        Ht_gu, Ht_dn, Hin_t, counts_t = acc_t.finish_means_gpu(n_valid)
        acc_t.free_sums(); del acc_t; gc.collect(); torch.cuda.empty_cache()
        t_ht = time.time() - tl
        log(f'H_t captured L{L}', wall_s=round(t_ht,1), counts_sum=int(counts_t.sum()), nonzero=int((counts_t>0).sum()))
        # 2) quantized capture (same layer module) + H_seq blend
        tl = time.time()
        acc_q = HessCapture(lay, device=dev); acc_q.attach()
        run_layer_stream(lay, xq, batches, config, rotary, update=False, valid_t=True,
                         label=f'Hq L{L}', verbose=True)
        acc_q.detach(); counts_q = acc_q.counts.astype(np.int64).copy()
        Hin_q = (acc_q.H_layer_in / float(n_valid)).float()
        Hin_seq = (0.8 * Hin_q + 0.2 * Hin_t).float()
        rel_gu, rel_dn = calc_hq_ht_rel(Ht_gu, Ht_dn, acc_q, counts_t, counts_q, dev)
        blend_quant_into_ht(Ht_gu, Ht_dn, acc_q, counts_t, counts_q)
        acc_q.free_sums(); del acc_q; gc.collect(); torch.cuda.empty_cache()
        t_hq = time.time() - tl
        log(f'H_q captured+blended L{L}', wall_s=round(t_hq,1), counts_sum=int(counts_q.sum()),
            hq_ht_rel=f'{rel_gu}/{rel_dn}')
        # 3) load base weights, scores, locked recipe + bonus upgrades
        ex = load_base_keys(L, EXPKEYS)
        Wgu = ex[EXPKEYS[0]].contiguous(); Wdn = ex[EXPKEYS[1]].contiguous(); del ex
        gdiag = expert_gdiag(Ht_dn, counts_t)
        scores = compute_scores(Ht_gu, Ht_dn, Wgu, Wdn, counts_t, Hin_seq, gdiag, dev, n_prior=n_prior)
        if alloc_mode == 'score_alloc':
            base_rates, base_inc = allocate_rates(scores, units_v118)
        else:
            base_rates = [float(r) for r in vmeta['rates']]; base_inc = list(vmeta['increments'])
        if bonus > 0:
            rates, bonus_inc, bonus_order = rates_v118_plus_k(base_rates, scores, k=bonus)
            inc_recs = list(base_inc) + bonus_inc
            upgraded = [int(d['expert']) for d in bonus_inc]
        else:
            rates = base_rates; inc_recs = list(base_inc); upgraded = []
        n20 = sum(1 for r in rates if abs(r-2.0)<1e-9)
        n25 = sum(1 for r in rates if abs(r-2.5)<1e-9)
        n30 = sum(1 for r in rates if abs(r-3.0)<1e-9)
        assert n20 + n25 + n30 == 256
        units_new = n25 + 2 * n30
        assert units_new == units_v118 + bonus, (L, units_new, units_v118, bonus)
        extra_layer = (units_new - units_v118) * UPGRADE_UNIT
        assert extra_layer == bonus * UPGRADE_UNIT
        expected_expert_bytes = BASE_LAYER_EXPERTS + units_new * UPGRADE_UNIT
        # 4) real quantize experts
        tq = time.time()
        experts_new, rms_all, wall_q, qrecs, diag = quantize_experts(
            L, Wgu, Wdn, rates, Ht_gu, Ht_dn, counts_t, Hin_seq, gdiag, codecs, dev, n_prior=n_prior)
        eb = expert_bytes_of(experts_new)
        assert eb == expected_expert_bytes, (L, eb, expected_expert_bytes)
        stored_meta = int(vmeta['spine_bytes']) + int(eb)
        mean_rms_meta = round(float(np.mean(rms_all)), 6) if rms_all else 0.0
        max_rms_meta = round(float(np.max(rms_all)), 6) if rms_all else 0.0
        cum_stored_next = cum_stored + stored_meta
        cum_budget_next = cum_budget + mia_budget
        cand = {
            'format': v118_ld['format'], 'layer': L, 'type': v118_ld['type'],
            'tensors': v118_ld['tensors'], 'experts': experts_new,
            'meta': dict(vmeta,
                         rates=[float(x) for x in rates], increments=inc_recs,
                         n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                         spine_bytes=int(vmeta['spine_bytes']), expert_bytes=int(eb),
                         stored_bytes=int(stored_meta),
                         counts_t=[int(x) for x in counts_t], counts_q=[int(x) for x in counts_q],
                         mean_rms=mean_rms_meta, max_rms=max_rms_meta, bit_error_max=0.0,
                         cal_source='cal_long_qwen4', cal_valid_tokens=int(n_valid),
                         cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                         cal_batches=int(len(batches)), n_prior=float(n_prior),
                         allocation_mode=alloc_mode, winner=winner,
                         base_allocation_mode=alloc_mode,
                         bonus_units=int(bonus), in_top5=bool(L in top5),
                         bonus_upgraded_experts=upgraded,
                         gdiag=float(gdiag), hq_ht_gu_rel_rms=rel_gu, hq_ht_dn_rel_rms=rel_dn,
                         hq_ht_expert_rel_rms=rel_gu, expert_wall_s=round(time.time()-tq,2),
                         expert_core_s=round(wall_q,2), gammas=list(GAM_R0),
                         p2b16_chosen=vmeta.get('p2b16_chosen','P2B16'),
                         build_source='exp_opt121', target_units=int(units_new),
                         cumulative_stored=int(cum_stored_next), cumulative_mia=int(cum_budget_next),
                         carry_after=int(cum_budget_next - cum_stored_next))
        }
        actual = chk_tensor_bytes(cand)
        assert actual == int(stored_meta), (L, actual, stored_meta)
        assert actual == int(vmeta['stored_bytes']) + extra_layer, (L, actual, vmeta['stored_bytes'], extra_layer)
        for direction in ('gateup', 'down'):
            assert sorted(sum([list(g['expert_ids']) for g in experts_new[direction].values()], [])) == list(range(256))
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids'] == experts_new['down'][r]['expert_ids']
        # 5) atomic save
        tsave = time.time()
        dst = V121 / f'layer_{L:02d}.pt'; tmp = V121 / f'layer_{L:02d}.pt.tmp'
        torch.save(cand, str(tmp)); os.replace(str(tmp), str(dst))
        t_save = time.time() - tsave; file_bytes = dst.stat().st_size
        # free quant/candidate CPU+GPU buffers before reload + X_q propagation
        del cand, experts_new, v118_ld, Wgu, Wdn, Ht_gu, Ht_dn, Hin_t, Hin_q, Hin_seq, qrecs, diag, inc_recs
        gc.collect(); torch.cuda.empty_cache()
        # 6) reload saved file and propagate X_q
        t_rel0 = time.time(); ld_saved = torch.load(str(dst), map_location='cpu', weights_only=False)
        t_load = time.time() - t_rel0
        t_pf = 0.0
        if L < 29:
            t_pf0 = time.time()
            layp = make_packed_layer(L, ld_saved, config, wm, ngram_module=None, device=dev)
            run_layer_stream(layp, xq, batches, config, rotary, update=True, label=f'v121 L{L}', verbose=True)
            del layp; gc.collect(); torch.cuda.empty_cache()
            t_pf = time.time() - t_pf0
        del ld_saved, lay; gc.collect(); torch.cuda.empty_cache()
        cum_stored = cum_stored_next; cum_budget = cum_budget_next
        wall = time.time() - tl0
        rec = dict(kind='build_layer121', layer=L, type=ltype, stored_bytes=int(stored_meta),
                   mia_layer_bytes=int(mia_budget), spine_bytes=int(vmeta['spine_bytes']),
                   expert_bytes=int(eb), extra_vs_v118=int(extra_layer), bonus_units=int(bonus),
                   in_top5=bool(L in top5), n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                   mean_rms_pct=round(100.0 * mean_rms_meta, 4), max_rms_pct=round(100.0 * max_rms_meta, 4),
                   bit_error=0.0, bit_error_max=0.0, cal_valid_tokens=int(n_valid),
                   cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                   gdiag=float(gdiag), n_prior=float(n_prior), allocation_mode=alloc_mode,
                   winner=winner, hq_ht_gu_rel_rms=rel_gu, hq_ht_dn_rel_rms=rel_dn,
                   bonus_upgraded_experts=upgraded,
                   t_ht=round(t_ht,2), t_hq=round(t_hq,2), t_quant=round(time.time()-tq,2),
                   expert_core_s=round(wall_q,2), t_save=round(t_save,2),
                   reload_load_s=round(t_load,2), reload_fwd_s=round(t_pf,2),
                   wall_s=round(wall,2), file_bytes=int(file_bytes),
                   cumulative_stored=int(cum_stored), cumulative_mia=int(cum_budget),
                   carry_after=int(cum_budget-cum_stored), elapsed=round(time.time()-t_all,1))
        with open(RES / 'step1_build121.jsonl', 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        comp_all = sorted(set(comp_all + [L]))
        save_progress(comp_all, cum_stored, cum_budget, L+1)
        log(f'LAYER {L} DONE', stored=stored_meta, n=f'{n20}/{n25}/{n30}', mean_rms=rec['mean_rms_pct'],
            core_s=rec['expert_core_s'], wall_s=rec['wall_s'], carry=rec['carry_after'])
    # cleanup disk stream
    shutil.rmtree(WORK / 'stream_xt_full', ignore_errors=True)
    log('BUILD121 DONE', cum_stored=cum_stored, cum_budget=cum_budget,
        final_slack=cum_budget-cum_stored, wall_s=round(time.time()-t_all,1))

if __name__ == '__main__':
    main()
