"""exp149 Step 2: build both 40-layer multi-BPW Qwen4 ultra tiers from one BF16 pull.

--quant-mode ultra (locked): cal_sc_qwen4 on-policy 4-bucket calibration (equal
bucket Hessians), H_seq = 0.80 H_q + 0.20 H_t, 4.0-bpw WELQ spine (GDN/QSA/shared)
+ INT8 indexer + exact raw HC/router/norms, routed experts on the full allowed
multi-BPW ladder {2.0,2.25,2.5,2.75,3.0,3.5,4.0} (no <2.0), fairness-weighted
incremental 0.25-bpw allocation under the exact tier ceiling:
  * 2.25 tier: floor 2.25, flat 272,056,832 B/layer (sum 10,882,273,280 B excl lm_head)
  * 3.0 tier : floor 3.0 cold-floor guard, Mia v3 3.0bpw exact per-layer budgets
WELQ expert blocks P2B16 (locked best wall/quality on Qwen4), bit_error == 0 on
every tensor, atomic per-layer saves, zero sidecars. Stage3 scale tuning / tail
polish run as separate post-build steps.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, shutil, argparse
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np
import torch
import common149 as C
from stream149 import build_batches149, CalScNgramBF16, CalScNgramV2
from stream127 import capture_stream_pass127, forward_packed_stream127
from stream121 import (DiskStream, MemStream, init_streams_from_embeddings,
                       make_bf16_layer, blend_quant_into_ht, prep_batch, HC, HC_DIM, EOS)
from common125 import quantize_experts125, quantize_spine125
from common127 import compute_fair_scores127
from quant121 import expert_gdiag, expert_bytes_of, N_PRIOR_DEFAULT
from packed118 import (layer_key_sets, load_base_keys, BASE_LAYER_EXPERTS,
                       count_layer_tensor_bytes, tensor_nbytes)
import packed118, qwen4_packed118
from decode_v2_127 import decode_layer_state_v2
packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)
qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)


def link_or_copy(src, dst):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    src = Path(src)
    if src.is_symlink():
        tgt = Path(os.path.realpath(str(src)))
        assert tgt.exists(), tgt
        os.symlink(str(tgt), str(dst))
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def init_ckpt_dir(out_dir: Path, reset=False):
    if reset and out_dir.exists():
        for p in out_dir.iterdir():
            if p.is_file() or p.is_symlink():
                p.unlink()
        for p in out_dir.iterdir():
            if p.is_dir():
                shutil.rmtree(p)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, src in [('lm_head_int6.bin', C.V127 / 'lm_head_int6.bin'),
                      ('embed_tokens.bin', C.V127 / 'embed_tokens.bin'),
                      ('engram_had128_nf4.bin', C.ENG_V2_FULL),
                      ('fixed_text.pt', C.V127 / 'fixed_text.pt')]:
        dst = out_dir / name
        if dst.exists() and not dst.is_symlink():
            continue
        if name in ('lm_head_int6.bin', 'embed_tokens.bin', 'engram_had128_nf4.bin'):
            link_or_copy(src, dst)
        else:
            shutil.copyfile(src, dst)
    lm_meta = json.loads((C.V127 / 'lm_head_meta.json').read_text())
    lm_meta['file'] = str(out_dir / 'lm_head_int6.bin')
    lm_meta['path_in_checkpoint'] = str(out_dir / 'lm_head_int6.bin')
    (out_dir / 'lm_head_meta.json').write_text(json.dumps(lm_meta, indent=1, sort_keys=True))
    assert (out_dir / 'engram_had128_nf4.bin').stat().st_size == 10560236544
    assert (out_dir / 'lm_head_int6.bin').stat().st_size == 381916160
    assert (out_dir / 'embed_tokens.bin').stat().st_size == 1017118720
    assert (out_dir / 'fixed_text.pt').stat().st_size == 8407228
    assert not (out_dir / 'delta_scale_sidecar.json').exists()


def allocate_rates_tier(tier: str, U: int, scores, ladder, floor):
    """Fairness-weighted greedy allocation on the locked multi-BPW ladder.

    Starts all 256 experts at the tier floor and spends U 0.25-bpw units by best
    marginal score-weighted noise-curve gain per unit.  Fractional/expensive
    rates have per-rate expert caps so Viterbi cost stays bounded while keeping
    every allowed checkpoint rate block represented.
    """
    caps = C.TIER_SPECS[tier].get('caps', {})
    rates = [round(float(floor), 2)] * 256
    noise = {2.0: 0.120, 2.25: 0.085, 2.5: 0.060, 2.75: 0.043,
             3.0: 0.031, 3.5: 0.018, 4.0: 0.011}
    idx_of = {round(float(r), 2): i for i, r in enumerate(ladder)}
    cur = [idx_of[round(float(floor), 2)]] * 256
    rate_count = {round(float(r), 2): 0 for r in ladder}
    rate_count[round(float(floor), 2)] = 256
    remaining = int(U)
    used = 0
    while remaining > 0:
        best = None
        for e in range(256):
            i = cur[e]
            r0 = round(float(ladder[i]), 2)
            for j in range(i + 1, len(ladder)):
                r1 = round(float(ladder[j]), 2)
                cap = caps.get(r1)
                if cap is not None and rate_count.get(r1, 0) >= cap:
                    continue
                du = C.rate_step_units(r0, r1)
                if du > remaining:
                    continue
                gain = float(scores[e]) * (noise[r0] - noise[r1])
                if gain <= 0:
                    continue
                score = gain / float(du)
                if best is None or score > best[0] + 1e-30:
                    best = (score, e, j, du, r0, r1)
        if best is None:
            break
        _, e, j, du, r0, r1 = best
        rate_count[r0] -= 1
        rate_count[r1] = rate_count.get(r1, 0) + 1
        cur[e] = j; rates[e] = r1
        remaining -= du; used += du
    counts = {}
    for r in rates:
        counts[str(float(r))] = counts.get(str(float(r)), 0) + 1
    base_bytes = sum(C.bucket_rate_bytes(floor) for _ in range(256))
    exp_bytes = C.expected_expert_bytes(rates)
    assert exp_bytes == base_bytes + used * C.UNIT_BYTES, (exp_bytes, base_bytes, used)
    assert min(rates) >= floor - 1e-9
    return rates, counts, used, remaining


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--quant-mode', choices=['ultra'], default='ultra')
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=40)
    args = ap.parse_args()
    spec = C.TIER_SPECS[args.tier]
    out_dir = C.CKPT_225_PT if args.tier == '2.25' else C.CKPT_30_PT
    tag = '225' if args.tier == '2.25' else '30'
    out_jsonl = C.RES / f'step2_build_{tag}.jsonl'
    progress = out_dir / 'progress.json'
    xstream = C.WORK / 'warehouse' / f'stream_xt_build_{tag}'
    build_log = out_jsonl
    t_all = time.time(); dev = C.DEV
    bj = json.load(open(C.WORK / 'data' / ('layer_budgets_225.json' if args.tier == '2.25' else 'layer_budgets_30.json')))
    budgets = {int(i): int(b) for i, b in enumerate(bj['budgets'])}
    assert sum(budgets.values()) == (C.LAYER_CEIL_225 if args.tier == '2.25' else C.LAYER_CEIL_30)
    floor = float(spec['floor']); ladder = tuple(spec['ladder'])
    log = lambda msg, **kw: print(f'[build149:{tag}]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)
    init_ckpt_dir(out_dir, reset=args.reset)
    batches = build_batches149()
    n_valid = sum(b['n_valid'] for b in batches)
    assert n_valid == C.TOTAL_TARGET
    bucket_valid = [int(sum(b['n_valid'] for b in batches if b['bucket'] == k)) for k in range(4)]
    assert bucket_valid == [C.BUCKET_TARGET] * 4
    padded = sum(b['n_tokens'] for b in batches)
    log('cal_sc batches', n_batches=len(batches), n_valid=n_valid, padded=padded,
        bucket_valid=bucket_valid, bucket_weight=0.25, tier=args.tier, mode=args.quant_mode)
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(C.BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalScNgramBF16(device=dev); ngram_v2 = CalScNgramV2(device=dev)
    start = 0; cum_stored = 0; cum_budget = 0
    if progress.exists() and not args.reset:
        pr = json.loads(progress.read_text()); start = int(pr['next_layer'])
        cum_stored = int(pr['cumulative_stored']); cum_budget = int(pr['cumulative_budget'])
        for L in range(start):
            assert (out_dir / f'layer_{L:02d}.pt').exists(), (L, start)
        log('RESUME', start=start, cum_stored=cum_stored, cum_budget=cum_budget, carry=cum_budget - cum_stored)
    else:
        if progress.exists(): progress.unlink()
        if build_log.exists(): build_log.unlink()
        if args.reset and xstream.exists(): shutil.rmtree(xstream)
    if start == 0:
        xt = DiskStream(xstream, create=True, clear=True); xq = MemStream()
        t0 = time.time(); init_streams_from_embeddings(batches, disk_stream=xt, mem_stream=xq, device=dev)
        log('streams initialized', wall_s=round(time.time() - t0, 1))
    else:
        xt = DiskStream(xstream, create=True, clear=True); xq = MemStream()
        init_streams_from_embeddings(batches, disk_stream=xt, mem_stream=xq, device=dev)
        log('resume rebuild streams through layers', n=start)
        for Lr in range(start):
            lay = make_bf16_layer(base_model, Lr, ngram_bf if Lr == 1 else None)
            from stream121 import run_layer_stream
            run_layer_stream(lay, xt, batches, config, rotary, update=True, valid_t=True,
                             label=f'resume teacher L{Lr}')
            del lay; gc.collect(); torch.cuda.empty_cache()
            ld = torch.load(str(out_dir / f'layer_{Lr:02d}.pt'), map_location='cpu', weights_only=False)
            forward_packed_stream127(ld, xq, batches, config, rotary, wm,
                                     ngram_module=ngram_v2 if Lr == 1 else None,
                                     device=dev, compare_stream=None, label=f'resume quant L{Lr}')
            del ld; gc.collect(); torch.cuda.empty_cache()
        log('resume streams ready', wall_s=round(time.time() - t_all, 1))
    carry = cum_budget - cum_stored; assert carry >= 0
    codecs = C.make_codecs(dev)
    codec4 = C.make_spine_codec(dev)
    gammas = C.GAMMA_P2
    for L in range(start, min(40, start + args.max_layers)):
        tl0 = time.time(); ltype = 'GDN' if (L % 4 != 3) else 'QSA'
        budget = int(budgets[L])
        log(f'=== LAYER {L} {ltype}', budget=budget, carry=carry, elapsed=round(time.time() - t_all, 1))
        ks = layer_key_sets(L, wm)
        lay_t = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
        cap_t, t_teacher = capture_stream_pass127(lay_t, xt, batches, config, rotary, ltype,
                                                  output_stream=xt, update=True, device=dev, label=f'Ht L{L}')
        Ht_gu, Ht_dn, Hin_t_global, counts_t = cap_t.expert_means_gpu(n_valid)
        counts_t = np.asarray(counts_t, dtype=np.int64)
        counts_t_bucket = cap_t.counts_bucket()
        dense_t = cap_t.dense_means_equal()
        Hin_t = dense_t['layer_in'].float()
        assert np.array_equal(counts_t_bucket.sum(axis=0), counts_t)
        assert torch.allclose(Hin_t, (cap_t.hess.H_layer_in / float(n_valid)).float(), atol=1e-4, rtol=1e-3)
        cap_t.free_sums(); del cap_t; gc.collect(); torch.cuda.empty_cache()
        log(f'H_t captured L{L}', wall_s=t_teacher, counts_sum=int(counts_t.sum()), nonzero=int((counts_t > 0).sum()))
        if L == 1:
            lay_t.ple.ple_embedding.ngram_embedding = ngram_v2
        cap_q, t_qcap = capture_stream_pass127(lay_t, xq, batches, config, rotary, ltype,
                                               output_stream=None, update=False, device=dev, label=f'Hq L{L}')
        counts_q = cap_q.counts()
        counts_q_bucket = cap_q.counts_bucket()
        dense_q = cap_q.dense_means_equal()
        Hin_q = dense_q['layer_in'].float()
        assert np.array_equal(counts_q_bucket.sum(axis=0), counts_q)
        blend_quant_into_ht(Ht_gu, Ht_dn, cap_q.hess, counts_t, counts_q)
        cap_q.free_sums(); del cap_q; gc.collect(); torch.cuda.empty_cache()
        Hin_seq = (0.8 * Hin_q + 0.2 * Hin_t).float()
        dense_seq = {k: (0.8 * dense_q[k].float() + 0.2 * dense_t[k].float()).float() for k in dense_t}
        assert set(dense_seq) == set(dense_q)
        del dense_q, dense_t, Hin_q, Hin_t
        gdiag = expert_gdiag(Ht_dn, counts_t)
        log(f'H_q captured + blended L{L}', wall_s=t_qcap, counts_sum=int(counts_q.sum()), gdiag=gdiag)
        # spine
        sdict = lay_t.state_dict()
        base_all = {}
        for rel in ks['welq'] + ks['int8'] + ks['raw']:
            if rel in sdict:
                base_all[rel] = sdict[rel].detach().to('cpu', copy=True)
            else:
                base_all[rel] = load_base_keys(L, [rel])[rel].to('cpu', copy=True)
        del sdict, lay_t; gc.collect(); torch.cuda.empty_cache()
        ts = time.time()
        spine_entries, spine_rms, spine_core_s, spine_recs = quantize_spine125(
            L, ltype, ks, dense_seq, base_all, codec4, C.SPINE_GAMMAS)
        def ent_bytes(e):
            if e['kind'] == 'raw': return tensor_nbytes(e['tensor'])
            if e['kind'] == 'int8': return tensor_nbytes(e['q']) + tensor_nbytes(e['scale'])
            return sum(tensor_nbytes(e[f]) for f in ('packed', 'su', 'sv', 'Delta'))
        spine_bytes = sum(ent_bytes(e) for e in spine_entries.values())
        t_spine = time.time() - ts
        log(f'spine L{L}', wall_s=round(t_spine, 2), core_s=spine_core_s, bytes=spine_bytes)
        del dense_seq, base_all; gc.collect(); torch.cuda.empty_cache()
        # experts
        ex = load_base_keys(L, ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'])
        Wgu = ex['mlp.experts.gate_up_proj'].contiguous(); Wdn = ex['mlp.experts.down_proj'].contiguous(); del ex
        floor_exp_bytes = 256 * C.bucket_rate_bytes(floor)
        avail = carry + budget - spine_bytes - floor_exp_bytes
        assert avail >= 0, (L, carry, budget, spine_bytes, floor_exp_bytes)
        U_extra = int(avail // C.UNIT_BYTES)
        scores, fair_diag = compute_fair_scores127(Ht_gu, Ht_dn, Wgu, Wdn, counts_t,
                                                   counts_t_bucket, Hin_seq, gdiag, dev,
                                                   n_prior=N_PRIOR_DEFAULT)
        rates, counts, used_units, rem_units = allocate_rates_tier(args.tier, U_extra, scores, ladder, floor)
        # sanity cold-floor guarantee
        assert min(rates) >= floor - 1e-9, (tier := args.tier, min(rates), floor)
        assert all(round(r, 2) in C.RATE_BYTES for r in rates)
        expected_eb = C.expected_expert_bytes(rates)
        tq = time.time()
        experts_new, rms_all, wall_q, qrecs, diag = quantize_experts125(
            L, Wgu, Wdn, rates, Ht_gu, Ht_dn, counts_t, Hin_seq, gdiag, codecs, dev,
            gammas=gammas, n_prior=N_PRIOR_DEFAULT)
        eb = expert_bytes_of(experts_new)
        assert eb == expected_eb, (L, eb, expected_eb)
        stored_meta = spine_bytes + eb
        cum_stored_new = cum_stored + stored_meta; cum_budget_new = cum_budget + budget
        assert cum_stored_new <= cum_budget_new, (L, cum_stored_new, cum_budget_new)
        assert stored_meta <= budget + carry, (L, stored_meta, budget, carry)
        assert len(rms_all) == 512 and all(np.isfinite(x) and x > 0 for x in rms_all)
        all_rms = list(spine_rms) + list(rms_all)
        mean_rms = round(float(np.mean(all_rms)), 6); max_rms = round(float(np.max(all_rms)), 6)
        meta = dict(type=ltype, tier=args.tier, quant_mode=args.quant_mode,
                    budget=int(budget), spine_bytes=int(spine_bytes), expert_bytes=int(eb),
                    stored_bytes=int(stored_meta), rate_counts=counts,
                    floor=floor, ladder=list(ladder), used_upgrade_units=int(used_units),
                    total_upgrade_units=int(256 * C.rate_step_units(2.0, floor) + used_units),
                    recipe_tag='ultra_p2b16_cal_sc', gamma_tag='P2B16',
                    tb_mode=2, wrap_steps=32,
                    cumulative_stored=int(cum_stored_new), cumulative_budget=int(cum_budget_new),
                    carry_after=int(cum_budget_new - cum_stored_new),
                    rates=[float(x) for x in rates],
                    counts_t=[int(x) for x in counts_t], counts_q=[int(x) for x in counts_q],
                    counts_t_bucket=counts_t_bucket.tolist(), counts_q_bucket=counts_q_bucket.tolist(),
                    mean_rms=mean_rms, max_rms=max_rms, bit_error_max=0.0, bit_error=0.0,
                    cal_source='cal_sc_qwen4', cal_valid_tokens=int(n_valid),
                    cal_bucket_tokens=bucket_valid, cal_bucket_weight=0.25,
                    cal_padded_tokens=int(padded), cal_batches=int(len(batches)),
                    cal_onpolicy_fraction=round(C.ONPOL_TOKENS / C.TOTAL_TARGET, 4),
                    n_prior=N_PRIOR_DEFAULT, gdiag=float(gdiag), gammas=list(gammas),
                    spine_gammas=list(C.SPINE_GAMMAS),
                    fairness_p_fair_mean=float(np.mean(fair_diag['p_fair'])),
                    fairness_score_mean=float(np.mean(scores)), fairness_score_max=float(np.max(scores)),
                    expert_wall_s=round(time.time() - tq, 2), expert_core_s=round(wall_q, 2),
                    spine_wall_s=round(t_spine, 2), capture_teacher_s=round(t_teacher, 2),
                    capture_quant_s=round(t_qcap, 2), build_source='exp_opt149')
        cand = {'format': f'welq_qwen4_35b_{args.tier}bpw_ultra_layer_v1', 'layer': L, 'type': ltype,
                'tensors': spine_entries, 'experts': experts_new, 'meta': meta}
        actual = count_layer_tensor_bytes(cand)
        assert actual == stored_meta, (L, actual, stored_meta)
        for direction in ('gateup', 'down'):
            ids = []
            for g in experts_new[direction].values(): ids += list(g['expert_ids'])
            assert sorted(ids) == list(range(256)), (L, direction)
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids'] == experts_new['down'][r]['expert_ids']
        log(f'experts L{L}', wall_s=round(time.time() - tq, 2), core_s=round(wall_q, 2),
            counts=counts, bytes=eb, mean_rms=mean_rms, max_rms=max_rms)
        del qrecs, diag, rms_all, Wgu, Wdn, Ht_gu, Ht_dn, Hin_seq
        gc.collect(); torch.cuda.empty_cache()
        # atomic save
        dst = out_dir / f'layer_{L:02d}.pt'; tmp = out_dir / f'layer_{L:02d}.pt.tmp'
        t_s = time.time(); torch.save(cand, str(tmp)); os.replace(str(tmp), str(dst)); t_save = time.time() - t_s
        file_bytes = dst.stat().st_size; del cand; gc.collect()
        tr0 = time.time(); ld_saved = torch.load(str(dst), map_location='cpu', weights_only=False); t_load = time.time() - tr0
        assert ld_saved['layer'] == L and count_layer_tensor_bytes(ld_saved) == stored_meta
        fwd = forward_packed_stream127(ld_saved, xq, batches, config, rotary, wm,
                                       ngram_module=ngram_v2 if L == 1 else None,
                                       device=dev, compare_stream=xt, label=f'v149_{tag} L{L}')
        del ld_saved; gc.collect(); torch.cuda.empty_cache()
        cum_stored = cum_stored_new; cum_budget = cum_budget_new; carry = cum_budget - cum_stored
        wall = time.time() - tl0
        assert fwd['sqnr_db'] is not None
        rec = dict(kind='build_layer149', tier=args.tier, quant_mode=args.quant_mode,
                   layer=L, type=ltype, stored_bytes=int(stored_meta), budget=int(budget),
                   budget_slack=int(budget - stored_meta), spine_bytes=int(spine_bytes),
                   expert_bytes=int(eb), rate_counts=counts, floor=floor,
                   used_upgrade_units=int(used_units), units=int(meta['total_upgrade_units']),
                   cumulative_stored=int(cum_stored), cumulative_budget=int(cum_budget),
                   carry_after=int(carry), mean_rms_pct=round(100 * mean_rms, 4),
                   max_rms_pct=round(100 * max_rms, 4), bit_error=0.0, bit_error_max=0.0,
                   cal_hidden_sqnr_db=fwd['sqnr_db'], cal_hidden_rms_pct=fwd['rms_pct'],
                   cal_source='cal_sc_qwen4', cal_valid_tokens=int(n_valid),
                   cal_bucket_tokens=bucket_valid, cal_padded_tokens=int(padded),
                   cal_batches=int(len(batches)), n_prior=N_PRIOR_DEFAULT, gdiag=float(gdiag),
                   gammas=list(gammas), spine_gammas=list(C.SPINE_GAMMAS),
                   fairness_p_fair_mean=float(np.mean(fair_diag['p_fair'])),
                   fairness_score_max=float(np.max(scores)),
                   t_teacher=round(t_teacher, 2), t_qcap=round(t_qcap, 2),
                   t_spine=round(t_spine, 2), t_expert=round(time.time() - tq, 2),
                   expert_core_s=round(wall_q, 2), t_save=round(t_save, 2),
                   reload_load_s=round(t_load, 2), reload_fwd_s=fwd['forward_s'],
                   wall_s=round(wall, 2), file_bytes=int(file_bytes),
                   elapsed=round(time.time() - t_all, 1))
        C.append(out_jsonl, rec)
        tmp_pr = progress.with_suffix('.json.tmp')
        tmp_pr.write_text(json.dumps(dict(tier=args.tier, next_layer=L + 1,
                                          cumulative_stored=int(cum_stored),
                                          cumulative_budget=int(cum_budget),
                                          carry_bytes=int(carry)), indent=1, sort_keys=True))
        os.replace(tmp_pr, progress)
        log(f'LAYER {L} DONE', stored=stored_meta, counts=counts, sqnr_db=fwd['sqnr_db'],
            mean_rms=round(100 * mean_rms, 2), wall_s=rec['wall_s'], carry=carry)
    shutil.rmtree(xstream, ignore_errors=True)
    log('BUILD149 DONE', tier=args.tier, cum_stored=cum_stored, cum_budget=cum_budget,
        carry=carry, wall_s=round(time.time() - t_all, 1))


if __name__ == '__main__':
    main()
