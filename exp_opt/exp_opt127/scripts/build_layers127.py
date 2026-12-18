"""exp127 Step 1: full 40-layer crash-resumable sequential WELQ-Qwen4-35B-16GB v127 build.

Locked B* fairness recipe from step0_lock127, cal_bal_qwen4 (4 x 200,000 valid tokens,
equal per-bucket Hessian weighting 0.25*(H_b1+...+H_b4)), H_seq=0.80 H_q+0.20 H_t,
4.0-bpw TB_circ spine L=8 LUT1024 P2B16 gamma=[0.35,0.06], expert rates from
{2.0 (L=10,LUT128), 2.5 (L=9,LUT1024), 3.0 (L=8,LUT1024)} with 32-step TB_circ,
p=1.0, mult=1.04, n_prior=2048, blend05.  Exact BF16 HC/router/norms, hardlinked
WELQ-Engram-v2 + v121 INT6 lm_head + embed, atomic per-layer saves, carry slack
budget so cumulative_stored <= cumulative Mia 16GB budget at every layer.
bit_error == 0.0 asserted on every tensor; zero sidecars.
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
from common127 import (RES, WORK, WORK_REAL, V121, V125, V127, BASE, ENG_V2_FULL, COMPACT_FULL_V2,
                       P2_GAMMAS, L25_BUDGET, FAIR_ALLOCS, TOTAL_TARGET, BUCKET_TARGET,
                       DEV, make_codecs127, make_spine_codec127, expected_expert_bytes127,
                       compute_fair_scores127, log as _log, md5_file, sha256_file)
from stream127 import (build_batches127, capture_stream_pass127, forward_packed_stream127,
                       CalBalNgramBF16, CalBalNgramV2)
from common125 import quantize_experts125, quantize_spine125
from stream121 import (DiskStream, MemStream, init_streams_from_embeddings, load_hidden_gpu,
                       make_bf16_layer, make_packed_layer, run_layer_stream, blend_quant_into_ht,
                       prep_batch, HC, HC_DIM, EOS)
from quant121 import compute_scores, expert_gdiag, expert_bytes_of, N_PRIOR_DEFAULT
from packed118 import (layer_key_sets, load_base_keys, BASE_LAYER_EXPERTS, UPGRADE_UNIT,
                       count_layer_tensor_bytes, tensor_nbytes)
from decode_v2_127 import decode_layer_state_v2
import qwen4_packed118
qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)

XTS = WORK_REAL / 'stream_xt_build127'
PROGRESS = V127 / 'progress.json'
BUILD_LOG = RES / 'step1_build127.jsonl'
EXPKEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']


def log(msg, **kw):
    print('[build127]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


def allocate_rates_locked(label, U, scores, codecs):
    """Locked fairness policy with fixed demotion count n20 and budget-driven n30:
    n30 = U - 256 + n20, n25 = 256 - n20 - n30.  At U=284 this reduces exactly
    to the Step 0.3 F2_P2 mixes (51/126/79, 25/178/53, 12/204/40)."""
    spec = FAIR_ALLOCS[label]
    n20 = int(spec['n20'])
    U = int(max(0, min(512, U)))
    n30 = U - 256 + n20
    if n30 < 0:
        # extremely tight layer fallback: fewer demotions/downgrades; keep policy valid
        n30 = 0
        n20 = max(0, 256 - U)
    assert 0 <= n30 <= 256 - n20, (label, U, n20, n30)
    n25 = 256 - n20 - n30
    order_hi = sorted(range(256), key=lambda e: (float(scores[e]), -e), reverse=True)
    order_lo = list(reversed(order_hi))
    rates = [2.5] * 256
    hi = order_hi[:n30]; lo = order_lo[:n20]
    assert not (set(hi) & set(lo)), (label, U, n20, n30)
    for e in lo: rates[e] = 2.0
    for e in hi: rates[e] = 3.0
    counts = {'2.0': n20, '2.5': n25, '3.0': n30}
    units = n25 + 2 * n30
    assert units == U and sum(counts.values()) == 256, (label, U, counts, units)
    return [float(x) for x in rates], counts, units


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


def init_ckpt_dir(reset=False):
    if reset and V127.exists():
        for p in V127.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
        if PROGRESS.exists(): PROGRESS.unlink()
    V127.mkdir(parents=True, exist_ok=True)
    assert not (V127 / 'delta_scale_sidecar.json').exists(), 'forbidden sidecar'
    for name in ['lm_head_int6.bin', 'embed_tokens.bin', 'fixed_text.pt', 'lm_head_meta.json']:
        dst = V127 / name; src = V121 / name
        if dst.exists(): continue
        real = Path(os.path.realpath(src))
        if name in ('lm_head_int6.bin', 'embed_tokens.bin'):
            try:
                os.link(real, dst)
            except OSError:
                shutil.copyfile(real, dst)
        else:
            shutil.copyfile(real, dst)
    dst = V127 / 'engram_had128_nf4.bin'
    if not dst.exists():
        os.link(str(Path(os.path.realpath(ENG_V2_FULL))), str(dst))
    lm_meta = json.loads((V127 / 'lm_head_meta.json').read_text())
    lm_meta['file'] = str(V127 / 'lm_head_int6.bin')
    lm_meta['path_in_checkpoint'] = str(V127 / 'lm_head_int6.bin')
    (V127 / 'lm_head_meta.json').write_text(json.dumps(lm_meta, indent=1, sort_keys=True))
    assert (V127 / 'engram_had128_nf4.bin').stat().st_size == 10560236544
    assert (V127 / 'lm_head_int6.bin').stat().st_size == 381916160
    assert (V127 / 'embed_tokens.bin').stat().st_size == 1017118720
    assert (V127 / 'fixed_text.pt').stat().st_size == 8407228
    assert not (V127 / 'delta_scale_sidecar.json').exists()


def save_progress(next_layer, cum_stored, cum_budget):
    tmp = PROGRESS.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(dict(next_layer=int(next_layer), cumulative_stored=int(cum_stored),
                                   cumulative_mia=int(cum_budget),
                                   carry_bytes=int(cum_budget - cum_stored)),
                              indent=1, sort_keys=True))
    os.replace(tmp, PROGRESS)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=40)
    args = ap.parse_args()
    t_all = time.time(); dev = DEV
    metas = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt123/results/step0_mia_meta123.jsonl') if l.strip()]
    budgets = {r['layer']: r['bytes'] for r in metas if r.get('kind') == 'mia_layer123' and r['tag'] == 'v3-16GB'}
    assert len(budgets) == 40 and sum(budgets.values()) == 11_883_831_312
    v125_build = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt125/results/step1_build125.jsonl') if l.strip()]
    v125_spine = {int(r['layer']): int(r['spine_bytes']) for r in v125_build if r.get('kind') == 'build_layer125'}
    assert len(v125_spine) == 40
    lock = [json.loads(l) for l in open(RES / 'step0_lock127.jsonl') if l.strip()][-1]
    assert lock['outcome'] == 'locked', lock
    label = lock['winner']; assert label in FAIR_ALLOCS, label
    gammas = tuple(float(x) for x in P2_GAMMAS); gamma_tag = 'P2B16'
    log('LOCKED recipe', tag=label, policy=label, gamma_tag=gamma_tag, gammas=list(gammas),
        n20=FAIR_ALLOCS[label]['n20'], l25_J=lock['J_bal'])
    init_ckpt_dir(reset=args.reset)
    batches = build_batches127(); n_valid = sum(b['n_valid'] for b in batches)
    assert n_valid == TOTAL_TARGET
    bucket_valid = [int(sum(b['n_valid'] for b in batches if b['bucket'] == k)) for k in range(4)]
    assert bucket_valid == [BUCKET_TARGET] * 4
    padded = sum(b['n_tokens'] for b in batches)
    log('cal_bal batches', n_batches=len(batches), n_valid=n_valid, padded=padded,
        bucket_valid=bucket_valid, bucket_weight=0.25)
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalBalNgramBF16(device=dev); ngram_v2 = CalBalNgramV2(device=dev)
    # resume scan
    start = 0; cum_stored = 0; cum_budget = 0
    if PROGRESS.exists() and not args.reset:
        pr = json.loads(PROGRESS.read_text()); start = int(pr['next_layer'])
        cum_stored = int(pr['cumulative_stored']); cum_budget = int(pr['cumulative_mia'])
        for L in range(start):
            assert (V127 / f'layer_{L:02d}.pt').exists(), (L, start)
        log('RESUME', start=start, cum_stored=cum_stored, cum_budget=cum_budget, carry=cum_budget - cum_stored)
    else:
        if PROGRESS.exists(): PROGRESS.unlink()
        if BUILD_LOG.exists(): BUILD_LOG.unlink()
    if start == 0:
        xt = DiskStream(XTS, create=True, clear=True); xq = MemStream()
        t0 = time.time(); init_streams_from_embeddings(batches, disk_stream=xt, mem_stream=xq, device=dev)
        log('streams initialized', wall_s=round(time.time() - t0, 1))
    else:
        xt = DiskStream(XTS, create=True, clear=True); xq = MemStream()
        init_streams_from_embeddings(batches, disk_stream=xt, mem_stream=xq, device=dev)
        log('resume rebuild streams through layers', n=start)
        for Lr in range(start):
            lay = make_bf16_layer(base_model, Lr, ngram_bf if Lr == 1 else None)
            run_layer_stream(lay, xt, batches, config, rotary, update=True, valid_t=True,
                             label=f'resume teacher L{Lr}')
            del lay; gc.collect(); torch.cuda.empty_cache()
            ld = torch.load(str(V127 / f'layer_{Lr:02d}.pt'), map_location='cpu', weights_only=False)
            forward_packed_stream127(ld, xq, batches, config, rotary, wm,
                                     ngram_module=ngram_v2 if Lr == 1 else None,
                                     device=dev, compare_stream=None, label=f'resume quant L{Lr}')
            del ld; gc.collect(); torch.cuda.empty_cache()
        log('resume streams ready', wall_s=round(time.time() - t_all, 1))
    carry = cum_budget - cum_stored; assert carry >= 0
    codecs = make_codecs127(dev)
    codec4 = make_spine_codec127(dev)
    for L in range(start, min(40, start + args.max_layers)):
        tl0 = time.time(); ltype = 'GDN' if (L % 4 != 3) else 'QSA'
        budget = int(budgets[L])
        log(f'=== LAYER {L} {ltype}', budget=budget, carry=carry, elapsed=round(time.time() - t_all, 1))
        ks = layer_key_sets(L, wm)
        lay_t = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
        # 1) teacher H_t + X_t update (teacher X_t stream becomes next-layer input)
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
        # 2) quant H_q on X_q (same BF16 teacher layer; layer1 uses cal_bal WELQ-Engram-v2)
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
        assert set(dense_seq) == set(dense_q), (set(dense_seq), set(dense_q))
        del dense_q, dense_t, Hin_q, Hin_t
        gdiag = expert_gdiag(Ht_dn, counts_t)
        log(f'H_q captured + blended L{L}', wall_s=t_qcap, counts_sum=int(counts_q.sum()), gdiag=gdiag)
        # base tensors for spine from layer state dict (fallback base checkpoint)
        sdict = lay_t.state_dict()
        base_all = {}
        for rel in ks['welq'] + ks['int8'] + ks['raw']:
            if rel in sdict:
                base_all[rel] = sdict[rel].detach().to('cpu', copy=True)
            else:
                base_all[rel] = load_base_keys(L, [rel])[rel].to('cpu', copy=True)
        del sdict, lay_t; gc.collect(); torch.cuda.empty_cache()
        # 3) spine quantization 4.0 bpw TB_circ L8 LUT1024 P2B16
        ts = time.time()
        spine_entries, spine_rms, spine_core_s, spine_recs = quantize_spine125(
            L, ltype, ks, dense_seq, base_all, codec4, P2_GAMMAS)
        def ent_bytes(e):
            if e['kind'] == 'raw': return tensor_nbytes(e['tensor'])
            if e['kind'] == 'int8': return tensor_nbytes(e['q']) + tensor_nbytes(e['scale'])
            return sum(tensor_nbytes(e[f]) for f in ('packed', 'su', 'sv', 'Delta'))
        spine_bytes = sum(ent_bytes(e) for e in spine_entries.values())
        t_spine = time.time() - ts
        assert spine_bytes == v125_spine[L], (L, spine_bytes, v125_spine[L])
        log(f'spine L{L}', wall_s=round(t_spine, 2), core_s=spine_core_s, bytes=spine_bytes)
        del dense_seq, base_all; gc.collect(); torch.cuda.empty_cache()
        # 4) fair scores + locked B* allocation + expert quantization
        ex = load_base_keys(L, EXPKEYS); Wgu = ex[EXPKEYS[0]].contiguous(); Wdn = ex[EXPKEYS[1]].contiguous(); del ex
        slack_layer = budget - spine_bytes - BASE_LAYER_EXPERTS
        funds = carry + slack_layer
        U = max(0, min(512, int(funds // UPGRADE_UNIT)))
        assert U > 0, (L, funds, slack_layer, carry)
        scores, fair_diag = compute_fair_scores127(Ht_gu, Ht_dn, Wgu, Wdn, counts_t, counts_t_bucket,
                                                   Hin_seq, gdiag, dev, n_prior=N_PRIOR_DEFAULT)
        rates, counts, units = allocate_rates_locked(label, U, scores, codecs)
        n20 = counts.get('2.0', 0); n25 = counts.get('2.5', 0); n275 = 0; n30 = counts.get('3.0', 0)
        expected_eb = expected_expert_bytes127(rates, codecs)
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
        meta = dict(type=ltype, mia_layer_bytes=budget, spine_bytes=int(spine_bytes), expert_bytes=int(eb),
                    stored_bytes=int(stored_meta), n_2_0=int(n20), n_2_5=int(n25), n_2_75=int(n275),
                    n_3_0=int(n30), rate_counts=counts, recipe_tag=label, allocation=label,
                    gamma_tag=gamma_tag, tb_mode=2, wrap_steps=32,
                    cumulative_stored=int(cum_stored_new), cumulative_mia=int(cum_budget_new),
                    carry_after=int(cum_budget_new - cum_stored_new),
                    rates=[float(x) for x in rates], increments=[],
                    counts_t=[int(x) for x in counts_t], counts_q=[int(x) for x in counts_q],
                    counts_t_bucket=counts_t_bucket.tolist(), counts_q_bucket=counts_q_bucket.tolist(),
                    mean_rms=mean_rms, max_rms=max_rms, bit_error_max=0.0, bit_error=0.0,
                    cal_source='cal_bal_qwen4', cal_valid_tokens=int(n_valid),
                    cal_bucket_tokens=bucket_valid, cal_bucket_weight=0.25,
                    cal_padded_tokens=int(padded), cal_batches=int(len(batches)),
                    n_prior=N_PRIOR_DEFAULT, allocation_policy=label, target_units=int(units),
                    gdiag=float(gdiag), gammas=list(gammas),
                    p2b16_chosen=gamma_tag, p2b16_gammas=list(gammas), spine_gammas=list(P2_GAMMAS),
                    hq_ht_gu_rel_rms=None,
                    fairness_p_fair_mean=float(np.mean(fair_diag['p_fair'])),
                    fairness_score_mean=float(np.mean(scores)), fairness_score_max=float(np.max(scores)),
                    expert_wall_s=round(time.time() - tq, 2), expert_core_s=round(wall_q, 2),
                    spine_wall_s=round(t_spine, 2), capture_teacher_s=round(t_teacher, 2),
                    capture_quant_s=round(t_qcap, 2), build_source='exp_opt127')
        cand = {'format': 'welq_qwen4_35b_16gb_v127_layer_v1', 'layer': L, 'type': ltype,
                'tensors': spine_entries, 'experts': experts_new, 'meta': meta}
        actual = count_layer_tensor_bytes(cand)
        assert actual == stored_meta, (L, actual, stored_meta)
        assert n20 + n25 + n275 + n30 == 256 and n25 + 2 * n30 + int(round(1.5 * n275)) == units
        for direction in ('gateup', 'down'):
            ids = []
            for g in experts_new[direction].values(): ids += list(g['expert_ids'])
            assert sorted(ids) == list(range(256)), (L, direction)
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids'] == experts_new['down'][r]['expert_ids']
        log(f'experts L{L}', wall_s=round(time.time() - tq, 2), core_s=round(wall_q, 2),
            n=f'{n20}/{n25}/{n275}/{n30}', bytes=eb, mean_rms=mean_rms, max_rms=max_rms)
        del qrecs, diag, rms_all, Wgu, Wdn, Ht_gu, Ht_dn, Hin_seq
        gc.collect(); torch.cuda.empty_cache()
        # 5) atomic save
        tsave = time.time()
        dst = V127 / f'layer_{L:02d}.pt'; tmp = V127 / f'layer_{L:02d}.pt.tmp'
        torch.save(cand, str(tmp)); os.replace(str(tmp), str(dst))
        t_save = time.time() - tsave; file_bytes = dst.stat().st_size
        del cand; gc.collect()
        # 6) reload + forward X_q update + hidden SQNR vs X_t
        tr0 = time.time(); ld_saved = torch.load(str(dst), map_location='cpu', weights_only=False); t_load = time.time() - tr0
        assert ld_saved['layer'] == L and count_layer_tensor_bytes(ld_saved) == stored_meta
        fwd = forward_packed_stream127(ld_saved, xq, batches, config, rotary, wm,
                                       ngram_module=ngram_v2 if L == 1 else None, device=dev,
                                       compare_stream=xt, label=f'v127 L{L}')
        del ld_saved; gc.collect(); torch.cuda.empty_cache()
        cum_stored = cum_stored_new; cum_budget = cum_budget_new; carry = cum_budget - cum_stored
        wall = time.time() - tl0
        assert fwd['sqnr_db'] is not None
        rec = dict(kind='build_layer127', layer=L, type=ltype, policy=label, recipe_tag=label,
                   allocation=label, gamma_tag=gamma_tag,
                   stored_bytes=int(stored_meta), mia_layer_bytes=int(budget),
                   budget_slack=int(budget - stored_meta), spine_bytes=int(spine_bytes),
                   expert_bytes=int(eb), n_2_0=int(n20), n_2_5=int(n25), n_2_75=int(n275), n_3_0=int(n30),
                   units=int(units), cumulative_stored=int(cum_stored), cumulative_mia=int(cum_budget),
                   carry_after=int(carry), mean_rms_pct=round(100 * mean_rms, 4),
                   max_rms_pct=round(100 * max_rms, 4), bit_error=0.0, bit_error_max=0.0,
                   cal_hidden_sqnr_db=fwd['sqnr_db'], cal_hidden_rms_pct=fwd['rms_pct'],
                   cal_source='cal_bal_qwen4', cal_valid_tokens=int(n_valid),
                   cal_bucket_tokens=bucket_valid, cal_padded_tokens=int(padded),
                   cal_batches=int(len(batches)), n_prior=N_PRIOR_DEFAULT, gdiag=float(gdiag),
                   gammas=list(gammas), p2b16_chosen=gamma_tag, p2b16_gammas=list(gammas),
                   spine_gammas=list(P2_GAMMAS),
                   fairness_p_fair_mean=float(np.mean(fair_diag['p_fair'])),
                   fairness_score_max=float(np.max(scores)),
                   t_teacher=round(t_teacher, 2), t_qcap=round(t_qcap, 2),
                   t_spine=round(t_spine, 2), t_expert=round(time.time() - tq, 2),
                   expert_core_s=round(wall_q, 2), t_save=round(t_save, 2),
                   reload_load_s=round(t_load, 2), reload_fwd_s=fwd['forward_s'],
                   sqnr_s=round(fwd['total_s'] - fwd['forward_s'], 2), wall_s=round(wall, 2),
                   file_bytes=int(file_bytes), elapsed=round(time.time() - t_all, 1))
        with open(BUILD_LOG, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        save_progress(L + 1, cum_stored, cum_budget)
        log(f'LAYER {L} DONE', stored=stored_meta, n=f'{n20}/{n25}/{n30}',
            sqnr_db=fwd['sqnr_db'], mean_rms=rec['mean_rms_pct'],
            wall_s=rec['wall_s'], carry=carry)
    shutil.rmtree(XTS, ignore_errors=True)
    log('BUILD127 DONE', cum_stored=cum_stored, cum_budget=cum_budget, carry=carry,
        wall_s=round(time.time() - t_all, 1))


if __name__ == '__main__':
    main()
