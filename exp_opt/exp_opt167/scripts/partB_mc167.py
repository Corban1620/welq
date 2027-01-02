"""exp167 Part B Monte Carlo distribution parity test (T=1, top_p=.95, min_p=.005)."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import sys, json, math, argparse, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partB_mc167.jsonl'


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


@torch.no_grad()
def run_mc(tier, n_trials=2000):
    os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from welq.spec.sampling import filtered_probs_rows, pointmass_reject_pair, dflash_reject_pair
    from transformers import AutoTokenizer
    ckpt = ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{tier}bpw'
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    text = 'Write a short paragraph explaining how rain forms in clouds and why droplets fall.'
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
    eng.step(int(lg.argmax().item()), use_graph=True)
    # Find a target row with peaked filtered distribution (expected MC TV noise <= 0.0075)
    best = None
    T, TOPP, MINP = 1.0, 0.95, 0.005
    for pos in range(40):
        pending = int(lg.argmax().item()) if pos == 0 else int(pending)
        eng.step(pending, use_graph=True)
        row = eng.logits.detach().float().clone()
        p0 = filtered_probs_rows(row, T, TOPP, 0, MINP)
        supp = int((p0 > 0).sum().item())
        noise = 0.5 * math.sqrt(2.0 / (math.pi * n_trials)) * float(torch.sqrt(p0 * (1.0 - p0)).sum().item())
        if 2 <= supp <= 256 and noise < 0.0085:
            best = (row, p0, supp, noise)
            break
        if best is None or noise < best[3]:
            best = (row, p0, supp, noise)
        pending = int(torch.multinomial(p0, 1).item())
    row, p_ref, supp, noise = best
    p_row2d = p_ref.unsqueeze(0)
    gen = torch.Generator(device=eng.dev).manual_seed(167001)

    # 1) Target K=0 direct draws from filtered p_ref (N=n_trials) vs exact categorical p_ref
    h_k0 = torch.zeros(p_ref.numel(), dtype=torch.float64, device=p_ref.device)
    for i in range(0, n_trials, 200):
        us = torch.rand(min(200, n_trials - i), device=p_ref.device, generator=gen)
        # vectorized inverse CDF across batch of uniforms on same p_ref
        cdf = torch.cumsum(p_ref, 0)
        toks = torch.searchsorted(cdf, (us * cdf[-1]).clamp(min=0.0)).clamp(max=p_ref.numel() - 1)
        h_k0.scatter_add_(0, toks, torch.ones_like(toks, dtype=torch.float64))
    pk = h_k0 / n_trials
    # Baseline noise sanity of K=0 empirical vs p_ref (informational)

    # 2) Point-mass proposal (lookup-style draft = argmax of p_ref or shifted token with p>0)
    topv, topi = torch.topk(p_ref, 8)
    # choose a non-top-1 draft too to exercise rejection: 2nd most probable token
    d_draft = int(topi[min(1, len(topi) - 1)].item())
    us1 = torch.rand(n_trials, 2, device=eng.dev, generator=gen)
    p_stack = p_row2d.repeat(2, 1)
    dts_t = torch.tensor([d_draft], device=eng.dev, dtype=torch.long)
    pm_outs = [pointmass_reject_pair(p_stack, dts_t, us1[i]) for i in range(n_trials)]
    pm_pairs = torch.stack(pm_outs)
    d0 = int(dts_t[0].item())
    b_all = torch.where(pm_pairs[:, 0] >= 1, torch.full_like(pm_pairs[:, 1], d0), pm_pairs[:, 1])
    h_pm = torch.bincount(b_all, minlength=p_ref.numel()).to(torch.float64)
    hpm = h_pm / n_trials
    tv_pm = 0.5 * float((hpm - p_ref.double()).abs().sum().item())
    rej_frac = 0.0
    # also acceptance rate from formula: all rejections counted analytically via residual not needed; compute acc rate separately quickly
    append(dict(kind='partB_mc_pointmass167', tier=tier, N=n_trials, temperature=T, top_p=TOPP, min_p=MINP,
                support=supp, expected_tv_noise=round(noise, 6), draft=d_draft, p_draft=round(float(p_ref[d_draft].item()), 6),
                tv=round(tv_pm, 6), tv_k0_baseline=round(0.5 * float((pk - p_ref.double()).abs().sum().item()), 6),
                pass_tv=bool(tv_pm <= 0.012)))

    # 3) Distributional DFlash proposal (real drafter distribution or synthetic peaked shortlist q over top-256 target logits)
    dflash_sess = None
    try:
        QT = float(os.environ.get('WELQ_DFLASH_QTEMP', '1.0'))
        df = NemoChonkDFlash2(eng, str(ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'), verbose=False)
        df.reset(0)
        _ids, ql, loc, sl = df.draft_distribution(int(row.argmax().item()), int(eng.pos), need=1, qtemp=QT, generator=gen)
        # Use ql[0] (shortlist logits), loc[0] and sl (shortlist ids) with target p_row computed for state row
        # ql corresponds to drafts drawn from df; loc from generator draw — pass fresh uniform draws to rejection sampler
        qp0 = torch.softmax(ql[0].float(), -1)
        qcdf = torch.cumsum(qp0, 0)
        us2 = torch.rand(n_trials, 4, device=eng.dev, generator=gen)
        locs = torch.searchsorted(qcdf, us2[:, 2] * qcdf[-1]).clamp(max=ql.shape[1] - 1).to(torch.int64)
        outs = []
        for i in range(n_trials):
            outs.append(dflash_reject_pair(p_stack, ql[0:1], locs[i].reshape(1), sl, us2[i, :2]))
        df_pairs = torch.stack(outs)
        sl_dev = sl.to(device=df_pairs.device, dtype=torch.long)
        locs_dev = locs.reshape(-1).to(device=df_pairs.device, dtype=torch.long)
        draft_toks = sl_dev[locs_dev]
        b_all = torch.where(df_pairs[:, 0] >= 1, draft_toks, df_pairs[:, 1])
        h_df = torch.bincount(b_all, minlength=p_ref.numel()).to(torch.float64)
        hdf = h_df / n_trials
        tv_df = 0.5 * float((hdf - p_ref.double()).abs().sum().item())
        append(dict(kind='partB_mc_dflash167', tier=tier, N=n_trials, temperature=T, top_p=TOPP, min_p=MINP,
                    qtemp=QT, support=supp, expected_tv_noise=round(noise, 6), tv=round(tv_df, 6),
                    pass_tv=bool(tv_df <= 0.012)))
        del df
        torch.cuda.empty_cache()
    except Exception as e:
        append(dict(kind='partB_mc_dflash167', tier=tier, error=f'{type(e).__name__}: {e}', pass_tv=False))
        raise
    # 4) Live end-to-end session step_sampled M=1 path from fixed restored state
    try:
        from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession, _filtered_probs_row
        sess = NemoChonkDFlashSession(eng, None, max_draft=1, lookup=False, verbose=False, spec_mode='off')
        sess.dflash = None
        eng.reset_state()
        lg2, _ = eng.prefill_layer_major(ids, capture_taps=False)
        p_run = lg2.argmax().item()
        # advance a few greedy tokens to a deterministic non-trivial state
        pending_t = int(p_run)
        for _ in range(8):
            eng.step(pending_t, use_graph=True)
            pending_t = int(eng.logits.argmax().item())
        eng.step(pending_t, use_graph=True)
        row_live = eng.logits.detach().float().clone()
        # find a position near here with moderate support by stepping greedily from snap
        best_live = None
        pen0 = pending_t
        for _s in range(60):
            snap_pre = eng.snapshot_recurrent(); pos_pre = int(eng.pos)
            eng.step(pen0, use_graph=True)
            r_c = eng.logits.detach().float().clone()
            p_c = _filtered_probs_row(r_c, T, TOPP, 0, MINP)
            sup_c = int((p_c > 0).sum().item())
            nz = 0.5 * math.sqrt(2.0 / (math.pi * n_trials)) * float(torch.sqrt(p_c * (1.0 - p_c)).sum().item())
            if best_live is None or (2 <= sup_c <= 64 and nz < best_live[6]):
                best_live = (snap_pre, pos_pre, pen0, r_c, p_c, sup_c, nz)
            if 2 <= sup_c <= 32 and nz < 0.007:
                break
            eng.restore_recurrent(snap_pre)
            pen0 = int(torch.multinomial(p_c, 1).item())
        snapL, posL, pendL, rowL, p_refL, suppL, noiseL = best_live
        h_live = torch.zeros(p_refL.numel(), dtype=torch.float64, device=p_refL.device)
        genL = torch.Generator(device=eng.dev).manual_seed(167777)
        sess.lookup = None
        os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '1'
        try:
            for i in range(n_trials):
                eng.restore_recurrent(snapL)
                eng.pos = posL; sess.pos = posL; sess.pending = int(pendL)
                sess.step_sampled(temperature=T, top_p=TOPP, top_k=0, min_p=MINP,
                                  generator=genL, max_new=8)
                b = int(sess.pending)
                h_live[b] += 1.0
        finally:
            os.environ.pop('WELQ_M1_SAMPLE_BURST_DISABLE', None)
        pl = h_live / n_trials
        tv_live = 0.5 * float((pl - p_refL.double()).abs().sum().item())
        append(dict(kind='partB_mc_live_m1_167', tier=tier, N=n_trials, temperature=T, top_p=TOPP, min_p=MINP,
                    support=suppL, expected_tv_noise=round(noiseL, 6), tv=round(tv_live, 6),
                    pass_tv=bool(tv_live <= 0.012)))
        # 5) Burst (pipelined M=1) path: first sampled token after pending
        tv_burst = None
        if os.environ.get('PARTB_MC_BURST', '0') == '1':
            h_burst = torch.zeros(p_refL.numel(), dtype=torch.float64, device=p_refL.device)
            genB = torch.Generator(device=eng.dev).manual_seed(167888)
            os.environ['WELQ_M1_SAMPLE_BURST_DISABLE'] = '0'
            os.environ['WELQ_M1_SAMPLE_BURST'] = '2'
            try:
                for i in range(n_trials):
                    eng.restore_recurrent(snapL)
                    eng.pos = posL; sess.pos = posL; sess.pending = int(pendL)
                    em, _ = sess.step_sampled(temperature=T, top_p=TOPP, top_k=0, min_p=MINP,
                                              generator=genB, max_new=2)
                    b = int(em[1]) if len(em) > 1 else int(sess.pending)
                    h_burst[b] += 1.0
            finally:
                os.environ.pop('WELQ_M1_SAMPLE_BURST_DISABLE', None)
                os.environ.pop('WELQ_M1_SAMPLE_BURST', None)
            pb = h_burst / n_trials
            tv_burst = 0.5 * float((pb - p_refL.double()).abs().sum().item())
            append(dict(kind='partB_mc_burst_m1_167', tier=tier, N=n_trials, temperature=T, top_p=TOPP, min_p=MINP,
                        support=suppL, expected_tv_noise=round(noiseL, 6), tv=round(tv_burst, 6),
                        pass_tv=bool(tv_burst <= 0.012)))
            del h_burst, pb
        del sess, snapL, best_live, h_live, pl
        torch.cuda.empty_cache()
    except Exception as e:
        append(dict(kind='partB_mc_live_m1_167', tier=tier, error=f'{type(e).__name__}: {e}', pass_tv=False))
        raise
    print(f'[partB MC {tier}] pm tv={tv_pm:.6f} dflash tv={tv_df:.6f} live_m1 tv={tv_live:.6f} burst_tv={tv_burst} pass={tv_pm<=0.012 and tv_df<=0.012 and tv_live<=0.012} noise={noise:.5f}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.50', '2.80', '3.00'])
    ap.add_argument('--n', type=int, default=2000)
    a = ap.parse_args()
    run_mc(a.tier, a.n)
