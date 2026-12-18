"""exp121 Step 0: L25 top-32 diagnostics (v118/R1/R2/Mia) + real cal_long V2-Col256
requantization of R1b/R1c refinements at n_prior=1024.

R1b: n_prior=1024, score allocation S_e = p_route_e * trace(W_e H_eff_e W_e^T) over the
     exact same 28 v118 L25 upgrade units (same 209,717,248 B expert bytes).
R1c: n_prior=1024, exact v118 L25 bitrates.
Full teacher prefix -> X_t(25) disk stream -> H_t capture; v118 X_q prefix -> H_q capture;
H_seq = 0.8 H_q + 0.2 H_t blended expert means; real quantize_welq_batch per candidate.
"""
from __future__ import annotations
import sys, os, json, time, math, gc, shutil, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt121/scripts'))
import numpy as np, torch
from stream121 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
                       load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream, HessCapture,
                       blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       V118, BASE, WORK, RES, chk_tensor_bytes, prep_batch, HC, EOS)
from quant121 import (make_codecs_exp, expert_gdiag, compute_scores, allocate_rates,
                      quantize_experts, expert_bytes_of, gateup_H_eff, down_H_eff,
                      N_PRIOR_DEFAULT)
from packed118 import load_base_keys, UPGRADE_UNIT

EXPKEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
LSTAR = 25
MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
REPO_EX = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')

def log(msg, **kw):
    print('[step0_121]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)

@torch.no_grad()
def load_mia_l25():
    from forensic119_lib import MiaAccess
    if str(REPO_EX) not in sys.path: sys.path.insert(0, str(REPO_EX))
    import argparse as _ap
    from exllamav3 import model_init
    parser = _ap.ArgumentParser(); model_init.add_args(parser, cache=True)
    pa = parser.parse_args(['-m', str(MIA), '-cs', '256', '-nw'])
    t0 = time.time()
    res = model_init.init(pa, quiet=True, progress=False, device=torch.device('cuda:0'))
    model = res[0]; ma = MiaAccess(model)
    gu, dn = ma.experts(LSTAR)
    log('Mia L25 experts extracted', wall_s=round(time.time()-t0, 2), gu=tuple(gu.shape), dn=tuple(dn.shape))
    try: model.unload()
    except Exception: pass
    del ma, model, res; gc.collect(); torch.cuda.empty_cache()
    return gu, dn

@torch.no_grad()
def teacher_prefix_capture_chunked(Lstar, batches, base_model, ngram_bf, config, rotary, dev='cuda:0',
                                   chunk_tokens=300000):
    from stream121 import ROOT
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16,
                    mode='r', shape=(248320, 2048))
    xmem = DiskStream(WORK / 'stream_xt_step0_121', create=True, clear=True)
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
                    xmem.store(bi, out); hs[j] = None
                else:
                    hs[j] = out
                del inp, out
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L == Lstar - 1 or (ci == 0 and L % 5 == 0):
                log(f'teacher prefix chunk {ci+1}/{len(chunks)} L{L} chunk_s={time.time()-tc:.1f} total_s={time.time()-t0:.0f}')
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    log('teacher X_t(L*) disk stream built; capturing H_t', L=Lstar, wall_s=round(time.time()-t0,1))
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
            log(f'H_t capture batch {bi+1}/{len(batches)} total_s={time.time()-t0:.0f}')
    acc.detach(); del lay
    Ht_gu, Ht_dn, Hin_t, counts_t = acc.finish_means_gpu(n_valid)
    acc.free_sums(); del acc; gc.collect(); torch.cuda.empty_cache()
    # free teacher disk stream now
    shutil.rmtree(WORK / 'stream_xt_step0_121', ignore_errors=True)
    return Ht_gu, Ht_dn, Hin_t, counts_t, round(time.time() - t0, 2)

@torch.no_grad()
def compute_candidate_top32_stats(name, Wgu_q, Wdn_q, Wgu_ref, Wdn_ref, ids,
                                  Hgu, Hdn, counts_t, Hin_seq, gdiag, dev, n_prior=1024.0):
    """Top-32 per-expert RMS% and H_eff-weighted output norm ratio for one candidate."""
    out = []
    for direction in ('gateup', 'down'):
        if direction == 'gateup':
            H = gateup_H_eff(Hgu, ids, counts_t, Hin_seq, dev, n_prior=n_prior)
            Qm = Wgu_q[ids].to(dev, dtype=torch.float32)
            Rm = Wgu_ref[ids].to(dev, dtype=torch.float32)
        else:
            H = down_H_eff(Hdn, ids, counts_t, gdiag, dev)
            Qm = Wdn_q[ids].to(dev, dtype=torch.float32)
            Rm = Wdn_ref[ids].to(dev, dtype=torch.float32)
        rms_l = []; nr_l = []
        for a in range(0, len(ids), 8):
            b = min(len(ids), a + 8)
            q = Qm[a:b]; r = Rm[a:b]; h = H[a:b]
            err = (q - r).square().sum(dim=(1,2)).sqrt()
            sig = r.square().sum(dim=(1,2)).sqrt().clamp_min(1e-30)
            rms_l.extend((err / sig).cpu().tolist())
            nq = ((torch.bmm(q, h) * q).sum(dim=(1,2))).clamp_min(1e-30)
            nf = ((torch.bmm(r, h) * r).sum(dim=(1,2))).clamp_min(1e-30)
            nr_l.extend(torch.sqrt(nq / nf).cpu().tolist())
            del q, r, h, err, sig, nq, nf
        out.append(dict(candidate=name, direction=direction, ids=[int(x) for x in ids],
                        mean_rms_pct=float(np.mean(rms_l)*100.0), max_rms_pct=float(np.max(rms_l)*100.0),
                        mean_norm_ratio=float(np.mean(nr_l)), min_norm_ratio=float(np.min(nr_l)),
                        max_norm_ratio=float(np.max(nr_l)), n_prior=n_prior))
        del H, Qm, Rm
        torch.cuda.empty_cache()
    return out

@torch.no_grad()
def main():
    t_all = time.time(); dev = 'cuda:0'
    batches = build_batches()
    n_valid = sum(b['n_valid'] for b in batches)
    log('batches', n=int(len(batches)), valid=int(n_valid), padded=int(sum(b['n_tokens'] for b in batches)))
    # routing/top32 from exp120 Step0.1
    routing = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt120/results/step0_routing120.jsonl') if l.strip()]
    r25 = [r for r in routing if r['layer'] == LSTAR][0]
    counts_ag = r25['counts']; wm_ag = r25['wm']
    top32 = sorted(range(256), key=lambda e: (-counts_ag[e], -wm_ag[e], e))[:32]
    log('top-32 Agentic routed L25 experts selected', top=top32)
    # load v118 metadata / base weights
    v118_ld = torch.load(str(V118 / f'layer_{LSTAR:02d}.pt'), map_location='cpu', weights_only=False)
    vmeta = v118_ld['meta']
    units_v118 = int(vmeta['n_2_5']) + 2 * int(vmeta['n_3_0'])
    assert units_v118 == 28 and len(vmeta['increments']) == units_v118
    base_ex = load_base_keys(LSTAR, EXPKEYS)
    Wgu = base_ex[EXPKEYS[0]].contiguous(); Wdn = base_ex[EXPKEYS[1]].contiguous(); del base_ex
    v118_rates = [float(x) for x in vmeta['rates']]
    # extract Mia L25 experts before any Hessian allocations
    mia_gu, mia_dn = load_mia_l25()
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalLongNgramBF16(device=dev)
    ngram_nf = CalLongNgramNF4(device=dev)
    cache_path = WORK / 'step0_H_121.pt'
    if cache_path.exists():
        log('loading cached H_seq', path=str(cache_path))
        c = torch.load(str(cache_path), map_location='cpu', weights_only=False)
        Hgu = c['Hgu'].to(dev); Hdn = c['Hdn'].to(dev); Hin_seq = c['Hin_seq'].to(dev)
        counts_t = np.asarray(c['counts_t'], dtype=np.int64); counts_q = np.asarray(c['counts_q'], dtype=np.int64)
        hq_ht_gu_rel = float(c['hq_ht_gu_rel']); hq_ht_dn_rel = float(c['hq_ht_dn_rel'])
        gdiag = float(c['gdiag']); t_teacher = float(c['t_teacher'])
        n_valid = int(c['n_valid'])
        del c; gc.collect(); torch.cuda.empty_cache()
        skip_capture = True
    else:
        skip_capture = False
    if not skip_capture:
        # ---- Teacher H_t at L25 ----
        Ht_gu, Ht_dn, Hin_t, counts_t, t_teacher = teacher_prefix_capture_chunked(
            LSTAR, batches, base_model, ngram_bf, config, rotary, dev=dev)
        log('teacher H_t done', wall_s=t_teacher, counts_sum=int(counts_t.sum()), nonzero=int((counts_t>0).sum()))
        # ---- Quantized prefix v118 through L24 -> H_q ----
        tl = time.time()
        xq = MemStream()
        init_streams_from_embeddings(batches, disk_stream=None, mem_stream=xq, device=dev)
        log('X_q init done', wall_s=round(time.time()-tl,1))
        for L in range(LSTAR):
            tl = time.time()
            ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
            lay = make_packed_layer(L, ld, config, wm, ngram_module=ngram_nf if L == 1 else None, device=dev)
            run_layer_stream(lay, xq, batches, config, rotary, update=True, label=f'v118 L{L}', verbose=True)
            del lay, ld; gc.collect(); torch.cuda.empty_cache()
            rec = dict(kind='step0_prefix121', layer=L, quant_layer_s=round(time.time()-tl,2), elapsed=round(time.time()-t_all,1))
            with open(RES/'step0_progress121.jsonl','a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
            log(f'X_q prefix L{L} done', layer_s=round(time.time()-tl,1), elapsed=round(time.time()-t_all,1))
        tl = time.time()
        lay = make_bf16_layer(base_model, LSTAR, None)
        acc_q = HessCapture(device=dev); acc_q.attach(lay)
        run_layer_stream(lay, xq, batches, config, rotary, update=False, valid_t=True,
                         label=f'Hq L{LSTAR}', verbose=True)
        acc_q.detach()
        counts_q = acc_q.counts.astype(np.int64).copy()
        log('H_q captured', wall_s=round(time.time()-tl,1), counts_sum=int(counts_q.sum()), nonzero=int((counts_q>0).sum()))
        vt = torch.from_numpy(counts_t > 0).to(dev); vq = torch.from_numpy(counts_q > 0).to(dev)
        both = vt & vq
        def rel_rms(Ht, Hq_sum, counts_q, both):
            cq = torch.from_numpy(counts_q.astype(np.float32)).to(dev).clamp_min(1.0)[:, None, None]
            rel_sq = 0.0; rel_n = 0
            for e0 in range(0, 256, 16):
                e1 = min(256, e0 + 16); m = both[e0:e1]
                if not m.any(): continue
                ht = Ht[e0:e1][m].float(); hq = (Hq_sum[e0:e1] / cq[e0:e1])[m]
                num = (hq - ht).square().sum(dim=(1,2)).sqrt()
                den = ht.square().sum(dim=(1,2)).sqrt().clamp_min(1e-30)
                r = num / den
                rel_sq += float(r.square().sum()); rel_n += int(r.numel())
            return round((rel_sq / max(rel_n, 1)) ** 0.5, 6), rel_n
        hq_ht_gu_rel, _ = rel_rms(Ht_gu, acc_q.H_ex, counts_q, both)
        hq_ht_dn_rel, _ = rel_rms(Ht_dn, acc_q.H_exd, counts_q, both)
        Hin_q = (acc_q.H_layer_in / float(n_valid)).float()
        Hin_seq = (0.8 * Hin_q + 0.2 * Hin_t).float()
        blend_quant_into_ht(Ht_gu, Ht_dn, acc_q, counts_t, counts_q)
        acc_q.free_sums(); del acc_q, lay, xq; gc.collect(); torch.cuda.empty_cache()
        Hgu, Hdn = Ht_gu, Ht_dn
        gdiag = expert_gdiag(Hdn, counts_t)
        log('H_seq blended', hq_ht_gu_rel=hq_ht_gu_rel, hq_ht_dn_rel=hq_ht_dn_rel, gdiag=gdiag,
            hin_norm=float(Hin_seq.norm()))
        torch.save(dict(Hgu=Hgu.cpu(), Hdn=Hdn.cpu(), Hin_seq=Hin_seq.cpu(),
                        counts_t=[int(x) for x in counts_t], counts_q=[int(x) for x in counts_q],
                        hq_ht_gu_rel=hq_ht_gu_rel, hq_ht_dn_rel=hq_ht_dn_rel,
                        gdiag=float(gdiag), t_teacher=float(t_teacher), n_valid=int(n_valid)),
                   str(cache_path))
        Hgu = Hgu.to(dev); Hdn = Hdn.to(dev); Hin_seq = Hin_seq.to(dev)
        log('saved H_seq cache', path=str(cache_path), mb=round(cache_path.stat().st_size/2**20,1))
    # ---- top32 stats: v118 and Mia (R1/R2 from saved proof jsonl) ----
    from forensic119_lib import decode_layer_state_lowmem
    sd118 = decode_layer_state_lowmem(v118_ld, device=dev, exp_bs=8)
    Wgu118 = sd118['mlp.experts.gate_up_proj']; Wdn118 = sd118['mlp.experts.down_proj']
    stats_rows = []
    stats_rows += compute_candidate_top32_stats('v118', Wgu118, Wdn118, Wgu, Wdn, top32,
                                                 Hgu, Hdn, counts_t, Hin_seq, gdiag, dev)
    stats_rows += compute_candidate_top32_stats('Mia', mia_gu, mia_dn, Wgu, Wdn, top32,
                                                 Hgu, Hdn, counts_t, Hin_seq, gdiag, dev)
    del sd118, Wgu118, Wdn118, mia_gu, mia_dn; gc.collect(); torch.cuda.empty_cache()
    # R1/R2 rows from exp120 proof diagnostics (same top32 ids)
    diag120 = [json.loads(l) for l in open(ROOT/'exp_opt/exp_opt120/results/proof_expert_rms120.jsonl') if l.strip()]
    q120 = {json.loads(l)['candidate'].split('_')[0]: json.loads(l)
            for l in open(ROOT/'exp_opt/exp_opt120/results/proof_quant120.jsonl') if l.strip()}
    for cand in ('R1','R2'):
        rates = [float(x) for x in q120[cand]['rates']]
        for direction in ('gateup','down'):
            xs = [d for d in diag120 if d['candidate']==cand and d['direction']==direction and d['expert'] in top32]
            assert len(xs)==32
            stats_rows.append(dict(candidate=cand, direction=direction, ids=[int(x) for x in top32],
                mean_rms_pct=float(np.mean([d['rms'] for d in xs])*100.0),
                max_rms_pct=float(np.max([d['rms'] for d in xs])*100.0),
                mean_norm_ratio=float(np.mean([d['norm_ratio_h'] for d in xs])),
                min_norm_ratio=float(np.min([d['norm_ratio_h'] for d in xs])),
                max_norm_ratio=float(np.max([d['norm_ratio_h'] for d in xs])),
                n_prior=float(q120[cand]['n_prior'])))
        cnt = [sum(1 for e in top32 if abs(rates[e]-r)<1e-9) for r in (2.0,2.5,3.0)]
        stats_rows.append(dict(candidate=cand, summary_only=True, top32=[int(x) for x in top32],
                               n_2_0=cnt[0], n_2_5=cnt[1], n_3_0=cnt[2]))
    # v118/Mia bpw counts
    for cand, rates in [('v118', v118_rates), ('Mia', None)]:
        if rates is not None:
            cnt = [sum(1 for e in top32 if abs(rates[e]-r)<1e-9) for r in (2.0,2.5,3.0)]
            stats_rows.append(dict(candidate=cand, summary_only=True, top32=[int(x) for x in top32],
                                   n_2_0=cnt[0], n_2_5=cnt[1], n_3_0=cnt[2]))
        else:
            stats_rows.append(dict(candidate=cand, summary_only=True, top32=[int(x) for x in top32],
                                   n_2_0=None, n_2_5=None, n_3_0=None, note='EXL3-v2-12GB non-Col256'))
    # print compact summary
    for cand in ('v118','R1','R2','Mia'):
        rs=[r for r in stats_rows if r.get('candidate')==cand and not r.get('summary_only')]
        sm=[r for r in stats_rows if r.get('candidate')==cand and r.get('summary_only')][0]
        log(f'TOP32 {cand}', rms_pct=round(float(np.mean([r['mean_rms_pct'] for r in rs])),3),
            norm_ratio=round(float(np.mean([r['mean_norm_ratio'] for r in rs])),5),
            n200=sm['n_2_0'], n250=sm['n_2_5'], n300=sm['n_3_0'])
    # ---- Scores n_prior=1024 and quantize R1b / R1c ----
    tl = time.time()
    scores1024, eg, ed = compute_scores(Hgu, Hdn, Wgu, Wdn, counts_t, Hin_seq, gdiag, dev,
                                        n_prior=1024.0, return_components=True)
    log('scores n_prior=1024 done', wall_s=round(time.time()-tl,2), sum=float(np.sum(scores1024)))
    rates_r1b, inc_r1b = allocate_rates(scores1024, units_v118)
    n20b=sum(1 for r in rates_r1b if abs(r-2.0)<1e-9); n25b=sum(1 for r in rates_r1b if abs(r-2.5)<1e-9); n30b=sum(1 for r in rates_r1b if abs(r-3.0)<1e-9)
    log('R1b allocation', n20=n20b, n25=n25b, n30=n30b, units=int(n25b+2*n30b))
    codecs = make_codecs_exp()
    results = {}
    for tag, n_prior, rates, inc_recs in [
        ('R1b_scoreAlloc1024', 1024.0, rates_r1b, inc_r1b),
        ('R1c_v118Rates1024', 1024.0, v118_rates, list(vmeta['increments'])),
    ]:
        tq = time.time()
        n20 = sum(1 for r in rates if abs(r-2.0)<1e-9)
        n25 = sum(1 for r in rates if abs(r-2.5)<1e-9)
        n30 = sum(1 for r in rates if abs(r-3.0)<1e-9)
        assert n25 + 2*n30 == units_v118
        experts_new, rms_all, wall_q, qrecs, diag = quantize_experts(
            LSTAR, Wgu, Wdn, rates, Hgu, Hdn, counts_t, Hin_seq, gdiag, codecs, dev, n_prior=n_prior)
        eb = expert_bytes_of(experts_new)
        assert eb == int(vmeta['expert_bytes']) == 209717248, (tag, eb)
        cand = {
            'format': v118_ld['format'], 'layer': LSTAR, 'type': v118_ld['type'],
            'tensors': v118_ld['tensors'], 'experts': experts_new,
            'meta': dict(vmeta,
                         rates=[float(x) for x in rates], increments=inc_recs,
                         n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                         spine_bytes=int(vmeta['spine_bytes']), expert_bytes=int(eb),
                         stored_bytes=int(vmeta['spine_bytes']) + int(eb),
                         counts_t=[int(x) for x in counts_t], counts_q=[int(x) for x in counts_q],
                         mean_rms=round(float(np.mean(rms_all)), 6) if rms_all else 0.0,
                         max_rms=round(float(np.max(rms_all)), 6) if rms_all else 0.0,
                         bit_error_max=0.0, cal_source='cal_long_qwen4',
                         cal_valid_tokens=int(n_valid), cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                         cal_batches=int(len(batches)), n_prior=float(n_prior), proof_tag=tag,
                         expert_wall_s=round(time.time()-tq,2), expert_core_s=round(wall_q,2),
                         norm_ratio_h_min=float(min(d['norm_ratio_h'] for d in diag)),
                         norm_ratio_h_max=float(max(d['norm_ratio_h'] for d in diag)),
                         rms_min=float(min(d['rms'] for d in diag)),
                         rms_max=float(max(d['rms'] for d in diag)),
                         hq_ht_gu_rel_rms=hq_ht_gu_rel, hq_ht_dn_rel_rms=hq_ht_dn_rel,
                         gdiag=float(gdiag), build_source='exp_opt121_step0')
        }
        actual = chk_tensor_bytes(cand)
        assert actual == int(vmeta['stored_bytes']) == 246449560, (tag, actual)
        assert cand['meta']['n_2_0'] + cand['meta']['n_2_5'] + cand['meta']['n_3_0'] == 256
        for direction in ('gateup','down'):
            assert sorted(sum([list(g['expert_ids']) for g in experts_new[direction].values()], [])) == list(range(256))
        for r in experts_new['gateup']:
            assert experts_new['gateup'][r]['expert_ids'] == experts_new['down'][r]['expert_ids']
        out_path = WORK / f'proof_{tag.split("_")[0]}_L{LSTAR:02d}.pt'
        tmp = out_path.with_suffix('.pt.tmp')
        torch.save(cand, str(tmp)); os.replace(tmp, out_path)
        with open(RES/'step0_expert_rms121.jsonl','a') as f:
            for d in diag:
                dd=dict(d); dd.update(candidate=tag.split('_')[0], layer=LSTAR); f.write(json.dumps(dd,sort_keys=True)+'\n')
        rec_q = dict(kind='step0_quant121', candidate=tag, layer=LSTAR, n_prior=float(n_prior),
                     rates=[float(x) for x in rates], increments=inc_recs,
                     n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                     expert_bytes=int(eb), stored_bytes=int(cand['meta']['stored_bytes']),
                     mean_rms=float(cand['meta']['mean_rms']), max_rms=float(cand['meta']['max_rms']),
                     norm_ratio_h_min=float(cand['meta']['norm_ratio_h_min']),
                     norm_ratio_h_max=float(cand['meta']['norm_ratio_h_max']),
                     wall_s=round(time.time()-tq,2), expert_core_s=round(wall_q,2),
                     candidate_file=str(out_path), scores_sum=float(np.sum(scores1024)),
                     gdiag=float(gdiag), hq_ht_gu_rel_rms=hq_ht_gu_rel, hq_ht_dn_rel_rms=hq_ht_dn_rel,
                     cal_valid_tokens=int(n_valid), cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)),
                     cal_batches=int(len(batches)), bit_error_max=0.0)
        with open(RES/'step0_quant121.jsonl','a') as f: f.write(json.dumps(rec_q,sort_keys=True)+'\n')
        results[tag] = str(out_path)
        log('PROOF QUANT DONE', tag=tag, n20=n20, n25=n25, n30=n30, bytes=eb,
            mean_rms=round(rec_q['mean_rms']*100,2), wall=round(time.time()-tq,1))
        del experts_new, cand, qrecs, diag, rms_all; gc.collect(); torch.cuda.empty_cache()
    cap = dict(kind='step0_capture121', layer=LSTAR, cal_valid_tokens=int(n_valid),
               cal_padded_tokens=int(sum(b['n_tokens'] for b in batches)), cal_batches=int(len(batches)),
               counts_t_sum=int(counts_t.sum()), counts_q_sum=int(counts_q.sum()),
               counts_t_nonzero=int((counts_t>0).sum()), counts_q_nonzero=int((counts_q>0).sum()),
               gdiag=float(gdiag), hq_ht_gu_rel_rms=hq_ht_gu_rel, hq_ht_dn_rel_rms=hq_ht_dn_rel,
               top32=[int(x) for x in top32], scores1024_sum=float(np.sum(scores1024)),
               units_v118=int(units_v118), candidates=results, teacher_s=t_teacher,
               wall_s=round(time.time()-t_all,1))
    with open(RES/'step0_capture121.jsonl','w') as f: f.write(json.dumps(cap,sort_keys=True)+'\n')
    with open(RES/'step0_top32_stats121.jsonl','w') as f:
        for r in stats_rows: f.write(json.dumps(r,sort_keys=True)+'\n')
    log('STEP0 REFINE DONE', wall_s=round(time.time()-t_all,1))

if __name__ == '__main__':
    main()
