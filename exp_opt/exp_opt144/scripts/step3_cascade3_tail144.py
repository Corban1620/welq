"""exp144 Step 3: non-destructive scratch-copy-only exp141 final_norm+lm_head tail
polish evaluated on the frozen exp139 55-conv / 34,089-token cache before vs after."""
from __future__ import annotations
import os, sys, json, time, math, shutil, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common144 as C
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file

EXP141 = ROOT / 'exp_opt/exp_opt141'
CK141 = EXP141 / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'
EV139 = ROOT / 'exp_opt/exp_opt139' / 'work' / 'eval_suite'
TEACH139 = ROOT / 'exp_opt/exp_opt139' / 'work' / 'teacher_logprobs'
BUILD141 = EXP141 / 'work' / 'extbuild_viterbi141'
SCRATCH = C.WORK / 'cascade3_scratch'
RAWCACHE = C.WORK / 'cascade3_hidden_raw.pt'
LAM_BASELINE = dict(mean_kl=0.022452, median_kl=0.002026, top1=95.421)
HONK_SC_H5 = dict(mean_kl=0.023591, median_kl=0.002082, top1=95.556)


@torch.no_grad()
def capture_exp141_raw_hidden(convs):
    """Read-only pass through exp141 final checkpoint to cache pre-final_norm hidden at targets."""
    if RAWCACHE.exists():
        d = torch.load(str(RAWCACHE), map_location='cpu', weights_only=False)
        if d.get('n_tokens') == 34089:
            return d['hidden'].to('cuda:0', dtype=torch.bfloat16), d['conv_index']
    from welq.models.nemotron_h import (NemotronConfig, rms_norm, mamba_prefill,
        attention_prefill, router_topk, HIDDEN, N_EXPERTS)
    from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta
    cfg = NemotronConfig.from_json(ROOT / 'exp_opt/exp_opt139/work/meta/bf16/config.json')
    wcfg = json.load(open(CK141 / 'welq_config.json'))
    set_layer_meta(wcfg)
    dev = 'cuda:0'
    nl = load_struct_safetensors(CK141 / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16); del nl
    hidden = [F.embedding(torch.tensor(c['ids'], dtype=torch.long, device=dev), emb).to(torch.bfloat16)
              for c in convs]
    del emb; torch.cuda.empty_cache(); t0 = time.time()
    for L in range(cfg.n_layers):
        ld = load_struct_safetensors(CK141 / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, L, cfg, device=dev, build_dir=str(BUILD141)); del ld
        typ = cfg.layer_types[L]
        if typ in ('mamba', 'attention'):
            for i, x in enumerate(hidden):
                h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                y = mamba_prefill(h, w, cfg) if typ == 'mamba' else attention_prefill(h, w, cfg)
                hidden[i] = x + y; del h, y
        else:
            hs = [rms_norm(x, w['block_norm'], cfg.rms_norm_eps) for x in hidden]
            lens = [h.shape[0] for h in hs]; hcat = torch.cat(hs, 0); del hs
            ti, tw = router_topk(hcat, w['gate_w'], w['gate_b'], cfg)
            out_flat = torch.zeros(hcat.shape[0], HIDDEN, dtype=torch.float32, device=dev)
            for e in range(N_EXPERTS):
                rows, ranks = torch.where(ti == e)
                if rows.numel() == 0: continue
                he = hcat.index_select(0, rows)
                a = F.relu(F.linear(he, w['expert_up'][e])).square()
                ye = F.linear(a, w['expert_down'][e])
                ew = tw[rows, ranks].unsqueeze(1)
                out_flat.index_add_(0, rows, ye.float() * ew)
                del he, a, ye, ew
            a_s = F.relu(F.linear(hcat, w['shared_up'])).square()
            ys = F.linear(a_s, w['shared_down']); del a_s
            out = out_flat.to(torch.bfloat16) + ys
            del out_flat, ys, hcat, ti, tw
            off = 0
            for i, n in enumerate(lens):
                hidden[i] = hidden[i] + out[off:off + n]; off += n
            del out
        del w; gc.collect(); torch.cuda.empty_cache()
        if L % 10 == 0 or L == cfg.n_layers - 1:
            print(f'[cascade3_raw] L{L+1}/52 wall {time.time()-t0:.1f}s', flush=True)
    parts = []
    for c, h in zip(convs, hidden):
        idx = torch.tensor([int(p) - 1 for p in c['tpos']], dtype=torch.long, device=dev)
        parts.append(h.index_select(0, idx).to(torch.bfloat16).cpu())
    X = torch.cat(parts, 0).contiguous()
    ci = [dict(id=c['id'], n=len(c['tpos'])) for c in convs]
    torch.save(dict(hidden=X, conv_index=ci, n_tokens=int(X.shape[0])), str(RAWCACHE))
    return X.to(dev), ci


@torch.no_grad()
def decode_head_exact(lm_obj, dev='cuda:0'):
    from welq.quant.nemotron_packed import decode_welq_col128
    meta = dict(M=int(lm_obj['meta']['rows']), N=int(lm_obj['meta']['cols']),
                k=8, k_alt=0, L=8, n_lut=1024, bpw=4.0, blk=128, blk_out=128)
    W = decode_welq_col128(lm_obj['packed'], lm_obj['su'], lm_obj['sv'], lm_obj['Delta'],
                           meta, dev, str(BUILD141), out_dtype=torch.bfloat16)
    V, N = W.shape
    Nres = int(lm_obj['meta']['residual_cols'])
    signs = lm_obj['signs'].to(dev)
    rscale = lm_obj['rscale'].to(dev, dtype=torch.float32)
    shifts = torch.arange(8, device=dev, dtype=torch.uint8)
    for r0 in range(0, V, 4096):
        r1 = min(V, r0 + 4096)
        sg = signs[r0:r1]
        bits = ((sg[:, :, None] >> shifts[None, None, :]) & 1).reshape(r1 - r0, Nres).bool()
        sc = rscale[r0:r1][:, None]
        W[r0:r1, :Nres] = (W[r0:r1, :Nres].float() + torch.where(bits, sc, -sc)).to(torch.bfloat16)
    return W


@torch.no_grad()
def decode_head_main(lm_obj, dev='cuda:0'):
    from welq.quant.nemotron_packed import decode_welq_col128
    meta = dict(M=int(lm_obj['meta']['rows']), N=int(lm_obj['meta']['cols']),
                k=8, k_alt=0, L=8, n_lut=1024, bpw=4.0, blk=128, blk_out=128)
    return decode_welq_col128(lm_obj['packed'], lm_obj['su'], lm_obj['sv'], lm_obj['Delta'],
                              meta, dev, str(BUILD141), out_dtype=torch.bfloat16)


@torch.no_grad()
def score_cache(Xraw, gamma, head, convs, starts, label='', held_from=43):
    """Exact final_norm + lm_head score on full 55-conv / 34,089-token frozen cache."""
    dev = 'cuda:0'
    xf = Xraw.to(dev, dtype=torch.float32)
    Zn = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) *
          gamma.to(dev, dtype=torch.float32)[None, :]).to(torch.bfloat16)
    kl_all = []; kl_sum = 0.0; top1 = 0; nll_t = 0.0; nll_q = 0.0; n_tok = 0
    held = dict(kl_sum=0.0, n=0, top1=0, kl=[])
    for ci, c in enumerate(convs):
        s0, s1 = starts[ci]; n = s1 - s0
        t_np = np.load(TEACH139 / f'{c["id"]}.npy', mmap_mode='r')
        tgt = torch.tensor([c['ids'][p] for p in c['tpos']], dtype=torch.long)
        for a in range(0, n, 256):
            b = min(n, a + 256)
            lg = F.linear(Zn[s0 + a:s0 + b], head).float()
            ql = torch.log_softmax(lg, -1).cpu()
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl); per = (tp * (tl - ql)).sum(-1); tt = tgt[a:b]
            kl_sum += float(per.sum().item()); n_tok += b - a; kl_all.extend(per.tolist())
            nll_t += float(-tl.gather(1, tt[:, None]).sum().item())
            nll_q += float(-ql.gather(1, tt[:, None]).sum().item())
            top1 += int((ql.argmax(-1) == tl.argmax(-1)).sum().item())
            if ci >= held_from:
                held['kl_sum'] += float(per.sum().item()); held['n'] += b - a
                held['top1'] += int((ql.argmax(-1) == tl.argmax(-1)).sum().item())
                held['kl'].extend(per.tolist())
            del lg, ql, tl, tp, per
    out = dict(mean_kl=kl_sum / n_tok, median_kl=float(np.median(kl_all)),
               top1_agreement_pct=100.0 * top1 / n_tok,
               bf16_ppl=math.exp(nll_t / n_tok), quant_ppl=math.exp(nll_q / n_tok),
               delta_ppl_pct=100.0 * (math.exp(nll_q / n_tok) / math.exp(nll_t / n_tok) - 1.0),
               n_tokens=int(n_tok), n_conversations=len(convs),
               heldout_tail=dict(mean_kl=held['kl_sum'] / max(1, held['n']),
                                 median_kl=float(np.median(held['kl'])) if held['kl'] else 0.0,
                                 top1_agreement_pct=100.0 * held['top1'] / max(1, held['n']),
                                 n_tokens=int(held['n'])))
    print('[cascade3_tail144]', label, json.dumps({k: out[k] for k in
          ('mean_kl', 'median_kl', 'top1_agreement_pct', 'n_tokens')}, sort_keys=True), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=150)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--train-to-conv', type=int, default=43)  # tune on first 43 convs, hold out last 12
    args = ap.parse_args()
    out_path = C.RES / 'step3_cascade3_tail144.jsonl'
    if out_path.exists(): out_path.unlink()
    t0 = time.time(); dev = 'cuda:0'
    nl_orig = CK141 / 'non_layer.safetensors'; lm_orig = CK141 / 'lm_head_col128_res.safetensors'
    md5_orig = dict(nl=_sha256_file(nl_orig), lm=_sha256_file(lm_orig))
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    shutil.copy2(nl_orig, SCRATCH / 'non_layer.safetensors')
    shutil.copy2(lm_orig, SCRATCH / 'lm_head_col128_res.safetensors')
    assert _sha256_file(SCRATCH / 'non_layer.safetensors') == md5_orig['nl']
    assert _sha256_file(SCRATCH / 'lm_head_col128_res.safetensors') == md5_orig['lm']
    convs = [json.loads(l) for l in open(EV139 / 'eval_nemotron_11domain.jsonl') if l.strip()]
    assert len(convs) == 55
    nl0 = load_struct_safetensors(SCRATCH / 'non_layer.safetensors')
    lm0 = load_struct_safetensors(SCRATCH / 'lm_head_col128_res.safetensors')
    gamma0 = nl0['final_norm'].to(dev, dtype=torch.bfloat16)
    Xraw, ci = capture_exp141_raw_hidden(convs)
    starts = []; pos = 0
    for c, x in zip(convs, ci):
        assert c['id'] == x['id'] and len(c['tpos']) == x['n']
        starts.append((pos, pos + x['n'])); pos += x['n']
    assert pos == 34089 and Xraw.shape == (34089, 2688)
    tb_before = int(lm0['packed'].numel()*2 + lm0['su'].numel()*2 + lm0['sv'].numel()*2 + 4 +
                    lm0['signs'].numel() + lm0['rscale'].numel()*2)
    W_before = decode_head_exact(lm0, dev).to(torch.bfloat16)
    before = score_cache(Xraw, gamma0.float(), W_before, convs, starts, label='before',
                         held_from=args.train_to_conv)
    assert abs(before['mean_kl'] - LAM_BASELINE['mean_kl']) < 2e-5, (before['mean_kl'], LAM_BASELINE)
    assert abs(before['median_kl'] - LAM_BASELINE['median_kl']) < 2e-5, (before['median_kl'], LAM_BASELINE)
    assert abs(before['top1_agreement_pct'] - LAM_BASELINE['top1']) < 2e-3
    del W_before; gc.collect(); torch.cuda.empty_cache()
    # ---------------- tail polish on scratch copies ----------------
    V, N = 131072, 2688
    W_main = decode_head_main(lm0, dev)
    W_before_full = decode_head_exact(lm0, dev)
    W_res = W_before_full - W_main
    W_main_bf = W_main.to(torch.bfloat16).contiguous()
    W_res_bf = W_res.to(torch.bfloat16).contiguous()
    del W_main, W_before_full, W_res; torch.cuda.empty_cache()
    xf = Xraw.to(dev, dtype=torch.float32)
    Zf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)  # fp32 unit-RMS features
    del xf; torch.cuda.empty_cache()
    # training rows from first train_to_conv convs; held-out last 12 convs
    t_end = starts[args.train_to_conv][0]
    train_rows = np.arange(0, t_end, dtype=np.int64)
    row_lookup = []
    row_to_conv_local = np.zeros((len(train_rows), 2), dtype=np.int64)
    for ci_i in range(args.train_to_conv):
        a, b = starts[ci_i]
        for r in range(a, b):
            row_to_conv_local[r] = (ci_i, r - a)
    train_tnps = [np.load(TEACH139 / f'{convs[i]["id"]}.npy', mmap_mode='r')
                  for i in range(args.train_to_conv)]
    log_g = torch.zeros((N,), dtype=torch.float32, device=dev, requires_grad=True)
    log_b = torch.zeros((V // 128,), dtype=torch.float32, device=dev, requires_grad=True)
    g0 = gamma0.float()
    opt = torch.optim.Adam([log_g, log_b], lr=float(args.lr))
    def gather_teacher(gidx):
        rows = []
        for gv in gidx.tolist():
            ci_i, loc = row_to_conv_local[gv]
            rows.append(torch.from_numpy(np.array(train_tnps[ci_i][loc], dtype=np.float16)))
        t = torch.stack(rows, 0).to(dev).float()
        return t - torch.logsumexp(t, dim=1, keepdim=True)
    # fixed validation probe from training convs (first 512 rows spread across convs)
    v_idx = np.linspace(0, t_end - 1, 512, dtype=np.int64)
    v_t = gather_teacher(v_idx)
    v_p = torch.exp(v_t); v_z = Zf[torch.as_tensor(v_idx, dtype=torch.long, device=dev)]
    def val_kl(gl, lb):
        with torch.no_grad():
            xn = (g0[None, :] * torch.exp(gl)[None, :] * v_z).to(torch.bfloat16)
            lgt = F.linear(xn, W_main_bf).float() * torch.exp(lb).repeat_interleave(128)[None, :] + \
                  F.linear(xn, W_res_bf).float()
            ql = torch.log_softmax(lgt, -1)
            return float((v_p * (v_t - ql)).sum(-1).mean().item())
    best_loss = val_kl(log_g.detach(), log_b.detach()); best_state = (log_g.detach().clone(), log_b.detach().clone())
    print(f'[cascade3_tail144] initial probe_kl {best_loss:.6f} train_tokens {len(train_rows)}', flush=True)
    for st in range(int(args.steps)):
        ii = np.random.default_rng(144 + st).integers(0, len(train_rows), size=int(args.batch))
        gidx = torch.as_tensor(train_rows[ii], dtype=torch.long, device=dev)
        xn = (g0[None, :] * torch.exp(log_g)[None, :] * Zf[gidx]).to(torch.bfloat16)
        beta = torch.exp(log_b).repeat_interleave(128)
        lgt = F.linear(xn, W_main_bf).float() * beta[None, :] + F.linear(xn, W_res_bf).float()
        tl = gather_teacher(train_rows[ii])
        p = torch.exp(tl); ql = torch.log_softmax(lgt, -1)
        loss = (p * (tl - ql)).sum(-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_([log_g, log_b], 1.0); opt.step()
        if st % 25 == 0 or st == args.steps - 1:
            vl = val_kl(log_g.detach(), log_b.detach())
            print(f'[cascade3_tail144] step {st+1}/{args.steps} train_loss {float(loss.item()):.6f} probe_kl {vl:.6f}', flush=True)
            if vl < best_loss:
                best_loss = vl; best_state = (log_g.detach().clone(), log_b.detach().clone())
        del xn, lgt, tl, p, ql, loss
    log_g_b, log_b_b = best_state
    gamma_new = (g0 * torch.exp(log_g_b)).to(torch.bfloat16).cpu().contiguous()
    beta_row = torch.exp(log_b_b).repeat_interleave(128).cpu().float()
    su_new = (lm0['su'].float() * beta_row).to(torch.float16).contiguous()
    nl2 = dict(embed_tokens=nl0['embed_tokens'], final_norm=gamma_new, meta=dict(nl0['meta']))
    tmp = SCRATCH / '.non_layer.safetensors.tmp'
    save_struct_safetensors(tmp, nl2, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, SCRATCH / 'non_layer.safetensors')
    lm2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in lm0.items()}
    lm2['su'] = su_new
    tmp = SCRATCH / '.lm_head_col128_res.safetensors.tmp'
    save_struct_safetensors(tmp, lm2, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, SCRATCH / 'lm_head_col128_res.safetensors')
    nl3 = load_struct_safetensors(SCRATCH / 'non_layer.safetensors')
    lm3 = load_struct_safetensors(SCRATCH / 'lm_head_col128_res.safetensors')
    assert nl3['final_norm'].shape == nl0['final_norm'].shape and nl3['final_norm'].dtype == nl0['final_norm'].dtype
    assert lm3['su'].shape == lm0['su'].shape and lm3['su'].dtype == lm0['su'].dtype
    for k in ('packed', 'sv', 'Delta', 'signs', 'rscale'):
        assert torch.equal(lm3[k].view(torch.uint8), lm0[k].view(torch.uint8)), k
    tb_after = int(lm3['packed'].numel()*2 + lm3['su'].numel()*2 + lm3['sv'].numel()*2 + 4 +
                   lm3['signs'].numel() + lm3['rscale'].numel()*2)
    assert tb_after == tb_before == 220_468_484
    W_after = decode_head_exact(lm3, dev).to(torch.bfloat16)
    after = score_cache(Xraw, gamma_new.to(dev), W_after, convs, starts, label='after',
                        held_from=args.train_to_conv)
    scratch_files = sorted(p.name for p in SCRATCH.glob('*'))
    shutil.rmtree(SCRATCH); assert not SCRATCH.exists()
    assert _sha256_file(nl_orig) == md5_orig['nl'] and _sha256_file(lm_orig) == md5_orig['lm']
    def pct(b, a): return 100.0 * (b - a) / max(b, 1e-30)
    rec = dict(kind='cascade3_tail144', scratch_copy_only=True, scratch_files=scratch_files,
               scratch_deleted=True, original_unchanged=True, original_sha256=md5_orig,
               steps=int(args.steps), batch=int(args.batch), lr=float(args.lr),
               train_convs=[0, int(args.train_to_conv)], train_tokens=int(len(train_rows)),
               heldout_convs=[int(args.train_to_conv), len(convs)],
               tensor_bytes_before=int(tb_before), tensor_bytes_after=int(tb_after),
               bytes_delta=int(tb_after - tb_before), zero_extra_bytes=bool(tb_after == tb_before),
               format_unchanged=True, packed_bit_error=0.0,
               gamma_mean_before=float(gamma0.float().mean().item()), gamma_mean_after=float(gamma_new.float().mean().item()),
               beta_block_min=float(beta_row.min().item()), beta_block_max=float(beta_row.max().item()),
               best_probe_kl=float(best_loss), before=before, after=after,
               baseline_exp141=LAM_BASELINE, honkware_sc_h5=HONK_SC_H5,
               mean_kl_reduction_pct=pct(before['mean_kl'], after['mean_kl']),
               median_kl_reduction_pct=pct(before['median_kl'], after['median_kl']),
               top1_gain_pp=after['top1_agreement_pct'] - before['top1_agreement_pct'],
               heldout_mean_kl_reduction_pct=pct(before['heldout_tail']['mean_kl'],
                                                  after['heldout_tail']['mean_kl']),
               baseline_match=bool(abs(before['mean_kl'] - LAM_BASELINE['mean_kl']) < 2e-5 and
                                   abs(before['median_kl'] - LAM_BASELINE['median_kl']) < 2e-5 and
                                   abs(before['top1_agreement_pct'] - LAM_BASELINE['top1']) < 2e-3),
               wall_s=round(time.time() - t0, 1))
    C.append(out_path, rec)
    print('CASCADE3_TAIL144 DONE', json.dumps({k: rec[k] for k in
          ('before', 'after', 'mean_kl_reduction_pct', 'median_kl_reduction_pct', 'top1_gain_pp',
           'zero_extra_bytes', 'scratch_deleted', 'original_unchanged', 'baseline_match')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
