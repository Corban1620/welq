"""Per-layer WELQ/INT8/INT6 quantization for NemoChonk-Nano (dense + experts)."""
from __future__ import annotations
import gc, math, time
import numpy as np
import torch

from welq.codebooks.col256 import rate_n_lut, words_to_packed
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, deterministic_signs, decode_U_batch
from welq.quant.nemochonk_packed import (packed_to_words_np, to_packed_tensor, tensor_nbytes,
    quantize_int8_rows_packed, quantize_int6_rows_packed, decode_int6_packed, decode_int8_packed,
    quantized_entry_nbytes)

GAM_R0 = (0.45, 0.20, 0.08, 0.03)
MULT = 1.08
DAMP = 0.20
CAP = 0.328
RLIM = 0.335
EXPERT_UNIT = 196608

_CODECS = {}
def codec_for(bpw):
    bpw = float(bpw)
    if bpw not in _CODECS:
        n_lut = rate_n_lut(bpw)
        _CODECS[bpw] = Col256Codec(bpw, None, n_lut)
    return _CODECS[bpw]


def welq_stored_bytes(M, N, bpw):
    return int(M * N * bpw // 8 + (M + N) * 2 + 4)


def welq_entry_from_result(r, W_shape, bpw, codec, device='cuda:0'):
    """r: quantize_welq_batch result for E=1 matrix. Returns entry dict, deq bf16, rec."""
    st = r['stats']
    assert float(st['bit_error_max']) == 0.0, st['bit_error_max']
    M, N = int(W_shape[0]), int(W_shape[1])
    assert int(st['M']) == M and int(st['N']) == N
    packed = to_packed_tensor(r['packed'])
    su = r['su'].to(torch.float16).contiguous().cpu()
    sv = r['sv'].to(torch.float16).contiguous().cpu()
    Delta = torch.tensor([float(st['Delta'][0])], dtype=torch.float32)
    entry = dict(kind='welq', packed=packed, su=su, sv=sv, Delta=Delta,
                 M=M, N=N, k=int(codec.k), L=int(codec.L), n_lut=int(codec.n_lut),
                 bpw=float(bpw), shape=[M, N], bit_error_max=0.0)
    nb = quantized_entry_nbytes(entry)
    assert nb == welq_stored_bytes(M, N, bpw), (nb, M, N, bpw)
    deq = r['W'][0].to(torch.bfloat16).contiguous()
    rec = dict(kind='dense_welq', bpw=float(bpw), M=M, N=N, stored_bytes=nb,
               rms=float(st['rms'][0]), maxd=float(st['maxd'][0]), bit_error_max=0.0)
    return entry, deq, rec


@torch.no_grad()
def quantize_welq_one(W, H, bpw, device='cuda:0'):
    """W [M,N] (BF16/FP32 any), H [N,N] PSD; returns entry,deq(BF16),rec."""
    t0 = time.time()
    M, N = W.shape
    Wf = W.to(device=device, dtype=torch.float32)
    Hf = H.to(device=device, dtype=torch.float32)
    Hf = 0.5 * (Hf + Hf.T)
    d = float(Hf.diagonal().mean().item())
    if d > 0:
        Hf = Hf + torch.eye(N, device=device, dtype=torch.float32) * (d * 1e-6)
    Hf = Hf.contiguous()
    codec = codec_for(bpw)
    r = None
    for try_mult in (MULT,):
        r = quantize_welq_batch(Wf.unsqueeze(0), Hf.unsqueeze(0), bpw=float(bpw),
                                n_lut=int(codec.n_lut), codec=codec, blk=choose_blk(N),
                                blk_out=128, mult=try_mult, p_bal=1.0, su_mode='blend05',
                                gammas=GAM_R0, bpar=16, verbose=False)
    entry, deq, rec = welq_entry_from_result(r, (M, N), bpw, codec, device=device)
    rec['wall_s'] = round(time.time() - t0, 2)
    del r, Wf, Hf
    return entry, deq, rec


@torch.no_grad()
def weighted_err(W_hat, W_ref, H, device='cuda:0'):
    """tr((W_hat-W_ref) H (W_hat-W_ref)^T)."""
    D = W_hat.to(device=device, dtype=torch.float32) - W_ref.to(device=device, dtype=torch.float32)
    Hf = H.to(device=device, dtype=torch.float32)
    e = float(((D @ Hf) * D).sum().item())
    del D, Hf
    return e


@torch.no_grad()
def quantize_dense_layer(L, mats, H, budget, device='cuda:0'):
    """mats: list of dict(rel,W,Hkey); W CPU/GPU source BF16; H: dict hkey->blended H matrix.
    Returns entries, deq_dict(CPU BF16), recs, meta."""
    t0 = time.time(); recs = []; entries = {}
    choices = []
    for mi, item in enumerate(mats):
        rel = item['rel']; W = item['W']; hkey = item['Hkey']
        Hm = H[hkey].to(device=device)
        e4, deq4, rec4 = quantize_welq_one(W, Hm, 4.0, device=device)
        Wg = W.to(device=device, dtype=torch.float32)
        p6, s6, deq6, rec6 = quantize_int6_rows_packed(Wg)
        qi8, s8, deq8, rec8 = quantize_int8_rows_packed(Wg)
        e6 = dict(kind='int6', payload=p6.cpu().contiguous(), scale=s6.cpu().contiguous(), shape=list(W.shape))
        e8 = dict(kind='int8', q=qi8.cpu().contiguous(), scale=s8.cpu().contiguous(), shape=list(W.shape))
        b4 = quantized_entry_nbytes(e4); b6 = quantized_entry_nbytes(e6); b8 = quantized_entry_nbytes(e8)
        assert b6 == rec6['stored_bytes'] and b8 == rec8['stored_bytes']
        err4 = weighted_err(deq4, W, Hm, device)
        err6 = weighted_err(deq6, W, Hm, device)
        err8 = weighted_err(deq8, W, Hm, device)
        choices.append(dict(rel=rel, opts=[('w4', e4, deq4, b4, err4, rec4),
                                           ('i6', e6, deq6, b6, err6, rec6),
                                           ('i8', e8, deq8, b8, err8, rec8)]))
        del Wg, p6, s6, deq6, qi8, s8, deq8, deq4, Hm
        gc.collect(); torch.cuda.empty_cache()
        print(f'  [dense L{L}] {rel} {tuple(W.shape)} w4={b4/1e6:.2f}MB/e4={err4:.3e} i6={b6/1e6:.2f}MB/e6={err6:.3e} i8={b8/1e6:.2f}MB/e8={err8:.3e} t={rec4.get("wall_s")}s', flush=True)
    n = len(choices); best = None
    def rec_search(i, cost, err, sel):
        nonlocal best
        if cost > budget: return
        if i == n:
            if best is None or err < best[0]:
                best = (err, cost, list(sel))
            return
        opts = choices[i]['opts']
        for oi in range(3):
            rec_search(i + 1, cost + opts[oi][3], err + opts[oi][4], sel + [oi])
    rec_search(0, 0, 0.0, [])
    assert best is not None, (L, 'no feasible dense allocation', budget)
    err, cost, sel = best
    deq_dict = {}
    for i, oi in enumerate(sel):
        rel = choices[i]['rel']; name, ent, deq, b, e, rec = choices[i]['opts'][oi]
        entries[rel] = ent; deq_dict[rel] = deq.cpu().contiguous()
        r = dict(rec); r.update(layer=L, rel=rel, option=name, stored_bytes=int(b), herr=float(e))
        recs.append(r)
    return entries, deq_dict, recs, dict(layer=L, budget=int(budget), stored_bytes=int(cost),
                                         herr=float(err), wall_s=round(time.time() - t0, 2),
                                         n_matrices=n)


def prepare_expert_H(H1_mean, H2_mean_mean, H2diag_mean, cfg, counts=None, device='cuda:0'):
    """Prepare H1 full [E,768,768] (CPU) and w2 Hmean/diag summaries (CPU)."""
    hid = cfg.moe_expert_hidden_dim
    H1 = 0.5 * (H1_mean.float() + H1_mean.float().transpose(1, 2))
    d1raw = H1.diagonal(dim1=-2, dim2=-1).mean(-1)
    valid = d1raw > 1e-20
    if counts is not None:
        valid = valid & (counts.float() > 0)
    if not bool(valid.all()):
        if bool(valid.any()):
            fill = H1[valid].mean(0)
            H1[~valid] = fill
        else:
            H1[~valid] = torch.eye(H1.shape[-1], device=H1.device, dtype=H1.dtype)[None]
    d1 = H1.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H1 = H1 + (1e-6 * d1)[:, None, None] * torch.eye(H1.shape[-1], device=H1.device)[None]
    Hbar = H2_mean_mean.float()
    Hbar = 0.5 * (Hbar + Hbar.T)
    tr = float(Hbar.diagonal().sum().item())
    if tr <= 0:
        Hbar = torch.eye(hid)
    else:
        Hbar = Hbar * (hid / tr)
    d2 = H2diag_mean.float()
    d2v = d2.sum(-1) > 1e-20
    if counts is not None:
        d2v = d2v & (counts.float() > 0)
    if not bool(d2v.all()):
        if bool(d2v.any()):
            fill = d2[d2v].mean(0)
            d2[~d2v] = fill
        else:
            d2[~d2v] = Hbar.diagonal()
    diag1 = H1.diagonal(dim1=-2, dim2=-1).clone()
    return H1.cpu().contiguous(), Hbar.contiguous(), d2.cpu().contiguous(), diag1.cpu(), d2.cpu()


@torch.no_grad()
def _make_w2_H_batch(Hbar, d2, sub, device='cuda:0'):
    Hbar_g = Hbar.to(device=device, dtype=torch.float32)
    dbar = Hbar_g.diagonal(); trbar = float(dbar.sum().item()) + 1e-30
    b = len(sub)
    Hb = torch.empty((b, Hbar_g.shape[0], Hbar_g.shape[1]), dtype=torch.float32, device=device)
    for i, e in enumerate(sub):
        de = d2[int(e)].to(device=device, dtype=torch.float32)
        tr_e = float(de.sum().item()) + 1e-30
        alpha = tr_e / trbar
        He = Hbar_g * alpha
        adj = (de - alpha * dbar).clamp_min(0.0)
        He.diagonal().add_(adj)
        dm = float(He.diagonal().mean().item()) + 1e-12
        He.diagonal().add_(dm * 1e-6)
        Hb[i] = He
    return Hb


@torch.no_grad()
def _weighted_diag_score(W, diagH, counts, device='cuda:0'):
    E, M, N = W.shape
    out = torch.empty((E,), dtype=torch.float32)
    for e0 in range(0, E, 32):
        e1 = min(E, e0 + 32)
        Wg = W[e0:e1].to(device=device, dtype=torch.float32)
        dg = diagH[e0:e1].to(device=device, dtype=torch.float32)
        s = (Wg.square() * dg[:, None, :]).sum(dim=(1, 2))
        out[e0:e1] = (counts[e0:e1].to(device=device, dtype=torch.float32) * s).cpu()
        del Wg, dg, s
    return out


@torch.no_grad()
def allocate_expert_rates(W1, W2, d1, d2, counts, budget, n_experts, device='cuda:0'):
    """Greedy unit allocation over independent w1/w2 expert matrices (2.0->2.5->3.0)."""
    base_bytes = 2 * n_experts * welq_stored_bytes(4096, 768, 2.0)
    extra = int(budget) - base_bytes
    assert extra >= 0, (budget, base_bytes)
    units = extra // EXPERT_UNIT
    assert units * EXPERT_UNIT == extra, (extra, units)
    s1 = _weighted_diag_score(W1, d1, counts, device=device)
    s2 = _weighted_diag_score(W2, d2, counts, device=device)
    scores = torch.cat([s1, s2], dim=0).numpy().astype(np.float64)
    # small deterministic tie-breaker
    scores = scores + np.arange(scores.size, dtype=np.float64) * 1e-20
    res = scores.copy()
    rates = np.full((2 * n_experts,), 2.0, dtype=np.float32)
    for step in range(int(units)):
        idx = int(np.argmax(res))
        rates[idx] = rates[idx] + 0.5
        res[idx] *= 0.514
        if rates[idx] >= 3.0 - 1e-6:
            res[idx] = -1e300
    rw1 = rates[:n_experts]; rw2 = rates[n_experts:]
    assert all(abs(v - 2.0) < 1e-6 or abs(v - 2.5) < 1e-6 or abs(v - 3.0) < 1e-6 for v in rates)
    return rw1.astype(np.float64), rw2.astype(np.float64), dict(
        units=int(units), base_bytes=int(base_bytes), budget=int(budget), extra_bytes=int(extra),
        score_w1_mean=float(s1.mean()), score_w2_mean=float(s2.mean()),
        n_w1={r: int((rw1 == r).sum()) for r in (2.0, 2.5, 3.0)},
        n_w2={r: int((rw2 == r).sum()) for r in (2.0, 2.5, 3.0)})


@torch.no_grad()
def quantize_expert_group(W_all, H_all, ids, rate, M, N, device='cuda:0', batch=16,
                          direction='w1', H2bar=None, d2=None):
    """Quantize selected expert matrices at one rate; returns group dict + recs."""
    codec = codec_for(rate)
    pk_l, su_l, sv_l, de_l = [], [], [], []
    recs = []
    t0 = time.time()
    for a in range(0, len(ids), batch):
        sub = ids[a:a + batch]
        Wb = W_all[sub].to(device=device, dtype=torch.float32).contiguous()
        if direction == 'w1':
            Hb = H_all[sub].to(device=device, dtype=torch.float32).contiguous()
        else:
            Hb = _make_w2_H_batch(H2bar, d2, sub, device=device).contiguous()
        r = quantize_welq_batch(Wb, Hb, bpw=float(rate), n_lut=int(codec.n_lut), codec=codec,
                                blk=choose_blk(N), blk_out=128, mult=MULT, p_bal=1.0,
                                su_mode='blend05', gammas=GAM_R0, bpar=16, verbose=False)
        st = r['stats']
        assert float(st['bit_error_max']) == 0.0, st['bit_error_max']
        E = len(sub)
        pk = to_packed_tensor(r['packed'])
        su = r['su'].to(torch.float16).contiguous().cpu()
        sv = r['sv'].to(torch.float16).contiguous().cpu()
        de = torch.tensor([float(x) for x in st['Delta']], dtype=torch.float32)
        assert int(pk.numel() * pk.element_size()) == int(st['packed_payload_bytes'])
        assert int(su.numel() * 2 + sv.numel() * 2) == int(st['scale_bytes'])
        exp_bytes = E * welq_stored_bytes(M, N, rate) - 4 * E
        assert int(st['stored_bytes']) == exp_bytes, (st['stored_bytes'], exp_bytes, E, rate)
        pk_l.append(pk); su_l.append(su); sv_l.append(sv); de_l.append(de)
        recs.append(dict(n=E, rate=float(rate), rms_mean=float(np.mean(st['rms'])),
                         rms_max=float(np.max(st['rms'])), bcd_s=float(st['elapsed_s']['bcd']),
                         iter0_s=float(st['elapsed_s']['iter0'])))
        if (a // max(batch, 1)) % 8 == 0:
            print(f'    [exp group dir={direction} rate={rate:.1f} {min(a+batch,len(ids))}/{len(ids)}] t={time.time()-t0:.1f}s', flush=True)
        del Wb, Hb, r, pk, su, sv, de
        gc.collect(); torch.cuda.empty_cache()
    group = dict(expert_ids=[int(x) for x in ids], packed=torch.cat(pk_l, dim=0).contiguous(),
                 su=torch.cat(su_l, dim=0).contiguous(), sv=torch.cat(sv_l, dim=0).contiguous(),
                 Delta=torch.cat(de_l, dim=0).contiguous(), k=int(codec.k), L=int(codec.L),
                 n_lut=int(codec.n_lut), bpw=float(rate), M=int(M), N=int(N))
    nb = sum(tensor_nbytes(group[f]) for f in ('packed', 'su', 'sv', 'Delta'))
    assert nb == len(ids) * welq_stored_bytes(M, N, rate), (nb, len(ids), rate)
    return group, recs, round(time.time() - t0, 1)


@torch.no_grad()
def quantize_experts_layer(L, W1, W2, H1_all, H2bar, d2, rates_w1, rates_w2, device='cuda:0'):
    """W1/W2 BF16 CPU; H1_all CPU [E,768,768]; H2bar [4096,4096]; d2 [E,4096]."""
    groups = {'w1': {}, 'w2': {}}; recs = []
    for direction, W_all, rates, M, N, H_all_arg in [
            ('w1', W1, rates_w1, 4096, 768, H1_all),
            ('w2', W2, rates_w2, 768, 4096, None)]:
        for rate in (2.0, 2.5, 3.0):
            ids = np.where(np.abs(rates - rate) < 1e-6)[0].tolist()
            if not ids:
                continue
            grp, grecs, wall = quantize_expert_group(
                W_all, H_all_arg, ids, rate, M, N, device=device, direction=direction,
                H2bar=H2bar, d2=d2)
            groups[direction][f'{rate:.1f}'] = grp
            recs.append(dict(layer=L, direction=direction, rate=rate, n=len(ids), wall_s=wall,
                             batches=grecs))
            print(f'  [exp L{L}] {direction} rate={rate} n={len(ids)} wall={wall}s', flush=True)
    return groups, recs


@torch.no_grad()
def decode_experts_groups(groups, device='cuda:0', n_experts=512):
    """Decode grouped expert entries to stacked BF16 tensors on device."""
    from welq.quant.nemochonk_packed import decode_welq_packed_bf16
    out = {}
    for direction, shape in [('w1', (n_experts, 4096, 768)), ('w2', (n_experts, 768, 4096))]:
        full = torch.empty(shape, dtype=torch.bfloat16, device=device)
        for rate_s, grp in groups[direction].items():
            ids = list(grp['expert_ids']); E = len(ids)
            for a in range(0, E, 8):
                b = min(E, a + 8)
                Wd = decode_welq_packed_bf16(
                    grp['packed'][a:b], grp['su'][a:b], grp['sv'][a:b], grp['Delta'][a:b],
                    int(grp['M']), int(grp['N']), int(grp['k']), int(grp['L']), int(grp['n_lut']),
                    device=device, out_device=device)
                for i in range(a, b):
                    full[ids[i]] = Wd[i - a]
                del Wd
        out[direction] = full
        torch.cuda.empty_cache()
    return out
