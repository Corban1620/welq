"""exp120 expert quantization helpers over cal_long expert Hessians (GPU tensors)."""
from __future__ import annotations
import sys, os, json, time, math, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, GAM_R0, deterministic_signs
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from packed118 import to_packed_tensor, tensor_nbytes, BASE_LAYER_EXPERTS, UPGRADE_UNIT, MIA_ROUTED_EXPERT_BYTES

N_PRIOR_DEFAULT = 2048.0
DOWN_FLOOR_SCALE = 1.0
EXP_BS_GU = 32
EXP_BS_DN = 32

def make_codecs_exp():
    return {2.0: Col256Codec(2.0, None, rate_n_lut(2.0)),
            2.5: Col256Codec(2.5, 9, rate_n_lut(2.5)),
            3.0: Col256Codec(3.0, None, rate_n_lut(3.0))}

def expert_gdiag(Hdn, counts_t):
    counts = np.asarray(counts_t, dtype=np.float64); tot = float(counts.sum())
    tr = Hdn.diagonal(dim1=-2, dim2=-1).mean(-1).float().cpu().numpy().astype(np.float64)
    return float(np.sum((counts / max(tot, 1.0)) * (counts * tr)))

def gateup_H_eff(Hseq, ids, counts_t, H_layer_in, dev, n_prior=N_PRIOR_DEFAULT):
    ids_t = torch.tensor(list(ids), dtype=torch.long, device=dev)
    counts = torch.tensor([float(counts_t[i]) for i in ids], dtype=torch.float32, device=dev)
    Hm = Hseq[ids_t].to(dev, dtype=torch.float32)
    w = (float(n_prior) / (counts + float(n_prior)))[:, None, None]
    Hl = H_layer_in.to(dev, dtype=torch.float32)
    H_eff = (1.0 - w) * Hm + w * Hl[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (1e-6 * d)[:, None, None] * torch.eye(H_eff.shape[-1], device=dev)[None]
    return H_eff.contiguous()

def down_H_eff(Hseq, ids, counts_t, gdiag, dev):
    ids_t = torch.tensor(list(ids), dtype=torch.long, device=dev)
    counts = torch.tensor([max(float(counts_t[i]), 1.0) for i in ids], dtype=torch.float32, device=dev)
    Hm = Hseq[ids_t].to(dev, dtype=torch.float32)
    floor = (float(gdiag) * DOWN_FLOOR_SCALE / counts)[:, None, None]
    H_eff = Hm + floor * torch.eye(Hm.shape[-1], device=dev)[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (2e-5 * d)[:, None, None] * torch.eye(Hm.shape[-1], device=dev)[None]
    return H_eff.contiguous()

@torch.no_grad()
def compute_scores(Hgu, Hdn, Wgu, Wdn, counts_t, H_layer_in, gdiag, dev, n_prior=N_PRIOR_DEFAULT,
                   return_components=False):
    scores = np.zeros(256, dtype=np.float64)
    eg_all = np.zeros(256, dtype=np.float64)
    ed_all = np.zeros(256, dtype=np.float64)
    tot = max(float(sum(counts_t)), 1.0)
    for b0 in range(0, 256, 32):
        ids = list(range(b0, min(256, b0 + 32)))
        Hg = gateup_H_eff(Hgu, ids, counts_t, H_layer_in, dev, n_prior=n_prior)
        Wg = Wgu[ids].to(dev, dtype=torch.float32)
        eg = (torch.bmm(Wg, Hg) * Wg).sum(dim=(1, 2)).cpu().numpy()
        del Hg, Wg
        Hd = down_H_eff(Hdn, ids, counts_t, gdiag, dev)
        Wd = Wdn[ids].to(dev, dtype=torch.float32)
        ed = (torch.bmm(Wd, Hd) * Wd).sum(dim=(1, 2)).cpu().numpy()
        del Hd, Wd
        for i, e in enumerate(ids):
            p = float(counts_t[e]) / tot
            eg_all[e] = float(eg[i]); ed_all[e] = float(ed[i])
            scores[e] = p * float(eg[i] + ed[i])
        torch.cuda.empty_cache()
    if return_components:
        return scores, eg_all, ed_all
    return scores

def allocate_rates(scores, units):
    rates = [2.0] * 256; inc = [0] * 256; res = scores.astype(np.float64).copy()
    avail = list(range(256)); inc_recs = []
    units = min(int(units), 2 * 256)
    for step in range(units):
        best = max(avail, key=lambda e: (res[e], -e))
        inc[best] += 1
        old = rates[best]
        rates[best] = 2.5 if inc[best] == 1 else 3.0
        res[best] *= 0.514
        if inc[best] >= 2:
            avail.remove(best)
        inc_recs.append(dict(step=step, expert=best, old_rate=old, new_rate=rates[best],
                             score=float(scores[best])))
    return rates, inc_recs

def rates_v118_plus_one(v118_rates, scores):
    """Preserve v118 per-expert rates and upgrade the highest-score 2.0 expert to 2.5 (+196608 B)."""
    rates = [float(r) for r in v118_rates]
    cands = [e for e, r in enumerate(rates) if abs(r - 2.0) < 1e-9]
    assert cands
    e_star = max(cands, key=lambda e: (float(scores[e]), -e))
    rates[e_star] = 2.5
    inc_recs = [dict(step=-1, expert=int(e_star), old_rate=2.0, new_rate=2.5,
                     score=float(scores[e_star]), note='exp120 free +1 unit/layer')]
    return rates, inc_recs, int(e_star)

@torch.no_grad()
def quantize_experts(L, Wgu, Wdn, rates, Hgu, Hdn, counts_t, H_layer_in, gdiag, codecs_exp, dev,
                     n_prior=N_PRIOR_DEFAULT, exp_bs_gu=EXP_BS_GU, exp_bs_dn=EXP_BS_DN):
    out = {'gateup': {}, 'down': {}}
    rms_all = []; wall_q = 0.0; recs = []; expert_diag = []
    for rate in [2.0, 2.5, 3.0]:
        sub = [e for e in range(256) if abs(rates[e] - rate) < 1e-9]
        if not sub:
            continue
        codec = codecs_exp[rate]
        pk_l, su_l, sv_l, de_l = [], [], [], []
        for b0 in range(0, len(sub), exp_bs_gu):
            ids = sub[b0:b0 + exp_bs_gu]; E = len(ids)
            Hg = gateup_H_eff(Hgu, ids, counts_t, H_layer_in, dev, n_prior=n_prior).contiguous()
            Wgu_b = Wgu[ids].to(device=dev, dtype=torch.float32)
            t1 = time.time()
            r = quantize_welq_batch(Wgu_b, Hg, bpw=rate, n_lut=rate_n_lut(rate), mult=1.04,
                                    codec=codec, blk=2048, blk_out=128, p_bal=1.0,
                                    su_mode='blend05', gammas=GAM_R0)
            st = r['stats']; assert st['bit_error_max'] == 0.0
            wall_q += time.time() - t1
            pk_l.append(to_packed_tensor(r['packed'])); su_l.append(r['su'].contiguous().cpu())
            sv_l.append(r['sv'].contiguous().cpu()); de_l.append(torch.tensor(st['Delta'], dtype=torch.float32))
            rms_all.extend([float(x) for x in st['rms']])
            nrh = st.get('norm_ratio_h', [1.0] * E)
            for j, eid in enumerate(ids):
                expert_diag.append(dict(layer=L, direction='gateup', rate=float(rate), expert=int(eid),
                                        rms=float(st['rms'][j]), norm_ratio_h=float(nrh[j]),
                                        Delta=float(st['Delta'][j]), maxd=float(st['maxd'][j])))
            recs.append(dict(kind='expert120', layer=L, direction='gateup', rate=rate, n_experts=E,
                             stored_bytes=int(st['stored_bytes']) + 4 * E,
                             rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                             bit_error_max=0.0, wall_s=round(time.time() - t1, 2)))
            del Hg, Wgu_b, r
            gc.collect(); torch.cuda.empty_cache()
        out['gateup'][str(rate)] = {'expert_ids': list(sub),
            'packed': torch.cat(pk_l, dim=0).contiguous(), 'su': torch.cat(su_l, dim=0).contiguous(),
            'sv': torch.cat(sv_l, dim=0).contiguous(), 'Delta': torch.cat(de_l, dim=0).contiguous(),
            'k': int(codec.k), 'L': int(codec.L), 'n_lut': int(codec.n_lut), 'bpw': float(rate),
            'M': 1024, 'N': 2048}
        del pk_l, su_l, sv_l, de_l
        pk_l, su_l, sv_l, de_l = [], [], [], []
        for b0 in range(0, len(sub), exp_bs_dn):
            ids = sub[b0:b0 + exp_bs_dn]; E = len(ids)
            Hd = down_H_eff(Hdn, ids, counts_t, gdiag, dev).contiguous()
            Wd_in = Wdn[ids].to(device=dev, dtype=torch.float32)
            t1 = time.time()
            r = quantize_welq_batch(Wd_in, Hd, bpw=rate, n_lut=rate_n_lut(rate), mult=1.04,
                                    codec=codec, blk=512, blk_out=128, p_bal=1.0,
                                    su_mode='blend05', gammas=GAM_R0)
            st = r['stats']; assert st['bit_error_max'] == 0.0
            wall_q += time.time() - t1
            pk_l.append(to_packed_tensor(r['packed'])); su_l.append(r['su'].contiguous().cpu())
            sv_l.append(r['sv'].contiguous().cpu()); de_l.append(torch.tensor(st['Delta'], dtype=torch.float32))
            rms_all.extend([float(x) for x in st['rms']])
            nrh = st.get('norm_ratio_h', [1.0] * E)
            for j, eid in enumerate(ids):
                expert_diag.append(dict(layer=L, direction='down', rate=float(rate), expert=int(eid),
                                        rms=float(st['rms'][j]), norm_ratio_h=float(nrh[j]),
                                        Delta=float(st['Delta'][j]), maxd=float(st['maxd'][j])))
            recs.append(dict(kind='expert120', layer=L, direction='down', rate=rate, n_experts=E,
                             stored_bytes=int(st['stored_bytes']) + 4 * E,
                             rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                             bit_error_max=0.0, wall_s=round(time.time() - t1, 2)))
            del Hd, Wd_in, r
            gc.collect(); torch.cuda.empty_cache()
        out['down'][str(rate)] = {'expert_ids': list(sub),
            'packed': torch.cat(pk_l, dim=0).contiguous(), 'su': torch.cat(su_l, dim=0).contiguous(),
            'sv': torch.cat(sv_l, dim=0).contiguous(), 'Delta': torch.cat(de_l, dim=0).contiguous(),
            'k': int(codec.k), 'L': int(codec.L), 'n_lut': int(codec.n_lut), 'bpw': float(rate),
            'M': 2048, 'N': 512}
        del pk_l, su_l, sv_l, de_l
    return out, rms_all, wall_q, recs, expert_diag

def expert_bytes_of(out):
    tot = 0
    for direction in ('gateup', 'down'):
        for rate, grp in out[direction].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                tot += tensor_nbytes(grp[f])
    return int(tot)


def rates_v118_plus_k(v118_rates, scores, k=1):
    """Preserve v118 per-expert rates and upgrade the highest-score k 2.0 experts to 2.5 (+k*196608 B)."""
    rates = [float(r) for r in v118_rates]
    cands = [e for e, r in enumerate(rates) if abs(r - 2.0) < 1e-9]
    assert len(cands) >= k, (len(cands), k)
    order = sorted(cands, key=lambda e: (float(scores[e]), -e), reverse=True)[:k]
    inc_recs = []
    for step, e in enumerate(order):
        rates[e] = 2.5
        inc_recs.append(dict(step=-k+step, expert=int(e), old_rate=2.0, new_rate=2.5,
                             score=float(scores[e]), note=f'exp121 free +{k} unit/layer'))
    return rates, inc_recs, order
