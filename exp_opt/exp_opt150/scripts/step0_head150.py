"""exp150 Step 0/1: build canonical H-weighted residual INT4 lm_head (exp150 final).

Encoding (locked tensor bytes, shared by all tiers):
  * base: symmetric scalar INT4 q in [-7,7] (code q+8, two nibbles/byte) with per-row
    fp16 scale, on weights pre-transformed by block-512 signed Hadamard rotation
    (sign seed 42). Per-row clip ratio is searched over 0.44..1.00 in 0.02 steps by
    exact H-weighted post-residual error; then q is refined by 3 cyclic sequential
    coordinate-descent sweeps in the rotated H metric H_rot = T H T^T (exact discrete
    coordinate minimizers), each followed by a joint full-H LS solve for the row scale
    and residual scale with residual signs from the current reconstruction.
  * residual: top-2560 hidden columns by H_head diagonal; 1-bit signs per row and a
    per-row fp16 residual scale solved from the full-H gradient (cross terms to
    unselected columns included); exact residual added in original domain.

Bytes locked: payload 672,415,744 + scales 404,096 + signs 64,655,360 + rscale 404,096
+ cols 10,240 = 737,889,536 B. Rotation-aware residual is applied exactly in the dense
evaluator and engine. Only H_head150.pt (constructed from cal_sc_muse windows) and the
BF16 head weights are used; no evaluation/WikiText data enters the head build."""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.models.muse_glimmer import (MuseHFStore, pack_int4_rows, pack_int4_rows_opt, unpack_int4_rows,
                                     unpack_residual_signs, dequant_hwres_head, rotation_signs,
                                     hadamard_cols_512, HEAD_KEY, pack_int6_rows, unpack_int6_rows)
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs

CANDIDATES = tuple(round(0.44 + 0.02 * i, 2) for i in range(29))  # 0.44 .. 1.00
CH = 2048
NRES = 2560
SWEEPS = 3


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweeps', type=int, default=SWEEPS)
    ap.add_argument('--h', default=str(C.WORK / 'H_head150.pt'))
    ap.add_argument('--out', default=str(C.RES / 'step0_head150.jsonl'))
    args = ap.parse_args()
    sweeps = int(args.sweeps)
    t0 = time.time()
    out = Path(args.out)
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None
    hp = Path(args.h)
    assert hp.exists(), 'teacher150 H_head missing'
    hd = torch.load(str(hp), map_location='cpu', weights_only=False)
    H = hd['H'].float()
    assert tuple(H.shape) == (6656, 6656)
    st = MuseHFStore(snap, device='cuda:0')
    Wcpu = st.tensor(HEAD_KEY, device='cpu', dtype=torch.bfloat16)
    assert tuple(Wcpu.shape) == (202048, 6656)
    dev = torch.device('cuda:0')
    V, Hdim = int(Wcpu.shape[0]), int(Wcpu.shape[1])
    Nres = NRES
    H = H.to(dev).contiguous()
    diag = H.diagonal()
    cols = torch.sort(torch.topk(diag, Nres).indices).values.to(torch.int64)
    cols = cols.contiguous()
    H_sub = H[cols][:, cols].to(dev).contiguous()
    rsgn = rotation_signs(Hdim).to(dev)
    # H_rot = T H T^T for row rotation T: w_rot = (w * rsgn) @ H_block
    sr = rsgn.reshape(13, 512)
    hblk = torch.tensor([[1.0]], dtype=torch.float32, device=dev)
    while hblk.shape[0] < 512:
        hblk = torch.cat([torch.cat([hblk, hblk], 1), torch.cat([hblk, -hblk], 1)], 0)
    hblk = (hblk * (512 ** -0.5)).contiguous()

    def right_SH(X):
        sh = X.shape
        Xr = X.reshape(*sh[:-1], 13, 512)
        return ((Xr * sr).reshape(-1, 13, 512) @ hblk.T).reshape(sh)

    TH = right_SH(H.T).T
    Hrot = right_SH(TH).contiguous()
    diag_rot = Hrot.diagonal().contiguous()
    del TH
    print(f'[head150] Nres {Nres} H_sub diag coverage {float(diag[cols].sum()/diag.sum()):.4f} '
          f'rot512=1 cands={len(CANDIDATES)} sweeps={sweeps} joint_hw=1', flush=True)
    cand_t = torch.tensor(CANDIDATES, dtype=torch.float32, device=dev)
    nbytes = Nres // 8
    shifts = torch.arange(8, dtype=torch.int16, device=dev)
    scales = torch.empty((V,), dtype=torch.float16)
    rscale = torch.empty((V,), dtype=torch.float16)
    signs = torch.empty((V, nbytes), dtype=torch.uint8)
    payload_chunks = []
    base_mse = 0.0; res_mse = 0.0; bit_err = 0.0; res_nz = 0; csum = 0.0
    wmse_base = 0.0; wmse_final = 0.0
    best_c_counts = {c: 0 for c in CANDIDATES}

    def joint_fit(q, a_in, Wc, WH):
        G = hadamard_cols_512(q) * rsgn[None, :]
        Rtmp = Wc - a_in * G
        s = torch.where(Rtmp[:, cols] > 0, 1.0, -1.0)
        GH = torch.matmul(G, H)
        alpha = (G * GH).sum(dim=1)
        rhs_a = (G * WH).sum(dim=1)
        beta = (s * GH[:, cols]).sum(dim=1)
        gamma = (s * torch.matmul(s, H_sub)).sum(dim=1).clamp_min(1e-30)
        rhs_c = (s * WH[:, cols]).sum(dim=1)
        det = (alpha * gamma - beta * beta).clamp_min(1e-30)
        an = (gamma * rhs_a - beta * rhs_c) / det
        cn = (alpha * rhs_c - beta * rhs_a) / det
        neg = cn <= 0
        an = torch.where(neg, rhs_a / alpha.clamp_min(1e-30), an).clamp_min(1e-12)
        cn = torch.where(neg, torch.zeros_like(cn), cn)
        a16 = an.to(torch.float16).float()
        num_c = (s * (WH[:, cols] - a16[:, None] * GH[:, cols])).sum(dim=1)
        c16 = torch.where(num_c > 0, num_c / gamma, torch.zeros_like(num_c)).to(torch.float16).float()
        return a16, c16, s, G

    def sweep(q, a_col, Wrot):
        e = Wrot - a_col * q
        g = torch.matmul(e, Hrot)
        acol = a_col[:, 0]
        for k in range(Hdim):
            delta = torch.round(q[:, k] + g[:, k] / (acol * diag_rot[k])).clamp(-7, 7) - q[:, k]
            if bool((delta != 0).any()):
                q[:, k] += delta
                ad = acol * delta
                e[:, k] -= ad
                g -= ad[:, None] * Hrot[k, :][None, :]
        return q

    for r0 in range(0, V, CH):
        r1 = min(V, r0 + CH); Cc = r1 - r0
        Wc = Wcpu[r0:r1].to(dev, dtype=torch.float32)
        Wrot = hadamard_cols_512(Wc * rsgn[None, :])
        WH = torch.matmul(Wc, H)
        maxabs = Wrot.abs().amax(dim=-1, keepdim=True)
        base16 = (maxabs / 7.0).clamp_min(1e-30).to(torch.float16)
        basef = base16.float()
        best_sc = torch.full((Cc,), float('inf'), dtype=torch.float32, device=dev)
        best_idx = torch.zeros((Cc,), dtype=torch.long, device=dev)
        best_q = torch.zeros((Cc, Hdim), dtype=torch.int8, device=dev)
        for ci, cv in enumerate(CANDIDATES):
            a = (basef * float(cv)).to(torch.float16).float()
            sf = a.clamp_min(1e-30)
            q = torch.round(Wrot / sf).clamp(-7, 7)
            Gq = hadamard_cols_512(q) * rsgn[None, :]
            R = Wc - a * Gq
            RH = WH - a * torch.matmul(Gq, H)
            Rr = R[:, cols]
            s = torch.where(Rr > 0, 1.0, -1.0)
            gS = RH[:, cols]
            num = (s * gS).sum(dim=1)
            den = (s * torch.matmul(s, H_sub)).sum(dim=1).clamp_min(1e-30)
            be = (R * RH).sum(dim=1)
            red = torch.where(num > 0, num * num / den, torch.zeros_like(num))
            sc = be - red
            upd = sc < best_sc
            if bool(upd.any()):
                best_sc = torch.where(upd, sc, best_sc)
                best_idx = torch.where(upd, torch.full_like(best_idx, ci), best_idx)
                best_q[upd] = q[upd].to(torch.int8)
            del a, sf, q, Gq, R, RH, Rr, s, gS, num, den, be, red, sc, upd
        bcl = torch.bincount(best_idx, minlength=len(CANDIDATES))
        for ci, cnt in enumerate(bcl.tolist()):
            if cnt: best_c_counts[CANDIDATES[ci]] += int(cnt)
        a0 = (basef * cand_t[best_idx][:, None]).to(torch.float16).float()
        q = best_q.float()
        G0 = hadamard_cols_512(q) * rsgn[None, :]
        Rinit = Wc - a0 * G0
        wmse_base += float((Rinit * torch.matmul(Rinit, H)).sum().item())
        if sweeps > 0:
            a = a0
            for sw in range(sweeps):
                q = sweep(q, a, Wrot)
                a1, c1, s1, G = joint_fit(q, a, Wc, WH)
                a = a1[:, None]
                c16 = c1; s = s1
                del a1, c1, s1
        else:
            a1, c1, s1, G = joint_fit(q, a0, Wc, WH)
            a = a1[:, None]
            c16 = c1; s = s1
            del a1, c1, s1
        a16 = a[:, 0]
        # exact stored reconstruction and error statistics
        Rb = Wc - a16[:, None] * G
        Rr = Rb[:, cols] - c16[:, None] * s
        Efin = Rb.clone(); Efin[:, cols] = Rr
        EH = torch.matmul(Efin, H)
        wmse_final += float((Efin * EH).sum().item())
        base_mse += float((Rb * Rb).sum().item())
        res_mse += float((Efin * Efin).sum().item())
        res_nz += int((c16 > 0).sum().item()); csum += float(c16.sum().item())
        code = (q.to(torch.int32) + 8).to(torch.uint8)
        pairs = code.reshape(Cc, Hdim // 2, 2)
        payload_chunks.append((pairs[..., 0] | (pairs[..., 1] << 4)).to(torch.uint8).cpu())
        scales[r0:r1] = a16.to(torch.float16).reshape(Cc).cpu()
        rscale[r0:r1] = c16.to(torch.float16).reshape(Cc).cpu()
        sgn_bool = s > 0
        bits = sgn_bool.to(torch.int16).reshape(Cc, nbytes, 8)
        bytes_u8 = (bits << shifts[None, None, :]).sum(dim=-1).to(torch.uint8)
        signs[r0:r1] = bytes_u8.cpu()
        pc_c = payload_chunks[-1].to(dev)
        base_chk = unpack_int4_rows(pc_c, scales[r0:r1].to(dev)).float()
        bit_err = max(bit_err, float((base_chk - q * scales[r0:r1].to(dev).float()[:, None]).abs().max().item()))
        del Wc, Wrot, WH, maxabs, base16, basef, best_sc, best_idx, best_q, a0, q, G0, Rinit
        del a, G, Rb, Rr, Efin, EH, code, pairs, sgn_bool, bits, bytes_u8, pc_c, base_chk, c16, s
        torch.cuda.empty_cache()
        if (r1 // CH) % 8 == 0 or r1 == V:
            print(f'[head150] rows {r1}/{V} res_rows {res_nz} wmse {wmse_final:.2f} '
                  f'wall {time.time()-t0:.1f}s', flush=True)
    payload = torch.cat(payload_chunks, dim=0).contiguous()
    assert tuple(payload.shape) == (V, Hdim // 2)
    assert tuple(signs.shape) == (V, nbytes)
    obj = dict(payload=payload, scales=scales.contiguous(), signs=signs.contiguous(),
               rscale=rscale.contiguous(), res_cols=cols.cpu().to(torch.int32).contiguous())
    total_bytes = int(payload.numel() + scales.numel() * 2 + signs.numel() + rscale.numel() * 2 + cols.numel() * 4)
    assert total_bytes == 737889536, total_bytes
    meta = dict(format='int4_res1_hweighted', rows=V, cols=Hdim, base_bits=4,
                residual_cols=Nres, payload_bytes=int(payload.numel()),
                scales_bytes=int(scales.numel() * 2), signs_bytes=int(signs.numel()),
                rscale_bytes=int(rscale.numel() * 2), cols_bytes=int(cols.numel() * 4),
                tensor_bytes=total_bytes, base_bit_error=float(bit_err),
                base_mse=float(base_mse), residual_mse=float(res_mse),
                mse_reduction_pct=float(100.0 * (1.0 - res_mse / max(base_mse, 1e-30))),
                h_weighted_mse_initial_grid=float(wmse_base),
                h_weighted_mse_final=float(wmse_final),
                h_weighted_reduction_pct=float(100.0 * (1.0 - wmse_final / max(wmse_base, 1e-30))),
                residual_rows_nonzero=int(res_nz), residual_scale_sum=float(csum),
                H_head_file=hp.name, H_head_sha256=C.sha256_file(hp),
                cols_rule='top-2560 hidden columns by H_head diagonal (sorted indices)',
                base_scale_rule=('per-row exact H-weighted post-residual clip-ratio grid c in 0.44..1.00 step 0.02 after block-512 signed Hadamard rotation'
                                 + (f'; {sweeps} cyclic sequential coordinate-descent sweeps on INT4 q in rotated H_rot=T H T^T metric with joint full-H scale/residual LS after each sweep' if sweeps > 0 else ' + joint full-H scale/residual LS')),
                residual_scale_rule='sign(residual on cols) with per-row fp16 scale from full-H gradient including unselected-column cross terms',
                clip_candidates=list(CANDIDATES), cd_sweeps=int(sweeps),
                rotated_block_hadamard=512, rotation_signs_seed=42)
    obj['meta_json'] = torch.tensor(list(json.dumps(meta).encode('utf-8')), dtype=torch.uint8)
    hdir = C.WORK / 'head150'; hdir.mkdir(parents=True, exist_ok=True)
    tmp = hdir / '.lm_head_hwres_int4.safetensors.tmp'
    dst = hdir / 'lm_head_hwres_int4.safetensors'
    save_struct_safetensors(tmp, obj, metadata={'model_family': 'muse_glimmer_dense',
                                                'format': 'int4_res1_hweighted_rot512'})
    os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    for k in ('payload', 'scales', 'signs', 'rscale', 'res_cols'):
        assert torch.equal(obj[k].view(torch.uint8), got[k].view(torch.uint8)), k
    cmp = compare_structs({k: obj[k] for k in ('payload','scales','signs','rscale','res_cols')},
                          {k: got[k] for k in ('payload','scales','signs','rscale','res_cols')})
    assert cmp['pass_all']
    samp_rows = 64
    got_obj = {k: got[k] for k in ('payload','scales','signs','rscale','res_cols','meta_json')}
    dense64 = dequant_hwres_head(got_obj, device=dev, chunk=4096, out_dtype=torch.float32)[:samp_rows].cpu()
    base64 = unpack_int4_rows(got['payload'][:samp_rows], got['scales'][:samp_rows])
    base64 = hadamard_cols_512(base64) * rsgn.cpu()[None, :]
    sg64 = unpack_residual_signs(got['signs'][:samp_rows], Nres) * got['rscale'][:samp_rows].float()[:, None]
    base64[:, got['res_cols'].long()] += sg64
    mx = float((dense64 - base64).abs().max().item())
    assert mx == 0.0, mx
    rec = dict(kind='head150', **meta, file=str(dst), file_bytes=int(dst.stat().st_size),
               file_sha256=C.sha256_file(dst), reload_exact=True, dense_sample_max_abs=mx,
               clip_best_counts={str(k): v for k, v in best_c_counts.items() if v},
               wall_s=round(time.time() - t0, 1))
    if out.exists(): out.unlink()
    C.append(out, rec)
    print('HEAD150 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
