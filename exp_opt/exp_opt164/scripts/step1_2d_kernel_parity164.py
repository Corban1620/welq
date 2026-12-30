"""exp164: exact 2D zero-padding Hadamard kernel parity (Python FP32 math vs HIP kernels)."""
from __future__ import annotations
import os, sys, json, time, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.quant.col128_quant import (choose_hadamard_blocks, had2d_block, had_cols_block,
                                     had_rows_block, quantize_welq_batch, deterministic_signs, GAM_R0)
from welq.quant.nemotron_packed import decode_welq_col128
from welq.codebooks.col128 import Col128Codec
from welq.kernels.nemotron_decode import get_nemotron_ext

DEV = 'cuda:0'


def cosmin(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


@torch.no_grad()
def main():
    out = C.RES / 'step1_2d_parity164.jsonl'
    if out.exists(): out.unlink()
    ext = get_nemotron_ext(str(C.WORK / 'extbuild_nemotron164'))
    dev = torch.device(DEV); torch.set_grad_enabled(False)
    g = torch.Generator(device=dev).manual_seed(1640)
    # ---- 1) 2D block64 row-output dequant parity on up geometry [1920,2688], pad rows 1856: zero ----
    M, N = 1920, 2688
    W = torch.randn((1, M, N), device=dev, generator=g) * 0.05
    W[0, 1856:, :] = 0
    H = torch.eye(N, device=dev).unsqueeze(0) * 100.0
    codec = Col128Codec(2.0, None, n_lut=1024, device=DEV, build_dir=str(C.VBUILD), tb_mode=2)
    r = quantize_welq_batch(W, H, bpw=2.0, n_lut=1024, codec=codec, mult=1.04,
                            gammas=tuple(GAM_R0), bpar=16, su_mode='blend05', blk=128, blk_out=64)
    st = r['stats']; assert st['blk'] == 128 and st['blk_out'] == 64
    pk = torch.from_numpy(np.ascontiguousarray(r['packed'][0])).to(torch.uint16).contiguous().to(dev)
    su = r['su'][0].half().to(dev); sv = r['sv'][0].half().to(dev)
    delta = float(st['Delta'][0])
    meta = dict(M=M, N=N, k=codec.k0, k_alt=codec.k1, L=codec.L, n_lut=1024, bpw=2.0, blk=128, blk_out=64)
    Wpy = decode_welq_col128(pk, su, sv, torch.tensor([delta], device=dev), meta, DEV, str(C.VBUILD), out_dtype=torch.float32)
    din = deterministic_signs(N, 42, DEV); dout = deterministic_signs(M, 42, DEV)
    outT = torch.empty((N, M), dtype=torch.bfloat16, device=dev)
    ext.dequant_col128_wprime_b64(pk, su.view(torch.uint16), dout, sv.view(torch.uint16), outT,
                                  M, N, codec.k0, codec.k1, codec.L, delta, etc_tab(dev))
    Y = outT.t().contiguous()  # [M,N] post-row-transform pre input rotation
    Wk = had_cols_block(Y.float().unsqueeze(0), 128)[0] * din[None, :]
    cs = cosmin(Wpy, Wk); md = float((Wpy - Wk).abs().max().item())
    C.append(out, dict(kind='had2d_kernel_parity164', case='dequant_b64_up_1920x2688',
                       min_cos=cs, max_abs=md, pad_zero=float(Wk[1856:].abs().max().item()),
                       pass_=bool(cs >= 0.99999 and md < 2e-2)))
    # ---- 2) input WHT64 prep kernel parity on down geometry N=1920 ----
    x = torch.randn((6, 1920), device=dev, generator=g)
    idx = torch.tensor([0, 17, 45, 88, 102, 127], dtype=torch.int32, device=dev)
    sv_all = torch.randn((128, 1920), device=dev, generator=g).abs().half().view(torch.uint16).contiguous()
    xrot = torch.zeros((6, 1920), device=dev)
    ext.col128_prep_x_v2_b64(x, deterministic_signs(1920, 42, DEV), sv_all, idx, xrot, 1920, 1)
    ref = torch.empty_like(xrot)
    din2 = deterministic_signs(1920, 42, DEV)
    for s in range(6):
        e = int(idx[s])
        r0 = had_cols_block((x[s] * din2).reshape(1, 1, 1920).float(), 64)[0, 0]
        ref[s] = r0 * sv_all[e].view(torch.float16).float()
    cs2 = cosmin(xrot, ref); md2 = float((xrot - ref).abs().max().item())
    C.append(out, dict(kind='had2d_kernel_parity164', case='prep_x_v2_b64_down_1920',
                       min_cos=cs2, max_abs=md2, pass_=bool(cs2 >= 0.99999 and md2 < 1e-3)))
    # ---- 3) output row transform block64 parity ----
    sk = 16; M2 = 1920; nslots = 2
    part = torch.randn((nslots * sk * M2,), device=dev, generator=g)
    su_all = torch.randn((128, M2), device=dev, generator=g).abs().half().view(torch.uint16).contiguous()
    delta_all = torch.rand((128,), device=dev, generator=g) + 0.5
    idx2 = torch.tensor([3, 7], dtype=torch.int32, device=dev)
    dout2 = deterministic_signs(M2, 42, DEV)
    dummy_w = torch.zeros_like(delta_all); outbuf = torch.zeros((nslots, M2), device=dev)
    ext.col128_row_transform_512_b64(part, su_all, delta_all, idx2, dout2, dummy_w, outbuf,
                                     M2, sk, 0, 1856, M2)
    ref2 = torch.zeros_like(outbuf)
    for s in range(nslots):
        e = int(idx2[s]); m = torch.arange(M2, device=dev)
        z = torch.stack([part[s * sk * M2 + seg * M2 + m] for seg in range(sk)], 0).sum(0)
        z = z * delta_all[e] * su_all[e].view(torch.float16).float()
        z = had_rows_block(z.reshape(1, M2, 1), 64).reshape(M2)
        y = z * dout2
        ref2[s] = torch.where(m < 1856, torch.relu(y).square(), torch.zeros_like(y))
    cs3 = cosmin(outbuf, ref2); md3 = float((outbuf - ref2).abs().max().item())
    C.append(out, dict(kind='had2d_kernel_parity164', case='row_transform_b64_up_1920',
                       min_cos=cs3, max_abs=md3, pass_=bool(cs3 >= 0.99999 and md3 < 1e-2)))
    # ---- 4) prefill had_in / moe down had b64 parity ----
    Tt = 4
    xin = torch.randn((Tt, 1920), device=dev, generator=g).bfloat16()
    outb = torch.empty_like(xin)
    ext.prefill_had_in_b64(xin, din2, outb, Tt, 1920)
    refp = torch.stack([had_cols_block((xin[t].float() * din2).reshape(1, 1, 1920), 64)[0, 0]
                        for t in range(Tt)], 0)
    cs4 = cosmin(outb.float(), refp); md4 = float((outb.float() - refp).abs().max().item())
    C.append(out, dict(kind='had2d_kernel_parity164', case='prefill_had_in_b64_1920',
                       min_cos=cs4, max_abs=md4, pass_=bool(cs4 >= 0.99999 and md4 < 2e-2)))
    y32 = torch.randn((2, 1920), device=dev, generator=g).bfloat16(); y32[:, 1856:] = 0
    od = torch.empty_like(y32)
    ext.prefill_moe_down_had_b64(y32, din2, od, 2, 1920, 1856)
    refd = []
    for t in range(2):
        v = torch.zeros(1920, device=dev)
        v[:1856] = torch.relu(y32[t, :1856].float()).square() * din2[:1856]
        refd.append(had_cols_block(v.reshape(1, 1, 1920), 64)[0, 0])
    refd = torch.stack(refd, 0)
    cs5 = cosmin(od.float(), refd); md5 = float((od.float() - refd).abs().max().item())
    C.append(out, dict(kind='had2d_kernel_parity164', case='prefill_moe_down_had_b64_1920',
                       min_cos=cs5, max_abs=md5, pass_=bool(cs5 >= 0.99999 and md5 < 2e-2)))
    ok = all(r['pass_'] for r in C.rows(out) if r.get('kind') == 'had2d_kernel_parity164')
    C.append(out, dict(kind='had2d_kernel_parity_summary164', pass_all=bool(ok)))
    print('HAD2D_PARITY164', 'PASS' if ok else 'FAIL', flush=True)
    if not ok: raise SystemExit(1)


def etc_tab(dev):
    from welq.codebooks.col256 import make_emit, emit_to_half2_u32
    e4, _ = make_emit(4, 10, 1024); e5, _ = make_emit(5, 9, 1024); e6, _ = make_emit(6, 8, 1024)
    tabs = [emit_to_half2_u32(e4)] + [emit_to_half2_u32(make_emit(k, 8, 1024)[0]) for k in (7, 8)]
    return torch.from_numpy(np.ascontiguousarray(np.concatenate(tabs))).to(dev)


if __name__ == '__main__':
    main()
