"""exp122 Step1: comprehensive native HIP kernel unit tests -> results JSONL.
Runs the core/GDN/PLE/MoE/QSA test suites plus additional independent checks for
embed, Hadamard prewhitening, HC kernels, INT8 GEMV variants, epilogues and utilities."""
import sys, os, json, math, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt118/scripts'), str(ROOT/'exp_opt/exp_opt119/scripts'),
                str(ROOT/'exp_opt/exp_opt122/scripts')]
import numpy as np, torch, torch.nn.functional as F
import test_kernels122 as tk
from test_kernels122 import get_ext, cmp, add_record, RECORDS, DEV
from packed118 import decode_welq_packed_float
from welq.quant.moe_quant import deterministic_signs
from welq.codebooks.col256 import make_emit

def Hmat(n, cache={}):
    if n in cache: return cache[n]
    H = torch.ones((1, 1), device=DEV)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 0), torch.cat([H, -H], 0)], 1)
    H = H.to(DEV); cache[n] = H; return H

def welq_bits(e, device=DEV):
    M, N = int(e['M']), int(e['N'])
    packed = e['packed'].contiguous().view(torch.int32).reshape(-1).to(device)
    delta = float(e['Delta'].float().reshape(-1)[0])
    su = (e['su'].float().reshape(-1) * delta).to(device)
    sv = e['sv'].float().reshape(-1).to(device)
    dout = deterministic_signs(M, device=device)
    return packed, su, sv, dout, M, N, int(e['k']), int(e['L']), int(e['n_lut'])

def extra_tests(ext):
    g = torch.Generator(device='cpu').manual_seed(19)
    # ---- embed ----
    emb = torch.randn(16, 2048, generator=g).to(torch.bfloat16).to(DEV)
    tok = torch.tensor([5], dtype=torch.int32, device=DEV)
    hout = torch.empty(8192, device=DEV)
    ext.embed(emb, tok, hout, 2048)
    ref = emb.float()[5].repeat(4)
    cmp(hout, ref, 'embed_repeat')

    # ---- prewht with random signs + act_prewht512 + gate_prewht4096 ----
    x = torch.randn(2048, generator=g).to(DEV)
    din = torch.randint(0, 2, (2048,), generator=g).to(DEV).float() * 2 - 1
    out = torch.empty(2048, device=DEV)
    ext.prewht(x, din, out, 2048, 2048)
    cmp(out, (x * din) @ Hmat(2048).T * (2048 ** -0.5), 'prewht_random_din')
    gate = torch.randn(512, generator=g).to(DEV); up = torch.randn(512, generator=g).to(DEV)
    d512 = torch.randint(0, 2, (512,), generator=g).to(DEV).float() * 2 - 1
    o512 = torch.empty(512, device=DEV)
    ext.act_prewht512(gate, up, d512, o512)
    v = F.silu(gate) * up * d512
    cmp(o512, v @ Hmat(512).T * (512 ** -0.5), 'act_prewht512')
    attn = torch.randn(4096, generator=g).to(DEV); gg = torch.randn(4096, generator=g).to(DEV)
    d4096 = torch.randint(0, 2, (4096,), generator=g).to(DEV).float() * 2 - 1
    o4096 = torch.empty(4096, device=DEV)
    ext.gate_prewht4096(attn, gg, d4096, o4096)
    vv = attn * torch.sigmoid(gg) * d4096
    ref4096 = (vv.view(2, 2048) @ Hmat(2048).T * (2048 ** -0.5)).reshape(-1)
    cmp(o4096, ref4096, 'gate_prewht4096')

    # ---- HC kernels ----
    h = torch.randn(8192, generator=g).to(DEV)
    nw = torch.randn(8192, generator=g).to(torch.bfloat16).to(DEV)
    iw = torch.randn(4, 8192, generator=g).to(torch.bfloat16).to(DEV).contiguous()
    normed = torch.empty(8192, device=DEV); inj = torch.empty(4, device=DEV)
    zbuf = torch.empty(7, device=DEV)
    ext.hc_norm_inj(h, nw, iw, normed, inj, 1e-6, zbuf)
    hr = h.view(4, 2048)
    rstd = (hr.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
    norm_ref = (hr * rstd * (1 + nw.float().view(4, 2048))).reshape(-1)
    inj_ref = 2.0 * torch.sigmoid(0.25 * (iw.float() @ norm_ref))
    cmp(normed, norm_ref, 'hc_norm_inj_norm')
    cmp(inj, inj_ref, 'hc_norm_inj_inject')
    add_record('hc_norm_inj_zerobuf', cos=1.0, rel=0.0, max_abs=0.0,
               passed=bool(zbuf.abs().max().item() == 0.0), detail='zero_buf exact')
    Wd = torch.randn(260, 8192, generator=g).to(torch.bfloat16).to(DEV)
    yd = torch.empty(256, device=DEV); injd = torch.empty(4, device=DEV)
    ext.hc_down_split(normed, Wd, yd, injd, 256, 8192)
    vref = normed @ Wd.float().T
    cmp(yd, F.silu(vref[:256] * 0.25), 'hc_down_split_down')
    cmp(injd, 2.0 * torch.sigmoid(vref[256:] * 0.25), 'hc_down_split_inject')
    up = torch.randn(8192, generator=g).to(DEV)
    mixed = torch.empty(2048, device=DEV); xrot_hc = torch.empty(2048, device=DEV)
    d2048 = torch.randint(0, 2, (2048,), generator=g).to(DEV).float() * 2 - 1
    ext.hc_mix_prewht(normed, up, d2048, mixed, xrot_hc)
    mixed_ref = (torch.sigmoid(up.view(4, 2048)) * normed.view(4, 2048)).mean(0)
    cmp(mixed, mixed_ref, 'hc_mix_prewht_mix')
    cmp(xrot_hc, (mixed_ref * d2048) @ Hmat(2048).T * (2048 ** -0.5), 'hc_mix_prewht_xrot')

    # ---- INT8 GEMV ----
    M, N = 640, 2048
    xq = torch.randn(N, generator=g).to(DEV)
    q8 = torch.randint(-127, 128, (M, N), generator=g, dtype=torch.int8).to(DEV)
    sc = (torch.rand(M, generator=g) * 0.9 + 0.1).to(torch.float16).to(DEV)
    yq = torch.empty(M, device=DEV)
    ext.gemv_int8(xq, q8, sc, yq, M, N)
    cmp(yq, (q8.float() * sc.float()[:, None]) @ xq, 'gemv_int8')

    # ---- additional BF16 GEMV modes (split2 / block1024 / warprow4) ----
    for mode, epi in [(4, 0), (4, 1), (4, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)]:
        M2, N2 = 128, 2048
        W = torch.randn(M2, N2, generator=g).to(torch.bfloat16).to(DEV)
        xx = torch.randn(N2, generator=g).to(DEV); yy = torch.empty(M2, device=DEV)
        ext.gemv_bf16(xx, W, yy, M2, N2, mode, epi)
        rr = xx @ W.float().T
        if epi == 1:
            rr = rr * 0.25; rr = rr / (1 + torch.exp(-rr))
        elif epi == 2:
            rr = 2.0 / (1 + torch.exp(-(rr * 0.25)))
        cmp(yy, rr, f'gemv_bf16_m128n2048_b{mode}_e{epi}')

    # ---- GDN causal conv ----
    C = 8192
    xc = torch.randn(C, generator=g).to(DEV)
    wc = torch.randn(C, 4, generator=g).to(torch.bfloat16).to(DEV)
    st0 = torch.randn(3, C, generator=g).to(DEV) * 0.2
    st = st0.clone()
    oc = torch.empty(C, device=DEV)
    ext.gdn_conv(xc, wc, st, oc, C)
    acc = (wc.float()[:, 0] * st0[0] + wc.float()[:, 1] * st0[1] +
           wc.float()[:, 2] * st0[2] + wc.float()[:, 3] * xc)
    cmp(oc, F.silu(acc), 'gdn_conv_out')
    cmp(st, torch.stack([st0[1], st0[2], xc]), 'gdn_conv_state')

    # ---- PLE gate ----
    kn = torch.randn(8192, generator=g).to(DEV); qn = torch.randn(8192, generator=g).to(DEV)
    val = torch.randn(2048, generator=g).to(DEV); gated = torch.empty(8192, device=DEV)
    ext.ple_gate(kn, qn, val, gated)
    dots = (kn.view(4, 2048) * qn.view(4, 2048)).sum(1)
    gsc = dots / 45.254833995939045
    mag = torch.sqrt(torch.clamp(gsc.abs(), min=1e-6))
    sg = torch.sigmoid(torch.sign(gsc) * mag)
    cmp(gated, (sg[:, None] * val[None, :]).reshape(-1), 'ple_gate')

    # ---- argmax + step_end ----
    V = 248320
    logits = torch.randn(V, generator=g).to(DEV)
    aout = torch.empty(1, dtype=torch.int32, device=DEV)
    pv = torch.empty(64, device=DEV); pi = torch.empty(64, dtype=torch.int32, device=DEV)
    ext.argmax(logits, V, aout, pv, pi)
    ok = int(aout.item()) == int(logits.argmax().item())
    add_record('argmax_fused', cos=1.0 if ok else 0.0, rel=0.0, max_abs=0.0, passed=ok,
               detail=f'argmax={int(aout.item())} ref={int(logits.argmax().item())}')
    pos = torch.tensor([5], dtype=torch.int32, device=DEV)
    kv = torch.tensor([4], dtype=torch.int32, device=DEV)
    ext.step_end(pos, kv)
    ok2 = int(pos.item()) == 6 and int(kv.item()) == 6
    add_record('step_end_dynamic_pos', cos=1.0 if ok2 else 0.0, rel=0.0, max_abs=0.0, passed=ok2,
               detail=f'pos={int(pos.item())} kv_len={int(kv.item())}')
    assert ok and ok2

    # ---- fused dense multi2 + epi2 (layer0 GDN qkv/z) ----
    ld0 = torch.load(str(ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/layer_00.pt'),
                     map_location='cpu', weights_only=False)
    eqkv = ld0['tensors']['linear_attn.in_proj_qkv.weight']
    ez = ld0['tensors']['linear_attn.in_proj_z.weight']
    pk0, su0, sv0, d0, M0, N0, k0, L0, nl0 = welq_bits(eqkv)
    pk1, su1, sv1, d1, M1, N1, k1, L1, nl1 = welq_bits(ez)
    assert N0 == N1 == 2048 and k0 == k1 == 8 and L0 == L1 == 8 and nl0 == nl1 == 1024
    _, l10 = make_emit(8, 8, 1024)
    lut10 = torch.from_numpy(np.ascontiguousarray(l10).astype(np.float32).copy()).to(DEV)
    sk0, sk1 = 8, 8
    xx = torch.randn(2048, generator=g).to(DEV)
    din = deterministic_signs(2048, device=DEV)
    xrot = torch.empty(2048, device=DEV)
    ext.prewht(xx, din, xrot, 2048, 2048)
    W0 = decode_welq_packed_float(eqkv['packed'], eqkv['su'], eqkv['sv'], eqkv['Delta'], M0, N0,
                                   k0, L0, nl0, device=DEV)[0].float()
    W1 = decode_welq_packed_float(ez['packed'], ez['su'], ez['sv'], ez['Delta'], M1, N1,
                                   k1, L1, nl1, device=DEV)[0].float()
    ref0 = W0 @ xx; ref1 = W1 @ xx
    p0 = torch.empty(M0 * sk0, device=DEV); p1 = torch.empty(M1 * sk1, device=DEV)
    y0 = torch.empty(M0, device=DEV); y1 = torch.empty(M1, device=DEV)
    ext.dense_multi2(pk0, su0, xrot, sv0, d0, y0, p0, M0,
                     pk1, su1, sv1, d1, y1, p1, M1, 2048, sk0, lut10)
    ext.dense_epi2(p0, su0, d0, y0, M0, sk0, p1, su1, d1, y1, M1, sk1)
    cmp(y0, ref0, 'dense_multi2_epi2_qkv')
    cmp(y1, ref1, 'dense_multi2_epi2_z')

    # ---- dense multi3 + epi3 (layer3 QSA q/k/v; q sk16, k/v sk16) ----
    ld3 = torch.load(str(ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/layer_03.pt'),
                     map_location='cpu', weights_only=False)
    eq = ld3['tensors']['self_attn.q_proj.weight']
    ek = ld3['tensors']['self_attn.k_proj.weight']
    ev = ld3['tensors']['self_attn.v_proj.weight']
    a0, b0, c0, e0, m0, n0, kk0, LL0, nl0_ = welq_bits(eq)
    a1, b1, c1, e1, m1, n1, kk1, LL1, nl1_ = welq_bits(ek)
    a2, b2, c2, e2, m2, n2, kk2, LL2, nl2_ = welq_bits(ev)
    skm = 16
    x3 = torch.randn(2048, generator=g).to(DEV)
    x3r = torch.empty(2048, device=DEV)
    ext.prewht(x3, deterministic_signs(2048, device=DEV), x3r, 2048, 2048)
    Wq = decode_welq_packed_float(eq['packed'], eq['su'], eq['sv'], eq['Delta'], m0, n0, kk0, LL0, nl0_, device=DEV)[0].float()
    Wk = decode_welq_packed_float(ek['packed'], ek['su'], ek['sv'], ek['Delta'], m1, n1, kk1, LL1, nl1_, device=DEV)[0].float()
    Wv = decode_welq_packed_float(ev['packed'], ev['su'], ev['sv'], ev['Delta'], m2, n2, kk2, LL2, nl2_, device=DEV)[0].float()
    rq, rk, rv = Wq @ x3, Wk @ x3, Wv @ x3
    pp0 = torch.empty(m0 * skm, device=DEV); pp1 = torch.empty(m1 * skm, device=DEV); pp2 = torch.empty(m2 * skm, device=DEV)
    yy0 = torch.empty(m0, device=DEV); yy1 = torch.empty(m1, device=DEV); yy2 = torch.empty(m2, device=DEV)
    ext.dense_multi3(a0, b0, x3r, c0, e0, yy0, pp0, m0,
                     a1, b1, c1, e1, yy1, pp1, m1,
                     a2, b2, c2, e2, yy2, pp2, m2, 2048, skm, lut10)
    ext.dense_epi3(pp0, b0, e0, yy0, m0, skm, pp1, b1, e1, yy1, m1, skm, pp2, b2, e2, yy2, m2, skm)
    cmp(yy0, rq, 'dense_multi3_epi3_q')
    cmp(yy1, rk, 'dense_multi3_epi3_k')
    cmp(yy2, rv, 'dense_multi3_epi3_v')

    # ---- dense_epi_addinj (layer0 oproj; N=4096 blk2048) ----
    eo = ld0['tensors']['linear_attn.out_proj.weight']
    po, suo, svo, dout_o, mo, no, ko, Lo, nlo = welq_bits(eo)
    sko = 16
    xo = torch.randn(no, generator=g).to(DEV)
    xro = torch.empty(no, device=DEV)
    ext.prewht(xo, deterministic_signs(no, device=DEV), xro, no, 2048)
    Wo = decode_welq_packed_float(eo['packed'], eo['su'], eo['sv'], eo['Delta'], mo, no, ko, Lo, nlo, device=DEV)[0].float()
    out_ref_o = Wo @ xo
    ppo = torch.empty(mo * sko, device=DEV); yyo = torch.empty(mo, device=DEV)
    ext.dense_kernel(po, suo, xro, svo, dout_o, yyo, ppo, mo, no, sko, lut10)
    h0 = torch.randn(8192, generator=g).to(DEV); h1 = h0.clone()
    injv = torch.randn(4, generator=g).to(DEV)
    ext.dense_epi_addinj(ppo, suo, dout_o, h1, injv, mo, sko)
    h_ref = h0.view(4, 2048) + out_ref_o[None, :] * injv[:, None]
    cmp(h1, h_ref.reshape(-1), 'dense_epi_addinj')

    # ---- moe_shared_epi_combine (layer0 shared_down; N=512) ----
    es = ld0['tensors']['mlp.shared_expert.down_proj.weight']
    ps, sus, svs, douts, ms, ns, ks, Ls, nls = welq_bits(es)
    sks = 4
    xs = torch.randn(ns, generator=g).to(DEV)
    xrs = torch.empty(ns, device=DEV)
    ext.prewht(xs, deterministic_signs(ns, device=DEV), xrs, ns, 512)  # N=512 block512
    Ws = decode_welq_packed_float(es['packed'], es['su'], es['sv'], es['Delta'], ms, ns, ks, Ls, nls, device=DEV)[0].float()
    sd_ref = Ws @ xs
    ypart = torch.randn(8, ms, generator=g).to(DEV)
    glog = torch.tensor([0.37], device=DEV)
    pps = torch.empty(ms * sks, device=DEV); yys = torch.empty(ms, device=DEV)
    ext.dense_kernel(ps, sus, xrs, svs, douts, yys, pps, ms, ns, sks, lut10)
    hc0 = torch.randn(8192, generator=g).to(DEV); hc1 = hc0.clone()
    injm = torch.randn(4, generator=g).to(DEV)
    ext.moe_shared_epi_combine(pps, sus, douts, ypart, glog, hc1, injm, ms, sks)
    routed = ypart.sum(0)
    comb = routed + torch.sigmoid(glog[0]) * sd_ref
    href = hc0.view(4, 2048) + comb[None, :] * injm[:, None]
    cmp(hc1, href.reshape(-1), 'moe_shared_epi_combine')

def main():
    t0 = time.time()
    print('=== core kernel tests ===', flush=True)
    tk.main()
    print('=== GDN/PLE/MoE/INT6/Engram tests ===', flush=True)
    import test_kernels_more122
    test_kernels_more122.main()
    print('=== QSA tests ===', flush=True)
    import test_qsa122
    test_qsa122.main()
    print('=== additional kernels ===', flush=True)
    extra_tests(get_ext())
    out = ROOT/'exp_opt/exp_opt122/results/step1_kernel_tests122.jsonl'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w') as f:
        for rec in RECORDS:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
    n = len(RECORDS)
    min_cos = min(r['cos'] for r in RECORDS)
    max_rel = max(r['rel'] for r in RECORDS)
    all_pass = all(r['passed'] for r in RECORDS)
    summary = dict(kind='kernel_tests_summary122', n_tests=n, min_cos=min_cos,
                   max_rel=max_rel, all_pass=bool(all_pass), wall_s=round(time.time() - t0, 2))
    with open(out, 'a') as f:
        f.write(json.dumps(summary, sort_keys=True) + '\n')
    print('STEP1 TESTS DONE', json.dumps(summary), flush=True)
    if not all_pass or min_cos < 0.99999:
        sys.exit(1)

if __name__ == '__main__':
    main()
