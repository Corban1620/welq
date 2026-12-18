"""exp122 Step1 target microbenchmarks: mixed-BPW MoE us/layer (L25), GDN us/layer,
INT6 lm_head ms + GB/s, and host Engram pre_step us.  QSA timings come from the
profiled Step2 graph token at ctx=128/2048/8192."""
import sys, os, time, json, math
from pathlib import Path
import numpy as np, torch
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt118/scripts'),
                str(ROOT/'exp_opt/exp_opt119/scripts'), str(ROOT/'exp_opt/exp_opt122/scripts')]
from welq.engine.qwen4_engine import Qwen4Engine, V121
OUT = ROOT/'exp_opt/exp_opt122/results/step1_kernel_bench122.jsonl'

def time_loop(fn, n=64, warm=4):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(n): fn()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / n

@torch.no_grad()
def main():
    t0 = time.time(); e = Qwen4Engine(V121, verbose=False); load_s = time.time() - t0
    ext = e.ext; dev = e.device; g = torch.Generator(device='cpu').manual_seed(122)
    recs = []

    # ---------------- MoE standalone L25 (227/28/1 mix) ----------------
    lay = e.layers[25]
    ex = lay['experts']
    rate_of = ex['rate_of'].cpu().numpy()
    ids = []
    for r, cnt in [(0, 6), (1, 1), (2, 1)]:
        cand = np.where(rate_of == r)[0].tolist()
        assert len(cand) >= cnt, (r, len(cand))
        ids += cand[:cnt]
    top_ids = torch.tensor(ids, dtype=torch.int32, device=dev)
    top_w = torch.softmax(torch.randn(8, generator=g).to(dev), 0).contiguous()
    e.top8_ids.copy_(top_ids); e.top8_w.copy_(top_w)
    e.xrot_mixed.copy_(torch.randn(2048, generator=g).to(dev))
    e.part_views['shared_down'].fill_(0.05)
    h_scratch = torch.zeros(8192, device=dev)
    inj_zero = torch.zeros(4, device=dev)
    glog = torch.tensor([0.25], device=dev)
    dout_gu = __import__('welq.quant.moe_quant', fromlist=['deterministic_signs']).deterministic_signs(1024, device=dev)
    dout_dn = __import__('welq.quant.moe_quant', fromlist=['deterministic_signs']).deterministic_signs(2048, device=dev)
    din512 = __import__('welq.quant.moe_quant', fromlist=['deterministic_signs']).deterministic_signs(512, device=dev)
    def moe_gu():
        ext.moe_gateup_mixed(ex['gu_packed'], ex['gu_off'], ex['gu_su'], ex['gu_sv'], dout_gu,
                             e.xrot_mixed, e.top8_ids, ex['rate_of'], e.y_gu, e.lut7, e.lut10)
    def moe_dn():
        ext.moe_down_mixed(ex['dn_packed'], ex['dn_off'], ex['dn_su'], ex['dn_sv'], dout_dn,
                           e.y_gu, din512, e.top8_ids, e.top8_w, ex['rate_of'], e.y_part,
                           e.lut7, e.lut10)
    def moe_comb():
        ext.moe_shared_epi_combine(e.part_views['shared_down'], lay['shared_down']['su'], dout_dn,
                                   e.y_part, glog, h_scratch, inj_zero, 2048, lay['shared_down']['sk'])
    def moe_all():
        moe_gu(); moe_dn(); moe_comb()
    gu_us = time_loop(moe_gu, 128) * 1000
    dn_us = time_loop(moe_dn, 128) * 1000
    comb_us = time_loop(moe_comb, 128) * 1000
    all_us = time_loop(moe_all, 128) * 1000
    recs.append(dict(kind='step1_kernel_bench122', name='moe_l25_mixed', us_per_layer=round(all_us, 2),
                     gateup_us=round(gu_us, 2), down_us=round(dn_us, 2), combine_us=round(comb_us, 2),
                     target_us=65.0, passed=bool(all_us <= 65.0), layer=25,
                     selected_ids=ids, selected_rates=[int(rate_of[i]) for i in ids]))
    print('MOE L25 us/layer', round(all_us, 2), 'gu', round(gu_us, 2), 'dn', round(dn_us, 2),
          'comb', round(comb_us, 2), flush=True)

    # ---------------- GDN standalone layer0 (conv + recurrence + prewht) ----------------
    gl = e.layers[0]
    e.qkv_proj.copy_(torch.randn(8192, generator=g).to(dev))
    e.z_proj.copy_(torch.randn(4096, generator=g).to(dev))
    e.qkv_conv.copy_(torch.randn(8192, generator=g).to(dev))
    e.gdn_ba.copy_(torch.randn(64, generator=g).to(dev))
    e.gdn_norm.copy_(torch.randn(4096, generator=g).to(dev))
    def gconv():
        ext.gdn_conv(e.qkv_proj, gl['conv_w'], gl['conv_state'], e.qkv_conv, 8192)
    def grec():
        ext.gdn_recurrent(e.qkv_conv, e.z_proj, e.gdn_b_view, e.gdn_a_view, gl['A_log'], gl['dt_bias'],
                          gl['norm_w'], gl['ssm_state'], e.gdn_norm, e.eps)
    def gpre():
        ext.prewht(e.gdn_norm, e.signs[4096], e.xrot_out, 4096, 2048)
    def gall():
        gconv(); grec(); gpre()
    conv_us = time_loop(gconv, 128) * 1000
    rec_us = time_loop(grec, 128) * 1000
    pre_us_g = time_loop(gpre, 128) * 1000
    gdn_us = time_loop(gall, 128) * 1000
    recs.append(dict(kind='step1_kernel_bench122', name='gdn_layer0', us_per_layer=round(gdn_us, 2),
                     conv_us=round(conv_us, 2), recurrent_us=round(rec_us, 2), prewht_us=round(pre_us_g, 2),
                     target_us=35.0, passed=bool(gdn_us <= 35.0), layer=0))
    print('GDN us/layer', round(gdn_us, 2), 'conv', round(conv_us, 2), 'rec', round(rec_us, 2),
          'prewht', round(pre_us_g, 2), flush=True)

    # ---------------- INT6 lm_head + argmax ----------------
    e.lm_xrot.copy_(torch.randn(2048, generator=g).to(dev))
    def lmh():
        ext.lmhead_int6_fast(e.lm_payload, e.lm_scales, e.lm_xrot, e.logits, e.V, 1024)
    def argm():
        ext.argmax(e.logits, e.V, e.argmax_out, e.argmax_pv, e.argmax_pi)
    def lmall():
        lmh(); argm()
    lm_ms = time_loop(lmh, 64, 8)
    arg_ms = time_loop(argm, 64, 8)
    both_ms = time_loop(lmall, 64, 8)
    lm_bytes = e.lm_payload.numel() * e.lm_payload.element_size() + e.lm_scales.numel() * e.lm_scales.element_size()
    gbps = lm_bytes / (lm_ms * 1e-3) / 1e9
    recs.append(dict(kind='step1_kernel_bench122', name='int6_lmhead_argmax', lmhead_ms=round(lm_ms, 4),
                     argmax_ms=round(arg_ms, 4), total_ms=round(both_ms, 4), bytes=int(lm_bytes),
                     gbps=round(gbps, 2), target_ms=0.74, target_gbps=520.0,
                     passed=bool(lm_ms <= 0.74 and gbps >= 520.0 and both_ms <= 0.75)))
    print('LMHEAD ms', round(lm_ms, 4), 'argmax', round(arg_ms, 4), 'both', round(both_ms, 4),
          'GB/s', round(gbps, 1), flush=True)

    # ---------------- Engram host pre_step ----------------
    e.reset_state()
    e.capture_graph()
    e.reset_state()
    # warmup a few tokens then time distinct token sequence
    for t in range(32):
        e.pre_step(1000 + t)
    torch.cuda.synchronize()
    times = []
    t0 = time.perf_counter()
    for i in range(512):
        a = time.perf_counter(); e.pre_step((i * 7919 + 12345) % 248000); b = time.perf_counter()
        times.append((b - a) * 1e6)
    torch.cuda.synchronize()
    arr = np.array(times)
    recs.append(dict(kind='step1_kernel_bench122', name='engram_prestep', mean_us=round(float(arr.mean()), 2),
                     median_us=round(float(np.median(arr)), 2), p90_us=round(float(np.percentile(arr, 90)), 2),
                     max_us=round(float(arr.max()), 2), n=512, target_us=40.0,
                     passed=bool(float(arr.mean()) <= 40.0)))
    print('PRESTEP us mean/med/p90/max', arr.mean(), np.median(arr), np.percentile(arr, 90), arr.max(), flush=True)

    with open(OUT, 'w') as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('TARGET BENCH DONE load_s', round(load_s, 2), flush=True)

if __name__ == '__main__':
    main()
