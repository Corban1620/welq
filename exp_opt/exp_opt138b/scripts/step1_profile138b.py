"""exp138b Step 1: exact ms profile of exp138 Muse-Glimmer K=0 ctx128/8K + DFlash M=8 ctx128/2K + server TTFT."""
from __future__ import annotations
import os, sys, json, time, re, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138b/scripts')]
import numpy as np, torch
import common138b as C
from torch.profiler import profile, ProfilerActivity


def parse_dense_name(name):
    m = re.search(r'dense_col256_frac_kernel<(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)>', name)
    if m:
        k0, k1 = int(m.group(1)), int(m.group(2))
        return (k0 + k1) / 2.0
    m = re.search(r'dense_col256_kernel<(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)>', name)
    if m:
        return int(m.group(1)) / 2.0
    return None


@torch.no_grad()
def profile_k0(dev):
    from welq.engine.muse_engine import MuseEngine
    out = C.RES / 'step1_profile138b.jsonl'
    eng = MuseEngine(str(C.CKPT), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=False)
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    rate_bytes = {}
    for lay in eng.layers:
        for nm, dm in lay['mat'].items():
            r = float(dm['bpw'])
            rate_bytes[r] = rate_bytes.get(r, 0) + dm['packed'].numel() * dm['packed'].element_size()
    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
    for ctx in (128, 8192):
        eng.pos.fill_(ctx); eng.tok.fill_(200000)
        for _ in range(8):
            eng.graph.replay()
        torch.cuda.synchronize()
        ts = []
        for _ in range(20):
            e0.record(); eng.graph.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1))
        graph_ms = float(np.median(ts))
        # graph + argmax wall
        tw = []
        for _ in range(12):
            eng.pos.fill_(ctx); t0 = time.perf_counter()
            eng.pre_step(200000); eng.graph.replay(); int(eng.get_argmax())
            tw.append((time.perf_counter() - t0) * 1000.0)
        step_wall_ms = float(np.median(tw))
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            eng.pos.fill_(ctx); eng.graph.replay(); torch.cuda.synchronize()
        by_cat = {}
        by_rate = {}
        for ev in prof.key_averages():
            name = ev.key
            us = getattr(ev, 'self_device_time_total', getattr(ev, 'self_cuda_time_total', 0.0))
            cnt = ev.count
            if 'dense_col256_' in name:
                rate = parse_dense_name(name)
                if rate is not None:
                    by_rate[rate] = by_rate.get(rate, 0.0) + us / 1000.0
            elif 'muse_lmhead_int6' in name:
                by_cat['lmhead_ms'] = by_cat.get('lmhead_ms', 0.0) + us / 1000.0
            elif 'muse_attn_decode_kernel' in name:
                by_cat['attn_total_ms'] = us / 1000.0
            elif any(s in name for s in ('muse_rmsnorm_kernel', 'muse_had512_kernel', 'muse_had2048_kernel',
                                         'muse_silu_mul_kernel', 'muse_vec_add_kernel', 'muse_kv_write_kernel')):
                by_cat['norms_wht_kv_ms'] = by_cat.get('norms_wht_kv_ms', 0.0) + us / 1000.0
            elif 'dense_col256_' in name:
                by_cat['other_dense_ms'] = by_cat.get('other_dense_ms', 0.0) + us / 1000.0
        dense_total = sum(by_rate.values())
        # standalone local/global attention per layer at ctx
        lay_ms = {'local': 0.0, 'global': 0.0}
        cnts = {'local': 0, 'global': 0}
        pos_t = torch.tensor([ctx - 1], dtype=torch.int32, device=dev)
        q = torch.zeros(4096, device=dev); gate = torch.zeros(4096, device=dev); out_b = torch.empty(4096, device=dev)
        for lay in eng.layers:
            kh = 'local' if lay['local'] else 'global'
            loc = 1 if lay['local'] else 0
            eng.ext.muse_attn_decode(q, gate, lay['kc'], lay['vc'], lay['ks'], lay['vs'],
                                     eng.inv_freq, out_b, pos_t, loc, 0, eng.cfg.rms_norm_eps,
                                     eng.cfg.qk_scale_factor)
            torch.cuda.synchronize(); e0.record()
            for _ in range(5):
                eng.ext.muse_attn_decode(q, gate, lay['kc'], lay['vc'], lay['ks'], lay['vs'],
                                         eng.inv_freq, out_b, pos_t, loc, 0, eng.cfg.rms_norm_eps,
                                         eng.cfg.qk_scale_factor)
            e1.record(); torch.cuda.synchronize()
            lay_ms[kh] += e0.elapsed_time(e1) / 5.0
            cnts[kh] += 1
        C.append(out, dict(kind='profile_k0_138b', ctx=ctx, graph_ms=round(graph_ms, 4),
                           step_wall_ms=round(step_wall_ms, 4),
                           tok_s_graph=round(1000.0 / graph_ms, 2),
                           tok_s_live=round(1000.0 / step_wall_ms, 2),
                           dense_total_ms=round(dense_total, 4),
                           dense_gb_s=round(sum(rate_bytes.values()) / dense_total / 1e6, 1),
                           lmhead_ms=round(by_cat.get('lmhead_ms', 0.0), 4),
                           lmhead_gb_s=round(1009027712 / by_cat.get('lmhead_ms', 1e-9) / 1e6, 1),
                           attn_kernel_ms=round(by_cat.get('attn_total_ms', 0.0), 4),
                           attn_local_39_ms=round(lay_ms['local'], 4),
                           attn_global_13_ms=round(lay_ms['global'], 4),
                           norms_wht_kv_ms=round(by_cat.get('norms_wht_kv_ms', 0.0), 4),
                           graph_overhead_ms=round(graph_ms - (dense_total + by_cat.get('lmhead_ms', 0.0) + by_cat.get('attn_total_ms', 0.0) + by_cat.get('norms_wht_kv_ms', 0.0)), 4)))
        for r in sorted(rate_bytes):
            ms = by_rate.get(r, 0.0)
            C.append(out, dict(kind='profile_k0_rate_138b', ctx=ctx, rate=r, bytes=rate_bytes[r],
                               ms=round(ms, 4), gb_s=round(rate_bytes[r] / ms / 1e6, 1) if ms > 0 else 0.0))
        print(f'[prof138b] K0 ctx{ctx}: graph {graph_ms:.2f}ms ({1000/graph_ms:.1f} tok/s) dense {dense_total:.2f}ms '
              f'{sum(rate_bytes.values())/dense_total/1e6:.0f}GB/s lmhead {by_cat.get("lmhead_ms",0):.2f}ms '
              f'attn {by_cat.get("attn_total_ms",0):.2f}ms (local {lay_ms["local"]:.2f} global {lay_ms["global"]:.2f})', flush=True)
    return eng


@torch.no_grad()
def profile_dflash(dev):
    from welq.engine.muse_engine import MuseEngine
    from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession, filtered_probs
    out = C.RES / 'step1_profile138b.jsonl'
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.MR_BUILD),
                     viterbi_build_dir=str(C.VBUILD))
    eng.ensure_mr(); eng.reset_state(); eng.capture_graph(); eng.reset_state()
    df = MuseDFlash2(eng, assistant_path=str(C.ASSIST), build_dir=str(C.VBUILD), verbose=False)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=7)
    e0 = torch.cuda.Event(True); e1 = torch.cuda.Event(True)
    for ctx in (128, 2048):
        # synthetic context state: zero KV, commit anchor at ctx-1, draft ring valid positions
        for lay in eng.layers:
            lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
        for lay in df.layers:
            lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        win = df.window
        df.ctx_pos.fill_(-10 ** 9)
        positions = torch.arange(max(0, ctx - win), ctx, dtype=torch.long, device=dev)
        df.ctx_pos.index_copy_(0, torch.remainder(positions, win), positions)
        df.pos = ctx; df.taps_count = ctx
        tok_last = 200000
        eng.batch_forward([tok_last, tok_last], ctx - 1)
        eng.commit_mr_batch(ctx - 1, 1)
        pending = int(eng.mr_logits[0].detach().float().argmax().item())
        # warm
        d, conf = df.draft(pending, ctx)
        inp = [pending] + d[:7]
        eng.batch_forward(inp, ctx)
        torch.cuda.synchronize()
        # draft timing wall (includes .tolist sync) and cuda event
        td_w = []; td_g = []
        for _ in range(20):
            t0 = time.perf_counter(); d, conf = df.draft(pending, ctx); td_w.append((time.perf_counter() - t0) * 1000.0)
            e0.record(); d, conf = df.draft(pending, ctx); e1.record(); torch.cuda.synchronize()
            td_g.append(e0.elapsed_time(e1))
        # verify timing: batch_forward M8 at pos ctx
        tv_w = []; tv_g = []
        for _ in range(10):
            t0 = time.perf_counter(); eng.batch_forward(inp, ctx); torch.cuda.synchronize()
            tv_w.append((time.perf_counter() - t0) * 1000.0)
            e0.record(); eng.batch_forward(inp, ctx); e1.record(); torch.cuda.synchronize()
            tv_g.append(e0.elapsed_time(e1))
        # commit (single row and 8 rows) & dflash context append timing
        tc = []
        for _ in range(10):
            e0.record(); eng.commit_mr_batch(ctx, 1); e1.record(); torch.cuda.synchronize()
            tc.append(e0.elapsed_time(e1))
        taps = eng.mr_tap[:, :8].permute(1, 0, 2).contiguous()
        ppos = torch.arange(ctx, ctx + 8, dtype=torch.long, device=dev)
        ta = []
        for _ in range(10):
            t0 = time.perf_counter(); df.append_context_batch(taps, ppos); torch.cuda.synchronize()
            ta.append((time.perf_counter() - t0) * 1000.0)
        # full session step requires restore; just report components sum
        verify_ms = float(np.median(tv_w))
        draft_ms = float(np.median(td_w))
        total = draft_ms + verify_ms + float(np.median(tc)) + float(np.median(ta))
        C.append(out, dict(kind='profile_dflash138b', ctx=ctx, M=8, K=7,
                           draft_ms=round(draft_ms, 3), draft_cuda_ms=round(float(np.median(td_g)), 3),
                           verify_ms=round(verify_ms, 3), verify_cuda_ms=round(float(np.median(tv_g)), 3),
                           kv_commit_1row_ms=round(float(np.median(tc)), 4),
                           dflash_ctx_append_ms=round(float(np.median(ta)), 3),
                           component_total_ms=round(total, 3),
                           est_tokens_per_s_tau4=round(4.03 / total * 1000.0, 2)))
        print(f'[prof138b] DFlash ctx{ctx}: draft {draft_ms:.1f}ms verify {verify_ms:.1f}ms '
              f'commit {np.median(tc):.3f}ms ctxappend {np.median(ta):.1f}ms total {total:.1f}ms', flush=True)
    return eng, df


@torch.no_grad()
def profile_prefill(dev):
    from welq.engine.muse_engine import MuseEngine
    from welq.models.muse_glimmer import MuseConfig, PROJ_KEYS, NORM_KEYS
    from welq.engine.muse_prefill import _fast_dequant_matrix, _prefill_layer
    from welq.io.checkpoint import load_struct_safetensors
    out = C.RES / 'step1_profile138b.jsonl'
    eng = MuseEngine(str(C.CKPT), max_ctx=1024, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD), gemv_build_root=str(C.GEMV_BUILD), embed_host=True)
    tok = C.load_tok()
    txt = C.render_muse(tok, [{'role': 'user', 'content': 'Say hi.'}], add_generation_prompt=True)
    ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
    t0 = time.perf_counter()
    logits, _ = eng.prefill_layer_major(ids, capture_taps=False)
    total_ms = (time.perf_counter() - t0) * 1000.0
    # estimate layer0 dequant + forward + lmhead components
    C.append(out, dict(kind='profile_prefill138b', prompt_tokens=len(ids),
                       cold_or_warm_layer_major_ms=round(total_ms, 1),
                       note='layer_major_prefill loads+dequantizes all 52 layers BF16 every request'))
    print(f'[prof138b] layer_major_prefill {len(ids)} tok {total_ms:.0f}ms', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', default='k0,dflash,prefill')
    args = ap.parse_args()
    out = C.RES / 'step1_profile138b.jsonl'
    if out.exists():
        out.unlink()
    dev = torch.device('cuda:0')
    parts = set(args.parts.split(','))
    if 'k0' in parts:
        eng = profile_k0(dev)
        del eng
        torch.cuda.empty_cache()
    if 'dflash' in parts:
        eng, df = profile_dflash(dev)
        del eng, df
        torch.cuda.empty_cache()
    if 'prefill' in parts:
        profile_prefill(dev)
    print('STEP1 PROFILE 138B DONE', flush=True)


if __name__ == '__main__':
    main()
