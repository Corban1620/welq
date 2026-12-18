"""exp122 Step2: heated B=1 Eager vs full-model single-launch hipGraphExec_t benchmark
at ctx=128/2048/8192 (128 generated tokens after warmup, zero re-capture), with
graph-vs-eager logit parity, component ms/tok breakdown, peak VRAM, load time and sample text."""
import sys, time, json, math, gc
from pathlib import Path
import numpy as np, torch
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'), str(ROOT/'exp_opt/exp_opt118/scripts'),
                str(ROOT/'exp_opt/exp_opt119/scripts'), str(ROOT/'exp_opt/exp_opt122/scripts')]
from welq.engine.qwen4_engine import Qwen4Engine
V125 = ROOT/'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from packed118 import BASE
from torch.profiler import profile, ProfilerActivity

OUT = ROOT/'exp_opt/exp_opt125/results/step2_engine_bench125.jsonl'
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400

CATS = [
    ('moe_40x', ['moe_gateup_mixed', 'moe_down_mixed', 'moe_shared_epi_combine']),
    ('dense_spine_40x', ['dense_col256', 'dense_epilogue']),
    ('gdn_30x', ['gdn_conv', 'gdn_recurrent', 'prewht_kernel']),
    ('qsa_10x', ['qsa_', 'gemv_int8', 'gate_prewht4096']),
    ('lmhead_argmax', ['lmhead_int6_fast', 'argmax_']),
    ('pre_step_engram_kernel', ['engram_decode']),
    ('hc_router_shared_ple_norms', ['hc_', 'router_topk', 'gemv_bf16', 'act_prewht512',
                                    'rmsnorm_groups', 'ple_gate', 'ple_short_conv']),
]

def state_tensors(eng):
    ts = [eng.pos, eng.kv_len]
    for lay in eng.layers:
        if lay['type'] == 'gdn':
            ts += [lay['ssm_state'], lay['conv_state']]
        else:
            ts += [lay['kcache'], lay['vcache'], lay['group_keys'], lay['tail']]
        if lay['has_ple']:
            ts.append(lay['ple_conv_state'])
    return ts

def snapshot(eng):
    return ([t.detach().cpu().clone() for t in state_tensors(eng)], list(eng.hist))

def restore(eng, snap):
    for t, s in zip(state_tensors(eng), snap[0]):
        t.copy_(s)
    eng.hist = list(snap[1])

def cmp_logits(a, b):
    a = a.detach().float().reshape(-1).cpu(); b = b.detach().float().reshape(-1).cpu()
    return (float((a - b).abs().max()),
            float((a - b).norm() / (b.norm() + 1e-30)),
            float((a @ b) / (a.norm() * b.norm() + 1e-30)))

def run_graph_loop(eng, tok, n=128):
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter(); gpu = 0.0; pre = 0.0; after = 0.0; argmaxes = []
    for _ in range(n):
        cur = eng.get_argmax(); argmaxes.append(cur)
        a = time.perf_counter(); eng.pre_step(cur); b = time.perf_counter(); pre += (b - a) * 1e6
        st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
        c = time.perf_counter(); after += (c - b) * 1e6
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu,
                pre_us=pre / n, after_us=after / n, generated_tokens=argmaxes,
                sample_text=tok.decode(argmaxes[:64]), tokens_timed=n)

def run_eager_loop(eng, n=128):
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter(); gpu = 0.0; pre = 0.0; after = 0.0; argmaxes = []
    for _ in range(n):
        cur = eng.get_argmax(); argmaxes.append(cur)
        a = time.perf_counter(); eng.pre_step(cur); b = time.perf_counter(); pre += (b - a) * 1e6
        st.record(); eng._forward_ops(); en.record(); torch.cuda.synchronize()
        c = time.perf_counter(); after += (c - b) * 1e6
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu,
                pre_us=pre / n, after_us=after / n, sample_tokens=argmaxes[:8] + argmaxes[-4:],
                tokens_timed=n)

def categorize(key_averages):
    comp = {c[0]: 0.0 for c in CATS}
    comp['misc_embed_stepend'] = 0.0
    total = 0.0
    for ev in key_averages:
        name = ev.key
        t = ev.self_device_time_total / 1000.0  # us -> ms
        if t <= 0: continue
        total += t; placed = False
        nm = name[5:] if name.startswith('void ') else name
        for cname, pats in CATS:
            if any(nm.startswith(p) for p in pats):
                comp[cname] += t; placed = True; break
        if not placed:
            comp['misc_embed_stepend'] += t
    comp['sum_kernels_ms'] = total
    return {k: round(v, 5) for k, v in comp.items()}

@torch.no_grad()
def main():
    tok = load_qwen4_tokenizer(BASE)
    ids_all = tok.encode(TEXT, add_special_tokens=False)
    print('tokens available', len(ids_all), flush=True)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); eng = Qwen4Engine(V125, verbose=False); load_s = time.time() - t0
    eng.reset_state(); g = eng.capture_graph(); graph_obj_id = id(g); capture_calls = 1
    eng.reset_state()
    print('loaded', round(load_s, 2), 's cuda alloc', round(torch.cuda.memory_allocated() / 2**30, 3), flush=True)
    with open(OUT, 'w') as f:
        for ctx in (128, 2048, 8192):
            eng.reset_state()
            prompt = ids_all[:ctx]
            ts = time.time()
            for tid in prompt:
                eng.run_token(tid, use_graph=True, sync=True)
            prefill_s = time.time() - ts
            pos_after_prefill = int(eng.pos.item()); kv_after_prefill = int(eng.kv_len.item())
            print('ctx', ctx, 'prefill_s', round(prefill_s, 2), 'pos', pos_after_prefill, flush=True)
            snap0 = snapshot(eng)
            cur = int(eng.get_argmax())
            # graph vs eager logit parity from identical prefill state
            restore(eng, snap0); eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            lg_g = eng.logits.detach().clone(); arg_g = int(eng.get_argmax())
            restore(eng, snap0); eng.pre_step(cur); eng._forward_ops(); torch.cuda.synchronize()
            lg_e = eng.logits.detach().clone(); arg_e = int(eng.get_argmax())
            gve_max, gve_rel, gve_cos = cmp_logits(lg_g, lg_e)
            restore(eng, snap0)
            # warmup + timed graph
            for _ in range(8):
                cur = eng.get_argmax(); eng.run_token(cur, use_graph=True, sync=True)
            g_res = run_graph_loop(eng, tok, 128)
            pos_after_graph = int(eng.pos.item()); kv_after_graph = int(eng.kv_len.item())
            # eager from identical prefill state
            restore(eng, snap0)
            for _ in range(8):
                cur = eng.get_argmax(); eng.run_token(cur, use_graph=False, sync=True)
            e_res = run_eager_loop(eng, 128)
            # profiler component breakdown on one warmed eager token
            restore(eng, snap0)
            for _ in range(8):
                cur = eng.get_argmax(); eng.run_token(cur, use_graph=True, sync=True)
            cur = int(eng.get_argmax()); eng.pre_step(cur)
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                eng._forward_ops(); torch.cuda.synchronize()
            comp = categorize(prof.key_averages())
            comp['graph_misc_ms'] = round(g_res['gpu_ms_per_tok'] - comp['sum_kernels_ms'], 5)
            comp['host_prestep_ms'] = round(g_res['pre_us'] / 1000.0, 5)
            peak_alloc = torch.cuda.max_memory_allocated() / 2**30
            peak_res = torch.cuda.max_memory_reserved() / 2**30
            alloc_now = torch.cuda.memory_allocated() / 2**30
            same_graph = (id(eng.graph) == graph_obj_id)
            pos_ok = (pos_after_graph == pos_after_prefill + 8 + 128)
            kv_ok = (kv_after_graph == pos_after_graph)
            rec = dict(kind='step2_engine_bench125', ctx=ctx, prefill_tokens=ctx, prefill_s=round(prefill_s, 3),
                       load_s=round(load_s, 2), peak_vram_gib=round(peak_alloc, 4),
                       peak_reserved_gib=round(peak_res, 4), vram_allocated_gib_at_ctx=round(alloc_now, 4),
                       graph_vs_eager_logit_maxdiff=round(gve_max, 9),
                       graph_vs_eager_logit_rel=round(gve_rel, 9),
                       graph_vs_eager_logit_cos=round(gve_cos, 9),
                       graph_vs_eager_argmax_match=bool(arg_g == arg_e),
                       graph_same_object=bool(same_graph), graph_capture_calls=capture_calls,
                       pos_after_prefill=pos_after_prefill, pos_after_graph=pos_after_graph,
                       kv_len_after_graph=kv_after_graph, dynamic_pos_ok=bool(pos_ok), dynamic_kv_ok=bool(kv_ok),
                       graph=g_res, eager=e_res, components_ms=comp)
            f.write(json.dumps(rec, sort_keys=True) + '\n'); f.flush()
            print('CTX', ctx, 'graph wall tok/s', round(g_res['wall_tok_s'], 2),
                  'gpu tok/s', round(g_res['gpu_tok_s'], 2), 'eager wall', round(e_res['wall_tok_s'], 2),
                  'peak alloc/res GiB', round(peak_alloc, 3), round(peak_res, 3),
                  'gve max', gve_max, 'qsa ms', comp['qsa_10x'], flush=True)
            del snap0; gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
