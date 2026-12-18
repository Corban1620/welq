"""exp126 Step1: heated B=1 full-model graph decode benchmark at ctx=128/2048/8192
for v125 and v121, with graph-vs-eager logit parity, dynamic pos/kv, peak VRAM and load."""
import sys, os, argparse, time, json, math, gc
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
from welq.engine.qwen4_engine import Qwen4Engine
from welq.eval.qwen4_chat import load_qwen4_tokenizer
V125 = ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
OUT = ROOT / 'exp_opt/exp_opt126/results/step1_bench126.jsonl'
TEXT = ("Question: Who wrote the play Romeo and Juliet, and in which city was the author born?\nAnswer: "
        "William Shakespeare wrote Romeo and Juliet, and he was born in Stratford-upon-Avon, England. ") * 400

def state_tensors(eng):
    ts = [eng.pos, eng.kv_len]
    for lay in eng.layers:
        if lay['type'] == 'gdn':
            ts += [lay['ssm_state'], lay['conv_state']]
        else:
            ts += [lay['kcache'], lay['vcache'], lay['group_keys'], lay['tail']]
            if eng.kv_mode == 2:
                ts += [lay['kscale'], lay['vscale']]
        if lay['has_ple']: ts.append(lay['ple_conv_state'])
    return ts

def snapshot(eng):
    return ([t.detach().cpu().clone() for t in state_tensors(eng)], list(eng.hist))

def restore(eng, snap):
    for t, s in zip(state_tensors(eng), snap[0]):
        t.copy_(s)
    eng.hist = list(snap[1])

def cmp_logits(a, b):
    a = a.detach().float().reshape(-1).cpu(); b = b.detach().float().reshape(-1).cpu()
    return (float((a - b).abs().max()), float((a - b).norm() / (b.norm() + 1e-30)),
            float((a @ b) / (a.norm() * b.norm() + 1e-30)))

def run_graph_loop(eng, n=128):
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter(); gpu = 0.0; pre = 0.0; argmaxes = []
    for _ in range(n):
        cur = eng.get_argmax(); argmaxes.append(cur)
        a = time.perf_counter(); eng.pre_step(cur); b = time.perf_counter(); pre += (b - a) * 1e6
        st.record(); eng.graph.replay(); en.record(); torch.cuda.synchronize()
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu,
                pre_us=pre / n, tokens=n, sample_tokens=argmaxes[:8] + argmaxes[-4:])

def run_eager_loop(eng, n=128):
    st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter(); gpu = 0.0; pre = 0.0
    for _ in range(n):
        cur = eng.get_argmax()
        a = time.perf_counter(); eng.pre_step(cur); b = time.perf_counter(); pre += (b - a) * 1e6
        st.record(); eng._forward_ops(); en.record(); torch.cuda.synchronize()
        gpu += st.elapsed_time(en)
    wall = time.perf_counter() - t0
    return dict(wall_s=wall, wall_tok_s=n / wall, gpu_ms_per_tok=gpu / n, gpu_tok_s=1000.0 * n / gpu,
                pre_us=pre / n, tokens=n)

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', choices=['v125', 'v121'], required=True)
    ap.add_argument('--ctxs', default='128,2048,8192')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--kv-dtype', default='fp32')
    ap.add_argument('--gen', type=int, default=128)
    args = ap.parse_args()
    ck = V125 if args.ckpt == 'v125' else V121
    tok = load_qwen4_tokenizer(next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir()))
    ids_all = tok.encode(TEXT, add_special_tokens=False)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); eng = Qwen4Engine(ck, verbose=False, kv_dtype=args.kv_dtype); load_s = time.time() - t0
    eng.reset_state(); g = eng.capture_graph(); graph_obj_id = id(g); capture_calls = 1
    eng.reset_state()
    print('loaded', args.ckpt, round(load_s, 2), 's', flush=True)
    rows = []
    for ctx in [int(x) for x in args.ctxs.split(',')]:
        eng.reset_state()
        t0 = time.perf_counter(); eng.prefill_chunked(ids_all[:ctx], chunk_size=256); pre_s = time.perf_counter() - t0
        pos0 = int(eng.pos.item()); kv0 = int(eng.kv_len.item())
        snap0 = snapshot(eng)
        for _ in range(8):
            cur = int(eng.get_argmax()); eng.run_token(cur, use_graph=True, sync=True)
        g_res = run_graph_loop(eng, n=args.gen)
        pos_after = int(eng.pos.item()); kv_after = int(eng.kv_len.item())
        restore(eng, snap0); cur = int(eng.get_argmax())
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        lg_g = eng.logits.detach().clone(); arg_g = int(eng.get_argmax())
        restore(eng, snap0); eng.pre_step(cur); eng._forward_ops(); torch.cuda.synchronize()
        lg_e = eng.logits.detach().clone(); arg_e = int(eng.get_argmax())
        gve_max, gve_rel, gve_cos = cmp_logits(lg_g, lg_e)
        restore(eng, snap0)
        for _ in range(8):
            cur = int(eng.get_argmax()); eng.run_token(cur, use_graph=False, sync=True)
        e_res = run_eager_loop(eng, n=args.gen)
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        rec = dict(kind='step1_bench126', ckpt=args.ckpt, kv_dtype=args.kv_dtype, ctx=ctx,
                   load_s=round(load_s, 2), prefill_s=round(pre_s, 4),
                   peak_vram_gib=round(peak_alloc, 4), peak_reserved_gib=round(peak_res, 4),
                   graph_vs_eager_logit_maxdiff=gve_max, graph_vs_eager_logit_rel=gve_rel,
                   graph_vs_eager_logit_cos=gve_cos, graph_vs_eager_argmax_match=bool(arg_g == arg_e),
                   graph_same_object=bool(id(eng.graph) == graph_obj_id), graph_capture_calls=capture_calls,
                   pos_after_prefill=pos0, pos_after_graph=pos_after, kv_len_after_graph=kv_after,
                   dynamic_pos_ok=bool(pos_after == pos0 + 8 + args.gen),
                   dynamic_kv_ok=bool(kv_after == pos_after),
                   graph={k: (round(v, 5) if isinstance(v, float) else v) for k, v in g_res.items()},
                   eager={k: (round(v, 5) if isinstance(v, float) else v) for k, v in e_res.items()})
        rows.append(rec); print(json.dumps(rec, sort_keys=True), flush=True)
        del snap0, lg_g, lg_e; gc.collect(); torch.cuda.empty_cache()
    with open(args.out, 'a') as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('STEP1_BENCH_DONE', args.ckpt, flush=True)

if __name__ == '__main__':
    main()
