"""exp131 Step 2: native INT4 KV cache correctness tests on v128.

1) exact prefill-vs-token-decode INT4 cache bytes and logits on a short prompt.
2) ctx=2048 prefill + first-decode logits cosine vs bf16 and 32-token greedy match.
3) 15K-ish smoke-prompt first-decode logit cosine vs bf16 (diagnostic real distribution).
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt131/scripts')]
import torch
from common131 import V127, V128, RES
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_int4_parity131.jsonl'


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def cmp(a, b):
    a = a.detach().float().reshape(-1); b = b.detach().float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0))
    d = a - b
    return dict(cos=round(cos, 7), rel_l2=round(float(d.norm() / (b.norm() + 1e-30)), 6),
                max_abs=round(float(d.abs().max()), 5))


@torch.no_grad()
def cache_parity(md):
    tok = load_qwen4_tokenizer(md)
    text = ("The history of computing spans mechanical calculators, punched cards, vacuum tubes, "
            "transistors, integrated circuits, and modern GPUs. ")
    ids = [int(x) for x in tok.encode(text * 3, add_special_tokens=False)]
    assert len(ids) > 48, len(ids)
    def run(seq):
        eng = Qwen4Engine(str(V128), max_ctx=256, kv_dtype='int4', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        if seq == 'prefill':
            eng.prefill_chunked(ids, chunk_size=256)
        else:
            for tid in ids:
                eng.run_token(tid, use_graph=True, sync=True)
        lay = [l for l in eng.layers if l['type'] == 'qsa'][0]
        caches = {k: lay[k][:len(ids)].clone().cpu() for k in ('kcache', 'vcache', 'kscale', 'vscale')}
        log = eng.logits.clone().float().cpu()
        del eng; gc.collect(); torch.cuda.empty_cache()
        return caches, log
    ca, la = run('prefill'); cb, lb = run('decode')
    cache_eq = True; maxdiff = 0; nib_max = 0; nib_diff = 0; nib_total = 0
    for k in ('kcache', 'vcache'):
        a = ca[k]; b = cb[k]
        d = (a.to(torch.int32) - b.to(torch.int32)).abs()
        maxdiff = max(maxdiff, int(d.max().item()))
        # unpack nibbles and compare signed values
        def unpack(x):
            lo = (x & 0x0F).to(torch.int8); lo = torch.where(lo >= 8, lo - 16, lo)
            hi = ((x >> 4) & 0x0F).to(torch.int8); hi = torch.where(hi >= 8, hi - 16, hi)
            return torch.stack((lo, hi), dim=-1).reshape(-1)
        ua, ub = unpack(a), unpack(b)
        nd = int((ua != ub).sum().item()); nib_diff += nd; nib_total += ua.numel()
        nib_max = max(nib_max, int((ua.to(torch.int32) - ub.to(torch.int32)).abs().max().item()))
    scale_maxdiff = 0.0
    for k in ('kscale', 'vscale'):
        d = (ca[k].to(torch.float32) - cb[k].to(torch.float32)).abs()
        scale_maxdiff = max(scale_maxdiff, float(d.max().item()))
        if int((d > 0).sum().item()) > 0:
            cache_eq = False
    cm = cmp(la, lb)
    rec = dict(kind='step2_int4_parity131', test='prefill_vs_decode_cache', ckpt='v128',
               tokens=len(ids), cache_bytes_equal=bool(maxdiff == 0 and cache_eq),
               cache_maxdiff=maxdiff, cache_nibble_maxdiff=nib_max,
               cache_nibble_diff=nib_diff, cache_nibble_total=nib_total,
               cache_scale_maxdiff=scale_maxdiff,
               cache_nibble_match_pct=round(100.0 * (1.0 - nib_diff / max(1, nib_total)), 6),
               logit_cos=cm['cos'], logit_rel_l2=cm['rel_l2'], logit_max_abs=cm['max_abs'],
               pass_all=bool(nib_max <= 1 and scale_maxdiff <= 0.0005 and nib_diff / max(1, nib_total) < 1e-4))
    append(rec)


@torch.no_grad()
def kv_compare(md, ckpt_name, ck, ctx=2048):
    tok = load_qwen4_tokenizer(md)
    text = ("The history of computing spans mechanical calculators, punched cards, vacuum tubes, "
            "transistors, integrated circuits, and modern GPUs. ") * 200
    ids = [int(x) for x in tok.encode(text, add_special_tokens=False)]
    assert len(ids) >= ctx
    ids = ids[:ctx]
    def run(kv):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        eng = Qwen4Engine(str(ck), max_ctx=ctx + 128, kv_dtype=kv, verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        t0 = time.perf_counter()
        eng.prefill_chunked(ids, chunk_size=256)
        torch.cuda.synchronize()
        pre_s = time.perf_counter() - t0
        lpre = eng.logits.clone().float().cpu()
        seq = []
        cur = int(eng.get_argmax())
        first_log = None
        # first decode step logits: consume first token, replay graph, record logits
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
        first_log = eng.logits.clone().float().cpu()
        seq.append(cur)
        cur = int(eng.get_argmax())
        for _ in range(31):
            seq.append(cur)
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            cur = int(eng.get_argmax())
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30
        del eng; gc.collect(); torch.cuda.empty_cache()
        return lpre, first_log, seq, pre_s, peak_alloc, peak_res
    lpre_bf, lf_bf, seq_bf, pre_bf, pa_bf, pr_bf = run('bf16')
    lpre_i4, lf_i4, seq_i4, pre_i4, pa_i4, pr_i4 = run('int4')
    cm_pre = cmp(lpre_i4, lpre_bf)
    cm_first = cmp(lf_i4, lf_bf)
    match = sum(int(a == b) for a, b in zip(seq_i4, seq_bf))
    rec = dict(kind='step2_int4_parity131', test='ctx_prefill_first_decode_vs_bf16',
               ckpt=ckpt_name, ctx=ctx, prompt_tokens=len(ids),
               prefill_logit=cm_pre, first_decode_logit=cm_first,
               greedy_match=match, greedy_total=32,
               prefill_s_bf16=round(pre_bf, 3), prefill_s_int4=round(pre_i4, 3),
               peak_alloc_gib=round(pa_i4, 4), peak_reserved_gib=round(pr_i4, 4),
               pass_cos_pre=bool(cm_pre['cos'] >= 0.998),
               pass_cos_first=bool(cm_first['cos'] >= 0.998),
               pass_greedy=bool(match == 32),
               pass_all=bool(cm_pre['cos'] >= 0.998 and cm_first['cos'] >= 0.998 and match == 32))
    append(rec)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--mode', default='cache,kv')
    args = ap.parse_args()
    OUT = Path(args.out); OUT.parent.mkdir(parents=True, exist_ok=True)
    _ensure_tokenizer_deps(); md = resolve_model_dir(None)
    modes = args.mode.split(',')
    if 'cache' in modes:
        cache_parity(md)
    if 'kv' in modes:
        kv_compare(md, 'v128', V128, ctx=2048)


if __name__ == '__main__':
    main()
