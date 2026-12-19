"""exp132 Step 2: 3-image multimodal QA + MTP parity/speed on BOTH v127 & v128."""
from __future__ import annotations
import os, sys, json, time, gc, re, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch
from PIL import Image
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt132/scripts')]
from common132 import V127, V128, MTP, VISION, IMGS, RES, load_tok
from welq.engine.qwen4_engine import Qwen4Engine
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.qwen4_vision import load_processor, processor_apply_chat_template

OUT = RES / 'step2_mm_qa132.jsonl'


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def qa_check(key, text, meta):
    low = text.lower()
    if key == 'ocr_code':
        ok = ('WELQ-9070XT-v132' in text and
              any(k.lower() in low for k in meta[key]['bug_keywords']))
    elif key == 'bar_chart':
        ok = bool(re.search(r'\bD\s*=\s*64\b', text)) or ('D=64' in text)
    else:
        ok = ('yellow' in low and 'star' in low)
    return bool(ok)


@torch.no_grad()
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--max-new', type=int, default=48)
    ap.add_argument('--warm', type=int, default=16)
    ap.add_argument('--timed', type=int, default=64)
    args = ap.parse_args()
    OUT = Path(args.out); OUT.parent.mkdir(parents=True, exist_ok=True)
    tok, md = load_tok(); proc = load_processor(md)
    meta = json.load(open(IMGS / 'meta.json'))
    ckpts = {'v127': V127, 'v128': V128}
    for name in args.ckpts.split(','):
        ck = ckpts[name]
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='int4', verbose=False,
                          model_dir=str(md), vision_path=str(VISION))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        eng.load_vision()
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=3, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        sess.prewarm()
        load_s = time.time() - t0
        print(f'[mm132] {name} loaded {load_s:.1f}s', flush=True)
        enc = eng.vision
        rows = []
        for key in ('ocr_code', 'bar_chart', 'shape_grid'):
            im = Image.open(IMGS / meta[key]['file']).convert('RGB')
            out = processor_apply_chat_template(
                proc, [{'role': 'user', 'content': [{'type': 'image', 'image': im},
                                                   {'type': 'text', 'text': meta[key]['prompt']}]}],
                add_generation_prompt=True, reasoning_effort='off')
            ids = [int(x) for x in out['input_ids'][0].tolist()]
            mm_t = out['mm_token_type_ids'][0].to(torch.long)
            pv = out['pixel_values'].cuda(); grid = out['image_grid_thw'].cuda()
            # exact visual encode timing (warmed median of 5)
            for _ in range(2):
                feats = enc.encode_raw(pv, grid)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(5):
                feats = enc.encode_raw(pv, grid)
            torch.cuda.synchronize()
            vis_ms = (time.perf_counter() - t0) / 5 * 1000.0
            feats_f = feats.to(torch.float32).contiguous()
            mm = dict(pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_t,
                      image_features=feats_f)
            # ---- K=2 MTP greedy path ----
            eng.reset_state()
            torch.cuda.synchronize(); t1 = time.perf_counter()
            sess.prefill_cached(ids, chunk_size=256, cache=None, sync=True, sample=False, mm=mm)
            prefill_k2_ms = (time.perf_counter() - t1) * 1000.0
            out2 = []
            while len(out2) < args.max_new:
                em, _rec = sess.step()
                out2.extend([int(x) for x in em])
            out2 = out2[:args.max_new]
            ans2 = tok.decode(out2, skip_special_tokens=True)
            qa2 = qa_check(key, ans2, meta)
            # heated K=2 decode
            got = 0
            while got < args.warm:
                em, _ = sess.step(); got += len(em)
            got = 0; s1 = len(sess.stats); tw = time.perf_counter()
            while got < args.timed:
                em, _ = sess.step(); got += len(em)
            k2_wall = time.perf_counter() - tw
            sts = sess.stats[s1:]
            k2_tok_s = got / k2_wall
            tau = got / max(1, len(sts))
            accp = 100.0 * sum(s['accepted_drafts'] for s in sts) / max(1, len(sts) * 2)
            # ---- K=0 greedy path ----
            eng.reset_state()
            torch.cuda.synchronize(); t1 = time.perf_counter()
            eng.prefill_multimodal(ids, chunk_size=256, image_grid_thw=grid,
                                   mm_token_type_ids=mm_t, image_features=feats_f)
            torch.cuda.synchronize()
            prefill_k0_ms = (time.perf_counter() - t1) * 1000.0
            out0 = []; cur = int(eng.get_argmax())
            for _ in range(args.max_new):
                out0.append(cur)
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            ans0 = tok.decode(out0, skip_special_tokens=True)
            qa0 = qa_check(key, ans0, meta)
            match = sum(int(a == b) for a, b in zip(out0, out2))
            exact = bool(match == args.max_new and out0 == out2)
            # heated K=0 decode
            for _ in range(args.warm):
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            tk = time.perf_counter()
            for _ in range(args.timed):
                eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
                cur = int(eng.get_argmax())
            k0_wall = time.perf_counter() - tk
            k0_tok_s = args.timed / k0_wall
            peak_a = torch.cuda.max_memory_allocated() / 2**30
            peak_r = torch.cuda.max_memory_reserved() / 2**30
            rec = dict(kind='step2_mm132', ckpt=name, image=key,
                       prompt_tokens=len(ids), image_tokens=int(mm_t.sum().item()),
                       visual_encode_ms=round(vis_ms, 2),
                       prefill_ms_k2=round(prefill_k2_ms, 2),
                       prefill_ms_k0=round(prefill_k0_ms, 2),
                       k2_tok_s=round(k2_tok_s, 2), k0_tok_s=round(k0_tok_s, 2),
                       mtp_tau=round(tau, 3), mtp_acceptance_pct=round(accp, 2),
                       match_tokens=match, total_tokens=args.max_new,
                       exact_k0_k2=exact, qa_answer=ans2[:240], qa_pass=qa2,
                       qa_pass_k0=qa0,
                       peak_alloc_gib=round(peak_a, 4), peak_reserved_gib=round(peak_r, 4),
                       budget_gib=15.2,
                       pass_all=bool(exact and qa2 and qa0 and peak_a <= 15.2 and peak_r <= 15.2))
            rows.append(rec); append(rec)
            print(f'[mm132] {name} {key} vis={vis_ms:.0f}ms pre={prefill_k2_ms:.0f}ms '
                  f'K0={k0_tok_s:.1f} K2={k2_tok_s:.1f} match={match}/{args.max_new} QA={qa2} '
                  f'ans={ans2[:70]!r}', flush=True)
        append(dict(kind='step2_mm_summary132', ckpt=name, n_images=len(rows),
                    qa_pass=int(sum(1 for r in rows if r['qa_pass'])),
                    exact_pass=int(sum(1 for r in rows if r['exact_k0_k2'])),
                    min_k2_tok_s=min(r['k2_tok_s'] for r in rows),
                    min_k0_tok_s=min(r['k0_tok_s'] for r in rows),
                    peak_alloc_gib=max(r['peak_alloc_gib'] for r in rows),
                    peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                    pass_all=bool(all(r['pass_all'] for r in rows))))
        del sess, mtp, eng
        gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
