"""exp133 Step 2B: --vision-cpu-offload VRAM free + 128K fit + 3-image QA + latency delta."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt133/scripts')]
import torch
from common133 import (V127, MTP, VISION, IMGS, RES, PYDEPS, qa_check, append)
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.qwen4_vision import load_processor, processor_apply_chat_template
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_offload133.jsonl'


@torch.no_grad()
def main():
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps()
    md = resolve_model_dir(V127)
    tok = load_qwen4_tokenizer(md)
    proc = load_processor(md)
    meta = json.load(open(IMGS / 'meta.json'))
    base_vis = {}
    p132 = ROOT / 'exp_opt/exp_opt132/results/step2_mm_qa132.jsonl'
    if p132.exists():
        for l in open(p132):
            if l.strip():
                r = json.loads(l)
                if r.get('kind') == 'step2_mm132' and r.get('ckpt') == 'v127':
                    base_vis[r['image']] = float(r['visual_encode_ms'])
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    eng = Qwen4Engine(str(V127), max_ctx=131072, kv_dtype='int4', verbose=False,
                      model_dir=str(md), vision_path=str(VISION))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    enc = eng.load_vision(cpu_offload=True)
    base_vram_no_mtp = torch.cuda.memory_allocated() / 2**30
    base_res_no_mtp = torch.cuda.memory_reserved() / 2**30
    mtp = Qwen4MTP(eng, MTP, max_ctx=131072, kv_mode=3, verbose=False)
    sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
    sess.prewarm()
    sess.ver.release_backup_buffers()
    torch.cuda.empty_cache()
    base_vram = torch.cuda.memory_allocated() / 2**30
    base_res = torch.cuda.memory_reserved() / 2**30
    load_s = time.time() - t0
    append(OUT, dict(kind='offload_setup133', load_s=round(load_s, 2), max_ctx=131072,
                     kv_dtype='int4', offload=bool(getattr(enc, 'cpu_offload', False)),
                     base_vram_no_mtp_gib=round(base_vram_no_mtp, 4), base_vram_gib=round(base_vram, 4), base_reserved_gib=round(base_res, 4)))
    rows = []
    for key in ('ocr_code', 'bar_chart', 'shape_grid'):
        m = meta[key]
        from PIL import Image
        im = Image.open(IMGS / m['file']).convert('RGB')
        out = processor_apply_chat_template(
            proc, [{'role': 'user', 'content': [{'type': 'image', 'image': im},
                                               {'type': 'text', 'text': m['prompt']}]}],
            add_generation_prompt=True, reasoning_effort='off')
        ids = [int(x) for x in out['input_ids'][0].tolist()]
        mm_t = out['mm_token_type_ids'][0].to(torch.long)
        pv = out['pixel_values'].cuda(); grid = out['image_grid_thw'].cuda()
        mm = dict(pixel_values=pv, image_grid_thw=grid, mm_token_type_ids=mm_t)
        eng.reset_state(); mtp.reset_state(); sess.pending = None
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t1 = time.perf_counter()
        sess.prefill_cached(ids, chunk_size=64, cache=None, sync=True, sample=False, mm=mm)
        pre_ms = (time.perf_counter() - t1) * 1000.0
        peak_after_pre_a = torch.cuda.max_memory_allocated() / 2**30
        peak_after_pre_r = torch.cuda.max_memory_reserved() / 2**30
        cur_after_pre_a = torch.cuda.memory_allocated() / 2**30
        st = dict(enc.last_stats)
        out_toks = []
        while len(out_toks) < 48:
            em, _rec = sess.step()
            out_toks.extend([int(x) for x in em])
        if getattr(sess.ver, 'release_backup_buffers', None):
            sess.ver.release_backup_buffers()
            torch.cuda.empty_cache()
        ans = tok.decode(out_toks[:48], skip_special_tokens=True)
        qa = qa_check(key, ans, meta)
        peak_a = torch.cuda.max_memory_allocated() / 2**30
        peak_r = torch.cuda.max_memory_reserved() / 2**30
        peak_after_gen_a = peak_a; peak_after_gen_r = peak_r
        after_a = torch.cuda.memory_allocated() / 2**30
        after_r = torch.cuda.memory_reserved() / 2**30
        stage_ms = st.get('load_ms', 0.0) + st.get('encode_ms', 0.0) + st.get('free_ms', 0.0)
        base_ms = base_vis.get(key)
        delta = stage_ms - base_ms if base_ms is not None else None
        rec = dict(kind='offload_case133', ckpt='v127', image=key, ctx=131072,
                   qa_pass=bool(qa), qa_answer=ans[:220],
                   prefill_ms=round(pre_ms, 2),
                   peak_after_prefill_alloc_gib=round(peak_after_pre_a, 4),
                   peak_after_prefill_reserved_gib=round(peak_after_pre_r, 4),
                   cur_after_prefill_alloc_gib=round(cur_after_pre_a, 4),
                   peak_after_gen_alloc_gib=round(peak_after_gen_a, 4),
                   peak_after_gen_reserved_gib=round(peak_after_gen_r, 4),
                   offload_load_ms=st.get('load_ms'), offload_encode_ms=st.get('encode_ms'),
                   offload_free_ms=st.get('free_ms'),
                   offload_stage_ms=round(stage_ms, 3),
                   baseline_visual_encode_ms=base_ms,
                   latency_delta_ms=round(delta, 3) if delta is not None else None,
                   freed_gib=st.get('freed_gib'),
                   alloc_during_gib=st.get('alloc_during_gib'),
                   alloc_after_gib=st.get('alloc_after_gib'),
                   peak_alloc_gib=round(peak_a, 4), peak_reserved_gib=round(peak_r, 4),
                   after_alloc_gib=round(after_a, 4), after_reserved_gib=round(after_r, 4),
                   budget_gib=15.0,
                   pass_all=bool(qa and peak_a <= 15.0 and peak_r <= 15.0 and
                                 (st.get('freed_gib') or 0.0) >= 0.75))
        append(OUT, rec); rows.append(rec)
        print(f'[offload133] {key} qa={qa} freed={rec["freed_gib"]} GiB peak={peak_a:.3f}/{peak_r:.3f} '
              f'stage={stage_ms:.1f}ms base={base_ms} delta={rec["latency_delta_ms"]}ms', flush=True)
    summary = dict(kind='offload_summary133', n_cases=len(rows),
                   qa_pass=int(sum(1 for r in rows if r['qa_pass'])),
                   min_freed_gib=min(r['freed_gib'] for r in rows),
                   max_freed_gib=max(r['freed_gib'] for r in rows),
                   mean_latency_delta_ms=round(sum(r['latency_delta_ms'] for r in rows) / max(1, len(rows)), 3),
                   max_peak_alloc_gib=max(r['peak_alloc_gib'] for r in rows),
                   max_peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                   ctx=131072, budget_gib=15.0,
                   pass_all=bool(len(rows) == 3 and all(r['pass_all'] for r in rows) and
                                 min(r['freed_gib'] for r in rows) >= 0.75 and
                                 max(r['peak_reserved_gib'] for r in rows) <= 15.0))
    append(OUT, summary)
    del sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
