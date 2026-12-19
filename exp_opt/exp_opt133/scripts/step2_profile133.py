"""exp133 Step 2A profile: stage breakdown of cold vs warmed image TTFT on v127."""
from __future__ import annotations
import os, sys, json, time, gc, base64, io
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt133/scripts')]
import torch
from PIL import Image
from common133 import V127, VISION, IMGS, RES, append
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_vision import (load_processor, decode_image_ref,
                                      processor_apply_chat_template, processor_expand)
from welq.eval.qwen4_chat import load_qwen4_tokenizer, _load_encoder
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_profile133.jsonl'


@torch.no_grad()
def main():
    if OUT.exists():
        OUT.unlink()
    _ensure_tokenizer_deps()
    md = resolve_model_dir(V127)
    tok = load_qwen4_tokenizer(md)
    enc, _ign = _load_encoder(tok)
    proc = load_processor(md)
    meta = json.load(open(IMGS / 'meta.json'))
    m = meta['ocr_code']
    raw_bytes = (IMGS / m['file']).read_bytes()
    uri = 'data:image/png;base64,' + base64.b64encode(raw_bytes).decode()
    msg = [{'role': 'user', 'content': [{'type': 'text', 'text': m['prompt']},
                                        {'type': 'image_url', 'image_url': {'url': uri}}]}]
    # base64/PIL decode timing
    t0 = time.perf_counter()
    for _ in range(10):
        im = decode_image_ref(uri)
    decode_ms = (time.perf_counter() - t0) * 1000.0 / 10
    # server encoder base ids + processor_expand timing
    segs = enc.encode(msg, None, add_generation_prompt=True, reasoning_effort='off')
    base_ids = [int(x) for x in enc.to_tokens(segs)]
    t0 = time.perf_counter()
    for _ in range(5):
        ex = processor_expand(proc, base_ids, [im])
    proc_ms = (time.perf_counter() - t0) * 1000.0 / 5
    ids = ex['ids']; mm_t = ex['mm_token_type_ids'].to(torch.long)
    pv = ex['pixel_values'].cuda(); grid = ex['image_grid_thw'].cuda()
    # engine load WITHOUT image warmup (mimics exp132 server before warmup)
    eng = Qwen4Engine(str(V127), max_ctx=8192, kv_dtype='int4', verbose=False,
                      model_dir=str(md), vision_path=str(VISION))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    vis = eng.load_vision(cpu_offload=False)
    # cold vs warm visual encode
    torch.cuda.synchronize(); t0 = time.perf_counter()
    feats = vis.encode_images(pv, grid); torch.cuda.synchronize()
    vis_cold_ms = (time.perf_counter() - t0) * 1000.0
    torch.cuda.synchronize(); t0 = time.perf_counter()
    feats = vis.encode_images(pv, grid); torch.cuda.synchronize()
    vis_warm_ms = (time.perf_counter() - t0) * 1000.0
    feats_f = feats.to(torch.float32).contiguous()
    # cold vs warm image prefill (prepare + prefill_chunked)
    def run_prefill():
        eng.reset_state()
        t = time.perf_counter()
        eng.prepare_multimodal(ids, pixel_values=pv, image_grid_thw=grid,
                               mm_token_type_ids=mm_t, image_features=feats_f)
        eng.prefill_chunked(ids, chunk_size=256, resume=False)
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000.0
    pre_cold_ms = run_prefill()
    pre_warm_ms = run_prefill()
    cold_est = decode_ms + proc_ms + vis_cold_ms + pre_cold_ms
    warm_est = decode_ms + proc_ms + vis_warm_ms + pre_warm_ms
    rec = dict(kind='profile133', image='ocr_code', ckpt='v127',
               base64_pil_decode_ms=round(decode_ms, 3),
               processor_expand_ms=round(proc_ms, 3),
               vision_encode_cold_ms=round(vis_cold_ms, 3),
               vision_encode_warm_ms=round(vis_warm_ms, 3),
               image_prefill_cold_ms=round(pre_cold_ms, 3),
               image_prefill_warm_ms=round(pre_warm_ms, 3),
               cold_total_est_ms=round(cold_est, 3),
               warm_total_est_ms=round(warm_est, 3),
               exp132_worst_ttft_ms=2949.44,
               cold_start_saved_ms=round(cold_est - warm_est, 3),
               pass_all=bool(cold_est > warm_est and vis_cold_ms > vis_warm_ms))
    append(OUT, rec)
    print(json.dumps(rec, sort_keys=True), flush=True)
    del eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
