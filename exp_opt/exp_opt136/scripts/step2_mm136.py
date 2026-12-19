"""exp136 Step 2: multimodal 3-image QA regression on v127 & v128 through the
pure-BF16 prefill path (shared vision checkpoint, INT4 KV, K=0 native decode)."""
from __future__ import annotations
import os, sys, json, time, gc, re
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt136/scripts'), str(ROOT/'exp_opt/exp_opt132/scripts')]
import torch
from PIL import Image
from common136 import RES, V127, V128, VISION, append
from common132 import IMGS
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_vision import load_processor, processor_apply_chat_template
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_mm136.jsonl'
CKPTS = {'v127': V127, 'v128': V128}


def qa_check(key, text, meta):
    low = text.lower()
    if key == 'ocr_code':
        return bool('WELQ-9070XT-v132' in text and
                    any(k.lower() in low for k in meta[key]['bug_keywords']))
    if key == 'bar_chart':
        return bool(re.search(r'\bD\s*=\s*64\b', text) or ('D=64' in text))
    return bool('yellow' in low and 'star' in low)


@torch.no_grad()
def main():
    if OUT.exists(): OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    proc = load_processor(md)
    meta = json.load(open(IMGS / 'meta.json'))
    for name, ck in CKPTS.items():
        torch.cuda.empty_cache(); gc.collect(); torch.cuda.reset_peak_memory_stats()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='int4', verbose=False,
                          model_dir=str(md), vision_path=str(VISION))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        enc = eng.load_vision()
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
            feats = enc.encode_raw(pv, grid).to(torch.float32).contiguous()
            eng.reset_state(); torch.cuda.synchronize(); t0 = time.perf_counter()
            eng.prefill_multimodal(ids, chunk_size=256, image_grid_thw=grid,
                                   mm_token_type_ids=mm_t, image_features=feats)
            torch.cuda.synchronize()
            pre_ms = (time.perf_counter() - t0) * 1000.0
            out_toks = []; cur = int(eng.get_argmax())
            for _ in range(64):
                out_toks.append(cur)
                eng.run_token(cur, use_graph=True, sync=True)
                cur = int(eng.get_argmax())
            ans = tok.decode(out_toks, skip_special_tokens=True)
            qa = qa_check(key, ans, meta)
            peak = torch.cuda.max_memory_reserved() / 2**30
            rec = dict(kind='mm136', ckpt=name, image=key, prompt_tokens=len(ids),
                       image_tokens=int(mm_t.sum().item()),
                       prefill_ms=round(pre_ms, 2), qa_answer=ans[:240],
                       qa_pass=bool(qa), peak_reserved_gib=round(peak, 4),
                       budget_gib=15.2,
                       pass_all=bool(qa and peak <= 15.2))
            rows.append(rec); append(OUT, rec)
            print(f'[mm136] {name} {key} pre={pre_ms:.0f}ms QA={qa} peak={peak:.3f} ans={ans[:70]!r}', flush=True)
        summ = dict(kind='mm_summary136', ckpt=name, n_images=len(rows),
                    qa_pass=int(sum(1 for r in rows if r['qa_pass'])),
                    peak_reserved_gib=max(r['peak_reserved_gib'] for r in rows),
                    pass_all=bool(all(r['pass_all'] for r in rows) and len(rows) == 3 and
                                  all(r['qa_pass'] for r in rows)))
        append(OUT, summ)
        print('[mm136] summary', summ, flush=True)
        del eng; gc.collect(); torch.cuda.empty_cache()
    rows = [json.loads(l) for l in open(OUT) if l.strip()]
    print('MM136 DONE all_pass', all(r['pass_all'] for r in rows if r.get('kind') == 'mm_summary136'), flush=True)


if __name__ == '__main__':
    main()
