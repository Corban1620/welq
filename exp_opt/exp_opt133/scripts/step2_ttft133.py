"""exp133 Step 2A: warmed image_url SSE TTFT across all 3 diagnostic images (v127+Vision+MTP+INT4)."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt133/scripts'))
from common133 import (RES, WORK, IMGS, VISION, V127, MTP, ServerHandle, append, qa_check,
                       image_data_uri)
OUT = RES / 'step2_server_ttft133.jsonl'


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=18951)
    args = ap.parse_args()
    if OUT.exists():
        OUT.unlink()
    meta = json.load(open(IMGS / 'meta.json'))
    # before numbers from exp132 server results (SSE rows)
    before = {}
    p132 = ROOT / 'exp_opt/exp_opt132/results/step3_mm132.jsonl'
    if p132.exists():
        for l in open(p132):
            if not l.strip():
                continue
            r = json.loads(l)
            if r.get('kind') == 'step3_server_mm132' and r.get('stream'):
                before[r['image']] = r.get('ttft_ms')
    srv = ServerHandle(args.port, ['--vision', '--vision-path', str(VISION)],
                       log_name='step2_ttft133_server.log')
    try:
        h0 = srv.health0
        append(OUT, dict(kind='ttft_startup133', ready_s=round(srv.ready_s, 3),
                         vision_enabled=bool(h0.get('vision_enabled')),
                         vision_loaded=bool(h0.get('vision_loaded')),
                         vision_warmup_ms=h0.get('vision_warmup_ms'),
                         vram_gib=h0.get('vram_gib'), vram_reserved_gib=h0.get('vram_reserved_gib')))
        rows = []
        for key in ('ocr_code', 'bar_chart', 'shape_grid'):
            m = meta[key]
            uri = image_data_uri(IMGS / m['file'])
            body = dict(model='qwen4-35b-welq',
                        messages=[{'role': 'user', 'content': [
                            {'type': 'text', 'text': m['prompt']},
                            {'type': 'image_url', 'image_url': {'url': uri}}]}],
                        reasoning_effort='off', temperature=0.0, max_tokens=64, stream=True)
            res = srv.post_sse(body)
            qa = qa_check(key, res['content'], meta)
            rec = dict(kind='ttft_case133', image=key, stream=True,
                       before_ttft_ms=before.get(key),
                       after_ttft_ms=res.get('ttft_ms'),
                       total_s=round(res.get('total_s', 0.0), 4),
                       chunks=res.get('chunks'), status=res.get('status'),
                       done=res.get('done'), content=res['content'][:300], qa_pass=bool(qa),
                       pass_all=bool(res.get('status') == 200 and qa and res.get('done') and
                                     res.get('ttft_ms') is not None and res['ttft_ms'] <= 950.0))
            append(OUT, rec); rows.append(rec)
            print(f'[ttft133] {key} before={rec["before_ttft_ms"]} after={rec["after_ttft_ms"]}ms '
                  f'qa={qa} content={res["content"][:70]!r}', flush=True)
        h1 = srv.health()
        summary = dict(kind='ttft_summary133', n_cases=len(rows),
                       n_pass=int(sum(1 for r in rows if r['pass_all'])),
                       after_ttft_min_ms=min(r['after_ttft_ms'] for r in rows),
                       after_ttft_max_ms=max(r['after_ttft_ms'] for r in rows),
                       qa_pass=int(sum(1 for r in rows if r['qa_pass'])),
                       vram_gib=h1.get('vram_gib'), vram_reserved_gib=h1.get('vram_reserved_gib'),
                       budget_ms=950.0,
                       pass_all=bool(all(r['pass_all'] for r in rows) and
                                     max(r['after_ttft_ms'] for r in rows) <= 950.0))
        append(OUT, summary)
    finally:
        srv.stop()


if __name__ == '__main__':
    main()
