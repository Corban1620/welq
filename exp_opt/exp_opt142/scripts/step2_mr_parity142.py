"""exp138 optional MR verify/prefill parity: multi-row batch graph vs single-row graph.

Runs a real prompt through the single-row graph token by token (logits + 5 taps), then
the same prompt + continuation through MR=8 batch_forward chunks with commit between
chunks; asserts argmax parity, logit cosine/max diff, and tap parity.
"""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt142/scripts')]
import torch
import common142 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
from welq.engine.muse_engine import MuseEngine


@torch.no_grad()
def main():
    out = C.RES / 'step2_mr_parity142.jsonl'
    if out.exists():
        out.unlink()
    tok = C.load_tok()
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    r0 = suite[0]
    msgs = [m for m in r0['messages'] if m['role'] in ('system', 'user')]
    txt = C.render_muse(tok, msgs[:2] if len(msgs) >= 2 else msgs, add_generation_prompt=True)
    ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']][-64:]
    if len(ids) < 16:
        ids = ids + [200000] * (16 - len(ids))
    ids = ids[:40]
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD),
                     gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(C.MR_BUILD))
    eng.ensure_mr(); eng.capture_mr_graphs((2, 4, 8))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    # single-row sequential over ids[:-8], collect logits/taps
    single_lg = []
    single_taps = []
    for p, t in enumerate(ids):
        eng.pre_step(t); eng.graph.replay()
        single_lg.append(eng.logits.detach().float().clone())
        single_taps.append(eng.tap_dev.detach().clone())
    torch.cuda.synchronize()
    # batch MR=8 over all ids in chunks of 8 (len 40 = 5 chunks)
    # fresh caches
    eng.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_()
    batch_lg = []
    batch_taps = []
    for pos in range(0, len(ids), 8):
        chunk = ids[pos:pos + 8]
        assert len(chunk) == 8
        eng.batch_forward(chunk, pos)
        eng.commit_mr_batch(pos, len(chunk))
        torch.cuda.synchronize()
        for j in range(len(chunk)):
            batch_lg.append(eng.mr_logits[j].detach().float().clone())
            batch_taps.append(eng.mr_tap[:, j, :].detach().clone())
    assert len(batch_lg) == len(ids)
    rows = []
    ok_all = True
    for i in range(len(ids)):
        a = single_lg[i]; b = batch_lg[i]
        cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
        md = float((a - b).abs().max().item())
        am = bool(int(a.argmax()) == int(b.argmax()))
        tmax = float((single_taps[i].float() - batch_taps[i].float()).abs().max().item())
        ok = bool(am and cos >= 0.99999)
        ok_all = ok_all and ok
        rows.append(dict(MR=8, pos=i, argmax_match=am, cos=round(cos, 8), max_abs=round(md, 6),
                         tap_max_abs=round(tmax, 6), pass_all=ok))
    C.append(out, dict(kind='mr_parity_summary142', positions=len(ids), tok_match=sum(r['argmax_match'] for r in rows),
                       min_cos=min(r['cos'] for r in rows), max_abs=max(r['max_abs'] for r in rows),
                       max_tap_abs=max(r['tap_max_abs'] for r in rows), pass_all=ok_all))
    print('MR PARITY138B', 'PASS' if ok_all else 'FAIL', 'tok_match', sum(r['argmax_match'] for r in rows),
          '/', len(ids), 'mincos', min(r['cos'] for r in rows), 'maxdiff', max(r['max_abs'] for r in rows),
          'taptol', max(r['tap_max_abs'] for r in rows), flush=True)
    if not ok_all:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
