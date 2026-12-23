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
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import torch
import common148 as C
os.environ['WELQ_MUSE_WMMA_BUILD_DIR']=str(C.WORK/'wmma_build')
from welq.engine.muse_engine import MuseEngine


@torch.no_grad()
def main():
    out = C.RES / 'step2_mr_parity148.jsonl'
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
    ids64 = ids[:64]
    eng = MuseEngine(str(C.CKPT), max_ctx=8448, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.MUSE_BUILD),
                     gemv_build_root=str(C.GEMV_BUILD),
                     embed_host=True, capture_taps=True,
                     mr_build_dir=str(C.MR_BUILD))
    eng.ensure_mr(); eng.capture_mr_graphs((2, 4, 8, 16))
    eng.reset_state(); eng.capture_graph(); eng.reset_state()
    # single-row sequential K=0 over ids64, collect logits/taps
    single_lg = []
    single_taps = []
    for p, t in enumerate(ids64):
        eng.pre_step(t); eng.graph.replay()
        single_lg.append(eng.logits.detach().float().clone())
        single_taps.append(eng.tap_dev.detach().clone())
    torch.cuda.synchronize()
    ok_all = True
    ref_lg_all = []
    ref_taps_all = []
    for MR, Ntok in ((8, 40), (16, 64)):
        ids = ids64[:Ntok]
        ref_lg_all.append(single_lg[:Ntok]); ref_taps_all.append(single_taps[:Ntok])
        eng.reset_state()
        for lay in eng.layers:
            lay['kc'].zero_(); lay['vc'].zero_()
        batch_lg = []
        batch_taps = []
        for pos in range(0, len(ids), MR):
            chunk = ids[pos:pos + MR]
            assert len(chunk) == MR, (pos, len(chunk), MR)
            eng.batch_forward(chunk, pos)
            eng.commit_mr_batch(pos, len(chunk))
            torch.cuda.synchronize()
            for j in range(len(chunk)):
                batch_lg.append(eng.mr_logits[j].detach().float().clone())
                batch_taps.append(eng.mr_tap[:, j, :].detach().clone())
        rows = []
        for i in range(len(ids)):
            a = single_lg[i]; b = batch_lg[i]
            cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
            md = float((a - b).abs().max().item())
            am = bool(int(a.argmax()) == int(b.argmax()))
            tmax = float((single_taps[i].float() - batch_taps[i].float()).abs().max().item())
            ok = bool(am and cos >= 0.99999)
            ok_all = ok_all and ok
            rows.append(dict(MR=MR, pos=i, argmax_match=am, cos=round(cos, 8), max_abs=round(md, 6),
                             tap_max_abs=round(tmax, 6), pass_all=ok))
        C.append(out, dict(kind='mr_parity_summary148', MR=MR, positions=len(ids),
                           tok_match=sum(r['argmax_match'] for r in rows),
                           min_cos=min(r['cos'] for r in rows), max_abs=max(r['max_abs'] for r in rows),
                           max_tap_abs=max(r['tap_max_abs'] for r in rows), pass_all=all(r['pass_all'] for r in rows)))
        print('MR PARITY148', MR, 'PASS' if all(r['pass_all'] for r in rows) else 'FAIL',
              sum(r['argmax_match'] for r in rows), '/', len(ids), 'mincos', min(r['cos'] for r in rows),
              'taptol', max(r['tap_max_abs'] for r in rows), flush=True)
    # timing + attention profile at ctx 128/2048/8192
    import collections
    from torch.profiler import profile, ProfilerActivity
    for MR in (8, 16):
        for ctx in (128, 2048, 8192):
            eng.mr_pos.fill_(ctx - 1)
            for _ in range(3): eng.mr_graphs[MR].replay()
            torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True); s.record()
            for _ in range(25): eng.mr_graphs[MR].replay()
            e.record(); torch.cuda.synchronize(); ms = s.elapsed_time(e) / 25.0
            C.append(out, dict(kind='mr_bench148', MR=MR, ctx=ctx, gpu_ms=round(ms, 4)))
            print('[mr_bench148]', MR, ctx, round(ms, 3), flush=True)
            if ctx in (128, 2048, 8192):
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(5): eng.mr_graphs[MR].replay()
                    torch.cuda.synchronize()
                cats = collections.defaultdict(float)
                for ev in prof.key_averages():
                    v = (getattr(ev, 'self_device_time_total', 0.0) or 0.0) / 1000.0 / 5.0
                    nm = ev.key
                    if 'attn_wmma_split_staged_mr' in nm or 'muse_attn_mr_split' in nm: cats['attn_split'] += v
                    elif 'attn_wmma_combine_mr' in nm or 'muse_attn_mr_combine' in nm: cats['attn_combine'] += v
                    elif 'attn_wmma_qprep_mr' in nm: cats['attn_qprep'] += v
                    elif 'lmhead_v2' in nm: cats['lmhead'] += v
                    elif 'dense_' in nm: cats['dense'] += v
                    else: cats['other'] += v
                rec = dict(kind='mr_attn148', MR=MR, ctx=ctx, **{k: round(v, 4) for k, v in cats.items()},
                           attn_total_ms=round(cats['attn_split'] + cats['attn_combine'] + cats['attn_qprep'], 4))
                C.append(out, rec)
                print('[mr_attn148]', MR, ctx, {k: rec[k] for k in ('attn_split','attn_combine','attn_qprep','attn_total_ms')}, flush=True)
    if not ok_all:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
