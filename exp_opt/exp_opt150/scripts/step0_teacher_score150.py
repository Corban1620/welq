"""exp150 Step 1b: score cached final hidden states into BF16 teacher logprob memmaps
(resumes after layer/sensitivity pass; uses work/teacher_final_hidden.pt + H_head150.pt)."""
from __future__ import annotations
import os, sys, json, time, math, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.models.muse_glimmer import MuseConfig, MuseHFStore, logits_from_hidden, HEAD_KEY

@torch.no_grad()
def main():
    t0 = time.time(); out = C.RES / 'step0_teacher150.jsonl'
    if out.exists(): out.unlink()
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    ev_man = json.load(open(C.EVAL / 'manifest150.json'))
    ev_sha = C.sha256_file(C.EVAL / 'eval_muse_11domain.jsonl')
    wt_sha = C.sha256_file(C.EVAL / 'wt2_slice.npz')
    assert ev_sha == ev_man['eval_sha256'] and wt_sha == ev_man['wt2_sha256']
    d = torch.load(str(C.WORK / 'teacher_final_hidden.pt'), map_location='cpu', weights_only=False)
    final_h = d['final_h']; jobs = d['jobs']
    assert len(final_h) == len(jobs) == 113
    assert (C.WORK / 'H_head150.pt').exists()
    assert sum(1 for l in open(C.RES / 'step0_sens150.jsonl') if l.strip()) == 417
    C.TEACHER.mkdir(parents=True, exist_ok=True)
    eval_rows = sum(len(j['tpos']) for j in jobs if j['kind'] == 'eval')
    wt_rows = 32 * 2047; tail_tr_rows = 4 * 511; tail_va_rows = 4 * 255
    assert eval_rows == 32281 and wt_rows == 65504
    eval_path = C.TEACHER / 'eval_logprobs.npy'; wt_path = C.TEACHER / 'wt2_logprobs.npy'
    tail_tr_path = C.TEACHER / 'tail_train_logprobs.npy'; tail_va_path = C.TEACHER / 'tail_val_logprobs.npy'
    ep = np.lib.format.open_memmap(str(eval_path), mode='w+', dtype=np.float16, shape=(eval_rows, cfg.vocab))
    wp = np.lib.format.open_memmap(str(wt_path), mode='w+', dtype=np.float16, shape=(wt_rows, cfg.vocab))
    ttp = np.lib.format.open_memmap(str(tail_tr_path), mode='w+', dtype=np.float16, shape=(tail_tr_rows, cfg.vocab))
    tvp = np.lib.format.open_memmap(str(tail_va_path), mode='w+', dtype=np.float16, shape=(tail_va_rows, cfg.vocab))
    eval_offsets = []; wt_offsets = []; tail_tr_offsets = []; tail_va_offsets = []
    row_e = row_w = row_tt = row_tv = 0
    st = MuseHFStore(snap, device=dev)
    hw = st.tensor(HEAD_KEY, device=dev, dtype=torch.bfloat16); del st
    t1 = time.time()
    for ji, j in enumerate(jobs):
        fh = final_h[ji]; final_h[ji] = None
        if j['kind'] == 'eval':
            tpos = j['tpos']; nt = len(tpos)
            idx_cpu = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
            xsel = fh.index_select(0, idx_cpu).to(dev).contiguous()
            CH = 128
            for a in range(0, nt, CH):
                b = min(nt, a + CH)
                lg = logits_from_hidden(xsel[a:b], hw, cfg, out_dtype=torch.float32)
                lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
                ep[row_e + a:row_e + b] = lp.cpu().numpy(); del lg, lp
            eval_offsets.append(dict(idx=int(j['idx']), id=j['id'], domain=j['domain'],
                                     offset=int(row_e), n_tokens=int(nt)))
            row_e += nt; del xsel
        elif j['kind'] == 'wt2':
            x = fh.to(dev); T = x.shape[0]; CH = 128
            for a in range(0, T - 1, CH):
                b = min(T - 1, a + CH)
                lg = logits_from_hidden(x[a:b], hw, cfg, out_dtype=torch.float32)
                lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
                wp[row_w + a:row_w + b] = lp.cpu().numpy(); del lg, lp
            wt_offsets.append(dict(window=int(j['idx']), offset=int(row_w), n_tokens=2047))
            row_w += 2047; del x
        elif j['kind'] == 'tail_tr':
            x = fh.to(dev); T = x.shape[0]
            lg = logits_from_hidden(x[:T - 1], hw, cfg, out_dtype=torch.float32)
            lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
            ttp[row_tt:row_tt + T - 1] = lp.cpu().numpy()
            tail_tr_offsets.append(dict(bucket=int(j['bucket']), window=int(j['window']),
                                        offset=int(row_tt), n_tokens=int(T - 1)))
            row_tt += T - 1; del x, lg, lp
        elif j['kind'] == 'tail_va':
            x = fh.to(dev); T = x.shape[0]
            lg = logits_from_hidden(x[:T - 1], hw, cfg, out_dtype=torch.float32)
            lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
            tvp[row_tv:row_tv + T - 1] = lp.cpu().numpy()
            tail_va_offsets.append(dict(bucket=int(j['bucket']), window=int(j['window']),
                                        offset=int(row_tv), n_tokens=int(T - 1)))
            row_tv += T - 1; del x, lg, lp
        del fh
        gc.collect(); torch.cuda.empty_cache()
        if (ji + 1) % 8 == 0 or ji == len(jobs) - 1:
            print(f'[teacher_score150] job {ji+1}/{len(jobs)} kind={j["kind"]} rows={row_e}+{row_w}+{row_tt}+{row_tv} wall {time.time()-t1:.1f}s', flush=True)
    assert row_e == eval_rows and row_w == wt_rows and row_tt == tail_tr_rows and row_tv == tail_va_rows
    ep.flush(); wp.flush(); ttp.flush(); tvp.flush()
    del ep, wp, ttp, tvp, hw, final_h
    gc.collect(); torch.cuda.empty_cache()
    man = dict(kind='teacher_cache150', dtype='float16', vocab=cfg.vocab,
               eval_file='eval_logprobs.npy', eval_shape=[eval_rows, cfg.vocab],
               eval_sha256=C.sha256_file(eval_path), eval_offsets=eval_offsets,
               wt2_file='wt2_logprobs.npy', wt2_shape=[wt_rows, cfg.vocab],
               wt2_sha256=C.sha256_file(wt_path), wt2_offsets=wt_offsets,
               wt2_total_rows=int(wt_rows), wt2_per_window_rows=2047,
               H_head_file='H_head150.pt', H_head_sha256=C.sha256_file(C.WORK / 'H_head150.pt'),
               H_head_tokens=16 * 2048, H_head_windows=[[b, w] for b in range(4) for w in range(4)],
               tail_train_file='tail_train_logprobs.npy', tail_train_shape=[tail_tr_rows, cfg.vocab],
               tail_train_sha256=C.sha256_file(tail_tr_path), tail_train_offsets=tail_tr_offsets,
               tail_val_file='tail_val_logprobs.npy', tail_val_shape=[tail_va_rows, cfg.vocab],
               tail_val_sha256=C.sha256_file(tail_va_path), tail_val_offsets=tail_va_offsets,
               tail_train_windows_per_bucket=35, tail_val_windows_per_bucket=37,
               eval_suite_sha256=ev_sha, wt2_slice_sha256=wt_sha,
               cal_sc_sha256=C.sha256_file(C.CAL_NPZ), bf16_snapshot=str(snap),
               storage='disk work/teacher_logprobs (deleted after exp150 evaluation)',
               raw_bytes=int((eval_rows + wt_rows + tail_tr_rows + tail_va_rows) * cfg.vocab * 2),
               status='PASS')
    (C.TEACHER / 'CACHE_MANIFEST.json').write_text(json.dumps(man, indent=1, sort_keys=True))
    rec = dict(kind='teacher_cache150', eval_rows=int(eval_rows), wt2_rows=int(wt_rows),
               vocab=int(cfg.vocab), dtype='float16', same_bf16_teacher=True,
               tail_train_rows=int(tail_tr_rows), tail_val_rows=int(tail_va_rows),
               raw_bytes=int((eval_rows + wt_rows + tail_tr_rows + tail_va_rows) * cfg.vocab * 2),
               H_head_tokens=int(16 * 2048), eval_sha256=man['eval_sha256'],
               wt2_sha256=man['wt2_sha256'], H_head_sha256=man['H_head_sha256'],
               cache_manifest_sha256=C.sha256_file(C.TEACHER / 'CACHE_MANIFEST.json'),
               bf16_snapshot=str(snap), wall_s=round(time.time() - t0, 1),
               total_wall_s=round(time.time() - t0, 1), status='PASS',
               layer_pass_wall_s=234.8)
    C.append(out, rec)
    print('TEACHER150 SCORE DONE', json.dumps(rec, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
