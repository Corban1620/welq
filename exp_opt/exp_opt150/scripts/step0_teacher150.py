"""exp150 Step 1: cache exact BF16 Muse-Glimmer teacher logprobs on frozen eval suite
(57 convs / 32,281 assistant tokens) + WikiText-2 32x2048 slice (65,504 scored tokens)
and capture final-hidden H_head on 16 calibration windows (4 per bucket, 32,768 tokens).

Streams all 52 BF16 layers once layer-major. Saves fp16 log-softmax memmaps under
work/teacher_logprobs and work/H_head150.pt. Zero-pickle, read-only teacher pass.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import numpy as np
import torch
import common150 as C
from welq.models.muse_glimmer import (MuseConfig, MuseConfig, MuseHFStore, load_bf16_layer,
    layer_forward, rms_norm_weightless, final_norm, logits_from_hidden,
    EMBED_KEY, NORM_KEY, HEAD_KEY, NORM_KEYS)


@torch.no_grad()
def main():
    t_all = time.time()
    out = C.RES / 'step0_teacher150.jsonl'
    if out.exists(): out.unlink()
    sens_out = C.RES / 'step0_sens150.jsonl'
    if sens_out.exists(): sens_out.unlink()
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None and (snap / 'model.safetensors.index.json').exists()
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    ev_man = json.load(open(C.EVAL / 'manifest150.json'))
    ev_sha = C.sha256_file(C.EVAL / 'eval_muse_11domain.jsonl')
    wt_sha = C.sha256_file(C.EVAL / 'wt2_slice.npz')
    assert ev_sha == ev_man['eval_sha256'] and wt_sha == ev_man['wt2_sha256']
    convs = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    wt = np.load(C.EVAL / 'wt2_slice.npz')['tokens']
    assert wt.shape == (32, 2048)
    cal = np.load(C.CAL_NPZ)['tokens']
    assert cal.shape == (4, 48, 2048)
    C.TEACHER.mkdir(parents=True, exist_ok=True)
    # job sequences: eval convs, wt2 windows, cal 16 (first 4/window bucket)
    jobs = []
    for ci, c in enumerate(convs):
        jobs.append(dict(kind='eval', idx=ci, id=c['id'], domain=c['domain'],
                         ids=[int(x) for x in c['ids']],
                         tpos=[int(x) for x in c['tpos']]))
    for wi in range(32):
        jobs.append(dict(kind='wt2', idx=wi, ids=[int(x) for x in wt[wi].tolist()]))
    cal_sel = [(b, w) for b in range(4) for w in range(4)]
    for bi, (b, w) in enumerate(cal_sel):
        jobs.append(dict(kind='cal', idx=bi, bucket=b, window=w,
                         ids=[int(x) for x in cal[b, w].tolist()]))
    # disjoint tail-polish train/val windows (on-policy idx 35/37; seg 512/256)
    for bi, b in enumerate(range(4)):
        w = 35; seq = [int(x) for x in cal[b, w, :512].tolist()]
        jobs.append(dict(kind='tail_tr', idx=bi, bucket=b, window=w, ids=seq))
    for bi, b in enumerate(range(4)):
        w = 37; seq = [int(x) for x in cal[b, w, :256].tolist()]
        jobs.append(dict(kind='tail_va', idx=bi, bucket=b, window=w, ids=seq))
    print(f'[teacher150] jobs eval={len(convs)} wt2=32 cal={len(cal_sel)} tail=8', flush=True)
    st = MuseHFStore(snap, device=dev)
    emb = st.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    hidden = []
    for j in jobs:
        ids = torch.tensor(j['ids'], dtype=torch.long, device=dev)
        x = torch.nn.functional.embedding(ids, emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps)
        hidden.append(x.cpu())
        del ids, x
    del emb
    gc.collect(); torch.cuda.empty_cache()
    t0 = time.time()
    for L in range(cfg.n_layers):
        tl = time.time()
        w = load_bf16_layer(st, L, device=dev, dtype=None)
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        accH = dict(x1=torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
                    o_in=torch.zeros(4096, 4096, dtype=torch.float32, device=dev),
                    x2=torch.zeros(6656, 6656, dtype=torch.float32, device=dev),
                    d_in=torch.zeros(19968, 19968, dtype=torch.float32, device=dev))
        for ji, j in enumerate(jobs):
            x = hidden[ji].to(dev)
            pos = torch.arange(x.shape[0], device=dev, dtype=torch.long)
            y = layer_forward(x, w, cfg, L, pos, accum=(accH if j['kind'] == 'cal' else None))
            hidden[ji] = y.cpu()
            del x, y, pos
        # per-matrix BF16 teacher-cal sensitivity (exp138-style) + true-MSE energy terms
        HKEY = {'q': 'x1', 'k': 'x1', 'v': 'x1', 'agate': 'x1', 'o': 'o_in',
                'mgate': 'x2', 'mup': 'x2', 'mdown': 'd_in'}
        for name in ('q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown'):
            Wf = w[name].float()
            H = accH[HKEY[name]]
            tmp = torch.mm(Wf, H)
            S = float((tmp * Wf).sum().item())
            trH = float(torch.trace(H).item())
            w2mean = float(Wf.square().mean().item())
            C.append(sens_out, dict(kind='sens150', layer=L, matrix=name,
                                    M=int(Wf.shape[0]), N=int(Wf.shape[1]),
                                    params=int(Wf.shape[0] * Wf.shape[1]),
                                    layer_type=cfg.layer_types[L],
                                    sensitivity=S, traceH=trH, mean_W2=w2mean,
                                    true_mse_energy=w2mean * trH,
                                    traceW2=float(Wf.square().sum().item())))
            del Wf, H, tmp
        del accH, w
        gc.collect(); torch.cuda.empty_cache()
        if (L + 1) % 4 == 0 or L == cfg.n_layers - 1:
            print(f'[teacher150] layer {L+1}/52 wall {time.time()-t0:.1f}s (L {time.time()-tl:.1f}s) '
                  f'vram {torch.cuda.memory_allocated()/2**30:.2f}G', flush=True)
    C.append(sens_out, dict(kind='sens_summary150', layers=cfg.n_layers,
                            windows=16, tokens=16 * 2048,
                            cal_source='cal_sc_muse first 4 windows/bucket',
                            matrices=416, device='cuda:0'))
    fw = st.tensor(NORM_KEY, device=dev, dtype=torch.bfloat16)
    # final normalized hidden per job
    final_h = []
    for ji in range(len(jobs)):
        x = hidden[ji].to(dev)
        final_h.append(final_norm(x, fw, cfg).cpu())
        del x
    del hidden
    gc.collect(); torch.cuda.empty_cache()
    # H_head covariance on cal windows
    Hhead = torch.zeros((cfg.hidden, cfg.hidden), dtype=torch.float32, device=dev)
    ncal = 0
    for j, fh in zip(jobs, final_h):
        if j['kind'] != 'cal':
            continue
        h = fh.to(dev, dtype=torch.float32)
        Hhead.addmm_(h.t(), h)
        ncal += int(h.shape[0])
        del h
    Hhead.div_(float(ncal))
    assert ncal == 16 * 2048
    torch.save(dict(kind='H_head150', H=Hhead.cpu(), tokens=ncal,
                    windows=[[int(b), int(w)] for b, w in cal_sel],
                    windows_sha256=hashlib.sha256(cal[:4, :4].tobytes()).hexdigest(),
                    source='cal_sc_muse first 4 windows per bucket through BF16 52L + final_norm',
                    sha256_placeholder=None), str(C.WORK / 'H_head150.pt'))
    del Hhead, fw
    torch.cuda.empty_cache()
    torch.save({'kind': 'teacher_final_hidden150', 'final_h': final_h,
                'jobs': [{k: v for k, v in j.items() if k != 'ids'} for j in jobs]},
               str(C.WORK / 'teacher_final_hidden.pt'))
    hw = st.tensor(HEAD_KEY, device=dev, dtype=torch.bfloat16)
    del st
    # allocate memmaps
    eval_rows = sum(len(j['tpos']) for j in jobs if j['kind'] == 'eval')
    wt_rows = 32 * 2047
    assert eval_rows == 32281 and wt_rows == 65504
    eval_path = C.TEACHER / 'eval_logprobs.npy'
    wt_path = C.TEACHER / 'wt2_logprobs.npy'
    tail_tr_rows = 4 * 511; tail_va_rows = 4 * 255
    tail_tr_path = C.TEACHER / 'tail_train_logprobs.npy'
    tail_va_path = C.TEACHER / 'tail_val_logprobs.npy'
    ep = np.lib.format.open_memmap(str(eval_path), mode='w+', dtype=np.float16, shape=(eval_rows, cfg.vocab))
    wp = np.lib.format.open_memmap(str(wt_path), mode='w+', dtype=np.float16, shape=(wt_rows, cfg.vocab))
    ttp = np.lib.format.open_memmap(str(tail_tr_path), mode='w+', dtype=np.float16, shape=(tail_tr_rows, cfg.vocab))
    tvp = np.lib.format.open_memmap(str(tail_va_path), mode='w+', dtype=np.float16, shape=(tail_va_rows, cfg.vocab))
    eval_offsets = []; wt_offsets = []; tail_tr_offsets = []; tail_va_offsets = []
    row_e = 0; row_w = 0; row_tt = 0; row_tv = 0
    t1 = time.time()
    for ji, (j, fh) in enumerate(zip(jobs, final_h)):
        if j['kind'] == 'eval':
            tpos = j['tpos']; nt = len(tpos)
            idx_cpu = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
            xsel = fh.index_select(0, idx_cpu).to(dev).contiguous()
            CH = 128
            for a in range(0, nt, CH):
                b = min(nt, a + CH)
                lg = logits_from_hidden(xsel[a:b], hw, cfg, out_dtype=torch.float32)
                lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
                ep[row_e + a:row_e + b] = lp.cpu().numpy()
                del lg, lp
            eval_offsets.append(dict(idx=int(j['idx']), id=j['id'], domain=j['domain'],
                                     offset=int(row_e), n_tokens=int(nt)))
            row_e += nt
            del xsel
        elif j['kind'] == 'wt2':
            x = fh.to(dev)
            T = x.shape[0]
            CH = 128
            for a in range(0, T - 1, CH):
                b = min(T - 1, a + CH)
                lg = logits_from_hidden(x[a:b], hw, cfg, out_dtype=torch.float32)
                lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
                wp[row_w + a:row_w + b] = lp.cpu().numpy()
                del lg, lp
            wt_offsets.append(dict(window=int(j['idx']), offset=int(row_w), n_tokens=2047))
            row_w += 2047
            del x
        elif j['kind'] == 'tail_tr':
            x = fh.to(dev); T = x.shape[0]
            lg = logits_from_hidden(x[:T - 1], hw, cfg, out_dtype=torch.float32)
            lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
            ttp[row_tt:row_tt + T - 1] = lp.cpu().numpy()
            tail_tr_offsets.append(dict(bucket=int(j['bucket']), window=int(j['window']),
                                        offset=int(row_tt), n_tokens=int(T - 1)))
            row_tt += T - 1
            del x, lg, lp
        elif j['kind'] == 'tail_va':
            x = fh.to(dev); T = x.shape[0]
            lg = logits_from_hidden(x[:T - 1], hw, cfg, out_dtype=torch.float32)
            lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
            tvp[row_tv:row_tv + T - 1] = lp.cpu().numpy()
            tail_va_offsets.append(dict(bucket=int(j['bucket']), window=int(j['window']),
                                        offset=int(row_tv), n_tokens=int(T - 1)))
            row_tv += T - 1
            del x, lg, lp
        final_h[ji] = None
        gc.collect(); torch.cuda.empty_cache()
        print(f'[teacher150] scored job {ji+1}/{len(jobs)} kind={j["kind"]} '
              f'eval_rows={row_e} wt_rows={row_w} tail={row_tt}+{row_tv} wall {time.time()-t1:.1f}s', flush=True)
    assert row_e == eval_rows and row_w == wt_rows and row_tt == tail_tr_rows and row_tv == tail_va_rows
    ep.flush(); wp.flush(); ttp.flush(); tvp.flush()
    del ep, wp, ttp, tvp, hw
    gc.collect(); torch.cuda.empty_cache()
    man = dict(kind='teacher_cache150', dtype='float16', vocab=cfg.vocab,
               eval_file='eval_logprobs.npy', eval_shape=[eval_rows, cfg.vocab],
               eval_sha256=C.sha256_file(eval_path), eval_offsets=eval_offsets,
               wt2_file='wt2_logprobs.npy', wt2_shape=[wt_rows, cfg.vocab],
               wt2_sha256=C.sha256_file(wt_path), wt2_offsets=wt_offsets,
               wt2_total_rows=int(wt_rows), wt2_per_window_rows=2047,
               H_head_file='H_head150.pt', H_head_sha256=C.sha256_file(C.WORK / 'H_head150.pt'),
               H_head_tokens=int(ncal), H_head_windows=[[int(b), int(w)] for b, w in cal_sel],
               tail_train_file='tail_train_logprobs.npy', tail_train_shape=[tail_tr_rows, cfg.vocab],
               tail_train_sha256=C.sha256_file(tail_tr_path), tail_train_offsets=tail_tr_offsets,
               tail_val_file='tail_val_logprobs.npy', tail_val_shape=[tail_va_rows, cfg.vocab],
               tail_val_sha256=C.sha256_file(tail_va_path), tail_val_offsets=tail_va_offsets,
               tail_train_windows_per_bucket=35, tail_val_windows_per_bucket=37,
               eval_suite_sha256=ev_sha, wt2_slice_sha256=wt_sha,
               cal_sc_sha256=C.sha256_file(C.CAL_NPZ),
               bf16_snapshot=str(snap),
               storage='disk work/teacher_logprobs (deleted after exp150 evaluation)',
               raw_bytes=int((eval_rows + wt_rows) * cfg.vocab * 2),
               status='PASS')
    (C.TEACHER / 'CACHE_MANIFEST.json').write_text(json.dumps(man, indent=1, sort_keys=True))
    rec = dict(kind='teacher_cache150', eval_rows=int(eval_rows), wt2_rows=int(wt_rows),
               vocab=int(cfg.vocab), dtype='float16', same_bf16_teacher=True,
               raw_bytes=int((eval_rows + wt_rows + tail_tr_rows + tail_va_rows) * cfg.vocab * 2),
               tail_train_rows=int(tail_tr_rows), tail_val_rows=int(tail_va_rows),
               H_head_tokens=int(ncal), eval_sha256=man['eval_sha256'],
               wt2_sha256=man['wt2_sha256'], H_head_sha256=man['H_head_sha256'],
               cache_manifest_sha256=C.sha256_file(C.TEACHER / 'CACHE_MANIFEST.json'),
               bf16_snapshot=str(snap), wall_s=round(time.time() - t0, 1),
               total_wall_s=round(time.time() - t_all, 1), status='PASS')
    C.append(out, rec)
    print('TEACHER150 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
