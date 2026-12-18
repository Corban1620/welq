"""exp129 Step 1a: zero-leakage MTP calibration data + Hessian capture.

Picks deterministic cal_bal_qwen4 windows (reused zero-leakage calibration set; manifest
SHA re-asserted), runs v128 packed trunk prefill once to export the pre-collapse HC stream
stacks, then captures dense + per-expert Hessians of the MTP block with the FP32-weight
reference (BF16 checkpoint weights). Saves Hessians to exp129 work for quantization.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt129/scripts'), str(ROOT/'exp_opt/exp_opt128/scripts')]
import numpy as np, torch
from mtp_ref129 import MTPRef, HIDDEN, HC, EPS
from common128 import CAL_BAL, MANIFEST127, verify_reused_cal_bal
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir

RES = ROOT/'exp_opt/exp_opt129/results'; WORK = ROOT/'exp_opt/exp_opt129/work'
WORK.mkdir(parents=True, exist_ok=True)

# deterministic selection: 4 windows from each bucket, truncated to <=1536 tokens,
# total ~ 16 * ~1400 = ~22k tokens (dense causal <= 2050 positions).
N_PER_BUCKET = 4
MAX_TOK = 1536


def pick_windows():
    d = torch.load(str(CAL_BAL), map_location='cpu', weights_only=False)
    windows = d['windows']; buckets = d['buckets'].tolist()
    sel = []
    for b in range(4):
        idxs = [i for i, bb in enumerate(buckets) if int(bb) == b]
        # deterministic: shortest first then index (same ordering as exp127 batches)
        idxs = sorted(idxs, key=lambda i: (len(windows[i]), i))
        for i in idxs[:N_PER_BUCKET]:
            ids = [int(x) for x in windows[i]][:MAX_TOK]
            sel.append(dict(bucket=b, window_index=int(i), ids=ids, sha256=hashlib.sha256(
                np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()))
    return sel


@torch.no_grad()
def gather_hidden(sel, out_path):
    model_dir = resolve_model_dir(None)
    ck = ROOT/'exp_opt/exp_opt128/work/welq_qwen4_35b_12gb_v128'
    eng = Qwen4Engine(str(ck), max_ctx=4096, kv_dtype='bf16', verbose=False, model_dir=str(model_dir))
    eng.capture_h_stack = True
    saved = []
    t0 = time.time()
    for wi, item in enumerate(sel):
        ids = item['ids']
        eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256)
        h = eng.last_h_stack.detach().cpu().contiguous()  # [L,8192] bf16
        assert h.shape == (len(ids), 8192)
        saved.append(h)
        print(f'[cal129] hidden {wi+1}/{len(sel)} bucket {item["bucket"]} L {len(ids)} wall {time.time()-t0:.1f}s', flush=True)
    # save as one torch file (bf16 ~ 350MB) in work
    torch.save({'hidden': saved, 'windows': sel}, str(out_path))
    del eng; gc.collect(); torch.cuda.empty_cache()
    return saved


@torch.no_grad()
def capture_hessians(sel, hidden, out_path):
    dev = 'cuda:0'
    ref = MTPRef(dtype=torch.float32, device=dev, with_embed=True, with_lm_head=False)
    cap = dict(
        attn_mixed=torch.zeros((2048, 2048), dtype=torch.float32, device=dev),
        attn_o=torch.zeros((4096, 4096), dtype=torch.float32, device=dev),
        mlp_mixed=torch.zeros((2048, 2048), dtype=torch.float32, device=dev),
        shared_down=torch.zeros((512, 512), dtype=torch.float32, device=dev),
        H_ex=torch.zeros((256, 2048, 2048), dtype=torch.float32, device=dev),
        H_exd=torch.zeros((256, 512, 512), dtype=torch.float32, device=dev),
        counts=np.zeros(256, dtype=np.int64),
    )
    ntok = 0; t0 = time.time()
    for wi, item in enumerate(sel):
        ids = item['ids']; L = len(ids)
        # MTP rows p=0..L-2 use trunk h[p] and next token ids[p+1]
        hs = hidden[wi][:-1].to(device=dev, dtype=torch.float32)
        next_ids = torch.tensor(ids[1:], dtype=torch.long, device=dev)
        # reference forward in chunks for memory? L<=1535 dense scores [16,L,L] ~ 16*1535^2*4=150MB okay
        ref.forward(hs, input_ids=next_ids, pos_start=0, past_kv=None, capture=cap)
        ntok += L - 1
        print(f'[cal129] capture {wi+1}/{len(sel)} L {L-1} tokens {ntok} wall {time.time()-t0:.1f}s', flush=True)
        del hs, next_ids; gc.collect(); torch.cuda.empty_cache()
    # convert experts to mean fp16 + layer_in mean fp32, counts
    cnt_t = torch.from_numpy(cap['counts'].astype(np.float32)).to(dev)
    Hgu = torch.empty((256, 2048, 2048), dtype=torch.float16, device=dev)
    Hdn = torch.empty((256, 512, 512), dtype=torch.float16, device=dev)
    for e0 in range(0, 256, 16):
        e1 = min(256, e0 + 16)
        c = cnt_t[e0:e1].clamp_min(1.0)[:, None, None]
        h = (cap['H_ex'][e0:e1] / c).to(torch.float16)
        z = torch.from_numpy(cap['counts'][e0:e1] == 0).to(dev)
        h[z] = 0; Hgu[e0:e1] = h
        hd = (cap['H_exd'][e0:e1] / c).to(torch.float16)
        hd[z] = 0; Hdn[e0:e1] = hd
    dense = {k: (cap[k] / float(ntok)).cpu().float() for k in ('attn_mixed', 'attn_o', 'mlp_mixed', 'shared_down')}
    out = dict(kind='mtp_cal129', n_tokens=int(ntok), n_windows=len(sel),
               cal_source='cal_bal_qwen4', manifest_sha256=verify_reused_cal_bal()['manifest_sha256'],
               dense=dense, Hgu=Hgu.cpu(), Hdn=Hdn.cpu(),
               counts=torch.from_numpy(cap['counts'].astype(np.int64)),
               windows=[dict(bucket=w['bucket'], window_index=w['window_index'], length=len(w['ids']),
                             sha256=w['sha256']) for w in sel])
    torch.save(out, str(out_path))
    print('[cal129] saved hessians', out_path, 'bytes', Path(out_path).stat().st_size, flush=True)


def main():
    sel = pick_windows()
    print('[cal129] selected windows', [(w['bucket'], w['window_index'], len(w['ids'])) for w in sel], flush=True)
    hp = WORK/'mtp_cal_hidden129.pt'; cp = WORK/'mtp_cal_hess129.pt'
    if not hp.exists():
        hidden = gather_hidden(sel, hp)
    else:
        d = torch.load(str(hp), map_location='cpu', weights_only=False)
        hidden = d['hidden']; sel = d['windows']
    capture_hessians(sel, hidden, cp)


if __name__ == '__main__':
    main()
