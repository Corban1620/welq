"""exp144: BF16 teacher logprobs on the deterministic 8x512 Stage-3 calibration segments
(drawn from cal_sc, strictly disjoint from eval and tail subsets)."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import common144 as C


@torch.no_grad()
def main():
    out = C.RES / 'step0_cal_teacher144.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time(); dev = 'cuda:0'
    snap = C.find_snap()
    cal_path = C.CAL / 'cal_sc_qwen3.npz'
    cal = np.load(cal_path)['tokens']
    # same selection as scale_tune.select_cal_windows(cal, 8) with first 512 tokens each
    nb, nw, wl = cal.shape
    per = [8 // nb + (1 if b < 8 % nb else 0) for b in range(nb)]
    segs = []
    for b in range(nb):
        for w in range(min(per[b], nw)):
            segs.append([int(x) for x in cal[b, w, :512].tolist()])
    assert len(segs) == 8 and all(len(x) == 512 for x in segs)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(str(snap), torch_dtype=torch.bfloat16,
                                                 attn_implementation='sdpa', device_map='cuda:0')
    model.eval()
    rows = []
    for si, ids in enumerate(segs):
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        logits = model(input_ids=inp, use_cache=False).logits[0]  # [512,V]
        # target positions 1..511 use logits at 0..510
        sel = logits[:511].float()
        lps = []
        for a in range(0, 511, 128):
            b = min(511, a + 128)
            lp = torch.log_softmax(sel[a:b], dim=-1).to(torch.float16).cpu()
            lps.append(lp)
            del lp
        lp = torch.cat(lps, dim=0)
        rows.append(lp)
        del inp, logits, sel, lps
        gc.collect(); torch.cuda.empty_cache()
        print(f'[cal_teacher144] segment {si+1}/8 shape {tuple(lp.shape)} wall {time.time()-t0:.1f}s', flush=True)
    LP = torch.cat(rows, dim=0)  # [8*511, 151936] fp16
    path = C.TEACHER / 'cal_logprobs.npy'
    np.save(str(path), LP.numpy())
    meta = dict(kind='cal_teacher144', n_segments=8, seg_len=512, n_rows=int(LP.shape[0]),
                vocab=int(LP.shape[1]), dtype='float16', raw_bytes=int(LP.numel()*2),
                cal_sc_path=str(cal_path), cal_sc_sha256=C.sha256_file(cal_path),
                tokenizer_sha256=json.load(open(C.EVAL / 'manifest144.json'))['tokenizer_sha256'],
                selection='select_cal_windows(cal,8), first 512 tokens per segment, target positions 1..511',
                logprobs_sha256=C.sha256_file(path),
                teacher='Qwen/Qwen3-4B-Instruct-2507 BF16', wall_s=round(time.time() - t0, 1))
    (C.TEACHER / 'cal_meta.json').write_text(json.dumps(meta, indent=2, sort_keys=True))
    C.append(out, meta)
    print('CAL_TEACHER144 DONE', json.dumps(meta, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
