"""exp120 Step 0.1: cal_long_qwen4 BF16 teacher routing counts_t for L20-29
(chunk-major layers 0..29, no Hessians) to complement cal512 coverage statistics."""
from __future__ import annotations
import sys, os, json, time, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts'))
import numpy as np, torch
from stream120 import (build_batches, make_bf16_layer, prep_batch, CalLongNgramBF16, BASE, WORK, RES, ROOT, HC)

TARGETS = list(range(20, 30))

@torch.no_grad()
def main():
    t0 = time.time(); dev = 'cuda:0'
    batches = build_batches()
    n_valid = sum(b['n_valid'] for b in batches)
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    ngram_bf = CalLongNgramBF16(device=dev)
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16,
                    mode='r', shape=(248320, 2048))
    chunks = []; cur = []; curt = 0
    for i, b in enumerate(batches):
        if cur and curt + b['n_tokens'] > 300000:
            chunks.append(cur); cur = []; curt = 0
        cur.append(i); curt += b['n_tokens']
    if cur: chunks.append(cur)
    global_counts = {L: np.zeros(256, dtype=np.int64) for L in TARGETS}
    for ci, idxs in enumerate(chunks):
        tc = time.time()
        hs = []
        for bi in idxs:
            bm = batches[bi]
            emb_np = np.asarray(arr[bm['ids'].numpy()]).copy()
            emb_t = torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
            hs.append(emb_t.repeat(1, 1, HC).contiguous().to(torch.bfloat16))
            del emb_t, emb_np
        for L in range(30):
            lay = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
            hook = None; ch_counts = None
            if L in global_counts:
                ch_counts = np.zeros(256, dtype=np.int64)
                state = {'valid': None}
                def rh(mod, inp, out):
                    v = state['valid']
                    idx = out[2]
                    sel = idx[v].reshape(-1).long()
                    bc = torch.bincount(sel, minlength=256).detach().cpu().numpy()
                    np.add(ch_counts, bc, out=ch_counts)
                hook = lay.mlp.gate.register_forward_hook(rh)
            for j, bi in enumerate(idxs):
                bm = batches[bi]
                inp = prep_batch(bm, config, rotary, dev)
                if hook is not None:
                    state['valid'] = bm['valid'].to(dev)
                out = lay(hs[j], position_embeddings=inp['pos'], attention_mask=inp['comp'],
                          conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
                if L < 29:
                    hs[j] = out.to(torch.bfloat16)
                del inp, out
            if hook is not None:
                hook.remove()
                global_counts[L] += ch_counts
            del lay; gc.collect(); torch.cuda.empty_cache()
            if L in (0, 9, 19, 24, 29):
                print('chunk %d/%d L%d elapsed chunk %.1fs total %.0fs' %
                      (ci + 1, len(chunks), L, time.time() - tc, time.time() - t0), flush=True)
        hs.clear(); gc.collect(); torch.cuda.empty_cache()
    del arr
    # write cal_long_counts120.jsonl with L20-29 counts_t
    with open(RES / 'cal_long_counts120.jsonl', 'w') as f:
        for L in TARGETS:
            c = [int(x) for x in global_counts[L].tolist()]
            assert sum(c) == 8 * n_valid, (L, sum(c), 8 * n_valid)
            f.write(json.dumps(dict(kind='cal_long_counts120', layer=L, counts_t=c,
                                    counts_t_sum=int(sum(c)), counts_t_nonzero=int(sum(1 for x in c if x > 0)),
                                    cal_valid_tokens=int(n_valid), cal_batches=int(len(batches)),
                                    cohorts_extended=True), sort_keys=True) + '\n')
    print('CAL_LONG_COUNTS_DONE wall %.1fs' % (time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
