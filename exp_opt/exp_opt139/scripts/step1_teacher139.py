"""exp139 Step 1: cache BF16 teacher logprobs on frozen 11-domain Nemotron eval suite.

Layer-major streaming over 52 BF16 layers (token-wise MoE batched across all 55
conversations), then final norm + BF16 lm_head log-softmax at all assistant target
positions, saved as fp16 [n_tokens, 131072] .npy files under work/teacher_logprobs.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common139 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_prefill, attention_prefill, router_topk,
                                    HIDDEN, N_EXPERTS, VOCAB)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(C.RES / 'step1_teacher139.jsonl'))
    args = ap.parse_args()
    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    t_all = time.time()
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None, 'BF16 snapshot missing'
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    ev_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    if C.TEACHER.exists():
        for p in C.TEACHER.iterdir():
            if p.is_file() or p.is_symlink():
                p.unlink()
    C.TEACHER.mkdir(parents=True, exist_ok=True)
    store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    hidden = []
    for c in convs:
        ids = torch.tensor(c['ids'], dtype=torch.long, device=dev)
        x = F.embedding(ids, emb).to(torch.bfloat16)
        hidden.append(x)
    del emb
    store.close_files()
    torch.cuda.empty_cache()
    total_tok = sum(len(c['ids']) for c in convs)
    print(f'[teacher139] {len(convs)} convs {total_tok} tokens', flush=True)
    for L in range(cfg.n_layers):
        tl = time.time()
        raw = store.load_layer(L, device=dev)
        w = canonical_from_raw(raw, L)
        del raw
        typ = cfg.layer_types[L]
        if typ == 'mamba':
            for i, x in enumerate(hidden):
                h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                y = mamba_prefill(h, w, cfg)
                hidden[i] = x + y
                del h, y
        elif typ == 'attention':
            for i, x in enumerate(hidden):
                h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                y = attention_prefill(h, w, cfg)
                hidden[i] = x + y
                del h, y
        elif typ == 'moe':
            hs = [rms_norm(x, w['block_norm'], cfg.rms_norm_eps) for x in hidden]
            lens = [h.shape[0] for h in hs]
            hcat = torch.cat(hs, dim=0)
            del hs
            ti, tw = router_topk(hcat, w['gate_w'], w['gate_b'], cfg)
            out_flat = torch.zeros(hcat.shape[0], HIDDEN, dtype=torch.float32, device=dev)
            for e in range(N_EXPERTS):
                rows, ranks = torch.where(ti == e)
                if rows.numel() == 0:
                    continue
                he = hcat.index_select(0, rows)
                a = F.relu(F.linear(he, w['expert_up'][e])).square()
                ye = F.linear(a, w['expert_down'][e])
                ew = tw[rows, ranks].unsqueeze(1)
                out_flat.index_add_(0, rows, ye.float() * ew)
                del he, a, ye, ew
            a_s = F.relu(F.linear(hcat, w['shared_up'])).square()
            ys = F.linear(a_s, w['shared_down'])
            del a_s
            out = out_flat.to(torch.bfloat16) + ys
            del out_flat, ys, hcat, ti, tw
            off = 0
            for i, n in enumerate(lens):
                hidden[i] = hidden[i] + out[off:off + n]
                off += n
            del out
        del w
        store.close_files()
        gc.collect(); torch.cuda.empty_cache()
        print(f'[teacher139] L{L:02d} {typ:9s} wall {time.time()-tl:.1f}s total {time.time()-t_all:.1f}s', flush=True)
    fnorm = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
    head_w = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
    total_tokens = 0; total_bytes = 0
    for i, c in enumerate(convs):
        x = rms_norm(hidden[i], fnorm, cfg.rms_norm_eps)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
        xsel = x.index_select(0, idx)
        lps = []
        CH = 256
        for a in range(0, len(tpos), CH):
            b = min(len(tpos), a + CH)
            lg = F.linear(xsel[a:b].to(head_w.dtype), head_w).float()
            lp = torch.log_softmax(lg, -1).to(torch.float16)
            lps.append(lp.cpu())
            del lg, lp
        lp = torch.cat(lps, dim=0) if len(lps) > 1 else lps[0]
        assert tuple(lp.shape) == (len(tpos), VOCAB)
        fn = f'{c["id"]}.npy'
        np.save(str(C.TEACHER / fn), lp.numpy())
        total_tokens += len(tpos); total_bytes += len(tpos) * VOCAB * 2
        meta = dict(id=c['id'], domain=c['domain'], shape=list(lp.shape), dtype='float16',
                    n_tokens=len(tpos), tokens_sha256=c['ids_sha256'],
                    prompt_sha256=c['prompt_sha256'],
                    manifest_sha256=C.sha256_file(C.EVAL / 'manifest139.json'),
                    teacher='nvidia/Nemotron-Labs-Cascade-3-30B-A3B BF16')
        (C.TEACHER / f'{c["id"]}.json').write_text(json.dumps(meta, sort_keys=True))
        del x, xsel, lp, lps
        gc.collect(); torch.cuda.empty_cache()
        if i % 10 == 0 or i == len(convs) - 1:
            print(f'[teacher139] saved {i+1}/{len(convs)} tokens {total_tokens}', flush=True)
    del hidden, fnorm, head_w
    store.close_files()
    gc.collect(); torch.cuda.empty_cache()
    rec = dict(kind='teacher_cache139', n_conversations=len(convs), n_tokens=total_tokens,
               vocab=VOCAB, dtype='float16', raw_bytes=total_bytes,
               raw_gib=round(total_bytes / 2**30, 4), dir=str(C.TEACHER),
               suite_sha256=ev_man['suite_sha256'],
               manifest_path=str(C.TEACHER / 'CACHE_MANIFEST.json'),
               wall_s=round(time.time() - t_all, 1), status='PASS')
    (C.TEACHER / 'CACHE_MANIFEST.json').write_text(json.dumps(rec, indent=2, sort_keys=True))
    C.append(out_path, rec)
    print('TEACHER139 DONE', rec['n_tokens'], rec['raw_gib'], 'GiB', rec['wall_s'], 's', flush=True)


if __name__ == '__main__':
    main()
