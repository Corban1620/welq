"""exp138 Step 1: cache BF16 teacher logprobs on the frozen 11-domain Muse eval suite.

Layer-major streaming over the 52 BF16 layers (each layer loaded once) computes hidden
states for all 66 eval conversations, then per conversation writes selected assistant
position log-softmax distributions as fp16 [n_tokens, 202048] .npy files into RAM-backed
/dev/shm/exp138_teacher (symlinked from work/teacher_logprobs) so the temporary cache
does not consume the staged disk budget. Writes manifest + results before BF16 deletion.
"""
from __future__ import annotations
import os, sys, json, time, gc, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import numpy as np, torch
import common138 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, load_bf16_layer, layer_forward,
    rms_norm_weightless, final_norm, logits_from_hidden,
    EMBED_KEY, NORM_KEY, HEAD_KEY, NORM_KEYS)


def main():
    out = C.RES / 'step1_teacher138.jsonl'
    if out.exists():
        out.unlink()
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None, 'BF16 snapshot deleted before teacher cache!'
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    ev_man = json.load(open(C.EVAL / 'manifest138.json'))
    ev_path = C.EVAL / 'eval_muse_11domain.jsonl'
    assert C.sha256_file(ev_path) == ev_man['suite_sha256']
    convs = [json.loads(l) for l in open(ev_path) if l.strip()]
    shm_dir = Path('/dev/shm/exp138_teacher')
    if shm_dir.exists():
        for p in shm_dir.iterdir():
            p.unlink()
    shm_dir.mkdir(parents=True, exist_ok=True)
    # symlink work/teacher_logprobs -> shm dir (persistent path in work)
    if C.TEACHER.is_symlink():
        C.TEACHER.unlink()
    elif C.TEACHER.exists():
        import shutil; shutil.rmtree(C.TEACHER)
    C.TEACHER.symlink_to(shm_dir, target_is_directory=True)
    st = MuseHFStore(snap, device=dev)
    emb = st.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    hidden = []
    for c in convs:
        ids = torch.tensor(c['ids'], dtype=torch.long, device=dev)
        x = torch.nn.functional.embedding(ids, emb).to(torch.bfloat16)
        x = rms_norm_weightless(x, cfg.rms_norm_eps)
        hidden.append(x.cpu())
    del emb
    t0 = time.time()
    for L in range(cfg.n_layers):
        tl = time.time()
        w = load_bf16_layer(st, L, device=dev, dtype=None)
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        for i, c in enumerate(convs):
            x = hidden[i].to(dev)
            pos = torch.arange(len(c['ids']), device=dev, dtype=torch.long)
            y = layer_forward(x, w, cfg, L, pos)
            hidden[i] = y.cpu()
            del x, y, pos
        del w
        gc.collect(); torch.cuda.empty_cache()
        print(f'[teacher138] L{L+1}/52 wall {time.time()-t0:.1f}s (L {time.time()-tl:.1f}s)', flush=True)
    fw = st.tensor(NORM_KEY, device=dev, dtype=torch.bfloat16)
    hw = st.tensor(HEAD_KEY, device=dev, dtype=torch.bfloat16)
    total_tokens = 0; total_bytes = 0
    for i, c in enumerate(convs):
        x = final_norm(hidden[i].to(dev), fw, cfg)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
        xsel = x.index_select(0, idx)
        lps = []
        CH = 256
        for a in range(0, len(tpos), CH):
            b = min(len(tpos), a + CH)
            lg = logits_from_hidden(xsel[a:b], hw, cfg, out_dtype=torch.float32)
            lp = torch.log_softmax(lg.float(), -1).to(torch.float16)
            lps.append(lp.cpu())
            del lg, lp
        lp = torch.cat(lps, dim=0) if len(lps) > 1 else lps[0]
        assert tuple(lp.shape) == (len(tpos), cfg.vocab)
        fn = f'{c["id"]}.npy'
        np.save(str(shm_dir / fn), lp.numpy())
        total_tokens += len(tpos)
        total_bytes += len(tpos) * cfg.vocab * 2
        meta = dict(id=c['id'], domain=c['domain'], shape=list(lp.shape), dtype='float16',
                    n_tokens=len(tpos), tokens_sha256=c['ids_sha256'],
                    prompt_sha256=c['prompt_sha256'],
                    manifest_sha256=C.sha256_file(C.EVAL / 'manifest138.json'),
                    teacher='meta-models/Muse-Glimmer-1.5-30B BF16')
        (shm_dir / f'{c["id"]}.json').write_text(json.dumps(meta, sort_keys=True))
        del x, xsel, lp, lps
        gc.collect(); torch.cuda.empty_cache()
        if i % 10 == 0 or i == len(convs) - 1:
            print(f'[teacher138] saved {i+1}/{len(convs)} tokens {total_tokens}', flush=True)
    del hidden, st, fw, hw
    gc.collect(); torch.cuda.empty_cache()
    rec = dict(kind='teacher_cache138', n_conversations=len(convs), n_tokens=total_tokens,
               vocab=cfg.vocab, dtype='float16', raw_bytes=total_bytes,
               raw_gib=round(total_bytes / 2**30, 4), shm_dir=str(shm_dir),
               work_symlink=str(C.TEACHER),
               suite_sha256=ev_man['suite_sha256'],
               manifest_path=str(shm_dir / 'CACHE_MANIFEST.json'),
               wall_s=round(time.time() - t0, 1), status='PASS')
    (shm_dir / 'CACHE_MANIFEST.json').write_text(json.dumps(rec, indent=2, sort_keys=True))
    C.append(out, rec)
    print('TEACHER138 DONE', rec['n_tokens'], rec['raw_gib'], 'GiB', rec['wall_s'], 's', flush=True)


if __name__ == '__main__':
    main()
