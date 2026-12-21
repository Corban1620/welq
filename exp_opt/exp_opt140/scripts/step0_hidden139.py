"""exp140 Step 0: capture exp139 final hidden states at 55-conv target positions for lm_head audit."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common140 as C
from welq.models.nemotron_h import (NemotronConfig, rms_norm, mamba_prefill, attention_prefill,
                                    router_topk, HIDDEN, N_EXPERTS)
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta
from welq.io.checkpoint import load_struct_safetensors


@torch.no_grad()
def main():
    out_path = C.RES / 'step0_hidden139.jsonl'
    if out_path.exists(): out_path.unlink()
    t_all = time.time()
    ev_man = json.load(open(C.EVAL / 'manifest139.json'))
    convs = [json.loads(l) for l in open(C.EVAL / 'eval_nemotron_11domain.jsonl') if l.strip()]
    dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    wcfg = json.load(open(C.OLD_CKPT / 'welq_config.json'))
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    set_layer_meta(wcfg)
    build_dir = str(C.WORK / 'extbuild_viterbi139')
    nl = load_struct_safetensors(C.OLD_CKPT / 'non_layer.safetensors')
    emb = nl['embed_tokens'].to(dev, dtype=torch.bfloat16)
    hidden = [F.embedding(torch.tensor(c['ids'], dtype=torch.long, device=dev), emb).to(torch.bfloat16)
              for c in convs]
    del emb, nl
    torch.cuda.empty_cache()
    for L in range(cfg.n_layers):
        tl = time.time()
        ld = load_struct_safetensors(C.OLD_CKPT / f'layer_{L:02d}.safetensors')
        w = dequantize_layer(ld, L, cfg, device=dev, build_dir=build_dir)
        del ld
        typ = cfg.layer_types[L]
        if typ in ('mamba', 'attention'):
            for i, x in enumerate(hidden):
                h = rms_norm(x, w['block_norm'], cfg.rms_norm_eps)
                y = mamba_prefill(h, w, cfg) if typ == 'mamba' else attention_prefill(h, w, cfg)
                hidden[i] = x + y
                del h, y
        else:
            hs = [rms_norm(x, w['block_norm'], cfg.rms_norm_eps) for x in hidden]
            lens = [h.shape[0] for h in hs]
            hcat = torch.cat(hs, dim=0); del hs
            ti, tw = router_topk(hcat, w['gate_w'], w['gate_b'], cfg)
            out_flat = torch.zeros(hcat.shape[0], HIDDEN, dtype=torch.float32, device=dev)
            for e in range(N_EXPERTS):
                rows, ranks = torch.where(ti == e)
                if rows.numel() == 0: continue
                he = hcat.index_select(0, rows)
                a = F.relu(F.linear(he, w['expert_up'][e])).square()
                ye = F.linear(a, w['expert_down'][e])
                ew = tw[rows, ranks].unsqueeze(1)
                out_flat.index_add_(0, rows, ye.float() * ew)
                del he, a, ye, ew
            a_s = F.relu(F.linear(hcat, w['shared_up'])).square()
            ys = F.linear(a_s, w['shared_down']); del a_s
            out = out_flat.to(torch.bfloat16) + ys
            del out_flat, ys, hcat, ti, tw
            off = 0
            for i, n in enumerate(lens):
                hidden[i] = hidden[i] + out[off:off + n]; off += n
            del out
        del w
        gc.collect(); torch.cuda.empty_cache()
        print(f'[hidden139] L{L+1}/52 wall {time.time()-t_all:.1f}s', flush=True)
    nl = load_struct_safetensors(C.OLD_CKPT / 'non_layer.safetensors')
    fw = nl['final_norm'].to(dev, dtype=torch.bfloat16); del nl
    chunks = []; conv_index = []
    for i, c in enumerate(convs):
        x = rms_norm(hidden[i], fw, cfg.rms_norm_eps)
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=dev)
        xsel = x.index_select(0, idx)
        chunks.append(xsel.to(torch.bfloat16).cpu())
        conv_index.append(dict(id=c['id'], domain=c['domain'], start=sum(z.shape[0] for z in chunks[:-1]),
                               n=len(tpos), tgt=[c['ids'][p] for p in tpos]))
    H = torch.cat(chunks, dim=0)
    assert H.shape == (34089, HIDDEN), H.shape
    path = C.WORK / 'hidden139_final.pt'
    torch.save(dict(hidden=H, conv_index=conv_index, suite_sha256=ev_man['suite_sha256']), str(path))
    rec = dict(kind='hidden139', path=str(path), shape=list(H.shape), dtype='bfloat16',
               bytes=int(H.numel() * 2), n_conversations=len(convs), wall_s=round(time.time() - t_all, 1))
    C.append(out_path, rec)
    print('HIDDEN139 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
