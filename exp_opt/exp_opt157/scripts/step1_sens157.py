"""exp157 Step 1a: BF16 source sensitivity pass for true-MSE expert allocation + H_head diag.

Streams the source once over cal_sc_nemochonk (8 windows/bucket = 40 x 2048 = 81,920 tokens),
accumulating per-expert routed input traces trH1/trH2 and weight mean-squares so each
routed matrix has true-MSE expected error energy S = mean(W^2) * trH.  Also records the
final-norm hidden diagonal H_head for H-weighted INT6 lm_head scale optimisation.
"""
from __future__ import annotations
import os, sys, json, time, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts'),
                str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common157 as C
from welq.models.nemochonk import (NemoChonkTextConfig, NemoChonkHFStore, dequantize_experts_chunked,
                                   rms_norm, wide_read)
from capture_ops146 import decoder_layer_forward_capture

DEV = torch.device('cuda:0')


class SensHook:
    def __init__(self, n_experts=512, device=DEV):
        self.n = n_experts
        self.tr1 = torch.zeros(n_experts, dtype=torch.float32, device=device)
        self.tr2 = torch.zeros(n_experts, dtype=torch.float32, device=device)
        self.cnt = torch.zeros(n_experts, dtype=torch.float32, device=device)

    def add(self, name, x):
        return None

    def expert_init(self):
        return None

    @torch.no_grad()
    def add_expert(self, e, x1, a2):
        xf = x1.float(); af = a2.float()
        self.tr1[e] += xf.square().sum()
        self.tr2[e] += af.square().sum()
        self.cnt[e] += float(xf.shape[0])


@torch.no_grad()
def main():
    t0 = time.time()
    out = C.RES / 'step1_sens157.jsonl'
    if out.exists(): out.unlink()
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    specs = cfg.layer_specs
    cal = C.load_cal()  # [5,40,2048]
    sel = [(b, w) for b in range(5) for w in range(C.SENS_WIN_PER_BUCKET)]
    nwin = len(sel); T = C.WINDOW_LEN
    print(f'[sens157] windows={nwin} tokens={nwin*T}', flush=True)
    store = NemoChonkHFStore(C.SRC)
    emb = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    X = torch.empty((nwin, T, 3, C.HIDDEN), dtype=torch.bfloat16)
    for i, (b, w) in enumerate(sel):
        ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(DEV)
        x = F.embedding(ids, emb).to(torch.bfloat16)
        X[i] = x.unsqueeze(1).expand(T, 3, C.HIDDEN)
    del emb; store.close_files(); gc.collect(); torch.cuda.empty_cache()
    S_w1 = {}; S_w2 = {}; meta_counts = {}
    B = 4
    for L in range(C.N_LAYERS):
        tl = time.time(); spec = specs[L]
        # source layer BF16 weights (experts pre-dequantized for reference forward)
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files()
        w = {k: v for k, v in wp.items()
             if k not in ('ffn.experts_w1_weight', 'ffn.experts_w1_scale',
                          'ffn.experts_w2_weight', 'ffn.experts_w2_scale')}
        if 'ffn.experts_w1_weight' in wp:
            w['ffn.experts_w1'] = dequantize_experts_chunked(
                wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            w['ffn.experts_w2'] = dequantize_experts_chunked(
                wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; gc.collect(); torch.cuda.empty_cache()
        hook = SensHook(device=DEV) if spec['ffn_type'] == 'moe' else None
        for a in range(0, nwin, B):
            b = min(nwin, a + B)
            g = X[a:b].to(DEV)
            y = decoder_layer_forward_capture(g, w, cfg, spec, hook=hook)
            X[a:b] = y.to('cpu', dtype=torch.bfloat16)
            del g, y
        torch.cuda.empty_cache()
        if spec['ffn_type'] == 'moe':
            tr1 = hook.tr1.cpu(); tr2 = hook.tr2.cpu(); cnt = hook.cnt.cpu()
            del hook; torch.cuda.empty_cache()
            m1 = torch.empty(C.N_EXPERTS, dtype=torch.float32)
            m2 = torch.empty(C.N_EXPERTS, dtype=torch.float32)
            for e0 in range(0, C.N_EXPERTS, 32):
                e1 = min(C.N_EXPERTS, e0 + 32)
                m1[e0:e1] = w['ffn.experts_w1'][e0:e1].float().square().mean(dim=(1, 2)).cpu()
                m2[e0:e1] = w['ffn.experts_w2'][e0:e1].float().square().mean(dim=(1, 2)).cpu()
                torch.cuda.empty_cache()
            s1 = m1 * tr1; s2 = m2 * tr2
            S_w1[L] = s1; S_w2[L] = s2
            meta_counts[L] = cnt
            with open(out, 'a') as f:
                for e in range(C.N_EXPERTS):
                    f.write(json.dumps(dict(kind='sens_expert157', layer=L, direction='w1',
                                            expert=e, true_mse=float(s1[e]), traceH=float(tr1[e]),
                                            meanW2=float(m1[e]), count=float(cnt[e])), sort_keys=True) + '\n')
                    f.write(json.dumps(dict(kind='sens_expert157', layer=L, direction='w2',
                                            expert=e, true_mse=float(s2[e]), traceH=float(tr2[e]),
                                            meanW2=float(m2[e]), count=float(cnt[e])), sort_keys=True) + '\n')
            print(f'[sens157] L{L:02d} moe counts sum={float(cnt.sum()):.0f} nz={int((cnt>0).sum())} '
                  f'S1mean={float(s1.mean()):.3e} S2mean={float(s2.mean()):.3e} wall={time.time()-tl:.1f}s', flush=True)
            del m1, m2
        else:
            print(f'[sens157] L{L:02d} {spec["mixer_type"]}/{spec["ffn_type"]} wall={time.time()-tl:.1f}s', flush=True)
        del w; gc.collect(); torch.cuda.empty_cache()
    # final hidden diagonal H_head
    read_logit = store.text_tensor('wide_residual_readout.read_logit', device=DEV, dtype=torch.bfloat16)
    norm_w = store.text_tensor('norm.weight', device=DEV, dtype=torch.bfloat16)
    store.close_files()
    Hdiag = torch.zeros(C.HIDDEN, dtype=torch.float64, device=DEV)
    for a in range(0, nwin, B):
        b = min(nwin, a + B)
        g = X[a:b].to(DEV)
        h = rms_norm(wide_read(g, read_logit), norm_w, cfg.rms_norm_eps)
        Hdiag += h.float().square().sum(dim=(0, 1)).double()
        del g, h
    Hdiag = (Hdiag / float(nwin * T)).cpu().numpy()
    np.savez_compressed(C.WORK / 'sens157.npz',
                        win_per_bucket=C.SENS_WIN_PER_BUCKET,
                        tokens=nwin * T,
                        layers=np.array(sorted(S_w1.keys()), dtype=np.int32),
                        S_w1=np.stack([S_w1[L].numpy() for L in sorted(S_w1)]),
                        S_w2=np.stack([S_w2[L].numpy() for L in sorted(S_w2)]),
                        counts=np.stack([meta_counts[L].numpy() for L in sorted(meta_counts)]),
                        H_head_diag=Hdiag.astype(np.float32),
                        tokens_sha256=np.array([C.sha256_file(C.CAL_NPZ)]))
    summ = dict(kind='sens_summary157', layers=40, moe_layers=len(S_w1), windows=nwin,
                tokens=nwin * T, win_per_bucket=C.SENS_WIN_PER_BUCKET,
                expert_matrices=len(S_w1) * C.N_EXPERTS * 2,
                H_head_diag_sum=float(Hdiag.sum()), H_head_file='sens157.npz',
                wall_s=round(time.time() - t0, 1))
    C.append(out, summ)
    print('SENS157 DONE', json.dumps(summ, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
