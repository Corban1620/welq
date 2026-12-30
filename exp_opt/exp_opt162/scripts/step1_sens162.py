"""exp159 Step 1a: BF16 source sensitivity over ALL 266,240 H calibration tokens.

Streams source MXFP4 layer-by-layer over cal_clean_nemochonk windows 0..25 per source
(130 x 2048 = 266,240 tokens).  Accumulates per-expert traceH1/traceH2 and weight
mean-squares -> true MSE S = mean(W^2)*trH for layer/direction-normalized allocation,
and accumulates full final-head input Hessian H_head = sum h^T h for H-weighted INT8
lm_head LDLQ+BCD."""
from __future__ import annotations
import os, sys, json, time, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts'),
                str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common162 as C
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
        self.cnt_prose = torch.zeros(n_experts, dtype=torch.float32, device=device)
        self.current_kind = 'chat'
    def add(self, name, x):
        return None
    def expert_init(self):
        return None
    @torch.no_grad()
    def add_expert(self, e, x1, a2):
        xf = x1.float(); af = a2.float()
        self.tr1[e] += xf.square().sum()
        self.tr2[e] += af.square().sum()
        n = float(xf.shape[0])
        self.cnt[e] += n
        if self.current_kind == 'prose':
            self.cnt_prose[e] += n


@torch.no_grad()
def main():
    t0 = time.time()
    out = C.RES / 'step1_sens162.jsonl'; out.unlink(missing_ok=True)
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    specs = cfg.layer_specs
    cal = C.load_cal_h()  # [142,2048]: 120 chat (5x24) + 22 prose
    flat = cal.reshape(-1, C.WINDOW_LEN)
    nwin = int(flat.shape[0]); T = C.WINDOW_LEN
    assert nwin == C.H_WINDOWS == 142 and nwin * T == C.H_TOKENS == 290816
    print(f'[sens162] windows={nwin} tokens={nwin*T}', flush=True)
    store = NemoChonkHFStore(C.SRC)
    emb = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    X = torch.empty((nwin, T, 3, C.HIDDEN), dtype=torch.bfloat16)
    for i in range(nwin):
        ids = torch.from_numpy(flat[i].astype(np.int64)).to(DEV)
        x = F.embedding(ids, emb).to(torch.bfloat16)
        X[i] = x.unsqueeze(1).expand(T, 3, C.HIDDEN)
    del emb; store.close_files(); gc.collect(); torch.cuda.empty_cache()
    print(f'[sens162] X ready mem_cpu_gib={X.numel()*2/2**30:.2f}', flush=True)
    S_w1 = {}; S_w2 = {}; meta_counts = {}; meta_counts_prose = {}
    B = 4
    for L in range(C.N_LAYERS):
        tl = time.time(); spec = specs[L]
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
            if hook is not None:
                hook.current_kind = 'prose' if a >= len(C.SOURCES) * C.CHAT_H_WIN_PER_SOURCE else 'chat'
            g = X[a:b].to(DEV)
            y = decoder_layer_forward_capture(g, w, cfg, spec, hook=hook)
            X[a:b] = y.to('cpu', dtype=torch.bfloat16)
            del g, y
            if (a // B) % 8 == 0:
                print(f'[sens162] L{L:02d} batch {a//B+1}/{(nwin+B-1)//B} wall={time.time()-tl:.1f}s', flush=True)
        torch.cuda.empty_cache()
        if spec['ffn_type'] == 'moe':
            tr1 = hook.tr1.cpu(); tr2 = hook.tr2.cpu(); cnt = hook.cnt.cpu()
            cnt_prose = hook.cnt_prose.cpu()
            del hook; torch.cuda.empty_cache()
            m1 = torch.empty(C.N_EXPERTS, dtype=torch.float32)
            m2 = torch.empty(C.N_EXPERTS, dtype=torch.float32)
            for e0 in range(0, C.N_EXPERTS, 32):
                e1 = min(C.N_EXPERTS, e0 + 32)
                m1[e0:e1] = w['ffn.experts_w1'][e0:e1].float().square().mean(dim=(1, 2)).cpu()
                m2[e0:e1] = w['ffn.experts_w2'][e0:e1].float().square().mean(dim=(1, 2)).cpu()
                torch.cuda.empty_cache()
            s1 = m1 * tr1; s2 = m2 * tr2
            S_w1[L] = s1; S_w2[L] = s2; meta_counts[L] = cnt; meta_counts_prose[L] = cnt_prose
            print(f'[sens162] L{L:02d} moe counts sum={float(cnt.sum()):.0f} nz={int((cnt>0).sum())} '
                  f'prose_nz={int((cnt_prose>0).sum())} '
                  f'S1mean={float(s1.mean()):.3e} S2mean={float(s2.mean()):.3e} wall={time.time()-tl:.1f}s', flush=True)
            del m1, m2, tr1, tr2, cnt, s1, s2
        else:
            print(f'[sens162] L{L:02d} {spec["mixer_type"]}/{spec["ffn_type"]} wall={time.time()-tl:.1f}s', flush=True)
        del w; gc.collect(); torch.cuda.empty_cache()
    # full final-head input Hessian H = sum h_norm^T h_norm on all H windows
    read_logit = store.text_tensor('wide_residual_readout.read_logit', device=DEV, dtype=torch.bfloat16)
    norm_w = store.text_tensor('norm.weight', device=DEV, dtype=torch.bfloat16)
    store.close_files()
    Hhead = torch.zeros((C.HIDDEN, C.HIDDEN), dtype=torch.float32, device=DEV)
    Hdiag = torch.zeros(C.HIDDEN, dtype=torch.float64, device=DEV)
    for a in range(0, nwin, B):
        b = min(nwin, a + B)
        g = X[a:b].to(DEV)
        h = rms_norm(wide_read(g, read_logit), norm_w, cfg.rms_norm_eps).float()
        hf = h.reshape(-1, C.HIDDEN)
        Hhead.addmm_(hf.T, hf)
        Hdiag += hf.square().sum(dim=0).double()
        del g, h, hf
    Hdiag = (Hdiag / float(nwin * T)).cpu().numpy()
    Hhead_cpu = (Hhead * 0.5 + Hhead.T * 0.5).cpu().numpy().astype(np.float32)
    del Hhead
    np.savez_compressed(C.WORK / 'sens162.npz',
                        win_per_source=C.H_WIN_PER_SOURCE,
                        tokens=nwin * T,
                        layers=np.array(sorted(S_w1.keys()), dtype=np.int32),
                        S_w1=np.stack([S_w1[L].numpy() for L in sorted(S_w1)]),
                        S_w2=np.stack([S_w2[L].numpy() for L in sorted(S_w2)]),
                        counts=np.stack([meta_counts[L].numpy() for L in sorted(meta_counts)]),
                        counts_prose=np.stack([meta_counts_prose[L].numpy() for L in sorted(meta_counts_prose)]),
                        H_head=Hhead_cpu,
                        H_head_diag=Hdiag.astype(np.float32),
                        tokens_sha256=np.array([C.sha256_file(C.CAL_NPZ)]))
    prose_nz = int(sum(int((meta_counts_prose[L] > 0).sum()) for L in sorted(meta_counts_prose)))
    summ = dict(kind='sens_summary162', layers=40, moe_layers=len(S_w1), windows=nwin,
                tokens=nwin * T, chat_windows=len(C.SOURCES) * C.CHAT_H_WIN_PER_SOURCE,
                prose_windows=C.PROSE_H_WIN, win_per_chat_source=C.CHAT_H_WIN_PER_SOURCE,
                expert_matrices=len(S_w1) * C.N_EXPERTS * 2,
                prose_routed_expert_directions=int(prose_nz),
                zero_count_directions=int(sum(int((meta_counts[L] == 0).sum()) for L in sorted(meta_counts))),
                lt10_count_directions=int(sum(int((meta_counts[L] < 10).sum()) for L in sorted(meta_counts))),
                H_head_diag_sum=float(Hdiag.sum()), H_head_shape=list(Hhead_cpu.shape),
                H_head_file='sens162.npz',
                cal_tokens_sha256=C.sha256_file(C.CAL_NPZ),
                wall_s=round(time.time() - t0, 1))
    C.append(out, summ)
    print('SENS162 DONE', json.dumps(summ, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
