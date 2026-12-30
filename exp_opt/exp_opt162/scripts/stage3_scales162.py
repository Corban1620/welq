"""exp162 Stage3a: zero-byte block-scale candidates (shared source/H pass) for dual-val KL guard.

For each layer, captures diagonal teacher input Hessians on clean-cal train windows
5 chat + 5 prose held-out windows (10 x 512 train; 10 x 256 val; guards disjoint from H).  For every quantized dense and routed-expert matrix solves per-128-row
block LS alpha against source BF16 and writes candidate updated fp16 su/scale tensors
ONLY to work/stage3_candidates162_{tag}.pt (checkpoint files are untouched here).
A candidate layer is emitted only if held-out diag-H validation MSE improves; final
accept/reject and all checkpoint writes are performed by stage3_klguard159.py under
the strict held-out calibration-val KL gate.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts'),
                str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np
import torch
import common162 as C
from welq.models.nemochonk import (NemoChonkTextConfig, NemoChonkHFStore, dequantize_experts_chunked)
from capture_ops146 import decoder_layer_forward_capture
from welq.quant.nemochonk_packed import (read_layer_file, decode_layer_state, tensor_nbytes,
                                         quantized_entry_nbytes, decode_welq_packed_bf16)

DEV = torch.device('cuda:0')
QUANT_RELS_BY_MIXER = {
    'gdp': [('mixer.q_proj.weight', 'xmix'), ('mixer.k_proj.weight', 'xmix'),
            ('mixer.v_proj.weight', 'xmix'), ('mixer.o_gate_proj.weight', 'xmix'),
            ('mixer.o_proj.weight', 'o')],
    'sparse_mqa': [('mixer.q_proj.weight', 'xmix'), ('mixer.k_proj.weight', 'xmix'),
                   ('mixer.v_proj.weight', 'xmix'), ('mixer.o_proj.weight', 'o')],
}
FFN_RELS = {
    'dense': [('ffn.w1.weight', 'xffn'), ('ffn.w2.weight', 'ffn_h')],
    'moe': [('ffn.shared_w1.weight', 'xffn'), ('ffn.shared_w2.weight', 'shared_h'),
            ('ffn.routed_expert_down_proj.weight', 'xsc'), ('ffn.routed_expert_up_proj.weight', 'zup')],
    'none': [],
}


def dense_rels_for_spec(spec):
    return QUANT_RELS_BY_MIXER[spec['mixer_type']] + FFN_RELS[spec['ffn_type']]


class DiagCapture:
    def __init__(self, cfg, spec, device=DEV):
        self.cfg = cfg; self.spec = spec; self.dev = torch.device(device)
        self.d = {}; self.e1 = None; self.e2 = None; self.cnt = None
        self.is_moe = spec['ffn_type'] == 'moe'
    def _d(self, name, n):
        if name not in self.d:
            self.d[name] = torch.zeros(n, dtype=torch.float64, device=self.dev)
        return self.d[name]
    @torch.no_grad()
    def add(self, name, x):
        n = int(x.shape[-1])
        acc = self._d(name, n)
        if x.dim() >= 2:
            xf = x.detach().reshape(-1, n).float()
            acc.add_(xf.square().sum(0).double())
            del xf
    def expert_init(self):
        if self.e1 is None:
            cfg = self.cfg; E = cfg.moe_num_experts; lat = cfg.moe_expert_latent_dim; hid = cfg.moe_expert_hidden_dim
            self.e1 = torch.zeros((E, lat), dtype=torch.float64, device=self.dev)
            self.e2 = torch.zeros((E, hid), dtype=torch.float64, device=self.dev)
            self.cnt = torch.zeros((E,), dtype=torch.float64, device=self.dev)
    @torch.no_grad()
    def add_expert(self, e, x1, a2):
        xf = x1.float(); af = a2.float()
        self.e1[e].add_(xf.square().sum(0).double())
        self.e2[e].add_(af.square().sum(0).double())
        self.cnt[e] += float(xf.shape[0])


def block_alpha(Wref, What, hdiag, M, lo=0.75, hi=1.25):
    nb = M // 128
    Wref2 = Wref.reshape(nb, 128, -1); What2 = What.reshape(nb, 128, -1)
    h = hdiag.view(1, 1, -1).float().to(Wref.device)
    num = (Wref2 * h * What2).sum((1, 2))
    den = (What2 * h * What2).sum((1, 2)).clamp_min(1e-30)
    a = (num / den).clamp(lo, hi)
    a = torch.where((a - 1.0).abs() < 0.002, torch.ones_like(a), a)
    return a


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.50,2.80,3.00')
    ap.add_argument('--layers', default=None)
    args = ap.parse_args()
    t0 = time.time(); tiers = args.tiers.split(',')
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    specs = cfg.layer_specs
    gctr, gcva, gptr, gpva = C.load_cal_guard()
    store = NemoChonkHFStore(C.SRC)
    emb_gpu = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    H = C.HIDDEN
    tr_ids = [[int(x) for x in gctr[b]] for b in range(gctr.shape[0])] + \
             [[int(x) for x in gptr[b]] for b in range(gptr.shape[0])]
    va_ids = [[int(x) for x in gcva[b]] for b in range(gcva.shape[0])] + \
             [[int(x) for x in gpva[b]] for b in range(gpva.shape[0])]
    def init_streams(idss):
        out = []
        for ids in idss:
            ids_t = torch.tensor(ids, dtype=torch.long, device=DEV)
            x = torch.nn.functional.embedding(ids_t, emb_gpu).to(torch.bfloat16)
            out.append(x.unsqueeze(1).expand(len(ids), 3, H).contiguous())
        return out
    Xtr = init_streams(tr_ids); Xva = init_streams(va_ids)
    del emb_gpu; torch.cuda.empty_cache()
    layers = list(range(40)) if not args.layers else [int(x) for x in args.layers.split(',')]
    candidates = {t: dict(tier=t, layers={}) for t in tiers}
    summary = {t: dict(kind='block_scale_summary162', tier=t, layers=0, accepted_layers=0,
                       blocks_changed=0, matrices_tuned=0, val_err_before=0.0, val_err_after=0.0,
                       layer_recs=[]) for t in tiers}
    for tier in tiers:
        p = C.RES / f'step3_scales162_{C.TAG[tier]}.jsonl'
        if p.exists(): p.unlink()
    for L in layers:
        tl = time.time(); spec = specs[L]
        print(f'===== stage3_scales162 L{L:02d} {spec} =====', flush=True)
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files()
        wsrc = {k: v for k, v in wp.items() if k not in ('ffn.experts_w1_weight','ffn.experts_w1_scale','ffn.experts_w2_weight','ffn.experts_w2_scale')}
        if 'ffn.experts_w1_weight' in wp:
            wsrc['ffn.experts_w1'] = dequantize_experts_chunked(wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            wsrc['ffn.experts_w2'] = dequantize_experts_chunked(wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; torch.cuda.empty_cache()
        htr = DiagCapture(cfg, spec); hva = DiagCapture(cfg, spec)
        if spec['ffn_type'] == 'moe': htr.expert_init(); hva.expert_init()
        def run_group(Xlist, hook):
            n = len(Xlist); T = Xlist[0].shape[0]
            buf = torch.stack(Xlist, 0).to(DEV)
            y = decoder_layer_forward_capture(buf, wsrc, cfg, spec, hook=hook).to(torch.bfloat16).contiguous()
            return [y[i].contiguous() for i in range(n)]
        Xtr = run_group(Xtr, htr); Xva = run_group(Xva, hva)
        torch.cuda.empty_cache()
        htr_d = {k: v.cpu().float() for k, v in htr.d.items()}
        hva_d = {k: v.cpu().float() for k, v in hva.d.items()}
        if spec['ffn_type'] == 'moe':
            htr_e1 = htr.e1.cpu().float(); htr_e2 = htr.e2.cpu().float(); htr_cnt = htr.cnt.cpu()
            hva_e1 = hva.e1.cpu().float(); hva_e2 = hva.e2.cpu().float()
            for hh in (htr_e1, hva_e1):
                bad = hh.sum(1) <= 1e-20
                if bool(bad.any()): hh[bad] = hh[~bad].mean(0) if bool((~bad).any()) else 1.0
            for hh in (htr_e2, hva_e2):
                bad = hh.sum(1) <= 1e-20
                if bool(bad.any()): hh[bad] = hh[~bad].mean(0) if bool((~bad).any()) else 1.0
        for k in list(htr_d):
            if htr_d[k].sum() <= 0: htr_d[k] = torch.ones_like(htr_d[k])
        for k in list(hva_d):
            if hva_d[k].sum() <= 0: hva_d[k] = torch.ones_like(hva_d[k])
        del htr, hva; torch.cuda.empty_cache()
        for tier in tiers:
            ckpt = C.CKPT[tier]; p = ckpt / f'layer_{L:02d}.safetensors'
            raw, dense, exp, info = read_layer_file(p)
            wq = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=False)
            dense_alphas = {}; dense_before = 0.0; dense_after = 0.0; n_tuned = 0; blocks_changed = 0
            hkey = dict(dense_rels_for_spec(spec))
            for rel, e in dense.items():
                hk = hkey.get(rel)
                if hk is None or hk not in htr_d: continue
                Wref = wsrc[rel].float(); What = wq[rel].float()
                M, N = int(Wref.shape[0]), int(Wref.shape[1])
                if M % 128 != 0: continue
                a = block_alpha(Wref, What, htr_d[hk], M); nb = a.numel()
                wr2 = Wref.reshape(nb, 128, N); wh2 = What.reshape(nb, 128, N)
                hv = hva_d[hk].view(1, 1, N).to(Wref.device).float()
                eb = float(((wr2 - wh2).square() * hv).sum().item())
                ea = float(((wr2 - (a[:, None, None] * wh2)).square() * hv).sum().item())
                dense_before += eb; dense_after += ea
                if not bool((a == 1.0).all()):
                    dense_alphas[rel] = a.cpu(); n_tuned += 1; blocks_changed += int((a != 1.0).sum().item())
                del Wref, What, wr2, wh2
                torch.cuda.empty_cache()
            exp_alphas = {}
            exp_before = exp_after = 0.0
            if spec['ffn_type'] == 'moe':
                for direction, key, M, N, htr_e, hva_e in (
                        ('w1', 'ffn.experts_w1', 4096, 768, htr_e1, hva_e1),
                        ('w2', 'ffn.experts_w2', 768, 4096, htr_e2, hva_e2)):
                    Wref_all = wsrc[key]; E = C.N_EXPERTS; nb = M // 128
                    alphas = [None] * E
                    for rate_s, grp in exp[direction].items():
                        ids = [int(x) for x in grp['expert_ids']]
                        for loc0 in range(0, len(ids), 16):
                            loc1 = min(len(ids), loc0 + 16); eids = ids[loc0:loc1]
                            eidx_dev = torch.tensor(eids, dtype=torch.long, device=DEV)
                            eidx_cpu = torch.tensor(eids, dtype=torch.long)
                            Wr = Wref_all.index_select(0, eidx_dev).float()
                            Wh = decode_welq_packed_bf16(
                                grp['packed'][loc0:loc1], grp['su'][loc0:loc1], grp['sv'][loc0:loc1],
                                grp['Delta'][loc0:loc1], int(grp['M']), int(grp['N']), int(grp['k']),
                                int(grp['L']), int(grp['n_lut']), device=str(DEV), out_device=str(DEV)).float()
                            hbt = htr_e.index_select(0, eidx_cpu).float().to(DEV)
                            hbv = hva_e.index_select(0, eidx_cpu).float().to(DEV)
                            B = len(eids); Wr4 = Wr.reshape(B, nb, 128, N); Wh4 = Wh.reshape(B, nb, 128, N)
                            ht = hbt.view(B, 1, 1, N).float()
                            num = (Wr4 * ht * Wh4).sum((2, 3))
                            den = (Wh4 * ht * Wh4).sum((2, 3)).clamp_min(1e-30)
                            a = (num / den).clamp(0.75, 1.25)
                            a = torch.where((a - 1.0).abs() < 0.002, torch.ones_like(a), a)
                            hv = hbv.view(B, 1, 1, N).float()
                            eb = ((Wr4 - Wh4).square() * hv).sum().item()
                            ea = ((Wr4 - a[:, :, None, None] * Wh4).square() * hv).sum().item()
                            exp_before += eb; exp_after += ea
                            ac = a.float().cpu()
                            for j, eid in enumerate(eids):
                                if not bool((ac[j] == 1.0).all()):
                                    alphas[eid] = ac[j]; n_tuned += 1; blocks_changed += int((ac[j] != 1.0).sum().item())
                            del Wr, Wh, Wr4, Wh4, num, den, a, eb, ea, eidx_dev, eidx_cpu
                            torch.cuda.empty_cache()
                    exp_alphas[direction] = alphas
            before = dense_before + exp_before; after = dense_after + exp_after
            accepted = bool(n_tuned > 0 and after < before * (1.0 - 1e-7))
            if accepted:
                updates_dense = {}
                for rel, a in dense_alphas.items():
                    e = dense[rel]; mul = a.float().repeat_interleave(128)
                    if e['kind'] == 'welq':
                        new_t = (e['su'].float().reshape(-1) * mul.float()).to(torch.float16).reshape(e['su'].shape).contiguous().cpu()
                        updates_dense[rel] = dict(field='su', tensor=new_t)
                    else:
                        new_t = (e['scale'].float().reshape(-1) * mul.float()).to(torch.float16).reshape(e['scale'].shape).contiguous().cpu()
                        updates_dense[rel] = dict(field='scale', tensor=new_t)
                updates_exp = {}
                if spec['ffn_type'] == 'moe':
                    for direction in ('w1', 'w2'):
                        alphas = exp_alphas[direction]; by_rate = {}
                        for rate_s, grp in exp[direction].items():
                            ids = list(grp['expert_ids']); su = grp['su'].clone(); touched = False
                            for local_i, eid in enumerate(ids):
                                a = alphas[int(eid)]
                                if a is None: continue
                                mul = a.float().repeat_interleave(128)
                                su[local_i] = (su[local_i].float() * mul).to(torch.float16)
                                touched = True
                            if touched:
                                by_rate[rate_s] = su.contiguous().cpu()
                        if by_rate: updates_exp[direction] = by_rate
                candidates[tier]['layers'][int(L)] = dict(
                    dense=updates_dense, exp=updates_exp,
                    mse_before=float(before), mse_after=float(after),
                    blocks_changed=int(blocks_changed), matrices_tuned=int(n_tuned))
            rec = dict(kind='block_scale_layer162', tier=tier, layer=L, spec=spec,
                       val_err_before=float(before), val_err_after=float(after),
                       val_reduction_pct=float(100.0 * (1.0 - after / max(before, 1e-30))),
                       accepted_candidate=bool(accepted), matrices_tuned=int(n_tuned),
                       blocks_changed=int(blocks_changed) if accepted else 0,
                       candidate_only=True)
            C.append(C.RES / f'step3_scales162_{C.TAG[tier]}.jsonl', rec)
            s = summary[tier]; s['layers'] += 1; s['accepted_layers'] += int(accepted)
            s['blocks_changed'] += rec['blocks_changed']
            s['matrices_tuned'] += int(n_tuned if accepted else 0)
            s['val_err_before'] += float(before); s['val_err_after'] += float(after)
            s['layer_recs'].append(dict(layer=L, accepted=accepted, before=float(before), after=float(after),
                                        blocks_changed=rec['blocks_changed']))
            print(f'[scales162:{tier}] L{L:02d} cand={accepted} val {before:.4e}->{after:.4e} '
                  f'red={rec["val_reduction_pct"]:.3f}% mats={n_tuned} blocks={rec["blocks_changed"]} '
                  f'wall={time.time()-tl:.1f}s', flush=True)
            del wq, raw, dense, exp, info, dense_alphas, exp_alphas
            gc.collect(); torch.cuda.empty_cache()
        del wsrc, htr_d, hva_d
        if spec['ffn_type'] == 'moe': del htr_e1, htr_e2, hva_e1, hva_e2
        gc.collect(); torch.cuda.empty_cache()
    for tier in tiers:
        s = summary[tier]
        rec = {k: v for k, v in s.items() if k != 'layer_recs'}
        rec['wall_s'] = round(time.time() - t0, 1)
        rec['val_reduction_pct'] = float(100.0 * (1.0 - rec['val_err_after'] / max(rec['val_err_before'], 1e-30)))
        rec['candidate_layers'] = len(candidates[tier]['layers'])
        cpath = C.WORK / f'stage3_candidates162_{C.TAG[tier]}.safetensors'
        cp, mp = C.save_candidates_safetensors(cpath, candidates[tier])
        rec['candidate_file'] = str(cp)
        rec['candidate_file_bytes'] = int(cp.stat().st_size)
        rec['candidate_file_sha256'] = C.sha256_file(cp)
        rec['candidate_meta_file'] = str(mp)
        rec['candidate_meta_sha256'] = C.sha256_file(mp)
        rec['kl_guard'] = 'pending dual-val stage3_klguard162.py (checkpoint untouched)'
        C.append(C.RES / f'step3_scales162_{C.TAG[tier]}.jsonl', rec)
        print('[scales162] SUMMARY', tier, json.dumps({k: rec[k] for k in (
            'accepted_layers','blocks_changed','matrices_tuned','val_reduction_pct','candidate_layers',
            'candidate_file_bytes','wall_s')}, sort_keys=True), flush=True)
    store.close_files()

if __name__ == '__main__':
    main()
