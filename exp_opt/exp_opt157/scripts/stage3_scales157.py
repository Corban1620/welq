"""exp157 Stage3a: zero-byte block-scale tuning for all 3 tiers (shared source/H pass).

For each layer, capture diagonal teacher input Hessians on extended-cal train windows
(windows 8/9 first 512 tokens per bucket; 5120 tokens) and held-out val window 10
(first 256 tokens per bucket; 1280 tokens).  For every quantized dense and routed-expert
matrix compare packed-decoded W_hat against source BF16 W_ref and solve per-128-output-row
block LS alpha = sum(h W_ref W_hat)/sum(h W_hat^2), absorbed into existing fp16 su/scale
(byte count unchanged).  A layer is accepted for a tier only if the held-out diag-H
weighted MSE strictly improves; files are rewritten atomically zero-pickle safetensors.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts'),
                str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np
import torch
import common157 as C
from safetensors.torch import save_file
from safetensors import safe_open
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


def flat_layer(raw, dense, experts):
    out = {}
    for rel, t in raw.items(): out[f'raw::{rel}'] = t.contiguous().cpu()
    for rel, e in dense.items():
        if e['kind'] == 'welq':
            for f in ('packed', 'su', 'sv', 'Delta'): out[f'dense::{rel}::{f}'] = e[f].contiguous().cpu()
        elif e['kind'] == 'int8':
            out[f'dense::{rel}::q'] = e['q'].contiguous().cpu(); out[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        elif e['kind'] == 'int6':
            out[f'dense::{rel}::payload'] = e['payload'].contiguous().cpu(); out[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        else: raise ValueError(e['kind'])
    for d in ('w1', 'w2'):
        for rs, grp in experts[d].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                out[f'experts::{d}::{rs}::{f}'] = grp[f].contiguous().cpu()
    return out


def block_alpha(Wref, What, hdiag, M, lo=0.75, hi=1.25):
    """W [...,M,N] float32, hdiag [N] (broadcast) -> alpha [M/128]."""
    nb = M // 128
    Wref2 = Wref.reshape(nb, 128, -1); What2 = What.reshape(nb, 128, -1)
    h = hdiag.view(1, 1, -1).float().to(Wref.device)
    num = (Wref2 * h * What2).sum((1, 2))
    den = (What2 * h * What2).sum((1, 2)).clamp_min(1e-30)
    a = (num / den).clamp(lo, hi)
    a = torch.where((a - 1.0).abs() < 0.002, torch.ones_like(a), a)
    return a


def val_err_chunk(Wref, What, hval, alpha):
    """weighted squared error sum_{i,j} h_j (alpha_block(i)*What - Wref)^2 for batch [E,M,N]."""
    nb = Wref.shape[1] // 128
    a = alpha.view(-1, nb, 1, 1)
    Wr = Wref.reshape(Wref.shape[0], nb, 128, -1)
    Wh = What.reshape(What.shape[0], nb, 128, -1)
    diff = a * Wh - Wr
    e = (diff.square() * hval.view(hval.shape[0], 1, 1, -1).float()).sum()
    del diff, Wr, Wh
    return float(e.item())


def apply_alpha_to_su(su, alpha_list, M):
    """su CPU fp16 [...,M]; alpha_list list of 1-D alpha tensors per expert [nb]."""
    su2 = su.clone()
    for idx, a in enumerate(alpha_list):
        if a is None: continue
        mul = a.float().repeat_interleave(128).to(su2.dtype)
        su2[idx] = (su2[idx].float() * mul.float()).to(su2.dtype)
    return su2


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tiers', default='2.50,2.80,3.00')
    ap.add_argument('--layers', default=None)
    args = ap.parse_args()
    t0 = time.time(); tiers = args.tiers.split(',')
    out = C.RES / 'step3_scales157.jsonl'
    if out.exists(): out.unlink()
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    specs = cfg.layer_specs
    cal = C.load_cal()
    store = NemoChonkHFStore(C.SRC)
    # embedding init for train windows (8,9 x first 512) and val window 10 first 256
    emb_gpu = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    H = C.HIDDEN
    tr_ids = [[int(x) for x in cal[b, 8, :512]] for b in range(5)] + [[int(x) for x in cal[b, 9, :512]] for b in range(5)]
    va_ids = [[int(x) for x in cal[b, 10, :256]] for b in range(5)]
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
    summary = {t: dict(kind='block_scale_summary157', tier=t, layers=0, accepted_layers=0,
                       blocks_changed=0, matrices_tuned=0, val_err_before=0.0, val_err_after=0.0,
                       layer_recs=[]) for t in tiers}
    for L in layers:
        tl = time.time(); spec = specs[L]
        print(f'===== stage3_scales157 L{L:02d} {spec} =====', flush=True)
        # source BF16 layer (experts dequantized on GPU)
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files()
        wsrc = {k: v for k, v in wp.items() if k not in ('ffn.experts_w1_weight','ffn.experts_w1_scale','ffn.experts_w2_weight','ffn.experts_w2_scale')}
        if 'ffn.experts_w1_weight' in wp:
            wsrc['ffn.experts_w1'] = dequantize_experts_chunked(wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            wsrc['ffn.experts_w2'] = dequantize_experts_chunked(wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; torch.cuda.empty_cache()
        # capture diag H on train/val and propagate X streams through source layer
        htr = DiagCapture(cfg, spec); hva = DiagCapture(cfg, spec)
        if spec['ffn_type'] == 'moe': htr.expert_init(); hva.expert_init()
        def run_group(Xlist, hook):
            n = len(Xlist)
            # group by equal length for batch
            T = Xlist[0].shape[0]
            buf = torch.stack(Xlist, 0).to(DEV)  # [B,T,3,H]
            y = decoder_layer_forward_capture(buf, wsrc, cfg, spec, hook=hook).to(torch.bfloat16).contiguous()
            return [y[i].contiguous() for i in range(n)]
        Xtr = run_group(Xtr, htr); Xva = run_group(Xva, hva)
        torch.cuda.empty_cache()
        # extract diag tensors CPU
        htr_d = {k: v.cpu().float() for k, v in htr.d.items()}
        hva_d = {k: v.cpu().float() for k, v in hva.d.items()}
        if spec['ffn_type'] == 'moe':
            htr_e1 = htr.e1.cpu().float(); htr_e2 = htr.e2.cpu().float(); htr_cnt = htr.cnt.cpu()
            hva_e1 = hva.e1.cpu().float(); hva_e2 = hva.e2.cpu().float()
            # fallback zero rows to mean diagonal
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
        # now tune each tier layer
        for tier in tiers:
            ckpt = C.CKPT[tier]; p = ckpt / f'layer_{L:02d}.safetensors'
            raw, dense, exp, info = read_layer_file(p)
            # decode dense entries only; routed experts are decoded in 16-expert chunks below
            wq = decode_layer_state(raw, dense, exp, device=str(DEV), n_experts=C.N_EXPERTS, decode_experts=False)
            # dense stats
            dense_alphas = {}; dense_before = 0.0; dense_after = 0.0; n_tuned = 0; blocks_changed = 0
            hkey = dict(dense_rels_for_spec(spec))
            for rel, e in dense.items():
                if e['kind'] == 'raw': continue
                hk = hkey.get(rel)
                if hk is None or hk not in htr_d:
                    continue
                Wref = wsrc[rel].float(); What = wq[rel].float()
                M, N = int(Wref.shape[0]), int(Wref.shape[1])
                if M % 128 != 0: continue
                a = block_alpha(Wref, What, htr_d[hk], M)
                nb = a.numel()
                # val error before/after
                wr2 = Wref.reshape(nb, 128, N); wh2 = What.reshape(nb, 128, N)
                hv = hva_d[hk].view(1, 1, N).to(Wref.device).float()
                eb = float(((wr2 - wh2).square() * hv).sum().item())
                ea = float(((wr2 - (a[:, None, None] * wh2)).square() * hv).sum().item())
                dense_before += eb; dense_after += ea
                if not bool((a == 1.0).all()):
                    dense_alphas[rel] = a.cpu()
                    n_tuned += 1; blocks_changed += int((a != 1.0).sum().item())
                del Wref, What, wr2, wh2
                torch.cuda.empty_cache()
            exp_alphas = {}
            exp_before = exp_after = 0.0
            if spec['ffn_type'] == 'moe':
                for direction, key, M, N, htr_e, hva_e in (
                        ('w1', 'ffn.experts_w1', 4096, 768, htr_e1, hva_e1),
                        ('w2', 'ffn.experts_w2', 768, 4096, htr_e2, hva_e2)):
                    Wref_all = wsrc[key]
                    # process experts in 16-expert chunks, decoding packed experts on demand to bound VRAM
                    E = C.N_EXPERTS; nb = M // 128
                    alphas = [None] * E
                    for rate_s, grp in exp[direction].items():
                        ids = [int(x) for x in grp['expert_ids']]
                        for loc0 in range(0, len(ids), 16):
                            loc1 = min(len(ids), loc0 + 16)
                            eids = ids[loc0:loc1]
                            eidx_dev = torch.tensor(eids, dtype=torch.long, device=DEV)
                            eidx_cpu = torch.tensor(eids, dtype=torch.long)
                            Wr = Wref_all.index_select(0, eidx_dev).float()
                            Wh = decode_welq_packed_bf16(
                                grp['packed'][loc0:loc1], grp['su'][loc0:loc1], grp['sv'][loc0:loc1],
                                grp['Delta'][loc0:loc1], int(grp['M']), int(grp['N']), int(grp['k']),
                                int(grp['L']), int(grp['n_lut']), device=str(DEV), out_device=str(DEV)).float()
                            hbt = htr_e.index_select(0, eidx_cpu).float().to(DEV)
                            hbv = hva_e.index_select(0, eidx_cpu).float().to(DEV)
                            B = len(eids)
                            Wr4 = Wr.reshape(B, nb, 128, N)
                            Wh4 = Wh.reshape(B, nb, 128, N)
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
                                    alphas[eid] = ac[j]
                                    n_tuned += 1; blocks_changed += int((ac[j] != 1.0).sum().item())
                            del Wr, Wh, Wr4, Wh4, num, den, a, eb, ea, eidx_dev, eidx_cpu
                            torch.cuda.empty_cache()
                    exp_alphas[direction] = alphas
            # decide per-layer acceptance based on held-out diag-H MSE
            before = dense_before + exp_before; after = dense_after + exp_after
            accepted = bool(n_tuned > 0 and after < before * (1.0 - 1e-7))
            if accepted:
                # absorb dense alphas into scales
                for rel, a in dense_alphas.items():
                    e = dense[rel]; M = int(a.numel()) * 128
                    mul = a.float().repeat_interleave(128)
                    if e['kind'] == 'welq':
                        e['su'] = (e['su'].float().reshape(-1) * mul.float()).to(torch.float16).reshape(e['su'].shape).contiguous()
                    else:
                        e['scale'] = (e['scale'].float().reshape(-1) * mul.float()).to(torch.float16).reshape(e['scale'].shape).contiguous()
                if spec['ffn_type'] == 'moe':
                    for direction in ('w1', 'w2'):
                        alphas = exp_alphas[direction]
                        for rate_s, grp in exp[direction].items():
                            ids = list(grp['expert_ids']); M = int(grp['M'])
                            su = grp['su'].clone()
                            for local_i, eid in enumerate(ids):
                                a = alphas[int(eid)]
                                if a is None: continue
                                mul = a.float().repeat_interleave(128)
                                su[local_i] = (su[local_i].float() * mul).to(torch.float16)
                            grp['su'] = su.contiguous()
                info['stage3_scales'] = dict(train_windows=2, val_windows=1, seg_tr=512, seg_va=256,
                                             val_err_before=float(before), val_err_after=float(after),
                                             blocks_changed=int(blocks_changed))
                tensors = flat_layer(raw, dense, exp)
                # verify bytes unchanged before save
                new_info_bytes = sum(tensor_nbytes(t) for t in tensors.values())
                old_info_bytes = int(info['stored_bytes'])
                assert new_info_bytes == old_info_bytes, (tier, L, new_info_bytes, old_info_bytes)
                tmp = p.with_name(p.stem + '.tmp.safetensors')
                save_file(tensors, str(tmp), metadata={'welq_format': 'nemochonk_layer146',
                                                       'layer': str(L), 'info': json.dumps(info, sort_keys=True)})
                os.replace(tmp, p)
                # reload verify zero-pickle/tensor bytes/su finite
                raw2, dense2, exp2, info2 = read_layer_file(p)
                assert sum(quantized_entry_nbytes(e) for e in dense2.values()) == int(info2['dense_bytes'])
                for e in dense2.values():
                    if 'su' in e: assert torch.isfinite(e['su'].float()).all()
                for d in ('w1','w2'):
                    for grp in exp2[d].values():
                        assert torch.isfinite(grp['su'].float()).all()
                del raw2, dense2, exp2, tensors
            # record
            rec = dict(kind='block_scale_layer157', tier=tier, layer=L, spec=spec,
                       val_err_before=float(before), val_err_after=float(after),
                       val_reduction_pct=float(100.0 * (1.0 - after / max(before, 1e-30))),
                       accepted=bool(accepted), matrices_tuned=int(n_tuned),
                       blocks_changed=int(blocks_changed) if accepted else 0,
                       file_bytes=int(p.stat().st_size), file_sha256=C.sha256_file(p))
            C.append(C.RES / f'step3_scales_{C.TAG[tier]}.jsonl', rec)
            s = summary[tier]
            s['layers'] += 1
            s['accepted_layers'] += int(accepted)
            s['blocks_changed'] += rec['blocks_changed']
            s['matrices_tuned'] += int(n_tuned if accepted else 0)
            s['val_err_before'] += float(before); s['val_err_after'] += float(after)
            s['layer_recs'].append(dict(layer=L, accepted=accepted, before=float(before), after=float(after),
                                        blocks_changed=rec['blocks_changed']))
            print(f'[scales157:{tier}] L{L:02d} acc={accepted} val {before:.4e}->{after:.4e} '
                  f'red={rec["val_reduction_pct"]:.3f}% mats={n_tuned} blocks={rec["blocks_changed"]} '
                  f'wall={time.time()-tl:.1f}s', flush=True)
            del wq, raw, dense, exp, info, dense_alphas, exp_alphas
            gc.collect(); torch.cuda.empty_cache()
        del wsrc, htr_d, hva_d
        if spec['ffn_type'] == 'moe':
            del htr_e1, htr_e2, hva_e1, hva_e2
        gc.collect(); torch.cuda.empty_cache()
    for tier in tiers:
        s = summary[tier]
        rec = {k: v for k, v in s.items() if k != 'layer_recs'}
        rec['wall_s'] = round(time.time() - t0, 1)
        rec['val_reduction_pct'] = float(100.0 * (1.0 - rec['val_err_after'] / max(rec['val_err_before'], 1e-30)))
        C.append(C.RES / f'step3_scales_{C.TAG[tier]}.jsonl', rec)
        print('[scales157] SUMMARY', tier, json.dumps({k: rec[k] for k in ('accepted_layers','blocks_changed','matrices_tuned','val_reduction_pct','wall_s')}, sort_keys=True), flush=True)
    store.close_files()


if __name__ == '__main__':
    main()
