"""exp123 streaming cal_long capture + spine quantization helpers."""
from __future__ import annotations
import sys, os, time, math, gc, json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from stream121 import (build_batches, DiskStream, MemStream, init_streams_from_embeddings,
                       load_hidden_gpu, make_bf16_layer, make_packed_layer, run_layer_stream,
                       HessCapture, blend_quant_into_ht, CalLongNgramBF16, CalLongNgramNF4,
                       prep_batch, V118, BASE, HC, EOS, chk_tensor_bytes)
from welq.quant.spine import SPINE_DENSE_MAP
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, GAM_R0
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from packed118 import (to_packed_tensor, tensor_nbytes, quantize_int8_rows_packed,
                       layer_key_sets, load_base_keys)

class LayerCapture:
    """Captures expert H (via stream121.HessCapture) plus dense input Hessians
    from one BF16 layer pass over padded cal_long batches (valid-mask aware)."""
    def __init__(self, layer, device='cuda:0', layer_type='GDN'):
        self.layer = layer; self.device = torch.device(device); self.layer_type = layer_type
        self.cur_valid = [None]; self.dense = {}; self.hooks = []
        self.hess = HessCapture(device=device)

    def _mk_hook(self, key):
        def pre(mod, inp):
            v = self.cur_valid[0]
            x = inp[0].detach()
            x = x.reshape(-1, x.shape[-1]).float()
            if v is not None:
                assert x.shape[0] == v.numel(), (key, x.shape, v.numel(), tuple(inp[0].shape))
                x = x[v]
            if x.numel():
                g = x.T @ x
                if key in self.dense: self.dense[key].add_(g)
                else: self.dense[key] = g
                del g
            del x
        return pre

    def attach(self):
        layer = self.layer; lt = self.layer_type
        self.hess.attach(layer)
        if lt == 'GDN':
            targets = {'linear_attn.in_proj_qkv':'gdn_in', 'linear_attn.out_proj':'gdn_out'}
        else:
            targets = {'self_attn.q_proj':'qsa_q','self_attn.k_proj':'qsa_k','self_attn.v_proj':'qsa_v',
                       'self_attn.o_proj':'qsa_o','self_attn.indexer.index_qk_proj':'qsa_indexer'}
        for mpath,key in targets.items():
            mod = layer
            for part in mpath.split('.'): mod = getattr(mod, part)
            self.hooks.append(mod.register_forward_pre_hook(self._mk_hook(key)))
        shmod = layer.mlp.shared_expert.down_proj
        self.hooks.append(shmod.register_forward_pre_hook(self._mk_hook('shared_down')))

    def set_valid(self, valid):
        self.cur_valid[0] = valid
        if getattr(self.hess, 'experts', None) is not None:
            self.hess.experts._valid_t = valid

    def detach(self):
        for h in self.hooks:
            try: h.remove()
            except Exception: pass
        self.hooks = []
        self.hess.detach()

    def dense_means(self, n_valid):
        out = {k: (g / float(n_valid)).float() for k, g in self.dense.items()}
        out['layer_in'] = (self.hess.H_layer_in / float(n_valid)).float()
        return out

    def expert_means_gpu(self, n_valid):
        return self.hess.finish_means_gpu(n_valid)

    def counts(self):
        return self.hess.counts.astype(np.int64).copy()

    def free_sums(self):
        self.hess.free_sums(); self.dense.clear()

@torch.no_grad()
def capture_stream_pass(layer, input_stream, batches, config, rotary, layer_type,
                        output_stream=None, update=False, device='cuda:0', label='', log_every=40):
    cap = LayerCapture(layer, device=device, layer_type=layer_type)
    cap.attach()
    t0 = time.time(); n_valid = sum(b['n_valid'] for b in batches)
    for bi, bm in enumerate(batches):
        h = load_hidden_gpu(input_stream, bi, device).reshape(bm['B'], bm['Tmax'], 8192)
        valid = bm['valid'].to(device)
        cap.set_valid(valid)
        inp = prep_batch(bm, config, rotary, device)
        out = layer(h, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                    conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
        if update:
            assert output_stream is not None, 'update requires output_stream'
            output_stream.store(bi, out.to(torch.bfloat16))
        del h, valid, inp, out
        if log_every and (bi + 1) % log_every == 0:
            print(f'  {label} batch {bi+1}/{len(batches)} {time.time()-t0:.1f}s', flush=True)
    cap.detach()
    return cap, round(time.time() - t0, 2)

@torch.no_grad()
def forward_packed_stream(layer_data, input_output_stream, batches, config, rotary, weight_map,
                          layer_type=None, ngram_module=None, device='cuda:0',
                          compare_stream=None, label='', log_every=40):
    """Forward a packed candidate layer over X_q stream in-place; optionally accumulate
    hidden SQNR vs compare_stream (X_t next-layer hidden)."""
    L = int(layer_data['layer'])
    layer = make_packed_layer(L, layer_data, config, weight_map, ngram_module=ngram_module, device=device)
    t0 = time.time(); t_fwd = 0.0; sig = 0.0; err = 0.0
    for bi, bm in enumerate(batches):
        h = load_hidden_gpu(input_output_stream, bi, device).reshape(bm['B'], bm['Tmax'], 8192)
        inp = prep_batch(bm, config, rotary, device)
        tf = time.time()
        out = layer(h, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                    conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
        out = out.to(torch.bfloat16)
        t_fwd += time.time() - tf
        input_output_stream.store(bi, out)
        if compare_stream is not None:
            ht = load_hidden_gpu(compare_stream, bi, device).reshape(bm['B'], bm['Tmax'], 8192)
            of = out.float(); tfv = ht.float()
            sig += float((tfv * tfv).sum()); err += float(((of - tfv).square()).sum())
            del ht, of, tfv
        del h, inp, out
        if log_every and (bi + 1) % log_every == 0:
            print(f'  {label} batch {bi+1}/{len(batches)} {time.time()-t0:.1f}s', flush=True)
    del layer; gc.collect(); torch.cuda.empty_cache()
    if compare_stream is not None:
        sqnr = 10.0 * math.log10(sig / max(err, 1e-30))
        rms = 100.0 * math.sqrt(err / max(sig, 1e-30))
    else:
        sqnr = None; rms = None
    return dict(sqnr_db=(round(sqnr,4) if sqnr is not None else None),
                rms_pct=(round(rms,4) if rms is not None else None),
                forward_s=round(t_fwd,2), total_s=round(time.time()-t0,2))

@torch.no_grad()
def quantize_spine_layer(L, layer_type, keys, dense_seq, base_tensors, codec4, gammas):
    entries = {}; rms_all = []; wall_tot = 0.0; recs = []
    for rel in keys['welq']:
        fam, hkey = SPINE_DENSE_MAP[rel]
        W = base_tensors[rel]
        H = dense_seq[hkey].float().clone()
        d = H.diagonal().mean().clamp_min(1e-12)
        Hn = (H + 1e-6 * d * torch.eye(H.shape[0], dtype=torch.float32, device=H.device)).contiguous()
        t1 = time.time()
        r = quantize_welq_batch(W.float()[None].to(Hn.device), Hn[None], bpw=4.0,
                                n_lut=rate_n_lut(4.0), codec=codec4, blk=choose_blk(W.shape[1]), blk_out=128,
                                mult=1.04, p_bal=1.0, su_mode='blend05', gammas=tuple(gammas))
        st = r['stats']; assert st['bit_error_max'] == 0.0
        ws = time.time() - t1; wall_tot += ws
        M, N = int(W.shape[0]), int(W.shape[1])
        e = {'kind':'welq', 'packed':to_packed_tensor(r['packed']), 'su':r['su'].contiguous().cpu(),
             'sv':r['sv'].contiguous().cpu(), 'Delta':torch.tensor(st['Delta'], dtype=torch.float32),
             'M':M, 'N':N, 'k':int(codec4.k), 'L':int(codec4.L), 'n_lut':int(codec4.n_lut),
             'bpw':4.0, 'shape':list(W.shape)}
        nb = sum(tensor_nbytes(e[f]) for f in ('packed','su','sv','Delta'))
        assert nb == int(st['stored_bytes']) + 4, (nb, st['stored_bytes'])
        entries[rel] = e
        rms_all.extend([float(x) for x in st['rms']])
        recs.append(dict(kind='spine123', layer=L, key=rel, family=fam, codec='welq_col256', bpw=4.0,
                         stored_bytes=nb, rms=float(st['rms'][0]), bit_error_max=0.0, wall_s=round(ws,2)))
        del r, H, Hn
        gc.collect(); torch.cuda.empty_cache()
    for rel in keys['int8']:
        W = base_tensors[rel]
        t1 = time.time()
        qi, s16, deq, rec = quantize_int8_rows_packed(W)
        entries[rel] = {'kind':'int8', 'q':qi.contiguous(), 'scale':s16.contiguous(),
                        'M':int(W.shape[0]), 'N':int(W.shape[1]), 'shape':list(W.shape)}
        nb = tensor_nbytes(qi)+tensor_nbytes(s16)
        assert nb == rec['stored_bytes']
        rms_all.append(float(rec['rms'])); wall_tot += time.time()-t1
        recs.append(dict(kind='spine123', layer=L, key=rel, family='QSA_indexer', codec='int8_row', bpw=8.0,
                         stored_bytes=nb, rms=float(rec['rms']), bit_error_max=0.0, wall_s=round(time.time()-t1,3)))
    for rel in keys['raw']:
        t = base_tensors[rel]
        entries[rel] = {'kind':'raw', 'tensor':t.contiguous().cpu()}
    return entries, rms_all, round(wall_tot,2), recs
