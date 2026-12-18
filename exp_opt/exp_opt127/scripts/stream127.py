"""exp127 streaming infrastructure for cal_bal_qwen4 (4 equal-token buckets).

Batches are built separately per bucket and tagged with bucket id 0..3 so that
counts per domain and dense/expert Hessians can be accounted with exact equal
per-bucket weight 0.25 (each bucket has exactly 200,000 valid tokens).  All
other helpers reuse exp121/exp123 stream implementations.
"""
from __future__ import annotations
import sys, os, time, math, gc, json
from pathlib import Path
from types import MethodType

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from stream121 import (DiskStream, MemStream, split_bytes_gpu, load_hidden_gpu,
                       init_streams_from_embeddings, prep_batch, make_bf16_layer,
                       run_layer_stream, HessCapture, blend_quant_into_ht, EOS, HC, HIDDEN, HC_DIM)
from stream123 import capture_stream_pass as _capture123, forward_packed_stream as _fwd123, LayerCapture as _LC123
from common127 import CAL_BAL, NGRAM_BAL_BF16, NGRAM_BAL_UNIQ, NGRAM_BAL_V2_TABLE, BUCKET_TARGET, DEV


def build_batches127(cal_path=CAL_BAL, max_padded=16000, max_batch=8, max_attn=25_000_000):
    """Deterministic right-padded batches over cal_bal_qwen4, grouped per bucket.
    Returns list of batch dicts in bucket order 0..3; each batch has keys compatible
    with stream121/stream123 plus 'bucket' in {0,1,2,3}."""
    d = torch.load(str(cal_path), map_location='cpu', weights_only=False)
    windows = d['windows']
    buckets = d['buckets'].tolist()
    assert len(windows) == len(buckets)
    all_batches = []
    for b in range(4):
        idxs = [i for i, bb in enumerate(buckets) if int(bb) == b]
        order = sorted(idxs, key=lambda i: (len(windows[i]), i))
        raw = []; cur = []; cur_tmax = 0
        for wi in order:
            L = len(windows[wi])
            cand_tmax = max(cur_tmax, L)
            cand_b = len(cur) + 1
            if cur and (cand_tmax * cand_b > max_padded or cand_b > max_batch
                        or cand_b * cand_tmax * cand_tmax > max_attn):
                raw.append(cur); cur = [wi]; cur_tmax = L
            else:
                cur.append(wi); cur_tmax = cand_tmax
        if cur:
            raw.append(cur)
        for wins in raw:
            B = len(wins); Tmax = max(len(windows[w]) for w in wins)
            ids = torch.full((B, Tmax), EOS, dtype=torch.long)
            am = torch.zeros((B, Tmax), dtype=torch.long)
            valid = np.zeros((B, Tmax), dtype=bool)
            for j, wi in enumerate(wins):
                L = len(windows[wi])
                ids[j, :L] = windows[wi]
                am[j, :L] = 1
                valid[j, :L] = True
            all_batches.append(dict(index=len(all_batches), bucket=int(b), wins=list(wins),
                                    lens=[int(len(windows[w])) for w in wins], B=B, Tmax=Tmax,
                                    ids=ids, am=am, valid_np=valid.reshape(-1),
                                    valid=torch.from_numpy(valid.reshape(-1)),
                                    n_valid=int(valid.sum()), n_tokens=B * Tmax))
    # hard assertion: every bucket has exactly BUCKET_TARGET valid tokens and 0 padded valid overlap
    for b in range(4):
        nv = sum(x['n_valid'] for x in all_batches if x['bucket'] == b)
        assert nv == BUCKET_TARGET, (b, nv, BUCKET_TARGET)
    return all_batches


class CalBalNgramBF16(torch.nn.Module):
    def __init__(self, device=DEV, dtype=torch.bfloat16):
        super().__init__()
        self.device = torch.device(device); self.dtype = dtype
        self.weight = torch.empty(0, dtype=torch.float16)
        self.uniq = np.load(str(NGRAM_BAL_UNIQ))
        self.table = np.load(str(NGRAM_BAL_BF16), mmap_mode='r')
        self.out_device = self.device

    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        flat = ngram_ids.reshape(-1).cpu().numpy()
        idx = np.searchsorted(self.uniq, flat)
        assert int(idx.max()) < len(self.uniq)
        assert np.array_equal(self.uniq[idx], flat), 'cal_bal bf16 ngram id missing'
        rows = np.asarray(self.table[idx])
        t = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*shp, 128)


class CalBalNgramV2(torch.nn.Module):
    """Compact cal_bal n-gram lookup using decoded WELQ-Engram-v2 bf16 rows."""
    def __init__(self, device=DEV, dtype=torch.bfloat16):
        super().__init__()
        self.device = torch.device(device); self.dtype = dtype
        self.weight = torch.empty(0, dtype=torch.float16)
        self.uniq = np.load(str(NGRAM_BAL_UNIQ))
        self.table = np.load(str(NGRAM_BAL_V2_TABLE), mmap_mode='r')
        self.out_device = self.device

    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        flat = ngram_ids.reshape(-1).cpu().numpy()
        idx = np.searchsorted(self.uniq, flat)
        assert int(idx.max()) < len(self.uniq)
        assert np.array_equal(self.uniq[idx], flat), 'cal_bal v2 ngram id missing'
        rows = np.asarray(self.table[idx])
        t = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*shp, 128)


class BucketHessCapture(HessCapture):
    """HessCapture that additionally records per-bucket routed assignment counts
    (4 x 256). Expert Hessian sums stay global (sum over all tokens); because each
    bucket has identical valid-token count, global_sum/total_tokens == 0.25*sum_b
    (bucket_sum_b/n_b) exactly (equal per-bucket Hessian weighting)."""
    def __init__(self, device=DEV):
        super().__init__(device=device)
        self.counts_bucket = np.zeros((4, 256), dtype=np.int64)
        self.H_layer_in_bucket = torch.zeros((4, 2048, 2048), dtype=torch.float32, device=torch.device(device))
        self.cur_bucket = 0

    def attach(self, layer=None):
        if layer is not None:
            self.layer = layer
        experts = self.layer.mlp.experts
        self.experts = experts
        H_ex = self.H_ex; H_exd = self.H_exd; H_in = self.H_layer_in
        H_in_b = self.H_layer_in_bucket
        counts_np = self.counts; counts_b = self.counts_bucket
        cap = self

        def custom_forward(self, hidden_states, top_k_index, top_k_weights):
            with torch.no_grad():
                final = torch.zeros_like(hidden_states)
                valid = getattr(self, '_valid_t', None)
                if valid is None:
                    valid = torch.ones(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
                xf = hidden_states.detach().float()
                xv = xf[valid]
                if xv.numel():
                    H_in.addmm_(xv.T, xv)
                    H_in_b[cap.cur_bucket].addmm_(xv.T, xv)
                fv = top_k_index[valid].reshape(-1).long()
                bc = torch.bincount(fv, minlength=256).detach().cpu().numpy()
                np.add(counts_np, bc, out=counts_np)
                np.add(counts_b[cap.cur_bucket], bc, out=counts_b[cap.cur_bucket])
                del xf, xv, fv, bc
                flat = top_k_index.reshape(-1)
                K = top_k_index.shape[1]
                for e in torch.unique(flat).tolist():
                    if e >= self.num_experts:
                        continue
                    pos, tidx = torch.where((top_k_index == e).T)
                    cur = hidden_states[tidx]
                    gate, up = torch.nn.functional.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
                    act = self.act_fn(gate) * up
                    vsel = valid[tidx]
                    if vsel.any():
                        cv = cur[vsel].detach().float()
                        av = act[vsel].detach().float()
                        H_ex[e].addmm_(cv.T, cv)
                        H_exd[e].addmm_(av.T, av)
                        del cv, av
                    y = torch.nn.functional.linear(act, self.down_proj[e]) * top_k_weights[tidx, pos, None]
                    final.index_add_(0, tidx, y.to(final.dtype))
                    del tidx, pos, cur, gate, up, act, y
                return final

        self._orig = experts.forward
        self._closed = custom_forward
        experts.forward = MethodType(custom_forward, experts)


class LayerCapture127:
    """Per-bucket dense + expert Hessian capture on cal_bal_qwen4 batches."""
    def __init__(self, layer, device=DEV, layer_type='GDN'):
        self.layer = layer; self.device = torch.device(device); self.layer_type = layer_type
        self.cur_valid = [None]; self.cur_bucket = 0
        self.dense_bucket = {}      # (key, bucket) -> sum x^T x
        self.n_valid_bucket = [0, 0, 0, 0]
        self.hooks = []
        self.hess = BucketHessCapture(device=device)

    def _mk_hook(self, key):
        def pre(mod, inp):
            v = self.cur_valid[0]; b = self.cur_bucket
            x = inp[0].detach()
            x = x.reshape(-1, x.shape[-1]).float()
            if v is not None:
                assert x.shape[0] == v.numel(), (key, x.shape, v.numel(), tuple(inp[0].shape))
                x = x[v]
            if x.numel():
                g = x.T @ x
                kb = (key, b)
                if kb in self.dense_bucket:
                    self.dense_bucket[kb].add_(g)
                else:
                    self.dense_bucket[kb] = g
                del g
            del x
        return pre

    def attach(self):
        layer = self.layer; lt = self.layer_type
        self.hess.attach(layer)
        if lt == 'GDN':
            targets = {'linear_attn.in_proj_qkv': 'gdn_in', 'linear_attn.out_proj': 'gdn_out'}
        else:
            targets = {'self_attn.q_proj': 'qsa_q', 'self_attn.k_proj': 'qsa_k',
                       'self_attn.v_proj': 'qsa_v', 'self_attn.o_proj': 'qsa_o',
                       'self_attn.indexer.index_qk_proj': 'qsa_indexer'}
        for mpath, key in targets.items():
            mod = layer
            for part in mpath.split('.'):
                mod = getattr(mod, part)
            self.hooks.append(mod.register_forward_pre_hook(self._mk_hook(key)))
        shmod = layer.mlp.shared_expert.down_proj
        self.hooks.append(shmod.register_forward_pre_hook(self._mk_hook('shared_down')))

    def set_valid(self, valid, bucket):
        self.cur_valid[0] = valid
        self.cur_bucket = int(bucket)
        self.hess.cur_bucket = int(bucket)
        if getattr(self.hess, 'experts', None) is not None:
            self.hess.experts._valid_t = valid

    def mark_bucket_valid(self, bucket, n_valid):
        self.n_valid_bucket[int(bucket)] += int(n_valid)

    def detach(self):
        for h in self.hooks:
            try:
                h.remove()
            except Exception:
                pass
        self.hooks = []
        self.hess.detach()

    def dense_means_equal(self):
        """0.25 * sum_b (bucket_sum_b / n_valid_b) for every dense Hessian key."""
        keys = sorted(set(k for (k, b) in self.dense_bucket))
        assert all(x > 0 for x in self.n_valid_bucket), self.n_valid_bucket
        out = {}
        for k in keys:
            acc = None
            for b in range(4):
                g = self.dense_bucket.get((k, b))
                if g is None:
                    g = torch.zeros_like(self.dense_bucket[(k, next(bb for bb in range(4) if (k, bb) in self.dense_bucket))])
                term = g.float() / float(self.n_valid_bucket[b])
                acc = term * 0.25 if acc is None else acc + term * 0.25
            out[k] = acc.float()
        # explicit equal-bucket layer_in Hessian 0.25 * sum_b (H_in_b / n_b)
        if getattr(self.hess, 'H_layer_in_bucket', None) is not None:
            acc = None
            for b in range(4):
                term = self.hess.H_layer_in_bucket[b].float() / float(self.n_valid_bucket[b])
                acc = term * 0.25 if acc is None else acc + term * 0.25
            out['layer_in'] = acc.float()
        return out

    def expert_means_gpu(self, n_valid_total):
        return self.hess.finish_means_gpu(n_valid_total)

    def counts_bucket(self):
        return self.hess.counts_bucket.astype(np.int64).copy()

    def counts(self):
        return self.hess.counts.astype(np.int64).copy()

    def free_sums(self):
        self.hess.free_sums()
        if getattr(self.hess, 'H_layer_in_bucket', None) is not None:
            del self.hess.H_layer_in_bucket
            self.hess.H_layer_in_bucket = None
        self.dense_bucket.clear()


@torch.no_grad()
def capture_stream_pass127(layer, input_stream, batches, config, rotary, layer_type,
                           output_stream=None, update=False, device=DEV, label='', log_every=100):
    cap = LayerCapture127(layer, device=device, layer_type=layer_type)
    cap.attach()
    t0 = time.time(); n_valid = sum(b['n_valid'] for b in batches)
    for bi, bm in enumerate(batches):
        h = load_hidden_gpu(input_stream, bi, device).reshape(bm['B'], bm['Tmax'], HC_DIM)
        valid = bm['valid'].to(device)
        bucket = int(bm['bucket'])
        cap.set_valid(valid, bucket)
        cap.mark_bucket_valid(bucket, bm['n_valid'])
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
def forward_packed_stream127(layer_data, input_output_stream, batches, config, rotary, weight_map,
                             ngram_module=None, device=DEV, compare_stream=None, label='', log_every=100):
    from stream121 import make_packed_layer
    L = int(layer_data['layer'])
    layer = make_packed_layer(L, layer_data, config, weight_map, ngram_module=ngram_module, device=device)
    t0 = time.time(); t_fwd = 0.0; sig = 0.0; err = 0.0
    for bi, bm in enumerate(batches):
        h = load_hidden_gpu(input_output_stream, bi, device).reshape(bm['B'], bm['Tmax'], HC_DIM)
        inp = prep_batch(bm, config, rotary, device)
        tf = time.time()
        out = layer(h, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                    conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
        out = out.to(torch.bfloat16)
        t_fwd += time.time() - tf
        input_output_stream.store(bi, out)
        if compare_stream is not None:
            ht = load_hidden_gpu(compare_stream, bi, device).reshape(bm['B'], bm['Tmax'], HC_DIM)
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
    return dict(sqnr_db=(round(sqnr, 4) if sqnr is not None else None),
                rms_pct=(round(rms, 4) if rms is not None else None),
                forward_s=round(t_fwd, 2), total_s=round(time.time() - t0, 2))
