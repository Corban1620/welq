"""exp168 Step 1: single-pass 2.25/3.00 bpw Sage-A1.5 quantization build.

One shared streaming pass over cal_clean_sage_a15 H windows (142 x 2048 =
290,816 tokens): per layer capture teacher dense/expert Hessians, quantize ALL
dense projections + shared expert to H-weighted INT8 LDLQ+BCD (shared by both
tiers), preserve sensitive conv/norm/gate/router tensors raw BF16, allocate
routed experts per layer with a 6-source fairness x layer/direction
mean-normalized sensitivity score over exact 2.25/3.00 bpw byte budgets
(integer-rate ladder 2.0/2.5/3.0/3.5/4.0), quantize routed experts via WELQ
Col256 P2B16, and write zero-pickle safetensors layer files for both tiers.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, shutil, argparse, hashlib, types, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt118/scripts'),
                str(ROOT / 'exp_opt/exp_opt119/scripts'),
                str(ROOT / 'exp_opt/exp_opt120/scripts'),
                str(ROOT / 'exp_opt/exp_opt121/scripts'),
                str(ROOT / 'exp_opt/exp_opt123/scripts'),
                str(ROOT / 'exp_opt/exp_opt124/scripts'),
                str(ROOT / 'exp_opt/exp_opt125/scripts'),
                str(ROOT / 'exp_opt/exp_opt127/scripts'),
                str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file, load_file
import common168 as C


from welq.models.sage_a15_stream import SageA15StreamModel
from welq.quant.codec import Col256Codec
from common125 import quantize_experts125
from quant121 import gateup_H_eff, down_H_eff, N_PRIOR_DEFAULT
from int8_dense162 import prep_chol, int8_ldlq_bcd_rows, relative_err_h

DEV = torch.device('cuda:0')
GAMMAS = (0.35, 0.06)
BATCH_WIN = 4
LOGP = C.RES / 'step1_build168.log'
P2_CODEC = None

def log(msg, **kw):
    s = f'{time.strftime("%H:%M:%S")} [build168] {msg}'
    if kw: s += ' ' + json.dumps(kw, sort_keys=True)
    print(s, flush=True)
    with open(LOGP, 'a') as f: f.write(s + '\n')


def make_codecs(device=DEV):
    # reuse compiled exp149 viterbi extension if present
    bd = str(ROOT / 'exp_opt/exp_opt149/work/warehouse/extbuild_viterbi149')
    from welq.quant.codec import Col256Codec
    out = {}
    for r in (2.0, 2.5, 3.0, 3.5, 4.0):
        L = C.RATE_CODEC[r][2]; nl = C.RATE_CODEC[r][3]
        out[r] = Col256Codec(r, L, n_lut=nl, device=device, build_dir=bd, tb_mode=2)
    return out


class DenseHessCapture:
    def __init__(self, layer, L, device=DEV):
        self.layer = layer; self.L = L; self.device = device
        self.H = {}
        self.hooks = []
        lt = layer.block_type
        if lt == 'linear_attention':
            spec = {'linear_in': 'linear_attn.in_proj_qkv',
                    'linear_out': 'linear_attn.out_proj'}
        else:
            spec = {'attn_in': 'self_attn.q_proj', 'attn_out': 'self_attn.o_proj'}
        spec.update({'ffn_in': 'mlp.shared_expert.gate_proj',
                     'ffn_act': 'mlp.shared_expert.down_proj'})
        self.spec = spec
        for key, path in spec.items():
            mod = layer
            for part in path.split('.'):
                mod = getattr(mod, part)
            self.hooks.append(mod.register_forward_pre_hook(self._hook(key)))
    def _hook(self, key):
        def pre(mod, inp):
            x = inp[0].detach()
            if x.ndim > 2:
                x = x.reshape(-1, x.shape[-1])
            xf = x.float()
            g = xf.T @ xf
            cur = self.H.get(key)
            if cur is None:
                self.H[key] = g
            else:
                cur.add_(g)
            del x, xf, g
        return pre
    def finish(self, total_tokens):
        out = {}
        for k, v in self.H.items():
            out[k] = (v / float(total_tokens)).float().contiguous()
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self.H = {}
        return out


class ExpertHessCapture:
    def __init__(self, layer, device=DEV):
        self.layer = layer; self.device = device
        self.experts = layer.mlp.experts
        self.H_ex = torch.zeros((256, 2048, 2048), dtype=torch.float32, device=device)
        self.H_exd = torch.zeros((256, 512, 512), dtype=torch.float32, device=device)
        self.H_in = torch.zeros((2048, 2048), dtype=torch.float32, device=device)
        self.counts = np.zeros(256, dtype=np.int64)
        self.counts_bucket = np.zeros((6, 256), dtype=np.int64)
        self.cur_bucket = 0
        self._orig = self.experts.forward
        self._bind()
    def _bind(self):
        experts = self.experts; cap = self
        def custom_forward(_self, hidden_states, top_k_index, top_k_weights):
            with torch.no_grad():
                final = torch.zeros_like(hidden_states)
                xf = hidden_states.detach().float()
                if xf.numel():
                    cap.H_in.addmm_(xf.T, xf)
                fv = top_k_index.reshape(-1).long()
                bc = torch.bincount(fv, minlength=256).detach().cpu().numpy()
                np.add(cap.counts, bc, out=cap.counts)
                np.add(cap.counts_bucket[cap.cur_bucket], bc, out=cap.counts_bucket[cap.cur_bucket])
                del xf, fv, bc
                for e in torch.unique(top_k_index).tolist():
                    if e < 0 or e >= 256:
                        continue
                    pos, tidx = torch.where((top_k_index == e).T)
                    cur = hidden_states[tidx]
                    gate, up = F.linear(cur, experts.gate_up_proj[e]).chunk(2, dim=-1)
                    act = experts.act_fn(gate) * up
                    cf = cur.detach().float(); af = act.detach().float()
                    cap.H_ex[e].addmm_(cf.T, cf)
                    cap.H_exd[e].addmm_(af.T, af)
                    del cf, af
                    y = F.linear(act, experts.down_proj[e]) * top_k_weights[tidx, pos, None]
                    final.index_add_(0, tidx, y.to(final.dtype))
                    del tidx, pos, cur, gate, up, act, y
                return final
        self.experts.forward = types.MethodType(custom_forward, experts)
        self._custom = custom_forward
    def finish(self, total_tokens):
        counts = self.counts.copy()
        cnt = torch.from_numpy(counts.astype(np.float32)).to(self.device)
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16)
            c = cnt[e0:e1].clamp_min(1.0)[:, None, None]
            self.H_ex[e0:e1].div_(c)
            self.H_exd[e0:e1].div_(c)
            for e in range(e0, e1):
                if counts[e] == 0:
                    self.H_ex[e].zero_(); self.H_exd[e].zero_()
        self.H_in.div_(float(total_tokens))
        self.H_ex = self.H_ex.contiguous().float()
        self.H_exd = self.H_exd.contiguous().float()
        H_in = self.H_in.contiguous().float()
        self.experts.forward = self._orig
        # gdiag exactly as quant121.expert_gdiag over mean Hdn
        tr = self.H_exd.diagonal(dim1=-2, dim2=-1).mean(-1).float().cpu().numpy().astype(np.float64)
        tot = max(float(counts.sum()), 1.0)
        gdiag = float(np.sum((counts.astype(np.float64) / tot) * (counts.astype(np.float64) * tr)))
        return counts, self.counts_bucket.copy(), H_in, gdiag
    def free(self):
        try: self.experts.forward = self._orig
        except Exception: pass
        del self.H_ex, self.H_exd, self.H_in
        gc.collect(); torch.cuda.empty_cache()


def compute_scores_sage(Hgu, Hdn, Wgu, Wdn, counts_t, counts_bucket, Hin, gdiag,
                        dev=DEV, n_prior=N_PRIOR_DEFAULT):
    bc = np.asarray(counts_bucket, dtype=np.float64)
    p = bc / np.maximum(bc.sum(axis=1, keepdims=True), 1.0)
    fair = 0.5 * p.mean(axis=0) + 0.5 * p.max(axis=0)
    eg_all = np.zeros(256, dtype=np.float64)
    ed_all = np.zeros(256, dtype=np.float64)
    for b0 in range(0, 256, 32):
        ids = list(range(b0, min(256, b0 + 32)))
        Hg = gateup_H_eff(Hgu, ids, counts_t, Hin, dev, n_prior=n_prior)
        Wg = Wgu[ids].to(dev, dtype=torch.float32)
        eg = (torch.bmm(Wg, Hg) * Wg).sum(dim=(1, 2)).cpu().numpy()
        del Hg, Wg
        Hd = down_H_eff(Hdn, ids, counts_t, gdiag, dev)
        Wd = Wdn[ids].to(dev, dtype=torch.float32)
        ed = (torch.bmm(Wd, Hd) * Wd).sum(dim=(1, 2)).cpu().numpy()
        del Hd, Wd
        for i, e in enumerate(ids):
            eg_all[e] = float(eg[i]); ed_all[e] = float(ed[i])
        torch.cuda.empty_cache()
    meg = max(float(eg_all.mean()), 1e-30); med = max(float(ed_all.mean()), 1e-30)
    # layer/direction mean-normalized sensitivity
    sens = 0.5 * (eg_all / meg) + 0.5 * (ed_all / med)
    scores = fair * sens
    diag = dict(p_fair=fair.tolist(), eg=eg_all.tolist(), ed=ed_all.tolist(),
                mean_eg=meg, mean_ed=med)
    return scores, diag


def allocate_rates(U, scores, ladder, floor, caps=None):
    """Greedy 0.25-bpw-equivalent allocation; rates are integers in ladder; each
    next rung costs (bytes(r1)-bytes(r0))/UNIT_BYTES units. Returns rates list and
    exact used units == U."""
    rates = [float(floor)] * 256
    idx_of = {float(r): i for i, r in enumerate(ladder)}
    cur = [idx_of[float(floor)]] * 256
    caps = dict(caps or {})
    rc = collections.Counter(float(floor) for _ in range(256))
    remaining = int(U)
    while remaining > 0:
        best = None
        for e in range(256):
            i = cur[e]; r0 = float(ladder[i])
            for j in range(i + 1, len(ladder)):
                r1 = float(ladder[j])
                if r1 in caps and rc[r1] >= caps[r1]:
                    continue
                du = int(round((C.welq_rate_bytes(r1) - C.welq_rate_bytes(r0)) / C.UNIT_BYTES))
                if du <= 0 or du > remaining: continue
                gain = float(scores[e]) * (2.0 ** (-0.5 * r0) - 2.0 ** (-0.5 * r1))
                if gain <= 0: continue
                sc = gain / du
                if best is None or sc > best[0] + 1e-30:
                    best = (sc, e, j, du, r0, r1)
        if best is None:
            raise RuntimeError(f'allocation stuck remaining={remaining} rates={dict(rc)}')
        _, e, j, du, r0, r1 = best
        rc[r0] -= 1; rc[r1] += 1
        rates[e] = r1; cur[e] = j; remaining -= du
    counts = collections.Counter(str(r) for r in rates)
    exp_bytes = int(sum(C.welq_rate_bytes(r) for r in rates))
    assert sum(int(round((C.welq_rate_bytes(r) - C.welq_rate_bytes(floor)) / C.UNIT_BYTES)) for r in rates) == U
    return rates, dict(counts), exp_bytes


def quantize_dense_layer(layer, dense_hess, quant_map, dev=DEV):
    """H-weighted INT8 LDLQ+BCD dense projections; returns entries dict and chol cache stats."""
    out = {}
    chol_cache = {}
    recs = []
    for rel, hkey in quant_map.items():
        W = layer.get_parameter(rel).detach().float().contiguous()
        M, N = int(W.shape[0]), int(W.shape[1])
        H = dense_hess[hkey]
        if hkey not in chol_cache:
            chol_cache[hkey] = prep_chol(H, damp=1e-3)
            # relative_err uses raw H; fine
        Lc, Hd = chol_cache[hkey]
        t0 = time.time()
        q, s = int8_ldlq_bcd_rows(W, H, passes=2, damp=1e-3, chol=(Lc, Hd))
        relerr = relative_err_h(q, s, W, H)
        out[rel] = dict(kind='int8', q=q.contiguous(), scale=s.contiguous(), rel_err_h=relerr)
        recs.append(dict(rel=rel, M=M, N=N, bytes=int(q.numel() + s.numel() * 2),
                         rel_err_h=relerr, wall_s=round(time.time() - t0, 2)))
        del W, q, s
        torch.cuda.empty_cache()
    return out, recs


def save_layer(out_dir, L, lt, dense, raw, experts, meta):
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    info_dense = {}
    for rel, e in dense.items():
        kq = f'd|int8|{rel}|q'; ks = f'd|int8|{rel}|scale'
        tensors[kq] = e['q'].contiguous(); tensors[ks] = e['scale'].contiguous()
        info_dense[rel] = dict(kind='int8', q=kq, scale=ks, M=int(e['q'].shape[0]),
                               N=int(e['q'].shape[1]), rel_err_h=float(e.get('rel_err_h', 0.0)))
    raw_keys = []
    for rel, t in raw.items():
        kr = f'r|{rel}'
        tt = t.contiguous().cpu()
        tensors[kr] = tt
        raw_keys.append(dict(rel=rel, key=kr, dtype=str(tt.dtype).replace('torch.', ''), shape=list(tt.shape)))
    info_exp = {}
    for direction in ('gateup', 'down'):
        info_exp[direction] = {}
        for rate_s, g in experts[direction].items():
            base = f'e|{direction}|{rate_s}'
            ids = torch.tensor([int(x) for x in g['expert_ids']], dtype=torch.int32)
            tensors[f'{base}|ids'] = ids.contiguous()
            fields = {}
            for f in ('packed', 'su', 'sv', 'Delta'):
                kf = f'{base}|{f}'
                t = g[f]
                if torch.is_tensor(t): tt = t.contiguous().cpu()
                else: tt = torch.from_numpy(np.ascontiguousarray(t)).contiguous().cpu()
                if tt.dtype == torch.float32 and f in ('su', 'sv'):
                    tt = tt.to(torch.float16)
                tensors[kf] = tt; fields[f] = kf
            info_exp[direction][rate_s] = dict(ids_key=f'{base}|ids', fields=fields,
                expert_ids=[int(x) for x in g['expert_ids']], k=int(g['k']),
                k_alt=int(g.get('k_alt', 0)), L=int(g['L']), n_lut=int(g['n_lut']),
                bpw=float(g['bpw']), M=int(g['M']), N=int(g['N']),
                tb_mode=int(g.get('tb_mode', 2)), v2=bool(g.get('v2', True)),
                gammas=[float(x) for x in g.get('gammas', GAMMAS)])
    info = dict(format='welq_sage_a15_layer_v1', layer=int(L), type=lt,
                dense=info_dense, raw=raw_keys, experts=info_exp, meta=meta)
    md = {'info': json.dumps(info, sort_keys=True), 'format': 'welq_sage_a15_layer_v1'}
    path = out_dir / f'layer_{L:02d}.safetensors'
    tmp = out_dir / f'layer_{L:02d}.tmp.safetensors'
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tmp), metadata=md)
    os.replace(tmp, path)
    return path, int(path.stat().st_size), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-layers', type=int, default=40)
    ap.add_argument('--only-layer', type=int, default=-1)
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--skip-dense-quant', action='store_true', help='capture/experts test only (no dense save?)')
    args = ap.parse_args()
    t_all = time.time(); dev = torch.device(args.device)
    if args.reset:
        for t in C.TIERS:
            d = C.CKPT[t]
            if d.exists(): shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
        if LOGP.exists(): LOGP.unlink()
        for f in C.TMP.glob('build*'):
            if f.is_file(): f.unlink()
    for t in C.TIERS: C.CKPT[t].mkdir(parents=True, exist_ok=True)
    # load calibration windows (H): chat[:, :24] per source (120) + prose[:22] = 142
    z = np.load(C.CAL_NPZ)
    chat = z['chat']; prose = z['prose']
    cal_ids = np.concatenate([chat[:, :C.CHAT_H_WIN_PER_SOURCE, :].reshape(-1, C.WINDOW_LEN),
                              prose[:C.PROSE_H_WIN]], axis=0)
    assert cal_ids.shape == (C.H_WINDOWS, C.WINDOW_LEN), cal_ids.shape
    buckets = np.array([si for si in range(5) for _ in range(C.CHAT_H_WIN_PER_SOURCE)] +
                       [5 for _ in range(C.PROSE_H_WIN)], dtype=np.int64)
    # deterministic batches grouped by bucket, 4 windows each
    batches = []
    for b in range(6):
        win = [i for i in range(C.H_WINDOWS) if int(buckets[i]) == b]
        for j in range(0, len(win), BATCH_WIN):
            wid = win[j:j + BATCH_WIN]
            batches.append(dict(windows=wid, bucket=b))
    total_tokens = int(cal_ids.size)
    assert sum(len(x['windows']) for x in batches) == C.H_WINDOWS
    model = SageA15StreamModel(C.SRC, device=str(dev), dtype=torch.bfloat16, load_lm_head=False)
    # initial hidden stream CPU bf16 [142,2048,2048]
    t0 = time.time()
    ids_t = torch.from_numpy(cal_ids.astype(np.int64))
    cal_h = torch.empty((C.H_WINDOWS, C.WINDOW_LEN, C.HIDDEN), dtype=torch.bfloat16)
    for i in range(C.H_WINDOWS):
        cal_h[i] = model.embed_ids(ids_t[i:i + 1])[0].to('cpu', dtype=torch.bfloat16)
    model.embed_cpu = None  # free CPU embedding (1 GB) after init; not needed further
    gc.collect()
    log('cal hidden stream initialized', gib=round(cal_h.numel() * 2 / 2**30, 3), wall=round(time.time() - t0, 2))
    codecs = make_codecs(dev)
    log('codecs ready', rates=sorted(codecs))
    progress_path = C.TMP / 'build168_progress.json'
    start_layer = 0
    if progress_path.exists() and not args.reset:
        pr = json.loads(progress_path.read_text())
        start_layer = int(pr.get('next_layer', 0))
        log('resume', next_layer=start_layer)
        if start_layer > 0:
            # rebuild hidden stream through completed layers in BF16
            for L in range(start_layer):
                layer = model.load_layer(L)
                for bt in batches:
                    wid = bt['windows']; x = cal_h[wid].to(dev)
                    geom = model.make_batch_geometry(x, None)
                    y = model.forward_layer(layer, x, geom, L)
                    cal_h[wid] = y.to('cpu', dtype=torch.bfloat16)
                    del x, y
                model.release_layer(layer)
                log('resume hidden through layer', layer=L)
    layers_to_run = range(start_layer, C.N_LAYERS) if args.only_layer < 0 else [args.only_layer]
    for L in layers_to_run:
        if args.only_layer >= 0 and L < start_layer:
            pass
        tim = time.time(); lt = model.config.layer_types[L]
        # for only_layer single test, hidden stream must be current up to L; our test starts at 0 with max_layers
        log(f'=== LAYER {L} {lt}', elapsed=round(time.time() - t_all, 1))
        layer = model.load_layer(L)
        # hooks capture all calibration batches
        tcap0 = time.time()
        dcap = DenseHessCapture(layer, L, dev)
        ecap = ExpertHessCapture(layer, dev)
        for bi, bt in enumerate(batches):
            wid = bt['windows']; ecap.cur_bucket = int(bt['bucket'])
            x = cal_h[wid].to(dev)
            geom = model.make_batch_geometry(x, None)
            with torch.no_grad():
                y = model.forward_layer(layer, x, geom, L)
            cal_h[wid] = y.to('cpu', dtype=torch.bfloat16)
            del x, y, geom
            if (bi + 1) % 12 == 0:
                torch.cuda.synchronize()
                log(f'L{L} cal {bi+1}/{len(batches)} wall={time.time()-tcap0:.1f}s')
        torch.cuda.synchronize()
        dense_h = dcap.finish(total_tokens)
        counts_t, counts_bucket, Hin, gdiag = ecap.finish(total_tokens)
        Hgu = ecap.H_ex; Hdn = ecap.H_exd
        log(f'L{L} H captured', wall_s=round(time.time() - tcap0, 1),
            counts_sum=int(counts_t.sum()), nonzero=int((counts_t > 0).sum()),
            dead=int((counts_t == 0).sum()), gdiag=gdiag)
        # copy base weights off GPU before freeing layer
        sd = layer.state_dict()
        dense_map = {}
        if lt == 'linear_attention':
            dense_map = {'linear_attn.in_proj_qkv.weight': 'linear_in',
                         'linear_attn.in_proj_z.weight': 'linear_in',
                         'linear_attn.out_proj.weight': 'linear_out'}
        else:
            dense_map = {'self_attn.q_proj.weight': 'attn_in',
                         'self_attn.k_proj.weight': 'attn_in',
                         'self_attn.v_proj.weight': 'attn_in',
                         'self_attn.o_proj.weight': 'attn_out'}
        dense_map.update({'mlp.shared_expert.gate_proj.weight': 'ffn_in',
                          'mlp.shared_expert.up_proj.weight': 'ffn_in',
                          'mlp.shared_expert.down_proj.weight': 'ffn_act'})
        # raw tensors = all non-expert, non-quantized states
        raw = {}
        skip_expert = {'mlp.experts.gate_up_proj', 'mlp.experts.down_proj'}
        for k, v in sd.items():
            if k in skip_expert or k in dense_map:
                continue
            raw[k] = v.detach().to('cpu').contiguous().clone()
        Wgu = sd['mlp.experts.gate_up_proj'].detach().to(device='cpu', dtype=torch.bfloat16).contiguous().clone()
        Wdn = sd['mlp.experts.down_proj'].detach().to(device='cpu', dtype=torch.bfloat16).contiguous().clone()
        del sd
        # dense INT8 quantization (shared across tiers)
        td = time.time()
        dense_q, dense_recs = quantize_dense_layer(layer, dense_h, dense_map, dev)
        dense_bytes = sum(int(e['q'].numel() + e['scale'].numel() * 2) for e in dense_q.values())
        raw_bytes = sum(int(v.numel() * v.element_size()) for v in raw.values())
        log(f'L{L} dense INT8 done', wall_s=round(time.time() - td, 1), bytes=dense_bytes,
            raw_bytes=raw_bytes, mean_relerr=round(float(np.mean([r['rel_err_h'] for r in dense_recs])), 6))
        # layer no longer needed on GPU
        del layer; gc.collect(); torch.cuda.empty_cache()
        # allocator scores + rates for both tiers
        t1 = time.time()
        scores, fair_diag = compute_scores_sage(Hgu, Hdn, Wgu, Wdn, counts_t, counts_bucket,
                                                Hin, gdiag, dev)
        tiers_info = {}
        request_rates = {}
        tier_caps = {'2.25': {3.0: 64, 3.5: 16, 4.0: 8},
                     '3.00': {3.5: 32, 4.0: 16}}
        for tier, floor, U in (('2.25', 2.0, 256), ('3.00', 2.5, 448)):
            ladder = (2.0, 2.5, 3.0, 3.5, 4.0)
            rates, rcounts, exp_bytes = allocate_rates(U, scores, ladder, floor, tier_caps[tier])
            tiers_info[tier] = dict(rates=rates, rcounts=rcounts, exp_bytes=exp_bytes,
                                    floor=floor, units=U)
            for r in set(round(x, 2) for x in rates):
                request_rates[r] = True
        log(f'L{L} allocated', wall_s=round(time.time() - t1, 2),
            t225=tiers_info['2.25']['rcounts'], t300=tiers_info['3.00']['rcounts'])
        # quantize experts per tier via common125 (dedup shared rate groups manually)
        # Use a small cache keyed (direction, expert, rate) by running quantize_experts125
        # once per tier; overlap only if identical rate groups exist.
        tq = time.time()
        experts_by_tier = {}
        all_rms = []
        # dedup shared (direction,rate) groups that appear in both tiers with identical ids
        # simple approach: call per tier (W matrices small batches; P2B16 fast).
        for tier in ('2.25', '3.00'):
            rates = tiers_info[tier]['rates']
            ex_new, rms_all, wall_q, qrecs, diag = quantize_experts125(
                L, Wgu, Wdn, rates, Hgu, Hdn, counts_t, Hin, gdiag, codecs, dev,
                gammas=GAMMAS, n_prior=N_PRIOR_DEFAULT)
            eb = sum(int(sum(t.numel() * t.element_size() for t in
                             [g['packed'], g['su'], g['sv'], g['Delta']])) for dr in ex_new.values() for g in dr.values())
            expected_eb = int(tiers_info[tier]['exp_bytes'])
            if eb != expected_eb:
                log('WARN expert byte mismatch', tier=tier, eb=eb, expected=expected_eb)
            experts_by_tier[tier] = ex_new
            all_rms += list(rms_all)
            tiers_info[tier]['expert_bytes'] = eb
            tiers_info[tier]['expert_wall_s'] = round(wall_q, 2)
            tiers_info[tier]['mean_rms'] = round(float(np.mean(rms_all)), 6)
            tiers_info[tier]['max_rms'] = round(float(np.max(rms_all)), 6)
            del qrecs, diag
            gc.collect(); torch.cuda.empty_cache()
        log(f'L{L} experts quantized', wall_s=round(time.time() - tq, 1),
            t225=round(tiers_info['2.25']['expert_wall_s'], 1),
            t300=round(tiers_info['3.00']['expert_wall_s'], 1))
        # write both tiers
        for tier in ('2.25', '3.00'):
            meta = dict(tier=tier, layer=L, type=lt,
                        dense_bytes=int(dense_bytes), raw_bytes=int(raw_bytes),
                        expert_bytes=int(tiers_info[tier]['expert_bytes']),
                        total_bytes=int(dense_bytes + raw_bytes + tiers_info[tier]['expert_bytes']),
                        rate_counts=tiers_info[tier]['rcounts'],
                        rates=[float(x) for x in tiers_info[tier]['rates']],
                        counts_t=[int(x) for x in counts_t],
                        counts_bucket=counts_bucket.tolist(),
                        mean_rms=tiers_info[tier]['mean_rms'], max_rms=tiers_info[tier]['max_rms'],
                        gdiag=float(gdiag), n_prior=float(N_PRIOR_DEFAULT), gammas=list(GAMMAS),
                        dense_relerr_mean=float(np.mean([r['rel_err_h'] for r in dense_recs])),
                        dense_relerr_max=float(np.max([r['rel_err_h'] for r in dense_recs])),
                        dense_recs=dense_recs,
                        fairness_mean=float(np.mean(fair_diag['p_fair'])),
                        score_mean=float(np.mean(scores)), score_max=float(np.max(scores)),
                        cal_tokens=int(total_tokens), cal_windows=C.H_WINDOWS,
                        expert_wall_s=tiers_info[tier]['expert_wall_s'],
                        wall_s=round(time.time() - tim, 1), elapsed=round(time.time() - t_all, 1))
            path, fbytes, info = save_layer(C.CKPT[tier], L, lt, dense_q, raw,
                                            experts_by_tier[tier], meta)
            log(f'L{L} saved {tier}', bytes=fbytes, path=path.name)
        # free layer Hessians, advance hidden stream only once already done
        del Hgu, Hdn, Hin, dense_h, dense_q, raw, Wgu, Wdn, experts_by_tier
        ecap.free(); del ecap, dcap, scores, fair_diag
        gc.collect(); torch.cuda.empty_cache()
        progress_path.write_text(json.dumps(dict(next_layer=L + 1, wall_s=round(time.time() - t_all, 1)),
                                           indent=1, sort_keys=True))
        log(f'LAYER {L} DONE', wall_s=round(time.time() - tim, 1), elapsed=round(time.time() - t_all, 1))
        if args.max_layers and (L + 1 - start_layer) >= args.max_layers:
            break
    log('BUILD168 RUN DONE', wall_s=round(time.time() - t_all, 1))


if __name__ == '__main__':
    main()
