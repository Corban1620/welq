"""exp140 Step 1: crash-resumable 52-layer WELQ-Nemotron-Cascade-3-30B-A3B 3.0bpw rebuild.

* FIXED mamba_ssd_scan, cal_sc_nemotron (50% on-policy + 50% cal_bal) zero-leakage windows.
* INT8 spine/shared; routed experts global allocation rates {2.0,2.5,3.0,3.5,4.0}
  (P4aB16 for <=3.0 bpw, P2B16 above; 2.0 only coldest dead experts with rms <= 0.40 enforced
  by automatic 2.5 fallback); H_seq = 0.80 H_q + 0.20 H_t equal 4-bucket average.
* Batched quantize_welq_batch per rate group; zero-pickle safetensors + atomic streams.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common140 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS,
                                    IN_PROJ_OUT, DT_ROWS, TOP_K)
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0
from welq.io.checkpoint import save_struct_safetensors, _sha256_file

DEV = 'cuda:0'
BD = str(C.WORK / 'extbuild_viterbi140')
BUILD_META = C.WORK / 'build_meta140'
STREAM_DIR = C.WORK / 'streams140'
GAM2 = (0.35, 0.06)
GAM4 = tuple(GAM_R0)


def log(msg, **kw):
    print('[build140]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


def int8_rows(W):
    Wf = W.float()
    amax = Wf.abs().amax(dim=1, keepdim=True)
    scale = (amax / 127.0).clamp_min(1e-12).half()
    q = torch.round(Wf / scale.float().clamp_min(1e-12)).clamp(-127, 127).to(torch.int8)
    deq = (q.float() * scale.float()).to(torch.bfloat16)
    return q.cpu().contiguous(), scale.squeeze(1).cpu().contiguous(), deq.contiguous()


def blend_avg(Ht, Hq):
    out = None
    for b in range(4):
        term = 0.8 * Hq[b] + 0.2 * Ht[b]
        out = term if out is None else out + term
    out = out * 0.25
    return ((out + out.transpose(-1, -2)) * 0.5).contiguous()


_codecs = {}


def get_codec(rate):
    r = round(float(rate), 2)
    if r not in _codecs:
        _codecs[r] = Col128Codec(r, None, n_lut=1024, device=DEV, build_dir=BD, tb_mode=2)
    return _codecs[r]


def save_layer_file(L, obj):
    BUILD_META.mkdir(parents=True, exist_ok=True)
    C.CKPT.mkdir(parents=True, exist_ok=True)
    tmp = C.CKPT / f'.layer_{L:02d}.safetensors.tmp'
    dst = C.CKPT / f'layer_{L:02d}.safetensors'
    info = save_struct_safetensors(tmp, obj, metadata={'layer': str(L), 'model_family': 'nemotron_h'})
    os.replace(tmp, dst)
    return dict(file=dst.name, bytes=int(dst.stat().st_size), n_tensors=info['n_tensors'],
                sha256=_sha256_file(dst))


def save_streams(X_t, X_q, L):
    STREAM_DIR.mkdir(parents=True, exist_ok=True)
    for name, X in (('X_t', X_t), ('X_q', X_q)):
        arr = X.detach().cpu().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
        tmp = STREAM_DIR / f'.{name}_{L:02d}.npy'
        np.save(str(tmp), arr)
        os.replace(str(tmp), STREAM_DIR / f'{name}_{L:02d}.npy')
    for name in ('X_t', 'X_q'):
        for f in STREAM_DIR.glob(f'{name}_*.npy'):
            try:
                ll = int(f.stem.split('_')[-1])
                if ll < L - 1:
                    f.unlink()
            except Exception:
                pass


def load_streams(L):
    out = []
    for name in ('X_t', 'X_q'):
        arr = np.load(STREAM_DIR / f'{name}_{L:02d}.npy')
        t = torch.from_numpy(arr.view(np.int16)).to(DEV).view(torch.bfloat16)
        out.append(t.contiguous())
    return out[0], out[1]


def quant_batch(direction, experts, W_batch, H_batch, rate, gammas, tag):
    """Run quantize_welq_batch on a batch of same-rate experts; returns list of (obj, deq, info)."""
    codec = get_codec(rate)
    B = len(experts)
    r = quantize_welq_batch(W_batch, H_batch, bpw=float(rate), n_lut=1024, codec=codec, mult=1.04,
                            gammas=gammas, bpar=16, su_mode='blend05', blk=128, blk_out=128)
    st = r['stats']
    assert float(st['bit_error_max']) == 0.0
    out = []
    for i, e in enumerate(experts):
        packed = torch.from_numpy(np.ascontiguousarray(r['packed'][i])).to(torch.uint16).contiguous()
        su = r['su'][i].to(torch.float16).contiguous()
        sv = r['sv'][i].to(torch.float16).contiguous()
        Delta = torch.tensor([float(st['Delta'][i])], dtype=torch.float32)
        deq = r['W'][i].to(torch.bfloat16)
        info = dict(rate=float(rate), M=int(r['stats']['M']), N=int(r['stats']['N']),
                    k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L), n_lut=1024,
                    bpw=float(rate), blk=128, blk_out=128, tb_mode=2,
                    rms=float(st['rms'][i]), maxd=float(st['maxd'][i]),
                    norm_ratio_h=float(st['norm_ratio_h'][i]),
                    iter0_rms=float(st['iter0_rms'][i]), damp=float(st['damp'][i]),
                    packed_bytes=int(packed.numel() * 2), su_bytes=int(su.numel() * 2),
                    sv_bytes=int(sv.numel() * 2), delta_bytes=4,
                    p4a16=bool(len(gammas) == 4), gammas=list(gammas),
                    wall_s=float(st.get('elapsed_s', {}).get('total', 0.0)))
        out.append((dict(packed=packed, su=su, sv=sv, Delta=Delta), deq, info))
    del r
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--win-per-bucket', type=int, default=8)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--reset', action='store_true')
    ap.add_argument('--max-layers', type=int, default=52)
    args = ap.parse_args()
    t_all = time.time()
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    alloc = json.load(open(C.WORK / 'allocation140.json'))
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None, 'BF16 snapshot missing'
    torch.set_grad_enabled(False)
    wpb = int(args.win_per_bucket); assert 1 <= wpb <= 24
    nwin = 4 * wpb
    C.CKPT.mkdir(parents=True, exist_ok=True)
    BUILD_META.mkdir(parents=True, exist_ok=True)
    if args.reset:
        for p in C.CKPT.iterdir():
            if p.is_file() or p.is_symlink(): p.unlink()
        for p in BUILD_META.glob('layer_*.json'): p.unlink()
        if STREAM_DIR.exists(): shutil.rmtree(STREAM_DIR)
        prog = C.WORK / 'progress140.json'
        if prog.exists(): prog.unlink()
        for p in (C.RES / 'step1_build140.jsonl',):
            if p.exists(): p.unlink()
    prog_path = C.WORK / 'progress140.json'
    prog = json.load(open(prog_path)) if prog_path.exists() else dict(done=-1, win_per_bucket=wpb)
    assert int(prog.get('win_per_bucket', wpb)) == wpb
    start = int(prog['done']) + 1
    store = NemotronHFStore(snap)
    cal = np.load(C.CAL / 'cal_sc_nemotron.npz')['tokens']
    sel = [(b, w) for b in range(4) for w in range(wpb)]
    if start == 0 or not (STREAM_DIR / f'X_t_{start-1:02d}.npy').exists():
        emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
        X_t = torch.empty((nwin, 2048, HIDDEN), dtype=torch.bfloat16, device=DEV)
        for i, (b, w) in enumerate(sel):
            ids = torch.from_numpy(cal[b, w].astype(np.int64)).to(DEV)
            X_t[i] = F.embedding(ids, emb).to(torch.bfloat16)
        del emb
        store.close_files()
        X_q = X_t.clone()
        start = 0
        log('initialized streams', windows=nwin, tokens=nwin * 2048)
    else:
        X_t, X_q = load_streams(start - 1)
        log('resumed streams', start=start, windows=nwin)
    torch.cuda.empty_cache()
    out_log = C.RES / 'step1_build140.jsonl'
    with open(out_log, 'a') as flog:
        for L in range(start, cfg.n_layers):
            tl = time.time()
            typ = cfg.layer_types[L]
            raw = store.load_layer(L, device=DEV)
            w_bf = canonical_from_raw(raw, L); del raw
            alloc_l = alloc['layers'][str(L)]
            layer_rec = dict(kind='build_layer140', layer=L, type=typ, rates={})
            obj = None
            if typ == 'mamba':
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_out_t = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_out_q = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=DEV) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X_t[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    hf = h.float(); H_in_t[b].addmm_(hf.T, hf)
                    scan = mamba_ssd_scan(h, w_bf, cfg)
                    sf = scan.float(); H_out_t[b].addmm_(sf.T, sf)
                    out = F.linear(scan, w_bf['out_proj'])
                    X_t[i] = x + out
                    del h, hf, scan, sf, out
                    xq = X_q[i]; hq = rms_norm(xq, w_bf['block_norm'], cfg.rms_norm_eps)
                    hfq = hq.float(); H_in_q[b].addmm_(hfq.T, hfq)
                    scanq = mamba_ssd_scan(hq, w_bf, cfg)
                    sfq = scanq.float(); H_out_q[b].addmm_(sfq.T, sfq)
                    del hq, hfq, scanq, sfq
                H_in = blend_avg(H_in_t, H_in_q); H_out = blend_avg(H_out_t, H_out_q)
                del H_in_t, H_in_q, H_out_t, H_out_q
                q_in, sc_in, deq_in = int8_rows(w_bf['in_proj'][:10240])
                q_out, sc_out, deq_out = int8_rows(w_bf['out_proj'])
                fixed = dict(norm=w_bf['block_norm'].cpu(), in_proj_dt=w_bf['in_proj'][10240:].cpu().contiguous(),
                             conv1d_w=w_bf['conv1d_w'].cpu(), conv1d_b=w_bf['conv1d_b'].cpu(),
                             dt_bias=w_bf['dt_bias'].cpu(), A_log=w_bf['A_log'].cpu(), D=w_bf['D'].cpu(),
                             mixer_norm=w_bf['mixer_norm'].cpu())
                obj = dict(fixed=fixed, int8=dict(in_proj_q=dict(q=q_in, scale=sc_in),
                                                 out_proj=dict(q=q_out, scale=sc_out)), welq={})
                w_q = dict(block_norm=w_bf['block_norm'], in_proj_q=deq_in,
                           in_proj_dt=w_bf['in_proj'][10240:].contiguous(),
                           conv1d_w=w_bf['conv1d_w'], conv1d_b=w_bf['conv1d_b'],
                           dt_bias=w_bf['dt_bias'], A_log=w_bf['A_log'], D=w_bf['D'],
                           mixer_norm=w_bf['mixer_norm'], out_proj=deq_out)
                for i in range(nwin):
                    x = X_q[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    scan = mamba_ssd_scan(h, w_q, cfg)
                    out = F.linear(scan, deq_out)
                    X_q[i] = x + out
                    del h, scan, out
                layer_rec['rates'] = {'in_proj_q': 'int8', 'out_proj': 'int8'}
                layer_rec['spine_bytes'] = int(q_in.numel() + sc_in.numel() * 2 + q_out.numel() + sc_out.numel() * 2)
                del H_in, H_out, w_q, deq_in, deq_out, q_in, sc_in, q_out, sc_out
            elif typ == 'attention':
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_o_t = [torch.zeros(4096, 4096, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_o_q = [torch.zeros(4096, 4096, dtype=torch.float32, device=DEV) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X_t[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    hf = h.float(); H_in_t[b].addmm_(hf.T, hf)
                    o = attention_o_input(h, w_bf, cfg); of = o.float(); H_o_t[b].addmm_(of.T, of)
                    out = F.linear(o, w_bf['o_proj']); X_t[i] = x + out
                    del h, hf, o, of, out
                    xq = X_q[i]; hq = rms_norm(xq, w_bf['block_norm'], cfg.rms_norm_eps)
                    hfq = hq.float(); H_in_q[b].addmm_(hfq.T, hfq)
                    oq = attention_o_input(hq, w_bf, cfg); ofq = oq.float(); H_o_q[b].addmm_(ofq.T, ofq)
                    del hq, hfq, oq, ofq
                H_in = blend_avg(H_in_t, H_in_q); H_o = blend_avg(H_o_t, H_o_q)
                del H_in_t, H_in_q, H_o_t, H_o_q
                fixed = dict(norm=w_bf['block_norm'].cpu())
                int8 = {}; deq_w = {}
                for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                    q, sc, deq = int8_rows(w_bf[name])
                    int8[name] = dict(q=q, scale=sc); deq_w[name] = deq
                obj = dict(fixed=fixed, int8=int8, welq={})
                w_q = dict(block_norm=w_bf['block_norm'], **deq_w)
                for i in range(nwin):
                    x = X_q[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    o = attention_o_input(h, w_q, cfg)
                    out = F.linear(o, w_q['o_proj']); X_q[i] = x + out
                    del h, o, out
                layer_rec['rates'] = {k: 'int8' for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}
                layer_rec['spine_bytes'] = int(sum(int8[k]['q'].numel() + int8[k]['scale'].numel() * 2 for k in int8))
                del H_in, H_o, w_q, deq_w, int8
            elif typ == 'moe':
                t_moe = time.time()
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_sd_t = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_sd_q = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
                hb_t = [None] * 4; hb_q = [None] * 4
                ti_t = [None] * 4; tw_t = [None] * 4
                ti_q = [None] * 4; tw_q = [None] * 4
                shared_out_t = [None] * 4; out_flat_t = [None] * 4
                for b in range(4):
                    sl = slice(b * wpb, (b + 1) * wpb)
                    xb_t = X_t[sl].reshape(-1, HIDDEN)
                    hbt = rms_norm(xb_t, w_bf['block_norm'], cfg.rms_norm_eps)
                    hf = hbt.float(); H_in_t[b].addmm_(hf.T, hf)
                    t_i, t_w = router_topk(hbt, w_bf['gate_w'], w_bf['gate_b'], cfg)
                    ti_t[b] = t_i; tw_t[b] = t_w
                    a_st = F.relu(F.linear(hbt, w_bf['shared_up'])).square()
                    af = a_st.float(); H_sd_t[b].addmm_(af.T, af)
                    shared_out_t[b] = F.linear(a_st, w_bf['shared_down'])
                    out_flat_t[b] = torch.zeros(xb_t.shape[0], HIDDEN, dtype=torch.float32, device=DEV)
                    hb_t[b] = hbt
                    del xb_t, hf, a_st, af
                    xb_q = X_q[sl].reshape(-1, HIDDEN)
                    hbq = rms_norm(xb_q, w_bf['block_norm'], cfg.rms_norm_eps)
                    hfq = hbq.float(); H_in_q[b].addmm_(hfq.T, hfq)
                    q_i, q_w = router_topk(hbq, w_bf['gate_w'], w_bf['gate_b'], cfg)
                    ti_q[b] = q_i; tw_q[b] = q_w
                    a_sq = F.relu(F.linear(hbq, w_bf['shared_up'])).square()
                    afq = a_sq.float(); H_sd_q[b].addmm_(afq.T, afq)
                    hb_q[b] = hbq
                    del xb_q, hfq, a_sq, afq
                H_in = blend_avg(H_in_t, H_in_q); H_sd = blend_avg(H_sd_t, H_sd_q)
                del H_in_t, H_in_q, H_sd_t, H_sd_q
                fixed = dict(norm=w_bf['block_norm'].cpu(), gate_w=w_bf['gate_w'].cpu(), gate_b=w_bf['gate_b'].cpu())
                q_su, sc_su, deq_su = int8_rows(w_bf['shared_up'])
                q_sd, sc_sd, deq_sd = int8_rows(w_bf['shared_down'])
                int8 = dict(shared_up=dict(q=q_su, scale=sc_su), shared_down=dict(q=q_sd, scale=sc_sd))
                # per-expert down Hessians (on CPU) + BF16 routed output accumulation for X_t
                H_acc_cpu = [None] * N_EXPERTS
                t_h0 = time.time()
                for e in range(N_EXPERTS):
                    Wu = w_bf['expert_up'][e]; Wd = w_bf['expert_down'][e]
                    H_acc = torch.zeros(MOE_INTER, MOE_INTER, dtype=torch.float32, device=DEV)
                    for b in range(4):
                        rows, ranks = torch.where(ti_t[b] == e)
                        if rows.numel():
                            he = hb_t[b].index_select(0, rows)
                            a = F.relu(F.linear(he, Wu)).square(); af = a.float()
                            H_acc.addmm_(af.T, af, alpha=0.05)
                            ye = F.linear(a, Wd)
                            ew = tw_t[b][rows, ranks].unsqueeze(1)
                            out_flat_t[b].index_add_(0, rows, ye.float() * ew)
                            del he, a, af, ye, ew
                        rows, ranks = torch.where(ti_q[b] == e)
                        if rows.numel():
                            he = hb_q[b].index_select(0, rows)
                            a = F.relu(F.linear(he, Wu)).square(); af = a.float()
                            H_acc.addmm_(af.T, af, alpha=0.20)
                            del he, a, af
                    H_acc_cpu[e] = H_acc.cpu(); del H_acc
                t_h1 = time.time()
                # update X_t (BF16) and free BF16 token state before quantization
                for b in range(4):
                    sl = slice(b * wpb, (b + 1) * wpb)
                    xb = X_t[sl].reshape(-1, HIDDEN)
                    out = out_flat_t[b].to(torch.bfloat16) + shared_out_t[b]
                    X_t[sl] = (xb + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
                    del xb, out
                del out_flat_t, shared_out_t, hb_t, ti_t, tw_t
                gc.collect(); torch.cuda.empty_cache()
                welq_up = {}; welq_dn = {}
                deq_up = [None] * N_EXPERTS; deq_dn = [None] * N_EXPERTS
                exp_meta = {}
                for e in range(N_EXPERTS):
                    exp_meta[str(e)] = dict(up=None, down=None)
                n_fallback = 0
                # ----- up matrices grouped by rate -----
                groups = {}
                for e in range(N_EXPERTS):
                    r = float(alloc_l[f'expert_up.{e}']['rate'])
                    groups.setdefault(r, []).append(e)
                for rate in sorted(groups):
                    gammas = GAM4 if rate <= 3.0 else GAM2
                    ids = groups[rate]
                    for bi in range(0, len(ids), args.batch):
                        be = ids[bi:bi + args.batch]; B = len(be)
                        Wb = torch.zeros((B, 1920, HIDDEN), dtype=torch.float32, device=DEV)
                        for i, e in enumerate(be):
                            Wb[i, :MOE_INTER, :] = w_bf['expert_up'][e].float()
                        Hb = H_in.unsqueeze(0).expand(B, -1, -1).contiguous()
                        tq = time.time()
                        outs = quant_batch('up', be, Wb, Hb, rate, gammas, f'L{L}.up')
                        del Wb, Hb
                        for i, e in enumerate(be):
                            o, deq, info = outs[i]
                            if rate == 2.0 and info['rms'] > 0.40:
                                # enforce max RMS <= 40%: re-quantize at 2.5
                                W1 = torch.zeros((1, 1920, HIDDEN), dtype=torch.float32, device=DEV)
                                W1[0, :MOE_INTER, :] = w_bf['expert_up'][e].float()
                                H1 = H_in.unsqueeze(0).contiguous()
                                o2, deq2, info2 = quant_batch('up', [e], W1, H1, 2.5, GAM4, f'L{L}.up.fb')[0]
                                del W1, H1
                                o, deq, info = o2, deq2, info2
                                info['fallback_from'] = 2.0
                                n_fallback += 1
                            welq_up[str(e)] = o
                            deq_up[e] = deq[:MOE_INTER].to(DEV).contiguous()
                            exp_meta[str(e)]['up'] = info
                            layer_rec['rates'][f'up.{e}'] = info['rate']
                        del outs
                        log(f'L{L:02d} up rate {rate} {bi+len(be)}/{len(ids)} wall {time.time()-tq:.1f}s', flush=True)
                # ----- down matrices grouped by rate -----
                groups = {}
                for e in range(N_EXPERTS):
                    r = float(alloc_l[f'expert_down.{e}']['rate'])
                    groups.setdefault(r, []).append(e)
                for rate in sorted(groups):
                    gammas = GAM4 if rate <= 3.0 else GAM2
                    ids = groups[rate]
                    for bi in range(0, len(ids), args.batch):
                        be = ids[bi:bi + args.batch]; B = len(be)
                        Wb = torch.zeros((B, HIDDEN, 1920), dtype=torch.float32, device=DEV)
                        Hb = torch.zeros((B, 1920, 1920), dtype=torch.float32, device=DEV)
                        for i, e in enumerate(be):
                            Wb[i, :, :MOE_INTER] = w_bf['expert_down'][e].float()
                            Hacc = H_acc_cpu[e].to(DEV)
                            Hb[i, :MOE_INTER, :MOE_INTER] = Hacc
                            dmean = Hacc.diagonal().mean().clamp_min(1e-12)
                            Hb[i, MOE_INTER:, MOE_INTER:] = torch.eye(64, dtype=torch.float32, device=DEV) * (dmean * 1e-2)
                            del Hacc
                        tq = time.time()
                        outs = quant_batch('down', be, Wb, Hb, rate, gammas, f'L{L}.down')
                        del Wb, Hb
                        for i, e in enumerate(be):
                            o, deq, info = outs[i]
                            if rate == 2.0 and info['rms'] > 0.40:
                                W1 = torch.zeros((1, HIDDEN, 1920), dtype=torch.float32, device=DEV)
                                W1[0, :, :MOE_INTER] = w_bf['expert_down'][e].float()
                                H1 = torch.zeros((1, 1920, 1920), dtype=torch.float32, device=DEV)
                                Hacc = H_acc_cpu[e].to(DEV)
                                H1[0, :MOE_INTER, :MOE_INTER] = Hacc
                                dmean = Hacc.diagonal().mean().clamp_min(1e-12)
                                H1[0, MOE_INTER:, MOE_INTER:] = torch.eye(64, dtype=torch.float32, device=DEV) * (dmean * 1e-2)
                                del Hacc
                                o2, deq2, info2 = quant_batch('down', [e], W1, H1, 2.5, GAM4, f'L{L}.down.fb')[0]
                                del W1, H1
                                o, deq, info = o2, deq2, info2
                                info['fallback_from'] = 2.0
                                n_fallback += 1
                            welq_dn[str(e)] = o
                            deq_dn[e] = deq[:, :MOE_INTER].to(DEV).contiguous()
                            exp_meta[str(e)]['down'] = info
                            layer_rec['rates'][f'down.{e}'] = info['rate']
                        del outs
                        log(f'L{L:02d} down rate {rate} {bi+len(be)}/{len(ids)} wall {time.time()-tq:.1f}s', flush=True)
                del H_acc_cpu, w_bf
                w_bf = None
                gc.collect(); torch.cuda.empty_cache()
                obj = dict(fixed=fixed, int8=int8, welq={'expert_up': welq_up, 'expert_down': welq_dn})
                layer_rec['expert_meta'] = exp_meta
                layer_rec['spine_bytes'] = int(q_su.numel() + sc_su.numel() * 2 + q_sd.numel() + sc_sd.numel() * 2)
                layer_rec['expert_wall_s'] = round(time.time() - t_moe, 1)
                layer_rec['hessian_wall_s'] = round(t_h1 - t_h0, 1)
                layer_rec['rms_fallback_count'] = n_fallback
                # X_q update through quantized MoE
                for b in range(4):
                    sl = slice(b * wpb, (b + 1) * wpb)
                    hbq = hb_q[b]
                    outq = torch.zeros(hbq.shape[0], HIDDEN, dtype=torch.float32, device=DEV)
                    for e in range(N_EXPERTS):
                        rows, ranks = torch.where(ti_q[b] == e)
                        if rows.numel() == 0: continue
                        he = hbq.index_select(0, rows)
                        a = F.relu(F.linear(he, deq_up[e])).square()
                        ye = F.linear(a, deq_dn[e])
                        ew = tw_q[b][rows, ranks].unsqueeze(1)
                        outq.index_add_(0, rows, ye.float() * ew)
                        del he, a, ye, ew
                    a_s = F.relu(F.linear(hbq, deq_su)).square()
                    ys = F.linear(a_s, deq_sd)
                    xbq = X_q[sl].reshape(-1, HIDDEN)
                    out = outq.to(torch.bfloat16) + ys
                    X_q[sl] = (xbq + out).to(torch.bfloat16).reshape(wpb, 2048, HIDDEN)
                    del outq, a_s, ys, xbq, out
                del hb_q, ti_q, tw_q, deq_up, deq_dn, deq_su, deq_sd
                del H_in, H_sd, q_su, sc_su, q_sd, sc_sd, int8
            else:
                raise ValueError(typ)
            if w_bf is not None: del w_bf
            store.close_files()
            gc.collect(); torch.cuda.empty_cache()
            info = save_layer_file(L, obj)
            del obj
            layer_rec.update(file=info['file'], file_bytes=info['bytes'], n_tensors=info['n_tensors'],
                             sha256=info['sha256'], wall_s=round(time.time() - tl, 1))
            (BUILD_META / f'layer_{L:02d}.json').write_text(json.dumps(layer_rec, sort_keys=True))
            save_streams(X_t, X_q, L)
            prog = dict(done=L, win_per_bucket=wpb, windows=nwin, tokens=nwin * 2048,
                        last_file=info['file'], ts=time.time())
            tmp = C.WORK / '.progress140.json.tmp'; tmp.write_text(json.dumps(prog, sort_keys=True))
            os.replace(tmp, prog_path)
            flog.write(json.dumps(layer_rec, sort_keys=True) + '\n'); flog.flush()
            log(f'L{L:02d} {typ} done', wall=round(time.time() - tl, 1), file_bytes=info['bytes'])
            del layer_rec
            if L + 1 >= args.max_layers: break
    rec = dict(kind='build_summary140', layers=int(prog['done']) + 1, windows=nwin,
               tokens=nwin * 2048, wall_s=round(time.time() - t_all, 1), status='PASS')
    C.append(C.RES / 'step1_build140_summary.jsonl', rec)
    print('BUILD140 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
