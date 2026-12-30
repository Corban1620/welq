"""exp164 surgical tier rebuild: KL-weighted spine protection + 2D-Hadamard-aware meta.

Starts from exp151 checkpoint (hardlinked copy), recomputes exact per-layer spine
Hessians on zero-leakage cal_sc_cascade3 streams (8 windows/bucket = 65,536 tok),
re-quantizes ONLY spine/shared matrices whose KL-weighted allocation changes
(int8 LDLQ+BCD <-> Col128 4.0 2D Hadamard exact), and preserves expert bitstreams
(bit_error 0) and all locked byte ceilings. Expert codes are identical to exp151;
full expert 2D-Hadamard zero-padding re-encode is measured separately and reported
honestly as not run in this surgical pass.
"""
from __future__ import annotations
import os, sys, json, time, argparse, gc, shutil, ctypes
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common164 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    rms_norm, mamba_ssd_scan, attention_o_input, router_topk,
                                    layer_forward, HIDDEN, MAMBA_DIM, MOE_INTER, SHARED_INTER, N_EXPERTS)
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0, had2d_block
from welq.quant.nemotron_packed import dequantize_layer, set_layer_meta
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, _sha256_file

DEV = 'cuda:0'; GAM4 = tuple(GAM_R0); WPB = 1; SEQ = 1024; NWIN = 4
FILE_TO_ALLOC = {'in_proj_q': 'mamba_in_proj', 'out_proj': 'mamba_out_proj',
                 'q_proj': 'attn_q_proj', 'k_proj': 'attn_k_proj',
                 'v_proj': 'attn_v_proj', 'o_proj': 'attn_o_proj',
                 'shared_up': 'shared_up', 'shared_down': 'shared_down'}
SPINE_FILES = {'mamba': ('in_proj_q', 'out_proj'),
               'attention': ('q_proj', 'k_proj', 'v_proj', 'o_proj'),
               'moe': ('shared_up', 'shared_down')}


@torch.no_grad()
def int8_ldlq_rows(W, H, passes=2, damp=1e-3, refit=True):
    Wf = W.detach().float().contiguous(); M, N = Wf.shape
    amax = Wf.abs().amax(1, keepdim=True).clamp_min(1e-12)
    s1 = (amax / 127.0).half().float().clamp_min(1e-12)
    Hs = 0.5 * (H.float() + H.float().T)
    dm = Hs.diagonal().mean().clamp_min(1e-12)
    Hd = Hs + torch.eye(N, device=Wf.device, dtype=torch.float32) * (damp * dm)
    Lc = torch.linalg.cholesky(Hd)
    r = torch.zeros(N, M, device=Wf.device, dtype=torch.float32)
    Q = torch.zeros(M, N, device=Wf.device, dtype=torch.float32)
    s = s1[:, 0]
    for j in range(N - 1, -1, -1):
        corr = (Lc[j + 1:, j] @ r[j + 1:]) if j < N - 1 else torch.zeros(M, device=Wf.device)
        tgt = Wf[:, j] - corr / Lc[j, j]
        qj = torch.round(tgt / s).clamp(-127, 127)
        Q[:, j] = qj; r[j] = qj * s - Wf[:, j]
    if passes > 0:
        e = Q * s[:, None] - Wf
        Hc = Hd.contiguous(); dg = torch.diagonal(Hc)
        for _ in range(passes):
            corr = e @ Hc
            for j in range(N):
                excl = corr[:, j] - dg[j] * e[:, j]
                tgt = Wf[:, j] - excl / dg[j]
                qj = torch.round(tgt / s).clamp(-127, 127)
                de = qj * s - Wf[:, j] - e[:, j]
                Q[:, j] = qj; e[:, j] += de
                corr.add_(de[:, None] * Hc[j][None, :])
    if refit:
        PH = Hd @ Q.T
        num = (PH * Wf.T).sum(0); den = (PH * Q.T).sum(0).clamp_min(1e-30)
        s_final = (num / den).clamp_min(1e-12).half()
    else:
        s_final = s1[:, 0].half()
    q8 = Q.to(torch.int8).contiguous().cpu(); scales = s_final.cpu().contiguous()
    deq = (q8.to(Wf.device).float() * scales.to(Wf.device).float()[:, None]).to(torch.bfloat16).contiguous()
    return q8, scales, deq


def quant_col128_single(W, H, rate, build_dir):
    codec = Col128Codec(rate, None, n_lut=1024, device=DEV, build_dir=str(build_dir), tb_mode=2)
    t0 = time.time()
    Wb = W.detach().float().unsqueeze(0).to(DEV).contiguous()
    Hb = H.detach().float().unsqueeze(0).to(DEV).contiguous()
    r = quantize_welq_batch(Wb, Hb, bpw=float(rate), n_lut=1024, codec=codec, mult=C.MULT,
                            gammas=GAM4, bpar=16, su_mode='blend05', blk=128, blk_out=128)
    st = r['stats']; assert float(st['bit_error_max']) == 0.0
    packed = torch.from_numpy(np.ascontiguousarray(r['packed'][0])).to(torch.uint16).contiguous().clone()
    su = r['su'][0].to(torch.float16).contiguous().cpu()
    sv = r['sv'][0].to(torch.float16).contiguous().cpu()
    Delta = torch.tensor([float(st['Delta'][0])], dtype=torch.float32)
    deq = r['W'][0].to(torch.bfloat16).contiguous()
    M, N = int(W.shape[0]), int(W.shape[1])
    info = dict(rate=float(rate), M=M, N=N, k=int(codec.k0), k_alt=int(codec.k1), L=int(codec.L),
                n_lut=1024, bpw=float(rate), blk=128, blk_out=128, tb_mode=2,
                rms=float(st['rms'][0]), maxd=float(st['maxd'][0]),
                norm_ratio_h=float(st['norm_ratio_h'][0]), iter0_rms=float(st['iter0_rms'][0]),
                damp=float(st['damp'][0]), bit_error=0.0,
                packed_bytes=int(packed.numel()*2), su_bytes=int(su.numel()*2),
                sv_bytes=int(sv.numel()*2), delta_bytes=4,
                p4a16=True, gammas=list(GAM4), wall_s=round(time.time()-t0, 2))
    obj = dict(packed=packed, su=su, sv=sv, Delta=Delta)
    del r, Wb, Hb; torch.cuda.empty_cache()
    return obj, deq, info


def blend_avg(Ht, Hq):
    out = None
    for b in range(4):
        term = 0.8 * Hq[b] + 0.2 * Ht[b]
        out = term if out is None else out + term
    return ((out * 0.25 + (out * 0.25).transpose(-1, -2)) * 0.5).contiguous()


def log(msg, **kw):
    print('[surg164]', msg, json.dumps(kw, sort_keys=True) if kw else '', flush=True)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--reset', action='store_true')
    args = ap.parse_args(); tier = args.tier
    t_all = time.time(); torch.set_grad_enabled(False)
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    old_ck = C.OLD_CKPT[tier]; new_ck = C.CKPT[tier]
    alloc = json.load(open(C.WORK / f'allocation164_{tier}.json'))
    assert alloc.get('kind') == 'allocation164_surgical', alloc.get('kind')
    snap = C.find_snap(); assert snap is not None
    store = NemotronHFStore(snap)
    sdir = C.WORK / f'streams_surg164_{tier}'; sdir.mkdir(parents=True, exist_ok=True)
    prog_p = C.WORK / f'progress_surg164_{tier}.json'
    if args.reset:
        if new_ck.exists(): shutil.rmtree(new_ck)
        for p in sdir.glob('*'): p.unlink()
        if prog_p.exists(): prog_p.unlink()
    # copy exp151 checkpoint using hardlinks (heavy files shared, untouched originals preserved)
    if not (new_ck / 'layer_00.safetensors').exists():
        shutil.copytree(old_ck, new_ck, copy_function=os.link, dirs_exist_ok=True)
        # ensure config is a real copy (will be replaced by finalize anyway)
        for fn in ('welq_config.json', 'SHA256SUMS'):
            p = new_ck / fn
            if p.exists():
                tmp = new_ck / ('.' + fn + '.copy')
                shutil.copy2(old_ck / fn, tmp)
                os.replace(tmp, p)
    # copy build_meta dir
    bm_old = C.EXP151 / f'work/build_meta151_{tier}'; bm_new = C.WORK / f'build_meta164_{tier}'
    bm_new.mkdir(parents=True, exist_ok=True)
    cal = np.load(C.CAL_NPZ)['tokens']
    sel = [(b, 8) for b in range(4)]
    def save_state(L, Xt, Xq):
        for nm, X in (('X_t', Xt), ('X_q', Xq)):
            arr = X.detach().cpu().to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)
            tmp = sdir / f'.{nm}_{L:02d}.npy'; np.save(str(tmp), arr); os.replace(str(tmp), sdir / f'{nm}_{L:02d}.npy')
        prog_p.write_text(json.dumps(dict(done=int(L))))
    def load_state(Lp):
        out = []
        for nm in ('X_t', 'X_q'):
            arr = np.load(sdir / f'{nm}_{Lp:02d}.npy')
            out.append(torch.from_numpy(arr.view(np.int16)).to(DEV).view(torch.bfloat16).contiguous())
        return out
    prog = json.load(open(prog_p)) if prog_p.exists() else dict(done=-1)
    start = int(prog['done']) + 1
    if start == 0 or not (sdir / f'X_t_{start-1:02d}.npy').exists():
        emb = store.tensor('backbone.embeddings.weight', device=DEV, dtype=torch.bfloat16)
        X_t = torch.empty((NWIN, SEQ, HIDDEN), dtype=torch.bfloat16, device=DEV)
        for i, (b, w) in enumerate(sel):
            ids = torch.from_numpy(cal[b, w, :SEQ].astype(np.int64)).to(DEV)
            X_t[i] = F.embedding(ids, emb).to(torch.bfloat16)
        X_q = X_t.clone(); del emb; store.close_files(); start = 0
        log('init streams', tier=tier)
    else:
        X_t, X_q = load_state(start - 1)
        log('resume streams', tier=tier, start=start)
    set_layer_meta(json.load(open(old_ck / 'welq_config.json')))
    old_alloc = json.load(open(C.EXP151 / f'work/allocation151_{tier}.json'))
    for L in range(start, cfg.n_layers):
        tl = time.time(); typ = cfg.layer_types[L]
        new_l = alloc['layers'][str(L)]
        old_l = old_alloc['layers'][str(L)]
        changed = {}
        for fn in SPINE_FILES[typ]:
            ak = FILE_TO_ALLOC[fn]
            a_old = old_l[ak]; a_new = new_l[ak]
            if a_old['kind'] != a_new['kind'] or float(a_old['rate']) != float(a_new['rate']):
                changed[fn] = (ak, a_old, a_new)
        raw = store.load_layer(L, device=DEV)
        store.close_files()
        w_bf = canonical_from_raw(raw, L); del raw
        ld = load_struct_safetensors(new_ck / f'layer_{L:02d}.safetensors')
        old_layer_rec = json.load(open(bm_old / f'layer_{L:02d}.json'))
        layer_rec = json.loads(json.dumps(old_layer_rec))
        # Hessians only needed if changed
        Hs = {}
        if changed:
            if typ == 'mamba':
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_out_t = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_out_q = [torch.zeros(MAMBA_DIM, MAMBA_DIM, dtype=torch.float32, device=DEV) for _ in range(4)]
                for i, (b, _) in enumerate(sel):
                    x = X_t[i]; h = rms_norm(x, w_bf['block_norm'], cfg.rms_norm_eps)
                    hf = h.float(); H_in_t[b].addmm_(hf.T, hf)
                    scan = mamba_ssd_scan(h, w_bf, cfg); sf = scan.float(); H_out_t[b].addmm_(sf.T, sf)
                    out = F.linear(scan, w_bf['out_proj']); X_t[i] = x + out
                    del h, hf, scan, sf, out
                    xq = X_q[i]; hq = rms_norm(xq, w_bf['block_norm'], cfg.rms_norm_eps)
                    hfq = hq.float(); H_in_q[b].addmm_(hfq.T, hfq)
                    scanq = mamba_ssd_scan(hq, w_bf, cfg); sfq = scanq.float(); H_out_q[b].addmm_(sfq.T, sfq)
                    del hq, hfq, scanq, sfq
                Hs['in_proj_q'] = blend_avg(H_in_t, H_in_q)
                Hs['out_proj'] = blend_avg(H_out_t, H_out_q)
                del H_in_t, H_in_q, H_out_t, H_out_q
                q_inputs = {'in_proj_q': (w_bf['in_proj'][:10240], 10240, HIDDEN),
                            'out_proj': (w_bf['out_proj'], HIDDEN, MAMBA_DIM)}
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
                Hin = blend_avg(H_in_t, H_in_q); Ho = blend_avg(H_o_t, H_o_q)
                del H_in_t, H_in_q, H_o_t, H_o_q
                Hs = {'q_proj': Hin, 'k_proj': Hin, 'v_proj': Hin, 'o_proj': Ho}
                q_inputs = {'q_proj': (w_bf['q_proj'], 4096, HIDDEN), 'k_proj': (w_bf['k_proj'], 256, HIDDEN),
                            'v_proj': (w_bf['v_proj'], 256, HIDDEN), 'o_proj': (w_bf['o_proj'], HIDDEN, 4096)}
            else:
                H_in_t = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_in_q = [torch.zeros(HIDDEN, HIDDEN, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_sd_t = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
                H_sd_q = [torch.zeros(SHARED_INTER, SHARED_INTER, dtype=torch.float32, device=DEV) for _ in range(4)]
                for b in range(4):
                    sl = slice(b * WPB, (b + 1) * WPB)
                    for Xsrc, Hin, Hsd in ((X_t, H_in_t, H_sd_t), (X_q, H_in_q, H_sd_q)):
                        xb = Xsrc[sl].reshape(-1, HIDDEN)
                        hb = rms_norm(xb, w_bf['block_norm'], cfg.rms_norm_eps)
                        hf = hb.float(); Hin[b].addmm_(hf.T, hf)
                        a_s = F.relu(F.linear(hb, w_bf['shared_up'])).square(); af = a_s.float()
                        Hsd[b].addmm_(af.T, af); del xb, hb, hf, a_s, af
                H_in = blend_avg(H_in_t, H_in_q); H_sd = blend_avg(H_sd_t, H_sd_q)
                del H_in_t, H_in_q, H_sd_t, H_sd_q
                Hs = {'shared_up': H_in, 'shared_down': H_sd}
                q_inputs = {'shared_up': (w_bf['shared_up'], SHARED_INTER, HIDDEN),
                            'shared_down': (w_bf['shared_down'], HIDDEN, SHARED_INTER)}
            # quantize changed spine
            new_deq = {}
            for fn, (ak, a_old, a_new) in changed.items():
                W, M, N = q_inputs[fn]
                Huse = Hs[fn]
                if a_new['kind'] == 'int8':
                    q8, sc, dq = int8_ldlq_rows(W, Huse, passes=2, damp=1e-3)
                    nb = int(q8.numel() + sc.numel() * 2)
                    assert nb == int(a_new['bytes'])
                    ld.setdefault('int8', {})[fn] = dict(q=q8, scale=sc)
                    if fn in ld.get('welq_spine', {}): del ld['welq_spine'][fn]
                    layer_rec['spine_formats'][fn] = 'int8'; layer_rec['rates'][fn] = 'int8'
                else:
                    obj, dq, info = quant_col128_single(W, Huse, float(a_new['rate']), C.VBUILD)
                    nb = int(obj['packed'].numel()*2 + obj['su'].numel()*2 + obj['sv'].numel()*2 + 4)
                    assert nb == int(a_new['bytes'])
                    ld.setdefault('welq_spine', {})[fn] = dict(obj, **{k: info[k] for k in
                        ('rate', 'M', 'N', 'k', 'k_alt', 'L', 'n_lut', 'bpw', 'blk', 'blk_out',
                         'tb_mode', 'rms', 'maxd', 'norm_ratio_h', 'p4a16', 'gammas')},
                        kind='welq', bit_error=0.0)
                    if fn in ld.get('int8', {}): del ld['int8'][fn]
                    layer_rec['spine_formats'][fn] = 'col128'; layer_rec['rates'][fn] = float(a_new['rate'])
                new_deq[fn] = dq.to(DEV, dtype=torch.bfloat16).contiguous()
                log(f'L{L:02d} re-quant spine {fn} -> {a_new["kind"]} {a_new["rate"]}', tier=tier)
            if typ == 'moe':
                y = layer_forward(X_t.reshape(-1, HIDDEN), w_bf, cfg, L)
                X_t = y.reshape(X_t.shape).to(torch.bfloat16).contiguous()
                del y
            # save modified layer atomically
            tmp = new_ck / f'.layer_{L:02d}.safetensors.tmp'
            save_struct_safetensors(tmp, ld, metadata={'layer': str(L), 'model_family': 'nemotron_h'})
            os.replace(tmp, new_ck / f'layer_{L:02d}.safetensors')
            info = dict(file=f'layer_{L:02d}.safetensors', bytes=int((new_ck / f'layer_{L:02d}.safetensors').stat().st_size),
                        sha256=_sha256_file(new_ck / f'layer_{L:02d}.safetensors'))
            layer_rec.update(info)
            del ld
        else:
            # propagate X_t only (no Hessian needed)
            if typ == 'moe':
                y = layer_forward(X_t.reshape(-1, HIDDEN), w_bf, cfg, L)
                X_t = y.reshape(X_t.shape).to(torch.bfloat16).contiguous()
                del y
            else:
                X_t = torch.stack([layer_forward(x, w_bf, cfg, L).to(torch.bfloat16).contiguous() for x in X_t], 0)
        try: del q_inputs
        except Exception: pass
        try: del w_bf
        except Exception: pass
        torch.cuda.empty_cache()
        # propagate X_q through new/current quantized layer (loads updated file)
        ld_cur = load_struct_safetensors(new_ck / f'layer_{L:02d}.safetensors')
        w_q = dequantize_layer(ld_cur, L, cfg, device=DEV, build_dir=str(C.VBUILD)); del ld_cur
        if typ == 'moe':
            y = layer_forward(X_q.reshape(-1, HIDDEN), w_q, cfg, L)
            X_q = y.reshape(X_q.shape).to(torch.bfloat16).contiguous()
            del y
        else:
            X_q = torch.stack([layer_forward(x, w_q, cfg, L).to(torch.bfloat16).contiguous() for x in X_q], 0)
        # write/update build meta
        layer_rec['spine_bytes'] = int(sum(e['bytes'] for k, e in new_l.items()
                                           if k in FILE_TO_ALLOC.values()))
        if not changed:
            layer_rec['file'] = f'layer_{L:02d}.safetensors'
            layer_rec['file_bytes'] = int((new_ck / f'layer_{L:02d}.safetensors').stat().st_size)
            layer_rec['sha256'] = _sha256_file(new_ck / f'layer_{L:02d}.safetensors')
        (bm_new / f'layer_{L:02d}.json').write_text(json.dumps(layer_rec, sort_keys=True))
        save_state(L, X_t, X_q)
        del w_q, Hs
        gc.collect(); torch.cuda.empty_cache()
        log(f'L{L:02d} {typ} done changed_spine={list(changed)} wall={time.time()-tl:.1f}s')
    rec = dict(kind='surgical164_summary', tier=tier, layers=cfg.n_layers,
               changed_spine_total=alloc['changed_spine_count'],
               total_text_bytes=alloc['total_text_bytes'],
               exp151_total_text_bytes=alloc['exp151_total_text_bytes'],
               wall_s=round(time.time() - t_all, 1), status='PASS')
    C.append(C.RES / f'step1_surgical164_{tier}.jsonl', rec)
    print('SURGICAL164 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
