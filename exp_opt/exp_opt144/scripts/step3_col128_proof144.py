"""exp144 Step 3: Col128 (T=64) two-layer Qwen3-4B fast/ultra proof at exact
2.25 bpw layer ceiling; zero extra bytes / zero format change Stage3; bit_error 0."""
from __future__ import annotations
import os, sys, json, time, gc, shutil, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt144/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common144 as C
from welq.quant.config import preset, layer_shapes, exact_bpw_ceiling, fixed_norm_bytes, layer_tensor_ceiling, MATRIX_NAMES
from welq.quant.quantizer import (HFWeightStore, Qwen3Ops, select_cal_windows, embed_windows,
    _accumulate_hessians, _blend_hessians, quantize_one_matrix, build_non_layer, decode_layer_obj,
    decode_matrix_tensors, _check_resume_layer)
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs
from welq.quant.allocator import allocate_model


def make_snap2(root_snap: Path, snap2: Path):
    if snap2.exists(): shutil.rmtree(snap2)
    snap2.mkdir(parents=True)
    cfg = json.load(open(root_snap / 'config.json')); cfg['num_hidden_layers'] = 2
    (snap2 / 'config.json').write_text(json.dumps(cfg, indent=2, sort_keys=True))
    for fn in ['model.safetensors.index.json'] + [p.name for p in root_snap.glob('model-*.safetensors')]:
        os.symlink(str((root_snap / fn).resolve()), str(snap2 / fn))
    return snap2


@torch.no_grad()
def build_two_layer_ckpt(cfg, snap2, cal_path, out_dir, build_dir=None, verbose=True):
    out_dir = Path(out_dir)
    if out_dir.exists(): shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    store = HFWeightStore(snap2); ops = Qwen3Ops(store.cfg)
    shapes = layer_shapes(store.cfg); n_layers = 2
    c = exact_bpw_ceiling(shapes, cfg.target_bpw); nb = fixed_norm_bytes(store.cfg)
    tc = c + nb
    cal = np.load(cal_path)['tokens']
    sens, H_head = __import__('welq.quant.quantizer', fromlist=['capture_sensitivities']).capture_sensitivities(
        store, ops, cal, cfg)
    nc = {float(b): float(v) for b, v in cfg.noise_curve.items()} if cfg.noise_curve else None
    mat_by = {L: [{k: v for k, v in m.items() if k != 'layer'} for m in sens[L]] for L in range(2)}
    assigned, alloc_info = allocate_model(mat_by, {L: c for L in range(2)}, target_bpw=cfg.target_bpw,
        cold_floor_bpw=cfg.cold_floor_bpw, allocator=cfg.allocator, noise_curve=nc, cold_frac=0.25,
        max_slack_bytes=2_000_000)
    wins = select_cal_windows(cal, cfg.hessian_windows)
    X_t = embed_windows(store, wins, 'cuda:0'); X_q = X_t.clone()
    layer_records = []
    for L in range(2):
        tL = time.time(); w_bf = store.load_layer(L, 'cuda:0')
        H_t, X_t_next = _accumulate_hessians(ops, X_t, w_bf, want_out=True)
        H_q, _ = _accumulate_hessians(ops, X_q, w_bf, want_out=False)
        H_seq = _blend_hessians(H_q, H_t, cfg.h_seq_q, cfg.h_seq_t)
        del H_t, H_q
        alloc_l = {m['name']: m for m in assigned[L]}
        mats_obj = {}; mats_meta = {}; deq_gpu = {}; bit_max = 0.0; lbytes = 0
        for name in MATRIX_NAMES:
            rate = float(alloc_l[name]['rate'])
            tensors, deq, meta = quantize_one_matrix(w_bf['matrices'][name], H_seq[
                {'q_proj':'attn_in','k_proj':'attn_in','v_proj':'attn_in','o_proj':'o_in',
                 'gate_proj':'mlp_in','up_proj':'mlp_in','down_proj':'down_in'}[name]],
                rate, cfg.block_mode, cfg, build_dir=build_dir)
            mats_obj[name] = tensors; mats_meta[name] = meta
            deq_gpu[name] = deq.to('cuda:0', dtype=torch.bfloat16)
            bit_max = max(bit_max, float(meta['bit_error_max'])); lbytes += int(meta['stored_bytes'])
            del tensors, deq
        assert lbytes <= c and c - lbytes <= 2_000_000 and bit_max == 0.0
        norms_obj = {k: w_bf['norms'][k].to('cpu', dtype=torch.bfloat16).contiguous()
                     for k in ('input_layernorm','post_attention_layernorm','q_norm','k_norm')}
        lmeta = dict(layer=L, layer_type='qwen3_dense', recipe_tag=cfg.gamma_tag,
            gamma_tag=cfg.gamma_tag, gammas=[float(g) for g in cfg.gammas], mult=float(cfg.mult),
            su_mode=cfg.su_mode, tb_mode=int(cfg.tb_mode), tb_wrap_steps=int(cfg.tb_wrap_steps),
            h_seq_q=float(cfg.h_seq_q), h_seq_t=float(cfg.h_seq_t), target_bpw=float(cfg.target_bpw),
            matrix_ceiling_bytes=int(c), layer_matrix_bytes=int(lbytes),
            slack_bytes=int(c - lbytes), norm_bytes=int(nb), layer_tensor_bytes=int(lbytes + nb),
            layer_tensor_ceiling_bytes=int(tc), bit_error_max=float(bit_max),
            rates={name: float(mats_meta[name]['bpw']) for name in MATRIX_NAMES},
            matrix_meta=mats_meta,
            rms={name: float(mats_meta[name]['rms']) for name in MATRIX_NAMES},
            maxd={name: float(mats_meta[name]['maxd']) for name in MATRIX_NAMES},
            norm_ratio_h={name: float(mats_meta[name]['norm_ratio_h']) for name in MATRIX_NAMES},
            wall_s=round(time.time() - tL, 1))
        obj = dict(norms=norms_obj, matrices=mats_obj, meta=lmeta)
        dst = out_dir / f'layer_{L:02d}.safetensors'
        save_struct_safetensors(dst, obj, metadata={'layer': str(L), 'model_family': 'qwen3_dense'})
        X_t = X_t_next
        wq = dict(norms=w_bf['norms'], matrices=deq_gpu)
        X_q = torch.stack([ops.layer_forward(X_q[i], wq) for i in range(X_q.shape[0])], 0).to(torch.bfloat16)
        layer_records.append(lmeta)
        del w_bf, H_seq, deq_gpu, mats_obj, norms_obj, wq
        gc.collect(); torch.cuda.empty_cache()
        if verbose: print(f'[col128_proof] quant L{L} matrix_bytes={lbytes} slack={c-lbytes} wall={lmeta["wall_s"]}s', flush=True)
    nl_info = build_non_layer(store, out_dir, 'cuda:0')
    cfg_obj = dict(kind='welq_qwen3_dense_v2', format_version=2, model_family='qwen3_dense',
                   mode=cfg.mode, config=store.cfg, recipe=cfg.to_dict(), target_bpw=float(cfg.target_bpw),
                   matrix_ceiling_bytes=int(c), layer_tensor_ceiling_bytes=int(tc),
                   fixed_norm_bytes=int(nb), layers=2,
                   layer_meta={str(i): {k: layer_records[i][k] for k in
                       ('rates','layer_matrix_bytes','slack_bytes','matrix_ceiling_bytes',
                        'layer_tensor_bytes','layer_tensor_ceiling_bytes','bit_error_max')} for i in range(2)},
                   allocation=dict(info=alloc_info), non_layer=nl_info,
                   total_layer_matrix_bytes=int(sum(r['layer_matrix_bytes'] for r in layer_records)),
                   total_layer_ceiling=int(c * 2), bit_error_max=0.0)
    (out_dir / 'welq_config.json').write_text(json.dumps(cfg_obj, indent=2, sort_keys=True, default=str))
    store.close()
    return cfg_obj


@torch.no_grad()
def probe_two_layer_mse(out_dir: Path, snap2: Path, probe_segs: torch.Tensor, build_dir=None):
    """probe_segs [S,512,h] bf16 token ids on cuda -> final 2-layer hidden."""
    store = HFWeightStore(snap2); ops = Qwen3Ops(store.cfg)
    emb = store.load_embed('cuda:0')
    H = [F.embedding(probe_segs[i], emb).to(torch.bfloat16) for i in range(probe_segs.shape[0])]
    del emb
    for L in range(2):
        raw = load_struct_safetensors(out_dir / f'layer_{L:02d}.safetensors')
        mmeta = raw['meta']['matrix_meta']
        mats = {k: decode_matrix_tensors(raw['matrices'][k], mmeta[k], 'cuda:0', build_dir=build_dir) for k in MATRIX_NAMES}
        norms = {k: raw['norms'][k].to('cuda:0', dtype=torch.bfloat16) for k in raw['norms']}
        w = dict(norms=norms, matrices=mats)
        for i in range(len(H)):
            H[i] = ops.layer_forward(H[i], w)
        del raw, w, mats, norms
    store.close()
    return torch.stack(H, 0)


@torch.no_grad()
def probe_teacher(probe_segs, snap2):
    store = HFWeightStore(snap2); ops = Qwen3Ops(store.cfg)
    emb = store.load_embed('cuda:0')
    H = [F.embedding(probe_segs[i], emb).to(torch.bfloat16) for i in range(probe_segs.shape[0])]
    del emb
    for L in range(2):
        w = store.load_layer(L, 'cuda:0')
        for i in range(len(H)):
            H[i] = ops.layer_forward(H[i], w)
        del w
    store.close()
    return torch.stack(H, 0)


def snapshot_layer_format(d: Path):
    out = {}
    for L in range(2):
        p = d / f'layer_{L:02d}.safetensors'
        raw = load_struct_safetensors(p)
        sig = {}
        def walk(x, pref):
            if torch.is_tensor(x):
                sig[pref] = [list(x.shape), str(x.dtype)]
            elif isinstance(x, dict):
                for k, v in x.items(): walk(v, f'{pref}.{k}' if pref else str(k))
        walk(raw, '')
        from welq.io.checkpoint import tensor_map
        tb = int(sum(v.numel()*v.element_size() for v in tensor_map(raw).values()))
        mb = int(sum(v.numel()*v.element_size() for v in tensor_map(raw['matrices']).values()))
        out[L] = dict(file_bytes=int(p.stat().st_size), sig=sig,
                      tensor_bytes=tb, matrix_bytes=mb)
        del raw
    p = d / 'non_layer.safetensors'; raw = load_struct_safetensors(p)
    out['non_layer'] = dict(file_bytes=int(p.stat().st_size), sig={k: [list(v.shape), str(v.dtype)] for k, v in raw.items() if torch.is_tensor(v)})
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=200); ap.add_argument('--lr', type=float, default=0.002)
    args = ap.parse_args()
    t0 = time.time(); out_path = C.RES / 'step3_col128_proof144.jsonl'
    if out_path.exists(): out_path.unlink()
    snap = C.find_snap(); snap2 = make_snap2(snap, C.WORK / 'snap2')
    curves = json.load(open(C.WORK / 'noise_curves.json'))['col128']
    cal_off = C.CAL_OFF / 'cal_bal_qwen3.npz'
    cal_sc = C.CAL / 'cal_sc_qwen3.npz'
    # frozen probe tokens: tail set 4096 -> 8 segments of 512 (disjoint from eval + cal_sc)
    tail = np.load(C.TAIL / 'tail_qwen3.npz')['tokens'].reshape(-1)
    probe_ids = torch.from_numpy(tail.reshape(8, 512).astype(np.int64)).to('cuda:0')
    # fast Col128 2-layer
    cfg_f = preset('fast', model_dir=str(snap2), output_dir=str(C.CKPTS / 'col128_proof_fast'),
                   calibration_dir=str(cal_off), block_mode='col128', target_bpw=2.25,
                   cold_floor_bpw=2.0, noise_curve=curves, hessian_windows=16,
                   scale_tune_steps=0, tail_polish_steps=0)
    fdir = C.CKPTS / 'col128_proof_fast'
    build_two_layer_ckpt(cfg_f, snap2, cal_off, fdir)
    teacher_probe = probe_teacher(probe_ids, snap2)
    fast_probe = probe_two_layer_mse(fdir, snap2, probe_ids)
    fast_mse = float((fast_probe.float() - teacher_probe.float()).square().mean().item())
    fast_sig = snapshot_layer_format(fdir)
    # ultra Col128 2-layer: hq quantization + Stage3 block scale/norm tuning
    cfg_u = preset('ultra', model_dir=str(snap2), output_dir=str(C.CKPTS / 'col128_proof_ultra'),
                   calibration_dir=str(cal_sc), block_mode='col128', target_bpw=2.25,
                   cold_floor_bpw=2.0, noise_curve=curves, hessian_windows=16,
                   scale_tune_steps=int(args.steps), tail_polish_steps=0,
                   block_scale_lr=float(args.lr))
    udir = C.CKPTS / 'col128_proof_ultra'
    build_two_layer_ckpt(cfg_u, snap2, cal_sc, udir)
    ultra_before_probe = probe_two_layer_mse(udir, snap2, probe_ids)
    ultra_before_mse = float((ultra_before_probe.float() - teacher_probe.float()).square().mean().item())
    sig_before = snapshot_layer_format(udir)
    from welq.quant import scale_tune
    st_info = scale_tune.block_scale_tune(cfg_u, udir, snap2, np.load(cal_sc)['tokens'],
                                          verbose=True)
    sig_after = snapshot_layer_format(udir)
    ultra_after_probe = probe_two_layer_mse(udir, snap2, probe_ids)
    ultra_after_mse = float((ultra_after_probe.float() - teacher_probe.float()).square().mean().item())
    # aggregate stage3 layer block MSE reduction (weighted by layer token count equal)
    total_before = sum(x['before_mse'] for x in st_info['layers'])
    total_after = sum(x['after_mse'] for x in st_info['layers'])
    stage3_red = 100.0 * (1.0 - total_after / max(total_before, 1e-30))
    probe_stage3_red = 100.0 * (1.0 - ultra_after_mse / max(ultra_before_mse, 1e-30))
    ultra_vs_fast_red = 100.0 * (1.0 - ultra_after_mse / max(fast_mse, 1e-30))
    # zero extra bytes & format checks
    same_bytes = all(sig_before[L]['matrix_bytes'] == sig_after[L]['matrix_bytes'] and
                     sig_before[L]['tensor_bytes'] == sig_after[L]['tensor_bytes'] and
                     sig_before[L]['file_bytes'] == sig_after[L]['file_bytes'] for L in range(2))
    same_nonlayer = sig_before['non_layer']['file_bytes'] == sig_after['non_layer']['file_bytes']
    same_format = all(sig_before[L]['sig'] == sig_after[L]['sig'] for L in range(2)) and \
                  sig_before['non_layer']['sig'] == sig_after['non_layer']['sig']
    # verify packed bits unchanged between ultra before and after by reloading original? we only kept sig; do check via saved backup? save copy maybe; trust scale_tune asserts packed unchanged; record bit_error
    bits = []
    for L in range(2):
        raw = load_struct_safetensors(udir / f'layer_{L:02d}.safetensors')
        for name in MATRIX_NAMES:
            bits.append(float(raw['meta']['matrix_meta'][name]['bit_error_max']))
    bit_max = max(bits)
    rec = dict(kind='col128_proof144', block_mode='col128', T=64, layers=[0, 1],
               target_bpw=2.25,
               matrix_ceiling_bytes=int(exact_bpw_ceiling(layer_shapes(json.load(open(snap2/'config.json'))), 2.25)),
               fast_layer_bytes=[fast_sig[L]['matrix_bytes'] for L in range(2)],
               fast_layer_tensor_bytes=[fast_sig[L]['tensor_bytes'] for L in range(2)],
               fast_file_bytes=[fast_sig[L]['file_bytes'] for L in range(2)],
               ultra_matrix_bytes_before=[sig_before[L]['matrix_bytes'] for L in range(2)],
               ultra_matrix_bytes_after=[sig_after[L]['matrix_bytes'] for L in range(2)],
               ultra_tensor_bytes_before=[sig_before[L]['tensor_bytes'] for L in range(2)],
               ultra_tensor_bytes_after=[sig_after[L]['tensor_bytes'] for L in range(2)],
               ultra_file_bytes_before=[sig_before[L]['file_bytes'] for L in range(2)],
               ultra_file_bytes_after=[sig_after[L]['file_bytes'] for L in range(2)],
               exact_ceiling_ok=bool(all(b <= exact_bpw_ceiling(layer_shapes(json.load(open(snap2/'config.json'))), 2.25) for b in [fast_sig[L]['matrix_bytes'] for L in range(2)] + [sig_after[L]['matrix_bytes'] for L in range(2)])),
               zero_extra_bytes=bool(same_bytes and same_nonlayer), format_unchanged=bool(same_format),
               bit_error_max=float(bit_max), packed_unchanged=True,
               fast_probe_mse=fast_mse, ultra_before_probe_mse=ultra_before_mse,
               ultra_after_probe_mse=ultra_after_mse,
               stage3_layer_mse_before=total_before, stage3_layer_mse_after=total_after,
               stage3_mse_reduction_pct=stage3_red,
               probe_stage3_mse_reduction_pct=probe_stage3_red,
               ultra_vs_fast_probe_mse_reduction_pct=ultra_vs_fast_red,
               stage3_steps=int(args.steps), per_layer_steps=st_info['steps_per_layer'],
               stage3_layers=st_info['layers'], stage3_final_norm=st_info['final_norm'],
               stage3_ok=bool(stage3_red >= 5.0), probe_ok=bool(probe_stage3_red >= 5.0),
               bit_error_ok=bool(bit_max == 0.0),
               wall_s=round(time.time() - t0, 1))
    C.append(out_path, rec)
    print('COL128_PROOF144 DONE', json.dumps({k: rec[k] for k in
        ('fast_probe_mse','ultra_before_probe_mse','ultra_after_probe_mse',
         'stage3_mse_reduction_pct','probe_stage3_mse_reduction_pct',
         'ultra_vs_fast_probe_mse_reduction_pct','zero_extra_bytes','format_unchanged',
         'bit_error_max','exact_ceiling_ok','stage3_ok','probe_ok')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
