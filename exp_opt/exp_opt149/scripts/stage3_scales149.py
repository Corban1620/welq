"""exp149 Step 2 Stage3a: propagated block-scale tuning (`tune_block_scales`).

Sequentially propagates the frozen calibration windows through the quantized
checkpoint. For each layer:
  * captures actual quantized-module inputs and outputs on the disjoint train
    windows and computes per-128-output-row block least-squares scales against
    the BF16 teacher modules (spine dense, shared expert, and all routed experts);
  * applies the candidate block scales to the existing fp16 `su` tensors only
    (no code changes, no dtype/shape/byte change);
  * validation-gates the full layer output MSE against the BF16 teacher layer on
    disjoint validation windows, reverting any layer that does not improve;
  * propagates quantized hidden states through the accepted layer to the next.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np
import torch
import torch.nn.functional as F
import common149 as C
from stream149 import CalScNgramBF16, CalScNgramV2
from stream121 import make_bf16_layer, make_packed_layer, prep_batch, HC, HC_DIM, EOS
from packed118 import count_layer_tensor_bytes
import packed118, qwen4_packed118
from decode_v2_127 import decode_layer_state_v2

packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)
qwen4_packed118.decode_layer_state = lambda layer_data, device='cuda:0': decode_layer_state_v2(layer_data, device=device)

SPINE_PATHS = {
    'linear_attn.in_proj_qkv.weight': 'linear_attn.in_proj_qkv',
    'linear_attn.in_proj_z.weight': 'linear_attn.in_proj_z',
    'linear_attn.out_proj.weight': 'linear_attn.out_proj',
    'self_attn.q_proj.weight': 'self_attn.q_proj',
    'self_attn.k_proj.weight': 'self_attn.k_proj',
    'self_attn.v_proj.weight': 'self_attn.v_proj',
    'self_attn.o_proj.weight': 'self_attn.o_proj',
    'mlp.shared_expert.gate_proj.weight': 'mlp.shared_expert.gate_proj',
    'mlp.shared_expert.up_proj.weight': 'mlp.shared_expert.up_proj',
    'mlp.shared_expert.down_proj.weight': 'mlp.shared_expert.down_proj',
}


def get_mod(layer, path):
    m = layer
    for p in path.split('.'):
        m = getattr(m, p)
    return m


def load_pt_layer(pt_dir, L):
    return torch.load(str(Path(pt_dir) / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)


def make_batch(window, bucket, seg=1024):
    ids = torch.tensor(np.asarray(window[:seg], dtype=np.int64))[None, :]
    am = torch.ones_like(ids); valid = torch.ones(ids.numel(), dtype=torch.bool)
    return dict(ids=ids, am=am, valid=valid, valid_np=valid.numpy(), B=1, Tmax=ids.shape[1],
                n_valid=int(ids.numel()), n_tokens=int(ids.numel()), bucket=int(bucket),
                wins=[], lens=[ids.shape[1]])


@torch.no_grad()
def embed_windows(windows, ckpt_pt, dev):
    arr = np.memmap(str(Path(ckpt_pt) / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
    X = []
    for w in windows:
        ids_np = np.asarray(w[:1024], dtype=np.int64)
        emb_np = np.asarray(arr[ids_np]).copy()
        emb = torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
        X.append(emb.repeat(1, 1, HC).contiguous().to(torch.bfloat16))
        del emb, emb_np
    del arr
    return X


@torch.no_grad()
def layer_forward(layer, x, inp):
    return layer(x, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                 conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])


def apply_spine_scales(qlayer, ld, alphas, rel, mod_path):
    """alphas: float tensor/list [nb]. Scale decoded weight rows + update ld su."""
    mod = get_mod(qlayer, mod_path)
    W = mod.weight
    M = int(W.shape[0]); nb = M // 128
    a = torch.as_tensor(alphas, dtype=torch.float32, device=W.device)
    with torch.no_grad():
        for b in range(nb):
            ab = a[b]
            if abs(float(ab.item()) - 1.0) > 1e-6:
                W[b * 128:(b + 1) * 128].mul_(ab.to(W.dtype))
    e = ld['tensors'][rel]
    orig_shape = e['su'].shape
    su = e['su'].clone().reshape(-1)
    assert su.numel() == M, (rel, su.shape, M)
    suf = su.float()
    for b in range(nb):
        ab = float(a[b].item())
        if abs(ab - 1.0) > 1e-6:
            suf[b * 128:(b + 1) * 128] *= ab
    e['su'] = suf.to(torch.float16).reshape(orig_shape).contiguous()
    return int(sum(1 for b in range(nb) if abs(float(a[b].item()) - 1.0) > 1e-6))


def apply_expert_scales(qlayer, ld, alpha_gu, alpha_dn):
    """alpha_gu [256,8], alpha_dn [256,16] (numpy or tensor). Update decoded weights + ld su."""
    ex = qlayer.mlp.experts
    ag = torch.as_tensor(alpha_gu, dtype=torch.float32, device=ex.gate_up_proj.device)
    ad = torch.as_tensor(alpha_dn, dtype=torch.float32, device=ex.down_proj.device)
    with torch.no_grad():
        for e in range(256):
            for b in range(8):
                ab = ag[e, b]
                if abs(float(ab.item()) - 1.0) > 1e-6:
                    ex.gate_up_proj[e, b * 128:(b + 1) * 128, :].mul_(ab.to(ex.gate_up_proj.dtype))
            for b in range(16):
                ab = ad[e, b]
                if abs(float(ab.item()) - 1.0) > 1e-6:
                    ex.down_proj[e, b * 128:(b + 1) * 128, :].mul_(ab.to(ex.down_proj.dtype))
    nchg = 0
    for direction, alpha in (('gateup', ag), ('down', ad)):
        for rstr, grp in ld['experts'][direction].items():
            ids = list(grp['expert_ids'])
            su = grp['su'].clone().float()  # [E, M]
            for li, e in enumerate(ids):
                for b in range(su.shape[1] // 128):
                    ab = float(alpha[e, b].item())
                    if abs(ab - 1.0) > 1e-6:
                        su[li, b * 128:(b + 1) * 128] *= ab
                        nchg += 1
            grp['su'] = su.to(torch.float16).contiguous()
    return nchg


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--max-layers', type=int, default=40)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--alpha-clamp', type=float, default=0.25)  # clamp to [1-x, 1+x]
    args = ap.parse_args()
    tag = '225' if args.tier == '2.25' else '30'
    pt_dir = C.CKPT_225_PT if args.tier == '2.25' else C.CKPT_30_PT
    out_jsonl = C.RES / f'step3_block_scales_{tag}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    t0 = time.time(); dev = C.DEV
    tok = C.load_qwen4_tok()
    cal = torch.load(str(C.CAL_SC), map_location='cpu', weights_only=False)
    wins = cal['windows']; bks = cal['buckets'].tolist()
    # per-bucket windows list: index 0,1 train; index 2 val (all on-policy generated)
    byb = {b: [i for i, x in enumerate(bks) if int(x) == b] for b in range(4)}
    train_glob = []; val_glob = []
    for b in range(4):
        idxs = byb[b]
        train_glob += [idxs[0], idxs[1]]
        val_glob += [idxs[2]]
    all_idx = train_glob + val_glob
    train_pos = list(range(len(train_glob)))
    val_pos = list(range(len(train_glob), len(all_idx)))
    windows = [np.asarray(wins[i][:1024].numpy(), dtype=np.int64) for i in all_idx]
    batches = [make_batch(wins[i], bks[i], seg=1024) for i in all_idx]
    # teacher/quant batch inputs
    from qwen4_stream117 import Qwen4StreamModel
    base_model = Qwen4StreamModel(str(C.BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = base_model.config, base_model.rotary_emb
    wm = json.load(open(C.BASE / 'model.safetensors.index.json'))['weight_map']
    ngram_bf = CalScNgramBF16(device=dev); ngram_v2 = CalScNgramV2(device=dev)
    inps = [prep_batch(bm, config, rotary, dev) for bm in batches]
    Xq = embed_windows(windows, pt_dir, dev)
    print(f'[stage3:{tag}] windows {len(all_idx)} train {len(train_pos)} val {len(val_pos)} '
          f'init {time.time()-t0:.1f}s', flush=True)
    layer_recs = []
    for L in range(min(40, args.max_layers)):
        tl0 = time.time()
        ld = load_pt_layer(pt_dir, L)
        qlayer = make_packed_layer(L, ld, config, wm,
                                   ngram_module=ngram_v2 if L == 1 else None, device=dev)
        tlayer = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
        # ---- validation baseline: teacher output on same Xq ----
        yt_val = []; mse_before = 0.0; n_elem = 0
        with torch.no_grad():
            for i in val_pos:
                xt = Xq[i]
                y_t = layer_forward(tlayer, xt, inps[i])
                y_q = layer_forward(qlayer, xt, inps[i])
                yt_val.append(y_t.to(torch.bfloat16).detach())
                mse_before += float((y_q.float() - y_t.float()).square().sum().item())
                n_elem += int(y_q.numel())
                del y_t, y_q
            mse_before /= max(1, n_elem)
        # ---- capture train stats for active spine welq modules ----
        active = {}
        for rel, mpath in SPINE_PATHS.items():
            e = ld['tensors'].get(rel)
            if e is not None and e['kind'] == 'welq':
                mod = get_mod(qlayer, mpath); tmod = get_mod(tlayer, mpath)
                M = int(mod.weight.shape[0]); nb = M // 128
                active[rel] = dict(path=mpath, nb=nb,
                                   num=torch.zeros(nb, dtype=torch.float64, device=dev),
                                   den=torch.zeros(nb, dtype=torch.float64, device=dev),
                                   W_bf=tmod.weight.detach())
        hooks = []
        for rel, rec in active.items():
            mod = get_mod(qlayer, rec['path'])
            W_bf = rec['W_bf']; num = rec['num']; den = rec['den']; nb = rec['nb']
            def mk_hook(W_bf=W_bf, num=num, den=den, nb=nb):
                def hook(mod, inp, out):
                    x = inp[0].detach()
                    x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
                    yq = out.detach().reshape(-1, out.shape[-1]).to(torch.float32)
                    with torch.no_grad():
                        yt = F.linear(x2, W_bf).to(torch.float32)
                    for b in range(nb):
                        a = yq[:, b * 128:(b + 1) * 128]; c = yt[:, b * 128:(b + 1) * 128]
                        num[b] += (a * c).sum().double()
                        den[b] += (a * a).sum().double()
                    return None
                return hook
            hooks.append(mod.register_forward_hook(mk_hook()))
        # ---- routed expert stats via custom experts forward ----
        experts = qlayer.mlp.experts
        experts_t = tlayer.mlp.experts
        num_gu = torch.zeros((256, 8), dtype=torch.float64, device=dev)
        den_gu = torch.zeros((256, 8), dtype=torch.float64, device=dev)
        num_dn = torch.zeros((256, 16), dtype=torch.float64, device=dev)
        den_dn = torch.zeros((256, 16), dtype=torch.float64, device=dev)
        orig_fwd = experts.forward
        gateup_t = experts_t.gate_up_proj.detach()
        down_t = experts_t.down_proj.detach()
        act_fn = experts.act_fn

        def custom_forward(hidden_states, top_k_index, top_k_weights):
            with torch.no_grad():
                final = torch.zeros_like(hidden_states)
                flat = top_k_index.reshape(-1)
                for e in torch.unique(flat).tolist():
                    if e >= 256:
                        continue
                    pos, tidx = torch.where((top_k_index == e).T)
                    cur = hidden_states[tidx]
                    x2 = cur.reshape(-1, cur.shape[-1]).to(torch.bfloat16)
                    gu_q = F.linear(x2, experts.gate_up_proj[e]).to(torch.float32)
                    gu_t = F.linear(x2, gateup_t[e]).to(torch.float32)
                    for b in range(8):
                        a = gu_q[:, b * 128:(b + 1) * 128]; c = gu_t[:, b * 128:(b + 1) * 128]
                        num_gu[e, b] += (a * c).sum().double()
                        den_gu[e, b] += (a * a).sum().double()
                    gate, up = gu_q.chunk(2, dim=-1)
                    act = act_fn(gate.to(cur.dtype)) * up.to(cur.dtype)
                    act2 = act.reshape(-1, act.shape[-1]).to(torch.bfloat16)
                    dn_q = F.linear(act2, experts.down_proj[e]).to(torch.float32)
                    dn_t = F.linear(act2, down_t[e]).to(torch.float32)
                    for b in range(16):
                        a = dn_q[:, b * 128:(b + 1) * 128]; c = dn_t[:, b * 128:(b + 1) * 128]
                        num_dn[e, b] += (a * c).sum().double()
                        den_dn[e, b] += (a * a).sum().double()
                    y = F.linear(act.to(cur.dtype), experts.down_proj[e])
                    y = y * top_k_weights[tidx, pos, None]
                    final.index_add_(0, tidx, y.to(final.dtype))
                return final
        experts.forward = custom_forward
        try:
            with torch.no_grad():
                for i in train_pos:
                    _ = layer_forward(qlayer, Xq[i], inps[i])
        finally:
            experts.forward = orig_fwd
            for h in hooks:
                h.remove()
        # ---- solve clamped per-block alphas ----
        clamp_lo = 1.0 - float(args.alpha_clamp); clamp_hi = 1.0 + float(args.alpha_clamp)
        spine_alpha = {}
        for rel, rec in active.items():
            num = rec['num'].cpu().numpy(); den = rec['den'].cpu().numpy()
            with np.errstate(divide='ignore', invalid='ignore'):
                a = np.where(den > 0, num / np.maximum(den, 1e-30), 1.0)
            a = np.clip(a, clamp_lo, clamp_hi)
            a = np.where(np.abs(a - 1.0) < 0.002, 1.0, a)
            spine_alpha[rel] = a
        def solve(num, den):
            n = num.cpu().numpy(); d = den.cpu().numpy()
            with np.errstate(divide='ignore', invalid='ignore'):
                a = np.where(d > 0, n / np.maximum(d, 1e-30), 1.0)
            a = np.clip(a, clamp_lo, clamp_hi)
            a = np.where(np.abs(a - 1.0) < 0.002, 1.0, a)
            return a
        ag = solve(num_gu, den_gu); ad = solve(num_dn, den_dn)
        # ---- apply to qlayer & ld, validate ----
        n_spine = 0
        for rel, a in spine_alpha.items():
            n_spine += apply_spine_scales(qlayer, ld, a, rel, active[rel]['path'])
        n_ex = apply_expert_scales(qlayer, ld, ag, ad)
        changed = (n_spine + n_ex) > 0
        mse_after = mse_before
        if changed:
            mse_after = 0.0; n_elem2 = 0
            with torch.no_grad():
                for j, i in enumerate(val_pos):
                    y_q = layer_forward(qlayer, Xq[i], inps[i])
                    mse_after += float((y_q.float() - yt_val[j].float()).square().sum().item())
                    n_elem2 += int(y_q.numel()); del y_q
                mse_after /= max(1, n_elem2)
        accept = bool(changed and mse_after < mse_before * (1.0 - 1e-5))
        after_mses2 = mse_after
        if accept and not args.dry_run:
            # atomic save modified ld (keep hardlink backup for exact revert) then rebuild from saved ld
            p = pt_dir / f'layer_{L:02d}.pt'; tmp = pt_dir / f'.layer_{L:02d}.pt.tmp'
            bak = pt_dir / f'.layer_{L:02d}.orig'
            if bak.exists(): bak.unlink()
            os.link(p, bak)
            torch.save(ld, str(tmp)); os.replace(tmp, p)
            del qlayer, tlayer, ld
            gc.collect(); torch.cuda.empty_cache()
            ld = load_pt_layer(pt_dir, L)
            qlayer = make_packed_layer(L, ld, config, wm,
                                       ngram_module=ngram_v2 if L == 1 else None, device=dev)
            tlayer = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
            after2 = 0.0; ne = 0
            with torch.no_grad():
                for i in val_pos:
                    y_t = layer_forward(tlayer, Xq[i], inps[i])
                    y_q = layer_forward(qlayer, Xq[i], inps[i])
                    after2 += float((y_q.float() - y_t.float()).square().sum().item())
                    ne += int(y_q.numel()); del y_t, y_q
            after_mses2 = after2 / max(1, ne)
            if after_mses2 < mse_before * (1.0 - 1e-5):
                accept = True
                bak.unlink()
            else:
                # fp16 su rounding lost the in-memory gain: revert exact original layer
                accept = False
                os.replace(bak, p)
                del qlayer, tlayer, ld
                gc.collect(); torch.cuda.empty_cache()
                ld = load_pt_layer(pt_dir, L)
                qlayer = make_packed_layer(L, ld, config, wm,
                                           ngram_module=ngram_v2 if L == 1 else None, device=dev)
                tlayer = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
                after_mses2 = mse_before
        elif not (accept and not args.dry_run):
            # restore original qlayer weights by reloading disk file
            del qlayer, tlayer, ld
            gc.collect(); torch.cuda.empty_cache()
            ld = load_pt_layer(pt_dir, L)
            qlayer = make_packed_layer(L, ld, config, wm,
                                       ngram_module=ngram_v2 if L == 1 else None, device=dev)
            tlayer = make_bf16_layer(base_model, L, ngram_bf if L == 1 else None)
        # propagate Xq through final qlayer weight state
        with torch.no_grad():
            for i in range(len(Xq)):
                Xq[i] = layer_forward(qlayer, Xq[i], inps[i]).to(torch.bfloat16).contiguous()
        wall = time.time() - tl0
        rec = dict(kind='block_scale_layer149', tier=args.tier, layer=L,
                   train_windows=int(len(train_pos)), val_windows=int(len(val_pos)),
                   mse_before=float(mse_before), mse_after=float(after_mses2),
                   mse_reduction_pct=float(100.0 * (1.0 - after_mses2 / max(mse_before, 1e-30))),
                   accepted=bool(accept), changed=bool(changed),
                   n_spine_blocks_scaled=int(n_spine), n_expert_blocks_scaled=int(n_ex),
                   n_spine_modules=int(sum(1 for a in spine_alpha.values() if (a != 1.0).any())),
                   clamp=[clamp_lo, clamp_hi], wall_s=round(wall, 1))
        C.append(out_jsonl, rec)
        layer_recs.append(rec)
        print(f'[stage3:{tag}] L{L:02d} mse {mse_before:.6g}->{after_mses2:.6g} '
              f'red {rec["mse_reduction_pct"]:.3f}% accept={accept} spine_blocks={n_spine} '
              f'expert_blocks={n_ex} wall={wall:.1f}s', flush=True)
        del qlayer, tlayer, ld, yt_val
        gc.collect(); torch.cuda.empty_cache()
    summary = dict(kind='block_scale_summary149', tier=args.tier, layers=len(layer_recs),
                   accepted_layers=int(sum(1 for r in layer_recs if r['accepted'])),
                   changed_layers=int(sum(1 for r in layer_recs if r['changed'])),
                   total_spine_blocks_scaled=int(sum(r['n_spine_blocks_scaled'] for r in layer_recs)),
                   total_expert_blocks_scaled=int(sum(r['n_expert_blocks_scaled'] for r in layer_recs)),
                   mean_layer_mse_reduction_pct=float(np.mean([r['mse_reduction_pct'] for r in layer_recs])),
                   wall_s=round(time.time() - t0, 1), dry_run=bool(args.dry_run),
                   stage='tune_block_scales', method='propagated 128-row block output-matching on su scales')
    C.append(out_jsonl, summary)
    print('[stage3_scales149] DONE', json.dumps(summary, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
