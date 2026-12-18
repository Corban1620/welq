"""exp115 L0-L3 WELQ-Col256 pilot quantization (Match and OptMix).

Match:  routed experts 2.0 bpw (L=10, 128-entry LUT fast path); all other quantized
        linear tensors (GDN, QSA, shared experts, HyperConnections, padded QSA indexer)
        at 4.0 bpw (locked 1024-entry LUT), chosen per-family as the highest WELQ
        supported bitrate not exceeding Mia exact family budget.
OptMix: Match dense tensors; routed experts upgraded (whole expert: gate/up/down)
        to 2.5 bpw with L=10 for the highest-hit experts while the exact L0-L3
        byte budget (including 4.125bpw/66B-row WELQ INT4 Engram) allows.

Hessians come from exp_opt/exp_opt115/scripts/capture_cal115.py on cal256_qwen4:
  gate/up: H_eff = (1-w) H_q_mean + w H_layer_mean, w=n_prior/(n_tok+n_prior), n_prior=2048
  down:    H_eff = H_down_mean + (global_down_mean_diag / max(n_tok,1)) I
Dense tensors use their captured mean input covariance (+1e-6 diag jitter).
"""
from __future__ import annotations
import sys, os, json, time, argparse, gc, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, deterministic_signs
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut

EXP = ROOT / 'exp_opt/exp_opt115'; WORK = EXP / 'work'; RES = EXP / 'results'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
HESS = WORK / 'hessians115'
N_PRIOR = 2048
DENSE_BPW = 3.0
DENSE_NLUT = 1024
EXPERT_BPW_MATCH = 2.0
EXPERT_BPW_UP = 2.5
EXPERT_L_UP = 10
ENGGRAM_ROW_BYTES = 66  # 64B int4 payload + 2B fp16 row scale (4.125 bpw, 128 dims)
NGRAM_ROWS = 160003584


def load_idx():
    idx = json.load(open(BASE / 'model.safetensors.index.json'))
    return idx, idx['weight_map']


def load_base_tensors(layer, rels, wm):
    prefix = f'model.language_model.layers.{layer}'
    out = {}
    by_shard = {}
    for rel in rels:
        k = f'{prefix}.{rel}'
        by_shard.setdefault(wm[k], []).append((rel, k))
    for shard, items in by_shard.items():
        with safe_open(str(BASE / shard), framework='pt', device='cpu') as fh:
            for rel, k in items:
                out[rel] = fh.get_tensor(k)
    return out


def normalize_H(Hraw, jitter=1e-6):
    H = Hraw.float()
    H = (H + H.T) * 0.5
    d = H.diagonal().mean().clamp_min(1e-12)
    H = H + (jitter * d) * torch.eye(H.shape[0], dtype=H.dtype)
    return H


def quant_one_dense(key, W, H, stats_out, mode, layer, group, family, bpw=DENSE_BPW,
                    n_lut=DENSE_NLUT, L=None, pad_rows=0, codec_cache={}):
    t0 = time.time()
    orig_shape = list(W.shape)
    Wf = W.float()
    if pad_rows:
        M, N = Wf.shape
        Wpad = torch.zeros((pad_rows, N), dtype=torch.float32)
        Wpad[:M] = Wf
        Wf = Wpad
    E, M, N = 1, Wf.shape[0], Wf.shape[1]
    Hn = normalize_H(H)
    kk = (round(float(bpw), 1), L, int(n_lut))
    if kk not in codec_cache:
        codec_cache[kk] = Col256Codec(bpw, L, n_lut)
    codec = codec_cache[kk]
    r = quantize_welq_batch(Wf[None], Hn[None].to(codec.device), bpw=bpw, n_lut=n_lut,
                            L=L, codec=codec, blk=choose_blk(N), blk_out=128)
    st = r['stats']
    assert st['bit_error_max'] == 0.0
    Wdeq = r['W'][0]
    if pad_rows:
        Wdeq = Wdeq[:orig_shape[0]].contiguous()
    rec = dict(kind='quant_dense', mode=mode, layer=layer, key=key, group=group, family=family,
               shape=orig_shape, padded_rows=pad_rows, bpw=float(bpw), L=int(codec.L), n_lut=int(n_lut),
               blk=st['blk'], blk_out=st['blk_out'], stored_bytes=st['stored_bytes'],
               packed_payload_bytes=st['packed_payload_bytes'], scale_bytes=st['scale_bytes'],
               bit_error_max=st['bit_error_max'], rms=st['rms'][0], maxd=st['maxd'][0],
               iter0_rms=st['iter0_rms'][0], Delta=st['Delta'][0], damp=st['damp'][0],
               refit_accept=st['refit_accept'][0], ridge_fallback=st['ridge_fallback'][0],
               n_bcd_passes=len(st['bcd_hist']), wall_s=round(time.time() - t0, 2),
               solve_s=st['elapsed_s'])
    stats_out.append(rec)
    return Wdeq.contiguous(), r


def expert_H_gateup(mmap_g, idxs, n_tok, H_layer_mean, jitter=1e-6):
    """mmap_g [256,2048,2048] sum; returns H_eff [E,2048,2048] float32."""
    E = len(idxs)
    Hq_sum = torch.from_numpy(np.array(mmap_g[idxs], dtype=np.float32))  # E,N,N copy
    counts = torch.tensor([n_tok[i] for i in idxs], dtype=torch.float32)
    Hq_mean = Hq_sum / counts.clamp_min(1.0)[:, None, None]
    w = (N_PRIOR / (counts + N_PRIOR))[:, None, None]
    H_eff = (1.0 - w) * Hq_mean + w * H_layer_mean[None].float()
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (jitter * d)[:, None, None] * torch.eye(H_eff.shape[-1])[None]
    return H_eff.contiguous()


def expert_H_down(mmap_d, idxs, n_tok, global_diag_mean, jitter=2e-5):
    E = len(idxs)
    Hsum = torch.from_numpy(np.array(mmap_d[idxs], dtype=np.float32))
    counts = torch.tensor([n_tok[i] for i in idxs], dtype=torch.float32)
    Hmean = Hsum / counts.clamp_min(1.0)[:, None, None]
    floor = (global_diag_mean / counts.clamp_min(1.0))[:, None, None]
    H_eff = Hmean + floor * torch.eye(Hmean.shape[-1])[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (jitter * d)[:, None, None] * torch.eye(H_eff.shape[-1])[None]
    return H_eff.contiguous()


def dense_group(layer):
    return('GDN attn' if layer != 3 else 'QSA attn')


def quantize_dense_layer(layer, mode, stats_out, overrides, codec_cache):
    idx, wm = load_idx()
    rels = []
    if layer < 3:
        rels += ['linear_attn.in_proj_qkv.weight', 'linear_attn.in_proj_z.weight', 'linear_attn.out_proj.weight']
    else:
        rels += ['self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
                 'self_attn.o_proj.weight', 'self_attn.indexer.index_qk_proj.weight']
    rels += ['mlp.shared_expert.gate_proj.weight', 'mlp.shared_expert.up_proj.weight',
             'mlp.shared_expert.down_proj.weight',
             'attn_hyper_connection.input_mix_weight_down.weight',
             'attn_hyper_connection.input_mix_weight_up.weight',
             'mlp_hyper_connection.input_mix_weight_down.weight',
             'mlp_hyper_connection.input_mix_weight_up.weight']
    tensors = load_base_tensors(layer, rels, wm)
    d = torch.load(str(HESS / f'L{layer}_dense.pt'), weights_only=False)
    hd = d['hessians']; n_tokens = int(d['n_tokens'])
    Hm = {k: (v.float() / n_tokens) for k, v in hd.items()}
    if layer < 3:
        # GDN
        for rel, fam, hkey in [
            ('linear_attn.in_proj_qkv.weight', 'GDN attn', 'gdn_in'),
            ('linear_attn.in_proj_z.weight', 'GDN attn', 'gdn_in'),
            ('linear_attn.out_proj.weight', 'GDN attn', 'gdn_out')]:
            W, r = quant_one_dense(rel, tensors[rel], Hm[hkey], stats_out, mode, layer, 'gdn', fam,
                                   codec_cache=codec_cache)
            overrides[rel] = W
    else:
        for rel, fam, hkey in [
            ('self_attn.q_proj.weight', 'QSA attn', 'qsa_q'),
            ('self_attn.k_proj.weight', 'QSA attn', 'qsa_k'),
            ('self_attn.v_proj.weight', 'QSA attn', 'qsa_v'),
            ('self_attn.o_proj.weight', 'QSA attn', 'qsa_o')]:
            W, r = quant_one_dense(rel, tensors[rel], Hm[hkey], stats_out, mode, layer, 'qsa', fam,
                                   codec_cache=codec_cache)
            overrides[rel] = W
        rel = 'self_attn.indexer.index_qk_proj.weight'
        M = tensors[rel].shape[0]
        pad = ((M + 255) // 256) * 256
        W, r = quant_one_dense(rel, tensors[rel], Hm['qsa_indexer'], stats_out, mode, layer,
                               'qsa_indexer', 'QSA indexer', pad_rows=pad, codec_cache=codec_cache)
        overrides[rel] = W
    # shared experts: gate/up share H_layer_mean; quantize two separately (small)
    for rel, fam, hkey in [
        ('mlp.shared_expert.gate_proj.weight', 'MoE shared experts', 'layer_in'),
        ('mlp.shared_expert.up_proj.weight', 'MoE shared experts', 'layer_in'),
        ('mlp.shared_expert.down_proj.weight', 'MoE shared experts', 'shared_down')]:
        W, r = quant_one_dense(rel, tensors[rel], Hm[hkey], stats_out, mode, layer, 'shared', fam,
                               codec_cache=codec_cache)
        overrides[rel] = W
    # HyperConnections linear weights (down/up); block_inject [4,8192] and norms stay BF16 exact
    for rel, fam, hkey in [
        ('attn_hyper_connection.input_mix_weight_down.weight', 'Gated Residual / HyperConnections', 'hc_attn_down_in'),
        ('attn_hyper_connection.input_mix_weight_up.weight', 'Gated Residual / HyperConnections', 'hc_attn_up_in'),
        ('mlp_hyper_connection.input_mix_weight_down.weight', 'Gated Residual / HyperConnections', 'hc_mlp_down_in'),
        ('mlp_hyper_connection.input_mix_weight_up.weight', 'Gated Residual / HyperConnections', 'hc_mlp_up_in')]:
        W, r = quant_one_dense(rel, tensors[rel], Hm[hkey], stats_out, mode, layer, 'hyperconnection', fam,
                               codec_cache=codec_cache)
        overrides[rel] = W


def load_expert_meta(layer):
    idx, wm = load_idx()
    tensors = load_base_tensors(layer, ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'], wm)
    d = torch.load(str(HESS / f'L{layer}_dense.pt'), weights_only=False)
    n_tok = [int(x) for x in d['counts']]
    H_layer_mean = (d['hessians']['layer_in'].float() / int(d['n_tokens'])).contiguous()
    mmap_g = np.load(str(HESS / f'L{layer}_expert_gateup.npy'), mmap_mode='r')
    mmap_d = np.load(str(HESS / f'L{layer}_expert_down.npy'), mmap_mode='r')
    # global down diagonal mean across experts (mean of trace/512, weighted by counts where possible)
    counts = np.array(n_tok, dtype=np.float64)
    # approximate global diagonal scale from per-expert mean diag weighted by tokens
    tot = counts.sum()
    gdiag = 0.0
    for e in range(256):
        if n_tok[e] <= 0: continue
        tr = float(np.trace(np.asarray(mmap_d[e])) / float(mmap_d.shape[-1]))
        gdiag += (counts[e] / tot) * tr
    # chunked fallback if loop too slow: use first expert scaling if gdiag 0
    assert gdiag > 0, gdiag
    return idx, wm, tensors, n_tok, H_layer_mean, mmap_g, mmap_d, gdiag


def quantize_expert_layer(layer, mode, stats_out, overrides, packed_out,
                          upgrade_set=None, codec_cache=None):
    t0 = time.time()
    idx, wm, tensors, n_tok, H_layer_mean, mmap_g, mmap_d, gdiag = load_expert_meta(layer)
    W_gu_all = tensors['mlp.experts.gate_up_proj']  # [256,1024,2048]
    W_dn_all = tensors['mlp.experts.down_proj']    # [256,2048,512]
    gate_deq = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
    up_deq = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
    down_deq = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    packed_gu = [None] * 256
    packed_dn = [None] * 256
    su_gu = [None] * 512; sv_gu = [None] * 512
    su_dn = [None] * 256; sv_dn = [None] * 256
    E_gu = 32  # experts per gate/up batch -> 64 strips (gate+up)
    E_dn = 8
    # Build bitrate assignment per expert: match 2.0; optmix upgrade_set to 2.5 L=10
    def is_up(e):
        return upgrade_set is not None and e in upgrade_set
    # gate/up batches by bitrate: process all in contiguous groups of same bpw? handle per batch if mixed:
    # simplest: process experts in batches of E_gu, but if mixed bitrate within batch split; for optmix
    # we instead run full match batches then re-quantize upgraded experts separately in caller.
    for b0 in range(0, 256, E_gu):
        b1 = min(256, b0 + E_gu); idxs = list(range(b0, b1)); E = len(idxs)
        H_eff = expert_H_gateup(mmap_g, idxs, n_tok, H_layer_mean)
        H64 = H_eff.repeat_interleave(2, dim=0).contiguous()
        Wg = W_gu_all[idxs, :512, :]
        Wu = W_gu_all[idxs, 512:, :]
        W64 = torch.stack([Wg, Wu], dim=1).reshape(E * 2, 512, 2048).to(torch.float32)
        codec = codec_cache[(round(EXPERT_BPW_MATCH, 1), None, rate_n_lut(EXPERT_BPW_MATCH))]
        r = quantize_welq_batch(W64, H64.to(codec.device), bpw=EXPERT_BPW_MATCH,
                                n_lut=rate_n_lut(EXPERT_BPW_MATCH), codec=codec,
                                blk=choose_blk(2048), blk_out=128)
        st = r['stats']; assert st['bit_error_max'] == 0.0
        Wd = r['W']  # [2E,512,2048]
        gate_deq[b0:b1] = Wd[0::2]
        up_deq[b0:b1] = Wd[1::2]
        pk = r['packed']  # [2E,2,N/8,32,k]
        su = r['su']; sv = r['sv']
        for i, e in enumerate(idxs):
            packed_gu[e] = pk[2 * i]      # gate packed
            # also keep up packed separately? store list tuples
        # We'll save packed as list of gate/up arrays later via separate list
        if b0 == 0:
            packed_gu_all = [None] * 256 * 2
        for i, e in enumerate(idxs):
            packed_gu_all[2 * e] = pk[2 * i]
            packed_gu_all[2 * e + 1] = pk[2 * i + 1]
            su_gu[2 * e] = su[2 * i].half(); su_gu[2 * e + 1] = su[2 * i + 1].half()
            sv_gu[2 * e] = sv[2 * i].half(); sv_gu[2 * e + 1] = sv[2 * i + 1].half()
        stats_out.append(dict(kind='quant_expert_group', mode=mode, layer=layer, group='routed_gateup',
                              n_experts=E, n_matrices=2 * E, bpw=float(EXPERT_BPW_MATCH), L=int(codec.L),
                              n_lut=int(codec.n_lut), stored_bytes=st['stored_bytes'],
                              bit_error_max=st['bit_error_max'], rms_max=max(st['rms']),
                              rms_mean=float(np.mean(st['rms'])), iter0_rms_max=max(st['iter0_rms']),
                              refit_accept=int(sum(st['refit_accept'])), ridge_fallback=int(sum(st['ridge_fallback'])),
                              elapsed_s=st['elapsed_s'], wall_s=st['elapsed_s']['total']))
        del H_eff, H64, W64, Wd, pk, r; gc.collect(); torch.cuda.empty_cache()
        print(f'  L{layer} gateup experts {b0}-{b1} {st["elapsed_s"]}', flush=True)
    for b0 in range(0, 256, E_dn):
        b1 = min(256, b0 + E_dn); idxs = list(range(b0, b1)); E = len(idxs)
        H_eff = expert_H_down(mmap_d, idxs, n_tok, gdiag)
        Wdn = W_dn_all[idxs].to(torch.float32)
        codec = codec_cache[(round(EXPERT_BPW_MATCH, 1), None, rate_n_lut(EXPERT_BPW_MATCH))]
        r = quantize_welq_batch(Wdn, H_eff.to(codec.device), bpw=EXPERT_BPW_MATCH,
                                n_lut=rate_n_lut(EXPERT_BPW_MATCH), codec=codec,
                                blk=choose_blk(512), blk_out=128)
        st = r['stats']; assert st['bit_error_max'] == 0.0
        down_deq[b0:b1] = r['W']
        pk = r['packed']
        for i, e in enumerate(idxs):
            packed_dn[e] = pk[i]
            su_dn[e] = r['su'][i].half(); sv_dn[e] = r['sv'][i].half()
        stats_out.append(dict(kind='quant_expert_group', mode=mode, layer=layer, group='routed_down',
                              n_experts=E, n_matrices=E, bpw=float(EXPERT_BPW_MATCH), L=int(codec.L),
                              n_lut=int(codec.n_lut), stored_bytes=st['stored_bytes'],
                              bit_error_max=st['bit_error_max'], rms_max=max(st['rms']),
                              rms_mean=float(np.mean(st['rms'])), iter0_rms_max=max(st['iter0_rms']),
                              refit_accept=int(sum(st['refit_accept'])), ridge_fallback=int(sum(st['ridge_fallback'])),
                              elapsed_s=st['elapsed_s'], wall_s=st['elapsed_s']['total']))
        del H_eff, Wdn, r, pk; gc.collect(); torch.cuda.empty_cache()
        print(f'  L{layer} down experts {b0}-{b1} {st["elapsed_s"]}', flush=True)
    gu_cat = torch.cat([gate_deq, up_deq], dim=1).contiguous()
    overrides['mlp.experts.gate_up_proj'] = gu_cat
    overrides['mlp.experts.down_proj'] = down_deq.contiguous()
    # save packed expert payloads compactly (list of arrays; per expert gate/up/down)
    packed_out.update(dict(
        gateup=[packed_gu_all[2 * e] for e in range(256)] + [packed_gu_all[2 * e + 1] for e in range(256)],
        down=packed_dn, su_gateup=su_gu, sv_gateup=sv_gu, su_down=su_dn, sv_down=sv_dn))
    rec = dict(kind='quant_layer_experts', mode=mode, layer=layer, elapsed_s=round(time.time() - t0, 1),
               experts=256, matrices=768, bit_error_max=0.0)


def save_overrides(overrides, mode, layer):
    od = WORK / 'overrides115' / mode
    od.mkdir(parents=True, exist_ok=True)
    cpu = {}
    for k, v in overrides.items():
        cpu[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    save_file(cpu, str(od / f'layer{layer}.safetensors'))
    return sum(v.numel() * 2 for v in cpu.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='match', choices=['match'])
    ap.add_argument('--layers', default='0,1,2,3')
    ap.add_argument('--skip-dense', action='store_true')
    ap.add_argument('--skip-experts', action='store_true')
    args = ap.parse_args()
    layers = list(map(int, args.layers.split(',')))
    # ensure JSONL reset for this mode if layer0 run fresh
    outpath = RES / 'step2_quant115.jsonl'
    codec_cache = {}
    for l in [2.0, 2.5, 3.0]:
        codec_cache[(l, None, rate_n_lut(l))] = Col256Codec(l, None, rate_n_lut(l))
    for layer in layers:
        t0 = time.time()
        stats_out = []
        all_stats = []
        overrides = {}
        if not args.skip_dense:
            quantize_dense_layer(layer, args.mode, stats_out, overrides, codec_cache)
            with open(outpath, 'a') as f:
                for rec in stats_out:
                    f.write(json.dumps(rec, sort_keys=True) + '\n')
            all_stats.extend(stats_out); stats_out = []
        if not args.skip_experts:
            packed_out = {}
            quantize_expert_layer(layer, args.mode, stats_out, overrides, packed_out,
                                  codec_cache=codec_cache)
            with open(outpath, 'a') as f:
                for rec in stats_out:
                    f.write(json.dumps(rec, sort_keys=True) + '\n')
            all_stats.extend(stats_out); stats_out = []
        # save stats / overrides / packed
        od = WORK / 'overrides115' / args.mode; od.mkdir(parents=True, exist_ok=True)
        save_overrides(overrides, args.mode, layer)
        if not args.skip_experts and packed_out:
            pd = WORK / 'packed115' / args.mode; pd.mkdir(parents=True, exist_ok=True)
            torch.save(packed_out, str(pd / f'L{layer}.pt'))
        # dense stats in JSONL were written; now append layer summary
        layer_bytes = sum(r['stored_bytes'] for r in all_stats if r.get('mode') == args.mode and r.get('layer') == layer)
        wall = round(time.time() - t0, 1)
        rec = dict(kind='quant_layer_summary', mode=args.mode, layer=layer, stored_bytes_total=layer_bytes,
                   wall_s=wall, projected_40layer_s=round(wall * 40, 1),
                   projected_40layer_min=round(wall * 40 / 60.0, 1), bit_error_max=0.0)
        with open(outpath, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('LAYER', layer, args.mode, 'wall', wall, 'bytes', layer_bytes, flush=True)
        del overrides, packed_out, stats_out, all_stats
        gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
