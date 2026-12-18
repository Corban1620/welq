"""exp116 Step2: SpineINT8 + single-pass mixed-BPW routed experts L0-L3 pilot.

Spine scheme (exact byte arithmetic verified against Mia L0-L3 spine = 161,810,024 B):
  INT8 per-row symmetric (8.0 bpw + fp16 row scale): GDN attn, QSA attn, QSA indexer,
  MoE shared experts, routers.  HyperConnections: 13 lowest-energy matrices at WELQ-Col256
  4.0 bpw and 3 at 2.0 bpw (all-INT8 spine incl. HC is 179 MB > 161.8 MB; Mia GDN/QSA/shared
  are 5 bpw EXL3 not 8). Norms/vectors/conv/block_inject remain exact BF16.
Remaining L0-L3 decoder budget is allocated to routed experts:
  WELQ-SpineINT8-Unif20 : all 1024 experts at 2.0 bpw (L=10, 128-entry LUT).
  WELQ-SpineINT8-Mix1P  : sensitivity proxy E_e = trace(W_g H_eff W_g^T)+trace(W_u H_eff W_u^T)
                          +trace(W_d H_down_eff W_d^T); highest-E experts pre-assigned
                          3.0 bpw (L=8) / 2.5 bpw (L=9), rest 2.0 bpw (L=10), total <= budget.
Each expert is quantized ONCE in the Mix1P pass at its assigned rate; Unif20 reuses the 2.0
group results and only quantizes the few upgraded experts additionally at 2.0.
"""
from __future__ import annotations
import sys, os, json, time, argparse, gc, math, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from welq.quant.moe_quant import quantize_welq_batch, choose_blk
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut

EXP = ROOT / 'exp_opt/exp_opt116'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
HESS = WORK / 'hessians116'
N_PRIOR = 2048
SPINE_BUDGET = 161810024
DEC_BUDGET = 982795880  # Mia L0-3 total minus WELQ Engram table (10,560,236,544) minus exact PLE (42,058,008)
BASE_EXPERT_BYTES = 821035008
RATES = [2.0, 2.5, 3.0]


def load_idx():
    idx = json.load(open(BASE / 'model.safetensors.index.json'))
    return idx, idx['weight_map']


def base_headers():
    return json.load(open(ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'))


def classify_spine_key(k, hc_welq2_keys=()):
    if not k.startswith('model.language_model.layers.'):
        return None
    m = re.search(r'\.layers\.(\d+)\.', k)
    if not m or int(m.group(1)) > 3: return None
    if '.ple.' in k or '.mlp.experts.' in k: return None
    if k.endswith(('.in_proj_qkv.weight', '.in_proj_z.weight', '.out_proj.weight')):
        return ('int8', 'GDN attn')
    if k.endswith(('.self_attn.q_proj.weight', '.self_attn.k_proj.weight', '.self_attn.v_proj.weight', '.self_attn.o_proj.weight')):
        return ('int8', 'QSA attn')
    if k.endswith('.self_attn.indexer.index_qk_proj.weight'):
        return ('int8', 'QSA indexer')
    if k.endswith(('.mlp.shared_expert.gate_proj.weight', '.mlp.shared_expert.up_proj.weight', '.mlp.shared_expert.down_proj.weight')):
        return ('int8', 'MoE shared experts')
    if k.endswith('.mlp.gate.weight'):
        return ('int8', 'routers')
    if 'hyper_connection' in k and k.endswith(('.input_mix_weight_down.weight', '.input_mix_weight_up.weight')):
        return (('welq2' if k in set(hc_welq2_keys) else 'welq4'), 'Gated Residual / HyperConnections')
    return ('fixed', None)

def compute_spine_accounting(hc_welq2_keys=()):
    hdr = base_headers()
    DT = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1}
    recs = []; total = 0; fixed = 0; by_cat = {}
    hc2 = set(hc_welq2_keys)
    for k, v in hdr.items():
        c = classify_spine_key(k, hc2)
        if c is None: continue
        kind, fam = c
        sh = [int(x) for x in v['shape']]; numel = math.prod(sh) if sh else 1
        base = numel * DT[v['dtype']]
        if kind == 'int8':
            M, N = sh[-2], sh[-1]; nb = M * N + 2 * M
        elif kind == 'welq4':
            M, N = sh[-2], sh[-1]; nb = M * N // 2 + 2 * (M + N)
        elif kind == 'welq2':
            M, N = sh[-2], sh[-1]; nb = M * N // 4 + 2 * (M + N)
        else:
            nb = base; fixed += nb
        total += nb
        by_cat[kind] = by_cat.get(kind, 0) + nb
        recs.append(dict(key=k, kind=kind, family=fam, stored_bytes=int(nb), base_bf16_bytes=int(base)))
    assert total <= SPINE_BUDGET, (total, SPINE_BUDGET)
    return recs, total, fixed, by_cat


def select_hc_welq2_keys(n_welq2=3):
    """Pick the n_welq2 HyperConnection matrices with lowest trace(W H_mean W^T)."""
    idx, wm = load_idx()
    hm = {
        'attn_hyper_connection.input_mix_weight_down.weight': 'hc_attn_down_in',
        'attn_hyper_connection.input_mix_weight_up.weight': 'hc_attn_up_in',
        'mlp_hyper_connection.input_mix_weight_down.weight': 'hc_mlp_down_in',
        'mlp_hyper_connection.input_mix_weight_up.weight': 'hc_mlp_up_in'}
    energies = []
    for layer in [0,1,2,3]:
        dense = torch.load(str(HESS / f'L{layer}_dense.pt'), weights_only=False)
        nt = int(dense['n_tokens'])
        rels = list(hm.keys())
        weights = load_base_tensors(layer, rels, wm)
        for rel in rels:
            H = normalize_H(dense['hessians'][hm[rel]].float() / nt)
            W = weights[rel].float()
            if W.shape[1] == H.shape[0]:
                X = torch.matmul(W, H.to(W.device))
                tr = float((X * W).sum())
            else:
                raise RuntimeError((rel, W.shape, H.shape))
            energies.append((tr, f'model.language_model.layers.{layer}.{rel}'))
            del H, W, X
        del dense, weights; torch.cuda.empty_cache()
    energies.sort(key=lambda x: (x[0], x[1]))
    print('HC energies (lowest 6):', [(round(e,3), k.split('.layers.')[1]) for e,k in energies[:6]], flush=True)
    return [k for _, k in energies[:n_welq2]], energies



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
    return H + (jitter * d) * torch.eye(H.shape[0], dtype=H.dtype)


def quant_int8_rows(W, stats_out, mode, layer, rel, family):
    """Per-row symmetric INT8 ([-127,127], fp16 row scale). Exact packed byte round-trip."""
    t0 = time.time()
    Wf = W.float()
    M, N = Wf.shape
    maxabs = Wf.abs().amax(-1, keepdim=True)
    s = maxabs / 127.0
    s16 = s.to(torch.float16)
    sf = s16.float()
    q = torch.where(sf > 0, torch.round(Wf / sf.clamp_min(1e-30)), torch.zeros_like(Wf)).clamp(-127, 127)
    deq = q * sf
    # exact stored format: int8 payload (view) + fp16 scale bits; simulate byte round-trip
    raw_i8 = q.to(torch.int8).contiguous()
    raw_s = s16.view(torch.int16).contiguous()
    q2 = raw_i8.to(torch.float32)
    s2 = raw_s.view(torch.float16).float()
    deq2 = q2 * s2
    bit_error = float((deq2 - deq).abs().max())
    assert bit_error == 0.0
    d = deq.to(torch.bfloat16).float() - Wf
    sig = float(Wf.square().sum()); err = float(d.square().sum())
    sqnr = 10.0 * math.log10(sig / max(err, 1e-30)) if err > 0 else 99.0
    rms = math.sqrt(err / max(sig, 1e-30))
    stored = int(M * N + M * 2)
    rec = dict(kind='quant_int8', mode=mode, layer=layer, key=rel, family=family,
               rows=M, cols=N, bpw=8.0, stored_bytes=stored, bit_error_max=0.0,
               rms=round(rms, 5), sqnr_db=round(sqnr, 3), maxd=round(float(d.abs().max()), 6),
               wall_s=round(time.time() - t0, 3))
    stats_out.append(rec)
    return deq.to(torch.bfloat16).contiguous()


def expert_H_gateup(mmap_g, idxs, n_tok, H_layer_mean, jitter=1e-6):
    Hq_sum = torch.from_numpy(np.array(mmap_g[idxs], dtype=np.float32))
    counts = torch.tensor([n_tok[i] for i in idxs], dtype=torch.float32)
    Hq_mean = Hq_sum / counts.clamp_min(1.0)[:, None, None]
    w = (N_PRIOR / (counts + N_PRIOR))[:, None, None]
    H_eff = (1.0 - w) * Hq_mean + w * H_layer_mean[None].float()
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (jitter * d)[:, None, None] * torch.eye(H_eff.shape[-1])[None]
    return H_eff.contiguous()


def expert_H_down(mmap_d, idxs, n_tok, global_diag_mean, jitter=2e-5):
    Hsum = torch.from_numpy(np.array(mmap_d[idxs], dtype=np.float32))
    counts = torch.tensor([n_tok[i] for i in idxs], dtype=torch.float32)
    Hmean = Hsum / counts.clamp_min(1.0)[:, None, None]
    floor = (global_diag_mean / counts.clamp_min(1.0))[:, None, None]
    H_eff = Hmean + floor * torch.eye(Hmean.shape[-1])[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (jitter * d)[:, None, None] * torch.eye(H_eff.shape[-1])[None]
    return H_eff.contiguous()


def load_expert_layer_meta(layer):
    idx, wm = load_idx()
    tensors = load_base_tensors(layer, ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'], wm)
    d = torch.load(str(HESS / f'L{layer}_dense.pt'), weights_only=False)
    n_tok = [int(x) for x in d['counts']]
    H_layer_mean = (d['hessians']['layer_in'].float() / int(d['n_tokens'])).contiguous()
    mmap_g = np.load(str(HESS / f'L{layer}_expert_gateup.npy'), mmap_mode='r')
    mmap_d = np.load(str(HESS / f'L{layer}_expert_down.npy'), mmap_mode='r')
    counts = np.array(n_tok, dtype=np.float64)
    tot = counts.sum()
    gdiag = 0.0
    for e in range(256):
        if n_tok[e] <= 0: continue
        tr = float(np.trace(np.asarray(mmap_d[e])) / float(mmap_d.shape[-1]))
        gdiag += (counts[e] / tot) * tr
    assert gdiag > 0
    return idx, wm, tensors, n_tok, H_layer_mean, mmap_g, mmap_d, gdiag


def plan_layer_energies(layer):
    t0 = time.time()
    idx, wm, tensors, n_tok, H_layer_mean, mmap_g, mmap_d, gdiag = load_expert_layer_meta(layer)
    Wgu = tensors['mlp.experts.gate_up_proj']
    Wdn = tensors['mlp.experts.down_proj']
    E = torch.zeros((256,), dtype=torch.float64)
    for b0 in range(0, 256, 32):
        idxs = list(range(b0, min(256, b0 + 32))); eN = len(idxs)
        Hg = expert_H_gateup(mmap_g, idxs, n_tok, H_layer_mean).cuda()
        Wg = Wgu[idxs, :512, :].float().cuda(); Wu = Wgu[idxs, 512:, :].float().cuda()
        eg = ((torch.bmm(Wg, Hg) * Wg).sum(dim=(1, 2)) + (torch.bmm(Wu, Hg) * Wu).sum(dim=(1, 2))).double().cpu()
        Hd = expert_H_down(mmap_d, idxs, n_tok, gdiag).cuda()
        Wd = Wdn[idxs].float().cuda()
        ed = ((torch.bmm(Wd, Hd) * Wd).sum(dim=(1, 2))).double().cpu()
        E[b0:b0 + eN] = eg + ed
        del Hg, Wg, Wu, Hd, Wd
    w = round(time.time() - t0, 2)
    print(f'plan energies L{layer} {w}s', flush=True)
    return E.numpy(), w


def plan_stage(args):
    hc_welq2_keys, hc_energies = select_hc_welq2_keys(3)
    recs, spine_total, fixed, by_cat = compute_spine_accounting(hc_welq2_keys)
    slack = SPINE_BUDGET - spine_total
    dec_slack = DEC_BUDGET - spine_total - BASE_EXPERT_BYTES
    assert dec_slack >= 0
    energies = {}; plan_times = []
    for l in [0, 1, 2, 3]:
        e, w = plan_layer_energies(l)
        energies[l] = e; plan_times.append(w)
    # allocate upgraded units: 1 unit=196608B (2.0->2.5 or 2.5->3.0); budget_units
    units = int(dec_slack // 196608)
    # ensure mixed {2.0,2.5,3.0}: top2 experts ->3.0 (2 units each), rest units ->2.5
    k3 = 2 if units >= 4 else (1 if units >= 2 else 0)
    k25 = units - 2 * k3
    assert k25 >= 0
    all_e = []
    for l in range(4):
        for e in range(256):
            all_e.append((float(energies[l][e]), l, e))
    all_e.sort(key=lambda x: -x[0])
    rates = {l: [2.0] * 256 for l in range(4)}
    upgraded = []
    for i, (en, l, e) in enumerate(all_e[:k3 + k25]):
        r = 3.0 if i < k3 else 2.5
        rates[l][e] = r
        upgraded.append(dict(energy=en, layer=l, expert=e, rate=r))
    used = k3 * 393216 + k25 * 196608
    assert used <= dec_slack
    plan = dict(kind='step2_plan', spine_budget=SPINE_BUDGET, spine_bytes_total=spine_total,
                spine_fixed_bytes=fixed, spine_by_category=by_cat, spine_slack=slack,
                hc_welq2_keys=hc_welq2_keys, hc_energies=[[e,k] for e,k in hc_energies],
                decoder_budget=DEC_BUDGET, base_expert_bytes=BASE_EXPERT_BYTES,
                decoder_slack_bytes=dec_slack, used_upgrade_bytes=used,
                remaining_decoder_bytes=dec_slack - used,
                n_3_0=k3, n_2_5=k25, n_2_0=1024 - k3 - k25,
                rates_by_layer=rates, upgraded=upgraded,
                energy_by_layer={str(l): [float(x) for x in energies[l]] for l in range(4)},
                plan_energy_wall_s=round(sum(plan_times), 2))
    (WORK / 'plan116.json').write_text(json.dumps(plan, indent=1, sort_keys=True))
    with open(RES / 'step2_plan116.jsonl', 'a') as f:
        f.write(json.dumps(plan, sort_keys=True) + '\n')
    print(json.dumps({k: plan[k] for k in ['spine_bytes_total','spine_slack','decoder_slack_bytes','n_3_0','n_2_5','n_2_0','used_upgrade_bytes','remaining_decoder_bytes']}, indent=1))
    print('PLAN DONE')


def quant_compute_stage(args):
    plan = json.load(open(WORK / 'plan116.json'))
    rates_by_layer = {int(k): v for k, v in plan['rates_by_layer'].items()}
    hc_welq2_keys = set(plan['hc_welq2_keys'])
    spine_recs, spine_total, fixed, by_cat = compute_spine_accounting(hc_welq2_keys)
    spine_by_layer = {}
    for r in spine_recs:
        l = int(re.search(r'\.layers\.(\d+)\.', r['key']).group(1))
        spine_by_layer.setdefault(l, []).append(r)
    codecs = {
        2.0: Col256Codec(2.0, None, rate_n_lut(2.0)),
        2.5: Col256Codec(2.5, 9, rate_n_lut(2.5)),  # L=9 fast
        3.0: Col256Codec(3.0, None, rate_n_lut(3.0)),
        4.0: Col256Codec(4.0, None, rate_n_lut(4.0)),
    }
    out_jsonl = RES / 'step2_quant116.jsonl'
    for layer in map(int, args.layers.split(',')):
        t_layer = time.time()
        idx, wm, expert_tensors, n_tok, H_layer_mean, mmap_g, mmap_d, gdiag = load_expert_layer_meta(layer)
        dense = torch.load(str(HESS / f'L{layer}_dense.pt'), weights_only=False)
        n_tokens = int(dense['n_tokens'])
        Hm = {k: normalize_H(v.float() / n_tokens) for k, v in dense['hessians'].items()}
        # --- spine ---
        t_sp = time.time()
        spine_stats = []
        spine_ov = {}
        # rel keys needed for this layer
        rels_int8 = []; rels_hc4 = []; rels_hc2 = []
        for rec in spine_by_layer[layer]:
            full = rec['key']; prefix = f'model.language_model.layers.{layer}.'
            rel = full[len(prefix):]
            if rec['kind'] == 'int8': rels_int8.append((rel, rec['family']))
            elif rec['kind'] == 'welq4': rels_hc4.append((rel, rec['family']))
            elif rec['kind'] == 'welq2': rels_hc2.append((rel, rec['family']))
        tensors = load_base_tensors(layer, [r for r, _ in rels_int8] + [r for r, _ in rels_hc4] + [r for r, _ in rels_hc2], wm)
        for rel, fam in rels_int8:
            W8 = quant_int8_rows(tensors[rel], spine_stats, 'spine', layer, rel, fam)
            spine_ov[rel] = W8
            assert spine_stats[-1]['stored_bytes'] == [r for r in spine_by_layer[layer] if r['key'].endswith('.' + rel)][0]['stored_bytes']
        hc_hmap = {
            'attn_hyper_connection.input_mix_weight_down.weight': 'hc_attn_down_in',
            'attn_hyper_connection.input_mix_weight_up.weight': 'hc_attn_up_in',
            'mlp_hyper_connection.input_mix_weight_down.weight': 'hc_mlp_down_in',
            'mlp_hyper_connection.input_mix_weight_up.weight': 'hc_mlp_up_in'}
        for rels_hc, bpw_hc in ((rels_hc4, 4.0), (rels_hc2, 2.0)):
            for rel, fam in rels_hc:
                W = tensors[rel]; H = Hm[hc_hmap[rel]]
                t0 = time.time()
                codec_hc = codecs[bpw_hc]
                r = quantize_welq_batch(W.float()[None], H[None].to(codec_hc.device), bpw=bpw_hc,
                                        n_lut=rate_n_lut(bpw_hc), codec=codec_hc,
                                        blk=choose_blk(W.shape[1]), blk_out=128)
                st = r['stats']; assert st['bit_error_max'] == 0.0
                spine_ov[rel] = r['W'][0].to(torch.bfloat16).contiguous()
                exp_bytes = [x for x in spine_by_layer[layer] if x['key'].endswith('.' + rel)][0]['stored_bytes']
                assert st['stored_bytes'] == exp_bytes, (st['stored_bytes'], exp_bytes)
                spine_stats.append(dict(kind=('quant_hc_welq4' if bpw_hc == 4.0 else 'quant_hc_welq2'),
                                        mode='spine', layer=layer, key=rel, family=fam,
                                        rows=W.shape[0], cols=W.shape[1], bpw=bpw_hc, L=int(codec_hc.L),
                                        n_lut=codec_hc.n_lut, stored_bytes=st['stored_bytes'],
                                        bit_error_max=0.0, rms=st['rms'][0], maxd=st['maxd'][0],
                                        wall_s=round(time.time() - t0, 2)))
                del r; gc.collect(); torch.cuda.empty_cache()
        spine_s = time.time() - t_sp
        spine_quant_bytes = sum(r['stored_bytes'] for r in spine_stats)
        fixed_layer_bytes = sum(x['base_bf16_bytes'] for x in spine_by_layer[layer] if x['kind'] == 'fixed')
        spine_layer_bytes = sum(x['stored_bytes'] for x in spine_by_layer[layer])
        assert spine_layer_bytes == spine_quant_bytes + fixed_layer_bytes, (spine_layer_bytes, spine_quant_bytes, fixed_layer_bytes)
        print(f'L{layer} spine {spine_s:.1f}s bytes {spine_layer_bytes}', flush=True)
        # --- expert quantization (Mix1P assigned rates once; unif extras) ---
        rates = rates_by_layer[layer]
        Wgu = expert_tensors['mlp.experts.gate_up_proj']; Wdn = expert_tensors['mlp.experts.down_proj']
        mix_gate = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
        mix_up = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
        mix_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        unif_gate = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
        unif_up = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
        unif_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        exp_stats = []
        mix_expert_bytes = 0; unif_expert_bytes = 0
        t_mix_start = time.time()
        def quant_group(rate, idxs, target_gate, target_up, target_dn, label, record=True):
            nonlocal mix_expert_bytes, unif_expert_bytes
            if not idxs: return 0.0, 0
            codec = codecs[rate]
            total_b = 0; total_t = 0.0
            # gate/up E_batch=32 experts -> 64 strips
            for b0 in range(0, len(idxs), 32):
                sub = idxs[b0:b0 + 32]; E = len(sub)
                Hg = expert_H_gateup(mmap_g, sub, n_tok, H_layer_mean).repeat_interleave(2, dim=0).contiguous()
                W64 = torch.stack([Wgu[sub, :512, :], Wgu[sub, 512:, :]], dim=1).reshape(E * 2, 512, 2048).to(torch.float32)
                t0 = time.time()
                r = quantize_welq_batch(W64, Hg.to(codec.device), bpw=rate,
                                        n_lut=rate_n_lut(rate), L=(9 if rate == 2.5 else None),
                                        codec=codec, blk=2048, blk_out=128)
                st = r['stats']; assert st['bit_error_max'] == 0.0
                Wd = r['W']
                for i, e in enumerate(sub):
                    target_gate[e] = Wd[2 * i]; target_up[e] = Wd[2 * i + 1]
                total_b += st['stored_bytes']; total_t += time.time() - t0
                if record:
                    exp_stats.append(dict(kind='quant_expert_group', mode=label, layer=layer,
                                          group='routed_gateup', rate=rate, n_experts=E, n_matrices=2 * E,
                                          bpw=rate, L=int(codec.L), n_lut=int(codec.n_lut),
                                          stored_bytes=st['stored_bytes'], bit_error_max=0.0,
                                          rms_max=max(st['rms']), rms_mean=float(np.mean(st['rms'])),
                                          iter0_rms_max=max(st['iter0_rms']),
                                          refit_accept=int(sum(st['refit_accept'])),
                                          ridge_fallback=int(sum(st['ridge_fallback'])),
                                          elapsed_s=st['elapsed_s'], wall_s=round(time.time() - t0, 2)))
                del Hg, W64, Wd, r; gc.collect(); torch.cuda.empty_cache()
            # down E_batch=8
            for b0 in range(0, len(idxs), 8):
                sub = idxs[b0:b0 + 8]; E = len(sub)
                Hd = expert_H_down(mmap_d, sub, n_tok, gdiag)
                Wd_in = Wdn[sub].to(torch.float32)
                t0 = time.time()
                r = quantize_welq_batch(Wd_in, Hd.to(codec.device), bpw=rate,
                                        n_lut=rate_n_lut(rate), L=(9 if rate == 2.5 else None),
                                        codec=codec, blk=512, blk_out=128)
                st = r['stats']; assert st['bit_error_max'] == 0.0
                target_dn[sub] = r['W']
                total_b += st['stored_bytes']; total_t += time.time() - t0
                if record:
                    exp_stats.append(dict(kind='quant_expert_group', mode=label, layer=layer,
                                          group='routed_down', rate=rate, n_experts=E, n_matrices=E,
                                          bpw=rate, L=int(codec.L), n_lut=int(codec.n_lut),
                                          stored_bytes=st['stored_bytes'], bit_error_max=0.0,
                                          rms_max=max(st['rms']), rms_mean=float(np.mean(st['rms'])),
                                          iter0_rms_max=max(st['iter0_rms']),
                                          refit_accept=int(sum(st['refit_accept'])),
                                          ridge_fallback=int(sum(st['ridge_fallback'])),
                                          elapsed_s=st['elapsed_s'], wall_s=round(time.time() - t0, 2)))
                del Hd, Wd_in, r; gc.collect(); torch.cuda.empty_cache()
            return total_t, total_b
        # Mix pass: each expert only once at assigned rate
        for rate in [2.0, 2.5, 3.0]:
            sub = [e for e in range(256) if rates[e] == rate]
            t_r, b_r = quant_group(rate, sub, mix_gate, mix_up, mix_dn, 'mix1p', record=True)
            mix_expert_bytes += b_r
            if rate == 2.0:
                unif_gate[sub] = mix_gate[sub]; unif_up[sub] = mix_up[sub]; unif_dn[sub] = mix_dn[sub]
                unif_expert_bytes += b_r
                base20_time = t_r
            print(f'L{layer} mix rate {rate} experts {len(sub)} bytes {b_r} t {t_r:.1f}s', flush=True)
        mix_wall = time.time() - t_mix_start
        # Unif20 extras for experts assigned > 2.0 (cross-variant assembly; recorded separately)
        sub_up = [e for e in range(256) if rates[e] > 2.0]
        t_extra_start = time.time()
        extra20_stats_before = len(exp_stats)
        t_ex20, b_ex20 = quant_group(2.0, sub_up, unif_gate, unif_up, unif_dn, 'unif20', record=True)
        # for unif20 total expert bytes = 2.0 bytes for all experts
        unif_expert_bytes = sum(r['stored_bytes'] for r in exp_stats if r['mode'] == 'unif20')
        # sum 2.0 group bytes from mix records too
        unif_expert_bytes += sum(r['stored_bytes'] for r in exp_stats if r['mode'] == 'mix1p' and abs(r['rate'] - 2.0) < 1e-9)
        unif_experts_time = base20_time + t_ex20
        extra_wall = time.time() - t_extra_start
        print(f'L{layer} unif extra 2.0 experts {len(sub_up)} bytes {b_ex20} t {t_ex20:.1f}s', flush=True)
        # assert totals
        assert len(exp_stats) > 0
        assert extra_wall >= 0
        # required expert stored bytes formulas
        mix_expected = (256 - len(sub_up)) * 801792 + sum(801792 + int((rate - 2.0) * 2 * 65536) for rate in [rates[e] for e in sub_up])
        # simpler check via per-expert: 2.0=801792; 2.5=998400; 3.0=1,195,008
        def exp_bytes(rate):
            return 3 * (int(512 * 2048 * rate / 8) + (512 + 2048) * 2)
        mix_expected = sum(exp_bytes(rates[e]) for e in range(256))
        unif_expected = 256 * exp_bytes(2.0)
        assert mix_expert_bytes == mix_expected, (layer, mix_expert_bytes, mix_expected)
        assert unif_expert_bytes == unif_expected, (layer, unif_expert_bytes, unif_expected)
        total_mix = spine_layer_bytes + mix_expert_bytes
        total_unif = spine_layer_bytes + unif_expert_bytes
        # save overrides
        for mode, gate_a, up_a, dn_a in [('mix1p', mix_gate, mix_up, mix_dn), ('unif20', unif_gate, unif_up, unif_dn)]:
            od = WORK / 'overrides116' / mode; od.mkdir(parents=True, exist_ok=True)
            cpu = {k: v.to(torch.bfloat16).cpu().contiguous() for k, v in spine_ov.items()}
            cpu['mlp.experts.gate_up_proj'] = torch.cat([gate_a, up_a], dim=1).contiguous().to(torch.bfloat16)
            cpu['mlp.experts.down_proj'] = dn_a.contiguous().to(torch.bfloat16)
            save_file(cpu, str(od / f'layer{layer}.safetensors'))
            del cpu
        # stats / summaries
        with open(out_jsonl, 'a') as f:
            for r in spine_stats: f.write(json.dumps(r, sort_keys=True) + '\n')
            for r in exp_stats: f.write(json.dumps(r, sort_keys=True) + '\n')
        summary = dict(kind='step2_layer_summary', layer=layer,
                       spine_bytes=spine_layer_bytes, spine_quant_bytes=spine_quant_bytes,
                       spine_wall_s=round(spine_s, 2),
                       unif20_expert_bytes=unif_expert_bytes, unif20_total_bytes=total_unif,
                       unif20_expert_wall_s=round(unif_experts_time, 2),
                       unif20_wall_s=round(spine_s + unif_experts_time, 2),
                       unif20_projected_40layer_min=round((spine_s + unif_experts_time) * 40 / 60.0, 2),
                       mix1p_expert_bytes=mix_expert_bytes, mix1p_total_bytes=total_mix,
                       mix1p_expert_wall_s=round(mix_wall, 2),
                       mix1p_wall_s=round(spine_s + mix_wall, 2),
                       mix1p_projected_40layer_min=round((spine_s + mix_wall) * 40 / 60.0, 2),
                       extra_unif20_2p0_wall_s=round(t_ex20, 2),
                       script_wall_s=round(time.time() - t_layer, 1),
                       bit_error_max=0.0)
        with open(out_jsonl, 'a') as f:
            f.write(json.dumps(summary, sort_keys=True) + '\n')
        print('LAYER SUMMARY', json.dumps(summary, sort_keys=True), flush=True)
        del mix_gate, mix_up, mix_dn, unif_gate, unif_up, unif_dn, spine_ov, expert_tensors, dense, Hm
        gc.collect(); torch.cuda.empty_cache()
    # final budget record across layers
    summaries = [json.loads(l) for l in open(out_jsonl) if l.strip()]
    summaries = [r for r in summaries if r.get('kind') == 'step2_layer_summary']
    if sorted(r['layer'] for r in summaries) == [0, 1, 2, 3]:
        unif_total = sum(r['unif20_total_bytes'] for r in summaries)
        mix_total = sum(r['mix1p_total_bytes'] for r in summaries)
        spine_total = sum(r['spine_bytes'] for r in summaries)
        assert spine_total == plan['spine_bytes_total']
        assert unif_total <= DEC_BUDGET, (unif_total, DEC_BUDGET)
        assert mix_total <= DEC_BUDGET, (mix_total, DEC_BUDGET)
        budget = dict(kind='step2_final_budget', spine_bytes_total=spine_total,
                      spine_budget=SPINE_BUDGET, decoder_budget=DEC_BUDGET,
                      unif20_expert_bytes=sum(r['unif20_expert_bytes'] for r in summaries),
                      mix1p_expert_bytes=sum(r['mix1p_expert_bytes'] for r in summaries),
                      unif20_decoder_bytes=unif_total, mix1p_decoder_bytes=mix_total,
                      unif20_le_mia=bool(unif_total <= DEC_BUDGET), mix1p_le_mia=bool(mix_total <= DEC_BUDGET),
                      unif20_mean_wall_s=round(sum(r['unif20_wall_s'] for r in summaries) / 4, 2),
                      mix1p_mean_wall_s=round(sum(r['mix1p_wall_s'] for r in summaries) / 4, 2),
                      unif20_max_layer_wall_s=max(r['unif20_wall_s'] for r in summaries),
                      mix1p_max_layer_wall_s=max(r['mix1p_wall_s'] for r in summaries),
                      unif20_projected_40layer_min=round(sum(r['unif20_projected_40layer_min'] for r in summaries) / 4, 2),
                      mix1p_projected_40layer_min=round(sum(r['mix1p_projected_40layer_min'] for r in summaries) / 4, 2),
                      bit_error_max=0.0)
        with open(RES / 'step2_budget116.jsonl', 'a') as f:
            f.write(json.dumps(budget, sort_keys=True) + '\n')
        print('FINAL BUDGET', json.dumps(budget, sort_keys=True), flush=True)


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, choices=['plan', 'quant'])
    ap.add_argument('--layers', default='0,1,2,3')
    args = ap.parse_args()
    if args.stage == 'plan':
        plan_stage(args)
    else:
        quant_compute_stage(args)


if __name__ == '__main__':
    main()
