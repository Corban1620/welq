"""exp118 Step1: full 40-layer crash-resumable sequential WELQ-Col256-OptMix build.
Layers L0..L39: sequential H_seq = 0.80 H_q + 0.20 H_t on cal512_qwen4 (teacher BF16 and
quantized-prefix X_q through BF16 layer), P2B16 spine optimization, sensitivity × routing-frequency
expert allocation within exact cumulative Mia budgets, single-pass expert quantization
(E_batch=32 gate/up and 32 down, P4aB16, p=1.0, mult=1.04, n_prior=2048, blend05), atomic layer
save, immediate strict disk reload + forward X_q through packed layer, and per-layer JSONL log.
"""
from __future__ import annotations
import sys, os, json, time, math, argparse, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextDecoderLayer
from qwen4_stream117 import Qwen4StreamModel
from welq.models.qwen4_stream import SparseNGramEmbedding
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, GAM_R0, deterministic_signs
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
from welq.quant.spine import SPINE_DENSE_MAP
from packed118 import (to_packed_tensor, layer_key_sets, load_base_keys, quantize_int8_rows_packed, tensor_nbytes,
                       count_layer_tensor_bytes, decode_layer_state, CKPT, BASE, WORK, RES,
                       MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1, MIA_EXCL_LM, MIA_LM, MIA_INCL_LM,
                       MIA_ENGRAM, MIA_NONLAYER_FIXED, MIA_ROUTED_EXPERT_BYTES, UPGRADE_UNIT,
                       BASE_LAYER_EXPERTS, decode_welq_packed_to_bf16)
from capture118 import capture_pass
from qwen4_packed118 import make_layer_from_packed

N_PRIOR = 2048.0
DOWN_FLOOR_SCALE = 1.0
EXP_BS_GU = 32
EXP_BS_DN = 32
TOK = WORK / 'cal512_qwen4.pt'
COMPACT_BF16 = WORK / 'engram_compact_cal512_bf16'
COMPACT_NF4 = WORK / 'engram_compact_cal512_nf4'
HESS_DIR = WORK / 'tmp_hess118'
PROGRESS = CKPT / 'progress.json'
LOG = RES / 'step1_build118.jsonl'
EXPECTED_BASE = {2.0: 3*(512*2048*2//8 + (512+2048)*2 + 4)}

def desired_gammas():
    summary = [json.loads(l) for l in open(RES / 'step0_p2b16_118.jsonl') if l.strip()]
    s = [r for r in summary if r.get('kind') == 'p2b16_summary'][0]
    assert s['chosen'] in ('P2B16','P4aB16')
    return tuple(s['chosen_gammas']), s['chosen']

def load_rotary_config():
    m = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16)
    return m.config, m.rotary_emb, m

def embed_hidden_init(tokens, dev='cuda:0'):
    N, T = tokens.shape
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    k = 'model.language_model.embed_tokens.weight'
    Xt = torch.empty((N, T, 8192), dtype=torch.bfloat16)
    Xq = torch.empty((N, T, 8192), dtype=torch.bfloat16)
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        W = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        for a in range(0, N, 8):
            b = min(N, a + 8); ids = tokens[a:b].to(dev)
            emb = torch.nn.functional.embedding(ids, W)
            h = emb.repeat(1, 1, 4).contiguous().to(torch.bfloat16).cpu()
            Xt[a:b] = h; Xq[a:b] = h
            del ids, emb, h
    del W; gc.collect(); torch.cuda.empty_cache()
    return Xt, Xq

def expert_gdiag(dn_mem, counts):
    counts = np.asarray(counts, dtype=np.float64); tot = counts.sum()
    Hd = np.asarray(dn_mem, dtype=np.float32)  # [256,512,512]
    tr = np.einsum('eii->e', Hd) / 512.0
    return float(np.sum((counts / tot) * (counts * tr)))

def gateup_H_eff(gu_mem, ids, counts_t, H_layer_in, dev):
    counts = torch.tensor([float(counts_t[i]) for i in ids], dtype=torch.float32, device=dev)
    Hm = torch.from_numpy(np.asarray(gu_mem[ids], dtype=np.float32)).to(dev)
    w = (N_PRIOR / (counts + N_PRIOR))[:, None, None]
    Hl = H_layer_in.to(dev).float()
    H_eff = (1.0 - w) * Hm + w * Hl[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (1e-6 * d)[:, None, None] * torch.eye(H_eff.shape[-1], device=dev)[None]
    return H_eff.contiguous()

def down_H_eff(dn_mem, ids, counts_t, gdiag, dev):
    counts = torch.tensor([max(float(counts_t[i]), 1.0) for i in ids], dtype=torch.float32, device=dev)
    Hm = torch.from_numpy(np.asarray(dn_mem[ids], dtype=np.float32)).to(dev)
    floor = (float(gdiag) * DOWN_FLOOR_SCALE / counts)[:, None, None]
    H_eff = Hm + floor * torch.eye(Hm.shape[-1], device=dev)[None]
    d = H_eff.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H_eff = H_eff + (2e-5 * d)[:, None, None] * torch.eye(H_eff.shape[-1], device=dev)[None]
    return H_eff.contiguous()

@torch.no_grad()
def compute_scores(Wgu, Wdn, gu_mem, dn_mem, counts_t, H_layer_in, gdiag, dev):
    scores = np.zeros(256, dtype=np.float64)
    tot = max(float(sum(counts_t)), 1.0)
    for b0 in range(0, 256, 32):
        ids = list(range(b0, min(256, b0 + 32)))
        Hg = gateup_H_eff(gu_mem, ids, counts_t, H_layer_in, dev)
        Wg = Wgu[ids].to(dev, dtype=torch.float32)  # [E,1024,2048] combined gate_up
        eg = (torch.bmm(Wg, Hg) * Wg).sum(dim=(1, 2)).cpu().numpy()
        del Hg, Wg
        Hd = down_H_eff(dn_mem, ids, counts_t, gdiag, dev)
        Wd = Wdn[ids].to(dev, dtype=torch.float32)
        ed = (torch.bmm(Wd, Hd) * Wd).sum(dim=(1, 2)).cpu().numpy()
        del Hd, Wd
        for i, e in enumerate(ids):
            p = float(counts_t[e]) / tot
            scores[e] = p * float(eg[i] + ed[i])
        torch.cuda.empty_cache()
    return scores

def allocate_rates(scores, units):
    rates = [2.0] * 256; inc = [0] * 256; res = scores.astype(np.float64).copy()
    avail = list(range(256))
    inc_recs = []
    units = min(int(units), 2 * 256)
    for step in range(units):
        best = max(avail, key=lambda e: (res[e], -e))
        inc[best] += 1
        old = rates[best]
        rates[best] = 2.5 if inc[best] == 1 else 3.0
        res[best] *= 0.514
        if inc[best] >= 2:
            avail.remove(best)
        inc_recs.append(dict(step=step, expert=best, old_rate=old, new_rate=rates[best], score=float(scores[best])))
    return rates, inc_recs

@torch.no_grad()
def quantize_spine(L, layer_type, keys, dense_seq, base_tensors, codec4, gammas):
    entries = {}
    rms_all = []; wall_tot = 0.0; recs = []
    for rel in keys['welq']:
        fam, hkey = SPINE_DENSE_MAP[rel]
        W = base_tensors[rel]
        H = dense_seq[hkey].float().clone()
        d = H.diagonal().mean().clamp_min(1e-12)
        Hn = (H + 1e-6 * d * torch.eye(H.shape[0], dtype=torch.float32)).contiguous()
        t1 = time.time()
        r = quantize_welq_batch(W.float()[None], Hn[None].to(codec4.device), bpw=4.0,
                                n_lut=rate_n_lut(4.0), codec=codec4, blk=choose_blk(W.shape[1]), blk_out=128,
                                mult=1.04, p_bal=1.0, su_mode='blend05', gammas=tuple(gammas))
        st = r['stats']; assert st['bit_error_max'] == 0.0
        ws = time.time() - t1; wall_tot += ws
        M, N = int(W.shape[0]), int(W.shape[1])
        e = {'kind':'welq', 'packed': to_packed_tensor(r['packed']), 'su': r['su'].contiguous().cpu(),
             'sv': r['sv'].contiguous().cpu(), 'Delta': torch.tensor(st['Delta'], dtype=torch.float32),
             'M': M, 'N': N, 'k': int(codec4.k), 'L': int(codec4.L), 'n_lut': int(codec4.n_lut),
             'bpw': 4.0, 'shape': list(W.shape)}
        nb = sum(tensor_nbytes(e[f]) for f in ('packed','su','sv','Delta'))
        assert nb == int(st['stored_bytes']) + 4, (nb, st['stored_bytes'])
        entries[rel] = e
        rms_all.extend([float(x) for x in st['rms']])
        recs.append(dict(kind='spine118', layer=L, key=rel, family=fam, codec='welq_col256', bpw=4.0,
                         stored_bytes=nb, rms=float(st['rms'][0]), bit_error_max=0.0, wall_s=round(ws,2)))
        del r, H, Hn
        gc.collect(); torch.cuda.empty_cache()
    for rel in keys['int8']:
        W = base_tensors[rel]
        t1 = time.time()
        qi, s16, deq, rec = quantize_int8_rows_packed(W)
        entries[rel] = {'kind':'int8', 'q': qi.contiguous(), 'scale': s16.contiguous(),
                        'M': int(W.shape[0]), 'N': int(W.shape[1]), 'shape': list(W.shape)}
        nb = tensor_nbytes(qi) + tensor_nbytes(s16)
        assert nb == rec['stored_bytes']
        rms_all.append(float(rec['rms']))
        wall_tot += time.time() - t1
        recs.append(dict(kind='spine118', layer=L, key=rel, family='QSA_indexer', codec='int8_row', bpw=8.0,
                         stored_bytes=nb, rms=float(rec['rms']), bit_error_max=0.0, wall_s=round(time.time()-t1,3)))
    for rel in keys['raw']:
        t = base_tensors[rel]
        entries[rel] = {'kind':'raw', 'tensor': t.contiguous().cpu()}
    return entries, rms_all, wall_tot, recs

def quantize_experts(L, Wgu, Wdn, rates, gu_mem, dn_mem, counts_t, H_layer_in, gdiag, codecs_exp, dev):
    out = {'gateup': {}, 'down': {}}
    rms_all = []; wall_q = 0.0; recs = []
    for rate in [2.0, 2.5, 3.0]:
        sub = [e for e in range(256) if abs(rates[e] - rate) < 1e-9]
        if not sub: continue
        codec = codecs_exp[rate]
        # gate/up combined [E,1024,2048] sharing one sv/su per expert (matches fused HIP kernel)
        pk_l, su_l, sv_l, de_l = [], [], [], []
        for b0 in range(0, len(sub), EXP_BS_GU):
            ids = sub[b0:b0+EXP_BS_GU]; E = len(ids)
            Hg = gateup_H_eff(gu_mem, ids, counts_t, H_layer_in, dev).contiguous()
            Wgu_b = Wgu[ids].to(device=dev, dtype=torch.float32)  # [E,1024,2048]
            t1 = time.time()
            r = quantize_welq_batch(Wgu_b, Hg, bpw=rate, n_lut=rate_n_lut(rate), mult=1.04,
                                    codec=codec, blk=2048, blk_out=128, p_bal=1.0,
                                    su_mode='blend05', gammas=GAM_R0)
            st = r['stats']; assert st['bit_error_max'] == 0.0
            wall_q += time.time() - t1
            pk_l.append(to_packed_tensor(r['packed'])); su_l.append(r['su'].contiguous().cpu())
            sv_l.append(r['sv'].contiguous().cpu()); de_l.append(torch.tensor(st['Delta'], dtype=torch.float32))
            rms_all.extend([float(x) for x in st['rms']])
            recs.append(dict(kind='expert118', layer=L, direction='gateup', rate=rate, n_experts=E,
                             stored_bytes=int(st['stored_bytes'])+4*E, rms_mean=float(np.mean(st['rms'])),
                             rms_max=float(max(st['rms'])), bit_error_max=0.0, wall_s=round(time.time()-t1,2)))
            del Hg, Wgu_b, r
            gc.collect(); torch.cuda.empty_cache()
        out['gateup'][str(rate)] = {'expert_ids': list(sub),
            'packed': torch.cat(pk_l, dim=0).contiguous(), 'su': torch.cat(su_l, dim=0).contiguous(),
            'sv': torch.cat(sv_l, dim=0).contiguous(), 'Delta': torch.cat(de_l, dim=0).contiguous(),
            'k': int(codec.k), 'L': int(codec.L), 'n_lut': int(codec.n_lut), 'bpw': float(rate),
            'M': 1024, 'N': 2048}
        del pk_l, su_l, sv_l, de_l
        # down
        pk_l, su_l, sv_l, de_l = [], [], [], []
        for b0 in range(0, len(sub), EXP_BS_DN):
            ids = sub[b0:b0+EXP_BS_DN]; E = len(ids)
            Hd = down_H_eff(dn_mem, ids, counts_t, gdiag, dev)
            Wd_in = Wdn[ids].to(device=dev, dtype=torch.float32)
            t1 = time.time()
            r = quantize_welq_batch(Wd_in, Hd, bpw=rate, n_lut=rate_n_lut(rate), mult=1.04,
                                    codec=codec, blk=512, blk_out=128, p_bal=1.0,
                                    su_mode='blend05', gammas=GAM_R0)
            st = r['stats']; assert st['bit_error_max'] == 0.0
            wall_q += time.time() - t1
            pk_l.append(to_packed_tensor(r['packed'])); su_l.append(r['su'].contiguous().cpu())
            sv_l.append(r['sv'].contiguous().cpu()); de_l.append(torch.tensor(st['Delta'], dtype=torch.float32))
            rms_all.extend([float(x) for x in st['rms']])
            recs.append(dict(kind='expert118', layer=L, direction='down', rate=rate, n_experts=E,
                             stored_bytes=int(st['stored_bytes'])+4*E, rms_mean=float(np.mean(st['rms'])),
                             rms_max=float(max(st['rms'])), bit_error_max=0.0, wall_s=round(time.time()-t1,2)))
            del Hd, Wd_in, r
            gc.collect(); torch.cuda.empty_cache()
        out['down'][str(rate)] = {'expert_ids': list(sub),
            'packed': torch.cat(pk_l, dim=0).contiguous(), 'su': torch.cat(su_l, dim=0).contiguous(),
            'sv': torch.cat(sv_l, dim=0).contiguous(), 'Delta': torch.cat(de_l, dim=0).contiguous(),
            'k': int(codec.k), 'L': int(codec.L), 'n_lut': int(codec.n_lut), 'bpw': float(rate),
            'M': 2048, 'N': 512}
        del pk_l, su_l, sv_l, de_l
    return out, rms_all, wall_q, recs

@torch.no_grad()
def forward_packed_layer(L, layer_data, Xq, tokens, config, rotary_emb, dev, bs=8):
    t0 = time.time()
    layer, load_s = make_layer_from_packed(config, str(BASE), json.load(open(BASE/'model.safetensors.index.json'))['weight_map'],
                                           L, layer_data, str(COMPACT_NF4), device=dev, dtype=torch.bfloat16)
    N, T = tokens.shape
    am = torch.ones((bs, T), dtype=torch.long, device=dev)
    dummy = torch.empty((bs, T, 2048), dtype=torch.bfloat16, device=dev)
    pos = rotary_emb(dummy, torch.arange(T, device=dev).view(1,1,-1).expand(4, bs, -1)[1:])
    conv = create_recurrent_attention_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    comp = create_compression_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    del dummy
    t1 = time.time()
    for a in range(0, N, bs):
        b = min(N, a + bs)
        h = Xq[a:b].to(dev); ids = tokens[a:b].to(dev)
        out = layer(h, position_embeddings=pos, attention_mask=comp, conv_mask=conv, cache=None, ple_input_ids=ids)
        Xq[a:b] = out.to(torch.bfloat16).cpu()
        del h, ids, out
    fwd_s = time.time() - t1
    del layer; gc.collect(); torch.cuda.empty_cache()
    return round(load_s,2), round(fwd_s,2)

def compute_hidden_sqnr(Xt, Xq, bs=8):
    t0 = time.time(); sig = err = 0.0
    N = Xt.shape[0]
    for a in range(0, N, bs):
        b = min(N, a + bs)
        xt = Xt[a:b].float(); xq = Xq[a:b].float()
        sig += float((xt * xt).sum()); err += float(((xq - xt).square()).sum())
        del xt, xq
    sqnr = 10 * math.log10(sig / max(err, 1e-30)); rms = 100 * math.sqrt(err / max(sig, 1e-30))
    return round(sqnr, 4), round(rms, 4), round(time.time()-t0, 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='0-39')
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--max-layers', type=int, default=None)
    ap.add_argument('--reset', action='store_true')
    args = ap.parse_args()
    t_all = time.time()
    CKPT.mkdir(parents=True, exist_ok=True)
    HESS_DIR.mkdir(parents=True, exist_ok=True)
    gammas, p2chosen = desired_gammas()
    if args.reset:
        for p in CKPT.glob('layer_*.pt'): p.unlink()
        if PROGRESS.exists(): PROGRESS.unlink()
        if LOG.exists(): LOG.unlink()
    tokens = torch.load(str(TOK), weights_only=False)['tokens'].long()
    assert tokens.shape == (512, 1024)
    # determine start
    start = 0; carry = 0; cum_stored = 0; cum_mia = 0
    if PROGRESS.exists():
        pr = json.loads(PROGRESS.read_text())
        start = int(pr['next_layer'])
        cum_stored = 0; cum_mia = 0
        for L in range(start):
            pL = CKPT / f'layer_{L:02d}.pt'
            assert pL.exists(), f'missing layer {L} for resume start {start}'
            mL = torch.load(str(pL), map_location='cpu', weights_only=False)['meta']
            cum_stored += int(mL['stored_bytes']); cum_mia += int(mL['mia_layer_bytes'])
        carry = cum_mia - cum_stored
        print('RESUME from layer', start, 'carry', carry, 'cum_stored', cum_stored, flush=True)
    else:
        if LOG.exists(): LOG.unlink()
    # parse layers spec
    layers = []
    for part in args.layers.split(','):
        if '-' in part:
            a, b = part.split('-'); layers.extend(range(int(a), int(b)+1))
        else: layers.append(int(part))
    if args.max_layers is not None: layers = layers[:args.max_layers]
    config, rotary_emb, _base_m = load_rotary_config()
    base_bf16 = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, compact_engram_dir=str(COMPACT_BF16))
    base_nf4 = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, compact_engram_dir=str(COMPACT_NF4))
    weight_map = json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    dev = 'cuda:0'
    # hidden states
    if start == 0:
        Xt, Xq = embed_hidden_init(tokens, dev)
    else:
        # rebuild hidden states by replaying completed layers deterministically
        Xt, Xq = embed_hidden_init(tokens, dev)
        print('rebuilding hidden states through layers 0..', start-1, flush=True)
        for Lr in range(start):
            ks = layer_key_sets(Lr, weight_map)
            lay = base_bf16._make_layer(Lr)
            # teacher X_t replay (no capture): use simple forward batches
            bs = args.bs; N, T = tokens.shape
            am = torch.ones((bs, T), dtype=torch.long, device=dev); dummy = torch.empty((bs,T,2048), dtype=torch.bfloat16, device=dev)
            pos = base_bf16.rotary_emb(dummy, torch.arange(T, device=dev).view(1,1,-1).expand(4,bs,-1)[1:])
            conv = create_recurrent_attention_mask(config=base_bf16.config, inputs_embeds=dummy, attention_mask=am, cache=None)
            comp = create_compression_mask(config=base_bf16.config, inputs_embeds=dummy, attention_mask=am, cache=None)
            with torch.no_grad():
                for a in range(0,N,bs):
                    b=min(N,a+bs); h=Xt[a:b].to(dev); ids=tokens[a:b].to(dev)
                    out=lay(h,position_embeddings=pos,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=ids)
                    Xt[a:b]=out.to(torch.bfloat16).cpu(); del h,ids,out
            del lay; gc.collect(); torch.cuda.empty_cache()
            # packed X_q replay
            ld = torch.load(str(CKPT / f'layer_{Lr:02d}.pt'), map_location='cpu', weights_only=False)
            forward_packed_layer(Lr, ld, Xq, tokens, base_bf16.config, base_bf16.rotary_emb, dev, bs=bs)
            del ld; gc.collect(); torch.cuda.empty_cache()
        print('hidden rebuild done %.0fs' % (time.time()-t_all), flush=True)
    # codecs
    codec4 = Col256Codec(4.0, None, rate_n_lut(4.0))
    codecs_exp = {2.0: Col256Codec(2.0, None, rate_n_lut(2.0)),
                  2.5: Col256Codec(2.5, 9, rate_n_lut(2.5)),
                  3.0: Col256Codec(3.0, None, rate_n_lut(3.0))}
    for L in layers:
        if L < start: continue
        tl0 = time.time()
        ltype = 'GDN' if (L % 4 != 3) else 'QSA'
        mia_budget = MIA_LAYER_L1 if L == 1 else (MIA_LAYER_GDN if ltype == 'GDN' else MIA_LAYER_QSA)
        print('=== LAYER', L, ltype, 'budget', mia_budget, 'carry', carry, flush=True)
        # 1) sequential H_t / H_q capture
        tc = time.time()
        lay_t = base_bf16._make_layer(L)
        # attach config/rotary args are passed directly
        rec_t = capture_pass(lay_t, tokens, Xt, ltype, config=base_bf16.config, rotary_emb=base_bf16.rotary_emb,
                             write_output=True, bs=args.bs, device=dev, role='teacher', hess_dir=str(HESS_DIR))
        t_teacher = time.time() - tc
        print('  teacher capture %.1fs' % t_teacher, flush=True)
        tc2 = time.time()
        if L == 1:
            pfx = f'model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
            ng_nf4 = SparseNGramEmbedding(str(BASE), weight_map, pfx, device=dev, dtype=torch.bfloat16, compact_dir=str(COMPACT_NF4))
            lay_t.ple.ple_embedding.ngram_embedding = ng_nf4
        rec_q = capture_pass(lay_t, tokens, Xq, ltype, config=base_bf16.config, rotary_emb=base_bf16.rotary_emb,
                             write_output=False, bs=args.bs, device=dev, role='quant', hess_dir=str(HESS_DIR))
        t_qcap = time.time() - tc2
        print('  quant capture %.1fs hq_ht_rel %.4f' % (t_qcap, rec_q['hq_ht_expert_rel_rms']), flush=True)
        counts_t = rec_t['counts']; counts_q = rec_q['counts']
        dense_seq = torch.load(str(HESS_DIR / 'dense_seq.pt'), weights_only=False)
        gu_mem = np.load(str(HESS_DIR / 'gateup.npy'), mmap_mode='r')
        dn_mem = np.load(str(HESS_DIR / 'down.npy'), mmap_mode='r')
        # 2) spine quantization: reuse loaded BF16 layer tensors
        ts = time.time()
        ks = layer_key_sets(L, weight_map)
        sdict = lay_t.state_dict()
        base_all = {}
        for rel in ks['welq'] + ks['int8'] + ks['raw']:
            base_all[rel] = sdict[rel].detach().to('cpu', copy=True)
        del sdict, lay_t
        gc.collect(); torch.cuda.empty_cache()
        spine_entries, spine_rms, spine_wall, spine_recs = quantize_spine(L, ltype, ks, dense_seq, base_all, codec4, gammas)
        spine_bytes = sum(tensor_nbytes(e['tensor']) if e['kind']=='raw' else
                          (sum(tensor_nbytes(e[f]) for f in ('packed','su','sv','Delta')) if e['kind']=='welq'
                           else tensor_nbytes(e['q'])+tensor_nbytes(e['scale']))
                          for e in spine_entries.values())
        t_spine = time.time() - ts
        print('  spine %.1fs bytes %d' % (t_spine, spine_bytes), flush=True)
        # 3) expert allocation + quant
        te = time.time()
        Wgu = base_all.get('mlp.experts.gate_up_proj')
        if Wgu is None:
            ex_t = load_base_keys(L, ['mlp.experts.gate_up_proj','mlp.experts.down_proj'])
            Wgu = ex_t['mlp.experts.gate_up_proj']; Wdn = ex_t['mlp.experts.down_proj']
            del ex_t
        else:
            Wdn = base_all.get('mlp.experts.down_proj')
        gdiag = expert_gdiag(dn_mem, counts_t)
        scores = compute_scores(Wgu, Wdn, gu_mem, dn_mem, counts_t, dense_seq['layer_in'], gdiag, dev)
        slack_layer = mia_budget - spine_bytes - BASE_LAYER_EXPERTS
        funds = carry + slack_layer
        max_units_layer = max(0, int(slack_layer // UPGRADE_UNIT)) if slack_layer > 0 else 0
        units = min(max_units_layer, max(0, int(funds // UPGRADE_UNIT)) if funds > 0 else 0)
        rates, inc_recs = allocate_rates(scores, units)
        n20 = sum(1 for r in rates if r == 2.0); n25 = sum(1 for r in rates if r == 2.5); n30 = sum(1 for r in rates if r == 3.0)
        planned_expert_bytes = BASE_LAYER_EXPERTS + int(units) * UPGRADE_UNIT
        expert_entries, exp_rms, exp_core_s, exp_recs = quantize_experts(L, Wgu, Wdn, rates, gu_mem, dn_mem, counts_t,
                                                                         dense_seq['layer_in'], gdiag, codecs_exp, dev)
        t_exp = time.time() - te
        print('  experts total %.1fs core %.1fs n20/25/30 %d/%d/%d' % (t_exp, exp_core_s, n20, n25, n30), flush=True)
        # assemble layer_data and verify bytes
        layer_data = {'format':'welq_qwen4_35b_12gb_v118_layer_v1', 'layer': L, 'type': ltype,
                      'tensors': spine_entries, 'experts': expert_entries,
                      'meta': {'type': ltype, 'mia_layer_bytes': int(mia_budget), 'spine_bytes': int(spine_bytes),
                               'n_2_0': n20, 'n_2_5': n25, 'n_3_0': n30, 'rates': rates,
                               'increments': inc_recs, 'p2b16_chosen': p2chosen, 'gammas': list(gammas),
                               'counts_t': counts_t, 'counts_q': counts_q,
                               'hq_ht_expert_rel_rms': rec_q['hq_ht_expert_rel_rms'],
                               'capture_teacher_s': round(t_teacher,2), 'capture_quant_s': round(t_qcap,2),
                               'spine_wall_s': round(spine_wall,2), 'expert_wall_s': round(t_exp,2),
                               'expert_core_s': round(exp_core_s,2)}}
        stored_bytes = count_layer_tensor_bytes(layer_data)
        cum_new = cum_stored + stored_bytes
        cum_mia_new = cum_mia + mia_budget
        assert cum_new <= cum_mia_new, (L, cum_new, cum_mia_new)
        assert stored_bytes <= mia_budget, (L, stored_bytes, mia_budget)
        assert stored_bytes == spine_bytes + planned_expert_bytes, (L, stored_bytes, spine_bytes, planned_expert_bytes)
        all_rms = spine_rms + exp_rms
        mean_rms = float(np.mean(all_rms)) if all_rms else 0.0
        max_rms = float(np.max(all_rms)) if all_rms else 0.0
        layer_data['meta'].update({'stored_bytes': int(stored_bytes), 'expert_bytes': int(planned_expert_bytes),
                                   'mean_rms': round(mean_rms,5), 'max_rms': round(max_rms,5),
                                   'bit_error_max': 0.0, 'cumulative_stored': int(cum_new),
                                   'cumulative_mia': int(cum_mia_new),
                                   'carry_after': int(cum_mia_new - cum_new)})
        # 4) save atomically
        tsv = time.time()
        tmp = CKPT / f'layer_{L:02d}.pt.tmp'
        torch.save(layer_data, str(tmp)); os.replace(str(tmp), str(CKPT / f'layer_{L:02d}.pt'))
        save_s = time.time() - tsv
        file_bytes = (CKPT / f'layer_{L:02d}.pt').stat().st_size
        # 5) reload packed layer and forward X_q
        tld = torch.load(str(CKPT / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        load_s, fwd_s = forward_packed_layer(L, tld, Xq, tokens, base_bf16.config, base_bf16.rotary_emb, dev, bs=args.bs)
        del tld
        sqnr_db, seq_rms, sqnr_s = compute_hidden_sqnr(Xt, Xq, bs=args.bs)
        wall = time.time() - tl0
        carry = cum_mia_new - cum_new
        cum_stored = cum_new; cum_mia = cum_mia_new
        rec = dict(kind='build_layer118', layer=L, type=ltype, stored_bytes=int(stored_bytes),
                   mia_layer_bytes=int(mia_budget), n_20=int(n20), n_25=int(n25), n_30=int(n30),
                   mean_rms_pct=round(100*mean_rms,4), max_rms_pct=round(100*max_rms,4),
                   cal_sqnr_db=sqnr_db, cal_rms_pct=seq_rms, bit_error=0.0,
                   wall_s=round(wall,2), capture_teacher_s=round(t_teacher,2), capture_quant_s=round(t_qcap,2),
                   spine_s=round(t_spine,2), expert_s=round(t_exp,2), expert_core_s=round(exp_core_s,2),
                   save_s=round(save_s,2), reload_load_s=load_s, reload_fwd_s=fwd_s, sqnr_s=sqnr_s,
                   hq_ht_expert_rel_rms=rec_q['hq_ht_expert_rel_rms'],
                   file_bytes=int(file_bytes), spine_bytes=int(spine_bytes), expert_bytes=int(planned_expert_bytes),
                   carry_after=int(carry), cumulative_stored=int(cum_new), cumulative_mia=int(cum_mia_new),
                   p2b16_chosen=p2chosen, bit_error_max=0.0,
                   layer_file=str((CKPT / f'layer_{L:02d}.pt').relative_to(ROOT)))
        with open(LOG, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        # persist detailed subrecords? store per-layer spine/expert recs in side jsonl for audit
        with open(RES / 'step1_subrecords118.jsonl', 'a') as f:
            for rr in spine_recs + exp_recs:
                rr = dict(rr); rr['layer'] = L; f.write(json.dumps(rr, sort_keys=True) + '\n')
        # progress atomic
        prog = dict(next_layer=L+1, carry_bytes=int(carry), cumulative_stored=int(cum_new), cumulative_mia=int(cum_mia_new))
        ptmp = CKPT / 'progress.json.tmp'; ptmp.write_text(json.dumps(prog, indent=1, sort_keys=True)); os.replace(str(ptmp), str(PROGRESS))
        print('LAYER', L, 'DONE', json.dumps({k: rec[k] for k in ('stored_bytes','n_20','n_25','n_30','mean_rms_pct','max_rms_pct','cal_sqnr_db','wall_s','carry_after')}), flush=True)
        del layer_data, spine_entries, expert_entries, base_all, Wgu, Wdn, dense_seq, gu_mem, dn_mem
        gc.collect(); torch.cuda.empty_cache()
    print('BUILD LAYERS DONE range', args.layers, 'total wall_s %.1f' % (time.time()-t_all), flush=True)

if __name__ == '__main__': main()
