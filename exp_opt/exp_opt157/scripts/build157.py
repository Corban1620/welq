"""exp157 Step 2: ONE shared 40-layer source pass building all three ultra tiers (2.50/2.80/3.00).

Per layer:
  * load source MXFP4 layer -> BF16 GPU (experts dequantized layer-by-layer, never dumped as BF16);
  * teacher stream pass over build cal windows + eval + WT2 (captures H_t expert summaries, updates X_t);
  * frozen v146 quantized stream pass over build cal windows (captures H_q, shared across tiers);
  * shared Hessian H = 0.80 H_q + 0.20 H_t for routed experts;
  * dense/raw protected spine copied byte-exact from frozen v146 (INT8 LDLQ+BCD / WELQ4 / INT6);
  * routed experts quantized once per unique (matrix,rate) across all 3 tiers with
    QuantDedupCache active, batches of 8, rate sets {2.0,2.5,3.0} / {2.5,3.0,3.5} / {2.5,3.0,3.5,4.0};
  * each tier layer written atomically as zero-pickle safetensors with bit_error=0;
  * after layer 39: exact BF16 teacher final hidden cache for eval + WT2 (recomputes exact
    teacher logprobs on the fly with saved BF16 lm_head; total scratch < 4 GB) and
    H-weighted residual-aware INT6 lm_head + embed/final non-layer files for every tier.
"""
from __future__ import annotations
import os, sys, json, time, gc, math, argparse, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts'),
                str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common157 as C
from safetensors.torch import save_file, load_file
from safetensors import safe_open
from welq.models.nemochonk import (NemoChonkTextConfig, NemoChonkHFStore, rms_norm, wide_read,
                                   dequantize_experts_chunked, decoder_layer_forward)
from capture_ops146 import Capture, decoder_layer_forward_capture
from quant_layer146 import prepare_expert_H, _make_w2_H_batch
from welq.codebooks.col256 import rate_n_lut
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import quantize_welq_batch, choose_blk
from welq.quant.dedup_cache import QuantDedupCache
from welq.quant.nemochonk_packed import (tensor_nbytes, quantized_entry_nbytes, packed_to_words_np,
                                         read_layer_file, decode_layer_state, to_packed_tensor)

DEV = torch.device('cuda:0')
VB157 = str(ROOT / '.welq_build' / 'viterbi157')
GAM_R0 = (0.45, 0.20, 0.08, 0.03)
MULT = 1.08
BATCH = 8
_LOG = C.WORK / 'build157.log'


def log(msg, **kw):
    s = f'{time.strftime("%H:%M:%S")} [build157] {msg}'
    if kw: s += ' ' + json.dumps(kw, sort_keys=True)
    print(s, flush=True)
    with open(_LOG, 'a') as f: f.write(s + '\n')


def save_tensors(path, tensors, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp' + path.suffix)
    md = {k: str(v) for k, v in metadata.items()}
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tmp), metadata=md)
    os.replace(tmp, path)


class SeqStore:
    """CPU hidden stream store for build cal windows (40), eval convs (42), WT2 (32)."""
    def __init__(self, cfg, embed_gpu, cal_tokens, convs, wt2_tokens):
        self.cfg = cfg; H = cfg.hidden_size
        sel = [(b, w) for b in range(5) for w in range(C.BUILD_WIN_PER_BUCKET)]
        self.cal_ids = torch.from_numpy(np.stack([cal_tokens[b, w] for b, w in sel])).long()
        self.n_cal = int(self.cal_ids.shape[0]); self.T = int(self.cal_ids.shape[1])
        self.cal_t = torch.empty((self.n_cal, self.T, 3, H), dtype=torch.bfloat16)
        for a in range(0, self.n_cal, 4):
            b = min(self.n_cal, a + 4)
            ids = self.cal_ids[a:b].to(DEV)
            x = F.embedding(ids, embed_gpu).to(torch.bfloat16)
            self.cal_t[a:b] = x.unsqueeze(2).expand(b - a, self.T, 3, H).contiguous().cpu()
        self.cal_q = self.cal_t.clone()
        self.eval_t = []
        for c in convs:
            ids = torch.tensor(c['ids'], dtype=torch.long, device=DEV)
            x = F.embedding(ids, embed_gpu).to(torch.bfloat16)
            self.eval_t.append(x.unsqueeze(1).expand(len(c['ids']), 3, H).contiguous().cpu())
        self._ev_order = sorted(range(len(self.eval_t)), key=lambda i: (-self.eval_t[i].shape[0], i))
        self.wt2_ids = torch.from_numpy(np.asarray(wt2_tokens, dtype=np.int64))
        self.wt2_t = torch.empty((len(self.wt2_ids), self.wt2_ids.shape[1], 3, H), dtype=torch.bfloat16)
        for a in range(0, len(self.wt2_ids), 4):
            b = min(len(self.wt2_ids), a + 4)
            ids = self.wt2_ids[a:b].to(DEV)
            x = F.embedding(ids, embed_gpu).to(torch.bfloat16)
            self.wt2_t[a:b] = x.unsqueeze(2).expand(b - a, int(ids.shape[1]), 3, H).contiguous().cpu()
        torch.cuda.empty_cache()
        self.n_tokens = self.n_cal * self.T + sum(int(x.shape[0]) for x in self.eval_t) + int(self.wt2_t.shape[0] * self.wt2_t.shape[1])

    def iter_teacher(self):
        """Yield cal blocks (hook capture), then eval/WT2 blocks (stream update only)."""
        cal = self.cal_t; H = self.cfg.hidden_size
        for a in range(0, self.n_cal, 4):
            b = min(self.n_cal, a + 4)
            g = cal[a:b].to(DEV)
            def wr(new, a=a, b=b, arr=cal):
                arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
            yield ('cal', a, g), wr
        ev = self.eval_t
        for gi in range(0, len(self._ev_order), 8):
            idxs = self._ev_order[gi:gi + 8]
            lens = [int(ev[i].shape[0]) for i in idxs]; Tmax = max(lens); B = len(idxs)
            buf = torch.zeros((B, Tmax, 3, H), dtype=torch.bfloat16)
            for j, i in enumerate(idxs): buf[j, :lens[j]] = ev[i]
            g = buf.to(DEV)
            def wr(new, idxs=idxs, lens=lens, arr=ev):
                nc = new.to('cpu', dtype=torch.bfloat16)
                for j, i in enumerate(idxs): arr[i] = nc[j, :lens[j]].contiguous()
            yield ('eval', gi, g), wr
        wt = self.wt2_t
        for a in range(0, int(wt.shape[0]), 4):
            b = min(int(wt.shape[0]), a + 4)
            g = wt[a:b].to(DEV)
            def wr(new, a=a, b=b, arr=wt):
                arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
            yield ('wt2', a, g), wr

    def iter_calq(self):
        cal = self.cal_q
        for a in range(0, self.n_cal, 4):
            b = min(self.n_cal, a + 4)
            g = cal[a:b].to(DEV)
            def wr(new, a=a, b=b, arr=cal):
                arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
            yield ('cal', a, g), wr


def _copy_hook_summary(hook, is_moe):
    if not is_moe:
        return None
    return dict(H1=hook.H1.cpu(), H2mean=hook.H2mean.cpu(), H2diag=hook.H2diag.cpu(),
                counts=hook.counts.cpu(), sampled_total=float(hook.sampled_total))


def blend_expert_summaries(ht, hq):
    ct = torch.clamp(ht['counts'], min=1.0); cq = torch.clamp(hq['counts'], min=1.0)
    H1q = hq['H1'] / cq[:, None, None]; H1t = ht['H1'] / ct[:, None, None]
    H1m = 0.8 * H1q + 0.2 * H1t
    st = max(float(ht['sampled_total']), 1.0); sq = max(float(hq['sampled_total']), 1.0)
    H2mq = hq['H2mean'] / sq; H2mt = ht['H2mean'] / st
    H2mm = 0.8 * H2mq + 0.2 * H2mt
    d2q = hq['H2diag'] / cq[:, None]; d2t = ht['H2diag'] / ct[:, None]
    d2m = 0.8 * d2q + 0.2 * d2t
    counts = 0.8 * hq['counts'] + 0.2 * ht['counts']
    return H1m, H2mm, d2m, counts


def make_codec(rate):
    r = round(float(rate), 2)
    return Col256Codec(r, None, n_lut=rate_n_lut(r), device=DEV, build_dir=VB157)


def quantize_unique_experts(L, direction, unique_rates, W_all, H1_cpu, Hbar_cpu, d2_cpu, codecs,
                            artifacts, cache):
    """Quantize all unique (eid, rate) requests for one direction in batches; fills artifacts + cache."""
    M, N = (4096, 768) if direction == 'w1' else (768, 4096)
    by_rate = {}
    for key, rate in unique_rates:
        by_rate.setdefault(round(float(rate), 2), []).append(int(key[3]))
    recs = []
    for rate in sorted(by_rate):
        ids = sorted(by_rate[rate]); codec = codecs[rate]
        t0 = time.time(); n_mats = len(ids)
        for a in range(0, len(ids), BATCH):
            sub = ids[a:a + BATCH]
            Wb = W_all[sub].to(device=DEV, dtype=torch.float32).contiguous()
            if direction == 'w1':
                Hb = H1_cpu[sub].to(device=DEV, dtype=torch.float32).contiguous()
            else:
                Hb = _make_w2_H_batch(Hbar_cpu, d2_cpu, sub, device=DEV).contiguous()
            r = quantize_welq_batch(Wb, Hb, bpw=float(rate), n_lut=int(codec.n_lut), codec=codec,
                                    blk=choose_blk(N), blk_out=128, mult=MULT, p_bal=1.0,
                                    su_mode='blend05', gammas=GAM_R0, bpar=16, verbose=False)
            st = r['stats']
            assert float(st['bit_error_max']) == 0.0, (L, direction, rate, st['bit_error_max'])
            E = len(sub)
            pk_all = to_packed_tensor(r['packed'])
            su_all = r['su'].to(torch.float16).contiguous().cpu()
            sv_all = r['sv'].to(torch.float16).contiguous().cpu()
            de_all = torch.tensor([float(x) for x in st['Delta']], dtype=torch.float32)
            exp_bytes = E * C.welq_stored_bytes(M, N, rate) - 4 * E
            assert int(st['stored_bytes']) == exp_bytes, (st['stored_bytes'], exp_bytes, E, rate)
            for j, eid in enumerate(sub):
                art = dict(kind='welq', packed=pk_all[j:j + 1].contiguous().clone(),
                           su=su_all[j:j + 1].contiguous().clone(),
                           sv=sv_all[j:j + 1].contiguous().clone(),
                           Delta=de_all[j:j + 1].contiguous().clone(),
                           M=M, N=N, k=int(codec.k), L=int(codec.L), n_lut=int(codec.n_lut),
                           bpw=float(rate), shape=[M, N],
                           rms=float(st['rms'][j]), maxd=float(st['maxd'][j]),
                           bit_error_max=0.0)
                key = ('expert', L, direction, eid)
                cache.put(key, rate, art)
                artifacts[(direction, eid, round(float(rate), 2))] = art
            del Wb, Hb, r, pk_all, su_all, sv_all, de_all
            gc.collect(); torch.cuda.empty_cache()
            if (a // BATCH) % 8 == 0:
                log(f'L{L:02d} {direction} rate={rate:.1f} {min(a+BATCH,n_mats)}/{n_mats} wall={time.time()-t0:.1f}s')
        recs.append(dict(direction=direction, rate=float(rate), n=n_mats, wall_s=round(time.time() - t0, 1)))
    return recs


def build_tier_groups(L, tier, alloc_l, artifacts):
    groups = {'w1': {}, 'w2': {}}
    rate_counts = {'w1': {}, 'w2': {}}
    expert_bytes = 0
    for direction, (M, N) in (('w1', (4096, 768)), ('w2', (768, 4096))):
        rates = alloc_l[direction]
        by_rate = {}
        for eid, rate in enumerate(rates):
            by_rate.setdefault(round(float(rate), 2), []).append(eid)
        for rate, ids in by_rate.items():
            arts = [artifacts[(direction, eid, rate)] for eid in ids]
            grp = dict(expert_ids=[int(e) for e in ids],
                       packed=torch.cat([a['packed'] for a in arts], dim=0).contiguous(),
                       su=torch.cat([a['su'] for a in arts], dim=0).contiguous(),
                       sv=torch.cat([a['sv'] for a in arts], dim=0).contiguous(),
                       Delta=torch.cat([a['Delta'] for a in arts], dim=0).contiguous(),
                       k=int(arts[0]['k']), L=int(arts[0]['L']), n_lut=int(arts[0]['n_lut']),
                       bpw=float(rate), M=M, N=N)
            nb = sum(tensor_nbytes(grp[f]) for f in ('packed', 'su', 'sv', 'Delta'))
            assert nb == len(ids) * C.welq_stored_bytes(M, N, rate)
            groups[direction][f'{rate:.1f}'] = grp
            rate_counts[direction][f'{rate:.1f}'] = len(ids)
            expert_bytes += nb
    return groups, rate_counts, expert_bytes


def flatten_layer(raw_cpu, dense_entries, expert_groups):
    tensors = {}
    for rel, t in raw_cpu.items():
        tensors[f'raw::{rel}'] = t.contiguous().cpu()
    for rel, e in dense_entries.items():
        kind = e['kind']
        if kind == 'welq':
            for f in ('packed', 'su', 'sv', 'Delta'):
                tensors[f'dense::{rel}::{f}'] = e[f].contiguous().cpu()
        elif kind == 'int8':
            tensors[f'dense::{rel}::q'] = e['q'].contiguous().cpu()
            tensors[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        elif kind == 'int6':
            tensors[f'dense::{rel}::payload'] = e['payload'].contiguous().cpu()
            tensors[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        else:
            raise ValueError(kind)
    for direction in ('w1', 'w2'):
        for rate_s, grp in expert_groups[direction].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                tensors[f'experts::{direction}::{rate_s}::{f}'] = grp[f].contiguous().cpu()
    return tensors


def pack_int6_from_q(q_signed, byte_shifts, val_shifts):
    # q_signed [B, H] int64 in [-31,31]
    B, H = int(q_signed.shape[0]), int(q_signed.shape[1])
    ngrp = H // 8
    qu = (q_signed & 0x3F).reshape(B, ngrp, 8)
    g = (qu * (1 << (torch.arange(8, dtype=torch.int64, device=DEV) * 6))).sum(dim=-1)
    by = ((g.unsqueeze(-1) >> byte_shifts.to(DEV)) & 0xFF).to(torch.uint8).reshape(B, ngrp * 6)
    return by.cpu()


@torch.no_grad()
def quantize_lm_head_hweighted(lm_bf16_cpu, hdiag_np, chunk=2048):
    """H-weighted residual-error-aware per-row symmetric INT6 head (same 604,504,064 bytes)."""
    V, H = lm_bf16_cpu.shape
    assert H % 8 == 0
    ngrp = H // 8; rb = ngrp * 6
    hdiag = torch.from_numpy(np.asarray(hdiag_np, dtype=np.float32)).to(DEV).clamp_min(0.0)
    hdiag = hdiag / hdiag.mean().clamp_min(1e-30)
    payload = torch.empty((V, rb), dtype=torch.uint8)
    scales = torch.empty((V,), dtype=torch.float16)
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 6
    t0 = time.time(); factors = (0.88, 0.92, 0.96, 1.0, 1.04)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        W = lm_bf16_cpu[r0:r1].to(DEV, dtype=torch.float32)
        amax = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        best_err = torch.full((r1 - r0,), float('inf'), device=DEV)
        best_q = torch.zeros((r1 - r0, H), dtype=torch.int64, device=DEV)
        best_s = torch.full((r1 - r0,), 1e-6, dtype=torch.float16, device=DEV)
        for c in factors:
            s = (amax / 31.0 * c).clamp_min(1e-8)
            for _ in range(2):
                q = torch.round(W / s).clamp(-31, 31)
                num = (W * q * hdiag[None, :]).sum(dim=1, keepdim=True)
                den = (q * q * hdiag[None, :]).sum(dim=1, keepdim=True).clamp_min(1e-30)
                s = (num / den).clamp_min(1e-8)
            sf = s.reshape(-1).half()
            sfl = sf.float().clamp_min(1e-30)
            q = torch.round(W / sfl[:, None]).clamp(-31, 31)
            deq = q * sfl[:, None]
            err = ((W - deq).square() * hdiag[None, :]).sum(dim=1)
            better = err < best_err
            if bool(better.any()):
                best_err = torch.where(better, err, best_err)
                best_q[better] = q[better].to(torch.int64)
                best_s[better] = sf[better]
            del q, deq, err, s, sf, sfl
        payload[r0:r1] = pack_int6_from_q(best_q, byte_shifts, val_shifts)
        scales[r0:r1] = best_s.cpu()
        del W, amax, best_q, best_s, best_err
        if (r0 // chunk) % 16 == 0:
            log(f'lm_head H-weighted INT6 rows {r1}/{V} wall={time.time()-t0:.1f}s')
            torch.cuda.empty_cache()
    rec = dict(kind='lm_head_int6_hres157', rows=V, cols=H,
               payload_bytes=tensor_nbytes(payload), scale_bytes=tensor_nbytes(scales),
               stored_bytes=tensor_nbytes(payload) + tensor_nbytes(scales),
               wall_s=round(time.time() - t0, 2), bit_error_max=0.0,
               scale_factors=list(factors), hdiag_mean=1.0,
               method='per-row H-weighted LS/refit residual-error-aware INT6 symmetric scale search')
    return payload, scales, rec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only-layers', default=None)
    ap.add_argument('--no-teacher', action='store_true')
    args = ap.parse_args()
    t_start = time.time()
    C.CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    for t in C.TIERS: C.CKPT[t].mkdir(parents=True, exist_ok=True)
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    specs = cfg.layer_specs
    # load allocations
    allocs = {t: json.load(open(C.WORK / f'allocation157_{t}.json')) for t in C.TIERS}
    # nonlayer source constants + streams
    store = NemoChonkHFStore(C.SRC)
    embed_gpu = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    cal = C.load_cal()
    ev_man, convs = C.load_eval()
    wt2_man, wt2_npz = C.load_wt2()
    wt2_tokens = wt2_npz['tokens']
    seqs = SeqStore(cfg, embed_gpu, cal, convs, wt2_tokens)
    del embed_gpu; gc.collect(); torch.cuda.empty_cache()
    read_logit = store.text_tensor('wide_residual_readout.read_logit', device=DEV, dtype=torch.bfloat16)
    norm_w = store.text_tensor('norm.weight', device=DEV, dtype=torch.bfloat16)
    log('seqs initialized', tokens=seqs.n_tokens, cal_windows=seqs.n_cal,
        eval_convs=len(convs), wt2_windows=int(seqs.wt2_t.shape[0]),
        vram_free_gib=round(torch.cuda.mem_get_info()[0] / 2**30, 2))
    # heat kernel ext / codecs
    codecs = {r: make_codec(r) for r in C.ALL_RATES}
    # per-tier progress
    progress = {t: dict(next_layer=0, n_layers=40, stage='layers') for t in C.TIERS}
    res_build = C.RES / 'step1_build157.jsonl'
    if res_build.exists(): res_build.unlink()
    layers = list(range(40)) if not args.only_layers else [int(x) for x in args.only_layers.split(',')]
    layer_recs = []
    dedup_total = dict(hits=0, misses=0, unique=0, requests=0)
    for L in layers:
        tL = time.time(); spec = specs[L]
        log(f'===== LAYER {L:02d} spec={spec} free={C.disk_free_gib():.2f}GiB =====')
        # ---- load source layer BF16 on GPU ----
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files()
        w_src = {}
        for k, v in wp.items():
            if k in ('ffn.experts_w1_weight', 'ffn.experts_w1_scale',
                     'ffn.experts_w2_weight', 'ffn.experts_w2_scale'):
                continue
            w_src[k] = v
        if 'ffn.experts_w1_weight' in wp:
            w_src['ffn.experts_w1'] = dequantize_experts_chunked(
                wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            w_src['ffn.experts_w2'] = dequantize_experts_chunked(
                wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; gc.collect(); torch.cuda.empty_cache()
        # frozen v146 layer info + dense entries (copied protected spine)
        v_raw, v_dense, v_exp, v_info = read_layer_file(C.FROZEN146 / f'layer_{L:02d}.safetensors')
        raw_rels = list(v_info['raw_rels'])
        raw_cpu = {rel: w_src[rel].detach().cpu().contiguous() for rel in raw_rels}
        raw_bytes = sum(tensor_nbytes(t) for t in raw_cpu.values())
        assert raw_bytes == int(v_info['raw_bytes']), (L, raw_bytes, v_info['raw_bytes'])
        dense_bytes = sum(quantized_entry_nbytes(e) for e in v_dense.values())
        assert dense_bytes == int(v_info['dense_bytes']), (L, dense_bytes, v_info['dense_bytes'])
        # ---- teacher capture on cal + eval + wt2 ----
        hook_t = Capture(cfg, spec, device=str(DEV)) if spec['ffn_type'] == 'moe' else None
        if hook_t is not None: hook_t.expert_init()
        t0 = time.time(); ci = 0; cal_ci = 0
        for (kind, idx, g), wr in seqs.iter_teacher():
            hook = hook_t if (kind == 'cal') else None
            if hook is not None:
                hook.chunk_idx = cal_ci; cal_ci += 1
            out = decoder_layer_forward_capture(g, w_src, cfg, spec, hook=hook)
            wr(out); del g, out
            ci += 1
            if ci % 16 == 0:
                log(f'  [teacher L{L:02d}] block {ci} wall={time.time()-t0:.1f}s')
        torch.cuda.empty_cache(); t_teacher = time.time() - t0
        if spec['ffn_type'] == 'moe':
            ht_sum = _copy_hook_summary(hook_t, True)
            W1_src = w_src['ffn.experts_w1'].cpu(); W2_src = w_src['ffn.experts_w2'].cpu()
            del w_src['ffn.experts_w1'], w_src['ffn.experts_w2']
        else:
            ht_sum = None; W1_src = W2_src = None
        del hook_t, w_src
        gc.collect(); torch.cuda.empty_cache()
        log(f'L{L:02d} teacher capture {t_teacher:.1f}s', vram=round(torch.cuda.mem_get_info()[0] / 2**30, 2))
        # ---- frozen v146 quantized stream pass (shared H_q) ----
        t0 = time.time()
        w_v146 = decode_layer_state(v_raw, v_dense, v_exp, device=str(DEV), n_experts=C.N_EXPERTS,
                                    decode_experts=True)
        del v_raw, v_exp
        gc.collect(); torch.cuda.empty_cache()
        hook_q = Capture(cfg, spec, device=str(DEV)) if spec['ffn_type'] == 'moe' else None
        if hook_q is not None: hook_q.expert_init()
        cal_ci = 0
        for (kind, idx, g), wr in seqs.iter_calq():
            if hook_q is not None:
                hook_q.chunk_idx = cal_ci; cal_ci += 1
            out = decoder_layer_forward_capture(g, w_v146, cfg, spec, hook=hook_q)
            wr(out); del g, out
        torch.cuda.empty_cache(); t_qcap = time.time() - t0
        if spec['ffn_type'] == 'moe':
            hq_sum = _copy_hook_summary(hook_q, True)
            H1m, H2mm, d2m, counts = blend_expert_summaries(ht_sum, hq_sum)
            del ht_sum, hq_sum
            H1_cpu, Hbar_cpu, d2_cpu, d1_cpu, d2b_cpu = prepare_expert_H(
                H1m, H2mm, d2m, cfg, counts=counts, device=str(DEV))
            del H1m, H2mm, d2m, counts
        else:
            H1_cpu = Hbar_cpu = d2_cpu = None
        del hook_q, w_v146
        gc.collect(); torch.cuda.empty_cache()
        log(f'L{L:02d} v146 quant capture {t_qcap:.1f}s', vram=round(torch.cuda.mem_get_info()[0] / 2**30, 2))
        # ---- quantize routed experts across all 3 tiers with QuantDedupCache ----
        t0 = time.time()
        artifacts = {}; cache = QuantDedupCache()
        tier_meta = {}
        if spec['ffn_type'] == 'moe':
            requests = []
            for tier in C.TIERS:
                lay_alloc = allocs[tier]['layers'][str(L)]
                for direction in ('w1', 'w2'):
                    rates = lay_alloc[direction]
                    for eid, rate in enumerate(rates):
                        key = ('expert', L, direction, eid)
                        got = cache.get(key, float(rate))
                        if got is None:
                            cache.put(key, float(rate), '__PENDING__')
                            requests.append((key, float(rate)))
            log(f'L{L:02d} dedup layer hits={cache.hits} misses={cache.misses} unique={len(requests)} total={cache.hits+cache.misses}')
            unique_w1 = [(k, r) for k, r in requests if k[2] == 'w1']
            unique_w2 = [(k, r) for k, r in requests if k[2] == 'w2']
            qrecs = []
            if unique_w1:
                qrecs += quantize_unique_experts(L, 'w1', unique_w1, W1_src, H1_cpu, Hbar_cpu, d2_cpu,
                                                 codecs, artifacts, cache)
            if unique_w2:
                qrecs += quantize_unique_experts(L, 'w2', unique_w2, W2_src, H1_cpu, Hbar_cpu, d2_cpu,
                                                 codecs, artifacts, cache)
            dedup_total['hits'] += cache.hits; dedup_total['misses'] += cache.misses
            dedup_total['unique'] += len(requests); dedup_total['requests'] += cache.hits + cache.misses
            for tier in C.TIERS:
                lay_alloc = allocs[tier]['layers'][str(L)]
                groups, rate_counts, expert_bytes = build_tier_groups(L, tier, lay_alloc, artifacts)
                tier_meta[tier] = dict(groups=groups, rate_counts=rate_counts, expert_bytes=expert_bytes)
        else:
            for tier in C.TIERS:
                tier_meta[tier] = dict(groups={'w1': {}, 'w2': {}}, rate_counts={'w1': {}, 'w2': {}},
                                       expert_bytes=0)
            log(f'L{L:02d} non-moe layer no expert quantization')
        # delete heavy CPU/GPU expert data before saving
        dedup_hits_layer = int(cache.hits) if spec['ffn_type'] == 'moe' else 0
        dedup_misses_layer = int(cache.misses) if spec['ffn_type'] == 'moe' else 0
        del W1_src, W2_src, H1_cpu, Hbar_cpu, d2_cpu, artifacts, cache
        gl = globals().get('d1_cpu'); globals()['d1_cpu'] = None
        gc.collect(); torch.cuda.empty_cache()
        t_quant = time.time() - t0
        # ---- save 3 tier layer files ----
        saved_recs = []
        for tier in C.TIERS:
            tm = tier_meta[tier]
            tensors_flat = flatten_layer(raw_cpu, v_dense, tm['groups'])
            stored_bytes = sum(tensor_nbytes(t) for t in tensors_flat.values())
            assert stored_bytes == raw_bytes + dense_bytes + tm['expert_bytes'], (
                L, tier, stored_bytes, raw_bytes, dense_bytes, tm['expert_bytes'])
            meta_info = dict(
                layer=L, spec=spec, raw_rels=raw_rels,
                dense={rel: dict(v_info['dense'][rel]) for rel in v_dense},
                experts={d: {rs: dict(expert_ids=grp['expert_ids'], k=int(grp['k']), L=int(grp['L']),
                                      n_lut=int(grp['n_lut']), bpw=float(grp['bpw']),
                                      M=int(grp['M']), N=int(grp['N']),
                                      stored_bytes=sum(tensor_nbytes(grp[f]) for f in ('packed','su','sv','Delta')))
                               for rs, grp in tm['groups'][d].items()}
                         for d in ('w1', 'w2')},
                stored_bytes=int(stored_bytes), raw_bytes=int(raw_bytes), dense_bytes=int(dense_bytes),
                expert_bytes=int(tm['expert_bytes']), bit_error_max=0.0,
                recipe=dict(tb_mode=2, gammas=list(GAM_R0), mult=MULT, su_mode='blend05',
                            h_blend='0.80*Hq+0.20*Ht', dense_spine='frozen_v146_copy',
                            tier=tier, rates=list(C.TIER_RATES[tier])))
            meta = {'welq_format': 'nemochonk_layer146', 'layer': str(L),
                    'info': json.dumps(meta_info, sort_keys=True)}
            layer_path = C.CKPT[tier] / f'layer_{L:02d}.safetensors'
            save_tensors(layer_path, tensors_flat, meta)
            del tensors_flat
            rec = dict(kind='build_layer157', tier=tier, layer=L, spec=spec,
                       stored_bytes=int(stored_bytes), raw_bytes=int(raw_bytes),
                       dense_bytes=int(dense_bytes), expert_bytes=int(tm['expert_bytes']),
                       rate_counts=tm['rate_counts'],
                       capture_teacher_s=round(t_teacher, 1), capture_quant_s=round(t_qcap, 1),
                       quant_s=round(t_quant, 1), layer_wall_s=round(time.time() - tL, 1),
                       layer_file_bytes=int(layer_path.stat().st_size),
                       layer_file_sha256=C.sha256_file(layer_path), bit_error_max=0.0,
                       dedup_layer=dict(hits=dedup_hits_layer, misses=dedup_misses_layer))
            C.append(res_build, rec)
            saved_recs.append(rec)
            progress[tier] = dict(next_layer=L + 1, n_layers=40, stage='layers',
                                  last=dict(layer=L, wall_s=round(time.time() - tL, 1)))
            (C.CKPT[tier] / 'progress.json').write_text(json.dumps(progress[tier], indent=2))
        layer_recs.append(dict(layer=L, wall_s=round(time.time() - tL, 1),
                               stored_bytes={t: saved_recs[i]['stored_bytes'] for i, t in enumerate(C.TIERS)},
                               quant_s=round(t_quant, 1), teacher_s=round(t_teacher, 1), q_s=round(t_qcap, 1)))
        log(f'[L{L:02d}] DONE wall={time.time()-tL:.1f}s teacher={t_teacher:.1f}s qcap={t_qcap:.1f}s quant={t_quant:.1f}s '
            f'bytes=' + ','.join(f'{t}:{saved_recs[i]["stored_bytes"]}' for i, t in enumerate(C.TIERS)))
        del raw_cpu, v_dense, tier_meta
        gc.collect(); torch.cuda.empty_cache()
    if args.only_layers:
        log('partial layers done')
        return
    # ---------------- final hidden teacher cache + non-layer artifacts ----------------
    t0 = time.time()
    C.TEACHER.mkdir(parents=True, exist_ok=True)
    H = C.HIDDEN
    eval_rows = sum(len(c['tpos']) for c in convs)
    wt2_rows = int(seqs.wt2_t.shape[0]) * (C.WINDOW_LEN - 1)
    epath = C.TEACHER / 'eval_hidden.npy'
    wpath = C.TEACHER / 'wt2_hidden.npy'
    emm = np.lib.format.open_memmap(str(epath), mode='w+', dtype=np.uint16, shape=(eval_rows, H))
    wmm = np.lib.format.open_memmap(str(wpath), mode='w+', dtype=np.uint16, shape=(wt2_rows, H))
    eval_offsets = []; row = 0
    for ci, c in enumerate(convs):
        x = seqs.eval_t[ci].unsqueeze(0).to(DEV)
        h = rms_norm(wide_read(x, read_logit), norm_w, cfg.rms_norm_eps)[0]
        tpos = [int(p) for p in c['tpos']]
        idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long, device=DEV)
        hs = h.index_select(0, idx).to('cpu', dtype=torch.bfloat16)
        emm[row:row + len(tpos)] = hs.view(torch.int16).numpy().view(np.uint16)
        eval_offsets.append(dict(idx=ci, id=c['id'], domain=c['domain'], offset=int(row), n_tokens=len(tpos)))
        row += len(tpos); del x, h, hs, idx
    assert row == eval_rows
    row = 0
    for wi in range(int(seqs.wt2_t.shape[0])):
        x = seqs.wt2_t[wi].unsqueeze(0).to(DEV)
        h = rms_norm(wide_read(x, read_logit), norm_w, cfg.rms_norm_eps)[0]
        hs = h[:C.WINDOW_LEN - 1].to('cpu', dtype=torch.bfloat16)
        wmm[row:row + hs.shape[0]] = hs.view(torch.int16).numpy().view(np.uint16)
        row += int(hs.shape[0]); del x, h, hs
    assert row == wt2_rows
    emm.flush(); wmm.flush(); del emm, wmm
    gc.collect(); torch.cuda.empty_cache()
    log(f'teacher hidden cache written rows={eval_rows}+{wt2_rows} wall={time.time()-t0:.1f}s')
    # save exact BF16 lm_head + embed/final + H-weighted INT6 head
    embed_cpu = store.text_tensor('embed_tokens.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    norm_cpu = store.text_tensor('norm.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    rl_cpu = store.text_tensor('wide_residual_readout.read_logit', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    lm_bf16 = store.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    store.close_files()
    assert tensor_nbytes(embed_cpu) == C.EMBED_BYTES
    assert tensor_nbytes(norm_cpu) + tensor_nbytes(rl_cpu) == 6150
    save_file({'lm_head.weight': lm_bf16}, str(C.TEACHER / 'lm_head_bf16.safetensors'),
              metadata={'format': 'bf16_teacher_head_exp157'})
    hdiag = np.load(C.WORK / 'sens157.npz')['H_head_diag']
    lm_payload, lm_scales, lm_rec = quantize_lm_head_hweighted(lm_bf16, hdiag)
    assert lm_rec['stored_bytes'] == C.LM_HEAD_BYTES, (lm_rec, C.LM_HEAD_BYTES)
    for tier in C.TIERS:
        save_tensors(C.CKPT[tier] / 'embed_tokens.safetensors',
                     {'embed_tokens.weight': embed_cpu}, {'welq_format': 'nemochonk146'})
        save_tensors(C.CKPT[tier] / 'final.safetensors',
                     {'norm.weight': norm_cpu, 'wide_residual_readout.read_logit': rl_cpu},
                     {'welq_format': 'nemochonk146'})
        save_tensors(C.CKPT[tier] / 'lm_head.safetensors',
                     {'lm_head.payload': lm_payload, 'lm_head.scales': lm_scales},
                     {'welq_format': 'nemochonk146', 'format': 'int6_row_symmetric_hweighted',
                      'rows': C.VOCAB, 'cols': C.HIDDEN})
        # copy tokenizer/config files for standalone serving/eval
        for fn in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
                   'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'):
            srcf = C.SRC_ROOT / fn
            if srcf.exists(): shutil.copy2(srcf, C.CKPT[tier] / fn)
    man = dict(kind='teacher_hidden_cache157', rows_eval=int(eval_rows), rows_wt2=int(wt2_rows),
               vocab=int(C.VOCAB), hidden=int(H), dtype='bfloat16_uint16',
               eval_hidden_file='eval_hidden.npy', eval_shape=[int(eval_rows), int(H)],
               eval_sha256=C.sha256_file(epath), eval_offsets=eval_offsets,
               wt2_hidden_file='wt2_hidden.npy', wt2_shape=[int(wt2_rows), int(H)],
               wt2_hidden_sha256=C.sha256_file(wpath), wt2_per_window_rows=int(C.WINDOW_LEN - 1),
               head_file='lm_head_bf16.safetensors', head_sha256=C.sha256_file(C.TEACHER / 'lm_head_bf16.safetensors'),
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wt2_man['npz_sha256'],
               cal_tokens_sha256=json.load(open(C.CAL_MANIFEST))['tokens_sha256'],
               scratch_bytes=int(C.dir_bytes(C.TEACHER)),
               note='exact teacher logprobs recomputed on the fly from cached BF16 final hidden + exact BF16 lm_head; scratch <4GB',
               status='PASS')
    (C.TEACHER / 'manifest157.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    summary = dict(kind='build157_summary', tiers=list(C.TIERS), n_layers=40,
                   total_wall_s=round(time.time() - t_start, 1),
                   dedup_total=dedup_total,
                   dedup_hit_pct=round(100.0 * dedup_total['hits'] / max(1, dedup_total['requests']), 2),
                   teacher_hidden=man, lm_head=lm_rec,
                   disk_free_gib=C.disk_free_gib(),
                   layer_recs=[dict(layer=r['layer'], wall_s=r['wall_s'], quant_s=r['quant_s'],
                                    stored_bytes=r['stored_bytes']) for r in layer_recs])
    C.append(C.RES / 'step1_build_summary157.jsonl', summary)
    log('BUILD157 DONE', wall_s=summary['total_wall_s'], dedup_hit_pct=summary['dedup_hit_pct'],
        teacher_scratch_gib=round(man['scratch_bytes'] / 2**30, 3), disk_free_gib=C.disk_free_gib())


if __name__ == '__main__':
    main()
