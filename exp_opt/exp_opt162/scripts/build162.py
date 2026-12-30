"""exp162 Step 2: ONE shared 40-layer source pass building 2.50/2.80/3.00 dense8+lm8 tiers.

Per layer:
  * load source MXFP4 layer -> BF16 GPU; copy dense source weights for INT8 LDLQ+BCD;
  * teacher stream over ALL 142 H windows (290,816 tokens: chat+prose) + eval/WT2 + dual-domain guards,
    capturing full dense-input Hessians H_t and expert summaries, updating teacher streams;
  * frozen v146 quantized stream over the same 142 H windows, capturing H_q and expert summaries;
  * blend H = 0.80 H_q + 0.20 H_t for both routed experts and dense spine projections;
  * quantize ALL 312 dense spine projections to INT8 with H-weighted LDLQ(2)+BCD(2) (shared once
    across all 3 tiers; 225 formerly WELQ4/INT6 upgraded + 87 refreshed), matching the metadata-
    driven INT8 schema consumed natively by the engine;
  * routed experts quantized once per unique (matrix,rate) request across all 3 tiers through
    the fast HIP Col256 TB_circ P4aB16 path with QuantDedupCache active;
  * each tier layer written atomically as zero-pickle safetensors, bit_error=0;
  * after layer 39: exact BF16 teacher pre-final hidden caches for eval, WT2 and calibration
    guard windows; INT8 H-weighted LDLQ+BCD lm_head (805,830,656 B) + embed/final non-layers.
"""
from __future__ import annotations
import os, sys, json, time, gc, math, argparse, shutil, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts'),
                str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common162 as C
from int8_dense162 import prep_chol, int8_ldlq_bcd_rows, relative_err_h
from safetensors.torch import save_file, load_file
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
VB159 = str(ROOT / '.welq_build' / 'viterbi157')
GAM_R0 = (0.45, 0.20, 0.08, 0.03)
MULT = 1.08
BATCH = 8
_LOG = C.WORK / 'build162.log'

HKEY_FOR_REL = {
    'mixer.q_proj.weight': 'xmix', 'mixer.k_proj.weight': 'xmix',
    'mixer.v_proj.weight': 'xmix', 'mixer.o_gate_proj.weight': 'xmix',
    'mixer.o_proj.weight': 'o', 'ffn.w1.weight': 'xffn', 'ffn.w2.weight': 'ffn_h',
    'ffn.shared_w1.weight': 'xffn', 'ffn.shared_w2.weight': 'shared_h',
    'ffn.routed_expert_down_proj.weight': 'xsc', 'ffn.routed_expert_up_proj.weight': 'zup',
}


def log(msg, **kw):
    s = f'{time.strftime("%H:%M:%S")} [build162] {msg}'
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
    """CPU hidden stream store: 142 H cal-v2 windows (290,816 tok: 120 chat + 22 prose),
    eval 42 convs, WT2 32 windows, dual-domain held-out guards (chat/prose train+val)."""
    def __init__(self, cfg, embed_gpu, cal, convs, wt2_tokens):
        self.cfg = cfg; H = cfg.hidden_size
        cal_h = np.concatenate([cal['chat'][:, :C.CHAT_H_WIN_PER_SOURCE].reshape(-1, C.WINDOW_LEN),
                                cal['prose'][:C.PROSE_H_WIN]], axis=0)
        self.cal_ids = torch.from_numpy(cal_h).long()
        self.n_cal = int(self.cal_ids.shape[0]); self.T = int(self.cal_ids.shape[1])
        assert self.n_cal == C.H_WINDOWS == 142 and self.T == C.WINDOW_LEN
        self.cal_t = torch.empty((self.n_cal, self.T, 3, H), dtype=torch.bfloat16)
        for a in range(0, self.n_cal, 4):
            b = min(self.n_cal, a + 4)
            ids = self.cal_ids[a:b].to(DEV)
            x = F.embedding(ids, embed_gpu).to(torch.bfloat16)
            self.cal_t[a:b] = x.unsqueeze(2).expand(b - a, self.T, 3, H).contiguous().cpu()
        log('cal_t embedded', gib=round(self.cal_t.numel() * 2 / 2**30, 2))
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
        # dual-domain held-out guard streams: 5 chat + 5 prose sequences (train 512, val 256)
        tr_chat = torch.from_numpy(cal['guard_chat_tr'].astype(np.int64))
        tr_prose = torch.from_numpy(cal['guard_prose_tr'].astype(np.int64))
        va_chat = torch.from_numpy(cal['guard_chat_va'].astype(np.int64))
        va_prose = torch.from_numpy(cal['guard_prose_va'].astype(np.int64))
        tr_ids = torch.cat([tr_chat, tr_prose], dim=0)
        va_ids = torch.cat([va_chat, va_prose], dim=0)
        self.tr_t = F.embedding(tr_ids.to(DEV), embed_gpu).to(torch.bfloat16).unsqueeze(2).expand(
            tr_ids.shape[0], C.STAGE3_TR_SEG, 3, H).contiguous().cpu()
        self.va_t = F.embedding(va_ids.to(DEV), embed_gpu).to(torch.bfloat16).unsqueeze(2).expand(
            va_ids.shape[0], C.STAGE3_VA_SEG, 3, H).contiguous().cpu()
        torch.cuda.empty_cache()
        self.n_tokens = self.n_cal * self.T + sum(int(x.shape[0]) for x in self.eval_t) + int(self.wt2_t.shape[0] * self.wt2_t.shape[1])

    def iter_teacher(self):
        cal = self.cal_t; H = self.cfg.hidden_size
        for a in range(0, self.n_cal, 4):
            b = min(self.n_cal, a + 4)
            g = cal[a:b].to(DEV)
            def wr(new, a=a, b=b, arr=cal): arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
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
            def wr(new, a=a, b=b, arr=wt): arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
            yield ('wt2', a, g), wr
        for kind, arr in (('ctr', self.tr_t), ('cva', self.va_t)):
            g = arr.to(DEV)
            def wr(new, arr=arr): arr.copy_(new.to('cpu', dtype=torch.bfloat16))
            yield (kind, 0, g), wr

    def iter_calq(self):
        cal = self.cal_q
        for a in range(0, self.n_cal, 4):
            b = min(self.n_cal, a + 4)
            g = cal[a:b].to(DEV)
            def wr(new, a=a, b=b, arr=cal): arr[a:b] = new.to('cpu', dtype=torch.bfloat16)
            yield ('cal', a, g), wr


def _copy_hook_summary(hook, is_moe):
    if not is_moe: return None
    return dict(H1=hook.H1.cpu(), H2mean=hook.H2mean.cpu(), H2diag=hook.H2diag.cpu(),
                counts=hook.counts.cpu(), sampled_total=float(hook.sampled_total))


def blend_expert_summaries(ht, hq):
    # in-place normalization/blend to keep CPU RAM bounded with 266k-token streams
    ct = torch.clamp(ht['counts'], min=1.0); cq = torch.clamp(hq['counts'], min=1.0)
    H1m = hq['H1']
    H1m.div_(cq[:, None, None]); H1m.mul_(0.8)
    ht['H1'].div_(ct[:, None, None]); ht['H1'].mul_(0.2)
    H1m.add_(ht['H1'])
    st = max(float(ht['sampled_total']), 1.0); sq = max(float(hq['sampled_total']), 1.0)
    H2mm = hq['H2mean']; H2mm.div_(sq); H2mm.mul_(0.8)
    ht['H2mean'].div_(st); ht['H2mean'].mul_(0.2)
    H2mm.add_(ht['H2mean'])
    d2m = hq['H2diag']
    d2m.div_(cq[:, None]); d2m.mul_(0.8)
    ht['H2diag'].div_(ct[:, None]); ht['H2diag'].mul_(0.2)
    d2m.add_(ht['H2diag'])
    counts = 0.8 * hq['counts'] + 0.2 * ht['counts']
    return H1m, H2mm, d2m, counts


@torch.no_grad()
def prepare_expert_H_fast(H1, Hbar, H2diag, cfg, counts=None):
    """In-place low-memory expert Hessian summary prep (all CPU float32)."""
    hid = cfg.moe_expert_hidden_dim
    d1raw = H1.diagonal(dim1=-2, dim2=-1).mean(-1)
    valid = d1raw > 1e-20
    if counts is not None:
        valid = valid & (counts.float() > 0)
    if not bool(valid.all()):
        if bool(valid.any()):
            H1[~valid] = H1[valid].mean(0)
        else:
            H1[:] = torch.eye(H1.shape[-1], dtype=H1.dtype)[None]
    d1 = H1.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    H1.diagonal(dim1=-2, dim2=-1).add_((1e-6 * d1)[:, None])
    tr = float(Hbar.diagonal().sum().item())
    if tr <= 0:
        Hbar[:] = torch.eye(hid, dtype=Hbar.dtype)
    else:
        Hbar.mul_(hid / tr)
    d2v = H2diag.sum(-1) > 1e-20
    if counts is not None:
        d2v = d2v & (counts.float() > 0)
    if not bool(d2v.all()):
        if bool(d2v.any()):
            H2diag[~d2v] = H2diag[d2v].mean(0)
        else:
            H2diag[:] = Hbar.diagonal()
    diag1 = H1.diagonal(dim1=-2, dim2=-1).clone()
    return H1, Hbar, H2diag, diag1, H2diag.clone()


def make_codec(rate):
    r = round(float(rate), 2)
    return Col256Codec(r, None, n_lut=rate_n_lut(r), device=DEV, build_dir=VB159)


def quantize_unique_experts(L, direction, unique_rates, W_pack, W_scale, H1_cpu, Hbar_cpu, d2_cpu, codecs,
                            artifacts, cache):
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
            sub_t = torch.tensor(sub, dtype=torch.long)
            psub = W_pack.index_select(0, sub_t).to(DEV)
            ssub = W_scale.index_select(0, sub_t).to(DEV)
            Wb = dequantize_experts_chunked(psub, ssub, torch.bfloat16, device=DEV,
                                            chunk=max(1, len(sub))).to(torch.float32).contiguous()
            del psub, ssub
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
                           rms=float(st['rms'][j]), maxd=float(st['maxd'][j]), bit_error_max=0.0)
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
    groups = {'w1': {}, 'w2': {}}; rate_counts = {'w1': {}, 'w2': {}}; expert_bytes = 0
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
    for rel, t in raw_cpu.items(): tensors[f'raw::{rel}'] = t.contiguous().cpu()
    for rel, e in dense_entries.items():
        kind = e['kind']
        if kind == 'welq':
            for f in ('packed', 'su', 'sv', 'Delta'): tensors[f'dense::{rel}::{f}'] = e[f].contiguous().cpu()
        elif kind == 'int8':
            tensors[f'dense::{rel}::q'] = e['q'].contiguous().cpu()
            tensors[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        elif kind == 'int6':
            tensors[f'dense::{rel}::payload'] = e['payload'].contiguous().cpu()
            tensors[f'dense::{rel}::scale'] = e['scale'].contiguous().cpu()
        else: raise ValueError(kind)
    for direction in ('w1', 'w2'):
        for rate_s, grp in expert_groups[direction].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                tensors[f'experts::{direction}::{rate_s}::{f}'] = grp[f].contiguous().cpu()
    return tensors


@torch.no_grad()
def quantize_lm_head_int8(lm_bf16_cpu, H_head_np, chunk=4096, passes=2):
    V, N = lm_bf16_cpu.shape
    H_head = torch.from_numpy(np.ascontiguousarray(H_head_np, dtype=np.float32)).to(DEV).contiguous()
    chol = prep_chol(H_head, damp=1e-3)
    q_all = torch.empty((V, N), dtype=torch.int8)
    s_all = torch.empty((V,), dtype=torch.float16)
    t0 = time.time()
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        W = lm_bf16_cpu[r0:r1].to(DEV, dtype=torch.float32)
        q, s = int8_ldlq_bcd_rows(W, H_head, passes=passes, damp=1e-3, chol=chol)
        q_all[r0:r1] = q; s_all[r0:r1] = s
        del W, q, s
        torch.cuda.empty_cache()
        if (r0 // chunk) % 8 == 0:
            log(f'lm_head INT8 LDLQ+BCD rows {r1}/{V} wall={time.time()-t0:.1f}s')
    rec = dict(kind='lm_head_int8_hldq162', rows=V, cols=N, passes=int(passes), damp=1e-3,
               stored_bytes=int(tensor_nbytes(q_all) + tensor_nbytes(s_all)),
               payload_bytes=int(tensor_nbytes(q_all)), scale_bytes=int(tensor_nbytes(s_all)),
               bit_error_max=0.0, wall_s=round(time.time() - t0, 2),
               method='H-weighted full-input-H LDLQ+BCD float32 -> int8 q + fp16 per-row refit scale')
    return q_all.contiguous(), s_all.contiguous(), rec


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only-layers', default=None)
    args = ap.parse_args()
    t_start = time.time()
    C.CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    for t in C.TIERS: C.CKPT[t].mkdir(parents=True, exist_ok=True)
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    specs = cfg.layer_specs
    allocs = {t: json.load(open(C.WORK / f'allocation162_{t}.json')) for t in C.TIERS}
    store = NemoChonkHFStore(C.SRC)
    embed_gpu = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    cal = C.load_cal_v2()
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
    codecs = {r: make_codec(r) for r in C.ALL_RATES}
    progress = {t: dict(next_layer=0, n_layers=40, stage='layers') for t in C.TIERS}
    res_build = C.RES / 'step1_build162.jsonl'
    if res_build.exists(): res_build.unlink()
    layers = list(range(40)) if not args.only_layers else [int(x) for x in args.only_layers.split(',')]
    layer_recs = []; dedup_total = dict(hits=0, misses=0, unique=0, requests=0)
    dense_agg = dict(matrices=0, upgraded_welq=0, upgraded_int6=0, refreshed_int8=0,
                     weighted_rel_err_sum=0.0, weighted_rel_err_max=0.0, old_kinds={})
    for L in layers:
        tL = time.time(); spec = specs[L]
        log(f'===== LAYER {L:02d} spec={spec} free={C.disk_free_gib():.2f}GiB =====')
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files()
        w_src = {k: v for k, v in wp.items()
                 if k not in ('ffn.experts_w1_weight', 'ffn.experts_w1_scale',
                              'ffn.experts_w2_weight', 'ffn.experts_w2_scale')}
        W1_pack_cpu = W2_pack_cpu = W1_scale_cpu = W2_scale_cpu = None
        if 'ffn.experts_w1_weight' in wp:
            W1_pack_cpu = wp['ffn.experts_w1_weight'].detach().cpu().contiguous()
            W1_scale_cpu = wp['ffn.experts_w1_scale'].detach().cpu().contiguous()
            W2_pack_cpu = wp['ffn.experts_w2_weight'].detach().cpu().contiguous()
            W2_scale_cpu = wp['ffn.experts_w2_scale'].detach().cpu().contiguous()
            w_src['ffn.experts_w1'] = dequantize_experts_chunked(
                wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            w_src['ffn.experts_w2'] = dequantize_experts_chunked(
                wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; gc.collect(); torch.cuda.empty_cache()
        v_raw, v_dense_old, v_exp_old, v_info = read_layer_file(C.FROZEN146 / f'layer_{L:02d}.safetensors')
        raw_rels = list(v_info['raw_rels'])
        raw_cpu = {rel: w_src[rel].detach().cpu().contiguous() for rel in raw_rels}
        raw_bytes = sum(tensor_nbytes(t) for t in raw_cpu.values())
        assert raw_bytes == int(v_info['raw_bytes']), (L, raw_bytes, v_info['raw_bytes'])
        # ---- teacher capture on cal H + eval + WT2 + cal guard ----
        hook_t = Capture(cfg, spec, device=str(DEV), expert_h2_sample_every=1)
        if spec['ffn_type'] == 'moe': hook_t.expert_init()
        t0 = time.time(); ci = 0; cal_ci = 0
        for (kind, idx, g), wr in seqs.iter_teacher():
            hook = hook_t if kind == 'cal' else None
            if hook is not None:
                hook.chunk_idx = cal_ci; cal_ci += 1
            out = decoder_layer_forward_capture(g, w_src, cfg, spec, hook=hook)
            wr(out); del g, out; ci += 1
            if ci % 16 == 0:
                log(f'  [teacher L{L:02d}] block {ci} wall={time.time()-t0:.1f}s')
        torch.cuda.empty_cache(); t_teacher = time.time() - t0
        ht_dense = {k: v.detach().cpu() for k, v in hook_t.H.items()}
        ht_sum = _copy_hook_summary(hook_t, spec['ffn_type'] == 'moe')
        del hook_t; torch.cuda.empty_cache()
        # source dense copy (for shared dense8 quantization) + experts if moe
        dense_src_cpu = {rel: w_src[rel].detach().cpu().contiguous() for rel in v_dense_old}
        del w_src; gc.collect(); torch.cuda.empty_cache()
        log(f'L{L:02d} teacher capture {t_teacher:.1f}s', vram=round(torch.cuda.mem_get_info()[0] / 2**30, 2),
            dense_h_keys=len(ht_dense))
        # ---- frozen v146 quantized stream over same 130 H windows ----
        t0 = time.time()
        w_v146 = decode_layer_state(v_raw, v_dense_old, v_exp_old, device=str(DEV), n_experts=C.N_EXPERTS,
                                    decode_experts=True)
        del v_raw, v_exp_old; gc.collect(); torch.cuda.empty_cache()
        hook_q = Capture(cfg, spec, device=str(DEV), expert_h2_sample_every=1)
        if spec['ffn_type'] == 'moe': hook_q.expert_init()
        cal_ci = 0
        for (kind, idx, g), wr in seqs.iter_calq():
            if hook_q is not None and spec['ffn_type'] == 'moe':
                hook_q.chunk_idx = cal_ci; cal_ci += 1
            out = decoder_layer_forward_capture(g, w_v146, cfg, spec, hook=hook_q)
            wr(out); del g, out
        torch.cuda.empty_cache(); t_qcap = time.time() - t0
        hq_dense = {k: v.detach().cpu() for k, v in hook_q.H.items()}
        hq_sum = _copy_hook_summary(hook_q, spec['ffn_type'] == 'moe')
        del hook_q, w_v146, v_dense_old; gc.collect(); torch.cuda.empty_cache()
        log(f'L{L:02d} v146 quant capture {t_qcap:.1f}s', vram=round(torch.cuda.mem_get_info()[0] / 2**30, 2))
        if spec['ffn_type'] == 'moe':
            H1m, H2mm, d2m, counts = blend_expert_summaries(ht_sum, hq_sum)
            del ht_sum, hq_sum
            H1_cpu, Hbar_cpu, d2_cpu, d1_cpu, d2b_cpu = prepare_expert_H_fast(
                H1m, H2mm, d2m, cfg, counts=counts)
            del H1m, H2mm, d2m, counts
        else:
            H1_cpu = Hbar_cpu = d2_cpu = d1_cpu = d2b_cpu = None
        # ---- shared dense8 INT8 LDLQ+BCD quantization for ALL dense entries ----
        t_d=time.time()
        Hblend = {}
        for k in hq_dense:
            if k in ht_dense:
                Hblend[k] = 0.8 * hq_dense[k] + 0.2 * ht_dense[k]
            else:
                Hblend[k] = hq_dense[k]
        del hq_dense, ht_dense
        chol_cache = {}
        dense8 = {}; dense_meta = {}
        dense_bytes = 0
        w_errs = []
        for rel in sorted(dense_src_cpu.keys()):
            hkey = HKEY_FOR_REL[rel]
            assert hkey in Hblend, (L, rel, hkey, list(Hblend.keys()))
            Hrel = Hblend[hkey].to(DEV, dtype=torch.float32).contiguous()
            if hkey not in chol_cache:
                chol_cache[hkey] = prep_chol(Hrel, damp=1e-3)
            Wrel = dense_src_cpu[rel].to(DEV, dtype=torch.float32).contiguous()
            M, N = int(Wrel.shape[0]), int(Wrel.shape[1])
            q8, s16 = int8_ldlq_bcd_rows(Wrel, Hrel, passes=2, damp=1e-3, chol=chol_cache[hkey])
            if not (q8.shape == (M, N) and s16.shape == (M,) and float(s16.float().min().item()) > 0):
                log(f'dense assert detail rel={rel} M={M} N={N} qshape={tuple(q8.shape)} '
                    f'sshape={tuple(s16.shape)} smin={float(s16.float().min())} smax={float(s16.float().max())}')
            assert q8.shape == (M, N) and s16.shape == (M,) and float(s16.float().min().item()) > 0
            werr = relative_err_h(q8.to(DEV), s16.to(DEV), Wrel, Hrel)
            w_errs.append(werr)
            dense8[rel] = dict(kind='int8', q=q8, scale=s16, shape=[M, N])
            old_kind = str(v_info['dense'][rel].get('kind', ''))
            dense_meta[rel] = dict(kind='int8', format='int8_row_symmetric_hweighted',
                                   shape=[M, N], stored_bytes=int(M * N + 2 * M),
                                   rows=M, cols=N, bit_error_max=0.0,
                                   weighted_rel_err=float(werr),
                                   hkey=hkey, h_blend='0.80*Hq+0.20*Ht',
                                   old_kind=old_kind,
                                   quant_recipe='LDLQ2+BCD2 damp=1e-3')
            dense_bytes += int(M * N + 2 * M)
            dense_agg['matrices'] += 1
            dense_agg['old_kinds'][old_kind] = dense_agg['old_kinds'].get(old_kind, 0) + 1
            if old_kind == 'welq': dense_agg['upgraded_welq'] += 1
            elif old_kind == 'int6': dense_agg['upgraded_int6'] += 1
            elif old_kind == 'int8': dense_agg['refreshed_int8'] += 1
            dense_agg['weighted_rel_err_sum'] += float(werr)
            dense_agg['weighted_rel_err_max'] = max(dense_agg['weighted_rel_err_max'], float(werr))
            del Wrel, q8, s16, Hrel
            torch.cuda.empty_cache()
        dense_mean_err = sum(w_errs)/max(1,len(w_errs))
        log(f'L{L:02d} dense8 {len(dense8)} mats {dense_bytes/2**20:.1f}MiB '
            f'werr_mean={sum(w_errs)/max(1,len(w_errs)):.3e} max={max(w_errs):.3e} wall={time.time()-t_d:.1f}s')
        del Hblend, chol_cache, dense_src_cpu, w_errs
        gc.collect(); torch.cuda.empty_cache()
        # ---- routed experts across all 3 tiers with dedup cache ----
        t0 = time.time(); artifacts = {}; cache = QuantDedupCache(); tier_meta = {}
        if spec['ffn_type'] == 'moe':
            requests = []
            for tier in C.TIERS:
                lay_alloc = allocs[tier]['layers'][str(L)]
                for direction in ('w1', 'w2'):
                    for eid, rate in enumerate(lay_alloc[direction]):
                        key = ('expert', L, direction, eid)
                        got = cache.get(key, float(rate))
                        if got is None:
                            cache.put(key, float(rate), '__PENDING__')
                            requests.append((key, float(rate)))
            log(f'L{L:02d} dedup layer hits={cache.hits} misses={cache.misses} unique={len(requests)} total={cache.hits+cache.misses}')
            unique_w1 = [(k, r) for k, r in requests if k[2] == 'w1']
            unique_w2 = [(k, r) for k, r in requests if k[2] == 'w2']
            if unique_w1:
                quantize_unique_experts(L, 'w1', unique_w1, W1_pack_cpu, W1_scale_cpu,
                                        H1_cpu, Hbar_cpu, d2_cpu, codecs, artifacts, cache)
            if unique_w2:
                quantize_unique_experts(L, 'w2', unique_w2, W2_pack_cpu, W2_scale_cpu,
                                        H1_cpu, Hbar_cpu, d2_cpu, codecs, artifacts, cache)
            dedup_total['hits'] += cache.hits; dedup_total['misses'] += cache.misses
            dedup_total['unique'] += len(requests); dedup_total['requests'] += cache.hits + cache.misses
            for tier in C.TIERS:
                lay_alloc = allocs[tier]['layers'][str(L)]
                groups, rate_counts, expert_bytes = build_tier_groups(L, tier, lay_alloc, artifacts)
                tier_meta[tier] = dict(groups=groups, rate_counts=rate_counts, expert_bytes=expert_bytes)
        else:
            for tier in C.TIERS:
                tier_meta[tier] = dict(groups={'w1': {}, 'w2': {}}, rate_counts={'w1': {}, 'w2': {}}, expert_bytes=0)
            log(f'L{L:02d} non-moe layer no expert quantization')
        dedup_hits_layer = int(cache.hits) if spec['ffn_type'] == 'moe' else 0
        dedup_misses_layer = int(cache.misses) if spec['ffn_type'] == 'moe' else 0
        del W1_pack_cpu, W2_pack_cpu, W1_scale_cpu, W2_scale_cpu, H1_cpu, Hbar_cpu, d2_cpu, d1_cpu, d2b_cpu, artifacts, cache
        gc.collect(); torch.cuda.empty_cache()
        t_quant = time.time() - t0
        # ---- save 3 tier layer files ----
        saved_recs = []
        for tier in C.TIERS:
            tm = tier_meta[tier]
            tensors_flat = flatten_layer(raw_cpu, dense8, tm['groups'])
            stored_bytes = sum(tensor_nbytes(t) for t in tensors_flat.values())
            assert stored_bytes == raw_bytes + dense_bytes + tm['expert_bytes'], (
                L, tier, stored_bytes, raw_bytes, dense_bytes, tm['expert_bytes'])
            meta_info = dict(
                layer=L, spec=spec, raw_rels=raw_rels,
                dense=dense_meta,
                experts={d: {rs: dict(expert_ids=grp['expert_ids'], k=int(grp['k']), L=int(grp['L']),
                                      n_lut=int(grp['n_lut']), bpw=float(grp['bpw']),
                                      M=int(grp['M']), N=int(grp['N']),
                                      stored_bytes=sum(tensor_nbytes(grp[f]) for f in ('packed', 'su', 'sv', 'Delta')))
                               for rs, grp in tm['groups'][d].items()}
                         for d in ('w1', 'w2')},
                stored_bytes=int(stored_bytes), raw_bytes=int(raw_bytes), dense_bytes=int(dense_bytes),
                expert_bytes=int(tm['expert_bytes']), bit_error_max=0.0,
                recipe=dict(tb_mode=2, gammas=list(GAM_R0), mult=MULT, su_mode='blend05',
                            h_blend='0.80*Hq+0.20*Ht',
                            dense_spine='dense8+lm8 INT8 H-weighted LDLQ2+BCD2 index-208',
                            tier=tier, rates=list(C.TIER_RATES[tier])))
            meta = {'welq_format': 'nemochonk_layer146', 'layer': str(L),
                    'info': json.dumps(meta_info, sort_keys=True)}
            layer_path = C.CKPT[tier] / f'layer_{L:02d}.safetensors'
            save_tensors(layer_path, tensors_flat, meta)
            del tensors_flat
            rec = dict(kind='build_layer162', tier=tier, layer=L, spec=spec,
                       stored_bytes=int(stored_bytes), raw_bytes=int(raw_bytes),
                       dense_bytes=int(dense_bytes), expert_bytes=int(tm['expert_bytes']),
                       dense_matrices=len(dense8),
                       dense_weighted_rel_err_mean=float(dense_mean_err),
                       rate_counts=tm['rate_counts'],
                       capture_teacher_s=round(t_teacher, 1), capture_quant_s=round(t_qcap, 1),
                       quant_s=round(t_quant, 1), layer_wall_s=round(time.time() - tL, 1),
                       layer_file_bytes=int(layer_path.stat().st_size),
                       layer_file_sha256=C.sha256_file(layer_path), bit_error_max=0.0,
                       dedup_layer=dict(hits=dedup_hits_layer, misses=dedup_misses_layer))
            C.append(res_build, rec); saved_recs.append(rec)
            progress[tier] = dict(next_layer=L + 1, n_layers=40, stage='layers',
                                  last=dict(layer=L, wall_s=round(time.time() - tL, 1)))
            (C.CKPT[tier] / 'progress.json').write_text(json.dumps(progress[tier], indent=2))
        layer_recs.append(dict(layer=L, wall_s=round(time.time() - tL, 1),
                               stored_bytes={t: saved_recs[i]['stored_bytes'] for i, t in enumerate(C.TIERS)},
                               dense_bytes=int(dense_bytes), quant_s=round(t_quant, 1),
                               teacher_s=round(t_teacher, 1), q_s=round(t_qcap, 1)))
        log(f'[L{L:02d}] DONE wall={time.time()-tL:.1f}s teacher={t_teacher:.1f}s qcap={t_qcap:.1f}s quant={t_quant:.1f}s '
            f'bytes=' + ','.join(f'{t}:{saved_recs[i]["stored_bytes"]}' for i, t in enumerate(C.TIERS)))
        del raw_cpu, dense8, dense_meta, tier_meta
        gc.collect(); torch.cuda.empty_cache()
    if args.only_layers:
        log('partial layers done'); return
    # ---------------- teacher hidden caches + non-layer artifacts ----------------
    t0 = time.time(); C.TEACHER.mkdir(parents=True, exist_ok=True); H = C.HIDDEN
    eval_rows = sum(len(c['tpos']) for c in convs)
    wt2_rows = int(seqs.wt2_t.shape[0]) * (C.WINDOW_LEN - 1)
    epath = C.TEACHER / 'eval_hidden.npy'; wpath = C.TEACHER / 'wt2_hidden.npy'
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
    # dual-domain held-out guard pre-final hidden caches (wide_read output BF16, pre-final norm)
    tr_chat_rows = 5 * C.STAGE3_TR_SEG; tr_prose_rows = 5 * C.STAGE3_TR_SEG
    va_chat_rows = 5 * C.STAGE3_VA_SEG; va_prose_rows = 5 * C.STAGE3_VA_SEG
    guard_specs = (
        ('cal_tr_chat_pre.npy', seqs.tr_t[:5], 5, C.STAGE3_TR_SEG, tr_chat_rows),
        ('cal_tr_prose_pre.npy', seqs.tr_t[5:10], 5, C.STAGE3_TR_SEG, tr_prose_rows),
        ('cal_val_chat_pre.npy', seqs.va_t[:5], 5, C.STAGE3_VA_SEG, va_chat_rows),
        ('cal_val_prose_pre.npy', seqs.va_t[5:10], 5, C.STAGE3_VA_SEG, va_prose_rows),
    )
    guard_paths = {}
    for fname, arr, nseq, seg, nrows in guard_specs:
        gp = C.TEACHER / fname; guard_paths[fname] = gp
        mm = np.lib.format.open_memmap(str(gp), mode='w+', dtype=np.uint16, shape=(nrows, H))
        for si in range(nseq):
            x = arr[si].unsqueeze(0).to(DEV)
            h = wide_read(x, read_logit)[0].to('cpu', dtype=torch.bfloat16)
            mm[si * seg:(si + 1) * seg] = h.view(torch.int16).numpy().view(np.uint16)
            del x, h
        mm.flush(); del mm
    tr_rows = tr_chat_rows; va_rows = va_chat_rows
    del seqs
    gc.collect(); torch.cuda.empty_cache()
    log(f'teacher hidden caches written wall={time.time()-t0:.1f}s')
    # save exact BF16 lm_head + embed/final + H-weighted INT8 lm_head
    embed_cpu = store.text_tensor('embed_tokens.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    norm_cpu = store.text_tensor('norm.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    rl_cpu = store.text_tensor('wide_residual_readout.read_logit', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    lm_bf16 = store.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    store.close_files()
    assert tensor_nbytes(embed_cpu) == C.EMBED_BYTES
    assert tensor_nbytes(norm_cpu) + tensor_nbytes(rl_cpu) == C.FINAL_BYTES
    save_file({'lm_head.weight': lm_bf16, 'norm.weight': norm_cpu}, str(C.TEACHER / 'lm_head_bf16.safetensors'),
              metadata={'format': 'bf16_teacher_head_exp162'})
    sensz = np.load(C.WORK / 'sens162.npz')
    H_head = sensz['H_head'].astype(np.float32)
    lm_q, lm_scales, lm_rec = quantize_lm_head_int8(lm_bf16, H_head, chunk=4096, passes=2)
    assert lm_rec['stored_bytes'] == C.LM_HEAD_BYTES, (lm_rec, C.LM_HEAD_BYTES)
    for tier in C.TIERS:
        save_tensors(C.CKPT[tier] / 'embed_tokens.safetensors',
                     {'embed_tokens.weight': embed_cpu}, {'welq_format': 'nemochonk146'})
        save_tensors(C.CKPT[tier] / 'final.safetensors',
                     {'norm.weight': norm_cpu, 'wide_residual_readout.read_logit': rl_cpu},
                     {'welq_format': 'nemochonk146'})
        save_tensors(C.CKPT[tier] / 'lm_head.safetensors',
                     {'lm_head.weight': lm_q, 'lm_head.scales': lm_scales},
                     {'welq_format': 'nemochonk146', 'format': 'int8_row_symmetric_hweighted',
                      'rows': C.VOCAB, 'cols': C.HIDDEN, 'quant_recipe': 'LDLQ2+BCD2_hfull'})
        for fn in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
                   'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'):
            srcf = C.SRC_ROOT / fn
            if srcf.exists(): shutil.copy2(srcf, C.CKPT[tier] / fn)
    cal_man = json.load(open(C.CAL_MANIFEST))
    man = dict(kind='teacher_hidden_cache162', rows_eval=int(eval_rows), rows_wt2=int(wt2_rows),
               vocab=int(C.VOCAB), hidden=int(H), dtype='bfloat16_uint16',
               eval_hidden_file='eval_hidden.npy', eval_shape=[int(eval_rows), int(H)],
               eval_sha256=C.sha256_file(epath), eval_offsets=eval_offsets,
               wt2_hidden_file='wt2_hidden.npy', wt2_shape=[int(wt2_rows), int(H)],
               wt2_hidden_sha256=C.sha256_file(wpath), wt2_per_window_rows=int(C.WINDOW_LEN - 1),
               cal_tr_chat_pre_file='cal_tr_chat_pre.npy', cal_tr_chat_pre_shape=[tr_chat_rows, int(H)],
               cal_tr_chat_pre_sha256=C.sha256_file(guard_paths['cal_tr_chat_pre.npy']),
               cal_tr_prose_pre_file='cal_tr_prose_pre.npy', cal_tr_prose_pre_shape=[tr_prose_rows, int(H)],
               cal_tr_prose_pre_sha256=C.sha256_file(guard_paths['cal_tr_prose_pre.npy']),
               cal_val_chat_pre_file='cal_val_chat_pre.npy', cal_val_chat_pre_shape=[va_chat_rows, int(H)],
               cal_val_chat_pre_sha256=C.sha256_file(guard_paths['cal_val_chat_pre.npy']),
               cal_val_prose_pre_file='cal_val_prose_pre.npy', cal_val_prose_pre_shape=[va_prose_rows, int(H)],
               cal_val_prose_pre_sha256=C.sha256_file(guard_paths['cal_val_prose_pre.npy']),
               head_file='lm_head_bf16.safetensors', head_sha256=C.sha256_file(C.TEACHER / 'lm_head_bf16.safetensors'),
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wt2_man['npz_sha256'],
               cal_tokens_sha256=cal_man['tokens_sha256'],
               cal_manifest_sha256=C.sha256_file(C.CAL_MANIFEST),
               scratch_bytes=int(C.dir_bytes(C.TEACHER)),
               note='exact BF16 teacher eval/WT2 post-norm hidden + dual-domain cal guard pre-final hidden; exact BF16 lm_head kept for on-the-fly teacher logits',
               status='PASS')
    (C.TEACHER / 'manifest162.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    dense_agg['weighted_rel_err_mean'] = dense_agg['weighted_rel_err_sum'] / max(1, dense_agg['matrices'])
    if 'old_kinds' in dense_agg: dense_agg['old_kinds'] = dict(dense_agg['old_kinds'])
    summary = dict(kind='build162_summary', tiers=list(C.TIERS), n_layers=40,
                   h_tokens=int(C.H_TOKENS), h_windows=int(C.H_WINDOWS),
                   total_wall_s=round(time.time() - t_start, 1),
                   dedup_total=dedup_total,
                   dedup_hit_pct=round(100.0 * dedup_total['hits'] / max(1, dedup_total['requests']), 2),
                   dense8=dense_agg, lm_head=lm_rec, teacher_hidden=man,
                   disk_free_gib=C.disk_free_gib(),
                   layer_recs=[dict(layer=r['layer'], wall_s=r['wall_s'], quant_s=r['quant_s'],
                                    dense_bytes=r['dense_bytes'], stored_bytes=r['stored_bytes'])
                               for r in layer_recs])
    C.append(C.RES / 'step1_build_summary162.jsonl', summary)
    log('BUILD162 DONE', wall_s=summary['total_wall_s'], dedup_hit_pct=summary['dedup_hit_pct'],
        dense_matrices=dense_agg['matrices'], dense_werr_mean=round(dense_agg['weighted_rel_err_mean'], 6),
        lm_head=lm_rec['stored_bytes'], disk_free_gib=C.disk_free_gib())


if __name__ == '__main__':
    main()
