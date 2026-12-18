"""exp120 shared streaming/cal_long infrastructure.

Provides:
  * deterministic cal_long window batches (87 right-padded length-sorted batches,
    total 1,051,731 padded tokens; 1,047,890 valid tokens),
  * split-byte lossless hidden stream storage: low byte raw + high byte
    zstd(level=1, threads=4) compressed.  DiskStream (X_t teacher) and
    MemStream (X_q quantized prefix) live in < 12 GB each,
  * compact cal_long Engram n-gram lookups (BF16 base table / v118 NF4 rows),
  * layer loaders for base BF16 and v118/v120 packed layers,
  * expert-Hessian capture (gate_up / down / layer_in) over streamed batches
    with valid-token masking, following exp118 capture118 semantics exactly.
"""
from __future__ import annotations
import sys, os, json, time, math, gc
from pathlib import Path
from types import MethodType
sys.path.append('/usr/lib/python3.14/site-packages')
import zstandard as zstd
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts'))

EXP = ROOT / 'exp_opt/exp_opt120'
WORK = EXP / 'work'
RES = EXP / 'results'
CAL_LONG = ROOT / 'exp_opt/exp_opt119/work/cal_long_qwen4.pt'
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
V120 = WORK / 'welq_qwen4_35b_12gb_v120'
NGRAM_DIR = WORK / 'ngram_cal_long'
from packed118 import BASE, MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1, MIA_EXCL_LM, MIA_LM, MIA_INCL_LM, MIA_ENGRAM

EOS = 248044
HC = 4
HIDDEN = 2048
HC_DIM = 8192
ROWS_TOTAL = 160_003_584
SHARD_ROWS = 1250028
N_SHARDS = 128

_ZC = None
_ZD = None

def _zc():
    global _ZC
    if _ZC is None:
        _ZC = zstd.ZstdCompressor(level=1, threads=4)
    return _ZC

def _zd():
    global _ZD
    if _ZD is None:
        _ZD = zstd.ZstdDecompressor()
    return _ZD


def build_batches(max_padded=16000, max_batch=8, max_attn=25_000_000):
    """Deterministic right-padded batches over cal_long windows (bounded B*T^2 attention)."""
    d = torch.load(str(CAL_LONG), map_location='cpu', weights_only=False)
    windows = d['windows']
    n = len(windows)
    order = sorted(range(n), key=lambda i: (len(windows[i]), i))
    raw_batches = []
    cur = []
    cur_tmax = 0
    for wi in order:
        L = len(windows[wi])
        cand_tmax = max(cur_tmax, L)
        cand_b = len(cur) + 1
        if cur and (cand_tmax * cand_b > max_padded or cand_b > max_batch
                    or cand_b * cand_tmax * cand_tmax > max_attn):
            raw_batches.append(cur)
            cur = [wi]; cur_tmax = L
        else:
            cur.append(wi); cur_tmax = cand_tmax
    if cur:
        raw_batches.append(cur)
    batches = []
    for bi, wins in enumerate(raw_batches):
        B = len(wins)
        Tmax = max(len(windows[w]) for w in wins)
        ids = torch.full((B, Tmax), EOS, dtype=torch.long)
        am = torch.zeros((B, Tmax), dtype=torch.long)
        valid = np.zeros((B, Tmax), dtype=bool)
        for j, wi in enumerate(wins):
            L = len(windows[wi])
            ids[j, :L] = windows[wi]
            am[j, :L] = 1
            valid[j, :L] = True
        batches.append(dict(index=bi, wins=list(wins), lens=[int(len(windows[w])) for w in wins],
                            B=B, Tmax=Tmax, ids=ids, am=am,
                            valid_np=valid.reshape(-1), valid=torch.from_numpy(valid.reshape(-1)),
                            n_valid=int(valid.sum()), n_tokens=B * Tmax))
    return batches


class DiskStream:
    """Layer hidden stream stored as per-batch split bytes on disk."""
    def __init__(self, path: Path, create=False, clear=False):
        self.path = Path(path)
        if clear and self.path.exists():
            import shutil
            shutil.rmtree(self.path)
        if create:
            self.path.mkdir(parents=True, exist_ok=True)
        self.bytes_lo = 0
        self.bytes_hi = 0
        self.n_batches = 0

    def _paths(self, bi):
        return self.path / f'b{bi:03d}.lo', self.path / f'b{bi:03d}.hi'

    def store(self, bi, out_gpu):
        lo_b, hi_b = split_bytes_gpu(out_gpu)
        plo, phi = self._paths(bi)
        ptmp = plo.with_suffix('.lo.tmp'); ptmp.write_bytes(lo_b); os.replace(ptmp, plo)
        ptmp = phi.with_suffix('.hi.tmp'); ptmp.write_bytes(hi_b); os.replace(ptmp, phi)

    def load_bytes(self, bi):
        plo, phi = self._paths(bi)
        return plo.read_bytes(), phi.read_bytes()

    def exists(self, bi):
        plo, phi = self._paths(bi)
        return plo.exists() and phi.exists()


class MemStream:
    """Layer hidden stream stored as split-byte python bytes in RAM."""
    def __init__(self):
        self.chunks = {}
    def store(self, bi, out_gpu):
        lo_b, hi_b = split_bytes_gpu(out_gpu)
        self.chunks[bi] = (lo_b, hi_b)
    def load_bytes(self, bi):
        return self.chunks[bi]


def split_bytes_gpu(out_gpu):
    """bf16 GPU tensor [..., 8192] -> (raw low bytes, zstd(level1,threads4) high bytes)."""
    if out_gpu.dtype != torch.bfloat16:
        out_gpu = out_gpu.to(torch.bfloat16)
    u8 = out_gpu.contiguous().view(torch.uint8).reshape(-1, 2)
    lo = u8[:, 0].contiguous().cpu().numpy()
    hi = u8[:, 1].contiguous().cpu().numpy()
    lo_b = lo.tobytes()
    hi_b = _zc().compress(memoryview(hi))
    del lo, hi, u8
    return lo_b, hi_b


def load_hidden_gpu(stream, bi, device='cuda:0'):
    """Reconstruct exact bf16 tensor [B, Tmax, 8192] on GPU from split-byte stream."""
    lo_b, hi_b = stream.load_bytes(bi)
    hi_raw = _zd().decompress(hi_b)
    lo_np = np.frombuffer(lo_b, dtype=np.uint8)
    hi_np = np.frombuffer(hi_raw, dtype=np.uint8)
    lo_t = torch.from_numpy(lo_np).to(device)
    hi_t = torch.from_numpy(hi_np).to(device)
    u = torch.stack([lo_t, hi_t], dim=-1)  # [N, 2] uint8
    return u.view(torch.bfloat16).reshape(-1)


def init_streams_from_embeddings(batches, disk_stream=None, mem_stream=None, device='cuda:0'):
    """Write layer-0 hidden = embed(ids).repeat(1,1,hc_count) to both streams."""
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
    t0 = time.time()
    for bi, bm in enumerate(batches):
        ids_np = bm['ids'].numpy()
        emb_np = np.asarray(arr[ids_np]).copy()  # [B,T,2048] uint16
        emb_t = torch.from_numpy(emb_np).view(torch.bfloat16).to(device)
        h = emb_t.repeat(1, 1, HC).contiguous().to(torch.bfloat16)
        if disk_stream is not None:
            disk_stream.store(bi, h)
        if mem_stream is not None:
            mem_stream.store(bi, h)
        del emb_np, emb_t, h
        if ((bi + 1) % 20 == 0) or bi + 1 == len(batches):
            print(f'  init streams batch {bi+1}/{len(batches)} {time.time()-t0:.1f}s', flush=True)
    del arr
    return round(time.time() - t0, 2)


def chk_tensor_bytes(d):
    tot = 0
    for rel, e in d['tensors'].items():
        kind = e['kind']
        if kind == 'raw':
            t = e['tensor']; tot += t.numel() * t.element_size()
        elif kind == 'int8':
            tot += e['q'].numel() + e['scale'].numel() * e['scale'].element_size()
        elif kind == 'welq':
            for f in ('packed', 'su', 'sv', 'Delta'):
                t = e[f]; tot += t.numel() * t.element_size()
        else:
            raise ValueError(kind)
    ex = d['experts']
    for direction in ('gateup', 'down'):
        for rate, grp in ex[direction].items():
            for f in ('packed', 'su', 'sv', 'Delta'):
                t = grp[f]; tot += t.numel() * t.element_size()
    return int(tot)


# ---------------- compact n-gram lookups ----------------
class CalLongNgramBF16(torch.nn.Module):
    def __init__(self, device='cuda:0', dtype=torch.bfloat16):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.weight = torch.empty(0, dtype=torch.float16)  # CPU sentinel (execution_device=cpu)
        self.uniq = np.load(str(NGRAM_DIR / 'uniq.npy'))
        self.table = np.load(str(NGRAM_DIR / 'table_bf16.npy'), mmap_mode='r')
        self.out_device = self.device

    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        flat = ngram_ids.reshape(-1).cpu().numpy()
        idx = np.searchsorted(self.uniq, flat)
        assert int(idx.max()) < len(self.uniq)
        assert np.array_equal(self.uniq[idx], flat), 'bf16 ngram id missing'
        rows = np.asarray(self.table[idx])  # copy [N,128] uint16
        t = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*shp, 128)

class CalLongNgramNF4(torch.nn.Module):
    def __init__(self, device='cuda:0', dtype=torch.bfloat16, lut_path=None):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.weight = torch.empty(0, dtype=torch.float16)
        self.uniq = np.load(str(NGRAM_DIR / 'uniq.npy'))
        self.rows = np.memmap(str(NGRAM_DIR / 'rows_nf4.bin'), dtype=np.uint8, mode='r',
                              shape=(len(self.uniq), 66))  # [N,66] uint8
        from welq.quant.engram_codec import NF4Codec
        if lut_path is None:
            lut_path = ROOT / 'exp_opt/exp_opt119/work/welq_qwen4_35b_12gb_v119/engram_nf4_lut.bin'
        # engram_nf4_lut.bin is 32 raw bytes of fp16 levels; load via v118/V119 lut or rebuild
        if Path(lut_path).exists() and Path(lut_path).stat().st_size == 32:
            levels = torch.from_numpy(np.fromfile(str(lut_path), dtype='<f2').copy())
            self.nf4 = NF4Codec(levels, device=device)
        else:
            self.nf4 = NF4Codec.load_lut(str(ROOT / 'exp_opt/exp_opt116/work/engram_codecs/nf4_levels.pt'), device=device)
        self.device_nf4 = torch.device(device)

    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        flat = ngram_ids.reshape(-1).cpu().numpy()
        idx = np.searchsorted(self.uniq, flat)
        assert int(idx.max()) < len(self.uniq)
        assert np.array_equal(self.uniq[idx], flat), 'nf4 ngram id missing'
        rows = np.asarray(self.rows[idx])  # [N,66] uint8 copy
        codes = torch.from_numpy(np.ascontiguousarray(rows[:, :64])).to(self.device_nf4)
        sbits = torch.from_numpy(np.ascontiguousarray(rows[:, 64:66])).view(torch.float16).reshape(-1).to(self.device_nf4)
        dec = self.nf4.decode_packed(codes, sbits).to(torch.bfloat16).cpu()
        return dec.reshape(*shp, 128)


# ---------------- layer construction ----------------
def make_bf16_layer(base_model, L, ngram_module=None):
    layer = base_model._make_layer(L)
    if getattr(layer, 'ple', None) is not None and ngram_module is not None:
        layer.ple.ple_embedding.ngram_embedding = ngram_module
    return layer


def make_layer_from_sd_ngram(config, layer_idx, sd_cpu, weight_map, device='cuda:0', ngram_module=None):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
    with torch.device('meta'):
        layer = Qwen4MoeTextDecoderLayer(config, layer_idx)
    sd_dev = {}
    for rel, t in sd_cpu.items():
        sd_dev[rel] = t.to(device=device, dtype=torch.bfloat16) if t.is_floating_point() else t.to(device=device)
    missing, unexpected = layer.load_state_dict(sd_dev, strict=False, assign=True)
    assert not unexpected, (layer_idx, unexpected[:5])
    if getattr(layer, 'ple', None) is not None:
        if ngram_module is None:
            raise RuntimeError(f'layer {layer_idx} needs ngram_module')
        layer.ple.ple_embedding.ngram_embedding = ngram_module
        missing = [m for m in missing if 'ngram_embedding.weight' not in m]
    assert not missing, (layer_idx, missing[:5])
    del sd_dev
    gc.collect()
    return layer


def make_packed_layer(L, layer_data, config, weight_map, ngram_module=None, device='cuda:0'):
    from qwen4_packed118 import decode_layer_state
    sd = decode_layer_state(layer_data, device=device)
    return make_layer_from_sd_ngram(config, L, sd, weight_map, device=device, ngram_module=ngram_module)


# ---------------- batch inputs / forward ----------------
def prep_batch(bm, config, rotary, device='cuda:0'):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
    ids = bm['ids'].to(device)
    am = bm['am'].to(device)
    B, Tmax = bm['B'], bm['Tmax']
    dummy = torch.empty((B, Tmax, HIDDEN), dtype=torch.bfloat16, device=device)
    conv = create_recurrent_attention_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    ple_ids = torch.where(conv.bool(), ids, torch.full_like(ids, EOS)) if conv is not None else ids
    comp = create_compression_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    pos = rotary(dummy, torch.arange(Tmax, device=device).view(1, 1, -1).expand(4, B, -1)[1:])
    del dummy
    return dict(ids=ids, conv=conv, comp=comp, ple_ids=ple_ids, pos=pos)


@torch.no_grad()
def run_layer_stream(layer, stream_in, batches, config, rotary, stream_out=None, update=False,
                     valid_t=None, label='', device='cuda:0', verbose=False):
    """Run layer over all batches from stream_in; optionally store outputs to stream_out/update.
    expect_experts_capture is handled by hook installed externally on layer.mlp.experts."""
    t0 = time.time()
    experts = layer.mlp.experts
    Ntot = len(batches)
    for bi, bm in enumerate(batches):
        h = load_hidden_gpu(stream_in, bi, device)
        h = h.reshape(bm['B'], bm['Tmax'], HC_DIM)
        # verify exact shape
        assert tuple(h.shape) == (bm['B'], bm['Tmax'], HC_DIM), (bi, h.shape)
        inp = prep_batch(bm, config, rotary, device)
        if valid_t is not None:
            experts._valid_t = bm['valid'].to(device)
        else:
            experts._valid_t = None
        out = layer(h, position_embeddings=inp['pos'], attention_mask=inp['comp'],
                    conv_mask=inp['conv'], cache=None, ple_input_ids=inp['ple_ids'])
        if update:
            st = stream_out if stream_out is not None else stream_in
            st.store(bi, out)
        del h, out, inp
        if verbose and (bi + 1) % 20 == 0:
            print(f'  {label} batch {bi+1}/{Ntot} {time.time()-t0:.1f}s', flush=True)
    if verbose:
        print(f'  {label} stream pass done {Ntot} batches {time.time()-t0:.1f}s', flush=True)
    return round(time.time() - t0, 2)


class HessCapture:
    """Capture expert gate_up/down/layer_in Hessian sums over one layer's forwards."""
    def __init__(self, layer=None, device='cuda:0'):
        self.layer = layer
        self.experts = None
        self.device = torch.device(device)
        self.H_ex = torch.zeros((256, 2048, 2048), dtype=torch.float32, device=self.device)
        self.H_exd = torch.zeros((256, 512, 512), dtype=torch.float32, device=self.device)
        self.H_layer_in = torch.zeros((2048, 2048), dtype=torch.float32, device=self.device)
        self.counts = np.zeros(256, dtype=np.int64)
        self._orig = None
        self._closed = None

    def attach(self, layer=None):
        if layer is not None:
            self.layer = layer
        experts = self.layer.mlp.experts
        self.experts = experts
        H_ex = self.H_ex; H_exd = self.H_exd; H_in = self.H_layer_in; counts_np = self.counts

        def custom_forward(self, hidden_states, top_k_index, top_k_weights):
            with torch.no_grad():
                final = torch.zeros_like(hidden_states)
                valid = getattr(self, '_valid_t', None)
                if valid is None:
                    valid = torch.ones(hidden_states.shape[0], dtype=torch.bool, device=hidden_states.device)
                xf = hidden_states.detach().float()
                xv = xf[valid]
                if xv.numel():
                    H_in.addmm_(xv.T, xv)
                # count valid routed assignments once
                fv = top_k_index[valid].reshape(-1).long()
                np.add(counts_np, torch.bincount(fv, minlength=256).detach().cpu().numpy(),
                       out=counts_np)
                del xf, xv, fv
                flat = top_k_index.reshape(-1)
                K = top_k_index.shape[1]
                for e in torch.unique(flat).tolist():
                    if e >= self.num_experts:
                        continue
                    # match original experts.forward token order: (top_k_pos, token_idx)
                    pos, tidx = torch.where((top_k_index == e).T)
                    cur = hidden_states[tidx]
                    gate, up = torch.nn.functional.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
                    act = self.act_fn(gate) * up
                    vsel = valid[tidx]
                    if vsel.any():
                        cv = cur[vsel].detach().float()
                        av = act[vsel].detach().float()
                        H_ex[e].addmm_(cv.T, cv)
                        H_exd[e].addmm_(av.T, av)
                        del cv, av
                    y = torch.nn.functional.linear(act, self.down_proj[e]) * top_k_weights[tidx, pos, None]
                    final.index_add_(0, tidx, y.to(final.dtype))
                    del tidx, pos, cur, gate, up, act, y
                return final

        self._orig = experts.forward
        self._closed = custom_forward
        experts.forward = MethodType(custom_forward, experts)

    def detach(self):
        if self._orig is not None:
            self.experts.forward = self._orig
            self._orig = None

    def finish_means_gpu(self, total_valid_tokens):
        """Return (Hgu_mean fp16 GPU, Hdn_mean fp16 GPU, H_layer_in_mean fp32 GPU, counts list)."""
        dev = self.device
        counts = self.counts.astype(np.int64)
        cnt_t = torch.from_numpy(counts.astype(np.float32)).to(dev)
        Hgu = torch.empty((256, 2048, 2048), dtype=torch.float16, device=dev)
        Hdn = torch.empty((256, 512, 512), dtype=torch.float16, device=dev)
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16)
            c = cnt_t[e0:e1].clamp_min(1.0)[:, None, None]
            h = (self.H_ex[e0:e1] / c).to(torch.float16)
            zero = torch.from_numpy((counts[e0:e1] == 0)).to(dev)
            h[zero] = 0
            Hgu[e0:e1] = h
            hd = (self.H_exd[e0:e1] / c).to(torch.float16)
            hd[zero] = 0
            Hdn[e0:e1] = hd
            del h, hd
        Hin = (self.H_layer_in / float(total_valid_tokens)).float()
        return Hgu, Hdn, Hin, counts

    def free_sums(self):
        del self.H_ex, self.H_exd, self.H_layer_in
        gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def blend_quant_into_ht(Ht_gu, Ht_dn, acc_q, counts_t, counts_q):
    """Overwrite Ht fp16 GPU tensors with exp118 blend05 expert H_seq (0.8 Hq + 0.2 Ht)."""
    dev = Ht_gu.device
    cnt_t = torch.from_numpy(counts_t.astype(np.float32)).to(dev)
    cnt_q = torch.from_numpy(counts_q.astype(np.float32)).to(dev)
    vt = torch.from_numpy(counts_t > 0).to(dev)
    vq = torch.from_numpy(counts_q > 0).to(dev)
    for e0 in range(0, 256, 16):
        e1 = min(256, e0 + 16)
        cq = cnt_q[e0:e1].clamp_min(1.0)[:, None, None]
        vqm = vq[e0:e1, None, None]; vtm = vt[e0:e1, None, None]
        hq = acc_q.H_ex[e0:e1] / cq
        ht = Ht_gu[e0:e1].float()
        seq = torch.where(vqm, 0.8 * hq + 0.2 * ht, ht)
        seq = torch.where(vtm | vqm, seq, torch.zeros_like(seq))
        Ht_gu[e0:e1] = seq.to(torch.float16)
        hq = acc_q.H_exd[e0:e1] / cq
        ht = Ht_dn[e0:e1].float()
        seq = torch.where(vqm, 0.8 * hq + 0.2 * ht, ht)
        seq = torch.where(vtm | vqm, seq, torch.zeros_like(seq))
        Ht_dn[e0:e1] = seq.to(torch.float16)
        del hq, ht, seq
    return Ht_gu, Ht_dn
