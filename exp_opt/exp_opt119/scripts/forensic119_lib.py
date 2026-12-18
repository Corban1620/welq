"""exp119 Step A.1 forensic library: low-memory v118 packed layer decode, on-the-fly
Mia EXL3-v2-12GB dequantisation access, hybrid layer mutation and fast GPU scoring."""
from __future__ import annotations
import sys, os, json, time, math, gc
from pathlib import Path
from types import MethodType

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
import numpy as np
import torch
from safetensors import safe_open
from packed118 import (CKPT, BASE, WORK, RES, decode_welq_packed_to_bf16, decode_int8_packed,
                       load_base_keys)
from qwen4_packed118 import make_layer_from_packed

EXP = ROOT / 'exp_opt/exp_opt119'
WORK119 = EXP / 'work'
RES119 = EXP / 'results'
TC_FULL = ROOT / 'exp_opt/exp_opt118/work/tcache_qwen4_full'
IN_FULL = ROOT / 'exp_opt/exp_opt118/work/qwen4_full_inputs.json'
CE_BF16 = Path('/dev/shm/engram_compact_full_bf16')
CE_NF4 = Path('/dev/shm/engram_compact_full_nf4')
CE_MIA = WORK119 / 'engram_compact_agentic_mia'


@torch.no_grad()
def decode_layer_state_lowmem(layer_data, device='cuda:0', exp_bs=8):
    """Decode packed v118 layer to CPU bf16 tensors with small expert batches to keep
    GPU headroom while the Mia model is resident."""
    out = {}
    for rel, e in layer_data['tensors'].items():
        kind = e['kind']
        if kind == 'raw':
            out[rel] = e['tensor'].clone()
        elif kind == 'int8':
            out[rel] = decode_int8_packed(e['q'], e['scale'])
        elif kind == 'welq':
            M, N = int(e['M']), int(e['N'])
            w = decode_welq_packed_to_bf16(e['packed'], e['su'], e['sv'], e['Delta'], M, N,
                                           int(e['k']), int(e['L']), int(e['n_lut']),
                                           device=device, out_device='cpu')
            if w.shape[0] == 1 and tuple(w.shape[1:]) == tuple(e['shape']):
                w = w[0]
            assert tuple(w.shape) == tuple(e['shape']), (rel, w.shape, e['shape'])
            out[rel] = w.contiguous()
        else:
            raise ValueError(kind)
    ex = layer_data['experts']
    out_gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
    out_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    for direction, out_t in (('gateup', out_gu), ('down', out_dn)):
        for rate, grp in ex[direction].items():
            ids = list(grp['expert_ids']); E = len(ids)
            M, N = (1024, 2048) if direction == 'gateup' else (2048, 512)
            for a in range(0, E, exp_bs):
                b = min(E, a + exp_bs)
                Wd = decode_welq_packed_to_bf16(
                    grp['packed'][a:b], grp['su'][a:b], grp['sv'][a:b], grp['Delta'][a:b],
                    M, N, int(grp['k']), int(grp['L']), int(grp['n_lut']),
                    device=device, out_device='cpu')
                for i in range(a, b):
                    out_t[ids[i]] = Wd[i - a]
                del Wd
                torch.cuda.empty_cache()
    out['mlp.experts.gate_up_proj'] = out_gu.contiguous()
    out['mlp.experts.down_proj'] = out_dn.contiguous()
    return out


class MiaAccess:
    """Recursively indexed access to the resident ExLlamaV3 Mia model weights."""

    def __init__(self, model):
        self.model = model
        self.by_key = {}
        self.ng = None
        seen = set()

        def walk(m):
            if id(m) in seen:
                return
            seen.add(id(m))
            k = getattr(m, 'key', None)
            if k:
                self.by_key[k] = m
            if type(m).__name__ == 'NGramEmbedding':
                self.ng = m
            for c in getattr(m, 'modules', []):
                walk(c)

        for top in model.modules:
            walk(top)
        assert self.ng is not None, 'Mia NGramEmbedding not found'
        self.lm = self.by_key['lm_head']

    def dense(self, layer, rel, target_shape):
        """Return Mia dequantised BF16 CPU tensor for layer relative weight key."""
        key = f'model.language_model.layers.{layer}.{rel[:-7]}'
        mod = self.by_key[key]
        w = mod.inner.get_weight_tensor()
        if tuple(w.shape) == tuple(target_shape):
            out = w
        elif tuple(w.T.shape) == tuple(target_shape):
            out = w.T
        else:
            raise RuntimeError(f'Mia shape mismatch {key}: {tuple(w.shape)} target {tuple(target_shape)}')
        out = out.to(torch.bfloat16).contiguous().cpu()
        del w
        return out

    def experts(self, layer):
        """Return Mia dequantised gate_up [256,1024,2048] and down [256,2048,512] BF16 CPU."""
        prefix = f'model.language_model.layers.{layer}'
        block = self.by_key[prefix]
        mlp = block.mlp
        gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
        dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        gates = getattr(mlp, 'gates', None)
        ups = getattr(mlp, 'ups', None)
        downs = getattr(mlp, 'downs', None)
        if gates is not None and ups is not None and downs is not None:
            for e in range(256):
                g = gates[e].inner.get_weight_tensor()   # [2048,512]
                u = ups[e].inner.get_weight_tensor()     # [2048,512]
                d = downs[e].inner.get_weight_tensor()   # [512,2048]
                assert tuple(g.shape) == (2048, 512) and tuple(u.shape) == (2048, 512) and tuple(d.shape) == (512, 2048)
                gu[e, :512] = g.T.to(torch.bfloat16).cpu()
                gu[e, 512:] = u.T.to(torch.bfloat16).cpu()
                dn[e] = d.T.to(torch.bfloat16).cpu()
                del g, u, d
        else:
            for e in range(256):
                ge = self.by_key[f'{prefix}.mlp.experts.{e}.gate_proj']
                ue = self.by_key[f'{prefix}.mlp.experts.{e}.up_proj']
                de = self.by_key[f'{prefix}.mlp.experts.{e}.down_proj']
                g = ge.inner.get_weight_tensor(); u = ue.inner.get_weight_tensor(); d = de.inner.get_weight_tensor()
                assert tuple(g.shape) == (2048, 512) and tuple(u.shape) == (2048, 512) and tuple(d.shape) == (512, 2048)
                gu[e, :512] = g.T.to(torch.bfloat16).cpu()
                gu[e, 512:] = u.T.to(torch.bfloat16).cpu()
                dn[e] = d.T.to(torch.bfloat16).cpu()
                del g, u, d
        return gu.contiguous(), dn.contiguous()

    def lm_head(self):
        w = self.lm.inner.get_weight_tensor()  # [2048, 248320] fp16 cuda
        assert tuple(w.shape) == (2048, 248320), tuple(w.shape)
        out = w.T.to(torch.bfloat16).contiguous().cpu()
        del w
        return out

    def engram_rows(self, global_ids):
        """Fetch Mia ngram rows for sorted unique global row ids (np.int64 array)."""
        N = len(global_ids)
        out = np.empty((N, 128), dtype=np.uint16)
        CH = 32768
        t0 = time.time()
        for a in range(0, N, CH):
            b = min(N, a + CH)
            u = torch.from_numpy(np.asarray(global_ids[a:b], dtype=np.int64))
            rows = self.ng.fetch_rows(u, out_dtype=torch.float16)
            out[a:b] = rows.to(torch.bfloat16).cpu().view(torch.uint16).numpy()
            del u, rows
            if (a // CH) % 4 == 0:
                print(f'  engram mia rows {a}/{N} {time.time()-t0:.1f}s', flush=True)
        return out


def make_layer_from_sd(config, layer_idx, sd_cpu, compact_dir, weight_map, device='cuda:0', dtype=torch.bfloat16):
    """Build a Qwen4 decoder layer module on GPU from a CPU state dict; injects
    the compact Engram wrapper for layer 1 (table pointer is swappable)."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer
    from welq.models.qwen4_stream import SparseNGramEmbedding
    with torch.device('meta'):
        layer = Qwen4MoeTextDecoderLayer(config, layer_idx)
    sd_dev = {}
    for rel, t in sd_cpu.items():
        sd_dev[rel] = t.to(device=device, dtype=dtype) if t.is_floating_point() else t.to(device=device)
    missing, unexpected = layer.load_state_dict(sd_dev, strict=False, assign=True)
    assert not unexpected, (layer_idx, unexpected[:5])
    if layer.ple is not None:
        pfx = f'model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding'
        # Create the wrapper without compact_dir so __init__ does not eagerly load the
        # 950 MB table/LUT; attach read-only memmaps below once and for all.
        ng = SparseNGramEmbedding(str(BASE), weight_map, pfx, device=device, dtype=dtype, compact_dir=None)
        ng._ctable = np.load(str(CE_NF4 / 'table.npy'), mmap_mode='r')
        ng._clut = np.load(str(CE_BF16 / 'lut.npy'), mmap_mode='r')
        layer.ple.ple_embedding.ngram_embedding = ng
        missing = [m for m in missing if 'ngram_embedding.weight' not in m]
    assert not missing, (layer_idx, missing[:5])
    del sd_dev
    gc.collect()
    return layer, time.time()


def set_param(layer, rel, tensor):
    mod = layer
    parts = rel.split('.')
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    mod = getattr(mod, leaf)
    mod.data.copy_(tensor)


def copy_into_layer(layer, sd, rels, device='cuda:0'):
    """Copy selected CPU state-dict tensors into layer parameters in place (direct D2H/H2D copy)."""
    for rel in rels:
        t = sd[rel]
        set_param(layer, rel, t)


# ---------------------------------------------------------------------------
# Fast chunked GPU scoring against cached fp16 teacher logprobs
# ---------------------------------------------------------------------------
def score_hidden_rows(h_rows, tpos, ids, Wlm, teacher_npy, device='cuda:0', chunk=96, out_dtype=torch.float32):
    """h_rows: [T,2048] bf16/fp16 on GPU or CPU full-sequence post-mixer hidden.
    Selects target rows idx=tpos-1, computes chunked logits with Wlm [V,2048] and
    accumulates KL / PPL / top-1 against cached teacher fp16 logprobs.
    Returns dict with tokens, kl_sum, nll_t, nll_q, top1 (float sums)."""
    nt = len(tpos)
    if nt == 0:
        return dict(tokens=0, kl_sum=0.0, nll_t=0.0, nll_q=0.0, top1=0.0)
    idx = torch.tensor([p - 1 for p in tpos], dtype=torch.long)
    tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
    t_all = np.load(str(teacher_npy), mmap_mode='r')
    assert t_all.shape[0] == nt, (t_all.shape, nt)
    kl_sum = nll_t = nll_q = top1 = 0.0
    if not torch.is_tensor(h_rows):
        h_rows = torch.from_numpy(h_rows)
    for a in range(0, nt, chunk):
        b = min(nt, a + chunk)
        ii = idx[a:b].to(device)
        if h_rows.device.type != 'cuda':
            h = h_rows.index_select(0, ii.cpu()).to(device=device, dtype=torch.bfloat16)
        else:
            h = h_rows.index_select(0, ii).to(dtype=torch.bfloat16)
        logits = (h @ Wlm.to(device=device).t()).float()
        lp = torch.log_softmax(logits, dim=-1)
        tl = torch.from_numpy(np.asarray(t_all[a:b]).astype(np.float32)).to(device)
        tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
        tt = tgt[a:b].to(device)
        tp = torch.exp(tl)
        kl_sum += float((tp * (tl - lp)).sum())
        nll_t += float(-tl.gather(1, tt.unsqueeze(1)).sum())
        nll_q += float(-lp.gather(1, tt.unsqueeze(1)).sum())
        top1 += float((lp.argmax(-1) == tl.argmax(-1)).sum())
        del ii, h, logits, lp, tl, tp, tt
    return dict(tokens=int(nt), kl_sum=kl_sum, nll_t=nll_t, nll_q=nll_q, top1=top1)


def merge_metrics(per_conv, domain='Agentic Coding'):
    """per_conv: list of dict metrics with conv id/domain/tokens/kl_sum/nll_t/nll_q/top1."""
    tok = sum(d.get('tokens', d.get('assistant_tokens')) for d in per_conv)
    kl = sum(d['kl_sum'] for d in per_conv)
    nt = sum(d['nll_t'] for d in per_conv)
    nq = sum(d['nll_q'] for d in per_conv)
    t1 = sum(d['top1'] for d in per_conv)
    bf = math.exp(nt / tok); q = math.exp(nq / tok)
    overall = dict(assistant_tokens=tok, bf16_ppl=bf, quant_ppl=q,
                   delta_ppl_pct=100.0 * (q / bf - 1.0),
                   kl_nats_per_token=kl / tok, top1_agreement_pct=100.0 * t1 / tok)
    pd = [dict(domain=domain, assistant_tokens=tok, bf16_ppl=bf, quant_ppl=q,
               delta_ppl_pct=100.0 * (q / bf - 1.0), kl_nats_per_token=kl / tok,
               top1_agreement_pct=100.0 * t1 / tok)]
    return pd, overall
