"""Streaming layer-by-layer Qwen4-35B-A3B BF16 evaluator for <=12 GB VRAM.

Loads exactly one decoder layer (or embedding / mixer / lm_head) to GPU at a
time from the original base safetensors shards. Hidden states for a batch of
sequences are held in system RAM (CPU bf16). The PLE / Engram table is never
loaded into VRAM or RAM: only queried rows are gathered from memory-mapped
safetensors shards on CPU and moved to GPU.

The decoder math mirrors transformers.models.qwen4_moe.modeling_qwen4_moe
(Qwen4MoeTextModel / Qwen4MoeTextDecoderLayer) exactly, including masks,
M-RoPE, 4-branch hyper-connections, GDN / QSA-indexer and PLE.
"""
from __future__ import annotations
import json, math, struct, gc, time
from pathlib import Path
from typing import Iterable
import numpy as np
import torch
from safetensors import safe_open

from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
)
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask

IGNORE_INDEX = -100


def _engram_int4_dequant(x_bf16: torch.Tensor) -> torch.Tensor:
    """WELQ exact per-row symmetric INT4 (128 dims) + fp16 scale on CPU rows.

    Stored format: 64 bytes packed int4 + 2 bytes fp16 row scale = 66 B/row
    = 4.125 bpw, 10,560,236,544 B for 160,003,584 rows (<= Mia file/stored bytes).
    """
    xf = x_bf16.float()
    maxabs = xf.abs().amax(dim=-1, keepdim=True)
    scale = (maxabs / 7.0).to(torch.float16).float()
    q = torch.where(scale > 0, torch.round(xf / scale.clamp_min(1e-30)), torch.zeros_like(xf))
    q = q.clamp(-7, 7)
    return (q * scale).to(torch.bfloat16)


class SparseNGramEmbedding(torch.nn.Module):
    """CPU memory-mapped row gather mimicking nn.Embedding for the 20.48B-param Engram table."""

    def __init__(self, model_dir: Path, weight_map: dict, prefix: str, device='cuda:0',
                 dtype=torch.bfloat16, row_dim: int = 128, compact_dir=None, engram_int4: bool = False):
        super().__init__()
        self.model_dir = Path(model_dir)
        self.compact_dir = Path(compact_dir) if compact_dir else None
        self.engram_int4 = bool(engram_int4)
        self._ctable = None
        self._clut = None
        self.device = torch.device(device)
        self.dtype = dtype
        self.row_dim = row_dim
        self.weight = torch.empty(0, dtype=torch.float16)  # CPU sentinel -> execution_device=None/cpu path
        self.shards = {}
        pat = prefix + '.shard_'
        keys = [k for k in weight_map if k.startswith(pat) and k.endswith('.weight')]
        assert keys, f'no ngram shards for {prefix}'
        self.shards = [None] * len(keys)
        self.rows_per_shard = None
        for k in keys:
            idx = int(k[len(pat):-len('.weight')])
            fn = self.model_dir / weight_map[k]
            with open(fn, 'rb') as f:
                hlen = struct.unpack('<Q', f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            entry = hdr[k]
            assert entry['dtype'] == 'BF16', entry['dtype']
            shape = tuple(int(x) for x in entry['shape'])
            assert shape[1] == row_dim, shape
            if self.rows_per_shard is None:
                self.rows_per_shard = shape[0]
            assert shape[0] == self.rows_per_shard
            off = 8 + hlen + int(entry['data_offsets'][0])
            # store (filename, offset, rows, cols)
            self.shards[idx] = (str(fn), off, shape[0], shape[1])
        assert all(x is not None for x in self.shards), 'missing ngram shard'
        self._maps = {}
        if self.compact_dir is not None:
            # Pre-extracted compact Engram rows for the calibration corpus (RAM cache).
            self._ctable = np.load(self.compact_dir / 'table.npy')
            self._clut = np.load(self.compact_dir / 'lut.npy')
            assert self._ctable.shape[1] == row_dim and self._ctable.dtype == np.uint16

    def _map(self, idx):
        m = self._maps.get(idx)
        if m is None:
            fn, off, rows, cols = self.shards[idx]
            m = np.memmap(fn, dtype=np.uint16, mode='r', shape=(rows, cols), offset=off)
            self._maps[idx] = m
        return m

    @torch.no_grad()
    def forward(self, ngram_ids: torch.Tensor):
        shp = ngram_ids.shape
        flat = ngram_ids.reshape(-1).to(torch.long).cpu().numpy()
        if self._ctable is not None:
            ci = self._clut[flat]
            assert (ci >= 0).all(), 'ngram id missing from compact cache'
            out = np.asarray(self._ctable[ci], dtype=np.uint16)
            t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).reshape(*shp, self.row_dim)
            if self.engram_int4:
                t = _engram_int4_dequant(t)
            if self.dtype != torch.bfloat16:
                t = t.to(self.dtype)
            return t.to(self.device)
        R = self.rows_per_shard
        sh = flat // R
        row = flat % R
        out = np.empty((flat.shape[0], self.row_dim), dtype=np.uint16)
        order = np.argsort(sh, kind='stable')
        sh_s = sh[order]
        # segments
        idx = 0
        n = len(order)
        while idx < n:
            j = idx + 1
            while j < n and sh_s[j] == sh_s[idx]:
                j += 1
            sidx = int(sh_s[idx])
            sel = order[idx:j]
            vals = np.asarray(self._map(sidx)[row[sel]])
            out[sel] = vals
            idx = j
        t = torch.from_numpy(out.view(np.int16)).view(torch.bfloat16).reshape(*shp, self.row_dim)
        if self.engram_int4:
            t = _engram_int4_dequant(t)
        if self.dtype != torch.bfloat16:
            t = t.to(self.dtype)
        return t.to(self.device)


class Qwen4StreamModel:
    def __init__(self, model_dir: str | Path, device: str = 'cuda:0', dtype: torch.dtype = torch.bfloat16,
                 max_layers: int | None = None, compact_engram_dir=None,
                 override_dir=None, engram_int4: bool = False, override_exclude=None,
                 override_include=None, override_dir2=None):
        self.model_dir = Path(model_dir)
        self.compact_engram_dir = compact_engram_dir
        self.override_dir = Path(override_dir) if override_dir else None
        self.override_dir2 = Path(override_dir2) if override_dir2 else None
        self.override_select = None
        self.override_exclude = set(override_exclude or [])
        self.override_include = set(override_include or [])
        self.engram_int4 = bool(engram_int4)
        self.device = torch.device(device)
        self.dtype = dtype
        cfg_root = AutoConfig.from_pretrained(str(self.model_dir), trust_remote_code=True)
        self.config = cfg_root.text_config if hasattr(cfg_root, 'text_config') and cfg_root.text_config is not None else cfg_root
        self.config._attn_implementation = 'eager'
        idx = json.load(open(self.model_dir / 'model.safetensors.index.json'))
        self.weight_map = idx['weight_map']
        self.max_layers = int(max_layers or self.config.num_hidden_layers)
        self._open = {}
        self._load_count = {}
        # static rotary embedding (computed from config, no checkpoint weights)
        with torch.device('meta'):
            self.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=self.config)
        # place tiny rotary buffers on device
        self.rotary_emb.to_empty(device=self.device)
        # recompute inv_freq on real device
        inv, scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(self.config)
        self.rotary_emb.inv_freq = inv.to(self.device, dtype=self.dtype)
        self.rotary_emb.original_inv_freq = inv.clone().to(self.device, dtype=self.dtype)
        self.rotary_emb.attention_scaling = scale
        self._ngram = None

    def _load_module(self, module, prefix: str, skip=()):
        """Materialize all checkpoint tensors with key prefix into module (created on meta).
        Open/close one safetensors reader per shard so no CPU handle retains large tensors."""
        sd = {}
        requests = {}
        # Optional per-layer quantized-weight override (dequantized bf16 weights).
        ov_layers = []  # list of (safe_open handle, keys, source_idx) in priority order
        li_ov = None
        if (self.override_dir is not None or self.override_dir2 is not None) and prefix.startswith('model.language_model.layers.'):
            li_ov = int(prefix.split('.')[-1])
            from safetensors import safe_open as _so
            for src_i, od in enumerate((self.override_dir, self.override_dir2)):
                if od is None: continue
                cand = od / f'layer{li_ov}.safetensors'
                if cand.exists():
                    fh = _so(str(cand), framework='pt', device='cpu')
                    ov_layers.append((fh, set(fh.keys()), src_i))
        for k, shard in self.weight_map.items():
            if not k.startswith(prefix + '.'):
                continue
            if any(s in k for s in skip):
                continue
            rel = k[len(prefix) + 1:]
            handled = False
            if rel not in self.override_exclude and (not self.override_include or rel in self.override_include):
                want = None
                if callable(self.override_select) and li_ov is not None:
                    want = self.override_select(li_ov, rel)
                chosen = None
                if want == '__none__':
                    pass
                elif want is not None:
                    # want in {'a','b'}; fall back to any available source
                    want_idx = 0 if want == 'a' else 1
                    for fh, ok, src_i in ov_layers:
                        if src_i == want_idx and rel in ok:
                            chosen = fh; break
                if chosen is None and want != '__none__':
                    for fh, ok, src_i in ov_layers:
                        if rel in ok:
                            chosen = fh; break
                if chosen is not None:
                    t = chosen.get_tensor(rel)
                    sd[rel] = t.to(device=self.device, dtype=self.dtype) if t.dtype.is_floating_point else t.to(device=self.device)
                    handled = True
            if handled:
                continue
            requests.setdefault(shard, []).append((rel, k))
        for fh, _, _ in ov_layers:
            del fh
        for shard, items in requests.items():
            with safe_open(str(self.model_dir / shard), framework='pt', device='cpu') as fh:
                for rel, k in items:
                    t = fh.get_tensor(k)
                    if t.dtype.is_floating_point:
                        t = t.to(device=self.device, dtype=self.dtype)
                    else:
                        t = t.to(device=self.device)
                    sd[rel] = t
            del fh
        missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
        n_loaded = len(sd)
        del sd
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL('libc.so.6').malloc_trim(0)
        except Exception:
            pass
        return missing, unexpected, n_loaded

    def _make_layer(self, layer_idx: int):
        with torch.device('meta'):
            layer = Qwen4MoeTextDecoderLayer(self.config, layer_idx)
        skip = ('ngram_embedding.shard_',)
        missing, unexpected, n = self._load_module(layer, f'model.language_model.layers.{layer_idx}', skip=skip)
        if layer.ple is not None:
            pfx = f'model.language_model.layers.{layer_idx}.ple.ple_embedding.ngram_embedding'
            # remove remaining meta parameter by replacing the child module
            if self._ngram is None:
                self._ngram = SparseNGramEmbedding(self.model_dir, self.weight_map, pfx, device=self.device,
                                                   dtype=self.dtype, compact_dir=self.compact_engram_dir,
                                                   engram_int4=self.engram_int4)
            layer.ple.ple_embedding.ngram_embedding = self._ngram
        # verify no meta tensors remain
        bad = [nm for nm, p in layer.named_parameters() if p.device.type == 'meta']
        bad += [nm for nm, b in layer.named_buffers() if b.device.type == 'meta']
        assert not bad, f'layer {layer_idx} meta tensors remain: {bad[:8]}'
        return layer

    @torch.no_grad()
    def forward_hidden(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None,
                       return_hidden_states: bool = False):
        """Run streaming BF16 forward; returns final hidden states [B,T,2048] on CPU bf16 (or device if return_hidden)."""
        assert input_ids.ndim == 2
        B, T = input_ids.shape
        ids_dev = input_ids.to(self.device)
        if attention_mask is None:
            attention_mask = torch.ones((B, T), dtype=torch.long, device=self.device)
        else:
            attention_mask = attention_mask.to(self.device)
        # embedding
        emb_meta = torch.nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        # just load weight directly
        emb_keys = [k for k in self.weight_map if k == 'model.language_model.embed_tokens.weight']
        assert emb_keys
        with safe_open(str(self.model_dir / self.weight_map[emb_keys[0]]), framework='pt', device='cpu') as fh:
            w = fh.get_tensor(emb_keys[0]).to(device=self.device, dtype=self.dtype)
        inputs_embeds = torch.nn.functional.embedding(ids_dev, w)
        del w
        gc.collect()
        # PLE input ids (padded positions -> eos, matching HF)
        ple_input_ids = ids_dev
        if self.config.ple_layer_ids:
            conv_mask = create_recurrent_attention_mask(config=self.config, inputs_embeds=inputs_embeds,
                                                        attention_mask=attention_mask, cache=None)
            if conv_mask is not None:
                eos = self.config.eos_token_id
                eos = eos[0] if isinstance(eos, list) else eos
                ple_input_ids = torch.where(conv_mask.bool(), ple_input_ids, eos)
        else:
            conv_mask = None
        causal = {
            'indexed_attention': create_compression_mask(config=self.config, inputs_embeds=inputs_embeds,
                                                         attention_mask=attention_mask, cache=None),
            'linear_attention': conv_mask,
        }
        # position ids / rope
        position_ids = torch.arange(T, device=self.device).view(1, 1, -1).expand(4, B, -1)[1:]
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds.repeat(1, 1, self.config.hc_count).contiguous()
        del inputs_embeds
        for li in range(self.max_layers):
            t0 = time.time()
            layer = self._make_layer(li)
            self._load_count[li] = self._load_count.get(li, 0) + 1
            hidden = layer(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=causal['indexed_attention'],
                conv_mask=conv_mask,
                cache=None,
                ple_input_ids=ple_input_ids,
            )
            del layer
            gc.collect(); torch.cuda.empty_cache()
        # mixer
        with torch.device('meta'):
            mixer = Qwen4MoeTextGatedResidual(self.config, use_combine=False)
        missing, unexpected, n = self._load_module(mixer, 'model.language_model.hyper_connection_mixer')
        hidden = mixer(hidden)
        del mixer
        if return_hidden_states:
            return hidden
        return hidden.cpu()

    @torch.no_grad()
    def lm_head_logprobs(self, hidden_cpu: torch.Tensor, target_positions: list[list[int]],
                         dtype=np.float16, chunk: int = 512):
        """Compute full-vocab log-softmax for selected target token positions.

        hidden_cpu [B,T,2048] bf16; target_positions list per batch row of positions
        whose *predicting logits* are at pos-1. Returns list of numpy arrays [n_i, vocab].
        """
        k = 'lm_head.weight'
        assert k in self.weight_map
        # load lm_head weight [V,H] bf16 ~1.0GB fits GPU; close reader immediately
        with safe_open(str(self.model_dir / self.weight_map[k]), framework='pt', device='cpu') as fh:
            W = fh.get_tensor(k).to(device=self.device, dtype=self.dtype)
        gc.collect()
        outs = []
        B = hidden_cpu.shape[0]
        for b in range(B):
            pos = target_positions[b]
            if not pos:
                outs.append(np.zeros((0, W.shape[0]), dtype=dtype)); continue
            idx = torch.tensor([p - 1 for p in pos], dtype=torch.long)
            rows_out = []
            for a in range(0, len(idx), chunk):
                ii = idx[a:a + chunk]
                h = hidden_cpu[b].index_select(0, ii).to(device=self.device, dtype=self.dtype)
                logits = (h @ W.t()).float()
                lp = torch.log_softmax(logits, dim=-1).to(torch.float16 if dtype == np.float16 else torch.float32).cpu().numpy()
                rows_out.append(lp)
                del h, logits, lp
            outs.append(np.concatenate(rows_out, axis=0))
        del W
        gc.collect(); torch.cuda.empty_cache()
        return outs


# ---------- batch helpers for smoke/full evaluation ----------

def batch_sequences(convs, tok_enc, max_padded_tokens: int = 20000, max_batch: int = 8):
    """Pack encoded conversations into right-padded batches by length order."""
    items = []
    for c in convs:
        ids, mask, ph = tok_enc(c['messages'])
        items.append((len(ids), c, ids, mask, ph))
    items.sort(key=lambda x: (x[0], x[1]['id']))
    batches = []
    cur = []
    for it in items:
        cand = cur + [it]
        tmax = max(x[0] for x in cand)
        padded = tmax * len(cand)
        if cur and (padded > max_padded_tokens or len(cand) > max_batch):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur:
        batches.append(cur)
    return batches
