"""Streaming BF16/FP32 evaluator for InternScience/Sage-A1.5 (``qwen3_5_moe``).

Loads one decoder layer at a time from the original safetensors shards (matching
Transformers ``Qwen3_5MoeTextModel`` math exactly, including fused MoE weights,
GatedDeltaNet linear attention, gated GQA full attention, MRoPE and final norm),
plus optional MTP and vision loaders.  Hidden states stay in system RAM while
the current layer is on GPU, so a 36B BF16 model fits on 16 GB VRAM for
calibration/evaluation and exact teacher caching.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open

from transformers import AutoConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeDecoderLayer,
    Qwen3_5MoeTextRotaryEmbedding,
)
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

IGNORE_INDEX = -100


class SageA15StreamModel:
    def __init__(self, model_dir: str | Path, device: str = 'cuda:0',
                 dtype: torch.dtype = torch.bfloat16, load_lm_head: bool = True,
                 max_layers: Optional[int] = None):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        cfg_root = AutoConfig.from_pretrained(str(self.model_dir), trust_remote_code=True)
        self.root_config = cfg_root
        self.config = cfg_root.text_config if hasattr(cfg_root, 'text_config') and cfg_root.text_config is not None else cfg_root
        self.config._attn_implementation = 'eager'
        self.weight_map = json.load(open(self.model_dir / 'model.safetensors.index.json'))['weight_map']
        self.max_layers = int(max_layers or self.config.num_hidden_layers)
        self._shard_cache: Dict[str, object] = {}
        # CPU embedding table (1.0 GB BF16); gathered rows are moved to GPU per batch.
        self.embed_cpu = self._load_tensor_raw('model.language_model.embed_tokens.weight')
        self.final_norm_weight = self._load_tensor_raw('model.language_model.norm.weight').to(self.device)
        self.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(self.config)
        self.rotary_emb.inv_freq = self.rotary_emb.inv_freq.to(self.device, dtype=torch.float32)
        self.rotary_emb.original_inv_freq = self.rotary_emb.original_inv_freq.to(self.device, dtype=torch.float32)
        self.lm_head = None
        if load_lm_head:
            self._ensure_lm_head()

    # ---------------- raw shard access ----------------
    def _open_shard(self, shard: str):
        fh = self._shard_cache.get(shard)
        if fh is None:
            fh = safe_open(str(self.model_dir / shard), framework='pt', device='cpu')
            self._shard_cache[shard] = fh
        return fh

    def close_shards(self):
        for fh in list(self._shard_cache.values()):
            try:
                fh.__exit__(None, None, None)
            except Exception:
                pass
        self._shard_cache.clear()

    def _load_tensor_raw(self, key: str) -> torch.Tensor:
        sh = self.weight_map[key]
        fh = self._open_shard(sh)
        return fh.get_tensor(key).clone()

    def _load_tensor(self, key: str, device=None, dtype=None) -> torch.Tensor:
        t = self._load_tensor_raw(key)
        if dtype is not None and t.dtype.is_floating_point:
            t = t.to(dtype=dtype)
        if device is not None:
            t = t.to(device=device)
        return t.contiguous()

    def _ensure_lm_head(self):
        if self.lm_head is None:
            t = self._load_tensor('lm_head.weight', device=self.device, dtype=self.dtype)
            self.lm_head = t
        return self.lm_head

    def free_lm_head(self):
        self.lm_head = None
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    # ---------------- layer loading ----------------
    @staticmethod
    def _relative_layer_key(rel: str) -> Optional[str]:
        return rel

    def load_layer(self, L: int, device=None) -> Qwen3_5MoeDecoderLayer:
        device = device or self.device
        prefix = f'model.language_model.layers.{L}.'
        keys = [k for k in self.weight_map if k.startswith(prefix)]
        if not keys:
            raise KeyError(f'no checkpoint keys for layer {L} prefix {prefix}')
        # group regular keys by shard; fuse expert weights into packed HF parameters
        gu = torch.empty((self.config.num_experts, 2 * self.config.moe_intermediate_size,
                          self.config.hidden_size), dtype=torch.bfloat16, device='cpu')
        dn = torch.empty((self.config.num_experts, self.config.hidden_size,
                          self.config.moe_intermediate_size), dtype=torch.bfloat16, device='cpu')
        sd: Dict[str, torch.Tensor] = {}
        by_shard: Dict[str, List[Tuple[str, str]]] = {}
        for k in keys:
            rel = k[len(prefix):]
            if rel.startswith('mlp.experts.'):
                parts = rel.split('.')
                eid = int(parts[2]); proj = parts[3]
                t = self._open_shard(self.weight_map[k]).get_tensor(k)
                if proj == 'gate_proj':
                    gu[eid, :self.config.moe_intermediate_size].copy_(t)
                elif proj == 'up_proj':
                    gu[eid, self.config.moe_intermediate_size:].copy_(t)
                elif proj == 'down_proj':
                    dn[eid].copy_(t)
                else:
                    raise KeyError(rel)
            else:
                by_shard.setdefault(self.weight_map[k], []).append((rel, k))
        for sh, items in by_shard.items():
            fh = self._open_shard(sh)
            for rel, k in items:
                sd[rel] = fh.get_tensor(k).clone()
        sd['mlp.experts.gate_up_proj'] = gu
        sd['mlp.experts.down_proj'] = dn
        with torch.device('meta'):
            layer = Qwen3_5MoeDecoderLayer(self.config, L)
        missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f'layer {L} state mismatch missing={missing[:4]} unexpected={unexpected[:4]}')
        # Move all parameters/buffers to target device; assign=True leaves CPU tensors.
        layer = layer.to(device=device)
        layer.eval()
        for p in layer.parameters():
            p.requires_grad_(False)
        del sd, gu, dn
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return layer

    def release_layer(self, layer):
        del layer
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    # ---------------- forward helpers ----------------
    def embed_ids(self, ids: torch.Tensor, device=None) -> torch.Tensor:
        device = device or self.device
        ids_cpu = ids.to('cpu', dtype=torch.long)
        emb = torch.nn.functional.embedding(ids_cpu, self.embed_cpu)
        return emb.to(device=device, dtype=self.dtype)

    def make_batch_geometry(self, emb: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        dev = emb.device
        B, T = int(emb.shape[0]), int(emb.shape[1])
        if attention_mask is not None:
            am = attention_mask.to(dev, dtype=torch.long)
        else:
            am = None
        pos4 = torch.arange(T, device=dev, dtype=torch.long).view(1, 1, -1).expand(4, B, -1)
        text_pos = pos4[0]
        pos_ids = pos4[1:]
        mk = dict(config=self.config, inputs_embeds=emb, attention_mask=am, cache=None, position_ids=text_pos)
        causal = create_causal_mask(**mk)
        recurrent = create_recurrent_attention_mask(**mk)
        pe = self.rotary_emb(emb, pos_ids)
        return dict(attention_mask=am, text_position_ids=text_pos, causal_mask=causal,
                    recurrent_mask=recurrent, position_embeddings=pe)

    def forward_layer(self, layer, hidden: torch.Tensor, geom: dict, L: int) -> torch.Tensor:
        is_linear = self.config.layer_types[L] == 'linear_attention'
        mask = geom['recurrent_mask'] if is_linear else geom['causal_mask']
        out = layer(
            hidden,
            position_embeddings=geom['position_embeddings'],
            attention_mask=mask,
            position_ids=geom['text_position_ids'],
            cache=None,
            use_cache=False,
        )
        if isinstance(out, tuple):
            out = out[0]
        return out

    def norm(self, hidden: torch.Tensor) -> torch.Tensor:
        w = self.final_norm_weight
        # Qwen3_5MoeRMSNorm uses x * (1 + weight) * rsqrt(mean(x^2)+eps)
        xf = hidden.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + float(self.config.rms_norm_eps))
        y = y * (1.0 + w.float())
        return y.to(self.dtype)

    @torch.no_grad()
    def logits_rows(self, hidden_rows: torch.Tensor, chunk: int = 128) -> torch.Tensor:
        """Return float32 logits [N, V] for selected hidden rows (on GPU)."""
        self._ensure_lm_head()
        rows = hidden_rows.to(self.device, dtype=self.dtype)
        outs = []
        for a in range(0, rows.shape[0], int(chunk)):
            b = min(rows.shape[0], a + int(chunk))
            lg = torch.matmul(rows[a:b], self.lm_head.t()).float()
            outs.append(lg)
        return torch.cat(outs, 0) if len(outs) > 1 else outs[0]

    @torch.no_grad()
    def forward_hidden_batch(self, ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                             layer_filter: Optional[Iterable[int]] = None) -> torch.Tensor:
        """Convenience full-model forward for a small batch (loads layers sequentially)."""
        hidden = self.embed_ids(ids)
        geom = self.make_batch_geometry(hidden, attention_mask)
        wanted = set(range(self.max_layers)) if layer_filter is None else set(layer_filter)
        for L in range(self.max_layers):
            layer = self.load_layer(L)
            if L in wanted:
                hidden = self.forward_layer(layer, hidden, geom, L)
            self.release_layer(layer)
        return hidden

    @torch.no_grad()
    def forward_logits_batch(self, ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        hidden = self.forward_hidden_batch(ids, attention_mask)
        h = self.norm(hidden)
        return self.logits_rows(h.reshape(-1, h.shape[-1]))


# ---------------- MTP weight access helpers ----------------
def load_mtp_tensors(model_dir: str | Path) -> dict:
    """Return state dict pieces for the native MTP layer + fusion projections."""
    model_dir = Path(model_dir)
    wm = json.load(open(model_dir / 'model.safetensors.index.json'))['weight_map']
    out = {}
    for k in wm:
        if not k.startswith('mtp.'):
            continue
        sh = wm[k]
        with safe_open(str(model_dir / sh), framework='pt', device='cpu') as fh:
            out[k] = fh.get_tensor(k).clone()
    return out


def load_vision_state_dict(model_dir: str | Path, prefix: str = 'model.visual.') -> dict:
    model_dir = Path(model_dir)
    wm = json.load(open(model_dir / 'model.safetensors.index.json'))['weight_map']
    out = {}
    by_shard: Dict[str, List[str]] = {}
    for k in wm:
        if k.startswith(prefix):
            by_shard.setdefault(wm[k], []).append(k)
    for sh, keys in by_shard.items():
        with safe_open(str(model_dir / sh), framework='pt', device='cpu') as fh:
            for k in keys:
                out[k[len(prefix):]] = fh.get_tensor(k).clone()
    return out
