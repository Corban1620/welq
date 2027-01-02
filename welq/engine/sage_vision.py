"""Elastic zero-idle-VRAM Qwen3-VL vision tower for Sage-A1.5 (exp168).

Weights live in pinned host RAM; only one vision submodule is staged to GPU at a
time (pre/post hooks), and all GPU temporaries are released after encode.  Idle
GPU memory delta is 0.0 MiB.
"""
from __future__ import annotations
import json, math, time, gc, io, base64
from pathlib import Path
import numpy as np
import torch

IMAGE_TOKEN_ID = 248056
VISION_START_ID = 248053
VISION_END_ID = 248054


def decode_image_ref(ref):
    from PIL import Image
    if isinstance(ref, Image.Image):
        return ref.convert('RGB')
    if isinstance(ref, dict):
        ref = ref.get('url') or ref.get('image') or ref.get('path') or ref.get('base64')
    if isinstance(ref, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(ref))).convert('RGB')
    s = str(ref)
    if s.startswith('data:'):
        b64 = s.split(',', 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB')
    if s.startswith('file://'):
        s = s[7:]
    return Image.open(s).convert('RGB')


def extract_images(messages):
    out = []
    for m in messages or []:
        c = m.get('content') if isinstance(m, dict) else None
        if not isinstance(c, list):
            continue
        for part in c:
            if not isinstance(part, dict):
                continue
            if part.get('type') in ('image_url', 'image'):
                info = part.get('image_url') if part.get('type') == 'image_url' else part
                ref = info.get('url') if isinstance(info, dict) and 'url' in info else info
                if ref is not None:
                    out.append(decode_image_ref(ref))
    return out


class ElasticSageVision:
    def __init__(self, vision_path, config_path=None, device='cuda:0'):
        self.vision_path = Path(vision_path)
        self.device = torch.device(device)
        from safetensors.torch import load_file
        from safetensors import safe_open
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeVisionConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel
        # read metadata config
        cfg_dict = None
        with safe_open(str(self.vision_path), framework='pt', device='cpu') as fh:
            md = fh.metadata() or {}
            if md.get('vision_config'):
                cfg_dict = json.loads(md['vision_config'])
        if cfg_dict is None:
            cp = Path(config_path) if config_path else self.vision_path.parent / 'config.json'
            cfg_dict = json.loads(Path(cp).read_text())['vision_config']
        self.cfg_dict = cfg_dict
        self.cfg = Qwen3_5MoeVisionConfig(**cfg_dict)
        state = load_file(str(self.vision_path))
        state = {k: v.detach().to('cpu', dtype=torch.bfloat16).contiguous() for k, v in state.items()}
        # pin host memory to speed H2D staging
        for k, v in list(state.items()):
            try:
                state[k] = v.pin_memory()
            except Exception:
                pass
        old = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = Qwen3_5MoeVisionModel(self.cfg)
        finally:
            torch.set_default_dtype(old)
        model.load_state_dict(state, strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model_cpu = model
        self.spatial_merge_size = int(self.cfg.spatial_merge_size)
        self.staged = []
        submods = [('patch_embed', model.patch_embed), ('pos_embed', model.pos_embed),
                   ('rotary_emb', model.rotary_emb), ('merger', model.merger)] + \
                  [(f'block_{i}', b) for i, b in enumerate(model.blocks)]
        for nm, child in submods:
            self.staged.append(nm)
            child.register_forward_pre_hook(self._to_gpu)
            child.register_forward_hook(self._to_cpu)
        self.last_stats = {}
        self.gpu_loaded = False

    @staticmethod
    def _to_gpu(module, args):
        module.to(device='cuda:0', dtype=torch.bfloat16)
    @staticmethod
    def _to_cpu(module, args, output):
        module.to(device='cpu', dtype=torch.bfloat16)

    @torch.no_grad()
    def encode_features(self, pixel_values, image_grid_thw):
        dev = self.device
        before = torch.cuda.memory_allocated() / 2**30
        pv = pixel_values.to(device=dev, dtype=torch.bfloat16)
        g = image_grid_thw.to(device=dev, dtype=torch.long)
        t0 = time.perf_counter()
        out = self.model_cpu(pv, grid_thw=g)
        pool = out.pooler_output
        sizes = (g.prod(-1) // (self.spatial_merge_size ** 2)).tolist()
        feats = torch.split(pool, [int(x) for x in sizes])
        feats = [f.to(device='cpu', dtype=torch.bfloat16).contiguous() for f in feats]
        # ensure all staged submodules are back on CPU
        for nm, child in [('patch_embed', self.model_cpu.patch_embed), ('pos_embed', self.model_cpu.pos_embed),
                          ('rotary_emb', self.model_cpu.rotary_emb), ('merger', self.model_cpu.merger)] + \
                         [(f'block_{i}', b) for i, b in enumerate(self.model_cpu.blocks)]:
            child.to(device='cpu', dtype=torch.bfloat16)
        del pv, g, out, pool
        gc.collect()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated() / 2**30
        self.last_stats = dict(encode_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                               alloc_before_gib=round(before, 4),
                               alloc_after_gib=round(after, 4),
                               delta_gib=round(max(0.0, after - before), 4))
        return feats


# ---------------- processor / MRoPE helpers ----------------
def load_sage_processor(ckpt_dir):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(ckpt_dir), trust_remote_code=True,
                                         local_files_only=True)


@torch.no_grad()
def processor_expand(processor, base_ids, images, image_grid_thw_hint=None, text=None):
    if text is None:
        tok = getattr(processor, 'tokenizer', None)
        if tok is not None:
            text = tok.decode([int(x) for x in base_ids], skip_special_tokens=False)
    if text is not None:
        out = processor(text=[text], images=list(images), return_tensors='pt',
                        return_mm_token_type_ids=True)
    else:
        out = processor(text=[[int(x) for x in base_ids]], images=list(images),
                        return_tensors='pt', return_mm_token_type_ids=True)
    ids = [int(x) for x in out['input_ids'][0].tolist()]
    mm = out.get('mm_token_type_ids')
    if mm is not None:
        mm = mm[0].to(torch.long)
    return dict(ids=ids, mm_token_type_ids=mm, pixel_values=out['pixel_values'],
                image_grid_thw=out['image_grid_thw'])


@torch.no_grad()
def processor_render_ids(processor, messages, tools=None, verification=False,
                         enable_thinking=True, add_generation_prompt=True):
    """Render/apply chat template through the HF processor; returns text and token ids.
    Returns dict with ids, mm_token_type_ids, pixel_values, image_grid_thw (or None)."""
    kwargs = dict(add_generation_prompt=add_generation_prompt, tokenize=True,
                  return_dict=True, return_tensors='pt')
    if tools:
        kwargs['tools'] = list(tools)
    if verification:
        kwargs['verification'] = True
    try:
        out = processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop('verification', None)
        out = processor.apply_chat_template(messages, **kwargs)
    ids = [int(x) for x in out['input_ids'][0].tolist()]
    mm = out.get('mm_token_type_ids')
    if mm is not None:
        mm = mm[0].to(torch.long)
    return dict(ids=ids, mm_token_type_ids=mm,
                pixel_values=out.get('pixel_values'),
                image_grid_thw=out.get('image_grid_thw'))


def compute_mrope_positions(input_ids, mm_token_type_ids, image_grid_thw,
                            spatial_merge_size=2, device='cpu'):
    from welq.engine.qwen4_vision import compute_mrope_positions as _q4
    return _q4(input_ids, mm_token_type_ids, image_grid_thw,
               spatial_merge_size=spatial_merge_size, device=device)


def recompose_rope_rows(position_ids, inv_freq, mrope_section=(11, 11, 10), start_row=0, out_cos=None, out_sin=None):
    """position_ids [3, L] -> cos32/sin32 rows [L,32] (first half of recomposed freqs)."""
    dev = position_ids.device
    inv = inv_freq.to(device=dev, dtype=torch.float32)
    freq = position_ids.to(torch.float32).transpose(0, 1)  # [L,3]
    freqs = freq[:, :, None] * inv[None, None, :]           # [L,3,32]
    thw = freqs[:, 0, :].clone()                            # [L,32]
    # recomposition operates per position dim; indices in 0..31 with periodic offsets
    for dim, offset in enumerate((1, 2), start=1):
        length = int(mrope_section[dim]) * 3
        idx = list(range(offset, min(length, 32), 3))
        if idx:
            thw[:, idx] = freqs[:, dim, :][:, idx]
    cos = torch.cos(thw); sin = torch.sin(thw)
    return cos, sin
