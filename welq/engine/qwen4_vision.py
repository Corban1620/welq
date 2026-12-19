"""Qwen 4 shared BF16 vision tower + multimodal (image-text) prefill helpers.

Loads the single shared `vision_welq.pt` artifact (Qwen4MoeVisionModel weights,
0.83 GiB BF16), runs exact Qwen4VLProcessor preprocessing, computes 3D mRoPE
position IDs, and installs per-token prompt / scalar continuation RoPE tables
in the native engine for multimodal prefill.  Text-only paths never touch this
module's heavy weights unless an image is actually supplied.
"""
from __future__ import annotations
import base64, io, json
from pathlib import Path
import torch

IMAGE_TOKEN_ID = 248056
VISION_START_ID = 248053
VISION_END_ID = 248054


def default_vision_path():
    import os
    env = os.environ.get('WELQ_VISION_PATH')
    if env:
        return Path(env)
    for p in (Path.cwd() / 'vision_welq.pt', Path(__file__).resolve().parents[2] / 'vision_welq.pt'):
        if p.exists():
            return p
    return Path('vision_welq.pt')


def load_processor(model_dir):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)


def load_vision_tower(vision_path, model_dir, device='cuda:0'):
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
    obj = torch.load(str(vision_path), map_location='cpu', weights_only=False)
    assert obj.get('format') == 'welq_qwen4_vision_v1', obj.get('format')
    cfg = Qwen4MoeVisionConfig(**obj['config'])
    model = Qwen4MoeVisionModel(cfg)
    missing, unexpected = model.load_state_dict(obj['state_dict'], strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model = model.to(device=device, dtype=torch.bfloat16)
    return VisionEncoder(model, device)


class VisionEncoder:
    def __init__(self, model, device='cuda:0'):
        self.model = model
        self.device = torch.device(device)
        self.spatial_merge_size = int(model.config.spatial_merge_size)

    @torch.no_grad()
    def encode_raw(self, pixel_values, image_grid_thw):
        pv = pixel_values.to(device=self.device, dtype=torch.bfloat16)
        g = image_grid_thw.to(device=self.device, dtype=torch.long)
        out = self.model(pv, grid_thw=g)
        return out.pooler_output

    @torch.no_grad()
    def encode_images(self, pixel_values, image_grid_thw):
        """Return projected vision embeddings [N_image_tokens, 2048] float32."""
        return self.encode_raw(pixel_values, image_grid_thw).to(torch.float32).contiguous()



# ---------------- image loading / processor glue ----------------
def decode_image_ref(ref):
    from PIL import Image
    if isinstance(ref, Image.Image):
        return ref.convert('RGB')
    if isinstance(ref, dict):
        ref = ref.get('url') or ref.get('image') or ref.get('path') or ref.get('base64')
    if ref is None:
        raise ValueError('empty image reference')
    if isinstance(ref, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(ref))).convert('RGB')
    s = str(ref)
    if s.startswith('data:'):
        b64 = s.split(',', 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB')
    if s.startswith('http://') or s.startswith('https://'):
        raise ValueError('remote image URLs are not supported; use data URL or local path')
    return Image.open(s).convert('RGB')


def extract_images_from_messages(messages):
    """Collect PIL images from OpenAI/Qwen content lists in reading order."""
    images = []
    for msg in messages or []:
        content = msg.get('content') if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            pt = part.get('type')
            if pt in ('image_url', 'image'):
                info = part.get('image_url') if pt == 'image_url' else part
                if pt == 'image':
                    ref = info.get('url') if isinstance(info, dict) and 'url' in info else info
                else:
                    ref = info.get('url') if isinstance(info, dict) else info
                if ref is not None:
                    images.append(decode_image_ref(ref))
    return images


def strip_images_for_text_encoder(messages):
    """Replace image parts with a placeholder token string? Not used: Qwen4 encoder
    natively renders image_url/image parts into <|vision_start|><|image_pad|><|vision_end|>."""
    return messages


@torch.no_grad()
def processor_expand(processor, base_ids, images, return_tensors='pt'):
    """Expand single image pads with Qwen4VLProcessor; returns ids + vision inputs."""
    out = processor(input_ids=[list(map(int, base_ids))], images=images,
                    return_tensors=return_tensors)
    ids = [int(x) for x in out['input_ids'][0].tolist()]
    mm = out['mm_token_type_ids']
    if mm.ndim == 2:
        mm = mm[0]
    return dict(ids=ids, mm_token_type_ids=mm.to(torch.long),
                pixel_values=out['pixel_values'], image_grid_thw=out['image_grid_thw'],
                attention_mask=out.get('attention_mask'))


@torch.no_grad()
def processor_apply_chat_template(processor, messages, tools=None, add_generation_prompt=True,
                                  reasoning_effort=None):
    kwargs = {}
    if reasoning_effort is not None:
        kwargs['reasoning_effort'] = reasoning_effort
    return processor.apply_chat_template(
        messages, tools=tools, tokenize=True, return_dict=True, return_tensors='pt',
        add_generation_prompt=add_generation_prompt, **kwargs)


# ---------------- exact mRoPE positions / tables ----------------
def compute_mrope_positions(input_ids, mm_token_type_ids, image_grid_thw,
                            spatial_merge_size=2, device='cpu'):
    """Exact mirror of Qwen4MoeModel.get_rope_index for a single sequence (images only).

    Returns position_ids [3, L] int64 and rope_deltas scalar int (max_pos+1 - L).
    """
    ids = torch.as_tensor(input_ids, dtype=torch.long).reshape(-1)
    mm = torch.as_tensor(mm_token_type_ids, dtype=torch.long).reshape(-1)
    assert ids.shape == mm.shape, (ids.shape, mm.shape)
    grid = torch.as_tensor(image_grid_thw, dtype=torch.long).reshape(-1, 3)
    L = int(ids.shape[0])
    if grid.shape[0] == 0:
        pos = torch.arange(L, device=device, dtype=torch.long)
        return pos[None, :].repeat(3, 1), 0
    # group contiguous modality ids
    types = mm.tolist()
    groups = []
    i = 0
    while i < L:
        j = i + 1
        while j < L and types[j] == types[i]:
            j += 1
        groups.append((types[i], i, j))
        i = j
    gi = 0
    cur = 0
    chunks = []
    for mod, a, b in groups:
        if mod == 0:
            n = b - a
            chunks.append(torch.arange(n, device=device, dtype=torch.long).view(1, -1).expand(3, -1) + cur)
            cur += n
        else:
            assert mod == 1, f'unsupported modality type {mod}'
            assert gi < grid.shape[0], 'image token group without matching image_grid_thw'
            g = grid[gi]
            gi += 1
            T = int(g[0].item())
            H = int(g[1].item()) // int(spatial_merge_size)
            W = int(g[2].item()) // int(spatial_merge_size)
            pt = torch.arange(T, device=device, dtype=torch.long)
            ph = torch.arange(H, device=device, dtype=torch.long) + cur
            pw = torch.arange(W, device=device, dtype=torch.long) + cur
            T_grid, H_grid, W_grid = torch.meshgrid(pt, ph, pw, indexing='ij')
            vp = torch.stack((T_grid, H_grid, W_grid), dim=0).reshape(3, -1)
            vp[0] = vp[0] + cur
            chunks.append(vp)
            cur = int(vp.max().item()) + 1
    assert gi == grid.shape[0], (gi, grid.shape)
    pos = torch.cat(chunks, dim=1)
    assert pos.shape == (3, L), (pos.shape, (3, L))
    delta = int(pos.max().item()) + 1 - L
    return pos.cpu(), delta


def _recompose_frequencies(freq, mrope_section):
    # freq [3, L, 32] -> [L, 64] mirrored in both halves
    thw = freq[0].clone()
    for dim, offset in enumerate((1, 2), start=1):
        length = int(mrope_section[dim]) * 3
        idx = slice(offset, length, 3)
        thw[..., idx] = freq[dim, ..., idx]
    return torch.cat((thw, thw), dim=-1)


@torch.no_grad()
def apply_multimodal_rope(engine, position_ids, rope_deltas):
    """Overwrite engine.cos_tab/sin_tab rows for a multimodal prompt + scalar continuation.

    Prompt rows 0..L-1 receive exact per-token 3D mRoPE cos/sin; rows L..max_ctx+7
    receive standard 1D RoPE at model position (cache_index + rope_deltas), matching
    Qwen4MoeModel.compute_3d_position_ids for incremental generation.
    """
    dev = engine.device
    inv = engine.rope_inv_freq.to(device=dev, dtype=torch.float32)
    sec = getattr(engine, 'rope_mrope_section', (11, 11, 10))
    pos = torch.as_tensor(position_ids, device=dev, dtype=torch.float32)
    assert pos.ndim == 2 and pos.shape[0] == 3, pos.shape
    L = int(pos.shape[1])
    N = int(engine.cos_tab.shape[0])
    assert N == engine.max_ctx + 8, (N, engine.max_ctx)
    assert L <= engine.max_ctx, (L, engine.max_ctx)
    freqs = pos[..., None] * inv
    cos64 = _recompose_frequencies(freqs.cos(), sec)
    sin64 = _recompose_frequencies(freqs.sin(), sec)
    engine.cos_tab[:L].copy_(cos64)
    engine.sin_tab[:L].copy_(sin64)
    if L < N:
        p2 = torch.arange(L, N, device=dev, dtype=torch.float32) + float(rope_deltas)
        f2 = p2[:, None] * inv
        c32 = f2.cos(); s32 = f2.sin()
        engine.cos_tab[L:].copy_(torch.cat((c32, c32), dim=-1))
        engine.sin_tab[L:].copy_(torch.cat((s32, s32), dim=-1))
    engine._rope_modified = True
    return dict(layers=int(L), rows_continuation=int(N - L), rope_delta=int(rope_deltas))


@torch.no_grad()
def restore_base_rope(engine):
    """Restore 1D text RoPE tables after a multimodal context (idempotent)."""
    if not getattr(engine, '_rope_modified', False):
        return
    dev = engine.device
    inv = engine.rope_inv_freq.to(device=dev, dtype=torch.float32)
    pos = torch.arange(int(engine.cos_tab.shape[0]), device=dev, dtype=torch.float32)
    freqs = pos[:, None] * inv
    c32 = freqs.cos(); s32 = freqs.sin()
    engine.cos_tab.copy_(torch.cat((c32, c32), dim=-1))
    engine.sin_tab.copy_(torch.cat((s32, s32), dim=-1))
    engine._rope_modified = False


@torch.no_grad()
def prepare_engine_multimodal(engine, ids, pixel_values=None, image_grid_thw=None,
                              mm_token_type_ids=None, image_features=None,
                              processor=None, images=None):
    """Compute vision embeddings + mRoPE tables; stage image embeds for prefill_chunked."""
    assert int(engine.pos.item()) == 0, 'call after reset_state(), before prefill'
    if image_features is None:
        if (pixel_values is None or image_grid_thw is None) and processor is not None and images is not None:
            out = processor(images=images, return_tensors='pt')
            pixel_values = out['pixel_values']
            image_grid_thw = out['image_grid_thw']
        assert pixel_values is not None and image_grid_thw is not None, 'need pixel_values + image_grid_thw'
        vision = engine.load_vision()
        image_features = vision.encode_images(pixel_values, image_grid_thw)
    image_features = image_features.to(device=engine.device, dtype=torch.float32).contiguous()
    if mm_token_type_ids is None:
        # derive from image_grid_thw: contiguous image token run(s) matching grid token counts
        raise ValueError('mm_token_type_ids is required for multimodal mRoPE')
    pos_ids, delta = compute_mrope_positions(
        ids, mm_token_type_ids, image_grid_thw,
        spatial_merge_size=getattr(engine, 'vision_spatial_merge_size', 2))
    apply_multimodal_rope(engine, pos_ids, delta)
    n_img = int((torch.as_tensor(mm_token_type_ids).reshape(-1) == 1).sum().item())
    assert n_img == int(image_features.shape[0]), (n_img, tuple(image_features.shape))
    engine._mm_pending = dict(ids=[int(x) for x in ids], image_features=image_features,
                              image_token_id=int(engine.image_token_id))
    engine._mm_info = dict(position_ids=pos_ids, rope_delta=delta,
                           image_tokens=n_img, rows=int(image_features.shape[0]))
    return engine._mm_info
