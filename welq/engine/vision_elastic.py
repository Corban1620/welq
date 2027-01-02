"""Elastic on-demand GPU vision manager for NemoChonk (Pixtral ViT + projector).

Design goals:
  * 0 MiB idle vision VRAM during text-only operation.
  * On image arrival, park/borrow from the dynamic T1 expert slab (evicting only
    dynamic T1 experts back to their intact T2 copies), stream ViT layer weights
    through a double-buffered pinned-host -> GPU ring (overlapping H2D on an
    existing copy stream), run per-image tiled/chunked Patch-ViT + chunked
    projector, free all vision GPU weights/scratch, and restore the exact T1
    dynamic slab layout before text prefill begins.
  * Only safetensors weights; no pickled checkpoints; <= 2 active HIP streams
    (reuses an existing engine copy stream rather than creating new streams).
"""
from __future__ import annotations

import base64
import gc
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


# --------------------------------------------------------------------- images
def load_image_from_url(url: str):
    from PIL import Image
    if not isinstance(url, str) or not url:
        raise ValueError('image_url must be a non-empty string')
    if url.startswith('data:'):
        header, payload = url.split(',', 1)
        if ';base64' in header:
            raw = base64.b64decode(payload)
        else:
            raw = payload.encode('utf-8')
        return Image.open(io.BytesIO(raw)).convert('RGB')
    if url.startswith('file://'):
        return Image.open(url[7:]).convert('RGB')
    if url.startswith('http://') or url.startswith('https://'):
        req = urllib.request.Request(url, headers={'User-Agent': 'welq-vision/1.0'})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        return Image.open(io.BytesIO(raw)).convert('RGB')
    p = Path(url).expanduser()
    if not p.exists():
        raise FileNotFoundError(f'image not found: {url}')
    return Image.open(p).convert('RGB')


class NemoVisionPreprocessor:
    """Pixtral image + token expansion matching NemoChonk patch/merge config."""

    def __init__(self, vision_dir: str | Path, tokenizer):
        vision_dir = Path(vision_dir)
        from transformers import PixtralImageProcessor, PixtralProcessor
        cfg = json.loads((vision_dir / 'config.json').read_text()) if (vision_dir / 'config.json').exists() else {}
        pre_cfg = json.loads((vision_dir / 'preprocessor_config.json').read_text())
        self.ip = PixtralImageProcessor(**pre_cfg)
        vcfg = cfg.get('vision_config') or {}
        patch = vcfg.get('patch_size', pre_cfg.get('patch_size', 14))
        if isinstance(patch, dict):
            patch = patch.get('height', 14)
        merge = int(cfg.get('spatial_merge_size', 2))
        self.patch_size = int(patch)
        self.spatial_merge_size = merge
        self.image_token_id = int(cfg.get('image_token_id', 10))
        self.processor = PixtralProcessor(
            image_processor=self.ip, tokenizer=tokenizer,
            patch_size=self.patch_size, spatial_merge_size=merge,
            image_token='[IMG]', image_break_token='[IMG_BREAK]', image_end_token='[IMG_END]',
        )
        self.tokenizer = tokenizer
        self.vision_dir = vision_dir

    def prepare(self, rendered_text: str, images: Sequence) -> Dict[str, Any]:
        if not images:
            ids = [int(x) for x in self.tokenizer(rendered_text, add_special_tokens=False)['input_ids']]
            return dict(input_ids=ids, pixel_values=None, image_sizes=None, n_images=0)
        out = self.processor(images=list(images), text=rendered_text, return_tensors='pt')
        ids = [int(x) for x in out['input_ids'][0]]
        # PixtralProcessor tokenizes with add_special_tokens=True; the chat template
        # already renders bos_token. Remove the extra leading BOS for exact canonical match.
        bos = int(getattr(self.tokenizer, 'bos_token_id', None) or 1)
        if len(ids) >= 2 and ids[0] == bos and ids[1] == bos:
            ids = ids[1:]
        pv = out['pixel_values']
        isz = out['image_sizes']
        return dict(input_ids=ids, pixel_values=pv, image_sizes=isz, n_images=len(images))


# ------------------------------------------------------------ reference math
def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(w.dtype).float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(var + eps) * w.float()
    return out.to(w.dtype)


def _rope_2d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xp = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = xp[..., 0], xp[..., 1]
    o0 = x0 * cos - x1 * sin
    o1 = x0 * sin + x1 * cos
    return torch.stack((o0, o1), dim=-1).reshape_as(x).to(x.dtype)


def _compute_2d_rope(cfg: dict, grid_hw: Sequence[Tuple[int, int]], device) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    dim = int(cfg['head_dim'])
    theta = float(cfg.get('rope_theta', 10000.0))
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    fh = freqs[0::2]; fw = freqs[1::2]
    out = []
    for hp, wp in grid_hw:
        ys = torch.arange(hp, device=device, dtype=torch.float32)
        xs = torch.arange(wp, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        ah = gy.reshape(-1, 1) * fh.unsqueeze(0)
        aw = gx.reshape(-1, 1) * fw.unsqueeze(0)
        ang = torch.cat([ah, aw], dim=-1)
        out.append((torch.cos(ang)[None, None, :, :], torch.sin(ang)[None, None, :, :]))
    return out


def _sdpa_bidirectional(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
                        chunk_q: int = 1024) -> torch.Tensor:
    """Bidirectional attention without materializing full NxN scores when N large.

    Tries flash / memory-efficient SDPA first (global N attention); otherwise
    falls back to query-tiled math softmax over key tiles (bounded activation).
    """
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=None, scale=scale)
    except Exception:
        pass
    # Query-chunked exact math fallback (score tile <= chunk_q * N * heads)
    nq = q.shape[2]
    outs = []
    for q0 in range(0, nq, chunk_q):
        q1 = min(nq, q0 + chunk_q)
        sc = torch.matmul(q[:, :, q0:q1, :].float(), k.transpose(-1, -2).float()) * scale
        pr = torch.softmax(sc, dim=-1).to(v.dtype)
        o = torch.matmul(pr, v)
        outs.append(o)
        del sc, pr
    return torch.cat(outs, dim=2).to(q.dtype)


# ------------------------------------------------------------ T1 slab helpers
def _tier_t1_value() -> int:
    from welq.engine.offload.nemochonk_tiered import TIER_T1
    return int(TIER_T1)


def _snapshot_dyn_t1(eng) -> Optional[Dict[str, Any]]:
    slab = getattr(eng, '_dyn_t1_slab', None)
    prom = getattr(eng, '_dyn_t1_promoted', None)
    if slab is None or prom is None:
        return None
    pl = getattr(eng, '_tier_placement', None)
    if pl is None:
        return None
    return dict(
        nbytes=int(slab.numel()),
        prom=[tuple(int(v) for v in row) for row in prom],
        caps=list(getattr(pl, 'get', lambda *_: None)('t1_caps') or []),
    )


def _restore_dyn_t1_snapshot(eng, snap: Optional[Dict[str, Any]]) -> bool:
    if snap is None:
        return False
    ctx = getattr(eng, '_tier_ctx', None)
    src = getattr(eng, '_source', None)
    pl = getattr(eng, '_tier_placement', None)
    if ctx is None or src is None or pl is None:
        return False
    # Do not duplicate if a slab already exists (drop and rebuild exact)
    if getattr(eng, '_dyn_t1_slab', None) is not None:
        eng._drop_dynamic_t1()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    nbytes = int(snap['nbytes'])
    slab = torch.empty(nbytes, dtype=torch.uint8, device=eng.dev)
    t2 = ctx.get('t2_arena')
    if t2 is None:
        del slab
        return False
    st = torch.cuda.current_stream().cuda_stream
    # t1_bufs length may have shrunk after drop; new slab goes at the end
    bid = len(ctx['t1_bufs'])
    prom_out = []
    for li, e, _old_bid, off, sz in snap['prom']:
        src_off = int(pl['t2_pair_off'][li, e])
        if src_off < 0:
            continue
        t2.copy_h2d(slab, int(off), src_off, int(sz), st)
        pl['tier_of'][li, e] = int(_tier_t1_value())
        pl['t1_buf_id'][li, e] = bid
        pl['t1_byte_off'][li, e] = int(off)
        prom_out.append((int(li), int(e), int(bid), int(off), int(sz)))
    torch.cuda.current_stream().synchronize()
    ctx['t1_bufs'].append(slab)
    moved = sum(int(it[4]) for it in prom_out)
    pl.setdefault('t1_caps', []).append(nbytes)
    pl['n_t1'] = int(pl['n_t1']) + len(prom_out)
    pl['n_t2'] = int(pl['n_t2']) - len(prom_out)
    pl['bytes_t1'] = int(pl['bytes_t1']) + moved
    pl['bytes_t2'] = int(pl['bytes_t2']) - moved
    eng._dyn_t1_slab = slab
    eng._dyn_t1_promoted = prom_out
    eng._dyn_t1_bytes = moved
    eng._dyn_slot_caps = [int(t[4]) for t in prom_out]
    eng._dyn_refit_scores = None
    eng._dyn_refit_calls = 0
    if hasattr(src, 'set_t1_bufs'):
        src.set_t1_bufs(ctx['t1_bufs'])
    eng._tier_of_np = pl['tier_of']
    eng._tier_placement = pl
    eng._tier_has_t3 = bool(int(pl['n_t3']) > 0)
    if getattr(eng, '_moe_graph_tables_ready', False):
        eng._refresh_tiered_expert_table()
    return True


# ------------------------------------------------------------ manager class
class ElasticVisionManager:
    """On-demand streaming ViT + projector with T1 slab borrowing."""

    def __init__(self, weights_path: Optional[str | Path] = None,
                 config_dir: Optional[str | Path] = None,
                 budget_gib: float = 14.65, copy_stream=None):
        wp = weights_path or os.environ.get('WELQ_NEMO_VISION_WEIGHTS')
        if not wp:
            raise ValueError('vision weights path required (or set WELQ_NEMO_VISION_WEIGHTS)')
        self.weights_path = Path(wp)
        cdir = Path(config_dir) if config_dir else self.weights_path.parent
        self.config_dir = cdir
        self.full_cfg = json.loads((cdir / 'config.json').read_text())
        self.vcfg = self.full_cfg['vision_config']
        self.eps = float(self.vcfg.get('rms_norm_eps', 1e-5))
        self.budget_bytes = int(float(budget_gib) * 2**30)
        self._external_copy_stream = copy_stream
        self._layer_specs = self._build_layer_specs()
        self._max_layer_bytes = max(int(tot) * 2 for _spec, tot in self._layer_specs)
        self._gbufs = [None, None]
        self._copy_ev = [None, None]
        self._comp_ev = [None, None]
        self._init_events = False
        self._pin_cache = None       # persistent pinned-host layer weights (RAM only; 0 idle VRAM)
        self._small_pin = None       # pinned patch/ln/projector weights
        self._small_shapes = None
        self.last_stats: Dict[str, Any] = {}
        self._in_use = False

    def _build_layer_specs(self):
        d = int(self.vcfg['hidden_size']); im = int(self.vcfg['intermediate_size'])
        with safe_open(str(self.weights_path), framework='pt', device='cpu') as f:
            keys = set(f.keys())
            out = []
            for L in range(int(self.vcfg['num_hidden_layers'])):
                pfx = f'model.vision_tower.layers.{L}.'
                names = [
                    ('attention_norm.weight', pfx + 'attention_norm.weight', (d,)),
                    ('attention.q_proj.weight', pfx + 'attention.q_proj.weight', (d, d)),
                    ('attention.k_proj.weight', pfx + 'attention.k_proj.weight', (d, d)),
                    ('attention.v_proj.weight', pfx + 'attention.v_proj.weight', (d, d)),
                    ('attention.o_proj.weight', pfx + 'attention.o_proj.weight', (d, d)),
                    ('ffn_norm.weight', pfx + 'ffn_norm.weight', (d,)),
                    ('ffn.w1.weight', pfx + 'feed_forward.w1.weight', (im, d)),
                    ('ffn.w3.weight', pfx + 'feed_forward.w3.weight', (im, d)),
                    ('ffn.w2.weight', pfx + 'feed_forward.w2.weight', (d, im)),
                ]
                spec = []
                off = 0
                for short, key, shp in names:
                    assert key in keys, f'missing vision weight {key}'
                    shp_t = tuple(int(x) for x in f.get_slice(key).get_shape())
                    assert shp_t == shp, (key, shp_t, shp)
                    n = 1
                    for v in shp_t:
                        n *= v
                    spec.append((short, key, shp_t, int(n), off))
                    off += int(n)
                out.append((spec, int(off)))
            return out

    def _ensure_pin_cache(self):
        """Cold one-time build of persistent pinned host layer weights (RAM)."""
        if self._pin_cache is not None and self._small_pin is not None:
            return
        cache = []
        with safe_open(str(self.weights_path), framework='pt', device='cpu') as sf:
            for spec, tot in self._layer_specs:
                buf = torch.empty(int(tot), dtype=torch.bfloat16, pin_memory=True)
                for short, key, shp, n, off in spec:
                    t = sf.get_tensor(key)
                    buf[off:off + n].copy_(t.reshape(-1))
                    del t
                cache.append(buf)
            vdim = int(self.vcfg['hidden_size'])
            td = int(self.full_cfg.get('text_config', {}).get('hidden_size', 3072))
            merge = int(self.full_cfg.get('spatial_merge_size', 2))
            small_keys = [
                ('pc_w', 'model.vision_tower.patch_conv.weight'),
                ('ln_pre', 'model.vision_tower.ln_pre.weight'),
                ('pj_norm', 'model.multi_modal_projector.pre_mm_projector_norm.weight'),
                ('pm_w', 'model.multi_modal_projector.patch_merger.weight'),
                ('w_in_w', 'model.multi_modal_projector.w_in.weight'),
                ('w_out_w', 'model.multi_modal_projector.w_out.weight'),
            ]
            if bool(self.full_cfg.get('adapter_bias', False)):
                small_keys.append(('w_in_b', 'model.multi_modal_projector.w_in.bias'))
                small_keys.append(('w_out_b', 'model.multi_modal_projector.w_out.bias'))
            shapes = {}; offs = {}; off = 0
            for name, key in small_keys:
                shp = tuple(int(x) for x in sf.get_slice(key).get_shape())
                shapes[name] = shp; offs[name] = off
                n = 1
                for v in shp: n *= v
                off += int(n)
            sbuf = torch.empty(off, dtype=torch.bfloat16, pin_memory=True)
            for name, key in small_keys:
                t = sf.get_tensor(key); n = sbuf[offs[name]:offs[name] + int(np.prod(shapes[name]))].numel()
                sbuf[offs[name]:offs[name] + n].copy_(t.reshape(-1)); del t
            self._small_shapes = (shapes, offs)
            self._small_pin = sbuf
        self._pin_cache = cache

    def _layer_weights_from_flat(self, flat: torch.Tensor, spec) -> Dict[str, torch.Tensor]:
        w = {}
        for short, key, shp, n, off in spec:
            t = flat[off:off + n]
            if shp is not None:
                t = t.view(shp)
            w[short] = t
        return w

    def _ensure_ring(self, dev):
        if not self._init_events:
            for i in range(2):
                self._copy_ev[i] = torch.cuda.Event(enable_timing=False)
                self._comp_ev[i] = torch.cuda.Event(enable_timing=False)
            self._init_events = True
        nbf16 = (self._max_layer_bytes // 2) + 64
        for i in range(2):
            if self._gbufs[i] is None or self._gbufs[i].device != dev:
                self._gbufs[i] = torch.empty(nbf16, dtype=torch.bfloat16, device=dev)

    def _vit_layer_fn(self, h: torch.Tensor, w: Dict[str, torch.Tensor],
                      cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        nh = int(self.vcfg.get('num_attention_heads', 16))
        hd = int(self.vcfg.get('head_dim', 128))
        xn = _rmsnorm(h, w['attention_norm.weight'], self.eps)
        q = F.linear(xn, w['attention.q_proj.weight']).view(1, -1, nh, hd).transpose(1, 2)
        k = F.linear(xn, w['attention.k_proj.weight']).view(1, -1, nh, hd).transpose(1, 2)
        v = F.linear(xn, w['attention.v_proj.weight']).view(1, -1, nh, hd).transpose(1, 2)
        q = _rope_2d(q, cos, sin)
        k = _rope_2d(k, cos, sin)
        ao = _sdpa_bidirectional(q, k, v, scale=hd ** -0.5)
        ao = ao.transpose(1, 2).contiguous().view(h.shape)
        h = h + F.linear(ao, w['attention.o_proj.weight'])
        del xn, q, k, v, ao
        xn2 = _rmsnorm(h, w['ffn_norm.weight'], self.eps)
        mlp_out = []
        step = int(os.environ.get('WELQ_VISION_MLP_CHUNK', '8192'))
        for c0 in range(0, xn2.shape[1], step):
            xs = xn2[:, c0:c0 + step, :]
            g1 = F.linear(xs, w['ffn.w1.weight'])
            g3 = F.linear(xs, w['ffn.w3.weight'])
            a = F.silu(g1) * g3
            mlp_out.append(F.linear(a, w['ffn.w2.weight']))
            del g1, g3, a
        mlp_o = torch.cat(mlp_out, dim=1)
        return h + mlp_o

    def _project_one(self, feats: torch.Tensor, hp: int, wp: int, pw: Dict[str, torch.Tensor]) -> torch.Tensor:
        s = int(self.full_cfg.get('spatial_merge_size', 2))
        x = _rmsnorm(feats, pw['pre_mm_projector_norm.weight'], self.eps)
        d = x.shape[-1]
        img_x = x.view(hp, wp, d).permute(2, 0, 1).unsqueeze(0)
        unfolded = F.unfold(img_x, kernel_size=s, stride=s).squeeze(0).transpose(0, 1)
        outs = []
        chunk = int(os.environ.get('WELQ_VISION_PROJ_CHUNK', '4096'))
        for c0 in range(0, unfolded.shape[0], chunk):
            uc = unfolded[c0:c0 + chunk].to(pw['patch_merger.weight'].dtype)
            h1 = F.linear(uc, pw['patch_merger.weight'])
            h2 = F.linear(h1, pw['w_in.weight'], pw.get('w_in.bias'))
            h2 = F.gelu(h2, approximate='tanh')
            h3 = F.linear(h2, pw['w_out.weight'], pw.get('w_out.bias'))
            outs.append(h3)
            del h1, h2
        return torch.cat(outs, dim=0)

    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor, image_sizes: torch.Tensor,
               engine=None, max_ctx_prompt_len: Optional[int] = None) -> torch.Tensor:
        if self._in_use:
            raise RuntimeError('ElasticVisionManager is not reentrant')
        self._in_use = True
        t_start = time.perf_counter()
        cs_comp = torch.cuda.current_stream()
        cs_copy = self._external_copy_stream
        if cs_copy is None and engine is not None and getattr(engine, 'offload', None) is not None:
            cs_copy = getattr(engine.offload, 'copy_stream', None)
        if cs_copy is None:
            cs_copy = cs_comp

        alloc_before = torch.cuda.memory_allocated()
        res_before = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        had_cache = self._pin_cache is not None
        t1_snap = _snapshot_dyn_t1(engine) if engine is not None else None
        t1_dropped_bytes = 0
        try:
            self._ensure_pin_cache()
            t_cache_s = time.perf_counter() - t_start
            if t1_snap is not None and hasattr(engine, '_drop_dynamic_t1'):
                t1_dropped_bytes = int(getattr(engine, '_dyn_t1_bytes', 0) or 0)
                engine._drop_dynamic_t1()
            torch.cuda.synchronize()
            alloc_after_drop = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            t_ring0 = time.perf_counter()

            dev = torch.device('cuda', torch.cuda.current_device())
            self._ensure_ring(dev)
            shapes, offs = self._small_shapes
            sw = {}
            for name, shp in shapes.items():
                n = int(np.prod(shp))
                sw[name] = self._small_pin[offs[name]:offs[name] + n].to(device=dev, dtype=torch.bfloat16).view(shp)

            pv = pixel_values if isinstance(pixel_values, torch.Tensor) else None
            nimg = len(image_sizes) if image_sizes is not None else (pv.shape[0] if pv is not None else 0)
            hiddens = []; grids = []
            for idx in range(nimg):
                img = pv[idx] if pv.ndim == 4 else pv[idx]
                if image_sizes is not None:
                    hp_px, wp_px = int(image_sizes[idx, 0]), int(image_sizes[idx, 1])
                    img = img[:, :hp_px, :wp_px]
                feat = F.conv2d(img.unsqueeze(0).to(dev, dtype=torch.bfloat16), sw['pc_w'],
                                stride=int(self.vcfg['patch_size']), padding=0)
                _, _d, hp, wp = feat.shape
                grids.append((int(hp), int(wp)))
                flat = feat.flatten(2).transpose(1, 2).contiguous()
                hiddens.append(_rmsnorm(flat, sw['ln_pre'], self.eps))
                del feat, img, flat
            ropes = _compute_2d_rope(self.vcfg, grids, dev)

            nlayers = len(self._layer_specs)
            # Prime slots 0 and 1 directly from persistent pinned host cache via cs_copy
            for slot in (0, 1):
                self._comp_ev[slot].record(cs_comp)  # initially complete once prior work drains
            def upload_l(L: int, slot: int):
                cs_copy.wait_event(self._comp_ev[slot])
                tot = self._layer_specs[L][1]
                with torch.cuda.stream(cs_copy):
                    self._gbufs[slot][:tot].copy_(self._pin_cache[L], non_blocking=True)
                self._copy_ev[slot].record(cs_copy)

            upload_l(0, 0)
            if nlayers > 1:
                upload_l(1, 1)
            for L, (spec, tot) in enumerate(self._layer_specs):
                slot = L & 1
                cs_comp.wait_event(self._copy_ev[slot])
                w = self._layer_weights_from_flat(self._gbufs[slot][:tot], spec)
                for i in range(nimg):
                    hiddens[i] = self._vit_layer_fn(hiddens[i], w, ropes[i][0], ropes[i][1])
                self._comp_ev[slot].record(cs_comp)
                nxt = L + 2
                if nxt < nlayers:
                    upload_l(nxt, slot)
                del w

            pw_dict = {
                'pre_mm_projector_norm.weight': sw['pj_norm'],
                'patch_merger.weight': sw['pm_w'],
                'w_in.weight': sw['w_in_w'],
                'w_out.weight': sw['w_out_w'],
            }
            if 'w_in_b' in sw:
                pw_dict['w_in.bias'] = sw['w_in_b']; pw_dict['w_out.bias'] = sw['w_out_b']
            embs = []
            for i in range(nimg):
                hp, wp = grids[i]
                embs.append(self._project_one(hiddens[i], hp, wp, pw_dict))
            all_emb = torch.cat(embs, dim=0)
            out_cpu = all_emb.detach().to('cpu', dtype=torch.bfloat16).contiguous()
            del all_emb, embs, hiddens, ropes, sw, pw_dict

            self._gbufs = [None, None]
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            dt = time.perf_counter() - t_start
            idle_alloc_delta = (torch.cuda.memory_allocated() - alloc_before) / 2**20
            idle_res_delta = (torch.cuda.memory_reserved() - res_before) / 2**20
            peak_during = torch.cuda.max_memory_allocated()
            peak_borrowed_from_post_drop = max(0.0, (peak_during - alloc_after_drop) / 2**30)
            self.last_stats = dict(
                encode_wall_s=round(dt, 4),
                cache_build_s=round(t_cache_s, 4),
                had_pinned_cache=bool(had_cache),
                idle_alloc_delta_mib=round(idle_alloc_delta, 4),
                idle_reserved_delta_mib=round(idle_res_delta, 4),
                t1_dynamic_dropped_bytes=int(t1_dropped_bytes),
                t1_borrowed_bytes=int(t1_dropped_bytes),
                peak_extra_after_drop_gib=round(peak_borrowed_from_post_drop, 4),
                peak_total_alloc_gib=round(peak_during / 2**30, 4),
                peak_total_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4),
                out_tokens=int(out_cpu.shape[0]),
                n_images=int(nimg),
            )
            return out_cpu
        finally:
            self._gbufs = [None, None]
            if engine is not None and t1_snap is not None:
                try:
                    _restore_dyn_t1_snapshot(engine, t1_snap)
                except Exception as e:
                    print(f'[vision_elastic] T1 restore warning: {e}', flush=True)
            try:
                if self.last_stats:
                    self.last_stats['idle_alloc_delta_mib'] = round(
                        (torch.cuda.memory_allocated() - alloc_before) / 2**20, 4)
                    self.last_stats['idle_reserved_delta_mib'] = round(
                        (torch.cuda.memory_reserved() - res_before) / 2**20, 4)
            except Exception:
                pass
            self._in_use = False


import time
