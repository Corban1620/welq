"""Native gfx1201 HIP decode engine for WELQ Sage-A1.5 (Qwen3.5-MoE, exp168).

Zero-pickle packed safetensors checkpoint loader + single-graph B=1 decode
(INT8 dense + WELQ Col256 routed experts + raw BF16 sensitive tensors), partial
RoPE GQA full attention (fp32 / INT4 KV), GatedDeltaNet linear attention,
native MTP draft layer, MR verify (reusing qwen4 gemv_int8_mr / gemv_bf16_mr)
and an elastic zero-idle-VRAM Qwen3-VL vision tower.
"""
from __future__ import annotations
import os, sys, json, math, time, gc
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import load as _cpp_load

ROOT = Path(__file__).resolve().parents[2]
EOS = 248044
VOCAB = 248320
HIDDEN = 2048
N_LAYERS = 40
EPS = 1e-6
RATE_INDEX = {2.0: 0, 2.5: 1, 3.0: 2, 2.75: 3, 4.0: 4, 3.5: 5, 2.25: 6}
EXPECTED_PACK = {
    'gateup': {4: (4, 256), 5: (4, 256), 6: (4, 256), 7: (4, 256), 8: (4, 256)},
    'down': {4: (8, 64), 5: (8, 64), 6: (8, 64), 7: (8, 64), 8: (8, 64)},
}

_SAGE_EXT = None


def get_sage_ext():
    global _SAGE_EXT
    if _SAGE_EXT is None:
        bd = Path(os.environ.get('WELQ_SAGE_DECODE_BUILD', str(ROOT / '.welq_build' / 'sage_decode')))
        bd.mkdir(parents=True, exist_ok=True)
        _SAGE_EXT = _cpp_load(name='sage_decode',
                              sources=[str(ROOT / 'welq/kernels/sage_decode.hip')],
                              extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
                              build_directory=str(bd), verbose=False)
    return _SAGE_EXT


def _bf16_cpu(t):
    return t.detach().to('cpu', dtype=torch.bfloat16).contiguous()


class SageEngine:
    def __init__(self, ckpt_dir, device='cuda:0', max_ctx=8192, kv_dtype='fp32',
                 verbose=False, load_mtp=True, vision_path=None, **_kw):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        dev = self.device
        self.max_ctx = int(max_ctx)
        assert self.max_ctx >= 128
        self.kv_dtype = str(kv_dtype).lower()
        assert self.kv_dtype in ('fp32', 'int4'), self.kv_dtype
        self.kv_mode = 0 if self.kv_dtype == 'fp32' else 3
        self.kv_ns = 16 if self.kv_mode == 0 else 32
        self.verbose = bool(verbose)
        self.t0 = time.time()
        self.eps = EPS
        self.ext = get_sage_ext()
        from welq.engine.qwen4_engine import get_decode_ext
        self.ext_q4 = get_decode_ext()
        from welq.quant.moe_quant import deterministic_signs
        from welq.codebooks.col256 import make_emit
        self.signs = {n: deterministic_signs(n, device=dev).contiguous()
                      for n in (512, 1024, 2048, 4096, 8192)}
        _, l7 = make_emit(4, 10, 128)
        self.lut7 = torch.from_numpy(np.ascontiguousarray(l7).astype(np.float32).copy()).to(dev)
        _, l10 = make_emit(8, 8, 1024)
        self.lut10 = torch.from_numpy(np.ascontiguousarray(l10).astype(np.float32).copy()).to(dev)
        # text RoPE (partial 0.25, theta 1e7): inv_freq length 32
        dim = 64
        inv = 1.0 / (1e7 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.inv_freq = inv.contiguous().to(dev)
        pos = torch.arange(self.max_ctx + 8, dtype=torch.float32)
        ang = pos[:, None] * inv[None, :]
        self.cos_tab = torch.cos(ang).contiguous().to(dev)
        self.sin_tab = torch.sin(ang).contiguous().to(dev)
        self._rope_is_mm = False
        # non-layer weights
        from safetensors.torch import load_file
        _emb = load_file(str(self.ckpt_dir / 'embed_tokens.safetensors'))['embed_tokens.weight']
        _emb = _emb.to(dtype=torch.bfloat16).contiguous()
        self._embed_cpu_t = _emb
        self.embed_u16 = _emb.view(torch.int16).numpy().view(np.uint16)
        self.embed = None
        self.embed_bytes = int(_emb.numel() * 2)
        self._emb1_pin = torch.empty(2048, dtype=torch.float32)
        self._emb1_np = self._emb1_pin.numpy()
        self.emb1 = torch.zeros(2048, dtype=torch.float32, device=dev)
        self._emb_m_pin = torch.empty((8, 2048), dtype=torch.float32)
        self._emb_m_np = self._emb_m_pin.numpy()
        self.mr_emb = torch.zeros((8, 2048), dtype=torch.float32, device=dev)
        self._mtp_emb_pin = torch.empty(2048, dtype=torch.float32)
        self._mtp_emb_np = self._mtp_emb_pin.numpy()
        self.mtp_emb_in = torch.zeros(2048, dtype=torch.float32, device=dev)
        self.final_norm_w = load_file(str(self.ckpt_dir / 'final.safetensors'))['norm.weight']
        self.final_norm_w = self.final_norm_w.to(device=dev, dtype=torch.bfloat16).contiguous()
        lm = load_file(str(self.ckpt_dir / 'lm_head.safetensors'))
        self.lm_q = lm['lm_head.weight'].to(device=dev, dtype=torch.int8).contiguous()
        self.lm_s = lm['lm_head.scales'].to(device=dev, dtype=torch.float16).contiguous()
        del lm
        self.V = int(self.lm_q.shape[0])
        # layers
        self.layers = []
        for L in range(N_LAYERS):
            self.layers.append(self._load_layer(self.ckpt_dir / f'layer_{L:02d}.safetensors', L))
            if self.verbose and (L % 8 == 7 or L == N_LAYERS - 1):
                print(f'[sage] loaded L{L} wall {time.time()-self.t0:.1f}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)
        self.mtp = None
        if load_mtp and (self.ckpt_dir / 'mtp.safetensors').exists():
            self.mtp = self._load_mtp(self.ckpt_dir / 'mtp.safetensors')
        self.vision = None
        self.vision_path = Path(vision_path) if vision_path else (self.ckpt_dir / 'vision.safetensors')
        # scratch buffers (all preallocated; graph-capture safe)
        f = lambda n: torch.empty(int(n), dtype=torch.float32, device=dev)
        i32 = lambda n: torch.empty(int(n), dtype=torch.int32, device=dev)
        self._emb8 = f(8192)
        self.h_alias_ref = None
        self.hn = f(2048); self.hn2 = f(2048)
        self.qkv = f(8192); self.z = f(4096); self.ba = f(64); self.qkv_conv = f(8192)
        self.gdn_out = f(4096); self.attn_out = f(2048); self.sub_out = f(2048)
        self.qproj = f(8192); self.kproj = f(512); self.vproj = f(512)
        self.qbuf = f(4096); self.gatebuf = f(4096); self.kbuf = f(512); self.vbuf = f(512)
        self.attn_part = f(16 * 32 * 256); self.attn_pm = f(16 * 32); self.attn_pl = f(16 * 32)
        self.gated = f(4096)
        self.y_gate = f(512); self.y_up = f(512); self.shared_act = f(512); self.shared_down = f(2048)
        self.router_out = f(264)
        self.top8_ids = i32(8); self.top8_w = f(8)
        self.y_gu = f(8 * 1024); self.y_gu_part = f(2 * 8 * 1024)
        self.xr_down = f(8 * 512); self.y_part = f(8 * 2048); self.mlp_out = f(2048)
        self.xrot_gateup = f(2048)
        self.logits = f(self.V)
        self.argmax_pv = f(64); self.argmax_pi = i32(64); self.argmax_out = torch.zeros(1, dtype=torch.int32, device=dev)
        self.hnorm = f(2048)
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self.mtp_pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self.input_tok = torch.zeros(1, dtype=torch.int32, device=dev)
        self._tok_pin = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self._mr_pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self.mr_tok_dev = torch.zeros(8, dtype=torch.int32, device=dev)
        # MR verify buffers (fixed max 8 draft rows)
        self.max_mr = 8
        self.mr_h = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_hn = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_hn2 = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_hnorm = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_gdn = torch.empty((8, 4096), dtype=torch.float32, device=dev)
        self.mr_attn = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_gate = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_up = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_act = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_sdown = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_router = torch.empty((8, 257), dtype=torch.float32, device=dev)
        self.mr_q = torch.empty((8, 8192), dtype=torch.float32, device=dev)
        self.mr_k = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_v = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_gated = torch.empty((8, 4096), dtype=torch.float32, device=dev)
        self.mr_logits = torch.empty((8, self.V), dtype=torch.float32, device=dev)
        # exp168 batched MR verify buffers
        self.mr_qbuf = torch.empty((8, 4096), dtype=torch.float32, device=dev)
        self.mr_gatebuf = torch.empty((8, 4096), dtype=torch.float32, device=dev)
        self.mr_kbuf = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_vbuf = torch.empty((8, 512), dtype=torch.float32, device=dev)
        self.mr_qkvconv = torch.empty((8, 8192), dtype=torch.float32, device=dev)
        self.mr_attn_part = torch.empty((8, 16, 32, 256), dtype=torch.float32, device=dev)
        self.mr_attn_pm = torch.empty((8, 16, 32), dtype=torch.float32, device=dev)
        self.mr_attn_pl = torch.empty((8, 16, 32), dtype=torch.float32, device=dev)
        self.mr_xrot = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self.mr_top8_ids = torch.empty((8, 8), dtype=torch.int32, device=dev)
        self.mr_top8_w = torch.empty((8, 8), dtype=torch.float32, device=dev)
        self.mr_uq_ids = torch.empty(64, dtype=torch.int32, device=dev)
        self.mr_uq_mask = torch.empty(64, dtype=torch.uint8, device=dev)
        self.mr_uq_w = torch.empty((64, 8), dtype=torch.float32, device=dev)
        self.mr_uq_slot = torch.empty((64, 8), dtype=torch.int32, device=dev)
        self.mr_uq_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.mr_y_part = torch.empty((8, 8, 2048), dtype=torch.float32, device=dev)
        self.mr_y_gu = {m: torch.empty((8 * m, m, 1024), dtype=torch.float32, device=dev)
                        for m in range(2, 9)}
        self.mr_xr = {m: torch.empty((8 * m, m, 512), dtype=torch.float32, device=dev)
                      for m in range(2, 9)}
        self._gdn_slots = [lay for lay in self.layers if lay['type'] == 'gdn']
        ng = len(self._gdn_slots)
        self.gdn_rec_qkv = torch.empty((ng, 8, 8192), dtype=torch.float32, device=dev)
        self.gdn_rec_z = torch.empty((ng, 8, 4096), dtype=torch.float32, device=dev)
        self.gdn_rec_ba = torch.empty((ng, 8, 64), dtype=torch.float32, device=dev)
        self.gdn_ssm_backup = [torch.empty_like(lay['ssm_state']) for lay in self._gdn_slots]
        self.gdn_conv_backup = [torch.empty_like(lay['conv_state']) for lay in self._gdn_slots]
        def _ptrs(tensors):
            return torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64,
                                device=dev).contiguous()
        pairs = []
        for slot, lay in enumerate(self._gdn_slots):
            pairs.append((lay['ssm_state'], self.gdn_ssm_backup[slot]))
            pairs.append((lay['conv_state'], self.gdn_conv_backup[slot]))
        self.rb_live_ptrs = _ptrs([a for a, b in pairs])
        self.rb_bak_ptrs = _ptrs([b for a, b in pairs])
        self.rb_sizes = torch.tensor([a.numel() * a.element_size() for a, b in pairs],
                                     dtype=torch.int64, device=dev).contiguous()
        self.rb_conv_w_ptrs = _ptrs([lay['conv_w'] for lay in self._gdn_slots])
        self.rb_conv_state_ptrs = _ptrs([lay['conv_state'] for lay in self._gdn_slots])
        self.rb_ssm_state_ptrs = _ptrs([lay['ssm_state'] for lay in self._gdn_slots])
        self.rb_alog_ptrs = _ptrs([lay['A_log'] for lay in self._gdn_slots])
        self.rb_dtb_ptrs = _ptrs([lay['dt_bias'] for lay in self._gdn_slots])
        self.rb_normw_ptrs = _ptrs([lay['norm_w'] for lay in self._gdn_slots])
        if self.mtp is not None:
            self.mtp_tok = torch.zeros(1, dtype=torch.int32, device=dev)
            self._mtp_tok_pin = torch.zeros(1, dtype=torch.int32, pin_memory=True)
            self.mtp_emb8 = f(8192)
            self.mtp_enorm = f(2048); self.mtp_hnorm = f(2048)
            self.mtp_cat = f(4096); self.mtp_x = f(2048); self.mtp_h = f(2048)
            self.mtp_logits = f(self.V)
            self.mtp_hin = f(2048)
            self.mtp_qlogits = torch.empty((8, self.V), dtype=torch.float32, device=dev)
            self.mtp_argmax = torch.zeros(1, dtype=torch.int32, device=dev)
            self.mtp_argmax_pv = f(64); self.mtp_argmax_pi = i32(64)
        self.last_hnorm_spec = f(2048)
        self.graph = None
        self._captured = False
        self._verify_graphs = {}
        self.mtp_graph = None
        self.sampler = None
        self.mtp_kv_len = 0
        self.load_s = round(time.time() - self.t0, 2)
        self.reset_state()
        if self.verbose:
            print(f'[sage] ready {self.load_s}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)

    def _side_stream(self):
        if getattr(self, '_warm_stream', None) is None:
            self._warm_stream = torch.cuda.Stream()
        return self._warm_stream

    # ---------------- host embedding gather ----------------
    def _gather_embed_np(self, tokens):
        rows = self.embed_u16[np.asarray(tokens, dtype=np.int64)]
        return (np.ascontiguousarray(rows).astype(np.uint32) << 16).view(np.float32)

    def set_emb1(self, token_id):
        row = self.embed_u16[int(token_id)]
        self._emb1_np[:] = (row.astype(np.uint32) << 16).view(np.float32)
        self.emb1.copy_(self._emb1_pin, non_blocking=True)

    def set_mr_emb(self, tokens):
        M = len(tokens)
        self._emb_m_np[:M] = self._gather_embed_np(tokens)
        self.mr_emb[:M].copy_(self._emb_m_pin[:M], non_blocking=True)

    def set_mtp_emb(self, token_id):
        row = self.embed_u16[int(token_id)]
        self._mtp_emb_np[:] = (row.astype(np.uint32) << 16).view(np.float32)
        self.mtp_emb_in.copy_(self._mtp_emb_pin, non_blocking=True)

    # ---------------- loading ----------------
    def _load_layer(self, path, L):
        from safetensors import safe_open
        dev = self.device
        with safe_open(str(path), framework='pt', device='cpu') as fh:
            md = dict(fh.metadata() or {})
            info = json.loads(md['info'])
            lay = dict(L=L, type=('gdn' if info.get('type') == 'linear_attention' or
                                  (info.get('type') != 'full_attention' and 'linear_attn.in_proj_qkv.weight' in info['dense'])
                                  else 'full'))
            dense = {}
            for rel, de in info['dense'].items():
                q = fh.get_tensor(de['q']).to(device=dev, dtype=torch.int8).contiguous()
                s = fh.get_tensor(de['scale']).to(device=dev, dtype=torch.float16).contiguous()
                dense[rel] = (q, s)
            raw = {}
            for r in info['raw']:
                t = fh.get_tensor(r['key'])
                raw[r['rel']] = t.to(device=dev, dtype=torch.bfloat16).contiguous() if t.dtype.is_floating_point else t.to(device=dev).contiguous()
            biggest = self._pack_experts(fh, info)
        lay['dense'] = dense
        lay['raw'] = raw
        lay['norm_in'] = raw['input_layernorm.weight']
        lay['norm_post'] = raw['post_attention_layernorm.weight']
        lay['router_w'] = torch.cat((raw['mlp.gate.weight'], raw['mlp.shared_expert_gate.weight']), 0).contiguous()
        lay['sg_q'], lay['sg_s'] = dense['mlp.shared_expert.gate_proj.weight']
        lay['su_q'], lay['su_s'] = dense['mlp.shared_expert.up_proj.weight']
        lay['sd_q'], lay['sd_s'] = dense['mlp.shared_expert.down_proj.weight']
        lay['experts'] = biggest
        if lay['type'] == 'gdn':
            lay['qkv_q'], lay['qkv_s'] = dense['linear_attn.in_proj_qkv.weight']
            lay['z_q'], lay['z_s'] = dense['linear_attn.in_proj_z.weight']
            lay['o_q'], lay['o_s'] = dense['linear_attn.out_proj.weight']
            lay['conv_w'] = raw['linear_attn.conv1d.weight'].reshape(8192, 4).contiguous()
            lay['A_log'] = raw['linear_attn.A_log'].contiguous()
            lay['dt_bias'] = raw['linear_attn.dt_bias'].contiguous()
            lay['norm_w'] = raw['linear_attn.norm.weight'].contiguous()
            lay['ba_w'] = torch.cat((raw['linear_attn.in_proj_b.weight'],
                                     raw['linear_attn.in_proj_a.weight']), 0).contiguous()
            lay['ssm_state'] = torch.zeros((32, 128, 128), dtype=torch.float32, device=dev)
            lay['conv_state'] = torch.zeros((3, 8192), dtype=torch.float32, device=dev)
        else:
            lay['q_q'], lay['q_s'] = dense['self_attn.q_proj.weight']
            lay['k_q'], lay['k_s'] = dense['self_attn.k_proj.weight']
            lay['v_q'], lay['v_s'] = dense['self_attn.v_proj.weight']
            lay['o_q'], lay['o_s'] = dense['self_attn.o_proj.weight']
            lay['q_norm_w'] = raw['self_attn.q_norm.weight'].contiguous()
            lay['k_norm_w'] = raw['self_attn.k_norm.weight'].contiguous()
            self._alloc_kv(lay, self.kv_mode, self.max_ctx)
        # drop unused raw refs/keys to save host/gpu duplicates
        lay.pop('raw', None)
        return lay

    def _pack_experts(self, fh, info):
        dev = self.device
        out = {}
        for direction, su_len, sv_len in (('gateup', 1024, 2048), ('down', 2048, 512)):
            rate_of = torch.full((256,), -1, dtype=torch.int8)
            offs = [0] * 256
            parts = []
            su_flat = torch.zeros((256, su_len), dtype=torch.float32)
            sv_flat = torch.zeros((256, sv_len), dtype=torch.float32)
            cur = 0
            tb_mode = 2
            for rs in sorted(info['experts'][direction].keys(), key=lambda s: float(s)):
                g = info['experts'][direction][rs]
                rate = float(rs)
                ri = RATE_INDEX[rate]
                ids = [int(x) for x in g['expert_ids']]
                f = g['fields']
                pk = fh.get_tensor(f['packed'])
                E = len(ids)
                k = int(g['k'])
                M, N = int(g['M']), int(g['N'])
                ntr, nc = EXPECTED_PACK[direction][k]
                exp_shape = (E, ntr, nc, 32, k)
                assert tuple(pk.shape) == exp_shape, (direction, rs, tuple(pk.shape), exp_shape)
                pk = pk.reshape(E, -1)
                su = fh.get_tensor(f['su']).float()
                sv = fh.get_tensor(f['sv']).float()
                de = fh.get_tensor(f['Delta']).float().reshape(-1)
                assert su.shape == (E, su_len) and sv.shape == (E, sv_len) and de.shape == (E,)
                su = su * de[:, None]
                for i, eid in enumerate(ids):
                    arr = pk[i].reshape(-1).view(torch.int32).contiguous()
                    rate_of[eid] = ri
                    offs[eid] = cur
                    parts.append(arr)
                    cur += arr.numel()
                ids_t = torch.tensor(ids, dtype=torch.long)
                su_flat[ids_t] = su
                sv_flat[ids_t] = sv
                tb_mode = int(g.get('tb_mode', 2))
            assert bool((rate_of >= 0).all()), (direction, 'missing experts')
            flat = torch.cat(parts).contiguous().to(dev)
            out[direction] = dict(
                packed=flat,
                off=torch.tensor(offs, dtype=torch.int32, device=dev).contiguous(),
                su=su_flat.to(dev).contiguous(),
                sv=sv_flat.to(dev).contiguous(),
                rate_of=rate_of.to(dev).contiguous(),
                tb_mode=int(tb_mode),
            )
        return dict(gu=out['gateup'], dn=out['down'], tb_mode=out['gateup']['tb_mode'])

    def _alloc_kv(self, lay, kv_mode, max_ctx):
        dev = self.device
        if kv_mode == 0:
            lay['kcache'] = torch.zeros((2, max_ctx, 256), dtype=torch.float32, device=dev)
            lay['vcache'] = torch.zeros((2, max_ctx, 256), dtype=torch.float32, device=dev)
            lay['kscale'] = None; lay['vscale'] = None
        else:
            lay['kcache'] = torch.zeros((2, max_ctx, 128), dtype=torch.uint8, device=dev)
            lay['vcache'] = torch.zeros((2, max_ctx, 128), dtype=torch.uint8, device=dev)
            lay['kscale'] = torch.zeros((2, max_ctx), dtype=torch.float32, device=dev)
            lay['vscale'] = torch.zeros((2, max_ctx), dtype=torch.float32, device=dev)
        lay['kv_mode'] = int(kv_mode)
        lay['kv_max'] = int(max_ctx)

    def _load_mtp(self, path):
        from safetensors import safe_open
        dev = self.device
        with safe_open(str(path), framework='pt', device='cpu') as fh:
            md = dict(fh.metadata() or {})
            info = json.loads(md['info'])
            dense = {}
            for rel, de in info['dense'].items():
                q = fh.get_tensor(de['q']).to(device=dev, dtype=torch.int8).contiguous()
                s = fh.get_tensor(de['scale']).to(device=dev, dtype=torch.float16).contiguous()
                dense[rel] = (q, s)
            raw = {}
            for r in info['raw']:
                t = fh.get_tensor(r['key'])
                raw[r['rel']] = t.to(device=dev, dtype=torch.bfloat16).contiguous()
            experts = self._pack_experts(fh, info)
        lay = dict(L=-1, type='full', is_mtp=True, dense=dense, raw={}, experts=experts)
        lay['norm_in'] = raw['input_layernorm.weight']
        lay['norm_post'] = raw['post_attention_layernorm.weight']
        lay['router_w'] = torch.cat((raw['mlp.gate.weight'], raw['mlp.shared_expert_gate.weight']), 0).contiguous()
        lay['sg_q'], lay['sg_s'] = dense['mlp.shared_expert.gate_proj.weight']
        lay['su_q'], lay['su_s'] = dense['mlp.shared_expert.up_proj.weight']
        lay['sd_q'], lay['sd_s'] = dense['mlp.shared_expert.down_proj.weight']
        lay['q_q'], lay['q_s'] = dense['self_attn.q_proj.weight']
        lay['k_q'], lay['k_s'] = dense['self_attn.k_proj.weight']
        lay['v_q'], lay['v_s'] = dense['self_attn.v_proj.weight']
        lay['o_q'], lay['o_s'] = dense['self_attn.o_proj.weight']
        lay['q_norm_w'] = raw['self_attn.q_norm.weight'].contiguous()
        lay['k_norm_w'] = raw['self_attn.k_norm.weight'].contiguous()
        self._alloc_kv(lay, 3, self.max_ctx)
        lay['fc_q'], lay['fc_s'] = dense['fc.weight']
        lay['pre_emb'] = raw['pre_fc_norm_embedding.weight'].contiguous()
        lay['pre_hid'] = raw['pre_fc_norm_hidden.weight'].contiguous()
        lay['norm_final'] = raw['norm.weight'].contiguous()
        return lay

    # ---------------- multimodal rope / vision ----------------
    def restore_text_rope(self):
        if not getattr(self, '_rope_is_mm', False):
            return
        max_n = self.max_ctx + 8
        pos = torch.arange(max_n, dtype=torch.float32, device=self.device)
        ang = pos[:, None] * self.inv_freq[None, :]
        self.cos_tab[:max_n].copy_(torch.cos(ang))
        self.sin_tab[:max_n].copy_(torch.sin(ang))
        self._rope_is_mm = False

    @torch.no_grad()
    def set_multimodal_rope(self, position_ids, rope_deltas):
        from welq.engine.sage_vision import recompose_rope_rows
        L = int(position_ids.shape[1])
        cos, sin = recompose_rope_rows(position_ids, self.inv_freq,
                                        mrope_section=(11, 11, 10))
        self.cos_tab[:L].copy_(cos.to(self.device))
        self.sin_tab[:L].copy_(sin.to(self.device))
        max_n = self.max_ctx + 8
        if L < max_n:
            t = torch.arange(L, max_n, dtype=torch.float32, device=self.device)
            actual = t + float(rope_deltas)
            ang = actual[:, None] * self.inv_freq[None, :]
            self.cos_tab[L:max_n].copy_(torch.cos(ang))
            self.sin_tab[L:max_n].copy_(torch.sin(ang))
        self._rope_is_mm = True

    def load_vision(self, vision_path=None):
        if getattr(self, 'vision', None) is not None:
            return self.vision
        from welq.engine.sage_vision import ElasticSageVision
        p = Path(vision_path) if vision_path else self.vision_path
        self.vision = ElasticSageVision(p, config_path=self.ckpt_dir / 'config.json',
                                        device=self.device)
        return self.vision

    @torch.no_grad()
    def build_multimodal_embeds(self, ids, image_feats):
        dev = self.device
        ids_list = [int(x) for x in ids]
        np_emb = self._gather_embed_np(ids_list)
        emb = torch.from_numpy(np_emb.copy()).to(dev, dtype=torch.float32)
        feat = torch.cat([f.to(dev, dtype=torch.float32) for f in image_feats], 0)
        mask = torch.tensor([x == 248056 for x in ids_list], dtype=torch.bool, device=dev)
        n = int(mask.sum().item())
        if n != feat.shape[0]:
            raise ValueError(f'image token count {n} != vision features {feat.shape[0]}')
        emb[mask] = feat
        return emb.contiguous()

    # ---------------- state ----------------
    def reset_state(self):
        for lay in self.layers:
            if lay['type'] == 'gdn':
                lay['ssm_state'].zero_(); lay['conv_state'].zero_()
            else:
                lay['kcache'].zero_(); lay['vcache'].zero_()
                if lay.get('kscale') is not None:
                    lay['kscale'].zero_(); lay['vscale'].zero_()
        if self.mtp is not None:
            lay = self.mtp
            lay['kcache'].zero_(); lay['vcache'].zero_()
            lay['kscale'].zero_(); lay['vscale'].zero_()
            self.mtp_pos.zero_()
        self.mtp_kv_len = 0
        self.pos.zero_()
        self.argmax_out.zero_()
        self.argmax_pv.zero_()
        self.argmax_pi.zero_()
        self.input_tok.zero_()
        self.logits.zero_()

    # ---------------- low-level layer ops ----------------
    def _mlp_ops(self, lay, hn, h):
        ex = self.ext_q4; sge = self.ext; sg = self.signs
        self.ext_q4.gemv_int8(hn, lay['sg_q'], lay['sg_s'], self.y_gate, 512, 2048)
        self.ext_q4.gemv_int8(hn, lay['su_q'], lay['su_s'], self.y_up, 512, 2048)
        sge.shared_act(self.y_gate, self.y_up, self.shared_act, 512)
        self.ext_q4.gemv_int8(self.shared_act, lay['sd_q'], lay['sd_s'], self.shared_down, 2048, 512)
        self.ext_q4.gemv_bf16(hn, lay['router_w'], self.router_out, 257, 2048, 0, 0)
        self.ext_q4.prewht(hn, sg[2048], self.xrot_gateup, 2048, 2048)
        E = lay['experts']; gu = E['gu']; dn = E['dn']; tb = E['tb_mode']
        self.ext_q4.moe_gateup_split(gu['packed'], gu['off'], gu['sv'], self.xrot_gateup,
                                     self.router_out, self.top8_ids, self.top8_w, gu['rate_of'],
                                     self.y_gu_part, self.lut7, self.lut10, tb)
        self.ext_q4.moe_gateup_epi_prep(self.y_gu_part, gu['su'], dn['sv'], sg[1024], sg[512],
                                        self.top8_ids, self.y_gu, self.xr_down)
        self.ext_q4.moe_down_fast(dn['packed'], dn['off'], dn['su'], sg[2048], self.xr_down,
                                  self.top8_ids, self.top8_w, dn['rate_of'], self.y_part,
                                  self.lut7, self.lut10, tb)
        self.ext_q4.moe_reduce_combine(self.y_part, self.shared_down, self.router_out[256:257], self.mlp_out)
        sge.add_inplace(h, self.mlp_out, 2048)

    def _attn_full_ops(self, lay, hn, h, pos_t, hnorm_out_buf=None):
        ex = self.ext_q4; sge = self.ext
        ex.gemv_int8(hn, lay['q_q'], lay['q_s'], self.qproj, 8192, 2048)
        ex.gemv_int8(hn, lay['k_q'], lay['k_s'], self.kproj, 512, 2048)
        ex.gemv_int8(hn, lay['v_q'], lay['v_s'], self.vproj, 512, 2048)
        sge.attn_prep_q(self.qproj, lay['q_norm_w'], self.cos_tab, self.sin_tab, pos_t,
                        self.qbuf, self.gatebuf, self.eps)
        sge.attn_prep_kv(self.kproj, self.vproj, lay['k_norm_w'], self.cos_tab, self.sin_tab,
                         pos_t, self.kbuf, self.vbuf, self.eps)
        if int(lay['kv_mode']) == 0:
            sge.kv_store_fp32(self.kbuf, self.vbuf, lay['kcache'], lay['vcache'], pos_t, lay['kv_max'])
            sge.attn_fp32(self.qbuf, lay['kcache'], lay['vcache'], self.attn_part,
                          self.attn_pm, self.attn_pl, pos_t, lay['kv_max'])
            sge.attn_combine16(self.attn_part, self.attn_pm, self.attn_pl, self.gatebuf, self.gated)
        else:
            sge.kv_store_int4(self.kbuf, self.vbuf, lay['kcache'], lay['vcache'],
                              lay['kscale'], lay['vscale'], pos_t, lay['kv_max'])
            sge.attn_int4(self.qbuf, lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                          self.attn_part, self.attn_pm, self.attn_pl, pos_t, lay['kv_max'])
            sge.attn_combine32(self.attn_part, self.attn_pm, self.attn_pl, self.gatebuf, self.gated)
        ex.gemv_int8(self.gated, lay['o_q'], lay['o_s'], self.sub_out, 2048, 4096)
        sge.add_inplace(h, self.sub_out, 2048)

    def _run_layer(self, lay, h, pos_t):
        ex = self.ext_q4; sge = self.ext
        ex.rmsnorm(h, lay['norm_in'], self.hn, 2048, 1, 0, self.eps)
        if lay['type'] == 'gdn':
            ex.gemv_int8(self.hn, lay['qkv_q'], lay['qkv_s'], self.qkv, 8192, 2048)
            ex.gemv_int8(self.hn, lay['z_q'], lay['z_s'], self.z, 4096, 2048)
            ex.gemv_bf16(self.hn, lay['ba_w'], self.ba, 64, 2048, 0, 0)
            ex.gdn_conv(self.qkv, lay['conv_w'], lay['conv_state'], self.qkv_conv, 8192)
            sge.gdn_recurrent(self.qkv_conv, self.z, self.ba[:32], self.ba[32:],
                              lay['A_log'], lay['dt_bias'], lay['norm_w'], lay['ssm_state'],
                              self.gdn_out, self.eps)
            ex.gemv_int8(self.gdn_out, lay['o_q'], lay['o_s'], self.sub_out, 2048, 4096)
            sge.add_inplace(h, self.sub_out, 2048)
        else:
            self._attn_full_ops(lay, self.hn, h, pos_t)
        ex.rmsnorm(h, lay['norm_post'], self.hn2, 2048, 1, 0, self.eps)
        self._mlp_ops(lay, self.hn2, h)

    def _forward_ops(self, skip_lm=False):
        ex = self.ext_q4; sge = self.ext
        sge.copy_f32(self.emb1, self._emb8, 2048)
        h = self._emb8[:2048]
        for lay in self.layers:
            self._run_layer(lay, h, self.pos)
        if not skip_lm:
            ex.rmsnorm(h, self.final_norm_w, self.hnorm, 2048, 1, 0, self.eps)
            ex.gemv_int8(self.hnorm, self.lm_q, self.lm_s, self.logits, self.V, 2048)
            ex.argmax(self.logits, self.V, self.argmax_out, self.argmax_pv, self.argmax_pi)
        sge.step_end(self.pos, 1)

    # ---------------- K=0 API ----------------
    def pre_step(self, token_id):
        self.set_emb1(int(token_id))

    def capture_graph(self):
        if self._captured:
            return self.graph
        self.reset_state()
        s = self._side_stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._forward_ops()
        torch.cuda.current_stream().wait_stream(s)
        self.reset_state()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_ops()
        self.reset_state()
        self.graph = g
        self._captured = True
        return g

    def run_token(self, token_id, use_graph=True, sync=True):
        self.pre_step(token_id)
        if use_graph:
            if self.graph is None:
                self.capture_graph()
            self.graph.replay()
        else:
            self._forward_ops()
        if sync:
            torch.cuda.synchronize()
        return self

    def get_argmax(self):
        return int(self.argmax_out.item())

    def get_logits(self):
        return self.logits

    def reset_timing(self):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    def memory(self):
        return dict(alloc_gib=torch.cuda.memory_allocated() / 2**30,
                    reserved_gib=torch.cuda.memory_reserved() / 2**30,
                    peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                    peak_res_gib=torch.cuda.max_memory_reserved() / 2**30)

    @torch.no_grad()
    def prefill_chunked(self, token_ids, chunk_size=128, mtp_prefill=False):
        ids = [int(t) for t in token_ids]
        if not ids:
            return self
        self.restore_text_rope()
        self.reset_state()
        if not self._captured:
            self.capture_graph()
        do_mtp = bool(mtp_prefill and self.mtp is not None)
        L = len(ids)
        base = 0; n = L; step = min(int(chunk_size), self.max_mr)
        step = max(2, min(step, 8))
        while base < n:
            chunk = ids[base:base + step]
            m = len(chunk)
            last = (base + m) >= n
            if m == 1:
                self.pre_step(chunk[0])
                self._forward_ops()
                hrows = [self.hnorm]
            else:
                res = self.forward_batch(chunk, backup=False, base=base,
                                         lm_heads=('last' if last else 'none'), update_pos=True,
                                         capture_all_hnorm=do_mtp)
                hrows = res.get('all_hnorm') if do_mtp else None
            if do_mtp:
                hi = min(m, max(0, (L - 1) - base))
                for j in range(hi):
                    self._mtp_prefill_one(hrows[j:j + 1], ids[base + j + 1], base + j)
            base += m
        if do_mtp:
            self.mtp_kv_len = max(0, L - 1)
        torch.cuda.synchronize()
        return self


    # ---------------- native MTP draft layer ----------------
    def mtp_reset_local(self):
        if self.mtp is not None and int(getattr(self, 'mtp_kv_len', 0)) > 0:
            base = int(self.pos.item())
            self.mtp_pos.fill_(max(0, base - 1))
        else:
            self.mtp_pos.zero_()
        return self

    @torch.no_grad()
    def _mtp_prefill_one(self, hidden_row, token_next, pos_i):
        lay = self.mtp
        ex = self.ext_q4
        self.set_mtp_emb(int(token_next))
        ex.rmsnorm(self.mtp_emb_in, lay['pre_emb'], self.mtp_enorm, 2048, 1, 0, self.eps)
        ex.rmsnorm(hidden_row, lay['pre_hid'], self.mtp_hnorm, 2048, 1, 0, self.eps)
        self.mtp_cat[:2048].copy_(self.mtp_enorm)
        self.mtp_cat[2048:].copy_(self.mtp_hnorm)
        ex.gemv_int8(self.mtp_cat, lay['fc_q'], lay['fc_s'], self.mtp_x, 2048, 4096)
        self.mtp_pos.fill_(int(pos_i))
        self._run_layer(lay, self.mtp_x, self.mtp_pos)

    def _mtp_core(self, target_hidden, logits_mask=None, logits_out=None, do_argmax=True):
        assert self.mtp is not None
        lay = self.mtp
        ex = self.ext_q4
        ex.rmsnorm(self.mtp_emb_in, lay['pre_emb'], self.mtp_enorm, 2048, 1, 0, self.eps)
        ex.rmsnorm(target_hidden, lay['pre_hid'], self.mtp_hnorm, 2048, 1, 0, self.eps)
        self.mtp_cat[:2048].copy_(self.mtp_enorm)
        self.mtp_cat[2048:].copy_(self.mtp_hnorm)
        ex.gemv_int8(self.mtp_cat, lay['fc_q'], lay['fc_s'], self.mtp_x, 2048, 4096)
        self._run_layer(lay, self.mtp_x, self.mtp_pos)
        ex.rmsnorm(self.mtp_x, lay['norm_final'], self.mtp_h, 2048, 1, 0, self.eps)
        self.ext.step_end(self.mtp_pos, 1)
        lg = self.mtp_logits if logits_out is None else logits_out
        ex.gemv_int8(self.mtp_h, self.lm_q, self.lm_s, lg, self.V, 2048)
        if logits_mask is not None:
            lg.masked_fill_(~logits_mask, float('-inf'))
        if do_argmax:
            ex.argmax(lg, self.V, self.mtp_argmax, self.mtp_argmax_pv, self.mtp_argmax_pi)
        return self.mtp_h

    @torch.no_grad()
    def mtp_step(self, input_token, target_hidden, return_device_token=False, logits_mask=None,
                 logits_out=None, do_argmax=True):
        assert self.mtp is not None
        if isinstance(input_token, torch.Tensor):
            self.set_mtp_emb(int(input_token.reshape(-1)[0].item()))
        else:
            self.set_mtp_emb(int(input_token))
        self._mtp_core(target_hidden, logits_mask=logits_mask, logits_out=logits_out,
                       do_argmax=do_argmax)
        if return_device_token:
            return self.mtp_h, self.mtp_argmax
        if not do_argmax:
            return self.mtp_h, None
        return self.mtp_h, int(self.mtp_argmax.item())

    @torch.no_grad()
    def capture_mtp_graph(self):
        assert self.mtp is not None
        self.mtp_reset_local()
        self.mtp_hin.zero_()
        self.mtp_tok.zero_()
        s = self._side_stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._mtp_core(self.mtp_hin, logits_mask=None, logits_out=self.mtp_logits,
                           do_argmax=True)
        torch.cuda.current_stream().wait_stream(s)
        self.mtp_reset_local()
        self.mtp_hin.zero_()
        self.mtp_tok.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._mtp_core(self.mtp_hin, logits_mask=None, logits_out=self.mtp_logits,
                           do_argmax=True)
        self.mtp_reset_local()
        self.mtp_graph = g
        return g

    # ---------------- MR verify (speculative target forward) ----------------
    def _snapshot_kv_rows(self, base, M):
        saved = []
        lo = int(base); hi = min(int(base) + int(M), int(self.max_ctx))
        if lo >= hi:
            return saved
        sl = slice(lo, hi)
        for lay in self.layers:
            if lay['type'] != 'full':
                continue
            saved.append((lay, lay['kcache'][:, sl].clone(), lay['vcache'][:, sl].clone()))
            if lay.get('kscale') is not None:
                saved.append((lay, lay['kscale'][:, sl].clone(), lay['vscale'][:, sl].clone(), True))
        return saved

    def _restore_kv_rows(self, saved, base):
        lo = int(base)
        for item in saved:
            lay = item[0]
            hi = lo + int(item[1].shape[1])
            sl = slice(lo, hi)
            if len(item) == 3:
                lay['kcache'][:, sl].copy_(item[1])
                lay['vcache'][:, sl].copy_(item[2])
            else:
                lay['kscale'][:, sl].copy_(item[1])
                lay['vscale'][:, sl].copy_(item[2])

    def _forward_batch_ops(self, M, lm_heads='all', embed_from_tok=True, backup=True,
                           capture_all_hnorm=False):
        ex = self.ext_q4; sge = self.ext; sg = self.signs
        if backup:
            ex.vbackup_copy(self.rb_live_ptrs, self.rb_bak_ptrs, self.rb_sizes)
        if embed_from_tok:
            sge.copy_f32(self.mr_emb, self.mr_h, M * 2048)
        gslot = 0
        for lay in self.layers:
            ex.rmsnorm(self.mr_h, lay['norm_in'], self.mr_hn, 2048, M, 1, self.eps)
            if lay['type'] == 'gdn':
                rec_q = self.gdn_rec_qkv[gslot, :M]
                rec_z = self.gdn_rec_z[gslot, :M]
                rec_ba = self.gdn_rec_ba[gslot, :M]
                ex.gemv_int8_mr(self.mr_hn, lay['qkv_q'], lay['qkv_s'], rec_q, 8192, 2048, M)
                ex.gemv_int8_mr(self.mr_hn, lay['z_q'], lay['z_s'], rec_z, 4096, 2048, M)
                ex.gemv_bf16_mr(self.mr_hn, lay['ba_w'], rec_ba, 64, 2048, M)
                sge.gdn_conv_mr(rec_q, lay['conv_w'], lay['conv_state'],
                                self.mr_qkvconv, 8192, M)
                sge.gdn_recurrent_mr(self.mr_qkvconv, rec_z, rec_ba,
                                     lay['A_log'], lay['dt_bias'], lay['norm_w'],
                                     lay['ssm_state'], self.mr_gdn, M, self.eps)
                ex.gemv_int8_mr(self.mr_gdn, lay['o_q'], lay['o_s'], self.mr_attn, 2048, 4096, M)
                sge.add_mr(self.mr_h, self.mr_attn, M, 2048)
                gslot += 1
            else:
                ex.gemv_int8_mr(self.mr_hn, lay['q_q'], lay['q_s'], self.mr_q, 8192, 2048, M)
                ex.gemv_int8_mr(self.mr_hn, lay['k_q'], lay['k_s'], self.mr_k, 512, 2048, M)
                ex.gemv_int8_mr(self.mr_hn, lay['v_q'], lay['v_s'], self.mr_v, 512, 2048, M)
                sge.attn_prep_q_mr(self.mr_q, lay['q_norm_w'], self.cos_tab, self.sin_tab,
                                   self._mr_pos, self.mr_qbuf, self.mr_gatebuf, self.eps, M)
                sge.attn_prep_kv_mr(self.mr_k, self.mr_v, lay['k_norm_w'], self.cos_tab,
                                    self.sin_tab, self._mr_pos, self.mr_kbuf, self.mr_vbuf,
                                    self.eps, M)
                if int(lay['kv_mode']) == 0:
                    sge.kv_store_fp32_mr(self.mr_kbuf, self.mr_vbuf, lay['kcache'],
                                         lay['vcache'], self._mr_pos, lay['kv_max'], M)
                    sge.attn_fp32_mr(self.mr_qbuf, lay['kcache'], lay['vcache'],
                                     self.mr_attn_part, self.mr_attn_pm, self.mr_attn_pl,
                                     self._mr_pos, lay['kv_max'], M)
                    sge.attn_combine16_mr(self.mr_attn_part, self.mr_attn_pm, self.mr_attn_pl,
                                          self.mr_gatebuf, self.mr_gated, M)
                else:
                    sge.kv_store_int4_mr(self.mr_kbuf, self.mr_vbuf, lay['kcache'],
                                         lay['vcache'], lay['kscale'], lay['vscale'],
                                         self._mr_pos, lay['kv_max'], M)
                    sge.attn_int4_mr(self.mr_qbuf, lay['kcache'], lay['vcache'],
                                     lay['kscale'], lay['vscale'], self.mr_attn_part,
                                     self.mr_attn_pm, self.mr_attn_pl, self._mr_pos,
                                     lay['kv_max'], M)
                    sge.attn_combine32_mr(self.mr_attn_part, self.mr_attn_pm, self.mr_attn_pl,
                                          self.mr_gatebuf, self.mr_gated, M)
                ex.gemv_int8_mr(self.mr_gated, lay['o_q'], lay['o_s'], self.mr_attn, 2048, 4096, M)
                sge.add_mr(self.mr_h, self.mr_attn, M, 2048)
            ex.rmsnorm(self.mr_h, lay['norm_post'], self.mr_hn2, 2048, M, 1, self.eps)
            ex.gemv_int8_mr(self.mr_hn2, lay['sg_q'], lay['sg_s'], self.mr_gate, 512, 2048, M)
            ex.gemv_int8_mr(self.mr_hn2, lay['su_q'], lay['su_s'], self.mr_up, 512, 2048, M)
            sge.shared_act_mr(self.mr_gate, self.mr_up, self.mr_act, M, 512)
            ex.gemv_int8_mr(self.mr_act, lay['sd_q'], lay['sd_s'], self.mr_sdown, 2048, 512, M)
            ex.gemv_bf16_mr(self.mr_hn2, lay['router_w'], self.mr_router, 257, 2048, M)
            E = lay['experts']; gu = E['gu']; dn = E['dn']
            sge.prewht2048_mr(self.mr_hn2, sg[2048], self.mr_xrot, M)
            ex.router_topk_mr(self.mr_router, self.mr_top8_ids, self.mr_top8_w, M)
            ex.moe_dedup_mr(self.mr_top8_ids, self.mr_top8_w, M, self.mr_uq_ids,
                            self.mr_uq_mask, self.mr_uq_w, self.mr_uq_slot, self.mr_uq_count)
            ygu = self.mr_y_gu[M]; xru = self.mr_xr[M]
            ex.moe_gateup_mr(gu['packed'], gu['off'], gu['su'], gu['sv'], sg[1024],
                             self.mr_xrot, self.mr_uq_ids, self.mr_uq_mask,
                             self.mr_uq_count, gu['rate_of'], ygu, self.lut7, self.lut10, M)
            ex.moe_prep_mr(ygu, dn['sv'], sg[512], self.mr_uq_ids, self.mr_uq_mask,
                           self.mr_uq_count, xru, M)
            ex.moe_down_mr(dn['packed'], dn['off'], dn['su'], sg[2048], xru,
                           self.mr_uq_ids, self.mr_uq_mask, self.mr_uq_w, self.mr_uq_slot,
                           self.mr_uq_count, dn['rate_of'], self.mr_y_part,
                           self.lut7, self.lut10, M)
            sge.moe_combine_mr(self.mr_y_part, self.mr_sdown, self.mr_router, self.mr_h, M)
        if lm_heads == 'all':
            ex.rmsnorm(self.mr_h, self.final_norm_w, self.mr_hnorm, 2048, M, 1, self.eps)
            ex.gemv_int8_mr(self.mr_hnorm, self.lm_q, self.lm_s, self.mr_logits, self.V, 2048, M)
        elif lm_heads == 'last':
            if capture_all_hnorm:
                ex.rmsnorm(self.mr_h, self.final_norm_w, self.mr_hnorm, 2048, M, 1, self.eps)
            ex.rmsnorm(self.mr_h[M - 1:M], self.final_norm_w, self.hnorm, 2048, 1, 1, self.eps)
            ex.gemv_int8(self.hnorm, self.lm_q, self.lm_s, self.logits, self.V, 2048)
            ex.argmax(self.logits, self.V, self.argmax_out, self.argmax_pv, self.argmax_pi)
        elif capture_all_hnorm:
            ex.rmsnorm(self.mr_h, self.final_norm_w, self.mr_hnorm, 2048, M, 1, self.eps)

    @torch.no_grad()
    def ensure_verify_graph(self, M, base):
        if M in self._verify_graphs:
            return self._verify_graphs[M]
        saved = self._snapshot_kv_rows(base, M)
        self.mr_emb.zero_()
        self._mr_pos.fill_(int(base))
        s = self._side_stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._forward_batch_ops(M, lm_heads='all', embed_from_tok=True, backup=True)
        torch.cuda.current_stream().wait_stream(s)
        self.ext_q4.vbackup_copy(self.rb_bak_ptrs, self.rb_live_ptrs, self.rb_sizes)
        self._restore_kv_rows(saved, base)
        self._mr_pos.fill_(int(base))
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_batch_ops(M, lm_heads='all', embed_from_tok=True, backup=True)
        self.ext_q4.vbackup_copy(self.rb_bak_ptrs, self.rb_live_ptrs, self.rb_sizes)
        self._restore_kv_rows(saved, base)
        self._mr_pos.fill_(int(base))
        self._verify_graphs[M] = g
        return g

    @torch.no_grad()
    def forward_batch(self, tokens, backup=True, base=None, lm_heads='all', update_pos=False,
                      embeds=None, use_graph=False, tokens_ready=False, capture_all_hnorm=False):
        toks = [int(t) for t in tokens]
        M = len(toks)
        assert 2 <= M <= self.max_mr, M
        if base is None:
            base = int(self.pos.item())
        if embeds is not None:
            self.mr_h[:M].copy_(embeds[:M])
            embed_from_tok = False
        else:
            embed_from_tok = True
            if not tokens_ready:
                self.set_mr_emb(toks)
        self._mr_pos.fill_(int(base))
        used_graph = False
        if use_graph and embeds is None and lm_heads == 'all' and backup:
            g = self.ensure_verify_graph(M, base)
            self._mr_pos.fill_(int(base))
            if not tokens_ready:
                self.set_mr_emb(toks)
            g.replay()
            used_graph = True
        if not used_graph:
            if embeds is None and not tokens_ready:
                self.set_mr_emb(toks)
            self._forward_batch_ops(M, lm_heads=lm_heads,
                                    embed_from_tok=embed_from_tok, backup=backup,
                                    capture_all_hnorm=capture_all_hnorm)
        out = dict(base=base, M=M, logits=None, hnorm=None)
        if lm_heads == 'all':
            out['logits'] = self.mr_logits[:M]
            out['hnorm'] = self.mr_hnorm[:M]
        if capture_all_hnorm:
            out['all_hnorm'] = self.mr_hnorm[:M]
        if update_pos:
            self.pos.fill_(base + M)
        return out

    @torch.no_grad()
    def rollback(self, base, k, M):
        if k < M:
            self.ext_q4.vbackup_copy(self.rb_bak_ptrs, self.rb_live_ptrs, self.rb_sizes)
            if k > 0:
                self.ext.gdn_conv_rb(self.gdn_rec_qkv, self.rb_conv_w_ptrs,
                                     self.rb_conv_state_ptrs, M, k)
                self.ext.gdn_recurrent_rb(self.gdn_rec_qkv, self.gdn_rec_z, self.gdn_rec_ba,
                                          self.rb_alog_ptrs, self.rb_dtb_ptrs,
                                          self.rb_normw_ptrs, self.rb_ssm_state_ptrs,
                                          M, k, self.eps)
        self.pos.fill_(base + k)
        return self


    def _forward_ops_given_embed(self, emb_vec):
        ex = self.ext_q4; sge = self.ext
        self._emb8[:2048].copy_(emb_vec.reshape(2048))
        h = self._emb8[:2048]
        for lay in self.layers:
            self._run_layer(lay, h, self.pos)
        ex.rmsnorm(h, self.final_norm_w, self.hnorm, 2048, 1, 0, self.eps)
        ex.gemv_int8(self.hnorm, self.lm_q, self.lm_s, self.logits, self.V, 2048)
        ex.argmax(self.logits, self.V, self.argmax_out, self.argmax_pv, self.argmax_pi)
        sge.step_end(self.pos, 1)

    @torch.no_grad()
    def prefill_embeds(self, ids, embeds, chunk_size=8):
        ids = [int(t) for t in ids]
        n = len(ids)
        assert embeds.shape[0] == n
        self.reset_state()
        if not self._captured:
            self.capture_graph()
        base = 0; step = max(2, min(int(chunk_size), 8))
        last_info = None
        while base < n:
            m = min(step, n - base)
            last = (base + m) >= n
            if m == 1:
                self._forward_ops_given_embed(embeds[base:base + 1])
                base += 1
                continue
            chunk_ids = ids[base:base + m]
            chunk_emb = embeds[base:base + m]
            if last:
                res = self.forward_batch(chunk_ids, backup=False, base=base, lm_heads='last',
                                         update_pos=True, embeds=chunk_emb)
            else:
                res = self.forward_batch(chunk_ids, backup=False, base=base, lm_heads='none',
                                         update_pos=True, embeds=chunk_emb)
            base += m
        torch.cuda.synchronize()
        return self
