"""Native WELQ integration of DFlash-2 (Qwen4-35B-A3B-DFlash2-Agent, exp137).

Loads the 395M-parameter BF16 safetensors draft checkpoint with the zero-pickle
safetensors reader, reuses the backbone embedding table and INT6 lm_head, and keeps
the 5-layer GQA context KV cache in BF16 (5,120 bytes/token, 10 MiB at window 2048).

The draft block runs the five decoder layers for an 8-row block in one parallel pass
(anchor token + 7 mask rows), each sublayer wrapped by a two-tap grouped dynamic conv;
the target INT6 lm_head scores the 7 predicted rows and the rank-256 / top-16 candidate
selector walks one conditional path.  Target hidden taps are the outputs of backbone
layers [19,23,27,31,35] collapsed with the following layer's attention HC mix.
"""
from __future__ import annotations
import json, math, os, time
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / 'exp_opt' / 'exp_opt137' / 'work' / 'dflash2'
GROUP = 16
TAP_LAYERS = (19, 23, 27, 31, 35)
EPS = 1e-6


def resolve_dflash2_dir(arg=None, ckpt_dir=None):
    cands = []
    if arg:
        cands.append(Path(arg))
    for k in ('WELQ_DFLASH2_PATH', 'WELQ_DFLASH2_DIR'):
        v = os.environ.get(k)
        if v:
            cands.append(Path(v))
    if ckpt_dir is not None:
        ck = Path(ckpt_dir)
        cands.extend([ck / 'dflash2', ck / 'dflash2_welq'])
    cands.extend([DEFAULT_DIR, ROOT / 'dflash2'])
    for c in cands:
        try:
            if (c / 'config.json').exists() and (c / 'model.safetensors').exists():
                return c.resolve()
        except OSError:
            pass
    raise FileNotFoundError('DFlash-2 directory (config.json + model.safetensors) not found; '
                            'set WELQ_DFLASH2_PATH or pass --dflash2-path')


def _rms(x, w, eps=EPS):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps) * w


class Qwen4DFlash2:
    NEG = -1e30

    def __init__(self, engine, model_dir=None, verbose=False, dtype='bf16', quant='bf16'):
        self.eng = engine
        self.ext = engine.ext
        self.dev = engine.device
        self.verbose = verbose
        self.quant = str(quant).lower() if quant else 'bf16'
        assert self.quant in ('bf16', 'int8'), self.quant
        self.model_dir = resolve_dflash2_dir(model_dir, getattr(engine, 'ckpt_dir', None))
        self.config = json.loads((self.model_dir / 'config.json').read_text())
        dc = self.config['dflash_config']
        self.block = int(dc['block_size'])
        self.mask = int(dc['mask_token_id'])
        self.candidates = int(dc['selector_top_k'])
        self.selector_rank = int(dc['selector_rank'])
        self.target_layers = tuple(int(x) for x in dc['target_layer_ids'])
        assert self.target_layers == TAP_LAYERS, self.target_layers
        self.window = int(self.config['sliding_window'])
        self.heads = int(self.config['num_attention_heads'])
        self.kv_heads = int(self.config['num_key_value_heads'])
        self.head_dim = int(self.config['head_dim'])
        self.theta = float(self.config['rope_theta'])
        self.depth = int(self.config['num_hidden_layers'])
        self.group = int(dc.get('conv_group_size', GROUP))
        self.eps = float(self.config.get('rms_norm_eps', EPS))
        self.draft_len = self.block - 1
        assert self.block == 8 and self.depth == 5 and self.head_dim == 128
        assert self.heads == 16 and self.kv_heads == 2 and self.window == 2048
        assert self.candidates == 16 and self.selector_rank == 256
        dev = self.dev
        self.embed_bf16 = engine.embed.view(torch.bfloat16) if engine.embed.dtype in (torch.int16, torch.uint16) else engine.embed
        assert self.embed_bf16.dtype == torch.bfloat16, self.embed_bf16.dtype
        self._embed_host = (self.embed_bf16.device.type == 'cpu')
        self._ids_embed = (torch.zeros((self.block, 2048), dtype=torch.bfloat16, device=dev)
                           if self._embed_host else None)
        self.V = int(engine.V)
        # load safetensors keys directly (zero pickle)
        from safetensors import safe_open
        t0 = time.perf_counter()
        store = {}
        with safe_open(str(self.model_dir / 'model.safetensors'), framework='pt', device='cpu') as sf:
            for name in sf.keys():
                t = sf.get_tensor(name).to(device=dev, dtype=torch.bfloat16).contiguous()
                store[name] = t
        # small weights kept in FP32 for exact elementwise use
        self.fc = store['fc.weight']
        self.hidden_norm = store['hidden_norm.weight'].float()
        self.final_norm = store['norm.weight'].float()
        self.hidden_proj = store['candidate_selector.hidden_projection.weight'].float()
        self.pred_cb = store['candidate_selector.predecessor_codebook']
        self.succ_cb = store['candidate_selector.successor_codebook']
        self.layers = []
        self.q8 = {}
        def _quant8(w):
            wf = w.float()
            sf = (wf.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0).to(torch.float16)
            q = torch.round(wf / sf.float()).clamp(-127, 127).to(torch.int8).contiguous()
            return q, sf.reshape(-1).contiguous()
        qkeys = ('q_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'attn_kp', 'mlp_kp')
        for i in range(self.depth):
            p = f'layers.{i}.'
            a = p + 'self_attn.'
            lay = dict(
                attn_norm=store[p + 'input_layernorm.weight'].float(),
                mlp_norm=store[p + 'post_attention_layernorm.weight'].float(),
                q_norm=store[a + 'q_norm.weight'].float(),
                k_norm=store[a + 'k_norm.weight'].float(),
                k_proj=store[a + 'k_proj.weight'],
                v_proj=store[a + 'v_proj.weight'],
                attn_base=store[p + 'attention_conv.base_kernel'].float(),
                mlp_base=store[p + 'mlp_conv.base_kernel'].float(),
            )
            for key, nm in (('q_proj', a + 'q_proj.weight'), ('o_proj', a + 'o_proj.weight'),
                            ('gate_proj', p + 'mlp.gate_proj.weight'),
                            ('up_proj', p + 'mlp.up_proj.weight'),
                            ('down_proj', p + 'mlp.down_proj.weight'),
                            ('attn_kp', p + 'attention_conv.kernel_projection.weight'),
                            ('mlp_kp', p + 'mlp_conv.kernel_projection.weight')):
                if self.quant == 'int8':
                    self.q8[(i, key)] = _quant8(store[nm])
                    lay[key] = None
                else:
                    lay[key] = store[nm]
                store.pop(nm, None)
            for nm in (p + 'input_layernorm.weight', p + 'post_attention_layernorm.weight',
                       a + 'q_norm.weight', a + 'k_norm.weight',
                       p + 'attention_conv.base_kernel', p + 'mlp_conv.base_kernel'):
                store.pop(nm, None)
            if self.quant == 'bf16':
                lay['qkv_w'] = torch.cat((lay['q_proj'], lay['k_proj'], lay['v_proj']), dim=0).contiguous()
                lay['gate_up_w'] = torch.cat((lay['gate_proj'], lay['up_proj']), dim=0).contiguous()
                del lay['q_proj']
                del lay['gate_proj']
                del lay['up_proj']
            self.layers.append(lay)
        self.inter = int(self.config['intermediate_size'])
        assert self.inter == 6144
        for nm in ('fc.weight', 'hidden_norm.weight', 'norm.weight',
                   'candidate_selector.hidden_projection.weight',
                   'candidate_selector.predecessor_codebook',
                   'candidate_selector.successor_codebook',
                   'candidate_selector.predecessor_codebook.weight',
                   'candidate_selector.successor_codebook.weight'):
            store.pop(nm, None)
        del store
        torch.cuda.empty_cache()
        self._lin_buf = {}
        self.rates = (self.theta ** (-torch.arange(self.head_dim // 2, device=dev,
                                                   dtype=torch.float32) / (self.head_dim // 2))).contiguous()
        # BF16 context KV caches: 5 layers x (K,V) x 2 kv heads x window x 128 x 2 B = 10 MiB
        self.kcache = [torch.zeros((self.kv_heads, self.window, self.head_dim),
                                   dtype=torch.bfloat16, device=dev) for _ in range(self.depth)]
        self.vcache = [torch.zeros((self.kv_heads, self.window, self.head_dim),
                                   dtype=torch.bfloat16, device=dev) for _ in range(self.depth)]
        self.cache_valid = 0
        self._ctx_mask = torch.full((self.window,), self.NEG, dtype=torch.float32, device=dev)
        self._meta = torch.zeros(2, dtype=torch.int32, device=dev)
        self._arange8 = torch.arange(8, dtype=torch.float32, device=dev)
        self.graph = None
        # scratch for target INT6 lm_head (7 draft rows)
        self._xrot = torch.empty((8, 2048), dtype=torch.float32, device=dev)
        self._logits = torch.empty((8, self.V), dtype=torch.float32, device=dev)
        self._argmax = torch.empty(8, dtype=torch.int32, device=dev)
        self._pv = torch.empty((8, 8192), dtype=torch.float32, device=dev)
        self._pi = torch.empty((8, 8192), dtype=torch.int32, device=dev)
        # exp137 fused draft scratch (fixed addresses for CUDA graph)
        self._q = torch.empty((self.block, self.heads, self.head_dim), dtype=torch.float32, device=dev)
        self._k = torch.empty((self.block, self.kv_heads, self.head_dim), dtype=torch.float32, device=dev)
        self._v = torch.empty((self.block, self.kv_heads, self.head_dim), dtype=torch.float32, device=dev)
        self._act = torch.empty((self.block, self.inter), dtype=torch.float32, device=dev)
        self._attn_out = torch.empty((self.block, self.heads * self.head_dim), dtype=torch.float32, device=dev)
        self._attn_pacc = torch.empty((self.kv_heads, 32, 64, self.head_dim), dtype=torch.float32, device=dev)
        self._attn_pm = torch.empty((self.kv_heads, 32, 64), dtype=torch.float32, device=dev)
        self._attn_pl = torch.empty((self.kv_heads, 32, 64), dtype=torch.float32, device=dev)
        self._ctx_valid = torch.zeros(1, dtype=torch.int32, device=dev)
        self._ids = torch.empty(self.block, dtype=torch.int64, device=dev)
        self._places = torch.empty(self.block, dtype=torch.float32, device=dev)
        self._sel_ids = torch.empty(self.draft_len, dtype=torch.int32, device=dev)
        self._sel_conf = torch.empty(self.draft_len, dtype=torch.float32, device=dev)
        self.load_s = round(time.perf_counter() - t0, 3)
        self.last_draft_ms = None
        self.last_conf = []
        if verbose:
            print(f'[q4dflash2] loaded {self.model_dir.name} tensors '
                  f'{self.load_s:.2f}s', flush=True)

    # ---------------- weight offload for long-context prefill ----------------
    @torch.no_grad()
    def offload_weights(self):
        """Move DFlash draft weights to host RAM for long engine prefill; frees ~0.79 GiB."""
        if self.quant != 'bf16' or getattr(self, '_weights_offloaded', False):
            return
        self._offload_attrs = {}
        self._offload_layers = []
        self._offload_direct = {}
        for a in ('fc', 'hidden_norm', 'final_norm', 'hidden_proj', 'pred_cb', 'succ_cb'):
            t = getattr(self, a, None)
            if torch.is_tensor(t) and t.is_cuda:
                self._offload_direct[a] = t.detach().to('cpu')
                setattr(self, a, None)
        for i, lay in enumerate(self.layers):
            saved = {}
            for k, v in list(lay.items()):
                if torch.is_tensor(v) and v.is_cuda:
                    saved[k] = v.detach().to('cpu')
                    lay[k] = None
            if saved:
                self._offload_layers.append((i, saved))
        self.graph = None
        self._weights_offloaded = True
        torch.cuda.empty_cache()

    @torch.no_grad()
    def reload_weights(self):
        if not getattr(self, '_weights_offloaded', False):
            return
        for a, t in self._offload_direct.items():
            setattr(self, a, t.to(self.dev))
        for i, saved in self._offload_layers:
            lay = self.layers[i]
            for k, v in saved.items():
                lay[k] = v.to(self.dev)
        self._offload_direct = {}
        self._offload_layers = []
        self._weights_offloaded = False
        self.graph = None
        torch.cuda.empty_cache()

    # ---------------- context cache ----------------
    @torch.no_grad()
    def reset_context(self):
        self.cache_valid = 0
        if self.quant != 'bf16':
            self._ctx_mask.fill_(self.NEG)
        self._ctx_valid.zero_()

    @torch.no_grad()
    def append_context(self, taps, start_pos):
        """Append target taps [n,5,2048] (or [n,10240]) at positions start_pos.. to KV."""
        if taps is None:
            return
        dev = self.dev
        if not torch.is_tensor(taps):
            taps = torch.as_tensor(taps)
        if taps.device != dev:
            taps = taps.to(dev, non_blocking=False)
        if taps.ndim == 2:
            n = int(taps.shape[0])
            taps = taps.reshape(n, len(self.target_layers), 2048)
        n = int(taps.shape[0])
        if n <= 0:
            return
        if n >= self.window:
            taps = taps[-self.window:]
            start_pos = int(start_pos) + n - self.window
            n = self.window
            self.cache_valid = 0
        if self.cache_valid + n > self.window:
            keep = self.window - n
            if keep > 0:
                for cache in self.kcache:
                    cache[:, :keep].copy_(cache[:, self.cache_valid - keep:self.cache_valid])
                for cache in self.vcache:
                    cache[:, :keep].copy_(cache[:, self.cache_valid - keep:self.cache_valid])
            self.cache_valid = keep
        x = taps.reshape(n, len(self.target_layers) * 2048).to(torch.bfloat16)
        y = F.linear(x, self.fc).float().reshape(n, 2048)
        y = self._norm(y, self.hidden_norm)
        yb = y.to(torch.bfloat16)
        dst0 = self.cache_valid
        if self.quant == 'bf16':
            for i, lay in enumerate(self.layers):
                kb = F.linear(yb, lay['k_proj'])
                vb = F.linear(yb, lay['v_proj'])
                self.ext.dflash_ctx_kv(kb, vb, lay['k_norm'], self.rates, float(start_pos),
                                       self.kcache[i], self.vcache[i], int(dst0), int(n),
                                       int(self.window), float(self.eps))
        else:
            pos = torch.arange(int(start_pos), int(start_pos) + n, device=dev, dtype=torch.float32)
            for i, lay in enumerate(self.layers):
                k = F.linear(yb, lay['k_proj']).float().reshape(n, self.kv_heads, self.head_dim)
                v = F.linear(yb, lay['v_proj']).float().reshape(n, self.kv_heads, self.head_dim)
                k = self._norm(k, lay['k_norm'])
                k = self._rope3(k, pos)
                kt = k.permute(1, 0, 2).to(torch.bfloat16)
                vt = v.permute(1, 0, 2).to(torch.bfloat16)
                self.kcache[i][:, dst0:dst0 + n].copy_(kt)
                self.vcache[i][:, dst0:dst0 + n].copy_(vt)
        self.cache_valid = dst0 + n
        if self.quant != 'bf16':
            self._ctx_mask.fill_(self.NEG)
            if self.cache_valid > 0:
                self._ctx_mask[:self.cache_valid].zero_()
        self._ctx_valid.fill_(int(self.cache_valid))

    def _rope3(self, x, pos):
        """Rotate x [rows, heads, dim] using per-row positions pos [rows]."""
        half = self.head_dim // 2
        a = x[..., :half]; b = x[..., half:]
        ang = pos.float()[:, None, None] * self.rates[None, None, :]
        c = torch.cos(ang); s = torch.sin(ang)
        return torch.cat((a * c - b * s, a * s + b * c), dim=-1)

    # ---------------- block forward ----------------
    def _norm(self, x, w):
        shp = x.shape; H = int(shp[-1]); rows = int(x.numel() // H)
        xc = x.reshape(rows, H).contiguous()
        out = torch.empty_like(xc)
        self.ext.dflash_rmsnorm(xc, w.contiguous(), out, rows, H, self.eps)
        return out.reshape(shp)

    def _conv_ext(self, x, kp, base, kind, res=None):
        B, H = x.shape
        out = torch.empty_like(x) if res is None else res
        self.ext.dflash_conv(x.contiguous(), kp.contiguous(), base.contiguous(),
                             x if res is None else res, out, B, H, self.group,
                             H // self.group, kind, 1 if res is not None else 0)
        return out

    def _lin(self, x, w):
        return F.linear(x.to(torch.bfloat16), w).float()

    def _lin8(self, x, li, key):
        q, s = self.q8[(li, key)]
        out = self._lin_buf.get((li, key))
        if out is None:
            out = torch.empty((x.shape[0], q.shape[0]), dtype=torch.float32, device=self.dev)
            self._lin_buf[(li, key)] = out
        self.ext.gemv_int8_mr(x.contiguous(), q, s, out, int(q.shape[0]), int(q.shape[1]), int(x.shape[0]))
        return out

    def _dlin(self, x, li, lay, key):
        if self.quant == 'int8':
            return self._lin8(x, li, key)
        return self._lin(x, lay[key])

    def _convolve(self, x, delta, base):
        # x [B,H] float; delta [B,2,groups] float; base [2,H] float
        B, H = x.shape
        groups = H // self.group
        g = x.reshape(B, groups, self.group)
        taps = base.reshape(2, groups, self.group)[None] + delta[..., None]
        before = torch.cat((torch.zeros_like(g[:1]), g[:-1]), dim=0)
        return (taps[:, 0] * g + taps[:, 1] * before).reshape(B, H)

    @staticmethod
    def _fwht2048(x):
        shp = x.shape
        y = x.reshape(*shp[:-1], 1, 2048)
        h = 1
        while h < 2048:
            y = y.reshape(*shp[:-1], 1, 2048 // (2 * h), 2, h)
            a = y[..., 0, :]; b = y[..., 1, :]
            y = torch.stack((a + b, a - b), dim=-2).reshape(*shp[:-1], 1, 2048)
            h *= 2
        return (y * (2048.0 ** -0.5)).reshape(shp)

    @torch.no_grad()
    def _refresh_ids_embed(self):
        if not getattr(self, '_embed_host', False):
            return
        ids = self._ids.detach().cpu().tolist()
        for _i, _t in enumerate(ids):
            _row = self.embed_bf16[int(_t)].view(torch.bfloat16)
            self._ids_embed[_i].copy_(_row.to(self.dev, dtype=torch.bfloat16))

    @torch.no_grad()
    def _draft_ops(self):
        if self.quant == 'int8':
            return self._draft_ops_legacy()
        dev = self.dev
        B = self.block
        x = (self._ids_embed.float() if self._embed_host else self.embed_bf16[self._ids].float())
        s = x
        for li, lay in enumerate(self.layers):
            h = self._norm(s, lay['attn_norm'])
            kp = self._dlin(h, li, lay, 'attn_kp').reshape(B, 2, 2, 2048 // self.group)
            hc = self._conv_ext(h, kp, lay['attn_base'], 0)
            qkv = self._lin(hc, lay['qkv_w'])
            self.ext.dflash_qknorm_rope(qkv, lay['q_norm'], lay['k_norm'], self.rates,
                                        self._places, self._q, self._k, self._v,
                                        int(qkv.shape[1]), float(self.eps))
            self.ext.dflash_attn(self._q, self._k, self._v, self.kcache[li],
                                 self.vcache[li], self._ctx_valid, self._attn_pacc,
                                 self._attn_pm, self._attn_pl, self._attn_out,
                                 int(self.window))
            out = self._dlin(self._attn_out, li, lay, 'o_proj')
            s = self._conv_ext(out, kp, lay['attn_base'], 1, res=s)
            h = self._norm(s, lay['mlp_norm'])
            kp = self._dlin(h, li, lay, 'mlp_kp').reshape(B, 2, 2, 2048 // self.group)
            hc = self._conv_ext(h, kp, lay['mlp_base'], 0)
            gu = self._lin(hc, lay['gate_up_w'])
            self.ext.dflash_gu_act(gu, self._act, B, int(self.inter))
            x = self._dlin(self._act, li, lay, 'down_proj')
            s = self._conv_ext(x, kp, lay['mlp_base'], 1, res=s)
        final = self._norm(s, self.final_norm)
        self._aux_final = final
        self.ext.dflash_fwht2048(final[1:], self._xrot, 7)
        self.ext.lmhead_int6_mr_noargmax(
            self.eng.lm_payload, self.eng.lm_scales, self._xrot[:7], self._logits[:7],
            self._pv[:7], self._pi[:7], int(self.eng.V), 1024, 7)
        logits7 = self._logits[:7]
        unary, ids = torch.topk(logits7, self.candidates, dim=-1)
        total = torch.logsumexp(logits7, dim=-1)
        mass = torch.clamp(torch.exp(unary - total[:, None]).sum(dim=-1), max=1.0)
        gate = final[1:] @ self.hidden_proj.T
        self._aux_ids = ids; self._aux_unary = unary; self._aux_mass = mass
        self.ext.dflash_selector_walk(
            gate.contiguous(), ids, unary.contiguous(), mass.contiguous(),
            self.pred_cb, self.succ_cb, self._sel_ids, self._sel_conf,
            self._meta, self.draft_len, self.selector_rank)

    @torch.no_grad()
    def _draft_ops_legacy(self):
        dev = self.dev
        B = self.block
        x = (self._ids_embed.float() if self._embed_host else self.embed_bf16[self._ids].float())
        stream = torch.zeros_like(x)
        scale = self.head_dim ** -0.5
        ahead = torch.triu(torch.ones((B, B), device=dev, dtype=torch.bool), diagonal=1)
        for li, lay in enumerate(self.layers):
            stream = stream + x
            h = self._norm(stream, lay['attn_norm'])
            kp = self._dlin(h, li, lay, 'attn_kp').reshape(B, 2, 2, 2048 // self.group)
            h = self._conv_ext(h, kp, lay['attn_base'], 0)
            q = self._dlin(h, li, lay, 'q_proj').reshape(B, self.heads, self.head_dim)
            k = self._lin(h, lay['k_proj']).reshape(B, self.kv_heads, self.head_dim)
            v = self._lin(h, lay['v_proj']).reshape(B, self.kv_heads, self.head_dim)
            q = self._norm(q, lay['q_norm'])
            k = self._norm(k, lay['k_norm'])
            q = self._rope3(q, self._places)
            k = self._rope3(k, self._places)
            share = self.heads // self.kv_heads
            q2 = q.reshape(B, self.kv_heads, share, self.head_dim).permute(1, 2, 0, 3)
            k2 = k.permute(1, 0, 2)
            v2 = v.permute(1, 0, 2)
            near = torch.matmul(q2, k2[:, None].transpose(-1, -2)) * scale
            near = near.masked_fill(ahead[None, None], self.NEG)
            ck = self.kcache[li].float()
            cv = self.vcache[li].float()
            far = torch.matmul(q2, ck[:, None].transpose(-1, -2)) * scale
            far = far + self._ctx_mask[None, None, None, :]
            w = torch.softmax(torch.cat((far, near), dim=-1), dim=-1)
            wf = w[..., :self.window]; wn = w[..., self.window:]
            out = torch.matmul(wf, cv[:, None]) + torch.matmul(wn, v2[:, None])
            out = out.permute(2, 0, 1, 3).reshape(B, self.heads * self.head_dim)
            out = self._dlin(out, li, lay, 'o_proj')
            stream = self._conv_ext(out, kp, lay['attn_base'], 1, res=stream)
            h = self._norm(stream, lay['mlp_norm'])
            kp = self._dlin(h, li, lay, 'mlp_kp').reshape(B, 2, 2, 2048 // self.group)
            h = self._conv_ext(h, kp, lay['mlp_base'], 0)
            gate = self._dlin(h, li, lay, 'gate_proj')
            up = self._dlin(h, li, lay, 'up_proj')
            act = F.silu(gate) * up
            x = self._dlin(act, li, lay, 'down_proj')
            x = self._conv_ext(x, kp, lay['mlp_base'], 1)
        final = self._norm(stream + x, self.final_norm)
        self._aux_final = final
        hrows = final[1:].contiguous()
        xrot = self._fwht2048(hrows)
        self._xrot[:7].copy_(xrot)
        self.ext.lmhead_int6_mr(
            self.eng.lm_payload, self.eng.lm_scales, self._xrot[:7], self._logits[:7],
            self._argmax[:7], self._pv[:7], self._pi[:7], int(self.eng.V), 1024, 7)
        logits7 = self._logits[:7]
        unary, ids = torch.topk(logits7, self.candidates, dim=-1)
        total = torch.logsumexp(logits7, dim=-1)
        mass = torch.clamp(torch.exp(unary - total[:, None]).sum(dim=-1), max=1.0)
        gate = hrows @ self.hidden_proj.T
        self._aux_ids = ids; self._aux_unary = unary; self._aux_mass = mass
        self.ext.dflash_selector_walk(
            gate.contiguous(), ids, unary.contiguous(), mass.contiguous(),
            self.pred_cb, self.succ_cb, self._sel_ids, self._sel_conf,
            self._meta, self.draft_len, self.selector_rank)

    @torch.no_grad()
    def capture_graph(self, warmup=2):
        """Capture the fixed-shape 8-row draft block (full-window masked context)."""
        if self.graph is not None:
            return self.graph
        self._ids.zero_(); self._ids[1:].fill_(self.mask)
        self._refresh_ids_embed()
        self._places.copy_(self._arange8)
        self._meta.zero_()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup):
                self._draft_ops()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._draft_ops()
        self.graph = g
        return g

    @torch.no_grad()
    def draft(self, pending_token, position, forced_first=None, return_aux=False,
              use_graph=None):
        """One parallel DFlash-2 block: propose up to 7 tokens after pending_token
        at position `position` (the pending token's position).  Returns
        (drafts list[int], confidences list[float]), plus optional aux dict."""
        t0 = time.perf_counter()
        self._ids[0] = int(pending_token)
        self._ids[1:].fill_(self.mask)
        self._refresh_ids_embed()
        self._places.copy_(self._arange8 + float(position))
        self._meta[0] = int(pending_token)
        self._meta[1] = -1 if forced_first is None else int(forced_first)
        if use_graph is None:
            use_graph = self.graph is not None
        if use_graph:
            if self.graph is None:
                self.capture_graph()
            self.graph.replay()
        else:
            self._draft_ops()
        drafts = [int(x) for x in self._sel_ids.tolist()]
        confs = [float(x) for x in self._sel_conf.tolist()]
        self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
        self.last_conf = confs
        if return_aux:
            return drafts, confs, dict(logits=self._logits[:7], final=self._aux_final,
                                       ids=self._aux_ids, unary=self._aux_unary,
                                       mass=self._aux_mass)
        return drafts, confs

    # ---------------- debug/reference context helper ----------------
    @torch.no_grad()
    def context_features(self, taps):
        if taps.ndim == 3:
            n = taps.shape[0]; taps = taps.reshape(n, -1)
        x = taps.to(device=self.dev, dtype=torch.bfloat16)
        y = F.linear(x, self.fc).float()
        return _rms(y, self.hidden_norm, self.eps)
