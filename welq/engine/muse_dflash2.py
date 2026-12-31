"""Official Muse-Glimmer-1.5-30B-assistant DFlash-2 drafter (exp138).

Uses the packed 4.0-bpw WELQ assistant weights directly for all 45 block/selector
linear projections via native MR=8 WELQ Col256 GEMV (two 8-row chunks for the 16-row
block), while the context feature projection (fc + hidden_norm + per-layer k/v) keeps
small BF16 copies for fast large-chunk prefill GEMMs. Context K/V live in per-layer
2048-token ring buffers fed from target taps [1,13,25,37,49]. The draft block (5 layers,
grouped dynamic conv kernel_size 2 group 16, 32Q/8KV, head_dim 128, block_size 16) runs
in float32 and feeds the target INT6 lm_head (MR=16) and the rank-256/top-16
predecessor/successor selector; confidence is softmax(corrected top-k score) * mass,
matching the exp137 DSpark cumulative-survival truncation convention.

MuseDFlashSession wires MR=2/4/8 target verify/prefill graphs (shared WELQ weight
streams across rows) with lossless delta-proposal acceptance for T=0 greedy and sampled
target verification.
"""
from __future__ import annotations
import os, json, math, time, gc
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np

from welq.io.checkpoint import load_struct_safetensors
from welq.quant.muse_packed import decode_welq_mat_padded, decode_welq_matrix_bf16_chunked
from welq.quant.moe_quant import deterministic_signs

DATE = '2026-12-20'
TAP_LAYERS = (1, 13, 25, 37, 49)


def _rms_learned(x, w, eps, out_dtype=None):
    """MuseGlimmerAssistantRMSNorm (BF16 path): fp32 variance/normalize, cast input dtype, * weight."""
    dt = x.dtype
    xf = x.float()
    y = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dt)
    y = y * w.to(dt)
    if out_dtype is not None:
        y = y.to(out_dtype)
    return y


def _rms_f32(x, w, eps):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return y * w.float()


def _rope_tables(positions, head_dim, theta, device, dtype=torch.bfloat16):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = positions.to(torch.float32)[:, None] * inv.to(device)[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]; x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _grouped_conv(hidden, dynamic, base, group_size, residual=None):
    # hidden [L,H]; dynamic [L,kernel,groups]; base [kernel,H]; residual optional [L,H] fp32
    L, H = hidden.shape
    G = H // group_size
    blocks = hidden.float().view(L, G, group_size)
    dyn = dynamic.float().view(L, base.shape[0], G, 1)
    out = torch.zeros((L, G, group_size), dtype=torch.float32, device=hidden.device)
    K = min(base.shape[0], L)
    for off in range(K):
        vals = blocks[:L - off]
        kern = base[off].float().view(1, G, group_size)
        w = kern + dyn[off:, off, :, :]
        out[off:] += w * vals
    out = out.view(L, H)
    if residual is not None:
        residual.add_(out)
        return residual
    return out.to(hidden.dtype)


def filtered_probs(logits, temperature, top_p=1.0, top_k=0):
    x = logits.detach().float()
    if temperature and float(temperature) > 0:
        x = x / float(temperature)
    if top_k and int(top_k) > 0:
        k = min(int(top_k), x.numel())
        vv, ii = torch.topk(x, k)
        y = torch.full_like(x, float('-inf')); y[ii] = vv; x = y
    if top_p and 0.0 < float(top_p) < 1.0:
        vv, ii = torch.sort(x, descending=True)
        pr = torch.softmax(vv, -1); cum = torch.cumsum(pr, -1)
        mask = cum > float(top_p)
        keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
        y = torch.full_like(x, float('-inf')); y[ii[keep]] = vv[keep]; x = y
    return torch.softmax(x, -1)


class MuseDFlash2:
    def __init__(self, engine, assistant_path=None, build_dir=None, verbose=False):
        t0 = time.time()
        self.engine = engine
        self.dev = engine.dev
        self.cfg_target = engine.cfg
        if assistant_path is None:
            assistant_path = os.environ.get('WELQ_MUSE_ASSISTANT_PATH')
            if not assistant_path:
                raise FileNotFoundError('MuseDFlash2 requires assistant_path or WELQ_MUSE_ASSISTANT_PATH')
        self.path = Path(assistant_path)
        self.build_dir = str(build_dir or os.environ.get(
            'WELQ_VITERBI_BUILD_DIR',
            str(Path(__file__).resolve().parents[2] / '.welq_build' / 'viterbi_col256')))
        engine.ensure_mr()
        obj = load_struct_safetensors(self.path)
        raw = obj['raw']; quant = obj['quant']; meta = obj['meta']
        self.cfg = meta['config']
        self.dc = self.cfg['dflash_config']
        self.hidden = int(self.cfg['hidden_size']); self.inter = int(self.cfg['intermediate_size'])
        self.n_layers = int(self.cfg['num_hidden_layers'])
        self.n_heads = int(self.cfg['num_attention_heads']); self.n_kv = int(self.cfg['num_key_value_heads'])
        self.head_dim = int(self.cfg['head_dim']); self.eps = float(self.cfg['rms_norm_eps'])
        self.block_size = int(self.dc['block_size']); self.mask_token = int(self.dc['mask_token_id'])
        self.window = int(self.cfg.get('sliding_window', 2048))
        self.tap_ids = [int(x) for x in self.dc['target_layer_ids']]
        self.rank = int(self.dc['selector_rank']); self.top_k = int(self.dc['selector_top_k'])
        self.conv_k = int(self.dc['conv_kernel_size']); self.conv_g = int(self.dc['conv_group_size'])
        dev = self.dev; bf = torch.bfloat16
        # ---- raw small tensors ----
        self.hidden_norm = raw['hidden_norm.weight'].to(dev, dtype=bf).contiguous()
        self.final_norm = raw['norm.weight'].to(dev, dtype=bf).contiguous()
        self.pred_cb = raw['candidate_selector.predecessor_codebook'].to(dev, dtype=bf).contiguous()
        self.succ_cb = raw['candidate_selector.successor_codebook'].to(dev, dtype=bf).contiguous()
        # ---- quantized matrices: packed metadata on GPU for draft block linears ----
        self.lut = engine.luts[1024]
        self.df_partials = torch.zeros(8 * 16 * max(19968, 6656) + 1024, dtype=torch.float32, device=dev)
        self._xin = {}; self._xrot = {}; self._obuf = {}
        self._din = {}; self._dout = {}
        qm = {}
        for key, mat in quant.items():
            M = int(mat['M']); N = int(mat['N']); active = int(mat.get('active_M', M))
            pk = mat['packed'].cpu().contiguous().to(dev).contiguous()
            dl = mat['Delta']
            delta = float((dl.float().reshape(-1)[0] if torch.is_tensor(dl) else dl))
            su_k = (mat['su'].float().reshape(-1).to(dev) * delta).contiguous()
            sv = mat['sv'].float().reshape(-1).to(dev).contiguous()
            if M not in self._dout:
                self._dout[M] = deterministic_signs(M, 42, dev).float().contiguous()
            if N not in self._din:
                self._din[N] = deterministic_signs(N, 42, dev).float().contiguous()
                self._xin[N] = torch.zeros((16, N), dtype=torch.float32, device=dev)
                self._xrot[N] = torch.zeros((16, N), dtype=torch.float32, device=dev)
            if M not in self._obuf:
                self._obuf[M] = torch.zeros((16, M), dtype=torch.float32, device=dev)
            k0 = int(mat['k']); k2 = int(mat.get('k_alt', 0) or 0)
            assert k0 == 8 and k2 == 0 and int(mat['L']) == 8 and int(mat['n_lut']) == 1024, (key, k0, k2, mat['L'], mat['n_lut'])
            sk = 16
            qm[key] = dict(packed=pk, su=su_k, sv=sv, dout=self._dout[M], din=self._din[N],
                           k=8, k_alt=0, L=8, logn=10, M=M, N=N, active_M=active,
                           splitk=sk, lut=self.lut)
        self.qm = qm
        # ---- BF16 context feature/projection copies (fast GEMM for large chunk prefill) ----
        # large context feature projection: decode chunked to a pinned CPU BF16 copy;
        # prefill batches move it to GPU temporarily, decode steps use packed MR GEMV
        _fcg = decode_welq_matrix_bf16_chunked(quant['fc.weight'], device=dev,
                                               build_dir=self.build_dir, out_dtype=bf,
                                               tile_chunk=2)
        self.fc_w_cpu = _fcg.cpu().contiguous().pin_memory()
        del _fcg
        self.fc_w = None
        self.layers = []
        for i in range(self.n_layers):
            pfx = f'layers.{i}.'
            lay = dict(
                ck_w=decode_welq_mat_padded(quant[pfx + 'self_attn.k_proj.weight'], device=dev,
                                            build_dir=self.build_dir, out_dtype=bf).contiguous(),
                cv_w=decode_welq_mat_padded(quant[pfx + 'self_attn.v_proj.weight'], device=dev,
                                            build_dir=self.build_dir, out_dtype=bf).contiguous(),
                q_norm=raw[pfx + 'self_attn.q_norm.weight'].to(dev, dtype=bf).contiguous(),
                k_norm=raw[pfx + 'self_attn.k_norm.weight'].to(dev, dtype=bf).contiguous(),
                input_ln=raw[pfx + 'input_layernorm.weight'].to(dev, dtype=bf).contiguous(),
                post_attn_ln=raw[pfx + 'post_attention_layernorm.weight'].to(dev, dtype=bf).contiguous(),
                abase=raw[pfx + 'attention_conv.base_kernel'].to(dev, dtype=bf).contiguous(),
                mbase=raw[pfx + 'mlp_conv.base_kernel'].to(dev, dtype=bf).contiguous(),
            )
            lay['ctx_k'] = torch.zeros((self.window, self.n_kv, self.head_dim), dtype=bf, device=dev)
            lay['ctx_v'] = torch.zeros_like(lay['ctx_k'])
            self.layers.append(lay)
        self.ctx_pos = torch.full((self.window,), -10 ** 9, dtype=torch.long, device=dev)
        self.pos = 0
        self.taps_count = 0
        self.logits16 = torch.empty((self.block_size, self.cfg_target.vocab), dtype=torch.float32, device=dev)
        self.xh2 = torch.empty((self.block_size * (self.hidden // 2),), dtype=torch.int32, device=dev)
        self._draft_xrot = torch.empty((self.block_size, self.hidden), dtype=torch.float32, device=dev) if getattr(engine, 'lm_hwres_rot', False) else None
        # persistent-KV graphed draft static state
        self.df_inv = (1.0 / (500000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) /
                                             self.head_dim))).to(dev).contiguous()
        self.g_emb = torch.zeros((self.block_size, self.hidden), dtype=torch.bfloat16, device=dev)
        if engine.embed_cpu is not None:
            self.g_emb[1:].copy_(engine.embed_cpu[torch.full((self.block_size - 1,), int(self.mask_token), dtype=torch.long)])
        self.g_pos0 = torch.zeros((1,), dtype=torch.long, device=dev)
        self._draft_graph = None
        self._g_ids = None; self._g_conf = None
        self._g_ids_cpu = torch.zeros((self.block_size - 1,), dtype=torch.int32).pin_memory()
        self._g_conf_cpu = torch.zeros((self.block_size - 1,), dtype=torch.float32).pin_memory()
        self._g_anchor = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.last_draft_ms = 0.0
        self.last_draft_ms = 0.0
        self.load_s = round(time.time() - t0, 2)
        if verbose:
            print(f'[muse_dflash2] ready {self.load_s}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)
        del obj

    def offload_draft_weights(self):
        """Temporarily move draft linear tables to CPU (prefill memory headroom); invalidates draft graph."""
        if getattr(self, '_qm_offloaded', False):
            return
        self._qm_saved = {}
        for key, m in self.qm.items():
            saved = {}
            for k in ('packed', 'su', 'sv', 'dout', 'din'):
                v = m.get(k)
                if torch.is_tensor(v) and v.device.type != 'cpu':
                    saved[k] = v.detach().cpu()
                    m[k] = None
            self._qm_saved[key] = saved
        self._draft_graph = None
        self._g_ids = None
        self._g_conf = None
        self._qm_offloaded = True
        gc.collect(); torch.cuda.empty_cache()

    def reload_draft_weights(self):
        if not getattr(self, '_qm_offloaded', False):
            return
        for key, m in self.qm.items():
            saved = self._qm_saved.pop(key, {})
            for k, v in saved.items():
                m[k] = v.to(self.dev).contiguous()
        self._qm_saved = {}
        self._qm_offloaded = False
        gc.collect(); torch.cuda.empty_cache()

    # ---------------- packed WELQ linear [R,N] -> float32 [R,active_M] ----------------
    def _linear(self, key, x):
        m = self.qm[key]
        R = int(x.shape[0]); N = m['N']; M = m['M']; act = m['active_M']
        rp = ((R + 7) // 8) * 8
        xin = self._xin[N]; xrot = self._xrot[N]
        xin[:R].copy_(x if x.dtype == torch.float32 else x.float())
        ext_mr = self.engine.ext_mr
        if N % 2048 == 0:
            ext_mr.muse_had2048_r(xin, m['din'], xrot, rp, N)
        else:
            ext_mr.muse_had512_r(xin, m['din'], xrot, rp, N)
        ob = self._obuf[M]
        if rp <= 8:
            self.engine._mr_linear(xrot[:8], m, ob, 8)
        else:
            self.engine._mr_linear(xrot, m, ob, 16)
        return ob[:R, :act].clone()

    def reset_context(self):
        for lay in self.layers:
            lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
        self.ctx_pos.fill_(-10 ** 9)
        self.pos = 0
        self.taps_count = 0

    @torch.no_grad()
    def append_context_batch(self, taps, positions):
        """Ingest target tap vectors [T, 5, H] at absolute positions [T] into draft K/V rings."""
        dev = self.dev; bf = torch.bfloat16
        T_orig = int(taps.shape[0])
        if T_orig == 0:
            return
        T = T_orig
        taps = taps.to(dev, dtype=bf).reshape(T, -1)
        if T > self.window:
            taps = taps[-self.window:]
            positions = positions[-self.window:]
            T = self.window
        small = T <= 16
        if small:
            # small per-token decode updates: use packed WELQ MR GEMV (no persistent BF16 fc copy on GPU)
            ctx = self._linear('fc.weight', taps).to(bf)
            ctx = _rms_learned(ctx, self.hidden_norm, self.eps, out_dtype=bf)
        else:
            if self.fc_w is None:
                self.fc_w = self.fc_w_cpu.to(dev)
            ctx = F.linear(taps, self.fc_w)
            ctx = _rms_learned(ctx, self.hidden_norm, self.eps, out_dtype=bf)
        pos_t = positions.to(device=dev, dtype=torch.long)
        slots = torch.remainder(pos_t, self.window)
        cos, sin = _rope_tables(pos_t, self.head_dim, 500000.0, dev, bf)
        for i, lay in enumerate(self.layers):
            if small:
                pfx = f'layers.{i}.'
                k = self._linear(pfx + 'self_attn.k_proj.weight', ctx).to(bf).view(T, self.n_kv, self.head_dim)
                k = _rms_learned(k, lay['k_norm'], self.eps, out_dtype=bf)
                k = k * cos[:, None, :] + _rotate_half(k) * sin[:, None, :]
                v = self._linear(pfx + 'self_attn.v_proj.weight', ctx).to(bf).view(T, self.n_kv, self.head_dim)
            else:
                k = F.linear(ctx, lay['ck_w']).view(T, self.n_kv, self.head_dim)
                k = _rms_learned(k, lay['k_norm'], self.eps, out_dtype=bf)
                k = k * cos[:, None, :] + _rotate_half(k) * sin[:, None, :]
                v = F.linear(ctx, lay['cv_w']).view(T, self.n_kv, self.head_dim)
            lay['ctx_k'].index_copy_(0, slots, k)
            lay['ctx_v'].index_copy_(0, slots, v)
        self.ctx_pos.index_copy_(0, slots, pos_t)
        if not small and self.fc_w is not None:
            self.fc_w = None
            torch.cuda.empty_cache()
        self.pos += T_orig
        self.taps_count += T_orig

    @torch.no_grad()
    def append_context_taps(self, taps, pos):
        t = taps.to(self.dev, dtype=torch.bfloat16).reshape(1, 1, -1)
        p = torch.tensor([int(pos)], dtype=torch.long, device=self.dev)
        self.append_context_batch(t, p)

    @torch.no_grad()
    def _draft_core(self, emb, pos0):
        """Persistent-KV draft core: static [L,H] emb + [1] position -> (ids[15], conf[15])."""
        dev = self.dev; bf = torch.bfloat16
        L = self.block_size; H = self.hidden; nh = self.n_heads; nkv = self.n_kv; hd = self.head_dim
        x = emb.float()
        blk_pos = torch.arange(L, device=dev, dtype=torch.long) + pos0
        freqs = blk_pos.float()[:, None] * self.df_inv[None, :]
        emb_r = torch.cat((freqs, freqs), dim=-1)
        cq = emb_r.cos(); sq = emb_r.sin()
        cpos = self.ctx_pos
        ctx_ok = (blk_pos[:, None] - cpos[None, :]) < self.window
        ctx_ok = ctx_ok & (blk_pos[:, None] > cpos[None, :])
        blk_ok = torch.ones((L, L), dtype=torch.bool, device=dev)
        mask = torch.cat([ctx_ok, blk_ok], dim=1)
        rep = nh // nkv; G = H // self.conv_g
        scale = hd ** -0.5
        for li, lay in enumerate(self.layers):
            pfx = f'layers.{li}.'
            resid = x
            h = _rms_f32(x, lay['input_ln'], self.eps)
            dyn = self._linear(pfx + 'attention_conv.kernel_projection.weight', h)
            dyn = dyn.view(L, 2, self.conv_k, G)
            prep = _grouped_conv(h, dyn[:, 0, :, :], lay['abase'][0], self.conv_g)
            q = self._linear(pfx + 'self_attn.q_proj.weight', prep).view(L, nh, hd)
            kb = self._linear(pfx + 'self_attn.k_proj.weight', prep).view(L, nkv, hd)
            vb = self._linear(pfx + 'self_attn.v_proj.weight', prep).view(L, nkv, hd)
            q = _rms_f32(q, lay['q_norm'], self.eps)
            kb = _rms_f32(kb, lay['k_norm'], self.eps)
            q = q * cq[:, None, :] + _rotate_half(q) * sq[:, None, :]
            kb = kb * cq[:, None, :] + _rotate_half(kb) * sq[:, None, :]
            k_all = torch.cat([lay['ctx_k'].float(), kb], dim=0)
            v_all = torch.cat([lay['ctx_v'].float(), vb], dim=0)
            qh = q.transpose(0, 1)
            kk = k_all.transpose(0, 1)
            vv = v_all.transpose(0, 1)
            kk = kk[:, None, :, :].expand(nkv, rep, kk.shape[1], hd).reshape(nh, kk.shape[1], hd)
            vv = vv[:, None, :, :].expand(nkv, rep, vv.shape[1], hd).reshape(nh, vv.shape[1], hd)
            scores = torch.matmul(qh, kk.transpose(-1, -2)) * scale
            scores = scores.masked_fill(~mask[None, :, :], float('-inf'))
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, vv).transpose(0, 1).reshape(L, nh * hd)
            o = self._linear(pfx + 'self_attn.o_proj.weight', attn)
            x = _grouped_conv(o, dyn[:, 1, :, :], lay['abase'][1], self.conv_g, residual=resid)
            resid = x
            h = _rms_f32(x, lay['post_attn_ln'], self.eps)
            dyn2 = self._linear(pfx + 'mlp_conv.kernel_projection.weight', h).view(L, 2, self.conv_k, G)
            prep2 = _grouped_conv(h, dyn2[:, 0, :, :], lay['mbase'][0], self.conv_g)
            gate = self._linear(pfx + 'mlp.gate_proj.weight', prep2)
            up = self._linear(pfx + 'mlp.up_proj.weight', prep2)
            act = F.silu(gate) * up
            down = self._linear(pfx + 'mlp.down_proj.weight', act)
            x = _grouped_conv(down, dyn2[:, 1, :, :], lay['mbase'][1], self.conv_g, residual=resid)
        xnorm = _rms_f32(x, self.final_norm, self.eps).contiguous()
        if self._draft_xrot is not None:
            # rotated-domain base payload: rotate draft activation; residual add uses original xnorm
            self.engine.ext_mr.muse_had512_r(xnorm, self.engine.lm_rot_signs, self._draft_xrot,
                                             self.block_size, self.hidden)
            xf = self._draft_xrot
        else:
            xf = xnorm
        self.engine.ext.muse_lmhead_prep_xh2(xf, self.xh2, self.block_size, self.hidden)
        self.engine.ext.muse_lmhead_dot2_mr16(self.engine.lm_payload, self.engine.lm_scales,
                                              self.xh2, self.logits16, self.engine.V)
        if getattr(self.engine, 'lm_hwres', False):
            self.engine.apply_lm_hwres(xnorm, self.logits16, self.block_size)
        cfg = self.cfg_target
        logits = self.logits16 * cfg.output_multiplier
        logits = torch.tanh(logits / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
        rows = self.block_size - 1
        h_rows = xnorm[1:]
        gates = self._linear('candidate_selector.hidden_projection.weight', h_rows).contiguous()
        lg = logits[1:rows + 1]
        topv, topi = torch.topk(lg, self.top_k, dim=-1)
        total = torch.logsumexp(lg, dim=-1)
        mass = torch.clamp(torch.exp(topv - total[:, None]).sum(dim=-1), max=1.0).float().contiguous()
        out_ids = torch.empty(rows, dtype=torch.int32, device=dev)
        out_conf = torch.empty(rows, dtype=torch.float32, device=dev)
        # selector uses anchor only via index? exp138 passed anchor_id tensor; selector logic uses unary only? check
        # Keep anchor id in a persistent device scalar updated outside graph.
        self.engine.ext_mr.muse_selector_walk(
            gates, topv.float().contiguous(), topi.long().contiguous(), mass,
            self.pred_cb, self.succ_cb, self._g_anchor, out_ids, out_conf,
            rows, self.top_k, self.rank)
        return out_ids, out_conf

    def _ensure_draft_graph(self):
        if self._draft_graph is not None:
            return
        dev = self.dev
        self._g_anchor = torch.zeros(1, dtype=torch.int32, device=dev)
        # warm
        for _ in range(2):
            self._draft_core(self.g_emb, self.g_pos0)
        torch.cuda.synchronize()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._draft_core(self.g_emb, self.g_pos0)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            oid, ocf = self._draft_core(self.g_emb, self.g_pos0)
        self._draft_graph = g
        self._g_ids = oid; self._g_conf = ocf
        torch.cuda.synchronize()

    @torch.no_grad()
    def draft(self, anchor_id, abs_pos):
        """Return (drafts[15], confidences[15]) for the block after anchor_id at pos abs_pos."""
        t0 = time.perf_counter()
        dev = self.dev
        if self.engine.embed_cpu is None:
            raise RuntimeError('MuseDFlash2 requires target engine embed_host=True')
        if self._draft_graph is None:
            self.g_emb[0].copy_(self.engine.embed_cpu[int(anchor_id)])
            self.g_pos0.fill_(int(abs_pos))
            self._ensure_draft_graph()
        # per-call dynamic inputs
        self.g_emb[0].copy_(self.engine.embed_cpu[int(anchor_id)])
        self.g_pos0.fill_(int(abs_pos))
        if getattr(self, '_g_anchor', None) is not None:
            self._g_anchor.fill_(int(anchor_id))
        self._draft_graph.replay()
        # exp165: two async D2H copies into pinned host buffers + one stream sync
        self._g_ids_cpu.copy_(self._g_ids, non_blocking=True)
        self._g_conf_cpu.copy_(self._g_conf, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        drafts = [int(x) for x in self._g_ids_cpu.tolist()]
        confs = [float(x) for x in self._g_conf_cpu.tolist()]
        self.last_draft_ms = (time.perf_counter() - t0) * 1000.0
        return drafts, confs

    def select_k(self, confs, thresh=None, max_k=7):
        if thresh is None:
            return int(max_k)
        k = 1; prod = float(confs[0])
        for j in range(1, min(max_k, len(confs))):
            nxt = prod * float(confs[j])
            if nxt >= float(thresh):
                prod = nxt; k = j + 1
            else:
                break
        return int(max(1, min(max_k, k)))


class MuseDFlashSession:
    """Speculative session for Muse-Glimmer with exp165 Lookup ladder + M=1 break-even guard.

    Modes: auto | dflash | lookup | off (legacy dflash2/dmtp/none accepted).  Lookup drafts
    are exact point-mass proposals verified by the same lossless target rejection path;
    sampled verification uses vectorized top-k/top-p support rejection (exact target
    distribution) and M>8 verification uses staged MR8+MR8 early-exit unless the strong
    Lookup fast path requests a native M=16 batch.  A rolling break-even guard switches
    sampled DFlash rounds to exact target M=1 when DFlash is net slower than target decode,
    while keeping the zero-VRAM Lookup armed.
    """
    def __init__(self, engine, dflash=None, spec_mode='dflash2', dspark_thresh=None,
                 max_draft=7, lookup=None, verbose=False):
        from .muse_spec import normalize_spec_mode, resolve_spec_mode
        self.eng = engine
        raw_mode = spec_mode
        if raw_mode is None:
            raw_mode = 'dflash' if dflash is not None else ('lookup' if lookup else 'off')
        req = normalize_spec_mode(raw_mode)
        self.spec_mode_requested = req
        if req == 'auto':
            resolved = resolve_spec_mode(engine, 'auto',
                                         dflash_factory=(dflash is not None) or None)
        else:
            resolved = req
        self.resolved_spec_mode = resolved
        self.spec_mode = resolved
        if resolved == 'dflash' and dflash is None:
            raise ValueError('dflash spec_mode requires a MuseDFlash2 drafter')
        self.dflash = dflash if resolved == 'dflash' else None
        self.dspark_thresh = None if dspark_thresh is None else float(dspark_thresh)
        self.max_draft = int(max_draft)
        assert 1 <= self.max_draft <= 15
        self.pending = None
        self.prompt_ids = []
        self._seq = []
        self.pos = 0
        self.stats = []
        # Lookup integration (zero-VRAM suffix matcher); disabled unless requested.
        self.lookup = None
        self.lookup_base_draft = min(3, self.max_draft)
        ld = os.environ.get('WELQ_MUSE_LOOKUP_BURST_DRAFT')
        self.lookup_burst_draft = min(self.max_draft, int(ld)) if ld else min(self.max_draft, 7)
        self.lookup_confirmed_draft = min(self.max_draft,
                                          int(os.environ.get('WELQ_MUSE_LOOKUP_CONFIRMED_DRAFT', '15') or 15))
        if lookup or resolved == 'lookup':
            from .lookup import LookupEngine
            if isinstance(lookup, LookupEngine):
                self.lookup = lookup
                self.lookup_base_draft = min(int(self.lookup.base_width), self.max_draft)
                self.lookup_burst_draft = min(int(self.lookup.burst_width), self.max_draft)
            else:
                self.lookup = LookupEngine(mode='on', base_width=self.lookup_base_draft,
                                           abs_width=self.lookup_burst_draft,
                                           burst_width=self.lookup_burst_draft,
                                           nstrong_min=6, medium_min=3,
                                           agree_tokens=2, offloaded=False)
        # exp160-style Lookup confirmation / cooldown / exact-anchor fuzzy rule.
        self._lookup_confirm = os.environ.get('WELQ_MUSE_LOOKUP_CONFIRM', '1') != '0'
        self._m8_cooldown_steps = max(0, int(os.environ.get('WELQ_MUSE_M8_COOLDOWN', '8') or 0))
        self._fuzzy_min_anchor = max(3, int(os.environ.get('WELQ_MUSE_FUZZY_MIN_ANCHOR', '6') or 6))
        self._fuzzy_enabled = os.environ.get('WELQ_MUSE_FUZZY', '1') != '0'
        self._m8_cooldown_left = 0
        self._lookup_confirmed = False
        self._lookup_fail_streak = 0
        self._lookup_fail_suppress = max(1, int(os.environ.get('WELQ_MUSE_LOOKUP_FAIL_SUPPRESS', '2') or 2))
        self._lookup_cooldown_steps = max(0, int(os.environ.get('WELQ_MUSE_LOOKUP_COOLDOWN', '8') or 8))
        self._lookup_cooldown_left = 0
        self._lookup_emit_hist = []
        self._lookup_step_hist = []
        self._lookup_min_eff_ratio = float(os.environ.get('WELQ_MUSE_LOOKUP_MIN_EFF_RATIO', '0.95') or 0.95)
        # Rolling break-even M=1 guard (sampled T>0 only; greedy keeps parity path).
        self._breakeven_enabled = os.environ.get('WELQ_MUSE_BREAKEVEN', '1') != '0'
        self._breakeven_win = max(2, int(os.environ.get('WELQ_MUSE_BREAKEVEN_WIN', '4') or 4))
        self._breakeven_margin = float(os.environ.get('WELQ_MUSE_BREAKEVEN_MARGIN', '1.05') or 1.05)
        self._force_m1_env = os.environ.get('WELQ_MUSE_FALLBACK_M1', '0') == '1'
        self._dflash_hist = []
        self._m1_step_hist = []
        self._m1_step_ms = None
        self._m1_calib_done = False
        self._fallback_active = False
        # M=16 staged MR8+MR8 early-exit verification.
        self._staged_m16 = os.environ.get('WELQ_MUSE_STAGED_M16', '1') != '0'
        self._m16_lookup_native = os.environ.get('WELQ_MUSE_M16_LOOKUP_NATIVE', '1') != '0'
        self._m16_native_min_tau = float(os.environ.get('WELQ_MUSE_M16_NATIVE_MIN_TAU', '99') or 99)
        self._tau_ema = None
        dt1 = os.environ.get('WELQ_MUSE_DSPARK_T1_THRESH')
        self._dspark_t1_thresh = None if dt1 in (None, '') else float(dt1)
        self._force_m_draft = os.environ.get('WELQ_MUSE_MAX_DRAFT')
        engine.ensure_mr()
        if not getattr(engine, 'captured', False):
            engine.capture_graph()
            engine.reset_state()
        engine.capture_mr_graphs((2, 4, 8, 16) if self.max_draft > 7 else (2, 4, 8))

    # ---------------- lifecycle / calibration ----------------
    def reset_state(self):
        self.eng.reset_state()
        if self.dflash is not None:
            self.dflash.reset_context()
        self.pos = 0
        self._seq = []
        self.pending = None
        self.prompt_ids = []
        if self.lookup is not None:
            self.lookup.reset([])
        self._fallback_active = bool(self._force_m1_env)
        self._dflash_hist = []
        self._m1_step_hist = [self._m1_step_ms] if self._m1_step_ms is not None else []
        self._m8_cooldown_left = 0
        self._lookup_confirmed = False
        self._lookup_fail_streak = 0
        self._lookup_cooldown_left = 0
        self._lookup_emit_hist = []
        self._lookup_step_hist = []
        self._tau_ema = None

    @torch.no_grad()
    def calibrate_m1(self, pos=None, token=None):
        eng = self.eng
        if not (getattr(eng, 'captured', False) and getattr(eng, 'graph', None) is not None):
            return None
        if pos is None:
            pos = int(self.pos)
        if token is None:
            token = int(self.pending if self.pending is not None else 0)
        try:
            eng.pos.fill_(int(pos))
            times = []
            for i in range(4):
                eng.pre_step(int(token))
                t0 = time.perf_counter()
                eng.graph.replay()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                if i > 0:
                    times.append(dt)
            eng.pos.fill_(int(pos))
            self._m1_step_ms = float(sum(times) / max(1, len(times)))
            self._m1_step_hist = [self._m1_step_ms]
            self._m1_calib_done = True
            return self._m1_step_ms
        except Exception:
            return None

    def ensure_m1_calibrated(self, pos=None, token=None):
        if self._m1_step_ms is None or not self._m1_calib_done:
            return self.calibrate_m1(pos, token)
        return self._m1_step_ms

    def _m1_needs_calib(self):
        return bool(self._breakeven_enabled and self.dflash is not None
                    and not self._fallback_active and not self._m1_calib_done)

    # ---------------- target distribution / exact rejection ----------------
    def _sample_rows(self, logits_rows, temperature, top_p, top_k, generator):
        if temperature is None or float(temperature) <= 0.0:
            return [int(x) for x in logits_rows.argmax(dim=-1).tolist()]
        x = logits_rows.float() / float(temperature)
        V = int(x.shape[-1])
        if top_k and int(top_k) > 0 and int(top_k) < V:
            k = min(int(top_k), V)
            vv, ii = torch.topk(x, k, dim=-1)
            order = torch.argsort(vv, dim=-1, descending=True)
            vv = vv.gather(1, order); ii = ii.gather(1, order)
            pr = torch.softmax(vv, dim=-1)
            if top_p and 0.0 < float(top_p) < 1.0:
                cum = torch.cumsum(pr, dim=-1)
                mask = cum > float(top_p)
                keep = torch.ones_like(mask); keep[:, 1:] = ~mask[:, :-1]
                pr = torch.where(keep, pr, torch.zeros_like(pr))
                pr = pr / pr.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            idx = torch.multinomial(pr, 1, generator=generator)
            toks = ii.gather(1, idx).view(-1)
            return [int(v) for v in toks.tolist()]
        # general full-vocabulary path
        if top_k and int(top_k) > 0:
            k = min(int(top_k), V)
            vv, ii = torch.topk(x, k, dim=-1)
            y = torch.full_like(x, float('-inf')); y.scatter_(1, ii, vv); x = y
        if top_p and 0.0 < float(top_p) < 1.0:
            vv, ii = torch.sort(x, dim=-1, descending=True)
            pr = torch.softmax(vv, dim=-1); cum = torch.cumsum(pr, dim=-1)
            mask = cum > float(top_p)
            keep = torch.ones_like(mask); keep[:, 1:] = ~mask[:, :-1]
            pr = torch.where(keep, pr, torch.zeros_like(pr))
            pr = pr / pr.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            idx = torch.multinomial(pr, 1, generator=generator)
            toks = ii.gather(1, idx).view(-1)
            return [int(v) for v in toks.tolist()]
        probs = torch.softmax(x, dim=-1)
        toks = torch.multinomial(probs, 1, generator=generator).view(-1)
        return [int(v) for v in toks.tolist()]

    def _topk_support(self, logits_rows, temperature, top_p, top_k):
        x = logits_rows.float()
        if temperature and float(temperature) > 0:
            x = x / float(temperature)
        k = min(int(top_k), int(x.shape[-1]))
        vv, ii = torch.topk(x, k, dim=-1)
        order = torch.argsort(vv, dim=-1, descending=True)
        vv = vv.gather(1, order); ii = ii.gather(1, order)
        pr = torch.softmax(vv, dim=-1)
        if top_p and 0.0 < float(top_p) < 1.0:
            cum = torch.cumsum(pr, dim=-1)
            mask = cum > float(top_p)
            keep = torch.ones_like(mask); keep[:, 1:] = ~mask[:, :-1]
            pr = torch.where(keep, pr, torch.zeros_like(pr))
            pr = pr / pr.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        return ii, pr

    def _verify_logits(self, logits_m, drafts_cmp, has_bonus_row, temperature, top_p,
                       top_k, generator):
        """Exact verification of point-mass drafts against target rows.

        Returns (accepted_count, rejected, bonus).  When rejected, bonus is the target
        residual draw at the first rejected row; when all drafts are accepted and
        has_bonus_row, bonus is a draw from target row len(drafts_cmp).  Supports
        rows == len(drafts_cmp) (stage A: no bonus row) and rows == len(drafts_cmp)+1.
        """
        L = len(drafts_cmp)
        sampled = bool(temperature is not None and float(temperature) > 0.0)
        if not sampled:
            toks = [int(x) for x in logits_m.argmax(dim=-1).tolist()]
            for i in range(L):
                if toks[i] != int(drafts_cmp[i]):
                    return i, True, int(toks[i])
            if has_bonus_row:
                return L, False, int(toks[L])
            return L, False, None
        if top_k and int(top_k) > 0 and int(top_k) < int(logits_m.shape[-1]):
            ii, pr = self._topk_support(logits_m, temperature, top_p, top_k)
            dev = pr.device
            if L > 0:
                d = torch.tensor([int(x) for x in drafts_cmp], dtype=torch.long, device=dev)
                eq = (ii[:L] == d[:, None])
                found = eq.any(dim=-1)
                match_pos = eq.to(torch.int64).argmax(dim=-1)
                p_d = torch.where(found, pr[:L].gather(1, match_pos[:, None]).squeeze(1),
                                  torch.zeros((L,), dtype=pr.dtype, device=dev))
                us = torch.rand(L + 1, device=dev, generator=generator)
                mask_host = (us[:L] < p_d).tolist()
                bad = next((i for i, ok in enumerate(mask_host) if not ok), None)
                if bad is not None:
                    prb = pr[bad].clone()
                    prb = prb.masked_fill(ii[bad] == d[bad], 0.0)
                    if float(prb.sum().item()) <= 1e-12:
                        prb = pr[bad]
                    j = int(torch.multinomial(prb, 1, generator=generator).item())
                    return bad, True, int(ii[bad, j].item())
            if has_bonus_row:
                j = int(torch.multinomial(pr[L], 1, generator=generator).item())
                return L, False, int(ii[L, j].item())
            return L, False, None
        # fallback: vectorized sample-and-match (exact residual conditional on mismatch)
        samples = self._sample_rows(logits_m, temperature, top_p, top_k, generator)
        for i in range(L):
            if samples[i] != int(drafts_cmp[i]):
                return i, True, int(samples[i])
        if has_bonus_row:
            return L, False, int(samples[L])
        return L, False, None

    def _verify_batch(self, inputs, drafts, pos0, temperature, top_p, top_k, generator):
        M = len(inputs); K = len(drafts)
        self.eng.batch_forward(inputs, pos0)
        acc, rejected, bonus = self._verify_logits(
            self.eng.mr_logits[:M], drafts, True, temperature, top_p, top_k, generator)
        P = acc + 1 if rejected else K + 1
        taps = None
        if self.eng.capture_taps:
            taps = self.eng.mr_tap[:, :P].permute(1, 0, 2).contiguous()
        self.eng.commit_mr_batch(pos0, P)
        return acc, P, int(bonus), taps

    def _verify_staged(self, inputs, drafts, pos0, temperature, top_p, top_k, generator):
        """M=9..16 verify as MR8 stage A + early-exit MR8 stage B.

        Stage A = inputs[:8] = [pending, d0..d6] verifies drafts d0..d7 (8 rows; row7
        predicts d7).  If any of d0..d7 is rejected the second MR8 pass is skipped
        entirely (saves ~half verify cost).  If all 8 are accepted, rows 0..7 are
        committed and stage B runs inputs[8:] = [d7, d8..] at pos0+8 for the remaining
        drafts + bonus.  Target math is identical to a full batch verify.
        """
        eng = self.eng; K = len(drafts); M = len(inputs)
        assert M > 8 and K > 7
        tA_inputs = inputs[:8]
        eng.batch_forward(tA_inputs, pos0)
        accA, rejA, bonusA = self._verify_logits(
            eng.mr_logits[:8], drafts[:8], False, temperature, top_p, top_k, generator)
        tapsA = None
        if eng.capture_taps:
            tapsA = eng.mr_tap[:, :8].permute(1, 0, 2).contiguous()
        if rejA:
            P = accA + 1
            eng.commit_mr_batch(pos0, P)
            return accA, P, int(bonusA), (tapsA[:P] if tapsA is not None else None)
        # all first 8 drafts accepted: commit stage A rows and run stage B
        eng.commit_mr_batch(pos0, 8)
        # stage B: inputs[8:] = [d7, d8..d_{K-1}] (length K-7), rows K-7+1 = K-6
        b_inputs = list(inputs[8:])
        if len(b_inputs) < 2:
            b_inputs = b_inputs + [b_inputs[0]]
        eng.batch_forward(b_inputs, pos0 + 8)
        dB = drafts[8:K]
        RB = len(dB) + 1  # valid rows in b_inputs: len(dB) drafts + bonus row
        accB, rejB, bonusB = self._verify_logits(
            eng.mr_logits[:RB], dB, True, temperature, top_p, top_k, generator)
        P_B = (accB + 1) if rejB else (len(dB) + 1)
        P = 8 + P_B
        tapsB = None
        if eng.capture_taps:
            tapsB = eng.mr_tap[:, :P_B].permute(1, 0, 2).contiguous()
        eng.commit_mr_batch(pos0 + 8, P_B)
        taps = None
        if tapsA is not None:
            taps = torch.cat([tapsA, tapsB], dim=0) if tapsB is not None else tapsA
        return 8 + accB, P, int(bonusB), taps

    # ---------------- Lookup ladder / probe ----------------
    def _lookup_probe(self, pending, neural_draft=None):
        if self.lookup is None or getattr(self.lookup, 'mode', 'off') == 'off':
            return None, 0, False, 0
        if int(getattr(self, '_lookup_cooldown_left', 0) or 0) > 0:
            return None, 0, False, 0
        cold0 = int(getattr(self, '_m8_cooldown_left', 0) or 0) > 0
        maxk = max(1, int(self.lookup_burst_draft))
        if (not cold0) and getattr(self, '_lookup_confirmed', False):
            maxk = max(maxk, int(getattr(self, 'lookup_confirmed_draft', maxk) or maxk))
        li = self.lookup.propose(pending, neural_draft=neural_draft, max_k=maxk)
        info = self.lookup.last_info or {}
        is_fuzzy = False
        if li is None and self._fuzzy_enabled:
            # Edit-tolerant suffix fallback: exact anchor >=6 in history before pending;
            # skips one substituted token; point-mass drafts stay target-verified.
            try:
                seq = self.lookup._seq
                rr = self.lookup.matcher.query_raw(seq, int(maxk) + 1)
            except Exception:
                rr = None
            if rr is not None:
                toks, mlen = rr
                if int(mlen) >= int(self._fuzzy_min_anchor) and len(toks) >= 2:
                    fz = [int(x) for x in toks[1:1 + int(maxk)]]
                    if fz:
                        from .lookup import LookupInfo
                        li = LookupInfo(tokens=fz, matched=int(mlen), strength='strong',
                                        fused='lookup', width=len(fz))
                        self.lookup.last_info = dict(n=int(mlen), cont=len(fz) + 1,
                                                     strength='strong', fused='lookup',
                                                     k=maxk, tokens=list(fz), fuzzy=True)
                        info = self.lookup.last_info
                        is_fuzzy = True
        if li is None:
            return None, 0, False, 0
        info = self.lookup.last_info or {}
        matched = int(info.get('n', getattr(li, 'matched', 0)) or 0)
        strength = getattr(li, 'strength', None)
        is_fuzzy = bool(is_fuzzy or info.get('fuzzy'))
        strong6 = bool(strength == 'strong' and matched >= 6)
        strong_small = bool((strength == 'strong' and matched >= 3) or
                            (strength == 'medium_agree' and matched >= 3))
        if not (strong6 or strong_small):
            return None, 0, False, matched
        cold = int(self._m8_cooldown_left or 0) > 0
        if strong6:
            if is_fuzzy:
                # Fuzzy matches never jump to M8 unless a prior full hit confirmed.
                width = (self.lookup_burst_draft
                         if (not cold and self._lookup_confirmed)
                         else min(3, self.lookup_burst_draft))
            else:
                if not cold and self._lookup_confirmed:
                    width = max(self.lookup_burst_draft, self.lookup_confirmed_draft)
                elif not cold:
                    width = self.lookup_burst_draft
                else:
                    width = min(3, self.lookup_burst_draft)
        else:
            width = min(3, self.lookup_burst_draft)
        width = max(0, min(int(width), len(li.tokens), self.max_draft))
        if width <= 0:
            return None, 0, False, matched
        li.width = width
        return li, width, is_fuzzy, matched

    def _effective_dspark_thresh(self, temperature):
        if self.dspark_thresh is None:
            return None
        if temperature and float(temperature) > 0 and self._dspark_t1_thresh is not None:
            return float(self._dspark_t1_thresh)
        return float(self.dspark_thresh)

    # ---------------- target M=1 fallback ----------------
    def _run_target_m1(self, pending, pos0, temperature, top_p, top_k, generator):
        t0 = time.perf_counter()
        sampled = bool(temperature is not None and float(temperature) > 0.0)
        eng = self.eng
        eng.pos.fill_(int(pos0))
        eng.pre_step(int(pending))
        tv = time.perf_counter()
        eng.graph.replay()
        if sampled:
            nxt = self._sample_rows(eng.logits.unsqueeze(0), temperature, top_p, top_k,
                                    generator)[0]
        else:
            nxt = int(eng.logits.argmax().item())
        verify_ms = (time.perf_counter() - tv) * 1000.0
        step_ms = (time.perf_counter() - t0) * 1000.0
        emitted = [int(pending)]
        self.pos = pos0 + 1
        self.pending = int(nxt)
        self._seq.extend(emitted)
        lk = {}
        if self.lookup is not None:
            self.lookup.update_round(accepted=0, proposed=0)
            self.lookup.append(emitted)
            lk = self.lookup.stats()
        if self._m1_step_ms is None:
            self._m1_step_ms = step_ms
            self._m1_step_hist = [step_ms]
        rec = dict(accepted_drafts=0, emitted=1, bonus=int(nxt), K_drafted=0, M=1,
                   rows_batch=1, rows_round=1, conf=1.0, draft_ms=0.0,
                   verify_ms=round(verify_ms, 4), sample_ms=0.0,
                   step_ms=round(step_ms, 4), tau=1, sampled=sampled,
                   suffix_source='target_m1',
                   lookup_rounds=int(lk.get('rounds', 0)), lookup_copy_hits=int(lk.get('copy_hits', 0)),
                   lookup_misses=max(0, int(lk.get('rounds', 0)) - int(lk.get('copy_hits', 0))),
                   lookup_accepted=int(lk.get('accepted', 0)),
                   lookup_calls=int(lk.get('lookup_calls', 0)))
        self.stats.append(rec)
        return emitted, rec

    # ---------------- guard / cooldown ----------------
    def _trigger_m1_fallback(self):
        self._fallback_active = True
        self._dflash_hist = []

    def _update_lookup_state(self, suffix_source, acc, drafted, emitted=0, step_ms=0.0):
        if int(getattr(self, '_m8_cooldown_left', 0) or 0) > 0:
            self._m8_cooldown_left = int(self._m8_cooldown_left) - 1
        if int(getattr(self, '_lookup_cooldown_left', 0) or 0) > 0:
            self._lookup_cooldown_left = int(self._lookup_cooldown_left) - 1
        is_lk = suffix_source in ('lookup', 'agree')
        if is_lk and int(drafted) > 0:
            hist = getattr(self, '_lookup_emit_hist', None)
            if hist is None:
                hist = []; self._lookup_emit_hist = hist
            shist = getattr(self, '_lookup_step_hist', None)
            if shist is None:
                shist = []; self._lookup_step_hist = shist
            hist.append(int(emitted)); shist.append(float(step_ms))
            if len(hist) > 8:
                del hist[:-8]
            if len(shist) > 8:
                del shist[:-8]
            if int(acc) == 0:
                self._lookup_fail_streak = int(getattr(self, '_lookup_fail_streak', 0)) + 1
                if self._lookup_fail_streak >= int(getattr(self, '_lookup_fail_suppress', 2) or 2):
                    self._lookup_fail_streak = 0
                    self._lookup_cooldown_left = int(getattr(self, '_lookup_cooldown_steps', 8) or 8)
                    self._lookup_confirmed = False
            else:
                self._lookup_fail_streak = 0
            if len(hist) >= 3 and self._m1_step_ms:
                avg_e = sum(hist[-3:]) / 3.0
                avg_s = sum(shist[-3:]) / 3.0
                eff_tps = 1000.0 * avg_e / max(avg_s, 1e-6)
                m1_tps = 1000.0 / float(self._m1_step_ms)
                if eff_tps < m1_tps * float(getattr(self, '_lookup_min_eff_ratio', 0.95) or 0.95):
                    self._lookup_cooldown_left = max(int(getattr(self, '_lookup_cooldown_steps', 8) or 8), 12)
                    self._lookup_emit_hist = []
                    self._lookup_step_hist = []
                    self._lookup_confirmed = False
                    self._lookup_fail_streak = 0
        if not self._lookup_confirm:
            return
        if is_lk and int(drafted) > 0:
            if int(acc) >= int(drafted):
                self._lookup_confirmed = True
            elif int(drafted) >= 7 and int(acc) <= 1:
                self._lookup_confirmed = False
                self._m8_cooldown_left = int(self._m8_cooldown_steps)
            elif int(acc) == 0:
                self._lookup_confirmed = False

    def _update_guard(self, rec, suffix_source, acc, drafted, emitted, sampled):
        if not sampled:
            return
        # Keep running tau EMA for the optional native-M16 heuristic.
        if drafted > 0:
            tau = float(emitted)
            self._tau_ema = tau if self._tau_ema is None else 0.75 * self._tau_ema + 0.25 * tau
        if (not self._breakeven_enabled) or self.dflash is None or self._fallback_active:
            return
        if suffix_source not in ('dflash2', 'dflash', 'dflash2_staged') or int(drafted) <= 0:
            return
        if self._m1_step_ms is None:
            return
        if float(rec.get('draft_ms', 0.0) or 0.0) > 100.0:
            # one-time cold draft-graph capture; do not poison the rolling window
            return
        self._dflash_hist.append((float(rec.get('step_ms', 0.0)), int(emitted),
                                  int(acc), int(drafted), float(rec.get('verify_ms', 0.0)),
                                  float(rec.get('draft_ms', 0.0))))
        win = max(2, int(self._breakeven_win or 12))
        if len(self._dflash_hist) > max(win, 16):
            del self._dflash_hist[:-max(win, 16)]
        if len(self._dflash_hist) >= win:
            recent = self._dflash_hist[-win:]
            mean_step = sum(x[0] for x in recent) / float(win)
            mean_emit = sum(x[1] for x in recent) / float(win)
            margin = float(self._breakeven_margin or 1.05)
            if mean_step > mean_emit * float(self._m1_step_ms) * margin:
                self._trigger_m1_fallback()

    # ---------------- prefill ----------------
    @torch.no_grad()
    def prefill_cached(self, ids, chunk_size=256, cache=None, sync=True, sample=False,
                       temperature=0.0, top_p=0.95, top_k=0, generator=None, **kw):
        ids = [int(x) for x in ids]
        self.reset_state()
        T = len(ids)
        _offload = bool(T > 16 and self.dflash is not None and hasattr(self.dflash, 'offload_draft_weights'))
        if _offload:
            self.dflash.offload_draft_weights()
        try:
            if T <= self.eng.max_ctx and self.eng.kv_mode == 0 and getattr(self.eng, 'embed_host', False):
                logits, taps = self.eng.prefill_layer_major(ids, capture_taps=self.eng.capture_taps)
                if taps is not None and self.dflash is not None:
                    positions = torch.arange(T, dtype=torch.long, device=self.eng.dev)
                    self.dflash.append_context_batch(taps, positions)
                    del taps
                sample_t = logits.detach().float()
            else:
                pos = 0; last_n = 0; taps_all = None
                if self.eng.capture_taps and self.dflash is not None:
                    taps_all = torch.empty((T, 5, self.eng.H), dtype=torch.bfloat16, device=self.eng.dev)
                while pos < T:
                    chunk = ids[pos:min(T, pos + 8)]
                    n = len(chunk)
                    if n == 1:
                        self.eng.batch_forward([chunk[0], chunk[0]], pos)
                        n_proc = 1
                    else:
                        self.eng.batch_forward(chunk, pos)
                        n_proc = n
                    self.eng.commit_mr_batch(pos, n_proc)
                    if taps_all is not None:
                        taps_all[pos:pos + n_proc].copy_(self.eng.mr_tap[:, :n_proc].permute(1, 0, 2))
                    last_n = n_proc
                    pos += n_proc
                if taps_all is not None and self.dflash is not None:
                    positions = torch.arange(T, dtype=torch.long, device=self.eng.dev)
                    self.dflash.append_context_batch(taps_all, positions)
                    del taps_all
                sample_t = self.eng.mr_logits[last_n - 1]
        finally:
            if _offload:
                self.dflash.reload_draft_weights()
        if sample:
            probs = filtered_probs(sample_t, temperature, top_p, top_k)
            self.pending = int(torch.multinomial(probs, 1, generator=generator).item())
        else:
            self.pending = int(sample_t.argmax().item())
        if sync:
            torch.cuda.synchronize()
        self.pos = T
        self.prompt_ids = ids
        self._seq = list(ids)
        if self.lookup is not None:
            self.lookup.reset(ids)
        if self._m1_needs_calib():
            self.calibrate_m1(self.pos, self.pending)
        return self.pending

    def prefill(self, ids, chunk_size=256, sync=True, **kw):
        return self.prefill_cached(ids, chunk_size=chunk_size, cache=None, sync=sync, sample=False)

    # ---------------- speculation step ----------------
    @torch.no_grad()
    def step(self, temperature=0.0, top_p=0.95, top_k=0, generator=None):
        t0 = time.perf_counter()
        pending = int(self.pending); pos0 = int(self.pos)
        sampled = bool(temperature is not None and float(temperature) > 0.0)
        if self._m1_needs_calib():
            self.calibrate_m1(pos0, pending)
        li = None; width = 0; matched = 0
        df_drafts = None; confs = None; draft_ms = 0.0
        draft_start = time.perf_counter()
        # FIRST: zero-cost exact Lookup proposal (strong >=6) before any neural draft.
        if self.lookup is not None:
            li, width, _fz, matched = self._lookup_probe(pending, neural_draft=None)
        if li is None and self.dflash is not None and not self._fallback_active:
            df_drafts, confs = self.dflash.draft(pending, pos0)
            draft_ms = self.dflash.last_draft_ms
            if self.lookup is not None:
                li2, width2, _fz2, matched2 = self._lookup_probe(pending, neural_draft=df_drafts)
                if li2 is not None:
                    li = li2; width = width2; matched = matched2
        if li is not None:
            K = max(1, min(int(width), len(li.tokens), self.max_draft))
            drafts = [int(x) for x in li.tokens[:K]]
            K = len(drafts)
            suffix = li.fused if li.fused in ('lookup', 'agree') else 'lookup'
            draft_ms = (time.perf_counter() - draft_start) * 1000.0 if df_drafts is None else draft_ms
        elif self.dflash is not None and not self._fallback_active:
            thresh = self._effective_dspark_thresh(temperature)
            if thresh is not None:
                K = self.dflash.select_k(confs, thresh, self.max_draft)
            else:
                K = self.max_draft
            K = max(1, min(int(K), self.max_draft, len(df_drafts)))
            drafts = [int(x) for x in df_drafts[:K]]
            K = len(drafts)
            suffix = 'dflash2'
        else:
            return self._run_target_m1(pending, pos0, temperature, top_p, top_k, generator)
        inputs = [pending] + drafts
        K = len(drafts)
        tv = time.perf_counter()
        use_staged = False
        if len(inputs) > 8 and self._staged_m16:
            if suffix in ('lookup', 'agree') and self._m16_lookup_native:
                use_staged = False
            elif (self._tau_ema is not None and self._tau_ema >= self._m16_native_min_tau):
                use_staged = False
            else:
                use_staged = True
        if use_staged:
            acc, P, bonus, taps = self._verify_staged(inputs, drafts, pos0, temperature,
                                                      top_p, top_k, generator)
        else:
            acc, P, bonus, taps = self._verify_batch(inputs, drafts, pos0, temperature,
                                                     top_p, top_k, generator)
        verify_ms = (time.perf_counter() - tv) * 1000.0
        emitted = inputs[:P]
        if taps is not None and self.dflash is not None and not self._fallback_active:
            positions = torch.arange(pos0, pos0 + P, dtype=torch.long, device=self.eng.dev)
            self.dflash.append_context_batch(taps, positions)
        self.pos = pos0 + P
        self.pending = int(bonus)
        self._seq.extend(emitted)
        step_ms = (time.perf_counter() - t0) * 1000.0
        lk = {}
        if self.lookup is not None:
            self.lookup.update_round(accepted=int(acc), proposed=int(K))
            self.lookup.append(emitted)
            lk = self.lookup.stats()
        conf = float(confs[K - 1]) if confs is not None and len(confs) >= max(1, K) else 1.0
        rec = dict(accepted_drafts=int(acc), emitted=len(emitted), bonus=int(bonus),
                   K_drafted=int(K), M=len(inputs), rows_round=int(P),
                   rows_batch=int(P), conf=conf, draft_ms=round(draft_ms, 4),
                   verify_ms=round(verify_ms, 4), sample_ms=0.0,
                   step_ms=round(step_ms, 4), tau=len(emitted), sampled=bool(sampled),
                   spec_mode=self.spec_mode, suffix_source=suffix,
                   staged_m16=bool(use_staged),
                   lookup_rounds=int(lk.get('rounds', 0)), lookup_copy_hits=int(lk.get('copy_hits', 0)),
                   lookup_misses=max(0, int(lk.get('rounds', 0)) - int(lk.get('copy_hits', 0))),
                   lookup_accepted=int(lk.get('accepted', 0)),
                   lookup_calls=int(lk.get('lookup_calls', 0)))
        self.stats.append(rec)
        self._update_lookup_state(suffix, int(acc), int(K), len(emitted), float(rec.get('step_ms', 0.0)))
        self._update_guard(rec, suffix, int(acc), int(K), len(emitted), sampled)
        return emitted, rec

    @torch.no_grad()
    def step_sampled(self, temperature=1.0, top_p=0.95, top_k=64, generator=None):
        return self.step(temperature=temperature, top_p=top_p, top_k=top_k, generator=generator)

__all__ = ['MuseDFlash2', 'MuseDFlashSession', 'filtered_probs']
