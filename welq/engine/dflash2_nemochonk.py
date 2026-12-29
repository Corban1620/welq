"""Native INT8 TensorFold DFlash-2 drafter for NemoChonk-95B.

Weights are kept in the per-row INT8 TensorFold pack on the GPU (no FP16
materialisation); the 5-layer block forward uses the zero-spill MR int8 GEMV
kernels and the target INT6 LM head is evaluated with the multi-row v2 GEMV.
Draft blocks are captured in a shared-pool CUDA graph for M=4 (3 draft slots)
and M=8 (7 draft slots).  Context K/V come from the target's static
block_readout tap ring at layers [0,10,19,29,39] and are updated by the target
verifier/prefill outside the graph.
"""
from __future__ import annotations
import base64, json, math, os, time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open

TAP_LAYERS = [0, 10, 19, 29, 39]
WINDOW = 4096
BLOCK = 16
MASK_ID = 999
HIDDEN = 3072
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
INTER = 12288
GROUPS = HIDDEN // 16
KERNEL = 4
EPS = 1e-6
THETA = 10000.0


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


class NemoChonkDFlash2:
    def __init__(self, engine, pack_dir, verbose: bool = False):
        self.eng = engine
        self.dev = engine.dev
        self.verbose = verbose
        if (hasattr(engine, 'reserve_for_dflash')
                and os.environ.get('WELQ_DFLASH_RESERVE', '1') != '0'):
            engine.reserve_for_dflash(verbose=verbose)
        p = Path(pack_dir)
        self.pack_dir = p
        self.layers = []
        self.ctx_k = torch.zeros((5, KV_HEADS, WINDOW, HEAD_DIM), dtype=torch.float32, device=self.dev)
        self.ctx_v = torch.zeros((5, KV_HEADS, WINDOW, HEAD_DIM), dtype=torch.float32, device=self.dev)
        self.ctx_pos = torch.full((WINDOW,), -100000, dtype=torch.int32, device=self.dev)
        self.ctx_len = 0
        self.ring = engine.ensure_taps_ring()
        engine.capture_dflash_taps = True
        inv = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32, device=self.dev) / HEAD_DIM))
        self.inv_freq = inv.contiguous()
        self._load(p)
        self._emb_pin = torch.empty(HIDDEN, dtype=torch.float32).pin_memory()
        self.sl_ids_i32, self.sl_ids_i64 = self._build_shortlist(engine)
        self.sl_K = int(self.sl_ids_i32.numel())
        self._graphs = {}
        self._inputs = {}
        self._rr_cache = {}
        self.last_timing = {}
        self.last_raw_top1 = []
        self.last_state = None
        self._mask_emb = engine.embed_cpu[int(MASK_ID)].to(self.dev, dtype=torch.float32).contiguous()
        self._ingest_graphs = {}
        self._init_ingest_graphs()
        if verbose:
            print(f'[dflash2-int8] loaded {p} layers={len(self.layers)} native_int8', flush=True)

    def _build_shortlist(self, engine):
        """Exact 65,536-entry TensorFold draft shortlist.

        Mirrors ascii_shortlist.zig: all 1,000 special tokens + raw byte tokens
        (IDs 0..1255), then UTF-8 BPE entries in tekken.json rank order whose
        decoded codepoints are ASCII, Latin-1/Extended, or punctuation/arrows/
        math (U+2000..U+22FF), with remaining slots filled in BPE rank order.
        Keeping the official 65,536 width preserves the selector/shortlist
        contract while halving the draft lm_head gather versus 123,679 ASCII."""
        shortlist_len = 65536
        p = Path(engine.ckpt) / 'tekken.json'
        try:
            d = json.loads(p.read_text())
            vocab_size = int(engine.cfg.vocab_size)
            dcfg = d.get('config', {}) or {}
            num_special = int(d.get('default_num_special_tokens',
                                    dcfg.get('default_num_special_tokens', 1000)) or 1000)
            base_end = min(1256, vocab_size)
            out = list(range(base_end))
            used = set(out)
            def allowed(raw):
                try:
                    txt = raw.decode('utf-8')
                except Exception:
                    return False
                for ch in txt:
                    cp = ord(ch)
                    if cp < 0x80:
                        continue
                    if 0x00A0 <= cp <= 0x024F or 0x2000 <= cp <= 0x22FF:
                        continue
                    return False
                return True
            for e in d.get('vocab', []):
                if len(out) >= shortlist_len:
                    break
                tid = num_special + int(e['rank'])
                if tid >= vocab_size or tid in used:
                    continue
                try:
                    raw = base64.b64decode(e['token_bytes'])
                except Exception:
                    continue
                if allowed(raw):
                    out.append(tid); used.add(tid)
            tid = base_end
            while len(out) < shortlist_len and tid < vocab_size:
                if tid not in used:
                    out.append(tid); used.add(tid)
                tid += 1
            out = out[:shortlist_len]
            out.sort()
            if len(out) < 2:
                raise RuntimeError('empty shortlist')
        except Exception:
            out = list(range(min(65536, int(engine.cfg.vocab_size))))
        i32 = torch.tensor(out, dtype=torch.int32, device=self.dev)
        i64 = torch.tensor(out, dtype=torch.int64, device=self.dev)
        return i32.contiguous(), i64.contiguous()

    # ------------------------------------------------------------------ loading
    def _load_lin8(self, f, prefix):
        q = f.get_tensor('welq.' + prefix + '.q').to(self.dev, dtype=torch.int8).contiguous()
        s = f.get_tensor('welq.' + prefix + '.s').to(self.dev, dtype=torch.float16).contiguous()
        M, N = int(q.shape[0]), int(q.shape[1])
        return dict(q=q, s=s, M=M, N=N)

    def _load(self, p: Path):
        sf = p / 'model_int8.safetensors'
        with safe_open(str(sf), framework='pt', device='cpu') as f:
            self.fc = self._load_lin8(f, 'fc.weight')
            self.hidden_norm = f.get_tensor('welq.hidden_norm.weight').to(self.dev, dtype=torch.float32)
            self.norm = f.get_tensor('welq.norm.weight').to(self.dev, dtype=torch.float32)
            layers = []
            for i in range(5):
                pre = f'layers.{i}.'
                d = {}
                d['input_ln'] = f.get_tensor('welq.' + pre + 'input_layernorm.weight').to(self.dev, dtype=torch.float32)
                d['post_ln'] = f.get_tensor('welq.' + pre + 'post_attention_layernorm.weight').to(self.dev, dtype=torch.float32)
                d['q_norm'] = f.get_tensor('welq.' + pre + 'self_attn.q_norm.weight').to(self.dev, dtype=torch.float32)
                d['k_norm'] = f.get_tensor('welq.' + pre + 'self_attn.k_norm.weight').to(self.dev, dtype=torch.float32)
                d['q_w'] = self._load_lin8(f, pre + 'self_attn.q_proj.weight')
                d['k_w'] = self._load_lin8(f, pre + 'self_attn.k_proj.weight')
                d['v_w'] = self._load_lin8(f, pre + 'self_attn.v_proj.weight')
                d['o_w'] = self._load_lin8(f, pre + 'self_attn.o_proj.weight')
                d['gate_w'] = self._load_lin8(f, pre + 'mlp.gate_proj.weight')
                d['up_w'] = self._load_lin8(f, pre + 'mlp.up_proj.weight')
                d['down_w'] = self._load_lin8(f, pre + 'mlp.down_proj.weight')
                d['attn_proj'] = f.get_tensor('welq.' + pre + 'attention_conv.kernel_projection.weight').to(self.dev, dtype=torch.float32).to(torch.float16).contiguous()
                d['attn_base'] = f.get_tensor('welq.' + pre + 'attention_conv.base_kernel').to(self.dev, dtype=torch.float32).contiguous()
                d['mlp_proj'] = f.get_tensor('welq.' + pre + 'mlp_conv.kernel_projection.weight').to(self.dev, dtype=torch.float32).to(torch.float16).contiguous()
                d['mlp_base'] = f.get_tensor('welq.' + pre + 'mlp_conv.base_kernel').to(self.dev, dtype=torch.float32).contiguous()
                d['idx'] = i
                layers.append(d)
            self.layers = layers
        self.use_selector = os.environ.get('WELQ_DF2_SELECTOR', '0') == '1'
        self._rank32 = torch.arange(32, dtype=torch.long, device=self.dev)
        if self.use_selector:
            with safe_open(str(sf), framework='pt', device='cpu') as f:
                self.pred_q = f.get_tensor('welq.candidate_selector.predecessor_codebook.q').to(self.dev, dtype=torch.int8).contiguous()
                self.pred_s = f.get_tensor('welq.candidate_selector.predecessor_codebook.s').to(self.dev, dtype=torch.float32).contiguous()
                self.succ_q = f.get_tensor('welq.candidate_selector.successor_codebook.q').to(self.dev, dtype=torch.int8).contiguous()
                self.succ_s = f.get_tensor('welq.candidate_selector.successor_codebook.s').to(self.dev, dtype=torch.float32).contiguous()
                self.hproj = f.get_tensor('welq.candidate_selector.hidden_projection.weight').to(self.dev, dtype=torch.float32).contiguous()

    # ------------------------------------------------------------------ helpers
    def _lin8_fdot(self, d: dict, x: torch.Tensor, mr: int, B: int):
        N = int(x.shape[1])
        if B == mr:
            xc = x if x.is_contiguous() else x.contiguous()
        else:
            xc = torch.zeros((mr, N), dtype=torch.float32, device=self.dev)
            xc[:B].copy_(x)
        y = torch.empty((mr, d['M']), dtype=torch.float32, device=self.dev)
        # tiled fdot2 path is ~1.5-2x faster than the scalar v2 kernel on gfx1201 and
        # matches the MR=8 kernel already used for wider draft blocks.
        self.eng.ext.int8_fdot2_mr_tiled(d['q'], d['s'], xc, y, d['M'], N, mr)
        return y if B == mr else y[:B]

    def _lin8_rows(self, d: dict, x: torch.Tensor) -> torch.Tensor:
        n = int(x.shape[0]); N = int(x.shape[1])
        if n <= 0:
            return torch.empty((0, d['M']), dtype=torch.float32, device=self.dev)
        out = torch.empty((n, d['M']), dtype=torch.float32, device=self.dev)
        step = 16
        for s0 in range(0, n, step):
            b = min(step, n - s0)
            mr = 2 if b <= 2 else (4 if b <= 4 else (8 if b <= 8 else 16))
            xb = x[s0:s0 + b].contiguous()
            if b == mr:
                xp = xb
            else:
                xp = torch.zeros((mr, N), dtype=torch.float32, device=self.dev)
                xp[:b].copy_(xb)
            y = torch.empty((mr, d['M']), dtype=torch.float32, device=self.dev)
            self.eng.ext.int8_fdot2_mr_tiled(d['q'], d['s'], xp, y, d['M'], N, mr)
            out[s0:s0 + b].copy_(y[:b])
        return out

    def _linear_bf16(self, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.to(torch.bfloat16), w).float()

    def _linear_f16_dot(self, w: torch.Tensor, x: torch.Tensor, mr: int, B: int) -> torch.Tensor:
        M, N = int(w.shape[0]), int(w.shape[1])
        if B == mr:
            xc = x if x.is_contiguous() else x.contiguous()
        else:
            xc = torch.zeros((mr, N), dtype=torch.float32, device=self.dev)
            xc[:B].copy_(x)
        y = torch.empty((mr, M), dtype=torch.float32, device=self.dev)
        self.eng.ext.half_fdot2_mr(w, xc, y, M, N, mr)
        return y if B == mr else y[:B]

    def _rmsnorm_k(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        rows, N = int(x.shape[0]), int(x.shape[1])
        out = torch.empty((rows, N), dtype=torch.float32, device=self.dev)
        self.eng.ext.df2_rmsnorm(x.contiguous(), w, out, rows, N, float(EPS))
        return out

    def _rope(self, x: torch.Tensor, positions: torch.Tensor, cos=None, sin=None) -> torch.Tensor:
        # x [B, heads, head_dim], positions [B] float32
        if cos is None or sin is None:
            ang = positions.float()[:, None, None] * self.inv_freq[None, None, :]
            cos = ang.cos(); sin = ang.sin()
        x1 = x[..., :HEAD_DIM // 2].float(); x2 = x[..., HEAD_DIM // 2:].float()
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return torch.cat([o1, o2], dim=-1)

    def _conv_prepare(self, h: torch.Tensor, proj_w: torch.Tensor, base: torch.Tensor, mr: int = 0):
        B, H = int(h.shape[0]), int(h.shape[1])
        if mr:
            dyn = self._linear_f16_dot(proj_w, h, mr, B).view(B, 2, KERNEL, GROUPS).contiguous()
        else:
            dyn = self._linear_bf16(proj_w, h).view(B, 2, KERNEL, GROUPS).contiguous()
        out = torch.empty((B, H), dtype=torch.float32, device=self.dev)
        self.eng.ext.df2_conv(h.contiguous(), dyn, base, h, out, B, H, 0, 0)
        return out, dyn

    def _conv_finish(self, h: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor,
                     residual: torch.Tensor) -> torch.Tensor:
        B, H = int(h.shape[0]), int(h.shape[1])
        out = torch.empty((B, H), dtype=torch.float32, device=self.dev)
        self.eng.ext.df2_conv(h.contiguous(), dyn, base, residual.contiguous(), out, B, H, 1, 1)
        return out

    # ------------------------------------------------------------------ context
    def _ingest_body_static(self, count: int, ringbuf: torch.Tensor,
                            pos_i: torch.Tensor):
        """Context-ingest ops on static ring/position buffers (CUDA-graph safe)."""
        feat = ringbuf.permute(1, 0, 2).reshape(count, 5 * HIDDEN).float().contiguous()
        c = self._lin8_rows(self.fc, feat)
        c = _rms_norm(c, self.hidden_norm).to(torch.float32)
        positions = pos_i.float()
        idx = torch.remainder(pos_i.to(torch.long), WINDOW)
        ang = positions[:, None, None] * self.inv_freq[None, None, :]
        cos = ang.cos(); sin = ang.sin()
        for li, d in enumerate(self.layers):
            k = self._lin8_rows(d['k_w'], c).view(count, KV_HEADS, HEAD_DIM)
            v = self._lin8_rows(d['v_w'], c).view(count, KV_HEADS, HEAD_DIM)
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + EPS) * d['k_norm']
            if li != 4:
                k = self._rope(k, positions, cos, sin)
            self.ctx_k[li].index_copy_(1, idx, k.permute(1, 0, 2).contiguous())
            self.ctx_v[li].index_copy_(1, idx, v.permute(1, 0, 2).contiguous())
        self.ctx_pos.index_copy_(0, idx, pos_i)

    def _init_ingest_graphs(self):
        """Capture per-count (1..8) context-ingest graphs in the shared pool."""
        if self._ingest_graphs:
            return
        dev = self.dev
        pool = getattr(self.eng, '_graph_pool', None)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self.eng._graph_pool = pool
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        for count in (1, 2, 3, 4, 5, 6, 7, 8):
            ringbuf = torch.zeros((5, count, HIDDEN), dtype=torch.bfloat16, device=dev)
            pos_i = torch.zeros((count,), dtype=torch.int32, device=dev)
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._ingest_body_static(count, ringbuf, pos_i)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=s):
                self._ingest_body_static(count, ringbuf, pos_i)
            torch.cuda.synchronize()
            pos_pin = torch.empty((count,), dtype=torch.int32).pin_memory()
            self._ingest_graphs[count] = (g, ringbuf, pos_i, pos_pin, pos_pin.numpy())
        # Warmup mutated the live ctx buffers; restore the empty context.
        self.ctx_k.zero_(); self.ctx_v.zero_(); self.ctx_pos.fill_(-100000)
        self.ctx_len = 0

    def reset(self, prompt_len: int = 0):
        self.ctx_k.zero_()
        self.ctx_v.zero_()
        self.ctx_pos.fill_(-100000)
        self.ctx_len = 0
        if prompt_len:
            self.ingest_ring(0, int(prompt_len))

    @torch.no_grad()
    def ingest_ring(self, start: int, count: int, pos_offset: int = 0):
        count = int(count)
        if count <= 0:
            return
        if count > WINDOW:
            skip = count - WINDOW
            start += skip
            count = WINDOW
        start = int(start)
        pos0 = start
        # Chunk arbitrary prompt lengths through the captured count=1..8
        # ingest graphs.  The old eager fallback allocated prompt-sized
        # activation buffers on top of the short-prompt dynamic T1 slab.
        if pos_offset == 0 and self._ingest_graphs:
            pos = start; rem = count
            while rem > 0:
                n = min(8, rem)
                while n > 0 and n not in self._ingest_graphs:
                    n -= 1
                if n <= 0:
                    break
                g, ringbuf, pos_i, pos_pin, pos_np = self._ingest_graphs[n]
                ringbuf.copy_(self.ring[:, pos:pos + n, :])
                pos_np[:] = range(pos, pos + n)
                pos_i.copy_(pos_pin, non_blocking=True)
                g.replay()
                pos += n; rem -= n
            if rem == 0:
                self.ctx_len = pos0 + count
                return
        taps = self.ring[:, start:start + count, :]  # [5, n, H] bf16
        feat = taps.permute(1, 0, 2).reshape(count, 5 * HIDDEN).float().contiguous()
        c = self._lin8_rows(self.fc, feat)
        c = _rms_norm(c, self.hidden_norm).to(torch.float32)
        positions = torch.arange(pos0, pos0 + count, dtype=torch.float32, device=self.dev) + float(pos_offset)
        pos_i = torch.arange(pos0, pos0 + count, dtype=torch.int32, device=self.dev)
        idx = torch.remainder(torch.arange(pos0, pos0 + count, dtype=torch.long, device=self.dev), WINDOW)
        ang = positions[:, None, None] * self.inv_freq[None, None, :]
        cos = ang.cos(); sin = ang.sin()
        for li, d in enumerate(self.layers):
            k = self._lin8_rows(d['k_w'], c).view(count, KV_HEADS, HEAD_DIM)
            v = self._lin8_rows(d['v_w'], c).view(count, KV_HEADS, HEAD_DIM)
            k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + EPS) * d['k_norm']
            if li != 4:
                k = self._rope(k, positions, cos, sin)
            self.ctx_k[li].index_copy_(1, idx, k.permute(1, 0, 2).contiguous())
            self.ctx_v[li].index_copy_(1, idx, v.permute(1, 0, 2).contiguous())
        self.ctx_pos.index_copy_(0, idx, pos_i)
        self.ctx_len = pos0 + count

    # ------------------------------------------------------------------ drafting
    def _draft_forward(self, emb: torch.Tensor, pos_i: torch.Tensor, B: int, mr: int,
                       rr_i: torch.Tensor, need: int, pend_i: torch.Tensor):
        dev = self.dev
        x = emb
        for li, d in enumerate(self.layers):
            h, dyn_attn = self._conv_prepare(self._rmsnorm_k(x, d['input_ln']), d['attn_proj'], d['attn_base'], mr)
            q = self._lin8_fdot(d['q_w'], h, mr, B).view(B, HEADS, HEAD_DIM).contiguous()
            k = self._lin8_fdot(d['k_w'], h, mr, B).view(B, KV_HEADS, HEAD_DIM).contiguous()
            v = self._lin8_fdot(d['v_w'], h, mr, B).view(B, KV_HEADS, HEAD_DIM)
            self.eng.ext.df2_qknorm_rope(q, k, d['q_norm'], d['k_norm'],
                                         self.inv_freq, pos_i, B, 0 if li == 4 else 1)
            attn = torch.empty((B, HIDDEN), dtype=torch.float32, device=dev)
            self.eng.ext.df2_attn(q, self.ctx_k[li], self.ctx_v[li],
                                  k, v.contiguous(), self.ctx_pos, pos_i,
                                  attn, B, 1 if li == 4 else 0, WINDOW)
            o = self._lin8_fdot(d['o_w'], attn, mr, B)
            x = self._conv_finish(o, dyn_attn, d['attn_base'], x)
            h2, dyn_mlp = self._conv_prepare(self._rmsnorm_k(x, d['post_ln']), d['mlp_proj'], d['mlp_base'], mr)
            g = self._lin8_fdot(d['gate_w'], h2, mr, B)
            u = self._lin8_fdot(d['up_w'], h2, mr, B)
            act = torch.empty_like(g)
            self.eng.ext.df2_swiglu(g, u, act, B, INTER)
            dn = self._lin8_fdot(d['down_w'], act, mr, B)
            x = self._conv_finish(dn, dyn_mlp, d['mlp_base'], x)
        state = self._rmsnorm_k(x, self.norm)
        rows = state[1:1 + need]
        assert mr >= need
        xp = torch.zeros((mr, HIDDEN), dtype=torch.float32, device=dev)
        if need == mr:
            xp.copy_(rows)
        else:
            xp[:need].copy_(rows)
        K = self.sl_K
        self.eng._ensure_lm_gpu()
        if getattr(self.eng, 'lm_format', 'int6') == 'int8':
            full = torch.empty((mr, int(self.eng.cfg.vocab_size)), dtype=torch.float32, device=dev)
            self.eng._lm_gemv_mr(xp, full, mr)
            logits = full[:need].index_select(1, self.sl_ids_i64)
        else:
            out = torch.empty((mr, K), dtype=torch.float32, device=dev)
            lm_rows = 8 if mr <= 8 else 4
            self.eng.ext.int6_gemv_mr_short(self.eng.lm_payload, self.eng.lm_scales,
                                            self.sl_ids_i32, xp, out, K, HIDDEN, mr, lm_rows)
            logits = out[:need]
        loc = logits.argmax(dim=-1)
        raw_ids = self.sl_ids_i64[loc]
        v2 = torch.topk(logits, 2, dim=-1).values
        conf = torch.sigmoid(v2[:, 0] - v2[:, 1])
        if self.use_selector:
            uv, ui = torch.topk(logits, 32, dim=-1, largest=True, sorted=True)
            cand = self.sl_ids_i64[ui]                       # [need,32]
            hp = torch.matmul(xp[:need], self.hproj.t())     # [need,256]
            seq = []
            prev = pend_i.view(1)                            # [1] int64
            for e in range(need):
                pq = self.pred_q.index_select(0, prev)       # [1,256]
                ps = self.pred_s.index_select(0, prev)       # [1]
                ah = (pq.float() * ps[:, None] * hp[e][None, :]).to(torch.bfloat16).float()
                ce = cand[e]
                cq = self.succ_q.index_select(0, ce)         # [32,256]
                cs = self.succ_s.index_select(0, ce)         # [32]
                pair = ((cq.float() * cs[:, None]) * ah).sum(-1).to(torch.bfloat16).float()
                score = (uv[e] + pair).to(torch.bfloat16).float()
                mx = score.max()
                mask = score == mx
                jsel = torch.where(mask, self._rank32, torch.full_like(self._rank32, 64)).min()
                tok = (ce * (self._rank32 == jsel).to(torch.int64)).sum()
                seq.append(tok)
                prev = tok.view(1)
            ids = torch.stack(seq).to(torch.int64)
        else:
            ids = raw_ids
        return ids, raw_ids, conf, state, logits

    def _ensure_graph(self, B: int, need: int):
        if B in self._graphs:
            return
        mr = 2 if B <= 2 else (4 if B <= 4 else 8)
        dev = self.dev
        emb = torch.zeros((B, HIDDEN), dtype=torch.float32, device=dev)
        emb[1:].copy_(self._mask_emb)
        pos_i = torch.zeros((1,), dtype=torch.int32, device=dev)
        rr_i = torch.arange(B, dtype=torch.int32, device=dev)
        pend_i = torch.zeros((1,), dtype=torch.int64, device=dev)
        self._inputs[B] = (emb, pos_i, rr_i, pend_i)
        self.eng._ensure_lm_gpu()
        # warmup on side stream
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._draft_forward(emb, pos_i, B, mr, rr_i, need, pend_i)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        pool = getattr(self.eng, '_graph_pool', None)
        if pool is None:
            pool = torch.cuda.graph_pool_handle()
            self.eng._graph_pool = pool
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=s):
            ids, raw_ids, conf, state, logits_buf = self._draft_forward(emb, pos_i, B, mr, rr_i, need, pend_i)
        torch.cuda.synchronize()
        nn = int(ids.shape[0])
        ids_pin = torch.empty((nn,), dtype=torch.int64).pin_memory()
        raw_pin = torch.empty((nn,), dtype=torch.int64).pin_memory()
        conf_pin = torch.empty((nn,), dtype=torch.float32).pin_memory()
        self._pins = getattr(self, '_pins', {})
        self._pins[B] = (ids_pin, raw_pin, conf_pin)
        self._graphs[B] = (g, ids, raw_ids, conf, state, logits_buf)
        if self.verbose:
            print(f'[dflash2-int8] captured graph B={B} mr={mr}', flush=True)

    def prewarm_graph(self, need: int):
        need = int(need)
        B = need + 1
        if B in (2, 3, 4, 8):
            self._ensure_graph(B, need)
            # Capture alone does not execute kernels; replay once so the first
            # timed fallback round does not pay graph-load / module warmup.
            try:
                g = self._graphs[B][0]
                g.replay()
                torch.cuda.synchronize()
            except Exception:
                pass
            return True
        return False

    def draft_launch(self, pending: int, position: int, need: int = 3, selector=None):
        """Enqueue the DFlash draft graph and async D2H reads (no host wait).

        Call draft_finish() to synchronize and obtain (ids, conf, timing). The
        split lets the caller overlap host cache maintenance with the draft GPU
        work instead of serializing both."""
        use_sel = self.use_selector if selector is None else bool(selector)
        t0 = time.perf_counter()
        need = int(need)
        B = need + 1
        if B in (2, 3, 4, 8):
            self._ensure_graph(B, need)
            emb, pos_i, rr_i, pend_i = self._inputs[B]
            self._emb_pin.copy_(self.eng.embed_cpu[int(pending)])
            t1 = time.perf_counter()
            emb[0].copy_(self._emb_pin, non_blocking=True)
            pos_i.fill_(int(position))
            pend_i.fill_(int(pending))
            g, ids_t, raw_t, conf_t, state, logits_t = self._graphs[B]
            g.replay()
            ids_pin, raw_pin, conf_pin = self._pins[B]
            ids_pin.copy_(ids_t, non_blocking=True)
            raw_pin.copy_(raw_t, non_blocking=True)
            conf_pin.copy_(conf_t, non_blocking=True)
            return ('graph', B, need, use_sel, t0, t1, ids_pin, raw_pin, conf_pin, state, logits_t)
        # eager fallback for other widths (synchronous)
        rr_i = torch.arange(B, dtype=torch.int32, device=self.dev)
        emb = torch.zeros((B, HIDDEN), dtype=torch.float32, device=self.dev)
        emb[0].copy_(self.eng.embed_cpu[int(pending)].to(self.dev, dtype=torch.float32))
        emb[1:].copy_(self._mask_emb)
        pos_i = torch.tensor([int(position)], dtype=torch.int32, device=self.dev)
        pend_i = torch.tensor([int(pending)], dtype=torch.int64, device=self.dev)
        mr = 2 if B <= 2 else (4 if B <= 4 else (8 if B <= 8 else 16))
        ids_t, raw_t, conf_t, state, logits_t = self._draft_forward(emb, pos_i, B, mr, rr_i, need, pend_i)
        torch.cuda.synchronize()
        ids = ids_t.to('cpu').tolist()[:need]
        raw_ids = raw_t.to('cpu').tolist()[:need]
        conf = conf_t.to('cpu').tolist()[:need]
        self.last_state = state
        self.last_logits = logits_t
        t_total = time.perf_counter() - t0
        self.last_timing = dict(total_ms=t_total * 1e3, forward_ms=t_total * 1e3,
                                lmhead_ms=0.0, selector_ms=0.0)
        self.last_raw_top1 = list(raw_ids)
        out_ids = ids if use_sel else raw_ids
        return ('sync', out_ids, conf, self.last_timing)

    def draft_finish(self, handle):
        if handle[0] == 'sync':
            return handle[1], handle[2], handle[3]
        _, B, need, use_sel, t0, t1, ids_pin, raw_pin, conf_pin, state, logits_t = handle
        torch.cuda.current_stream().synchronize()
        t2 = time.perf_counter()
        ids = ids_pin.tolist()[:need]
        raw_ids = raw_pin.tolist()[:need]
        conf = conf_pin.tolist()[:need]
        self.last_state = state
        self.last_logits = logits_t
        t_total = time.perf_counter() - t0
        self.last_timing = dict(total_ms=t_total * 1e3,
                                forward_ms=(t2 - t1) * 1e3, lmhead_ms=0.0,
                                selector_ms=0.0, graph_ms=(t2 - t1) * 1e3)
        self.last_raw_top1 = list(raw_ids)
        return (ids if use_sel else raw_ids), conf, self.last_timing

    @torch.no_grad()
    def draft(self, pending: int, position: int, need: int = 3, selector=None):
        return self.draft_finish(self.draft_launch(pending, position, need=need, selector=selector))

    # ------------------------------------------------------------------ sampling
    def draft_distribution_launch(self, pending: int, position: int, need: int = 3,
                                  qtemp: float = 0.8, generator=None):
        """Enqueue the draft graph + Gumbel categorical sample without host wait."""
        need = int(need); B = need + 1; dev = self.dev
        qd = max(1e-6, float(qtemp))
        t0 = time.perf_counter()
        if B in (2, 3, 4, 8):
            self._ensure_graph(B, need)
            emb, pos_i, rr_i, pend_i = self._inputs[B]
            self._emb_pin.copy_(self.eng.embed_cpu[int(pending)])
            emb[0].copy_(self._emb_pin, non_blocking=True)
            pos_i.fill_(int(position)); pend_i.fill_(int(pending))
            g, ids_t, raw_t, conf_t, state, logits_t = self._graphs[B]
            g.replay()
            ql = logits_t.float()
            if qd != 1.0:
                ql = ql / qd
            if generator is None:
                u = torch.rand(ql.shape, device=dev).clamp_(1e-7, 1.0 - 1e-7)
            else:
                u = torch.rand(ql.shape, device=dev, generator=generator).clamp_(1e-7, 1.0 - 1e-7)
            loc = (ql - torch.log(-torch.log(u))).argmax(dim=-1)
            ids_gpu = self.sl_ids_i64.index_select(0, loc)
            ids_pin = self._pins[B][0]
            ids_pin.copy_(ids_gpu, non_blocking=True)
            return ('graph', B, need, t0, state, logits_t, ql, loc, self.sl_ids_i64, ids_pin)
        # eager fallback (other widths; synchronous)
        ids, ql, loc, sl = None, None, None, self.sl_ids_i64
        self.draft(pending, position, need=need, selector=False)
        ql = self.last_logits.float() / qd
        if generator is None:
            u = torch.rand(ql.shape, device=dev).clamp_(1e-7, 1.0 - 1e-7)
        else:
            u = torch.rand(ql.shape, device=dev, generator=generator).clamp_(1e-7, 1.0 - 1e-7)
        loc = (ql - torch.log(-torch.log(u))).argmax(dim=-1)
        ids = [int(x) for x in self.sl_ids_i64.index_select(0, loc).tolist()]
        return ('sync', ids, ql, loc, sl)

    def draft_distribution_finish(self, handle):
        if handle[0] == 'sync':
            return handle[1], handle[2], handle[3], handle[4]
        _, B, need, t0, state, logits_t, ql, loc, sl, ids_pin = handle
        torch.cuda.current_stream().synchronize()
        ids = [int(x) for x in ids_pin.tolist()[:need]]
        self.last_state = state
        self.last_logits = logits_t
        return ids, ql, loc, sl

    @torch.no_grad()
    def draft_distribution(self, pending: int, position: int, need: int = 3,
                           qtemp: float = 0.8, generator=None):
        """Independent per-slot categorical proposal from the drafter's shortlist logits.

        Returns (global_ids: list[int], q_logits_scaled: Tensor[need, S],
                 sampled_local: Tensor[need], shortlist_ids: Tensor[S]).
        Single graph replay + one host sync; q_logits_scaled is the exact distribution
        input consumed by lookup.spec_accept_dist for lossless verification.
        """
        return self.draft_distribution_finish(
            self.draft_distribution_launch(pending, position, need=need,
                                           qtemp=qtemp, generator=generator))
