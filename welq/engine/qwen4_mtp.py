"""Native HIP Qwen4 1-layer MTP draft engine (exp129).

Loads one shared mtp_welq.pt (<=455 MB) and reuses the loaded backbone engine's
embedding table, lm_head INT6 weights/output scratch, RoPE tables, deterministic
signs and LUTs.  One draft token executes:
  embed -> input combine (fc_embedding INT8-dequant BF16; fc_hidden per stream)
  -> attention HC (existing HIP kernels) -> QSA dense/sparse attention (own BF16 KV
  cache + indexer) -> o_proj WELQ 4.0 -> stream injection
  -> MLP HC -> shared expert 4.0 + router top8 + MoE 4.0 TB_circ (single-token flow)
  -> final combine-less mixer -> shared INT6 lm_head + argmax -> pos+=1.
The whole step is captured in a tiny hipGraphExec_t (PyTorch CUDAGraph) and can be
chained K times inside one graph for MTP drafting.
"""
from __future__ import annotations
import os, json, math, time
from pathlib import Path
import torch
from welq.io.checkpoint import load_any_struct

ROOT = Path(__file__).resolve().parents[2]
HIDDEN = 2048
HC = 4
EPS = 1e-6


def _bf16_u16(t):
    return t.contiguous().view(torch.uint16) if t.dtype == torch.bfloat16 else t.contiguous()


class Qwen4MTP:
    def __init__(self, engine, ckpt_path, max_ctx=None, kv_mode=1, verbose=False):
        self.eng = engine
        self.ext = engine.ext
        self.dev = engine.device
        self.eps = EPS
        self.ckpt_path = Path(ckpt_path)
        self.max_ctx = int(max_ctx or engine.max_ctx)
        self.kv_mode = int(kv_mode)  # 0=fp32, 1=bf16, 3=int4 (small own cache)
        assert self.kv_mode in (0, 1, 3)
        self.max_groups = self.max_ctx // 4 + 8
        ld = load_any_struct(self.ckpt_path)
        assert ld.get('format') == 'welq_qwen4_mtp_v1', ld.get('format')
        self.meta = ld['meta']
        T = ld['tensors']; E = ld['experts']
        dev = self.dev
        # ---- raw / int8 helpers ----
        def raw(name):
            return T[name]['tensor'].to(dev).contiguous()
        def raw_u16(name):
            return T[name]['tensor'].to(dev, dtype=torch.bfloat16).contiguous()
        def int8_bf16(name):
            r = T[name]
            q = r['q'].to(dev).float(); s = r['scale'].to(dev).float()
            return (q * s[:, None]).to(torch.bfloat16).contiguous()
        # norms (raw BF16 -> uint16 for kernels)
        self.pre_fc_norm_embedding = raw_u16('pre_fc_norm_embedding')
        self.pre_fc_norm_hidden = raw_u16('pre_fc_norm_hidden')
        self.q_norm_w = raw_u16('q_norm')
        self.k_norm_w = raw_u16('k_norm')
        self.idx_qln = raw_u16('idx_qln')
        self.idx_kln = raw_u16('idx_kln')
        self.attn_hc_norm = raw_u16('attn_hc_norm')
        self.mlp_hc_norm = raw_u16('mlp_hc_norm')
        self.mixer_hc_norm = raw_u16('mixer_hc_norm')
        self.router_w = torch.cat((raw_u16('router_w'), raw_u16('shared_expert_gate_w')), 0).contiguous()
        # fc_embedding/fc_hidden are stored exact BF16 in the final budgeted artifact
        # (INT8 fallback retained for compatibility with earlier artifacts).
        def fc_bf16(name):
            r = T[name]
            if r['kind'] == 'raw':
                return raw_u16(name)
            return int8_bf16(name)
        self.fc_embedding = fc_bf16('fc_embedding')
        self.fc_hidden = fc_bf16('fc_hidden')
        attn_down = int8_bf16('attn_down')
        attn_inj = raw_u16('attn_inject')
        self.attn_down_comb = torch.cat((attn_down, attn_inj), 0).contiguous()
        self.attn_up = int8_bf16('attn_up')
        mlp_down = int8_bf16('mlp_down')
        mlp_inj = raw_u16('mlp_inject')
        self.mlp_down_comb = torch.cat((mlp_down, mlp_inj), 0).contiguous()
        self.mlp_up = int8_bf16('mlp_up')
        self.mixer_down_comb = int8_bf16('mixer_down')
        self.mixer_up = int8_bf16('mixer_up')
        # indexer INT8 (not dequantized)
        ix = T['idx_w']
        self.idx_q = ix['q'].to(dev).contiguous()
        self.idx_scale = ix['scale'].to(dev).contiguous()
        # ---- WELQ spine records -> dense packs ----
        def pack_dense(name, sk):
            e = T[name]
            M, N = int(e['M']), int(e['N'])
            delta = float(e['Delta'].float().reshape(-1)[0])
            packed = e['packed'].contiguous().view(torch.int32).reshape(-1).to(dev)
            su = (e['su'].float().reshape(-1) * delta).to(dev).contiguous()
            sv = e['sv'].float().reshape(-1).to(dev).contiguous()
            return dict(packed=packed, su=su, sv=sv, M=M, N=N, sk=sk)
        # choose_sk matching backbone: M>=4096->16; M>=2048 -> N>=4096?16:4; M>=512->16; else 1
        self.q_proj = pack_dense('q_proj', 16)
        self.k_proj = pack_dense('k_proj', 16)
        self.v_proj = pack_dense('v_proj', 16)
        self.o_proj = pack_dense('o_proj', 16)
        self.shared_gate = pack_dense('shared_gate_w', 16)
        self.shared_up = pack_dense('shared_up_w', 16)
        self.shared_down = pack_dense('shared_down_w', 4)
        # ---- experts 4.0 bpw packed flat (rate index 4) ----
        cfg = [('4.0', (8, 0, 10, 1024))]
        def pack_dir(direction, M, N, su_len, sv_len):
            grp = E[direction]['4.0']
            exp_ids = [int(x) for x in grp['expert_ids']]
            assert exp_ids == list(range(256)), (direction, len(exp_ids))
            offs = [0] * 256; parts = []
            su = torch.empty((256, su_len), dtype=torch.float32)
            sv = torch.empty((256, sv_len), dtype=torch.float32)
            cur = 0
            delta = grp['Delta'].float().reshape(-1)
            for eid in range(256):
                pk = grp['packed'][eid]
                assert tuple(pk.shape) == (M // 256, N // 8, 32, 8), (direction, eid, tuple(pk.shape))
                arr = pk.reshape(-1).view(torch.int32)
                offs[eid] = cur; parts.append(arr.contiguous()); cur += arr.numel()
            flat = torch.cat(parts).contiguous().to(dev)
            su[:] = grp['su'].float() * delta[:, None]
            sv[:] = grp['sv'].float()
            rate_of = torch.full((256,), 4, dtype=torch.int8, device=dev)
            return flat, torch.tensor(offs, dtype=torch.int32, device=dev), su.to(dev), sv.to(dev), rate_of
        gu_p, gu_off, gu_su, gu_sv, gu_rate = pack_dir('gateup', 1024, 2048, 1024, 2048)
        dn_p, dn_off, dn_su, dn_sv, dn_rate = pack_dir('down', 2048, 512, 2048, 512)
        self.gu_packed, self.gu_off, self.gu_su, self.gu_sv, self.rate_of = gu_p, gu_off, gu_su, gu_sv, gu_rate
        self.dn_packed, self.dn_off, self.dn_su, self.dn_sv = dn_p, dn_off, dn_su, dn_sv
        # ---- shared tables from backbone engine ----
        self.signs = engine.signs; self.lut7 = engine.lut7; self.lut10 = engine.lut10
        self.cos_tab = engine.cos_tab; self.sin_tab = engine.sin_tab
        self.embed = engine.embed; self.embed_u16 = _bf16_u16(engine.embed) if engine.embed.dtype == torch.bfloat16 else engine.embed.view(torch.uint16)
        # engine.embed is int16 (view of uint16) in Qwen4Engine; use as-is for embed kernel
        self.lm_payload = engine.lm_payload; self.lm_scales = engine.lm_scales
        self.V = engine.V; self.Hdim = engine.Hdim
        # ---- scratch buffers ----
        def f(n, shape=None, dtype=torch.float32):
            return torch.empty(n if shape is None else shape, dtype=dtype, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self.kv_len = torch.zeros(1, dtype=torch.int32, device=dev)
        self.tok_id = torch.zeros(1, dtype=torch.int32, device=dev)
        self.argmax_out = torch.zeros(1, dtype=torch.int32, device=dev)
        self.argmax_pv = f(8192); self.argmax_pi = torch.empty(8192, dtype=torch.int32, device=dev)
        self.logits = f(self.V)
        self.empty_f32 = f(0)
        # stream stack + scratch
        self.stack = f(8192)  # 4x2048 stream stack (in/out)
        self.tmp_emb8 = f(8192)
        self.en = f(2048); self.e2 = f(2048); self.hn = f(8192)
        self.hc_normed = f(8192); self.hc_w = f(256); self.hc_up = f(8192)
        self.mixed = f(2048); self.xrot_mixed = f(2048); self.xrot_out = f(4096)
        self.inj = f(4)
        self.q_proj_buf = f(8192); self.k_proj_buf = f(512); self.v_proj_buf = f(512)
        self.qk_out = f(640); self.qbuf = f(4096); self.gatebuf = f(4096)
        self.qidx = f(512); self.qsa_scores = f(self.max_groups)
        self.qsa_sel = torch.empty(2051, dtype=torch.int32, device=dev)
        self.qsa_pacc = f(16 * 32 * 256); self.qsa_pm = f(16 * 32); self.qsa_pl = f(16 * 32)
        self.attn_raw = f(4096)
        self.sub_o = f(2048); self.part_o = f(2048 * 16)
        self.part_q = f(8192 * 16); self.part_k = f(512 * 16); self.part_v = f(512 * 16)
        self.shared_gate_buf = f(512); self.shared_up_buf = f(512)
        self.part_sg = f(512 * 16); self.part_su = f(512 * 16)
        self.xrot_act = f(512)
        self.router_out = f(257)
        self.top8_ids = torch.empty(8, dtype=torch.int32, device=dev); self.top8_w = f(8)
        self.y_gu_part = f(2 * 8 * 1024); self.y_gu = f(8 * 1024); self.xr_down = f(8 * 512)
        self.shared_down_buf = f(2048); self.part_sd = f(2048 * 4)
        self.y_part = f(8 * 2048)
        self.final_mixed = f(2048); self.lm_xrot = f(2048)
        # QSA cache + state: lazily allocated on first graph preparation/prefill so the
        # 32K prompt prefill peak excludes the KV cache allocation.
        self.kcache = None; self.vcache = None; self.kscale = None; self.vscale = None
        self.group_keys = None; self.tail = None
        self.bar_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.bar_gen = torch.zeros(1, dtype=torch.int32, device=dev)
        self.hc_npart = f(64)
        self.hc_bc = torch.zeros(1, dtype=torch.int32, device=dev)
        self.hc_bg = torch.zeros(1, dtype=torch.int32, device=dev)
        self.graph = None
        self.front_graph = None
        self.chain_graphs = {}
        self.last_ms = None
        self.draft_ids = torch.zeros(6, dtype=torch.int32, device=dev)
        self.tail_snaps = torch.zeros((6, 4, 128), dtype=torch.float32, device=dev)
        self.q_probs = torch.empty((6, self.V), dtype=torch.float32, device=dev)
        self.q_logits = torch.empty((6, self.V), dtype=torch.float32, device=dev)
        self._conf_t = torch.zeros(1, dtype=torch.float32, device=dev)
        self.confs = torch.zeros(6, dtype=torch.float32, device=dev)
        self.last_conf = 1.0
        self._draft_kvl_bak = torch.empty_like(self.kv_len)
        self._draft_stack_bak = torch.empty_like(self.stack)
        self._draft_tok_bak = torch.empty_like(self.tok_id)
        self.last_draft_native = False
        self.reset_state()
        # owned GPU weight tensors (exclude shared backbone embed/lm_head/LUTs/RoPE)
        self._offload_specs = []
        for name in ('pre_fc_norm_embedding', 'pre_fc_norm_hidden', 'q_norm_w', 'k_norm_w',
                     'idx_qln', 'idx_kln', 'attn_hc_norm', 'mlp_hc_norm', 'mixer_hc_norm',
                     'router_w', 'fc_embedding', 'fc_hidden', 'attn_down_comb', 'attn_up',
                     'mlp_down_comb', 'mlp_up', 'mixer_down_comb', 'mixer_up',
                     'idx_q', 'idx_scale'):
            self._offload_specs.append(('attr', name, None))
        for dname in ('q_proj', 'k_proj', 'v_proj', 'o_proj',
                      'shared_gate', 'shared_up', 'shared_down'):
            for key in ('packed', 'su', 'sv'):
                self._offload_specs.append(('dict', dname, key))
        for name in ('gu_packed', 'gu_off', 'gu_su', 'gu_sv',
                     'dn_packed', 'dn_off', 'dn_su', 'dn_sv', 'rate_of'):
            self._offload_specs.append(('attr', name, None))
        self._offloaded = False
        if verbose:
            print(f'[q4mtp] loaded {self.ckpt_path.name} max_ctx {self.max_ctx} kv_mode {self.kv_mode}', flush=True)

    def offload_weights(self):
        if self._offloaded:
            return self
        for kind, name, key in self._offload_specs:
            if kind == 'attr':
                setattr(self, name, getattr(self, name).to('cpu'))
            else:
                d = getattr(self, name)
                d[key] = d[key].to('cpu')
        self._offloaded = True
        torch.cuda.empty_cache()
        return self

    def reload_weights(self):
        if not self._offloaded:
            return self
        for kind, name, key in self._offload_specs:
            if kind == 'attr':
                setattr(self, name, getattr(self, name).to(self.dev))
            else:
                d = getattr(self, name)
                d[key] = d[key].to(self.dev)
        self._offloaded = False
        return self

    def ensure_cache(self):
        if self.kcache is not None:
            return self
        dev = self.dev
        if self.kv_mode == 3:
            self.kcache = torch.zeros((self.max_ctx, 2, 128), dtype=torch.uint8, device=dev)
            self.vcache = torch.zeros((self.max_ctx, 2, 128), dtype=torch.uint8, device=dev)
            self.kscale = torch.zeros((self.max_ctx, 2, 8), dtype=torch.float16, device=dev)
            self.vscale = torch.zeros((self.max_ctx, 2, 8), dtype=torch.float16, device=dev)
        else:
            cache_dtype = torch.float32 if self.kv_mode == 0 else torch.int16
            self.kcache = torch.zeros((self.max_ctx, 2, 256), dtype=cache_dtype, device=dev)
            self.vcache = torch.zeros((self.max_ctx, 2, 256), dtype=cache_dtype, device=dev)
            self.kscale = torch.zeros((self.max_ctx, 2), dtype=torch.float16, device=dev)
            self.vscale = torch.zeros((self.max_ctx, 2), dtype=torch.float16, device=dev)
        self.group_keys = torch.zeros((self.max_groups, 128), dtype=torch.float32, device=dev)
        self.tail = torch.zeros((4, 128), dtype=torch.float32, device=dev)
        self._draft_tail_bak = torch.empty_like(self.tail)
        self._draft_pos_bak = torch.empty_like(self.pos)
        self._draft_kvl_bak = torch.empty_like(self.kv_len)
        self.bar_count.zero_(); self.bar_gen.zero_()
        return self

    def reset_state(self):
        self.pos.zero_(); self.kv_len.zero_(); self.tok_id.zero_(); self.argmax_out.zero_()
        if self.kcache is not None:
            self.kcache.zero_(); self.vcache.zero_(); self.kscale.zero_(); self.vscale.zero_()
            self.group_keys.zero_(); self.tail.zero_()
        self.bar_count.zero_(); self.bar_gen.zero_()
        self.hc_bc.zero_(); self.hc_bg.zero_()
        self.stack.zero_(); self.logits.zero_(); self.hc_normed.zero_(); self.inj.zero_()
        self.draft_ids.zero_(); self.tail_snaps.zero_()

    def set_target_hidden(self, stack_f32):
        """Copy a trunk pre-collapse stream stack [8192] into the MTP input stack."""
        self.stack.copy_(stack_f32.reshape(8192))
        self.inj.zero_()

    def set_token(self, token_id):
        self.tok_id.fill_(int(token_id))

    def _step_ops(self):
        ext = self.ext; sg = self.signs; eps = self.eps
        # ---- input combine (fused embed RMSNorm+GEMV, fused 4-stream GEMV+bias) ----
        ext.mtp_fc_embed_rms(self.embed, self.tok_id, self.pre_fc_norm_embedding,
                             self.fc_embedding, self.e2, 2048, eps)
        ext.rmsnorm(self.stack, self.pre_fc_norm_hidden, self.hn, 2048, 4, 0, eps)
        ext.gemv_bf16_4stream_bias(self.hn, self.fc_hidden, self.e2, self.stack, 2048)
        # ---- attention HC prep ----
        ext.hc_norm_down_fused(self.stack, self.attn_hc_norm, self.attn_down_comb,
                               self.hc_normed, self.hc_w, self.inj, 1, eps)
        ext.gemv_bf16(self.hc_w, self.attn_up, self.hc_up, 8192, 256, 0, 0)
        ext.hc_mix_prewht(self.hc_normed, self.hc_up, sg[2048], self.mixed, self.xrot_mixed)
        # ---- QSA projections + indexer ----
        qp, kp, vp = self.q_proj, self.k_proj, self.v_proj
        ext.dense_multi3(qp['packed'], qp['su'], self.xrot_mixed, qp['sv'], sg[8192],
                         self.q_proj_buf, self.part_q, 8192,
                         kp['packed'], kp['su'], kp['sv'], sg[512], self.k_proj_buf, self.part_k, 512,
                         vp['packed'], vp['su'], vp['sv'], sg[512], self.v_proj_buf, self.part_v, 512,
                         2048, 16, self.lut10, 2)
        ext.qsa_epi3_idx(self.part_q, qp['su'], sg[8192], self.q_proj_buf, 16,
                         self.part_k, kp['su'], sg[512], self.k_proj_buf, 16,
                         self.part_v, vp['su'], sg[512], self.v_proj_buf, 16,
                         self.mixed, self.idx_q, self.idx_scale, self.qk_out)
        ext.qsa_post_fused(self.q_proj_buf, self.q_norm_w, self.k_proj_buf, self.v_proj_buf,
                           self.k_norm_w, self.cos_tab, self.sin_tab, self.pos,
                           self.kcache, self.vcache, self.kscale, self.vscale,
                           self.qbuf, self.gatebuf, self.qk_out, self.idx_qln, self.idx_kln,
                           self.qidx, self.tail, self.group_keys, eps, self.kv_mode)
        ext.qsa_select(self.qidx, self.group_keys, self.qsa_scores, self.pos, self.qsa_sel,
                       self.max_groups, self.bar_count, self.bar_gen)
        ext.qsa_attn_pass1(self.qbuf, self.kcache, self.vcache, self.kscale, self.vscale,
                           self.qsa_sel, self.pos, self.qsa_pacc, self.qsa_pm, self.qsa_pl, self.kv_mode)
        ext.qsa_attn_pass2(self.qsa_pacc, self.qsa_pm, self.qsa_pl, self.attn_raw)
        ext.gate_prewht4096(self.attn_raw, self.gatebuf, sg[4096], self.xrot_out)
        op = self.o_proj
        ext.dense_kernel(op['packed'], op['su'], self.xrot_out, op['sv'], sg[2048],
                         self.sub_o, self.part_o, 2048, 4096, 16, self.lut10, 2)
        ext.dense_epi_addinj(self.part_o, op['su'], sg[2048], self.stack, self.inj, 2048, 16)
        # ---- MLP HC prep ----
        ext.hc_norm_down_fused(self.stack, self.mlp_hc_norm, self.mlp_down_comb,
                               self.hc_normed, self.hc_w, self.inj, 1, eps)
        ext.gemv_bf16(self.hc_w, self.mlp_up, self.hc_up, 8192, 256, 0, 0)
        ext.hc_mix_prewht(self.hc_normed, self.hc_up, sg[2048], self.mixed, self.xrot_mixed)
        # ---- shared/router + gateup split ----
        sgm, supm = self.shared_gate, self.shared_up
        ext.dense_multi2_shared_router(sgm['packed'], sgm['su'], sgm['sv'], sg[512], self.part_sg,
                                       supm['packed'], supm['su'], supm['sv'], sg[512], self.part_su,
                                       self.xrot_mixed, self.lut10, 2048, self.mixed, self.router_w,
                                       self.router_out, 2, 16)
        ext.mlp_moe_gateup_split(self.part_sg, sgm['su'], self.part_su, supm['su'],
                                 sg[512], sg[512], self.xrot_act, 16, 16,
                                 self.gu_packed, self.gu_off, self.gu_sv, self.xrot_mixed,
                                 self.router_out[:256], self.top8_ids, self.top8_w, self.rate_of,
                                 self.y_gu_part, self.lut7, self.lut10, 2)
        # shared down dense sk=4
        sdm = self.shared_down
        ext.dense_kernel(sdm['packed'], sdm['su'], self.xrot_act, sdm['sv'], sg[2048],
                         self.shared_down_buf, self.part_sd, 2048, 512, 4, self.lut10, 2)
        ext.moe_gateup_epi_prep(self.y_gu_part, self.gu_su, self.dn_sv, sg[1024], sg[512],
                                self.top8_ids, self.y_gu, self.xr_down)
        ext.moe_down_fast(self.dn_packed, self.dn_off, self.dn_su, sg[2048], self.xr_down,
                          self.top8_ids, self.top8_w, self.rate_of, self.y_part,
                          self.lut7, self.lut10, 2)
        ext.moe_shared_epi_combine(self.part_sd, sdm['su'], sg[2048], self.y_part,
                                   self.router_out[256:], self.stack, self.inj, 2048, 4)
        # ---- final combine-less mixer -> shared lm_head ----
        ext.hc_norm_down_fused(self.stack, self.mixer_hc_norm, self.mixer_down_comb,
                               self.hc_normed, self.hc_w, self.inj, 0, eps)
        ext.gemv_bf16(self.hc_w, self.mixer_up, self.hc_up, 8192, 256, 0, 0)
        ext.hc_mix_prewht(self.hc_normed, self.hc_up, self.empty_f32, self.final_mixed, self.lm_xrot)
        ext.lmhead_int6_fast2(self.lm_payload, self.lm_scales, self.lm_xrot, self.logits,
                              self.V, 1024, self.argmax_pv, self.argmax_pi)
        ext.argmax_block_step(self.argmax_pv, self.argmax_pi, 512, self.argmax_out,
                              self.pos, self.kv_len)

    def _front_ops(self):
        """Context-only MTP row: input combine + attn HC + q/k/v + qsa_post (writes K/V,
        indexer tail/group_keys) + pos increment.  No attention/MLP/o_proj/lm_head."""
        ext = self.ext; sg = self.signs; eps = self.eps
        ext.mtp_fc_embed_rms(self.embed, self.tok_id, self.pre_fc_norm_embedding,
                             self.fc_embedding, self.e2, 2048, eps)
        ext.rmsnorm(self.stack, self.pre_fc_norm_hidden, self.hn, 2048, 4, 0, eps)
        ext.gemv_bf16_4stream_bias(self.hn, self.fc_hidden, self.e2, self.stack, 2048)
        ext.hc_norm_down_fused(self.stack, self.attn_hc_norm, self.attn_down_comb,
                               self.hc_normed, self.hc_w, self.inj, 1, eps)
        ext.gemv_bf16(self.hc_w, self.attn_up, self.hc_up, 8192, 256, 0, 0)
        ext.hc_mix_prewht(self.hc_normed, self.hc_up, sg[2048], self.mixed, self.xrot_mixed)
        qp, kp, vp = self.q_proj, self.k_proj, self.v_proj
        ext.dense_multi3(qp['packed'], qp['su'], self.xrot_mixed, qp['sv'], sg[8192],
                         self.q_proj_buf, self.part_q, 8192,
                         kp['packed'], kp['su'], kp['sv'], sg[512], self.k_proj_buf, self.part_k, 512,
                         vp['packed'], vp['su'], vp['sv'], sg[512], self.v_proj_buf, self.part_v, 512,
                         2048, 16, self.lut10, 2)
        ext.qsa_epi3_idx(self.part_q, qp['su'], sg[8192], self.q_proj_buf, 16,
                         self.part_k, kp['su'], sg[512], self.k_proj_buf, 16,
                         self.part_v, vp['su'], sg[512], self.v_proj_buf, 16,
                         self.mixed, self.idx_q, self.idx_scale, self.qk_out)
        ext.qsa_post_fused(self.q_proj_buf, self.q_norm_w, self.k_proj_buf, self.v_proj_buf,
                           self.k_norm_w, self.cos_tab, self.sin_tab, self.pos,
                           self.kcache, self.vcache, self.kscale, self.vscale,
                           self.qbuf, self.gatebuf, self.qk_out, self.idx_qln, self.idx_kln,
                           self.qidx, self.tail, self.group_keys, eps, self.kv_mode)
        ext.step_end(self.pos, self.kv_len)

    def capture_front_graph(self):
        self.ensure_cache()
        if self.front_graph is not None: return self.front_graph
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._front_ops()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._front_ops()
        self.front_graph = g
        return g

    def capture_chain_graph(self, K):
        self.ensure_cache()
        K = int(K)
        if K in self.chain_graphs: return self.chain_graphs[K]
        assert K >= 1
        # warmup on side stream with dummy state copy (caller manages state reset afterwards)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for j in range(K):
                self._step_ops()
                self.draft_ids[j].copy_(self.argmax_out[0])
                self.ext.maxprob(self.logits, self.confs[j:j+1])
                if j < K - 1:
                    self.tok_id[0].copy_(self.argmax_out[0])
                self.tail_snaps[j].copy_(self.tail)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for j in range(K):
                self._step_ops()
                self.draft_ids[j].copy_(self.argmax_out[0])
                self.ext.maxprob(self.logits, self.confs[j:j+1])
                if j < K - 1:
                    self.tok_id[0].copy_(self.argmax_out[0])
                self.tail_snaps[j].copy_(self.tail)
        self.chain_graphs[K] = g
        return g

    @torch.no_grad()
    def prefill_prompt(self, h_stack, tokens, sync=True):
        """Fill MTP KV rows p=0..L-2 from trunk pre-collapse stacks h_p and next tokens.
        h_stack: [L,8192] BF16/float tensor (trunk last_h_stack); tokens: prompt ids [L]."""
        L = len(tokens)
        self.ensure_cache()
        self.reset_state()
        if self.front_graph is None:
            self.capture_front_graph()
            self.reset_state()
        n_rows = max(0, L - 1)
        if h_stack.device.type == 'cpu':
            dev = self.stack.device
            CH = 1024
            buf = torch.empty((min(CH, max(1, n_rows)), 8192), dtype=h_stack.dtype, device=dev)
            for c0 in range(0, n_rows, CH):
                c1 = min(n_rows, c0 + CH)
                if c1 > c0:
                    buf[:c1 - c0].copy_(h_stack[c0:c1])
                for p in range(c0, c1):
                    self.stack.copy_(buf[p - c0])
                    self.tok_id.fill_(int(tokens[p + 1]))
                    self.front_graph.replay()
            del buf
        else:
            for p in range(n_rows):
                self.stack.copy_(h_stack[p])
                self.tok_id.fill_(int(tokens[p + 1]))
                self.front_graph.replay()
        if sync:
            torch.cuda.synchronize()
        return self

    @torch.no_grad()
    def post_verify_update(self, r, K, engine_h, bonus, tokens, verify_h_m=None, sync=True):
        self.ensure_cache()
        """Align MTP cache/tail/pos and next base inputs after verify accepted r of K drafts.
        Assumes draft chain K was just replayed from base pos p_base=P-1=engine.pos-1
        (old engine pos before verify was P)."""
        P = int(self.pos.item()) - K + 1  # old base pos p_base = P_old - 1
        # Actually pos after chain = p_base + K; so p_base = pos - K; P = p_base+1
        p_base = int(self.pos.item()) - K
        if r < K:
            new_pos = p_base + r + 1
            self.pos.fill_(new_pos)
            self.kv_len.fill_(new_pos)
            self.tail.copy_(self.tail_snaps[r])
            self.stack.copy_(engine_h)
            self.tok_id.fill_(int(bonus))
        else:
            # full accept: add one cached historical row via front-only catchup
            if self.front_graph is None:
                self.capture_front_graph()
            # verify h_m[K-1] corresponds to token at position p_base+K
            self.stack.copy_(verify_h_m[K - 1])
            self.tok_id.fill_(int(tokens[K]))
            self.front_graph.replay()
            self.stack.copy_(engine_h)
            self.tok_id.fill_(int(bonus))
        if sync:
            torch.cuda.synchronize()
        return self

    @torch.no_grad()
    def snapshot_prefix(self):
        """Cheap copy of MTP prefix state (no KV copy; prefix KV rows stay valid)."""
        self.ensure_cache()
        return dict(tail=self.tail.clone(),
                    pos=int(self.pos.item()), kv_len=int(self.kv_len.item()))

    @torch.no_grad()
    def restore_prefix(self, snap):
        self.ensure_cache()
        self.tail.copy_(snap['tail'])
        self.pos.fill_(int(snap['pos']))
        self.kv_len.fill_(int(snap['kv_len']))
        return self

    @torch.no_grad()
    def extend_prompt(self, h_prefix_last, h_suffix_stack, suffix_ids, base_pos, sync=True):
        """Extend MTP KV rows from a restored boundary at base_pos (processed tokens).

        h_prefix_last: hidden of token base_pos-1 (engine hidden before suffix).
        h_suffix_stack: [S,8192] trunk stacks of suffix tokens base_pos..base_pos+S-1.
        suffix_ids: tokens of suffix.
        """
        self.ensure_cache()
        if self.front_graph is None:
            self.capture_front_graph()
        S = len(suffix_ids)
        if S <= 0:
            return self
        dev = self.stack.device

        def _put(h, idx):
            x = h[idx] if h.ndim == 2 else h
            if x.device != dev:
                self.stack.copy_(x.to(dev))
            else:
                self.stack.copy_(x)

        _put(h_prefix_last, 0)
        self.tok_id.fill_(int(suffix_ids[0]))
        self.front_graph.replay()
        if S >= 2:
            if h_suffix_stack.device.type == 'cpu':
                CH = 1024
                buf = torch.empty((min(CH, S - 1), 8192), dtype=h_suffix_stack.dtype, device=dev)
                for c0 in range(0, S - 1, CH):
                    c1 = min(S - 1, c0 + CH)
                    buf[:c1 - c0].copy_(h_suffix_stack[c0:c1])
                    for j in range(c0, c1):
                        self.stack.copy_(buf[j - c0])
                        self.tok_id.fill_(int(suffix_ids[j + 1]))
                        self.front_graph.replay()
                del buf
            else:
                for j in range(S - 1):
                    self.stack.copy_(h_suffix_stack[j])
                    self.tok_id.fill_(int(suffix_ids[j + 1]))
                    self.front_graph.replay()
        if sync:
            torch.cuda.synchronize()
        return self

    @torch.no_grad()
    def prepare_graphs(self, Ks=(1, 2, 3, 4, 5)):
        self.ensure_cache()
        if self.front_graph is None:
            self.capture_front_graph()
        for K in Ks:
            if int(K) not in self.chain_graphs:
                self.capture_chain_graph(int(K))
        if self.graph is None:
            self.capture_graph()
        self.reset_state()
        return self

    @torch.no_grad()
    def rebuild_graphs(self, Ks=(1, 2, 3, 4, 5)):
        """Recapture MTP graphs after weight offload/reload changed device pointers.
        Only call when MTP prefix state is disposable (before prompt-context prefill)."""
        self.front_graph = None
        self.chain_graphs = {}
        self.graph = None
        self.prepare_graphs(Ks)
        return self

    @torch.no_grad()
    def draft_sampled_chain(self, K, temperature, top_p, top_k, generator=None, sync=True,
                            sampler=None):
        """Sample K draft tokens from filtered MTP distributions, storing q_logits[0:K]."""
        from .spec_sampling import sample_filtered_logits_tensor
        self.ensure_cache()
        assert self.graph is not None, 'call prepare_graphs() before sampled drafting'
        K = int(K)
        self.last_draft_native = False
        if sampler is not None:
            self._draft_stack_bak.copy_(self.stack)
            self._draft_tok_bak.copy_(self.tok_id)
            self._draft_tail_bak.copy_(self.tail)
            self._draft_pos_bak.copy_(self.pos)
            self._draft_kvl_bak.copy_(self.kv_len)
            for j in range(K):
                self.graph.replay()
                self.tail_snaps[j].copy_(self.tail)
                self.q_logits[j].copy_(self.logits)
                sampler.sample_row_into_conf(
                    self.logits, self.draft_ids[j:j + 1], desc_idx=j,
                    temperature=temperature, top_p=top_p, top_k=top_k, generator=generator)
                if j < K - 1:
                    self.tok_id.copy_(self.draft_ids[j:j + 1])
            ids_native = [int(x) for x in self.draft_ids[:K].tolist()]
            if all(x >= 0 for x in ids_native):
                self.last_draft_native = True
                return ids_native
            # exact rollback to pre-chain MTP state, then PyTorch reference sampling
            self.stack.copy_(self._draft_stack_bak)
            self.tok_id.copy_(self._draft_tok_bak)
            self.tail.copy_(self._draft_tail_bak)
            self.pos.copy_(self._draft_pos_bak)
            self.kv_len.copy_(self._draft_kvl_bak)
            if sync:
                torch.cuda.synchronize()
        for j in range(K):
            self.graph.replay()
            self.tail_snaps[j].copy_(self.tail)
            self.q_logits[j].copy_(self.logits)
            tok = sample_filtered_logits_tensor(
                self.logits, temperature=temperature, top_p=top_p, top_k=top_k,
                generator=generator).to(torch.int32).reshape(1)
            self.draft_ids[j:j + 1].copy_(tok)
            if j < K - 1:
                self.tok_id.copy_(tok)
        if sync:
            torch.cuda.synchronize()
        return [int(x) for x in self.draft_ids[:K].detach().cpu().tolist()]

    def _greedy_conf(self):
        self.ext.maxprob(self.logits, self._conf_t)
        return float(self._conf_t.item())

    @torch.no_grad()
    def draft_adaptive(self, Kmax, conf_thresh, sampled=False, temperature=1.0,
                       top_p=1.0, top_k=0, generator=None, sampler=None, sync=True):
        """Fast confidence-gated drafting: fixed K=2 chain prefix (one replay / no per-draft
        sync), then extend sequentially to Kmax only while confidence stays above thresh."""
        from .spec_sampling import sample_filtered_logits_tensor
        self.ensure_cache()
        assert self.graph is not None and self.front_graph is not None
        Kmax = int(max(1, min(5, int(Kmax))))
        K0 = min(2, Kmax)
        thr = float(conf_thresh)
        drafts = []
        if not sampled:
            self.chain_graphs[K0].replay()
            torch.cuda.synchronize()
            ids = [int(x) for x in self.draft_ids[:K0].tolist()]
            cf = [float(x) for x in self.confs[:K0].tolist()]
            last_step = 0
            for j in range(K0):
                drafts.append(ids[j]); self.last_conf = cf[j]; last_step = j
                if cf[j] < thr or j == Kmax - 1:
                    break
            if len(drafts) == K0 and K0 < Kmax and cf[K0 - 1] >= thr:
                self.tok_id.copy_(self.draft_ids[K0 - 1:K0])
                for j in range(K0, Kmax):
                    self.graph.replay()
                    self.tail_snaps[j].copy_(self.tail)
                    self.q_logits[j].copy_(self.logits)
                    self.draft_ids[j:j + 1].copy_(self.argmax_out)
                    conf = self._greedy_conf()
                    tok = int(self.argmax_out.item())
                    drafts.append(tok); self.last_conf = conf
                    if conf < thr or j == Kmax - 1:
                        break
                    self.tok_id.copy_(self.argmax_out)
            elif len(drafts) < K0:
                # truncated chain: roll MTP pos back to drafted prefix (KV rows beyond ignored)
                self.pos.fill_(int(self.pos.item()) - (K0 - len(drafts)))
                self.kv_len.copy_(self.pos)
            self.last_K = len(drafts)
            if sync:
                torch.cuda.synchronize()
            return drafts
        if sampler is not None:
            self._draft_stack_bak.copy_(self.stack); self._draft_tok_bak.copy_(self.tok_id)
            self._draft_tail_bak.copy_(self.tail); self._draft_pos_bak.copy_(self.pos)
            self._draft_kvl_bak.copy_(self.kv_len)
            self.last_draft_native = False
            K0 = min(2, Kmax)
            for j in range(K0):
                self.graph.replay()
                self.tail_snaps[j].copy_(self.tail)
                self.q_logits[j].copy_(self.logits)
                sampler.sample_row_into_conf(
                    self.logits, self.draft_ids[j:j + 1], desc_idx=j,
                    temperature=temperature, top_p=top_p, top_k=top_k, generator=generator)
                if j < K0 - 1:
                    self.tok_id.copy_(self.draft_ids[j:j + 1])
            ids = [int(x) for x in self.draft_ids[:K0].tolist()]
            cf = [float(x) for x in sampler.q_conf[:K0].tolist()]
            for j in range(K0):
                drafts.append(ids[j]); self.last_conf = cf[j]
                if cf[j] <= 0.0 or cf[j] < thr or j == Kmax - 1:
                    break
            if len(drafts) == K0 and K0 < Kmax and cf[K0 - 1] >= thr and all(x >= 0 for x in ids):
                self.tok_id.copy_(self.draft_ids[K0 - 1:K0])
                for j in range(K0, Kmax):
                    self.graph.replay()
                    self.tail_snaps[j].copy_(self.tail)
                    self.q_logits[j].copy_(self.logits)
                    sampler.sample_row_into_conf(
                        self.logits, self.draft_ids[j:j + 1], desc_idx=j,
                        temperature=temperature, top_p=top_p, top_k=top_k, generator=generator)
                    conf = float(sampler.q_conf[j].item())
                    tok = int(self.draft_ids[j].item())
                    drafts.append(tok); self.last_conf = conf
                    if tok < 0 or conf <= 0.0 or conf < thr or j == Kmax - 1:
                        break
                    self.tok_id.copy_(self.draft_ids[j:j + 1])
                if any(x < 0 for x in drafts):
                    self.stack.copy_(self._draft_stack_bak); self.tok_id.copy_(self._draft_tok_bak)
                    self.tail.copy_(self._draft_tail_bak); self.pos.copy_(self._draft_pos_bak)
                    self.kv_len.copy_(self._draft_kvl_bak)
                    self.last_draft_native = False
                    return self._draft_torch_adaptive(Kmax, conf_thresh, temperature, top_p,
                                                      top_k, generator, sync)
            if len(drafts) < K0:
                self.pos.fill_(int(self.pos.item()) - (K0 - len(drafts)))
                self.kv_len.copy_(self.pos)
            self.last_draft_native = True
            self.last_K = len(drafts)
            if sync:
                torch.cuda.synchronize()
            return drafts
        return self._draft_torch_adaptive(Kmax, conf_thresh, temperature, top_p, top_k,
                                          generator, sync)

    def _draft_torch_adaptive(self, Kmax, conf_thresh, temperature, top_p, top_k,
                              generator, sync):
        from .spec_sampling import sample_filtered_logits_tensor, filter_probs_logits
        drafts = []
        for j in range(Kmax):
            self.graph.replay()
            self.tail_snaps[j].copy_(self.tail)
            self.q_logits[j].copy_(self.logits)
            tok = sample_filtered_logits_tensor(
                self.logits, temperature=temperature, top_p=top_p, top_k=top_k,
                generator=generator).to(torch.int32).reshape(1)
            self.draft_ids[j:j + 1].copy_(tok)
            tid = int(tok.item())
            probs = filter_probs_logits(self.logits, temperature, top_p, top_k)
            conf = float(probs[tid].item()) if tid >= 0 else 0.0
            drafts.append(tid); self.last_conf = conf
            if conf < float(conf_thresh) or j == Kmax - 1:
                break
            self.tok_id.copy_(tok)
        self.last_K = len(drafts)
        if sync:
            torch.cuda.synchronize()
        return drafts

    @torch.no_grad()
    def draft_chain(self, K, sync=True):
        """Replay fixed-K draft chain from current base pos/stack/token; returns list draft ids."""
        self.ensure_cache()
        assert K in self.chain_graphs, 'call prepare_graphs() before prefill/drafting'
        g = self.chain_graphs[K]
        g.replay()
        if sync:
            torch.cuda.synchronize()
        return [int(x) for x in self.draft_ids[:K].detach().cpu().tolist()]

    def forward_eager(self):
        self.ensure_cache()
        self._step_ops()

    def capture_graph(self):
        assert self.graph is None
        self.ensure_cache()
        self.reset_state()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._step_ops()
        torch.cuda.current_stream().wait_stream(s)
        self.reset_state()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step_ops()
        self.graph = g
        self.reset_state()
        return g

    def step(self, use_graph=True, sync=True):
        if use_graph:
            if self.graph is None:
                self.capture_graph()
            self.graph.replay()
        else:
            self._step_ops()
        if sync:
            torch.cuda.synchronize()
        return self

    def get_argmax(self):
        return int(self.argmax_out.item())

    def get_logits_cpu(self):
        return self.logits.detach().float().cpu()
