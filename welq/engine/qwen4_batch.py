"""exp134 Phase 8C: concurrent multi-stream (B=2..4) native decode for Qwen4 WELQ.

Independent slots (max_batch configurable 2..4) each own isolated GDN ssm/conv state,
PLE conv state, QSA KV/scales/tail/group_keys and pos/kv_len.  Each batched step reads
every dense spine Col256 tile, shared-expert matrix, INT6 lm_head tile and deduplicated
MoE expert ONCE across all active rows (exp129 small-M Col256 + unique_experts union
kernels), while GDN/QSA per-slot kernels index row-local state.  B=1 remains the
dedicated Qwen4Engine graph/MTP path.
"""
from __future__ import annotations
import time
import numpy as np
import torch

EOS = 248044
HIDDEN = 2048
HC = 4


class Qwen4Batch:
    def __init__(self, engine, max_batch=4, verbose=False):
        self.eng = engine
        self.ext = engine.ext
        self.dev = engine.device
        self.max_batch = int(max_batch)
        assert 2 <= self.max_batch <= 4, 'Qwen4Batch max_batch must be 2..4'
        self.verbose = verbose
        self.eps = engine.eps
        eng = engine; dev = self.dev; MB = self.max_batch
        def f(*shape):
            return torch.empty(shape, dtype=torch.float32, device=dev)
        # ---- per-row activation / scratch buffers (rows 0..M-1 used) ----
        self.h_m = torch.zeros((MB, 8192), dtype=torch.float32, device=dev)
        self.tok_all = torch.zeros(MB, dtype=torch.int32, device=dev)
        self.ngram_m = torch.zeros((MB, 2048), dtype=torch.float32, device=dev)
        nstage = 4 * MB + MB * 16 * 66
        self._stage = torch.zeros(nstage, dtype=torch.uint8, pin_memory=True)
        self._stage_dev = torch.zeros(nstage, dtype=torch.uint8, device=dev)
        self._stage_np = self._stage.numpy()
        self._tok_np = self._stage_np[:4 * MB].view(np.int32)
        self._rows_np = self._stage_np[4 * MB:].reshape(MB * 16, 66)
        self._rows_dev = self._stage_dev[4 * MB:].view(MB * 16, 66)
        self._tok_dev = self._stage_dev[:4 * MB].view(torch.int32)
        self._rows_base = int(self._rows_np.ctypes.data)
        self._engram_offs = torch.empty(MB * 16, dtype=torch.int64)
        self._engram_offs_np = self._engram_offs.numpy()
        self.mixed_m = f(MB, 2048); self.xrot_m = f(MB, 2048); self.inj_m = f(MB, 4)
        self.hc_normed_m = f(MB, 8192); self.hc_w_m = f(MB, 256); self.hc_up_m = f(MB, 8192)
        self.npart_m = f(MB * 64)
        self.bar_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.bar_gen = torch.zeros(1, dtype=torch.int32, device=dev)
        self.part_buf = f(MB, 16, 8192)
        self.pos_slots = torch.zeros(MB, dtype=torch.int32, device=dev)
        self.kv_len_slots = torch.zeros(MB, dtype=torch.int32, device=dev)
        # dense outputs / partials
        self.qproj_m = f(MB, 8192); self.kproj_m = f(MB, 512); self.vproj_m = f(MB, 512)
        self.qk_out_m = f(MB, 640)
        self.y_qkv_m = f(MB, 8192); self.y_z_m = f(MB, 4096)
        self.conv_out_m = f(MB, 8192); self.gdn_norm_m = f(MB, 4096); self.ba_m = f(MB, 64)
        self.xrot_out_m = f(MB, 4096)
        # QSA per-slot scratch + batched multi-slot attention buffers
        self.qbuf_m = f(MB, 4096); self.gatebuf_m = f(MB, 4096); self.qidx_m = f(MB, 512)
        self.qsa_scores_m = f(MB, eng.max_groups)
        self.sel_m = torch.empty((MB, 2051), dtype=torch.int32, device=dev)
        self.qsa_pacc_m = f(MB, 16 * 32 * 256); self.qsa_pm_m = f(MB, 16 * 32); self.qsa_pl_m = f(MB, 16 * 32)
        self.attn_raw_m = f(MB, 4096)
        # MLP scratch
        self.y_sg_m = f(MB, 512); self.y_su_m = f(MB, 512); self.xrot_act_m = f(MB, 512)
        self.part_sg = f(MB, 8, 512); self.part_su = f(MB, 8, 512); self.part_sd = f(MB, 4, 2048)
        self.part_gdn_qkv = f(MB, 16, 8192); self.part_gdn_z = f(MB, 16, 4096)
        self.part_k = f(MB, 16, 512); self.part_v = f(MB, 16, 512)
        self.router_out_m = f(MB, 257)
        self.top8_ids_m = torch.zeros((MB, 8), dtype=torch.int32, device=dev)
        self.top8_w_m = f(MB, 8)
        self.uq_ids = torch.zeros(32, dtype=torch.int32, device=dev)
        self.uq_mask = torch.zeros(32, dtype=torch.uint8, device=dev)
        self.uq_w = f(32, 4); self.uq_slot = torch.zeros((32, 4), dtype=torch.int32, device=dev)
        self.uq_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.y_gu_u = f(32, MB, 1024); self.xr_u = f(32, MB, 512)
        self.y_part_m = f(MB, 8, 2048)
        self.logits_m = torch.zeros((MB, eng.V), dtype=torch.float32, device=dev)
        self.argmax_m = torch.zeros(MB, dtype=torch.int32, device=dev)
        self.pv_m = f(MB, 8192); self.pi_m = torch.zeros((MB, 8192), dtype=torch.int32, device=dev)
        # ---- isolated per-slot state ----
        self.ssm = {}; self.conv = {}; self.ple = {}
        self.kc = {}; self.vc = {}; self.ks = {}; self.vs = {}; self.tail = {}; self.gk = {}
        for L, lay in enumerate(eng.layers):
            if lay['type'] == 'gdn':
                self.ssm[L] = torch.zeros((MB, 32, 128, 128), dtype=torch.float32, device=dev)
                self.conv[L] = torch.zeros((MB, 3, 8192), dtype=torch.float32, device=dev)
            else:
                kdt = lay['kcache'].dtype; shape = lat = None
                self.kc[L] = torch.zeros((MB,) + tuple(lay['kcache'].shape), dtype=kdt, device=dev)
                self.vc[L] = torch.zeros((MB,) + tuple(lay['vcache'].shape), dtype=kdt, device=dev)
                self.ks[L] = torch.zeros((MB,) + tuple(lay['kscale'].shape), dtype=torch.float16, device=dev)
                self.vs[L] = torch.zeros((MB,) + tuple(lay['vscale'].shape), dtype=torch.float16, device=dev)
                self.tail[L] = torch.zeros((MB,) + tuple(lay['tail'].shape), dtype=torch.float32, device=dev)
                self.gk[L] = torch.zeros((MB,) + tuple(lay['group_keys'].shape), dtype=torch.float32, device=dev)
            if lay.get('has_ple'):
                self.ple[L] = torch.zeros((MB,) + tuple(lay['ple_conv_state'].shape), dtype=torch.float32, device=dev)
        self.state_bytes = sum(t.numel() * t.element_size() for d in (self.ssm, self.conv, self.ple,
                             self.kc, self.vc, self.ks, self.vs, self.tail, self.gk) for t in d.values())
        self.hist_slots = [[EOS, EOS] for _ in range(MB)]
        self.graphs = {}
        self.captured = False

    # ---------------- state management ----------------
    def zero_all(self):
        for d in (self.ssm, self.conv, self.ple, self.kc, self.vc, self.ks, self.vs, self.tail, self.gk):
            for t in d.values():
                t.zero_()
        self.pos_slots.zero_(); self.kv_len_slots.zero_()
        self._stage.zero_(); self._stage_dev.zero_()
        self.bar_count.zero_(); self.bar_gen.zero_()
        self.hist_slots = [[EOS, EOS] for _ in range(self.max_batch)]

    def copy_engine_to_slot(self, slot, hist=None):
        """Snapshot the B=1 engine state/KV cache into isolated batch slot `slot`."""
        eng = self.eng
        for L, lay in enumerate(eng.layers):
            if lay['type'] == 'gdn':
                self.ssm[L][slot].copy_(lay['ssm_state'])
                self.conv[L][slot].copy_(lay['conv_state'])
            else:
                pos = int(eng.pos.item())
                if pos > 0:
                    self.kc[L][slot][:pos].copy_(lay['kcache'][:pos])
                    self.vc[L][slot][:pos].copy_(lay['vcache'][:pos])
                    self.ks[L][slot][:pos].copy_(lay['kscale'][:pos])
                    self.vs[L][slot][:pos].copy_(lay['vscale'][:pos])
                self.tail[L][slot].copy_(lay['tail'])
                g = min(eng.max_groups, (pos + 7) // 4 + 2)
                if g > 0:
                    self.gk[L][slot][:g].copy_(lay['group_keys'][:g])
            if lay.get('has_ple'):
                self.ple[L][slot].copy_(lay['ple_conv_state'])
        self.pos_slots[slot] = int(eng.pos.item())
        self.kv_len_slots[slot] = int(eng.kv_len.item())
        self.hist_slots[slot] = list(eng.hist) if hist is None else list(hist)

    def copy_slot_to_engine(self, slot, logits_row=None):
        """Restore isolated batch slot `slot` into the B=1 engine global state."""
        eng = self.eng
        for L, lay in enumerate(eng.layers):
            if lay['type'] == 'gdn':
                lay['ssm_state'].copy_(self.ssm[L][slot])
                lay['conv_state'].copy_(self.conv[L][slot])
            else:
                pos = int(self.pos_slots[slot].item())
                if pos > 0:
                    lay['kcache'][:pos].copy_(self.kc[L][slot][:pos])
                    lay['vcache'][:pos].copy_(self.vc[L][slot][:pos])
                    lay['kscale'][:pos].copy_(self.ks[L][slot][:pos])
                    lay['vscale'][:pos].copy_(self.vs[L][slot][:pos])
                lay['tail'].copy_(self.tail[L][slot])
                lay['group_keys'].copy_(self.gk[L][slot])
            if lay.get('has_ple'):
                lay['ple_conv_state'].copy_(self.ple[L][slot])
        p = int(self.pos_slots[slot].item())
        eng.pos.fill_(p); eng.kv_len.fill_(int(self.kv_len_slots[slot].item()))
        eng.hist = list(self.hist_slots[slot])
        if logits_row is not None:
            eng.logits.copy_(self.logits_m[slot])
            eng.argmax_out.fill_(int(self.argmax_m[slot].item()))
            eng.h.copy_(self.h_m[slot])

    def move_slot(self, dst, src):
        """Compact an active slot: copy every isolated state/KV buffer src -> dst."""
        if dst == src:
            return
        for L, lay in enumerate(self.eng.layers):
            if lay['type'] == 'gdn':
                self.ssm[L][dst].copy_(self.ssm[L][src])
                self.conv[L][dst].copy_(self.conv[L][src])
            else:
                p = int(self.pos_slots[src].item())
                n = max(1, p)
                self.kc[L][dst][:n].copy_(self.kc[L][src][:n])
                self.vc[L][dst][:n].copy_(self.vc[L][src][:n])
                self.ks[L][dst][:n].copy_(self.ks[L][src][:n])
                self.vs[L][dst][:n].copy_(self.vs[L][src][:n])
                self.tail[L][dst].copy_(self.tail[L][src])
                g = min(self.eng.max_groups, (p + 7) // 4 + 2)
                if g > 0:
                    self.gk[L][dst][:g].copy_(self.gk[L][src][:g])
            if lay.get('has_ple'):
                self.ple[L][dst].copy_(self.ple[L][src])
        self.pos_slots[dst] = self.pos_slots[src]
        self.kv_len_slots[dst] = self.kv_len_slots[src]
        self.hist_slots[dst] = list(self.hist_slots[src])

    # ---------------- host pre-step: batched Engram gather ----------------
    def _offsets_into(self, h0, h1, h2, base):
        eng = self.eng
        e0 = 0 if h0 == EOS else -1
        e1 = 1 if h1 == EOS else -1
        maxs = 1 - (e0 if e0 > e1 else e1)
        s0 = h2 if maxs >= 0 else EOS
        s1 = h1 if maxs >= 1 else EOS
        s2 = h0 if maxs >= 2 else EOS
        MASK = 0xFFFFFFFFFFFFFFFF
        m = eng._ple_mult
        mix2 = (((s0 & MASK) * m[0]) & MASK) ^ (((s1 & MASK) * m[1]) & MASK)
        mix3 = (mix2 ^ (((s2 & MASK) * m[2]) & MASK)) & MASK
        sgn2 = mix2 - (1 << 64) if (mix2 >> 63) else mix2
        sgn3 = mix3 - (1 << 64) if (mix3 >> 63) else mix3
        v = eng._ple_vocab; o = eng._ple_offs; offs = self._engram_offs_np
        for i in range(8):
            offs[base + i] = sgn2 % v[i] + o[i]
            offs[base + i + 8] = sgn3 % v[i + 8] + o[i + 8]

    def pre_step(self, tokens):
        """tokens: list of M token ids for active slots 0..M-1.  Batches all M*16 Engram
        row gathers into ONE host call / contiguous H2D staging copy, updating slot hists."""
        t0 = time.perf_counter()
        M = len(tokens)
        assert M <= self.max_batch
        for t, tok in enumerate(tokens):
            tok = int(tok)
            h = self.hist_slots[t]; h.append(tok)
            self._offsets_into(h[-3], h[-2], h[-1], t * 16)
            self._tok_np[t] = tok
        self.eng.gather_engram_batch_host(self._rows_base, self._engram_offs[:M * 16])
        self._stage_dev.copy_(self._stage, non_blocking=True)
        self.pre_us = (time.perf_counter() - t0) * 1e6
        return self.pre_us

    # ---------------- batched forward ops for M=2..4 independent slots ----------------
    def _forward_ops(self, M):
        eng = self.eng; ext = self.ext; eps = self.eps; sg = eng.signs
        sg2048 = sg[2048]; sg4096 = sg[4096]
        # embeddings + Engram decode per active row
        for t in range(M):
            if eng.engram_v2:
                ext.embed_engram_v2(eng.embed, self._tok_dev[t:t + 1], self.h_m[t], 2048,
                                    self._rows_dev[t * 16:(t + 1) * 16],
                                    eng._v2_pair0_t, eng._v2_pair1_t, eng._v2_H_t, self.ngram_m[t])
            else:
                ext.embed_engram_v1(eng.embed, self._tok_dev[t:t + 1], self.h_m[t], 2048,
                                    self._rows_dev[t * 16:(t + 1) * 16],
                                    eng.engram_levels, eng.engram_H, self.ngram_m[t])
        for lay in eng.layers:
            L = lay['L']
            if lay.get('has_ple'):
                for t in range(M):
                    st = self.ple[L][t]
                    ext.gemv_bf16_dual(self.ngram_m[t], lay['ple_key'], eng.ple_key_raw, 8192,
                                       lay['ple_val'], eng.ple_value, 2048, 2048)
                    ext.rmsnorm_dual(eng.ple_key_raw, lay['ple_norm_key'], eng.ple_key_n,
                                     self.h_m[t], lay['ple_norm_query'], eng.ple_query_n, 2048, 4, eps)
                    ext.ple_gate_norm_conv(eng.ple_key_n, eng.ple_query_n, eng.ple_value,
                                           lay['ple_norm_conv'], lay['ple_conv'], st,
                                           self.h_m[t], 8192, eps)
            # ---- attention HC ----
            a = lay['attn_hc']
            ext.hc_prep_multi(self.h_m, a['norm'], a['down'], a['up'], sg2048,
                              self.hc_normed_m, self.hc_w_m, self.hc_up_m, self.mixed_m,
                              self.xrot_m, self.inj_m, self.npart_m, self.bar_count, self.bar_gen,
                              M, 1, eps)
            if lay['type'] == 'gdn':
                qkv = lay['qkv']; z = lay['z']; op = lay['oproj']
                assert qkv['sk'] == z['sk'], (qkv['sk'], z['sk'])
                ext.dense_multi2_mr(qkv['packed'], qkv['su'], qkv['sv'], self.part_gdn_qkv, 8192,
                                    z['packed'], z['su'], z['sv'], self.part_gdn_z, 4096,
                                    self.xrot_m, 2048, qkv['sk'], eng.lut10, M)
                ext.dense_epilogue2_mr(self.part_gdn_qkv, qkv['su'], sg[8192], self.y_qkv_m, 8192,
                                       qkv['sk'], self.part_gdn_z, z['su'], sg[4096], self.y_z_m,
                                       4096, z['sk'], M)
                ext.gdn_conv_ba_batch(self.y_qkv_m, lay['conv_w'], self.conv[L], self.conv_out_m,
                                      self.mixed_m, lay['ba_w'], self.ba_m, 8192, M)
                ext.gdn_recurrent2_batch(self.conv_out_m, self.y_z_m, self.ba_m, lay['A_log'],
                                         lay['dt_bias'], lay['norm_w'], self.ssm[L],
                                         self.gdn_norm_m, eps, M)
                ext.prewht_mr(self.gdn_norm_m, sg4096, self.xrot_out_m, M)
                ext.dense_mr(op['packed'], op['su'], self.xrot_out_m, op['sv'], self.part_buf,
                             eng.lut10, 2048, 4096, op['sk'], M)
                ext.dense_epi_addinj_mr(self.part_buf, op['su'], sg2048, self.h_m, self.inj_m,
                                        2048, op['sk'], M)
            else:
                qp = lay['q_proj']; kp = lay['k_proj']; vp = lay['v_proj']; op = lay['o_proj']
                assert qp['sk'] == kp['sk'] == vp['sk'], (qp['sk'], kp['sk'], vp['sk'])
                ext.dense_multi3_mr(qp['packed'], qp['su'], qp['sv'], self.part_buf, 8192,
                                    kp['packed'], kp['su'], kp['sv'], self.part_k, 512,
                                    vp['packed'], vp['su'], vp['sv'], self.part_v, 512,
                                    self.xrot_m, 2048, qp['sk'], eng.lut10, M)
                ext.dense_epilogue3_mr(self.part_buf, qp['su'], sg[8192], self.qproj_m, 8192, qp['sk'],
                                       self.part_k, kp['su'], sg[512], self.kproj_m, 512, kp['sk'],
                                       self.part_v, vp['su'], sg[512], self.vproj_m, 512, vp['sk'], M)
                ext.gemv_int8_mr(self.mixed_m, lay['idx_q'], lay['idx_scale'], self.qk_out_m,
                                 640, 2048, M)
                # stateful QSA: post_fused and attention run as multi-slot kernels (grid.y=slot);
                # each slot indexes its own KV/scales/tail/group_keys/pos. select loops slots
                # (its fused long-context path uses one grid barrier counter).
                kc_all = self.kc[L]; vc_all = self.vc[L]
                ks_all = self.ks[L]; vs_all = self.vs[L]
                kc_s = kc_all[0].numel() * kc_all.element_size()
                vc_s = vc_all[0].numel() * vc_all.element_size()
                ks_s = ks_all[0].numel() * ks_all.element_size()
                vs_s = vs_all[0].numel() * vs_all.element_size()
                gk_s = self.gk[L][0].numel()
                ext.qsa_post_fused_slots(self.qproj_m, lay['q_norm_w'], self.kproj_m, self.vproj_m,
                                         lay['k_norm_w'], eng.cos_tab, eng.sin_tab, self.pos_slots,
                                         kc_all, vc_all, ks_all, vs_all, self.qbuf_m, self.gatebuf_m,
                                         self.qk_out_m, lay['idx_qln'], lay['idx_kln'], self.qidx_m,
                                         self.tail[L], self.gk[L], eps, eng.kv_mode, M,
                                         kc_s, vc_s, ks_s, vs_s, gk_s)
                ext.qsa_select_slots(self.qidx_m, self.gk[L], self.qsa_scores_m, self.pos_slots,
                                     self.sel_m, eng.max_groups, M, gk_s)
                ext.qsa_attn_pass1_slots(self.qbuf_m, kc_all, vc_all, ks_all, vs_all, self.sel_m,
                                         self.pos_slots, self.qsa_pacc_m, self.qsa_pm_m, self.qsa_pl_m,
                                         eng.kv_mode, M, kc_s, vc_s, ks_s, vs_s)
                ext.qsa_attn_pass2_slots(self.qsa_pacc_m, self.qsa_pm_m, self.qsa_pl_m,
                                         self.attn_raw_m, M)
                ext.gate_prewht4096_slots(self.attn_raw_m, self.gatebuf_m, sg4096, self.xrot_out_m, M)
                ext.dense_mr(op['packed'], op['su'], self.xrot_out_m, op['sv'], self.part_buf,
                             eng.lut10, 2048, 4096, op['sk'], M)
                ext.dense_epi_addinj_mr(self.part_buf, op['su'], sg2048, self.h_m, self.inj_m,
                                        2048, op['sk'], M)
            # ---- MLP HC ----
            a = lay['mlp_hc']
            ext.hc_prep_multi(self.h_m, a['norm'], a['down'], a['up'], sg2048,
                              self.hc_normed_m, self.hc_w_m, self.hc_up_m, self.mixed_m,
                              self.xrot_m, self.inj_m, self.npart_m, self.bar_count, self.bar_gen,
                              M, 1, eps)
            sgm = lay['shared_gate']; supm = lay['shared_up']; sdm = lay['shared_down']
            assert sgm['sk'] == supm['sk'], (sgm['sk'], supm['sk'])
            ext.dense_multi2_mr(sgm['packed'], sgm['su'], sgm['sv'], self.part_sg, 512,
                                supm['packed'], supm['su'], supm['sv'], self.part_su, 512,
                                self.xrot_m, 2048, sgm['sk'], eng.lut10, M)
            ext.shared_epi_act_mr(self.part_sg, sgm['su'], self.part_su, supm['su'],
                                  sg[512], sg[512], self.xrot_act_m, sgm['sk'], supm['sk'], M)
            ext.gemv_bf16_mr(self.mixed_m, lay['router_gate_w'], self.router_out_m, 257, 2048, M)
            ext.router_topk_mr(self.router_out_m, self.top8_ids_m, self.top8_w_m, M)
            ext.moe_dedup_mr(self.top8_ids_m, self.top8_w_m, M, self.uq_ids, self.uq_mask,
                             self.uq_w, self.uq_slot, self.uq_count)
            ex = lay['experts']
            gm = ext.moe_gateup_mr_legacy if getattr(eng, 'mr_legacy', False) else ext.moe_gateup_mr
            gm(ex['gu_packed'], ex['gu_off'], ex['gu_su'], ex['gu_sv'],
               sg[1024], self.xrot_m, self.uq_ids, self.uq_mask, self.uq_count,
               ex['rate_of'], self.y_gu_u, eng.lut7, eng.lut10, M)
            ext.moe_prep_mr(self.y_gu_u, ex['dn_sv'], sg[512], self.uq_ids, self.uq_mask,
                            self.uq_count, self.xr_u, M)
            dm = ext.moe_down_mr_legacy if getattr(eng, 'mr_legacy', False) else ext.moe_down_mr
            dm(ex['dn_packed'], ex['dn_off'], ex['dn_su'], sg[2048], self.xr_u,
               self.uq_ids, self.uq_mask, self.uq_w, self.uq_slot, self.uq_count,
               ex['rate_of'], self.y_part_m, eng.lut7, eng.lut10, M)
            ext.dense_mr(sdm['packed'], sdm['su'], self.xrot_act_m, sdm['sv'], self.part_sd,
                         eng.lut10, 2048, 512, sdm['sk'], M)
            ext.moe_shared_epi_combine_mr(self.part_sd, sdm['su'], sg[2048], self.y_part_m,
                                          self.router_out_m, self.h_m, self.inj_m, sdm['sk'], M)
        # final mixer + shared INT6 lm_head across all M rows + per-slot pos advance
        fx = eng.fixed
        ext.hc_prep_multi(self.h_m, fx['norm'], fx['down'], fx['up'], eng.empty_f32,
                          self.hc_normed_m, self.hc_w_m, self.hc_up_m, self.mixed_m,
                          self.xrot_m, self.inj_m, self.npart_m, self.bar_count, self.bar_gen,
                          M, 0, eps)
        ext.lmhead_int6_mr(eng.lm_payload, eng.lm_scales, self.xrot_m, self.logits_m,
                           self.argmax_m, self.pv_m, self.pi_m, eng.V, 1024, M)
        ext.batch_step_end(self.pos_slots, self.kv_len_slots, M)

    def capture_graph(self, M):
        assert M in (2, 3, 4), M
        self.zero_all()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._forward_ops(M)
        torch.cuda.current_stream().wait_stream(s)
        self.zero_all()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_ops(M)
        self.graphs[M] = g
        self.zero_all()
        return g

    def capture_graphs(self, ms=(2, 3, 4)):
        for m in ms:
            if m not in self.graphs:
                self.capture_graph(m)
        self.captured = True
        return self.graphs

    @torch.no_grad()
    def step(self, tokens, sync=True):
        """Run one batched decode step for active rows 0..M-1 (M=2..4)."""
        M = len(tokens)
        assert 2 <= M <= self.max_batch, M
        if M not in self.graphs:
            self.capture_graph(M)
        pre_us = self.pre_step(tokens)
        g = self.graphs[M]
        g.replay()
        if sync:
            torch.cuda.synchronize()
        return pre_us

    @torch.no_grad()
    def replay_only(self, M):
        self.graphs[M].replay()
