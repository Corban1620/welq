"""exp129 small-M fused decode-verify engine for Qwen4 WELQ backbones.

Dedicated native path for M = K+1 in {2,3,4}: dense spine, shared expert and INT6 lm_head
read weights once across M activations; MoE dedups unique_expert_ids on GPU with a uint8
token_mask; fixed-M graphs use dynamic pos/kv and have no host sync inside the graph.
Exact rollback uses a 1-slot backup of GDN ssm_state + conv_state + PLE conv_state + QSA
tail (<=65 MB total); QSA KV is truncated via pos/kv_len and rewritten by the accepted
prefix rerun through the normal B=1 graph.
"""
from __future__ import annotations
import os
import numpy as np, torch, time, math
EOS = 248044
HIDDEN = 2048
HC = 4
TAP_LAYERS = (19, 23, 27, 31, 35)
TAP_NEXT = {L + 1: i for i, L in enumerate(TAP_LAYERS)}


class Qwen4Verify:
    def __init__(self, engine, M, verbose=False, capture_taps=False):
        self.eng = engine
        self.ext = engine.ext
        self.dev = engine.device
        self.M = int(M)
        assert self.M in (2, 3, 4, 5, 6, 7, 8), self.M
        self.K = self.M - 1
        self.eps = engine.eps
        self.verbose = verbose
        self.capture_taps = bool(capture_taps)
        dev = self.dev
        eng = engine
        # ---------------- scratch buffers ----------------
        def f(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=dev)
        self.h_m = torch.zeros((self.M, 8192), dtype=torch.float32, device=dev)
        # exp137 tiny static target-tap buffer (5 layers x hidden 2048) only when enabled
        self.dflash_taps = (torch.zeros((self.M, 5, 2048), dtype=torch.float32, device=dev)
                            if self.capture_taps else None)
        self.tok_m = torch.zeros(self.M, dtype=torch.int32, device=dev)
        self.ngram_m = torch.zeros((self.M, 2048), dtype=torch.float32, device=dev)
        nstage = 4 * self.M + self.M * 16 * 66
        self._stage = torch.zeros(nstage, dtype=torch.uint8, pin_memory=True)
        self._stage_dev = torch.zeros(nstage, dtype=torch.uint8, device=dev)
        self._stage_np = self._stage.numpy()
        self._tok_np = self._stage_np[:4 * self.M].view(np.int32)
        self._rows_np = self._stage_np[4 * self.M:].reshape(self.M * 16, 66)
        self._rows_mv = memoryview(self._rows_np).cast('B')
        self._row_mvs = [self._rows_mv[i * 66:(i + 1) * 66] for i in range(self.M * 16)]
        self._rows_dev = self._stage_dev[4 * self.M:].view(self.M * 16, 66)
        self._tok_dev = self._stage_dev[:4 * self.M].view(torch.int32)
        self._engram_offs = torch.empty(self.M * 16, dtype=torch.int64)
        self._engram_offs_np = self._engram_offs.numpy()
        self.mixed_m = f((self.M, 2048)); self.xrot_m = f((self.M, 2048)); self.inj_m = f((self.M, 4))
        self.hc_normed_m = f((self.M, 8192)); self.hc_w_m = f((self.M, 256)); self.hc_up_m = f((self.M, 8192))
        self.npart_m = f((self.M * 64,))
        self.bar_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.bar_gen = torch.zeros(1, dtype=torch.int32, device=dev)
        self.part_buf = f((self.M, 16, 8192))
        self.pos_m = torch.zeros(self.M, dtype=torch.int32, device=dev)
        # dense outputs
        self.qproj_m = f((self.M, 8192)); self.kproj_m = f((self.M, 512)); self.vproj_m = f((self.M, 512))
        self.qk_out_m = f((self.M, 640))
        self.y_qkv_m = f((self.M, 8192)); self.y_z_m = f((self.M, 4096))
        self.conv_out_m = f((self.M, 8192)); self.gdn_norm_m = f((self.M, 4096)); self.ba_m = f((self.M, 64))
        self.xrot_out_m = f((self.M, 4096))
        self.qbuf = f(4096); self.gatebuf = f(4096); self.qidx = f(512); self.qsa_scores = f(eng.max_groups)
        self.qsa_sel = torch.empty(2051, dtype=torch.int32, device=dev)
        # exp132 batched M-query QSA select (one shared group_keys pass, M parallel select blocks)
        self.qbuf_m = f((self.M, 4096)); self.gatebuf_m = f((self.M, 4096))
        self.qidx_m = f((self.M, 512)); self.qsa_scores_m = f((self.M, eng.max_groups))
        self.qsa_sel_m = torch.empty((self.M, 2051), dtype=torch.int32, device=dev)
        self.cap_dspine = bool(getattr(engine, 'capture_dspine_state', False))
        self.qsa_sel_by_lid = ({lid: torch.empty((self.M, 2051), dtype=torch.int32, device=dev)
                                for lid in getattr(engine, '_dspine_qsa_lids', ())}
                               if self.cap_dspine else {})
        self.gdn_x_by_lid = ({lid: torch.empty((self.M, 2048), dtype=torch.float32, device=dev)
                              for lid in getattr(engine, '_dspine_gdn_lids', ())}
                             if self.cap_dspine else {})
        self.qsa_pacc = f(16 * 32 * 256); self.qsa_pm = f(16 * 32); self.qsa_pl = f(16 * 32)
        self.qsa_pacc_m = f((self.M, 512, 256))
        self.qsa_pm_m = f((self.M, 512)); self.qsa_pl_m = f((self.M, 512))
        self.attn_raw = f(4096); self.attn_raw_m = f((self.M, 4096))
        # mlp
        self.y_sg_m = f((self.M, 512)); self.y_su_m = f((self.M, 512)); self.xrot_act_m = f((self.M, 512))
        self.part_sg = f((self.M, 8, 512)); self.part_su = f((self.M, 8, 512)); self.part_sd = f((self.M, 4, 2048))
        self.part_gdn_qkv = f((self.M, 16, 8192)); self.part_gdn_z = f((self.M, 16, 4096))
        self.part_k = f((self.M, 16, 512)); self.part_v = f((self.M, 16, 512))
        self.router_out_m = f((self.M, 257))
        self.top8_ids_m = torch.zeros((self.M, 8), dtype=torch.int32, device=dev)
        self.top8_w_m = f((self.M, 8))
        nq = self.M * 8
        self.uq_ids = torch.zeros(nq, dtype=torch.int32, device=dev)
        self.uq_mask = torch.zeros(nq, dtype=torch.uint8, device=dev)
        self.uq_w = f((nq, 8))
        self.uq_slot = torch.zeros((nq, 8), dtype=torch.int32, device=dev)
        self.uq_count = torch.zeros(1, dtype=torch.int32, device=dev)
        self.y_gu_u = f((nq, self.M, 1024))
        self.xr_u = f((nq, self.M, 512))
        self.y_part_m = f((self.M, 8, 2048))
        self.y_shared_m = f((self.M, 2048))
        self.logits_m = torch.zeros((self.M, eng.V), dtype=torch.float32, device=dev)
        self.argmax_m = torch.zeros(self.M, dtype=torch.int32, device=dev)
        self.pv_m = f((self.M, 8192)); self.pi_m = torch.zeros((self.M, 8192), dtype=torch.int32, device=dev)
        # rollback backups (1 slot <=65MB), shared across all verify-M objects attached
        # to the same engine (exp135: rollback graphs capture stable shared pointers,
        # avoiding 4 extra 63 MB backup copies for M=2..6).
        self.ssm_bak = {}; self.conv_bak = {}; self.ple_bak = {}; self.tail_bak = {}
        bak_cache = getattr(eng, '_verify_bak_cache', None)
        if bak_cache is None:
            bak_cache = {}; eng._verify_bak_cache = bak_cache
        def _shared(key, template):
            t = bak_cache.get(key)
            if t is None:
                t = torch.empty_like(template); bak_cache[key] = t
            return t
        backup_bytes = 0
        for L, lay in enumerate(eng.layers):
            if lay['type'] == 'gdn':
                self.ssm_bak[L] = _shared(('ssm', L), lay['ssm_state'])
                backup_bytes += lay['ssm_state'].numel() * 4
                self.conv_bak[L] = _shared(('conv', L), lay['conv_state'])
                backup_bytes += lay['conv_state'].numel() * 4
            if lay['has_ple']:
                self.ple_bak[L] = _shared(('ple', L), lay['ple_conv_state'])
                backup_bytes += lay['ple_conv_state'].numel() * 4
            if lay['type'] == 'qsa':
                self.tail_bak[L] = _shared(('tail', L), lay['tail'])
                backup_bytes += lay['tail'].numel() * 4
        self.pos_bak = _shared(('pos',), torch.zeros(1, dtype=torch.int32, device=dev))
        self.kvl_bak = _shared(('kvl',), torch.zeros(1, dtype=torch.int32, device=dev))
        self.bonus_m = torch.zeros(1, dtype=torch.int32, device=dev)
        backup_bytes += 8
        self.backup_bytes = int(backup_bytes)
        # saved per-layer accepted-prefix inputs for fast exact rollback replay
        self.gdn_layers = [(L, lay) for L, lay in enumerate(eng.layers) if lay['type'] == 'gdn']
        self.qsa_layers = [(L, lay) for L, lay in enumerate(eng.layers) if lay['type'] == 'qsa']
        self.save_qkv = torch.empty((len(self.gdn_layers), self.M, 8192), dtype=torch.float32, device=dev)
        self.save_ba = torch.empty((len(self.gdn_layers), self.M, 64), dtype=torch.float32, device=dev)
        self.save_qk_full = torch.empty((len(self.qsa_layers), self.M, 640), dtype=torch.float32, device=dev)
        # exp135 batched rollback pointer tables + per-layer conv-output scratch
        nl = len(self.gdn_layers)
        self.rb_qkv = torch.zeros((max(1, nl), self.M, 8192), dtype=torch.float32, device=dev)
        if nl > 0:
            def ptrs(vals):
                return torch.tensor(vals, dtype=torch.int64, device=dev)
            self.rb_conv_x = ptrs([self.save_qkv[gi].data_ptr() for gi in range(nl)])
            self.rb_conv_w = ptrs([lay['conv_w'].data_ptr() for _, lay in self.gdn_layers])
            self.rb_conv_sin = ptrs([self.conv_bak[L].data_ptr() for L, _ in self.gdn_layers])
            self.rb_conv_sout = ptrs([lay['conv_state'].data_ptr() for _, lay in self.gdn_layers])
            self.rb_conv_out = ptrs([self.rb_qkv[gi].data_ptr() for gi in range(nl)])
            self.rb_rec_qkv = self.rb_conv_out
            self.rb_rec_ba = ptrs([self.save_ba[gi].data_ptr() for gi in range(nl)])
            self.rb_rec_alog = ptrs([lay['A_log'].data_ptr() for _, lay in self.gdn_layers])
            self.rb_rec_dtb = ptrs([lay['dt_bias'].data_ptr() for _, lay in self.gdn_layers])
            self.rb_rec_sin = ptrs([self.ssm_bak[L].data_ptr() for L, _ in self.gdn_layers])
            self.rb_rec_sout = ptrs([lay['ssm_state'].data_ptr() for _, lay in self.gdn_layers])
        self.gdn_conv_tmp = f(8192); self.gdn_norm_tmp = f(4096)
        self.dummy_z = torch.zeros(4096, dtype=torch.float32, device=dev)
        self.dummy_z_m = torch.zeros((self.M, 4096), dtype=torch.float32, device=dev)
        self.ple_snaps = {}
        for L, lay in enumerate(eng.layers):
            if lay['has_ple']:
                self.ple_snaps[L] = [torch.empty_like(lay['ple_conv_state']) for _ in range(self.M - 1)]
        self.rollback_scratch_bytes = int(self.save_qkv.numel()*4 + self.save_ba.numel()*4
                                          + self.save_qk_full.numel()*4
                                          + sum(t.numel()*t.element_size() for lst in self.ple_snaps.values() for t in lst))
        # fused single-launch backup/restore pointer tables (fixed tensor addresses)
        bk_pairs = []
        for L, lay in enumerate(eng.layers):
            if L in self.ssm_bak:
                bk_pairs.append((lay['ssm_state'], self.ssm_bak[L]))
                bk_pairs.append((lay['conv_state'], self.conv_bak[L]))
            if L in self.ple_bak:
                bk_pairs.append((lay['ple_conv_state'], self.ple_bak[L]))
            if L in self.tail_bak:
                bk_pairs.append((lay['tail'], self.tail_bak[L]))
        bk_pairs.append((eng.pos, self.pos_bak)); bk_pairs.append((eng.kv_len, self.kvl_bak))
        for a, b in bk_pairs:
            assert a.is_contiguous() and b.is_contiguous() and a.numel() == b.numel()
        self.bk_src = torch.tensor([a.data_ptr() for a, b in bk_pairs], dtype=torch.int64, device=dev)
        self.bk_dst = torch.tensor([b.data_ptr() for a, b in bk_pairs], dtype=torch.int64, device=dev)
        self.bk_sizes = torch.tensor([a.numel() * a.element_size() for a, b in bk_pairs], dtype=torch.int64, device=dev)
        self.bk_total = int(sum(a.numel() * a.element_size() for a, b in bk_pairs))
        assert self.bk_total == self.backup_bytes
        self.graph = None
        self.rollback_graphs = {}
        self.hist_before = None
        self.captured = False

    def release_backup_buffers(self):
        # exp135 rollback graphs capture direct pointers to these backup tensors;
        # keep them allocated so graph replay never touches freed storage.
        self._backups_allocated = True
        return

    def ensure_backup_buffers(self):
        if getattr(self, '_backups_allocated', True):
            return
        eng = self.eng
        backup_bytes = 0
        for L, lay in enumerate(eng.layers):
            if lay['type'] == 'gdn':
                self.ssm_bak[L] = torch.empty_like(lay['ssm_state'])
                backup_bytes += lay['ssm_state'].numel() * 4
                self.conv_bak[L] = torch.empty_like(lay['conv_state'])
                backup_bytes += lay['conv_state'].numel() * 4
            if lay['has_ple']:
                self.ple_bak[L] = torch.empty_like(lay['ple_conv_state'])
                backup_bytes += lay['ple_conv_state'].numel() * 4
            if lay['type'] == 'qsa':
                self.tail_bak[L] = torch.empty_like(lay['tail'])
                backup_bytes += lay['tail'].numel() * 4
        bk_pairs = []
        for L, lay in enumerate(eng.layers):
            if L in self.ssm_bak:
                bk_pairs.append((lay['ssm_state'], self.ssm_bak[L]))
                bk_pairs.append((lay['conv_state'], self.conv_bak[L]))
            if L in self.ple_bak:
                bk_pairs.append((lay['ple_conv_state'], self.ple_bak[L]))
            if L in self.tail_bak:
                bk_pairs.append((lay['tail'], self.tail_bak[L]))
        bk_pairs.append((eng.pos, self.pos_bak)); bk_pairs.append((eng.kv_len, self.kvl_bak))
        new_dst = torch.tensor([b.data_ptr() for a, b in bk_pairs], dtype=torch.int64)
        assert len(new_dst) == self.bk_dst.numel()
        self.bk_dst.copy_(new_dst)
        new_src = torch.tensor([a.data_ptr() for a, b in bk_pairs], dtype=torch.int64)
        assert torch.equal(new_src, self.bk_src.cpu())
        assert backup_bytes + 8 == self.backup_bytes, (backup_bytes + 8, self.backup_bytes)
        self._backups_allocated = True

    # ---------------- backup/restore ----------------
    def _sk(self, orig, cap=16):
        o = int(orig)
        if o == 16 and int(cap) >= 8:
            return 8
        return o

    def _backup_state(self):
        self.ext.vbackup_copy(self.bk_src, self.bk_dst, self.bk_sizes)

    def _restore_state(self):
        self.ext.vbackup_copy(self.bk_dst, self.bk_src, self.bk_sizes)

    # ---------------- host pre-step (Engram rows + tokens) ----------------
    def _ngram_offsets_from(self, h0, h1, h2):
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
        v = eng._ple_vocab; o = eng._ple_offs
        return sgn2, sgn3, v, o

    def _ngram_offsets_into(self, h0, h1, h2, base):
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
        v = eng._ple_vocab; o = eng._ple_offs
        offs = self._engram_offs_np
        for i in range(8):
            offs[base + i] = sgn2 % v[i] + o[i]
            offs[base + i + 8] = sgn3 % v[i + 8] + o[i + 8]

    def pre_step(self, tokens):
        """tokens: list of M token ids.  Gathers Engram rows for all M tokens in one
        host pass into pinned staging and ships one contiguous H2D copy."""
        assert len(tokens) == self.M
        eng = self.eng
        self.hist_before = list(eng.hist)
        local = list(eng.hist)
        t0 = time.perf_counter()
        for t, tok in enumerate(tokens):
            tok = int(tok)
            local.append(tok)
            self._ngram_offsets_into(local[-3], local[-2], local[-1], t * 16)
            self._tok_np[t] = tok
        rows_base = int(self._rows_np.ctypes.data)
        eng.gather_engram_batch_host(rows_base, self._engram_offs)
        self._stage_dev.copy_(self._stage, non_blocking=True)
        self.pre_us = (time.perf_counter() - t0) * 1e6
        return self.pre_us

    def _stage_rows_ptr_offset(self, t):
        base = int(self._rows_np.ctypes.data)
        return base + t * 16 * 66

    # ---------------- forward ops for M tokens ----------------
    def _forward_ops_m(self):
        eng = self.eng; ext = self.ext; M = self.M; eps = self.eps
        sg = eng.signs; sg2048 = sg[2048]; sg4096 = sg[4096]
        # backup + positions + embeddings
        self._backup_state()
        ext.vfill_positions(eng.pos, self.pos_m, M)
        for t in range(M):
            ext.embed_engram_v2(eng.embed, self._tok_dev[t:t + 1], self.h_m[t], 2048,
                                self._rows_dev[t * 16:(t + 1) * 16],
                                eng._v2_pair0_t, eng._v2_pair1_t, eng._v2_H_t, self.ngram_m[t])
        gi = 0; qi = 0
        for lay in eng.layers:
            li = lay['L']
            if lay['has_ple']:
                for t in range(M):
                    ext.gemv_bf16_dual(self.ngram_m[t], lay['ple_key'], eng.ple_key_raw, 8192,
                                       lay['ple_val'], eng.ple_value, 2048, 2048)
                    ext.rmsnorm_dual(eng.ple_key_raw, lay['ple_norm_key'], eng.ple_key_n,
                                     self.h_m[t], lay['ple_norm_query'], eng.ple_query_n, 2048, 4, eps)
                    ext.ple_gate_norm_conv(eng.ple_key_n, eng.ple_query_n, eng.ple_value,
                                           lay['ple_norm_conv'], lay['ple_conv'], lay['ple_conv_state'],
                                           self.h_m[t], 8192, eps)
                    if t < M - 1:
                        self.ple_snaps[lay['L']][t].copy_(lay['ple_conv_state'])
            # attention HC
            a = lay['attn_hc']
            ext.hc_prep_multi(self.h_m, a['norm'], a['down'], a['up'], sg2048,
                              self.hc_normed_m, self.hc_w_m, self.hc_up_m, self.mixed_m,
                              self.xrot_m, self.inj_m, self.npart_m, self.bar_count, self.bar_gen,
                              M, 1, eps)
            if self.capture_taps and ((li - 1) in TAP_LAYERS):
                self.dflash_taps[:, TAP_NEXT[li], :].copy_(self.mixed_m)
            if self.cap_dspine and li in self.gdn_x_by_lid:
                self.gdn_x_by_lid[li].copy_(self.mixed_m)
            if lay['type'] == 'gdn':
                qkv = lay['qkv']; z = lay['z']; op = lay['oproj']
                sqkv = self.save_qkv[gi]; sba = self.save_ba[gi]
                assert qkv['sk'] == z['sk'], (qkv['sk'], z['sk'])
                sk_qz = self._sk(qkv['sk'])
                ext.dense_multi2_mr(qkv['packed'], qkv['su'], qkv['sv'], self.part_gdn_qkv, 8192,
                                    z['packed'], z['su'], z['sv'], self.part_gdn_z, 4096,
                                    self.xrot_m, 2048, self._sk(qkv['sk']), eng.lut10, M)
                ext.dense_epilogue2_mr(self.part_gdn_qkv, qkv['su'], sg[8192], sqkv, 8192, sk_qz,
                                       self.part_gdn_z, z['su'], sg[4096], self.y_z_m, 4096, sk_qz, M)
                ext.gdn_conv_ba_mr(sqkv, lay['conv_w'], lay['conv_state'], self.conv_out_m,
                                   self.mixed_m, lay['ba_w'], sba, 8192, M)
                ext.gdn_recurrent2_mr(self.conv_out_m, self.y_z_m, sba,
                                      lay['A_log'], lay['dt_bias'], lay['norm_w'], lay['ssm_state'],
                                      self.gdn_norm_m, eps, M)
                ext.prewht_mr(self.gdn_norm_m, sg4096, self.xrot_out_m, M)
                gi += 1
                ext.dense_mr(op['packed'], op['su'], self.xrot_out_m, op['sv'], self.part_buf,
                             eng.lut10, 2048, 4096, self._sk(op['sk']), M)
                ext.dense_epi_addinj_mr(self.part_buf, op['su'], sg2048, self.h_m, self.inj_m,
                                        2048, self._sk(op['sk']), M)
            else:
                qp = lay['q_proj']; kp = lay['k_proj']; vp = lay['v_proj']; op = lay['o_proj']
                assert qp['sk'] == kp['sk'] == vp['sk'], (qp['sk'], kp['sk'], vp['sk'])
                sk_qkv = self._sk(qp['sk'])
                ext.dense_multi3_mr(qp['packed'], qp['su'], qp['sv'], self.part_buf, 8192,
                                    kp['packed'], kp['su'], kp['sv'], self.part_k, 512,
                                    vp['packed'], vp['su'], vp['sv'], self.part_v, 512,
                                    self.xrot_m, 2048, sk_qkv, eng.lut10, M)
                ext.dense_epilogue3_mr(self.part_buf, qp['su'], sg[8192], self.qproj_m, 8192, sk_qkv,
                                       self.part_k, kp['su'], sg[512], self.kproj_m, 512, sk_qkv,
                                       self.part_v, vp['su'], sg[512], self.vproj_m, 512, sk_qkv, M)
                sqk = self.save_qk_full[qi]
                ext.gemv_int8_mr(self.mixed_m, lay['idx_q'], lay['idx_scale'], sqk, 640, 2048, M)
                # exp132: run all M post_fused first (KV/tail/group_keys sequential update;
                # group_keys changes only at slot3 of a group, which is excluded from earlier
                # tokens' G_t bound), then one batched M-query score+parallel select.
                _idx_dt = getattr(eng, 'qsa_indexer_dtype', 'fp32')
                _tier = lay.get('tier') if getattr(eng, 'tiered_mirror', None) is not None else None
                if _idx_dt != 'fp32':
                    _base_pos = int(eng.pos.item())
                    for t in range(M):
                        pos_t = self.pos_m[t:t + 1]
                        if _tier is not None:
                            ext.qsa_post_fused_nogk_tier(
                                self.qproj_m[t], lay['q_norm_w'], self.kproj_m[t], self.vproj_m[t],
                                lay['k_norm_w'], eng.cos_tab, eng.sin_tab, pos_t,
                                lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                                self.qbuf_m[t], self.gatebuf_m[t], sqk[t], lay['idx_qln'],
                                lay['idx_kln'], self.qidx_m[t], lay['tail'], eng._dummy_gk,
                                eps, eng.kv_mode, _tier['host_k'], _tier['host_v'],
                                _tier['host_ks'], _tier['host_vs'], _tier['sink'], _tier['ring'])
                        else:
                            ext.qsa_post_fused_nogk(self.qproj_m[t], lay['q_norm_w'], self.kproj_m[t], self.vproj_m[t],
                                                    lay['k_norm_w'], eng.cos_tab, eng.sin_tab, pos_t,
                                                    lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                                                    self.qbuf_m[t], self.gatebuf_m[t], sqk[t], lay['idx_qln'],
                                                    lay['idx_kln'], self.qidx_m[t], lay['tail'], eng._dummy_gk,
                                                    eps, eng.kv_mode)
                        _pt = _base_pos + t
                        if (_pt & 3) == 3:
                            eng._store_group_key_from_tail(lay, _pt)
                    eng._torch_qsa_select(lay, [_base_pos + t for t in range(M)],
                                          self.qidx_m, self.qsa_sel_m, M)
                else:
                    for t in range(M):
                        pos_t = self.pos_m[t:t + 1]
                        if _tier is not None:
                            ext.qsa_post_fused_tier(
                                self.qproj_m[t], lay['q_norm_w'], self.kproj_m[t], self.vproj_m[t],
                                lay['k_norm_w'], eng.cos_tab, eng.sin_tab, pos_t,
                                lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                                self.qbuf_m[t], self.gatebuf_m[t], sqk[t], lay['idx_qln'],
                                lay['idx_kln'], self.qidx_m[t], lay['tail'], lay['group_keys'],
                                eps, eng.kv_mode, _tier['host_k'], _tier['host_v'],
                                _tier['host_ks'], _tier['host_vs'], _tier['sink'], _tier['ring'])
                        else:
                            ext.qsa_post_fused(self.qproj_m[t], lay['q_norm_w'], self.kproj_m[t], self.vproj_m[t],
                                               lay['k_norm_w'], eng.cos_tab, eng.sin_tab, pos_t,
                                               lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                                               self.qbuf_m[t], self.gatebuf_m[t], sqk[t], lay['idx_qln'],
                                               lay['idx_kln'], self.qidx_m[t], lay['tail'], lay['group_keys'],
                                               eps, eng.kv_mode)
                    ext.qsa_select_m(self.qidx_m, lay['group_keys'], self.qsa_scores_m, self.pos_m,
                                     self.qsa_sel_m, eng.max_groups, M)
                if self.cap_dspine and li in self.qsa_sel_by_lid:
                    self.qsa_sel_by_lid[li].copy_(self.qsa_sel_m)
                if _tier is not None:
                    _k, _v, _ks, _vs, _sel = eng.tiered_stage.stage_multi_mirror(
                        _tier, self.qsa_sel_m, self.pos_m, M, eng.tiered_stats)
                    ext.qsa_attn_pass1_m(self.qbuf_m, _k, _v, _ks, _vs, _sel,
                                         self.pos_m, self.qsa_pacc_m, self.qsa_pm_m, self.qsa_pl_m,
                                         eng.kv_mode, M)
                elif (getattr(eng, 'tiered_stage', None) is not None
                        and int(self.pos_m[0].item()) >= 2048
                        and (int(self.pos_m[0].item()) + 1) // 4 > 512):
                    _src = (lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'])
                    _k, _v, _ks, _vs, _sel = eng.tiered_stage.stage_multi(
                        _src, self.qsa_sel_m, self.pos_m, M)
                    ext.qsa_attn_pass1_m(self.qbuf_m, _k, _v, _ks, _vs, _sel,
                                         self.pos_m, self.qsa_pacc_m, self.qsa_pm_m, self.qsa_pl_m,
                                         eng.kv_mode, M)
                else:
                    ext.qsa_attn_pass1_m(self.qbuf_m, lay['kcache'], lay['vcache'], lay['kscale'],
                                         lay['vscale'], self.qsa_sel_m, self.pos_m, self.qsa_pacc_m,
                                         self.qsa_pm_m, self.qsa_pl_m, eng.kv_mode, M)
                ext.qsa_attn_pass2_slots(self.qsa_pacc_m, self.qsa_pm_m, self.qsa_pl_m,
                                         self.attn_raw_m, M)
                ext.gate_prewht4096_slots(self.attn_raw_m, self.gatebuf_m, sg4096,
                                          self.xrot_out_m, M)
                ext.dense_mr(op['packed'], op['su'], self.xrot_out_m, op['sv'], self.part_buf,
                             eng.lut10, 2048, 4096, self._sk(op['sk']), M)
                ext.dense_epi_addinj_mr(self.part_buf, op['su'], sg2048, self.h_m, self.inj_m,
                                        2048, self._sk(op['sk']), M)
                qi += 1
            # MLP HC
            a = lay['mlp_hc']
            ext.hc_prep_multi(self.h_m, a['norm'], a['down'], a['up'], sg2048,
                              self.hc_normed_m, self.hc_w_m, self.hc_up_m, self.mixed_m,
                              self.xrot_m, self.inj_m, self.npart_m, self.bar_count, self.bar_gen,
                              M, 1, eps)
            sgm = lay['shared_gate']; supm = lay['shared_up']; sdm = lay['shared_down']
            assert sgm['sk'] == supm['sk'], (sgm['sk'], supm['sk'])
            sk_s = self._sk(sgm['sk'], 8)
            ext.dense_multi2_mr(sgm['packed'], sgm['su'], sgm['sv'], self.part_sg, 512,
                                supm['packed'], supm['su'], supm['sv'], self.part_su, 512,
                                self.xrot_m, 2048, sk_s, eng.lut10, M)
            ext.shared_epi_act_mr(self.part_sg, sgm['su'], self.part_su, supm['su'],
                                  sg[512], sg[512], self.xrot_act_m, sk_s, sk_s, M)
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
                         eng.lut10, 2048, 512, self._sk(sdm['sk'], 4), M)
            ext.moe_shared_epi_combine_mr(self.part_sd, sdm['su'], sg[2048], self.y_part_m,
                                          self.router_out_m, self.h_m, self.inj_m, self._sk(sdm['sk'], 4), M)
        # final combine-less mixer + lm_head MR
        fx = eng.fixed
        ext.hc_prep_multi(self.h_m, fx['norm'], fx['down'], fx['up'], eng.empty_f32,
                          self.hc_normed_m, self.hc_w_m, self.hc_up_m, self.mixed_m,
                          self.xrot_m, self.inj_m, self.npart_m, self.bar_count, self.bar_gen,
                          M, 0, eps)
        ext.lmhead_int6_mr(eng.lm_payload, eng.lm_scales, self.xrot_m, self.logits_m,
                           self.argmax_m, self.pv_m, self.pi_m, eng.V, 1024, M)
        ext.vadvance_pos(eng.pos, eng.kv_len, M)

    def _rollback_ops(self, c):
        """Restore pre-verify backup state and replay the accepted prefix c (all GPU ops).
        exp135: GDN rollback kernels consume the backup ssm/conv states directly and
        update live state in one pass (no 63 MB vbackup restore copy)."""
        eng = self.eng
        eng.pos.copy_(self.pos_bak)
        eng.kv_len.copy_(self.kvl_bak)
        for L, snaps in self.ple_snaps.items():
            eng.layers[L]['ple_conv_state'].copy_(snaps[c - 1])
        _idx_dt = getattr(eng, 'qsa_indexer_dtype', 'fp32')
        for qi_, (L, lay) in enumerate(self.qsa_layers):
            lay['tail'].copy_(self.tail_bak[L])
            if _idx_dt == 'fp32':
                self.ext.qsa_tail_replay(self.save_qk_full[qi_], lay['tail'], lay['group_keys'],
                                         lay['idx_kln'], eng.cos_tab, eng.sin_tab, eng.pos, c, self.eps)
            else:
                # Replay accepted-prefix tail/group keys in torch for bf16/fp8 indexer dtypes
                # (qsa_tail_replay writes fp32 group_keys only).
                _raw = self.save_qk_full[qi_]
                _start = int(eng.pos.item())
                for _t in range(c):
                    _pos = _start + _t
                    _slot = _pos & 3
                    lay['tail'][_slot].copy_(_raw[_t, 512:640])
                    if _slot == 3:
                        eng._store_group_key_from_tail(lay, _pos)
        if self.gdn_layers:
            self.ext.gdn_conv_rollback(self.rb_conv_x, self.rb_conv_w, self.rb_conv_sin,
                                       self.rb_conv_sout, self.rb_conv_out, 8192, c)
            self.ext.gdn_recurrent_rollback(self.rb_rec_qkv, self.rb_rec_ba, self.rb_rec_alog,
                                            self.rb_rec_dtb, self.rb_rec_sin, self.rb_rec_sout,
                                            self.eps, c)
        eng.h.copy_(self.h_m[c - 1])
        eng.logits.copy_(self.logits_m[c - 1])
        eng.argmax_out.copy_(self.bonus_m)
        self.ext.vadvance_pos(eng.pos, eng.kv_len, c)

    def _capture_rollback_graphs(self):
        if self.rollback_graphs:
            return
        # Pre-zero saved prefix inputs so warmup/capture reads deterministic values.
        self.save_qkv.zero_(); self.save_ba.zero_(); self.save_qk_full.zero_()
        self.bonus_m.zero_()
        for c in range(1, self.M):
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._rollback_ops(c)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._rollback_ops(c)
            self.rollback_graphs[c] = g
        self.eng.reset_state()
        self.bar_count.zero_(); self.bar_gen.zero_()

    def _eager_verify(self):
        eng = self.eng
        return bool(getattr(eng, 'tiered_kv_host', None) is not None
                    or getattr(eng, 'qsa_indexer_dtype', 'fp32') != 'fp32'
                    or os.environ.get('WELQ_VERIFY_EAGER', '') == '1')

    def capture_graph(self):
        eng = self.eng
        if self._eager_verify():
            # Tiered KV runs eager Python (host logical cache + GPU staging).
            self.captured = True
            return None
        assert self.graph is None
        eng = self.eng
        # fresh state for warmup/capture (does not touch hist; caller re-prefills after if needed)
        eng.reset_state()
        self.bar_count.zero_(); self.bar_gen.zero_()
        self.tok_m.zero_(); self._stage.zero_(); self._stage_dev.zero_()
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._forward_ops_m()
        torch.cuda.current_stream().wait_stream(s)
        eng.reset_state(); self.bar_count.zero_(); self.bar_gen.zero_()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_ops_m()
        self.graph = g
        eng.reset_state(); self.bar_count.zero_(); self.bar_gen.zero_()
        self._capture_rollback_graphs()
        self.captured = True
        return g

    # ---------------- speculative verify step with exact rollback ----------------
    @torch.no_grad()
    def replay(self, tokens, sync=True):
        """Stage and replay the fixed-M verify graph (no host-side commit)."""
        assert len(tokens) == self.M
        pre_us = self.pre_step(tokens)
        if self._eager_verify():
            self._forward_ops_m()
            if sync:
                torch.cuda.synchronize()
            return pre_us
        if self.graph is None:
            self.capture_graph()
            raise RuntimeError('capture_graph() must be called before processing a prompt')
        self.graph.replay()
        if sync:
            torch.cuda.synchronize()
        return pre_us

    @torch.no_grad()
    def commit(self, tokens, r, bonus, sync=True):
        """Commit accepted prefix tokens[:r+1] and a chosen next-token bonus."""
        assert len(tokens) == self.M
        eng = self.eng
        r = int(r)
        bonus = int(bonus)
        c = r + 1
        rolled = r < self.K
        rb_us = 0.0
        if rolled:
            tr0 = time.perf_counter()
            g = self.rollback_graphs.get(c)
            if g is not None:
                self.bonus_m.fill_(bonus)
                g.replay()
                eng.hist = list(self.hist_before) + [int(x) for x in tokens[:c]]
            else:
                self.bonus_m.fill_(bonus)
                self._rollback_ops(c)
                eng.hist = list(self.hist_before) + [int(x) for x in tokens[:c]]
            if sync:
                torch.cuda.synchronize()
            rb_us = (time.perf_counter() - tr0) * 1e6
        else:
            eng.hist = list(self.hist_before) + [int(x) for x in tokens]
            eng.h.copy_(self.h_m[self.K])
            eng.logits.copy_(self.logits_m[self.K])
            eng.argmax_out.fill_(bonus)
            if sync:
                torch.cuda.synchronize()
        return dict(accepted_drafts=r, committed=[int(x) for x in tokens[:c]],
                    bonus=bonus, rollback=bool(rolled), rollback_us=round(rb_us, 3))

    @torch.no_grad()
    def verify(self, tokens, sync=True):
        """Run greedy verify on M tokens [pending, d1..dK] and commit accepted prefix."""
        assert len(tokens) == self.M
        t0 = time.perf_counter()
        pre_us = self.replay(tokens, sync=sync)
        arg = self.argmax_m.detach().to('cpu', non_blocking=False).tolist()
        r = 0
        for j in range(self.K):
            if arg[j] == int(tokens[j + 1]):
                r += 1
            else:
                break
        bonus = arg[r]
        res = self.commit(tokens, r, bonus, sync=sync)
        res['logits_argmax'] = arg
        res['pre_us'] = round(pre_us, 3)
        res['step_ms'] = round((time.perf_counter() - t0) * 1000.0, 4)
        return res
