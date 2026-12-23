"""Additive production session + target-state adapter for Qwen4-DSpine2-b8 (exp145).

Wires the packed 4.0-bpw DSpine2 draft model into the native v127 engine:
  * target INT6 lm_head and shared BF16 embedding table (zero duplicate weights)
  * QSA top-512-group / 2048-token KV gather from the target int4 KV caches
  * target GDN recurrent states + 3-tap boundary rings at layers 34/38
  * fixed M=8 and DSpark cumulative adaptive M in 2..8 truncation
  * exact greedy + sampled (Leviathan-Chen) verification via Qwen4Verify.
"""
from __future__ import annotations
import math, time
from pathlib import Path
import torch
import torch.nn.functional as F

from .qwen4_verify import Qwen4Verify
from .spec_sampling import filter_probs_logits, sample_probs_from_probs

QSA_LIDS = (23, 27, 31, 35, 39)
GDN_LIDS = (34, 38)
TAP_LAYERS = (19, 23, 27, 31, 35)


def resolve_dspine2_dir(arg=None, ckpt_dir=None):
    import os
    cands = []
    if arg:
        cands.append(Path(arg))
    for k in ('WELQ_DSPINE2_PATH', 'WELQ_DSPINE2_DIR'):
        v = os.environ.get(k)
        if v:
            cands.append(Path(v))
    root = Path(__file__).resolve().parents[2]
    cands.append(root / 'exp_opt' / 'exp_opt147' / 'work' / 'dspine2_welq_int8')
    cands.append(root / 'exp_opt' / 'exp_opt145' / 'work' / 'welq_dspine2_draft_v145')
    if ckpt_dir is not None:
        ck = Path(ckpt_dir)
        cands.extend([ck / 'dspine2', ck / 'dspine2_welq'])
    for c in cands:
        try:
            if (c / 'dspine2_int8_meta.json').exists() or (c / 'dspine2_packed_meta.json').exists():
                return c.resolve()
        except OSError:
            pass
    raise FileNotFoundError('DSpine2 packed 4bpw directory not found; set WELQ_DSPINE2_PATH')


class DSpine2TargetAdapter:
    """Maintains the target-derived inputs required by forward_draft_step."""

    def __init__(self, eng, cfg, device=None):
        self.eng = eng
        self.cfg = cfg
        self.dev = torch.device(device or eng.device)
        dev = self.dev
        self.k_sel = int(getattr(cfg, 'k_sel', 2048))
        self.w_loc = int(getattr(cfg, 'w_loc', 512))
        self.slots_const = torch.arange(self.k_sel, dtype=torch.int32, device=dev).view(1, -1)
        self.pool_k = {lid: torch.zeros((self.k_sel, 2, 256), dtype=torch.bfloat16, device=dev)
                       for lid in QSA_LIDS}
        self.pool_v = {lid: torch.zeros((self.k_sel, 2, 256), dtype=torch.bfloat16, device=dev)
                       for lid in QSA_LIDS}
        self.pool_desc = {}
        for lid in QSA_LIDS:
            from .qwen4_dspine2 import QSAKVPoolDesc
            self.pool_desc[lid] = QSAKVPoolDesc.from_plain_tensors(self.pool_k[lid], self.pool_v[lid])
        self.sel = {lid: torch.zeros((2051,), dtype=torch.int32, device=dev) for lid in QSA_LIDS}
        self.slot_buf = {lid: torch.zeros((1, self.k_sel), dtype=torch.int32, device=dev)
                         for lid in QSA_LIDS}
        self.cnt = {lid: torch.zeros((1,), dtype=torch.int32, device=dev) for lid in QSA_LIDS}
        self.h_prev = torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev)
        self.anc_embed = torch.zeros((1, 2048), dtype=torch.bfloat16, device=dev)
        self.aux_prev = torch.zeros((1, 5, 2048), dtype=torch.bfloat16, device=dev)
        self.bnd = {lid: torch.zeros((1, 3, 2048), dtype=torch.bfloat16, device=dev)
                    for lid in GDN_LIDS}
        self.bnd_valid = torch.zeros((1, 3), dtype=torch.bool, device=dev)
        self.mamba_slots = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.anc_tok = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.anc_pos = torch.ones((1,), dtype=torch.int64, device=dev)
        self.valid_prev = torch.ones((1,), dtype=torch.bool, device=dev)
        # Draft Triton GDN kernel expects contiguous [slots, N_HV, V, K] (K last);
        # engine ssm_state is [N_HV, K, V], so keep transposed staging buffers.
        self.gdn_pools = {lid: torch.empty((1, 32, 128, 128), dtype=torch.float32, device=dev)
                          for lid in GDN_LIDS}
        self.refresh_gdn_states(eng)
        self.kv_mode = int(eng.kv_mode)
        self._sparse_cache = {}
        self.captured = False
        self.last_slots = {}
        self._dense_decoded = {lid: 0 for lid in QSA_LIDS}

    def reset_dense_cache(self):
        self._dense_decoded = {lid: 0 for lid in QSA_LIDS}

    def refresh_gdn_states(self, eng=None):
        eng = eng or self.eng
        for lid in GDN_LIDS:
            self.gdn_pools[lid][0].copy_(eng.layers[lid]["ssm_state"].transpose(-1, -2))

    # -------- target KV decode (int4 / fp8 / bf16 / fp32) --------
    def _decode_cache_rows(self, lay, toks):
        mode = self.kv_mode
        # Tiered KV stores the logical caches in pinned host memory (hipHostMalloc).
        # torch index_select requires indices on the same device as the source, so gather
        # on CPU and let the caller's copy_ stage the decoded BF16 rows onto the GPU pool.
        if not lay['kcache'].is_cuda:
            toks = toks.detach().to('cpu', dtype=torch.long)
        else:
            toks = toks.to(torch.long)
        if mode == 3:
            k = lay['kcache'].index_select(0, toks)
            v = lay['vcache'].index_select(0, toks)
            ks = lay['kscale'].index_select(0, toks).float()
            vs = lay['vscale'].index_select(0, toks).float()
            def dec(pk, sc):
                lo = (pk & 0x0F).to(torch.int16)
                lo = torch.where(lo >= 8, lo - 16, lo)
                hi = ((pk >> 4) & 0x0F).to(torch.int16)
                hi = torch.where(hi >= 8, hi - 16, hi)
                vals = torch.stack((lo, hi), dim=-1).reshape(pk.shape[0], 2, 256).float()
                return (vals * sc.repeat_interleave(32, dim=-1)).to(torch.bfloat16)
            return dec(k, ks), dec(v, vs)
        if mode == 0:
            return lay['kcache'].index_select(0, toks).to(torch.bfloat16), lay['vcache'].index_select(0, toks).to(torch.bfloat16)
        if mode == 1:
            k = lay['kcache'].index_select(0, toks).contiguous().view(torch.bfloat16)
            v = lay['vcache'].index_select(0, toks).contiguous().view(torch.bfloat16)
            return k, v
        # fp8
        k = lay['kcache'].index_select(0, toks).contiguous().view(torch.float8_e4m3fn).float()
        v = lay['vcache'].index_select(0, toks).contiguous().view(torch.float8_e4m3fn).float()
        ks = lay['kscale'].index_select(0, toks).float()
        vs = lay['vscale'].index_select(0, toks).float()
        return (k * ks.unsqueeze(-1)).to(torch.bfloat16), (v * vs.unsqueeze(-1)).to(torch.bfloat16)

    def gather_kv_layer(self, lid, slots, newest=None):
        """Decode selected target-KV rows -> staged BF16 pool; returns count."""
        S = int(slots.numel())
        if S == 0:
            return 0
        lay = self.eng.layers[lid]
        assert S <= self.k_sel, S
        if lay.get('tier') is not None:
            from .qwen4_kv_tiered import get_tiered_ext
            _t = lay['tier']
            if newest is None:
                newest = int(self.eng.pos.item()) - 1
            get_tiered_ext().dspine_decode_int4_mirror(
                _t['gpu_k'], _t['gpu_v'], _t['gpu_ks'], _t['gpu_vs'],
                _t['host_k'], _t['host_v'], _t['host_ks'], _t['host_vs'],
                self.pool_k[lid], self.pool_v[lid],
                slots.to(torch.int32).contiguous(), S, int(newest),
                int(_t['sink']), int(_t['ring']), self.eng.tiered_stats)
            return S
        if (self.kv_mode == 3 and not lay['kcache'].is_cuda
                and getattr(self.eng, 'tiered_stage', None) is not None):
            # Fast HIP gather/decode directly from pinned-host int4 rows into the
            # BF16 GPU pool (all 5 QSA layers, 2048 slots -> sub-ms).
            from .qwen4_kv_tiered import get_tiered_ext
            ext = get_tiered_ext()
            ext.dspine_decode_int4(lay['kcache'], lay['vcache'], lay['kscale'], lay['vscale'],
                                   self.pool_k[lid], self.pool_v[lid],
                                   slots.to(torch.int32).contiguous(), S)
            return S
        k, v = self._decode_cache_rows(lay, slots)
        self.pool_k[lid][:S].copy_(k)
        self.pool_v[lid][:S].copy_(v)
        return S

    # -------- target selection / state capture --------
    def _compute_sel_from_qidx(self, lid, L):
        eng = self.eng
        qidx = eng._dspine_qidx_cap.get(lid, None)
        if qidx is None or L <= 2048:
            return None
        lay = eng.layers[lid]
        G = int(L >> 2)
        if G <= 0:
            return None
        gk = eng._group_keys_float(lay, G)
        q = qidx.reshape(4, 128).float()
        sc = torch.relu(torch.matmul(q, gk.t())).sum(dim=0) * (128.0 ** -0.5)
        kk = min(512, G)
        topg = torch.topk(sc, kk, dim=-1, largest=True, sorted=False).indices
        tok = (topg[:, None] * 4 + torch.arange(4, device=self.dev, dtype=torch.long)).reshape(-1)
        sel = torch.full((2051,), -1, dtype=torch.int32, device=self.dev)
        n = min(2048, tok.numel())
        sel[:n] = tok[:n].to(torch.int32)
        tail = int(L - (G * 4))
        nt = min(3, max(0, tail))
        if nt > 0:
            sel[2048:2048 + nt] = (G * 4 + torch.arange(nt, device=self.dev, dtype=torch.int32))
        return sel

    @torch.no_grad()
    def capture_prefill(self, eng=None, prompt_len=None):
        eng = eng or self.eng
        L = int(prompt_len if prompt_len is not None else getattr(eng, '_dspine_prompt_len', int(eng.pos.item())))
        if getattr(eng, '_dspine_h_prev', None) is None:
            raise RuntimeError('DSpine2 prefill capture missing final hidden (capture_dspine_state must be True before prefill)')
        self.h_prev[0].copy_(eng._dspine_h_prev.to(torch.bfloat16))
        taps = getattr(eng, 'last_dflash_taps', None)
        if taps is None or taps.shape[0] < 1:
            raise RuntimeError('DSpine2 prefill capture missing target aux taps')
        self.aux_prev[0].copy_(taps[-1].to(torch.bfloat16))
        for i, lid in enumerate(QSA_LIDS):
            sel = self._compute_sel_from_qidx(lid, L)
            self.sel[lid].fill_(-1)
            if sel is not None:
                self.sel[lid].copy_(sel)
        for lid in GDN_LIDS:
            gx = eng._dspine_gdn_cap.get(lid)
            if gx is None:
                raise RuntimeError(f'DSpine2 prefill capture missing GDN boundary hidden L{lid}')
            self.bnd[lid][0].copy_(gx.to(torch.bfloat16))
        self.bnd_valid[0, 0] = bool(L >= 3)
        self.bnd_valid[0, 1] = bool(L >= 2)
        self.bnd_valid[0, 2] = bool(L >= 1)
        self.refresh_gdn_states(eng)
        self.reset_dense_cache()
        self.captured = True

    def _make_slots(self, lid, L):
        """Logical KV token positions for the last committed position (L-1)."""
        if L <= 2048:
            S = int(L)
            slots = torch.arange(S, dtype=torch.int32, device=self.dev)
            cnt = S
            # Committed target KV rows are immutable: decode only newly committed rows
            # into the already-correct prefix of pool_k/pool_v.
            prev = int(self._dense_decoded.get(lid, 0))
            if prev > S:
                prev = 0
            if S > prev:
                _lay = self.eng.layers[lid]
                if _lay.get('tier') is not None:
                    from .qwen4_kv_tiered import get_tiered_ext
                    _t = _lay['tier']
                    new_slots = torch.arange(prev, S, dtype=torch.int32, device=self.dev)
                    get_tiered_ext().dspine_decode_int4_mirror(
                        _t['gpu_k'], _t['gpu_v'], _t['gpu_ks'], _t['gpu_vs'],
                        _t['host_k'], _t['host_v'], _t['host_ks'], _t['host_vs'],
                        self.pool_k[lid][prev:S], self.pool_v[lid][prev:S],
                        new_slots, int(S - prev), int(L - 1), int(_t['sink']),
                        int(_t['ring']), self.eng.tiered_stats)
                    self._dense_decoded[lid] = S
                else:
                    new_slots = torch.arange(prev, S, dtype=torch.long, device=self.dev)
                    k_new, v_new = self._decode_cache_rows(self.eng.layers[lid], new_slots)
                    self.pool_k[lid][prev:S].copy_(k_new)
                    self.pool_v[lid][prev:S].copy_(v_new)
                    self._dense_decoded[lid] = S
            self.slot_buf[lid][0, :cnt].copy_(slots)
            self.cnt[lid][0] = cnt
            self.last_slots[lid] = slots
            return cnt
        else:
            tail_start = L - self.w_loc
            raw = self.sel[lid][:2048].long()
            ok = (raw >= 0) & (raw < tail_start)
            raw_ok = raw[ok]
            # preserve order, dedup (torch.unique sorted gives deterministic unique)
            uniq = torch.unique(raw_ok, sorted=False)
            cap = self.k_sel - self.w_loc
            if uniq.numel() > cap:
                uniq = uniq[:cap]
            tail = torch.arange(tail_start, L, dtype=torch.long, device=self.dev)
            slots = torch.cat((uniq, tail), dim=0).to(torch.int32)
            cnt = int(slots.numel())
            slots = slots[:self.k_sel]
        self.slot_buf[lid][0].fill_(0)
        self.slot_buf[lid][0, :cnt].copy_(slots)
        self.cnt[lid][0] = cnt
        self.gather_kv_layer(lid, slots, newest=int(L - 1))
        self.last_slots[lid] = slots
        return cnt

    def prepare_draft_inputs(self, pending_tok, anc_pos):
        L = int(anc_pos)  # number of committed tokens; pending token occupies position L
        self.anc_tok.fill_(int(pending_tok))
        self.anc_pos.fill_(int(L))
        self.valid_prev.fill_(True)
        # stage pending-token embedding row (host-pinned shared target table supported)
        _emb = self.eng.embed
        if _emb is not None:
            if _emb.is_cuda:
                self.anc_embed[0].copy_(_emb[int(pending_tok)].view(torch.bfloat16))
            else:
                _row = _emb[int(pending_tok)].view(torch.bfloat16)
                self.anc_embed[0].copy_(_row.to(self.dev, dtype=torch.bfloat16))
        for lid in QSA_LIDS:
            self._make_slots(lid, L)
        return dict(
            anc_tok=self.anc_tok, anc_pos=self.anc_pos, valid_prev=self.valid_prev,
            anc_embed=self.anc_embed,
            h_prev=self.h_prev, aux_prev=self.aux_prev,
            qsa_k_pools={lid: self.pool_k[lid] for lid in QSA_LIDS},
            qsa_v_pools={lid: self.pool_v[lid] for lid in QSA_LIDS},
            qsa_kv_descs=self.pool_desc,
            qsa_sel_slots={lid: self.slots_const for lid in QSA_LIDS},
            qsa_sel_cnts={lid: self.cnt[lid] for lid in QSA_LIDS},
            gdn_ssm_pools=self.gdn_pools,
            gdn_mamba_slots=self.mamba_slots,
            gdn_bnd_x={lid: self.bnd[lid] for lid in GDN_LIDS},
            gdn_bnd_valid=self.bnd_valid,
            gdn_k_last=True,
        )

    @torch.no_grad()
    def commit_verify(self, ver, commit_len, new_seq_len):
        c = int(commit_len)
        assert 1 <= c <= ver.M
        last = c - 1
        self.h_prev[0].copy_(ver.mixed_m[last].to(torch.bfloat16))
        if getattr(ver, 'dflash_taps', None) is not None:
            self.aux_prev[0].copy_(ver.dflash_taps[last].to(torch.bfloat16))
        for lid in QSA_LIDS:
            buf = ver.qsa_sel_by_lid.get(lid)
            if buf is not None:
                self.sel[lid].copy_(buf[last])
        # Refresh transposed target GDN states after verify rollback/commit.
        for lid in GDN_LIDS:
            self.gdn_pools[lid][0].copy_(self.eng.layers[lid]["ssm_state"].transpose(-1, -2))
        seq_len = int(new_seq_len)
        for lid in GDN_LIDS:
            gx = ver.gdn_x_by_lid[lid][:c].to(torch.bfloat16)
            old = self.bnd[lid][0].clone()
            oldv = self.bnd_valid[0].clone()
            if c == 1:
                n0 = old[1]; n1 = old[2]; n2 = gx[0]
                bv = (bool(oldv[1]) and seq_len >= 3, bool(oldv[2]) and seq_len >= 2, seq_len >= 1)
            elif c == 2:
                n0 = old[2]; n1 = gx[0]; n2 = gx[1]
                bv = (bool(oldv[2]) and seq_len >= 3, seq_len >= 2, seq_len >= 1)
            else:
                n0 = gx[c - 3]; n1 = gx[c - 2]; n2 = gx[c - 1]
                bv = (seq_len >= 3, seq_len >= 2, seq_len >= 1)
            self.bnd[lid][0, 0].copy_(n0)
            self.bnd[lid][0, 1].copy_(n1)
            self.bnd[lid][0, 2].copy_(n2)
            self.bnd_valid[0, 0] = bool(bv[0])
            self.bnd_valid[0, 1] = bool(bv[1])
            self.bnd_valid[0, 2] = bool(bv[2])


class Qwen4DSpine2Session:
    """Speculative decode session for the additive --spec-mode dspine2 drafter."""

    def __init__(self, engine, dspine2, spec_mode='dspine2', dspark_thresh=None,
                 verbose=False):
        self.eng = engine
        self.draft = dspine2
        self.mtp = None
        self.spec_mode = str(spec_mode).lower()
        assert self.spec_mode == 'dspine2'
        self.verbose = bool(verbose)
        self.dspark_thresh = None if dspark_thresh is None else float(dspark_thresh)
        self.max_draft = int(dspine2.cfg.num_proposals)
        assert self.max_draft == 7
        self.verify = {}
        self.ver = None
        self.pending = None
        self.prompt_ids = []
        self.stats = []
        self._seq = []
        self._rej_vals = None
        self._fixed = self.dspark_thresh is None
        self.eng.capture_dspine_state = True
        self.eng.capture_dflash_taps = True
        self.adapter = DSpine2TargetAdapter(engine, dspine2.cfg)
        self._bound = False
        self._draft_graphs = {}
        self._graph_fail = False
        self._u_rand = torch.zeros((1, self.max_draft), dtype=torch.float32, device=engine.device)
        self._tok_dev = torch.zeros((1,), dtype=torch.int64, device=engine.device)
        engine.reset_state()
        self.prewarm_rejection()

    def _ensure_bound(self):
        if self._bound:
            return
        eng = self.eng
        if hasattr(eng, 'ensure_head_gpu'):
            eng.ensure_head_gpu()
        elif getattr(eng, 'offload', None) is not None:
            eng.offload.ensure_head_gpu()
        self.draft.bind_target_vocab_and_pack(target_engine=eng, device=eng.device, max_bs=8)
        self._bound = True

    @torch.no_grad()
    def _ensure_rej_buffers(self):
        if self._rej_vals is None:
            dev = self.eng.device
            V = int(self.eng.V)
            max_short = ((V + 1023) // 1024) * 8
            self._rej_vals = torch.empty((8, max(max_short, 2048)), dtype=torch.float32, device=dev)
            self._rej_ids = torch.empty((8, max(max_short, 2048)), dtype=torch.int32, device=dev)
            self._rej_cand = torch.empty((1, 8), dtype=torch.int64, device=dev)
            self._rej_temps = torch.empty((1,), dtype=torch.float32, device=dev)
            self._rej_topks = torch.empty((1,), dtype=torch.int32, device=dev)
            self._rej_topps = torch.empty((1,), dtype=torch.float32, device=dev)
            self._rej_greedy = torch.zeros((1,), dtype=torch.bool, device=dev)

    @torch.no_grad()
    def prewarm_rejection(self):
        """JIT-compile the exact sparse/full-vocab rejection kernels on dummy shapes."""
        if getattr(self, '_rej_warmed', False):
            return
        self._ensure_rej_buffers()
        from .dspine2_tail import lossless_sparse_rejection_sample
        dev = self.eng.device; V = int(self.eng.V)
        # dummy peaked logits (support tiny => shortlist path compile)
        dl = torch.zeros((8, V), dtype=torch.float32, device=dev)
        dl[:, :16] = torch.arange(16, device=dev, dtype=torch.float32) * 0.1
        cand = torch.zeros((1, 8), dtype=torch.int64, device=dev)
        cids = torch.zeros((1, 7, 2048), dtype=torch.int32, device=dev)
        cprobs = torch.full((1, 7, 2048), 1.0 / 2048.0, dtype=torch.float32, device=dev)
        cprobs[:, :, :16] = 1.0 / 16.0; cprobs[:, :, 16:] = 0.0
        temps = torch.ones((1,), dtype=torch.float32, device=dev)
        topps = torch.full((1,), 0.95, dtype=torch.float32, device=dev)
        topks = torch.zeros((1,), dtype=torch.int32, device=dev)
        gr = torch.zeros((1,), dtype=torch.bool, device=dev)
        g = torch.Generator(device=dev); g.manual_seed(145777)
        try:
            lossless_sparse_rejection_sample(
                candidates=cand, target_logits=dl, cand_ids=cids, q_cand=cprobs,
                temps=temps, top_ks=topks, top_ps=topps, is_greedy=gr,
                max_req_top_k=0, stage1_vals_buf=self._rej_vals,
                stage1_ids_buf=self._rej_ids, min_ps=None, rng=g)
            # also trigger the full-vocab fallback branch compile/warm on diffuse logits
            dl2 = torch.zeros((8, V), dtype=torch.float32, device=dev)
            lossless_sparse_rejection_sample(
                candidates=cand, target_logits=dl2, cand_ids=cids, q_cand=cprobs,
                temps=temps, top_ks=topks, top_ps=topps, is_greedy=gr,
                max_req_top_k=0, stage1_vals_buf=self._rej_vals,
                stage1_ids_buf=self._rej_ids, min_ps=None, rng=g)
            torch.cuda.synchronize()
        except Exception as e:
            if self.verbose:
                print(f'[dspine2] rejection prewarm failed: {e}', flush=True)
        self._rej_warmed = True

    @torch.no_grad()
    def _get_ver(self, M):
        M = int(M)
        assert 2 <= M <= 8, M
        v = self.verify.get(M)
        if v is None:
            v = Qwen4Verify(self.eng, M, verbose=False, capture_taps=True)
            v.capture_graph()
            v.release_backup_buffers()
            self.verify[M] = v
        return v

    def _prefill_ver_ms(self):
        return tuple(range(2, 9)) if self.dspark_thresh is not None else (8,)

    @torch.no_grad()
    def prewarm(self, all_m=True):
        self._ensure_bound()
        self.prewarm_rejection()
        Ms = self._prefill_ver_ms() if all_m else (8,)
        for M in Ms:
            self._get_ver(M).ensure_backup_buffers()
        self.eng.reset_state()
        return self

    def _ensure_ver_graphs(self):
        # Qwen4Verify.capture_graph resets engine state; capture all needed fixed-M
        # verify graphs BEFORE prefill so prompt state is never clobbered.
        for M in self._prefill_ver_ms():
            self._get_ver(M).ensure_backup_buffers()

    # -------- prefill --------
    @torch.no_grad()
    def prefill_cached(self, token_ids, chunk_size=256, cache=None,
                       snapshot_split=None, sync=True, sample=False,
                       temperature=0.6, top_p=0.95, top_k=0, generator=None,
                       segment_size=None, mm=None):
        ids = [int(x) for x in token_ids]
        if not ids:
            raise ValueError('empty prompt')
        eng = self.eng
        eng.capture_dspine_state = True
        eng.capture_dflash_taps = True
        self._ensure_ver_graphs()
        eng.reset_state()
        if mm is not None:
            eng.prepare_multimodal(ids, **mm)
        eng.last_dflash_taps = None
        eng._dspine_qidx_cap = {}
        eng._dspine_gdn_cap = {}
        eng._dspine_h_prev = None
        seg = int(segment_size) if segment_size else (8192 if len(ids) > 8192 else len(ids))
        # ensure final segment has >=3 tokens so GDN boundary capture sees 3 rows
        if len(ids) > seg and (len(ids) % seg) in (1, 2):
            seg = max(3, seg - 3)
        if len(ids) <= seg:
            eng.prefill_chunked(ids, chunk_size=chunk_size, resume=False)
        else:
            pos = 0
            while pos < len(ids):
                end = min(len(ids), pos + seg)
                eng.prefill_chunked(ids[pos:end], chunk_size=chunk_size, resume=(pos > 0))
                pos = end
        if sync:
            torch.cuda.synchronize()
        self.adapter.capture_prefill(eng, prompt_len=len(ids))
        for _attr in ('_w_scratch', '_w_scratch_lo'):
            if hasattr(eng, _attr):
                try:
                    delattr(eng, _attr)
                except Exception:
                    pass
        import gc as _gc
        _gc.collect()
        torch.cuda.empty_cache()
        if __import__('os').environ.get('WELQ_DSPINE_DEBUG_MEM'):
            print('[dspine.mem] before bind alloc', round(torch.cuda.memory_allocated()/2**30, 3),
                  'reserved', round(torch.cuda.memory_reserved()/2**30, 3), flush=True)
        self._ensure_bound()
        if sample:
            p = filter_probs_logits(eng.logits, temperature=temperature,
                                    top_p=top_p, top_k=top_k)
            self.pending = int(sample_probs_from_probs(p, generator=generator).item())
        else:
            self.pending = int(eng.get_argmax())
        self.prompt_ids = ids
        self._seq = list(ids)
        return self.pending

    @torch.no_grad()
    def prefill(self, token_ids, chunk_size=256, sync=True):
        return self.prefill_cached(token_ids, chunk_size=chunk_size, sync=sync)

    # -------- draft call --------
    def _draft_call(self, kw, sampled=False, temperature=1.0, top_p=0.95,
                    top_k=0, generator=None):
        dev = self.eng.device
        use_graph = bool(getattr(self, 'use_draft_graph', True)) and not self._graph_fail
        if not sampled:
            if use_graph:
                key = ('greedy',)
                ent = self._draft_graphs.get(key)
                if ent is None:
                    try:
                        self.draft.forward_draft_step(**kw, sampling_mode='greedy')
                        torch.cuda.synchronize()
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            outs = self.draft.forward_draft_step(**kw, sampling_mode='greedy')
                        self._draft_graphs[key] = (g, outs)
                        ent = self._draft_graphs[key]
                    except Exception as e:
                        self._graph_fail = True
                        if self.verbose:
                            print(f'[dspine2] draft graph capture failed; eager fallback: {e}', flush=True)
                        ent = None
                if ent is not None:
                    ent[0].replay()
                    out, _c, _p = ent[1]
                    conf = self.draft.last_step_conf[0].detach().to('cpu').tolist()
                    toks = out[0].detach().to('cpu').tolist()
                    return toks, conf, None, None
            out, _c, _p = self.draft.forward_draft_step(**kw, sampling_mode='greedy')
            conf = self.draft.last_step_conf[0].detach().to('cpu').tolist()
            toks = out[0].detach().to('cpu').tolist()
            return toks, conf, None, None
        temps = torch.full((1,), float(temperature), dtype=torch.float32, device=dev)
        top_ks = torch.full((1,), int(top_k if top_k and top_k > 0 else -1), dtype=torch.int32, device=dev)
        top_ps = torch.full((1,), float(top_p), dtype=torch.float32, device=dev)
        min_ps = torch.zeros((1,), dtype=torch.float32, device=dev)
        is_greedy = torch.zeros((1,), dtype=torch.bool, device=dev)
        if generator is None:
            self._u_rand.uniform_()
        else:
            self._u_rand.copy_(torch.rand((1, self.max_draft), dtype=torch.float32,
                                          device=dev, generator=generator))
        u_rand = self._u_rand
        if use_graph:
            key = ('stoch', round(float(temperature), 5), round(float(top_p), 5), int(top_k))
            ent = self._draft_graphs.get(key)
            if ent is None:
                try:
                    self.draft.forward_draft_step(
                        **kw, sampling_mode='stochastic', temps=temps, top_ks=top_ks,
                        top_ps=top_ps, min_ps=min_ps, is_greedy_mask=is_greedy, u_rand=u_rand)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        outs = self.draft.forward_draft_step(
                            **kw, sampling_mode='stochastic', temps=temps, top_ks=top_ks,
                            top_ps=top_ps, min_ps=min_ps, is_greedy_mask=is_greedy, u_rand=u_rand)
                    self._draft_graphs[key] = (g, outs)
                    ent = self._draft_graphs[key]
                except Exception as e:
                    self._graph_fail = True
                    if self.verbose:
                        print(f'[dspine2] stochastic draft graph failed; eager fallback: {e}', flush=True)
                    ent = None
            if ent is not None:
                ent[0].replay()
                out, cand_ids, cand_probs = ent[1]
                conf = self.draft.last_step_conf[0].detach().to('cpu').tolist()
                toks = out[0].detach().to('cpu').tolist()
                return toks, conf, cand_ids[0].detach(), cand_probs[0].detach()
        out, cand_ids, cand_probs = self.draft.forward_draft_step(
            **kw, sampling_mode='stochastic', temps=temps, top_ks=top_ks,
            top_ps=top_ps, min_ps=min_ps, is_greedy_mask=is_greedy, u_rand=u_rand)
        conf = self.draft.last_step_conf[0].detach().to('cpu').tolist()
        toks = out[0].detach().to('cpu').tolist()
        return toks, conf, cand_ids[0].detach(), cand_probs[0].detach()

    def _select_k(self, confs):
        if self.dspark_thresh is None:
            return self.max_draft
        k = 1
        prod = float(confs[0])
        for j in range(1, self.max_draft):
            nxt = prod * float(confs[j])
            if nxt >= self.dspark_thresh:
                prod = nxt
                k = j + 1
            else:
                break
        return max(1, min(self.max_draft, k))

    @torch.no_grad()
    def draft_block(self, pending, pos0, sampled=False, temperature=1.0, top_p=0.95,
                    top_k=0, generator=None):
        t0 = time.perf_counter()
        kw = self.adapter.prepare_draft_inputs(pending, pos0)
        t1 = time.perf_counter()
        toks, conf, cids, cprobs = self._draft_call(
            kw, sampled=sampled, temperature=temperature, top_p=top_p,
            top_k=top_k, generator=generator)
        t2 = time.perf_counter()
        self._last_prep_ms = (t1 - t0) * 1000.0
        self._last_call_ms = (t2 - t1) * 1000.0
        return toks, conf, cids, cprobs, (t2 - t0) * 1000.0

    # -------- greedy step --------
    @torch.no_grad()
    def step(self):
        eng = self.eng; pending = int(self.pending); pos0 = int(eng.pos.item())
        t0 = time.perf_counter()
        toks, confs, _cids, _cp, draft_ms = self.draft_block(pending, pos0, sampled=False)
        Kd = self._select_k(confs[:7])
        drafts = [int(x) for x in toks[:Kd]]
        tokens = [pending] + drafts
        M = Kd + 1
        ver = self._get_ver(M)
        ver.ensure_backup_buffers()
        tv = time.perf_counter()
        r = ver.verify(tokens, sync=True)
        verify_ms = (time.perf_counter() - tv) * 1000.0
        emitted = [int(x) for x in r['committed']]
        bonus = int(r['bonus']); acc = int(r['accepted_drafts']); c = len(emitted)
        self.adapter.commit_verify(ver, c, pos0 + c)
        self.pending = bonus
        self._seq.extend(emitted)
        rec = dict(accepted_drafts=acc, emitted=c, bonus=bonus,
                   rollback=bool(r['rollback']), draft_ms=round(draft_ms, 4),
                   verify_ms=round(verify_ms, 4),
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                   K_drafted=int(Kd), M=int(M), conf=round(float(confs[Kd - 1]), 5),
                   tau=float(c),
                   spec_mode='dspine2')
        self.stats.append(rec)
        return emitted, rec

    # -------- sampled step --------
    def _reject_step(self, p_full, cand_ids, q_probs, draft_tok, generator):
        ids = cand_ids.long()
        match = (ids == int(draft_tok)).nonzero(as_tuple=False)
        if match.numel() == 0:
            return False, None, True
        qd = float(q_probs[match[0, 0]].item())
        pd = float(p_full[int(draft_tok)].item())
        if qd <= 0.0:
            return False, None, True
        ratio = min(1.0, pd / qd)
        u = float(torch.rand((), device=p_full.device, generator=generator).item())
        if u < ratio:
            return True, None, False
        res = p_full.clone()
        res.scatter_add_(0, ids, -q_probs.float())
        res.clamp_min_(0.0)
        s = float(res.sum().item())
        if s <= 0.0:
            return False, None, True
        res /= s
        tok = int(sample_probs_from_probs(res, generator=generator).item())
        return False, tok, False

    @torch.no_grad()
    def step_sampled(self, temperature=1.0, top_p=0.95, top_k=0, generator=None, sync=True):
        eng = self.eng; pending = int(self.pending); pos0 = int(eng.pos.item())
        t0 = time.perf_counter()
        toks, confs, cids, cprobs, draft_ms = self.draft_block(
            pending, pos0, sampled=True, temperature=temperature, top_p=top_p,
            top_k=top_k, generator=generator)
        Kd = self._select_k(confs[:7])
        drafts = [int(x) for x in toks[:Kd]]
        tokens = [pending] + drafts
        M = Kd + 1
        ver = self._get_ver(M)
        ver.ensure_backup_buffers()
        tv = time.perf_counter()
        ver.replay(tokens, sync=True)
        t_rep = time.perf_counter()
        # Exact sparse-shortlist / full-vocab Leviathan-Chen rejection in one batched call
        # (zero Python per-row syncs; upstream DSpine lossless rejection kernel).
        from .dspine2_tail import lossless_sparse_rejection_sample
        dev = eng.device
        self._ensure_rej_buffers()
        self._rej_cand[0, 0] = pending
        if Kd > 0:
            self._rej_cand[0, 1:M].copy_(torch.tensor(drafts, dtype=torch.int64, device=dev))
        self._rej_temps.fill_(float(temperature))
        self._rej_topks.fill_(int(top_k or 0))
        self._rej_topps.fill_(float(top_p if top_p is not None else 1.0))
        self._rej_greedy.fill_(False)
        cand_ids = cids[:Kd, :].unsqueeze(0).contiguous() if Kd > 0 else cids[:0, :].unsqueeze(0).contiguous()
        q_cand = cprobs[:Kd, :].float().unsqueeze(0).contiguous() if Kd > 0 else cprobs[:0, :].float().unsqueeze(0).contiguous()
        acc_len, bonus_t = lossless_sparse_rejection_sample(
            candidates=self._rej_cand[:, :M].contiguous(),
            target_logits=ver.logits_m[:M].contiguous(),
            cand_ids=cand_ids,
            q_cand=q_cand,
            temps=self._rej_temps,
            top_ks=self._rej_topks,
            top_ps=self._rej_topps,
            is_greedy=self._rej_greedy,
            max_req_top_k=int(top_k or 0),
            stage1_vals_buf=self._rej_vals,
            stage1_ids_buf=self._rej_ids,
            min_ps=None,
            rng=generator,
        )
        r_acc = int(acc_len.reshape(-1)[0].item())
        bonus = int(bonus_t.reshape(-1)[0].item())
        t_rej = time.perf_counter()
        fallback = False
        commit_res = ver.commit(tokens, r_acc, bonus, sync=sync)
        t_com = time.perf_counter()
        verify_ms = (t_com - tv) * 1000.0
        emitted = [int(x) for x in commit_res['committed']]; c = len(emitted)
        self.adapter.commit_verify(ver, c, pos0 + c)
        self.pending = int(bonus)
        self._seq.extend(emitted)
        rec = dict(accepted_drafts=int(r_acc), emitted=c, bonus=int(bonus),
                   rollback=bool(commit_res['rollback']), sampled=True,
                   draft_ms=round(draft_ms, 4),
                   draft_prep_ms=round(getattr(self, '_last_prep_ms', 0.0), 4),
                   draft_call_ms=round(getattr(self, '_last_call_ms', 0.0), 4),
                   verify_ms=round(verify_ms, 4),
                   replay_ms=round((t_rep - tv) * 1000.0, 4),
                   reject_ms=round((t_rej - t_rep) * 1000.0, 4),
                   commit_ms=round((t_com - t_rej) * 1000.0, 4),
                   step_ms=round((time.perf_counter() - t0) * 1000.0, 4),
                   K_drafted=int(Kd), M=int(M), conf=round(float(confs[Kd - 1]), 5),
                   tau=float(c), fallback=bool(fallback), spec_mode='dspine2')
        self.stats.append(rec)
        return emitted, rec

    @torch.no_grad()
    def generate(self, n_tokens, max_tokens=None):
        n_target = int(n_tokens) if max_tokens is None else int(max_tokens)
        out = []
        while len(out) < n_target:
            emitted, rec = self.step()
            out.extend(emitted)
        return out[:n_target], self.stats

    @torch.no_grad()
    def generate_sampled(self, n_tokens, temperature=1.0, top_p=0.95, top_k=0, generator=None):
        out = []
        while len(out) < int(n_tokens):
            emitted, rec = self.step_sampled(temperature=temperature, top_p=top_p,
                                             top_k=top_k, generator=generator)
            out.extend(emitted)
        return out[:int(n_tokens)], self.stats
