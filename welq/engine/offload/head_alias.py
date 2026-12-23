"""Independent prefill head-alias runtime (exp145): keep embed + INT6 lm_head in pinned
host memory during long-context prefill, then stage them onto GPU for decode.

Reuses the exp143 PinnedArena / hip_copy_h2d path without requiring expert weight offload.
"""
from __future__ import annotations
import ctypes
import numpy as np
import torch


class HeadAliasRuntime:
    def __init__(self, eng):
        self.eng = eng
        self.device = eng.device
        self._stage_flat = None
        self._ready = False
        self._chunk_pay = None
        self._chunk_sc = None
        from .hip_ext import get_offload_ext
        self.ext = get_offload_ext()

    def _chunked_ok(self):
        eng = self.eng
        return (getattr(eng, 'V', 0) == 248320 and int(getattr(eng, '_lm_payload_bytes', 0)) == 248320 * 1536)

    def _ensure_chunked_buffers(self):
        if self._chunk_pay is not None:
            return
        # 8 vocab chunks x 31040 rows; grid=128 blocks (1024 pv entries) per chunk -> 8192 total
        self._chunk_pay = torch.empty(31040 * 1536, dtype=torch.uint8, device=self.device)
        self._chunk_sc = torch.empty(31040, dtype=torch.uint16, device=self.device)

    def _chunked_lmhead(self, xrot):
        """Stream INT6 lm_head from pinned host in 8 chunks (45.5 MiB staging) to avoid
        keeping the 0.36 GiB GPU head resident or a 0.36 GiB prefill staging copy."""
        eng = self.eng
        self._ensure_chunked_buffers()
        lp = eng._lm_pin
        pb = int(eng._lm_payload_bytes)
        cr = 31040
        st = torch.cuda.current_stream().cuda_stream
        for i in range(8):
            off = i * cr * 1536
            self.ext.hip_copy_h2d(self._chunk_pay, 0, lp.ptr + off, cr * 1536, st)
            self.ext.hip_copy_h2d(self._chunk_sc, 0, lp.ptr + pb + i * cr * 2, cr * 2, st)
            eng.ext.lmhead_int6_fast(
                self._chunk_pay, self._chunk_sc, xrot,
                eng.logits[i * cr:(i + 1) * cr], cr, 128,
                eng.argmax_pv[i * 1024:(i + 1) * 1024],
                eng.argmax_pi[i * 1024:(i + 1) * 1024])
        eng.ext.argmax_warps_fin(eng.argmax_pv, eng.argmax_pi, 8192, eng.argmax_out)

    def decode_lmhead_chunked(self, xrot):
        self._chunked_lmhead(xrot)

    def prefill_begin(self):
        eng = self.eng
        # If the head is already resident (e.g. after ensure_head_gpu), nothing to stage.
        if getattr(eng, 'lm_payload', None) is not None:
            # lm_head GPU copy already present; only host embed path is used (no staging)
            self._stage_flat = None
            return
        if getattr(eng, 'tiered_mirror', None) is not None and self._chunked_ok():
            self._ensure_chunked_buffers()
            self._stage_flat = None
            return
        pb = int(eng._lm_payload_bytes)
        sb = int(eng.V) * 2
        nbytes = (pb + sb + 4095) // 4096 * 4096
        self._stage_flat = torch.empty(nbytes // 4, dtype=torch.int32, device=self.device)

    def prefill_embed_ids(self, id_t):
        eng = self.eng
        if getattr(eng, 'embed', None) is not None and eng.embed.is_cuda:
            return eng.embed.view(torch.bfloat16)[id_t].float()
        ep = eng._embed_pin
        ids = id_t.detach().cpu().numpy().astype(np.int64)
        u16 = np.ctypeslib.as_array(
            (ctypes.c_uint16 * (ep.nbytes // 2)).from_address(ep.ptr))
        rows = u16.reshape(-1, 2048)[ids]
        f32 = (rows.astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.ascontiguousarray(f32)).to(self.device)

    def prefill_lmhead(self, lm_xrot):
        eng = self.eng
        if getattr(eng, 'lm_payload', None) is not None:
            eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, lm_xrot, eng.logits,
                                     eng.V, 1024, eng.argmax_pv, eng.argmax_pi)
            return
        if getattr(eng, 'tiered_mirror', None) is not None and self._chunked_ok():
            self._chunked_lmhead(lm_xrot)
            return
        lp = eng._lm_pin
        flat = self._stage_flat
        if flat is None:
            # should not happen; fall back to ensuring GPU head
            self.ensure_head_gpu()
            eng.ext.lmhead_int6_fast(eng.lm_payload, eng.lm_scales, lm_xrot, eng.logits,
                                     eng.V, 1024, eng.argmax_pv, eng.argmax_pi)
            return
        pb = int(eng._lm_payload_bytes)
        sb = int(eng.V) * 2
        st = torch.cuda.current_stream().cuda_stream
        self.ext.hip_copy_h2d(flat, 0, lp.ptr, pb + sb, st)
        u8 = flat.view(torch.uint8)
        pay = u8[:pb]
        scl = u8[pb:pb + sb].view(torch.float16)
        eng.ext.lmhead_int6_fast(pay, scl, lm_xrot, eng.logits, eng.V, 1024,
                                 eng.argmax_pv, eng.argmax_pi)

    def prefill_end(self):
        self._stage_flat = None

    def ensure_head_gpu(self):
        if self._ready and getattr(self.eng, 'embed', None) is not None:
            return
        eng = self.eng
        # Tiered mirror keeps the shared embedding in pinned host memory (mapped read by
        # the fused embed/Engram kernels) to leave VRAM for the GPU sink+recent KV ring.
        if getattr(eng, 'tiered_mirror', None) is None:
            if getattr(eng, 'embed', None) is None and getattr(eng, '_embed_pin', None) is not None:
                ep = eng._embed_pin
                emb = torch.empty((ep.nbytes // (2048 * 2), 2048), dtype=torch.int16,
                                  device=self.device)
                self.ext.hip_copy_h2d(emb, 0, ep.ptr, ep.nbytes,
                                      torch.cuda.current_stream().cuda_stream)
                eng.embed = emb
        if getattr(eng, 'lm_payload', None) is None and getattr(eng, '_lm_pin', None) is not None:
            lp = eng._lm_pin
            pb = int(eng._lm_payload_bytes)
            sb = int(eng.V) * 2
            pay = torch.empty((int(eng.V), int(eng.Hdim) * 6 // 8), dtype=torch.uint8,
                              device=self.device)
            scl = torch.empty(eng.V, dtype=torch.float16, device=self.device)
            st = torch.cuda.current_stream().cuda_stream
            self.ext.hip_copy_h2d(pay, 0, lp.ptr, pb, st)
            self.ext.hip_copy_h2d(scl, 0, lp.ptr + pb, sb, st)
            eng.lm_payload = pay
            eng.lm_scales = scl
        if self._chunk_pay is not None:
            self._chunk_pay = None; self._chunk_sc = None
        self._ready = True
