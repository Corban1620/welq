# Adapted from Tencent/DSpine (Apache-2.0) for WELQ exp145 additive DSpine2-b8 integration.
# Upstream license terms: exp_opt/exp_opt145/work/ref_dspine/License.txt
"""Qwen4-DSpine2 (`CLSM + QSP-Bridge + CausalTailCorrector`) Speculative Draft Model for SGLang.

Self-contained draft model (`EntryClass = [Qwen4DSpine2DraftModel]`) supporting:
  - `TP = 1, 2, 4, 8, 16` head-sharded QSA & GDN with single fused per-layer `all_reduce`,
  - `SM80/SM86` BF16 fallback (zero `float8_e4m3fn` tensor allocation when `use_fp8=False`),
  - `SM89`, `SM90`, and `SM100/SM120` FP8 execution,
  - `NHD` & `HND` Target KV pools across `BF16`, scaled `FP8`, `FP4-E4M3`, `NVFP4`, and `FP4-MX`,
  - Compact flat Split-K (`1..32`) workspace + direct FP8 `lm_head` tail reads (saving ~1.2 GB VRAM).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton

from .dspine2_config import Qwen4DSpine2Config
from .dspine2_packed import HeadAdapter, CoreHeadProxy, PackedLinearWeight, Int8LinearWeight
from .dspine2_kernels import (
    FP8LinearWeight,
    _aux5_rmsnorm_kernel,
    _clsm_gate_apply_add_kernel,
    _dflash_conv2_finish_add_rmsnorm_kernel,
    _dflash_conv2_prep_steer_quant_fp8_kernel,
    _entry_dual_eh_norm_kernel,
    _gdn_conv4_silu_l2norm_prep_kernel,
    _gdn_state_wy7_gated_norm_kernel,
    _qsa_combine_blk7_sink_gate_kernel,
    _qsa_qkv_exact_prep_kernel,
    _qsa_splitk_indirect_flash_kernel,
    _qsp_spine7_fused_kernel,
    _rmsnorm_bf16_and_fp8_kernel,
    _slot_init_assemble_with_ctx0_kernel,
    _swiglu_bf16_or_fp8_kernel,
    choose_qsa_split_k,
    linear_fp8_or_bf16,
    max_qsa_split_rows,
)
from .dspine2_tail import (
    _add_and_rmsnorm_fp8_kernel,
    _cand_topk_topp_sample_kernel,
    _gather_dot_2d_fp8_or_bf16_kernel,
    _pfx7_kv_store_and_attn_kernel,
    _qsp_core_dyn_softmax_kernel,
    _qsp_rms_writeback_ctx_rmsnorm_kernel,
    _reduce_tile_argmax_kernel,
    _tail_innov_finish_cat_fp8_kernel,
    _tail_innov_prep_kernel,
    _tail_noinnov_norm_cat_fp8_kernel,
    _weighted_gather_acc_2d_kernel,
    triton_fast_vocab_topk,
)


@dataclass
class QSAKVPoolDesc:
    """Static CUDA-Graph-safe descriptor for one Target QSA layer's KV cache pool."""

    k_buf: torch.Tensor
    v_buf: torch.Tensor
    k_scale_buf: Optional[torch.Tensor] = None
    v_scale_buf: Optional[torch.Tensor] = None
    stride_ks: int = 0
    stride_kh: int = 0
    stride_kp: int = 0
    stride_vs: int = 0
    stride_vh: int = 0
    stride_vp: int = 0
    stride_kss: int = 0
    stride_ksh: int = 0
    stride_ksp: int = 0
    stride_vss: int = 0
    stride_vsh: int = 0
    stride_vsp: int = 0
    k_global_scale: float = 1.0
    v_global_scale: float = 1.0
    is_hnd: bool = False
    is_hnd_scale: bool = False
    page_size: int = 1
    kv_quant_mode: int = 0  # 0: BF16/FP8, 1: FP4-E4M3/NVFP4, 2: FP4-MX-Block16

    @classmethod
    def from_plain_tensors(
        cls,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        *,
        k_global_scale: float = 1.0,
        v_global_scale: float = 1.0,
        page_size: int = 1,
    ) -> QSAKVPoolDesc:
        is_hnd = k_buf.ndim == 4
        if is_hnd:
            ps = int(k_buf.shape[2])
            return cls(
                k_buf=k_buf,
                v_buf=v_buf,
                stride_ks=k_buf.stride(0),
                stride_kh=k_buf.stride(1),
                stride_kp=k_buf.stride(2),
                stride_vs=v_buf.stride(0),
                stride_vh=v_buf.stride(1),
                stride_vp=v_buf.stride(2),
                k_global_scale=float(k_global_scale),
                v_global_scale=float(v_global_scale),
                is_hnd=True,
                page_size=ps,
                kv_quant_mode=0,
            )
        return cls(
            k_buf=k_buf,
            v_buf=v_buf,
            stride_ks=k_buf.stride(0),
            stride_kh=k_buf.stride(1),
            stride_kp=0,
            stride_vs=v_buf.stride(0),
            stride_vh=v_buf.stride(1),
            stride_vp=0,
            k_global_scale=float(k_global_scale),
            v_global_scale=float(v_global_scale),
            is_hnd=False,
            page_size=max(1, int(page_size)),
            kv_quant_mode=0,
        )


class DSpine2GraphWorkspace:
    """Static pre-allocated scratch buffers for zero-allocation CUDA-Graph draft execution."""

    def __init__(
        self,
        max_bs: int,
        cfg: Qwen4DSpine2Config,
        device: torch.device,
        *,
        use_fp8: bool = True,
        num_sms: int = 78,
        local_q_heads: int = 16,
        local_kv_heads: int = 2,
        local_v_heads: int = 32,
        tp_size: int = 1,
        clsm_gate_rank: int = 128,
    ):
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        K_sel = cfg.k_sel
        K_cand_cap = max(2048, int(cfg.pass1_topk_cand))
        max_rows = max_bs * B
        max_snd = max_bs * (B - 1)
        g_per_kv = local_q_heads // local_kv_heads
        m_grp = B * g_per_kv

        self.max_bs = max_bs
        self.use_fp8 = use_fp8
        self.k_cand = int(cfg.pass1_topk_cand)
        self.dummy_u8 = torch.zeros((16,), device=device, dtype=torch.uint8)
        self.dummy_bf16 = torch.zeros((16,), device=device, dtype=torch.bfloat16)
        self.dummy_f32 = torch.zeros((16,), device=device, dtype=torch.float32)

        # Entry scratch
        self.aux_norm_cat = torch.empty(
            (max_bs, 5 * H), device=device, dtype=torch.bfloat16
        )
        self.mtp_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.si_cat = torch.empty((max_bs, 2 * H), device=device, dtype=torch.bfloat16)
        self.anc_rms = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.ctx5_norm = torch.empty(
            (5 * max_bs, H), device=device, dtype=torch.bfloat16
        )
        self.h_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_buf = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.hn_conv = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)

        # Shared FP8 activation + scale scratch (never allocate float8_e4m3fn on SM80/SM86!)
        if use_fp8:
            self.xq_fp8 = torch.empty(
                (max_rows, 6144), device=device, dtype=torch.float8_e4m3fn
            )
            self.xkv_fp8 = torch.empty(
                (max_rows, H), device=device, dtype=torch.float8_e4m3fn
            )
            self.scratch_fp8 = torch.empty(
                (max_rows, 12288), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_cat_fp8 = torch.empty(
                (max_bs, 3 * H), device=device, dtype=torch.float8_e4m3fn
            )
            self.tail_swiglu_fp8 = torch.empty(
                (max_bs, cfg.tail_intermediate_size),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            self.tail_mn_fp8 = torch.empty(
                (max_bs, H), device=device, dtype=torch.float8_e4m3fn
            )
        else:
            self.xq_fp8 = self.dummy_bf16
            self.xkv_fp8 = self.dummy_bf16
            self.scratch_fp8 = None
            self.tail_cat_fp8 = self.dummy_bf16
            self.tail_swiglu_fp8 = self.dummy_bf16
            self.tail_mn_fp8 = self.dummy_bf16

        self.xq_sc = torch.empty((max_rows, 1), device=device, dtype=torch.float32)
        self.xkv_sc = torch.empty((max_rows, 1), device=device, dtype=torch.float32)
        self.scratch_sc = torch.empty((max_rows, 1), device=device, dtype=torch.float32)

        # QSA scratch (compact flat `o_part` saves ~220 MB while unlocking SPLIT_K up to 32!)
        split_rows = max_qsa_split_rows(max_bs, num_sms, local_kv_heads)
        self.q_grp = torch.empty(
            (max_bs, local_kv_heads, m_grp, 256), device=device, dtype=torch.bfloat16
        )
        self.k_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.bfloat16
        )
        self.v_blk = torch.empty(
            (max_bs, local_kv_heads, B, 256), device=device, dtype=torch.bfloat16
        )
        self.o_part = torch.empty(
            (split_rows, m_grp, 256), device=device, dtype=torch.float32
        )
        self.lse_part = torch.empty(
            (split_rows, m_grp), device=device, dtype=torch.float32
        )
        self.ao_heads = torch.empty(
            (max_bs, B, local_q_heads * 256), device=device, dtype=torch.bfloat16
        )
        self.mlp_act_bf = torch.empty(
            (max_rows, cfg.dense_intermediate_size),
            device=device,
            dtype=torch.bfloat16,
        )
        self.qsa_stats = torch.empty(
            (max_bs, B, 2 * local_q_heads), device=device, dtype=torch.float32
        )

        # GDN scratch
        self.gdn_q = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_k = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_v = torch.empty(
            (max_bs, local_v_heads, B, 128), device=device, dtype=torch.float32
        )
        self.gdn_g = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_beta = torch.empty(
            (max_bs, local_v_heads, B), device=device, dtype=torch.float32
        )
        self.gdn_ogated = torch.empty(
            (max_rows, local_v_heads * 128), device=device, dtype=torch.bfloat16
        )

        # TP all-reduce scratch (`[N_rows, 2048 + 2048 + clsm_gate_rank]` fp32 = 3.8 MB at bs=32)
        self.tp_comm_f32 = (
            torch.empty(
                (max_rows, 2 * H + clsm_gate_rank), device=device, dtype=torch.float32
            )
            if tp_size > 1
            else None
        )

        # QSP scratch
        K_dyn = cfg.qsp_top_clusters * cfg.qsp_cluster_cap
        self.qsp_hq_n = torch.empty((max_snd, H), device=device, dtype=torch.bfloat16)
        self.qsp_vact = torch.empty(
            (max_snd, cfg.qsp_translator_rank), device=device, dtype=torch.bfloat16
        )
        self.qsp_logits_dyn = torch.empty(
            (max_snd, max(K_dyn, 16)), device=device, dtype=torch.float32
        )
        self.qsp_p_core = torch.empty(
            (max_snd, cfg.qsp_core_k), device=device, dtype=torch.bfloat16
        )
        self.qsp_p_dyn = torch.empty(
            (max_snd, max(K_dyn, 16)), device=device, dtype=torch.bfloat16
        )
        self.qsp_en7 = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.qsp_hn7 = torch.empty((max_bs, B, H), device=device, dtype=torch.bfloat16)
        self.qsp_u = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim), device=device, dtype=torch.float32
        )
        self.qsp_umod = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim), device=device, dtype=torch.bfloat16
        )
        self.qsp_steer_in = torch.empty(
            (max_bs, B, cfg.qsp_spine_dim * 2), device=device, dtype=torch.bfloat16
        )

        # Pass-1 Fast Top-K & Tail Corrector scratch
        self.stage1_vals = torch.empty(
            (max_rows, 2928), device=device, dtype=torch.float32
        )
        self.stage1_ids = torch.empty(
            (max_rows, 2928), device=device, dtype=torch.int32
        )
        self.tail_cat_bf16 = torch.empty(
            (max_bs, 3 * H), device=device, dtype=torch.bfloat16
        )
        self.tail_cat_sc = torch.empty((max_bs, 1), device=device, dtype=torch.float32)
        self.tail_ew_max = torch.empty((max_bs,), device=device, dtype=torch.float32)
        self.tail_innov = torch.empty(
            (max_bs, H + cfg.qsp_spine_dim), device=device, dtype=torch.bfloat16
        )
        self.tail_swiglu_bf16 = torch.empty(
            (max_bs, cfg.tail_intermediate_size), device=device, dtype=torch.bfloat16
        )
        self.tail_swiglu_sc = torch.empty(
            (max_bs, 1), device=device, dtype=torch.float32
        )
        self.tail_m = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
        self.tail_mn_bf16 = torch.empty(
            (max_bs, H), device=device, dtype=torch.bfloat16
        )
        self.tail_mn_sc = torch.empty((max_bs, 1), device=device, dtype=torch.float32)
        self.tail_ao = torch.empty((max_bs, H), device=device, dtype=torch.bfloat16)
        self.tail_k = torch.empty(
            (max_bs, cfg.tail_num_heads, B, H // cfg.tail_num_heads),
            device=device,
            dtype=torch.float32,
        )
        self.tail_v = torch.empty(
            (max_bs, cfg.tail_num_heads, B, H // cfg.tail_num_heads),
            device=device,
            dtype=torch.float32,
        )

        n_tiles = (K_cand_cap + 15) // 16
        self.cand_scores = torch.empty(
            (max_bs, K_cand_cap), device=device, dtype=torch.float32
        )
        self.tmax_val = torch.empty(
            (max_bs, n_tiles), device=device, dtype=torch.float32
        )
        self.tmax_tok = torch.empty((max_bs, n_tiles), device=device, dtype=torch.int64)
        self.cur_tok = torch.empty((max_bs,), device=device, dtype=torch.int64)
        self.out_toks = torch.empty((max_bs, B), device=device, dtype=torch.int64)
        self.cand_ids_out = torch.empty(
            (max_bs, B, K_cand_cap), device=device, dtype=torch.int32
        )
        self.cand_probs_out = torch.empty(
            (max_bs, B, K_cand_cap), device=device, dtype=torch.float32
        )
        self.ones_cnt = torch.full((max_bs,), K_sel, device=device, dtype=torch.int32)
        self.zeros_min_p = torch.zeros((max_bs,), device=device, dtype=torch.float32)


class _LazyDevDict:
    """Device-move raw tensors on access so the full BF16 draft state never needs to sit
    on the GPU simultaneously with the final packed weights (exp145 16 GB budget)."""
    def __init__(self, src, device):
        self.src = src
        self.device = torch.device(device)
    def __getitem__(self, k):
        v = self.src[k]
        return v if v.device == self.device else v.to(self.device)
    def __contains__(self, k):
        return k in self.src
    def get(self, k, default=None):
        return self[k] if k in self.src else default


class Qwen4DSpine2DraftModel(nn.Module):
    """SGLang Draft Model for `Qwen4-35B-A3B-DSpine2`."""

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.hf_config = config
        self.cfg = Qwen4DSpine2Config.from_hf_config(config)
        self.block_size = self.cfg.block_size
        self.num_proposals = self.cfg.num_proposals
        self._raw_state: Dict[str, torch.Tensor] = {}
        self._packed: bool = False
        self._ws: Optional[DSpine2GraphWorkspace] = None
        self._tp_rank: int = 0
        self._tp_size: int = 1
        self._tp_group: Any = None
        self._all_reduce_fn: Any = None
        self._clsm_gate_rank: int = 128
        self._pack_loader = None

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        for name, tensor in weights:
            clean = name[len("model.") :] if name.startswith("model.") else name
            self._raw_state[clean] = tensor.detach()
            loaded.add(name)
        return loaded

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
    ) -> Qwen4DSpine2DraftModel:
        import json
        from types import SimpleNamespace

        from safetensors.torch import load_file

        mdir = Path(model_dir)
        cfg_dict = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        hf_cfg = SimpleNamespace(**cfg_dict)
        model = cls(hf_cfg)
        sd = load_file(str(mdir / "model.safetensors"), device=str(device))
        model.load_weights(sd.items())
        return model.to(device)

    def _tp_all_reduce_inplace(self, tensor: torch.Tensor) -> torch.Tensor:
        if self._tp_size <= 1:
            return tensor
        if self._all_reduce_fn is not None:
            return self._all_reduce_fn(tensor)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=self._tp_group)
        return tensor

    def _make_linear(self, w, *, use_fp8=True, exact=False, role='linear'):
        if self._pack_loader is not None:
            return self._pack_loader.take(w, use_fp8=use_fp8, exact=exact, role=role)
        if role == 'head':
            eng = getattr(self, '_head_engine', None)
            if eng is not None:
                return HeadAdapter(engine=eng, core_ids=self.core_ids)
            if w is None:
                raise RuntimeError('head weight required without target engine')
            return HeadAdapter(w_bf16=w.detach().to(torch.bfloat16))
        if role == 'core_head':
            return CoreHeadProxy(self.lm_head_pack)
        if getattr(self, '_int8_runtime', False) and not exact:
            return Int8LinearWeight.from_bf16(w)
        return FP8LinearWeight.from_bf16(w, use_fp8=use_fp8)

    def _head_rows_orig(self, tok_ids):
        return self.lm_head_pack.rows_orig(tok_ids)

    def _candidate_scores(self, x, ids, mask=None):
        return self.lm_head_pack.candidate_scores(x, ids, mask=mask)

    @torch.no_grad()
    def bind_target_vocab_and_pack(
        self,
        embed_weight: Optional[torch.Tensor] = None,
        lm_head_weight: Optional[torch.Tensor] = None,
        *,
        target_engine: Any = None,
        device: Optional[torch.device] = None,
        use_fp8: Optional[bool] = None,
        max_bs: int = 32,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
        all_reduce_fn: Any = None,
    ) -> None:
        """Pack projections, shard QSA/GDN across TP, pre-fold norms/scales, and quantize to FP8."""
        if (
            self._packed
            and self._ws is not None
            and self._ws.max_bs >= max_bs
            and self._tp_size == tp_size
            and self._tp_rank == tp_rank
        ):
            return
        if target_engine is not None:
            self._head_engine = target_engine
        else:
            self._head_engine = None
        if dev_default := (device or (embed_weight.device if embed_weight is not None else None)):
            dev = dev_default
        else:
            dev = torch.device('cuda:0')
        cfg = self.cfg
        if cfg.qsa_num_heads % tp_size != 0 or 32 % tp_size != 0 or 16 % tp_size != 0:
            raise ValueError(
                f"Qwen4-DSpine2 requires tp_size dividing 16 QSA heads and 16/32 GDN heads, got tp_size={tp_size}."
            )

        self._tp_rank = int(tp_rank)
        self._tp_size = int(tp_size)
        self._tp_group = tp_group
        self._all_reduce_fn = all_reduce_fn

        self._local_q_heads = cfg.qsa_num_heads // tp_size
        self._local_kv_heads = max(1, cfg.qsa_num_kv_heads // tp_size)
        self._g_per_kv = self._local_q_heads // self._local_kv_heads
        self._m_grp = cfg.num_proposals * self._g_per_kv
        self._m_pad = max(16, triton.next_power_of_2(self._m_grp))
        self._local_v_heads = 32 // tp_size
        self._local_k_heads = 16 // tp_size

        q_h0 = tp_rank * self._local_q_heads
        q_h1 = q_h0 + self._local_q_heads
        if cfg.qsa_num_kv_heads >= tp_size:
            kv_h0 = tp_rank * self._local_kv_heads
        else:
            kv_rep = tp_size // cfg.qsa_num_kv_heads
            kv_h0 = tp_rank // kv_rep
        kv_h1 = kv_h0 + self._local_kv_heads
        hv0 = tp_rank * self._local_v_heads
        hv1 = hv0 + self._local_v_heads
        hk0 = tp_rank * self._local_k_heads
        hk1 = hk0 + self._local_k_heads

        do_fp8 = cfg.use_fp8_weights if use_fp8 is None else bool(use_fp8)
        sd = _LazyDevDict(self._raw_state, dev)

        self.device = dev
        if dev.type == "cuda":
            props = torch.cuda.get_device_properties(dev)
            self._num_sms = int(props.multi_processor_count)
            self._qsa_num_stages = (
                2 if int(props.shared_memory_per_multiprocessor) >= 163840 else 1
            )
        else:
            self._num_sms = 78
            self._qsa_num_stages = 1

        self._embed_host = False
        if embed_weight is None:
            if target_engine is None or target_engine.embed is None:
                raise RuntimeError('embed_weight required')
            embed_weight = target_engine.embed.view(torch.bfloat16)
        if embed_weight.device.type == 'cpu':
            # keep the shared target embedding in pinned host memory; Triton kernels
            # read it through the mapped device-visible pointer (saves ~0.95 GiB VRAM)
            self.embed_w = embed_weight.detach().to(torch.bfloat16)
            self._embed_host = True
        else:
            self.embed_w = embed_weight.detach().to(device=dev, dtype=torch.bfloat16)

        self.core_ids = sd["bridge.core_ids"].long().contiguous()
        if target_engine is not None:
            if getattr(target_engine, 'offload', None) is not None:
                target_engine.offload.ensure_head_gpu()
            self._head_engine = target_engine
            lm_head_src = None
            self.use_fp8 = False
            do_fp8 = False
            self.lm_head_pack = HeadAdapter(engine=target_engine, core_ids=self.core_ids)
            self.lm_head_pack.ensure_prepared()
        else:
            if lm_head_weight is None:
                raise RuntimeError('lm_head_weight required without target_engine')
            head_bf16_tmp = lm_head_weight.detach().to(device=dev, dtype=torch.bfloat16)
            lm_core_bf = head_bf16_tmp.index_select(0, self.core_ids).contiguous()
            self.lm_head_pack = HeadAdapter(w_bf16=head_bf16_tmp)
            self.lm_head_pack.core_ids = self.core_ids
            self.use_fp8 = False
            do_fp8 = False
            self.lm_head_bf16 = None
            self.lm_core_pack = CoreHeadProxy(self.lm_head_pack)
            del head_bf16_tmp, lm_core_bf
        if target_engine is not None:
            self.lm_core_pack = CoreHeadProxy(self.lm_head_pack)
        _cid_idx = self.core_ids.to(self.embed_w.device)
        self.emb_core_bf = (self.embed_w.index_select(0, _cid_idx)
                            .to(device=dev, dtype=torch.bfloat16).contiguous())

        # 1. Pre-folded Entry & 5-Layer Target Context Conditioning
        self.aux_norm_w5 = torch.stack(
            [sd[f"aux_fusion.norms.{i}.weight"] for i in range(5)], dim=0
        ).contiguous()
        self.aux_down = self._make_linear(
            sd["aux_fusion.down.weight"], use_fp8=do_fp8
        )
        self.aux_up_w = sd["aux_fusion.up.weight"].to(torch.bfloat16).contiguous()

        self.mtp_ew = sd["mtp_slot0.enorm.weight"].to(torch.bfloat16).contiguous()
        self.mtp_hw = sd["mtp_slot0.hnorm.weight"].to(torch.bfloat16).contiguous()
        mtp_eh_gated = (
            sd["mtp_slot0.eh_proj.weight"].float()
            * sd["mtp_slot0.gate"].float()[:, None]
        )
        self.mtp_eh = self._make_linear(
            mtp_eh_gated.to(torch.bfloat16), use_fp8=do_fp8
        )

        self.si_ew = sd["slot_init.enorm.weight"].to(torch.bfloat16).contiguous()
        self.si_hw = sd["slot_init.hnorm.weight"].to(torch.bfloat16).contiguous()
        self.si_down = self._make_linear(
            sd["slot_init.down.weight"], use_fp8=do_fp8
        )
        self.si_up = sd["slot_init.up"].to(torch.bfloat16).contiguous()
        self.si_embed = sd["slot_init.slot_embed"].to(torch.bfloat16).contiguous()

        self.ctx_proj = self._make_linear(
            sd["context_proj.weight"], use_fp8=do_fp8
        )
        self.ctx_norm_w = sd["context_norm.weight"].to(torch.bfloat16).contiguous()
        probs_5x6 = (
            F.softmax(sd["layer_fusion_weights"].float(), dim=-1)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.probs_5x6_t = probs_5x6.t().contiguous()
        w_ci_list = []
        for li in range(cfg.num_hidden_layers):
            w_ci = (
                sd[f"layers.{li}.ctx_inject_proj.weight"].float()
                * sd[f"layers.{li}.ctx_inject_gate"].float()[:, None]
            )
            w_ci_list.append(w_ci.to(torch.bfloat16).t().contiguous())
        self.w_ctx_inject_5_t = torch.stack(w_ci_list, dim=0).contiguous()

        inv_freq = 1.0 / (
            cfg.rope_theta
            ** (
                torch.arange(0, cfg.qsa_rotary_dim, 2, device=dev, dtype=torch.float32)
                / float(cfg.qsa_rotary_dim)
            )
        )
        self.rope_inv_freq = inv_freq.contiguous()

        # 2. Pack 5 Decoder Layers (`QSA` + `CLSM GDN` + `DenseSwiGLU`) with exact TP head slicing
        self.layers_pack: List[dict] = []
        for li in range(cfg.num_hidden_layers):
            p = f"layers.{li}"
            wq_full = sd[f"{p}.qsa_reader.q_proj.weight"]
            wk_full = sd[f"{p}.qsa_reader.k_proj.weight"]
            wv_full = sd[f"{p}.qsa_reader.v_proj.weight"]

            wq = wq_full[q_h0 * 512 : q_h1 * 512, :].contiguous()
            wk = wk_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            wv = wv_full[kv_h0 * 256 : kv_h1 * 256, :].contiguous()
            w_qkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            w_kv = torch.cat((wk, wv), dim=0).contiguous()
            o_proj_tp = sd[f"{p}.qsa_reader.o_proj.weight"][
                :, q_h0 * 256 : q_h1 * 256
            ].contiguous()
            w_gu = torch.cat(
                (sd[f"{p}.mlp.gate_proj.weight"], sd[f"{p}.mlp.up_proj.weight"]), dim=0
            ).contiguous()

            q_norm_1p = (1.0 + sd[f"{p}.qsa_reader.q_norm.weight"].float()).contiguous()
            k_norm_1p = (1.0 + sd[f"{p}.qsa_reader.k_norm.weight"].float()).contiguous()
            q_scale_1p = (
                (1.0 + sd[f"{p}.qsa_reader.q_scale"].float())
                .view(cfg.qsa_num_heads, 256)[q_h0:q_h1]
                .contiguous()
            )
            qsa_sink_tp = (
                sd[f"{p}.qsa_reader.sink_logits"].float()[q_h0:q_h1].contiguous()
            )

            g_mode = cfg.gdn_modes[li] if cfg.enable_clsm_gdn else "none"
            g_lid = cfg.gdn_layer_map[li] if cfg.enable_clsm_gdn else None
            gdn_d = None
            if (
                cfg.enable_clsm_gdn
                and g_lid is not None
                and g_mode in ("readonly", "inblock_wy")
            ):
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                gq_tp = sd[f"{gp}.q_proj.weight"][hk0 * 128 : hk1 * 128, :].contiguous()
                gz_tp = sd[f"{gp}.in_proj_z.weight"][
                    hv0 * 128 : hv1 * 128, :
                ].contiguous()
                gout_tp = sd[f"{gp}.out_proj.weight"][
                    :, hv0 * 128 : hv1 * 128
                ].contiguous()
                conv_q_tp = (
                    sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :]
                    .to(torch.bfloat16)
                    .contiguous()
                )
                if g_mode == "readonly":
                    # Layer-0 has no incoming QSP steer and needs fused w_qz; later layers
                    # always take the steered split w_q + w_z path (w_qz unused -> drop).
                    _need_qz = (li == 0) or (not cfg.enable_qsp_bridge)
                    w_qz = torch.cat((gq_tp, gz_tp), dim=0).contiguous() if _need_qz else None
                    gdn_d = {
                        "mode": "readonly",
                        "target_lid": int(g_lid),
                        "w_qz": self._make_linear(w_qz, use_fp8=do_fp8) if _need_qz else None,
                        "w_q": self._make_linear(gq_tp, use_fp8=do_fp8),
                        "w_z": self._make_linear(gz_tp, use_fp8=do_fp8),
                        "conv_w": conv_q_tp,
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": self._make_linear(gout_tp, use_fp8=do_fp8),
                        "dummy_f32": torch.zeros(
                            (self._local_v_heads,), device=dev, dtype=torch.float32
                        ),
                    }
                else:
                    kv_full = sd[f"{gp}.kv_proj.weight"]
                    gk_tp = kv_full[hk0 * 128 : hk1 * 128, :]
                    gv_tp = kv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :]
                    gkv_tp = torch.cat((gk_tp, gv_tp), dim=0).contiguous()
                    ga_tp = sd[f"{gp}.in_proj_a.weight"][hv0:hv1, :].contiguous()
                    gb_tp = sd[f"{gp}.in_proj_b.weight"][hv0:hv1, :].contiguous()
                    w_kvzab = torch.cat(
                        (gkv_tp, gz_tp, ga_tp, gb_tp), dim=0
                    ).contiguous()

                    ckv_full = sd[f"{gp}.conv_kv_weight"]
                    conv_qkv = torch.cat(
                        (
                            sd[f"{gp}.conv_q_weight"][hk0 * 128 : hk1 * 128, :],
                            ckv_full[hk0 * 128 : hk1 * 128, :],
                            ckv_full[2048 + hv0 * 128 : 2048 + hv1 * 128, :],
                        ),
                        dim=0,
                    )
                    _w_kvzab_obj = self._make_linear(w_kvzab, use_fp8=do_fp8)
                    _kv_rows = (16 // tp_size) * 128 + (32 // tp_size) * 128
                    if isinstance(_w_kvzab_obj, Int8LinearWeight):
                        _kv_only_obj = _w_kvzab_obj.slice_rows(0, _kv_rows)
                    else:
                        _kv_w = _w_kvzab_obj.w_bf16[:_kv_rows].contiguous()
                        _kv_only_obj = FP8LinearWeight(None, None, None, None, _kv_w,
                                                       _kv_rows, _w_kvzab_obj.in_features,
                                                       False, "none")
                    gdn_d = {
                        "mode": "inblock_wy",
                        "target_lid": int(g_lid),
                        "w_q": self._make_linear(gq_tp, use_fp8=do_fp8),
                        "w_kvzab": _w_kvzab_obj,
                        # no-copy first kv rows view; boundary projection computed as
                        # two linears to avoid storing the duplicated [q;k;v] matrix
                        "w_kv_only": _kv_only_obj,
                        "conv_w": conv_qkv.to(torch.bfloat16).contiguous(),
                        "dt_bias": sd[f"{gp}.dt_bias"].float()[hv0:hv1].contiguous(),
                        "A_log": sd[f"{gp}.A_log"].float()[hv0:hv1].contiguous(),
                        "norm_w": sd[f"{gp}.norm.weight"]
                        .to(torch.bfloat16)
                        .contiguous(),
                        "out_proj": self._make_linear(gout_tp, use_fp8=do_fp8),
                    }
                s_down_full = sd[f"{cp}.s_down.weight"].float()
                s_down_tp = torch.cat(
                    (
                        s_down_full[:, q_h0:q_h1],
                        s_down_full[
                            :, cfg.qsa_num_heads + q_h0 : cfg.qsa_num_heads + q_h1
                        ],
                    ),
                    dim=1,
                ).contiguous()
                gdn_d["gate_base_scale"] = sd[f"{cp}.base_scale"].float().contiguous()
                gdn_d["gate_h_down_w"] = (
                    sd[f"{cp}.h_down.weight"].to(torch.bfloat16).contiguous()
                )
                gdn_d["gate_s_down_w"] = s_down_tp
                gdn_d["gate_s_down_b"] = sd[f"{cp}.s_down.bias"].float().contiguous()
                gdn_d["gate_up_w"] = (
                    sd[f"{cp}.gate_up.weight"].to(torch.bfloat16).contiguous()
                )

            self.layers_pack.append(
                {
                    "qsa_lid": int(cfg.qsa_target_layers[li]),
                    "in_norm_w": sd[f"{p}.input_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "post_norm_w": sd[f"{p}.post_attention_layernorm.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_base": sd[f"{p}.attn_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "attn_conv_proj": sd[f"{p}.attn_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_base": sd[f"{p}.mlp_conv.base_kernel"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "mlp_conv_proj": sd[f"{p}.mlp_conv.kernel_projection.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_w_qkv": self._make_linear(w_qkv, use_fp8=do_fp8),
                    "qsa_w_q": self._make_linear(wq, use_fp8=do_fp8),
                    "qsa_w_kv": self._make_linear(w_kv, use_fp8=do_fp8),
                    "qsa_o_proj": self._make_linear(o_proj_tp, use_fp8=do_fp8),
                    "qsa_q_norm_1p": q_norm_1p,
                    "qsa_k_norm_1p": k_norm_1p,
                    "qsa_q_scale_1p": q_scale_1p,
                    "qsa_sink": qsa_sink_tp,
                    "qsa_oadapt_down": sd[f"{p}.qsa_reader.o_adapt_down.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "qsa_oadapt_up": sd[f"{p}.qsa_reader.o_adapt_up.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "gdn": gdn_d,
                    "mlp_w_gu": self._make_linear(w_gu, use_fp8=do_fp8),
                    "mlp_down": self._make_linear(
                        sd[f"{p}.mlp.down_proj.weight"], use_fp8=do_fp8
                    ),
                }
            )

        self.final_norm_w = sd["norm.weight"].to(torch.bfloat16).contiguous()

        # 3. Pack QSP-Bridge
        self.cluster_token_ids = (
            sd["bridge.cluster_token_ids"].to(torch.int32).contiguous()
        )
        self.cluster_is_novel = (
            sd["bridge.cluster_is_novel"].to(torch.bool).contiguous()
        )

        B = cfg.num_proposals
        nh_q = cfg.qsp_num_heads
        slopes_q = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_q - 1))) for i in range(nh_q)],
            device=dev,
            dtype=torch.float32,
        )
        dist_q = (
            (
                torch.arange(B, device=dev).unsqueeze(1)
                - torch.arange(B, device=dev).unsqueeze(0)
            )
            .clamp_min(0)
            .float()
        )
        self.qsp_alibi = (slopes_q.view(nh_q, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self.qsp_hops: List[dict] = []
        num_hops = cfg.num_hidden_layers - 1
        for hop in range(num_hops):
            w_rgd = torch.cat(
                (
                    sd[f"bridge.read_gate.{hop}.weight"],
                    sd[f"bridge.read_down.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_hna = torch.cat(
                (
                    sd["bridge.pfx_q.weight"],
                    sd["bridge.gate_q.weight"],
                    sd[f"bridge.ctx_mods.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            w_ena = torch.cat(
                (
                    sd["bridge.pfx_k.weight"],
                    sd["bridge.pfx_v.weight"],
                    sd["bridge.adj_v.weight"],
                    sd["bridge.gate_e.weight"],
                    sd[f"bridge.steer_e_projs.{hop}.weight"],
                ),
                dim=0,
            ).contiguous()
            beta_v = float(
                (
                    0.5 + 11.5 * torch.sigmoid(sd["bridge.raw_inv_temp"][hop].float())
                ).item()
            )
            w_sc_v = float(sd["bridge.write_scales"][hop].float().item())
            st_sc_v = float(sd["bridge.steer_scales"][hop].float().item())
            res_sc_v = float(sd["bridge.read_res_scales"][hop].float().item())
            read_up_scaled = (
                (sd[f"bridge.read_up.{hop}.weight"].float() * res_sc_v)
                .to(torch.bfloat16)
                .contiguous()
            )
            steer_out_scaled = (
                (sd[f"bridge.steer_out_projs.{hop}.weight"].float() * st_sc_v)
                .to(torch.bfloat16)
                .contiguous()
            )
            self.qsp_hops.append(
                {
                    "read_norm_w": sd[f"bridge.read_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "w_read_gd": self._make_linear(w_rgd, use_fp8=do_fp8),
                    "read_up_w": read_up_scaled,
                    "router_w": self._make_linear(
                        sd[f"bridge.cluster_routers.{hop}.weight"], use_fp8=do_fp8
                    ),
                    "beta": beta_v,
                    "emb_norm_w": sd[f"bridge.emb_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "state_norm_w": sd[f"bridge.state_norms.{hop}.weight"]
                    .to(torch.bfloat16)
                    .contiguous(),
                    "w_hn_all": self._make_linear(w_hna, use_fp8=do_fp8),
                    "w_en_all": self._make_linear(w_ena, use_fp8=do_fp8),
                    "gate_bias": sd["bridge.gate_biases"][hop].float().contiguous(),
                    "rec_bias": sd["bridge.rec_gate_biases"][max(0, hop - 1)]
                    .float()
                    .contiguous(),
                    "write_proj": self._make_linear(
                        sd[f"bridge.write_projs.{hop}.weight"], use_fp8=do_fp8
                    ),
                    "write_scale": w_sc_v,
                    "steer_out": self._make_linear(
                        steer_out_scaled, use_fp8=do_fp8
                    ),
                }
            )

        self.innov_norm_w = (
            sd["bridge.innov_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.spine_norm_w = (
            sd["bridge.spine_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.innov_down = self._make_linear(
            sd["bridge.innov_down.weight"], use_fp8=do_fp8
        )
        self.innov_up = self._make_linear(
            sd["bridge.innov_up.weight"], use_fp8=do_fp8
        )

        # 4. Pack L2-Resident `CausalTailCorrector`
        self.tail_hn_w = (
            sd["tail_corrector.h_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_en_w = (
            sd["tail_corrector.embed_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_ln_w = (
            sd["tail_corrector.lm_norm.weight"].to(torch.bfloat16).contiguous()
        )
        t_gu = torch.cat(
            (
                sd["tail_corrector.gate_proj.weight"],
                sd["tail_corrector.up_proj.weight"],
            ),
            dim=0,
        ).contiguous()
        t_qkv = torch.cat(
            (
                sd["tail_corrector.pfx_q.weight"],
                sd["tail_corrector.pfx_k.weight"],
                sd["tail_corrector.pfx_v.weight"],
            ),
            dim=0,
        ).contiguous()
        self.tail_w_gu = self._make_linear(t_gu, use_fp8=do_fp8, exact=True)
        self.tail_down = self._make_linear(
            sd["tail_corrector.down_proj.weight"], use_fp8=do_fp8, exact=True
        )
        self.tail_pfx_norm_w = (
            sd["tail_corrector.pfx_norm.weight"].to(torch.bfloat16).contiguous()
        )
        self.tail_w_qkv = self._make_linear(t_qkv, use_fp8=do_fp8, exact=True)
        self.tail_pfx_o = self._make_linear(
            sd["tail_corrector.pfx_o.weight"], use_fp8=do_fp8, exact=True
        )

        nh_t = cfg.tail_num_heads
        slopes_t = torch.tensor(
            [-0.25 * (2.0 ** (i / max(1, nh_t - 1))) for i in range(nh_t)],
            device=dev,
            dtype=torch.float32,
        )
        self.tail_alibi = (slopes_t.view(nh_t, 1, 1) * dist_q.unsqueeze(0)).contiguous()

        self._clsm_gate_rank = max(
            (
                int(lp["gdn"]["gate_s_down_b"].numel())
                for lp in self.layers_pack
                if lp["gdn"] is not None
            ),
            default=128,
        )
        # release last-loop local tensor references before allocating the graph workspace
        self._raw_state.clear()
        try:
            del B
        except NameError:
            pass
        try:
            del _cid_idx
        except NameError:
            pass
        try:
            del _li
        except NameError:
            pass
        try:
            del _need_qz
        except NameError:
            pass
        try:
            del beta_v
        except NameError:
            pass
        try:
            del ckv_full
        except NameError:
            pass
        try:
            del conv_q_tp
        except NameError:
            pass
        try:
            del conv_qkv
        except NameError:
            pass
        try:
            del cp
        except NameError:
            pass
        try:
            del dev_default
        except NameError:
            pass
        try:
            del dist_q
        except NameError:
            pass
        try:
            del do_fp8
        except NameError:
            pass
        try:
            del embed_weight
        except NameError:
            pass
        try:
            del g_lid
        except NameError:
            pass
        try:
            del g_mode
        except NameError:
            pass
        try:
            del ga_tp
        except NameError:
            pass
        try:
            del gb_tp
        except NameError:
            pass
        try:
            del gdn_d
        except NameError:
            pass
        try:
            del gk_tp
        except NameError:
            pass
        try:
            del gkv_tp
        except NameError:
            pass
        try:
            del gout_tp
        except NameError:
            pass
        try:
            del gp
        except NameError:
            pass
        try:
            del gq_tp
        except NameError:
            pass
        try:
            del gv_tp
        except NameError:
            pass
        try:
            del gz_tp
        except NameError:
            pass
        try:
            del head_bf16_tmp
        except NameError:
            pass
        try:
            del hk0
        except NameError:
            pass
        try:
            del hk1
        except NameError:
            pass
        try:
            del hop
        except NameError:
            pass
        try:
            del hv0
        except NameError:
            pass
        try:
            del hv1
        except NameError:
            pass
        try:
            del i
        except NameError:
            pass
        try:
            del inv_freq
        except NameError:
            pass
        try:
            del k_norm_1p
        except NameError:
            pass
        try:
            del kv_full
        except NameError:
            pass
        try:
            del kv_h0
        except NameError:
            pass
        try:
            del kv_h1
        except NameError:
            pass
        try:
            del kv_rep
        except NameError:
            pass
        try:
            del li
        except NameError:
            pass
        try:
            del lm_core_bf
        except NameError:
            pass
        try:
            del lm_head_src
        except NameError:
            pass
        try:
            del lp
        except NameError:
            pass
        try:
            del mtp_eh_gated
        except NameError:
            pass
        try:
            del nh_q
        except NameError:
            pass
        try:
            del nh_t
        except NameError:
            pass
        try:
            del num_hops
        except NameError:
            pass
        try:
            del o_proj_tp
        except NameError:
            pass
        try:
            del p
        except NameError:
            pass
        try:
            del probs_5x6
        except NameError:
            pass
        try:
            del props
        except NameError:
            pass
        try:
            del q_h0
        except NameError:
            pass
        try:
            del q_h1
        except NameError:
            pass
        try:
            del q_norm_1p
        except NameError:
            pass
        try:
            del q_scale_1p
        except NameError:
            pass
        try:
            del qsa_sink_tp
        except NameError:
            pass
        try:
            del read_up_scaled
        except NameError:
            pass
        try:
            del res_sc_v
        except NameError:
            pass
        try:
            del s_down_full
        except NameError:
            pass
        try:
            del s_down_tp
        except NameError:
            pass
        try:
            del sd
        except NameError:
            pass
        try:
            del slopes_q
        except NameError:
            pass
        try:
            del slopes_t
        except NameError:
            pass
        try:
            del st_sc_v
        except NameError:
            pass
        try:
            del steer_out_scaled
        except NameError:
            pass
        try:
            del t_gu
        except NameError:
            pass
        try:
            del t_qkv
        except NameError:
            pass
        try:
            del w_ci
        except NameError:
            pass
        try:
            del w_ci_list
        except NameError:
            pass
        try:
            del w_ena
        except NameError:
            pass
        try:
            del w_gu
        except NameError:
            pass
        try:
            del w_hna
        except NameError:
            pass
        try:
            del w_kv
        except NameError:
            pass
        try:
            del w_kvzab
        except NameError:
            pass
        try:
            del w_qkv
        except NameError:
            pass
        try:
            del w_qkv_bnd
        except NameError:
            pass
        try:
            del w_qz
        except NameError:
            pass
        try:
            del w_rgd
        except NameError:
            pass
        try:
            del w_sc_v
        except NameError:
            pass
        try:
            del wk
        except NameError:
            pass
        try:
            del wk_full
        except NameError:
            pass
        try:
            del wq
        except NameError:
            pass
        try:
            del wq_full
        except NameError:
            pass
        try:
            del wv
        except NameError:
            pass
        try:
            del wv_full
        except NameError:
            pass
        if __import__('os').environ.get('WELQ_DSPINE_DEBUG_MEM'):
            print('[dspine.mem] bind pre-workspace alloc', round(torch.cuda.memory_allocated()/2**30, 3),
                  'reserved', round(torch.cuda.memory_reserved()/2**30, 3), flush=True)
        self._ws = DSpine2GraphWorkspace(
            max_bs=max_bs,
            cfg=cfg,
            device=dev,
            use_fp8=self.use_fp8,
            num_sms=self._num_sms,
            local_q_heads=self._local_q_heads,
            local_kv_heads=self._local_kv_heads,
            local_v_heads=self._local_v_heads,
            tp_size=self._tp_size,
            clsm_gate_rank=self._clsm_gate_rank,
        )
        # Drop dead QSA projection duplicates: layer 0 (no incoming QSP steer) uses
        # qsa_w_qkv; layers 1..4 use split qsa_w_q + qsa_w_kv for steered inputs.
        if cfg.enable_qsp_bridge and cfg.num_hidden_layers > 1:
            self.layers_pack[0]["qsa_w_q"] = None
            self.layers_pack[0]["qsa_w_kv"] = None
            for _li in range(1, cfg.num_hidden_layers):
                self.layers_pack[_li]["qsa_w_qkv"] = None
        self._packed = True

    @classmethod
    def from_packed(cls, ckpt_dir, target_engine=None, *, device='cuda:0', max_bs=32):
        """Load the 4.0-bpw zero-pickle DSpine2 draft artifact and bind to target engine."""
        from types import SimpleNamespace
        from .dspine2_packed import load_dspine2_packed
        cfg_dict, sd = load_dspine2_packed(ckpt_dir, device=device)
        model = cls(SimpleNamespace(**cfg_dict))
        model.load_weights(sd.items())
        del sd
        if target_engine is not None:
            model.bind_target_vocab_and_pack(target_engine=target_engine, device=device, max_bs=max_bs)
        return model

    @classmethod
    def from_int8(cls, ckpt_dir, target_engine=None, *, device='cuda:0', max_bs=32):
        """Load exp147 per-channel INT8 zero-pickle DSpine2 artifact and bind."""
        from types import SimpleNamespace
        from .dspine2_packed import load_dspine2_int8
        cfg_dict, sd = load_dspine2_int8(ckpt_dir, device=device)
        model = cls(SimpleNamespace(**cfg_dict))
        model._raw_state = sd
        model._int8_runtime = True
        if target_engine is not None:
            model.bind_target_vocab_and_pack(target_engine=target_engine, device=device, max_bs=max_bs)
        return model

    def ensure_workspace(self, max_bs: int) -> DSpine2GraphWorkspace:
        if self._ws is None or self._ws.max_bs < max_bs:
            self._ws = DSpine2GraphWorkspace(
                max_bs=max_bs,
                cfg=self.cfg,
                device=self.device,
                use_fp8=self.use_fp8,
                num_sms=self._num_sms,
                local_q_heads=self._local_q_heads,
                local_kv_heads=self._local_kv_heads,
                local_v_heads=self._local_v_heads,
                tp_size=self._tp_size,
                clsm_gate_rank=self._clsm_gate_rank,
            )
        return self._ws

    @torch.no_grad()
    def forward_draft_step(
        self,
        *,
        anc_tok: torch.Tensor,  # [c] int64
        anc_pos: torch.Tensor,  # [c] int64 (RoPE base pos `a`)
        valid_prev: torch.Tensor,  # [c] bool
        h_prev: torch.Tensor,  # [c, 2048] bf16
        aux_prev: torch.Tensor,  # [c, 5, 2048] bf16
        qsa_k_pools: Dict[
            int, torch.Tensor
        ],  # lid -> KV tensor (ignored if qsa_kv_descs given)
        qsa_v_pools: Dict[
            int, torch.Tensor
        ],  # lid -> KV tensor (ignored if qsa_kv_descs given)
        qsa_sel_slots: Dict[int, torch.Tensor],  # lid -> [c, k_sel] int32
        qsa_sel_cnts: Optional[Dict[int, torch.Tensor]],  # lid -> [c] int32
        gdn_ssm_pools: Dict[int, torch.Tensor],  # lid -> [slots, N_HV, 128, 128]
        gdn_mamba_slots: Optional[
            torch.Tensor
        ],  # [c] int32 (None if direct batch state)
        gdn_bnd_x: Dict[int, torch.Tensor],  # lid -> [c, 3, 2048] bf16
        gdn_bnd_valid: torch.Tensor,  # [c, 3] bool
        qsa_kv_descs: Optional[Dict[int, QSAKVPoolDesc]] = None,
        gdn_k_last: bool = True,
        sampling_mode: str = "greedy",  # "greedy" | "stochastic"
        temps: Optional[torch.Tensor] = None,  # [c] fp32
        top_ks: Optional[torch.Tensor] = None,  # [c] int32
        top_ps: Optional[torch.Tensor] = None,  # [c] fp32
        min_ps: Optional[torch.Tensor] = None,  # [c] fp32
        is_greedy_mask: Optional[torch.Tensor] = None,  # [c] bool
        u_rand: Optional[torch.Tensor] = None,  # [c, 7] fp32
        pass1_topk_override: Optional[int] = None,
        anc_embed: Optional[torch.Tensor] = None,  # [c, 2048] bf16 staged pending-token embed
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Execute full 5-Layer CLSM+QSP Backbone + Pass-1 Fast Top-K + 7-Step Tail Walk.

        Returns `(out_toks [c, 7], cand_ids [c, 7, K], cand_probs [c, 7, K] or None)`.
        100% CUDA-Graph safe (0 host-device syncs, 0 dynamic tensor allocations).
        """
        cfg = self.cfg
        c = anc_tok.shape[0]
        B = cfg.num_proposals  # 7
        H = cfg.hidden_size  # 2048
        eps = cfg.rms_norm_eps
        do_fp8 = self.use_fp8
        ws = self.ensure_workspace(c)
        N_rows = c * B

        n_qh = self._local_q_heads
        n_kvh = self._local_kv_heads
        g_per_kv = self._g_per_kv
        m_grp = self._m_grp
        m_pad = self._m_pad
        n_hv = self._local_v_heads
        n_hk = self._local_k_heads
        q_cols = n_qh * 512
        kv_cols = n_kvh * 512
        k_dim_gdn = n_hk * 128
        v_dim_gdn = n_hv * 128
        wy_kvzab_cols = k_dim_gdn + 2 * v_dim_gdn + 2 * n_hv

        # --- 1. Fused Entry & Pre-Folded 5-Layer Target Context ---
        raw_e_a = anc_embed if anc_embed is not None else F.embedding(anc_tok, self.embed_w)
        aux_cat = ws.aux_norm_cat[:c]
        _aux5_rmsnorm_kernel[(c, 5)](
            aux_prev, valid_prev, self.aux_norm_w5, aux_cat, eps, D=H, num_warps=8
        )
        aux_lat = F.silu(
            linear_fp8_or_bf16(
                aux_cat,
                self.aux_down,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            ).float()
        ).to(torch.bfloat16)
        h_fused = h_prev + F.linear(aux_lat, self.aux_up_w)

        mtp_cat = ws.mtp_cat[:c]
        si_cat = ws.si_cat[:c]
        anc_rms = ws.anc_rms[:c]
        _entry_dual_eh_norm_kernel[(c,)](
            raw_e_a,
            h_fused,
            valid_prev,
            self.mtp_ew,
            self.mtp_hw,
            self.si_ew,
            self.si_hw,
            mtp_cat,
            si_cat,
            anc_rms,
            eps,
            D=H,
            num_warps=8,
        )
        mtp_delta = linear_fp8_or_bf16(
            mtp_cat,
            self.mtp_eh,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )
        si_lat_raw = linear_fp8_or_bf16(
            si_cat,
            self.si_down,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )
        si_lat = F.silu(si_lat_raw.float()).to(torch.bfloat16)
        tail_delta = (
            torch.bmm(si_lat.view(c, 6, 512).transpose(0, 1), self.si_up)
            .transpose(0, 1)
            .contiguous()
        )

        vp_m = valid_prev.view(c, 1).to(torch.bfloat16)
        taps6 = torch.cat(
            (aux_prev * vp_m.unsqueeze(-1), (h_prev * vp_m).unsqueeze(1)), dim=1
        )
        base_ctx = linear_fp8_or_bf16(
            taps6.reshape(c, 6 * H),
            self.ctx_proj,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        )
        res_ctx_5 = torch.matmul(taps6.permute(0, 2, 1), self.probs_5x6_t).permute(
            2, 0, 1
        )
        raw_ctx_5 = (base_ctx.unsqueeze(0) + res_ctx_5).contiguous().view(5 * c, H)
        ctx5_n = ws.ctx5_norm[: 5 * c]
        _rmsnorm_bf16_and_fp8_kernel[(5 * c,)](
            raw_ctx_5,
            self.ctx_norm_w,
            ctx5_n,
            ws.dummy_bf16,
            ws.xq_sc,
            H,
            eps,
            WRITE_BF16=True,
            WRITE_FP8=False,
            D=H,
            num_warps=8,
        )
        all_ctx_deltas = torch.bmm(ctx5_n.view(5, c, H), self.w_ctx_inject_5_t)

        h = ws.h_buf[:c]
        hn = ws.hn_buf[:c]
        _slot_init_assemble_with_ctx0_kernel[(c, B)](
            raw_e_a,
            mtp_delta,
            tail_delta,
            self.si_embed,
            anc_rms,
            valid_prev,
            all_ctx_deltas[0],
            self.layers_pack[0]["in_norm_w"],
            h,
            hn,
            eps,
            D=H,
            num_warps=8,
        )

        # --- 2. Five-Layer Backbone (`QSA` + `CLSM GDN` + `DenseSwiGLU` + `QSP-Bridge`) ---
        split_k = choose_qsa_split_k(c, self._num_sms, n_kvh)
        q_steer: Optional[torch.Tensor] = None
        u_spine: Optional[torch.Tensor] = None
        e_in_last: Optional[torch.Tensor] = None
        hn_conv = ws.hn_conv[:c]
        xq_2048 = (
            ws.xq_fp8.view(-1)[: N_rows * H].view(N_rows, H)
            if do_fp8
            else ws.dummy_bf16
        )
        xq_sc = ws.xq_sc[:N_rows]
        xkv_2048 = (
            ws.xkv_fp8.view(-1)[: N_rows * H].view(N_rows, H)
            if do_fp8
            else ws.dummy_bf16
        )
        xkv_sc = ws.xkv_sc[:N_rows]

        gdn_bnd_proj_cache: Dict[Tuple[int, str], torch.Tensor] = {}
        for lp in self.layers_pack:
            gd = lp["gdn"]
            if gd is not None:
                key_b = (gd["target_lid"], gd["mode"])
                if key_b not in gdn_bnd_proj_cache:
                    bx = gdn_bnd_x[gd["target_lid"]]
                    if gd["mode"] == "readonly":
                        gdn_bnd_proj_cache[key_b] = linear_fp8_or_bf16(
                            bx, gd["w_q"],
                            scratch_fp8=ws.scratch_fp8,
                            scratch_scale=ws.scratch_sc,
                        ).contiguous()
                    else:
                        q_b = linear_fp8_or_bf16(
                            bx, gd["w_q"],
                            scratch_fp8=ws.scratch_fp8,
                            scratch_scale=ws.scratch_sc,
                        )
                        kv_b = linear_fp8_or_bf16(
                            bx, gd["w_kv_only"],
                            scratch_fp8=ws.scratch_fp8,
                            scratch_scale=ws.scratch_sc,
                        )
                        gdn_bnd_proj_cache[key_b] = torch.cat((q_b, kv_b), dim=-1).contiguous()

        for li, lp in enumerate(self.layers_pack):
            res_attn = h
            has_steer = q_steer is not None
            ak = F.linear(hn, lp["attn_conv_proj"])
            _dflash_conv2_prep_steer_quant_fp8_kernel[(c, B)](
                hn,
                ak,
                lp["attn_conv_base"],
                q_steer if has_steer else hn,
                hn_conv,
                xq_2048,
                xq_sc,
                xkv_2048,
                xkv_sc,
                B=B,
                HAS_STEER=has_steer,
                WRITE_FP8=do_fp8,
                D=H,
                num_warps=8,
            )

            # 2A. Zero-Copy Split-K Indirect Paged QSA Flash-GQA
            if not has_steer:
                use_qkv_fp8 = do_fp8 and lp["qsa_w_qkv"].use_fp8
                qkv_all = linear_fp8_or_bf16(
                    hn_conv,
                    lp["qsa_w_qkv"],
                    x_fp8=(xq_2048 if use_qkv_fp8 else None),
                    x_scale=(xq_sc if use_qkv_fp8 else None),
                )
                q_src = qkv_all.view(N_rows, q_cols + kv_cols)
                kv_src = q_src
                kv_col_off = q_cols
            else:
                use_q_fp8 = do_fp8 and lp["qsa_w_q"].use_fp8
                use_kv_fp8 = do_fp8 and lp["qsa_w_kv"].use_fp8
                hq_bf = (hn_conv + q_steer) if not use_q_fp8 else hn_conv
                hkv_bf = (hn_conv + 0.5 * q_steer) if not use_kv_fp8 else hn_conv
                qg_out = linear_fp8_or_bf16(
                    hq_bf,
                    lp["qsa_w_q"],
                    x_fp8=(xq_2048 if use_q_fp8 else None),
                    x_scale=(xq_sc if use_q_fp8 else None),
                )
                kv_out = linear_fp8_or_bf16(
                    hkv_bf,
                    lp["qsa_w_kv"],
                    x_fp8=(xkv_2048 if use_kv_fp8 else None),
                    x_scale=(xkv_sc if use_kv_fp8 else None),
                )
                q_src = qg_out.view(N_rows, q_cols)
                kv_src = kv_out.view(N_rows, kv_cols)
                kv_col_off = 0

            q_grp = ws.q_grp[:c]
            k_blk = ws.k_blk[:c]
            v_blk = ws.v_blk[:c]
            _qsa_qkv_exact_prep_kernel[(N_rows, n_qh + n_kvh)](
                q_src,
                kv_src,
                anc_pos,
                self.rope_inv_freq,
                lp["qsa_q_norm_1p"],
                lp["qsa_q_scale_1p"],
                lp["qsa_k_norm_1p"],
                q_grp,
                k_blk,
                v_blk,
                q_src.stride(0),
                kv_src.stride(0),
                kv_col_off,
                eps,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            tl_id = lp["qsa_lid"]
            if qsa_kv_descs is not None and tl_id in qsa_kv_descs:
                kvd = qsa_kv_descs[tl_id]
            else:
                kvd = QSAKVPoolDesc.from_plain_tensors(
                    qsa_k_pools[tl_id], qsa_v_pools[tl_id]
                )
            s_slots = qsa_sel_slots[tl_id]
            s_cnts = (
                qsa_sel_cnts[tl_id]
                if (qsa_sel_cnts is not None and tl_id in qsa_sel_cnts)
                else ws.ones_cnt[:c]
            )

            o_part = ws.o_part.view(-1)
            lse_part = ws.lse_part.view(-1)
            has_kv_gscale = (kvd.k_global_scale != 1.0) or (kvd.v_global_scale != 1.0)
            _qsa_splitk_indirect_flash_kernel[(c * n_kvh, split_k)](
                q_grp,
                kvd.k_buf,
                kvd.v_buf,
                kvd.k_scale_buf if kvd.k_scale_buf is not None else ws.dummy_u8,
                kvd.v_scale_buf if kvd.v_scale_buf is not None else ws.dummy_u8,
                s_slots,
                s_cnts,
                o_part,
                lse_part,
                kvd.stride_ks,
                kvd.stride_kh,
                kvd.stride_kp,
                kvd.stride_vs,
                kvd.stride_vh,
                kvd.stride_vp,
                kvd.stride_kss,
                kvd.stride_ksh,
                kvd.stride_ksp,
                kvd.stride_vss,
                kvd.stride_vsh,
                kvd.stride_vsp,
                s_slots.stride(0),
                kvd.k_global_scale,
                kvd.v_global_scale,
                K_SEL=s_slots.shape[1],
                SPLIT_K=split_k,
                BLOCK_N=64,
                N_KVH=n_kvh,
                M_GRP=m_grp,
                M_PAD=m_pad,
                IS_HND=kvd.is_hnd,
                IS_HND_SCALE=kvd.is_hnd_scale,
                PAGE_SIZE=max(1, kvd.page_size),
                KV_QUANT_MODE=kvd.kv_quant_mode,
                HAS_KV_GLOBAL_SCALE=has_kv_gscale,
                num_warps=4,
                num_stages=self._qsa_num_stages,
            )

            ao_heads = ws.ao_heads[:c]
            qsa_stats = ws.qsa_stats[:c]
            _qsa_combine_blk7_sink_gate_kernel[(N_rows, n_qh)](
                q_grp,
                k_blk,
                v_blk,
                q_src,
                o_part,
                lse_part,
                lp["qsa_sink"],
                ao_heads,
                qsa_stats,
                q_src.stride(0),
                SPLIT_K=split_k,
                N_QH=n_qh,
                N_KVH=n_kvh,
                G_PER_KV=g_per_kv,
                M_GRP=m_grp,
                num_warps=4,
            )

            ao = linear_fp8_or_bf16(
                ao_heads,
                lp["qsa_o_proj"],
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )

            # 2B. Register-Resident CLSM GDN Reader (`L2: readonly`, `L3, L4: inblock_wy`)
            gd = lp["gdn"]
            if gd is None:
                if self._tp_size > 1:
                    ao = self._tp_all_reduce_inplace(ao)
                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
                )
            else:
                gl = gd["target_lid"]
                qkv_bnd = gdn_bnd_proj_cache[(gl, gd["mode"])]
                ssm_pool = gdn_ssm_pools[gl]
                direct_st = gdn_mamba_slots is None
                mslots = anc_tok if direct_st else gdn_mamba_slots

                if gd["mode"] == "readonly":
                    if not has_steer:
                        use_qz_fp8 = do_fp8 and gd["w_qz"].use_fp8
                        qz = linear_fp8_or_bf16(
                            hn_conv,
                            gd["w_qz"],
                            x_fp8=(xq_2048 if use_qz_fp8 else None),
                            x_scale=(xq_sc if use_qz_fp8 else None),
                        ).view(c, B, k_dim_gdn + v_dim_gdn)
                        q_d = qz
                        z_src = qz.view(N_rows, k_dim_gdn + v_dim_gdn)
                        z_off = k_dim_gdn
                    else:
                        use_gq_fp8 = do_fp8 and gd["w_q"].use_fp8
                        q_d = linear_fp8_or_bf16(
                            (hn_conv + q_steer) if not use_gq_fp8 else hn_conv,
                            gd["w_q"],
                            x_fp8=(xq_2048 if use_gq_fp8 else None),
                            x_scale=(xq_sc if use_gq_fp8 else None),
                        ).view(c, B, k_dim_gdn)
                        z_only = linear_fp8_or_bf16(
                            hn_conv,
                            gd["w_z"],
                            scratch_fp8=ws.scratch_fp8,
                            scratch_scale=ws.scratch_sc,
                        )
                        z_src = z_only.view(N_rows, v_dim_gdn)
                        z_off = 0

                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        q_d,
                        q_d,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dummy_f32"],
                        gd["dummy_f32"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        q_d.stride(1),
                        q_d.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        IS_WY=False,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        z_src,
                        ssm_pool,
                        mslots,
                        valid_prev,
                        gd["norm_w"],
                        ws.gdn_ogated[:N_rows],
                        ssm_pool.stride(0),
                        ssm_pool.stride(1),
                        z_src.stride(0),
                        z_off,
                        eps,
                        IS_WY=False,
                        K_LAST=gdn_k_last,
                        DIRECT_BATCH_STATE=direct_st,
                        N_HV=n_hv,
                        num_warps=4,
                    )
                else:
                    use_gq_fp8 = do_fp8 and gd["w_q"].use_fp8
                    q_in_bf = (
                        ((hn_conv + q_steer) if has_steer else hn_conv)
                        if not use_gq_fp8
                        else hn_conv
                    )
                    q_d = linear_fp8_or_bf16(
                        q_in_bf,
                        gd["w_q"],
                        x_fp8=(xq_2048 if use_gq_fp8 else None),
                        x_scale=(xq_sc if use_gq_fp8 else None),
                    ).view(c, B, k_dim_gdn)
                    kvzab = linear_fp8_or_bf16(
                        hn_conv,
                        gd["w_kvzab"],
                        scratch_fp8=ws.scratch_fp8,
                        scratch_scale=ws.scratch_sc,
                    ).view(c, B, wy_kvzab_cols)
                    _gdn_conv4_silu_l2norm_prep_kernel[(c, n_hv)](
                        q_d,
                        kvzab,
                        qkv_bnd,
                        gdn_bnd_valid,
                        gd["conv_w"],
                        gd["dt_bias"],
                        gd["A_log"],
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        q_d.stride(1),
                        kvzab.stride(1),
                        qkv_bnd.stride(1),
                        0,
                        IS_WY=True,
                        N_HV=n_hv,
                        N_HK=n_hk,
                        num_warps=4,
                    )
                    kvzab_2d = kvzab.view(N_rows, wy_kvzab_cols)
                    _gdn_state_wy7_gated_norm_kernel[(c, n_hv)](
                        ws.gdn_q[:c],
                        ws.gdn_k[:c],
                        ws.gdn_v[:c],
                        ws.gdn_g[:c],
                        ws.gdn_beta[:c],
                        kvzab_2d,
                        ssm_pool,
                        mslots,
                        valid_prev,
                        gd["norm_w"],
                        ws.gdn_ogated[:N_rows],
                        ssm_pool.stride(0),
                        ssm_pool.stride(1),
                        kvzab_2d.stride(0),
                        k_dim_gdn + v_dim_gdn,
                        eps,
                        IS_WY=True,
                        K_LAST=gdn_k_last,
                        DIRECT_BATCH_STATE=direct_st,
                        N_HV=n_hv,
                        num_warps=4,
                    )

                go = linear_fp8_or_bf16(
                    ws.gdn_ogated[:N_rows],
                    gd["out_proj"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                s_lat_part = F.linear(
                    qsa_stats.view(N_rows, 2 * n_qh), gd["gate_s_down_w"]
                )
                if self._tp_size > 1:
                    s_dim = s_lat_part.shape[1]
                    comm_cols = 2 * H + s_dim
                    comm = ws.tp_comm_f32.view(-1)[: N_rows * comm_cols].view(
                        N_rows, comm_cols
                    )
                    comm[:, :H].copy_(ao.view(N_rows, H))
                    comm[:, H : 2 * H].copy_(go)
                    comm[:, 2 * H : comm_cols].copy_(s_lat_part)
                    comm = self._tp_all_reduce_inplace(comm)
                    ao = comm[:, :H].to(torch.bfloat16).view(c, B, H)
                    go = comm[:, H : 2 * H].to(torch.bfloat16)
                    s_lat_full = comm[:, 2 * H : comm_cols] + gd["gate_s_down_b"]
                else:
                    s_lat_full = s_lat_part + gd["gate_s_down_b"]

                ao = ao + F.linear(
                    F.silu(F.linear(ao, lp["qsa_oadapt_down"])), lp["qsa_oadapt_up"]
                )
                lat_g = F.silu(
                    F.linear(hn_conv.view(N_rows, H), gd["gate_h_down_w"]).float()
                    + s_lat_full
                ).to(torch.bfloat16)
                dyn_g = F.linear(lat_g, gd["gate_up_w"])
                _clsm_gate_apply_add_kernel[(N_rows,)](
                    ao.view(N_rows, H),
                    go,
                    dyn_g,
                    gd["gate_base_scale"],
                    D=H,
                    num_warps=8,
                )

            # 2C. Fused Attn-Conv Finish + Residual + Post-Attn RMSNorm -> MLP Conv + DenseSwiGLU
            _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                ao,
                ak,
                lp["attn_conv_base"],
                res_attn,
                res_attn,
                lp["post_norm_w"],
                h,
                hn,
                eps,
                B=B,
                HAS_EXTRA=False,
                DO_NORM=True,
                D=H,
                num_warps=8,
            )
            res_mlp = h
            mk = F.linear(hn, lp["mlp_conv_proj"])
            _dflash_conv2_prep_steer_quant_fp8_kernel[(c, B)](
                hn,
                mk,
                lp["mlp_conv_base"],
                hn,
                hn_conv,
                xq_2048,
                xq_sc,
                xkv_2048,
                xkv_sc,
                B=B,
                HAS_STEER=False,
                WRITE_FP8=do_fp8,
                D=H,
                num_warps=8,
            )
            gu_mlp = linear_fp8_or_bf16(
                hn_conv,
                lp["mlp_w_gu"],
                x_fp8=(xq_2048 if do_fp8 else None),
                x_scale=(xq_sc if do_fp8 else None),
            )
            D_FF = cfg.dense_intermediate_size
            mlp_act_fp8 = (
                ws.xq_fp8.view(-1)[: N_rows * D_FF].view(N_rows, D_FF)
                if do_fp8
                else ws.dummy_bf16
            )
            mlp_act_bf = ws.mlp_act_bf[:N_rows] if not do_fp8 else hn_conv
            _swiglu_bf16_or_fp8_kernel[(N_rows,)](
                gu_mlp,
                mlp_act_bf,
                mlp_act_fp8,
                xq_sc,
                WRITE_FP8=do_fp8,
                D_FF=D_FF,
                BLOCK_FF=2048,
                num_warps=8,
            )
            mo = linear_fp8_or_bf16(
                mlp_act_bf if not do_fp8 else None,
                lp["mlp_down"],
                x_fp8=(mlp_act_fp8 if do_fp8 else None),
                x_scale=(xq_sc if do_fp8 else None),
            ).view(c, B, H)

            is_last_layer = li == (cfg.num_hidden_layers - 1)
            has_bridge_hop = cfg.enable_qsp_bridge and (not is_last_layer)
            if has_bridge_hop:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=False,
                    DO_NORM=False,
                    D=H,
                    num_warps=8,
                )
            elif not is_last_layer:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    all_ctx_deltas[li + 1],
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=True,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )
            else:
                _dflash_conv2_finish_add_rmsnorm_kernel[(c, B)](
                    mo,
                    mk,
                    lp["mlp_conv_base"],
                    res_mlp,
                    res_mlp,
                    self.final_norm_w,
                    h,
                    hn,
                    eps,
                    B=B,
                    HAS_EXTRA=False,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )

            # 2D. Inter-Layer QSP-Bridge Hop (`L0->L1 .. L3->L4`)
            if has_bridge_hop:
                hv = self.qsp_hops[li]
                S_snd = B - 1
                N_snd = c * S_snd
                hq_n = ws.qsp_hq_n[:N_snd]
                snd_fp8 = (
                    ws.xq_fp8.view(-1)[: N_snd * H].view(N_snd, H)
                    if do_fp8
                    else ws.dummy_bf16
                )
                snd_sc = ws.xq_sc[:N_snd]
                _rmsnorm_bf16_and_fp8_kernel[(N_snd,)](
                    h,
                    hv["read_norm_w"],
                    hq_n,
                    snd_fp8,
                    snd_sc,
                    H,
                    eps,
                    WRITE_BF16=True,
                    WRITE_FP8=do_fp8,
                    D=H,
                    B_SRC=B,
                    B_DST=S_snd,
                    num_warps=8,
                )
                gd_qsp = linear_fp8_or_bf16(
                    hq_n,
                    hv["w_read_gd"],
                    x_fp8=(snd_fp8 if do_fp8 else None),
                    x_scale=(snd_sc if do_fp8 else None),
                )
                v_act = ws.qsp_vact[:N_snd]
                _swiglu_bf16_or_fp8_kernel[(N_snd,)](
                    gd_qsp,
                    v_act,
                    ws.dummy_bf16,
                    snd_sc,
                    WRITE_FP8=False,
                    D_FF=cfg.qsp_translator_rank,
                    BLOCK_FF=512,
                    num_warps=4,
                )
                h_q = hq_n + F.linear(v_act, hv["read_up_w"])

                logits_core = linear_fp8_or_bf16(
                    h_q,
                    self.lm_core_pack,
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                K_dyn = cfg.qsp_top_clusters * cfg.qsp_cluster_cap
                c_logits = linear_fp8_or_bf16(
                    h_q,
                    hv["router_w"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                top_c = c_logits.topk(cfg.qsp_top_clusters, dim=-1).indices
                dyn_ids = self.cluster_token_ids[top_c].contiguous().view(N_snd, K_dyn)
                dyn_nov = self.cluster_is_novel[top_c].contiguous().view(N_snd, K_dyn)

                logits_dyn = ws.qsp_logits_dyn[:N_snd, :K_dyn]
                _dyn_sc = self._candidate_scores(h_q.to(torch.bfloat16), dyn_ids, mask=dyn_nov)
                logits_dyn.copy_(_dyn_sc)

                p_core = ws.qsp_p_core[:N_snd]
                p_dyn = ws.qsp_p_dyn[:N_snd, :K_dyn]
                _qsp_core_dyn_softmax_kernel[(N_snd,)](
                    logits_core,
                    logits_dyn,
                    p_core,
                    p_dyn,
                    hv["beta"],
                    K_CORE=cfg.qsp_core_k,
                    K_DYN=K_dyn,
                    HAS_DYN=True,
                    BLOCK=1024,
                    num_warps=8,
                )
                e_pred = torch.matmul(p_core, self.emb_core_bf)
                _weighted_gather_acc_2d_kernel[(N_snd, H // 256)](
                    p_dyn,
                    self.embed_w.data_ptr(),
                    dyn_ids,
                    e_pred,
                    cfg.vocab_size,
                    K_dyn,
                    D=H,
                    BLOCK_K=64,
                    BLOCK_D=256,
                    num_warps=8,
                )

                e_in_7 = torch.cat(
                    (raw_e_a.unsqueeze(1), e_pred.view(c, S_snd, H)), dim=1
                )
                e_in_last = e_in_7

                en_7 = ws.qsp_en7[:c]
                hn_7 = ws.qsp_hn7[:c]
                _rmsnorm_bf16_and_fp8_kernel[(N_rows,)](
                    e_in_7,
                    hv["emb_norm_w"],
                    en_7,
                    xq_2048,
                    xq_sc,
                    H,
                    eps,
                    WRITE_BF16=(not do_fp8),
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                en_all = linear_fp8_or_bf16(
                    en_7 if not do_fp8 else None,
                    hv["w_en_all"],
                    x_fp8=(xq_2048 if do_fp8 else None),
                    x_scale=(xq_sc if do_fp8 else None),
                ).view(c, B, -1)

                _rmsnorm_bf16_and_fp8_kernel[(N_rows,)](
                    h,
                    hv["state_norm_w"],
                    hn_7,
                    xq_2048,
                    xq_sc,
                    H,
                    eps,
                    WRITE_BF16=(not do_fp8),
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                hn_all = linear_fp8_or_bf16(
                    hn_7 if not do_fp8 else None,
                    hv["w_hn_all"],
                    x_fp8=(xq_2048 if do_fp8 else None),
                    x_scale=(xq_sc if do_fp8 else None),
                ).view(c, B, 1536)

                u_buf = ws.qsp_u[:c]
                u_mod = ws.qsp_umod[:c]
                steer_in = ws.qsp_steer_in[:c]
                _qsp_spine7_fused_kernel[(c,)](
                    hn_all,
                    en_all,
                    u_buf,
                    u_buf,
                    self.qsp_alibi,
                    hv["gate_bias"],
                    hv["rec_bias"],
                    u_mod,
                    steer_in,
                    en_all.stride(1),
                    HAS_UPREV=(li > 0),
                    HAS_STEER=True,
                    num_warps=4,
                )
                u_spine = u_buf

                wproj_out = linear_fp8_or_bf16(
                    u_mod,
                    hv["write_proj"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                _qsp_rms_writeback_ctx_rmsnorm_kernel[(c, B)](
                    h,
                    wproj_out,
                    all_ctx_deltas[li + 1],
                    valid_prev,
                    self.layers_pack[li + 1]["in_norm_w"],
                    h,
                    hn,
                    hv["write_scale"],
                    eps,
                    B=B,
                    HAS_CTX_NEXT=True,
                    DO_NORM=True,
                    D=H,
                    num_warps=8,
                )

                q_steer = linear_fp8_or_bf16(
                    steer_in,
                    hv["steer_out"],
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                ).view(c, B, H)

        h_raw = hn

        # --- 3. Pass-1 Fast LM-Head + 2-Stage Triton Top-K Candidate Shortlist ---
        K_cand = (
            int(pass1_topk_override) if pass1_topk_override is not None else ws.k_cand
        )
        p1_logits = linear_fp8_or_bf16(
            h_raw,
            self.lm_head_pack,
            scratch_fp8=ws.scratch_fp8,
            scratch_scale=ws.scratch_sc,
        ).view(N_rows, cfg.vocab_size)
        self.last_p1_logits = p1_logits
        p1_cand_ids = triton_fast_vocab_topk(
            p1_logits, K_cand, ws.stage1_vals, ws.stage1_ids, num_proposals=B
        )

        is_stoch = sampling_mode == "stochastic"
        cand_ids_view = ws.cand_ids_out.view(-1)[: c * B * K_cand].view(c, B, K_cand)
        cand_probs_view = ws.cand_probs_out.view(-1)[: c * B * K_cand].view(
            c, B, K_cand
        )
        if is_stoch:
            cand_ids_view.copy_(p1_cand_ids.transpose(0, 1))

        # --- 4. L2-Resident `CausalTailCorrector` 7-Step Walk ---
        cur_tok = ws.cur_tok[:c]
        cur_tok.copy_(anc_tok)
        out_toks = ws.out_toks[:c]
        cat_bf = ws.tail_cat_bf16[:c]
        cat_fp8 = ws.tail_cat_fp8[:c] if do_fp8 else ws.dummy_bf16
        cat_sc = ws.tail_cat_sc[:c]
        ew_max = ws.tail_ew_max[:c]
        innov_b = ws.tail_innov[:c]
        sw_bf = ws.tail_swiglu_bf16[:c]
        sw_fp8 = ws.tail_swiglu_fp8[:c] if do_fp8 else ws.dummy_bf16
        sw_sc = ws.tail_swiglu_sc[:c]
        m_buf = ws.tail_m[:c]
        mn_bf = ws.tail_mn_bf16[:c]
        mn_fp8 = ws.tail_mn_fp8[:c] if do_fp8 else ws.dummy_bf16
        mn_sc = ws.tail_mn_sc[:c]
        ao_t = ws.tail_ao[:c]
        k_t = ws.tail_k[:c]
        v_t = ws.tail_v[:c]
        n_tiles = (K_cand + 15) // 16
        pad_tiles = triton.next_power_of_2(max(n_tiles, 16))
        cand_sc = ws.cand_scores.view(-1)[: c * K_cand].view(c, K_cand)
        tmax_v = ws.tmax_val.view(-1)[: c * n_tiles].view(c, n_tiles)
        tmax_i = ws.tmax_tok.view(-1)[: c * n_tiles].view(c, n_tiles)

        use_innov = (u_spine is not None) and (e_in_last is not None)
        min_ps_eff = min_ps if min_ps is not None else ws.zeros_min_p[:c]
        if not hasattr(self, '_step_conf_buf') or self._step_conf_buf.shape[0] < c:
            self._step_conf_buf = torch.zeros((max(8, c), B), dtype=torch.float32, device=self.device)
        conf_out = self._step_conf_buf[:c]

        for s in range(B):
            hs_slice = h_raw[:, s, :]
            w_row_cur = self._head_rows_orig(cur_tok).to(torch.bfloat16).contiguous()
            if not use_innov:
                _tail_noinnov_norm_cat_fp8_kernel[(c,)](
                    cur_tok,
                    hs_slice,
                    self.embed_w.data_ptr(),
                    w_row_cur,
                    self.tail_hn_w,
                    self.tail_en_w,
                    self.tail_ln_w,
                    cat_bf,
                    cat_fp8,
                    cat_sc,
                    cfg.vocab_size,
                    hs_slice.stride(0),
                    eps,
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                h_base_s = hs_slice
            else:
                eh_slice = e_in_last[:, s, :]
                u_slice = u_spine[:, s, :]
                _tail_innov_prep_kernel[(c,)](
                    cur_tok,
                    eh_slice,
                    u_slice,
                    self.embed_w.data_ptr(),
                    w_row_cur,
                    self.tail_en_w,
                    self.tail_ln_w,
                    self.innov_norm_w,
                    self.spine_norm_w,
                    cat_bf,
                    ew_max,
                    innov_b,
                    cfg.vocab_size,
                    eh_slice.stride(0),
                    u_slice.stride(0),
                    eps,
                    D=H,
                    DS=cfg.qsp_spine_dim,
                    num_warps=8,
                )
                in_lat = F.silu(
                    linear_fp8_or_bf16(
                        innov_b,
                        self.innov_down,
                        scratch_fp8=ws.scratch_fp8,
                        scratch_scale=ws.scratch_sc,
                    ).float()
                ).to(torch.bfloat16)
                in_delta = linear_fp8_or_bf16(
                    in_lat,
                    self.innov_up,
                    scratch_fp8=ws.scratch_fp8,
                    scratch_scale=ws.scratch_sc,
                )
                _tail_innov_finish_cat_fp8_kernel[(c,)](
                    hs_slice,
                    in_delta,
                    self.tail_hn_w,
                    cat_bf,
                    ew_max,
                    m_buf,
                    cat_fp8,
                    cat_sc,
                    hs_slice.stride(0),
                    eps,
                    WRITE_FP8=do_fp8,
                    D=H,
                    num_warps=8,
                )
                h_base_s = m_buf

            gu_t = linear_fp8_or_bf16(
                cat_bf if not do_fp8 else None,
                self.tail_w_gu,
                x_fp8=(cat_fp8 if do_fp8 else None),
                x_scale=(cat_sc if do_fp8 else None),
            )
            _swiglu_bf16_or_fp8_kernel[(c,)](
                gu_t,
                sw_bf,
                sw_fp8,
                sw_sc,
                WRITE_FP8=do_fp8,
                D_FF=cfg.tail_intermediate_size,
                BLOCK_FF=2048,
                num_warps=8,
            )
            sw_delta = linear_fp8_or_bf16(
                sw_bf if not do_fp8 else None,
                self.tail_down,
                x_fp8=(sw_fp8 if do_fp8 else None),
                x_scale=(sw_sc if do_fp8 else None),
            )

            _add_and_rmsnorm_fp8_kernel[(c,)](
                h_base_s,
                sw_delta,
                self.tail_pfx_norm_w,
                m_buf,
                mn_bf,
                mn_fp8,
                mn_sc,
                h_base_s.stride(0),
                sw_delta.stride(0),
                eps,
                WRITE_FP8=do_fp8,
                D=H,
                num_warps=8,
            )
            qkv_t = linear_fp8_or_bf16(
                mn_bf if not do_fp8 else None,
                self.tail_w_qkv,
                x_fp8=(mn_fp8 if do_fp8 else None),
                x_scale=(mn_sc if do_fp8 else None),
            )
            _pfx7_kv_store_and_attn_kernel[(c, cfg.tail_num_heads)](
                qkv_t,
                k_t,
                v_t,
                self.tail_alibi,
                ao_t,
                STEP_S=s,
                NH=cfg.tail_num_heads,
                B_MAX=B,
                HD=H // cfg.tail_num_heads,
                num_warps=4,
            )
            pfx_delta = linear_fp8_or_bf16(
                ao_t,
                self.tail_pfx_o,
                scratch_fp8=ws.scratch_fp8,
                scratch_scale=ws.scratch_sc,
            )

            c_ids_s = p1_cand_ids[s]
            xb = (m_buf + pfx_delta).to(torch.bfloat16).contiguous()
            sc = self._candidate_scores(xb, c_ids_s).contiguous()
            cand_sc.copy_(sc)
            if not is_stoch:
                best = sc.argmax(dim=-1)
                tok = c_ids_s.gather(1, best[:, None]).squeeze(1).to(torch.int64)
                cur_tok.copy_(tok)
                out_toks[:, s].copy_(tok)
                conf_out[:, s].copy_(torch.softmax(sc.float(), dim=-1).max(dim=-1).values)
            else:
                _cand_topk_topp_sample_kernel[(c,)](
                    cand_sc,
                    c_ids_s,
                    temps,
                    top_ks,
                    top_ps,
                    min_ps_eff,
                    is_greedy_mask,
                    u_rand,
                    cand_probs_view,
                    cur_tok,
                    out_toks,
                    s,
                    B_MAX=B,
                    K_CAND=K_cand,
                    num_warps=8,
                )
                conf_out[:, s].copy_(cand_probs_view[:, s, :].max(dim=-1).values)
        self.last_step_conf = conf_out

        if is_stoch:
            return out_toks, cand_ids_view, cand_probs_view
        return out_toks, p1_cand_ids, None



EntryClass = [Qwen4DSpine2DraftModel]
