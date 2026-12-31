"""Native gfx1201 Nemotron-Cascade-3-30B-A3B decode engine (single-graph, FP32 activations)."""
from __future__ import annotations
import os, json, time, math, gc
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from welq.io.checkpoint import load_struct_safetensors
from welq.models.nemotron_h import (NemotronConfig, HIDDEN, MAMBA_DIM, SHARED_INTER, MOE_INTER,
                                    VOCAB, N_EXPERTS, DT_ROWS)
from welq.codebooks.col256 import make_emit, emit_to_half2_u32, build_lut
from welq.quant.col128_quant import deterministic_signs
from welq.quant.nemotron_packed import pack_int5_rows, unpack_int5_rows
from welq.kernels.nemotron_decode import get_nemotron_ext

ROOT = Path(__file__).resolve().parents[2]


class _NemOffloadReplay:
    def __init__(self, eng):
        self.eng = eng

    def replay(self):
        self.eng._ops()


class NemotronEngine:
    def __init__(self, ckpt_dir, max_ctx=8192, build_dir=None, kernel_build_dir=None,
                 verbose=False, kv_dtype='fp32', offload='none', vram_budget_gb=None,
                 ram_budget_gb=None, offload_cpu_threads=0, prefill_head_alias=False,
                 engram_direct_io=False, offload_experts=None, offload_admit_margin=0.0,
                 offload_policy=None, lookup=None, spec_mode=None):
        self.ckpt = Path(ckpt_dir)
        self.wcfg = json.load(open(self.ckpt / 'welq_config.json'))
        _h2d = self.wcfg.get('hadamard2d') or {}
        self._h2d_spine = dict(blk=int((_h2d.get('spine') or {}).get('blk', 128)),
                               blk_out=int((_h2d.get('spine') or {}).get('blk_out', 128)))
        self._h2d_up = dict(blk=int((_h2d.get('expert_up') or {}).get('blk', 128)),
                            blk_out=int((_h2d.get('expert_up') or {}).get('blk_out', 128)))
        self._h2d_down = dict(blk=int((_h2d.get('expert_down') or {}).get('blk', 128)),
                              blk_out=int((_h2d.get('expert_down') or {}).get('blk_out', 128)))
        self._h2d_head = dict(blk=int((_h2d.get('lm_head') or {}).get('blk', 128)),
                              blk_out=int((_h2d.get('lm_head') or {}).get('blk_out', 128)))
        self.cfg = NemotronConfig.from_json(self.ckpt / 'welq_config.json') if False else NemotronConfig(**{})
        dcfg = self.wcfg['config']
        self.cfg = NemotronConfig.from_json(self.ckpt / 'welq_config.json') if False else None
        from welq.models.nemotron_h import NemotronConfig as NC
        import tempfile
        # build config from embedded dict
        self.cfg = NC(n_layers=dcfg['num_hidden_layers'], hidden_size=dcfg['hidden_size'],
                      moe_intermediate_size=dcfg['moe_intermediate_size'],
                      moe_shared_expert_intermediate_size=dcfg['moe_shared_expert_intermediate_size'],
                      vocab_size=dcfg['vocab_size'], n_routed_experts=dcfg['n_routed_experts'],
                      num_experts_per_tok=dcfg['num_experts_per_tok'],
                      routed_scaling_factor=dcfg['routed_scaling_factor'],
                      norm_topk_prob=dcfg['norm_topk_prob'], n_group=dcfg['n_group'], topk_group=dcfg['topk_group'],
                      mamba_num_heads=dcfg['mamba_num_heads'], mamba_head_dim=dcfg['mamba_head_dim'],
                      ssm_state_size=dcfg['ssm_state_size'], n_groups=dcfg['n_groups'], conv_kernel=dcfg['conv_kernel'],
                      chunk_size=dcfg['chunk_size'], mamba_hidden_act=dcfg['mamba_hidden_act'],
                      mlp_hidden_act=dcfg['mlp_hidden_act'], num_attention_heads=dcfg['num_attention_heads'],
                      num_key_value_heads=dcfg['num_key_value_heads'], head_dim=dcfg['head_dim'],
                      rope_theta=dcfg.get('rope_theta',10000.0), max_position_embeddings=dcfg.get('max_position_embeddings',1048576),
                      rms_norm_eps=dcfg.get('layer_norm_epsilon',1e-5), layer_norm_epsilon=dcfg.get('layer_norm_epsilon',1e-5),
                      pattern=dcfg['hybrid_override_pattern'],
                      layer_types=['mamba' if c=='M' else 'moe' if c=='E' else 'attention' for c in dcfg['hybrid_override_pattern']],
                      time_step_limit=tuple(dcfg.get('time_step_limit',(0.0,math.inf))))
        self.dev = torch.device('cuda:0')
        self.max_ctx = int(max_ctx)
        self.verbose = verbose
        self.kv_dtype = str(kv_dtype)
        assert self.kv_dtype in ('fp32', 'int4')
        self.ext = get_nemotron_ext(kernel_build_dir)
        self.build_dir = build_dir or str(ROOT / 'exp_opt/exp_opt139/work/extbuild_viterbi139')
        t0 = time.time()
        # non-layer
        nl = load_struct_safetensors(self.ckpt / 'non_layer.safetensors')
        self.embed_u16 = nl['embed_tokens'].to(self.dev, dtype=torch.bfloat16).contiguous().view(torch.uint16)
        self.final_norm = nl['final_norm'].to(self.dev, dtype=torch.float32).contiguous()
        del nl
        lm_meta = self.wcfg.get('lm_head', {})
        self.lm_format = str(lm_meta.get('format', 'int5_row_symmetric'))
        lm_file = lm_meta.get('file', 'lm_head_int5.safetensors')
        lm = load_struct_safetensors(self.ckpt / lm_file)
        if self.lm_format == 'col128_trellis':
            self.lm_packed = lm['packed'].to(self.dev, dtype=torch.uint16).contiguous()
            self.lm_su_u16 = lm['su'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
            self.lm_sv_u16 = lm['sv'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
            self.lm_delta = float(lm['Delta'].float().reshape(-1)[0].item())
            self.lm_k = int(lm_meta['k']); self.lm_L = int(lm_meta.get('L', 8))
            assert (self.lm_k, self.lm_L) in ((6, 8), (8, 8)), (self.lm_k, self.lm_L)
            self.lm_ntr = VOCAB // 128; self.lm_ncg = HIDDEN // 8
            self.lm_part = torch.zeros(VOCAB, dtype=torch.float32, device=self.dev)
            self.din_lm = deterministic_signs(HIDDEN, 42, self.dev)
            self.dout_lm = deterministic_signs(VOCAB, 42, self.dev)
            self.lm_idx = torch.zeros(6, dtype=torch.int32, device=self.dev)
            self.lm_has_res = ('signs' in lm)
            if self.lm_has_res:
                self.lm_signs = lm['signs'].to(self.dev, dtype=torch.uint8).contiguous()
                self.lm_rscale = lm['rscale'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                self.lm_res_cols = int(lm_meta.get('residual_cols', 2672))
            else:
                self.lm_signs = None; self.lm_rscale = None; self.lm_res_cols = 0
            self.lm_payload = None; self.lm_scales_u16 = None
        else:
            self.lm_payload = lm['payload'].to(self.dev, dtype=torch.uint8).contiguous()
            self.lm_scales_u16 = lm['scales'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
            assert self.lm_format in ('int5_row_symmetric', 'int6_row_symmetric'), self.lm_format
        del lm
        # combined pair tables: 14-bit (2.0/2.5/3.0 share Wbits=14), 15-bit (3.5), 16-bit (4.0)
        e4, _ = make_emit(4, 10, 1024)
        e5, _ = make_emit(5, 9, 1024)
        e6, _ = make_emit(6, 8, 1024)
        tab14 = emit_to_half2_u32(e6)
        assert np.array_equal(tab14, emit_to_half2_u32(e5))
        assert np.array_equal(tab14, emit_to_half2_u32(e4))
        tabs = [tab14] + [emit_to_half2_u32(make_emit(k, 8, 1024)[0]) for k in (7, 8)]
        assert [len(t) for t in tabs] == [16384, 32768, 65536]
        self.tab = torch.from_numpy(np.ascontiguousarray(np.concatenate(tabs))).to(self.dev)
        self.tab16 = self.tab[49152:49152 + 65536].contiguous()
        self.lut = torch.from_numpy(np.ascontiguousarray(build_lut(1024).view(np.uint16).copy())).to(self.dev).contiguous()
        # deterministic signs
        self.din_up = deterministic_signs(HIDDEN, 42, self.dev)
        self.dout_up = deterministic_signs(1920, 42, self.dev)
        self.din_down = deterministic_signs(1920, 42, self.dev)
        self.dout_down = deterministic_signs(HIDDEN, 42, self.dev)
        # exp151 mixed spine / Col128 shared-expert deterministic signs
        self.din_shared = deterministic_signs(SHARED_INTER, 42, self.dev)
        self.din_4096 = deterministic_signs(4096, 42, self.dev)
        self.idx0 = torch.zeros(6, dtype=torch.int32, device=self.dev)
        self.xrot_spine = torch.zeros(6 * 4096, dtype=torch.float32, device=self.dev)
        self.part_spine = torch.zeros(64 * 10240, dtype=torch.float32, device=self.dev)
        # ---- exp143 offload config / prescan ----
        from welq.engine.offload.config import OffloadConfig
        self._offload_cfg = OffloadConfig(
            mode=str(offload or 'none').lower(), vram_budget_gb=vram_budget_gb,
            ram_budget_gb=ram_budget_gb, cpu_threads=int(offload_cpu_threads or 0),
            prefill_head_alias=bool(prefill_head_alias),
            engram_direct_io=bool(engram_direct_io),
            experts_path=offload_experts, admit_margin=float(offload_admit_margin or 0.0),
            policy=offload_policy)
        req_mode = self._offload_cfg.mode
        offload_active = req_mode not in ('none', '')
        offload_mode = req_mode
        if req_mode == 'auto':
            budget = self._offload_cfg.budget_bytes
            if budget is None:
                offload_active = False
            else:
                est = 0
                try:
                    cm = json.load(open(self.ckpt / 'checkpoint_meta.json'))
                    est = int(cm.get('text_layers_bytes', cm.get('total_ceiling', 0)))
                except Exception:
                    est = 0
                if est <= 0:
                    est = int(self.wcfg.get('allocation', {}).get('total_ceiling', 13.0 * 2**30))
                if est + 512 * 1024 * 1024 <= budget:
                    offload_active = False
                else:
                    offload_mode = 'hybrid'
        self._offload_active = bool(offload_active)
        self._offload_mode = offload_mode if offload_active else 'none'
        self._offload_scan = None; self._offload_store = None
        self._nem_up_offs = []; self._nem_dn_offs = []; self._offload_li = 0
        self.offload = None
        self._in_prefill = False
        if self._offload_active:
            from welq.engine.offload.nemotron_runtime import prescan_nemotron, NemotronOffloadStore
            self._offload_scan = prescan_nemotron(self.wcfg)
            self._offload_store = NemotronOffloadStore(
                self._offload_cfg, self._offload_mode, self._offload_scan['layout'],
                log=(lambda x: print(x, flush=True)) if verbose else None)
            self._offload_scan['len_moe'] = len(self._offload_scan['moe_Ls'])
        self.layers = []
        self.attn_layers = []
        self.mamba_layers = []
        for L in range(self.cfg.n_layers):
            ld = load_struct_safetensors(self.ckpt / f'layer_{L:02d}.safetensors')
            typ = self.cfg.layer_types[L]
            d = {'type': typ}
            fixed = ld['fixed']; sp8 = ld.get('int8', {}); sp6 = ld.get('int6', {}); spc = ld.get('welq_spine', {})
            spine_i6 = bool(sp6) and not sp8 and not spc
            d['spine_int6'] = spine_i6
            d['spine_fmt'] = {}
            def _load_spine(name):
                if name in sp8:
                    ent = sp8[name]
                    d[name + '_q'] = ent['q'].to(self.dev, dtype=torch.int8).contiguous()
                    d[name + '_s'] = ent['scale'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                    d['spine_fmt'][name] = 'int8'
                elif name in sp6:
                    ent = sp6[name]
                    d[name + '_q'] = ent['payload'].to(self.dev, dtype=torch.uint8).contiguous()
                    d[name + '_s'] = ent['scale'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                    d['spine_fmt'][name] = 'int6'
                elif name in spc:
                    ent = spc[name]
                    pk = ent['packed'].to(self.dev, dtype=torch.uint16).contiguous()
                    M = int(pk.shape[0]) * 128; N = int(pk.shape[1]) * 8
                    d[name + '_pk'] = pk
                    d[name + '_su'] = ent['su'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                    d[name + '_sv'] = ent['sv'].to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                    d[name + '_delta'] = float(ent['Delta'].float().reshape(-1)[0].item())
                    d[name + '_M'] = M; d[name + '_N'] = N
                    d[name + '_k'] = int(ent['k']); d[name + '_k2'] = int(ent.get('k_alt', 0) or 0)
                    d[name + '_dout'] = deterministic_signs(M, 42, self.dev)
                    d[name + '_din'] = deterministic_signs(N, 42, self.dev)
                    d[name + '_blk'] = int(ent.get('blk', self._h2d_spine['blk']))
                    d[name + '_blk_out'] = int(ent.get('blk_out', self._h2d_spine['blk_out']))
                    d['spine_fmt'][name] = 'col128'
                else:
                    raise KeyError((L, name))
            d['norm'] = fixed['norm'].to(self.dev, dtype=torch.float32).contiguous()
            if typ == 'mamba':
                _load_spine('in_proj_q')
                d['in_proj_dt'] = fixed['in_proj_dt'].to(self.dev, dtype=torch.bfloat16).contiguous().view(torch.uint16)
                d['conv_w'] = fixed['conv1d_w'].to(self.dev, dtype=torch.float32).reshape(6144, 4).contiguous()
                d['conv_b'] = fixed['conv1d_b'].to(self.dev, dtype=torch.float32).contiguous()
                d['dt_bias'] = fixed['dt_bias'].to(self.dev, dtype=torch.float32).contiguous()
                d['A_log'] = fixed['A_log'].to(self.dev, dtype=torch.float32).contiguous()
                d['D'] = fixed['D'].to(self.dev, dtype=torch.float32).contiguous()
                d['mixer_norm'] = fixed['mixer_norm'].to(self.dev, dtype=torch.float32).contiguous()
                _load_spine('out_proj')
                d['conv_state'] = torch.zeros(6144, 4, dtype=torch.float32, device=self.dev)
                d['ssm_state'] = torch.zeros(64, 64, 128, dtype=torch.float32, device=self.dev)
                self.mamba_layers.append(d)
            elif typ == 'attention':
                for k in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                    _load_spine(k)
                if self.kv_dtype == 'int4':
                    d['kc'] = torch.zeros(2, self.max_ctx, 64, dtype=torch.uint8, device=self.dev)
                    d['vc'] = torch.zeros(2, self.max_ctx, 64, dtype=torch.uint8, device=self.dev)
                    d['ks'] = torch.zeros(2, self.max_ctx, dtype=torch.float32, device=self.dev)
                    d['vs'] = torch.zeros(2, self.max_ctx, dtype=torch.float32, device=self.dev)
                else:
                    d['kc'] = torch.zeros(2, self.max_ctx, 128, dtype=torch.float32, device=self.dev)
                    d['vc'] = torch.zeros(2, self.max_ctx, 128, dtype=torch.float32, device=self.dev)
                self.attn_layers.append(d)
            elif typ == 'moe':
                moe_li_cur = self._offload_li
                if self._offload_active:
                    self._offload_li += 1
                local_cpu = {}
                d['gate_w'] = fixed['gate_w'].to(self.dev, dtype=torch.float32).contiguous()
                d['gate_w_u16'] = fixed['gate_w'].to(self.dev, dtype=torch.bfloat16).contiguous().view(torch.uint16)
                d['gate_b'] = fixed['gate_b'].to(self.dev, dtype=torch.float32).contiguous()
                for nm in ('shared_up', 'shared_down'):
                    _load_spine(nm)
                em = self.wcfg['expert_meta'][str(L)]
                for direction, M, N, outkey in (('up', 1920, HIDDEN, 'up'), ('down', HIDDEN, 1920, 'down')):
                    mats = ld['welq'][f'expert_{direction}']
                    packed_list = []; su_list = []; sv_list = []; de_list = []
                    karr = []; k2arr = []; larr = []
                    offs = []; off = 0
                    for e in range(N_EXPERTS):
                        mat = mats[str(e)]
                        pk = mat['packed'].contiguous()
                        n_el = pk.numel()
                        offs.append(off); off += n_el
                        packed_list.append(pk.reshape(-1))
                        su_list.append(mat['su'].to(torch.float16))
                        sv_list.append(mat['sv'].to(torch.float16))
                        de_list.append(float(mat['Delta'].float().reshape(-1)[0]))
                        meta = em[str(e)][direction]
                        karr.append(int(meta['k'])); k2arr.append(int(meta.get('k_alt', 0) or 0)); larr.append(int(meta['L']))
                    if self._offload_active:
                        flat = None
                        flat_cpu = torch.cat([pl.reshape(-1) for pl in packed_list]).contiguous()
                        local_cpu[outkey] = flat_cpu
                        (self._nem_up_offs if outkey == 'up' else self._nem_dn_offs).append(
                            np.asarray(offs, dtype=np.int64).copy())
                    else:
                        flat = torch.empty(off, dtype=torch.uint16, device=self.dev)
                        cur = 0
                        for pl in packed_list:
                            flat[cur:cur + pl.numel()].copy_(pl.to(self.dev))
                            cur += pl.numel()
                    d[f'{outkey}_packed'] = flat
                    d[f'{outkey}_offs'] = torch.tensor(offs, dtype=torch.int64, device=self.dev)
                    d[f'{outkey}_k'] = torch.tensor(karr, dtype=torch.int32, device=self.dev)
                    d[f'{outkey}_k2'] = torch.tensor(k2arr, dtype=torch.int32, device=self.dev)
                    d[f'{outkey}_l'] = torch.tensor(larr, dtype=torch.int32, device=self.dev)
                    d[f'{outkey}_su'] = torch.stack(su_list).to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                    d[f'{outkey}_sv'] = torch.stack(sv_list).to(self.dev, dtype=torch.float16).contiguous().view(torch.uint16)
                    d[f'{outkey}_delta'] = torch.tensor(de_list, dtype=torch.float32, device=self.dev)
                    d[f'{outkey}_k_list'] = karr; d[f'{outkey}_k2_list'] = k2arr; d[f'{outkey}_l_list'] = larr
                    d[f'{outkey}_delta_list'] = de_list
                    del packed_list, su_list, sv_list
                d['up_blk'] = self._h2d_up['blk']; d['up_blk_out'] = self._h2d_up['blk_out']
                d['down_blk'] = self._h2d_down['blk']; d['down_blk_out'] = self._h2d_down['blk_out']
                if self._offload_active:
                    self._offload_store.store_layer(moe_li_cur,
                        local_cpu['up'].numpy(), local_cpu['down'].numpy())
                    del local_cpu
                self.moe_layers = getattr(self, 'moe_layers', [])
                self.moe_layers.append(d)
            self.layers.append(d)
            del ld, fixed, sp8, sp6, spc
            if self.verbose and (L + 1) % 8 == 0:
                print(f'[nemotron_engine] loaded L{L+1}/52 wall {time.time()-t0:.1f}s '
                      f'vram {torch.cuda.memory_allocated()/2**30:.2f}GiB', flush=True)
        # exp164: contiguous recurrent state views so snapshot/restore is two bulk copies.
        if self.mamba_layers:
            self._conv_all = torch.zeros((len(self.mamba_layers), 6144, 4), dtype=torch.float32, device=self.dev)
            self._ssm_all = torch.zeros((len(self.mamba_layers), 64, 64, 128), dtype=torch.float32, device=self.dev)
            for i, d in enumerate(self.mamba_layers):
                d['conv_state'] = self._conv_all[i]
                d['ssm_state'] = self._ssm_all[i]
            self._snap_conv_all = torch.empty_like(self._conv_all)
            self._snap_ssm_all = torch.empty_like(self._ssm_all)
        # static decode buffers
        self.hidden = torch.zeros(HIDDEN, dtype=torch.float32, device=self.dev)
        self.hnorm = torch.zeros(HIDDEN, dtype=torch.float32, device=self.dev)
        self.proj = torch.zeros(10304, dtype=torch.float32, device=self.dev)
        self.proj_gate = self.proj[:4096]
        self.proj_bc = self.proj[4096:10240]
        self.proj_dt = self.proj[10240:10304]
        self.convout = torch.zeros(6144, dtype=torch.float32, device=self.dev)
        self.scan = torch.zeros(4096, dtype=torch.float32, device=self.dev)
        self.scan_out = torch.zeros(4096, dtype=torch.float32, device=self.dev)
        self.outtmp = torch.zeros(HIDDEN, dtype=torch.float32, device=self.dev)
        self.qbuf = torch.zeros(4096, dtype=torch.float32, device=self.dev)
        self.kbuf = torch.zeros(256, dtype=torch.float32, device=self.dev)
        self.vbuf = torch.zeros(256, dtype=torch.float32, device=self.dev)
        self.attnbuf = torch.zeros(4096, dtype=torch.float32, device=self.dev)
        self.attn_part = torch.zeros(32 * 64 * 128, dtype=torch.float32, device=self.dev)
        self.attn_m = torch.zeros(32 * 64, dtype=torch.float32, device=self.dev)
        self.attn_l = torch.zeros(32 * 64, dtype=torch.float32, device=self.dev)
        self.router_logits = torch.zeros(128, dtype=torch.float32, device=self.dev)
        self.top_idx = torch.zeros(6, dtype=torch.int32, device=self.dev)
        self.top_w = torch.zeros(6, dtype=torch.float32, device=self.dev)
        self.su_out = torch.zeros(SHARED_INTER, dtype=torch.float32, device=self.dev)
        self.moe_shared = torch.zeros(HIDDEN, dtype=torch.float32, device=self.dev)
        self.moe_ye = torch.zeros(6 * HIDDEN, dtype=torch.float32, device=self.dev)
        self.moe_out = torch.zeros(HIDDEN, dtype=torch.float32, device=self.dev)
        self.xrot_up = torch.zeros(6 * HIDDEN, dtype=torch.float32, device=self.dev)
        self.xrot_down = torch.zeros(6 * 1920, dtype=torch.float32, device=self.dev)
        self.x_down = torch.zeros(6 * 1920, dtype=torch.float32, device=self.dev)
        self.part_up = torch.zeros(6 * 16 * 1920, dtype=torch.float32, device=self.dev)
        self.part_down = torch.zeros(6 * 8 * HIDDEN, dtype=torch.float32, device=self.dev)
        self.dummy_w = torch.zeros(6, dtype=torch.float32, device=self.dev)
        self.logits = torch.zeros(VOCAB, dtype=torch.float32, device=self.dev)
        self.tok_buf = torch.zeros(1, dtype=torch.int64, device=self.dev)
        self._argmax_buf = torch.empty(1, dtype=torch.int64, device=self.dev)
        self.pos_buf = torch.zeros(1, dtype=torch.int32, device=self.dev)
        self.pos = 0
        self.graph = None
        self.graph_long = None
        if self._offload_active and self._offload_store is not None:
            from welq.engine.offload.nemotron_runtime import NemotronOffload
            self._offload_store.finish()
            torch.cuda.synchronize(); torch.cuda.empty_cache()
            reserved = int(torch.cuda.memory_reserved())
            self.offload = NemotronOffload(
                self, self._offload_cfg, self._offload_mode, self._offload_scan,
                self._offload_store, self._nem_up_offs, self._nem_dn_offs, reserved,
                verbose=verbose, log=(lambda x: print(x, flush=True)))
            self._offload_store = None
        self.lookup_engine = None
        self.spec_mode_requested = None
        self.resolved_spec_mode = None
        self.spec_mode = 'off'
        self.raw_post_dflash_headroom_gib = None
        self.dflash_loaded = False
        if spec_mode is not None:
            from welq.spec.policy import (CASCADE3_POLICY, normalize_spec_mode,
                                          resolve_spec_mode, project_post_dflash_headroom_gib)
            self.spec_mode_requested = normalize_spec_mode(spec_mode, CASCADE3_POLICY)
            self.raw_post_dflash_headroom_gib = round(
                project_post_dflash_headroom_gib(self, CASCADE3_POLICY), 4)
            self.resolved_spec_mode = resolve_spec_mode(
                self, self.spec_mode_requested, dflash_factory=None,
                projected=self.raw_post_dflash_headroom_gib, policy=CASCADE3_POLICY)
            self.spec_mode = self.resolved_spec_mode
            if self.resolved_spec_mode == 'lookup':
                from welq.spec.lookup import LookupEngine
                self.lookup_engine = LookupEngine(
                    mode='on', nstrong_min=3, medium_min=3, base_width=8,
                    abs_width=8, burst_width=8, offloaded=bool(self.offload is not None))
        elif lookup:
            from welq.spec.lookup import LookupEngine
            self.lookup_engine = LookupEngine(mode='on' if lookup in (True, 'on') else 'auto',
                                             offloaded=bool(self.offload is not None))
            self.spec_mode_requested = 'lookup' if lookup in (True, 'on') else 'auto'
            self.resolved_spec_mode = 'lookup'
            self.spec_mode = 'lookup'
        else:
            self.spec_mode_requested = 'off'
            self.resolved_spec_mode = 'off'
        self.load_s = time.time() - t0

    def spec_telemetry(self):
        from welq.spec.policy import spec_telemetry
        return spec_telemetry(
            requested_spec_mode=self.spec_mode_requested or 'off',
            resolved_spec_mode=self.resolved_spec_mode or 'off',
            raw_post_dflash_headroom_gib=self.raw_post_dflash_headroom_gib,
            lookup_enabled=bool(self.lookup_engine is not None),
            dflash_loaded=False,
            lookup_stats=self.lookup_stats())

    # exp152 universal lookup history hooks (no-hijack K=0; M=2..4 verification hook)
    def lookup_reset(self, ids):
        if self.lookup_engine is not None:
            self.lookup_engine.reset(ids)
        return self.lookup_engine

    def lookup_append(self, ids):
        if self.lookup_engine is not None:
            self.lookup_engine.append(ids)

    def lookup_propose(self, pending, neural_draft=None, max_k=None):
        if self.lookup_engine is None: return None
        return self.lookup_engine.propose(int(pending), neural_draft=neural_draft, max_k=max_k)

    def lookup_stats(self):
        return None if self.lookup_engine is None else self.lookup_engine.stats()

    # exp153 M=2..4/burst8 multi-token verify with Mamba-2 state rollback
    def snapshot_recurrent(self):
        if getattr(self, '_conv_all', None) is None:
            return [(d['conv_state'].clone(), d['ssm_state'].clone()) for d in self.mamba_layers]
        self._snap_conv_all.copy_(self._conv_all)
        self._snap_ssm_all.copy_(self._ssm_all)
        return (self._snap_conv_all, self._snap_ssm_all)

    def restore_recurrent(self, snap):
        if getattr(self, '_conv_all', None) is None:
            for d, (cs, ss) in zip(self.mamba_layers, snap):
                d['conv_state'].copy_(cs); d['ssm_state'].copy_(ss)
            return
        cs, ss = snap
        self._conv_all.copy_(cs); self._ssm_all.copy_(ss)

    def _verify_use_graph(self):
        return bool(self.graph is not None and self.offload is None)

    @torch.no_grad()
    def verify_tokens(self, inputs, compute_logits=True):
        """Verify M tokens sequentially on the captured graph (no eager Python ops).

        Graph replay + device-side argmax/logit capture avoids per-token host syncs;
        callers synchronize once after sampling the returned rows. Lossless relative
        to target eager/greedy decode (same math, same graph as K=0).
        """
        rows = []
        use_g = self._verify_use_graph()
        for tok in inputs:
            self.step(int(tok), use_graph=use_g)
            if compute_logits:
                rows.append(self.logits.detach().clone())
        return torch.stack(rows, 0) if rows else self.logits.new_empty((0, self.logits.numel()))

    @torch.no_grad()
    def verify_greedy_tokens(self, inputs):
        """Fast greedy verify: capture only device-side argmax ids (no logits clones/host sync)."""
        n = len(inputs)
        out = torch.empty((n,), dtype=torch.int64, device=self.dev)
        use_g = self._verify_use_graph()
        for i, tok in enumerate(inputs):
            self.step(int(tok), use_graph=use_g)
            out[i] = self._argmax_buf.reshape(())
        return out

    @torch.no_grad()
    def rollback_verify(self, inputs, pos0, P, snap):
        P = int(P)
        if P == len(inputs):
            self.pos = int(pos0) + P
            return
        self.restore_recurrent(snap)
        self.pos = int(pos0)
        use_g = self._verify_use_graph()
        for tok in [int(x) for x in inputs[:P]]:
            self.step(tok, use_graph=use_g)
        self.pos = int(pos0) + P

    def _spine_linear(self, e, d, name, x, out, M, N, add_to=None):
        fmt = d['spine_fmt'][name]
        if fmt == 'int8':
            if add_to is not None:
                e.int8_gemv_add_v2(d[name + '_q'], d[name + '_s'], x, add_to, M, N, 0)
            else:
                e.int8_gemv_v2(d[name + '_q'], d[name + '_s'], x, out, M, N, 0)
        elif fmt == 'int6':
            e.int6_gemv(d[name + '_q'], d[name + '_s'], x, out, M, N)
            if add_to is not None:
                e.add_inplace(add_to, out, N)
        else:
            sk = 48 if N == 2688 else (64 if N == 3712 else 40)
            if int(d.get(name + '_blk', 128)) == 64:
                e.col128_prep_x1_v2_b64(x, d[name + '_din'], d[name + '_sv'], self.idx0,
                                        self.xrot_spine, N)
            else:
                e.col128_prep_x1_v2(x, d[name + '_din'], d[name + '_sv'], self.idx0,
                                    self.xrot_spine, N)
            e.col128_dense_dot_splitk(d[name + '_pk'], self.xrot_spine, self.part_spine,
                                      M // 128, N // 8, N, self.lut, self.tab16, d[name + '_k'], sk)
            if add_to is not None:
                e.col128_dense_row_transform_splitk_1024_add(self.part_spine, d[name + '_su'], d[name + '_dout'],
                                                             add_to, M // 128, sk, d[name + '_delta'])
            else:
                e.col128_dense_row_transform_splitk_1024(self.part_spine, d[name + '_su'], d[name + '_dout'],
                                                         out, M // 128, sk, d[name + '_delta'])

    def _ops(self):
        e = self.ext
        _off = self.offload
        if _off is not None and not self._in_prefill:
            _off.begin_token()
        e.embed_lookup(self.tok_buf, self.embed_u16, self.hidden, HIDDEN)
        eps = self.cfg.rms_norm_eps
        for L, d in enumerate(self.layers):
            typ = d['type']
            e.rmsnorm_v2(self.hidden, d['norm'], self.hnorm, HIDDEN, eps)
            if typ == 'mamba':
                self._spine_linear(e, d, 'in_proj_q', self.hnorm, self.proj, 10240, HIDDEN)
                e.bf16_gemv(d['in_proj_dt'], self.hnorm, self.proj, 64, HIDDEN, 10240)
                e.mamba_conv(self.proj_bc, d['conv_state'], d['conv_w'], d['conv_b'], self.convout, 6144)
                e.mamba_ssm_v2(self.convout, self.proj_dt, d['dt_bias'], d['A_log'], d['D'],
                            d['ssm_state'], self.scan)
                e.rmsnorm_gated_v2(self.scan, self.proj_gate, d['mixer_norm'], self.scan_out, 4096, 512, eps)
                self._spine_linear(e, d, 'out_proj', self.scan_out, self.outtmp, HIDDEN, 4096, add_to=self.hidden)
            elif typ == 'attention':
                self._spine_linear(e, d, 'q_proj', self.hnorm, self.qbuf, 4096, HIDDEN)
                self._spine_linear(e, d, 'k_proj', self.hnorm, self.kbuf, 256, HIDDEN)
                self._spine_linear(e, d, 'v_proj', self.hnorm, self.vbuf, 256, HIDDEN)
                if self.kv_dtype == 'int4':
                    e.kv_append_int4(self.kbuf, self.vbuf, d['kc'], d['vc'], d['ks'], d['vs'], self.pos_buf, self.max_ctx)
                    e.attention_int4(self.qbuf, d['kc'], d['vc'], d['ks'], d['vs'], self.attnbuf, self.pos_buf, self.max_ctx)
                else:
                    e.kv_append(self.kbuf, self.vbuf, d['kc'], d['vc'], self.pos_buf, self.max_ctx)
                    # exp164: strict >16K gate; <=16384 stays on fast ns32 (no ns64 split/combine overhead).
                    if self.pos > 16384:
                        e.attention_ns64(self.qbuf, d['kc'], d['vc'], self.attnbuf, self.attn_part, self.attn_m, self.attn_l, self.pos_buf, self.max_ctx)
                    else:
                        e.attention_ns32_opt2g(self.qbuf, d['kc'], d['vc'], self.attnbuf, self.attn_part, self.attn_m, self.attn_l, self.pos_buf, self.max_ctx)
                self._spine_linear(e, d, 'o_proj', self.attnbuf, self.outtmp, HIDDEN, 4096, add_to=self.hidden)
            else:
                if _off is not None:
                    _off.moe_forward(L, d, self)
                else:
                    e.router_logits_bf16(d['gate_w_u16'], self.hnorm, self.router_logits, HIDDEN)
                    e.router_topk(self.router_logits, d['gate_b'], self.top_idx, self.top_w)
                    self._spine_linear(e, d, 'shared_up', self.hnorm, self.su_out, SHARED_INTER, HIDDEN)
                    e.relu2(self.su_out, SHARED_INTER)
                    self._spine_linear(e, d, 'shared_down', self.su_out, self.moe_shared, HIDDEN, SHARED_INTER)
                    e.col128_prep_x_v2(self.hnorm, self.din_up, d['up_sv'], self.top_idx, self.xrot_up, HIDDEN, 0)
                    e.col128_dot(d['up_packed'], d['up_offs'], self.top_idx, d['up_k'], d['up_k2'], d['up_l'],
                                 self.xrot_up, self.part_up, 15, HIDDEN // 8, 1920, 16, HIDDEN, self.tab, self.lut)
                    if int(d.get('up_blk_out', 128)) == 64:
                        e.col128_row_transform_512_b64(self.part_up, d['up_su'], d['up_delta'], self.top_idx,
                                                       self.dout_up, self.dummy_w, self.x_down, 1920, 16, 0, 1856, 1920)
                    else:
                        e.col128_row_transform_512(self.part_up, d['up_su'], d['up_delta'], self.top_idx,
                                                   self.dout_up, self.dummy_w, self.x_down, 1920, 16, 0, 1856, 1920)
                    if int(d.get('down_blk', 128)) == 64:
                        e.col128_prep_x_v2_b64(self.x_down, self.din_down, d['down_sv'], self.top_idx,
                                               self.xrot_down, 1920, 1)
                    else:
                        e.col128_prep_x_v2(self.x_down, self.din_down, d['down_sv'], self.top_idx,
                                           self.xrot_down, 1920, 1)
                    e.col128_dot(d['down_packed'], d['down_offs'], self.top_idx, d['down_k'], d['down_k2'], d['down_l'],
                                 self.xrot_down, self.part_down, HIDDEN // 128, 1920 // 8, HIDDEN, 8, 1920, self.tab, self.lut)
                    e.col128_row_transform(self.part_down, d['down_su'], d['down_delta'], self.top_idx,
                                           self.dout_down, self.dummy_w, self.moe_ye, HIDDEN, 8, 1, HIDDEN, HIDDEN)
                    e.moe_reduce_add(self.moe_shared, self.moe_ye, self.top_w, self.hidden, HIDDEN)
        e.rmsnorm_v2(self.hidden, self.final_norm, self.hnorm, HIDDEN, eps)
        if self.lm_format == 'col128_trellis':
            e.col128_prep_x1_v2(self.hnorm, self.din_lm, self.lm_sv_u16, self.lm_idx, self.xrot_up, HIDDEN)
            e.col128_dense_dot_k(self.lm_packed, self.xrot_up, self.lm_part, self.lm_ntr, self.lm_ncg, HIDDEN, self.lut, self.lm_k)
            e.col128_dense_row_transform(self.lm_part, self.lm_su_u16, self.dout_lm, self.logits, self.lm_ntr, self.lm_delta)
            if self.lm_has_res:
                e.col128_residual_sign_v2(self.lm_signs, self.lm_rscale, self.hnorm, self.logits, VOCAB, self.lm_res_cols)
        elif self.lm_format == 'int6_row_symmetric':
            e.int6_gemv(self.lm_payload, self.lm_scales_u16, self.hnorm, self.logits, VOCAB, HIDDEN)
        else:
            e.int5_gemv(self.lm_payload, self.lm_scales_u16, self.hnorm, self.logits, VOCAB, HIDDEN)
        torch.argmax(self.logits, dim=0, out=self._argmax_buf)

    def reset_state(self):
        for d in self.mamba_layers:
            d['conv_state'].zero_(); d['ssm_state'].zero_()
        for d in self.attn_layers:
            d['kc'].zero_(); d['vc'].zero_()
            if 'ks' in d: d['ks'].zero_(); d['vs'].zero_()
        self.pos = 0
        self.pos_buf.zero_()

    def forward_eager(self):
        self._ops()

    def _capture_one_graph(self, pos_hint):
        old_pos = int(self.pos); old_pb = int(self.pos_buf.item())
        self.pos = int(pos_hint); self.pos_buf[0] = int(pos_hint)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._ops()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._ops()
        torch.cuda.synchronize()
        self.pos = old_pos; self.pos_buf[0] = old_pb
        return g

    def capture_graph(self):
        if self.offload is not None:
            self.graph = _NemOffloadReplay(self)
            return
        # Two exact graphs: ns32 for <=16384 (fast, no split/combine overhead)
        # and ns64 for >16384 (strict exp164 gate), switched at replay by pos.
        self.graph = self._capture_one_graph(0)
        # Only capture the >16K ns64 graph when the KV cache supports that context.
        self.graph_long = self._capture_one_graph(16385) if int(self.max_ctx) > 16385 else None

    def pre_step(self, tok_id: int):
        self.tok_buf[0] = int(tok_id)
        self.pos_buf[0] = int(self.pos)

    def step(self, tok_id: int, use_graph=True):
        self.pre_step(tok_id)
        if use_graph and self.graph is not None:
            g = self.graph_long if (self.pos > 16384 and self.graph_long is not None) else self.graph
            g.replay()
        else:
            self._ops()
        self.pos += 1

    def get_argmax(self):
        return int(self._argmax_buf.item())

    def prefill(self, ids, use_graph=True):
        self.reset_state()
        cur = None
        if self.offload is not None:
            self._in_prefill = True
            self.offload.cache.set_decode(False)
            try:
                for tid in ids:
                    self.step(int(tid), use_graph=use_graph)
            finally:
                self._in_prefill = False
                self.offload.cache.set_decode(True)
            return self.get_argmax()
        for tid in ids:
            self.step(int(tid), use_graph=use_graph)
        return self.get_argmax()
