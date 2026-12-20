"""Native gfx1201 dense engine for WELQ Muse-Glimmer-1.5-30B-2.5bpw (exp138).

Pure native HIP decode graph (single torch.cuda.CUDAGraph / hipGraphExec_t):
  - WELQ Col256 dense GEMV (multi-BPW incl. fractional 2.25/2.75, 32-step TB_circ)
    via welq/kernels/gemv_col256.hip
  - Muse kernels in welq/kernels/muse_decode.hip: embed, centered/standard RMSNorm,
    pre-WHT(Hadamard block 512), KV write with bf16/fp8/int4 global caches, local
    SWA-2048 ring-buffer RoPE attention (39 layers), global NoPE full attention
    (13 layers), SiLU SwiGLU activation, residual add, INT6 lm_head (MR=1..16).
  - Dynamic device pos/token buffers; no host sync in _forward_ops.
Muse architecture: 52 dense layers, hidden 6656, intermediate 19968, 32 Q / 2 KV
heads, head_dim 128, qk_scale_factor 3.87, output_multiplier 0.19611613513818404,
final_logit_softcapping 20.0.
"""
from __future__ import annotations
import json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.cpp_extension import load as _cpp_load

from welq.io.checkpoint import load_struct_safetensors
from welq.models.muse_glimmer import MuseConfig, PROJ_KEYS, NORM_KEYS, pack_int6_rows, unpack_int6_rows
from welq.quant.moe_quant import deterministic_signs, choose_blk
from welq.codebooks.col256 import build_lut

ROOT = Path(__file__).resolve().parents[2]
LOCAL_LAYERS = {i for i in range(52) if i % 4 != 3}

_MUSE_EXT = {}

def get_muse_ext(build_dir=None):
    bd = Path(build_dir) if build_dir else Path(os.environ.get(
        'WELQ_MUSE_BUILD_DIR', str(ROOT / '.welq_build' / 'muse_decode')))
    bd.mkdir(parents=True, exist_ok=True)
    key = str(bd)
    if key not in _MUSE_EXT:
        _MUSE_EXT[key] = _cpp_load(
            name='muse_decode_ext', sources=[str(ROOT / 'welq' / 'kernels' / 'muse_decode.hip')],
            extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
            build_directory=str(bd), verbose=False)
    return _MUSE_EXT[key]


def get_gemv_ext(logn, build_dir=None):
    from welq.kernels.col256_gemv import get_gemv_ext as _gg
    return _gg(n_lut=(1 << int(logn)), build_dir=build_dir)


_MUSE_MR_EXT = {}

def get_muse_mr_ext(build_dir=None):
    bd = Path(build_dir) if build_dir else Path(os.environ.get(
        'WELQ_MUSE_MR_BUILD_DIR', str(ROOT / '.welq_build' / 'muse_mr')))
    bd.mkdir(parents=True, exist_ok=True)
    key = str(bd)
    if key not in _MUSE_MR_EXT:
        _MUSE_MR_EXT[key] = _cpp_load(
            name='muse_mr_ext', sources=[str(ROOT / 'welq' / 'kernels' / 'muse_mr.hip')],
            extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'], extra_ldflags=['-lrocblas'],
            build_directory=str(bd), verbose=False)
    return _MUSE_MR_EXT[key]


def _sk_for(M):
    # exp138 perf: splitk=16 wins for every Muse dense matrix shape (microbench 8/16 scan).
    return 16


class MuseEngine:
    def __init__(self, ckpt_dir, max_ctx=8192, kv_dtype='bf16', verbose=False,
                 build_dir=None, gemv_build_root=None, tokenizer_dir=None,
                 embed_host=False, capture_taps=False, mr_build_dir=None,
                 viterbi_build_dir=None):
        t0 = time.time()
        self.ckpt = Path(ckpt_dir)
        self.cfg_json = json.load(open(self.ckpt / 'welq_config.json'))
        assert self.cfg_json.get('model_family') == 'muse_glimmer_dense', self.cfg_json.get('model_family')
        self.cfg = MuseConfig.from_dict(self.cfg_json['config'])
        self.dev = torch.device('cuda:0')
        self.max_ctx = int(max_ctx)
        self.kv_mode = {'bf16': 0, 'fp8': 1, 'int4': 2, 'fp32': 3}[kv_dtype]
        self.kv_dtype = kv_dtype
        self.embed_host = bool(embed_host)
        self.capture_taps = bool(capture_taps)
        self.tap_layers = [1, 13, 25, 37, 49]
        self._tap_index = {L: i for i, L in enumerate(self.tap_layers)}
        self.tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir else (self.ckpt / self.cfg_json.get('tokenizer_subdir', 'tokenizer'))
        self.ext = get_muse_ext(build_dir)
        self._gemv_root = Path(gemv_build_root) if gemv_build_root else Path(
            os.environ.get('WELQ_GEMV_BUILD_DIR', str(ROOT / '.welq_build' / 'muse_gemv')))
        self._mr_build_dir = mr_build_dir
        self.viterbi_build_dir = str(viterbi_build_dir or os.environ.get(
            'WELQ_VITERBI_BUILD_DIR', str(ROOT / '.welq_build' / 'viterbi_col256')))
        self.ext_mr = None
        self.mr_graphs = {}
        self.gemv = {7: get_gemv_ext(7, str(self._gemv_root / 'l7')),
                     10: get_gemv_ext(10, str(self._gemv_root / 'l10'))}
        self.luts = {}
        for nl in (128, 1024):
            lut = build_lut(nl).view(np.uint16).copy()
            self.luts[128 if nl == 128 else 1024] = torch.from_numpy(lut).to(self.dev).contiguous()
        dev = self.dev
        H = self.cfg.hidden
        self.H = H; self.V = self.cfg.vocab; self.inter = self.cfg.inter
        # non-layer
        nl = load_struct_safetensors(self.ckpt / 'non_layer.safetensors')
        emb_src = nl['embed_tokens']
        assert tuple(emb_src.shape) == (self.V, H)
        if self.embed_host:
            self.embed_cpu = emb_src.to('cpu', dtype=torch.bfloat16).contiguous()
            self.embed = None
            self._b_h_cpu = torch.zeros(H, dtype=torch.float32).pin_memory()
        else:
            self.embed = emb_src.view(torch.int16).to(dev).contiguous()
            self.embed_cpu = None
        self.final_norm = nl['final_norm'].to(dev, dtype=torch.float32).contiguous()
        del nl, emb_src
        self.tap_dev = torch.empty((5, H), dtype=torch.bfloat16, device=dev) if self.capture_taps else None
        lm = load_struct_safetensors(self.ckpt / 'lm_head_int6.safetensors')
        self.lm_payload = lm['payload'].to(dev).contiguous()
        self.lm_scales = lm['scales'].to(dev).contiguous()
        assert self.lm_payload.dtype == torch.uint8 and self.lm_payload.shape == (self.V, H * 6 // 8)
        assert self.lm_scales.shape == (self.V,)
        del lm
        # sign caches
        self.signs = {}
        for n in (H, 4096, self.inter, 256, 6656):
            self.signs[n] = deterministic_signs(n, 42, dev).float().contiguous()
        self.inv_freq = (1.0 / (500000.0 ** (torch.arange(0, self.cfg.head_dim, 2, dtype=torch.float32) / self.cfg.head_dim))).to(dev).contiguous()
        # buffers
        f = lambda n: torch.empty(n, dtype=torch.float32, device=dev)
        self.b_h = f(H); self.b_h2 = f(H); self.b_norm = f(H); self.b_xrot = f(max(19968, H))
        self.b_q = f(4096); self.b_k = f(256); self.b_v = f(256); self.b_gate = f(4096)
        self.b_attn = f(4096); self.b_o = f(H); self.b_mg = f(self.inter); self.b_mu = f(self.inter)
        self.b_act = f(self.inter); self.b_md = f(H); self.b_tmp = f(H)
        self.b_dummy = f(8)
        self.partials = torch.empty((16, max(19968, H)), dtype=torch.float32, device=dev)
        self.logits_raw = f(self.V); self.logits = f(self.V)
        self.tok = torch.zeros(1, dtype=torch.int32, device=dev)
        self.pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self._tok_cpu = torch.zeros(1, dtype=torch.int32).pin_memory()
        # layers
        self.layers = []
        signs = self.signs
        for L in range(self.cfg.n_layers):
            ld = load_struct_safetensors(self.ckpt / f'layer_{L:02d}.safetensors')
            m = {}
            for name in ('q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown'):
                e = ld['matrices'][name]
                M, N = int(e['M']), int(e['N'])
                k0 = int(e['k']); k2 = int(e.get('k_alt', 0) or 0)
                Lc = int(e['L']); nl_ = int(e['n_lut']); logn = int(round(math.log2(nl_)))
                packed = e['packed'].to(dev).contiguous()
                if k2 > 0:
                    packed = packed.view(torch.uint16)
                # su_k = su (fp16) * Delta ; sv float
                delta = float(e['Delta'].float().reshape(-1)[0])
                su_k = (e['su'].float().reshape(-1).to(dev) * delta).contiguous()
                sv = e['sv'].float().reshape(-1).to(dev).contiguous()
                m[name] = dict(packed=packed, su=su_k, sv=sv, dout=signs[M],
                               din=signs[N], M=M, N=N, k=k0, k_alt=k2, L=Lc, logn=logn,
                               lut=self.luts[nl_], bpw=float(e['bpw']), splitk=_sk_for(M))
            norm = {k: ld['norms'][k].to(dev, dtype=torch.float32).contiguous() for k in NORM_KEYS}
            typ = ld['layer_type']; assert typ == self.cfg.layer_types[L]
            local = (typ == 'sliding_attention')
            if local:
                cd = torch.float32 if self.kv_mode == 3 else torch.uint16
                kc = torch.empty((2048, 2, self.cfg.head_dim), dtype=cd, device=dev)
                vc = torch.empty_like(kc)
                ks = torch.zeros(2, dtype=torch.uint16, device=dev)
                vs = torch.zeros(2, dtype=torch.uint16, device=dev)
            else:
                ctx = self.max_ctx
                if self.kv_mode in (0, 3):
                    cd = torch.float32 if self.kv_mode == 3 else torch.uint16
                    kc = torch.empty((ctx, 2, self.cfg.head_dim), dtype=cd, device=dev)
                    vc = torch.empty_like(kc)
                    ks = torch.zeros(2, dtype=torch.uint16, device=dev)
                    vs = torch.zeros(2, dtype=torch.uint16, device=dev)
                elif self.kv_mode == 1:
                    kc = torch.empty((ctx, 2, self.cfg.head_dim), dtype=torch.uint8, device=dev)
                    vc = torch.empty_like(kc)
                    ks = torch.zeros((ctx, 2), dtype=torch.uint16, device=dev)
                    vs = torch.zeros((ctx, 2), dtype=torch.uint16, device=dev)
                else:
                    kc = torch.empty((ctx, 2, self.cfg.head_dim // 2), dtype=torch.uint8, device=dev)
                    vc = torch.empty_like(kc)
                    ks = torch.zeros((ctx, 2), dtype=torch.uint16, device=dev)
                    vs = torch.zeros((ctx, 2), dtype=torch.uint16, device=dev)
            self.layers.append(dict(L=L, local=local, mat=m, norms=norm, kc=kc, vc=vc, ks=ks, vs=vs))
            del ld
            if verbose and (L + 1) % 8 == 0:
                print(f'[muse_engine] loaded {L+1}/52 vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)
        self.graph = None
        self.captured = False
        self.reset_state()
        self.load_s = round(time.time() - t0, 2)
        if verbose:
            print(f'[muse_engine] ready {self.load_s}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)

    def reset_state(self):
        self.pos.fill_(0)
        self.tok.fill_(0)

    def _linear(self, xrot, dm, out):
        M, N = dm['M'], dm['N']
        sk = dm['splitk']
        y = self.partials if sk > 1 else out
        ext = self.gemv[dm['logn']]
        ext.launch_dense_multi_tb(dm['packed'], dm['su'], xrot, dm['sv'], dm['dout'], y,
                                  dm['k'], dm['k_alt'], dm['L'], dm['logn'], dm['lut'],
                                  M, N, 8, sk, 2)
        if sk > 1:
            ext.launch_dense_epilogue(self.partials, dm['su'], dm['dout'], out, M, sk)
        return out

    def _forward_ops(self):
        cfg = self.cfg; H = self.H; dev = self.dev
        ext = self.ext
        x = self.b_h
        if not self.embed_host:
            ext.muse_embed(self.embed, self.tok, x, H)
        ext.muse_rmsnorm(x, self.final_norm, x, H, cfg.rms_norm_eps, 2)
        for lay in self.layers:
            L = lay['L']; m = lay['mat']; nrm = lay['norms']
            ext.muse_rmsnorm(x, nrm['input_ln'], self.b_norm, H, cfg.rms_norm_eps, 1)
            ext.muse_had512(self.b_norm, self.signs[H], self.b_xrot, H)
            self._linear(self.b_xrot, m['q'], self.b_q)
            self._linear(self.b_xrot, m['k'], self.b_k)
            self._linear(self.b_xrot, m['v'], self.b_v)
            self._linear(self.b_xrot, m['agate'], self.b_gate)
            ext.muse_kv_write(self.b_k, self.b_v, self.inv_freq, lay['kc'], lay['vc'],
                              lay['ks'], lay['vs'], self.pos, 1 if lay['local'] else 0,
                              self.kv_mode, 2048 if lay['local'] else self.max_ctx, cfg.rms_norm_eps)
            ext.muse_attn_decode(self.b_q, self.b_gate, lay['kc'], lay['vc'], lay['ks'], lay['vs'],
                                 self.inv_freq, self.b_attn, self.pos,
                                 1 if lay['local'] else 0, self.kv_mode, cfg.rms_norm_eps,
                                 cfg.qk_scale_factor)
            ext.muse_had2048(self.b_attn, self.signs[4096], self.b_xrot, 4096)
            self._linear(self.b_xrot, m['o'], self.b_o)
            ext.muse_rmsnorm(self.b_o, nrm['post_attn_ln'], self.b_tmp, H, cfg.post_norm_eps, 1)
            ext.muse_vec_add(x, self.b_tmp, x, H)
            ext.muse_rmsnorm(x, nrm['pre_ffn_ln'], self.b_norm, H, cfg.rms_norm_eps, 1)
            ext.muse_had512(self.b_norm, self.signs[H], self.b_xrot, H)
            self._linear(self.b_xrot, m['mgate'], self.b_mg)
            self._linear(self.b_xrot, m['mup'], self.b_mu)
            ext.muse_silu_mul(self.b_mg, self.b_mu, self.b_act, self.inter)
            ext.muse_had512(self.b_act, self.signs[self.inter], self.b_xrot, self.inter)
            self._linear(self.b_xrot, m['mdown'], self.b_md)
            ext.muse_rmsnorm(self.b_md, nrm['post_ffn_ln'], self.b_tmp, H, cfg.post_norm_eps, 1)
            ext.muse_vec_add(x, self.b_tmp, x, H)
            if self.capture_taps and L in self._tap_index:
                self.tap_dev[self._tap_index[L]].copy_(x)
        ext.muse_rmsnorm(x, self.final_norm, self.b_norm, H, cfg.rms_norm_eps, 0)
        ext.muse_lmhead_int6(self.lm_payload, self.lm_scales, self.b_norm, self.logits_raw, self.V, 1)
        self.logits_raw.mul_(cfg.output_multiplier)
        self.logits_raw.div_(cfg.final_logit_softcapping)
        self.logits_raw.tanh_()
        self.logits_raw.mul_(cfg.final_logit_softcapping)
        self.logits.copy_(self.logits_raw)
        self.pos.add_(1)

    def forward(self):
        """Eager single-token forward (uses current tok/pos buffers)."""
        self._forward_ops()

    # ---------------- multi-row (M=2/4/8) verify/prefill path ----------------
    def ensure_mr(self):
        if self.ext_mr is not None:
            return self.ext_mr
        self.ext_mr = get_muse_mr_ext(self._mr_build_dir)
        dev = self.dev; H = self.H; V = self.V; inter = self.inter; MRMAX = 8
        f = lambda *sh: torch.zeros(sh, dtype=torch.float32, device=dev)
        self.mr_h = f(MRMAX, H)
        self.mr_norm = f(MRMAX, H)
        self.mr_xrot_h = f(MRMAX, H)
        self.mr_xrot_o = f(MRMAX, 4096)
        self.mr_xrot_m = f(MRMAX, inter)
        self.mr_q = f(MRMAX, 4096); self.mr_k = f(MRMAX, 256); self.mr_v = f(MRMAX, 256)
        self.mr_gate = f(MRMAX, 4096); self.mr_attn = f(MRMAX, 4096); self.mr_o = f(MRMAX, H)
        self.mr_mg = f(MRMAX, inter); self.mr_mu = f(MRMAX, inter); self.mr_act = f(MRMAX, inter)
        self.mr_md = f(MRMAX, H); self.mr_tmp = f(MRMAX, H)
        self.mr_partials = torch.zeros(8 * 16 * max(19968, H) + 1024, dtype=torch.float32, device=dev)
        self.mr_tmp_k = [torch.zeros((MRMAX, 2, self.cfg.head_dim), dtype=torch.uint16, device=dev)
                         for _ in range(self.cfg.n_layers)]
        self.mr_tmp_v = [torch.zeros_like(t) for t in self.mr_tmp_k]
        self.mr_logits = torch.zeros((MRMAX, V), dtype=torch.float32, device=dev)
        self.mr_tap = torch.zeros((5, MRMAX, H), dtype=torch.bfloat16, device=dev)
        self.mr_pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self._mr_pos_cpu = torch.zeros(1, dtype=torch.int32).pin_memory()
        self._mr_h_cpu = torch.zeros((MRMAX, H), dtype=torch.float32).pin_memory()
        self.mr_pos_val = 0
        return self.ext_mr

    def _mr_linear(self, xrot, dm, out, MR):
        ext = self.ext_mr
        ext.muse_dense_mr(dm['packed'], xrot, dm['sv'], dm['su'], dm['dout'], out,
                          self.mr_partials, dm['k'], dm['k_alt'], dm['L'], dm['logn'],
                          dm['lut'], dm['M'], dm['N'], MR, dm['splitk'])

    def _mr_forward_ops(self, MR):
        cfg = self.cfg; H = self.H; inter = self.inter
        xm = self.ext_mr; ext = self.ext
        xm.muse_rmsnorm_r(self.mr_h, self.final_norm, self.mr_h, MR, H, cfg.rms_norm_eps, 2)
        for lay in self.layers:
            L = lay['L']; m = lay['mat']; nrm = lay['norms']
            local = 1 if lay['local'] else 0
            xm.muse_rmsnorm_r(self.mr_h, nrm['input_ln'], self.mr_norm, MR, H, cfg.rms_norm_eps, 1)
            xm.muse_had512_r(self.mr_norm, self.signs[H], self.mr_xrot_h, MR, H)
            self._mr_linear(self.mr_xrot_h, m['q'], self.mr_q, MR)
            self._mr_linear(self.mr_xrot_h, m['k'], self.mr_k, MR)
            self._mr_linear(self.mr_xrot_h, m['v'], self.mr_v, MR)
            self._mr_linear(self.mr_xrot_h, m['agate'], self.mr_gate, MR)
            xm.muse_kv_prep_mr(self.mr_k, self.mr_v, self.inv_freq,
                               self.mr_tmp_k[L], self.mr_tmp_v[L], self.mr_pos,
                               local, MR, cfg.rms_norm_eps)
            xm.muse_attn_mr(self.mr_q, self.mr_gate, lay['kc'], lay['vc'],
                            self.mr_tmp_k[L], self.mr_tmp_v[L], self.inv_freq, self.mr_attn,
                            self.mr_pos, local, MR, cfg.rms_norm_eps, cfg.qk_scale_factor)
            xm.muse_had2048_r(self.mr_attn, self.signs[4096], self.mr_xrot_o, MR, 4096)
            self._mr_linear(self.mr_xrot_o, m['o'], self.mr_o, MR)
            xm.muse_rmsnorm_r(self.mr_o, nrm['post_attn_ln'], self.mr_tmp, MR, H, cfg.post_norm_eps, 1)
            ext.muse_vec_add(self.mr_h, self.mr_tmp, self.mr_h, MR * H)
            xm.muse_rmsnorm_r(self.mr_h, nrm['pre_ffn_ln'], self.mr_norm, MR, H, cfg.rms_norm_eps, 1)
            xm.muse_had512_r(self.mr_norm, self.signs[H], self.mr_xrot_h, MR, H)
            self._mr_linear(self.mr_xrot_h, m['mgate'], self.mr_mg, MR)
            self._mr_linear(self.mr_xrot_h, m['mup'], self.mr_mu, MR)
            ext.muse_silu_mul(self.mr_mg, self.mr_mu, self.mr_act, MR * inter)
            xm.muse_had512_r(self.mr_act, self.signs[inter], self.mr_xrot_m, MR, inter)
            self._mr_linear(self.mr_xrot_m, m['mdown'], self.mr_md, MR)
            xm.muse_rmsnorm_r(self.mr_md, nrm['post_ffn_ln'], self.mr_tmp, MR, H, cfg.post_norm_eps, 1)
            ext.muse_vec_add(self.mr_h, self.mr_tmp, self.mr_h, MR * H)
            if self.capture_taps and L in self._tap_index:
                xm.muse_cast_bf16(self.mr_h, self.mr_tap[self._tap_index[L]], MR * H)
        xm.muse_rmsnorm_r(self.mr_h, self.final_norm, self.mr_norm, MR, H, cfg.rms_norm_eps, 0)
        # exp138 perf: the MR lmhead kernel's per-weight x reads make MR>1 slower than
        # MR sequential MR=1 launches (MR8 34ms vs 8x2.3ms); use the fast MR=1 head per row.
        for _tt in range(MR):
            ext.muse_lmhead_int6(self.lm_payload, self.lm_scales, self.mr_norm[_tt:_tt + 1],
                                 self.mr_logits[_tt:_tt + 1], self.V, 1)
        xm.muse_logits_post(self.mr_logits, MR * self.V, cfg.output_multiplier,
                            cfg.final_logit_softcapping)

    def capture_mr_graphs(self, mrs=(2, 4, 8)):
        self.ensure_mr()
        need = [m for m in mrs if m not in self.mr_graphs]
        if not need:
            return
        self.mr_pos.zero_(); torch.cuda.synchronize()
        for MR in need:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._mr_forward_ops(MR)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._mr_forward_ops(MR)
            self.mr_graphs[MR] = g
        self.mr_pos.zero_(); torch.cuda.synchronize()

    def batch_forward(self, token_ids, pos_base):
        """Run R=len(token_ids) rows (<=8) through the MR graph at pos_base; returns template MR."""
        self.ensure_mr()
        n = len(token_ids)
        assert 1 <= n <= 8
        if n == 1:
            # single-row graph path is used for n==1 by callers
            raise ValueError('batch_forward requires n>=2')
        tpl = 2 if n <= 2 else (4 if n <= 4 else 8)
        if tpl not in self.mr_graphs:
            self.capture_mr_graphs((tpl,))
        if self.embed_cpu is None:
            raise RuntimeError('batch_forward requires embed_host=True')
        for i, tok in enumerate(token_ids):
            self._mr_h_cpu[i].copy_(self.embed_cpu[int(tok)])
        self.mr_h[:n].copy_(self._mr_h_cpu[:n])
        self._mr_pos_cpu[0] = int(pos_base)
        self.mr_pos.copy_(self._mr_pos_cpu)
        self.mr_pos_val = int(pos_base)
        self.mr_graphs[tpl].replay()
        return tpl

    def commit_mr_batch(self, pos_base, P):
        """Persist the first P processed rows of the last batch_forward to all layer KV caches."""
        if P <= 0:
            return
        assert self.mr_pos_val == int(pos_base), (self.mr_pos_val, pos_base)
        for lay in self.layers:
            L = lay['L']
            self.ext_mr.muse_kv_commit_mr(self.mr_tmp_k[L], self.mr_tmp_v[L],
                                          lay['kc'], lay['vc'], self.mr_pos,
                                          1 if lay['local'] else 0, int(P))

    @torch.no_grad()
    def capture_graph(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._forward_ops()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.reset_state()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._forward_ops()
        self.graph = g
        self.captured = True
        self.reset_state()
        return g

    def pre_step(self, token_id):
        tok = int(token_id)
        if self.embed_host:
            row = self.embed_cpu[tok].float()
            self._b_h_cpu.copy_(row)
            self.b_h.copy_(self._b_h_cpu)
        else:
            self._tok_cpu[0] = tok
            self.tok.copy_(self._tok_cpu, non_blocking=True)

    @torch.no_grad()
    def step(self, token_id, use_graph=True):
        self.pre_step(token_id)
        if use_graph:
            assert self.graph is not None
            self.graph.replay()
        else:
            self.forward()
        return self

    @torch.no_grad()
    def get_argmax(self):
        return int(self.logits.argmax().item())

    @torch.no_grad()
    def prefill(self, ids, verbose=False):
        """Sequential decode-prefill (exact match to decode path); returns first token id."""
        self.reset_state()
        t0 = time.time()
        cur = None
        for tok in ids:
            self.step(int(tok), use_graph=self.captured)
            cur = self.get_argmax()
        self.prefill_s = time.time() - t0
        return int(cur)

    @torch.no_grad()
    def prefill_layer_major(self, ids, capture_taps=False):
        """Fast layer-major BF16-dequant prompt prefill; returns (last_logits, taps)."""
        from .muse_prefill import layer_major_prefill
        self.reset_state()
        return layer_major_prefill(self, ids, capture_taps=capture_taps)

    @torch.no_grad()
    def generate_greedy(self, ids, n_tokens=32, use_graph=True):
        tok = self.prefill(ids)
        gen = []
        for _ in range(n_tokens):
            gen.append(tok)
            self.step(tok, use_graph=use_graph)
            tok = self.get_argmax()
        return gen

    @torch.no_grad()
    def logits_for_ids(self, ids, use_graph=False):
        self.reset_state()
        out = []
        for tok in ids:
            self.step(int(tok), use_graph=use_graph)
            out.append(self.logits.clone())
        return torch.stack(out, 0)


    @torch.no_grad()
    def sample_next(self, temperature=0.0, top_p=1.0, top_k=0, generator=None):
        if temperature is None or float(temperature) <= 0.0:
            return int(self.logits.argmax().item())
        x = self.logits.detach().float() / float(temperature)
        if top_k and int(top_k) > 0:
            k = min(int(top_k), x.numel())
            vv, ii = torch.topk(x, k)
            x = torch.full_like(x, float('-inf')); x[ii] = vv
        if top_p and 0.0 < float(top_p) < 1.0:
            vv, ii = torch.sort(x, descending=True)
            pr = torch.softmax(vv, -1); cum = torch.cumsum(pr, -1)
            mask = cum > float(top_p); keep = torch.ones_like(mask); keep[1:] = ~mask[:-1]
            x = torch.full_like(x, float('-inf')); x[ii[keep]] = vv[keep]
        probs = torch.softmax(x, -1)
        return int(torch.multinomial(probs, 1, generator=generator).item())

    def vram_gib(self):
        return dict(alloc=round(torch.cuda.memory_allocated() / 2**30, 4),
                    reserved=round(torch.cuda.memory_reserved() / 2**30, 4),
                    peak_alloc=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                    peak_reserved=round(torch.cuda.max_memory_reserved() / 2**30, 4))


__all__ = ['MuseEngine', 'get_muse_ext', 'get_gemv_ext', 'get_muse_mr_ext', 'LOCAL_LAYERS']
