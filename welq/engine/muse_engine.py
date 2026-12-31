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
from welq.quant.muse_packed import build_direct_pair_table, decode_welq_matrix_bf16

ROOT = Path(__file__).resolve().parents[2]
LOCAL_LAYERS = {i for i in range(52) if i % 4 != 3}

def _lm_rotation_signs(n: int, seed: int = 42):
    g = torch.Generator(device='cpu').manual_seed(int(seed))
    return (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float()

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


_MUSE_WMMA_EXT = {}

def get_muse_wmma_ext(build_dir=None):
    bd = Path(build_dir) if build_dir else Path(os.environ.get(
        'WELQ_MUSE_WMMA_BUILD_DIR', str(ROOT / '.welq_build' / 'muse_wmma')))
    bd.mkdir(parents=True, exist_ok=True)
    key = str(bd)
    if key not in _MUSE_WMMA_EXT:
        _MUSE_WMMA_EXT[key] = _cpp_load(
            name='muse_wmma_ext', sources=[str(ROOT / 'welq' / 'kernels' / 'muse_wmma.hip')],
            extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'],
            build_directory=str(bd), verbose=False)
    return _MUSE_WMMA_EXT[key]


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


def _select_cfg(M, N, weight_bytes, MR=1, direct=False):
    nt = M // 256; ncg = N // 8
    P = 64 * 8
    best = None
    maxsk = min(64, max(8, ncg // 2))
    for sk in range(8, maxsk + 1):
        total = nt * sk
        waves = (total + P - 1) // P
        eff = total / float(P * waves) if total > 0 else 0.0
        part = sk * M * 4 * 2 * max(1, MR)
        cost = 1.0 / max(eff, 1e-6) + 1.0 * (part / max(1, weight_bytes)) + 1e-4 * sk
        if best is None or cost < best[0]:
            grid = max(1, (total + 7) // 8)
            best = (cost, sk, grid)
    return (best[1], best[2]) if best else (16, 64)


class MuseEngine:
    def __init__(self, ckpt_dir, max_ctx=8192, kv_dtype='bf16', verbose=False,
                 build_dir=None, gemv_build_root=None, tokenizer_dir=None,
                 embed_host=False, capture_taps=False, mr_build_dir=None,
                 viterbi_build_dir=None, wmma_build_dir=None):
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
        self.ext_wmma = get_muse_wmma_ext(wmma_build_dir or os.environ.get('WELQ_MUSE_WMMA_BUILD_DIR'))
        self.use_wmma_attn = True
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
        # exp138b: 64 KiB LDS direct codebook pair tables for 14-bit Wd rates (2.0/2.5/3.0)
        self.tabs_direct = {nl: build_direct_pair_table(nl).to(self.dev).contiguous()
                            for nl in (128, 1024)}
        self.luts_f32 = {}
        for nl in (128, 1024):
            self.luts_f32[nl] = torch.from_numpy(build_lut(nl).astype('float32').copy()).to(self.dev).contiguous()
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
        self.lm_hwres = False
        hw_path = self.ckpt / 'lm_head_hwres_int4.safetensors'
        if hw_path.exists():
            ho = load_struct_safetensors(hw_path)
            p4_all = ho['payload']; s4 = ho['scales'].to(dev, dtype=torch.float16)
            assert p4_all.shape == (self.V, H // 2) and s4.shape == (self.V,)
            assert H % 4 == 0
            p6 = torch.empty((self.V, H * 6 // 8), dtype=torch.uint8, device=dev)
            for r0 in range(0, self.V, 8192):
                r1 = min(self.V, r0 + 8192); Cc = r1 - r0
                q4 = p4_all[r0:r1].to(dev).to(torch.int32)
                c4 = torch.stack((q4 & 15, (q4 >> 4) & 15), dim=-1).reshape(Cc, H)
                c6 = (c4 * 4).to(torch.int32)
                g = c6.reshape(Cc, H // 4, 4)
                b0 = (g[..., 0] | ((g[..., 1] & 3) << 6)).to(torch.uint8)
                b1 = ((g[..., 1] >> 2) | ((g[..., 2] & 15) << 4)).to(torch.uint8)
                b2 = ((g[..., 2] >> 4) | (g[..., 3] << 2)).to(torch.uint8)
                p6[r0:r1] = torch.stack((b0, b1, b2), dim=-1).reshape(Cc, H * 6 // 8)
                del q4, c4, c6, g, b0, b1, b2
            self.lm_payload = p6.contiguous()
            self.lm_scales = (s4.float() / 4.0).to(torch.float16).contiguous()
            self.lm_res_signs = ho['signs'].to(dev).contiguous()
            self.lm_res_rscale = ho['rscale'].to(dev, dtype=torch.float16).contiguous()
            self.lm_res_cols = ho['res_cols'].to(dev, dtype=torch.int32).contiguous()
            self.lm_res_nres = int(self.lm_res_cols.numel())
            self.lm_res_xres = torch.empty((16, self.lm_res_nres), dtype=torch.float32, device=dev)
            self.lm_hwres = True
            self.lm_hwres_rot = False
            self.lm_rot_signs = None
            self.b_lmrot = None
            self.mr_lmrot = None
            if 'meta_json' in ho:
                try:
                    raw = bytes(ho['meta_json'].detach().cpu().numpy().tolist())
                    md = json.loads(raw.decode('utf-8'))
                    rot = int(md.get('rotated_block_hadamard', 0) or 0)
                    if rot:
                        assert rot == 512 and H % 512 == 0, rot
                        self.lm_hwres_rot = True
                        self.lm_rot_signs = _lm_rotation_signs(H, int(md.get('rotation_signs_seed', 42))).to(dev).contiguous()
                        self.b_lmrot = torch.empty(H, dtype=torch.float32, device=dev)
                except Exception:
                    self.lm_hwres_rot = False
                    self.lm_rot_signs = None
                    self.b_lmrot = None
            assert self.lm_res_signs.shape == (self.V, self.lm_res_nres // 8)
            assert self.lm_res_rscale.shape == (self.V,)
            del ho, p4_all, s4
        else:
            self.lm_hwres_rot = False
            self.lm_rot_signs = None
            self.b_lmrot = None
            self.mr_lmrot = None
            lm = load_struct_safetensors(self.ckpt / 'lm_head_int6.safetensors')
            self.lm_payload = lm['payload'].to(dev).contiguous()
            self.lm_scales = lm['scales'].to(dev).contiguous()
            assert self.lm_payload.dtype == torch.uint8 and self.lm_payload.shape == (self.V, H * 6 // 8)
            assert self.lm_scales.shape == (self.V,)
            del lm
        assert self.lm_payload.dtype == torch.uint8 and self.lm_payload.shape == (self.V, H * 6 // 8)
        assert self.lm_scales.shape == (self.V,)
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
        self.partials_direct = torch.empty(64 * max(19968, H) + 1024, dtype=torch.float32, device=dev)
        self.partials_a = torch.empty(64 * max(19968, H) + 1024, dtype=torch.float32, device=dev)
        self.partials_b = torch.empty(64 * max(19968, H) + 1024, dtype=torch.float32, device=dev)
        self.attn_pacc = torch.zeros(2 * 16 * 64 * 128, dtype=torch.float32, device=dev)
        self.attn_pml = torch.zeros(2 * 16 * 64 * 2, dtype=torch.float32, device=dev)
        self.attn_qh = torch.zeros(32 * 128, dtype=torch.float16, device=dev)
        self.attn_qlo = torch.zeros(32 * 128, dtype=torch.float16, device=dev)
        self.wmma_qsplit = 1
        self.wmma_psplit = 1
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
                direct = (k2 == 0 and k0 in (4, 5, 6) and nl_ in (128, 1024))
                if direct:
                    # repack [nt,ncg,32,K] -> [nt,ncg,K,32] (plane) for coalesced K-word loads
                    packed = packed.permute(0, 1, 3, 2).contiguous()
                # su_k = su (fp16) * Delta ; sv float
                delta = float(e['Delta'].float().reshape(-1)[0])
                su_k = (e['su'].float().reshape(-1).to(dev) * delta).contiguous()
                sv = e['sv'].float().reshape(-1).to(dev).contiguous()
                wbytes = packed.numel() * packed.element_size()
                sk, grid = _select_cfg(M, N, wbytes, MR=1, direct=direct)
                m[name] = dict(packed=packed, su=su_k, sv=sv, dout=signs[M],
                               din=signs[N], M=M, N=N, k=k0, k_alt=k2, L=Lc, logn=logn,
                               lut=self.luts[nl_], lutf=self.luts_f32.get(nl_),
                               bpw=float(e['bpw']), splitk=sk, sk=sk, grid=grid,
                               direct=direct, tab=self.tabs_direct.get(nl_))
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
        ext = self.gemv[dm['logn']]
        sk = dm['sk']; part = self.partials_direct[:sk * M]
        if dm.get('direct'):
            ext.launch_dense_lds64(dm['packed'], dm['su'], xrot, dm['sv'], dm['dout'], out,
                                   part, dm['tab'], dm['k'], dm['L'], M, N, 1, sk, dm['grid'])
        elif dm['k_alt'] == 0:
            if M == 256:
                ext.launch_dense_multi_tb(dm['packed'], dm['su'], xrot, dm['sv'], dm['dout'],
                                          self.partials, dm['k'], 0, dm['L'], dm['logn'],
                                          dm['lut'], M, N, 8, 104, 2)
                ext.launch_dense_epilogue(self.partials, dm['su'], dm['dout'], out, M, 104)
            else:
                ext.launch_dense_multi_tb(dm['packed'], dm['su'], xrot, dm['sv'], dm['dout'],
                                          self.partials, dm['k'], 0, dm['L'], dm['logn'],
                                          dm['lut'], M, N, 8, 16, 2)
                ext.launch_dense_epilogue(self.partials, dm['su'], dm['dout'], out, M, 16)
        else:
            ext.launch_dense_multi_tb(dm['packed'], dm['su'], xrot, dm['sv'], dm['dout'],
                                      self.partials, dm['k'], dm['k_alt'], dm['L'], dm['logn'],
                                      dm['lut'], M, N, 8, 16, 2)
            ext.launch_dense_epilogue(self.partials, dm['su'], dm['dout'], out, M, 16)
        return out

    def _linear_dual(self, xrot, dmA, dmB, outA, outB):
        if (dmA.get('direct') and dmB.get('direct') and dmA['k'] == dmB['k'] and
                dmA['L'] == dmB['L'] and dmA['M'] == dmB['M'] and dmA['N'] == dmB['N'] and
                dmA['sk'] == dmB['sk'] and dmA['grid'] == dmB['grid']):
            ext = self.gemv[dmA['logn']]
            ext.launch_dense_lds64_dual(dmA['packed'], dmB['packed'], xrot, dmA['sv'], dmB['sv'],
                                        self.partials_a, self.partials_b, dmA['tab'],
                                        dmA['k'], dmA['L'], dmA['M'], dmA['N'], dmA['sk'], dmA['grid'])
            ext.launch_dense_lds64_epi_dual(self.partials_a, dmA['su'], dmA['dout'], outA,
                                            self.partials_b, dmB['su'], dmB['dout'], outB,
                                            dmA['M'], dmA['sk'])
        else:
            self._linear(xrot, dmA, outA)
            self._linear(xrot, dmB, outB)
        return outA, outB

    def prepare_lm_input(self, h, MR=1):
        """Rotate normalized hidden for the rotated-domain INT4 base (base residual stays original-domain)."""
        if not getattr(self, 'lm_hwres_rot', False):
            return h
        MR = int(MR)
        if MR == 1:
            buf = self.b_lmrot
            if buf is None:
                buf = torch.empty(self.H, dtype=torch.float32, device=self.dev)
                self.b_lmrot = buf
            self.ext.muse_had512(h, self.lm_rot_signs, buf, self.H)
            return buf
        if self.ext_mr is None:
            self.ext_mr = get_muse_mr_ext(self._mr_build_dir)
        if getattr(self, 'mr_lmrot', None) is None:
            self.mr_lmrot = torch.empty((16, self.H), dtype=torch.float32, device=self.dev)
        buf = self.mr_lmrot[:MR]
        self.ext_mr.muse_had512_r(h, self.lm_rot_signs, buf, MR, self.H)
        return buf

    def apply_lm_hwres(self, x, logits, MR):
        if getattr(self, 'lm_hwres', False):
            self.ext.muse_lmhead_hwres_add(x, self.lm_res_cols, self.lm_res_signs,
                                           self.lm_res_rscale, self.lm_res_xres,
                                           logits, self.V, int(MR), self.H)

    def _forward_ops(self):
        cfg = self.cfg; H = self.H; dev = self.dev
        ext = self.ext
        xcur = self.b_h
        if not self.embed_host:
            ext.muse_embed(self.embed, self.tok, xcur, H)
        ext.muse_rmsnorm(xcur, self.final_norm, xcur, H, cfg.rms_norm_eps, 2)
        for lay in self.layers:
            L = lay['L']; m = lay['mat']; nrm = lay['norms']
            ext.muse_norm_had512(xcur, nrm['input_ln'], self.signs[H], self.b_xrot, H, cfg.rms_norm_eps)
            self._linear_dual(self.b_xrot, m['q'], m['agate'], self.b_q, self.b_gate)
            self._linear(self.b_xrot, m['k'], self.b_k)
            self._linear(self.b_xrot, m['v'], self.b_v)
            ext.muse_kv_write(self.b_k, self.b_v, self.inv_freq, lay['kc'], lay['vc'],
                              lay['ks'], lay['vs'], self.pos, 1 if lay['local'] else 0,
                              self.kv_mode, 2048 if lay['local'] else self.max_ctx, cfg.rms_norm_eps)
            if self.use_wmma_attn and self.kv_mode == 0:
                self.ext_wmma.muse_attn_wmma_launch(
                    self.b_q, self.b_gate, lay['kc'], lay['vc'], self.inv_freq, self.b_attn,
                    self.attn_pacc, self.attn_pml, self.attn_qh, self.attn_qlo, self.pos,
                    1 if lay['local'] else 0, self.kv_mode, cfg.rms_norm_eps,
                    cfg.qk_scale_factor, self.max_ctx, self.wmma_qsplit, self.wmma_psplit)
            else:
                ext.muse_attn_split(self.b_q, self.b_gate, lay['kc'], lay['vc'], lay['ks'], lay['vs'],
                                    self.inv_freq, self.b_attn, self.attn_pacc, self.attn_pml, self.pos,
                                    1 if lay['local'] else 0, self.kv_mode, cfg.rms_norm_eps,
                                    cfg.qk_scale_factor)
            ext.muse_had2048(self.b_attn, self.signs[4096], self.b_xrot, 4096)
            self._linear(self.b_xrot, m['o'], self.b_o)
            xnext = self.b_h2 if xcur is self.b_h else self.b_h
            ext.muse_postnorm_add_prenorm_had512(self.b_o, nrm['post_attn_ln'], xcur,
                                                 nrm['pre_ffn_ln'], self.signs[H], xnext,
                                                 self.b_xrot, H, cfg.post_norm_eps, cfg.rms_norm_eps)
            self._linear_dual(self.b_xrot, m['mgate'], m['mup'], self.b_mg, self.b_mu)
            ext.muse_silu_had512(self.b_mg, self.b_mu, self.signs[self.inter], self.b_xrot, self.inter)
            self._linear(self.b_xrot, m['mdown'], self.b_md)
            ext.muse_postnorm_add(self.b_md, nrm['post_ffn_ln'], xnext, H, cfg.post_norm_eps)
            xcur = xnext
            if self.capture_taps and L in self._tap_index:
                self.tap_dev[self._tap_index[L]].copy_(xcur)
        ext.muse_rmsnorm(xcur, self.final_norm, self.b_norm, H, cfg.rms_norm_eps, 0)
        hq = self.prepare_lm_input(self.b_norm, 1)
        ext.muse_lmhead_int6_v2(self.lm_payload, self.lm_scales, hq, self.logits_raw, self.V, 1)
        self.apply_lm_hwres(self.b_norm, self.logits_raw, 1)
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
        dev = self.dev; H = self.H; V = self.V; inter = self.inter; MRMAX = 16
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
        self.mr_lds_partials = torch.empty(16 * 64 * max(19968, H) + 1024, dtype=torch.float32, device=dev)
        self.mr_attn_pacc = torch.empty(8 * 32 * 16 * 128, dtype=torch.float32, device=dev)
        self.mr_attn_pml = torch.empty(8 * 32 * 16 * 2, dtype=torch.float32, device=dev)
        # exp148 WMMA MR attention (64 split blocks/token, fp16 hi+lo Q/P)
        self.mr_wmma_pacc = torch.zeros(16 * 32 * 64 * 128, dtype=torch.float32, device=dev)
        self.mr_wmma_pml = torch.empty(16 * 32 * 64 * 2, dtype=torch.float32, device=dev)
        self.mr_wmma_qh = torch.empty((16, 32, 128), dtype=torch.float16, device=dev)
        self.mr_wmma_qlo = torch.empty((16, 32, 128), dtype=torch.float16, device=dev)
        self.mr_xp = torch.empty((max(33280, 19968, H) // 2 * 16 + 64,), dtype=torch.int32, device=dev)
        self.mr_tmp_k = [torch.zeros((MRMAX, 2, self.cfg.head_dim), dtype=torch.uint16, device=dev)
                         for _ in range(self.cfg.n_layers)]
        self.mr_tmp_v = [torch.zeros_like(t) for t in self.mr_tmp_k]
        self.mr_logits = torch.zeros((MRMAX, V), dtype=torch.float32, device=dev)
        self.mr_lmrot = torch.empty((MRMAX, H), dtype=torch.float32, device=dev) if getattr(self, 'lm_hwres_rot', False) else None
        self.mr_tap = torch.zeros((5, MRMAX, H), dtype=torch.bfloat16, device=dev)
        self.mr_pos = torch.zeros(1, dtype=torch.int32, device=dev)
        self._mr_pos_cpu = torch.zeros(1, dtype=torch.int32).pin_memory()
        self._mr_h_cpu = torch.zeros((MRMAX, H), dtype=torch.float32).pin_memory()
        self.mr_pos_val = 0
        return self.ext_mr

    def _mr_linear(self, xrot, dm, out, MR):
        M, N = dm['M'], dm['N']
        if int(MR) == 16 and (dm.get('direct') or dm.get('k_alt', 0) != 0):
            # direct/fractional kernels are capped at MR=8; run two zero-spill MR8 passes
            self._mr_linear(xrot[:8], dm, out[:8], 8)
            self._mr_linear(xrot[8:16], dm, out[8:16], 8)
            return out
        sk, grid = _select_cfg(M, N, dm['packed'].numel() * dm['packed'].element_size(),
                               MR=MR, direct=bool(dm.get('direct')))
        part = self.mr_lds_partials[:MR * sk * M]
        extg = self.gemv[dm['logn']]
        extg.launch_dense_prep_xp(xrot, dm['sv'], self.mr_xp, MR, N)
        if dm.get('direct'):
            extg.launch_dense_lds64_mr(dm['packed'], dm['su'], self.mr_xp, dm['dout'], out,
                                       part, dm['tab'], dm['k'], dm['L'], M, N, MR, sk, grid)
        elif dm['k_alt'] == 0:
            extg.launch_dense_lut4k_mr(dm['packed'], dm['su'], self.mr_xp, dm['dout'], out,
                                       part, dm['lut'], M, N, MR, sk, grid)
        else:
            extg.launch_dense_frac_mr(dm['packed'], dm['su'], self.mr_xp, dm['dout'], out,
                                      part, dm['lut'], dm['k'], dm['k_alt'], dm['L'],
                                      M, N, MR, sk, grid)
        return out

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
            if self.use_wmma_attn and self.kv_mode == 0 and MR <= 16:
                # exp165: v2 WMMA MR attention reads uncommitted new rows directly from
                # mr_tmp_k/v; KV cache commit is deferred to commit_mr_batch(P) after
                # verification. This fixes local sliding-window ring wrap corruption
                # (future rows overwriting past slots before earlier rows attend) and
                # matches K=0 target logits at all contexts.
                self.ext_wmma.muse_attn_wmma_mr_v2_launch(
                    self.mr_q, self.mr_gate, lay['kc'], lay['vc'],
                    self.mr_tmp_k[L], self.mr_tmp_v[L], self.inv_freq,
                    self.mr_attn, self.mr_wmma_pacc, self.mr_wmma_pml,
                    self.mr_wmma_qh, self.mr_wmma_qlo, self.mr_pos, local,
                    self.kv_mode, cfg.rms_norm_eps, cfg.qk_scale_factor,
                    self.max_ctx, self.wmma_qsplit, self.wmma_psplit, MR)
            else:
                ext.muse_attn_mr_split(self.mr_q, self.mr_gate, lay['kc'], lay['vc'],
                                       self.mr_tmp_k[L], self.mr_tmp_v[L], self.inv_freq,
                                       self.mr_attn, self.mr_attn_pacc, self.mr_attn_pml,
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
        hq = self.prepare_lm_input(self.mr_norm, MR)
        ext.muse_lmhead_int6_v2(self.lm_payload, self.lm_scales, hq,
                                self.mr_logits, self.V, MR)
        self.apply_lm_hwres(self.mr_norm, self.mr_logits, MR)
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
        assert 1 <= n <= 16
        if n == 1:
            # single-row graph path is used for n==1 by callers
            raise ValueError('batch_forward requires n>=2')
        tpl = 2 if n <= 2 else (4 if n <= 4 else (8 if n <= 8 else 16))
        if tpl not in self.mr_graphs:
            self.capture_mr_graphs((tpl,))
        if self.embed_cpu is None:
            raise RuntimeError('batch_forward requires embed_host=True')
        # exp165: one vectorized CPU gather + one H2D copy (was n Python row copies).
        if n == 1:
            self._mr_h_cpu[0].copy_(self.embed_cpu[int(token_ids[0])])
        else:
            idx = torch.tensor([int(x) for x in token_ids], dtype=torch.long)
            self._mr_h_cpu[:n].copy_(self.embed_cpu.index_select(0, idx).float())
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
