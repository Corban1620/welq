"""exp119 Part B: Qwen4-35B-A3B packed WELQ+INT6 live decode engine (gfx1201).

Loads the surgical v119/v118 packed checkpoint directly into GPU-resident packed tensors
(no BF16 unpack of WELQ matrices) and reuses the audited Col256 dense/fused-MoE HIP
kernels plus a new coalesced INT6 had2048 lm_head + blocked pre-WHT HIP extension.
Complex activation/GDN/QSA/PLE/HC math uses the Qwen4 reference modules with a static
KV/recurrent cache; Engram stays host-RAM mmap decoded on demand.
"""
from __future__ import annotations
import sys, os, json, math, time, gc, struct
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt119/scripts'))
import numpy as np
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load as _cpp_load

V119 = ROOT / 'exp_opt119/work/welq_qwen4_35b_12gb_v119'
V118 = ROOT / 'exp_opt118/work/welq_qwen4_35b_12gb_v118'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())

_EXT_ENG = None
_EXT_GEMV = {}
_LUTS = {}
_SIGNS = {}
_GM_H2048 = None


def get_engine_ext():
    global _EXT_ENG
    if _EXT_ENG is None:
        bd = Path(os.environ.get('WELQ_Q4_ENGINE_BUILD', str(ROOT / 'exp_opt119/work/extbuild_qwen4_engine')))
        bd.mkdir(parents=True, exist_ok=True)
        _EXT_ENG = _cpp_load(name='qwen4_engine_kernels', sources=[str(ROOT / 'welq/kernels/qwen4_engine_kernels.hip')],
                             extra_cuda_cflags=['-O3', '--offload-arch=gfx1201'], build_directory=str(bd), verbose=False)
    return _EXT_ENG


def get_gemv(n_lut):
    from welq.kernels.col256_gemv import get_gemv_ext
    if n_lut not in _EXT_GEMV:
        logn = int(round(math.log2(n_lut)))
        bd = Path(os.environ.get('WELQ_Q4_GEMV_BUILD', str(ROOT / 'exp_opt119/work'))) / f'extbuild_gemv_logn{logn}'
        _EXT_GEMV[n_lut] = get_gemv_ext(n_lut, build_dir=str(bd))
    return _EXT_GEMV[n_lut]


def get_lut(k, L, n_lut, device):
    key = (int(k), int(L), int(n_lut))
    if key not in _LUTS:
        from welq.codebooks.col256 import make_emit
        emit, lut = make_emit(int(k), int(L), int(n_lut))
        t = torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(device)
        _LUTS[key] = t
    return _LUTS[key]


def signs(n, device):
    key = (int(n), str(device))
    if key not in _SIGNS:
        from welq.quant.moe_quant import deterministic_signs
        _SIGNS[key] = deterministic_signs(int(n), device=device).contiguous()
    return _SIGNS[key]


class PackedWelqLinear(nn.Module):
    def __init__(self, e, alpha=1.0, device='cuda:0'):
        super().__init__()
        self.device = torch.device(device)
        self.M = int(e['M']); self.N = int(e['N']); self.k = int(e['k']); self.L = int(e['L'])
        self.n_lut = int(e['n_lut']); self.logn = int(round(math.log2(self.n_lut)))
        packed = e['packed'].contiguous().to(self.device).reshape(-1).contiguous()
        self.register_buffer('packed', packed)
        su = e['su'].float().reshape(-1)
        Delta = float(e['Delta'].float().reshape(-1)[0].item())
        su_k = (su * Delta * float(alpha)).to(self.device, dtype=torch.float32).contiguous()
        self.register_buffer('su_k', su_k)
        self.register_buffer('sv', e['sv'].float().reshape(-1).to(self.device).contiguous())
        self.register_buffer('dout', signs(self.M, self.device))
        self.register_buffer('din', signs(self.N, self.device))
        self.lut = get_lut(self.k, self.L, self.n_lut, self.device)
        self.blk = int(_choose_blk(self.N))
        self.ext = get_gemv(self.n_lut)
        self.xrot = torch.empty(self.N, dtype=torch.float32, device=self.device)
        self.obuf = torch.empty(self.M, dtype=torch.float32, device=self.device)

    def _one(self, x):
        xf = x.reshape(self.N).float()
        get_engine_ext().prewht(xf, self.din, self.xrot, self.blk)
        self.ext.launch_dense_multi(self.packed, self.su_k, self.xrot, self.sv, self.dout,
                                    self.obuf, self.k, self.L, self.logn, self.lut,
                                    self.M, self.N, 8, 1)
        return self.obuf.to(x.dtype)

    def forward(self, x):
        lead = x.shape[:-1]; N = self.N; M = self.M
        if x.numel() // N == 1:
            return self._one(x.reshape(N)).reshape(*lead, M)
        xf = x.reshape(-1, N)
        outs = [self._one(xf[i]) for i in range(xf.shape[0])]
        return torch.stack(outs, 0).reshape(*lead, M)


def _choose_blk(N):
    from welq.quant.moe_quant import choose_blk
    return choose_blk(N)


class PackedInt8Linear(nn.Module):
    def __init__(self, e, device='cuda:0'):
        super().__init__()
        self.M = int(e['M']); self.N = int(e['N']); self.device = torch.device(device)
        self.register_buffer('q', e['q'].to(self.device, dtype=torch.int8).contiguous())
        self.register_buffer('scale', e['scale'].float().reshape(-1).to(self.device).contiguous())

    def forward(self, x):
        lead = x.shape[:-1]; N = self.N
        xf = x.reshape(-1, N).float()
        w = (self.q.float() * self.scale[:, None]).to(torch.bfloat16)
        y = (xf.to(torch.bfloat16) @ w.t())
        return y.to(x.dtype).reshape(*lead, self.M)


class PackedExperts(nn.Module):
    def __init__(self, ex, alpha_gu, alpha_dn, device='cuda:0'):
        super().__init__()
        self.device = torch.device(device)
        self.groups = []
        self.local_of = []
        self.rate_of = torch.zeros(256, dtype=torch.long, device=self.device)
        self.din2048 = signs(2048, device); self.din512 = signs(512, device)
        self.dout1024 = signs(1024, device); self.dout2048 = signs(2048, device)
        self.top8 = torch.arange(8, dtype=torch.int32, device=device)
        # collect rate groups by gateup keys; down keys should match
        rates = sorted(ex['gateup'].keys(), key=lambda s: float(s))
        for r, rate in enumerate(rates):
            gu = ex['gateup'][rate]; dn = ex['down'][rate]
            ids = [int(x) for x in gu['expert_ids']]
            assert ids == [int(x) for x in dn['expert_ids']]
            E = len(ids)
            k = int(gu['k']); L = int(gu['L']); n_lut = int(gu['n_lut'])
            assert int(dn['k']) == k and int(dn['L']) == L and int(dn['n_lut']) == n_lut
            ids_t = torch.tensor(ids, dtype=torch.long, device=self.device)
            self.rate_of[ids_t] = r
            loc = torch.zeros(256, dtype=torch.long, device=self.device)
            loc[ids_t] = torch.arange(E, dtype=torch.long, device=self.device)
            self.local_of.append(loc)
            ag = torch.tensor([alpha_gu[i] for i in ids], dtype=torch.float32, device=self.device)
            ad = torch.tensor([alpha_dn[i] for i in ids], dtype=torch.float32, device=self.device)
            g = dict(E=E, k=k, L=L, n_lut=n_lut, logn=int(round(math.log2(n_lut))),
                     packed=gu['packed'].contiguous().to(self.device),
                     su_k=(gu['su'].float().to(self.device) * gu['Delta'].float().to(self.device)[:, None] * ag[:, None]).contiguous(),
                     sv=gu['sv'].float().reshape(E, -1).to(self.device).contiguous(),
                     dn_packed=dn['packed'].contiguous().to(self.device),
                     dn_su_k=(dn['su'].float().to(self.device) * dn['Delta'].float().to(self.device)[:, None] * ad[:, None]).contiguous(),
                     dn_sv=dn['sv'].float().reshape(E, -1).to(self.device).contiguous(),
                     lut=get_lut(k, L, n_lut, self.device), ext=get_gemv(n_lut))
            g['xrot_shared'] = torch.empty(2048, dtype=torch.float32, device=self.device)
            g['xrot_gu'] = torch.empty((8, 2048), dtype=torch.float32, device=self.device)
            g['y_gu'] = torch.empty((8, 1024), dtype=torch.float32, device=self.device)
            g['xr_down'] = torch.empty((8, 512), dtype=torch.float32, device=self.device)
            g['y_part'] = torch.empty((8, 2048), dtype=torch.float32, device=self.device)
            g['y_out'] = torch.empty(2048, dtype=torch.float32, device=self.device)
            self.groups.append(g)

    def _one(self, hs, sel, wts):
        x = hs.reshape(1, 2048).float()
        ids = sel.reshape(-1).to(torch.long)
        w = wts.reshape(-1).float()
        ytot = torch.zeros((1, 2048), dtype=torch.float32, device=self.device)
        for r, g in enumerate(self.groups):
            loc = self.local_of[r][ids]
            match = (self.rate_of[ids] == r)
            wr = torch.where(match, w, torch.zeros_like(w)).contiguous()
            gu_p = g['packed'].index_select(0, loc).contiguous()
            gu_su = g['su_k'].index_select(0, loc).contiguous()
            gu_sv = g['sv'].index_select(0, loc).contiguous()
            dn_p = g['dn_packed'].index_select(0, loc).contiguous()
            dn_su = g['dn_su_k'].index_select(0, loc).contiguous()
            dn_sv = g['dn_sv'].index_select(0, loc).contiguous()
            g['ext'].launch_moe_layer(gu_p, gu_su, gu_sv, dn_p, dn_su, dn_sv,
                                      self.din2048, self.din512, self.dout1024, self.dout2048,
                                      g['lut'], self.top8, wr, x,
                                      g['xrot_shared'], g['xrot_gu'], g['y_gu'], g['xr_down'],
                                      g['y_part'], g['y_out'], g['k'], g['L'], g['logn'], 8, 8)
            ytot = ytot + g['y_out'][None, :]
        return ytot.to(hs.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] == 1:
            return self._one(hidden_states, top_k_index, top_k_weights).reshape(1, 2048)
        outs = [self._one(hidden_states[i], top_k_index[i], top_k_weights[i]) for i in range(hidden_states.shape[0])]
        return torch.cat(outs, 0)


class EngineNgEmbedding(nn.Module):
    """Host-RAM full-table mmap lookup + exact NF4/Had128 decode for Qwen4 PLE."""
    ROWS_TOTAL = 160_003_584
    def __init__(self, ckpt_dir, device='cuda:0'):
        super().__init__()
        self.device = torch.device(device)
        # dummy .weight to satisfy Qwen4MoeTextNGramEmbedding execution_device probe
        self.register_buffer('weight', torch.zeros(1, dtype=torch.bfloat16, device=self.device))
        p = Path(ckpt_dir) / 'engram_had128_nf4.bin'
        if not p.exists():
            p = V118 / 'engram_had128_nf4.bin'
        self.table = np.memmap(str(p), dtype=np.uint8, mode='r', shape=(self.ROWS_TOTAL, 66))
        lut = Path(ckpt_dir) / 'engram_nf4_lut.bin'
        if not lut.exists(): lut = V118 / 'engram_nf4_lut.bin'
        raw = open(lut, 'rb').read()
        self.levels = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        assert self.levels.shape == (16,)
        from welq.quant.engram_codec import had128_matrix
        self.H = had128_matrix('cpu', torch.float32).numpy()

    @torch.no_grad()
    def forward(self, ngram_ids):
        ids_np = ngram_ids.detach().to('cpu', torch.int64).reshape(-1).numpy()
        rows = np.asarray(self.table[ids_np])  # [n,66] uint8
        n = rows.shape[0]
        codes = rows[:, :64]
        idx = np.empty((n, 128), dtype=np.int64)
        idx[:, 0::2] = codes & 0x0F
        idx[:, 1::2] = (codes >> 4) & 0x0F
        sb = np.ascontiguousarray(rows[:, 64:66]).view(np.float16).reshape(n).astype(np.float32)
        y = self.levels[idx] * sb[:, None]
        y = y @ self.H
        t = torch.from_numpy(y).to(device=self.device, dtype=torch.bfloat16)
        return t.reshape(*ngram_ids.shape, 128)


class Qwen4Engine:
    def __init__(self, ckpt_dir=V119, device='cuda:0', dtype=torch.bfloat16, verbose=True):
        self.ckpt_dir = Path(ckpt_dir); self.device = torch.device(device); self.dtype = dtype
        self.t0 = time.time()
        from transformers import AutoConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRotaryEmbedding)
        root_cfg = AutoConfig.from_pretrained(str(BASE), trust_remote_code=True)
        config = root_cfg.text_config if hasattr(root_cfg, 'text_config') and root_cfg.text_config is not None else root_cfg
        config._attn_implementation = 'eager'
        self.config = config
        with torch.device('meta'):
            self.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=config)
        self.rotary_emb.to_empty(device=self.device)
        inv, scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config)
        self.rotary_emb.inv_freq = inv.to(self.device, dtype=self.dtype)
        self.rotary_emb.original_inv_freq = inv.clone().to(self.device, dtype=self.dtype)
        self.rotary_emb.attention_scaling = scale
        # sidecar
        sc_path = self.ckpt_dir / 'delta_scale_sidecar.json'
        side = json.load(open(sc_path)) if sc_path.exists() else None
        # embed
        emb_path = self.ckpt_dir / 'embed_tokens.bin'
        mm = np.memmap(str(emb_path), dtype=np.uint16, mode='r', shape=(248320, 2048))
        self.embed = torch.from_numpy(np.asarray(mm).copy()).view(torch.bfloat16).to(self.device).contiguous()
        # lm_head packed payload + scales
        lm_meta = json.load(open(self.ckpt_dir / 'lm_head_meta.json'))
        lm_path = Path(lm_meta['file']) if Path(lm_meta['file']).exists() else (self.ckpt_dir / 'lm_head_int6.bin')
        with open(lm_path, 'rb') as fh:
            raw = fh.read()
        self.V = int(lm_meta['rows']); self.Hdim = int(lm_meta['cols'])
        self.lm_payload = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8, count=int(lm_meta['payload_bytes'])).copy()).reshape(self.V, -1).to(self.device).contiguous()
        self.lm_scales = torch.from_numpy(np.frombuffer(raw, dtype=np.float16, count=self.V, offset=int(lm_meta['scales_offset'])).copy()).to(self.device).contiguous()
        self.lm_din = torch.ones(self.Hdim, dtype=torch.float32, device=self.device)
        self.lm_xrot = torch.empty(self.Hdim, dtype=torch.float32, device=self.device)
        self.lm_logits = torch.empty(self.V, dtype=torch.float32, device=self.device)
        # mixer fixed exact BF16
        fixed = torch.load(str(self.ckpt_dir / 'fixed_text.pt'), map_location='cpu', weights_only=False)['tensors']
        with torch.device('meta'):
            mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
        sd = {k: v.to(self.device) for k, v in fixed.items()}
        miss, unexp = mixer.load_state_dict(sd, strict=False, assign=True)
        assert not unexp and not miss, (miss, unexp)
        self.mixer = mixer.eval()
        del fixed, sd
        # layers
        self.layers = []
        weight_map = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
        for L in range(40):
            ld = torch.load(str(self.ckpt_dir / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
            with torch.device('meta'):
                layer = Qwen4MoeTextDecoderLayer(config, L)
            raw_sd = {}
            repl = []
            for rel, e in ld['tensors'].items():
                if e['kind'] == 'raw':
                    raw_sd[rel] = e['tensor'].to(self.device)
                    if raw_sd[rel].is_floating_point():
                        raw_sd[rel] = raw_sd[rel].to(self.dtype)
                else:
                    repl.append((rel, e))
            miss, unexp = layer.load_state_dict(raw_sd, strict=False, assign=True)
            assert not unexp, (L, unexp[:5])
            for rel, e in repl:
                path = rel[:-7] if rel.endswith('.weight') else rel
                if e['kind'] == 'welq':
                    alpha = 1.0
                    if side: alpha = float(side.get('dense', {}).get(str(L), {}).get(rel, 1.0))
                    mod = PackedWelqLinear(e, alpha=alpha, device=self.device)
                elif e['kind'] == 'int8':
                    mod = PackedInt8Linear(e, device=self.device)
                else:
                    raise ValueError(e['kind'])
                self._set_sub(layer, path, mod)
            ag = [1.0] * 256; ad = [1.0] * 256
            if side:
                ex_s = side.get('experts', {}).get(str(L), {})
                if 'gateup' in ex_s: ag = ex_s['gateup']
                if 'down' in ex_s: ad = ex_s['down']
            layer.mlp.experts = PackedExperts(ld['experts'], ag, ad, device=self.device)
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = EngineNgEmbedding(self.ckpt_dir, device=self.device)
            bad = [n for n, p in layer.named_parameters() if p.device.type == 'meta']
            bad += [n for n, b in layer.named_buffers() if b.device.type == 'meta']
            assert not bad, (L, bad[:5])
            layer = layer.eval()
            self.layers.append(layer)
            del ld, raw_sd
            gc.collect(); torch.cuda.empty_cache()
            if verbose and (L % 8 == 7 or L == 39):
                print(f'Q4ENGINE loaded layer {L} elapsed {time.time()-self.t0:.1f}s vram {torch.cuda.memory_allocated()/2**30:.3f} GiB', flush=True)
        self.load_s = round(time.time() - self.t0, 2)

    @staticmethod
    def _set_sub(mod, path, new):
        parts = path.split('.')
        parent = mod
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], new)

    def make_cache(self, max_len):
        from transformers.cache_utils import StaticCache
        return StaticCache(config=self.config, max_batch_size=1, max_cache_len=int(max_len))

    @torch.no_grad()
    def step(self, token_id, pos, cache, compute_logits=True):
        from transformers.masking_utils import create_compression_mask
        tok = torch.tensor([[int(token_id)]], dtype=torch.long, device=self.device)
        emb = torch.nn.functional.embedding(tok, self.embed)  # [1,1,2048] bf16
        hidden = emb.repeat(1, 1, self.config.hc_count)
        pos_ids = torch.full((4, 1, 1), int(pos), dtype=torch.long, device=self.device)[1:]
        pe = self.rotary_emb(emb, pos_ids)
        am = torch.ones((1, int(pos) + 1), dtype=torch.long, device=self.device)
        comp_mask = create_compression_mask(config=self.config, inputs_embeds=emb, attention_mask=am,
                                            cache=cache, layer_idx=3)
        cp = torch.tensor([int(pos)], dtype=torch.long, device=self.device)
        for li, layer in enumerate(self.layers):
            hidden = layer(hidden, position_embeddings=pe, attention_mask=comp_mask, conv_mask=None,
                           cache=cache, ple_input_ids=tok, cache_position=cp)
        hidden = self.mixer(hidden)
        x = hidden.reshape(self.Hdim).to(torch.bfloat16)
        if not compute_logits:
            return x, None
        ext = get_engine_ext()
        ext.prewht(x.float(), self.lm_din, self.lm_xrot, 2048)
        ext.lmhead_int6(self.lm_payload, self.lm_scales, self.lm_xrot, self.lm_logits, self.V, self.Hdim)
        return x, self.lm_logits

    @torch.no_grad()
    def generate_greedy(self, prompt_ids, max_new=32, max_len=None, return_logits_first=False):
        max_len = int(max_len or (len(prompt_ids) + max_new + 4))
        cache = self.make_cache(max_len)
        pos = 0
        last_logits = None
        first_hidden = None; first_logits = None
        for tid in prompt_ids:
            x, last_logits = self.step(int(tid), pos, cache, compute_logits=(pos == len(prompt_ids) - 1))
            if pos == 0:
                first_hidden = x
            pos += 1
        if return_logits_first:
            first_logits = last_logits.clone()
        out = []
        cur = int(last_logits.argmax().item())
        out.append(cur)
        for _ in range(max_new - 1):
            x, last_logits = self.step(cur, pos, cache, compute_logits=True)
            pos += 1
            cur = int(last_logits.argmax().item())
            out.append(cur)
        return out, dict(first_hidden=first_hidden, first_logits=first_logits)
