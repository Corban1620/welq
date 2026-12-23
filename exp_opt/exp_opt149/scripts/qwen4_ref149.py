"""exp149 exact FP32 reference runner for zero-pickle safetensors checkpoints
(with fractional 2.25/2.75 and 3.5/4.0 expert rates)."""
from __future__ import annotations
import sys, json, math, gc, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt118/scripts'),
                str(ROOT / 'exp_opt/exp_opt125/scripts')]
import numpy as np
import torch
import common149 as C
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRotaryEmbedding,
    create_compression_mask, create_recurrent_attention_mask)
from welq.codebooks.col256 import packed_to_words_frac, make_emit
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import decode_U_batch, choose_blk, deterministic_signs
from packed118 import packed_to_words_np
from welq.io.checkpoint import is_safetensors_dir, load_struct_safetensors

DEV = 'cuda:0'
ROWS_TOTAL = 160_003_584
_C = {}


@torch.no_grad()
def decode_welq_v2_float(e, device=DEV):
    M = int(e['M']); N = int(e['N']); nt = M // 256; k = int(e['k']); k2 = int(e.get('k_alt', 0) or 0)
    L = int(e['L']); nl = int(e['n_lut']); tb = int(e.get('tb_mode', 0) or 0); bpw = float(e.get('bpw', k / 2.0))
    E = int(e['packed'].shape[0])
    if k2 > 0:
        words = packed_to_words_frac(e['packed'].cpu().numpy().astype(np.uint16), E * nt, N, k, k2)
    else:
        words = packed_to_words_np(e['packed'].cpu().numpy(), E * nt, N, k)
    NW = words.shape[-1]
    wf = torch.from_numpy(np.ascontiguousarray(words.reshape(-1, NW)).view(np.int64)).to(device)
    key = (round(bpw, 2), L, nl, tb, k, k2)
    if key not in _C:
        _C[key] = Col256Codec(bpw, L, n_lut=nl, device=device, build_dir=str(C.BD), tb_mode=tb)
    codec = _C[key]
    P = codec.decode_words(wf, tb_mode=tb)
    Vv = P.reshape(E, nt, N, 256).permute(0, 1, 3, 2).reshape(E, M, N) * e['Delta'].to(device).float()[:, None, None]
    ctx = dict(blk=choose_blk(N), blk_out=128, din=deterministic_signs(N, device=device),
               dout=deterministic_signs(M, device=device), sv=e['sv'].to(device, dtype=torch.float32))
    W = decode_U_batch(Vv, e['su'].to(device, dtype=torch.float32), ctx)
    return W


@torch.no_grad()
def decode_layer_state_f32(layer_data, device=DEV, exp_bs=8):
    out = {}
    for rel, e in layer_data['tensors'].items():
        kind = e['kind']
        if kind == 'raw':
            t = e['tensor']
            out[rel] = t.to(device=device, dtype=torch.float32).contiguous() if t.is_floating_point() else t.to(device).contiguous()
        elif kind == 'int8':
            q = e['q'].to(device=device)
            sc = e['scale'].to(device=device, dtype=torch.float32)
            out[rel] = (q.float() * sc.reshape(-1, 1)).contiguous()
        elif kind == 'welq':
            w = decode_welq_v2_float(e, device)
            if w.shape[0] == 1 and tuple(w.shape[1:]) == tuple(e['shape']):
                w = w[0]
            assert tuple(w.shape) == tuple(e['shape']), (rel, w.shape, e['shape'])
            out[rel] = w.float().contiguous()
        else:
            raise ValueError(kind)
    ex = layer_data['experts']
    out_gu = torch.empty((256, 1024, 2048), dtype=torch.float32, device=device)
    out_dn = torch.empty((256, 2048, 512), dtype=torch.float32, device=device)
    for direction, out_t in (('gateup', out_gu), ('down', out_dn)):
        for rate, grp in ex[direction].items():
            ids = [int(x) for x in grp['expert_ids']]; E = len(ids)
            M, N = (1024, 2048) if direction == 'gateup' else (2048, 512)
            for a in range(0, E, exp_bs):
                b = min(E, a + exp_bs); Ee = b - a
                sub = dict(grp)
                sub['packed'] = grp['packed'][a:b]; sub['su'] = grp['su'][a:b]
                sub['sv'] = grp['sv'][a:b]; sub['Delta'] = grp['Delta'][a:b]
                sub['M'] = M; sub['N'] = N; sub['bpw'] = float(rate)
                Wd = decode_welq_v2_float(sub, device)
                for i in range(Ee):
                    out_t[ids[a + i]].copy_(Wd[i])
                del Wd
                torch.cuda.empty_cache()
    out['mlp.experts.gate_up_proj'] = out_gu
    out['mlp.experts.down_proj'] = out_dn
    return out


@torch.no_grad()
def build_ref_layer(config, L, ld, dtype, ngram_module, device=DEV, exp_bs=8):
    sd = decode_layer_state_f32(ld, device=device, exp_bs=exp_bs)
    if dtype == torch.bfloat16:
        sd = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v) for k, v in sd.items()}
    with torch.device('meta'):
        layer = Qwen4MoeTextDecoderLayer(config, L)
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, (L, unexpected[:5])
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = ngram_module
        missing = [m for m in missing if 'ngram_embedding.weight' not in m]
    assert not missing, (L, missing[:5])
    layer = layer.eval()
    del sd
    return layer


class ExactEngramV2Path(torch.nn.Module):
    def __init__(self, bin_path, device=DEV):
        super().__init__()
        self.device = torch.device(device)
        self.weight = torch.empty(0, dtype=torch.float16)
        emit, lut = make_emit(8, 5, 1024)
        pb = np.arange(256, dtype=np.int64)[:, None]; cb = np.arange(256, dtype=np.int64)[None, :]
        Wp = (pb >> 3) | (cb << 5)
        from welq.quant.engram_codec_v2 import had128_np
        self.pair0 = torch.from_numpy(emit[:, 0][Wp].astype(np.float32).copy()).to(self.device)
        self.pair1 = torch.from_numpy(emit[:, 1][Wp].astype(np.float32).copy()).to(self.device)
        self.H = torch.from_numpy(had128_np().copy()).to(self.device)
        self.mm = np.memmap(str(bin_path), dtype=np.uint8, mode='r', shape=(ROWS_TOTAL, 66))

    @torch.no_grad()
    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        ids_np = ngram_ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
        rows = np.asarray(self.mm[ids_np])
        nb = torch.from_numpy(rows[:, :64].astype(np.int64)).to(self.device)
        prev = torch.empty_like(nb); prev[:, 0] = nb[:, -1]; prev[:, 1:] = nb[:, :-1]
        y = torch.stack([self.pair0[prev, nb], self.pair1[prev, nb]], dim=-1).reshape(len(ids_np), 128)
        sc = torch.from_numpy(rows[:, 64:66].copy().view('<f2').astype(np.float32).reshape(-1)).to(self.device)
        out = (y * sc[:, None]) @ self.H
        return out.reshape(*shp, 128)


class RefRunner149:
    def __init__(self, config, ckpt, dtype=torch.float32, exp_bs=8):
        self.config = config; self.ckpt = Path(ckpt); self.dtype = dtype; self.exp_bs = exp_bs
        self.dev = torch.device(DEV)
        self.safe = is_safetensors_dir(self.ckpt)
        ep = (self.ckpt / 'engram_v2.bin') if self.safe else (self.ckpt / 'engram_had128_nf4.bin')
        if not ep.exists(): ep = C.ENG_V2_FULL
        self.ng = ExactEngramV2Path(ep, device=DEV)
        with torch.device('meta'):
            rot = Qwen4MoeTextRotaryEmbedding(config=config)
        self.rot = rot.to_empty(device=DEV)
        inv, scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config)
        fdt = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32
        self.rot.inv_freq = inv.to(device=DEV, dtype=fdt)
        self.rot.original_inv_freq = inv.clone().to(device=DEV, dtype=fdt)
        self.rot.attention_scaling = scale
        self.emb_mm = np.memmap(str(C.V127 / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
        if self.safe:
            nl = load_struct_safetensors(self.ckpt / 'non_layer.safetensors')
            self.fixed = {k: v.clone() for k, v in nl['fixed_text']['tensors'].items()}
            del nl
        else:
            self.fixed = torch.load(str(self.ckpt / 'fixed_text.pt'), map_location='cpu', weights_only=False)['tensors']

    def load_layer(self, L):
        sp = self.ckpt / f'layer_{L:02d}.safetensors'
        if sp.exists():
            return load_struct_safetensors(sp)
        return torch.load(str(self.ckpt / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)

    @torch.no_grad()
    def forward_hidden(self, ids, attention_mask=None):
        config = self.config; dev = self.dev
        ids = ids.to(dev)
        B, T = ids.shape
        am = torch.ones((B, T), dtype=torch.long, device=dev) if attention_mask is None else attention_mask.to(dev)
        emb_np = np.asarray(self.emb_mm[ids.cpu().numpy()]).copy()
        emb = torch.from_numpy(emb_np).view(torch.bfloat16).to(device=dev, dtype=self.dtype)
        conv = create_recurrent_attention_mask(config=config, inputs_embeds=emb, attention_mask=am, cache=None)
        comp = create_compression_mask(config=config, inputs_embeds=emb, attention_mask=am, cache=None)
        ple_ids = ids
        if config.ple_layer_ids and conv is not None:
            eos = config.eos_token_id; eos = eos[0] if isinstance(eos, list) else eos
            ple_ids = torch.where(conv.bool(), ids, eos)
        pos_ids = torch.arange(T, device=dev).view(1, 1, -1).expand(4, B, -1)[1:]
        pe = self.rot(emb, pos_ids)
        hidden = emb.repeat(1, 1, 4).contiguous(); del emb
        for L in range(40):
            ld = self.load_layer(L)
            layer = build_ref_layer(config, L, ld, self.dtype, self.ng, device=DEV, exp_bs=self.exp_bs)
            hidden = layer(hidden, position_embeddings=pe, attention_mask=comp, conv_mask=conv,
                           cache=None, ple_input_ids=ple_ids)
            del layer, ld; gc.collect(); torch.cuda.empty_cache()
            if L % 8 == 7 or L == 39:
                print(f'[ref149 {self.dtype}] L{L} done', flush=True)
        with torch.device('meta'):
            mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
        fdt = torch.bfloat16 if self.dtype == torch.bfloat16 else torch.float32
        sd = {k: v.to(device=DEV, dtype=fdt) for k, v in self.fixed.items()}
        miss, unexp = mixer.load_state_dict(sd, strict=False, assign=True)
        assert not miss and not unexp
        hidden = mixer(hidden)
        return hidden.float().cpu()

    @torch.no_grad()
    def logits_rows(self, hidden, positions, chunk=8192):
        if self.safe:
            from welq.io.checkpoint import load_lm_head_safe
            meta, payload, scales = load_lm_head_safe(self.ckpt)
            meta = dict(meta); V = int(meta['rows']); Hdim = int(meta['cols'])
            payload = payload.numpy()
            if payload.ndim == 2:
                payload = payload.reshape(V, Hdim // 4, 3)
            scales = scales.numpy()
        else:
            meta = json.load(open(self.ckpt / 'lm_head_meta.json'))
            V = int(meta['rows']); Hdim = int(meta['cols'])
            raw = np.memmap(str(self.ckpt / 'lm_head_int6.bin'), dtype=np.uint8, mode='r')
            pb = int(meta['payload_bytes']); so = int(meta['scales_offset'])
            payload = np.asarray(raw[:pb]).reshape(V, Hdim // 4, 3)
            scales = np.frombuffer(raw[so:so + V * 2], dtype=np.float16)
        Hm = torch.ones((1, 1), device=DEV)
        while Hm.shape[0] < Hdim:
            Hm = torch.cat([torch.cat([Hm, Hm], 0), torch.cat([Hm, -Hm], 0)], 1)
        Hm = Hm * (Hdim ** -0.5)
        rows = []
        for b, pos in enumerate(positions):
            h = hidden[b, pos, :].to(DEV, dtype=torch.float32)
            xrot = h @ Hm
            outs = []
            for a in range(0, V, chunk):
                bb = min(V, a + chunk); r = bb - a
                arr = payload[a:bb]
                b0 = arr[:, :, 0].astype(np.int64); b1 = arr[:, :, 1].astype(np.int64); b2 = arr[:, :, 2].astype(np.int64)
                c0 = b0 & 63; c1 = ((b0 >> 6) & 3) | ((b1 & 15) << 2)
                c2 = ((b1 >> 4) & 15) | ((b2 & 3) << 4); c3 = (b2 >> 2) & 63
                q = torch.from_numpy(np.stack([c0, c1, c2, c3], -1).reshape(r, Hdim) - 32).float().to(DEV)
                sf = torch.from_numpy(np.asarray(scales[a:bb], dtype=np.float16)).to(DEV).float()
                deq = (q * sf[:, None]).to(torch.bfloat16).float()
                outs.append((xrot @ deq.T).cpu())
                del q, deq
            rows.append(torch.cat(outs, dim=1).float())
        return rows


def load_config():
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(str(C.BASE), trust_remote_code=True)
    c = cfg.text_config if hasattr(cfg, 'text_config') and cfg.text_config is not None else cfg
    c._attn_implementation = 'eager'
    return c
