"""Exact FP32 qwen4_stream reference builders for exp122 parity (streaming one layer at a time)."""
from __future__ import annotations
import sys, gc, math, json, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt118/scripts'), str(ROOT/'exp_opt/exp_opt119/scripts')]
import numpy as np, torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRotaryEmbedding,
    create_compression_mask, create_recurrent_attention_mask)
from packed118 import BASE, decode_welq_packed_float, decode_int8_packed
from welq.quant.engram_codec import NF4Codec, had128_matrix
from welq.quant.engram_codec_v2 import had128_np
from welq.codebooks.col256 import packed_to_words_frac, make_emit
from packed118 import packed_to_words_np
from welq.quant.codec import Col256Codec
from welq.quant.moe_quant import decode_U_batch, choose_blk, deterministic_signs

DEV = 'cuda:0'
V121 = ROOT/'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
ROWS_TOTAL = 160_003_584

def load_config():
    cfg = AutoConfig.from_pretrained(str(BASE), trust_remote_code=True)
    c = cfg.text_config if hasattr(cfg, 'text_config') and cfg.text_config is not None else cfg
    c._attn_implementation = 'eager'
    return c

class ExactNF4Module(torch.nn.Module):
    def __init__(self, ckpt_dir, mmap_path=None, device=DEV):
        super().__init__()
        self.device = torch.device(device)
        self.weight = torch.empty(0, dtype=torch.float16)
        lut = Path(ckpt_dir)/'engram_nf4_lut.bin'
        levels = torch.from_numpy(np.frombuffer(open(lut, 'rb').read(), dtype=np.float16).astype(np.float32).copy()).to(device)
        self.nf4 = NF4Codec(levels, device=device)
        self.out_dtype = torch.float32
        p = mmap_path if mmap_path is not None else (Path(ckpt_dir)/'engram_had128_nf4.bin').resolve()
        self.mm = np.memmap(str(p), dtype=np.uint8, mode='r', shape=(ROWS_TOTAL, 66))
    @torch.no_grad()
    def forward(self, ngram_ids):
        shp = tuple(ngram_ids.shape)
        ids_np = ngram_ids.detach().cpu().numpy().reshape(-1)
        rows = np.asarray(self.mm[ids_np])
        codes = torch.from_numpy(np.ascontiguousarray(rows[:, :64])).to(self.device)
        sb = torch.from_numpy(np.ascontiguousarray(rows[:, 64:66])).view(torch.float16).reshape(-1).to(self.device)
        dec = self.nf4.decode_packed(codes, sb)  # float32
        return dec.reshape(*shp, 128).to(self.out_dtype)

class ExactEngramV2Module(torch.nn.Module):
    def __init__(self, ckpt_dir, device=DEV):
        super().__init__()
        self.device=torch.device(device)
        self.weight=torch.empty(0,dtype=torch.float16)
        emit,lut=make_emit(8,5,1024)
        pb=np.arange(256,dtype=np.int64)[:,None]; cb=np.arange(256,dtype=np.int64)[None,:]
        Wp=(pb>>3)|(cb<<5)
        self.pair0=torch.from_numpy(emit[:,0][Wp].astype(np.float32).copy()).to(self.device)
        self.pair1=torch.from_numpy(emit[:,1][Wp].astype(np.float32).copy()).to(self.device)
        self.H=torch.from_numpy(had128_np().copy()).to(self.device)
        p=Path(ckpt_dir)/'engram_had128_nf4.bin'
        self.mm=np.memmap(str(p),dtype=np.uint8,mode='r',shape=(ROWS_TOTAL,66))
    @torch.no_grad()
    def forward(self, ngram_ids):
        shp=tuple(ngram_ids.shape)
        ids_np=ngram_ids.detach().cpu().numpy().astype(np.int64).reshape(-1)
        rows=np.asarray(self.mm[ids_np])
        nb=torch.from_numpy(rows[:,:64].astype(np.int64)).to(self.device)
        prev=torch.empty_like(nb); prev[:,0]=nb[:,-1]; prev[:,1:]=nb[:,:-1]
        y=torch.stack([self.pair0[prev,nb],self.pair1[prev,nb]],dim=-1).reshape(len(ids_np),128)
        sc=torch.from_numpy(rows[:,64:66].copy().view('<f2').astype(np.float32).reshape(-1)).to(self.device)
        out=(y*sc[:,None]) @ self.H
        return out.reshape(*shp,128)

_C125={}
_EMIT125={}
@torch.no_grad()
def decode_welq_v2_float(e, device=DEV):
    M=int(e['M']); N=int(e['N']); nt=M//256; k=int(e['k']); k2=int(e.get('k_alt',0) or 0)
    L=int(e['L']); nl=int(e['n_lut']); tb=int(e.get('tb_mode',0) or 0); bpw=float(e.get('bpw',k/2.0))
    E=int(e['packed'].shape[0])
    if k2>0:
        words=packed_to_words_frac(e['packed'].cpu().numpy().astype(np.uint16),E*nt,N,k,k2)
    else:
        words=packed_to_words_np(e['packed'].cpu().numpy(),E*nt,N,k)
    NW=words.shape[-1]
    wf=torch.from_numpy(np.ascontiguousarray(words.reshape(-1,NW)).view(np.int64)).to(device)
    key=(round(bpw,2),L,nl,tb,k,k2)
    if key not in _C125:
        VB='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exp_opt125_work/extbuild_viterbi125'
        _C125[key]=Col256Codec(bpw,L,n_lut=nl,device=device,build_dir=VB,tb_mode=tb)
    codec=_C125[key]
    P=codec.decode_words(wf,tb_mode=tb)
    V=P.reshape(E,nt,N,256).permute(0,1,3,2).reshape(E,M,N)*e['Delta'].to(device).float()[:,None,None]
    ctx=dict(blk=choose_blk(N),blk_out=128,din=deterministic_signs(N,device=device),dout=deterministic_signs(M,device=device),
             sv=e['sv'].to(device,dtype=torch.float32))
    W=decode_U_batch(V,e['su'].to(device,dtype=torch.float32),ctx)
    return W

@torch.no_grad()
def decode_layer_state_f32(layer_data, device=DEV, exp_bs=8, verbose=False):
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
            browser=dict(grp)
            for a in range(0, E, exp_bs):
                b = min(E, a + exp_bs); Ee=b-a
                sub={k:v for k,v in browser.items() if k not in ('packed','su','sv','Delta')}
                sub['packed']=grp['packed'][a:b]; sub['su']=grp['su'][a:b]; sub['sv']=grp['sv'][a:b]; sub['Delta']=grp['Delta'][a:b]
                sub['M']=M; sub['N']=N; sub['bpw']=float(rate)
                Wd=decode_welq_v2_float(sub,device)
                for i in range(Ee):
                    out_t[ids[a+i]].copy_(Wd[i])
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

class RefRunner:
    def __init__(self, config, ckpt=V121, dtype=torch.float32, exp_bs=8):
        self.config = config; self.ckpt = Path(ckpt); self.dtype = dtype; self.exp_bs = exp_bs
        self.dev = torch.device(DEV)
        if (self.ckpt/'engram_nf4_lut.bin').exists():
            self.ng = ExactNF4Module(self.ckpt, device=DEV)
            self.ng.out_dtype = dtype
        else:
            self.ng = ExactEngramV2Module(self.ckpt, device=DEV)
        with torch.device('meta'):
            rot = Qwen4MoeTextRotaryEmbedding(config=config)
        self.rot = rot.to_empty(device=DEV)
        inv, scale = Qwen4MoeTextRotaryEmbedding.compute_default_rope_parameters(config)
        fdt = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32
        self.rot.inv_freq = inv.to(device=DEV, dtype=fdt)
        self.rot.original_inv_freq = inv.clone().to(device=DEV, dtype=fdt)
        self.rot.attention_scaling = scale
        self.emb_mm = np.memmap(str(self.ckpt/'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))

    @torch.no_grad()
    def forward_hidden_layers(self, ids, attention_mask=None):
        # returns list of hidden pre-mixer after each layer + final mixer output
        config=self.config; dev=self.dev; ids=ids.to(dev); B,T=ids.shape
        am=torch.ones((B,T),dtype=torch.long,device=dev) if attention_mask is None else attention_mask.to(dev)
        emb_np=np.asarray(self.emb_mm[ids.cpu().numpy()]).copy()
        emb=torch.from_numpy(emb_np).view(torch.bfloat16).to(device=dev,dtype=self.dtype)
        conv=create_recurrent_attention_mask(config=config,inputs_embeds=emb,attention_mask=am,cache=None)
        comp=create_compression_mask(config=config,inputs_embeds=emb,attention_mask=am,cache=None)
        ple_ids=ids
        if config.ple_layer_ids and conv is not None:
            eos=config.eos_token_id; eos=eos[0] if isinstance(eos,list) else eos
            ple_ids=torch.where(conv.bool(),ids,eos)
        pe=self.rot(emb,torch.arange(T,device=dev).view(1,1,-1).expand(4,B,-1)[1:])
        hidden=emb.repeat(1,1,4).contiguous(); del emb
        hs=[]
        for L in range(40):
            ld=torch.load(str(self.ckpt/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
            layer=build_ref_layer(config,L,ld,self.dtype,self.ng,device=DEV,exp_bs=self.exp_bs)
            hidden=layer(hidden,position_embeddings=pe,attention_mask=comp,conv_mask=conv,cache=None,ple_input_ids=ple_ids)
            hs.append(hidden.float().cpu().clone())
            del layer,ld; gc.collect(); torch.cuda.empty_cache()
        return hs

    @torch.no_grad()
    def forward_hidden(self, ids, attention_mask=None, return_last_h=False):
        """ids [B,T] long CPU/GPU tensor valid tokens contiguous from pos0; pads right with 0 and attention_mask marks valid."""
        config = self.config; dev = self.dev
        ids = ids.to(dev)
        B, T = ids.shape
        if attention_mask is None:
            am = torch.ones((B, T), dtype=torch.long, device=dev)
        else:
            am = attention_mask.to(dev)
        emb_np = np.asarray(self.emb_mm[ids.cpu().numpy()]).copy()
        emb = torch.from_numpy(emb_np).view(torch.bfloat16).to(device=dev, dtype=self.dtype)
        conv = create_recurrent_attention_mask(config=config, inputs_embeds=emb, attention_mask=am, cache=None)
        comp = create_compression_mask(config=config, inputs_embeds=emb, attention_mask=am, cache=None)
        ple_ids = ids
        if config.ple_layer_ids and conv is not None:
            eos = config.eos_token_id
            eos = eos[0] if isinstance(eos, list) else eos
            ple_ids = torch.where(conv.bool(), ids, eos)
        pos_ids = torch.arange(T, device=dev).view(1, 1, -1).expand(4, B, -1)[1:]
        pe = self.rot(emb, pos_ids)
        hidden = emb.repeat(1, 1, 4).contiguous()
        del emb
        for L in range(40):
            ld = torch.load(str(self.ckpt/f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
            layer = build_ref_layer(config, L, ld, self.dtype, self.ng, device=DEV, exp_bs=self.exp_bs)
            hidden = layer(hidden, position_embeddings=pe, attention_mask=comp, conv_mask=conv, cache=None, ple_input_ids=ple_ids)
            del layer, ld; gc.collect(); torch.cuda.empty_cache()
            if L % 8 == 7 or L == 39:
                print(f'[ref {self.dtype}] L{L} done', flush=True)
        with torch.device('meta'):
            mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
        fixed = torch.load(str(self.ckpt/'fixed_text.pt'), map_location='cpu', weights_only=False)['tensors']
        fdt = torch.bfloat16 if self.dtype == torch.bfloat16 else torch.float32
        sd = {k: v.to(device=DEV, dtype=fdt) for k, v in fixed.items()}
        miss, unexp = mixer.load_state_dict(sd, strict=False, assign=True); assert not miss and not unexp
        hidden = mixer(hidden)
        if return_last_h:
            return hidden.float().cpu()
        return hidden.float().cpu()

    @torch.no_grad()
    def logits_rows(self, hidden, positions, chunk=8192):
        """hidden [B,T,2048] CPU float; positions list per batch row -> returns list of [npos,V] fp32 CPU arrays."""
        meta = json.load(open(self.ckpt/'lm_head_meta.json'))
        lm_path = Path(meta['file']) if Path(meta['file']).exists() else (self.ckpt/'lm_head_int6.bin')
        V = int(meta['rows']); Hdim = int(meta['cols'])
        raw = np.memmap(str(lm_path), dtype=np.uint8, mode='r')
        pb = int(meta['payload_bytes']); so = int(meta['scales_offset'])
        payload = np.asarray(raw[:pb]).reshape(V, Hdim//4, 3)
        scales = np.frombuffer(raw[so:so+V*2], dtype=np.float16)
        Hm = torch.ones((1,1), device=DEV)
        while Hm.shape[0] < Hdim:
            Hm = torch.cat([torch.cat([Hm,Hm],0), torch.cat([Hm,-Hm],0)],1)
        Hm = Hm * (Hdim ** -0.5)
        rows = []
        for b, pos in enumerate(positions):
            h = hidden[b, pos, :].to(DEV, dtype=torch.float32)  # [np, Hdim]
            xrot = h @ Hm  # [np,H]
            outs = []
            for a in range(0, V, chunk):
                bb = min(V, a+chunk); r = bb-a
                arr = payload[a:bb]
                b0 = arr[:,:,0].astype(np.int64); b1 = arr[:,:,1].astype(np.int64); b2 = arr[:,:,2].astype(np.int64)
                c0 = b0 & 63; c1 = ((b0>>6)&3) | ((b1&15)<<2); c2 = ((b1>>4)&15) | ((b2&3)<<4); c3 = (b2>>2)&63
                q = torch.from_numpy(np.stack([c0,c1,c2,c3],-1).reshape(r, Hdim) - 32).float().to(DEV)
                sf = torch.from_numpy(np.asarray(scales[a:bb], dtype=np.float16)).to(DEV).float()
                # kernel uses exact bf16-rounded weights at full precision after bf16 rounding
                deq = (q * sf[:, None]).to(torch.bfloat16).float()
                outs.append((xrot @ deq.T).cpu())
                del q, deq
            rows.append(torch.cat(outs, dim=1).float())
        return rows
