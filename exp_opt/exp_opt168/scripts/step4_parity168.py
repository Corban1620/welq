"""exp168 exact-FP32 reference parity: engine K0 logits vs streaming FP32 decoded
checkpoint reference on 64 prompt positions (min cos >= 0.99999 gate)."""
from __future__ import annotations
import os, sys, json, time, math, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
import common168 as C
from sage_quant_ref import load_layer_from_ckpt

DEV = torch.device('cuda:0')


def geom_for(config, emb, rot, am, T, B=1):
    pos4 = torch.arange(T, device=DEV, dtype=torch.long).view(1, 1, -1).expand(4, B, -1)
    mk = dict(config=config, inputs_embeds=emb, attention_mask=am, cache=None, position_ids=pos4[0])
    return dict(causal_mask=create_causal_mask(**mk), recurrent_mask=create_recurrent_attention_mask(**mk),
                position_embeddings=rot(emb, pos4[1:]), text_position_ids=pos4[0])


@torch.no_grad()
def reference_logits(ckpt, ids):
    cfg_root = AutoConfig.from_pretrained(str(ckpt), trust_remote_code=True)
    config = cfg_root.text_config if hasattr(cfg_root, 'text_config') and cfg_root.text_config is not None else cfg_root
    config._attn_implementation = 'eager'
    rot = Qwen3_5MoeTextRotaryEmbedding(config)
    rot.inv_freq = rot.inv_freq.to(DEV, dtype=torch.float32)
    rot.original_inv_freq = rot.original_inv_freq.to(DEV, dtype=torch.float32)
    embed = load_file(str(Path(ckpt) / 'embed_tokens.safetensors'))['embed_tokens.weight'].to(DEV, dtype=torch.float32)
    ids_t = torch.tensor([ids], dtype=torch.long, device=DEV)
    x = F.embedding(ids_t, embed).to(torch.float32).contiguous()
    del embed; gc.collect(); torch.cuda.empty_cache()
    T = len(ids); am = torch.ones((1, T), dtype=torch.long, device=DEV)
    t0 = time.time()
    for L in range(C.N_LAYERS):
        tl = time.time()
        layer = load_layer_from_ckpt(ckpt, L, device=str(DEV), dtype=torch.float32, config=config)
        for pn, p in list(layer.named_parameters()):
            assert p.dtype == torch.float32, (L, pn, p.dtype)
        geom = geom_for(config, x, rot, am, T, 1)
        mask = geom['recurrent_mask'] if config.layer_types[L] == 'linear_attention' else geom['causal_mask']
        out = layer(x, position_embeddings=geom['position_embeddings'], attention_mask=mask,
                    position_ids=geom['text_position_ids'], cache=None, use_cache=False)
        x = out[0] if isinstance(out, tuple) else out
        assert x.dtype == torch.float32
        del layer, geom, out; gc.collect(); torch.cuda.empty_cache()
        print(f'[parity168] ref layer {L} wall={time.time()-tl:.1f}s elapsed={time.time()-t0:.0f}s', flush=True)
    norm = load_file(str(Path(ckpt) / 'final.safetensors'))['norm.weight'].to(DEV, dtype=torch.float32)
    eps = float(getattr(config, 'rms_norm_eps', 1e-6))
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    y = y * (1.0 + norm.float())
    hb = y.reshape(-1, 2048).contiguous()
    lm = load_file(str(Path(ckpt) / 'lm_head.safetensors'))
    q = lm['lm_head.weight'].to(DEV); s = lm['lm_head.scales'].to(DEV, dtype=torch.float32)
    W = (q.float() * s[:, None]).contiguous()
    del lm, q, s, x, y; gc.collect(); torch.cuda.empty_cache()
    logits = torch.empty((hb.shape[0], W.shape[0]), dtype=torch.float32, device=DEV)
    for a in range(0, hb.shape[0], 16):
        b = min(hb.shape[0], a + 16)
        logits[a:b] = torch.matmul(hb[a:b], W.t())
    out = logits.cpu().numpy()
    del hb, W, logits; gc.collect(); torch.cuda.empty_cache()
    return out


@torch.no_grad()
def engine_logits(ckpt, ids, kv_dtype='fp32'):
    from welq.engine.sage_engine import SageEngine
    eng = SageEngine(str(ckpt), device=str(DEV), max_ctx=max(1024, len(ids) + 128),
                     kv_dtype=kv_dtype, verbose=False, load_mtp=False)
    eng.capture_graph(); eng.reset_state()
    rows = []
    for i, tid in enumerate(ids):
        eng.pre_step(int(tid))
        eng._forward_ops()
        torch.cuda.synchronize()
        rows.append(eng.logits.clone().cpu())
        print(f'[parity168] engine token {i}/{len(ids)}', flush=True)
    out = torch.stack(rows, 0).numpy()
    mem = eng.memory()
    del eng; gc.collect(); torch.cuda.empty_cache()
    return out, mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--ntok', type=int, default=64)
    ap.add_argument('--kv-dtype', default='fp32')
    args = ap.parse_args()
    ckpt = C.CKPT[args.tier]
    out_path = C.RES / f'step4_parity168_{args.tier}.jsonl'
    out_path.unlink(missing_ok=True)
    recs = [json.loads(l) for l in open(C.EVAL / 'eval_sage_a15_11domain.jsonl') if l.strip()]
    ids = [int(x) for x in recs[0]['ids'][:args.ntok]]
    assert len(ids) == args.ntok
    t0 = time.time()
    ref = reference_logits(ckpt, ids)
    print('[parity168] reference done', ref.shape, round(time.time() - t0, 1), flush=True)
    eng, mem = engine_logits(ckpt, ids, args.kv_dtype)
    # compare rows: engine logits after processing token i vs reference logits at position i
    min_cos = 1.0; max_abs = 0.0; argmax_match = 0; per_row = []
    for i in range(args.ntok):
        a = ref[i].astype(np.float64); b = eng[i].astype(np.float64)
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
        md = float(np.max(np.abs(ref[i] - eng[i])))
        am = int(np.argmax(ref[i]) == np.argmax(eng[i]))
        min_cos = min(min_cos, cos); max_abs = max(max_abs, md); argmax_match += am
        per_row.append(dict(i=i, cos=cos, max_abs=md, argmax_match=bool(am),
                            max_logit=float(np.max(np.abs(ref[i])))))
    rec = dict(kind='fp32_parity168', tier=args.tier, kv_dtype=args.kv_dtype,
               ntok=args.ntok, min_cos=min_cos, max_abs_max=max_abs,
               argmax_match=argmax_match, argmax_total=args.ntok,
               pass_min_cos=bool(min_cos >= 0.99999),
               worst_rows=sorted(per_row, key=lambda x: x['cos'])[:5],
               engine_mem=mem, wall_s=round(time.time() - t0, 1),
               disk_free_gib=C.disk_free_gib())
    C.append(out_path, rec)
    print('PARITY168', json.dumps({k: rec[k] for k in ('tier','ntok','min_cos','max_abs_max','argmax_match','pass_min_cos','wall_s')}, sort_keys=True), flush=True)
    assert rec['pass_min_cos'], rec

if __name__ == '__main__':
    main()
