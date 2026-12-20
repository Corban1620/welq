"""exp138 Step 0: verify Muse-Glimmer architecture forward matches HuggingFace Transformers.

Streams the 52 BF16 layers once; for every layer runs our production layer_forward and the
HF Transformers MuseGlimmerTextDecoderLayer implementation on the same loaded weights,
accumulates max abs difference, and finally compares full-vocab logits / greedy argmax over
one real Muse chat prompt. Asserts max_abs <= 1e-3 and 100% greedy token match.
"""
from __future__ import annotations
import os, sys, json, time, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import torch
import common138 as C
from welq.models.muse_glimmer import (MuseConfig, MuseHFStore, load_bf16_layer, layer_forward,
    rms_norm_weightless, rms_norm_weight, final_norm, logits_from_hidden,
    EMBED_KEY, NORM_KEY, HEAD_KEY, NORM_KEYS, PROJ_KEYS)


def main():
    out = C.RES / 'step0_arch_parity138.jsonl'
    if out.exists():
        out.unlink()
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None, 'BF16 snapshot missing'
    tok = C.load_tok()
    # use a real frozen eval prompt; short enough for quick eager attention but real chat
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_muse_11domain.jsonl') if l.strip()]
    r0 = suite[0]
    ids = r0['ids']
    # truncate to first 512 ids of the real prompt (still includes system+user+assistant content)
    ids = ids[:512]
    T = len(ids)
    cfg = MuseConfig.from_model_dir(snap)
    dev = torch.device('cuda:0')
    from transformers import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerTextDecoderLayer, MuseGlimmerRMSNorm, MuseGlimmerTextRotaryEmbedding)
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    hcfg = MuseGlimmerTextConfig.from_dict(json.load(open(C.META / 'muse_config.json'))['text_config'])
    hcfg._attn_implementation = 'eager'
    store = MuseHFStore(snap, device=dev)
    t0 = time.time()
    torch.set_grad_enabled(False)
    # ids tensor / positions
    idt = torch.tensor(ids, dtype=torch.long, device=dev)
    pos = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0)
    emb = store.tensor(EMBED_KEY, device=dev, dtype=torch.bfloat16)
    x0 = torch.nn.functional.embedding(idt, emb)
    if x0.ndim == 3:
        x0 = x0[0]
    x0 = x0.to(torch.bfloat16)
    hf_emb_norm = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False).to(dev)
    x_ours = rms_norm_weightless(x0, cfg.rms_norm_eps)
    x_hf = hf_emb_norm(x0).to(torch.bfloat16)
    assert torch.equal(x_ours, x_hf)
    del emb, x0
    hfried = MuseGlimmerTextRotaryEmbedding(hcfg).to(dev)
    pos_emb = hfried(x_ours, pos)
    # build HF masks for causal/sliding (T <= 2048 -> both causal for this prompt)
    mask_kwargs = dict(config=hcfg, inputs_embeds=x_ours.unsqueeze(0), attention_mask=None,
                       cache=None, position_ids=pos)
    hf_masks = {}
    hf_masks['full_attention'] = create_causal_mask(**mask_kwargs)
    hf_masks['sliding_attention'] = create_sliding_window_causal_mask(**mask_kwargs)
    # prefill logits capture at selected positions to bound memory; all positions max diff
    maxdiff_layer = 0.0
    layer_stats = []
    for L in range(cfg.n_layers):
        w = load_bf16_layer(store, L, device=dev, dtype=None)
        w = {k: (v.to(torch.bfloat16) if k in NORM_KEYS else v) for k, v in w.items()}
        # HF layer state dict (norms/linears exact same keys)
        hf_layer = MuseGlimmerTextDecoderLayer(hcfg, L).to(device=dev, dtype=torch.bfloat16)
        sd = {}
        for short, rel in PROJ_KEYS.items():
            sd[rel] = w[short]
        for short, rel in NORM_KEYS.items():
            sd[rel] = w[short]
        missing, unexpected = hf_layer.load_state_dict(sd, strict=False)
        assert not unexpected, (L, unexpected)
        assert not missing, (L, missing)
        # our forward
        x_ours_new = layer_forward(x_ours, w, cfg, L, torch.arange(T, device=dev))
        # HF forward
        x_hf_in = x_hf.unsqueeze(0) if x_hf.ndim == 2 else x_hf
        if x_hf_in.shape[0] != 1:
            x_hf_flat = x_hf.reshape(T, -1)
        else:
            x_hf_flat = x_hf_in.squeeze(0)
        ltype = cfg.layer_types[L]
        out_hf = hf_layer(
            hidden_states=x_hf.reshape(1, T, -1),
            position_embeddings=pos_emb if cfg.layer_rope_theta[L] else None,
            attention_mask=hf_masks[ltype],
            position_ids=pos,
        )
        x_hf = out_hf.reshape(T, -1).to(torch.bfloat16)
        # compare (max over layer)
        d = (x_ours_new.float() - x_hf.float()).abs().max().item()
        maxdiff_layer = max(maxdiff_layer, d)
        if L < 4 or L in (7, 19, 35, 51) or (L + 1) % 8 == 0:
            layer_stats.append(dict(layer=L, type=ltype, max_abs=round(d, 8)))
        x_ours = x_ours_new
        x_hf = x_hf
        del w, hf_layer, sd, out_hf
        if (L + 1) % 8 == 0:
            gc.collect(); torch.cuda.empty_cache()
            print(f'[parity138] layer {L+1}/52 maxdiff {maxdiff_layer:.3e} wall {time.time()-t0:.1f}s', flush=True)
    fw = store.tensor(NORM_KEY, device=dev, dtype=torch.bfloat16)
    hw = store.tensor(HEAD_KEY, device=dev, dtype=torch.bfloat16)
    x_ours = final_norm(x_ours, fw, cfg)
    hf_final_norm = MuseGlimmerRMSNorm(cfg.hidden, eps=cfg.rms_norm_eps).to(dev, dtype=torch.bfloat16)
    hf_final_norm.weight.data.copy_(fw)
    x_hf = hf_final_norm(x_hf).to(torch.bfloat16)
    d_norm = (x_ours.float() - x_hf.float()).abs().max().item()
    maxdiff_layer = max(maxdiff_layer, d_norm)
    # full logits compare in chunks of positions to bound memory
    lg_ours = logits_from_hidden(x_ours, hw, cfg, out_dtype=torch.float32)
    lg_hf = logits_from_hidden(x_hf, hw, cfg, out_dtype=torch.float32)
    diff = (lg_ours - lg_hf).abs()
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos = float(torch.nn.functional.cosine_similarity(lg_ours.reshape(-1), lg_hf.reshape(-1), dim=0))
    arg_o = lg_ours.argmax(-1); arg_h = lg_hf.argmax(-1)
    match = int((arg_o == arg_h).sum())
    # greedy next token from last prompt position
    next_o = int(lg_ours[-1].argmax()); next_h = int(lg_hf[-1].argmax())
    pass_parity = bool(max_abs <= 1e-3 and match == T and next_o == next_h and cos >= 0.999999)
    rec = dict(kind='arch_parity138', prompt_source='eval_muse_11domain[0] first 512 tokens',
               prompt_tokens=T, max_abs_layer=maxdiff_layer, max_abs_logits=max_abs,
               mean_abs_logits=mean_abs, logit_cos=cos,
               greedy_match_positions=match, positions=T,
               greedy_next_token_ours=next_o, greedy_next_token_hf=next_h,
               greedy_next_token_match=bool(next_o == next_h),
               layer_sample=layer_stats, pass_parity=pass_parity,
               wall_s=round(time.time() - t0, 2), vram_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
               snap=str(snap))
    C.append(out, rec)
    print('ARCH PARITY138', 'PASS' if pass_parity else 'FAIL', json.dumps({k: rec[k] for k in ('max_abs_layer','max_abs_logits','logit_cos','greedy_match_positions','positions','greedy_next_token_match')}), flush=True)
    if not pass_parity:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
