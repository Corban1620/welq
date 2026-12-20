"""exp139 Step 0: architecture parity vs HF Transformers modeling_nemotron_h (streaming blocks).

Runs one BF16 prompt through the official HF NemotronHBlock classes (with a torch
rmsnorm_fn stub matching mamba_ssm rms_norm_ref) and our pure-PyTorch reference in
lockstep, layer by layer, reading safetensors weights once. Asserts max_abs <= 1e-3 and
100% greedy argmax agreement across all prompt positions.
"""
from __future__ import annotations
import os, sys, json, time, types, gc, importlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import torch
import torch.nn.functional as F
import common139 as C
from welq.models.nemotron_h import (NemotronConfig, NemotronHFStore, canonical_from_raw,
                                    layer_forward, rms_norm, logits_from_hidden)
from transformers.utils import import_utils as iu

# ---- install official rms_norm_ref semantics as mamba_ssm stub ----
def rmsnorm_fn(x, weight, bias, z=None, eps=1e-5, group_size=None, norm_before_gate=True):
    dt = x.dtype
    xf = x.float()
    zf = z.float() if z is not None else None
    if zf is not None and not norm_before_gate:
        xf = xf * F.silu(zf)
    w = weight.float()
    if group_size is None:
        rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        out = xf * rstd * w
    else:
        g = xf.shape[-1] // group_size
        xg = xf.reshape(*xf.shape[:-1], g, group_size)
        rstd = torch.rsqrt(xg.square().mean(dim=-1, keepdim=True) + eps)
        out = (xg * rstd).reshape(*xf.shape[:-1], -1) * w
    if bias is not None:
        out = out + bias.float()
    if zf is not None and norm_before_gate:
        out = out * F.silu(zf)
    return out.to(dt)


iu.is_mamba_2_ssm_available = lambda: False
mamba = types.ModuleType('mamba_ssm'); ops = types.ModuleType('mamba_ssm.ops')
triton = types.ModuleType('mamba_ssm.ops.triton')
ln = types.ModuleType('mamba_ssm.ops.triton.layernorm_gated')
ln.rmsnorm_fn = rmsnorm_fn
for n, m in [('mamba_ssm', mamba), ('mamba_ssm.ops', ops), ('mamba_ssm.ops.triton', triton),
             ('mamba_ssm.ops.triton.layernorm_gated', ln)]:
    sys.modules[n] = m


def load_hf_module():
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers import AutoConfig
    meta = str(C.META / 'hf_patched')
    hcfg = AutoConfig.from_pretrained(meta, trust_remote_code=True)
    hcfg._attn_implementation = 'eager'
    cls = get_class_from_dynamic_module('modeling_nemotron_h.NemotronHForCausalLM', meta, trust_remote_code=True)
    mod = sys.modules[cls.__module__]
    return hcfg, mod


@torch.no_grad()
def main():
    out = C.RES / 'step0_arch_parity139.jsonl'
    if out.exists():
        out.unlink()
    snap = C.find_snap(C.BF16_SNAP)
    assert snap is not None, 'BF16 snapshot missing'
    cfg = NemotronConfig.from_json(C.META / 'bf16/config.json')
    hcfg, hfmod = load_hf_module()
    tok = C.load_tok()
    msg = [{'role': 'user', 'content': 'What is the capital of France? Answer in one short sentence.'}]
    text = C.render_nemotron(tok, msg, add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, add_special_tokens=False, return_tensors='pt')['input_ids'][0]
    S = int(ids.numel())
    assert 8 <= S <= 128, S
    dev = torch.device('cuda:0')
    torch.set_grad_enabled(False)
    store = NemotronHFStore(snap)
    emb = store.tensor('backbone.embeddings.weight', device=dev, dtype=torch.bfloat16)
    emb_cpu = emb.cpu()
    x0 = F.embedding(ids.to(dev), emb).to(torch.bfloat16)
    h_hf = x0.unsqueeze(0)                # [1,S,H]
    h_our = x0.clone()
    del emb
    cache_pos = torch.arange(S, device=dev, dtype=torch.long)
    min_dtype = torch.finfo(torch.bfloat16).min
    causal = torch.full((S, S), min_dtype, dtype=torch.bfloat16, device=dev)
    causal = torch.triu(causal, diagonal=1).unsqueeze(0).unsqueeze(0)
    t0 = time.time()
    layer_stats = []
    full_raw = {}
    for L in range(cfg.n_layers):
        tl = time.time()
        raw = store.load_layer(L, device=dev)
        typ = cfg.layer_types[L]
        # official HF block on meta -> assign actual weights
        with torch.device('meta'):
            block = hfmod.NemotronHBlock(hcfg, layer_idx=L)
        # state dict expects exact local keys (prefix stripped)
        block.load_state_dict(raw, strict=True, assign=True)
        block.eval()
        # ensure buffers/params device/dtype are as loaded (assign keeps device)
        mask = causal if typ == 'attention' else None
        y_hf = block(h_hf, cache_params=None, cache_position=cache_pos, attention_mask=mask)
        if isinstance(y_hf, tuple):
            y_hf = y_hf[0]
        # our pure torch forward
        w = canonical_from_raw(raw, L)
        y_our = layer_forward(h_our, w, cfg, L)
        d = (y_hf[0].float() - y_our.float()).abs()
        layer_stats.append(dict(layer=L, type=typ, max_abs=float(d.max()), mean_abs=float(d.mean()),
                                wall_s=round(time.time() - tl, 2)))
        print(f'[parity139] L{L:02d} {typ:9s} max_abs {float(d.max()):.3e} mean {float(d.mean()):.3e} {time.time()-tl:.1f}s', flush=True)
        h_hf = y_hf
        h_our = y_our
        del raw, block, w, y_hf, y_our, d
        store.close_files()
        gc.collect(); torch.cuda.empty_cache()
    # final norm + lm_head from official stream
    fnorm = store.tensor('backbone.norm_f.weight', device=dev, dtype=torch.bfloat16)
    hw = store.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16)
    # HF reference final norm: use pure rms_norm (same FP32 formula) on both
    a = h_hf[0]
    b = h_our
    a_n = rms_norm(a, fnorm, cfg.rms_norm_eps)
    b_n = rms_norm(b, fnorm, cfg.rms_norm_eps)
    lg_hf = F.linear(a_n.to(hw.dtype), hw).float()
    lg_our = F.linear(b_n.to(hw.dtype), hw).float()
    ld = (lg_hf - lg_our).abs()
    max_abs = float(ld.max()); mean_abs = float(ld.mean())
    cos = float(F.cosine_similarity(lg_hf.reshape(-1), lg_our.reshape(-1), dim=0))
    am_hf = lg_hf.argmax(-1); am_our = lg_our.argmax(-1)
    match = int((am_hf == am_our).sum())
    last_match = bool(am_hf[-1] == am_our[-1])
    # also compare our final vs HF final hidden
    hidden_abs = float((a.float() - b.float()).abs().max())
    rec = dict(kind='arch_parity139', prompt_text=text[:200], prompt_tokens=S,
               hf_reference='HF Transformers modeling_nemotron_h NemotronHBlock streaming (with upstream torch-fallback group-expansion + SDPA view fixes) + stub mamba_ssm rmsnorm_ref',
               upstream_fallback_fixes=['B/C repeat->repeat_interleave (Mamba2 contiguous head-group mapping)','SDPA attn_output view hidden_size->num_heads*head_dim'],
               our_reference='welq/models/nemotron_h.py pure PyTorch',
               logits_max_abs=max_abs, logits_mean_abs=mean_abs, logits_cos=cos,
               hidden_max_abs=hidden_abs, greedy_match_positions=match, total_positions=S,
               greedy_pct=100.0 * match / S, last_token_match=last_match,
               max_layer_abs=max(x['max_abs'] for x in layer_stats),
               layer_stats=layer_stats, pass_max_abs=max_abs <= 1e-3,
               pass_greedy=(match == S), wall_s=round(time.time() - t0, 1))
    C.append(out, rec, quiet=True)
    print(json.dumps({k: rec[k] for k in ('logits_max_abs', 'logits_mean_abs', 'logits_cos', 'hidden_max_abs',
                                          'greedy_match_positions', 'total_positions', 'greedy_pct',
                                          'pass_max_abs', 'pass_greedy', 'wall_s')}, indent=2))
    assert rec['pass_max_abs'], f"max_abs {max_abs} > 1e-3"
    assert rec['pass_greedy'], f"greedy {match}/{S}"


if __name__ == '__main__':
    main()
