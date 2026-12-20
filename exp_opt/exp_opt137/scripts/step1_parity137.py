"""exp137 Step 1: DFlash-2 unit parity on 8 real decode steps.

Runs v127 prompt prefill + 8 sequential target decode steps (capturing the real target
hidden taps at layers [19,23,27,31,35] from the target attn_hyper_connection reads), runs
welq/engine/qwen4_dflash2.py for the 7-row block, and compares its target-INT6-head logits
against a clean PyTorch FP32 reference of the DFlash-2 block on the same taps/context.
Also reports the exact 7-token parallel draft wall latency ms/block (target <= 2.0 ms).
"""
from __future__ import annotations
import os, sys, json, time, copy
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt137/scripts')]
import torch
import torch.nn.functional as F
from common137 import RES, DF_DIR, V127, append, load_24_prompts
from welq.engine.qwen4_engine import Qwen4Engine
from welq.engine.qwen4_dflash2 import Qwen4DFlash2, _rms, GROUP, EPS

OUT = RES / 'step1_parity137.jsonl'
GROUP_SIZE = 16


def load_ref_weights():
    from safetensors.torch import load_file
    return {k: v.float() for k, v in load_file(str(DF_DIR / 'model.safetensors')).items()}


def ref_rope(x, positions, theta):
    half = x.shape[-1] // 2
    rates = theta ** (-torch.arange(half, dtype=torch.float32) / half)
    angles = positions.float()[..., None] * rates
    c, s = angles.cos(), angles.sin()
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * c - b * s, a * s + b * c], dim=-1)


def ref_split(x, heads, hd, weight=None):
    x = x.unflatten(-1, (heads, hd))
    return x if weight is None else _rms(x, weight, EPS)


def ref_conv(x, delta, base):
    g = x.unflatten(-1, (-1, GROUP_SIZE))
    t = base.unflatten(-1, (-1, GROUP_SIZE)) + delta[..., None]
    before = F.pad(g[:, :-1], (0, 0, 0, 0, 1, 0))
    return (t[:, :, 0] * g + t[:, :, 1] * before).flatten(-2)


@torch.no_grad()
def ref_forward(W, taps, start, anchors, pending, embed):
    """Clean FP32 PyTorch reference of drafter.py forward for one block."""
    cfg_heads, kvh, hd, theta, win, B = 16, 2, 128, 1e7, 2048, 8
    N = taps.shape[0]
    context = _rms(taps.reshape(N, -1) @ W['fc.weight'].T, W['hidden_norm.weight'], EPS)
    ids = torch.full((1, B), 248077, dtype=torch.long); ids[:, 0] = int(pending)
    x = embed[ids]
    places = torch.tensor([anchors], dtype=torch.float32)[:, None] + torch.arange(B)[None]
    at = start + torch.arange(N)
    seen = (at[None] < anchors) & (at[None] >= anchors - win)
    ahead = torch.ones(B, B, dtype=torch.bool).triu(1)
    share = cfg_heads // kvh; scale = hd ** -0.5
    stream = torch.zeros_like(x)
    for i in range(5):
        p, a = f'layers.{i}.', f'layers.{i}.self_attn.'
        stream = stream + x
        h = _rms(stream, W[p + 'input_layernorm.weight'], EPS)
        ker = (h @ W[p + 'attention_conv.kernel_projection.weight'].T).unflatten(-1, (2, 2, -1))
        tps = W[p + 'attention_conv.base_kernel']
        h = ref_conv(h, ker[:, :, 0], tps[0])
        q = ref_rope(ref_split(h @ W[a + 'q_proj.weight'].T, cfg_heads, hd,
                               W[a + 'q_norm.weight']).transpose(1, 2), places[:, None], theta)
        k = ref_rope(ref_split(h @ W[a + 'k_proj.weight'].T, kvh, hd,
                               W[a + 'k_norm.weight']).transpose(1, 2), places[:, None], theta)
        v = ref_split(h @ W[a + 'v_proj.weight'].T, kvh, hd).transpose(1, 2)
        ck = ref_rope(ref_split(context @ W[a + 'k_proj.weight'].T, kvh, hd,
                                W[a + 'k_norm.weight']).transpose(0, 1), at[None], theta)
        cv = ref_split(context @ W[a + 'v_proj.weight'].T, kvh, hd).transpose(0, 1)
        q = q.unflatten(1, (kvh, share))
        far = torch.einsum('agsbd,gnd->agsbn', q, ck) * scale
        near = torch.einsum('agsbd,agcd->agsbc', q, k) * scale
        far = far.masked_fill(~seen[:, None, None, None, :], float('-inf'))
        near = near.masked_fill(ahead, float('-inf'))
        wt = torch.softmax(torch.cat([far, near], dim=-1), dim=-1)
        out = torch.einsum('agsbn,gnd->agsbd', wt[..., :N], cv) + torch.einsum(
            'agsbc,agcd->agsbd', wt[..., N:], v)
        out = out.flatten(1, 2).transpose(1, 2).flatten(-2)
        out = out @ W[a + 'o_proj.weight'].T
        out = ref_conv(out, ker[:, :, 1], tps[1])
        stream = stream + out
        h = _rms(stream, W[p + 'post_attention_layernorm.weight'], EPS)
        ker = (h @ W[p + 'mlp_conv.kernel_projection.weight'].T).unflatten(-1, (2, 2, -1))
        tps = W[p + 'mlp_conv.base_kernel']
        h = ref_conv(h, ker[:, :, 0], tps[0])
        x = (F.silu(h @ W[p + 'mlp.gate_proj.weight'].T) * (h @ W[p + 'mlp.up_proj.weight'].T))
        x = x @ W[p + 'mlp.down_proj.weight'].T
        x = ref_conv(x, ker[:, :, 1], tps[1])
    return _rms(stream + x, W['norm.weight'], EPS)[0]


@torch.no_grad()
def main():
    if OUT.exists(): OUT.unlink()
    torch.set_num_threads(16)
    p24 = load_24_prompts()
    prompt = p24[4]['prompt'][:48]  # real chat-rendered prompt
    W = load_ref_weights()
    # reference embedding from checkpoint bin (BF16 bits)
    import numpy as np
    emb_mm = np.memmap(V127 / 'embed_tokens.bin', dtype=np.uint16, mode='r', shape=(248320, 2048))
    embed_ref = torch.from_numpy(np.asarray(emb_mm).copy()).view(torch.bfloat16).float()
    del emb_mm
    eng = Qwen4Engine(str(V127), max_ctx=8192, kv_dtype='bf16', verbose=False,
                      engram_offload='nvme')
    eng.capture_dflash_taps = True
    df = Qwen4DFlash2(eng, model_dir=DF_DIR, quant='bf16')
    df.capture_graph()
    # prefill with target tap capture
    eng.reset_state(); eng.prefill_chunked(prompt, chunk_size=256); torch.cuda.synchronize()
    prompt_taps = eng.last_dflash_taps.detach().float().cpu().clone()  # [P,5,2048]
    ctx_taps = prompt_taps.clone()
    df.reset_context()
    df.append_context(prompt_taps.cuda(), 0)
    cos_list = []
    # allocate ref lmhead buffers
    ref_logits_buf = torch.empty((7, eng.V), dtype=torch.float32, device='cuda')
    arg_buf = torch.empty(8, dtype=torch.int32, device='cuda')
    pv = torch.empty((8, 8192), dtype=torch.float32, device='cuda')
    pi = torch.empty((8, 8192), dtype=torch.int32, device='cuda')
    for step in range(8):
        pos = int(eng.pos.item())
        pending = int(eng.get_argmax())
        drafts, confs, aux = df.draft(pending, pos, return_aux=True, use_graph=False)
        torch.cuda.synchronize()
        our_logits = aux['logits'].detach().float().clone()
        our_final = aux['final'].detach().float().cpu().clone()
        ref_final = ref_forward(W, ctx_taps, 0, pos, pending, embed_ref)
        cos_final = F.cosine_similarity(our_final.flatten(), ref_final.flatten(), dim=0).item()
        xrot = Qwen4DFlash2._fwht2048(ref_final[1:]).cuda().contiguous()
        df.ext.lmhead_int6_mr(eng.lm_payload, eng.lm_scales, xrot, ref_logits_buf, arg_buf[:7],
                              pv[:7], pi[:7], int(eng.V), 1024, 7)
        torch.cuda.synchronize()
        cos_logit = F.cosine_similarity(our_logits.flatten(), ref_logits_buf.flatten(), dim=0).item()
        rel_logit = ((our_logits - ref_logits_buf).norm() / ref_logits_buf.norm()).item()
        cos_list.append(cos_logit)
        append(OUT, dict(kind='dflash_unit_parity137', ckpt='v127', step=step,
                         pos=pos, pending=pending, ctx_tokens=len(ctx_taps),
                         logit_cos=round(cos_logit, 8), logit_rel=round(rel_logit, 8),
                         hidden_cos=round(cos_final, 8),
                         argmax_equal=bool((our_logits.argmax(-1) == ref_logits_buf.argmax(-1)).all().item()),
                         pass_step=bool(cos_logit >= 0.999)))
        assert cos_logit >= 0.999, (step, cos_logit)
        # one real target decode step for the pending token -> captures its 5 taps
        eng.pre_step(pending); eng._forward_ops(); torch.cuda.synchronize()
        tok_taps = eng.decode_taps.detach().float().cpu().clone()  # [5,2048]
        ctx_taps = torch.cat((ctx_taps, tok_taps.unsqueeze(0)), dim=0)
        df.append_context(tok_taps.unsqueeze(0).cuda(), pos)
    # draft latency benchmark (7-token parallel block, warmed graph, current real context)
    for _ in range(3):
        df.draft(int(eng.get_argmax()), int(eng.pos.item()))
    torch.cuda.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter()
        df.draft(int(eng.get_argmax()), int(eng.pos.item()))
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    mean_ms = sum(ts) / len(ts)
    append(OUT, dict(kind='dflash_draft_latency137', ckpt='v127', quant='bf16',
                     n_tokens=7, ctx_tokens=len(ctx_taps), reps=10,
                     draft_ms_mean=round(mean_ms, 4), draft_ms_median=round(ts[len(ts)//2], 4),
                     draft_ms_min=round(ts[0], 4), draft_ms_max=round(ts[-1], 4),
                     target_ms=2.0, pass_target=bool(mean_ms <= 2.0)))
    summary = dict(kind='dflash_unit_summary137', ckpt='v127', n_steps=8,
                   logit_cos_min=round(min(cos_list), 8),
                   logit_cos_mean=round(sum(cos_list)/len(cos_list), 8),
                   cos_gate=0.999, draft_ms_mean=round(mean_ms, 4), latency_target_ms=2.0,
                   pass_parity=bool(min(cos_list) >= 0.999),
                   pass_latency_target=bool(mean_ms <= 2.0),
                   pass_all=bool(min(cos_list) >= 0.999))
    append(OUT, summary)
    print('STEP1 PARITY137 DONE', summary, flush=True)


if __name__ == '__main__':
    main()
