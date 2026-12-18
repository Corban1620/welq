"""Capture Qwen4 L0-L3 calibration Hessians and routed-expert hit counts on cal256_qwen4.

Inputs: exp_opt/exp_opt115/work/cal256_qwen4.pt (256 x 1024 Qwen4 tokens, zero-leakage vs MANIFEST).
The BF16 streaming layers are run in two phases:
  1) forward pass through layers 0..3 saving boundary hidden states to memory-mapped
     files (bf16) so each layer's Hessians can be accumulated one target layer at a time;
  2) per-target-layer capture pass with GPU accumulators:
       - layer MoE input covariance H_layer_in [2048,2048]
       - per-expert routed gate/up input sums H_q_e [256,2048,2048], hit counts n_tok[e]
       - per-expert routed down input sums H_q_down_e [256,512,512]
       - shared-expert down input covariance [512,512]
       - dense linear input covariances for GDN/QSA/shared/HyperConnections modules
All sums are unnormalized token outer-product sums; normalization/regularisation is
applied in the quantization script.
"""
from __future__ import annotations
import sys, os, json, time, argparse, gc
from pathlib import Path
from types import MethodType
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextGatedResidual, create_compression_mask, create_recurrent_attention_mask)
from welq.models.qwen4_stream import Qwen4StreamModel

EXP = ROOT / 'exp_opt/exp_opt116'; WORK = EXP / 'work'; RES = EXP / 'results'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
TARGET_LAYERS = [0, 1, 2, 3]


def iter_batches(tokens, bs):
    for i in range(0, tokens.shape[0], bs):
        yield i, min(tokens.shape[0], i + bs)


def save_memmap(path, arr_shape, dtype=np.float32):
    return np.memmap(str(path), dtype=dtype, mode='w+', shape=arr_shape)


def load_hidden_mmap(path, shape):
    return np.memmap(str(path), dtype=np.uint16, mode='r', shape=shape)


def to_torch_bf16(np_u16):
    # np uint16 bf16 bit pattern -> torch bfloat16
    return torch.from_numpy(np.ascontiguousarray(np_u16)).view(torch.bfloat16)


def run_phase1_forward(model, tokens, bs=4, hidden_dir=None):
    """Run layers 0..3, saving h0 (embedding-expanded) .. h3 (input to layers 1..3? h0..h3)."""
    hidden_dir = Path(hidden_dir); hidden_dir.mkdir(parents=True, exist_ok=True)
    N, T = tokens.shape
    H = model.config.hidden_size * model.config.hc_count  # 8192
    # h0 = embedding repeated hc_count (streaming forward uses repeat(1,1,hc_count))
    idx = json.load(open(model.model_dir / 'model.safetensors.index.json'))
    wm = idx['weight_map']
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / wm[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=model.device, dtype=model.dtype)
    h0_path = hidden_dir / 'h0.bin'
    h0 = save_memmap(h0_path, (N, T, H), dtype=np.uint16)
    for b0, b1 in iter_batches(tokens, bs):
        ids = tokens[b0:b1].to(model.device)
        with torch.no_grad():
            emb = torch.nn.functional.embedding(ids, Wemb)
            hidden = emb.repeat(1, 1, model.config.hc_count).contiguous()
        h0[b0:b1] = hidden.cpu().view(torch.uint16).numpy()
        del emb, hidden, ids
    h0.flush()
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    print('phase1 saved h0', flush=True)
    # prepare common masks/positions for T (full sequences, no padding)
    B = bs
    am = torch.ones((B, T), dtype=torch.long, device=model.device)
    dummy = torch.empty((B, T, model.config.hidden_size), dtype=model.dtype, device=model.device)
    position_ids = torch.arange(T, device=model.device).view(1, 1, -1).expand(4, B, -1)[1:]
    pos = model.rotary_emb(dummy, position_ids)
    conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=dummy,
                                                attention_mask=am, cache=None)
    comp_mask = create_compression_mask(config=model.config, inputs_embeds=dummy,
                                        attention_mask=am, cache=None)
    # PLE input ids mask: HF replaces padded positions with eos; no padding here.
    prev_path = h0_path
    for li in range(4):
        t0 = time.time()
        layer = model._make_layer(li)
        next_path = hidden_dir / f'h{li+1}.bin'
        if li < 3:
            nxt = save_memmap(next_path, (N, T, H), dtype=np.uint16)
        else:
            nxt = None
        prev = load_hidden_mmap(prev_path, (N, T, H))
        for b0, b1 in iter_batches(tokens, bs):
            h = to_torch_bf16(prev[b0:b1]).to(model.device)
            ids = tokens[b0:b1].to(model.device)
            # for the last batch B might differ (256 divisible by bs normally)
            b = b1 - b0
            if b != B:
                raise RuntimeError(f'batch size {b} != {B}')
            with torch.no_grad():
                out = layer(h, position_embeddings=pos, attention_mask=comp_mask,
                            conv_mask=conv_mask, cache=None, ple_input_ids=ids)
            if nxt is not None:
                nxt[b0:b1] = out.cpu().view(torch.uint16).numpy()
            del h, ids, out
        del layer, prev
        gc.collect(); torch.cuda.empty_cache()
        if nxt is not None:
            nxt.flush(); del nxt
        prev_path = next_path
        print(f'phase1 layer {li} done in {time.time()-t0:.1f}s', flush=True)
    # keep only h0..h3; remove h4 if created? h4 not created


def capture_layer(model, tokens, li, h_path, bs=4):
    N, T = tokens.shape
    H = model.config.hidden_size * model.config.hc_count
    layer = model._make_layer(li)
    t0 = time.time()
    dev = model.device
    # Hessian accumulators (GPU float32)
    H_di = model.config.hidden_size  # 2048
    H_down_dim = model.config.moe_intermediate_size  # 512
    H_layer_in = torch.zeros((H_di, H_di), dtype=torch.float32, device=dev)
    H_expert = torch.zeros((256, H_di, H_di), dtype=torch.float32, device=dev)
    H_expert_down = torch.zeros((256, H_down_dim, H_down_dim), dtype=torch.float32, device=dev)
    n_tok = torch.zeros((256,), dtype=torch.int64, device='cpu')
    n_tokens = 0
    shared_down = torch.zeros((H_down_dim, H_down_dim), dtype=torch.float32, device=dev)
    # dense target module paths -> capture Hessian key
    targets = {}
    if hasattr(layer, 'linear_attn'):
        targets['linear_attn.in_proj_qkv'] = 'gdn_in'
        targets['linear_attn.in_proj_z'] = 'gdn_in'
        targets['linear_attn.out_proj'] = 'gdn_out'
    if hasattr(layer, 'self_attn'):
        targets['self_attn.q_proj'] = 'qsa_q'
        targets['self_attn.k_proj'] = 'qsa_k'
        targets['self_attn.v_proj'] = 'qsa_v'
        targets['self_attn.o_proj'] = 'qsa_o'
        targets['self_attn.indexer.index_qk_proj'] = 'qsa_indexer'
    targets['attn_hyper_connection.input_mix_weight_down'] = 'hc_attn_down_in'
    targets['attn_hyper_connection.input_mix_weight_up'] = 'hc_attn_up_in'
    targets['mlp_hyper_connection.input_mix_weight_down'] = 'hc_mlp_down_in'
    targets['mlp_hyper_connection.input_mix_weight_up'] = 'hc_mlp_up_in'
    H_dense = {}
    hooks = []
    for mpath, key in targets.items():
        mod = layer
        ok = True
        for part in mpath.split('.'):
            if hasattr(mod, part):
                mod = getattr(mod, part)
            else:
                ok = False; break
        if not ok:
            print(f'WARN layer{li} missing module {mpath}', flush=True)
            continue
        if key not in H_dense:
            # infer input dim from linear weight shape[1]
            Ndim = mod.weight.shape[1]
            H_dense[key] = torch.zeros((Ndim, Ndim), dtype=torch.float32, device=dev)
        def make_hook(k):
            def hook(m, inp):
                x = inp[0]
                xf = x.detach().reshape(-1, x.shape[-1]).float()
                H_dense[k].addmm_(xf.T, xf)
            return hook
        hooks.append(mod.register_forward_pre_hook(make_hook(key)))
    # shared down hook
    sh_down_mod = layer.mlp.shared_expert.down_proj
    def shared_hook(m, inp):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
        shared_down.addmm_(x.T, x)
    hooks.append(sh_down_mod.register_forward_pre_hook(shared_hook))

    # replace experts.forward with capture-preserving copy
    experts = layer.mlp.experts
    orig_params = (experts.gate_up_proj, experts.down_proj, experts.num_experts, experts.act_fn)
    def custom_forward(self, hidden_states, top_k_index, top_k_weights):
        nonlocal n_tokens
        with torch.no_grad():
            final_hidden_states = torch.zeros_like(hidden_states)
            # layer input covariance (all valid tokens; cal batch has no padding)
            xf = hidden_states.detach().float()
            H_layer_in.addmm_(xf.T, xf)
            n_tokens += int(xf.shape[0])
            del xf
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for e_it in expert_hit:
            e = int(e_it[0])
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            current_state = hidden_states[token_idx]
            gate, up = torch.nn.functional.linear(current_state, self.gate_up_proj[e]).chunk(2, dim=-1)
            act = self.act_fn(gate) * up
            # accumulators
            xc = current_state.detach().float()
            H_expert[e].addmm_(xc.T, xc)
            ac = act.detach().float()
            H_expert_down[e].addmm_(ac.T, ac)
            n_tok[e] += int(current_state.shape[0])
            del xc, ac, gate, up
            current_hidden_states = torch.nn.functional.linear(act, self.down_proj[e])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
            del current_state, act, current_hidden_states
        return final_hidden_states
    experts.forward = MethodType(custom_forward, experts)

    # common masks/positions
    B = bs
    am = torch.ones((B, T), dtype=torch.long, device=dev)
    dummy = torch.empty((B, T, model.config.hidden_size), dtype=model.dtype, device=dev)
    position_ids = torch.arange(T, device=dev).view(1, 1, -1).expand(4, B, -1)[1:]
    pos = model.rotary_emb(dummy, position_ids)
    conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=dummy,
                                                attention_mask=am, cache=None)
    comp_mask = create_compression_mask(config=model.config, inputs_embeds=dummy,
                                        attention_mask=am, cache=None)
    hmm = load_hidden_mmap(h_path, (N, T, H))
    for b0, b1 in iter_batches(tokens, bs):
        h = to_torch_bf16(hmm[b0:b1]).to(dev)
        ids = tokens[b0:b1].to(dev)
        with torch.no_grad():
            out = layer(h, position_embeddings=pos, attention_mask=comp_mask,
                        conv_mask=conv_mask, cache=None, ple_input_ids=ids)
        del h, ids, out
    for hk in hooks:
        hk.remove()
    # save
    hdir = WORK / 'hessians116'; hdir.mkdir(parents=True, exist_ok=True)
    np.save(str(hdir / f'L{li}_expert_gateup.npy'), H_expert.cpu().numpy())
    np.save(str(hdir / f'L{li}_expert_down.npy'), H_expert_down.cpu().numpy())
    dense_cpu = {k: v.cpu() for k, v in H_dense.items()}
    dense_cpu['layer_in'] = H_layer_in.cpu()
    dense_cpu['shared_down'] = shared_down.cpu()
    torch.save(dict(hessians=dense_cpu, n_tokens=n_tokens, counts=n_tok.tolist(),
                    layer=li, target_modules=sorted(set(targets.values()))),
               str(hdir / f'L{li}_dense.pt'))
    # counts stats
    c = n_tok.float()
    rec = dict(kind='cal_capture_layer', layer=li, n_tokens=n_tokens, n_experts=256,
               counts=[int(x) for x in n_tok.tolist()],
               hits_min=int(n_tok.min()), hits_p10=float(torch.quantile(c, 0.10)),
               hits_median=float(n_tok.median()), hits_mean=float(n_tok.float().mean()),
               hits_max=int(n_tok.max()), hits_zero=int((n_tok == 0).sum()),
               dense_keys=sorted(dense_cpu.keys()),
               dense_shapes={k: list(v.shape) for k, v in dense_cpu.items()},
               wall_s=round(time.time() - t0, 1),
               hessian_files=dict(expert_gateup=f'exp_opt/exp_opt116/work/hessians116/L{li}_expert_gateup.npy',
                                  expert_down=f'exp_opt/exp_opt116/work/hessians116/L{li}_expert_down.npy',
                                  dense=f'exp_opt/exp_opt116/work/hessians116/L{li}_dense.pt'))
    with open(RES / 'step2_calcap116.jsonl', 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print('captured layer', li, 'wall', rec['wall_s'], 'hits min/med/max', rec['hits_min'], rec['hits_median'], rec['hits_max'], flush=True)
    del layer, H_expert, H_expert_down, H_layer_in, shared_down, H_dense
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--layers', default='0,1,2,3')
    ap.add_argument('--phase', choices=['all', 'forward', 'capture'], default='all')
    ap.add_argument('--reuse-hidden', action='store_true')
    ap.add_argument('--compact-engram', default=str(ROOT / 'exp_opt/exp_opt115' / 'work' / 'engram_compact115'))
    args = ap.parse_args()
    tokens = torch.load(str(ROOT / 'exp_opt/exp_opt115' / 'work' / 'cal256_qwen4.pt'), weights_only=False)['tokens'].long()
    assert tokens.shape == (256, 1024)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=4,
                             compact_engram_dir=args.compact_engram if Path(args.compact_engram).exists() else None)
    hdir = WORK / 'hstate116'
    t0 = time.time()
    if args.phase in ('all', 'forward') and not args.reuse_hidden:
        run_phase1_forward(model, tokens, bs=args.bs, hidden_dir=hdir)
        print('phase1 total', round(time.time() - t0, 1), flush=True)
    if args.phase in ('all', 'capture'):
        for li in map(int, args.layers.split(',')):
            capture_layer(model, tokens, li, hdir / f'h{li}.bin', bs=args.bs)
    print('CAPTURE115 DONE', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
