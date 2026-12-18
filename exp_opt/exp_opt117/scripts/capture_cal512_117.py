"""exp117 Fix2: capture L0-L3 cal512 Hessians (teacher H_t and WELQ-Unif20 replay H_q)
sequentially with in-place hidden memmap, saving H_seq=0.80 H_q + 0.20 H_t (normalized
mean Hessians float16 for experts, float32 for dense targets)."""
from __future__ import annotations
import sys, os, json, time, argparse, gc, faulthandler
faulthandler.dump_traceback_later(45, repeat=True)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3])); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import numpy as np, torch
from types import MethodType
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from qwen4_stream117 import Qwen4StreamModel
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
HESS = WORK / 'cal512_hess'
WELQ_DIR = EXP116 / 'work/overrides116/unif20'
COMPACT = WORK / 'engram_compact_cal512'

def make_hidden_tensor(tokens, bs=4):
    N, T = tokens.shape; H = 8192
    h_cpu = torch.empty((N, T, H), dtype=torch.bfloat16)
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device='cuda:0', dtype=torch.bfloat16)
    for a in range(0, N, bs):
        b = min(N, a + bs)
        ids = tokens[a:b].to('cuda:0')
        with torch.no_grad():
            emb = torch.nn.functional.embedding(ids, Wemb)
            h = emb.repeat(1, 1, 4).contiguous()
        h_cpu[a:b] = h.to(torch.bfloat16).cpu(); del ids, emb, h
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    return h_cpu

def capture_and_update(model, tokens, li, h_cpu, out_dir, mode, bs=4, verbose=False):
    """Run layer li over hidden memmap hfile in-place and capture Hessian accumulators.
    mode 'teacher' saves H_t; mode 'quant' blends with saved H_t -> overwrites H_seq."""
    dev = 'cuda:0'; N, T = tokens.shape
    H = 8192
    t0 = time.time()
    # model already has override_dir set appropriately
    layer = model._make_layer(li)
    # dense hooks
    targets = {}
    if hasattr(layer, 'linear_attn'):
        targets['linear_attn.in_proj_qkv'] = 'gdn_in'
        targets['linear_attn.in_proj_z'] = 'gdn_in'
        targets['linear_attn.out_proj'] = 'gdn_out'
    if hasattr(layer, 'self_attn'):
        targets['self_attn.q_proj'] = 'qsa_q'; targets['self_attn.k_proj'] = 'qsa_k'
        targets['self_attn.v_proj'] = 'qsa_v'; targets['self_attn.o_proj'] = 'qsa_o'
        targets['self_attn.indexer.index_qk_proj'] = 'qsa_indexer'
    H_dense = {}; hooks = []
    for mpath, key in targets.items():
        mod = layer
        for part in mpath.split('.'): mod = getattr(mod, part)
        if key not in H_dense:
            H_dense[key] = torch.zeros((mod.weight.shape[1], mod.weight.shape[1]), dtype=torch.float32, device=dev)
        def mk(kk):
            def hook(m, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                H_dense[kk].addmm_(x.T, x)
            return hook
        hooks.append(mod.register_forward_pre_hook(mk(key)))
    shared_down = torch.zeros((512, 512), dtype=torch.float32, device=dev)
    shmod = layer.mlp.shared_expert.down_proj
    def shh(m, inp):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float(); shared_down.addmm_(x.T, x)
    hooks.append(shmod.register_forward_pre_hook(shh))
    H_layer_in = torch.zeros((2048, 2048), dtype=torch.float32, device=dev)
    H_ex = torch.zeros((256, 2048, 2048), dtype=torch.float32, device=dev)
    H_exd = torch.zeros((256, 512, 512), dtype=torch.float32, device=dev)
    n_tok = torch.zeros((256,), dtype=torch.int64, device='cpu')
    n_tokens = 0
    experts = layer.mlp.experts
    def custom_forward(self, hidden_states, top_k_index, top_k_weights):
        nonlocal n_tokens
        with torch.no_grad():
            final = torch.zeros_like(hidden_states)
            xf = hidden_states.detach().float(); H_layer_in.addmm_(xf.T, xf); n_tokens += int(xf.shape[0]); del xf
            K = int(top_k_index.shape[1])
            flat = top_k_index.reshape(-1)
            vals = torch.unique(flat).tolist()
            for e in vals:
                if e >= self.num_experts: continue
                sel = (flat == int(e)).nonzero(as_tuple=False).squeeze(1)
                tidx = sel // K; pos = sel % K
                cur = hidden_states[tidx]
                gate, up = torch.nn.functional.linear(cur, self.gate_up_proj[e]).chunk(2, dim=-1)
                act = self.act_fn(gate) * up
                xc = cur.detach().float(); ac = act.detach().float()
                H_ex[e].addmm_(xc.T, xc); H_exd[e].addmm_(ac.T, ac)
                n_tok[e] += int(cur.shape[0])
                y = torch.nn.functional.linear(act, self.down_proj[e]) * top_k_weights[tidx, pos, None]
                final.index_add_(0, tidx, y.to(final.dtype))
                del sel, tidx, pos, cur, gate, up, act, xc, ac, y
        return final
    experts.forward = MethodType(custom_forward, experts)
    # precompute masks/pos for bs
    am = torch.ones((bs, T), dtype=torch.long, device=dev)
    dummy = torch.empty((bs, T, 2048), dtype=torch.bfloat16, device=dev)
    pos = model.rotary_emb(dummy, torch.arange(T, device=dev).view(1, 1, -1).expand(4, bs, -1)[1:])
    conv = create_recurrent_attention_mask(config=model.config, inputs_embeds=dummy, attention_mask=am, cache=None)
    comp = create_compression_mask(config=model.config, inputs_embeds=dummy, attention_mask=am, cache=None)
    for a in range(0, N, bs):
        b = min(N, a + bs)
        h = h_cpu[a:b].to(dev)
        ids = tokens[a:b].to(dev)
        t_f = time.time()
        with torch.no_grad():
            out = layer(h, position_embeddings=pos, attention_mask=comp, conv_mask=conv, cache=None, ple_input_ids=ids)
        torch.cuda.synchronize()
        t_c = time.time()
        h_cpu[a:b] = out.to(torch.bfloat16).cpu()
        del h, ids, out
        if verbose and ((a // bs) % 16 == 0): print(f'  {mode} L{li} batch {a}/{N} fwd={t_c-t_f:.2f}s io={time.time()-t_c:.2f}s tot={time.time()-t0:.1f}s', flush=True)
    for hk in hooks: hk.remove()
    H_dense['layer_in'] = H_layer_in; H_dense['shared_down'] = shared_down
    # save normalized expert means (fp16)
    counts = [int(x) for x in n_tok.tolist()]
    c_t = torch.tensor(counts, dtype=torch.float32, device=dev).clamp_min(1.0)[:, None, None]
    gu_path = out_dir / f'L{li}_expert_gateup.npy'; dn_path = out_dir / f'L{li}_expert_down.npy'
    dense_path = out_dir / f'L{li}_dense.pt'
    if mode == 'teacher':
        gu = np.memmap(str(gu_path), dtype=np.float16, mode='w+', shape=(256, 2048, 2048))
        dn = np.memmap(str(dn_path), dtype=np.float16, mode='w+', shape=(256, 512, 512))
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16)
            hg = (H_ex[e0:e1] / c_t[e0:e1]).half().cpu().numpy(); hd = (H_exd[e0:e1] / c_t[e0:e1]).half().cpu().numpy()
            hg[torch.tensor(counts[e0:e1]) == 0] = 0; hd[torch.tensor(counts[e0:e1]) == 0] = 0
            gu[e0:e1] = hg; dn[e0:e1] = hd; del hg, hd
        gu.flush(); dn.flush(); del gu, dn
        dense_out = {k: (v.cpu() / n_tokens).float() for k, v in H_dense.items()}
        torch.save(dict(hessians=dense_out, counts_t=counts, counts_q=counts, n_tokens=n_tokens, layer=li,
                        target_modules=sorted(set(targets.values()))), str(dense_path))
        rec = dict(kind='cal512_capture', phase='teacher', layer=li, wall_s=round(time.time()-t0,1),
                   n_tokens=n_tokens, hits_min=min(counts), hits_p10=float(torch.quantile(torch.tensor(counts,dtype=torch.float32),0.10)),
                   hits_median=float(torch.median(torch.tensor(counts,dtype=torch.float32))), hits_max=max(counts),
                   pct_lt_2048=round(100.0*sum(1 for x in counts if x<2048)/256,3),
                   count_sum=int(sum(counts)))
    else:
        # blend with teacher saved H_t and overwrite in place with H_seq=0.8*H_q+0.2*H_t
        tinfo = torch.load(str(dense_path), weights_only=False)
        counts_t = tinfo['counts_t']; n_tokens_t = int(tinfo['n_tokens'])
        # dense blend
        Ht_dense = tinfo['hessians']
        dense_out = {}
        for k, v in H_dense.items():
            hq = v.cpu() / n_tokens; ht = Ht_dense[k].float()
            rel = float((hq - ht).norm() / max(float(ht.norm()), 1e-30))
            dense_out[k] = (0.8 * hq + 0.2 * ht).float()
            if k in ('gdn_in','gdn_out','qsa_q','qsa_k','qsa_v','qsa_o','qsa_indexer','shared_down','layer_in'):
                pass
        # expert blend
        gu = np.memmap(str(gu_path), dtype=np.float16, mode='r+', shape=(256, 2048, 2048))
        dn = np.memmap(str(dn_path), dtype=np.float16, mode='r+', shape=(256, 512, 512))
        rel_sq = 0.0; rel_n = 0; max_rel = 0.0
        ct = torch.tensor(counts_t, dtype=torch.float32, device=dev).clamp_min(1.0)[:, None, None]
        cq = torch.tensor(counts, dtype=torch.float32, device=dev).clamp_min(1.0)[:, None, None]
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16)
            ht = torch.from_numpy(np.asarray(gu[e0:e1], dtype=np.float32)).to(dev)
            hq = H_ex[e0:e1] / cq[e0:e1]
            vt = torch.tensor([x > 0 for x in counts_t[e0:e1]], device=dev)[:,None,None]
            vq = torch.tensor([x > 0 for x in counts[e0:e1]], device=dev)[:,None,None]
            seq = torch.where(vt | vq, torch.where(vq, 0.8*hq + 0.2*ht, ht), torch.zeros_like(ht))
            rel = ((hq - ht).square().sum(dim=(1,2)).sqrt() / ht.square().sum(dim=(1,2)).sqrt().clamp_min(1e-30))[(vt[:,0,0]) & (vq[:,0,0])]
            if rel.numel(): rel_sq += float(rel.square().sum()); rel_n += int(rel.numel()); max_rel = max(max_rel, float(rel.max()))
            gu[e0:e1] = seq.half().cpu().numpy(); del ht, hq, seq
            hd_t = torch.from_numpy(np.asarray(dn[e0:e1], dtype=np.float32)).to(dev)
            hd_q = H_exd[e0:e1] / cq[e0:e1]
            seqd = torch.where(vt | vq, torch.where(vq, 0.8*hd_q + 0.2*hd_t, hd_t), torch.zeros_like(hd_t))
            dn[e0:e1] = seqd.half().cpu().numpy(); del hd_t, hd_q, seqd
        gu.flush(); dn.flush(); del gu, dn
        torch.save(dict(hessians=dense_out, counts_t=counts_t, counts_q=counts, n_tokens=n_tokens,
                        layer=li, target_modules=sorted(set(targets.values())),
                        hq_ht_expert_rel_rms=round((rel_sq/max(rel_n,1))**0.5, 5), hq_ht_expert_rel_max=round(max_rel,5)),
                   str(dense_path))
        rec = dict(kind='cal512_capture', phase='quant_blend', layer=li, wall_s=round(time.time()-t0,1),
                   n_tokens_q=n_tokens, counts_t_sum=int(sum(counts_t)), counts_q_sum=int(sum(counts)),
                   hits_q_min=min(counts), hits_q_median=float(torch.median(torch.tensor(counts,dtype=torch.float32))),
                   hits_q_max=max(counts), pct_q_lt_2048=round(100.0*sum(1 for x in counts if x<2048)/256,3),
                   hq_ht_expert_rel_rms=round((rel_sq/max(rel_n,1))**0.5,5), hq_ht_expert_rel_max=round(max_rel,5))
    del H_ex, H_exd, H_layer_in, H_dense, shared_down, layer
    gc.collect(); torch.cuda.empty_cache()
    print('CAP', rec, flush=True)
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='0,1,2,3')
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--tokens', default=str(WORK / 'cal512_qwen4.pt'))
    args = ap.parse_args()
    t0 = time.time(); HESS.mkdir(parents=True, exist_ok=True)
    tokens = torch.load(args.tokens, weights_only=False)['tokens'].long()
    assert tokens.shape == (512, 1024)
    out_lf = RES / 'cal512_capture117.jsonl'
    layers = [int(x) for x in args.layers.split(',')]
    # ----- teacher BF16 pass -----
    h_cpu = make_hidden_tensor(tokens, bs=args.bs)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=4,
                             compact_engram_dir=str(COMPACT))
    for li in layers:
        model.override_dir = None
        rec = capture_and_update(model, tokens, li, h_cpu, HESS, 'teacher', bs=args.bs, verbose=True)
        with open(out_lf, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        gc.collect(); torch.cuda.empty_cache()
    del model; gc.collect(); torch.cuda.empty_cache()
    # reset hidden to embeddings for quantized replay pass
    del h_cpu; gc.collect()
    h_cpu = make_hidden_tensor(tokens, bs=args.bs)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=4,
                             override_dir=str(WELQ_DIR), compact_engram_dir=str(COMPACT))
    for li in layers:
        model.override_dir = WELQ_DIR
        rec = capture_and_update(model, tokens, li, h_cpu, HESS, 'quant', bs=args.bs, verbose=True)
        with open(out_lf, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
        gc.collect(); torch.cuda.empty_cache()
    del model, h_cpu; gc.collect(); torch.cuda.empty_cache()
    print('CAL512 CAPTURE DONE', round(time.time()-t0,1), flush=True)

if __name__ == '__main__': main()
