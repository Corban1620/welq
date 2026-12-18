"""exp118 sequential BF16 capture for cal512_qwen4: dense + per-expert Hessian means and counts."""
from __future__ import annotations
import sys, time, math, gc, json
from pathlib import Path
from types import MethodType
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask

def capture_pass(layer, tokens, h_cpu, layer_type, *, config=None, rotary_emb=None, write_output=True, bs=8, device='cuda:0',
                 role='teacher', hess_dir=None, verbose=False):
    """Run one BF16 layer pass over tokens (N x T, hidden [N,T,8192]) and capture Hessians.
    role='teacher': save H_t means to hess_dir/gateup.npy & down.npy, dense_t.pt, counts_t.json.
    role='quant':   blend H_q with H_t in hess_dir files -> H_seq, return dense_seq, counts_q, counts_t.
    """
    N, T = tokens.shape
    n_tokens = N * T
    t0 = time.time()
    H_dense = {}
    hooks = []
    targets = {}
    if layer_type == 'GDN':
        targets['linear_attn.in_proj_qkv'] = 'gdn_in'
        targets['linear_attn.out_proj'] = 'gdn_out'
    else:
        targets['self_attn.q_proj'] = 'qsa_q'
        targets['self_attn.k_proj'] = 'qsa_k'
        targets['self_attn.v_proj'] = 'qsa_v'
        targets['self_attn.o_proj'] = 'qsa_o'
        targets['self_attn.indexer.index_qk_proj'] = 'qsa_indexer'
    for mpath, key in targets.items():
        mod = layer
        for part in mpath.split('.'): mod = getattr(mod, part)
        def mk(kk):
            def hook(m, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                g = x.T @ x
                if kk in H_dense: H_dense[kk].add_(g)
                else: H_dense[kk] = g
                del x, g
            return hook
        hooks.append(mod.register_forward_pre_hook(mk(key)))
    # shared_down dense hook
    shared_down = torch.zeros((512, 512), dtype=torch.float32, device=device)
    shmod = layer.mlp.shared_expert.down_proj
    def shh(m, inp):
        x = inp[0].detach().reshape(-1, 512).float()
        shared_down.addmm_(x.T, x)
        del x
    hooks.append(shmod.register_forward_pre_hook(shh))
    # expert scratch on GPU
    H_ex = torch.zeros((256, 2048, 2048), dtype=torch.float32, device=device)
    H_exd = torch.zeros((256, 512, 512), dtype=torch.float32, device=device)
    H_layer_in = torch.zeros((2048, 2048), dtype=torch.float32, device=device)
    n_tok = torch.zeros((256,), dtype=torch.int64)
    experts = layer.mlp.experts
    orig_experts_fwd = experts.forward
    def custom_forward(self, hidden_states, top_k_index, top_k_weights):
        with torch.no_grad():
            final = torch.zeros_like(hidden_states)
            xf = hidden_states.detach().float()
            H_layer_in.addmm_(xf.T, xf)
            del xf
            flat = top_k_index.reshape(-1)
            vals = torch.unique(flat).tolist()
            # process in chunks of unique experts to limit memory; index ops per expert as exp117
            for e in vals:
                if e >= self.num_experts: continue
                sel = (flat == int(e)).nonzero(as_tuple=False).squeeze(1)
                K = int(top_k_index.shape[1])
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
    # reusable masks/pos for fixed bs
    am = torch.ones((bs, T), dtype=torch.long, device=device)
    dummy = torch.empty((bs, T, 2048), dtype=torch.bfloat16, device=device)
    pos = layer.rotary_emb if False else None
    # rotary is owned by caller model; compute via layer? pass in? use global helper mask from caller stored on layer?
    # We attach _exp118_rotary to layer in caller.
    assert config is not None and rotary_emb is not None
    pos = rotary_emb(dummy, torch.arange(T, device=device).view(1,1,-1).expand(4, bs, -1)[1:])
    conv = create_recurrent_attention_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    comp = create_compression_mask(config=config, inputs_embeds=dummy, attention_mask=am, cache=None)
    del dummy
    for a in range(0, N, bs):
        b = min(N, a + bs)
        h = h_cpu[a:b].to(device)
        ids = tokens[a:b].to(device)
        with torch.no_grad():
            out = layer(h, position_embeddings=pos, attention_mask=comp, conv_mask=conv, cache=None, ple_input_ids=ids)
        if write_output:
            h_cpu[a:b] = out.to(torch.bfloat16).cpu()
        del h, ids, out
        if verbose and ((a // bs) % 16 == 0):
            print(f'  capture {role} L batch {a}/{N} %.1fs' % (time.time()-t0), flush=True)
    for hk in hooks: hk.remove()
    experts.forward = orig_experts_fwd
    H_dense['layer_in'] = H_layer_in; H_dense['shared_down'] = shared_down
    dense_mean = {k: (v.cpu() / n_tokens).float() for k, v in H_dense.items()}
    counts = [int(x) for x in n_tok.tolist()]
    hess_dir = Path(hess_dir); hess_dir.mkdir(parents=True, exist_ok=True)
    gu_path = hess_dir / 'gateup.npy'; dn_path = hess_dir / 'down.npy'
    if role == 'teacher':
        gu = np.lib.format.open_memmap(str(gu_path), mode='w+', dtype=np.float16, shape=(256,2048,2048))
        dn = np.lib.format.open_memmap(str(dn_path), mode='w+', dtype=np.float16, shape=(256,512,512))
        ct = torch.tensor(counts, dtype=torch.float32, device=device).clamp_min(1.0)[:, None, None]
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16)
            hg = (H_ex[e0:e1] / ct[e0:e1]).half().cpu().numpy()
            hd = (H_exd[e0:e1] / ct[e0:e1]).half().cpu().numpy()
            hg[torch.tensor(counts[e0:e1]) == 0] = 0; hd[torch.tensor(counts[e0:e1]) == 0] = 0
            gu[e0:e1] = hg; dn[e0:e1] = hd
            del hg, hd
        gu.flush(); dn.flush(); del gu, dn
        torch.save(dense_mean, str(hess_dir / 'dense_t.pt'))
        (hess_dir / 'counts_t.json').write_text(json.dumps(counts))
        rec = dict(role='teacher', counts=counts, n_tokens=n_tokens, wall_s=round(time.time()-t0,1))
        del H_ex, H_exd, H_layer_in, H_dense, shared_down
        gc.collect(); torch.cuda.empty_cache()
        return rec
    else:
        # load teacher dense/counts; blend experts in place
        dense_t = torch.load(str(hess_dir / 'dense_t.pt'), weights_only=False)
        counts_t = json.load(open(hess_dir / 'counts_t.json'))
        dense_seq = {k: (0.8 * dense_mean[k] + 0.2 * dense_t[k].float()).float() for k in dense_mean}
        gu = np.load(str(gu_path), mmap_mode='r+')
        dn = np.load(str(dn_path), mmap_mode='r+')
        ct = torch.tensor(counts_t, dtype=torch.float32, device=device).clamp_min(1.0)[:, None, None]
        cq = torch.tensor(counts, dtype=torch.float32, device=device).clamp_min(1.0)[:, None, None]
        rel_sq = 0.0; rel_n = 0; max_rel = 0.0
        for e0 in range(0, 256, 16):
            e1 = min(256, e0 + 16)
            ht = torch.from_numpy(np.asarray(gu[e0:e1], dtype=np.float32)).to(device)
            hq = H_ex[e0:e1] / cq[e0:e1]
            vt = torch.tensor([x > 0 for x in counts_t[e0:e1]], device=device)[:,None,None]
            vq = torch.tensor([x > 0 for x in counts[e0:e1]], device=device)[:,None,None]
            seq = torch.where(vt | vq, torch.where(vq, 0.8*hq + 0.2*ht, ht), torch.zeros_like(ht))
            rel = ((hq - ht).square().sum(dim=(1,2)).sqrt() / ht.square().sum(dim=(1,2)).sqrt().clamp_min(1e-30))[(vt[:,0,0]) & (vq[:,0,0])]
            if rel.numel(): rel_sq += float(rel.square().sum()); rel_n += int(rel.numel()); max_rel = max(max_rel, float(rel.max()))
            gu[e0:e1] = seq.half().cpu().numpy(); del ht, hq, seq
            hd_t = torch.from_numpy(np.asarray(dn[e0:e1], dtype=np.float32)).to(device)
            hd_q = H_exd[e0:e1] / cq[e0:e1]
            seqd = torch.where(vt | vq, torch.where(vq, 0.8*hd_q + 0.2*hd_t, hd_t), torch.zeros_like(hd_t))
            dn[e0:e1] = seqd.half().cpu().numpy(); del hd_t, hd_q, seqd
        gu.flush(); dn.flush(); del gu, dn
        torch.save(dense_seq, str(hess_dir / 'dense_seq.pt'))
        rec = dict(role='quant', counts=counts, counts_t=counts_t, n_tokens=n_tokens,
                   hq_ht_expert_rel_rms=round((rel_sq/max(rel_n,1))**0.5,5), hq_ht_expert_rel_max=round(max_rel,5),
                   wall_s=round(time.time()-t0,1))
        del H_ex, H_exd, H_layer_in, H_dense, shared_down
        gc.collect(); torch.cuda.empty_cache()
        return rec
