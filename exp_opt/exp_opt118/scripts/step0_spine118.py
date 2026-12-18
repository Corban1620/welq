"""exp118 Step0.2: P2B16 [0.35,0.06] vs P4aB16 [0.45,0.20,0.08,0.03] on L0 Spine-Col256-4bpw."""
from __future__ import annotations
import sys, json, time, math, gc, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from qwen4_stream117 import Qwen4StreamModel
from welq.quant.moe_quant import quantize_welq_batch, choose_blk, GAM_R0
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
EXP = ROOT / 'exp_opt/exp_opt118'; WORK = EXP / 'work'; RES = EXP / 'results'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
TOK = WORK / 'cal512_qwen4.pt'
MIA_QSA_KEYS = ['self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight','self_attn.o_proj.weight','self_attn.indexer.index_qk_proj.weight']
GDN_KEYS = ['linear_attn.in_proj_qkv.weight','linear_attn.in_proj_z.weight','linear_attn.out_proj.weight']
SHARED_KEYS = ['mlp.shared_expert.gate_proj.weight','mlp.shared_expert.up_proj.weight','mlp.shared_expert.down_proj.weight']
HKEYS = {
 'linear_attn.in_proj_qkv.weight':'gdn_in','linear_attn.in_proj_z.weight':'gdn_in','linear_attn.out_proj.weight':'gdn_out',
 'mlp.shared_expert.gate_proj.weight':'layer_in','mlp.shared_expert.up_proj.weight':'layer_in','mlp.shared_expert.down_proj.weight':'shared_down',
}
MODMAP = {
 'linear_attn.in_proj_qkv.weight':'linear_attn.in_proj_qkv',
 'linear_attn.in_proj_z.weight':'linear_attn.in_proj_z',
 'linear_attn.out_proj.weight':'linear_attn.out_proj',
 'mlp.shared_expert.gate_proj.weight':'mlp.shared_expert.gate_proj',
 'mlp.shared_expert.up_proj.weight':'mlp.shared_expert.up_proj',
 'mlp.shared_expert.down_proj.weight':'mlp.shared_expert.down_proj',
}

def load_l0_tensors():
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    out = {}
    for rel in GDN_KEYS + SHARED_KEYS:
        k = f'model.language_model.layers.0.{rel}'
        with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
            out[rel] = fh.get_tensor(k)
    return out

def capture_l0_dense(tokens, bs=8):
    dev = 'cuda:0'; N, T = tokens.shape
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    layer = model._make_layer(0)
    # replace experts with zero-return to skip MoE compute while keeping hooks/dense inputs intact
    def _zero_experts(self, hidden_states, top_k_index, top_k_weights):
        return torch.zeros_like(hidden_states)
    import types
    layer.mlp.experts.forward = types.MethodType(_zero_experts, layer.mlp.experts)
    H = {k: None for k in ['gdn_in','gdn_out','layer_in','shared_down']}
    dense_mods = {'gdn_in':'linear_attn.in_proj_qkv', 'gdn_out':'linear_attn.out_proj',
                  'layer_in':'mlp.shared_expert.gate_proj', 'shared_down':'mlp.shared_expert.down_proj'}
    hooks = []
    for hk, mpath in dense_mods.items():
        mod = layer
        for part in mpath.split('.'): mod = getattr(mod, part)
        def mk(key):
            def h(m, inp):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                g = x.T @ x
                H[key] = g if H[key] is None else H[key] + g
            return h
        hooks.append(mod.register_forward_pre_hook(mk(hk)))
    # embedding
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    dummy = torch.empty((bs, T, 2048), dtype=torch.bfloat16, device=dev)
    am = torch.ones((bs, T), dtype=torch.long, device=dev)
    pos = model.rotary_emb(dummy, torch.arange(T, device=dev).view(1,1,-1).expand(4,bs,-1)[1:])
    conv = create_recurrent_attention_mask(config=model.config, inputs_embeds=dummy, attention_mask=am, cache=None)
    comp = create_compression_mask(config=model.config, inputs_embeds=dummy, attention_mask=am, cache=None)
    t0 = time.time(); ntok = 0
    with torch.no_grad():
        for a in range(0, N, bs):
            b = min(N, a + bs)
            ids = tokens[a:b].to(dev)
            emb = torch.nn.functional.embedding(ids, Wemb)
            h = emb.repeat(1,1,4).contiguous()
            _ = layer(h, position_embeddings=pos, attention_mask=comp, conv_mask=conv, cache=None, ple_input_ids=ids)
            ntok += b * T
            del ids, emb, h
    for hk in hooks: hk.remove()
    del Wemb, layer, model, dummy
    gc.collect(); torch.cuda.empty_cache()
    H_mean = {k: (v.cpu() / ntok).float() for k, v in H.items()}
    return H_mean, ntok, time.time() - t0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bs', type=int, default=8); args = ap.parse_args()
    tokens = torch.load(str(TOK), weights_only=False)['tokens'].long()
    assert tokens.shape == (512, 1024)
    H_mean, ntok, cap_s = capture_l0_dense(tokens, args.bs)
    print('captured L0 dense H', ntok, 'wall', round(cap_s,1), {k:tuple(v.shape) for k,v in H_mean.items()}, flush=True)
    tensors = load_l0_tensors()
    codec = Col256Codec(4.0, None, rate_n_lut(4.0))
    settings = [('P4aB16', GAM_R0), ('P2B16', (0.35, 0.06))]
    recs = {}; per_mat = []
    for label, gammas in settings:
        t_set = time.time(); sqnr_sig = sqnr_err = 0.0; wall_tot = 0.0
        for rel in GDN_KEYS + SHARED_KEYS:
            hk = HKEYS[rel]; H = H_mean[hk].clone()
            d = H.diagonal().mean().clamp_min(1e-12)
            Hn = (H.float() + 1e-6 * d * torch.eye(H.shape[0], dtype=torch.float32)).contiguous()
            W = tensors[rel]
            t1 = time.time()
            r = quantize_welq_batch(W.float()[None], Hn[None].to(codec.device), bpw=4.0,
                                    n_lut=rate_n_lut(4.0), codec=codec, blk=choose_blk(W.shape[1]), blk_out=128,
                                    mult=1.04, p_bal=1.0, su_mode='blend05', gammas=tuple(gammas))
            st = r['stats']; assert st['bit_error_max'] == 0.0
            ws = time.time() - t1; wall_tot += ws
            Wq = r['W'][0].float(); Wf = W.float(); err = Wq - Wf
            sig = float(((Wf @ Hn) * Wf).sum()); er = float(((err @ Hn) * err).sum())
            sqnr = 10 * math.log10(sig / max(er, 1e-30))
            if rel in GDN_KEYS:
                sqnr_sig += sig; sqnr_err += er
            rec = dict(kind='p2b16_matrix', setting=label, key=rel, bpw=4.0, stored_bytes=int(st['stored_bytes']),
                       rms=float(st['rms'][0]), sqnr_db=round(sqnr,4), wall_s=round(ws,2),
                       bit_error_max=0.0, delta_bytes=0, n_lut=rate_n_lut(4.0))
            per_mat.append(rec)
            print(label, rel, 'wall %.1fs rms %.4f hsqnr %.2f' % (ws, st['rms'][0], sqnr), flush=True)
            del r, Wq, Wf, err, Hn
            gc.collect(); torch.cuda.empty_cache()
        gdn_sqnr = 10 * math.log10(sqnr_sig / max(sqnr_err, 1e-30))
        recs[label] = dict(kind='p2b16_setting', setting=label, gammas=list(gammas), n_bcd_passes=len(gammas),
                           gdn_h_sqnr_db=round(gdn_sqnr,4), wall_s=round(wall_tot,2), captured_s=round(cap_s,1))
        print('SETTING', label, recs[label], flush=True)
    delta = abs(recs['P2B16']['gdn_h_sqnr_db'] - recs['P4aB16']['gdn_h_sqnr_db'])
    speedup = recs['P4aB16']['wall_s'] / max(recs['P2B16']['wall_s'], 1e-9)
    within = delta <= 0.05
    chosen = 'P2B16' if within else 'P4aB16'
    summary = dict(kind='p2b16_summary', delta_h_sqnr_db=round(delta,4), assert_within_005=bool(within),
                   chosen=chosen, chosen_gammas=list((0.35,0.06) if within else GAM_R0),
                   p4a_wall_s=recs['P4aB16']['wall_s'], p2b_wall_s=recs['P2B16']['wall_s'],
                   speedup_ratio=round(speedup,3), bpar=16, n_blocks='GDN3+shared3 L0',
                   capture_wall_s=round(cap_s,1))
    out = RES / 'step0_p2b16_118.jsonl'
    with open(out, 'w') as f:
        for r in per_mat: f.write(json.dumps(r, sort_keys=True) + '\n')
        for label, _ in settings: f.write(json.dumps(recs[label], sort_keys=True) + '\n')
        f.write(json.dumps(summary, sort_keys=True) + '\n')
    print('SUMMARY', summary)
if __name__ == '__main__': main()
