"""exp168 Step 1: quantize the native Sage-A1.5 MTP layer.

INT8 H-weighted LDLQ+BCD for fc/attn/shared/fc, WELQ 4.0 bpw for the 256 routed
experts, raw BF16 norms/router.  Captures calibration Hessians over the
pre-final main hidden stream + next-token embeddings."""
from __future__ import annotations
import os, sys, json, time, gc, collections, types
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt118/scripts'),
                str(ROOT / 'exp_opt/exp_opt119/scripts'),
                str(ROOT / 'exp_opt/exp_opt120/scripts'),
                str(ROOT / 'exp_opt/exp_opt121/scripts'),
                str(ROOT / 'exp_opt/exp_opt123/scripts'),
                str(ROOT / 'exp_opt/exp_opt124/scripts'),
                str(ROOT / 'exp_opt/exp_opt125/scripts'),
                str(ROOT / 'exp_opt/exp_opt127/scripts'),
                str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeDecoderLayer, Qwen3_5MoeRMSNorm
import common168 as C
from step1_build168 import (DenseHessCapture, ExpertHessCapture, compute_scores_sage,
                            quantize_dense_layer, allocate_rates, make_codecs)
from common125 import quantize_experts125
from int8_dense162 import prep_chol, int8_ldlq_bcd_rows, relative_err_h
from quant121 import N_PRIOR_DEFAULT

DEV = torch.device('cuda:0')
GAMMAS = (0.35, 0.06)

def load_mtp_module(config):
    src = C.SRC
    # layer tensors from model-mtp.safetensors prefix mtp.layers.0.
    with safe_open(str(src / 'model-mtp.safetensors'), framework='pt', device='cpu') as fh:
        keys = list(fh.keys())
        gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
        dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        sd = {}
        for k in keys:
            if not k.startswith('mtp.layers.0.'):
                continue
            rel = k[len('mtp.layers.0.'):]
            if rel.startswith('mlp.experts.'):
                parts = rel.split('.'); eid = int(parts[2]); proj = parts[3]
                t = fh.get_tensor(k)
                if proj == 'gate_proj': gu[eid, :512].copy_(t)
                elif proj == 'up_proj': gu[eid, 512:].copy_(t)
                elif proj == 'down_proj': dn[eid].copy_(t)
            else:
                sd[rel] = fh.get_tensor(k).clone()
        sd['mlp.experts.gate_up_proj'] = gu
        sd['mlp.experts.down_proj'] = dn
        extra = {k: fh.get_tensor(k).clone() for k in keys if k in
                 ('mtp.fc.weight', 'mtp.pre_fc_norm_embedding.weight',
                  'mtp.pre_fc_norm_hidden.weight', 'mtp.norm.weight')}
    with torch.device('meta'):
        layer = Qwen3_5MoeDecoderLayer(config, 3)  # full_attention layer class
        pre_emb = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        pre_hid = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    miss, unexp = layer.load_state_dict(sd, strict=False, assign=True)
    if miss or unexp:
        raise RuntimeError(f'MTP layer mismatch missing={miss[:4]} unexpected={unexp[:4]}')
    layer = layer.to(device=DEV); layer.eval()
    for p in layer.parameters(): p.requires_grad_(False)
    pre_emb.load_state_dict({'weight': extra['mtp.pre_fc_norm_embedding.weight']}, assign=True)
    pre_hid.load_state_dict({'weight': extra['mtp.pre_fc_norm_hidden.weight']}, assign=True)
    norm.load_state_dict({'weight': extra['mtp.norm.weight']}, assign=True)
    pre_emb = pre_emb.to(device=DEV).eval(); pre_hid = pre_hid.to(device=DEV).eval(); norm = norm.to(device=DEV).eval()
    for m in (pre_emb, pre_hid, norm):
        for p in m.parameters(): p.requires_grad_(False)
    fc = torch.nn.Linear(4096, 2048, bias=False, dtype=torch.bfloat16, device=DEV)
    with torch.no_grad(): fc.weight.copy_(extra['mtp.fc.weight'].to(device=DEV, dtype=torch.bfloat16))
    fc.eval()
    return layer, fc, pre_emb, pre_hid, norm


@torch.no_grad()
def main():
    t0 = time.time(); out = C.RES / 'step1_mtp168.jsonl'
    if out.exists(): out.unlink()
    for d in (C.WORK / 'mtp',):
        d.mkdir(parents=True, exist_ok=True)
    cfg_root = AutoConfig.from_pretrained(str(C.SRC_ROOT), trust_remote_code=True)
    config = cfg_root.text_config; config._attn_implementation = 'eager'
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTextRotaryEmbedding
    from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask
    rot = Qwen3_5MoeTextRotaryEmbedding(config)
    rot.inv_freq = rot.inv_freq.to(DEV, dtype=torch.float32)
    rot.original_inv_freq = rot.original_inv_freq.to(DEV, dtype=torch.float32)
    layer, fc, pre_emb, pre_hid, norm = load_mtp_module(config)
    # calibration data
    z = np.load(C.CAL_NPZ)
    chat = z['chat']; prose = z['prose']
    cal_ids = np.concatenate([chat[:, :C.CHAT_H_WIN_PER_SOURCE, :].reshape(-1, C.WINDOW_LEN),
                              prose[:C.PROSE_H_WIN]], axis=0)
    hid_mm = np.load(str(C.TEACHER / 'cal_hidden_final.npy'))
    assert hid_mm.shape == (C.H_WINDOWS, C.WINDOW_LEN, C.HIDDEN), hid_mm.shape
    # load embed table CPU
    wm = json.load(open(C.SRC / 'model.safetensors.index.json'))['weight_map']
    with safe_open(str(C.SRC / wm['model.language_model.embed_tokens.weight']), framework='pt', device='cpu') as fh:
        embed_cpu = fh.get_tensor('model.language_model.embed_tokens.weight').clone()
    batches = []
    for b in range(6):
        win = ([i for i in range(142) if (i < 120 and i // 24 == b) or (b == 5 and i >= 120)])
        for j in range(0, len(win), 4):
            batches.append(dict(windows=win[j:j + 4], bucket=b))
    # capture Hessians
    dcap = DenseHessCapture(layer, 3, DEV)
    ecap = ExpertHessCapture(layer, DEV)
    H_fc = torch.zeros((4096, 4096), dtype=torch.float32, device=DEV)
    def fc_hook(mod, inp):
        x = inp[0].detach().float().reshape(-1, 4096)
        H_fc.addmm_(x.T, x)
    hfc = fc.register_forward_pre_hook(fc_hook)
    total_tokens = 0
    tcap = time.time()
    for bi, bt in enumerate(batches):
        wid = bt['windows']; ecap.cur_bucket = int(bt['bucket'])
        hfull = torch.from_numpy(hid_mm[wid].copy()).view(torch.bfloat16).to(DEV)
        h = hfull[:, :-1].contiguous()          # post-final-norm hidden at token t
        ids = torch.from_numpy(cal_ids[wid, 1:].astype(np.int64))
        e = F.embedding(ids, embed_cpu).to(DEV, dtype=torch.bfloat16)  # embed(token t+1)
        he = pre_hid(h); ee = pre_emb(e)
        cat = torch.cat([ee, he], dim=-1).contiguous()
        x = fc(cat)
        B, T, _ = x.shape
        pos4 = torch.arange(T, device=DEV).view(1, 1, -1).expand(4, B, -1)
        pe = rot(x, pos4[1:])
        cm = create_causal_mask(config=config, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos4[0])
        y = layer(x, position_embeddings=pe, attention_mask=cm, position_ids=pos4[0], cache=None, use_cache=False)
        if isinstance(y, tuple): y = y[0]
        total_tokens += len(wid) * C.WINDOW_LEN
        if (bi + 1) % 12 == 0: print(f'[mtp168] cal {bi+1}/{len(batches)} wall={time.time()-tcap:.1f}s', flush=True)
        del hfull, h, ids, e, he, ee, cat, x, pe, cm, y
    torch.cuda.synchronize(); hfc.remove()
    dense_h = dcap.finish(total_tokens)
    dense_h['fc_in'] = (H_fc / float(total_tokens)).float()
    counts_t, counts_bucket, Hin, gdiag = ecap.finish(total_tokens)
    Hgu = ecap.H_ex; Hdn = ecap.H_exd
    print('[mtp168] Hessians captured', round(time.time() - tcap, 1), 'counts', int(counts_t.sum()), flush=True)
    # dense map includes fc
    sd_layer = layer.state_dict()
    dense_map = {'fc.weight': 'fc_in',
                 'self_attn.q_proj.weight': 'attn_in', 'self_attn.k_proj.weight': 'attn_in',
                 'self_attn.v_proj.weight': 'attn_in', 'self_attn.o_proj.weight': 'attn_out',
                 'mlp.shared_expert.gate_proj.weight': 'ffn_in',
                 'mlp.shared_expert.up_proj.weight': 'ffn_in',
                 'mlp.shared_expert.down_proj.weight': 'ffn_act'}
    # Need W for fc; quantize separately with H_fc, then layer dense
    dense_out = {}
    Wfc = fc.weight.detach().float().contiguous()
    t1 = time.time()
    Lc, Hd = prep_chol(dense_h['fc_in'], damp=1e-3)
    q, s = int8_ldlq_bcd_rows(Wfc, dense_h['fc_in'], passes=2, damp=1e-3, chol=(Lc, Hd))
    dense_out['fc.weight'] = dict(kind='int8', q=q.contiguous(), scale=s.contiguous(),
                                  rel_err_h=relative_err_h(q, s, Wfc, dense_h['fc_in']))
    del Wfc, q, s
    for rel, hkey in dense_map.items():
        if rel == 'fc.weight': continue
        W = layer.get_parameter(rel).detach().float().contiguous()
        H = dense_h[hkey]
        Lc, Hd = prep_chol(H, damp=1e-3)
        q, s = int8_ldlq_bcd_rows(W, H, passes=2, damp=1e-3, chol=(Lc, Hd))
        dense_out[rel] = dict(kind='int8', q=q.contiguous(), scale=s.contiguous(),
                              rel_err_h=relative_err_h(q, s, W, H))
        del W, q, s
    print('[mtp168] dense INT8 done', round(time.time() - t1, 1), flush=True)
    raw = {'pre_fc_norm_embedding.weight': pre_emb.weight.detach().to('cpu', torch.bfloat16).clone(),
           'pre_fc_norm_hidden.weight': pre_hid.weight.detach().to('cpu', torch.bfloat16).clone(),
           'norm.weight': norm.weight.detach().to('cpu', torch.bfloat16).clone()}
    skip_ex = {k for k in sd_layer if k.startswith('mlp.experts.')}
    for k, v in sd_layer.items():
        if k in dense_map or k.startswith('mlp.experts.'):
            continue
        raw[k] = v.detach().to('cpu').contiguous().clone()
    Wgu = sd_layer['mlp.experts.gate_up_proj'].detach().to('cpu', torch.bfloat16).contiguous().clone()
    Wdn = sd_layer['mlp.experts.down_proj'].detach().to('cpu', torch.bfloat16).contiguous().clone()
    codecs = make_codecs(DEV)
    rates = [4.0] * 256
    t2 = time.time()
    ex_new, rms_all, wall_q, qrecs, diag = quantize_experts125(
        0, Wgu, Wdn, rates, Hgu, Hdn, counts_t, Hin, gdiag, codecs, DEV,
        gammas=GAMMAS, n_prior=N_PRIOR_DEFAULT)
    print('[mtp168] experts 4.0 done', round(time.time() - t2, 1), flush=True)
    # save using same save_layer schema
    from step1_build168 import save_layer
    meta = dict(tier='mtp', layer=0, type='full_attention', mtp=True,
                dense_bytes=sum(int(e['q'].numel() + e['scale'].numel() * 2) for e in dense_out.values()),
                raw_bytes=sum(int(v.numel() * v.element_size()) for v in raw.values()),
                expert_bytes=sum(int(v.numel() * v.element_size()) for dr in ex_new.values() for g in dr.values()
                                 for v in (g['packed'], g['su'], g['sv'], g['Delta'])),
                counts_t=[int(x) for x in counts_t], counts_bucket=counts_bucket.tolist(),
                mean_rms=float(np.mean(rms_all)), max_rms=float(np.max(rms_all)),
                gdiag=float(gdiag), n_prior=float(N_PRIOR_DEFAULT), gammas=list(GAMMAS),
                n_tokens=int(total_tokens), wall_s=round(time.time() - t0, 1))
    outdir = C.WORK / 'mtp'; outdir.mkdir(parents=True, exist_ok=True)
    path, fbytes, info = save_layer(outdir, 0, 'full_attention', dense_out, raw, ex_new, meta)
    # rename output to mtp.safetensors
    final = outdir / 'mtp.safetensors'
    if final.exists(): final.unlink()
    os.replace(path, final)
    info['mtp'] = True; info['mtp_files'] = dict(embed_norm='pre_fc_norm_embedding.weight',
        hidden_norm='pre_fc_norm_hidden.weight', final_norm='norm.weight')
    # patch metadata info in file (re-save would be costly; regenerate file metadata not critical since keys same; rewrite info via loading? simpler read+save no; metadata info lacks mtp flags but fine; save_layer metadata has info with keys; loader can infer)
    rec = dict(kind='mtp_quant168', bytes=int(final.stat().st_size), path=str(final.relative_to(ROOT)),
               dense=meta['dense_bytes'], raw=meta['raw_bytes'], expert=meta['expert_bytes'],
               mean_rms=meta['mean_rms'], max_rms=meta['max_rms'], wall_s=meta['wall_s'],
               disk_free_gib=C.disk_free_gib())
    C.append(out, rec)
    print('MTP168 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
