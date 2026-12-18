"""exp120 Step 0.1: L20-29 per-layer routed-expert swap attribution on Agentic Coding,
gate_up vs down band split, v118 expert allocation audit and cal512 route-hit coverage."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
import numpy as np, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual)
from qwen4_stream117 import Qwen4StreamModel
from qwen4_packed118 import load_fixed_text, decode_lm_head_int6
from welq.eval.chat_kl_bench import load_manifest, load_input_cache, DEFAULT_MANIFEST
from packed118 import CKPT, BASE
from forensic119_lib import (MiaAccess, decode_layer_state_lowmem, make_layer_from_sd,
                             copy_into_layer, score_hidden_rows, merge_metrics,
                             TC_FULL, IN_FULL, CE_NF4, CE_BF16)
MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
REPO_EX = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
V118 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118')
RES = ROOT / 'exp_opt/exp_opt120/results'; WORK = ROOT / 'exp_opt/exp_opt120/work'
EXP_KEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']
GU_KEY = 'mlp.experts.gate_up_proj'; DN_KEY = 'mlp.experts.down_proj'

def build_batches(encoded, max_padded, max_batch):
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > max_padded or len(cand) > max_batch):
            batches.append(cur); cur = [it]
        else: cur = cand
    if cur: batches.append(cur)
    return batches

def prepare_batches(config, rotary, batches, eos, dev='cuda:0'):
    arr = np.memmap(str(V118 / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
    binfo = []; hidden = []
    with torch.no_grad():
        for batch in batches:
            B = len(batch); Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((B, Tmax), eos, dtype=torch.long)
            am = torch.zeros((B, Tmax), dtype=torch.long)
            valid = np.zeros((B, Tmax), dtype=bool)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
                valid[bi, :L] = True
            emb = torch.from_numpy(np.asarray(arr[ids.numpy()]).copy()).view(torch.bfloat16).to(dev)
            h = emb.cpu().repeat(1, 1, config.hc_count).contiguous().to(torch.bfloat16)
            hidden.append(h)
            ids_dev = ids.to(dev); am_dev = am.to(dev)
            conv_mask = create_recurrent_attention_mask(config=config, inputs_embeds=emb, attention_mask=am_dev, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids_dev, torch.full_like(ids_dev, eos)) if conv_mask is not None else ids_dev
            comp_mask = create_compression_mask(config=config, inputs_embeds=emb, attention_mask=am_dev, cache=None)
            pos = rotary(emb, torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, B, -1)[1:])
            binfo.append(dict(batch=batch, B=B, Tmax=Tmax, ids=ids_dev, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos,
                              valid=valid.reshape(-1)))
            del emb
    del arr
    return binfo, hidden

@torch.no_grad()
def forward_inplace(layer, H, binfo, L, route_acc=None):
    hook = None
    if route_acc is not None:
        cal = route_acc['cal512']; st = route_acc['state']
        def rh(m, inp, out):
            bi = st['bi']; st['bi'] += 1
            info = binfo[bi]; valid = info['valid']
            sel = out[2].detach().cpu().numpy().astype(np.int64)[valid]
            w = out[1].detach().float().cpu().numpy()[valid]
            cnt = np.bincount(sel.reshape(-1), minlength=256).astype(np.int64)
            wm = np.zeros(256, dtype=np.float64)
            np.add.at(wm, sel.reshape(-1), w.reshape(-1))
            st['counts'] += cnt; st['wm'] += wm
            # cal512 coverage over these routes
            ct = route_acc['counts_t'][sel]
            for t in (1, 4096):
                st[f'route_tot_{t}'] += int(ct.size)
                st[f'route_hit_{t}'] += int((ct >= t).sum())
                st[f'w_tot_{t}'] += float(w.sum())
                st[f'w_hit_{t}'] += float(w[ct >= t].sum())
        hook = layer.mlp.gate.register_forward_hook(rh)
    ng = layer.ple.ple_embedding.ngram_embedding if layer.ple is not None else None
    if ng is not None:
        table_nf4 = np.load(str(CE_NF4 / 'table.npy'), mmap_mode='r')
        ng._ctable = table_nf4
    for bi, info in enumerate(binfo):
        h = H[bi].to('cuda:0')
        out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                    conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
        H[bi] = out.to(torch.bfloat16).cpu()
        del h, out
    if hook is not None: hook.remove()

@torch.no_grad()
def forward_with_weights(layer, H_in, binfo, sd_base, mia_sd, rels):
    H = [h.clone() for h in H_in]
    copy_into_layer(layer, mia_sd, rels, 'cuda:0')
    forward_inplace(layer, H, binfo, -1, None)
    copy_into_layer(layer, sd_base, rels, 'cuda:0')
    return H

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-padded', type=int, default=6000)
    ap.add_argument('--max-batch', type=int, default=4)
    args = ap.parse_args()
    t00 = time.time()
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = [c for c in convs if c['domain'] == 'Agentic Coding']
    raw, encoded = load_input_cache(str(IN_FULL), sel)
    print('Agentic convs', len(encoded), 'assistant tokens', sum(len(x['tpos']) for x in encoded), flush=True)
    cfg_model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=1)
    config, rotary = cfg_model.config, cfg_model.rotary_emb
    eos = int(getattr(config, 'eos_token_id', 248044)); eos = eos[0] if isinstance(eos, (list, tuple)) else eos
    batches = build_batches(encoded, args.max_padded, args.max_batch)
    binfo, hidden = prepare_batches(config, rotary, batches, eos, dev='cuda:0')
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    print('batches', [(len(b), max(len(x['ids']) for x in b)) for b in batches], 'prep %.0fs' % (time.time()-t00), flush=True)
    # load Mia only for experts L20-29
    sys.path.insert(0, str(REPO_EX))
    import argparse as _ap
    from exllamav3 import model_init
    parser = _ap.ArgumentParser(); model_init.add_args(parser, cache=True)
    pa = parser.parse_args(['-m', str(MIA), '-cs', '256', '-nw'])
    res = model_init.init(pa, quiet=True, progress=False, device=torch.device('cuda:0'))
    model = res[0]; ma = MiaAccess(model)
    print('MIA loaded %.1fs alloc %.3f GiB' % (time.time()-t00, torch.cuda.memory_allocated()/2**30), flush=True)
    streams = {}  # name -> H list CPU
    streams['welq118_base'] = hidden
    active_swaps = []  # (name,L)
    bands = {} # name -> H
    allocations = []
    routing = {}
    # load layers sequentially
    for L in range(40):
        tl = time.time()
        ld = torch.load(str(V118 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        allocations.append(dict(kind='alloc120', layer=L, type=ld['meta']['type'],
                                n_2_0=int(ld['meta']['n_2_0']), n_2_5=int(ld['meta']['n_2_5']), n_3_0=int(ld['meta']['n_3_0']),
                                stored_bytes=int(ld['meta']['stored_bytes']), expert_bytes=int(ld['meta']['expert_bytes']),
                                counts_t=[int(x) for x in ld['meta']['counts_t']]))
        sd_base = decode_layer_state_lowmem(ld, device='cuda:0', exp_bs=8)
        layer, _ = make_layer_from_sd(config, L, sd_base, None, wm, device='cuda:0')
        mia_sd = None
        if 20 <= L <= 29:
            t_ext = time.time()
            gu, dn = ma.experts(L)
            mia_sd = {GU_KEY: gu, DN_KEY: dn}
            t_ext = time.time() - t_ext
            # routing capture on base stream if <=29
            counts_t = np.asarray(ld['meta']['counts_t'], dtype=np.int64)
            route_acc = dict(cal512=counts_t>0, counts_t=counts_t,
                             state=dict(bi=0, counts=np.zeros(256, dtype=np.int64), wm=np.zeros(256, dtype=np.float64),
                                        route_tot_1=0, route_hit_1=0, w_tot_1=0.0, w_hit_1=0.0,
                                        route_tot_4096=0, route_hit_4096=0, w_tot_4096=0.0, w_hit_4096=0.0))
        else:
            t_ext = 0.0; route_acc = None
        # at L20 create band streams from current base input BEFORE base forward
        if L == 20:
            bands['swap_L20_29_gu'] = forward_with_weights(layer, streams['welq118_base'], binfo, sd_base, mia_sd, [GU_KEY])
            bands['swap_L20_29_dn'] = forward_with_weights(layer, streams['welq118_base'], binfo, sd_base, mia_sd, [DN_KEY])
            print('  created band gu/dn streams %.0fs' % (time.time()-t00), flush=True)
        # create swap_L stream at L using current base input
        if 20 <= L <= 29:
            streams[f'swap_L{L}'] = forward_with_weights(layer, streams['welq118_base'], binfo, sd_base, mia_sd, EXP_KEYS)
            # update existing active swaps (created before L) with base weights already set
            for (nm, sl) in active_swaps:
                forward_inplace(layer, streams[nm], binfo, L, None)
            # update band streams with their swapped weights at this L
            for bn, rels in [('swap_L20_29_gu', [GU_KEY]), ('swap_L20_29_dn', [DN_KEY])]:
                copy_into_layer(layer, mia_sd, rels, 'cuda:0')
                forward_inplace(layer, bands[bn], binfo, L, None)
                copy_into_layer(layer, sd_base, rels, 'cuda:0')
            active_swaps.append((f'swap_L{L}', L))
            # base stream forward with route capture
            forward_inplace(layer, streams['welq118_base'], binfo, L, route_acc)
            st = route_acc['state']
            routing[L] = dict(counts=[int(x) for x in st['counts']], wm=[float(x) for x in st['wm']],
                              route_tot_1=st['route_tot_1'], route_hit_1=st['route_hit_1'],
                              w_tot_1=st['w_tot_1'], w_hit_1=st['w_hit_1'],
                              route_tot_4096=st['route_tot_4096'], route_hit_4096=st['route_hit_4096'],
                              w_tot_4096=st['w_tot_4096'], w_hit_4096=st['w_hit_4096'])
        else:
            if L < 20:
                forward_inplace(layer, streams['welq118_base'], binfo, L, None)
            else:
                # L>=30: all active streams use base weights
                for nm, _ in active_swaps:
                    forward_inplace(layer, streams[nm], binfo, L, None)
                for bn in ['swap_L20_29_gu', 'swap_L20_29_dn']:
                    forward_inplace(layer, bands[bn], binfo, L, None)
                forward_inplace(layer, streams['welq118_base'], binfo, L, None)
        wall = time.time() - tl
        print('LAYER', L, 'wall %.1fs ext %.1fs elapsed %.0fs' % (wall, t_ext, time.time()-t00), flush=True)
        del layer, sd_base, ld
        if mia_sd is not None:
            del mia_sd
        gc.collect(); torch.cuda.empty_cache()
    # assemble all streams
    for nm, _ in active_swaps:
        streams[nm] = streams[nm]
    for bn in bands: streams[bn] = bands[bn]
    del ma, model, res; gc.collect(); torch.cuda.empty_cache()
    # mixer and score all
    fixed = load_fixed_text(V118, device='cuda:0')
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    miss, unexp = mixer.load_state_dict({k: v for k, v in fixed.items()}, strict=False, assign=True)
    assert not unexp and not miss, (miss, unexp)
    del fixed
    lm_meta = json.load(open(V118 / 'lm_head_meta.json'))
    Wlm = decode_lm_head_int6(V118, meta=lm_meta, device='cuda:0', dtype=torch.bfloat16)
    out_runs = open(RES / 'step0_swaps120.jsonl', 'w')
    for run in ['welq118_base'] + [f'swap_L{L}' for L in range(20, 30)] + ['swap_L20_29_gu', 'swap_L20_29_dn']:
        H = streams[run]; t0 = time.time(); per_conv = []
        for bi, info in enumerate(binfo):
            with torch.no_grad():
                h = H[bi].to('cuda:0'); mixed = mixer(h); mixed_cpu = mixed.to(torch.bfloat16).cpu(); del h, mixed
            for bj, it in enumerate(info['batch']):
                cid = it['conv']['id']; res = score_hidden_rows(mixed_cpu[bj], it['tpos'], it['ids'], Wlm,
                                                                Path(TC_FULL) / f'{cid}.npy', device='cuda:0')
                per_conv.append(dict(id=cid, domain=it['conv']['domain'], **res))
            del mixed_cpu
        pd, ov = merge_metrics(per_conv)
        rec = dict(kind='step0_swap120', run=run, overall=ov, per_domain=pd, per_conv=per_conv,
                   wall_s=round(time.time()-t0, 1), lm_head='had2048_unif_int6')
        out_runs.write(json.dumps(rec, sort_keys=True) + '\n'); out_runs.flush()
        print('RUN', run, json.dumps(ov, sort_keys=True), flush=True)
    out_runs.close()
    with open(RES / 'step0_alloc120.jsonl', 'w') as f:
        for r in allocations: f.write(json.dumps(r, sort_keys=True) + '\n')
    with open(RES / 'step0_routing120.jsonl', 'w') as f:
        for L, r in routing.items():
            r = dict(kind='step0_routing120', layer=L, type='GDN' if L%4!=3 else 'QSA', **r)
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('STEP0_SWAPS_DONE wall %.0fs' % (time.time()-t00), flush=True)

if __name__ == '__main__':
    main()
