"""exp119 Step A.1: 3-minute-class Agentic Coding forensic autopsy (v118 vs Mia, 10 swaps).

Runs under the patched q4_35b ExLlamaV3 runtime (tabby-venv, HSA_OVERRIDE=12.0.0,
LD_PRELOAD=aligned_new.so) with transformers 5.27 deps and repo PYTHONPATH.
All component swaps are on-the-fly layered: v118 packed layers decode once per layer,
Mia components are dequantised once per layer, and all 11 runs are advanced together
through that shared layer module via in-place parameter swaps.
"""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
import numpy as np
import torch

from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual)
from qwen4_stream117 import Qwen4StreamModel
from qwen4_packed118 import load_fixed_text, decode_lm_head_int6
from welq.eval.chat_kl_bench import (load_manifest, select_convs, load_input_cache,
                                     DOMAINS, DEFAULT_MANIFEST)
from packed118 import CKPT, BASE, WORK, RES
from forensic119_lib import (MiaAccess, decode_layer_state_lowmem, make_layer_from_sd,
                             copy_into_layer, score_hidden_rows, merge_metrics,
                             TC_FULL, IN_FULL, CE_BF16, CE_NF4, CE_MIA, EXP, WORK119, RES119)

MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
REPO_EX = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
MIA_TABLE_DIR = WORK119 / 'engram_compact_full_mia'
MIA_LM_PATH = WORK119 / 'mia_lm_head_bf16.pt'

RUNS = ['welq118_base', 'swap_engram', 'swap_spine_all', 'swap_GDN_only', 'swap_QSA_only',
        'swap_routed_all', 'swap_L0_9', 'swap_L10_19', 'swap_L20_29', 'swap_L30_39', 'swap_lm_head']
BANDS = {'swap_L0_9': (0, 9), 'swap_L10_19': (10, 19), 'swap_L20_29': (20, 29), 'swap_L30_39': (30, 39)}
EXP_KEYS = ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']


def build_batches(encoded, max_padded, max_batch):
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > max_padded or len(cand) > max_batch):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur:
        batches.append(cur)
    return batches


def prepare_batches(config, rotary_emb, batches, eos, dev='cuda:0'):
    arr = np.memmap(str(CKPT / 'embed_tokens.bin'), dtype=np.uint16, mode='r', shape=(248320, 2048))
    binfo = []; hidden = []
    with torch.no_grad():
        for batch in batches:
            B = len(batch); Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((B, Tmax), eos, dtype=torch.long)
            am = torch.zeros((B, Tmax), dtype=torch.long)
            lens = []
            valid = np.zeros((B, Tmax), dtype=bool)
            tgt = np.zeros((B, Tmax), dtype=bool)
            for bi, it in enumerate(batch):
                L = len(it['ids']); lens.append(L)
                ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long)
                am[bi, :L] = 1
                valid[bi, :L] = True
                for p in it['tpos']:
                    if 0 <= p - 1 < Tmax:
                        tgt[bi, p - 1] = True
            ids_np = ids.numpy()
            emb_np = np.asarray(arr[ids_np])  # [B,T,2048] uint16
            emb = torch.from_numpy(emb_np.copy()).view(torch.bfloat16).to(dev)
            h = emb.cpu().repeat(1, 1, config.hc_count).contiguous().to(torch.bfloat16)
            hidden.append(h)
            ids_dev = ids.to(dev); am_dev = am.to(dev)
            conv_mask = create_recurrent_attention_mask(config=config, inputs_embeds=emb,
                                                       attention_mask=am_dev, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids_dev, torch.full_like(ids_dev, eos)) if conv_mask is not None else ids_dev
            comp_mask = create_compression_mask(config=config, inputs_embeds=emb,
                                                attention_mask=am_dev, cache=None)
            pos = rotary_emb(emb, torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, B, -1)[1:])
            binfo.append(dict(batch=batch, B=B, Tmax=Tmax, ids=ids_dev, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos,
                              valid_np=valid.reshape(-1), tgt_np=tgt.reshape(-1),
                              valid_bool=valid, tgt_bool=tgt, lens=lens))
            del emb
    del arr
    return binfo, hidden


@torch.no_grad()
def forward_batches(run, layer, binfo, H, dev, table_nf4, table_mia, layer_idx):
    ng = layer.ple.ple_embedding.ngram_embedding if layer.ple is not None else None
    if ng is not None:
        ng._ctable = table_mia if (layer_idx == 1 and run == 'swap_engram') else table_nf4
    for bi, info in enumerate(binfo):
        h = H[run][bi].to(dev, non_blocking=False)
        out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                    conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
        H[run][bi] = out.to(torch.bfloat16).cpu()
        del h, out


def make_route_hook(layer_idx, layer, ld, binfo, route_acc, route_global):
    counts_t = np.asarray(ld['meta']['counts_t'], dtype=np.float64)
    cal = counts_t > 0
    thrs = [1, 10, 100, 1024, 4096]
    state = dict(layer=layer_idx, bi=0, cal=cal, cal_n=int(cal.sum()),
                 route_total=0, route_hit=0, w_total=0.0, w_hit=0.0, tok_total=0, tok_all_hit=0,
                 route_total_t=0, route_hit_t=0, w_total_t=0.0, w_hit_t=0.0, tok_total_t=0, tok_all_hit_t=0,
                 thr={t: [0, 0, 0.0, 0.0] for t in thrs},
                 uniq_sel=np.zeros(256, dtype=bool))

    def hook(mod, inp, out):
        info = binfo[state['bi']]
        bsz = state['bi']
        state['bi'] += 1
        # out = (router_logits, routing_weights, selected_experts)
        sel = out[2].detach().cpu().numpy().astype(np.int64)
        w = out[1].detach().float().cpu().numpy()
        valid = info['valid_np']; tgt = info['tgt_np']
        sel_v = sel[valid]; w_v = w[valid]
        hits = cal[sel_v]
        state['route_total'] += int(hits.size)
        state['route_hit'] += int(hits.sum())
        state['w_total'] += float(w_v.sum())
        state['w_hit'] += float((w_v * hits).sum())
        state['tok_total'] += int(sel_v.shape[0])
        state['tok_all_hit'] += int(hits.all(axis=1).sum())
        state['uniq_sel'] |= np.bincount(sel_v.reshape(-1), minlength=256) > 0
        for t in thrs:
            ht = counts_t[sel_v] >= t
            st = state['thr'][t]
            st[0] += int(ht.size); st[1] += int(ht.sum())
            st[2] += float(w_v.sum()); st[3] += float((w_v * ht).sum())
        sel_t = sel[tgt]; w_t = w[tgt]
        hits_t = cal[sel_t]
        state['route_total_t'] += int(hits_t.size)
        state['route_hit_t'] += int(hits_t.sum())
        state['w_total_t'] += float(w_t.sum())
        state['w_hit_t'] += float((w_t * hits_t).sum())
        state['tok_total_t'] += int(sel_t.shape[0])
        state['tok_all_hit_t'] += int(hits_t.all(axis=1).sum())
        # per-conversation aggregation (valid tokens only)
        B, Tmax = info['B'], info['Tmax']
        conv_idx = np.repeat(np.arange(B), Tmax)
        for b in range(B):
            cid = info['batch'][b]['conv']['id']
            m = (conv_idx == b) & valid
            sb = sel[m]; wb = w[m]
            if sb.size == 0:
                continue
            hb = cal[sb]
            g = route_global['per_conv'].setdefault(cid, dict(
                route_total=0, route_hit=0, w_total=0.0, w_hit=0.0, tok_total=0, tok_all_hit=0,
                uniq=np.zeros(256, dtype=bool), thr={t: [0, 0, 0.0, 0.0] for t in thrs}))
            g['route_total'] += int(hb.size); g['route_hit'] += int(hb.sum())
            g['w_total'] += float(wb.sum()); g['w_hit'] += float((wb * hb).sum())
            g['tok_total'] += int(sb.shape[0]); g['tok_all_hit'] += int(hb.all(axis=1).sum())
            g['uniq'] |= np.bincount(sb.reshape(-1), minlength=256) > 0
            for t in thrs:
                ht = counts_t[sb] >= t
                gt = g['thr'][t]
                gt[0] += int(ht.size); gt[1] += int(ht.sum())
                gt[2] += float(wb.sum()); gt[3] += float((wb * ht).sum())
        for t in thrs:
            gt = route_global['thr'].setdefault(t, [0, 0, 0.0, 0.0])
            st = state['thr'][t]
            for j in range(4):
                gt[j] += st[j]

    handle = layer.mlp.gate.register_forward_hook(hook)
    return handle, state


@torch.no_grad()
def eval_mia_agentic(model, encoded, teacher_cache, chunk=256):
    """Evaluate resident Mia model per-conv on encoded items, chunked GPU scoring."""
    lm = model.modules[model.logit_layer_idx]
    orig_lm_forward = lm.forward
    per_conv = []
    t0 = time.time()
    for idx, it in enumerate(encoded):
        cid = it['conv']['id']; ids = it['ids']; tpos = it['tpos']; nt = len(tpos)
        inp = torch.tensor([ids], dtype=torch.long, device='cuda:0')
        captured = {}

        def capture_lm(x, params, out_dtype=None):
            captured['x'] = x.detach()
            return x.new_empty((*x.shape[:-1], 1), dtype=torch.float16)

        lm.forward = capture_lm
        try:
            with torch.inference_mode():
                dummy_out = model.forward(input_ids=inp, params={'attn_mode': 'flash_attn_nc'})
        finally:
            lm.forward = orig_lm_forward
        del dummy_out
        hidden = captured.pop('x')
        t_np = np.load(str(Path(teacher_cache) / f'{cid}.npy'), mmap_mode='r')
        assert t_np.shape[0] == nt, (cid, t_np.shape, nt)
        tgt_all = torch.tensor([ids[p] for p in tpos], dtype=torch.long)
        kl = nll_t = nll_q = top1 = 0.0
        for a in range(0, nt, chunk):
            b = min(nt, a + chunk)
            idx_t = torch.tensor([p - 1 for p in tpos[a:b]], dtype=torch.long, device=hidden.device)
            h_sel = hidden[:, idx_t, :].contiguous() if hidden.dim() == 3 else hidden[idx_t, :].contiguous()
            with torch.inference_mode():
                lg = orig_lm_forward(h_sel, {})
                if lg.dim() == 3:
                    lg = lg[0]
                lp = torch.log_softmax(lg.float(), dim=-1).to(torch.float16).float()
                tl = torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float32)).to(lp.device)
                tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
                tt = tgt_all[a:b].to(lp.device)
                tp = torch.exp(tl)
                kl += float((tp * (tl - lp)).sum())
                nll_t += float(-tl.gather(1, tt.unsqueeze(1)).sum())
                nll_q += float(-lp.gather(1, tt.unsqueeze(1)).sum())
                top1 += float((lp.argmax(-1) == tl.argmax(-1)).sum())
            del h_sel, lg, lp, tl, tp, tt
        per_conv.append(dict(id=cid, domain=it['conv']['domain'], tokens=nt,
                             kl_sum=kl, nll_t=nll_t, nll_q=nll_q, top1=top1))
        del hidden, inp
        gc.collect(); torch.cuda.empty_cache()
        print('MIA_AGENTIC', idx + 1, '/', len(encoded), cid, 'tokens', nt,
              'kl/tok %.5f' % (kl / nt), '%.0fs' % (time.time() - t0), flush=True)
    return per_conv


@torch.no_grad()
def extract_mia_engram_full(ma, outdir):
    """Mia EXL3 rows for the entire full compact cache ordering (n_unique ~1.27M)."""
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    lut = np.load(str(CE_BF16 / 'lut.npy'), mmap_mode='r')
    uids = np.where(np.asarray(lut) >= 0)[0].astype(np.int64)
    n = len(uids)
    print('MIA engram compact rows', n, flush=True)
    if (outdir / 'table.npy').exists() and (outdir / 'meta.json').exists():
        meta = json.loads((outdir / 'meta.json').read_text())
        if meta.get('n_unique_rows') == n:
            print('reuse existing', outdir, flush=True)
            return meta
    table = np.lib.format.open_memmap(str(outdir / 'table.npy'), mode='w+', dtype=np.uint16, shape=(n, 128))
    t0 = time.time(); CH = 32768
    for a in range(0, n, CH):
        b = min(n, a + CH)
        u = torch.from_numpy(np.asarray(uids[a:b], dtype=np.int64))
        rows = ma.ng.fetch_rows(u, out_dtype=torch.float16)
        table[a:b] = rows.to(torch.bfloat16).cpu().view(torch.uint16).numpy()
        del u, rows
        if (a // CH) % 4 == 0:
            print('MIA engram rows', a, '/', n, '%.1fs' % (time.time() - t0), flush=True)
    table.flush(); del table
    lut_path = outdir / 'lut.npy'
    if lut_path.exists() or lut_path.is_symlink():
        lut_path.unlink()
    os.symlink(str(CE_BF16 / 'lut.npy'), str(lut_path))
    meta = dict(kind='engram_compact_full_mia', codec='exllamav3_mext', n_unique_rows=int(n),
                wall_s=round(time.time() - t0, 1), source=str(MIA))
    (outdir / 'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    return meta


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-padded', type=int, default=6000)
    ap.add_argument('--max-batch', type=int, default=4)
    ap.add_argument('--limit-convs', type=int, default=None)
    ap.add_argument('--out-prefix', default='stepA1')
    ap.add_argument('--out-dir', default=str(RES119))
    ap.add_argument('--skip-mia-baseline', action='store_true')
    ap.add_argument('--skip-extract', action='store_true')
    ap.add_argument('--only-layers', default=None)
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t00 = time.time()
    # ---- inputs ----
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = [c for c in convs if c['domain'] == 'Agentic Coding']
    if args.limit_convs:
        sel = sel[:args.limit_convs]
    raw, encoded = load_input_cache(str(IN_FULL), sel)
    print('Agentic Coding conversations', len(encoded), 'assistant_tokens',
          sum(len(x['tpos']) for x in encoded), 'seq_tokens', sum(len(x['ids']) for x in encoded), flush=True)
    # ---- base config + hidden init (before loading Mia) ----
    cfg_model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=1)
    config, rotary = cfg_model.config, cfg_model.rotary_emb
    eos = int(getattr(config, 'eos_token_id', 248044))
    if isinstance(eos, (list, tuple)):
        eos = int(eos[0])
    batches = build_batches(encoded, args.max_padded, args.max_batch)
    print('batches', len(batches), [(len(b), max(len(x['ids']) for x in b)) for b in batches], flush=True)
    binfo, hidden0 = prepare_batches(config, rotary, batches, eos, dev='cuda:0')
    print('prepared hidden batches', [tuple(h.shape) for h in hidden0], 'CPU init %.1fs' % (time.time() - t00), flush=True)
    H = {run: [h.clone() for h in hidden0] for run in RUNS}
    del hidden0
    weight_map = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    # ---- load Mia ----
    sys.path.insert(0, str(REPO_EX))
    import argparse as _ap
    from exllamav3 import model_init
    parser = _ap.ArgumentParser(); model_init.add_args(parser, cache=True)
    a = parser.parse_args(['-m', str(MIA), '-cs', '256', '-nw'])
    t0 = time.time()
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    model, config_m, cache, ex_tok = res[:4]
    print('MIA loaded %.1fs alloc %.3f GiB' % (time.time() - t0, torch.cuda.memory_allocated() / 2**30), flush=True)
    ma = MiaAccess(model)
    # ---- Mia baseline on Agentic subset ----
    if not args.skip_mia_baseline:
        pc = eval_mia_agentic(model, encoded, TC_FULL)
        pd, ov = merge_metrics(pc)
        rec = dict(kind='forensic_run119', run='mia_base', model='mia_exl3_12gb', per_domain=pd,
                   overall=ov, per_conv=pc, wall_s=round(time.time() - t00, 1),
                   peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   backend='exllamav3_q4_35b_agentic_subset')
        with open(out_dir / f'{args.out_prefix}_runs.jsonl', 'w') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('MIA_BASE', json.dumps(ov, sort_keys=True), flush=True)
    # ---- extract Mia Engram full compact table + lm_head ----
    if not args.skip_extract:
        meta_eng = extract_mia_engram_full(ma, MIA_TABLE_DIR)
        print('MIA_ENGRAM', json.dumps(meta_eng, sort_keys=True), flush=True)
        if not MIA_LM_PATH.exists():
            t1 = time.time()
            Wlm_mia = ma.lm_head()
            torch.save(Wlm_mia, str(MIA_LM_PATH))
            del Wlm_mia
            print('MIA_LM_HEAD saved %.1fs' % (time.time() - t1), flush=True)
    table_nf4 = np.load(str(CE_NF4 / 'table.npy'), mmap_mode='r')
    table_mia = np.load(str(MIA_TABLE_DIR / 'table.npy'), mmap_mode='r') if (MIA_TABLE_DIR / 'table.npy').exists() else table_nf4
    route_acc = {}
    route_global = dict(per_conv={}, thr={})
    # determine layers
    layer_list = list(range(40))
    if args.only_layers:
        layer_list = []
        for part in args.only_layers.split(','):
            if '-' in part:
                a0, b0 = part.split('-'); layer_list.extend(range(int(a0), int(b0) + 1))
            else:
                layer_list.append(int(part))
    prog_path = out_dir / f'{args.out_prefix}_progress.jsonl'
    for L in layer_list:
        tl = time.time()
        ld = torch.load(str(CKPT / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        ltype = ld['meta']['type']
        t0 = time.time(); sd_base = decode_layer_state_lowmem(ld, device='cuda:0', exp_bs=8)
        t_dec = time.time() - t0
        t0 = time.time(); layer, _ = make_layer_from_sd(config, L, sd_base, None, weight_map, device='cuda:0')
        t_build = time.time() - t0
        dense_rels = [rel for rel, e in ld['tensors'].items() if e['kind'] in ('welq', 'int8')]
        gdn_rels = [rel for rel in dense_rels if rel.startswith('linear_attn.')]
        qsa_rels = [rel for rel in dense_rels if rel.startswith('self_attn.')]
        t0 = time.time()
        mia_dense = {rel: ma.dense(L, rel, tuple(sd_base[rel].shape)) for rel in dense_rels}
        mia_gu, mia_dn = ma.experts(L)
        mia_sd = dict(mia_dense)
        mia_sd['mlp.experts.gate_up_proj'] = mia_gu
        mia_sd['mlp.experts.down_proj'] = mia_dn
        t_mia = time.time() - t0
        # bands covering L
        band_cover = [br for br, (a0, b0) in BANDS.items() if a0 <= L <= b0]
        assert len(band_cover) <= 1
        band_run = band_cover[0] if band_cover else None
        base_runs = ['welq118_base', 'swap_engram', 'swap_lm_head']
        for br in BANDS:
            if br != band_run:
                base_runs.append(br)
        if gdn_rels:
            base_runs.append('swap_QSA_only')
        else:
            base_runs.append('swap_GDN_only')
        # timings accumulator
        ts = {}
        # base run(s); capture route stats only for welq118_base
        t0 = time.time()
        for run in base_runs:
            if run == 'welq118_base':
                handle, st = make_route_hook(L, layer, ld, binfo, route_acc, route_global)
                try:
                    forward_batches(run, layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
                finally:
                    handle.remove()
                route_acc[L] = st
            else:
                forward_batches(run, layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
        ts['base_fwd_s'] = round(time.time() - t0, 2)
        # spine_all dense all + band/routed experts
        t0 = time.time(); copy_into_layer(layer, mia_sd, dense_rels, 'cuda:0')
        forward_batches('swap_spine_all', layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
        t_spine = time.time() - t0
        if band_run is not None:
            t0 = time.time(); copy_into_layer(layer, mia_sd, EXP_KEYS, 'cuda:0')
            forward_batches(band_run, layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
            t0b = time.time(); copy_into_layer(layer, sd_base, dense_rels, 'cuda:0')
            forward_batches('swap_routed_all', layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
            copy_into_layer(layer, sd_base, EXP_KEYS, 'cuda:0')
            t_exp = time.time() - t0 + (time.time() - t0b)
        else:
            copy_into_layer(layer, sd_base, dense_rels, 'cuda:0')
            t0 = time.time(); copy_into_layer(layer, mia_sd, EXP_KEYS, 'cuda:0')
            forward_batches('swap_routed_all', layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
            copy_into_layer(layer, sd_base, EXP_KEYS, 'cuda:0')
            t_exp = time.time() - t0
        # GDN or QSA dense subset
        t0 = time.time()
        if gdn_rels:
            copy_into_layer(layer, mia_sd, gdn_rels, 'cuda:0')
            forward_batches('swap_GDN_only', layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
            copy_into_layer(layer, sd_base, gdn_rels, 'cuda:0')
        else:
            copy_into_layer(layer, mia_sd, qsa_rels, 'cuda:0')
            forward_batches('swap_QSA_only', layer, binfo, H, 'cuda:0', table_nf4, table_mia, L)
            copy_into_layer(layer, sd_base, qsa_rels, 'cuda:0')
        t_attn = time.time() - t0
        wall = time.time() - tl
        rec = dict(kind='forensic_layer119', layer=L, type=ltype, decode_s=round(t_dec, 2),
                   build_s=round(t_build, 2), mia_extract_s=round(t_mia, 2),
                   base_fwd_s=ts['base_fwd_s'], spine_s=round(t_spine, 2),
                   expert_s=round(t_exp, 2), attn_subset_s=round(t_attn, 2),
                   wall_s=round(wall, 2), vram_alloc_gib=round(torch.cuda.memory_allocated() / 2**30, 3))
        with open(prog_path, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('LAYER', L, ltype, json.dumps({k: rec[k] for k in ('decode_s', 'build_s', 'mia_extract_s', 'base_fwd_s', 'expert_s', 'wall_s', 'vram_alloc_gib')}),
              'elapsed %.0fs' % (time.time() - t00), flush=True)
        del layer, sd_base, mia_dense, mia_sd, mia_gu, mia_dn, ld
        gc.collect(); torch.cuda.empty_cache()
    # ---- free Mia model before scoring ----
    if layer_list == list(range(40)) and not args.only_layers:
        try:
            model.unload()
        except Exception as e:
            print('unload warn', e, flush=True)
        del ma, model, cache
        gc.collect(); torch.cuda.empty_cache()
        print('MIA unloaded; alloc %.3f GiB' % (torch.cuda.memory_allocated() / 2**30), flush=True)
        # ---- mixer ----
        fixed = load_fixed_text(CKPT, device='cuda:0')
        with torch.device('meta'):
            mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
        missing, unexpected = mixer.load_state_dict({k: v for k, v in fixed.items()}, strict=False, assign=True)
        assert not unexpected and not missing, (missing, unexpected)
        del fixed
        # ---- score INT6 lm_head for all runs except swap_lm_head ----
        lm_meta = json.load(open(CKPT / 'lm_head_meta.json'))
        Wlm_int6 = decode_lm_head_int6(CKPT, meta=lm_meta, device='cuda:0', dtype=torch.bfloat16)
        run_records = []
        # mi a baseline record persisted already; load existing runs file
        out_runs = out_dir / f'{args.out_prefix}_runs.jsonl'
        with open(out_runs, 'a') as f:
            for run in RUNS:
                if run == 'swap_lm_head':
                    continue
                t0 = time.time(); per_conv = []
                for bi, info in enumerate(binfo):
                    h = H[run][bi].to('cuda:0')
                    with torch.no_grad():
                        out = mixer(h)
                    mixed_cpu = out.to(torch.bfloat16).cpu()
                    del h, out
                    for bj, it in enumerate(info['batch']):
                        if run == 'swap_lm_head':
                            continue
                        ids = it['ids']; tpos = it['tpos']; cid = it['conv']['id']
                        res = score_hidden_rows(mixed_cpu[bj], tpos, ids, Wlm_int6,
                                                Path(TC_FULL) / f'{cid}.npy', device='cuda:0')
                        per_conv.append(dict(id=cid, domain=it['conv']['domain'], **res))
                    del mixed_cpu
                pd, ov = merge_metrics(per_conv)
                rec = dict(kind='forensic_run119', run=run, model='welq_v118_swapped',
                           per_domain=pd, overall=ov, per_conv=per_conv,
                           wall_s=round(time.time() - t0, 1),
                           lm_head='had2048_unif_int6')
                f.write(json.dumps(rec, sort_keys=True) + '\n'); f.flush()
                print('RUN', run, json.dumps(ov, sort_keys=True), '%.0fs' % (time.time() - t0), flush=True)
            # swap_lm_head with Mia lm_head
            del Wlm_int6
            torch.cuda.empty_cache()
            Wlm_mia = torch.load(str(MIA_LM_PATH), map_location='cuda:0', weights_only=False).to(torch.bfloat16).contiguous()
            run = 'swap_lm_head'; t0 = time.time(); per_conv = []
            for bi, info in enumerate(binfo):
                h = H[run][bi].to('cuda:0')
                with torch.no_grad():
                    out = mixer(h)
                mixed_cpu = out.to(torch.bfloat16).cpu(); del h, out
                for bj, it in enumerate(info['batch']):
                    ids = it['ids']; tpos = it['tpos']; cid = it['conv']['id']
                    res = score_hidden_rows(mixed_cpu[bj], tpos, ids, Wlm_mia,
                                            Path(TC_FULL) / f'{cid}.npy', device='cuda:0')
                    per_conv.append(dict(id=cid, domain=it['conv']['domain'], **res))
                del mixed_cpu
            pd, ov = merge_metrics(per_conv)
            rec = dict(kind='forensic_run119', run=run, model='welq_v118_swapped',
                       per_domain=pd, overall=ov, per_conv=per_conv,
                       wall_s=round(time.time() - t0, 1), lm_head='mia_exl3_lm_head_bf16')
            f.write(json.dumps(rec, sort_keys=True) + '\n'); f.flush()
            print('RUN', run, json.dumps(ov, sort_keys=True), '%.0fs' % (time.time() - t0), flush=True)
        del Wlm_mia, mixer
        # ---- save route coverage ----
        agg = dict(layer_count=0, route_total=0, route_hit=0, w_total=0.0, w_hit=0.0,
                   tok_total=0, tok_all_hit=0, route_total_t=0, route_hit_t=0,
                   w_total_t=0.0, w_hit_t=0.0, tok_total_t=0, tok_all_hit_t=0,
                   uniq_sel_total=0, uniq_hit_total=0, per_layer=[])
        for L in sorted(route_acc):
            st = route_acc[L]
            uniq_sel = int(st['uniq_sel'].sum()); uniq_hit = int((st['uniq_sel'] & st['cal']).sum())
            per_layer = dict(layer=L, cal_experts=st['cal_n'], uniq_selected=uniq_sel,
                             uniq_hit=uniq_hit,
                             uniq_hit_pct=100.0 * uniq_hit / max(uniq_sel, 1),
                             route_total=st['route_total'], route_hit=st['route_hit'],
                             route_hit_pct=100.0 * st['route_hit'] / max(st['route_total'], 1),
                             weight_mass_hit_pct=100.0 * st['w_hit'] / max(st['w_total'], 1e-30),
                             token_all_hit_pct=100.0 * st['tok_all_hit'] / max(st['tok_total'], 1),
                             route_total_target=st['route_total_t'], route_hit_target=st['route_hit_t'],
                             route_hit_target_pct=100.0 * st['route_hit_t'] / max(st['route_total_t'], 1),
                             weight_mass_hit_target_pct=100.0 * st['w_hit_t'] / max(st['w_total_t'], 1e-30),
                             token_all_hit_target_pct=100.0 * st['tok_all_hit_t'] / max(st['tok_total_t'], 1))
            agg['per_layer'].append(per_layer)
            for k in ('route_total', 'route_hit', 'w_total', 'w_hit', 'tok_total', 'tok_all_hit',
                      'route_total_t', 'route_hit_t', 'w_total_t', 'w_hit_t', 'tok_total_t', 'tok_all_hit_t'):
                agg[k] += st[k]
            agg['uniq_sel_total'] += uniq_sel; agg['uniq_hit_total'] += uniq_hit
            agg['layer_count'] += 1
        agg['overall'] = dict(route_hit_pct=100.0 * agg['route_hit'] / max(agg['route_total'], 1),
                              weight_mass_hit_pct=100.0 * agg['w_hit'] / max(agg['w_total'], 1e-30),
                              token_all_hit_pct=100.0 * agg['tok_all_hit'] / max(agg['tok_total'], 1),
                              route_hit_target_pct=100.0 * agg['route_hit_t'] / max(agg['route_total_t'], 1),
                              weight_mass_hit_target_pct=100.0 * agg['w_hit_t'] / max(agg['w_total_t'], 1e-30),
                              token_all_hit_target_pct=100.0 * agg['tok_all_hit_t'] / max(agg['tok_total_t'], 1),
                              mean_layer_uniq_hit_pct=100.0 * agg['uniq_hit_total'] / max(agg['uniq_sel_total'], 1))
        for t in [1, 10, 100, 1024, 4096]:
            gt = route_global['thr'].get(t, [0, 0, 0.0, 0.0])
            agg[f'thr_{t}'] = dict(route_hit_pct=100.0 * gt[1] / max(gt[0], 1),
                                   weight_mass_hit_pct=100.0 * gt[3] / max(gt[2], 1e-30))
        per_conv_cov = {}
        for cid, g in route_global['per_conv'].items():
            per_conv_cov[cid] = dict(
                route_total=g['route_total'], route_hit=g['route_hit'],
                route_hit_pct=100.0 * g['route_hit'] / max(g['route_total'], 1),
                weight_mass_hit_pct=100.0 * g['w_hit'] / max(g['w_total'], 1e-30),
                token_all_hit_pct=100.0 * g['tok_all_hit'] / max(g['tok_total'], 1),
                uniq_selected=int(g['uniq'].sum()),
                thr_100_route_hit_pct=100.0 * g['thr'][100][1] / max(g['thr'][100][0], 1),
                thr_100_weight_mass_hit_pct=100.0 * g['thr'][100][3] / max(g['thr'][100][2], 1e-30),
                thr_1024_route_hit_pct=100.0 * g['thr'][1024][1] / max(g['thr'][1024][0], 1))
        agg['per_conv'] = per_conv_cov
        with open(out_dir / f'{args.out_prefix}_cal512_hits.jsonl', 'w') as f:
            f.write(json.dumps(agg, sort_keys=True) + '\n')
        print('CAL512_HITS', json.dumps({k: v for k, v in agg['overall'].items()}, sort_keys=True),
              json.dumps({k: agg[k] for k in agg if k.startswith('thr_')}, sort_keys=True), flush=True)
    print('FORENSIC DONE wall %.0fs' % (time.time() - t00), flush=True)


if __name__ == '__main__':
    main()
