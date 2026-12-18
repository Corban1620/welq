"""exp117 Step0 audit: per-family WELQ-Unif20 vs Mia weight RMS, smoke-activation output
norm ratios, smoke routing frequencies, and cal256 routed coverage vs smoke mass."""
from __future__ import annotations
import sys, os, json, time, argparse, gc, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask)
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
IN_CACHE = EXP115 / 'work/qwen4_smoke_inputs.json'
WELQ_DIR = EXP116 / 'work/overrides116/unif20'
MIA_DIR = EXP116 / 'work/mia_l0_3_overrides'
CALCAP = EXP116 / 'results/step2_calcap116.jsonl'
HESS = EXP116 / 'work/hessians116'

def fam_of(rel):
    if 'hyper_connection' in rel: return 'HC'
    if rel == 'mlp.gate.weight': return 'routers'
    if rel.startswith('linear_attn.'): return 'GDN'
    if rel.startswith('self_attn.'): return 'QSA'
    if rel.startswith('mlp.shared_expert.'): return 'shared'
    if rel == 'mlp.experts.gate_up_proj': return 'routed_gate_up'
    if rel == 'mlp.experts.down_proj': return 'routed_down'
    return None

def load_base_tensor(prefix, rel, wm):
    k = f'{prefix}.{rel}'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as f:
        return f.get_tensor(k)

def rms_stats_for_family(layer, rel, base, qdict, prefix, wm):
    """Return list of (rms_pct welq, rms_pct mia) per unit (tensor or expert)."""
    out = []
    W = base
    with safe_open(str(WELQ_DIR / f'layer{layer}.safetensors'), framework='pt', device='cpu') as fw, \
         safe_open(str(MIA_DIR / f'layer{layer}.safetensors'), framework='pt', device='cpu') as fm:
        Qw = fw.get_tensor(rel)
        mk = set(fm.keys())
        Qm = fm.get_tensor(rel) if rel in mk else W
        if rel.startswith('mlp.experts.'):
            for a in range(0, 256, 32):
                b = min(256, a + 32)
                wb = W[a:b].float(); qw = Qw[a:b].float(); qm = Qm[a:b].float()
                if rel == 'mlp.experts.gate_up_proj':
                    # combine gate+up per expert (channel dim 1024 -> sum both over whole expert)
                    pass
                sig = wb.square().sum(dim=(1,2)).clamp_min(1e-30)
                ew = (qw - wb).square().sum(dim=(1,2))
                em = (qm - wb).square().sum(dim=(1,2))
                rw = torch.sqrt(ew / sig) * 100.0; rm = torch.sqrt(em / sig) * 100.0
                for i in range(b - a):
                    out.append((float(rw[i]), float(rm[i])))
        else:
            wb = W.float(); qw = Qw.float(); qm = Qm.float()
            sig = float(wb.square().sum()); ew = float((qw - wb).square().sum()); em = float((qm - wb).square().sum())
            out.append((math.sqrt(ew / max(sig, 1e-30)) * 100.0, math.sqrt(em / max(sig, 1e-30)) * 100.0))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(RES / 'step0_audit117.jsonl'))
    args = ap.parse_args()
    t0 = time.time()
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    out = open(args.out, 'w')
    def log(r):
        out.write(json.dumps(r, sort_keys=True) + '\n'); out.flush(); print(r, flush=True)
    # ---------- Part A: per-family weight RMS ----------
    fam_vals = {f: [] for f in ['HC','routers','GDN','QSA','shared','routed_gate_up','routed_down']}
    for layer in range(4):
        prefix = f'model.language_model.layers.{layer}'
        with safe_open(str(WELQ_DIR / f'layer{layer}.safetensors'), framework='pt', device='cpu') as fw:
            rels = sorted(fw.keys())
        dense_rels = [r for r in rels if not r.startswith('mlp.experts.')]
        base_tensors = {}
        for rel in dense_rels:
            base_tensors[rel] = load_base_tensor(prefix, rel, wm)
        for rel in dense_rels:
            fam = fam_of(rel)
            if fam is None: continue
            vals = rms_stats_for_family(layer, rel, base_tensors[rel], None, prefix, wm)
            for a, b in vals:
                fam_vals[fam].append(dict(layer=layer, rel=rel, welq_pct=round(a, 4), mia_pct=round(b, 4)))
            del base_tensors[rel]
        for rel in ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']:
            fam = fam_of(rel)
            base = load_base_tensor(prefix, rel, wm)
            vals = rms_stats_for_family(layer, rel, base, None, prefix, wm)
            for e, (a, b) in enumerate(vals):
                fam_vals[fam].append(dict(layer=layer, expert=e, welq_pct=round(a, 4), mia_pct=round(b, 4)))
            del base; gc.collect(); torch.cuda.empty_cache()
    for fam in ['HC','routers','GDN','QSA','shared','routed_gate_up','routed_down']:
        v = fam_vals[fam]
        w = [x['welq_pct'] for x in v]; m = [x['mia_pct'] for x in v]
        rec = dict(kind='family_weight_rms', family=fam, n_units=len(v),
                   welq_mean_pct=round(float(np.mean(w)), 4), welq_max_pct=round(float(np.max(w)), 4),
                   mia_mean_pct=round(float(np.mean(m)), 4), mia_max_pct=round(float(np.max(m)), 4))
        log(rec)
    # ---------- Part B: smoke activation output norm ratios + routing counts ----------
    m, convs, df = load_manifest(DEFAULT_MANIFEST, None)
    sel = select_convs(m, convs, smoke=True)
    raw_in, encoded = load_input_cache(str(IN_CACHE), sel)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16,
                             compact_engram_dir=str(EXP115 / 'work/engram_compact_smoke115'))
    dev = model.device
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > 16000 or len(cand) > 8):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur: batches.append(cur)
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    eos = int(getattr(model.config, 'eos_token_id', 248044))
    if isinstance(eos, list): eos = eos[0]
    binfo = []
    with torch.no_grad():
        for batch in batches:
            Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
            am = torch.zeros((len(batch), Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            ids = ids.to(dev); am = am.to(dev)
            emb = F.embedding(ids, Wemb)
            h = emb.repeat(1, 1, model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids, torch.full_like(ids, eos)) if conv_mask is not None else ids
            comp_mask = create_compression_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            position_ids = torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, len(batch), -1)[1:]
            pos = model.rotary_emb(emb, position_ids)
            binfo.append(dict(batch=batch, Tmax=Tmax, ids=ids, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos, am=am.cpu(), h=h))
            del emb
        del Wemb; gc.collect(); torch.cuda.empty_cache()
    fams = ['HC','routers','GDN','QSA','shared','routed_gate_up','routed_down']
    sums = {f: dict(welq=0.0, mia=0.0, bf=0.0) for f in fams}
    smoke_hits = {li: torch.zeros(256, dtype=torch.float64) for li in range(4)}
    CUR_MASK = {'val': None}
    def valid_x(x):
        val = CUR_MASK['val'].to(dev).reshape(-1).bool() if x.ndim == 2 else CUR_MASK['val'].to(dev).bool()
        return x[val].reshape(-1, x.shape[-1])
    def add_family(fam, x, Wbf, Wq_w, Wq_m):
        with torch.no_grad():
            yb = F.linear(x, Wbf).float()
            yw = F.linear(x, Wq_w).float()
            ym = F.linear(x, Wq_m).float()
            sb = float(yb.square().sum()); sw = float(yw.square().sum()); sm = float(ym.square().sum())
        sums[fam]['bf'] += sb; sums[fam]['welq'] += sw; sums[fam]['mia'] += sm
    # dense hook builder
    def mk_dense_hook(fam, Wbf, Ww, Wm, mod_path):
        def hook(mod, inp):
            try:
                x = valid_x(inp[0].detach())
                add_family(fam, x, Wbf, Ww, Wm)
            except Exception as e:
                print('WARN hook', mod_path, e, flush=True)
        return hook
    def attr_path(root, path):
        obj = root
        for part in path.split('.'):
            obj = getattr(obj, part)
        return obj
    t_fwd = time.time()
    for li in range(4):
        layer = model._make_layer(li)
        prefix = f'model.language_model.layers.{li}'
        with safe_open(str(WELQ_DIR / f'layer{li}.safetensors'), framework='pt', device='cpu') as fw, \
             safe_open(str(MIA_DIR / f'layer{li}.safetensors'), framework='pt', device='cpu') as fm:
            wkeys = set(fw.keys()); mkeys = set(fm.keys())
            # map attr paths
            if hasattr(layer, 'linear_attn'):
                paths = [('GDN','linear_attn.in_proj_qkv','linear_attn.in_proj_qkv.weight'),
                         ('GDN','linear_attn.in_proj_z','linear_attn.in_proj_z.weight'),
                         ('GDN','linear_attn.out_proj','linear_attn.out_proj.weight')]
            else:
                paths = [('QSA','self_attn.q_proj','self_attn.q_proj.weight'),
                         ('QSA','self_attn.k_proj','self_attn.k_proj.weight'),
                         ('QSA','self_attn.v_proj','self_attn.v_proj.weight'),
                         ('QSA','self_attn.o_proj','self_attn.o_proj.weight')]
                if 'self_attn.indexer.index_qk_proj.weight' in wkeys:
                    paths.append(('QSA','self_attn.indexer.index_qk_proj','self_attn.indexer.index_qk_proj.weight'))
            paths += [('shared','mlp.shared_expert.gate_proj','mlp.shared_expert.gate_proj.weight'),
                      ('shared','mlp.shared_expert.up_proj','mlp.shared_expert.up_proj.weight'),
                      ('shared','mlp.shared_expert.down_proj','mlp.shared_expert.down_proj.weight'),
                      ('HC','attn_hyper_connection.input_mix_weight_down','attn_hyper_connection.input_mix_weight_down.weight'),
                      ('HC','attn_hyper_connection.input_mix_weight_up','attn_hyper_connection.input_mix_weight_up.weight'),
                      ('HC','mlp_hyper_connection.input_mix_weight_down','mlp_hyper_connection.input_mix_weight_down.weight'),
                      ('HC','mlp_hyper_connection.input_mix_weight_up','mlp_hyper_connection.input_mix_weight_up.weight')]
            hooks = []
            for fam, mod_path, rel in paths:
                if rel not in wkeys: continue
                try:
                    mod = attr_path(layer, mod_path)
                except AttributeError:
                    continue
                Wbf = mod.weight.detach().to(dev, dtype=torch.bfloat16)
                Ww = fw.get_tensor(rel).to(dev, dtype=torch.bfloat16)
                Wm = fm.get_tensor(rel).to(dev, dtype=torch.bfloat16) if rel in mkeys else Wbf.clone()
                h = mod.register_forward_pre_hook(mk_dense_hook(fam, Wbf, Ww, Wm, mod_path))
                hooks.append(h)
            # router hook (custom module with .weight)
            try:
                rmod = layer.mlp.gate
                Wbf = rmod.weight.detach().to(dev, dtype=torch.bfloat16)
                Ww = fw.get_tensor('mlp.gate.weight').to(dev, dtype=torch.bfloat16)
                Wm = fm.get_tensor('mlp.gate.weight').to(dev, dtype=torch.bfloat16) if 'mlp.gate.weight' in mkeys else Wbf.clone()
                hooks.append(rmod.register_forward_pre_hook(mk_dense_hook('routers', Wbf, Ww, Wm, 'mlp.gate')))
            except Exception as e:
                print('WARN router hook', e, flush=True)
            # experts pre-hook
            Wgu_b = layer.mlp.experts.gate_up_proj.detach().to(dev, dtype=torch.bfloat16)
            Wdn_b = layer.mlp.experts.down_proj.detach().to(dev, dtype=torch.bfloat16)
            Wgu_w = fw.get_tensor('mlp.experts.gate_up_proj').to(dev, dtype=torch.bfloat16); Wgu_m = fm.get_tensor('mlp.experts.gate_up_proj').to(dev, dtype=torch.bfloat16)
            Wdn_w = fw.get_tensor('mlp.experts.down_proj').to(dev, dtype=torch.bfloat16); Wdn_m = fm.get_tensor('mlp.experts.down_proj').to(dev, dtype=torch.bfloat16)
            act_fn = layer.mlp.experts.act_fn
            def exp_pre_hook(mod, inp, _li=li):
                hs = inp[0].detach(); top_idx = inp[1].detach()
                val = CUR_MASK['val'].to(hs.device).reshape(-1).bool()
                hs_v = hs[val].to(torch.bfloat16); top_v = top_idx[val]
                em = F.one_hot(top_v, num_classes=257).permute(2,1,0)
                for e_it in torch.greater(em.sum(dim=(-1,-2)),0).nonzero():
                    e = int(e_it[0])
                    if e == 256: continue
                    _, tidx = torch.where(em[e])
                    n = int(tidx.shape[0]); smoke_hits[_li][e] += n
                    x = hs_v[tidx]
                    # gate/up full linear output norm ratio
                    for Wb, Ww, Wm, fam in [
                        (Wgu_b[e], Wgu_w[e], Wgu_m[e], 'routed_gate_up')]:
                        yb = F.linear(x, Wb).float(); yw = F.linear(x, Ww).float(); ym = F.linear(x, Wm).float()
                        sums[fam]['bf'] += float(yb.square().sum()); sums[fam]['welq'] += float(yw.square().sum()); sums[fam]['mia'] += float(ym.square().sum())
                    # down on base act input
                    gb, ub = F.linear(x, Wgu_b[e]).chunk(2, dim=-1)
                    act = (act_fn(gb.float()) * ub.float()).to(torch.bfloat16)
                    Wb = Wdn_b[e]; Ww = Wdn_w[e]; Wm = Wdn_m[e]
                    yb = F.linear(act, Wb).float(); yw = F.linear(act, Ww).float(); ym = F.linear(act, Wm).float()
                    sums['routed_down']['bf'] += float(yb.square().sum()); sums['routed_down']['welq'] += float(yw.square().sum()); sums['routed_down']['mia'] += float(ym.square().sum())
            hooks.append(layer.mlp.experts.register_forward_pre_hook(exp_pre_hook))
            for info in binfo:
                CUR_MASK['val'] = info['am']
                h = info['h'].to(dev)
                with torch.no_grad():
                    hout = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                                 conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
                info['h'] = hout.to(torch.bfloat16).cpu(); del h, hout
            for hk in hooks: hk.remove()
            del Wgu_b, Wdn_b, Wgu_w, Wgu_m, Wdn_w, Wdn_m
            gc.collect(); torch.cuda.empty_cache()
        print('AUDIT layer', li, 'done', round(time.time()-t_fwd, 1), 's', flush=True)
        del layer; gc.collect(); torch.cuda.empty_cache()
    for fam in fams:
        s = sums[fam]
        rec = dict(kind='family_norm_ratio', family=fam,
                   welq_norm_ratio=round(math.sqrt(s['welq']/max(s['bf'],1e-30)), 6),
                   mia_norm_ratio=round(math.sqrt(s['mia']/max(s['bf'],1e-30)), 6),
                   bf_norm_sq=round(s['bf'], 3))
        log(rec)
    # routing hits as records + coverage vs cal256
    cal_by_layer = {}
    for l in open(CALCAP):
        r = json.loads(l)
        if r.get('kind') == 'cal_capture_layer': cal_by_layer[r['layer']] = r['counts']
    # save routing counts
    total_smoke = sum(float(smoke_hits[li].sum()) for li in range(4))
    log(dict(kind='smoke_routing_total', total_assignments=int(total_smoke), layers=4,
             counts={str(li): [int(x) for x in smoke_hits[li].tolist()] for li in range(4)}))
    # weighted/unweighted hit stats across 1024 (layer,expert) units
    def stats_for(vals, weights):
        vals = np.asarray(vals, dtype=np.float64); w = np.asarray(weights, dtype=np.float64)
        order = np.argsort(vals); sv = vals[order]; sw = w[order]
        cw = np.cumsum(sw); cw = cw / cw[-1]
        def q(p):
            return float(sv[np.searchsorted(cw, p, side='left')])
        return dict(min=float(sv[0]), p10=q(0.10), p25=q(0.25), median=q(0.50), max=float(sv[-1]),
                    pct_lt_2048=round(100.0*float(w[vals < 2048].sum()/w.sum()), 3))
    all_vals = []; all_w_uniform = []; all_w_smoke = []
    for li in range(4):
        c = cal_by_layer[li]
        sh = smoke_hits[li].numpy()
        for e in range(256):
            all_vals.append(float(c[e])); all_w_smoke.append(float(sh[e])); all_w_uniform.append(1.0)
    all_w_smoke = np.asarray(all_w_smoke); all_w_smoke = all_w_smoke / max(all_w_smoke.sum(), 1e-30)
    st_u = stats_for(all_vals, all_w_uniform)
    st_s = stats_for(all_vals, all_w_smoke)
    rec = dict(kind='cal256_coverage', scope='all_layers_weighted_by_smoke_routing',
               n_units=1024, smoke_weight_total=1.0,
               **{f'smoke_weighted_{k}': (round(v,3) if isinstance(v,float) else v) for k,v in st_s.items()},
               **{f'uniform_{k}': (round(v,3) if isinstance(v,float) else v) for k,v in st_u.items()})
    log(rec)
    # per-layer weighted stats + count of experts <2048 weighted mass
    for li in range(4):
        c = cal_by_layer[li]; sh = smoke_hits[li].numpy(); sh = sh/sh.sum()
        su = stats_for(c, np.ones(256)); ss = stats_for(c, sh)
        log(dict(kind='cal256_coverage_layer', layer=li,
                 smoke_weighted_min=round(ss['min'],2), smoke_weighted_p10=round(ss['p10'],2),
                 smoke_weighted_p25=round(ss['p25'],2), smoke_weighted_median=round(ss['median'],2),
                 smoke_weighted_max=round(ss['max'],2),
                 smoke_weighted_pct_lt_2048=round(ss['pct_lt_2048'],3),
                 uniform_pct_lt_2048=round(su['pct_lt_2048'],3)))
    out.close(); print('AUDIT DONE', round(time.time()-t0,1))

if __name__ == '__main__':
    main()
