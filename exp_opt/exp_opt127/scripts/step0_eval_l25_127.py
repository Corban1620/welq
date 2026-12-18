"""exp127 Step 0.3 eval: swap L25 candidates into v125 read-only context.

Scores B1_Fair_51dem, B2_Fair_25dem, B3_Fair_12dem, v125 L25 baseline, and
Mia v2-16GB L25 on:
  * Mia-11 smoke (24 convs, 15,766 assistant tokens)
  * Code+Math Probe (20 MANIFEST convs: 5 each from Code Generation, Code Editing,
    Agentic Coding, Mathematics; eval-only)
All layers 0..24 and 26..39, mixer and INT6 lm_head come from v125 read-only.
Only layer 25 is swapped.  Output JSONL rows feed step0_lock127.py.
"""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt117/scripts', ROOT/'exp_opt/exp_opt118/scripts',
           ROOT/'exp_opt/exp_opt119/scripts', ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt124/scripts',
           ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
from qwen4_stream117 import Qwen4StreamModel
from qwen4_packed118 import load_embed_tokens, load_fixed_text, decode_lm_head_int6, make_layer_from_packed
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST, DOMAINS
from packed118 import BASE
from eval_packed118 import build_batches, prepare_batches
from forensic119_lib import make_layer_from_sd, score_hidden_rows
from common127 import (RES, WORK, V125, COMPACT_FULL_V2, COMPACT_SMOKE_V2, MIA_L25_V2_SD,
                       L25_BUDGET, DEV, log as _log, md5_file, sha256_file)
from decode_v2_127 import decode_layer_state_v2
import qwen4_packed118

IN_SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
TC_SMOKE = ROOT / 'exp_opt/exp_opt115/work/tcache_qwen4_smoke'
IN_FULL = ROOT / 'exp_opt/exp_opt118/work/qwen4_full_inputs.json'
TC_FULL = ROOT / 'exp_opt/exp_opt118/work/tcache_qwen4_full'
OUT = RES / 'step0_l25_eval127.jsonl'
MODELS = ['B1_Fair_51dem', 'B2_Fair_25dem', 'B3_Fair_12dem', 'v125_L25', 'Mia_v2_16GB_L25']
PROBE_DOMAINS = ['Code Generation', 'Code Editing', 'Agentic Coding', 'Mathematics']
HIDDEN_DIM = 2048


def log(rec):
    _log(rec, OUT)


def aggregate(per_conv):
    tok = sum(d['tokens'] for d in per_conv)
    kl = sum(d['kl_sum'] for d in per_conv)
    nt = sum(d['nll_t'] for d in per_conv); nq = sum(d['nll_q'] for d in per_conv)
    t1 = sum(d['top1'] for d in per_conv)
    bf = math.exp(nt / tok); q = math.exp(nq / tok)
    ov = dict(assistant_tokens=int(tok), bf16_ppl=bf, quant_ppl=q,
              delta_ppl_pct=100.0 * (q / bf - 1.0), kl_nats_per_token=kl / tok,
              top1_agreement_pct=100.0 * t1 / tok)
    pd = []
    for dom in DOMAINS:
        rows = [d for d in per_conv if d['domain'] == dom]
        if not rows:
            continue
        tk = sum(d['tokens'] for d in rows); kd = sum(d['kl_sum'] for d in rows)
        ntd = sum(d['nll_t'] for d in rows); nqd = sum(d['nll_q'] for d in rows)
        t1d = sum(d['top1'] for d in rows)
        bfd = math.exp(ntd / tk); qd = math.exp(nqd / tk)
        pd.append(dict(domain=dom, assistant_tokens=int(tk), bf16_ppl=bfd, quant_ppl=qd,
                       delta_ppl_pct=100.0 * (qd / bfd - 1.0), kl_nats_per_token=kd / tk,
                       top1_agreement_pct=100.0 * t1d / tk))
    return pd, ov


@torch.no_grad()
def run_layer_batches(layer, binfo, hidden, dev=DEV):
    out = []
    for bi, info in enumerate(binfo):
        h = hidden[bi].to(dev)
        o = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                  conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
        out.append(o.to(torch.bfloat16).cpu())
        del h, o
    return out


@torch.no_grad()
def build_l25_layer(kind, path, config, wm, dev=DEV):
    if kind in ('cand', 'v125'):
        ld = torch.load(str(path), map_location='cpu', weights_only=False)
        sd = decode_layer_state_v2(ld, device=dev); del ld
    elif kind == 'mia':
        sd = torch.load(str(path), map_location='cpu', weights_only=False)
    else:
        raise ValueError(kind)
    layer, _ = make_layer_from_sd(config, 25, sd, None, wm, device=dev)
    del sd; gc.collect(); torch.cuda.empty_cache()
    return layer


@torch.no_grad()
def prepare_split(split, config, rotary, wm, dev=DEV):
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    if split == 'smoke':
        sel = select_convs(m, convs, smoke=True)
        in_cache = IN_SMOKE; tc_dir = TC_SMOKE; compact = COMPACT_SMOKE_V2
        probe_ids = None
    elif split == 'code_math_probe':
        sel = []
        for dom in PROBE_DOMAINS:
            ds = sorted([c for c in convs if c['domain'] == dom], key=lambda c: c['id'])
            idxs = [round(k * (len(ds) - 1) / 4) for k in range(5)]
            sel += [ds[i] for i in idxs]
        assert len(sel) == 20 and len({c['id'] for c in sel}) == 20
        in_cache = IN_FULL; tc_dir = TC_FULL; compact = COMPACT_FULL_V2
        probe_ids = [c['id'] for c in sel]
    else:
        raise ValueError(split)
    raw, encoded = load_input_cache(str(in_cache), sel)
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    Wemb = load_embed_tokens(V125, device=dev, dtype=torch.bfloat16)
    binfo, hidden = prepare_batches(model, encoded, Wemb, dev, 16000, 8)
    del Wemb; gc.collect(); torch.cuda.empty_cache()
    ids_order = [it['conv']['id'] for b in binfo for it in b['batch']]
    cache_path = WORK / f'l25_prefix_{split}_v125_hidden.pt'
    if cache_path.exists():
        t = time.time(); cp = torch.load(str(cache_path), map_location='cpu', weights_only=False)
        assert cp.get('ids_order') == ids_order and cp.get('split') == split
        hidden = cp['hidden']
        print('loaded prefix cache', split, '%.1fs' % (time.time() - t), flush=True)
    else:
        t0 = time.time()
        qwen4_packed118.decode_layer_state = lambda layer_data, device=dev: decode_layer_state_v2(layer_data, device=device)
        for L in range(25):
            ld = torch.load(str(V125 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
            layer, _ = make_layer_from_packed(config, str(BASE), wm, L, ld, str(compact), device=dev, dtype=torch.bfloat16)
            del ld
            hidden = run_layer_batches(layer, binfo, hidden, dev)
            del layer; gc.collect(); torch.cuda.empty_cache()
            if L % 5 == 4:
                print('prefix v125', split, 'L', L, '%.0fs' % (time.time() - t0), flush=True)
        torch.save(dict(hidden=hidden, ids_order=ids_order, split=split, input_cache=str(in_cache),
                        checkpoint=str(V125)), str(cache_path))
        print('saved prefix cache', split, '%.1fs' % (time.time() - t0), flush=True)
    return dict(split=split, sel=sel, encoded=encoded, binfo=binfo, hidden25=hidden,
                tc_dir=tc_dir, in_cache=in_cache, probe_ids=probe_ids, n_conversations=len(sel))


@torch.no_grad()
def eval_split_model(split_info, name, layer, config, wm, Wlm, dev=DEV):
    t0 = time.time()
    binfo = split_info['binfo']
    states = {0: run_layer_batches(layer, binfo, split_info['hidden25'], dev)}
    # suffix layers 26..39 fixed v125 shared for this invocation
    for L in range(26, 40):
        ld = torch.load(str(V125 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay, _ = make_layer_from_packed(config, str(BASE), wm, L, ld, str(COMPACT_FULL_V2), device=dev, dtype=torch.bfloat16)
        del ld
        states[0] = run_layer_batches(lay, binfo, states[0], dev)
        del lay; gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 7:
            print('  suffix', name, 'L', L, '%.0fs' % (time.time() - t0), flush=True)
    fixed = load_fixed_text(V125, device=dev)
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    missing, unexpected = mixer.load_state_dict({k: v for k, v in fixed.items()}, strict=False, assign=True)
    assert not unexpected and not missing, (missing, unexpected)
    del fixed
    per_conv = []
    for bi, info in enumerate(binfo):
        h = states[0][bi].to(dev)
        out = mixer(h)
        mixed = out.to(torch.bfloat16).cpu(); del h, out
        for bj, it in enumerate(info['batch']):
            cid = it['conv']['id']; dom = it['conv']['domain']
            res = score_hidden_rows(mixed[bj], it['tpos'], it['ids'], Wlm,
                                    Path(split_info['tc_dir']) / f'{cid}.npy', device=dev)
            per_conv.append(dict(id=cid, domain=dom, **res))
        del mixed
    pd, ov = aggregate(per_conv)
    del mixer, states; gc.collect(); torch.cuda.empty_cache()
    return pd, ov, per_conv, round(time.time() - t0, 1)


@torch.no_grad()
def eval_split_all(split, config, wm, Wlm, dev=DEV):
    """Layer-major shared suffix: compute L25 outputs for all 5 models, then run
    layers 26..39 once per layer over all 5 model states."""
    si = prepare_split(split, config, None, wm, dev)
    binfo = si['binfo']
    states = {}
    t0 = time.time()
    for name in MODELS:
        if name == 'v125_L25':
            kind, path = 'v125', V125 / 'layer_25.pt'
        elif name == 'Mia_v2_16GB_L25':
            kind, path = 'mia', MIA_L25_V2_SD
        else:
            kind, path = 'cand', WORK / f'l25_{name}.pt'
        t1 = time.time()
        layer = build_l25_layer(kind, path, config, wm, dev)
        states[name] = run_layer_batches(layer, binfo, si['hidden25'], dev)
        del layer; gc.collect(); torch.cuda.empty_cache()
        print('L25', split, name, 'decoded+fwd %.1fs' % (time.time() - t1), flush=True)
    for L in range(26, 40):
        ld = torch.load(str(V125 / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        lay, _ = make_layer_from_packed(config, str(BASE), wm, L, ld, str(COMPACT_FULL_V2), device=dev, dtype=torch.bfloat16)
        del ld
        for name in MODELS:
            states[name] = run_layer_batches(lay, binfo, states[name], dev)
        del lay; gc.collect(); torch.cuda.empty_cache()
        if L % 4 == 3:
            print('suffix shared L', L, '%.0fs' % (time.time() - t0), flush=True)
    fixed = load_fixed_text(V125, device=dev)
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    missing, unexpected = mixer.load_state_dict({k: v for k, v in fixed.items()}, strict=False, assign=True)
    assert not unexpected and not missing, (missing, unexpected)
    del fixed
    for name in MODELS:
        t1 = time.time()
        per_conv = []
        for bi, info in enumerate(binfo):
            h = states[name][bi].to(dev)
            out = mixer(h)
            mixed = out.to(torch.bfloat16).cpu(); del h, out
            for bj, it in enumerate(info['batch']):
                cid = it['conv']['id']; dom = it['conv']['domain']
                res = score_hidden_rows(mixed[bj], it['tpos'], it['ids'], Wlm,
                                        Path(si['tc_dir']) / f'{cid}.npy', device=dev)
                per_conv.append(dict(id=cid, domain=dom, **res))
            del mixed
        pd, ov = aggregate(per_conv)
        if name == 'v125_L25':
            kind, path = 'v125', V125 / 'layer_25.pt'
        elif name == 'Mia_v2_16GB_L25':
            kind, path = 'mia', MIA_L25_V2_SD
        else:
            kind, path = 'cand', WORK / f'l25_{name}.pt'
        rec = dict(kind='l25_eval127', label=name, split=split, model_path=str(path),
                   model_sha256=(sha256_file(path) if kind != 'mia' else sha256_file(path)),
                   manifest_sha256=hashlib.sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
                   input_cache=str(si['in_cache']), teacher_cache=str(si['tc_dir']),
                   n_conversations=si['n_conversations'], assistant_tokens=ov['assistant_tokens'],
                   overall=ov, per_domain=pd, per_conv=per_conv,
                   probe_ids=si['probe_ids'], wall_s=round(time.time() - t1, 1),
                   peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
        log(rec)
        print('EVAL127', split, name, json.dumps(ov, sort_keys=True), flush=True)
    del mixer, states; gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits', default='smoke,code_math_probe')
    args = ap.parse_args()
    dev = DEV
    qwen4_packed118.decode_layer_state = lambda layer_data, device=dev: decode_layer_state_v2(layer_data, device=device)
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    # sanity: probe selection deterministic and strict subset
    for dom in PROBE_DOMAINS:
        ds = sorted([c for c in convs if c['domain'] == dom], key=lambda c: c['id'])
        ids = [ds[round(k * (len(ds) - 1) / 4)]['id'] for k in range(5)]
        print('probe', dom, ids, flush=True)
    # clean existing rows on first call
    if OUT.exists():
        OUT.unlink()
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = model.config, model.rotary_emb
    wm = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    Wlm = decode_lm_head_int6(V125, meta=json.load(open(V125 / 'lm_head_meta.json')),
                              device=dev, dtype=torch.bfloat16)
    for split in [x.strip() for x in args.splits.split(',') if x.strip()]:
        eval_split_all(split, config, wm, Wlm, dev=dev)
    print('L25_EVAL127 DONE', flush=True)


if __name__ == '__main__':
    main()
