"""exp119 diagnostic: fast single-run Agentic Coding evaluator for v118/v119 weights with
optional Delta scale sidecar (zero payload-byte cost) or alternative checkpoint dir."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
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
from packed118 import BASE, WORK, decode_welq_packed_to_bf16, decode_int8_packed
from forensic119_lib import (decode_layer_state_lowmem, make_layer_from_sd, score_hidden_rows,
                             merge_metrics, TC_FULL, IN_FULL, CE_BF16, CE_NF4)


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


def prepare_batches(config, rotary_emb, batches, eos, dev='cuda:0'):
    arr = np.memmap(str(WORK / 'qwen4_full_inputs.json') if False else str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'),
                    dtype=np.uint16, mode='r', shape=(248320, 2048))
    binfo = []; hidden = []
    with torch.no_grad():
        for batch in batches:
            B = len(batch); Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((B, Tmax), eos, dtype=torch.long)
            am = torch.zeros((B, Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            emb = torch.from_numpy(np.asarray(arr[ids.numpy()]).copy()).view(torch.bfloat16).to(dev)
            h = emb.cpu().repeat(1, 1, config.hc_count).contiguous().to(torch.bfloat16)
            hidden.append(h)
            ids_dev = ids.to(dev); am_dev = am.to(dev)
            conv_mask = create_recurrent_attention_mask(config=config, inputs_embeds=emb, attention_mask=am_dev, cache=None)
            ple_input_ids = torch.where(conv_mask.bool(), ids_dev, torch.full_like(ids_dev, eos)) if conv_mask is not None else ids_dev
            comp_mask = create_compression_mask(config=config, inputs_embeds=emb, attention_mask=am_dev, cache=None)
            pos = rotary_emb(emb, torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, B, -1)[1:])
            binfo.append(dict(batch=batch, ids=ids_dev, ple_input_ids=ple_input_ids, conv_mask=conv_mask,
                              comp_mask=comp_mask, pos=pos))
            del emb
    del arr
    return binfo, hidden


def decode_layer_modified(ld, spec, layer_idx, dev='cuda:0', exp_bs=8):
    # Apply sidecar delta scales to in-memory layer_data before exact decode
    if spec:
        dense = spec.get('dense', {}).get(str(layer_idx), {})
        for rel, alpha in dense.items():
            e = ld['tensors'].get(rel)
            if e is not None and e['kind'] == 'welq':
                e['Delta'] = (e['Delta'].float() * float(alpha)).contiguous()
        ex = spec.get('experts', {}).get(str(layer_idx), {})
        for direction, key in (('gateup', 'gateup'), ('down', 'down')):
            alphas = ex.get(key)
            if alphas is None: continue
            arr = np.asarray(alphas, dtype=np.float32)
            assert arr.shape == (256,)
            for rate, grp in ld['experts'][direction].items():
                ids = grp['expert_ids']
                fac = torch.tensor([float(arr[i]) for i in ids], dtype=torch.float32)
                grp['Delta'] = (grp['Delta'].float() * fac).contiguous()
    out = {}
    for rel, e in ld['tensors'].items():
        kind = e['kind']
        if kind == 'raw': out[rel] = e['tensor'].clone()
        elif kind == 'int8': out[rel] = decode_int8_packed(e['q'], e['scale'])
        elif kind == 'welq':
            w = decode_welq_packed_to_bf16(e['packed'], e['su'], e['sv'], e['Delta'], int(e['M']), int(e['N']),
                                           int(e['k']), int(e['L']), int(e['n_lut']), device=dev, out_device='cpu')
            if w.shape[0] == 1 and tuple(w.shape[1:]) == tuple(e['shape']): w = w[0]
            out[rel] = w.contiguous()
    ex = ld['experts']
    out_gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
    out_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
    for direction, out_t in (('gateup', out_gu), ('down', out_dn)):
        for rate, grp in ex[direction].items():
            ids = list(grp['expert_ids']); E = len(ids)
            M, N = (1024, 2048) if direction == 'gateup' else (2048, 512)
            for a in range(0, E, exp_bs):
                b = min(E, a + exp_bs)
                Wd = decode_welq_packed_to_bf16(grp['packed'][a:b], grp['su'][a:b], grp['sv'][a:b], grp['Delta'][a:b],
                                                M, N, int(grp['k']), int(grp['L']), int(grp['n_lut']),
                                                device=dev, out_device='cpu')
                for i in range(a, b): out_t[ids[i]] = Wd[i - a]
                del Wd
                torch.cuda.empty_cache()
    out['mlp.experts.gate_up_proj'] = out_gu.contiguous()
    out['mlp.experts.down_proj'] = out_dn.contiguous()
    return out, ld


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'))
    ap.add_argument('--scale-spec', default=None)
    ap.add_argument('--limit-convs', type=int, default=None)
    ap.add_argument('--max-padded', type=int, default=16000)
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--out', default=None)
    ap.add_argument('--label', default='variant')
    ap.add_argument('--skip-scoring', action='store_true')
    args = ap.parse_args()
    CKPT = Path(args.ckpt)
    spec = json.load(open(args.scale_spec)) if args.scale_spec else None
    t00 = time.time()
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    sel = [c for c in convs if c['domain'] == 'Agentic Coding']
    if args.limit_convs: sel = sel[:args.limit_convs]
    raw, encoded = load_input_cache(str(IN_FULL), sel)
    cfg_model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16, max_layers=1)
    config, rotary = cfg_model.config, cfg_model.rotary_emb
    eos = int(getattr(config, 'eos_token_id', 248044));
    if isinstance(eos, (list, tuple)): eos = int(eos[0])
    batches = build_batches(encoded, args.max_padded, args.max_batch)
    binfo, hidden = prepare_batches(config, rotary, batches, eos, dev='cuda:0')
    print('variant', args.label, 'convs', len(encoded), 'batches', [(len(b), max(len(x['ids']) for x in b)) for b in batches], flush=True)
    weight_map = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    t0 = time.time()
    for L in range(40):
        ld = torch.load(str(CKPT / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        sd, ld2 = decode_layer_modified(ld, spec, L, dev='cuda:0', exp_bs=8)
        layer, _ = make_layer_from_sd(config, L, sd, None, weight_map, device='cuda:0')
        for bi, info in enumerate(binfo):
            h = hidden[bi].to('cuda:0')
            out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                        conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu()
            del h, out
        del layer, sd, ld, ld2
        gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 7 or L == 39:
            print('layer', L, 'elapsed %.0fs' % (time.time() - t0), flush=True)
    if args.skip_scoring:
        print('skip scoring done %.0fs' % (time.time() - t00)); return
    fixed = load_fixed_text(CKPT, device='cuda:0')
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    missing, unexpected = mixer.load_state_dict({k: v for k, v in fixed.items()}, strict=False, assign=True)
    assert not unexpected and not missing, (missing, unexpected)
    del fixed
    lm_meta = json.load(open(CKPT / 'lm_head_meta.json'))
    Wlm = decode_lm_head_int6(CKPT, meta=lm_meta, device='cuda:0', dtype=torch.bfloat16)
    per_conv = []
    for bi, info in enumerate(binfo):
        h = hidden[bi].to('cuda:0')
        with torch.no_grad(): out = mixer(h)
        mixed = out.to(torch.bfloat16).cpu(); del h, out
        for bj, it in enumerate(info['batch']):
            cid = it['conv']['id']
            res = score_hidden_rows(mixed[bj], it['tpos'], it['ids'], Wlm,
                                    Path(TC_FULL) / f'{cid}.npy', device='cuda:0')
            per_conv.append(dict(id=cid, domain=it['conv']['domain'], **res))
        del mixed
    pd, ov = merge_metrics(per_conv)
    rec = dict(kind='variant_run119', label=args.label, model_path=str(CKPT), scale_spec=args.scale_spec,
               per_domain=pd, overall=ov, per_conv=per_conv, wall_s=round(time.time() - t00, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    print('VARIANT_RESULT', args.label, json.dumps(ov, sort_keys=True), flush=True)
    if args.out:
        with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')

if __name__ == '__main__':
    main()
