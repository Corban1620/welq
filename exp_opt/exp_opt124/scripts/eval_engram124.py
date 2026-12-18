"""exp120 evaluator: single-run Agentic Coding (10,422 tokens) or smoke (15,766 tokens)
for a packed candidate checkpoint directory using cached teacher logprobs.
Uses identical batching (max_padded=16000, max_batch=8) and decode path as
exp119 eval_variant119 / exp118 smoke reference."""
from __future__ import annotations
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt119/scripts'))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt120/scripts'))
import numpy as np, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual)
from qwen4_stream117 import Qwen4StreamModel
from qwen4_packed118 import load_fixed_text, decode_lm_head_int6
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
from packed118 import BASE
from forensic119_lib import (decode_layer_state_lowmem, make_layer_from_sd, score_hidden_rows,
                             merge_metrics, TC_FULL, IN_FULL)

IN_SMOKE = ROOT / 'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
TC_SMOKE = ROOT / 'exp_opt/exp_opt115/work/tcache_qwen4_smoke'
MIA_BASE_KL = 0.197408  # exp119 Step A.1 Agentic Mia KL reference


def build_batches(encoded, max_padded, max_batch):
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > max_padded or len(cand) > max_batch):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur: batches.append(cur)
    return batches


@torch.no_grad()
def prepare_batches(config, rotary_emb, batches, eos, dev='cuda:0'):
    arr = np.memmap(str(ROOT / 'exp_opt/exp_opt118/work_repo/embed_tokens.bin'),
                    dtype=np.uint16, mode='r', shape=(248320, 2048))
    binfo = []; hidden = []
    for batch in batches:
        B = len(batch); Tmax = max(len(it['ids']) for it in batch)
        ids = torch.full((B, Tmax), eos, dtype=torch.long)
        am = torch.zeros((B, Tmax), dtype=torch.long)
        for bi, it in enumerate(batch):
            L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
        emb_np = np.asarray(arr[ids.numpy()]).copy()
        emb = torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
        h = emb.cpu().repeat(1, 1, config.hc_count).contiguous().to(torch.bfloat16)
        hidden.append(h)
        ids_dev = ids.to(dev); am_dev = am.to(dev)
        conv_mask = create_recurrent_attention_mask(config=config, inputs_embeds=emb,
                                                    attention_mask=am_dev, cache=None)
        ple_input_ids = (torch.where(conv_mask.bool(), ids_dev, torch.full_like(ids_dev, eos))
                         if conv_mask is not None else ids_dev)
        comp_mask = create_compression_mask(config=config, inputs_embeds=emb,
                                            attention_mask=am_dev, cache=None)
        pos = rotary_emb(emb, torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, B, -1)[1:])
        binfo.append(dict(batch=batch, ids=ids_dev, ple_input_ids=ple_input_ids,
                          conv_mask=conv_mask, comp_mask=comp_mask, pos=pos))
        del emb, emb_np
    del arr
    return binfo, hidden


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--split', choices=['agentic', 'smoke'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--label', default='candidate')
    ap.add_argument('--max-padded', type=int, default=16000)
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--engram-full-dir', default=None)
    ap.add_argument('--engram-smoke-dir', default=None)
    ap.add_argument('--out', required=True) if False else None
    args = ap.parse_args()
    CKPT = Path(args.ckpt)
    assert (CKPT / 'layer_00.pt').exists(), CKPT
    assert not (CKPT / 'delta_scale_sidecar.json').exists(), 'forbidden sidecar present'
    t00 = time.time(); dev = 'cuda:0'
    m, convs, df = load_manifest(str(DEFAULT_MANIFEST), None)
    if args.split == 'smoke':
        sel = select_convs(m, convs, smoke=True)
        in_cache = IN_SMOKE; tc_dir = TC_SMOKE
        import forensic119_lib as F119
        F119.CE_NF4 = Path(args.engram_smoke_dir) if args.engram_smoke_dir else ROOT / 'exp_opt/exp_opt116/work/welq_engram_nf4_smoke'
        F119.CE_BF16 = Path(args.engram_smoke_dir) if args.engram_smoke_dir else ROOT / 'exp_opt/exp_opt115/work/engram_compact_smoke115'
    else:
        sel = [c for c in convs if c['domain'] == 'Agentic Coding']
        in_cache = IN_FULL; tc_dir = TC_FULL
        if args.engram_full_dir or args.engram_smoke_dir:
            import forensic119_lib as F119
            if args.engram_full_dir:
                F119.CE_NF4 = Path(args.engram_full_dir); F119.CE_BF16 = Path(args.engram_full_dir)
    raw, encoded = load_input_cache(str(in_cache), sel)
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=1)
    config, rotary = model.config, model.rotary_emb
    eos = int(getattr(config, 'eos_token_id', 248044))
    if isinstance(eos, (tuple, list)): eos = int(eos[0])
    batches = build_batches(encoded, args.max_padded, args.max_batch)
    binfo, hidden = prepare_batches(config, rotary, batches, eos, dev=dev)
    print('eval120', args.label, args.split, 'convs', len(encoded), 'batches',
          [(len(b), max(len(x['ids']) for x in b)) for b in batches], flush=True)
    weight_map = json.load(open(BASE / 'model.safetensors.index.json'))['weight_map']
    t0 = time.time()
    for L in range(40):
        ld = torch.load(str(CKPT / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        sd = decode_layer_state_lowmem(ld, device=dev, exp_bs=8)
        layer, _ = make_layer_from_sd(config, L, sd, None, weight_map, device=dev)
        for bi, info in enumerate(binfo):
            h = hidden[bi].to(dev)
            out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                        conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu()
            del h, out
        del layer, sd, ld
        gc.collect(); torch.cuda.empty_cache()
        if L % 8 == 7 or L == 39:
            print('layer', L, 'elapsed %.0fs' % (time.time() - t0), flush=True)
    fixed = load_fixed_text(CKPT, device=dev)
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(config, use_combine=False)
    missing, unexpected = mixer.load_state_dict({k: v for k, v in fixed.items()}, strict=False, assign=True)
    assert not unexpected and not missing, (missing, unexpected)
    del fixed
    lm_meta = json.load(open(CKPT / 'lm_head_meta.json'))
    Wlm = decode_lm_head_int6(CKPT, meta=lm_meta, device=dev, dtype=torch.bfloat16)
    per_conv = []
    for bi, info in enumerate(binfo):
        h = hidden[bi].to(dev)
        with torch.no_grad(): out = mixer(h)
        mixed = out.to(torch.bfloat16).cpu(); del h, out
        for bj, it in enumerate(info['batch']):
            cid = it['conv']['id']
            res = score_hidden_rows(mixed[bj], it['tpos'], it['ids'], Wlm,
                                    Path(tc_dir) / f'{cid}.npy', device=dev)
            per_conv.append(dict(id=cid, domain=it['conv']['domain'], **res))
        del mixed
    pd, ov = merge_metrics(per_conv)
    rec = dict(kind='variant_run124', label=args.label, split=args.split, model_path=str(CKPT),
               manifest_sha256=hashlib.sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
               input_cache=str(in_cache), teacher_cache=str(tc_dir),
               n_conversations=len(sel), assistant_tokens=ov['assistant_tokens'],
               overall=ov, per_domain=pd, per_conv=per_conv,
               wall_s=round(time.time() - t00, 1),
               peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
    print('EVAL120', args.label, args.split, json.dumps(ov, sort_keys=True), flush=True)
    with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')

if __name__ == '__main__':
    main()
