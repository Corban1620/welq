"""exp117 evaluator: layer-major Qwen4 streaming smoke evaluation with optional hybrid
swap selector between primary (WELQ) and secondary (Mia) override dirs."""
from __future__ import annotations
import sys, os, json, time, argparse, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual)
from qwen4_stream117 import Qwen4StreamModel
from welq.eval.chat_kl_bench import (load_manifest, select_convs, load_input_cache,
                                     _accumulate_scores, DEFAULT_MANIFEST)
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'; EXP116 = ROOT / 'exp_opt/exp_opt116'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
IN_CACHE = EXP115 / 'work/qwen4_smoke_inputs.json'
TCACHE = EXP115 / 'work/tcache_qwen4_smoke'

def swap_selector(mode):
    def sel(layer, rel):
        if mode == 'none':
            return 'a'
        if mode == 'hc_routers':
            # Mia stores HyperConnections + routers as exact BF16 in the base checkpoint
            # (no quantized override entries); skip WELQ override to restore base BF16.
            hit = ('hyper_connection' in rel) or rel == 'mlp.gate.weight'
            if hit:
                return '__none__'
        elif mode == 'gdn_qsa_shared':
            hit = rel.startswith('linear_attn.') or rel.startswith('self_attn.') or rel.startswith('mlp.shared_expert.')
        elif mode == 'routed_gate_up':
            hit = rel == 'mlp.experts.gate_up_proj'
        elif mode == 'routed_down':
            hit = rel == 'mlp.experts.down_proj'
        elif mode == 'all_routed':
            hit = rel.startswith('mlp.experts.')
        else:
            raise ValueError(mode)
        return 'b' if hit else 'a'
    return sel

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-label', required=True)
    ap.add_argument('--override-dir', default=None)
    ap.add_argument('--override-dir2', default=None)
    ap.add_argument('--swap-mode', default='none')
    ap.add_argument('--compact-engram', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', default=None)
    ap.add_argument('--input-cache', default=str(IN_CACHE))
    ap.add_argument('--teacher-cache', default=str(TCACHE))
    ap.add_argument('--manifest', default=str(DEFAULT_MANIFEST))
    ap.add_argument('--max-padded-tokens', type=int, default=16000)
    ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--override-exclude', default='')
    ap.add_argument('--override-include', default='')
    ap.add_argument('--max-layers-override', type=int, default=None)
    args = ap.parse_args()
    t0 = time.time()
    m, convs, df = load_manifest(args.manifest, None)
    sel = select_convs(m, convs, smoke=(not args.ids), ids=args.ids)
    raw_in, encoded = load_input_cache(args.input_cache, sel)
    model = Qwen4StreamModel(str(BASE), device='cuda:0', dtype=torch.bfloat16,
                             override_dir=args.override_dir,
                             compact_engram_dir=args.compact_engram,
                             override_exclude=[x for x in args.override_exclude.split(',') if x],
                             override_include=[x for x in args.override_include.split(',') if x],
                             override_dir2=args.override_dir2)
    if args.swap_mode != 'none':
        model.override_select = swap_selector(args.swap_mode)
    if args.max_layers_override is not None:
        # restrict override dirs to layers <= max_layers_override by filtering via selector wrapper
        base_sel = model.override_select
        def wrapped(layer, rel, _b=base_sel, _ml=args.max_layers_override):
            if layer > _ml:
                return '__none__'
            return _b(layer, rel) if _b is not None else 'a'
        model.override_select = wrapped
    dev = model.device
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > args.max_padded_tokens or len(cand) > args.max_batch):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur: batches.append(cur)
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    eos = int(getattr(model.config, 'eos_token_id', 248044))
    if isinstance(eos, list): eos = eos[0]
    binfo = []; hidden = []
    with torch.no_grad():
        for batch in batches:
            Tmax = max(len(it['ids']) for it in batch)
            ids = torch.full((len(batch), Tmax), eos, dtype=torch.long)
            am = torch.zeros((len(batch), Tmax), dtype=torch.long)
            for bi, it in enumerate(batch):
                L = len(it['ids']); ids[bi, :L] = torch.tensor(it['ids'], dtype=torch.long); am[bi, :L] = 1
            ids = ids.to(dev); am = am.to(dev)
            emb = torch.nn.functional.embedding(ids, Wemb)
            h = emb.repeat(1, 1, model.config.hc_count).contiguous().to(torch.bfloat16).cpu()
            hidden.append(h)
            if model.config.ple_layer_ids:
                conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
                if conv_mask is not None:
                    ple_input_ids = torch.where(conv_mask.bool(), ids, torch.full_like(ids, eos))
                else:
                    ple_input_ids = ids
            else:
                conv_mask = None; ple_input_ids = ids
            comp_mask = create_compression_mask(config=model.config, inputs_embeds=emb, attention_mask=am, cache=None)
            position_ids = torch.arange(Tmax, device=dev).view(1, 1, -1).expand(4, len(batch), -1)[1:]
            pos = model.rotary_emb(emb, position_ids)
            binfo.append(dict(batch=batch, Tmax=Tmax, ids=ids, ple_input_ids=ple_input_ids,
                              conv_mask=conv_mask, comp_mask=comp_mask, pos=pos))
            del emb
        del Wemb; gc.collect(); torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for li in range(model.config.num_hidden_layers):
        layer = model._make_layer(li)
        for bi, info in enumerate(binfo):
            h = hidden[bi].to(dev)
            with torch.no_grad():
                out = layer(h, position_embeddings=info['pos'], attention_mask=info['comp_mask'],
                            conv_mask=info['conv_mask'], cache=None, ple_input_ids=info['ple_input_ids'])
            hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
        del layer; gc.collect(); torch.cuda.empty_cache()
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(model.config, use_combine=False)
    model._load_module(mixer, 'model.language_model.hyper_connection_mixer')
    for bi in range(len(binfo)):
        h = hidden[bi].to(dev)
        with torch.no_grad(): out = mixer(h)
        hidden[bi] = out.to(torch.bfloat16).cpu(); del h, out
    del mixer; gc.collect(); torch.cuda.empty_cache()
    by_id = {}
    for bi, info in enumerate(binfo):
        batch = info['batch']; tpos_b = [it['tpos'] for it in batch]
        lps = model.lm_head_logprobs(hidden[bi], tpos_b, dtype=np.float16)
        for it, lp in zip(batch, lps):
            by_id[it['conv']['id']] = lp
            print('EVAL', it['conv']['id'], it['conv']['domain'], 'nt', len(it['tpos']), 'seq', len(it['ids']), '%.0fs' % (time.time() - t0), flush=True)
        del lps
    peak = torch.cuda.max_memory_allocated() / 2**30
    wall = time.time() - t0
    q_list = []; t_list = []
    for it in encoded:
        cid = it['conv']['id']; q_list.append(by_id[cid])
        t_list.append(np.load(Path(args.teacher_cache) / f'{cid}.npy', mmap_mode='r'))
    pd, ov = _accumulate_scores(encoded, q_list, t_list, False, np.float16)
    rec = dict(kind='model_run', model=args.model_label, model_path=str(BASE),
               model_format='qwen4_stream', mode='smoke' if not args.ids else 'ids',
               n_conversations=len(sel), manifest=args.manifest,
               manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
               data_sha256=m['data_sha256'], teacher_cache=args.teacher_cache, is_teacher=False,
               per_domain=pd, overall=ov, wall_s=round(wall, 1),
               peak_vram_gib=round(float(peak), 3), input_cache=args.input_cache,
               qwen4_assistant_tokens=sum(x['qwen4_tokens'] for x in encoded),
               canonical_assistant_tokens=sum(x['canonical_tokens'] for x in encoded),
               n_batches=len(batches), override_dir=args.override_dir,
               override_dir2=args.override_dir2, swap_mode=args.swap_mode,
               max_layers_override=args.max_layers_override,
               compact_engram=args.compact_engram, backend='qwen4_stream_layermajor')
    with open(args.out, 'a') as f: f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=2, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
