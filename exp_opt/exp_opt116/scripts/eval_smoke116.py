"""exp116 evaluator: layer-major Qwen4 streaming forward for faster smoke evaluation.

Loads each decoder layer once across all batched smoke conversations (instead of once per
batch), while producing the same per-conversation full-vocab logprobs as
welq/eval/chat_kl_bench.py --model-format qwen4_stream. Supports per-layer override
safetensors (Mia L0-L3 / WELQ L0-L3) and compact Engram tables (BF16/Mia/WELQ).
"""
from __future__ import annotations
import sys, os, json, time, argparse, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    create_compression_mask, create_recurrent_attention_mask, Qwen4MoeTextGatedResidual)
from welq.models.qwen4_stream import Qwen4StreamModel
from welq.eval.chat_kl_bench import (load_manifest, select_convs, load_input_cache,
                                     _accumulate_scores, DEFAULT_MANIFEST)
EXP = ROOT / 'exp_opt/exp_opt116'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
IN_CACHE = EXP115 / 'work/qwen4_smoke_inputs.json'
TCACHE = EXP115 / 'work/tcache_qwen4_smoke'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-label', required=True)
    ap.add_argument('--override-dir', default=None)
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
    ap.add_argument('--override-dir2', default=None)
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
    dev = model.device
    # exact same sorting/batching as chat_kl_bench.score_qwen4_stream
    enc_sorted = sorted(encoded, key=lambda it: (len(it['ids']), it['conv']['id']))
    batches = []; cur = []
    for it in enc_sorted:
        cand = cur + [it]; tmax = max(len(x['ids']) for x in cand)
        if cur and (tmax * len(cand) > args.max_padded_tokens or len(cand) > args.max_batch):
            batches.append(cur); cur = [it]
        else:
            cur = cand
    if cur: batches.append(cur)
    # embedding weight once
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(model.model_dir / model.weight_map[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    eos = int(getattr(model.config, 'eos_token_id', 248044))
    if isinstance(eos, list): eos = eos[0]
    # batch state
    binfo = []
    hidden = []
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
                conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=emb,
                                                            attention_mask=am, cache=None)
                if conv_mask is not None:
                    ple_input_ids = torch.where(conv_mask.bool(), ids, torch.full_like(ids, eos))
                else:
                    ple_input_ids = ids
            else:
                conv_mask = None; ple_input_ids = ids
            comp_mask = create_compression_mask(config=model.config, inputs_embeds=emb,
                                                attention_mask=am, cache=None)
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
            hidden[bi] = out.to(torch.bfloat16).cpu()
            del h, out
        del layer; gc.collect(); torch.cuda.empty_cache()
    # final mixer
    with torch.device('meta'):
        mixer = Qwen4MoeTextGatedResidual(model.config, use_combine=False)
    model._load_module(mixer, 'model.language_model.hyper_connection_mixer')
    for bi in range(len(binfo)):
        h = hidden[bi].to(dev)
        with torch.no_grad():
            out = mixer(h)
        hidden[bi] = out.to(torch.bfloat16).cpu()
        del h, out
    del mixer; gc.collect(); torch.cuda.empty_cache()
    # lm_head logprobs
    by_id = {}
    for bi, info in enumerate(binfo):
        batch = info['batch']
        tpos_b = [it['tpos'] for it in batch]
        lps = model.lm_head_logprobs(hidden[bi], tpos_b, dtype=np.float16)
        for it, lp in zip(batch, lps):
            cid = it['conv']['id']; ph = it['conv']['prompt_sha256']
            by_id[cid] = lp
            print('EVAL', cid, it['conv']['domain'], 'nt', len(it['tpos']), 'seq', len(it['ids']),
                  '%.0fs' % (time.time() - t0), flush=True)
        del lps
    peak = torch.cuda.max_memory_allocated() / 2**30
    wall = time.time() - t0
    q_list = []; t_list = []
    for it in encoded:
        cid = it['conv']['id']
        q_list.append(by_id[cid])
        npz = Path(args.teacher_cache) / f'{cid}.npy'
        assert npz.exists(), npz
        t_list.append(np.load(npz, mmap_mode='r'))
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
               compact_engram=args.compact_engram, backend='qwen4_stream_layermajor')
    with open(args.out, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps(rec, indent=2, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
