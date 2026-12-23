"""exp146 Step 0: lock architecture, shard map, exact abliter8 text-only byte ceilings via range-fetched safetensors headers."""
from __future__ import annotations
import os, sys, json, struct, urllib.request, re, collections, hashlib
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP=ROOT/'exp_opt/exp_opt146'; WORK=EXP/'work'; RES=EXP/'results'
META_AB=WORK/'meta_ab'; META_SRC=WORK/'meta_src'
BASE='https://huggingface.co'
AB='abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw'
SRC='mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
BUCKETS=('embed_tokens','lm_head','text_layers','vision','mtp','other')


def fetch_range(repo, path, start, end):
    url=f'{BASE}/{repo}/resolve/main/{path}'
    req=urllib.request.Request(url, headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def fetch_safetensors_header(repo, fname):
    b=fetch_range(repo, fname, 0, 7)
    n=struct.unpack('<Q', b)[0]
    h=fetch_range(repo, fname, 8, 8+n-1)
    meta=json.loads(h.decode('utf-8'))
    return meta, 8+n


def bucket_key(k):
    if k.startswith('model.embed_tokens'):
        return 'embed_tokens'
    if k.startswith('lm_head') or k.startswith('model.lm_head'):
        return 'lm_head'
    if k.startswith('model.vision') or k.startswith('vision') or k.startswith('model.visual') or k.startswith('model.projector') or k.startswith('multi_modal_projector') or 'vision' in k or 'visual' in k or 'projector' in k:
        return 'vision'
    if k.startswith('mtp') or '.mtp' in k or k.startswith('model.mtp'):
        return 'mtp'
    if k.startswith('model.layers.') or k.startswith('model.language_model.layers.') or k.startswith('layers.'):
        return 'text_layers'
    return 'other'


def main():
    # parse abliter8 index + range headers
    idx=json.load(open(META_AB/'model.safetensors.index.json'))
    wm=idx['weight_map']
    shards=sorted(set(wm.values()))
    # map keys to shapes/dtypes from headers (including mtp-s125 overlay)
    info={}
    hdr_sizes={}
    for sh in shards:
        if 'mtp-' in sh and sh not in [s for s in shards]: continue
    shards_all=sorted(set(wm.values()) | {'mtp-s125-bf16-overlay.safetensors'})
    for sh in shards_all:
        try:
            meta, hn=fetch_safetensors_header(AB, sh)
        except Exception as e:
            print('header fail',sh,e); continue
        hdr_sizes[sh]=hn
        for k,v in meta.items():
            if k=='__metadata__': continue
            info[k]=dict(shard=sh, dtype=v['dtype'], shape=v['shape'],
                         start=int(v.get('data_offsets',[0,0])[0]), end=int(v.get('data_offsets',[0,0])[1]))
        print('header',sh,'tensors',len(meta)-("__metadata__" in meta),'header_bytes',hn,flush=True)
    # compute exact bytes per key/bucket using safetensors data offsets relative to each shard data start
    # sum tensor data sizes exactly as they appear in index weight_map (one tensor each)
    bucket=collections.defaultdict(int)
    bucket_n=collections.defaultdict(int)
    keys_by_bucket=collections.defaultdict(list)
    # Need per-shard mapping of key -> exact nbytes (end-start)
    total=0
    for k, sh in wm.items():
        if k not in info:
            # could be in overlay? index maps maybe duplicate? search by name in info
            continue
        n=info[k]['end']-info[k]['start']
        b=bucket_key(k)
        bucket[b]+=n; bucket_n[b]+=1; total+=n; keys_by_bucket[b].append(k)
        # also track shard contiguous max
    # also include shield? any keys not in index
    for k,v in info.items():
        if k not in wm:
            n=v['end']-v['start']; b=bucket_key(k)
            bucket[b]+=n; bucket_n[b]+=1; total+=n; keys_by_bucket[b].append(k)
    # index metadata total_size
    total_meta=int(idx.get('metadata',{}).get('total_size',0))
    rec=dict(kind='step0_meta146', artifact='abliter8-ai_2.18bpw',
             repo=AB, commit=json.loads(fetch_range(AB,'config.json',0,10**7))[:0].decode() if False else None,
             n_tensors=len(wm), n_shards=len(shards), shards=shards, hdr_sizes=hdr_sizes,
             total_tensor_bytes=total, index_metadata_total_size=total_meta,
             buckets={k:dict(bytes=bucket[k], n=N) for k,N in bucket_n.items()},
             bucket_keys_sample={k:v[:8] for k,v in keys_by_bucket.items()})
    # exact total from buckets
    rec['text_only_excl_vision_mtp_bytes']=bucket['text_layers']+bucket['lm_head']+bucket['embed_tokens']+bucket['other']
    rec['text_layers_lmhead_embed_bytes']=bucket['text_layers']+bucket['lm_head']+bucket['embed_tokens']
    print(json.dumps({k:rec[k] for k in ('n_tensors','n_shards','total_tensor_bytes','index_metadata_total_size','buckets','text_layers_lmhead_embed_bytes','text_only_excl_vision_mtp_bytes')}, indent=2))
    with open(RES/'step0_meta146.jsonl','w') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')

if __name__=='__main__': main()
