"""exp156 Step 0: metadata-only exact text ceilings for 3 competitors + locked WELQ ceilings."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
import os, sys, json, struct, hashlib, time, collections
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt156/scripts')]
import common156 as C
BASE = 'https://huggingface.co'

def fetch_range(repo, rev, path, start, end, retries=3):
    url = f'{BASE}/{repo}/resolve/{rev}/{path}'
    for a in range(retries):
        try:
            req = __import__('urllib.request', fromlist=['Request']).Request(
                url, headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'welq-exp156'})
            with __import__('urllib.request', fromlist=['urlopen']).urlopen(req, timeout=120) as r:
                return r.read()
        except Exception:
            if a == retries-1: raise
            time.sleep(2)

def bucket_key(k):
    if k.startswith('model.embed_tokens'): return 'embed_tokens'
    if k.startswith('lm_head') or k.startswith('model.lm_head'): return 'lm_head'
    if any(s in k.lower() for s in ('vision', 'visual', 'projector')): return 'vision'
    if k.startswith('mtp') or '.mtp' in k or 'mtp-' in k or 'steering' in k: return 'mtp'
    if k.startswith('model.layers.') or k.startswith('model.language_model.layers.') or k.startswith('layers.'):
        return 'text_layers'
    return 'other'

def index_info(repo, rev, tag):
    d = C.WORK / f'meta_{tag}'; d.mkdir(parents=True, exist_ok=True)
    url = f'{BASE}/{repo}/resolve/{rev}/model.safetensors.index.json'
    tmp_i = Path('/tmp/opencode') / f'idx156_{tag}.json'
    req = __import__('urllib.request', fromlist=['Request']).Request(url, headers={'User-Agent':'welq-exp156'})
    with __import__('urllib.request', fromlist=['urlopen']).urlopen(req, timeout=180) as r:
        tmp_i.write_bytes(r.read())
    idx = json.loads(tmp_i.read_text()); idx_sha = C.sha256_file(tmp_i)
    wm = idx['weight_map']
    shards = sorted(set(wm.values()))
    info = {}; hdr_sizes = {}
    for sh in shards:
        bb = fetch_range(repo, rev, sh, 0, 7)
        n = struct.unpack('<Q', bb)[0]
        h = fetch_range(repo, rev, sh, 8, 8 + n - 1)
        meta = json.loads(h.decode('utf-8'))
        hdr_sizes[sh] = len(h) + 8
        for k, v in meta.items():
            if k == '__metadata__': continue
            info[k] = dict(shard=sh, dtype=v['dtype'], shape=v['shape'],
                           start=int(v['data_offsets'][0]), end=int(v['data_offsets'][1]))
    buckets = collections.defaultdict(int); n_by = collections.defaultdict(int)
    total = 0
    for k, sh in wm.items():
        if k not in info: continue
        n = info[k]['end'] - info[k]['start']
        b = bucket_key(k); buckets[b] += n; n_by[b] += 1; total += n
    meta_total = int(idx.get('metadata', {}).get('total_size', 0))
    text_excl = buckets['text_layers'] + buckets['lm_head'] + buckets['embed_tokens'] + buckets['other']
    rec = dict(kind='meta_competitor', tag=tag, repo=repo, rev=rev,
               n_tensors=len(wm), n_shards=len(shards), shards=shards, hdr_sizes=hdr_sizes,
               total_tensor_bytes=total, index_metadata_total_size=meta_total,
               buckets={k: dict(bytes=buckets[k], n=n_by[k]) for k in sorted(buckets)},
               text_layers_bytes=buckets['text_layers'],
               text_excl_vision_mtp_bytes=text_excl,
               text_all_bytes=text_excl,
               index_sha256=idx_sha)
    (d / 'meta.json').write_text(json.dumps(rec, indent=2, sort_keys=True))
    tmp_i.unlink(missing_ok=True)
    return rec

def main():
    out = C.RES / 'step0_ceilings156.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    metas = {}
    for tag, (repo, rev) in C.REPOS.items():
        r = index_info(repo, rev, tag); metas[tag] = r
        C.append(out, r)
        print(f'[ceilings] {tag} text_layers={r["text_layers_bytes"]:,} '
              f'text_excl={r["text_excl_vision_mtp_bytes"]:,} total={r["total_tensor_bytes"]:,}', flush=True)
    # Locked ceilings:
    # 2.50 <= min(2.50 bpw target bytes, sc260 text bytes - 0.8 GiB)
    # 3.00 <= min(3.00 bpw target bytes, sc312 text bytes - 1.0 GiB, ab302 text bytes)
    # target bpw bytes use exact text? Use NemoChonk total text params? We have source bucket ceilings from exp146 index:
    # abliter8 2.18 ceilings text_total_excl_vision_mtp=28,162,207,394 with text_layers 25,947,078,296, lm 604,510,212, embed 1,610,612,736, final 6,150.
    # 3.00 bpw target bytes = (text_params_bits?) use lm_head/int8/embed exact + layers at 3.00 bpw:
    # locked reference from prompt says 2.50 target ~? derive exact: embed 1,610,612,736 + lm_head 604,510,212 + final 6,150 + layers ceiling at 3.00? 
    # For 2.50 target use exact 2.50 bpw on all layer matrices plus nonlayer fixed from source.
    # Source raw counts from exp146 meta: params? use layers total params = (25947078296 - fixed?) /2? derive from expert/dense ceilings.
    # We'll compute 2.50/3.00 targets from total text parameter count from source headers.
    # Source text params: total tensor bytes/2? Use exp146 meta_src headers_info if present.
    giB = 2**30
    sc260 = metas['sc260']['text_excl_vision_mtp_bytes']
    sc312 = metas['sc312']['text_excl_vision_mtp_bytes']
    ab302 = metas['ab302']['text_excl_vision_mtp_bytes']
    # Logical text parameter count from frozen source header info (mxfp4 expert packs expanded).
    hi = ROOT / 'exp_opt/exp_opt146/work/meta_src/headers_info.json'
    params = 0
    for k, v in json.loads(hi.read_text())['tensors'].items():
        if not (k.startswith('model.language_model') or k == 'lm_head.weight'):
            continue
        if 'experts_w1_weight' in k or 'experts_w2_weight' in k:
            params += 512 * 4096 * 768
            continue
        if v.get('dtype') not in ('BF16', 'F32'):
            continue
        n = 1
        for x in v.get('shape', []): n *= int(x)
        params += n
    embed_p = 262144 * 3072
    layer_params = params - 2 * embed_p
    embed_bytes = embed_p * 2
    lm_head_bytes = 262144 * (3072 * 6 // 8 + 2)
    final_bytes = (3072 + 3) * 2
    fixed = embed_bytes + lm_head_bytes + final_bytes
    def target(bpw):
        return int(fixed) + int(layer_params * float(bpw) // 8)
    target250 = target(2.50); target280 = target(2.80); target300 = target(3.00)
    cap250 = min(target250, sc260 - int(0.8 * giB))
    cap300 = min(target300, sc312 - int(1.0 * giB), ab302)
    # Exact arithmetic bridge between the 2.50 and 3.00 bpw target byte counts.
    ceil280 = (target250 + target300) // 2
    lock = dict(kind='locked_ceilings156', timestamp=time.time(),
                source_text_params=int(params), source_layer_params=int(layer_params),
                source_bf16_logical_bytes=int(params * 2),
                fixed_nonlayer_bytes=dict(embed=int(embed_bytes), lm_head_int6=int(lm_head_bytes),
                                          final=int(final_bytes), total=int(fixed)),
                sc260_text_bytes=int(sc260), sc312_text_bytes=int(sc312), ab302_text_bytes=int(ab302),
                target_250_bpw_bytes=int(target250), target_280_bpw_bytes=int(target280),
                target_300_bpw_bytes=int(target300),
                ceil_250_text_bytes=int(cap250), ceil_280_text_bytes=int(ceil280),
                ceil_300_text_bytes=int(cap300),
                sc260_minus_08gib=int(sc260 - 0.8 * giB),
                sc312_minus_10gib=int(sc312 - 1.0 * giB),
                ceiling_basis='text_excl_vision_mtp tensor bytes; '
                              '2.50 <= min(embed+lmhead+final+floor(layer_params*2.5/8), sc260-0.8GiB); '
                              '3.00 <= min(embed+lmhead+final+floor(layer_params*3.0/8), '
                              'sc312-1.0GiB, ab302); 2.80 = exact midpoint of 2.50/3.00 target bytes',
                disk_free_gib=C.disk_free_gib(), wall_s=round(time.time()-t0, 2))
    C.append(out, lock)
    print('CEILINGS156 DONE', json.dumps({k:lock[k] for k in ('source_text_params','ceil_250_text_bytes','ceil_280_text_bytes','ceil_300_text_bytes','sc260_text_bytes','sc312_text_bytes','ab302_text_bytes')}), flush=True)

if __name__ == '__main__':
    main()
