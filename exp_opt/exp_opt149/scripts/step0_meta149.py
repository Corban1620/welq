"""exp149 Step 0: lock BF16 availability, Mia v3 3.0bpw exact headers/per-layer ceilings,
and the two tier global GPU-text byte ceilings."""
from __future__ import annotations
import os, sys, json, struct, hashlib, urllib.request, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts')]
import common149 as C


def fetch_header(url, shard):
    req = urllib.request.Request(url + shard, headers={'Range': 'bytes=0-7'})
    n = struct.unpack('<Q', urllib.request.urlopen(req, timeout=60).read())[0]
    req = urllib.request.Request(url + shard, headers={'Range': f'bytes=8-{8+n-1}'})
    return json.loads(urllib.request.urlopen(req, timeout=240).read())


def main():
    out = C.RES / 'step0_meta149.jsonl'
    if out.exists():
        out.unlink()
    t0 = time.time()
    # verify Qwen BF16 snapshot shards all resolve
    idx = json.load(open(C.BASE / 'model.safetensors.index.json'))
    wm = idx['weight_map']
    shards = sorted(set(wm.values()))
    missing = [s for s in shards if not (C.BASE / s).exists()]
    sizes = {s: int((C.BASE / s).stat().st_size) for s in shards if (C.BASE / s).exists()}
    bf16 = dict(kind='bf16_pull149', base=str(C.BASE), n_keys=len(wm), n_shards=len(shards),
                missing_shards=missing, total_shard_bytes=sum(sizes.values()),
                total_shard_gib=round(sum(sizes.values()) / 2**30, 4),
                index_sha256=C.sha256_file(C.BASE / 'model.safetensors.index.json'),
                config_sha256=C.sha256_file(C.BASE / 'config.json'),
                full_pull_present=bool(not missing))
    C.append(out, bf16)
    assert not missing, missing[:4]

    # Mia v3 3.0bpw header metadata (cache on disk)
    hdr_path = C.WORK / 'mia_v3_meta' / 'headers_both.json'
    if hdr_path.exists():
        allh = json.load(open(hdr_path))
    else:
        url = 'https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw/resolve/main/'
        allh = {}
        for sh in ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']:
            h = fetch_header(url, sh)
            allh[sh] = h
            print('[meta149] fetched header', sh, len(h) - 1, flush=True)
        hdr_path.write_text(json.dumps(allh))
    layer_bytes = [0] * 40
    groups = {}
    for sh, h in allh.items():
        for k, v in h.items():
            if k == '__metadata__':
                continue
            b = int(v['data_offsets'][1]) - int(v['data_offsets'][0])
            if k.startswith('model.language_model.layers.'):
                L = int(k.split('.')[3])
                layer_bytes[L] += b
                if '.mlp.experts.' in k:
                    g = 'experts'
                else:
                    g = 'layer_other'
            elif k.startswith('model.language_model.embed_tokens'):
                g = 'embed'
            elif k.startswith('lm_head'):
                g = 'lm_head'
            elif k.startswith('mtp.'):
                g = 'mtp'
            elif '.visual.' in k or k.startswith('visual'):
                g = 'vision'
            else:
                g = 'other'
            groups[g] = groups.get(g, 0) + b
    total = sum(groups.values())
    assert total == 16_652_862_492, total
    mono = dict(kind='mia_v3_30bpw_meta149', repo='Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-3.0bpw',
                total_tensor_bytes=total, total_gib=round(total / 2**30, 6),
                group_bytes=groups,
                gpu_text_excl_lm_head_bytes=int(groups['embed'] + groups['other'] + sum(layer_bytes)),
                gpu_text_incl_lm_head_bytes=int(groups['embed'] + groups['other'] + sum(layer_bytes) + groups['lm_head']),
                layer_bytes=layer_bytes,
                layer_sum=int(sum(layer_bytes)),
                n_layers=40,
                headers_file=str(hdr_path.relative_to(ROOT)),
                headers_sha256=C.sha256_file(hdr_path))
    assert mono['gpu_text_excl_lm_head_bytes'] == C.EXCL_30, (mono['gpu_text_excl_lm_head_bytes'], C.EXCL_30)
    assert mono['layer_sum'] == C.LAYER_CEIL_30
    C.append(out, mono)
    # write locked per-layer 3.0 budgets
    (C.WORK / 'data' / 'layer_budgets_30.json').write_text(json.dumps(
        {'tier': '3.0', 'budgets': layer_bytes, 'sum': sum(layer_bytes)}, indent=1))

    lock = dict(kind='ceilings149', exact_225_bytes=int(C.EXCL_225),
                ceiling_225_excl_lm_head=int(C.EXCL_225),
                ceiling_225_incl_lm_head=int(C.INCL_225),
                layer_ceiling_225_total=int(C.LAYER_CEIL_225),
                layer_budget_225_per_layer=int(C.LAYER_BUDGET_225),
                ceiling_30_excl_lm_head=int(C.EXCL_30),
                ceiling_30_incl_lm_head=int(C.INCL_30),
                layer_ceiling_30_total=int(C.LAYER_CEIL_30),
                embed_bytes=int(C.EMBED_BYTES), fixed_text_tensor_bytes=int(C.FIXED_BYTES),
                lm_head_int6_bytes=int(C.LM_BYTES),
                engram_file_ceiling=int(C.ENG_CEIL),
                rates_allowed=list(C.ALL_RATES),
                rate_bytes={str(k): v for k, v in C.RATE_BYTES.items()},
                upgrade_unit_bytes=int(C.UNIT_BYTES),
                tier_225={'floor': 2.25, 'ladder': [2.25, 2.5, 2.75, 3.0, 3.5, 4.0]},
                tier_30={'floor': 3.0, 'ladder': [3.0, 3.5, 4.0], 'cold_floor_guard': 3.0},
                note='225 ceiling is EXCL lm_head consistent with v128/v127 GPU-text convention '
                     '(v128 excl 10,896,089,104 -> +0.25bpw expert payload = 11,907,796,992); '
                     'incl lm_head 12,289,713,152. 30 ceiling is Mia v3 3.0bpw GPU text excl lm_head')
    C.append(out, lock)
    print('META149 DONE', json.dumps({k: lock[k] for k in ('exact_225_bytes', 'ceiling_30_excl_lm_head',
          'layer_budget_225_per_layer', 'layer_ceiling_30_total')}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
