"""exp150 Step 0: lock exact Honkware SC-2.0/2.5/3.0 text byte ceilings + 2.25 midpoint."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C


def cats_from_meta(meta):
    cats = {}
    counts = {}
    for k, v in meta.items():
        d = v[1]
        nb = int(d['data_offsets'][1]) - int(d['data_offsets'][0])
        if k.startswith('model.language_model.layers.'):
            cat = 'text_layers'
        elif k.startswith('model.language_model.embed_tokens'):
            cat = 'embed_tokens'
        elif k == 'model.language_model.norm.weight':
            cat = 'text_norm'
        elif k.startswith('lm_head.'):
            cat = 'lm_head'
        else:
            cat = 'vision'
        cats[cat] = cats.get(cat, 0) + nb
        counts[cat] = counts.get(cat, 0) + 1
    assert counts['text_layers'] == 1872 and counts['embed_tokens'] == 1 and counts['text_norm'] == 1
    return cats, counts


def main():
    out = C.RES / 'step0_meta150.jsonl'
    if out.exists():
        out.unlink()
    # copy frozen Muse config/meta used by exp138
    for fn in ('muse_config.json', 'muse_tokenizer_config.json', 'muse_processor_config.json'):
        src = ROOT / 'exp_opt/exp_opt138/work/meta' / fn
        if src.exists():
            (C.META / fn).write_bytes(src.read_bytes())
    tconf = json.load(open(ROOT / 'exp_opt/exp_opt138/work/meta/muse_config.json'))['text_config']
    for tier, tag in (('2.0', 'honk20'), ('2.5', 'honk25'), ('3.0', 'honk30')):
        if tag == 'honk25':
            meta = json.load(open(ROOT / 'exp_opt/exp_opt138/work/meta/honk_tensor_meta.json'))
        else:
            meta = json.load(open(C.META / f'{tag}_tensor_meta.json'))
        cats, counts = cats_from_meta(meta)
        if tag == 'honk25':
            cats['embed_tokens'] = C.HONK['25']['embed_tokens']; cats['text_layers'] = C.HONK['25']['text_layers']
            cats['text_norm'] = C.HONK['25']['text_norm']; cats['lm_head'] = C.HONK['25']['lm_head']
            cats['vision'] = C.HONK['25']['vision']
        exp = C.HONK[{'honk20': '20', 'honk25': '25', 'honk30': '30'}[tag]]
        assert cats['embed_tokens'] == exp['embed_tokens'], (tag, cats)
        assert cats['text_norm'] == exp['text_norm']
        assert cats['lm_head'] == exp['lm_head'], (tag, cats['lm_head'])
        assert cats['text_layers'] == exp['text_layers'], (tag, cats['text_layers'])
        assert cats['vision'] == exp['vision']
        assert cats['text_layers'] + cats['text_norm'] + cats['lm_head'] + cats['embed_tokens'] == exp['text_all_excl_vision']
        cats['text_linear_matrices'] = cats['text_layers'] - 208 * 6656 * 2
        cats['text_all_excl_vision'] = exp['text_all_excl_vision']
        total_meta = (json.load(open(C.META / f'{tag}_index.json'))['metadata']['total_size']
                      if (C.META / f'{tag}_index.json').exists() else C.HONK['25']['total'])
        C.append(out, dict(kind='honk_bucket_meta150', tier=tier, repo={20: C.HONK20_REPO, 25: C.HONK25_REPO, 30: C.HONK30_REPO}[int(float(tier) * 10)],
                           cats=cats, counts=counts, total_index_metadata=total_meta))
    rec = dict(kind='meta150', n_layers=52, hidden=6656, inter=19968, vocab=202048,
               ceil_20=C.TEXT_CEIL_20, ceil_225_honkware_mid=C.TEXT_CEIL_225_HONK,
               ceil_225_frozen_mid=C.TEXT_CEIL_225_FROZEN, ceil_225_locked=C.TEXT_CEIL_225,
               ceil_30=C.TEXT_CEIL_30, embed_bytes=C.EMBED_BYTES,
               final_norm_bytes=C.FINAL_NORM_BYTES, layer_norm_bytes=C.LAYER_NORM_BYTES,
               frozen138_text_bytes=C.FROZEN138_TEXT_BYTES,
               midpoint_formula='floor((9,916,168,580 + 11,578,571,140)/2)=10,747,369,860; '
                                'floor((9,916,168,580 + 11,577,705,728)/2)=10,746,937,154 locked stricter',
               local_layers=39, global_layers=13,
               layer_types=tconf['layer_types'], rope_theta=tconf['layer_rope_theta'],
               disk_free_gib=C.disk_free_gib(), timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'))
    C.append(out, rec)
    print('STEP0 META150', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
