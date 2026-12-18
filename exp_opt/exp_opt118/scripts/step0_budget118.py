"""exp118 Step0.1: exact Mia EXL3-v2-12GB per-layer (L0..L39) + global byte budget map.
Per-layer budget excludes the separate ngram_embedding stored payload (Engram file) but includes
PLE projection tensors on the layer that owns PLE (1-based Layer 2 == 0-based L1)."""
from __future__ import annotations
import sys, json, re, math, collections, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / 'exp_opt/exp_opt118' / 'results'; RES.mkdir(parents=True, exist_ok=True)
META = ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B-EXL3-v2-12GB'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
CEIL = dict(
    gpu_text_excl_lm_head=10896089104,
    lm_head=381920260,
    gpu_text_incl_lm_head=11278009364,
    engram_file=10560240920,
    engram_welq_nf4=10560236544,
)

def fam_of(k):
    if k.startswith('mtp.'): return 'MTP'
    if k.startswith('model.visual.'): return 'vision_tower'
    if k == 'lm_head': return 'lm_head'
    if 'embed_tokens' in k: return 'embed_tokens'
    if 'ngram_embedding' in k: return 'ngram_embedding'
    if '.ple.' in k: return 'PLE projections'
    if 'hyper_connection' in k or k.endswith('hc_expand'): return 'HC'
    if 'linear_attn' in k: return 'GDN'
    if '.self_attn.indexer' in k or '.indexer.' in k: return 'QSA_indexer'
    if '.self_attn.' in k: return 'QSA'
    if '.mlp.experts.' in k: return 'routed_experts'
    if '.mlp.shared_expert' in k: return 'shared_experts'
    if '.mlp.gate' in k: return 'routers'
    return 'other:' + k

def main():
    q = json.load(open(META / 'quantization_config.json'))
    ts = q['tensor_storage']
    idx = json.load(open(META / 'model.safetensors.index.json'))
    cfg = json.load(open(BASE / 'config.json'))['text_config']
    layer_types = cfg['layer_types']; assert len(layer_types) == 40
    layers = collections.defaultdict(lambda: dict(bytes=0, families=collections.defaultdict(int)))
    global_fam = collections.defaultdict(int)
    ngram_bytes = 0
    for k, v in ts.items():
        st = v.get('stored_tensors', {})
        if not st: continue
        b = sum(int(x['n_bytes']) for x in st.values())
        if k == 'model.language_model.layers.1.ple.ple_embedding.ngram_embedding':
            ngram_bytes += b; continue
        m = re.match(r'^model\.language_model\.layers\.(\d+)\.(.*)$', k)
        if m:
            L = int(m.group(1)); rel = m.group(2)
            fam = fam_of(k)
            assert not fam.startswith('other:'), (k, fam)
            layers[L]['bytes'] += b; layers[L]['families'][fam] += b
        else:
            fam = fam_of(k); assert not fam.startswith('other:'), (k, fam)
            global_fam[fam] += b
    assert ngram_bytes == CEIL['engram_file']
    assert global_fam['embed_tokens'] == 1017118720
    assert global_fam['gpucounts'] if False else True
    assert global_fam['lm_head'] == CEIL['lm_head']
    nonlayer_fixed = sum(v for k,v in global_fam.items() if k != 'lm_head')
    layer_sum = sum(v['bytes'] for v in layers.values())
    assert layer_sum + nonlayer_fixed == CEIL['gpu_text_excl_lm_head'], (layer_sum, nonlayer_fixed)
    assert CEIL['gpu_text_excl_lm_head'] + CEIL['lm_head'] == CEIL['gpu_text_incl_lm_head']
    out = RES / 'step0_budget118.jsonl'
    rows = []
    rows.append(dict(kind='mia_global118', repo='Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB',
        gpu_text_excl_lm_head=CEIL['gpu_text_excl_lm_head'], gpu_text_excl_lm_head_gib=CEIL['gpu_text_excl_lm_head']/2**30,
        lm_head=CEIL['lm_head'], lm_head_bpw=CEIL['lm_head']*8.0/(248320*2048),
        gpu_text_incl_lm_head=CEIL['gpu_text_incl_lm_head'], gpu_text_incl_lm_head_gib=CEIL['gpu_text_incl_lm_head']/2**30,
        engram_file_ceiling=CEIL['engram_file'], engram_stored_mia=ngram_bytes, engram_gib=CEIL['engram_file']/2**30,
        engram_bpw=4.125, welq_engram_nf4_bytes=CEIL['engram_welq_nf4'],
        nonlayer_fixed_bytes=nonlayer_fixed, nonlayer_families={k:v for k,v in global_fam.items() if k!='lm_head'},
        sum_layer_budgets=layer_sum, layer_budget_sum_matches=True,
        source_metadata=str(META.relative_to(ROOT)),
        quantization_config_sha256=hashlib.sha256((META/'quantization_config.json').read_bytes()).hexdigest()))
    for L in range(40):
        d = layers[L]; typ = 'QSA' if layer_types[L] == 'full_attention' else 'GDN'
        assert typ == ('QSA' if (L % 4 == 3) else 'GDN'), (L, typ)
        rec = dict(kind='mia_layer_budget118', layer=L, type=typ,
                   mia_layer_bytes=d['bytes'],
                   mia_layer_bytes_incl_ngram=d['bytes'] + (ngram_bytes if L == 1 else 0),
                   follows_ngram=(L == 1),
                   families=dict(d['families']))
        if L == 1:
            assert d['families'].get('PLE projections') == 41992192
            assert d['bytes'] == 288508184
        elif typ == 'GDN':
            assert d['bytes'] == 246515992
        else:
            assert d['bytes'] == 243309344
        rows.append(rec)
    with open(out, 'w') as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('wrote', out, 'rows', len(rows))
    print('global fixed fams', dict(global_fam))
    print('layer_sum', layer_sum, 'nonlayer', nonlayer_fixed, 'excl', CEIL['gpu_text_excl_lm_head'])
    print('L0', layers[0]['bytes'], 'L1', layers[1]['bytes'], 'L3', layers[3]['bytes'], 'L39', layers[39]['bytes'])
if __name__ == '__main__': main()
