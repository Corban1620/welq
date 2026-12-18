"""exp123 Step0: metadata-only audit of Mia EXL3 v2-16GB, v3-16GB, v3-12GB.
Reads only config.json/quantization_config.json/model.safetensors.index.json/README.md;
no weight download. Emits exact per-family/per-layer bpw, byte budgets and v2->v3 diff."""
from __future__ import annotations
import json, re, math, collections, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
OUT = ROOT/'exp_opt/exp_opt123/results/step0_mia_meta123.jsonl'
META = Path('/home/corba/exp123_work/meta')
V2 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-16GB')
DIRS = {
    'v2-16GB': V2,
    'v3-16GB': META/'v3-16GB',
    'v3-12GB': META/'v3-12GB',
}
BASE_HDR = ROOT/'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'
EX114 = ROOT/'exp_opt/exp_opt114/results/step0_mia_16GB_audit114.jsonl'
ENGRAM_FILE_BYTES = 10_560_262_040
MIA_REPOS = {
    'v2-16GB': 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-16GB',
    'v3-16GB': 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB',
    'v3-12GB': 'Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB',
}

def classify(k):
    if k.startswith('mtp.'): return 'MTP'
    if k.startswith('model.visual.') or k.startswith('visual.'): return 'vision'
    if k == 'lm_head': return 'lm_head'
    if k == 'hc_expand': return 'Gated Residual / HyperConnections'
    if 'embed_tokens' in k: return 'embed_tokens'
    if 'ngram_embedding' in k or '.ple.' in k: return 'Engram / ngram_embedding'
    if 'hyper_connection' in k: return 'Gated Residual / HyperConnections'
    if 'linear_attn' in k: return 'GDN attn'
    if '.self_attn.indexer' in k: return 'QSA indexer'
    if '.self_attn' in k: return 'QSA attn'
    if '.mlp.experts.' in k: return 'MoE routed experts'
    if '.mlp.shared_expert' in k: return 'MoE shared experts'
    if '.mlp.gate' in k: return 'routers'
    return 'other:' + k

def entry_stats(k, v):
    st = v.get('stored_tensors', {})
    if not st: return None
    nbytes = sum(int(x['n_bytes']) for x in st.values())
    qf = v.get('quant_format'); bits = v.get('bits_per_weight')
    if qf == 'exl3':
        tr = [x for x in st.values() if x.get('dtype') in ('torch.int16', 'torch.uint16')]
        if 'ngram_embedding' in k:
            params = None
        else:
            params = int(round(sum(int(x['n_bytes']) for x in tr) * 8.0 / float(bits)))
    else:
        params = sum((math.prod(x['shape']) if x['shape'] else 1) for x in st.values())
    return dict(nbytes=nbytes, params=params, qf=qf, bits=(float(bits) if bits is not None else None), tensors=len(st))

def parse_readme(path):
    txt = path.read_text()
    d = {}
    m = re.search(r'# Qwen4-35B-A3B — EXL3 v\d[^\n]*', txt)
    d['title'] = m.group(0) if m else ''
    m = re.search(r'overall KL[^\n]*', txt, re.I)
    d['readme_has_kl_note'] = bool(re.search(r'overall KL', txt, re.I))
    d['readme_kot'] = 'v2' if 'EXL3 v2' in txt[:300] else ('v3' if 'EXL3 v3' in txt[:300] else '?')
    m = re.search(r'v1\.7\.1', txt)
    d['mentions_exllamav3_171'] = bool(m)
    # extract a few declared headline KL/Top1 strings if present
    for pat, key in [(r'\|\s*\*\*Overall KL[^|]*\|[^|]*\|', 'headline_kl_line'),
                     (r'\*\*Verified BF16 fidelity:\*\*[^\n]*', 'headline_v2_fidelity'),
                     (r'Balanced \*\*16 GB VRAM\*\* build[^\n]*', 'headline_v3_build')]:
        mm = re.search(pat, txt)
        if mm: d[key] = mm.group(0).strip()
    return d

def main():
    base_hdr = json.load(open(BASE_HDR))
    base_ngram_params = sum(math.prod(v['shape']) for k, v in base_hdr.items() if 'ngram_embedding' in k and k.endswith('.weight'))
    base_vis_params = sum(math.prod(v['shape']) for k, v in base_hdr.items() if k.startswith('model.visual.'))
    base_mtp_params = sum(math.prod(v['shape']) for k, v in base_hdr.items() if k.startswith('mtp.'))
    base_vis_bytes = base_vis_params * 2
    base_mtp_bytes = base_mtp_params * 2
    print('base params ngram/vis/mtp', base_ngram_params, base_vis_params, base_mtp_params)
    recs = []
    global_info = {}
    for tag, d in DIRS.items():
        cfg = json.load(open(d/'config.json'))
        q = json.load(open(d/'quantization_config.json'))
        idx = json.load(open(d/'model.safetensors.index.json'))
        readme = parse_readme(d/'README.md')
        ts = q['tensor_storage']
        layer_types = cfg['text_config']['layer_types']
        # Detect and skip duplicate ngram shard entries in v3 metadata; parent key has full payload.
        ngram_parent_keys = [k for k in ts if 'ngram_embedding' in k and '.shard_' not in k]
        ngram_shard_keys = [k for k in ts if 'ngram_embedding' in k and '.shard_' in k]
        assert len(ngram_parent_keys) == 1, (tag, ngram_parent_keys[:3])
        engram_key = ngram_parent_keys[0]
        st_eng = ts[engram_key]['stored_tensors']
        engram_stored_bytes = sum(int(x['n_bytes']) for x in st_eng.values())
        fams = collections.defaultdict(lambda: dict(keys=0, tensors=0, bytes=0, params=0, quant_entries=0,
            bits=collections.Counter(), bpws=[]))
        layers = {L: dict(tag=tag, kind='mia_layer123', layer=L, layer_type=layer_types[L],
                          bytes=0, params=0, quant_entries=0, bits=collections.Counter(),
                          families={}) for L in range(40)}
        raw_total = 0; dedup_skipped = 0
        for k, v in ts.items():
            if 'ngram_embedding' in k and '.shard_' in k:
                st = v.get('stored_tensors', {})
                dedup_skipped += sum(int(x['n_bytes']) for x in st.values())
                continue
            es = entry_stats(k, v)
            if es is None: continue
            nb = es['nbytes']; raw_total += nb
            fam = classify(k); assert not fam.startswith('other:'), (tag, k, fam)
            fs = fams[fam]
            fs['keys'] += 1; fs['tensors'] += es['tensors']; fs['bytes'] += nb
            if fam == 'Engram / ngram_embedding' and 'ngram_embedding' in k and '.shard_' not in k:
                params = base_ngram_params
            elif es['params'] is None:
                params = 0
            else:
                params = es['params']
            fs['params'] += params
            if es['qf'] == 'exl3':
                fs['quant_entries'] += 1; fs['bits'][f'{es["bits"]:g}'] += 1
            if params > 0:
                bpw = nb * 8.0 / params
                fs['bpws'].append(bpw)
            m = re.search(r'\.layers\.(\d+)\.', k)
            if m and not k.startswith('mtp.'):
                L = int(m.group(1)); assert 0 <= L < 40, (k, L)
                if 'ngram_embedding' in k:
                    continue  # host Engram table not part of layer text file
                ls = layers[L]; ls['bytes'] += nb; ls['params'] += params
                if es['qf'] == 'exl3': ls['quant_entries'] += 1; ls['bits'][f'{es["bits"]:g}'] += 1
                lf = ls['families'].setdefault(fam, dict(bytes=0, params=0, bits=collections.Counter()))
                lf['bytes'] += nb; lf['params'] += params
                if es['qf'] == 'exl3': lf['bits'][f'{es["bits"]:g}'] += 1
        # End key loop
        # text budgets: exclude host Engram payload and vision/MTP sidecar
        mtp_bytes = fams['MTP']['bytes']; vis_bytes = fams['vision']['bytes']
        text_ex_engram = raw_total - engram_stored_bytes - mtp_bytes - vis_bytes
        lm = fams['lm_head']
        if tag == 'v2-16GB':
            # v2 metadata omits vision/MTP from tensor_storage; use exp114 index residual
            mtp_bytes = int(idx['metadata']['total_size'] - text_ex_engram - base_vis_bytes)
            vis_bytes = base_vis_bytes
        gpu_excl = text_ex_engram - lm['bytes']
        gpu_incl = text_ex_engram
        # exact ceilings must match exp114 for v2-16GB
        engram_bpw_file = ENGRAM_FILE_BYTES * 8.0 / base_ngram_params
        engram_bpw_stored = engram_stored_bytes * 8.0 / base_ngram_params
        global_rec = dict(kind='mia_meta123', tag=tag, repo=MIA_REPOS[tag],
                          config_sha256=hashlib.sha256((d/'config.json').read_bytes()).hexdigest(),
                          qconfig_sha256=hashlib.sha256((d/'quantization_config.json').read_bytes()).hexdigest(),
                          index_sha256=hashlib.sha256((d/'model.safetensors.index.json').read_bytes()).hexdigest(),
                          top=q['quant_method'], version=q['version'], bits=q['bits'], head_bits=q['head_bits'],
                          mtp_bits=q['mtp_bits'], codebook=q['codebook'], out_scales=q['out_scales'],
                          calibration=q['calibration'],
                          index_total_size=int(idx['metadata']['total_size']), index_keys=len(idx['weight_map']),
                          tensor_storage_keys=len(ts), ngram_shard_duplicate_keys=len(ngram_shard_keys),
                          ngram_shard_duplicate_bytes=int(dedup_skipped),
                          tensor_storage_unique_bytes=int(raw_total),
                          engram_stored_bytes=int(engram_stored_bytes), engram_file_bytes=ENGRAM_FILE_BYTES,
                          engram_bpw_stored=engram_bpw_stored, engram_bpw_file=engram_bpw_file,
                          base_ngram_params=int(base_ngram_params),
                          gpu_text_excl_lm_head_bytes=int(gpu_excl),
                          gpu_text_excl_lm_head_gib=gpu_excl/2**30,
                          gpu_text_incl_lm_head_bytes=int(gpu_incl),
                          gpu_text_incl_lm_head_gib=gpu_incl/2**30,
                          lm_head_bytes=int(lm['bytes']), lm_head_params=int(lm['params']),
                          lowbit_head_ceiling_bytes=381_920_260,
                          engram_ceiling_bytes=10_560_240_920,
                          text_layer_bytes=sum(v['bytes'] for v in layers.values()),
                          text_layer_params=sum(v['params'] for v in layers.values()),
                          text_layer_bpw=sum(v['bytes'] for v in layers.values())*8.0/sum(v['params'] for v in layers.values()),
                          vision_bytes_metadata=int(vis_bytes), mtp_bytes_metadata=int(mtp_bytes),
                          base_visual_bf16_bytes=int(base_vis_bytes), base_mtp_bf16_bytes=int(base_mtp_bytes),
                          readme=readme)
        recs.append(global_rec); global_info[tag] = (global_rec, fams, layers)
        # family records
        for fam, fs in sorted(fams.items()):
            bps = fs['bpws']
            recs.append(dict(kind='mia_family123', tag=tag, family=fam, keys=fs['keys'], tensors=fs['tensors'],
                             bytes=int(fs['bytes']), gib=fs['bytes']/2**30, params=int(fs['params']),
                             bpw_mean=(sum(bps)/len(bps) if bps else None),
                             bpw_weighted=(fs['bytes']*8.0/fs['params'] if fs['params'] else None),
                             bpw_min=(min(bps) if bps else None), bpw_max=(max(bps) if bps else None),
                             quant_entries=fs['quant_entries'], bits=dict(fs['bits'])))
        # per-layer records
        for L in range(40):
            ls = layers[L]
            fam_out = {}
            for fam, lf in ls['families'].items():
                fam_out[fam] = dict(bytes=int(lf['bytes']), params=int(lf['params']),
                                    bpw=(lf['bytes']*8.0/lf['params'] if lf['params'] else None),
                                    bits=dict(lf['bits']))
            recs.append(dict(kind='mia_layer123', tag=tag, layer=L, layer_type=ls['layer_type'],
                             bytes=int(ls['bytes']), params=int(ls['params']),
                             bpw=(ls['bytes']*8.0/ls['params'] if ls['params'] else None),
                             quant_entries=ls['quant_entries'], bits=dict(ls['bits']), families=fam_out))
    # cross-check v2-16GB against exp114
    exp114 = [json.loads(l) for l in open(EX114) if l.strip()]
    e114 = [r for r in exp114 if r['kind'] == 'mia_meta' and r['tag'] == '16GB'][0]
    v2m = global_info['v2-16GB'][0]
    assert v2m['gpu_text_excl_lm_head_bytes'] == int(e114['gpu_text_excl_lm_head_bytes']), (v2m['gpu_text_excl_lm_head_bytes'], e114['gpu_text_excl_lm_head_bytes'])
    assert v2m['gpu_text_incl_lm_head_bytes'] == int(e114['gpu_text_incl_lm_head_bytes'])
    assert v2m['engram_stored_bytes'] == int(e114['engram_stored_bytes'])
    assert v2m['lm_head_bytes'] == 381_920_260
    assert v2m['tensor_storage_unique_bytes'] == int(e114['tensor_storage_bytes'])
    # v3-16GB must have identical text layer allocation and ceilings to v2-16GB
    v3m = global_info['v3-16GB'][0]
    assert v3m['gpu_text_excl_lm_head_bytes'] == v2m['gpu_text_excl_lm_head_bytes']
    assert v3m['gpu_text_incl_lm_head_bytes'] == v2m['gpu_text_incl_lm_head_bytes']
    assert v3m['lm_head_bytes'] == v2m['lm_head_bytes']
    assert v3m['engram_stored_bytes'] == v2m['engram_stored_bytes']
    assert v3m['text_layer_bytes'] == v2m['text_layer_bytes']
    # v2->v3 key-level text allocation comparison
    q2 = json.load(open(V2/'quantization_config.json'))['tensor_storage']
    q3 = json.load(open(DIRS['v3-16GB']/'quantization_config.json'))['tensor_storage']
    text2 = {k: v for k, v in q2.items() if k.startswith('model.language_model.layers.') and 'ngram_embedding' not in k}
    text3 = {k: v for k, v in q3.items() if k.startswith('model.language_model.layers.') and 'ngram_embedding' not in k}
    def sig(v):
        st = v.get('stored_tensors', {})
        return (v.get('quant_format'), v.get('bits_per_weight'), sum(int(x['n_bytes']) for x in st.values()),
                tuple(sorted((kk, tuple(x['shape']), int(x['n_bytes']), x['dtype']) for kk, x in st.items())))
    diff_entries = [k for k in text2 if sig(text2[k]) != sig(text3[k])]
    assert set(text2) == set(text3) and not diff_entries, (len(diff_entries), diff_entries[:3])
    # extra keys v2 -> v3
    only_v3 = set(q3) - set(q2)
    extra_fams = collections.Counter()
    for k in only_v3:
        if 'ngram_embedding.shard_' in k: extra_fams['ngram_shard_duplicate'] += 1
        else: extra_fams[classify(k)] += 1
    assert not (set(q2) - set(q3))
    m2 = global_info['v2-16GB'][0]; m3 = global_info['v3-16GB'][0]
    diff_rec = dict(kind='mia_v2_v3_diff123',
                    text_keys_v2=len(text2), text_keys_v3=len(text3), text_key_diff_count=len(diff_entries),
                    text_layer_bytes_identical=True, text_layer_bit_allocation_identical=True,
                    v2_calibration=m2['calibration'], v3_calibration=m3['calibration'],
                    v2_version=m2['version'], v3_version=m3['version'],
                    v2_codebook=m2['codebook'], v3_codebook=m3['codebook'],
                    v2_out_scales=m2['out_scales'], v3_out_scales=m3['out_scales'],
                    v2_bits=m2['bits'], v3_bits=m3['bits'],
                    v2_head_bits=m2['head_bits'], v3_head_bits=m3['head_bits'],
                    v2_mtp_bits=m2['mtp_bits'], v3_mtp_bits=m3['mtp_bits'],
                    v2_repo_sha=None, v3_repo_sha=None,
                    v2_tensor_storage_keys=m2['tensor_storage_keys'], v3_tensor_storage_keys=m3['tensor_storage_keys'],
                    extra_keys_in_v3=dict(extra_fams),
                    v2_readme=global_info['v2-16GB'][0]['readme'],
                    v3_16_readme=global_info['v3-16GB'][0]['readme'],
                    v3_12_readme=global_info['v3-12GB'][0]['readme'],
                    v2_gpu_text_excl_bytes=global_info['v2-16GB'][0]['gpu_text_excl_lm_head_bytes'],
                    v3_gpu_text_excl_bytes=global_info['v3-16GB'][0]['gpu_text_excl_lm_head_bytes'],
                    v2_engram_stored_bytes=global_info['v2-16GB'][0]['engram_stored_bytes'],
                    v3_engram_stored_bytes=global_info['v3-16GB'][0]['engram_stored_bytes'])
    # add known repo SHAs from HF API metadata fetch (recorded manually in results from API)
    diff_rec['v2_repo_sha'] = '6866645ee44b889c9a417d84dd586057f53d7ca3'
    diff_rec['v3_repo_sha'] = '197e5d7b1bab34a7eccf071c507049b6544d4e54'
    diff_rec['v3_12_repo_sha'] = '0a125942053ed822540e696ea10b7980718c32bc'
    recs.append(diff_rec)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, 'w') as f:
        for r in recs: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('WROTE', OUT, 'records', len(recs))
    for tag in DIRS:
        m = global_info[tag][0]
        print(tag, 'excl', m['gpu_text_excl_lm_head_bytes'], f'{m["gpu_text_excl_lm_head_gib"]:.6f} GiB',
              'incl', m['gpu_text_incl_lm_head_bytes'], f'{m["gpu_text_incl_lm_head_gib"]:.6f} GiB',
              'lm', m['lm_head_bytes'], 'engram', m['engram_stored_bytes'], 'layers', m['text_layer_bytes'],
              'bpw', round(m['text_layer_bpw'],4))
    print('diff extra keys', diff_rec['extra_keys_in_v3'])
    for fam in ['MDN','GDN attn','QSA attn','QSA indexer','MoE shared experts','MoE routed experts','Gated Residual / HyperConnections','routers','embed_tokens','lm_head','Engram / ngram_embedding']:
        vals=[]
        for tag in ['v2-16GB','v3-16GB']:
            fams=global_info[tag][1][fam]
            vals.append((fams['bytes'], round(fams['bytes']*8/(fams['params'] or 1),4), dict(fams['bits'])))
        print(fam, vals)

if __name__ == '__main__':
    main()
