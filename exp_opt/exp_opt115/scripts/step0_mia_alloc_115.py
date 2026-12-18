"""exp115 Step0.2: exact Mia EXL3-v2-12GB per-family and per-layer (L0-L3 vs L4-L39) bit/byte allocation."""
import json,re,math,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
META=ROOT/'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B-EXL3-v2-12GB'
RES=ROOT/'exp_opt/exp_opt115/results'
q=json.load(open(META/'quantization_config.json')); ts=q['tensor_storage']
def fam_of(k):
    if k.startswith('mtp.'): return 'MTP'
    if k.startswith('model.visual.'): return 'vision_tower'
    if k=='lm_head': return 'lm_head'
    if k=='hc_expand': return 'Gated Residual / HyperConnections'
    if 'embed_tokens' in k: return 'embed_tokens'
    if 'ngram_embedding' in k: return 'Engram / ngram_embedding'
    if '.ple.' in k: return 'Engram / ngram_embedding'
    if 'hyper_connection' in k: return 'Gated Residual / HyperConnections'
    if 'linear_attn' in k: return 'GDN attn'
    if '.self_attn.indexer' in k: return 'QSA indexer'
    if '.self_attn' in k: return 'QSA attn'
    if '.mlp.experts.' in k: return 'MoE routed experts'
    if '.mlp.shared_expert' in k: return 'MoE shared experts'
    if '.mlp.gate' in k: return 'routers'
    return 'other:'+k
def layer_of(k):
    m=re.search(r'\.layers\.(\d+)\.',k); return int(m.group(1)) if m else None
# exclude MTP/vision from tensor_storage (not present anyway); classify all ts entries
fam=collections.defaultdict(lambda: dict(entries=0,bytes=0,params=0,bits=set(),bpws=[]))
band=collections.defaultdict(lambda: dict(entries=0,bytes=0,params=0,bits=set(),bpws=[]))
per_layer=collections.defaultdict(lambda: collections.defaultdict(lambda: dict(entries=0,bytes=0,params=0,bits=set(),bpws=[])))
total_ts=0
for k,v in ts.items():
    st=v.get('stored_tensors',{})
    if not st: continue
    b=sum(int(x['n_bytes']) for x in st.values()); total_ts+=b
    f=fam_of(k); assert not f.startswith('other:'),(k,f)
    qf=v.get('quant_format'); bits=v.get('bits_per_weight')
    if qf=='exl3':
        tr=[x for x in st.values() if x.get('dtype') in ('torch.int16','torch.uint16')]
        assert len(tr)==1,(k,list(st))
        numel=int(round(tr[0]['n_bytes']*8/float(bits)))
        assert abs(tr[0]['n_bytes']*8/float(bits)-numel)<1e-6
        bps={str(bits)}; bpw=b*8.0/numel
    else:
        numel=sum(math.prod(x['shape']) if x['shape'] else 1 for x in st.values())
        bps={'16'}; bpw=b*8.0/numel if numel else 0.0
        # FP16/BF16 exact 16 bits (small overhead rounding)
    L=layer_of(k)
    for d in (fam[f],):
        d['entries']+=1; d['bytes']+=b; d['params']+=numel; d['bits'].update(bps); d['bpws'].append(bpw)
    if L is not None:
        bd='L0-3' if L<=3 else 'L4-39'
        d=band[(bd,f)]; d['entries']+=1; d['bytes']+=b; d['params']+=numel; d['bits'].update(bps); d['bpws'].append(bpw)
        d=per_layer[L][f]; d['entries']+=1; d['bytes']+=b; d['params']+=numel; d['bits'].update(bps); d['bpws'].append(bpw)
# Engram actual separate file / stored payload
eng_entry=ts['model.language_model.layers.1.ple.ple_embedding.ngram_embedding']
eng_bytes=sum(int(x['n_bytes']) for x in eng_entry['stored_tensors'].values())
eng_file_bytes=10560262040
eng_params=20480458752
# MTP/visual from index residual (exp114 audit exact)
base_headers=json.load(open(ROOT/'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'))
base_vis_bytes=sum(math.prod(v['shape']) for k,v in base_headers.items() if k.startswith('model.visual.'))*2
base_mtp_params=sum(math.prod(v['shape']) for k,v in base_headers.items() if k.startswith('mtp.'))
idx=json.load(open(META/'model.safetensors.index.json')); total_idx=idx['metadata']['total_size']
text_ex_engram=total_ts-eng_bytes
resid_mtp_vis=total_idx-text_ex_engram
resid_mtp=resid_mtp_vis-base_vis_bytes
# hc_expand has zero bytes; all L0-3 exact totals
lf=open(RES/'step0_mia115.jsonl','w')
def log(r):
    lf.write(json.dumps(r,sort_keys=True)+'\n'); print(json.dumps(r,sort_keys=True))
log(dict(kind='mia_global',repo='Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-12GB',top_bits=q['bits'],head_bits=q['head_bits'],mtp_bits=q['mtp_bits'],codebook=q['codebook'],
         index_total_bytes=total_idx,tensor_storage_bytes=total_ts,text_ex_engram_bytes=text_ex_engram,
         gpu_text_excl_lm_head_bytes=text_ex_engram-fam['lm_head']['bytes'],gpu_text_excl_lm_head_gib=(text_ex_engram-fam['lm_head']['bytes'])/2**30,
         engram_file_bytes=eng_file_bytes,engram_gib=eng_file_bytes/2**30,engram_stored_bytes=eng_bytes,engram_bpw=eng_file_bytes*8.0/eng_params,
         lm_head_bytes=fam['lm_head']['bytes'],lm_head_bpw=fam['lm_head']['bpws'][0],lm_head_declared=q['head_bits'],
         mtp_bytes=resid_mtp,mtp_gib=resid_mtp/2**30,mtp_bpw_eff=resid_mtp*8.0/base_mtp_params,vision_bytes=base_vis_bytes,vision_gib=base_vis_bytes/2**30,
         embed_bytes=fam['embed_tokens']['bytes'],embed_bpw=fam['embed_tokens']['bpws'][0]))
# per family global
for f,d in sorted(fam.items(),key=lambda kv:-kv[1]['bytes']):
    log(dict(kind='mia_family',family=f,entries=d['entries'],bytes=d['bytes'],gib=d['bytes']/2**30,params=d['params'],
             bpw_min=min(d['bpws']),bpw_mean=sum(d['bpws'])/len(d['bpws']),bpw_max=max(d['bpws']),declared=sorted(d['bits'])))
# band family
for (bd,f),d in sorted(band.items()):
    log(dict(kind='mia_band_family',band=bd,family=f,entries=d['entries'],bytes=d['bytes'],gib=d['bytes']/2**30,params=d['params'],
             bpw_min=min(d['bpws']),bpw_mean=sum(d['bpws'])/len(d['bpws']),bpw_max=max(d['bpws']),declared=sorted(d['bits'])))
# exact per layer totals and per family highlights
for L in range(40):
    fams=per_layer[L]
    for _d in fams.values(): _d['bpw_mean']=sum(_d['bpws'])/len(_d['bpws'])
    tot=sum(d['bytes'] for d in fams.values()); par=sum(d['params'] for d in fams.values())
    rec=dict(kind='mia_layer',layer=L,bytes=tot,gib=tot/2**30,params=par,effective_bpw=tot*8.0/par,
             routed_experts_bytes=fams['MoE routed experts']['bytes'] if 'MoE routed experts' in fams else 0,
             routed_experts_bpw=fams['MoE routed experts']['bpw_mean'] if 'MoE routed experts' in fams else None,
             gdn_qsa_bpw={k:fams[k]['bpw_mean'] for k in ('GDN attn','QSA attn','QSA indexer') if k in fams},
             shared_experts_bpw=fams['MoE shared experts']['bpw_mean'] if 'MoE shared experts' in fams else None,
             hyperconn_bpw=fams['Gated Residual / HyperConnections']['bpw_mean'] if 'Gated Residual / HyperConnections' in fams else None,
             router_bpw=fams['routers']['bpw_mean'] if 'routers' in fams else None)
    log(rec)
# L0-3 vs L4-39 totals per family and spine categories
for bd in ['L0-3','L4-39']:
    fs={f:d for (b,f),d in band.items() if b==bd}
    tot=sum(d['bytes'] for d in fs.values())
    log(dict(kind='mia_band_total',band=bd,layers=4 if bd=='L0-3' else 36,bytes=tot,gib=tot/2**30,params=sum(d['params'] for d in fs.values()),
             families={f:dict(bytes=d['bytes'],gib=d['bytes']/2**30,bpw_mean=sum(d['bpws'])/len(d['bpws']),bps=sorted(d['bits'])) for f,d in fs.items()}))
# summary table row for requested categories L0-3 and global
lf.close()
