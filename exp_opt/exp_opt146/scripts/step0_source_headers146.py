"""Range-fetch safetensors headers for all source shards + exact abliter8 ceilings."""
import os,sys,json,struct,urllib.request,collections,time
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP=ROOT/'exp_opt/exp_opt146'; WORK=EXP/'work'; RES=EXP/'results'
SRC='mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF'
AB='abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw'
def fetch_range(repo,path,start,end):
    url=f'https://huggingface.co/{repo}/resolve/main/{path}'
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=180) as r: return r.read()
def header(repo,path):
    b=fetch_range(repo,path,0,7); n=struct.unpack('<Q',b)[0]
    hs=fetch_range(repo,path,8,8+n-1)
    return json.loads(hs.decode('utf-8')), 8+n
def bucket_text(k):
    if k.startswith('model.language_model.embed_tokens'): return 'embed_tokens'
    if k.startswith('lm_head'): return 'lm_head'
    if k.startswith('model.language_model.layers.'):
        return 'text_layers'
    if k.startswith('model.language_model.'):
        return 'text_final'
    if k.startswith('model.vision_tower') or k.startswith('model.multi_modal_projector'): return 'vision'
    if k.startswith('mtp'): return 'mtp'
    return 'other'
def main():
    out={}
    # source headers
    idxs=json.load(open(WORK/'meta_src/model.safetensors.index.json'))
    shards=sorted(set(idxs['weight_map'].values()))
    src_info={}; src_summary={}
    for sh in shards:
        meta,hn=header(SRC,sh)
        src_summary[sh]={'header_bytes':hn,'n_tensors':len(meta)-('__metadata__' in meta)}
        for k,v in meta.items():
            if k=='__metadata__': continue
            src_info[k]={'shard':sh,'dtype':v['dtype'],'shape':v['shape'],'nbytes':int(v['data_offsets'][1])-int(v['data_offsets'][0])}
        print('src header',sh,hn,len(meta)-1,flush=True)
    json.dump({'summary':src_summary,'tensors':src_info},open(WORK/'meta_src/headers_info.json','w'))
    # abliter8 tensor_storage exact ceilings
    q=json.load(open(WORK/'ab_root/quantization_config.json'))
    ts=q['tensor_storage']
    sums=collections.Counter(); counts=collections.Counter()
    for mod,v in ts.items():
        nb=sum(int(t.get('n_bytes',0)) for t in (v.get('stored_tensors') or {}).values())
        b=bucket_text(mod)
        sums[b]+=nb; counts[b]+=1
    # ab exact header bytes too (excluding mtp overlay / include all tensors in index? use tensor_storage as authoritative stored bytes)
    ceilings=dict(embed_tokens=sums['embed_tokens'], lm_head=sums['lm_head'],
                  text_layers=sums['text_layers']+sums['text_final'],
                  text_final=sums['text_final'], vision=sums['vision'], mtp=sums['mtp'], other=sums['other'])
    ceilings['text_total_excl_vision_mtp']=ceilings['embed_tokens']+ceilings['lm_head']+ceilings['text_layers']
    ceilings['text_total_excl_embed']=ceilings['lm_head']+ceilings['text_layers']
    ceilings['total_tensor_bytes']=sum(ceilings[k] for k in ('embed_tokens','lm_head','text_layers','text_final','vision','mtp','other'))
    print(json.dumps(ceilings,indent=2))
    rec={'kind':'step0_ceilings146','abliter8_repo':AB,'source_repo':SRC,
         'source_headers':src_summary,'source_tensor_count':len(src_info),
         'source_total_tensor_bytes':sum(v['nbytes'] for v in src_info.values()),
         'source_dtypes':dict(collections.Counter(v['dtype'] for v in src_info.values())),
         'ceilings':ceilings,'counts':dict(counts)}
    # parse layer specs count
    sys.path.insert(0,str(WORK/'src_root'))
    # avoid importing configuration (transformers maybe installed? parse pattern manually)
    pat=json.load(open(WORK/'meta_src/config.json'))['text_config']['hybrid_layer_pattern']
    specs=[]; 
    for i,ch in enumerate(pat):
        if ch in 'M*': specs.append({'layer':len(specs),'mixer':'gdp' if ch=='M' else 'sparse_mqa','ffn':'none'})
        elif ch in '-E':
            specs[-1]['ffn']='dense' if ch=='-' else 'moe'
    rec['layer_pattern']=pat; rec['layer_specs']=specs
    rec['n_layers']=len(specs); rec['n_gdp']=sum(s['mixer']=='gdp' for s in specs)
    rec['n_dsa']=sum(s['mixer']=='sparse_mqa' for s in specs)
    rec['n_moe']=sum(s['ffn']=='moe' for s in specs); rec['n_dense']=sum(s['ffn']=='dense' for s in specs)
    print('layers',rec['n_layers'],'gdp',rec['n_gdp'],'dsa',rec['n_dsa'],'moe',rec['n_moe'],'dense',rec['n_dense'])
    with open(RES/'step0_meta146.jsonl','w') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
if __name__=='__main__': main()
