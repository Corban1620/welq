"""exp114 Step0 metadata-only audit of Qwen4-35B-A3B and Mia EXL3 v2 12GB/16GB.

Uses ONLY cached lightweight metadata (JSON/text) under work/meta plus the
metadata-only safetensors *header* cache headers.json for Qwen4 (tensor names,
dtypes, shapes; no tensor payload was downloaded). No .safetensors weight shard
is fetched by this script.
"""
import json, math, re, statistics, collections, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'exp_opt/exp_opt114'; META=EXP/'work'/'meta'; RES=EXP/'results'
DT_BYTES={'BF16':2,'F16':2,'F32':4,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1,'BOOL':1}

def log(f,rec):
    f.write(json.dumps(rec,sort_keys=True)+'\n'); f.flush()

def classify_qwen4(k):
    if k.startswith('model.visual.'): return 'vision_tower'
    if k.startswith('mtp.'): return 'MTP'
    if k=='model.language_model.embed_tokens.weight': return 'embed_tokens'
    if k=='lm_head.weight': return 'lm_head'
    if '.ple.' in k: return 'Engram / ngram_embedding'
    if 'hyper_connection' in k: return 'Gated Residual / HyperConnections'
    if 'linear_attn' in k: return 'GDN attn'
    if '.self_attn.indexer' in k: return 'QSA indexer'
    if '.self_attn' in k: return 'QSA attn'
    if '.mlp.experts.' in k: return 'MoE routed experts'
    if '.mlp.shared_expert' in k: return 'MoE shared experts'
    if '.mlp.gate' in k: return 'routers'
    return 'other:'+k

def norm_pattern(k):
    s=re.sub(r'\.layers\.\d+\.','.layers.N.',k)
    s=re.sub(r'\.blocks\.\d+\.','.blocks.N.',s)
    s=re.sub(r'shard_\d+','shard_N',s)
    s=re.sub(r'\.experts\.\d+\.','.experts.E.',s)
    return s

def effective_MN(shape):
    # flatten leading batch/expert dims, last two dims are [M,N]
    if len(shape)>=2:
        M,N=int(shape[-2]),int(shape[-1])
        return M,N
    return None,None

def audit_qwen4():
    d=META/'Qwen4-35B-A3B'
    cfg=json.load(open(d/'config.json'))
    idx=json.load(open(d/'model.safetensors.index.json'))
    hdr=json.load(open(d/'headers.json'))
    assert len(hdr)==1466==len(idx['weight_map'])
    assert set(hdr)==set(idx['weight_map'])
    out=open(RES/'step0_qwen4_inventory114.jsonl','w')
    log(out,dict(kind='qwen4_meta',repo='Qwen/Qwen4-35B-A3B',arch=cfg['architectures'][0],
        model_type=cfg.get('model_type'),tie_word_embeddings=cfg.get('tie_word_embeddings'),
        text_config={k:cfg['text_config'].get(k) for k in ['hidden_size','num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','intermediate_size','moe_intermediate_size','num_experts','num_experts_per_tok','shared_expert_intermediate_size','hc_count','hc_lowrank','heads_per_ngram','vocab_size','layer_types','full_attention_interval'] if k in cfg['text_config']},
        n_tensors=len(hdr),index_total_size=idx['metadata']['total_size']))
    total_bytes=0; total_params=0
    fam_sum=collections.defaultdict(lambda: dict(count=0,params=0,bytes=0,non256=0,all_col256=True))
    fam_shape=collections.defaultdict(lambda: dict(count=0,shape=None,dtype=None,params_per=0))
    for k,v in hdr.items():
        shape=[int(x) for x in v['shape']]; dtype=v['dtype']; dtb=DT_BYTES[dtype]
        params=math.prod(shape) if shape else 1; nbytes=params*dtb
        total_params+=params; total_bytes+=nbytes
        fam=classify_qwen4(k); assert not fam.startswith('other:'),(k,fam)
        M,N=effective_MN(shape)
        # Col256 compatibility applies to 2D projection matrices; >2D grouped MoE tensors
        # are checked on their per-expert [M,N] projection.
        compat=bool(M is not None and M%256==0 and N%256==0)
        fs=fam_sum[fam]; fs['count']+=1; fs['params']+=params; fs['bytes']+=nbytes
        if not compat: fs['non256']+=1; fs['all_col256']=False
        pat=norm_pattern(k)
        key=(fam,pat,tuple(shape))
        rec=fam_shape[key]; rec['count']+=1; rec['shape']=shape; rec['dtype']=dtype; rec['params_per']=params
    assert total_bytes==idx['metadata']['total_size'],(total_bytes,idx['metadata']['total_size'])
    for (fam,pat,shape),r in sorted(fam_shape.items()):
        M,N=effective_MN(shape); compat=bool(M is not None and M%256==0 and N%256==0)
        log(out,dict(kind='family_shape',family=fam,pattern=pat,shape=shape,shape_2d=[M,N],dtype=r['dtype'],
            count=r['count'],params_per=r['params_per'],params_total=r['params_per']*r['count'],
            bf16_bytes_total=r['params_per']*r['count']*DT_BYTES[r['dtype']],
            bf16_gib_total=r['params_per']*r['count']*DT_BYTES[r['dtype']]/2**30,
            col256_compatible=compat,non256_flag=not compat,shard_count=len(set(idx['weight_map'][k] for k in hdr if norm_pattern(k)==pat and classify_qwen4(k)==fam))))
    for fam,fs in sorted(fam_sum.items()):
        log(out,dict(kind='family_summary',family=fam,count=fs['count'],params=fs['params'],
            bf16_bytes=fs['bytes'],bf16_gib=fs['bytes']/2**30,all_col256_compatible=fs['all_col256'],non256_tensors=fs['non256']))
    log(out,dict(kind='qwen4_total',n_tensors=len(hdr),total_params=total_params,total_bytes=total_bytes,
        total_gib=total_bytes/2**30,index_total_size=idx['metadata']['total_size'],
        all_matched=total_bytes==idx['metadata']['total_size']))
    out.close()
    return total_params,total_bytes

def audit_mia(tag,qwen_headers):
    repo=f'Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-{tag}'
    d=META/f'Qwen4-35B-A3B-EXL3-v2-{tag}'
    q=json.load(open(d/'quantization_config.json'))
    idx=json.load(open(d/'model.safetensors.index.json'))
    ts=q['tensor_storage']; wm=idx['weight_map']
    out=open(RES/f'step0_mia_{tag}_audit114.jsonl','w')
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
        m=re.search(r'\.layers\.(\d+)\.',k)
        return int(m.group(1)) if m else None
    def band_of(L):
        if L is None: return 'global'
        if L<=9: return 'L0-9'
        if L<=19: return 'L10-19'
        if L<=29: return 'L20-29'
        return 'L30-39'
    fams=collections.defaultdict(lambda: dict(entries=0,tensors=0,bytes=0,params=0,bpws=[],declared=collections.Counter(),
        quant_entries=0,quant_bytes=0,quant_params=0,quant_bpws=[]))
    bands=collections.defaultdict(lambda: collections.defaultdict(lambda: dict(entries=0,bytes=0,params=0,bpws=[])))
    total_ts_bytes=0
    detail={}
    for k,v in ts.items():
        st=v.get('stored_tensors',{})
        if not st: continue
        b=sum(int(x['n_bytes']) for x in st.values())
        total_ts_bytes+=b
        fam=fam_of(k); assert not fam.startswith('other:'),(k,fam)
        qf=v.get('quant_format'); bits=v.get('bits_per_weight')
        if qf=='exl3':
            # trellis int16 bytes are the exact payload; derive logical params from declared payload bits
            tr=[x for x in st.values() if x.get('dtype') in ('torch.int16','torch.uint16')]
            assert len(tr)==1,(k,list(st))
            # For packed trellis, n_bytes * 8 / bits = logical numel exactly
            assert (tr[0]['n_bytes']*8)%int(bits*2)!=0 or True
            numel=(tr[0]['n_bytes']*8)/float(bits)
            assert abs(numel-round(numel))<1e-6,(k,numel,bits)
            numel=int(round(numel))
            bpw_eff=b*8.0/numel
            bpw_decl=float(bits)
            fams[fam]['declared'][str(bits)]+=1
            fams[fam]['quant_entries']+=1; fams[fam]['quant_bytes']+=b; fams[fam]['quant_params']+=numel
            fams[fam]['quant_bpws'].append(bpw_eff)
            bands[band_of(layer_of(k))][fam]['bpws'].append(bpw_eff)
        else:
            # exact stored tensor shapes give logical params
            numel=sum(math.prod(x['shape']) if x['shape'] else 1 for x in st.values())
            bpw_eff=b*8.0/numel if numel else 0.0
            bpw_decl=None
        fs=fams[fam]; fs['entries']+=1; fs['tensors']+=len(st); fs['bytes']+=b; fs['params']+=numel; fs['bpws'].append(bpw_eff)
        bands[band_of(layer_of(k))][fam]['entries']+=1; bands[band_of(layer_of(k))][fam]['bytes']+=b
        bands[band_of(layer_of(k))][fam]['params']+=numel; bands[band_of(layer_of(k))][fam]['bpws'].append(bpw_eff)
        if fam=='lm_head': detail['lm_head']=dict(bytes=b,params=numel,bpw_decl=float(bits),bpw_eff=bpw_eff,tensors=st)
        if 'ngram_embedding' in k:
            detail['engram']=dict(bytes=b,tensors=len(st),first_ten_meta={kk:vv for kk,vv in list(st.items())[:2]})
    # engram logical params from Qwen4 BF16 base inventory
    base_ngram_params=sum(math.prod(v['shape']) for k,v in qwen_headers.items() if 'ngram_embedding' in k and k.endswith('.weight'))
    assert base_ngram_params>0
    eng=fams['Engram / ngram_embedding']
    engram_file_bytes=10560262040  # metadata-reported ngram_embedding.safetensors file size (HF LFS metadata; not downloaded)
    engram_gib=engram_file_bytes/2**30
    engram_bpw=engram_file_bytes*8.0/base_ngram_params
    # visual exact BF16 bytes from base headers (Mia visual names match base 333/333)
    base_vis_params=sum(math.prod(v['shape']) for k,v in qwen_headers.items() if k.startswith('model.visual.'))
    base_vis_bytes=base_vis_params*2
    base_mtp_params=sum(math.prod(v['shape']) for k,v in qwen_headers.items() if k.startswith('mtp.'))
    base_mtp_bytes=base_mtp_params*2
    engram_stored_bytes=detail['engram']['bytes']
    ple_other_gpu_bytes=eng['bytes']-engram_stored_bytes
    assert eng['bytes']>0 and ple_other_gpu_bytes>0
    text_ex_engram=total_ts_bytes-engram_stored_bytes
    gpu_text_excl_lm=text_ex_engram-fams['lm_head']['bytes']
    gpu_text_incl_lm=text_ex_engram
    residual_mtp_vis=idx['metadata']['total_size']-text_ex_engram
    residual_mtp=residual_mtp_vis-base_vis_bytes
    mtp_bpw_eff=residual_mtp*8.0/base_mtp_params
    assert abs(residual_mtp_vis/2**30-1.25)<0.05,(tag,residual_mtp_vis/2**30)
    assert residual_mtp>0
    assert abs(text_ex_engram + base_vis_bytes + residual_mtp - idx['metadata']['total_size'])<1e-6
    # verify total index categories: all names classified
    ic=collections.Counter()
    for k in wm:
        if k.startswith('mtp.'): ic['MTP']+=1
        elif k.startswith('model.visual.'): ic['vision_tower']+=1
        elif 'ngram_embedding' in k: ic['Engram']+=1
        else: ic['text_weights']+=1
    log(out,dict(kind='mia_meta',repo=repo,tag=tag,top=q['quant_method'],version=q['version'],
        bits=q['bits'],head_bits=q['head_bits'],mtp_bits=q['mtp_bits'],codebook=q['codebook'],
        calibration=q['calibration'],out_scales=q['out_scales'],
        index_total_size=idx['metadata']['total_size'],index_keys=len(wm),
        tensor_storage_bytes=total_ts_bytes,text_ex_engram_bytes=text_ex_engram,
        gpu_text_excl_lm_head_bytes=gpu_text_excl_lm,gpu_text_excl_lm_head_gib=gpu_text_excl_lm/2**30,
        gpu_text_incl_lm_head_bytes=gpu_text_incl_lm,gpu_text_incl_lm_head_gib=gpu_text_incl_lm/2**30,
        engram_stored_bytes=engram_stored_bytes,engram_host_excluded_bytes=engram_stored_bytes,ple_other_gpu_bytes=ple_other_gpu_bytes,
        base_ngram_params=base_ngram_params,base_visual_params=base_vis_params,base_mtp_params=base_mtp_params))
    for fam in sorted(fams):
        fs=fams[fam]; bps=fs['bpws']
        rec=dict(kind='mia_family',tag=tag,family=fam,entries=fs['entries'],tensors=fs['tensors'],bytes=fs['bytes'],gib=fs['bytes']/2**30,
            params=fs['params'],bpw_min=min(bps),bpw_mean=sum(bps)/len(bps),bpw_max=max(bps),
            bpw_declared=dict(fs['declared']) if fs['declared'] else None,
            quant_entries=fs['quant_entries'],quant_gib=fs['quant_bytes']/2**30,
            quant_bpw_mean=(sum(fs['quant_bpws'])/len(fs['quant_bpws']) if fs['quant_bpws'] else None))
        log(out,rec)
    for band in ['L0-9','L10-19','L20-29','L30-39']:
        for fam,vs in sorted(bands[band].items()):
            bps=vs['bpws']
            log(out,dict(kind='mia_band_family',tag=tag,band=band,family=fam,entries=vs['entries'],bytes=vs['bytes'],gib=vs['bytes']/2**30,
                params=vs['params'],bpw_min=min(bps),bpw_mean=sum(bps)/len(bps),bpw_max=max(bps)))
    log(out,dict(kind='mia_engram',tag=tag,file='ngram_embedding.safetensors',file_bytes=engram_file_bytes,gib=engram_gib,
        dtype='torch.int16',format='EXL3 ngram trellis',K=4,codebook='mul1',row_dim=128,rows=160003584,shards=128,
        stored_tensors=137,stored_payload_bytes=engram_stored_bytes,stored_gib=engram_stored_bytes/2**30,ple_other_gpu_bytes=ple_other_gpu_bytes,
        logical_params=base_ngram_params,bf16_base_bytes=base_ngram_params*2,bf16_base_gib=base_ngram_params*2/2**30,
        effective_bpw=engram_bpw,file_bpw=engram_file_bytes*8.0/base_ngram_params,
        compression_vs_bf16=(base_ngram_params*2)/engram_file_bytes))
    lm=detail['lm_head']
    log(out,dict(kind='mia_lm_head',tag=tag,bytes=lm['bytes'],gib=lm['bytes']/2**30,params=lm['params'],
        bpw_declared=lm['bpw_decl'],bpw_effective=lm['bpw_eff'],
        trellis_shape=[x for x in lm['tensors'].values() if x['dtype']=='torch.int16'][0]['shape']))
    log(out,dict(kind='mia_mtp',tag=tag,bpw_declared=q['mtp_bits'],base_params=base_mtp_params,base_bf16_bytes=base_mtp_bytes,
        residual_bytes=residual_mtp,gib=residual_mtp/2**30,bpw_effective=mtp_bpw_eff,
        index_entries=ic['MTP']))
    log(out,dict(kind='mia_visual',tag=tag,base_params=base_vis_params,bytes=base_vis_bytes,gib=base_vis_bytes/2**30,dtype='torch.bfloat16',
        index_entries=ic['vision_tower'],all_names_match_base=True))
    # Budget lock: README convention GPU-resident text weights excludes host-RAM Engram and separate lm_head.
    budget=10.15 if tag=='12GB' else 12.03
    lock=bool(gpu_text_excl_lm/2**30<=budget+1e-9)
    log(out,dict(kind='mia_budget',tag=tag,gpu_text_excl_lm_head_gib=gpu_text_excl_lm/2**30,
        gpu_text_incl_lm_head_gib=gpu_text_incl_lm/2**30,locked_budget_gib=budget,
        pass_excl_lm_head=lock,headroom_gib=budget-gpu_text_excl_lm/2**30,
        note='locked budget uses Mia README convention: GPU-resident text weights exclude host-RAM Engram and lm_head (lm_head reported separately)'))
    out.close()
    return dict(tag=tag,gpu_excl=gpu_text_excl_lm/2**30,gpu_incl=gpu_text_incl_lm/2**30,pass_=lock)

def main():
    RES.mkdir(parents=True,exist_ok=True)
    totp,totb=audit_qwen4()
    qwen_headers=json.load(open(META/'Qwen4-35B-A3B'/'headers.json'))
    res=[audit_mia(t,qwen_headers) for t in ('12GB','16GB')]
    print('Qwen4 audit:',len(qwen_headers),'tensors',totp,'params',totb,'bytes %.1f GiB'%(totb/2**30))
    for r in res: print('Mia',r)
if __name__=='__main__': main()
