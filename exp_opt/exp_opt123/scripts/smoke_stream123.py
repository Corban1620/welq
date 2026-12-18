"""exp123 quick single-batch smoke test of stream123 capture/spine/packed forward."""
from __future__ import annotations
import sys, json, time, math, gc, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
          ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts']:
    if str(p) not in sys.path: sys.path.insert(0, str(p))
import numpy as np, torch
from stream123 import (build_batches, MemStream, init_streams_from_embeddings, load_hidden_gpu,
                       make_bf16_layer, forward_packed_stream, capture_stream_pass,
                       quantize_spine_layer, CalLongNgramBF16, CalLongNgramNF4, BASE)
from packed118 import layer_key_sets, load_base_keys, tensor_nbytes
from qwen4_stream117 import Qwen4StreamModel
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut

@torch.no_grad()
def main():
    dev='cuda:0'; t0=time.time()
    batches_all=build_batches(); b=batches_all[0]
    print('ONE BATCH', b['B'], b['Tmax'], b['n_valid'], b['n_tokens'], flush=True)
    base=Qwen4StreamModel(str(BASE),device=dev,dtype=torch.bfloat16,max_layers=1)
    config,rotary=base.config,base.rotary_emb
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    ngram_nf=CalLongNgramNF4(device=dev)
    # v118 L0 packed forward on single batch + compare vs BF16 L0 on original hidden
    ms=MemStream(); init_streams_from_embeddings([b],disk_stream=None,mem_stream=ms,device=dev)
    ms_t=MemStream(); ms_t.chunks={k:(v[0],v[1]) for k,v in ms.chunks.items()}
    lay=make_bf16_layer(base,0,None)
    x=load_hidden_gpu(ms,0,dev).reshape(b['B'],b['Tmax'],8192)
    from stream123 import prep_batch
    inp=prep_batch(b,config,rotary,dev)
    ref=lay(x,position_embeddings=inp['pos'],attention_mask=inp['comp'],conv_mask=inp['conv'],
            cache=None,ple_input_ids=inp['ple_ids']).to(torch.bfloat16)
    ms_t.store(0,ref)
    del x,ref,inp,lay; gc.collect(); torch.cuda.empty_cache()
    ld=torch.load(str(ROOT/'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118/layer_00.pt'),map_location='cpu',weights_only=False)
    fwd=forward_packed_stream(ld,ms,[b],config,rotary,wm,ngram_module=None,device=dev,
                              compare_stream=ms_t,label='smoke v118 L0',log_every=0)
    print('FWD v118 L0 on 1 batch', fwd, flush=True)
    assert fwd['sqnr_db'] is not None and math.isfinite(fwd['sqnr_db'])
    # BF16 capture on single batch: dense/H capture shapes and masks
    ms2=MemStream(); init_streams_from_embeddings([b],disk_stream=None,mem_stream=ms2,device=dev)
    lay2=make_bf16_layer(base,0,None)
    cap,tc=capture_stream_pass(lay2,ms2,[b],config,rotary,'GDN',output_stream=None,update=False,label='smoke cap',log_every=0)
    dm=cap.dense_means(b['n_valid']); cnt=cap.counts()
    print('CAP dense keys', sorted(dm.keys()), {k:tuple(v.shape) for k,v in dm.items()}, 'counts_sum',int(cnt.sum()),'nonzero',int((cnt>0).sum()), flush=True)
    assert set(dm)=={'gdn_in','gdn_out','shared_down','layer_in'}
    assert int(cnt.sum())==8*b['n_valid']
    Hgu,Hdn,Hin,cnt2=cap.expert_means_gpu(b['n_valid'])
    cap.free_sums(); del cap,lay2; gc.collect(); torch.cuda.empty_cache()
    # spine quant one matrix (linear_attn.in_proj_qkv) using captured gdn_in
    ks=layer_key_sets(0,wm)
    base_all=load_base_keys(0,ks['welq'][:1]+ks['int8'][:1])
    # construct minimal keys dict
    k1={'welq':[k for k in ks['welq'] if k=='linear_attn.in_proj_qkv.weight'],'int8':ks['int8'][:1],'raw':[]}
    base1=load_base_keys(0,k1['welq']+k1['int8'])
    codec4=Col256Codec(4.0,None,rate_n_lut(4.0))
    sp,rms,core,recs=quantize_spine_layer(0,'GDN',k1,dm,base1,codec4,(0.35,0.06))
    print('SPINE keys', list(sp.keys()), 'rms', rms[:2], 'core', core, flush=True)
    for rel,e in sp.items():
        print(rel, e['kind'], {k:(tuple(v.shape) if torch.is_tensor(v) else v) for k,v in e.items() if k in ('packed','su','sv','Delta','q','scale','M','N','k','L')}, flush=True)
    print('SMOKE123 DONE wall_s',round(time.time()-t0,1), flush=True)

if __name__=='__main__': main()
