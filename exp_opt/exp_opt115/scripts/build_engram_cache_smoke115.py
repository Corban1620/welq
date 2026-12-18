"""Extract compact Engram rows for qwen4_smoke_inputs.json using exact padded eval batches."""
import sys, json, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import numpy as np, torch
from safetensors import safe_open
from welq.models.qwen4_stream import Qwen4StreamModel
EXP=ROOT/'exp_opt/exp_opt115'; WORK=EXP/'work'; RES=EXP/'results'
BASE=next((ROOT/'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
t0=time.time(); outdir=WORK/'engram_compact_smoke115'; outdir.mkdir(parents=True,exist_ok=True)
inp=json.load(open(WORK/'qwen4_smoke_inputs.json'))['items']
# reproduce score_qwen4_stream batching/sorting exactly
enc_sorted=sorted(inp,key=lambda it:(len(it['ids']),it['id']))
batches=[]; cur=[]; max_pad=16000; max_b=8
for it in enc_sorted:
 cand=cur+[it]; tmax=max(len(x['ids']) for x in cand)
 if cur and (tmax*len(cand)>max_pad or len(cand)>max_b):
  batches.append(cur); cur=[it]
 else: cur=cand
if cur: batches.append(cur)
model=Qwen4StreamModel(str(BASE),device='cuda:0',dtype=torch.bfloat16,max_layers=4)
layer=model._make_layer(1); ple=layer.ple.ple_embedding; dev=model.device
eos=int(model.config.eos_token_id); eos=eos[0] if isinstance(eos,list) else eos
all_ids=[]
with torch.no_grad():
 for batch in batches:
  Tmax=max(len(it['ids']) for it in batch)
  ids_full=torch.full((len(batch),Tmax),eos,dtype=torch.long,device=dev)
  for bi,it in enumerate(batch):
   L=len(it['ids']); ids_full[bi,:L]=torch.tensor(it['ids'],dtype=torch.long,device=dev)
  history=torch.cat([ids_full.new_full((ids_full.shape[0],ple.context_len),eos),ids_full],dim=-1)
  shifted=[ple._shift_right_ignore_eos(history,s) for s in range(ple.ngram_size)]
  blocks=[]
  for ngram in range(2,ple.ngram_size+1):
   st=(ngram-2)*ple.heads_per_ngram; en=st+ple.heads_per_ngram
   mixed=shifted[0]*ple.layer_multipliers[0]
   for pos in range(1,ngram): mixed=torch.bitwise_xor(mixed,shifted[pos]*ple.layer_multipliers[pos])
   hvs=ple.ngram_heads_vocab_sizes[st:en]; hos=ple.ngram_heads_offsets[st:en]
   blocks.append(torch.remainder(mixed.unsqueeze(-1),hvs.view(1,1,-1))+hos.view(1,1,-1))
  ngram_ids=torch.cat(blocks,dim=-1)[:,-Tmax:]
  all_ids.append(ngram_ids.long().cpu().numpy().reshape(-1))
ng=np.concatenate(all_ids,axis=0); print('ngram ids',ng.shape,flush=True)
del layer,ple,model; torch.cuda.empty_cache()
rows_total=128*1250028; uniq=np.unique(ng); n=len(uniq)
print('unique',n,'t',round(time.time()-t0,1),flush=True)
lut=np.full((rows_total,),-1,dtype=np.int32); lut[uniq]=np.arange(n,dtype=np.int32); np.save(str(outdir/'lut.npy'),lut); del lut,ng
idx=json.load(open(BASE/'model.safetensors.index.json')); wm=idx['weight_map']; R=1250028
prefix='model.language_model.layers.1.ple.ple_embedding.ngram_embedding'; table=np.empty((n,128),dtype=np.uint16)
for sh in range(128):
 lo=sh*R; hi=(sh+1)*R; a=np.searchsorted(uniq,lo,'left'); b=np.searchsorted(uniq,hi,'left')
 if a==b: continue
 key=f'{prefix}.shard_{sh}.weight'
 with safe_open(str(BASE/wm[key]),framework='pt',device='cpu') as fh: arr=fh.get_tensor(key).view(torch.uint16).numpy()
 table[a:b]=arr[uniq[a:b]-lo]; del arr
np.save(str(outdir/'table.npy'),table)
meta=dict(kind='engram_compact_smoke',n_batches=len(batches),n_unique_rows=int(n),rows_total=int(rows_total),table_bytes=int(table.nbytes),wall_s=round(time.time()-t0,1))
(outdir/'meta.json').write_text(json.dumps(meta,indent=1)); print(meta)
