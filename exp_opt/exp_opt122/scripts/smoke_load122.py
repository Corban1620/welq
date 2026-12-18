import time, torch, gc, numpy as np
from welq.engine.qwen4_engine import Qwen4Engine, V121, BASE
t0=time.time(); e=Qwen4Engine(V121,verbose=True)
print('load',time.time()-t0,'alloc GiB',torch.cuda.memory_allocated()/2**30,'reserved',torch.cuda.memory_reserved()/2**30,'peak',torch.cuda.max_memory_allocated()/2**30,flush=True)
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
cfg=AutoConfig.from_pretrained(str(BASE),trust_remote_code=True); cfg=cfg.text_config if hasattr(cfg,'text_config') and cfg.text_config is not None else cfg
ple=Qwen4MoeTextNGramEmbedding.__new__(Qwen4MoeTextNGramEmbedding)
sd=torch.load(str(V121/'layer_01.pt'),map_location='cpu',weights_only=False)['tensors']
ple.eos_token_id=248044; ple.ngram_size=3; ple.context_len=2; ple.heads_per_ngram=8; ple.ngram_heads=16
ple.layer_multipliers=sd['ple.ple_embedding.layer_multipliers']['tensor']
ple.ngram_heads_offsets=sd['ple.ple_embedding.ngram_heads_offsets']['tensor']
ple.ngram_heads_vocab_sizes=sd['ple.ple_embedding.ngram_heads_vocab_sizes']['tensor']
prompt=[100,200,300,400,500,600,700,800]
ids=torch.tensor([prompt],dtype=torch.long)
hist=torch.cat([torch.full((1,2),248044,dtype=torch.long), ids],dim=-1)
shifted=[ple._shift_right_ignore_eos(hist,shift) for shift in range(3)]
blocks=[]
for ngram in range(2,4):
 start=(ngram-2)*8; end=start+8
 mixed=shifted[0]*ple.layer_multipliers[0]
 for position in range(1,ngram):
  mixed=torch.bitwise_xor(mixed, shifted[position]*ple.layer_multipliers[position])
 hvs=ple.ngram_heads_vocab_sizes[start:end]; hos=ple.ngram_heads_offsets[start:end]
 ngram_ids=torch.remainder(mixed.unsqueeze(-1), hvs.view(1,1,-1))+hos.view(1,1,-1)
 blocks.append(ngram_ids)
ng_ref=torch.cat(blocks,-1)[:,-ids.shape[1]:]
ok=True
for i,t in enumerate(prompt):
 got=e._ngram_ids(t); ref=ng_ref[0,i].numpy()
 if not np.array_equal(got,ref): print('NG MISMATCH',i,got.tolist(),ref.tolist()); ok=False; break
print('ngram ids all match',ok,flush=True)
e.reset_state()
for t in prompt[:4]:
 e.run_token(t,use_graph=False,sync=True)
print('eager prompt done argmax',e.get_argmax(),'logits norm',float(e.logits.norm()),flush=True)
