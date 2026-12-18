"""Verify streaming Qwen4 layer loader vs standard HF Qwen4 forward on a 4-layer tiny synthetic model."""
import sys,os,json,time,shutil,math,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import torch,numpy as np
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig, Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM
from welq.models.qwen4_stream import Qwen4StreamModel
WORK=ROOT/'exp_opt/exp_opt115'/'work'; RES=ROOT/'exp_opt/exp_opt115'/'results'
def main():
    tdir=WORK/'tiny_qwen4'; shutil.rmtree(tdir,ignore_errors=True); tdir.mkdir(parents=True)
    base_cfg=json.load(open(ROOT/'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/config.json'))
    td=dict(base_cfg['text_config'])
    td.update(dict(num_hidden_layers=4, layer_types=td['layer_types'][:4], num_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        vocab_size=256, ngram_vocab_size_base=101, heads_per_ngram=8, ple_embed_dim=2048,
        ple_layer_ids=[2], make_ngram_vocab_size_divisible_by=64, pad_token_id=0,
        bos_token_id=0, eos_token_id=0, max_position_embeddings=128, mtp_num_hidden_layers=0))
    td.pop('mtp',None)
    tcfg=Qwen4MoeTextConfig(**td)
    tcfg._attn_implementation='eager'
    torch.manual_seed(115)
    model=Qwen4MoeForCausalLM(tcfg)
    model.eval(); model=model.to('cuda:0',dtype=torch.bfloat16)
    # reference forward on sequence 13 tokens (with 1 padded row to test mask)
    ids=torch.tensor([[5,7,11,3,20,9,4,15,2,8,6,1,12],[9,8,7,6,5,4,3,2,1,20,19,18,0]],dtype=torch.long,device='cuda:0')
    am=torch.tensor([[1]*13,[1]*12+[0]],dtype=torch.long,device='cuda:0')
    t=time.time()
    with torch.inference_mode():
        ref_h=model.model(input_ids=ids,attention_mask=am,use_cache=False).last_hidden_state
        ref_logits=model.lm_head(ref_h).cpu()
    print('ref forward',ref_h.shape,ref_logits.shape,'%.2fs'%(time.time()-t),flush=True)
    # build base-layout shard(s)
    wm={}; tensors={}
    def add(k,t): tensors[k]=t.detach().cpu().contiguous(); wm[k]='model-00001-of-00001.safetensors'
    add('model.language_model.embed_tokens.weight',model.model.embed_tokens.weight)
    for k,v in model.model.hyper_connection_mixer.state_dict().items(): add('model.language_model.hyper_connection_mixer.'+k,v)
    add('lm_head.weight',model.lm_head.weight)
    ple_prefix='model.language_model.layers.1.ple.ple_embedding.ngram_embedding'
    for i,layer in enumerate(model.model.layers):
        for k,v in layer.state_dict().items():
            full=f'model.language_model.layers.{i}.'+k
            if 'ngram_embedding.weight' in full:
                W=v.detach().cpu().contiguous(); rows=W.shape[0]; rps=64
                assert rows%rps==0,(rows,rps)
                for sidx in range(rows//rps):
                    add(f'{ple_prefix}.shard_{sidx}.weight',W[sidx*rps:(sidx+1)*rps])
            else:
                add(full,v)
    # split into 2 shards to exercise index reading
    keys=sorted(tensors); half=len(keys)//2
    shards=[keys[:half],keys[half:]]
    for si,ks in enumerate(shards):
        fn=f'model-{si+1:05d}-of-{len(shards):05d}.safetensors'
        sd={k:tensors[k] for k in ks}
        save_file(sd,str(tdir/fn))
        for k in ks: wm[k]=fn
    (tdir/'model.safetensors.index.json').write_text(json.dumps(dict(metadata=dict(total_size=sum(v.numel()*v.element_size() for v in tensors.values())),weight_map=wm)))
    rootcfg=dict(base_cfg); rootcfg['text_config']=tcfg.to_dict()
    (tdir/'config.json').write_text(json.dumps(rootcfg))
    # streaming model
    t=time.time()
    sm=Qwen4StreamModel(str(tdir),device='cuda:0')
    with torch.inference_mode():
        st_h=sm.forward_hidden(ids.cpu(),attention_mask=am.cpu(),return_hidden_states=False)
    print('stream forward %.2fs'%(time.time()-t),flush=True)
    ref_h_cpu=ref_h.cpu()
    dd=(st_h.float()-ref_h_cpu.float()).abs()
    print('diff row0 max/mean',dd[0].max().item(),dd[0].mean().item(),'row1 valid',dd[1,:12].max().item(),'row1 pad',dd[1,12].max().item())
    print('diff per pos r0',dd[0].amax(-1).tolist())
    diff=dd.max().item()
    cos=float(torch.nn.functional.cosine_similarity(st_h.float().reshape(-1),ref_h_cpu.float().reshape(-1),dim=0))
    # compare logprobs target positions
    lps=sm.lm_head_logprobs(st_h,[[12],[5]],dtype=np.float32)
    ref_lp0=torch.log_softmax(ref_logits[0,11].float(),-1).numpy()
    ref_lp1=torch.log_softmax(ref_logits[1,4].float(),-1).numpy()
    ldiff=max(float(np.abs(lps[0][0]-ref_lp0).max()),float(np.abs(lps[1][0]-ref_lp1).max()))
    rec=dict(kind='stream_equiv',layers=4,seq=13,padded_batch=2,max_abs_diff=diff,cos=cos,logprob_max_abs_diff=ldiff,
             pass_diff=bool(diff<=1e-3),pass_cos=bool(cos>=0.999999),pass_lp=bool(ldiff<=1e-3))
    print(rec,flush=True)
    with open(RES/'step0_stream_equiv115.jsonl','w') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
    assert diff<=1e-3 and cos>=0.999999 and ldiff<=1e-3
if __name__=='__main__': main()
