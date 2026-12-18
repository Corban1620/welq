"""exp125 Step0.3 fast L25 J_proxy eval: caches fixed v123 prefix hidden through
layers 0..24 for smoke and Agentic splits once, then swaps each L25 candidate and
runs fixed v123 suffix layers 26..39 + mixer/scoring exactly like eval_l25_124."""
import sys, os, json, time, math, gc, argparse, hashlib
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt117/scripts', ROOT/'exp_opt/exp_opt118/scripts',
           ROOT/'exp_opt/exp_opt119/scripts', ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0,str(_p))
import numpy as np, torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual
from qwen4_stream117 import Qwen4StreamModel
from qwen4_packed118 import load_fixed_text, decode_lm_head_int6
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DEFAULT_MANIFEST
from packed118 import BASE
from forensic119_lib import (decode_layer_state_lowmem, make_layer_from_sd, score_hidden_rows,
                             merge_metrics, TC_FULL, IN_FULL)
from common125 import WORK, RES, V123, DEV
from decode_v2_125 import decode_layer_state_v2

IN_SMOKE = ROOT/'exp_opt/exp_opt115/work/qwen4_smoke_inputs.json'
TC_SMOKE = ROOT/'exp_opt/exp_opt115/work/tcache_qwen4_smoke'
CE_FULL_NF4 = Path('/dev/shm/engram_compact_full_nf4')
CE_FULL_BF16 = Path('/dev/shm/engram_compact_full_bf16')
CE_SMOKE_NF4 = ROOT/'exp_opt/exp_opt116/work/welq_engram_nf4_smoke'
CE_SMOKE_BF16 = ROOT/'exp_opt/exp_opt115/work/engram_compact_smoke115'

def build_batches(encoded,max_padded=16000,max_batch=8):
    enc_sorted=sorted(encoded,key=lambda it:(len(it['ids']),it['conv']['id']))
    batches=[]; cur=[]
    for it in enc_sorted:
        cand=cur+[it]; tmax=max(len(x['ids']) for x in cand)
        if cur and (tmax*len(cand)>max_padded or len(cand)>max_batch):
            batches.append(cur); cur=[it]
        else: cur=cand
    if cur: batches.append(cur)
    return batches

@torch.no_grad()
def prepare_batches(config,rotary,batches,eos,dev=DEV):
    arr=np.memmap(str(ROOT/'exp_opt/exp_opt118/work_repo/embed_tokens.bin'),dtype=np.uint16,mode='r',shape=(248320,2048))
    binfo=[]; hidden=[]
    for batch in batches:
        B=len(batch); Tmax=max(len(it['ids']) for it in batch)
        ids=torch.full((B,Tmax),eos,dtype=torch.long); am=torch.zeros((B,Tmax),dtype=torch.long)
        for bi,it in enumerate(batch):
            L=len(it['ids']); ids[bi,:L]=torch.tensor(it['ids'],dtype=torch.long); am[bi,:L]=1
        emb_np=np.asarray(arr[ids.numpy()]).copy()
        emb=torch.from_numpy(emb_np).view(torch.bfloat16).to(dev)
        h=emb.cpu().repeat(1,1,config.hc_count).contiguous().to(torch.bfloat16)
        hidden.append(h)
        ids_dev=ids.to(dev); am_dev=am.to(dev)
        conv_mask=create_recurrent_attention_mask(config=config,inputs_embeds=emb,attention_mask=am_dev,cache=None)
        ple_input_ids=(torch.where(conv_mask.bool(),ids_dev,torch.full_like(ids_dev,eos)) if conv_mask is not None else ids_dev)
        comp_mask=create_compression_mask(config=config,inputs_embeds=emb,attention_mask=am_dev,cache=None)
        pos=rotary(emb,torch.arange(Tmax,device=dev).view(1,1,-1).expand(4,B,-1)[1:])
        binfo.append(dict(batch=batch,ids=ids_dev,ple_input_ids=ple_input_ids,conv_mask=conv_mask,comp_mask=comp_mask,pos=pos))
        del emb,emb_np
    del arr
    return binfo,hidden

from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask

@torch.no_grad()
def run_layer_batches(layer,binfo,hidden):
    out_hidden=[]
    for bi,info in enumerate(binfo):
        h=hidden[bi].to(DEV)
        out=layer(h,position_embeddings=info['pos'],attention_mask=info['comp_mask'],conv_mask=info['conv_mask'],
                  cache=None,ple_input_ids=info['ple_input_ids'])
        out_hidden.append(out.to(torch.bfloat16).cpu())
        del h,out
    return out_hidden

@torch.no_grad()
def eval_split(config,rotary,wm,split,tag,cand_layer,split_info,Wlm):
    t0=time.time()
    hidden=list(split_info['hidden25'])
    h26=run_layer_batches(cand_layer,split_info['binfo'],hidden)
    del hidden
    for L in range(26,40):
        ld=torch.load(str(V123/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
        sd=decode_layer_state_lowmem(ld,device=DEV,exp_bs=8); del ld
        lay,_=make_layer_from_sd(config,L,sd,None,wm,device=DEV); del sd; gc.collect(); torch.cuda.empty_cache()
        h26=run_layer_batches(lay,split_info['binfo'],h26)
        del lay; gc.collect(); torch.cuda.empty_cache()
        if L%8==7: print('  ',tag,split,'layer',L,'%.0fs'%(time.time()-t0),flush=True)
    fixed=load_fixed_text(V123,device=DEV)
    with torch.device('meta'):
        mixer=Qwen4MoeTextGatedResidual(config,use_combine=False)
    missing,unexpected=mixer.load_state_dict({k:v for k,v in fixed.items()},strict=False,assign=True)
    assert not unexpected and not missing,(missing,unexpected)
    del fixed
    per_conv=[]
    for bi,info in enumerate(split_info['binfo']):
        h=h26[bi].to(DEV)
        with torch.no_grad(): out=mixer(h)
        mixed=out.to(torch.bfloat16).cpu(); del h,out
        for bj,it in enumerate(info['batch']):
            cid=it['conv']['id']
            res=score_hidden_rows(mixed[bj],it['tpos'],it['ids'],Wlm,Path(split_info['tc_dir'])/f'{cid}.npy',device=DEV)
            per_conv.append(dict(id=cid,domain=it['conv']['domain'],**res))
        del mixed
    pd,ov=merge_metrics(per_conv)
    del mixer,h26,per_conv; gc.collect(); torch.cuda.empty_cache()
    return pd,ov,round(time.time()-t0,1)

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--tags',required=True,help='comma list e.g. F1_P2,F2_P2')
    ap.add_argument('--out',default=str(RES/'step0_l25_eval125.jsonl'))
    args=ap.parse_args()
    tags=[x.strip() for x in args.tags.split(',') if x.strip()]
    out_path=Path(args.out)
    done=set()
    if out_path.exists():
        for line in open(out_path):
            if not line.strip(): continue
            rr=json.loads(line)
            if rr.get('kind')=='l25_eval125':
                done.add((rr['label'],rr['split']))
        print('RESUME eval125 done',sorted(done),flush=True)
    dev=DEV
    m,convs,df=load_manifest(str(DEFAULT_MANIFEST),None)
    model=Qwen4StreamModel(str(BASE),device=dev,dtype=torch.bfloat16,max_layers=1)
    config,rotary=model.config,model.rotary_emb
    eos=int(getattr(config,'eos_token_id',248044)); eos=eos[0] if isinstance(eos,(list,tuple)) else eos
    wm=json.load(open(BASE/'model.safetensors.index.json'))['weight_map']
    # preload both split prefix hidden caches (fixed v123 layers0..24)
    splits={}
    for split in ('smoke','agentic'):
        if split=='smoke':
            sel=select_convs(m,convs,smoke=True); in_cache=IN_SMOKE; tc=TC_SMOKE
            import forensic119_lib as F119
            F119.CE_NF4=CE_SMOKE_NF4; F119.CE_BF16=CE_SMOKE_BF16
        else:
            sel=[c for c in convs if c['domain']=='Agentic Coding']
            in_cache=IN_FULL; tc=TC_FULL
            import forensic119_lib as F119
            F119.CE_NF4=CE_FULL_NF4; F119.CE_BF16=CE_FULL_BF16
        raw,encoded=load_input_cache(str(in_cache),sel)
        batches=build_batches(encoded,16000,8)
        binfo,hidden=prepare_batches(config,rotary,batches,eos,dev=dev)
        cache_path=WORK/f'l25_prefix_{split}_hidden.pt'
        # prefix cache depends on fixed v123 and split inputs; recompute if missing
        if cache_path.exists():
            t=time.time(); cp=torch.load(str(cache_path),map_location='cpu',weights_only=False)
            hidden=cp['hidden']; print('loaded prefix',split,'%.1fs'%(time.time()-t),flush=True)
        else:
            t=time.time()
            for L in range(25):
                ld=torch.load(str(V123/f'layer_{L:02d}.pt'),map_location='cpu',weights_only=False)
                sd=decode_layer_state_lowmem(ld,device=dev,exp_bs=8); del ld
                lay,_=make_layer_from_sd(config,L,sd,None,wm,device=dev); del sd; gc.collect(); torch.cuda.empty_cache()
                hidden=run_layer_batches(lay,binfo,hidden)
                del lay; gc.collect(); torch.cuda.empty_cache()
                if L%8==7: print('prefix',split,'layer',L,'%.0fs'%(time.time()-t),flush=True)
            torch.save(dict(hidden=hidden),str(cache_path))
            print('saved prefix',split,'%.1fs'%(time.time()-t),flush=True)
        splits[split]=dict(binfo=binfo,hidden25=hidden,tc_dir=tc,n_convs=len(sel))
        del hidden; gc.collect(); torch.cuda.empty_cache()
    lm_meta=json.load(open(V123/'lm_head_meta.json'))
    Wlm=decode_lm_head_int6(V123,meta=lm_meta,device=dev,dtype=torch.bfloat16)
    for tag in tags:
        path=WORK/f'l25_{tag}.pt'; assert path.exists(),path
        need=[sp for sp in ('smoke','agentic') if (tag,sp) not in done]
        if not need:
            print('SKIP tag',tag,'already done',flush=True); continue
        ld=torch.load(str(path),map_location='cpu',weights_only=False)
        sd=decode_layer_state_v2(ld,device=dev); del ld
        cand_layer,_=make_layer_from_sd(config,25,sd,None,wm,device=dev); del sd; gc.collect(); torch.cuda.empty_cache()
        for split in need:
            t0=time.time(); sinfo=splits[split]
            pd,ov,wall=eval_split(config,rotary,wm,split,tag,cand_layer,sinfo,Wlm)
            rec=dict(kind='l25_eval125',label=tag,split=split,model_path=str(V123),
                     manifest_sha256=hashlib.sha256(Path(DEFAULT_MANIFEST).read_bytes()).hexdigest(),
                     input_cache=str(IN_SMOKE if split=='smoke' else IN_FULL),
                     teacher_cache=str(sinfo['tc_dir']),n_conversations=sinfo['n_convs'],
                     assistant_tokens=ov['assistant_tokens'],overall=ov,per_domain=pd,wall_s=round(time.time()-t0,1),
                     peak_vram_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
                     cand_file=str(path.relative_to(ROOT)))
            with open(args.out,'a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n')
            done.add((tag,split))
            print('EVAL125',tag,split,json.dumps(ov,sort_keys=True),flush=True)
        del cand_layer; gc.collect(); torch.cuda.empty_cache()
if __name__=='__main__': main()
