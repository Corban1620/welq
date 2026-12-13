import sys,json,math,time,torch
sys.path[:0]=['../exp_opt69/scripts','../exp_opt67/scripts','../exp_opt66/scripts','../exp_opt63/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import sanitize8 as S8, diag63 as D63, diag69 as D69, profile_exl3 as P41
from fastbcd66 import build_balanced_ivf
from fastbcd67 import bcd_v67
from safetensors import safe_open
from pathlib import Path
DEV='cuda:0'; SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
KEYS=['model.layers.0.self_attn.q_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']+[f'model.layers.{l}.mlp.{k}' for l in (1,2,3) for k in ('gate_proj','down_proj')]+['model.layers.16.self_attn.o_proj','model.layers.7.mlp.up_proj','model.layers.16.mlp.gate_proj','model.layers.23.mlp.down_proj']
def main():
    t00=time.time(); C=S8.prepare_codebook(DEV); ivf=build_balanced_ivf(C,2048,40)
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw')),use_fast=False)
    text="\n\n".join(load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train')['text'])
    ids=tok.encode(text,add_special_tokens=False)
    bwins=[torch.tensor([ids[i*1024:(i+1)*1024]],dtype=torch.long) for i in range(128)]
    Hb=D63.capture_grams(KEYS,bwins,per_seq_rows=None)
    meta=json.load(open('../exp_opt1/work/eval/2.0/meta.json'))
    ewins=[torch.tensor([w],dtype=torch.long) for w in meta['token_ids']]
    Hev=D63.capture_grams(KEYS,ewins,per_seq_rows=128)
    print('captures',round(time.time()-t00,1),flush=True)
    shard={}
    for p in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(p),framework='pt') as f:
            for k in f.keys(): shard[k]=p
    base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
    rec66={r['key']:r for r in [json.loads(l) for l in open('../exp_opt66/results/metrics.jsonl')]}
    out={}
    with safe_open(str(EXL3),framework='pt') as fx:
        for key in KEYS:
            with safe_open(str(shard[key+'.weight']),framework='pt') as f: Whf=f.get_tensor(key+'.weight').float()
            Wt=Whf.T.contiguous()
            W0,Dc,Dr=D69.quantize_joint(Wt,Hb[key],C,(0.0,0.0,'keep'))
            rms0=float(((W0-Wt)**2).mean().sqrt()/Wt.square().mean().sqrt())
            fb=False
            if rms0>1.02*base.get(key,9e9) or rms0>0.36:
                import incoh as I; W0=I.quantize_sign(Wt,Hb[key],C); fb=True
            W0h=W0.T.contiguous()
            t=time.time(); Wb,setup,passes=bcd_v67(Whf.to(DEV),W0h.to(DEV),Hb[key].float().to(DEV),C,ivf,gammas=(0.40,0.20,0.10,0.05),P=4,mode='3G',nprobe=5)
            sec=round(time.time()-t,1)
            Wex=P41.dequant(fx,key)
            rec=dict(iter0_eval=D69.metrics(Whf,W0.T.contiguous(),Hev[key].float()),
                     bcd_eval=D69.metrics(Whf,Wb.cpu(),Hev[key].float()),
                     exl3_eval=D69.metrics(Whf,Wex.T.contiguous(),Hev[key].float()),
                     sec=sec,setup_ms=setup,pass_ms=passes,dc_fallback=fb,
                     exp66_sqnr_hcal=rec66[key]['h_sqnr_db'])
            out[key]=rec; print('S1',key,rec,flush=True)
    json.dump(out,open('../exp_opt69/results/stage1.json','w'),indent=2)
    print('DONE',round(time.time()-t00,1),flush=True)
if __name__=='__main__': main()
