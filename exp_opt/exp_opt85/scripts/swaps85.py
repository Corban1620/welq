"""exp85 Part A1: surgical v-band swaps + combos (disk hardlink method), conditional sub-band split."""
import sys,os,json,time,gc,torch,shutil,subprocess
sys.path[:0]=['../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','/home/corba/quant/exl3/exp_opt2']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt85/work'); RES=Path('../exp_opt85/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
V83=Path('../exp_opt83/work/model_v83'); SCRATCH=WORK/'swap_tmp'
def shard_map(base): return json.load(open(base/'model.safetensors.index.json'))['weight_map']
def build_swap(keys):
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(V83,SCRATCH,copy_function=os.link)
    wm=shard_map(SCRATCH); by={}
    for k in keys: by.setdefault(wm[k+'.weight'],[]).append(k)
    with safe_open(str(EXL3),framework='pt') as fx:
        for shard,ks in by.items():
            sp=SCRATCH/shard
            with safe_open(str(sp),framework='pt') as sf: data={k:sf.get_tensor(k) for k in sf.keys()}
            for k in ks: data[k+'.weight']=P41.dequant(fx,k).T.contiguous().to(torch.bfloat16)
            tmp=str(sp)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,sp)
            del data; gc.collect(); torch.cuda.empty_cache()
def main():
    t00=time.time(); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'swaps85.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'swaps85.jsonl')} if (RES/'swaps85.jsonl').exists() else set()
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    def run_eval(name,keys):
        if name in done: return None
        tb=time.time(); build_swap(keys)
        outj=RES/f'swap_{name}.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
        shutil.rmtree(SCRATCH,ignore_errors=True)
        if r.returncode!=0:
            print('EVAL FAIL',name,r.stderr[-400:],flush=True); return None
        d=json.load(open(outj))
        rec=dict(run=name,student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],per_window=d['per_window'],build_sec=round(time.time()-tb,1),n_swap=len(keys))
        lf.write(json.dumps(rec)+'\n'); lf.flush(); print(name,round(rec['student_ppl'],3),round(rec['kld'],4),'%.0fs'%(time.time()-t00),flush=True)
        return rec
    def vkeys(lo,hi,kinds=('v_proj',)):
        return [f'model.layers.{L}.self_attn.v_proj' if 'v_proj' in kinds and len(kinds)==1 else None for L in range(lo,hi+1)]
    def famkeys(layers,kinds):
        out=[]
        suf={'q_proj':'self_attn.q_proj','k_proj':'self_attn.k_proj','v_proj':'self_attn.v_proj','o_proj':'self_attn.o_proj','gate_proj':'mlp.gate_proj','up_proj':'mlp.up_proj','down_proj':'mlp.down_proj'}
        for L in layers:
            for kd in kinds: out.append(f'model.layers.{L}.{suf[kd]}')
        return out
    base_ppl=12.788100748287397
    r1=run_eval('swap_v_L0_11',famkeys(range(0,12),('v_proj',)))
    r2=run_eval('swap_v_L12_23',famkeys(range(12,24),('v_proj',)))
    r3=run_eval('swap_v_L24_35',famkeys(range(24,36),('v_proj',)))
    run_eval('swap_v_plus_gate',famkeys(range(36),('v_proj','gate_proj')))
    run_eval('swap_v_plus_up',famkeys(range(36),('v_proj','up_proj')))
    run_eval('swap_v_plus_gate_up',famkeys(range(36),('v_proj','gate_proj','up_proj')))
    # conditional sub-band split
    recs={json.loads(l)['run']:json.loads(l) for l in open(RES/'swaps85.jsonl')}
    bands={'L0_11':(r1,range(0,12)),'L12_23':(r2,range(12,24)),'L24_35':(r3,range(24,36))}
    for bname,(rec,layers) in bands.items():
        if rec is None: continue
        gain=base_ppl-rec['student_ppl']
        if gain>0.6*0.568:
            lo=min(layers)
            for si,(slo,shi) in enumerate([(lo,lo+3),(lo+4,lo+7),(lo+8,lo+11)]):
                run_eval(f'swap_v_{bname}_sub{si}',famkeys(range(slo,shi+1),('v_proj',)))
    lf.close(); print('SWAPS85 DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
