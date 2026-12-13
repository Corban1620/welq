"""exp84 Part A2 (disk version): build swapped model dirs via hardlinks + EXL3 dequant replaces, eval each."""
import sys,os,json,math,time,gc,torch,shutil,subprocess
sys.path[:0]=['../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import profile_exl3 as P41
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
WORK=Path('../exp_opt84/work'); RES=Path('../exp_opt84/results')
EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors')
V83=Path('../exp_opt83/work/model_v83'); SCRATCH=WORK/'swap_tmp'
def shard_map(base):
    return json.load(open(base/'model.safetensors.index.json'))['weight_map']
def build_swap(keys):
    if SCRATCH.exists(): shutil.rmtree(SCRATCH)
    shutil.copytree(V83,SCRATCH,copy_function=os.link)
    wm=shard_map(SCRATCH)
    by_shard={}
    for k in keys: by_shard.setdefault(wm[k+'.weight'],[]).append(k)
    with safe_open(str(EXL3),framework='pt') as fx:
        for shard,ks in by_shard.items():
            sp=SCRATCH/shard
            with safe_open(str(sp),framework='pt') as sf: data={k:sf.get_tensor(k) for k in sf.keys()}
            for k in ks:
                data[k+'.weight']=P41.dequant(fx,k).T.contiguous().to(torch.bfloat16)
            tmp=str(sp)+'.tmp'; save_file(data,tmp,metadata={'format':'pt'}); os.replace(tmp,sp)
            del data; gc.collect(); torch.cuda.empty_cache()
def main():
    t00=time.time(); RES.mkdir(parents=True,exist_ok=True)
    lf=open(RES/'swaps84.jsonl','a')
    done={json.loads(l)['run'] for l in open(RES/'swaps84.jsonl')} if (RES/'swaps84.jsonl').exists() else set()
    def log(rec): lf.write(json.dumps(rec)+'\n'); lf.flush(); print(rec['run'],round(rec['student_ppl'],3),round(rec['kld'],4),'%.0fs'%(time.time()-t00),flush=True)
    wm=shard_map(V83)
    all_keys=[k[:-7] for k in wm if k.endswith('.weight') and any(k.endswith(s) for s in ('q_proj.weight','k_proj.weight','v_proj.weight','o_proj.weight','gate_proj.weight','up_proj.weight','down_proj.weight'))]
    configs=[('full_EXL3',all_keys)]
    for fname,kind in [('q','q_proj'),('k','k_proj'),('v','v_proj'),('o','o_proj'),('gate','gate_proj'),('up','up_proj'),('down','down_proj')]:
        configs.append((f'swap_{fname}',[k for k in all_keys if k.endswith(kind)]))
    for bname,layers in [('L0_3',range(0,4)),('L4_11',range(4,12)),('L12_23',range(12,24)),('L24_35',range(24,36))]:
        configs.append((f'swap_{bname}',[k for k in all_keys if int(k.split('.')[2]) in layers]))
    configs.append(('swap_L6q',['model.layers.6.self_attn.q_proj']))
    env=dict(os.environ); env.pop('HSA_OVERRIDE_GFX_VERSION',None)
    for name,keys in configs:
        if name in done: continue
        tb=time.time(); build_swap(keys); build_s=time.time()-tb
        outj=RES/f'swap_{name}.json'
        r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(SCRATCH),'--out',str(outj)],capture_output=True,text=True,env=env)
        if r.returncode!=0:
            print('EVAL FAIL',name,r.stderr[-500:],flush=True); continue
        d=json.load(open(outj))
        log(dict(run=name,student_ppl=d['wt2_student_ppl'],kld=d['wt2_kld_nats'],per_window=d['per_window'],build_sec=round(build_s,1),n_swap=len(keys)))
        shutil.rmtree(SCRATCH,ignore_errors=True)
    lf.close(); print('SWAPS84B DONE %.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
