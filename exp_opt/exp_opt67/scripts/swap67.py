import sys,os,json,shutil,subprocess,time,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1"); os.environ.setdefault("EXL3_GRAPHS","0")
sys.path[:0]=['../exp_opt67/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import profile_exl3 as P41
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); EXL3=Path('../exp_opt1/models/exl3/Qwen3-8B_2.0bpw/model.safetensors'); M66=Path('../exp_opt66/work/model_v66')
FAMS=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
recs=[json.loads(l) for l in open('../exp_opt66/results/metrics.jsonl')]
FB={r['key'] for r in recs if r.get('fallback_gamma05')}
def build(name,keys):
    out=Path(f'../exp_opt67/work/hybrid_{name}'); out.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,out/p.name)
    with safe_open(str(EXL3),framework='pt') as fx:
        for shard in sorted(SRC.glob('model-*.safetensors')):
            with safe_open(str(shard),framework='pt') as sf, safe_open(str(M66/shard.name),framework='pt') as m66:
                data={k:m66.get_tensor(k) for k in m66.keys()}
                for key in keys:
                    if key+'.weight' in data:
                        data[key+'.weight']=P41.dequant(fx,key).T.contiguous().to(torch.bfloat16)
                save_file(data,str(out/shard.name),metadata={'format':'pt'})
    return out
def evaluate(out,tag):
    r=subprocess.run(['../exp_opt1/.venv/bin/python','-u','../exp_opt35/scripts/eval_hf_student.py','--model',str(out),'--out',f'../exp_opt67/results/swap_{tag}.json'],capture_output=True,text=True,env={**os.environ,'HSA_OVERRIDE_GFX_VERSION':''} if False else {k:v for k,v in os.environ.items() if k!='HSA_OVERRIDE_GFX_VERSION'})
    print(tag,'eval rc',r.returncode,flush=True)
    if r.returncode!=0: print(r.stdout[-1500:],r.stderr[-1500:],flush=True); return None
    d=json.load(open(f'../exp_opt67/results/swap_{tag}.json')); return dict(ppl=round(d['wt2_student_ppl'],3),kld=round(d['wt2_kld_nats'],4))
def main():
    out={}
    suffix={f: [k for k in (r['key'] for r in recs) if k.endswith(f)] for f in FAMS}
    for fam in FAMS:
        t=time.time(); m=build(fam,suffix[fam]); out[fam]=evaluate(m,fam); print('SWAP',fam,out[fam],round(time.time()-t,1),flush=True)
        shutil.rmtree(m,ignore_errors=True)
    t=time.time(); m=build('fallback38',sorted(FB)); out['fallback38']=evaluate(m,'fallback38'); print('SWAP fallback38',out['fallback38'],round(time.time()-t,1),flush=True)
    shutil.rmtree(m,ignore_errors=True)
    json.dump(out,open('../exp_opt67/results/swaps.json','w'),indent=2)
if __name__=='__main__': main()
