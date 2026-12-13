import sys,os,shutil,torch
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
sys.path[:0]=['../exp_opt68/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3','../exp_opt1/vendor/exllamav3']
import profile_exl3 as P41
from safetensors import safe_open
from safetensors.torch import save_file
from pathlib import Path
SRC=Path('../exp_opt1/models/Qwen3-8B-BF16'); M66=Path('../exp_opt66/work/model_v66')
MODS=[f'model.layers.{l}.{s}.{k}' for l in range(4) for s,k in [('self_attn','q_proj'),('self_attn','k_proj'),('self_attn','v_proj'),('self_attn','o_proj'),('mlp','gate_proj'),('mlp','up_proj'),('mlp','down_proj')]]
def build(name,fn):
    out=Path(f'../exp_opt68/work/{name}'); out.mkdir(parents=True,exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix!='.safetensors': shutil.copy2(p,out/p.name)
    for shard in sorted(SRC.glob('model-*.safetensors')):
        with safe_open(str(shard),framework='pt') as sf:
            data={k:sf.get_tensor(k) for k in sf.keys()}; fn(data,shard.name)
            save_file(data,str(out/shard.name),metadata={'format':'pt'})
    return out
def patch_66(data,shardname):
    with safe_open(str(M66/shardname),framework='pt') as f:
        for key in MODS:
            if key+'.weight' in data: data[key+'.weight']=f.get_tensor(key+'.weight').contiguous()
ASY=torch.load('../exp_opt68/work/asym.pt',weights_only=False)
def patch_asym(data,shardname):
    for key in MODS:
        if key+'.weight' in data: data[key+'.weight']=ASY[key].contiguous().to(torch.bfloat16)
import sys
which=sys.argv[1]
if which=='exp66': build('model_p3_exp66',patch_66)
else: build('model_p3_asym',patch_asym)
print('built',which,flush=True)
