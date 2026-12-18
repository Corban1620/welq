"""Extract Mia v2-12GB / v2-16GB layer-25 dense+expert weights (BF16 CPU) for L25 ablation."""
import sys, os, time, argparse, torch
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
Q=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b')
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(Q/'recipes/exllamav3')); sys.path.insert(0,str(ROOT/'exp_opt/exp_opt119/scripts'))
from forensic119_lib import MiaAccess
from exllamav3 import model_init
DENSE_RELS=['linear_attn.in_proj_qkv.weight','linear_attn.in_proj_z.weight','linear_attn.out_proj.weight',
            'mlp.shared_expert.gate_proj.weight','mlp.shared_expert.up_proj.weight','mlp.shared_expert.down_proj.weight']
SHAPES={'linear_attn.in_proj_qkv.weight':(8192,2048),'linear_attn.in_proj_z.weight':(4096,2048),
        'linear_attn.out_proj.weight':(2048,4096),'mlp.shared_expert.gate_proj.weight':(512,2048),
        'mlp.shared_expert.up_proj.weight':(512,2048),'mlp.shared_expert.down_proj.weight':(2048,512)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model-path',required=True); ap.add_argument('--out',required=True)
    args=ap.parse_args(); t0=time.time()
    parser=argparse.ArgumentParser(); model_init.add_args(parser,cache=True)
    pa=parser.parse_args(['-m',args.model_path,'-cs','256','-nw'])
    res=model_init.init(pa,quiet=True,progress=False,device=torch.device('cuda:0'))
    model=res[0]; ma=MiaAccess(model)
    sd={rel: ma.dense(25,rel,SHAPES[rel]) for rel in DENSE_RELS}
    gu,dn=ma.experts(25)
    sd['mlp.experts.gate_up_proj']=gu; sd['mlp.experts.down_proj']=dn
    torch.save(sd,args.out)
    print('saved',args.out,'keys',len(sd),'wall_s',round(time.time()-t0,1),flush=True)
if __name__=='__main__': main()
