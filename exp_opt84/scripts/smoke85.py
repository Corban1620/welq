import sys,torch
sys.path[:0]=['../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
import sanitize8 as S8
from diag73 import get_w, SRC, DEV
from packed85 import build_ctx85, decode_U85
from packed85b import bcd_v85
from packed84 import iter0_initB84
from sphere80 import build_k17sub
C=S8.prepare_codebook(DEV); Cf=C.float()
Whf=get_w(SRC,'model.layers.21.self_attn.v_proj').float()
Hc=torch.load('../exp_opt84/work/grams84_cal128.pt',weights_only=False)['model.layers.21.self_attn.v_proj']['Hcal']
for blk_in,blk_out in [(128,128),(4096,128),(4096,1024),(128,1024)]:
    ctx=build_ctx85(Whf,Hc,Cf,blk=blk_in,sinkhorn=True,dc_mode='off',blk_out=blk_out)
    chk=decode_U85(ctx['W_rot'],torch.ones_like(ctx['su']),ctx['sv'],ctx['Dc'],ctx['din'],ctx['dout'],blk_in,blk_out)
    print(f'blk_in{blk_in} blk_out{blk_out} roundtrip maxd',float((chk-Whf.to(DEV)).abs().max()),'ctx blk_out',ctx.get('blk_out'))
