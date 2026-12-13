"""exp90 Part C.1: benchmark fastpack vs reference loops on one down payload; write results/fastpack90.jsonl."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt90/scripts','../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import LeaderCoder, dp_tables79, pack8_79, unpack8_79, sigma3
from fastpack90 import encode_fast, pack8_fast, unpack8_fast
coder=LeaderCoder(32)
counts33=np.array([1]+[240*sigma3(k) for k in range(1,33)],dtype=np.int64); tab=dp_tables79(counts33)
d=torch.load('../exp_opt89/work/packed89/L0_.down.pt',weights_only=False,map_location='cpu')
hi0,lo0=d['packed']['hi'],d['packed']['lo']
def timed(fn,*a):
    t=time.time(); r=fn(*a); return r,time.time()-t
(rw,k),t_ref_unp=timed(unpack8_79,hi0,lo0,tab)
(rw2,k2),t_fast_unp=timed(unpack8_fast,hi0,lo0)
(hi1,lo1),t_ref_pk=timed(pack8_79,np.array(rw).tolist(),np.array(k).tolist(),tab)
(hi2,lo2),t_fast_pk=timed(pack8_fast,np.array(rw),np.array(k))
V=coder.decode(k2.reshape(-1),rw2.reshape(-1)).astype(np.float32)
(ks_e,rw_e),t_ref_enc=timed(coder.encode,V)
(ks_f,rw_f),t_fast_enc=timed(encode_fast,coder,V)
rec=dict(module='L0_down_payload',groups=int(len(hi0)),
         ref_pack_s=round(t_ref_pk,2),fast_pack_s=round(t_fast_pk,2),
         ref_unpack_s=round(t_ref_unp,2),fast_unpack_s=round(t_fast_unp,2),
         ref_encode_s=round(t_ref_enc,2),fast_encode_s=round(t_fast_enc,2),
         pack_equal=bool((hi2==hi0).all() and (lo2==lo0).all()),
         unpack_equal=bool((k2==np.array(k)).all() and (rw2==np.array(rw)).all()),
         encode_equal=bool((ks_f==ks_e).all() and (rw_f==rw_e).all()))
assert rec['pack_equal'] and rec['unpack_equal'] and rec['encode_equal']
with open('../exp_opt90/results/fastpack90.jsonl','w') as f: f.write(json.dumps(rec)+'\n')
print(rec)
