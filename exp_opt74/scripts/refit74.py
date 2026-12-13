import sys,os,json,torch
sys.path[:0]=['../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import sanitize8 as S8
from diag73 import get_w, sq_metrics, SRC, DEV
from packed74 import iter0_packed, decode_engine
from welq4_engine import refit_gpu
KEYS=['model.layers.0.self_attn.k_proj','model.layers.1.self_attn.q_proj','model.layers.1.self_attn.k_proj']
grams=torch.load('../exp_opt74/work/grams74.pt',weights_only=False)
g73=torch.load('../exp_opt73/work/grams73.pt',weights_only=False)
C=S8.prepare_codebook(DEV); Cf=C.float()
base={r['key']:r['raw_rms_rel'] for r in json.load(open('../exp_opt38/results/summary.json'))['records']}
out={}
for KEY in KEYS:
    Hc=grams[KEY]['Hcal'] if KEY in grams else g73[KEY]['Hcal']
    He=grams[KEY]['Heval'] if KEY in grams else g73[KEY]['Heval']
    Whf=get_w(SRC,KEY).float(); Wt=Whf.T.contiguous()
    W0,pk,info=iter0_packed(Wt,Hc,C,base.get(KEY,9e9))
    k=Wt.shape[0]
    Wdec=decode_engine(pk['idx'],Cf,pk['su2'],pk['sv2'],pk['Dc'],pk['din'],pk['dout'])
    eye=torch.eye(k,device=DEV); Hd=Hc.float().to(DEV)+eye*0.025*float(Hc.float().diagonal().mean())
    _,su2n,sv2n=refit_gpu(Wt.float().to(DEV),Wdec,Hd,pk['su2'].to(DEV).view(k,1),pk['sv2'].to(DEV).view(1,-1),damping=0.025)
    su2n=su2n.view(-1); sv2n=sv2n.view(-1)
    Wun=decode_engine(pk['idx'],Cf,su2n.half().float(),sv2n.half().float(),pk['Dc'],pk['din'],pk['dout']).cpu()
    m=dict(cal=sq_metrics(Whf,Wun.T.contiguous(),Hc),evl=sq_metrics(Whf,Wun.T.contiguous(),He))
    print(KEY,'posthoc_refit evl',m['evl'],'cal',m['cal'],flush=True)
    out[KEY]=m
json.dump(out,open('../exp_opt74/results/refit74.json','w'),indent=2)
print('REFIT74 DONE')
