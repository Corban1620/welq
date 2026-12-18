"""Build compact BF16 cal table for WELQ-Engram* (Had128+NF4) for layer SQNR diagnostics."""
import sys,json,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
import numpy as np, torch
from welq.quant.engram_codec import NF4Codec
EXP=ROOT/'exp_opt/exp_opt116'; WORK=EXP/'work'
src=ROOT/'exp_opt/exp_opt115/work/engram_compact115/table.npy'
out=WORK/'welq_engram_nf4_cal'; out.mkdir(parents=True,exist_ok=True)
nf=NF4Codec.load_lut(WORK/'engram_codecs/nf4_levels.pt')
tab=np.load(str(src),mmap_mode='r'); n=tab.shape[0]; dest=np.empty((n,128),dtype=np.uint16)
t0=time.time()
for a in range(0,n,8192):
 b=min(n,a+8192)
 x=torch.from_numpy(np.ascontiguousarray(tab[a:b])).view(torch.bfloat16).cuda().float()
 xh=nf.quant_dequant_rows(x).to(torch.bfloat16).cpu().view(torch.uint16).numpy()
 dest[a:b]=xh
np.save(str(out/'table.npy'),dest)
shutil.copyfile(str(ROOT/'exp_opt/exp_opt115/work/engram_compact115/lut.npy'),str(out/'lut.npy'))
meta=dict(kind='welq_nf4_cal_compact',rows=int(n),wall_s=round(time.time()-t0,1),codec='Had128+NF4')
(out/'meta.json').write_text(json.dumps(meta,indent=1)); print(meta)
