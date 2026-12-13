"""exp88 Step2.2: assemble welq_sphere_v88.pt (144 Sphere4 from v83 + 108 Sphere8 new) + exact byte accounting."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import LeaderCoder
from pathlib import Path
WORK=Path('../exp_opt88/work'); RES=Path('../exp_opt88/results')
def main():
    t00=time.time()
    v83=torch.load('../exp_opt83/work/welq_sphere_v83.pt',weights_only=False,map_location='cpu')
    mats83=v83['matrices']
    gate=json.load(open(RES/'step1_gate88.json')); vwin=gate['V_win']
    vrows=[json.loads(l) for l in open(RES/'v88.jsonl')]
    vrec=[r for r in vrows if r['job']==vwin][0]
    pmap={int(k):v for k,v in vrec['pmap'].items()}
    mats={}; total=0; meta=0
    # 144 Sphere4 reused
    reused=[k for k in mats83 if not (k.endswith('v_proj') or k.endswith('gate_proj') or k.endswith('up_proj'))]
    assert len(reused)==144, len(reused)
    for k in reused:
        e=mats83[k]
        mats[k]=dict(mode='sphere4',u64=e['u64'],su=e['su'],sv=e['sv'],Dc=e.get('Dc'),blk=e['blk'],blk_out=128)
        total+=e['u64'].numel()*8+e['su'].numel()*2+e['sv'].numel()*2+((e['Dc'].numel()*2) if e.get('Dc') is not None else 0)
    # 36 v Sphere8 from vcache
    for L in range(36):
        k=f'model.layers.{L}.self_attn.v_proj'
        d=torch.load(str(WORK/f'vcache/L{L}_p{pmap[L]}.pt'),weights_only=False)
        pk=d['packed']
        hi=torch.from_numpy(pk['hi'].copy()); lo=torch.from_numpy(pk['lo'].copy())
        M=1024; N=4096
        pu=torch.stack([hi.reshape(M,N//64),lo.reshape(M,N//64)],dim=-1)
        mats[k]=dict(mode='sphere8',packed_u64=pu,su=pk['su'],sv=pk['sv'],Dc=None,blk=4096,blk_out=128)
        total+=int(pu.numel()*8+pk['su'].numel()*2+pk['sv'].numel()*2)
        del d
    # 72 gate/up Sphere8 from packed88 cache
    for L in range(36):
        for p in ('gate','up'):
            k=f'model.layers.{L}.mlp.{p}_proj'
            d=torch.load(str(WORK/f'packed88/L{L}_.{p}.pt'),weights_only=False)
            pk=d['packed']
            hi=torch.from_numpy(pk['hi'].copy()); lo=torch.from_numpy(pk['lo'].copy())
            pu=torch.stack([hi.reshape(12288,4096//64),lo.reshape(12288,4096//64)],dim=-1)
            mats[k]=dict(mode='sphere8',packed_u64=pu,su=pk['su'],sv=pk['sv'],Dc=None,blk=4096,blk_out=128)
            total+=int(pu.numel()*8+pk['su'].numel()*2+pk['sv'].numel()*2)
            del d
    assert len(mats)==252, len(mats)
    # shared tables: v83 leaders/K17 + coder32 leaders
    coder32=LeaderCoder(32)
    leaders32=[]; loffs32=[0]
    for kk in range(33):
        arr=coder32.leaders[kk]; leaders32.append(arr); loffs32.append(loffs32[-1]+len(arr))
    leaders32_i8=np.concatenate(leaders32,axis=0).astype(np.int8)
    meta_bytes=int(v83['leaders_int8'].nbytes+v83['leader_shell_offsets'].nbytes+v83['k17_allowed'].nbytes+
                   v83['k17_offsets'].nbytes+leaders32_i8.nbytes+np.array(loffs32,dtype=np.int64).nbytes)
    out=dict(matrices=mats,leaders_int8=v83['leaders_int8'],leader_shell_offsets=v83['leader_shell_offsets'],
             k17_allowed=v83['k17_allowed'],k17_offsets=v83['k17_offsets'],
             leaders32_int8=torch.from_numpy(leaders32_i8),leader32_offsets=torch.tensor(loffs32,dtype=torch.int64),
             seed=42,V_win=vwin,G_mode=gate['G_mode'])
    torch.save(out,str(WORK/'welq_sphere_v88.pt'))
    fsize=os.path.getsize(WORK/'welq_sphere_v88.pt')
    r83=[json.loads(l) for l in open('../exp_opt83/results/metrics83.jsonl')]
    tot_p=sum(r['shape_hf'][0]*r['shape_hf'][1] for r in r83)
    acct=dict(payload_tensor_bytes=int(total+meta_bytes),matrix_bytes=int(total),meta_bytes=int(meta_bytes),
              file_bytes=int(fsize),total_params=int(tot_p),bpw_payload=(total+meta_bytes)*8/tot_p,bpw_file=fsize*8/tot_p,
              n_sphere4=144,n_sphere8=108,V_win=vwin)
    json.dump(acct,open(RES/'bpw88.json','w'),indent=2)
    print('PACK88 DONE',acct,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
