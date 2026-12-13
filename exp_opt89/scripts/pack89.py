"""exp89 Step2.3: welq_sphere_v89.pt uniform Sphere8 (108 reused from v88 ckpt + 144 new packed89 cache)."""
import sys,os,json,time,torch
sys.path[:0]=['../exp_opt89/scripts','../exp_opt88/scripts','../exp_opt87/scripts','../exp_opt85/scripts','../exp_opt84/scripts','../exp_opt83/scripts','../exp_opt82/scripts','../exp_opt81/scripts','../exp_opt80/scripts','../exp_opt79/scripts','../exp_opt78/scripts','../exp_opt77/scripts','../exp_opt76/scripts','../exp_opt75/scripts','../exp_opt74/scripts','../exp_opt73/scripts','../exp_opt66/scripts','../exp_opt60/scripts','../exp_opt51/scripts','../exp_opt41/scripts','../exp_opt38/scripts','../exp_opt35/scripts','../exp_opt2','../exp_opt3']
os.environ.setdefault("EXL3_RDNA_OCC_MAX","1")
import numpy as np
from sphere79 import LeaderCoder, dp_tables79, sigma3
from pathlib import Path
WORK=Path('../exp_opt89/work'); RES=Path('../exp_opt89/results')
def tag_of(key): return key.replace('model.layers.','L').replace('.self_attn','_').replace('.mlp','_').replace('_proj','')
def main():
    t00=time.time()
    v88=torch.load('../exp_opt88/work/welq_sphere_v88.pt',weights_only=False,map_location='cpu')
    mats88=v88['matrices']
    mats={}; total=0
    # reuse 108 v/gate/up sphere8 entries (strip to uniform fields)
    for k,e in mats88.items():
        if e['mode']!='sphere8': continue
        mats[k]=dict(packed_u64=e['packed_u64'],su=e['su'],sv=e['sv'])
        total+=int(e['packed_u64'].numel()*8+e['su'].numel()*2+e['sv'].numel()*2)
    assert len(mats)==108, len(mats)
    # reuse RMS refs for assembly assert (from exp88 assembly88.jsonl, source-labeled)
    uref=[json.loads(l) for l in open('../exp_opt88/results/assembly88.jsonl')]
    with open(RES/'reuse89.jsonl','w') as f:
        for r in uref:
            if r['key'] in mats: f.write(json.dumps(dict(key=r['key'],rms=r['rms_assembly'],source='exp_opt88/results/assembly88.jsonl:assembly88.py'))+'\n')
    # 144 new
    for L in range(36):
        for proj,g in [('q','self_attn'),('k','self_attn'),('o','self_attn'),('down','mlp')]:
            k=f'model.layers.{L}.{g}.{proj}_proj'
            d=torch.load(str(WORK/f'packed89/{tag_of(k)}.pt'),weights_only=False)
            pk=d['packed']
            hi=torch.from_numpy(pk['hi'].copy()); lo=torch.from_numpy(pk['lo'].copy())
            key_shape=None
            # M,N from packed cache stats? derive: hi length = M*N/64; use known shapes
            shapes={'q':(4096,4096),'k':(1024,4096),'o':(4096,4096),'down':(4096,12288)}
            M,N=shapes[proj]
            assert hi.numel()==M*(N//64), (k,hi.numel(),M,N)
            pu=torch.stack([hi.reshape(M,N//64),lo.reshape(M,N//64)],dim=-1)
            mats[k]=dict(packed_u64=pu,su=pk['su'],sv=pk['sv'])
            total+=int(pu.numel()*8+pk['su'].numel()*2+pk['sv'].numel()*2)
            del d
    assert len(mats)==252, len(mats)
    coder32=LeaderCoder(32)
    leaders=[]; loffs=[0]
    for kk in range(33):
        arr=coder32.leaders[kk]; leaders.append(arr); loffs.append(loffs[-1]+len(arr))
    leaders_i8=np.concatenate(leaders,axis=0).astype(np.int8)
    counts33=np.array([1]+[240*sigma3(kk) for kk in range(1,33)],dtype=np.int64); tab32=dp_tables79(counts33)
    C4_list=[int(x) for x in tab32['C4']]; cum8_list=[int(x) for x in tab32['cum8']]
    meta_bytes=int(leaders_i8.nbytes+np.array(loffs,dtype=np.int64).nbytes+16*(len(C4_list)+len(cum8_list)))
    out=dict(matrices=mats,leaders32_int8=torch.from_numpy(leaders_i8),leader32_offsets=torch.tensor(loffs,dtype=torch.int64),
             C4=C4_list,cum8=cum8_list,seed=42,blk_in=4096,blk_out=128,G=8,Kmax=32)
    torch.save(out,str(WORK/'welq_sphere_v89.pt'))
    fsize=os.path.getsize(WORK/'welq_sphere_v89.pt')
    r83=[json.loads(l) for l in open('../exp_opt83/results/metrics83.jsonl')]
    tot_p=sum(r['shape_hf'][0]*r['shape_hf'][1] for r in r83)
    acct=dict(payload_tensor_bytes=int(total+meta_bytes),matrix_bytes=int(total),meta_bytes=int(meta_bytes),
              file_bytes=int(fsize),total_params=int(tot_p),bpw_payload=(total+meta_bytes)*8/tot_p,bpw_file=fsize*8/tot_p,
              n_sphere8=252,leader_bytes=int(leaders_i8.nbytes))
    json.dump(acct,open(RES/'bpw89.json','w'),indent=2)
    print('PACK89 DONE',acct,'%.0fs'%(time.time()-t00),flush=True)
if __name__=='__main__': main()
