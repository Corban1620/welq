import numpy as np, time, os
p='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3/exp_opt/exp_opt118/work_repo/engram_had128_nf4.bin'
mm=np.memmap(p,dtype=np.uint8,mode='r',shape=(160003584,66))
rng=np.random.default_rng(1)
ids=rng.integers(0,160003584,size=(200,16),dtype=np.int64)
# warm all? first time
for i in range(5):
 t=time.perf_counter(); r=np.asarray(mm[ids[i]]); t1=time.perf_counter(); print('first',i,round((t1-t)*1e6,1))
# repeated same ids
for i in range(5):
 t=time.perf_counter(); r=np.asarray(mm[ids[100]]); t1=time.perf_counter(); print('repeat',i,round((t1-t)*1e6,1))
# contiguous rows
t=time.perf_counter(); r=np.asarray(mm[1000:1016]); t1=time.perf_counter(); print('contig',round((t1-t)*1e6,1))
