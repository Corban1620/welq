import time, numpy as np, torch
from welq.engine.qwen4_engine import Qwen4Engine, V121
e=Qwen4Engine(V121,verbose=False)
# warm random token sequence
tokens=[(i*7919+13)%248000 for i in range(1000)]
# time ngram ids only (don't append history unbounded? use monkey)
times={'ids':0,'rows':0,'copy':0}
N=200
for i in range(N):
 t=tokens[i]
 t0=time.perf_counter()
 ids=e._ngram_ids(t)
 t1=time.perf_counter()
 rows=np.asarray(e.engram_mm[ids])
 t2=time.perf_counter()
 e.h_rows_np[:]=rows.reshape(-1); e.h_tok_np[0]=int(t)
 e.ple_rows_flat.copy_(e.h_rows_t,non_blocking=True); e.input_tok.copy_(e.h_tok_t,non_blocking=True)
 t3=time.perf_counter()
 times['ids']+=t1-t0; times['rows']+=t2-t1; times['copy']+=t3-t2
 tokens=tokens[1:]
print('avg us ids',times['ids']/N*1e6,'rows',times['rows']/N*1e6,'copy',times['copy']/N*1e6)
