"""exp113: md5 identity evidence for untouched v111/v112/v95 and new v113."""
import hashlib,json
from pathlib import Path
def md5(p):
    h=hashlib.md5()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<24),b''): h.update(b)
    return h.hexdigest()
ps={
 'v111':Path('../exp_opt111/work/welq_col256_v111.pt'),
 'v112':Path('../exp_opt112/work/welq_col256_v112.pt'),
 'v95':Path('../exp_opt95/work/welq_sphere_v95.pt'),
 'v113':Path('../exp_opt113/work/welq_col256_v113.pt')}
m={k:md5(p) for k,p in ps.items()}
assert m['v111']=='1d110ec6d3408a57792d3389a71ffb32',m
assert m['v112']=='1d110ec6d3408a57792d3389a71ffb32',m
assert m['v95']=='d61571d4b6bd044944ffb57624b7d65d',m
rec=dict(kind='identity',md5=m,v111_unchanged=True,v112_unchanged=True,v95_unchanged=True,
         v113_bytes=ps['v113'].stat().st_size,v111_bytes=ps['v111'].stat().st_size)
open('../exp_opt113/results/identity113.jsonl','w').write(json.dumps(rec)+'\n')
print(rec)
