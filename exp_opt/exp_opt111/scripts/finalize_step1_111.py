"""exp111: convert acct111.json + assembly111_summary.json + family RMS stats into results/step1_111.jsonl rows."""
import json,statistics
from pathlib import Path
RES=Path('../exp_opt111/results')
acct=json.load(open(RES/'acct111.json')); summ=json.load(open(RES/'assembly111_summary.json'))
asm=[json.loads(l) for l in open(RES/'assembly111.jsonl') if l.strip()]
def fam(k):
    return k.split('.')[-1].replace('_proj','')
fams={}
for r in asm:
    f=fam(r['key']); fams.setdefault(f,[]).append(r)
rows=[]
rows.append(dict(kind='acct',**acct))
rows.append(dict(kind='assembly_summary',**summ))
for f,rs in sorted(fams.items()):
    rows.append(dict(kind='family_rms',family=f,n=len(rs),mean_rms=round(statistics.mean(r['rms_decoded'] for r in rs),4),
                     max_rms=round(max(r['rms_decoded'] for r in rs),4),
                     mean_rms_v95=round(statistics.mean(r['rms_v95'] for r in rs),4),
                     mean_rms_exl3=round(statistics.mean(r['rms_exl3'] for r in rs),4),
                     max_bit_error=max(r['bit_error'] for r in rs),
                     all_shape_ok=all(r['shape_ok'] for r in rs),
                     all_words_repack=all(r['words_repack_equal'] for r in rs),
                     all_container_pack=all(r['container_pack_equal'] for r in rs)))
with open(RES/'step1_111.jsonl','w') as fh:
    for r in rows: fh.write(json.dumps(r)+'\n')
print('step1_111 jsonl rows',len(rows))
