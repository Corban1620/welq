"""Persist cal_bal_qwen4 manifest JSON into results/ and append a provenance record."""
import sys, json, hashlib, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt127/results'; WORK = ROOT / 'exp_opt/exp_opt127/work'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
recs = [json.loads(l) for l in open(RES / 'step0_cal_bal127.jsonl') if l.strip()]
cal = [r for r in recs if r.get('kind') == 'cal_bal127'][-1]
src = WORK / 'cal_bal_manifest127.json'
dst = RES / 'cal_bal_manifest127.json'
assert src.exists() and sha(src) == cal['manifest_file_sha256']
shutil.copyfile(src, dst)
assert sha(dst) == cal['manifest_file_sha256']
# append a single provenance marker row (idempotent)
if not any(r.get('kind') == 'cal_bal_manifest_persisted127' for r in recs):
    row = dict(kind='cal_bal_manifest_persisted127', results_file=str(dst.relative_to(ROOT)),
               bytes=int(dst.stat().st_size), sha256=sha(dst),
               matches_step0_cal_bal_manifest_sha256=True)
    with open(RES / 'step0_cal_bal127.jsonl', 'a') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')
print('persisted', dst, dst.stat().st_size, sha(dst))
