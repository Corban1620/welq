"""exp117 Fix3 V2-L15 blocker verification (honest limitation record, no fabricated scores)."""
from __future__ import annotations
import sys, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from welq.codebooks.col256 import CFGS, cfg
RES = ROOT / 'exp_opt/exp_opt117' / 'results'
c14 = cfg(2.0)
assert c14['L'] == 10 and c14['states'] == 1024 and c14['ladder_bits'] == 14
assert CFGS[2.0]['L_options'] == (10,)
src_codebook = (ROOT / 'welq/codebooks/col256.py').read_text()
assert "2.0: dict(b=2.0,k=4,L=10,L_options=(10,))" in src_codebook
ksrc = (ROOT / 'welq/kernels/viterbi_col256.hip').read_text()
shared = re.search(r'__shared__\s+float\s+s_dp\[(\d+)\];', ksrc)
assert shared and int(shared.group(1)) == 1024
assert '__launch_bounds__(1024)' in ksrc
assert 'LVT(4,10)' in ksrc and 'LVT(4,11)' not in ksrc and 'LVD(4,10)' in ksrc and 'LVD(4,11)' not in ksrc
assert 'LVT(11,4)' not in ksrc
# L=11 would need 2048 states (Wbits=15 edges=32768), exceeding both the 1024-qubit shared dp array
# and 1024-thread launch bound in the audited HIP kernel; Col256Codec cfg rejects L=11.
from welq.codebooks.col256 import cfg as _cfg
err = None
try:
    _cfg(2.0, 11)
except AssertionError as e:
    err = str(e)
assert err is not None and '(10,)' in err
rec = dict(kind='l15_blocker', status='blocked_kernel_codec_limitation',
           L14_bpw=2.0, L14_states=int(c14['states']), L14_ladder_bits=int(c14['ladder_bits']),
           L14_predecessors_per_state=int(c14['edges']), L14_edge_table_entries=int(1<<c14['ladder_bits']),
           L15_required_states=2048, L15_required_ladder_bits=15, L15_required_edge_table_entries=32768, kernel_shared_dp_states=1024, kernel_launch_bounds_threads=1024,
           kernel_supports_k4_L10=bool('LVT(4,10)' in ksrc and 'LVD(4,10)' in ksrc),
           kernel_supports_k4_L11=False, codec_cfg_rejects_L11=True,
           codec_cfg_error=err, l15_quality_measured=False, l15_kl_measured=False,
           note='V2-L15 (2048-state L=11 2.0 bpw trellis) cannot be encoded by the audited 1024-thread/1024-state HIP Viterbi kernel and is rejected by CFGS[2.0] L_options=(10,); no L15 quality/KL numbers are fabricated. V2-L14 (L=10) is the locked supported 2.0 bpw codec.')
with open(RES / 'l15_blocker117.jsonl', 'w') as f:
    f.write(json.dumps(rec, sort_keys=True) + '\n')
print(json.dumps(rec, indent=1, sort_keys=True))
