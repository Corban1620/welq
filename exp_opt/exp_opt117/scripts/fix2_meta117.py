"""exp117 Fix2 metadata record: asserts H_q/H_t blend constants from capture script and summarizes walls."""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt117'; RES = EXP / 'results'
src = (EXP / 'scripts/capture_cal512_117.py').read_text()
assert '0.8 * hq + 0.2 * ht' in src
assert '0.8*hq + 0.2*ht' in src and '0.8*hd_q + 0.2*hd_t' in src
caps = [json.loads(l) for l in open(RES / 'cal512_capture117.jsonl') if l.strip()]
teacher = sorted([r for r in caps if r['phase'] == 'teacher'], key=lambda r: r['layer'])
blend = sorted([r for r in caps if r['phase'] == 'quant_blend'], key=lambda r: r['layer'])
assert [r['layer'] for r in teacher] == [0,1,2,3] and [r['layer'] for r in blend] == [0,1,2,3]
cal = [json.loads(l) for l in open(RES / 'cal512_117.jsonl') if l.strip()][0]
assert cal['shape'] == [512,1024] and cal['total_tokens'] == 524288
for k in ['cal_datasets_disjoint','manifest_prompt_hash_disjoint','manifest_row_hash_disjoint','manifest_word8_shingle_disjoint','normalized_substring_checked']:
    assert cal[k] is True, k
cache = [json.loads(l) for l in open(RES / 'cal512_engram_cache117.jsonl') if l.strip()][0]
rec = dict(kind='fix2_meta', cal_name='cal512_qwen4', shape=cal['shape'], n_windows=cal['n_windows'],
           total_tokens=cal['total_tokens'], tokenizer=cal['tokenizer'], hq_weight=0.8, ht_weight=0.2,
           blend='H_seq = 0.80 H_q + 0.20 H_t',
           teacher_walls_s=[r['wall_s'] for r in teacher], quant_blend_walls_s=[r['wall_s'] for r in blend],
           teacher_capture_total_s=round(sum(r['wall_s'] for r in teacher), 2),
           quant_blend_total_s=round(sum(r['wall_s'] for r in blend), 2),
           capture_total_s=round(sum(r['wall_s'] for r in teacher) + sum(r['wall_s'] for r in blend), 2),
           cal_zero_leakage=True, manifest_prompt_hash_disjoint=cal['manifest_prompt_hash_disjoint'],
           manifest_row_hash_disjoint=cal['manifest_row_hash_disjoint'],
           manifest_word8_shingle_disjoint=cal['manifest_word8_shingle_disjoint'],
           cal_datasets_disjoint=cal['cal_datasets_disjoint'],
           normalized_substring_checked=cal['normalized_substring_checked'],
           engram_cache_unique_rows=cache['n_unique_rows'], engram_cache_table_bytes=cache['table_bytes'],
           engram_cache_lut_bytes=cache['lut_bytes'], engram_cache_wall_s=cache['wall_s'],
           datasets=cal['datasets'], composition=cal['composition'])
with open(RES / 'fix2_meta117.jsonl', 'w') as f:
    f.write(json.dumps(rec, sort_keys=True) + '\n')
print(json.dumps(rec, indent=1, sort_keys=True))
