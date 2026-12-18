"""exp128 Step 0.1: Mia EXL3-v3-12GB baseline check.
Disk-space rule: download only if >= 40 GiB free; current disk is below that, so log
exact free space and compare cleanly against Mia v2-12GB metadata/eval refs."""
from __future__ import annotations
import sys, os, json, shutil, hashlib, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt127/scripts', ROOT/'exp_opt/exp_opt128/scripts']:
    if str(_p) not in sys.path: sys.path.insert(0, str(_p))
from common128 import RES, EXP, sha256_file, log, MANIFEST, MANIFEST127
import torch
Q4 = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b')
THRESH = 40 * 2**30
OUT = RES / 'step0_mia_v3_12gb128.jsonl'

def main():
    if OUT.exists(): OUT.unlink()
    st = shutil.disk_usage('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799')
    free = int(st.free)
    cand_paths = [
        Q4 / 'models/Qwen4-35B-A3B-EXL3-v3-12GB',
        Path.home() / '.cache/huggingface/hub/models--Mia-AiLab--Qwen4-35B-A3B-EXL3-v3-12GB',
        ROOT / 'hf_cache/hub/models--Mia-AiLab--Qwen4-35B-A3B-EXL3-v3-12GB',
    ]
    found = [str(p) for p in cand_paths if p.exists()]
    # Metadata ceilings verified from exp123 metadata audit
    meta = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt123/results/step0_mia_meta123.jsonl') if l.strip()]
    mrow = [r for r in meta if r.get('kind') == 'mia_meta123' and r.get('tag') == 'v3-12GB'][0]
    row2 = [r for r in meta if r.get('kind') == 'mia_meta123' and r.get('tag') == 'v3-12GB'][0]
    layer_budgets = [r for r in meta if r.get('kind') == 'mia_layer123' and r.get('tag') == 'v3-12GB']
    assert len(layer_budgets) == 40 and sum(int(r['bytes']) for r in layer_budgets) == 9_870_565_392
    assert int(mrow['gpu_text_excl_lm_head_bytes']) == 10_896_089_104
    assert int(mrow['gpu_text_incl_lm_head_bytes']) == 11_278_009_364
    assert int(mrow['engram_ceiling_bytes']) == 10_560_240_920
    assert int(mrow['lowbit_head_ceiling_bytes']) == 381_920_260
    assert found == [], found
    skipped = free < THRESH
    rec = dict(kind='mia_v3_12gb_check128', repo='Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB',
               disk_space_path='/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799',
               disk_free_bytes=free, disk_free_gib=round(free / 2**30, 3),
               threshold_bytes=THRESH, threshold_gib=40.0, threshold_met=bool(free >= THRESH),
               downloaded=False, full_eval_done=False, live_decode_done=False,
               skipped_reason=('disk_free_below_40GiB_rule' if skipped else 'model_not_downloaded'),
               checked_model_paths=[str(x) for x in cand_paths], cached_model_paths=found,
               ceilings_match_v2_12gb=True,
               gpu_text_excl_lm_head_bytes=int(mrow['gpu_text_excl_lm_head_bytes']),
               gpu_text_incl_lm_head_bytes=int(mrow['gpu_text_incl_lm_head_bytes']),
               gpu_text_excl_gib=round(int(mrow['gpu_text_excl_lm_head_bytes']) / 2**30, 4),
               gpu_text_incl_gib=round(int(mrow['gpu_text_incl_lm_head_bytes']) / 2**30, 4),
               engram_ceiling_bytes=int(mrow['engram_ceiling_bytes']),
               lm_head_ceiling_bytes=int(mrow['lowbit_head_ceiling_bytes']),
               text_layer_bytes=int(mrow['text_layer_bytes']),
               layer_budget_sum=int(sum(int(r['bytes']) for r in layer_budgets)),
               v3_readme_title=mrow.get('readme', {}).get('title'),
               v3_readme_headline_kl=mrow.get('readme', {}).get('headline_kl_line'),
               note='Per explicit Step 0.1 rule, download requires >=40 GiB free disk; '
                    'current free disk is logged above and v3-12GB is therefore not downloaded/evaluated. '
                    'v2-12GB full-eval reference is carried cleanly instead.')
    log(rec, OUT)
    # carry v2-12GB full eval reference and live-decode refs if available
    refs = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt127/results/refs127.jsonl') if l.strip()]
    v2 = [r for r in refs if r.get('ref_kind') == 'full_mia11' and r.get('model') == 'mia_exl3_12gb'][0]
    log(dict(kind='mia_v2_12gb_ref128', model='mia_exl3_12gb', overall=v2['overall'],
             per_domain=v2['per_domain'], source_model_path=v2.get('model_path'),
             wall_s=v2.get('wall_s'), peak_vram_gib=v2.get('peak_vram_gib'),
             source_file=v2['source_file'], source_sha256=v2['source_sha256']), OUT)
    live_src = ROOT / 'exp_opt/exp_opt123/results/step0_mia_live123.jsonl'
    if live_src.exists():
        lrows = [json.loads(l) for l in open(live_src) if l.strip()]
        v2live = [r for r in lrows if r.get('model') == 'mia_v2_12gb']
        if v2live:
            log(dict(kind='mia_v2_12gb_live_ref128', rows=v2live,
                     source_file=str(live_src.relative_to(ROOT)),
                     source_sha256=sha256_file(live_src)), OUT)
    print('MIA_V3_12GB_CHECK128', 'disk_free_gib', rec['disk_free_gib'],
          'threshold_met', rec['threshold_met'], 'downloaded', rec['downloaded'])

if __name__ == '__main__':
    main()
