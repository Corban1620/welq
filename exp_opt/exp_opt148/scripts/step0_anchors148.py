"""exp148 Step 0: freeze exp142/exp138 reference anchors into exp148 results."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import common148 as C

def rd(p): return [json.loads(l) for l in open(p) if l.strip()]

def main():
    out = C.RES / 'step0_anchor148.jsonl'
    if out.exists(): out.unlink()
    # exp138 Honkware EXL3 baselines
    for r in rd(ROOT / 'exp_opt/exp_opt138/results/step2_honk_speed138.jsonl'):
        C.append(out, dict(kind='honkware_anchor148', ctx=r['ctx'], heated_tok_s=r['heated_tok_s'],
                           peak_vram_gib=r['peak_vram_gib'], source='exp138/step2_honk_speed138'))
    # exp142 final before-engine numbers
    for r in rd(ROOT / 'exp_opt/exp_opt142/results/bench_full142_final.jsonl'):
        if r.get('kind') == 'bench_k0_142':
            C.append(out, dict(kind='before_k0_148', ctx=r['ctx'], gpu_ms=r['gpu_ms'],
                               wall_ms=r['wall_ms'], tok_s_live=r['tok_s_live'],
                               source='exp142/bench_full142_final'))
        elif r.get('kind') == 'bench_mr_142':
            C.append(out, dict(kind='before_mr_148', MR=r['MR'], ctx=r['ctx'], gpu_ms=r['gpu_ms'],
                               source='exp142/bench_full142_final'))
        elif r.get('kind') == 'bench_draft_142':
            C.append(out, dict(kind='before_draft_148', ctx=r['ctx'], gpu_ms=r['gpu_ms'],
                               wall_ms=r['wall_ms'], source='exp142/bench_full142_final'))
    # exp142 baseline profiles (before exp148 edits)
    for r in rd(ROOT / 'exp_opt/exp_opt142/results/step1_profile142.jsonl'):
        if r.get('kind') == 'profile_mr8_142':
            C.append(out, dict(kind='before_profile_mr8_148', ctx=r['ctx'], gpu_ms=r['gpu_ms'], cats=r['cats']))
        elif r.get('kind') == 'profile_draft_142':
            C.append(out, dict(kind='before_profile_draft_148', ctx=r['ctx'], draft_wall_ms=r['draft_wall_ms'],
                               draft_gpu_ms=r['draft_gpu_ms'], cats=r['cats']))
    print('[anchor148] rows', sum(1 for _ in open(out)), flush=True)
if __name__ == '__main__': main()
