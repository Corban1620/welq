#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
source exp_opt/exp_opt1/configs/baseline.env
PY=exp_opt/exp_opt1/.venv/bin/python
export PYTHONPATH="$ROOT/exp_opt/exp_opt115/work/pydeps"
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
# free calibration hidden-state/hessian working set (keep results)
"$PY" - <<'PY'
import shutil,os
for p in ['exp_opt/exp_opt116/work/hessians116','exp_opt/exp_opt116/work/hstate116']:
    if os.path.exists(p): shutil.rmtree(p)
print('freed hessians')
PY
# build compact NF4 cal table for combined layer SQNR diagnostics
"$PY" exp_opt/exp_opt116/scripts/build_welq_engram_cal116.py > exp_opt/exp_opt116/work/build_nf4_cal.log 2>&1
# per-layer output SQNR (six modes)
"$PY" exp_opt/exp_opt116/scripts/layer_sqnr116.py --label mia_l0_3_only --override-dir exp_opt/exp_opt116/work/mia_l0_3_overrides --compact-engram exp_opt/exp_opt115/work/engram_compact115 > exp_opt/exp_opt116/work/sqnr_mia_only.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/layer_sqnr116.py --label mia_l0_3_plus_engram --override-dir exp_opt/exp_opt116/work/mia_l0_3_overrides --compact-engram exp_opt/exp_opt116/work/mia_engram_compact_cal > exp_opt/exp_opt116/work/sqnr_mia_plus.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/layer_sqnr116.py --label welq_unif20 --override-dir exp_opt/exp_opt116/work/overrides116/unif20 --compact-engram exp_opt/exp_opt115/work/engram_compact115 > exp_opt/exp_opt116/work/sqnr_unif_bf.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/layer_sqnr116.py --label welq_mix1p --override-dir exp_opt/exp_opt116/work/overrides116/mix1p --compact-engram exp_opt/exp_opt115/work/engram_compact115 > exp_opt/exp_opt116/work/sqnr_mix_bf.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/layer_sqnr116.py --label welq_unif20_engram_nf4 --override-dir exp_opt/exp_opt116/work/overrides116/unif20 --compact-engram exp_opt/exp_opt116/work/welq_engram_nf4_cal > exp_opt/exp_opt116/work/sqnr_unif_nf4.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/layer_sqnr116.py --label welq_mix1p_engram_nf4 --override-dir exp_opt/exp_opt116/work/overrides116/mix1p --compact-engram exp_opt/exp_opt116/work/welq_engram_nf4_cal > exp_opt/exp_opt116/work/sqnr_mix_nf4.log 2>&1
# Step1 consistent re-evals (new Sym4 table + Mia Engram with layer-major eval)
: > /tmp/opencode/step1_new116.jsonl
"$PY" exp_opt/exp_opt116/scripts/eval_smoke116.py --model-label mia_engram_only_lm --compact-engram exp_opt/exp_opt116/work/mia_engram_compact_smoke --out /tmp/opencode/step1_new116.jsonl > exp_opt/exp_opt116/work/eval_mia_engram_lm.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/eval_smoke116.py --model-label welq_engram_sym4 --compact-engram exp_opt/exp_opt116/work/welq_engram_sym4_smoke --out /tmp/opencode/step1_new116.jsonl > exp_opt/exp_opt116/work/eval_engram_sym4_new.log 2>&1
"$PY" - <<'PY'
import json
old=[json.loads(l) for l in open('exp_opt/exp_opt116/results/step1_engram_eval116.jsonl') if l.strip()]
nf4=[r for r in old if r.get('model')=='welq_engram_nf4']
new=[json.loads(l) for l in open('/tmp/opencode/step1_new116.jsonl') if l.strip()]
with open('exp_opt/exp_opt116/results/step1_engram_eval116.jsonl','w') as f:
    for r in nf4+new: f.write(json.dumps(r,sort_keys=True)+'\n')
print('step1 eval records', [r['model'] for r in nf4+new])
PY
# Step2 four head-to-head evals
: > exp_opt/exp_opt116/results/step2_eval116.jsonl
"$PY" exp_opt/exp_opt116/scripts/eval_smoke116.py --model-label welq_l0_3_unif20_bf16engram --override-dir exp_opt/exp_opt116/work/overrides116/unif20 --compact-engram exp_opt/exp_opt115/work/engram_compact_smoke115 --out exp_opt/exp_opt116/results/step2_eval116.jsonl > exp_opt/exp_opt116/work/eval_unif20_bf.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/eval_smoke116.py --model-label welq_l0_3_mix1p_bf16engram --override-dir exp_opt/exp_opt116/work/overrides116/mix1p --compact-engram exp_opt/exp_opt115/work/engram_compact_smoke115 --out exp_opt/exp_opt116/results/step2_eval116.jsonl > exp_opt/exp_opt116/work/eval_mix1p_bf.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/eval_smoke116.py --model-label welq_l0_3_unif20_engram_nf4 --override-dir exp_opt/exp_opt116/work/overrides116/unif20 --compact-engram exp_opt/exp_opt116/work/welq_engram_nf4_smoke --out exp_opt/exp_opt116/results/step2_eval116.jsonl > exp_opt/exp_opt116/work/eval_unif20_nf4.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/eval_smoke116.py --model-label welq_l0_3_mix1p_engram_nf4 --override-dir exp_opt/exp_opt116/work/overrides116/mix1p --compact-engram exp_opt/exp_opt116/work/welq_engram_nf4_smoke --out exp_opt/exp_opt116/results/step2_eval116.jsonl > exp_opt/exp_opt116/work/eval_mix1p_nf4.log 2>&1
"$PY" exp_opt/exp_opt116/scripts/make_tables116.py > exp_opt/exp_opt116/work/make_tables116.log 2>&1
echo POSTQUANT116_DONE
