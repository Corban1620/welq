"""exp117 Step0 Engram baseline mystery structural check + 2-line result record."""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from safetensors import safe_open
RES = ROOT / 'exp_opt/exp_opt117' / 'results'
refs = [json.loads(l) for l in open(RES / 'refs117.jsonl') if l.strip()]
runs = {r['model']: r for r in refs if r.get('kind') == 'model_run'}
eng = runs['mia_engram_only']; l03 = runs['mia_l0_3_only']; plus = runs['mia_l0_3_plus_engram']
kl_eng = eng['overall']['kl_nats_per_token']; kl_l03 = l03['overall']['kl_nats_per_token']; kl_plus = plus['overall']['kl_nats_per_token']
assert eng['overall']['assistant_tokens'] == l03['overall']['assistant_tokens'] == plus['overall']['assistant_tokens'] == 15766
# structural checks
ple_keys = []
for li in range(4):
    p = ROOT / f'exp_opt/exp_opt116/work/mia_l0_3_overrides/layer{li}.safetensors'
    with safe_open(str(p), framework='pt', device='cpu') as fh:
        for k in fh.keys():
            if '.ple.' in k or 'ngram' in k or k.startswith('ple') or 'ple_' in k:
                ple_keys.append((li, k))
assert not ple_keys, ple_keys
mia_meta = json.load(open(ROOT / 'exp_opt/exp_opt116/work/mia_engram_compact_smoke/meta.json'))
bf16_meta = json.load(open(ROOT / 'exp_opt/exp_opt115/work/engram_compact_smoke115/meta.json'))
assert mia_meta['kind'] == 'mia_engram_compact' and bf16_meta['kind'] == 'engram_compact_smoke'
def sha_head(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f: h.update(f.read(n))
    return h.hexdigest()
mia_h = sha_head(ROOT / 'exp_opt/exp_opt116/work/mia_engram_compact_smoke/table.npy')
bf16_h = sha_head(ROOT / 'exp_opt/exp_opt115/work/engram_compact_smoke115/table.npy')
assert mia_h != bf16_h
# exp116 refs for Mia standalone Engram isolation eval
eng_lm = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt116/results/step1_engram_eval116.jsonl') if l.strip()]
eng_lm = [r for r in eng_lm if r.get('model') == 'mia_engram_only_lm'][0]
assert eng_lm['compact_engram'] == 'exp_opt/exp_opt116/work/mia_engram_compact_smoke' and eng_lm.get('override_dir') is None
assert abs(eng_lm['overall']['kl_nats_per_token'] - kl_eng) < 1e-15
delta_plus = kl_plus - kl_l03
naive_additive = kl_eng + kl_l03
rec = dict(kind='engram_baseline_mystery', n_ple_keys_mia_l0_3=0,
           mia_engram_compact_kind=mia_meta['kind'], bf16_compact_kind=bf16_meta['kind'],
           compact_tables_differ=bool(mia_h != bf16_h),
           mia_engram_only_overrides_none=True,
           kl_mia_engram_only=kl_eng, kl_mia_l0_3_only=kl_l03, kl_mia_l0_3_plus_engram=kl_plus,
           delta_engram_added_to_l0_3=delta_plus,
           naive_additive_kl=naive_additive, naive_overpredicts_by=naive_additive - kl_plus,
           delta_over_standalone=delta_plus / kl_eng,
           explanation='Engram table errors and L0-L3 layer errors are not additive in KL(p||q): cross terms largely cancel, so adding Mia Engram on top of L0-L3 adds only 0.000844 KL (4.7% of standalone 0.017879) while standalone adds 0.017879; L0-L3 overrides contain zero .ple./ngram keys (Engram swap is isolated to the compact table).')
with open(RES / 'engram_mystery117.jsonl', 'w') as f:
    f.write(json.dumps(rec, sort_keys=True) + '\n')
print(json.dumps(rec, indent=1, sort_keys=True))
