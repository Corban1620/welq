"""exp123: collect full Mia-11 reference model_run rows into exp_opt/exp_opt123/results/step2_refs123.jsonl.
Only copies records from verified earlier JSONL result files; provenance hashes recorded.
"""
from __future__ import annotations
import json, hashlib, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt123' / 'results'
SOURCES = [
    (ROOT / 'exp_opt/exp_opt118/results/step2_teacher_full118.jsonl', 'qwen4_bf16', 'full'),
    (ROOT / 'exp_opt/exp_opt118/results/step2_mia_full118.jsonl', 'mia_exl3_12gb', 'full'),
    (ROOT / 'exp_opt/exp_opt118/results/step2_welq_full118.jsonl', 'welq_qwen4_35b_12gb_v118', 'full'),
    (ROOT / 'exp_opt/exp_opt121/results/step2_welq_full121.jsonl', 'welq_v121', 'full'),
]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    out = []; seen = {}
    for src, model, mode in SOURCES:
        assert src.exists(), src
        found = None
        for line in open(src):
            if not line.strip(): continue
            r = json.loads(line)
            if r.get('kind') == 'model_run' and r.get('model') == model and r.get('mode') == mode:
                found = r; break
        assert found is not None, (src, model, mode)
        rec = dict(found)
        rec['ref_source_file'] = str(src.relative_to(ROOT))
        rec['ref_source_sha256'] = sha(src)
        out.append(rec)
        seen[model] = rec
        print('REF', model, 'KL', rec['overall']['kl_nats_per_token'], 'Top1',
              rec['overall']['top1_agreement_pct'], 'PPL', rec['overall']['quant_ppl'],
              'tokens', rec['overall']['assistant_tokens'])
    # common data provenance assertions
    data = {r.get('data_sha256') for r in out if r.get('data_sha256')}
    assert len(data) == 1, data
    toks = {r['overall']['assistant_tokens'] for r in out}
    assert toks == {116007}, toks
    dst = RES / 'step2_refs123.jsonl'
    with open(dst, 'w') as f:
        for r in out:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    print('wrote', dst, len(out), 'rows')

if __name__ == '__main__':
    main()
