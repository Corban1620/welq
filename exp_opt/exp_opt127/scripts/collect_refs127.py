"""exp127: collect verified full Mia-11 reference rows into results/refs127.jsonl with
source provenance hashes (copied read-only from exp125 refs + exp126 engine refs)."""
import sys, json, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt127/results'
RES.mkdir(parents=True, exist_ok=True)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = []
    src125 = ROOT / 'exp_opt/exp_opt125/results/refs125.jsonl'
    h125 = sha(src125)
    for l in open(src125):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('ref_kind') == 'full_mia11':
            out.append(dict(kind='ref127', ref_kind='full_mia11', model=r['model'],
                            source_file=str(src125.relative_to(ROOT)), source_sha256=h125,
                            overall=r['overall'], per_domain=r.get('per_domain'),
                            model_path=r.get('model_path'), wall_s=r.get('wall_s'),
                            peak_vram_gib=r.get('peak_vram_gib'), mode=r.get('mode', 'full')))
    # add v125 full Mia-11 row (exp125 verified final eval)
    src125_eval = ROOT / 'exp_opt/exp_opt125/results/step2_eval125.jsonl'
    h125_eval = sha(src125_eval)
    r125 = None
    for l in open(src125_eval):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('kind') == 'model_run' and r.get('model') == 'welq_v125' and r.get('mode') == 'full':
            r125 = r; break
    assert r125 is not None
    out.append(dict(kind='ref127', ref_kind='full_mia11', model='welq_v125',
                    source_file=str(src125_eval.relative_to(ROOT)), source_sha256=h125_eval,
                    overall=r125['overall'], per_domain=r125.get('per_domain'),
                    model_path=r125.get('model_path'), wall_s=r125.get('wall_s'),
                    peak_vram_gib=r125.get('peak_vram_gib'), mode='full'))
    with open(RES / 'refs127.jsonl', 'w') as f:
        for r in out: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('wrote refs127', len(out), [r['model'] for r in out])


if __name__ == '__main__':
    main()
