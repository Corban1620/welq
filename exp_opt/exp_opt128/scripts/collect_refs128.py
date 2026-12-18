"""exp128: collect verified full Mia-11 reference rows (BF16 teacher, Mia v2-12GB,
Mia v3-12GB if evaluated in step0, v121) into results/refs128.jsonl with source
provenance hashes; v128 itself is added later from step2_eval128.jsonl."""
import sys, json, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt128/results'
RES.mkdir(parents=True, exist_ok=True)


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    out = []
    src125 = ROOT / 'exp_opt/exp_opt125/results/refs125.jsonl'
    h125 = sha(src125)
    want = {'qwen4_bf16', 'mia_exl3_12gb', 'welq_v121'}
    for l in open(src125):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('ref_kind') == 'full_mia11' and r.get('model') in want:
            out.append(dict(kind='ref128', ref_kind='full_mia11', model=r['model'],
                            source_file=str(src125.relative_to(ROOT)), source_sha256=h125,
                            overall=r['overall'], per_domain=r.get('per_domain'),
                            model_path=r.get('model_path'), wall_s=r.get('wall_s'),
                            peak_vram_gib=r.get('peak_vram_gib'), mode=r.get('mode', 'full')))
    assert {r['model'] for r in out} == want, {r['model'] for r in out}
    # carry v121+WELQ-Engram-v2 diagnostic reference (context only)
    src_v121v2 = ROOT / 'exp_opt/exp_opt125/results/step0_v121_engram_full.jsonl'
    h = sha(src_v121v2)
    for l in open(src_v121v2):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get('kind') == 'model_run' and r.get('model') == 'v121_engram_v2' and r.get('mode') == 'full':
            out.append(dict(kind='ref128', ref_kind='full_mia11_context', model='v121_engram_v2',
                            source_file=str(src_v121v2.relative_to(ROOT)), source_sha256=h,
                            overall=r['overall'], per_domain=r.get('per_domain'),
                            model_path=r.get('model_path'), wall_s=r.get('wall_s'),
                            peak_vram_gib=r.get('peak_vram_gib'), mode='full'))
            break
    # record Mia v3-12GB disk-skip status row for transparent comparison
    m3 = [json.loads(l) for l in open(RES / 'step0_mia_v3_12gb128.jsonl') if l.strip()]
    chk = next(r for r in m3 if r.get('kind') == 'mia_v3_12gb_check128')
    out.append(dict(kind='ref128', ref_kind='full_mia11_unmeasured', model='mia_v3_12gb',
                    source_file='exp_opt/exp_opt128/results/step0_mia_v3_12gb128.jsonl',
                    source_sha256=sha(RES / 'step0_mia_v3_12gb128.jsonl'),
                    overall=None, per_domain=None, mode='full',
                    skipped_reason=chk['skipped_reason'],
                    disk_free_gib=chk['disk_free_gib'],
                    disk_free_bytes=chk['disk_free_bytes'],
                    threshold_gib=chk['threshold_gib'],
                    ceilings_match_v2_12gb=chk['ceilings_match_v2_12gb']))
    with open(RES / 'refs128.jsonl', 'w') as f:
        for r in out: f.write(json.dumps(r, sort_keys=True) + '\n')
    print('wrote refs128', len(out), [r['model'] for r in out])


if __name__ == '__main__':
    main()
