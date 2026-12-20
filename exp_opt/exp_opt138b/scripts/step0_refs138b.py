"""exp138b: freeze forward references (Honkware + exp138 baseline) into exp138b results."""
from __future__ import annotations
import os, sys, json, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138b/scripts')]
import common138b as C
EXP138 = ROOT / 'exp_opt/exp_opt138/results'

def load(p): return [json.loads(l) for l in open(p) if l.strip()]

def main():
    out = C.RES / 'step0_refs138b.jsonl'
    if out.exists(): out.unlink()
    hs = load(EXP138 / 'step2_honk_speed138.jsonl')
    sha_h = hashlib.sha256((EXP138 / 'step2_honk_speed138.jsonl').read_bytes()).hexdigest()
    for r in hs:
        C.append(out, dict(kind='ref_honk_speed138b', ctx=r['ctx'], tok_s=r['heated_tok_s'],
                           ms_per_tok=r['ms_per_tok'], peak_vram_gib=r['peak_vram_gib'],
                           ttft_s=r['ttft_s'], source='exp138 results/step2_honk_speed138.jsonl', source_sha256=sha_h))
    be = load(EXP138 / 'step3_engine_bench138.jsonl')
    sha_b = hashlib.sha256((EXP138 / 'step3_engine_bench138.jsonl').read_bytes()).hexdigest()
    for r in be:
        if r.get('kind') == 'engine_k0_bench138' and r.get('repeat') == 'probe_zero_kv':
            C.append(out, dict(kind='ref_welq_k0_before138b', ctx=r['ctx'], tok_s=r['tok_s'],
                               ms_per_tok=r['ms_per_tok'], peak_reserved_gib=r['peak_reserved_gib'],
                               source='exp138 results/step3_engine_bench138.jsonl', source_sha256=sha_b))
    print('REFS 138B DONE', flush=True)

if __name__ == '__main__':
    main()
