"""exp125: collect verified reference rows (existing full/v121/Mia/L25 baselines) into
exp_opt/exp_opt125/results JSONL with source file provenance hashes."""
import sys, json, hashlib
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3'); RES=ROOT/'exp_opt/exp_opt125/results'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=[]
    # full Mia-11 references (exp124 verified refs JSONL)
    src124=ROOT/'exp_opt/exp_opt124/results/step2_refs124.jsonl'
    h124=sha(src124)
    for l in open(src124):
        if not l.strip(): continue
        r=json.loads(l)
        out.append(dict(kind='ref125', ref_kind='full_mia11', model=r['model'], source_file=str(src124.relative_to(ROOT)),
                        source_sha256=h124, overall=r['overall'], per_domain=r.get('per_domain'),
                        model_path=r.get('model_path'), wall_s=r.get('wall_s'), peak_vram_gib=r.get('peak_vram_gib'),
                        mode=r.get('mode','full')))
    # L25 reference eval rows (exp124 same-harness fixed v123 old-NF4 eval)
    src_l25=ROOT/'exp_opt/exp_opt124/results/step3_l25_eval124.jsonl'; h25=sha(src_l25)
    for l in open(src_l25):
        if not l.strip(): continue
        r=json.loads(l)
        if r.get('kind')!='variant_run124': continue
        if r.get('label') in ('16_baseline','16_Mia_v2_L25'):
            role='v123_L25_baseline' if r['label']=='16_baseline' else 'Mia_v2_16GB_L25'
            out.append(dict(kind='ref125', ref_kind='l25_eval', role=role, label=r['label'], split=r['split'],
                            source_file=str(src_l25.relative_to(ROOT)), source_sha256=h25,
                            overall=r['overall'], per_domain=r.get('per_domain'),
                            assistant_tokens=r.get('assistant_tokens'), wall_s=r.get('wall_s')))
    # L25 hidden SQNR / RMS / stored-bytes references (exp124 step3 JSONL)
    src_l25log=ROOT/'exp_opt/exp_opt124/results/step3_l25_124.jsonl'; hlog=sha(src_l25log)
    for l in open(src_l25log):
        if not l.strip(): continue
        r=json.loads(l)
        k=r.get('kind')
        if k in ('l25_baseline124','l25_mia124','l25_sqnr124') and r.get('budget')==16:
            out.append(dict(kind='ref125', ref_kind='l25_quant_ref', source_file=str(src_l25log.relative_to(ROOT)),
                            source_sha256=hlog, orig_kind=k, budget=r.get('budget'), tag=r.get('tag'),
                            stored_bytes=r.get('stored_bytes'), spine_bytes=r.get('spine_bytes'),
                            mean_rms_pct=r.get('mean_rms_pct'), max_rms_pct=r.get('max_rms_pct'),
                            sqnr_db=r.get('sqnr_db'), hidden_rms_pct=r.get('hidden_rms_pct')))
    with open(RES/'refs125.jsonl','w') as f:
        for r in out: f.write(json.dumps(r,sort_keys=True)+'\n')
    print('wrote refs125',len(out))
if __name__=='__main__': main()
