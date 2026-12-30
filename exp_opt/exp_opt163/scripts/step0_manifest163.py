"""exp163 Step 0: read-only checkpoint metadata/checksum manifest baseline."""
from __future__ import annotations
import os, sys, json, time, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt163/scripts')]
import common163 as C


def meta_hashes(ck, names):
    out = {}
    for fn in names:
        p = Path(ck) / fn
        if p.exists():
            out[fn] = dict(bytes=int(p.stat().st_size), sha256=C.sha256_file(p))
    return out


def main():
    t0 = time.time(); out = C.RES / 'step0_manifest_base163.jsonl'; out.unlink(missing_ok=True)
    names = ('welq_config.json', 'SHA256SUMS', 'config.json', 'generation_config.json',
             'tokenizer.json', 'tekken.json', 'tokenizer_config.json', 'chat_template.jinja',
             'configuration_nemochonk.py')
    tiers = {}
    for t in C.TIERS:
        ck = C.CKPT[t]
        wcfg = json.loads((ck / 'welq_config.json').read_text())
        sums = ck / 'SHA256SUMS'
        entries = sum(1 for ln in sums.read_text().splitlines() if ln.strip())
        files = sorted(f for f in ck.iterdir() if f.is_file())
        tiers[t] = dict(
            path=str(ck), repo_relative=str(ck.relative_to(ROOT)),
            kind=wcfg.get('kind'), tier=wcfg.get('tier'),
            text_bytes=int(wcfg['total_text_bytes']),
            total_text_ceiling=int(wcfg['total_text_ceiling']),
            total_text_slack=int(wcfg['total_text_slack']),
            buckets=wcfg.get('buckets'),
            n_layers=int(wcfg.get('n_layers', 40)),
            file_count=len(files),
            disk_bytes=sum(int(f.stat().st_size) for f in files),
            sha256sums_entries=entries,
            metadata_hashes=meta_hashes(ck, names),
        )
    v146 = C.FROZEN146
    vw = json.loads((v146 / 'welq_config.json').read_text())
    v146_rec = dict(
        path=str(v146), repo_relative=str(v146.relative_to(ROOT)),
        kind=vw.get('kind'), text_bytes=int(vw['total_text_bytes']),
        total_text_ceiling=int(vw['total_text_ceiling']),
        total_text_slack=int(vw['total_text_slack']),
        buckets=vw.get('buckets'), n_layers=int(vw.get('n_layers', 40)),
        file_count=sum(1 for f in v146.iterdir() if f.is_file()),
        disk_bytes=sum(int(f.stat().st_size) for f in v146.iterdir() if f.is_file()),
        metadata_hashes=meta_hashes(v146, names),
    )
    dfl = C.DFLASH153
    dcfg = json.loads((dfl / 'welq_dflash2_int8_config.json').read_text())
    model_p = dfl / 'model_int8.safetensors'
    dfl_rec = dict(
        path=str(dfl), repo_relative=str(dfl.relative_to(ROOT)),
        format=dcfg.get('format'), source=dcfg.get('source'),
        model_bytes=int(model_p.stat().st_size),
        model_sha256=C.sha256_file(model_p),
        model_md5=hashlib.md5(model_p.read_bytes()).hexdigest(),
        config_sha256=C.sha256_file(dfl / 'welq_dflash2_int8_config.json'),
        config_recorded_sha256=dcfg.get('sha256'),
    )
    rec = dict(kind='manifest_base163', locked_tiers=tiers, v146=v146_rec,
               dflash2_int8=dfl_rec, wall_s=round(time.time() - t0, 2),
               disk_free_gib=C.disk_free_gib())
    C.append(out, rec)
    print('MANIFEST_BASE163 DONE', json.dumps({k: rec[k] for k in ('disk_free_gib', 'wall_s')}), flush=True)

if __name__ == '__main__':
    main()
