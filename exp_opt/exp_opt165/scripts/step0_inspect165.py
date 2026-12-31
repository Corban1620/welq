"""exp165 Step 0: inspect frozen Muse-Glimmer assets, engine symbols and exp148 baseline."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt165/scripts')]
import common165 as C


def main():
    out = C.RES / 'step0_inspect165.jsonl'
    if out.exists(): out.unlink()
    # checkpoint / assistant identity
    wc = json.load(open(C.CKPT / 'welq_config.json'))
    tc = wc['text_config']
    rec = dict(kind='inspect_assets165', checkpoint=str(C.CKPT), checkpoint_family=wc.get('model_family'),
               layers=tc['num_hidden_layers'], hidden=tc['hidden_size'], inter=tc['intermediate_size'],
               heads=tc['num_attention_heads'], kv_heads=tc['num_key_value_heads'],
               vocab=tc['vocab_size'], layer_types=wc['text_config']['layer_types'],
               assistant=str(C.ASSIST), assistant_bytes=C.ASSIST.stat().st_size,
               assistant_sha256=C.sha256_file(C.ASSIST),
               checkpoint_sha256sums=C.verify_sha256sums(C.CKPT),
               disk_free_gib=C.disk_free_gib(), zero_downloads=True)
    C.append(out, rec)
    # exp148 baseline aggregates and profile
    base_rows = C.rows(C.EXP148 / 'results/step3_bench148.jsonl')
    base8 = C.rows(C.EXP148 / 'results/step3_bench8192_148.jsonl')
    agg = [r for r in base_rows if r.get('kind') == 'bench_agg148' and r.get('domain') == 'Overall']
    agg8 = [r for r in base8 if r.get('kind') == 'bench_agg148' and r.get('domain') == 'Overall']
    for r in agg + agg8:
        rec2=dict(r); rec2['kind']='baseline_exp148_agg'; C.append(out, rec2)
    prof = C.rows(C.EXP148 / 'results/step0_profile148.jsonl')
    for r in prof:
        if r.get('kind') in ('profile_mr8_148', 'profile_k0_148'):
            rec3=dict(r); rec3['kind']='baseline_exp148_profile'; C.append(out, rec3)
    # source symbols before exp165 edits
    eng = (ROOT / 'welq/engine/muse_engine.py').read_text()
    df = (ROOT / 'welq/engine/muse_dflash2.py').read_text()
    sym = dict(kind='inspect_source165',
               has_mr16_fallback='if int(MR) == 16 and (dm.get(\'direct\')' in eng,
               has_staged=False, has_lookup='LookupEngine' in df,
               has_breakeven='breakeven' in df, has_m100=False,
               df_capture_mr16='capture_mr_graphs((2, 4, 8, 16)' in df,
               engine_sha256=C.sha256_file(ROOT / 'welq/engine/muse_engine.py'),
               dflash_sha256=C.sha256_file(ROOT / 'welq/engine/muse_dflash2.py'))
    C.append(out, sym)
    print('INSPECT165 DONE', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
