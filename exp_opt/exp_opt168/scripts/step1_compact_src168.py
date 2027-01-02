"""exp168: compact the BF16 source to the ~5 GB needed by MTP/finalize/Stage3,
then purge the remaining 67 GB source shards (run after teacher cache is verified)."""
from __future__ import annotations
import os, sys, json, shutil, time
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import common168 as C
from safetensors import safe_open
from safetensors.torch import save_file

def main():
    t0 = time.time()
    src = C.SRC; dst = C.WORK / 'src_compact'
    if dst.exists(): shutil.rmtree(dst)
    dst.mkdir(parents=True)
    wm = json.load(open(src / 'model.safetensors.index.json'))['weight_map']
    need = [k for k in wm if k in ('model.language_model.embed_tokens.weight',
                                   'model.language_model.norm.weight', 'lm_head.weight')
            or k.startswith('model.visual.')]
    out = {}
    by_shard = {}
    for k in need: by_shard.setdefault(wm[k], []).append(k)
    for sh, keys in by_shard.items():
        with safe_open(str(src / sh), framework='pt', device='cpu') as fh:
            for k in keys: out[k] = fh.get_tensor(k).clone()
    save_file(out, str(dst / 'model.safetensors'))
    new_wm = {k: 'model.safetensors' for k in out}
    total = int((dst / 'model.safetensors').stat().st_size)
    (dst / 'model.safetensors.index.json').write_text(json.dumps(
        {'metadata': {'total_size': total}, 'weight_map': new_wm}, indent=1))
    for fn in ('config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
               'preprocessor_config.json', 'processor_config.json', 'video_preprocessor_config.json'):
        if (C.SRC_ROOT / fn).exists(): shutil.copy2(C.SRC_ROOT / fn, dst / fn)
        elif (src / fn).exists(): shutil.copy2(src / fn, dst / fn)
    os.replace(src / 'model-mtp.safetensors', dst / 'model-mtp.safetensors')
    # swap
    old = C.WORK / 'src_old_tmp'
    if old.exists(): shutil.rmtree(old)
    src.rename(old); dst.rename(src)
    shutil.rmtree(old)
    free = C.disk_free_gib()
    rec = dict(kind='compact_src168', n_tensors=len(out), bytes_text=int(total),
               mtp_bytes=int((src / 'model-mtp.safetensors').stat().st_size),
               src_dir_mib=round(sum(p.stat().st_size for p in src.rglob('*') if p.is_file()) / 2**20, 2),
               old_source_purged=True, disk_free_gib=free, wall_s=round(time.time() - t0, 1))
    C.append(C.RES / 'step1_compact_src168.jsonl', rec)
    print('COMPACT_SRC168 DONE', json.dumps(rec), flush=True)

if __name__ == '__main__':
    main()
