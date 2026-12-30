"""exp162 Step 0: copy frozen exp159 eval/WT2/tokenizer assets and build full
zero-leakage index vs 42-conv eval suite + WikiText-2 raw test/validation/train."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import common162 as C


def copy_tree_files(src, dst, names):
    dst.mkdir(parents=True, exist_ok=True)
    for fn in names:
        a = Path(src) / fn
        b = Path(dst) / fn
        if a.exists() and (not b.exists() or b.stat().st_size != a.stat().st_size):
            shutil.copy2(a, b)
        assert b.exists(), b


def main():
    t0 = time.time(); out = C.RES / 'step0_prepare162.jsonl'; out.unlink(missing_ok=True)
    src_files = ('chat_template.jinja', 'config.json', 'configuration_nemochonk.py',
                 'generation_config.json', 'modeling_nemochonk.py', 'tekken.json',
                 'tokenizer.json', 'tokenizer_config.json')
    copy_tree_files(C.EXP159_WORK / 'src_root', C.SRC_ROOT, src_files)
    copy_tree_files(C.EXP159_WORK / 'eval_suite', C.EVAL,
                    ('eval_nemochonk_11domain.jsonl', 'manifest159.json', 'leak_index159.json'))
    copy_tree_files(C.EXP159_WORK / 'wt2', C.WT2,
                    ('wt2_slice.npz', 'manifest159.json', 'wikitext-2-raw-v1_test.parquet'))
    old_leak = json.load(open(C.EVAL / 'leak_index159.json'))
    eval_char64 = set(old_leak['eval_char64'])
    eval_prompt_hashes = set(old_leak['eval_prompt_hashes'])
    eval_text_hashes = set(old_leak['eval_text_hashes'])
    eval_ids_hashes = set(old_leak['eval_ids_hashes'])
    eval_content_hashes = set(old_leak.get('eval_content_hashes', []))
    eval_message_norm_hashes = set(old_leak.get('eval_message_norm_hashes', []))
    # Full WikiText-2 raw (test + validation + train) normalized 64-char shingles.
    from datasets import load_dataset
    wt2_char64 = set(); wt2_row_hashes = set(); split_stats = {}
    for split in ('test', 'validation', 'train'):
        ds = load_dataset(C.WT2_REPO, C.WT2_CONFIG, split=split, revision=C.WT2_REVISION)
        nrows = 0; chars = 0
        for row in ds:
            txt = str(row.get('text', '') or '')
            nrows += 1; chars += len(txt)
            if txt:
                wt2_char64 |= C.char64_set(txt)
                wt2_row_hashes.add(C.sha(txt))
                wt2_row_hashes.add(C.sha(C.norm_text(txt)))
        split_stats[split] = dict(rows=nrows, chars=chars)
        print(f'[prepare162] WT2 {split} rows={nrows} chars={chars}', flush=True)
    all_wt2_char64 = sorted(wt2_char64)
    leak = dict(kind='leak_index162',
                wt2_revision=C.WT2_REVISION,
                wt2_split_stats=split_stats,
                wt2_char64=all_wt2_char64,
                eval_char64=sorted(eval_char64),
                eval_prompt_hashes=sorted(eval_prompt_hashes),
                eval_text_hashes=sorted(eval_text_hashes),
                eval_ids_hashes=sorted(eval_ids_hashes),
                eval_content_hashes=sorted(eval_content_hashes),
                eval_message_norm_hashes=sorted(eval_message_norm_hashes),
                wt2_row_hashes=sorted(wt2_row_hashes),
                eval_char64_windows=len(eval_char64),
                wt2_char64_windows=len(wt2_char64))
    C.LEAK_INDEX.write_text(json.dumps(leak))
    ev_man = json.load(open(C.EVAL / 'manifest159.json'))
    wm = json.load(open(C.WT2 / 'manifest159.json'))
    rec = dict(kind='prepare162', eval_suite_sha256=ev_man['suite_sha256'],
               eval_manifest_sha256=C.sha256_file(C.EVAL / 'manifest159.json'),
               wt2_npz_sha256=wm['npz_sha256'],
               wt2_split_stats=split_stats,
               eval_char64_windows=len(eval_char64),
               wt2_char64_windows=len(wt2_char64),
               wt2_row_hash_count=len(wt2_row_hashes),
               leak_index_sha256=C.sha256_file(C.LEAK_INDEX),
               tokenizer_sha256=C.sha256_file(C.SRC_ROOT / 'tokenizer.json'),
               disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('PREPARE162 DONE', json.dumps(rec, sort_keys=True), flush=True)

if __name__ == '__main__':
    main()
