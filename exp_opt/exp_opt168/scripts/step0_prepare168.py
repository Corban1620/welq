"""exp168 Step 0: source metadata audit, canonical Sage-A1.5 formatter/eval suite, WT2 slice, leak index."""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, re, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import common168 as C


def main():
    t0 = time.time()
    out = C.RES / 'step0_prepare168.jsonl'
    if out.exists(): out.unlink()
    # 0. source metadata audit
    cfg = json.load(open(C.SRC / 'config.json'))
    tc = cfg['text_config']
    wm = json.load(open(C.SRC / 'model.safetensors.index.json'))['weight_map']
    shards = sorted(set(wm.values()))
    n_layers = int(tc['num_hidden_layers'])
    layer_types = tc['layer_types']
    assert len(layer_types) == n_layers == 40
    assert layer_types.count('linear_attention') == 30 and layer_types.count('full_attention') == 10
    mt_layers = [int(k.split('.')[2]) for k in wm if k.startswith('mtp.layers.')]
    assert sorted(set(mt_layers)) == [0]
    vis_blocks = sorted({int(k.split('.')[3]) for k in wm if k.startswith('model.visual.blocks.')})
    assert vis_blocks == list(range(27)), len(vis_blocks)
    missing = [s for s in shards if not (C.SRC / s).exists() or (C.SRC / s).stat().st_size == 0]
    assert not missing, missing[:4]
    total_bytes = sum((C.SRC / s).stat().st_size for s in shards if (C.SRC / s).exists())
    tok_json = C.SRC / 'tokenizer.json'
    assert tok_json.exists() and tok_json.stat().st_size > 1_000_000
    # copy tokenizer/meta into src_root for model dir metadata
    C.SRC_ROOT.mkdir(parents=True, exist_ok=True)
    for fn in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja',
               'preprocessor_config.json', 'processor_config.json', 'video_preprocessor_config.json',
               'model.safetensors.index.json'):
        src = C.SRC / fn; dst = C.SRC_ROOT / fn
        if src.exists() and (not dst.exists() or dst.stat().st_size != src.stat().st_size):
            shutil.copy2(src, dst)
    tok = C.load_tok(C.SRC_ROOT)
    meta = dict(kind='source_meta168', repo='InternScience/Sage-A1.5', revision='0e3205cf441cf01df0c0d238cc4738d0e43b4ca7',
                architectures=cfg['architectures'], model_type=cfg['model_type'],
                num_hidden_layers=n_layers, layer_types=layer_types,
                n_linear=30, n_full=10, full_attention_interval=tc.get('full_attention_interval'),
                hidden_size=tc['hidden_size'], moe_intermediate_size=tc['moe_intermediate_size'],
                shared_expert_intermediate_size=tc['shared_expert_intermediate_size'],
                num_experts=tc['num_experts'], num_experts_per_tok=tc['num_experts_per_tok'],
                vocab_size=tc['vocab_size'], eos=tc['eos_token_id'], max_position_embeddings=tc['max_position_embeddings'],
                mtp_num_hidden_layers=tc.get('mtp_num_hidden_layers', 0),
                mtp_keys=sum(1 for k in wm if k.startswith('mtp.')),
                vision_depth=len(vis_blocks), vision_keys=sum(1 for k in wm if k.startswith('model.visual.')),
                n_keys=len(wm), n_shards=len(shards), total_shard_bytes=total_bytes,
                tokenizer_sha256=C.sha256_file(tok_json), config_sha256=C.sha256_file(C.SRC / 'config.json'),
                chat_template_sha256=C.sha256_file(C.SRC / 'chat_template.jinja'),
                tokenizer_config_sha256=C.sha256_file(C.SRC / 'tokenizer_config.json'),
                special_tokens={s: int(tok.convert_tokens_to_ids(s)) for s in
                                ('<|im_start|>', '<|im_end|>', '<|endoftext|>', '<tool_call>', '</tool_call>',
                                 '<tool_response>', '</tool_response>', ' thinking', ' response',
                                 '<|vision_start|>', '<|image_pad|>', '<|vision_end|>') if tok.convert_tokens_to_ids(s) is not None},
                disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 1))
    C.append(out, meta)
    print('[prepare168] meta', json.dumps({k: meta[k] for k in ('n_shards','total_shard_bytes','special_tokens')}, sort_keys=True), flush=True)

    # 1. evalsuite: convert legacy Mia-11 to canonical Sage messages/tools and encode
    convs = [json.loads(l) for l in open(C.MIA11) if l.strip()]
    assert len(convs) == 160
    recs = []
    dom_stats = collections.defaultdict(lambda: [0, 0, 0])
    for c in convs:
        msgs, tools = C.convert_legacy_messages(c['messages'])
        enc = C.encode_sage_conversation(tok, msgs, tools=tools, enable_thinking=True,
                                         preserve_thinking=False, verification=False)
        nt = len(enc['tpos'])
        if nt <= 0:
            raise RuntimeError(f"no assistant tokens {c['id']}")
        recs.append(dict(id=c['id'], domain=c['domain'], messages=msgs, tools=tools,
                         ids=enc['input_ids'], mask=enc['assistant_mask'], tpos=enc['tpos'],
                         prompt_sha256=enc['prompt_sha256'], text=enc['text'],
                         assistant_tokens=nt, old_assistant_tokens=int(c.get('assistant_tokens', 0)),
                         n_tokens=len(enc['input_ids'])))
        ds = dom_stats[c['domain']]
        ds[0] += 1; ds[1] += nt; ds[2] += int(c.get('assistant_tokens', 0))
    ev_path = C.EVAL / 'eval_sage_a15_11domain.jsonl'
    with open(ev_path, 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    suites = {}
    for r in recs:
        suites.setdefault(r['domain'], []).append(r)
    dom_rows = {d: dict(conversations=len(rs), assistant_tokens=sum(x['assistant_tokens'] for x in rs),
                        old_assistant_tokens=sum(x['old_assistant_tokens'] for x in rs))
                for d, rs in sorted(suites.items())}
    man = dict(kind='eval_sage_a15_11domain', name='canonical Sage-A1.5 11-domain assistant-token suite',
               n_conversations=len(recs), n_domains=len(dom_rows),
               assistant_tokens=sum(r['assistant_tokens'] for r in recs),
               old_assistant_tokens=sum(r['old_assistant_tokens'] for r in recs),
               per_domain=dom_rows, manifest_source_sha256=C.sha256_file(C.MIA11),
               eval_file=ev_path.name, eval_file_sha256=C.sha256_file(ev_path),
               formatter='welq.chat.sage_a15', tokenizer_sha256=meta['tokenizer_sha256'])
    (C.EVAL / 'manifest168.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    print('[prepare168] eval suite', json.dumps({k: man[k] for k in ('n_conversations','n_domains','assistant_tokens','old_assistant_tokens')}), flush=True)

    # 2. WT2 slice: raw test text joined by \n\n, first 32 x 2048 Sage tokens
    import pyarrow.parquet as pq
    pq_path = C.WT2 / 'wikitext-2-raw-v1_test.parquet'
    src_pq = ROOT / 'exp_opt/exp_opt159/work/wt2/wikitext-2-raw-v1_test.parquet'
    if not pq_path.exists():
        shutil.copy2(src_pq, pq_path)
    texts = pq.read_table(pq_path).column('text').to_pylist()
    text_all = '\n\n'.join(texts)
    ids_all = [int(x) for x in tok(text_all, add_special_tokens=False)['input_ids']]
    needed = 32 * 2048
    assert len(ids_all) >= needed, len(ids_all)
    starts = [i * 2048 for i in range(32)]
    arr = np.asarray([ids_all[s:s + 2048] for s in starts], dtype=np.int32)
    scored_mask = np.ones_like(arr, dtype=np.uint8); scored_mask[:, 0] = 0
    np.savez_compressed(C.WT2 / 'wt2_slice.npz', tokens=arr, scored_mask=scored_mask,
                        starts=np.asarray(starts, dtype=np.int64))
    wt2_man = dict(kind='wt2_slice168', source_parquet_sha256=C.sha256_file(pq_path),
                   raw_text_sha256=C.sha(text_all), n_windows=32, window_len=2048,
                   total_tokens=int(arr.size), starts=starts, tokenizer_sha256=meta['tokenizer_sha256'],
                   tokens_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
                   npz_sha256=C.sha256_file(C.WT2 / 'wt2_slice.npz'), text_join='\n\n')
    (C.WT2 / 'manifest168.json').write_text(json.dumps(wt2_man, indent=2, sort_keys=True))
    print('[prepare168] wt2 slice', wt2_man['total_tokens'], wt2_man['tokens_sha256'][:16], flush=True)

    # 3. leak index: eval rendered text + WT2 full (reuse exp162 WT2 full shingles)
    eval_char64 = set(); eval_prompt_hashes = set(); eval_text_hashes = set(); eval_ids_hashes = set()
    eval_msg_norm_hashes = set(); eval_message_texts = set()
    for r in recs:
        # Leakage is measured on content/tool payloads, excluding shared chat-template scaffolding.
        eval_prompt_hashes.add(r['prompt_sha256'])
        eval_text_hashes.add(C.sha(r['text']))
        eval_ids_hashes.add(C.sha(json.dumps(r['ids'])))
        units = []
        for m in r['messages']:
            t = m.get('content') or ''
            if isinstance(t, str):
                units.append(t); eval_message_texts.add(t)
                eval_msg_norm_hashes.add(C.sha(t)); eval_msg_norm_hashes.add(C.sha(C.norm_text(t)))
            for tc in m.get('tool_calls') or []:
                fn = tc.get('function') or {}
                if fn.get('name'):
                    args = fn.get('arguments')
                    sarg = args if isinstance(args, str) else json.dumps(args, sort_keys=True, ensure_ascii=False)
                    u = fn['name'] + '\n' + sarg
                    units.append(u); eval_message_texts.add(u)
                    eval_msg_norm_hashes.add(C.sha(u)); eval_msg_norm_hashes.add(C.sha(C.norm_text(u)))
        for tl in r.get('tools') or []:
            u = json.dumps(tl, sort_keys=True, ensure_ascii=False)
            units.append(u)
            eval_message_texts.add(u); eval_msg_norm_hashes.add(C.sha(u)); eval_msg_norm_hashes.add(C.sha(C.norm_text(u)))
        for u in units:
            eval_char64 |= C.char64_set(u)
    old_leak = ROOT / 'exp_opt/exp_opt162/work/eval_suite/leak_index162.json'
    if old_leak.exists():
        print('[prepare168] loading exp162 WT2 full shingles', flush=True)
        old = json.load(open(old_leak))
        wt2_char64 = set(old['wt2_char64'])
        del old
    else:
        from datasets import load_dataset
        wt2_char64 = set()
        for sp in ('test', 'validation', 'train'):
            ds = load_dataset(C.WT2_REPO, C.WT2_CONFIG, split=sp, revision=C.WT2_REVISION)
            for row in ds:
                txt = str(row.get('text', '') or '')
                if txt: wt2_char64 |= C.char64_set(txt)
    leak = dict(kind='leak_index168', eval_char64=sorted(eval_char64), wt2_char64=sorted(wt2_char64),
                eval_prompt_hashes=sorted(eval_prompt_hashes), eval_text_hashes=sorted(eval_text_hashes),
                eval_ids_hashes=sorted(eval_ids_hashes), eval_message_norm_hashes=sorted(eval_msg_norm_hashes),
                eval_message_texts=sorted(eval_message_texts),
                eval_char64_windows=len(eval_char64), wt2_char64_windows=len(wt2_char64))
    C.LEAK_INDEX.write_text(json.dumps(leak))
    rec = dict(kind='prepare168_done', eval_file_sha256=man['eval_file_sha256'],
               wt2_npz_sha256=wt2_man['npz_sha256'], eval_char64_windows=len(eval_char64),
               wt2_char64_windows=len(wt2_char64), leak_index_sha256=C.sha256_file(C.LEAK_INDEX),
               disk_free_gib=C.disk_free_gib(), wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('PREPARE168 DONE', json.dumps(rec, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
