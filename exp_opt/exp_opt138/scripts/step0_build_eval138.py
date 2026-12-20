"""exp138 Step 0: freeze multi-domain Muse eval suite from Mia-11 conversations.

Selects first 5 conversations per each of the 11 Mia-11 domains, tokenizes with the
official Muse tokenizer + chat_template (frozen current_date), masks assistant content
tokens, and records deterministic hashes/domain counts.
"""
from __future__ import annotations
import os, sys, json, time, hashlib, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import common138 as C

SRC = ROOT / 'welq/eval/data/mia11_full.jsonl'
SRC_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'


def main():
    t0 = time.time()
    C.EVAL.mkdir(parents=True, exist_ok=True)
    out = C.RES / 'step0_eval138.jsonl'
    if out.exists():
        out.unlink()
    tok = C.load_tok()
    src_manifest = json.load(open(SRC_MANIFEST))
    assert C.sha256_file(SRC) == src_manifest['data_sha256']
    convs = [json.loads(l) for l in open(SRC) if l.strip()]
    by_dom = collections.defaultdict(list)
    for c in convs:
        by_dom[c['domain']].append(c)
    selected = []
    for dom in src_manifest['domains']:
        arr = by_dom[dom]
        # first 5 by id order (file order)
        selected.extend(arr[:5])
    # add two extra Short Chat conversations to cross the 32,000 Muse assistant-token floor
    selected.extend(by_dom['Short Chat'][5:7])
    assert len({c['id'] for c in selected}) == len(selected)
    recs = []
    per_dom = collections.defaultdict(lambda: dict(convs=0, assistant_tokens=0, total_tokens=0))
    total_assistant = 0
    total_tokens = 0
    for c in selected:
        msgs = [{'role': m['role'], 'content': m['content']} for m in c['messages']]
        ids, mask, ph, nt, text = C.encode_muse_conversation(tok, msgs)
        tpos = [i for i, x in enumerate(mask) if x]
        assert nt == len(tpos) and nt > 0
        assert tpos[0] >= 1
        rec = dict(id=c['id'], domain=c['domain'], messages=msgs,
                   prompt_sha256=ph, n_tokens=len(ids), assistant_tokens=nt,
                   ids=ids, mask=mask, tpos=tpos,
                   ids_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        recs.append(rec)
        d = per_dom[c['domain']]
        d['convs'] += 1; d['assistant_tokens'] += nt; d['total_tokens'] += len(ids)
        total_assistant += nt; total_tokens += len(ids)
    assert total_assistant >= 32000, total_assistant
    suite_path = C.EVAL / 'eval_muse_11domain.jsonl'
    with open(suite_path, 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    suite_sha = C.sha256_file(suite_path)
    manifest = dict(
        name='eval_muse_11domain', source='welq/eval/data/mia11_full.jsonl',
        source_sha256=src_manifest['data_sha256'],
        suite_file='eval_muse_11domain.jsonl', suite_sha256=suite_sha,
        n_conversations=len(recs), n_domains=len(per_dom),
        assistant_tokens=total_assistant, total_tokens=total_tokens,
        per_domain={k: dict(v) for k, v in per_dom.items()},
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
        current_date='2026-12-20',
    )
    (C.EVAL / 'manifest138.json').write_text(json.dumps(manifest, indent=2, sort_keys=True))
    C.append(out, dict(kind='eval_suite138', suite_sha256=suite_sha,
                       n_conversations=len(recs), n_domains=len(per_dom),
                       assistant_tokens=total_assistant, total_tokens=total_tokens,
                       per_domain=manifest['per_domain'], wall_s=round(time.time() - t0, 2)))
    print('EVAL138 DONE', len(recs), total_assistant, total_tokens, flush=True)


if __name__ == '__main__':
    main()
