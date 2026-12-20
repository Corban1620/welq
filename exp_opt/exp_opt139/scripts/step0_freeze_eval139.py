"""exp139 Step 0: freeze 11-domain Nemotron-Cascade eval suite (first 5 convs/domain)."""
from __future__ import annotations
import os, sys, json, time, hashlib, collections
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt139/scripts')]
import common139 as C

SRC = ROOT / 'welq/eval/data/mia11_full.jsonl'
SRC_MANIFEST = ROOT / 'welq/eval/MANIFEST.json'


def main():
    t0 = time.time()
    C.EVAL.mkdir(parents=True, exist_ok=True)
    out = C.RES / 'step0_eval139.jsonl'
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
        selected.extend(arr[:5])
    assert len({c['id'] for c in selected}) == len(selected) == 55
    recs = []
    per_dom = collections.defaultdict(lambda: dict(convs=0, assistant_tokens=0, total_tokens=0))
    total_assistant = 0
    total_tokens = 0
    for c in selected:
        msgs = [{'role': m['role'], 'content': m['content']} for m in c['messages']]
        ids, mask, ph, nt, text = C.encode_nemotron_conversation(tok, msgs)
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
    suite_path = C.EVAL / 'eval_nemotron_11domain.jsonl'
    with open(suite_path, 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + '\n')
    suite_sha = C.sha256_file(suite_path)
    manifest = dict(
        name='eval_nemotron_11domain', source='welq/eval/data/mia11_full.jsonl',
        source_sha256=src_manifest['data_sha256'],
        suite_file='eval_nemotron_11domain.jsonl', suite_sha256=suite_sha,
        n_conversations=len(recs), n_domains=len(per_dom),
        assistant_tokens=total_assistant, total_tokens=total_tokens,
        per_domain={k: dict(v) for k, v in per_dom.items()},
        tokenizer_sha256=C.sha256_file(C.TOKDIR / 'tokenizer.json'),
        template_sha256=C.sha256_file(C.TOKDIR / 'chat_template.jinja'),
    )
    (C.EVAL / 'manifest139.json').write_text(json.dumps(manifest, indent=2, sort_keys=True))
    C.append(out, dict(kind='eval_suite139', suite_sha256=suite_sha,
                       n_conversations=len(recs), n_domains=len(per_dom),
                       assistant_tokens=total_assistant, total_tokens=total_tokens,
                       per_domain=manifest['per_domain'], wall_s=round(time.time() - t0, 2)))
    print('EVAL139 DONE', len(recs), total_assistant, total_tokens, flush=True)


if __name__ == '__main__':
    main()
