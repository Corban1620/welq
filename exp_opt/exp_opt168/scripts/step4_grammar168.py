"""exp168 grammar gates: JSON schema validity, constrained 128/128 parity, speedup >1.0x."""
from __future__ import annotations
import os, sys, json, time, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import torch
import common168 as C
import gates168_lib as G


def json_schema_spec(schema, initial_mode='active'):
    from welq.spec.grammar import parse_request_grammar
    return parse_request_grammar(response_format={'type': 'json_schema',
                                                   'json_schema': {'name': 'g', 'strict': True,
                                                                   'schema': schema}},
                                 initial_mode=initial_mode)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', default='2.25')
    ap.add_argument('--max-ctx', type=int, default=1024)
    ap.add_argument('--kv-dtype', default='int4')
    args = ap.parse_args()
    out = C.RES / f'step4_grammar168_{args.tier}.jsonl'
    out.unlink(missing_ok=True)
    tok = G.load_tokenizer(args.tier)
    eng = G.make_engine(args.tier, max_ctx=args.max_ctx, kv_dtype=args.kv_dtype, load_mtp=True)
    eng.capture_graph(); eng.reset_state()
    all_ok = True
    # -------- 1) validity: simple object schema, 3 prompts x both thinking modes
    obj_schema = {'type': 'object',
                  'properties': {'result': {'type': 'integer'},
                                 'explanation': {'type': 'string'}},
                  'required': ['result', 'explanation'],
                  'additionalProperties': False}
    prompts = [('What is 2+2? Return JSON with result and explanation.', False),
               ('What is 3*7? Return JSON with result and explanation.', True),
               ('What is 10-3? Return JSON with result and explanation.', False)]
    valid_rows = []
    for i, (ptxt, thinking) in enumerate(prompts):
        ids = G.render_ids(tok, ptxt, thinking)
        spec = json_schema_spec(obj_schema, initial_mode=('think' if thinking else 'active'))
        got, recs, sess = G.spec_generate(eng, ids, 512, mode='auto', K=4, seed=16800 + i,
                                          temperature=0.0, grammar_spec=spec,
                                          enable_thinking=thinking, tok=tok)
        text = tok.decode(got, skip_special_tokens=True)
        content_text = text.rsplit('</think>', 1)[-1] if '</think>' in text else text
        valid = False; err = None; parsed = None
        try:
            parsed = json.loads(content_text.strip())
            valid = bool(isinstance(parsed, dict) and set(parsed.keys()) == {'result', 'explanation'}
                         and isinstance(parsed['result'], int) and not isinstance(parsed['result'], bool)
                         and isinstance(parsed['explanation'], str))
        except Exception as e:
            err = f'{type(e).__name__}: {e}'
        valid_rows.append(dict(prompt=ptxt, thinking=thinking, n_tokens=len(got), text=text,
                               parsed=parsed, valid=valid, error=err))
    ok_valid = all(r['valid'] for r in valid_rows)
    C.append(out, dict(kind='grammar168_validity', tier=args.tier, rows=valid_rows, pass_=ok_valid))
    all_ok = all_ok and ok_valid
    print('[grammar168] validity', 'PASS' if ok_valid else 'FAIL',
          [(r['valid'], r['text'][:40]) for r in valid_rows], flush=True)
    # -------- 2) long array schema for constrained 128 parity + speedup
    arr_schema = {'type': 'array', 'minItems': 100, 'maxItems': 120,
                  'items': {'type': 'integer', 'minimum': 1, 'maximum': 1000}}
    arr_prompt = 'Output a JSON array of 100 integers between 1 and 1000.'
    ids = G.render_ids(tok, arr_prompt, False)
    spec = json_schema_spec(arr_schema, initial_mode='active')
    # K0 constrained reference 128 tokens
    t0 = time.time()
    ref, ref_recs, ref_sess = G.spec_generate(eng, ids, 128, mode='off', K=4, seed=16810,
                                              temperature=0.0, grammar_spec=spec,
                                              enable_thinking=False, tok=tok)
    ref_wall = time.time() - t0
    print('[grammar168] K0 constrained ref tokens', len(ref), 'wall', round(ref_wall, 2), flush=True)
    parity = {}
    for mode in ('auto', 'mtp', 'lookup'):
        t1 = time.time()
        got, recs, sess = G.spec_generate(eng, ids, 128, mode=mode, K=4, seed=16810,
                                          temperature=0.0, grammar_spec=spec,
                                          enable_thinking=False, tok=tok)
        w = time.time() - t1
        m = sum(int(a == b) for a, b in zip(got, ref))
        okp = (len(got) == len(ref) and got == ref)
        parity[mode] = dict(tokens=len(got), ref_tokens=len(ref), match=m,
                            pass_exact=bool(okp), wall_s=round(w, 2),
                            tok_s=round(len(got) / max(w, 1e-9), 2),
                            speedup_vs_k0=round((len(got) / max(w, 1e-9)) /
                                                max(len(ref) / max(ref_wall, 1e-9), 1e-9), 4),
                            rounds=len(recs), fused={})
        for r in recs:
            f = r.get('fused', '?')
            parity[mode]['fused'][f] = parity[mode]['fused'].get(f, 0) + 1
        print('[grammar168] parity', mode, m, '/', len(ref), 'tok_s', parity[mode]['tok_s'],
              'speedup', parity[mode]['speedup_vs_k0'], flush=True)
    ok_par = all(v['pass_exact'] for v in parity.values())
    ok_speed = parity['auto']['speedup_vs_k0'] > 1.0
    C.append(out, dict(kind='grammar168_parity', tier=args.tier, ref_wall_s=round(ref_wall, 2),
                       ref_tok_s=round(len(ref) / max(ref_wall, 1e-9), 2), modes=parity,
                       pass_parity=bool(ok_par), pass_speed=bool(ok_speed)))
    all_ok = all_ok and ok_par and ok_speed
    C.append(out, dict(kind='grammar168_summary', tier=args.tier, pass_all=bool(all_ok)))
    print('[grammar168] SUMMARY', args.tier, 'PASS' if all_ok else 'FAIL', flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
