"""exp167 Part D live llguidance grammar schema, parity and speculation-speed gates."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import sys, json, time, statistics, argparse, copy, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
import torch

OUT = ROOT / 'exp_opt/exp_opt167/results/partD_grammar_live167.jsonl'
DFLASH153 = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def schema_check(inst, schema):
    if 'enum' in schema and inst not in schema['enum']: return False
    if 'const' in schema and inst != schema['const']: return False
    t = schema.get('type')
    if t is not None:
        types = t if isinstance(t, list) else [t]
        ok = False
        for tt in types:
            if tt == 'object' and isinstance(inst, dict): ok = True
            elif tt == 'array' and isinstance(inst, list): ok = True
            elif tt == 'string' and isinstance(inst, str): ok = True
            elif tt == 'integer' and isinstance(inst, int) and not isinstance(inst, bool): ok = True
            elif tt == 'number' and isinstance(inst, (int, float)) and not isinstance(inst, bool): ok = True
            elif tt == 'boolean' and isinstance(inst, bool): ok = True
            elif tt == 'null' and inst is None: ok = True
        if not ok: return False
    if isinstance(inst, dict):
        for k in schema.get('required') or []:
            if k not in inst: return False
        props = schema.get('properties') or {}
        if schema.get('additionalProperties', True) is False:
            for k in inst:
                if k not in props: return False
        for k, v in inst.items():
            if k in props and not schema_check(v, props[k]): return False
    if isinstance(inst, list) and isinstance(schema.get('items'), dict):
        for x in inst:
            if not schema_check(x, schema['items']): return False
    return True


def build_schemas():
    s1 = {
        'type': 'object',
        'properties': {
            'active': {'type': 'boolean'}, 'mode': {'type': 'string', 'enum': ['fast', 'ultra', 'eco']},
            'count': {'type': 'integer', 'minimum': 0, 'maximum': 100},
        },
        'required': ['active', 'mode', 'count'], 'additionalProperties': False,
    }
    s2 = {
        'type': 'object',
        'properties': {
            'user': {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}, 'role': {'type': 'string', 'enum': ['admin', 'user', 'guest']}}, 'required': ['name', 'age', 'role'], 'additionalProperties': False},
            'tags': {'type': 'array', 'items': {'type': 'string'}},
            'settings': {'type': 'object', 'properties': {'dark': {'type': 'boolean'}, 'retries': {'type': 'integer'}}, 'required': ['dark', 'retries'], 'additionalProperties': False},
        },
        'required': ['user', 'tags', 'settings'], 'additionalProperties': False,
    }
    s_long = {
        'type': 'object',
        'properties': {
            'items': {'type': 'array', 'items': {
                'type': 'object',
                'properties': {'id': {'type': 'integer'}, 'label': {'type': 'string'}, 'kind': {'type': 'string', 'enum': ['cpu', 'gpu', 'mem']}},
                'required': ['id', 'label', 'kind'], 'additionalProperties': False}},
            'version': {'type': 'string'}, 'enabled': {'type': 'boolean'},
        },
        'required': ['items', 'version', 'enabled'], 'additionalProperties': False,
    }
    schemas = [s1, s2, s_long]
    for i in range(9):
        sc = copy.deepcopy(s2 if i % 2 == 0 else s_long)
        extra_k = f'opt_{i}'
        if sc['type'] == 'object':
            sc['properties'][extra_k] = {'type': 'boolean'}
            if i % 2 == 0:
                sc['required'] = list(sc['required']) + [extra_k]
        schemas.append(sc)
    return schemas[:12], s_long


TOOLS = [
    {'type': 'function', 'function': {
        'name': 'get_weather', 'description': 'Get weather for a city',
        'parameters': {'type': 'object', 'properties': {
            'city': {'type': 'string'}, 'days': {'type': 'integer'},
            'unit': {'type': 'string', 'enum': ['c', 'f']}},
            'required': ['city', 'days', 'unit'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {
        'name': 'search_db', 'description': 'Search records in database',
        'parameters': {'type': 'object', 'properties': {
            'query': {'type': 'string'}, 'limit': {'type': 'integer'},
            'sort': {'type': 'string', 'enum': ['asc', 'desc']}},
            'required': ['query', 'limit', 'sort'], 'additionalProperties': False}}},
]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', required=True, choices=['2.50', '3.00'])
    a = ap.parse_args()
    tier = a.tier
    ckpt = ROOT / f'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_{tier}bpw'
    os.environ.setdefault('WELQ_TIER_RUNTIME_RESERVE_GIB', '6.60')
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from welq.spec.grammar import GrammarSession, parse_request_grammar
    from welq.spec.sampling import filtered_probs_rows
    from welq.chat.nemochonk_v15 import encode_chat, NemoChonkOutputParser
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=8192, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()
    for k, v in dict(WELQ_DFLASH_RESERVE='0', WELQ_DYN_T1_BUDGET_GIB='14.80',
                     WELQ_DFLASH_LAZY='1', WELQ_DFLASH_PROBATION='4',
                     WELQ_DFLASH_LAZY_SHORT='64', WELQ_DFLASH_FUZZY='1',
                     WELQ_DFLASH_BASE_DRAFT='3', WELQ_DFLASH_NSTRONG_MIN='3',
                     WELQ_DFLASH_ADAPT='0', WELQ_VERIFY_MS='2,4,8').items():
        os.environ.setdefault(k, v)
    factory = lambda: NemoChonkDFlash2(eng, str(DFLASH153), verbose=False)
    _sess_box = {'mode': None, 'obj': None}
    def get_session(m):
        if _sess_box['obj'] is not None and _sess_box['mode'] != m:
            old = _sess_box['obj']
            try: old._unload_dflash()
            except Exception: pass
            _sess_box['obj'] = None; _sess_box['mode'] = None
            del old
            gc.collect(); torch.cuda.empty_cache()
        if _sess_box['obj'] is None:
            _sess_box['obj'] = NemoChonkDFlashSession(
                eng, None, max_draft=7, lookup=True, verbose=False,
                dflash_factory=factory, spec_mode=m)
            _sess_box['mode'] = m
        return _sess_box['obj']
    print(f'[partD {tier}] lazy single-session factory ready', flush=True)

    def k0_constrained(ids, gspec, temperature=0.0, max_tokens=256, seed=0, grammar_kwargs=None):
        gs = GrammarSession(gspec, tokenizer=tok, **(grammar_kwargs or {}))
        eng.reset_state(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
        gs.apply_mask(lg)
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if temperature > 0 else None
        eos = set(gs.eos_token_ids) | {int(tok.eos_token_id or 2)}
        out = []; non_eos = 0
        for step in range(max_tokens):
            if temperature > 0:
                p = filtered_probs_rows(lg, temperature, 0.95, 0, 0.005)
                u = torch.rand((), generator=gen, device=eng.dev)
                c = torch.cumsum(p, 0)
                cur = int(torch.searchsorted(c, u * c[-1]).clamp(max=c.numel() - 1).item())
            else:
                cur = int(lg.argmax().item())
            gs.commit_tokens([cur])
            out.append(cur)
            if cur in eos:
                break
            non_eos += 1
            eng.step(cur, use_graph=True)
            lg = eng.logits
            gs.apply_mask(lg)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        padded = list(out[:128]) + [int(tok.eos_token_id or 2)] * max(0, 128 - len(out[:128]))
        return out, padded, dt, non_eos

    def spec_constrained(sess, ids, gspec, temperature=0.0, max_tokens=256, seed=0, grammar_kwargs=None):
        sess.reset_state()
        gs = GrammarSession(gspec, tokenizer=tok, **(grammar_kwargs or {}))
        sess.grammar_session = gs
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if temperature > 0 else None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sess.prefill_cached(ids, sample=(temperature > 0), temperature=temperature if temperature > 0 else 1.0,
                            top_p=0.95 if temperature > 0 else 1.0, top_k=0, min_p=0.005 if temperature > 0 else 0.0,
                            generator=gen, capture_taps=True)
        eos = set(gs.eos_token_ids) | {int(tok.eos_token_id or 2)}
        out = []; non_eos = 0
        s0 = len(sess.stats)
        stop_hit = False
        while len(out) < max_tokens and not stop_hit:
            if temperature > 0:
                em, rec = sess.step_sampled(temperature=temperature, top_p=0.95, top_k=0, min_p=0.005,
                                            generator=gen, max_new=max_tokens - len(out))
            else:
                em, rec = sess.step_greedy()
            for t in em:
                t = int(t)
                if len(out) >= max_tokens:
                    break
                out.append(t)
                if t in eos:
                    stop_hit = True
                    break
                non_eos += 1
            if gs.error():
                break
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sess.grammar_session = None
        sts = sess.stats[s0:]
        drafted = sum(int(r.get('K_drafted', 0)) for r in sts)
        rounds = max(1, len(sts))
        padded = list(out[:128]) + [int(tok.eos_token_id or 2)] * max(0, 128 - len(out[:128]))
        return out, padded, dt, non_eos, drafted, rounds

    schemas, long_schema = build_schemas()
    def _bound_schema(node):
        if isinstance(node, dict):
            for k, v in list(node.items()):
                if k == 'properties' and isinstance(v, dict):
                    for kk in list(v):
                        v[kk] = _bound_schema(v[kk])
                elif isinstance(v, (dict, list)):
                    node[k] = _bound_schema(v)
            if node.get('type') == 'array' and 'maxItems' not in node:
                node['maxItems'] = 4
            if node.get('type') == 'string' and 'maxLength' not in node:
                node['maxLength'] = 64
            if node.get('type') == 'integer' and 'minimum' not in node:
                node['minimum'] = 0; node['maximum'] = 1000
            return node
        if isinstance(node, list):
            return [_bound_schema(x) for x in node]
        return node
    schemas = [_bound_schema(copy.deepcopy(sc)) for sc in schemas]
    long_schema = _bound_schema(copy.deepcopy(long_schema))
    THINK_EMPTY = [int(tok.convert_tokens_to_ids('[THINK]')),
                   int(tok.convert_tokens_to_ids('[/THINK]'))]
    json_prompts = [
        'Output a configuration object for the production inference server.',
        'Create a user profile JSON with user details and settings matching the schema.',
        'Return a JSON object with items array, version string and enabled boolean describing a cluster.',
    ] * 4

    # 20 JSON schema prompts (10 T=0, 10 T=1.0) on requested spec session per tier: run on 'auto' (and also spec requested dflash on 3.00)
    json_target_mode = 'auto' if tier == '2.50' else 'dflash'
    schema_valid = 0; schema_total = 0
    for idx in range(20):
        sc = schemas[idx % len(schemas)]
        temp = 0.0 if idx < 10 else 1.0
        gspec = parse_request_grammar(response_format={'type': 'json_schema', 'json_schema': {'name': 'out', 'schema': sc}},
                                      initial_mode='active')
        ids = [int(x) for x in encode_chat(tok, [{'role': 'user', 'content': json_prompts[idx % len(json_prompts)]}],
                                          add_generation_prompt=True, reasoning_effort='low')] + THINK_EMPTY
        out, _, dt, ne, _, _ = spec_constrained(get_session(json_target_mode), ids, gspec, temperature=temp,
                                          max_tokens=1024, seed=700 + idx,
                                          grammar_kwargs=dict(initial_mode='active'))
        parser = NemoChonkOutputParser()
        parser.feed(tok.decode(out, skip_special_tokens=False)); parser.finish()
        content = (parser.content or '').strip()
        ok = False
        try:
            obj = json.loads(content)
            ok = bool(isinstance(obj, dict) and schema_check(obj, sc))
        except Exception:
            i0 = content.find('{'); i1 = content.rfind('}')
            if i0 >= 0 and i1 > i0:
                try:
                    obj = json.loads(content[i0:i1 + 1]); ok = bool(schema_check(obj, sc))
                except Exception:
                    ok = False
        schema_total += 1; schema_valid += int(ok)
        append(dict(kind='partD_schema_out167', tier=tier, spec_mode=json_target_mode, idx=idx,
                    temperature=temp, schema_valid=bool(ok), tok_s=round(ne / max(dt, 1e-9), 2),
                    n_out=len(out),
                    raw_tail=tok.decode(out[-24:], skip_special_tokens=False) if out else '',
                    content_preview=content[:200], content_full=content[:4000] if not ok else ''))
    print(f'[partD {tier}] schema {schema_valid}/{schema_total}', flush=True)

    # 10 strict tool-argument prompts (5 T=0, 5 T=1.0) -> 30 total structured checks
    tool_valid = 0; tool_total = 0
    for idx in range(10):
        tool = TOOLS[idx % 2]
        params = tool['function']['parameters']
        gspec = parse_request_grammar(tools=[tool], grammar_flag=True, initial_mode='pre_args')
        temp = 0.0 if idx < 5 else 1.0
        if tool['function']['name'] == 'get_weather':
            tprompt = 'What is the weather in Paris for 3 days in Celsius? Use the get_weather tool.'
        else:
            tprompt = 'Search the database for "recent invoices" with limit 5 sorted descending. Use the search_db tool.'
        ids = ([int(x) for x in encode_chat(tok, [{'role': 'user', 'content': tprompt}],
                                          add_generation_prompt=True, tools=[tool], reasoning_effort='low')]
               + THINK_EMPTY)
        out, _, dt, ne, _, _ = spec_constrained(get_session(json_target_mode), ids, gspec, temperature=temp,
                                                max_tokens=1024, seed=800 + idx,
                                                grammar_kwargs=dict(initial_mode='pre_args', tool_args=True))
        parser = NemoChonkOutputParser()
        parser.feed(tok.decode(out, skip_special_tokens=False)); parser.finish()
        ok = False; arg = None
        for tc in parser.tool_calls or []:
            try:
                arg = json.loads(tc.get('function', {}).get('arguments') or '{}')
                if schema_check(arg, params):
                    ok = True; break
            except Exception:
                continue
        tool_total += 1; tool_valid += int(ok)
        append(dict(kind='partD_tool_out167', tier=tier, spec_mode=json_target_mode, idx=idx,
                    temperature=temp, tool_args_valid=bool(ok), tok_s=round(ne / max(dt, 1e-9), 2),
                    args_preview=str(arg)[:180], n_tool_calls=len(parser.tool_calls or []),
                    content_preview=(parser.content or '')[:120]))
    print(f'[partD {tier}] tool args {tool_valid}/{tool_total}', flush=True)

    # 128/128 greedy lossless parity: constrained K=0 vs auto / lookup / dflash on rich long JSON schema
    p_long = ('Return a JSON object with an items array describing twelve hardware server parts (cpu, gpu, mem) '
              'with integer ids, descriptive labels, kind enum, plus version string and enabled boolean.')
    ids_long = ([int(x) for x in encode_chat(tok, [{'role': 'user', 'content': p_long}], add_generation_prompt=True, reasoning_effort='low')]
                + THINK_EMPTY)
    gspec_long = parse_request_grammar(response_format={'type': 'json_schema', 'json_schema': {'name': 'long', 'schema': long_schema}},
                                       initial_mode='active')
    _, pad_k, _, _ = k0_constrained(ids_long, gspec_long, temperature=0.0, max_tokens=192,
                                    grammar_kwargs=dict(initial_mode='active'))
    for m in ('auto', 'lookup', 'dflash'):
        _, pad_s, _, _, drafted, rounds = spec_constrained(get_session(m), ids_long, gspec_long, temperature=0.0,
                                                           max_tokens=192, grammar_kwargs=dict(initial_mode='active'))
        matches = sum(1 for x, y in zip(pad_k, pad_s) if x == y)
        append(dict(kind='partD_parity167', tier=tier, spec_mode=m, matches=int(matches), total=128,
                    pass_all=bool(matches == 128), drafted_tokens=int(drafted), rounds=int(rounds)))
        print(f'[partD {tier}] parity {m} {matches}/128 drafted={drafted}', flush=True)

    # Spec speed vs constrained K=0 on 6 structured JSON prompts at T=0 (documents/s and non-EOS tok/s)
    ratios_tok = []; ratios_doc = []
    for pi in range(6):
        sc = long_schema if pi % 2 == 0 else schemas[1 + (pi % 2)]
        prompt_text = [p_long, 'Return a detailed user profile JSON with several tags and settings for an engineering team.',
                       'Create a rich configuration JSON object for distributed storage with nested fields.'][pi % 3]
        ids = ([int(x) for x in encode_chat(tok, [{'role': 'user', 'content': prompt_text}], add_generation_prompt=True, reasoning_effort='low')]
               + THINK_EMPTY)
        gspec = parse_request_grammar(response_format={'type': 'json_schema', 'json_schema': {'name': 's', 'schema': sc}},
                                      initial_mode='active')
        _, _, dtk, nek = k0_constrained(ids, gspec, temperature=0.0, max_tokens=320,
                                        grammar_kwargs=dict(initial_mode='active'))
        _, _, dts, nes, drafted, rounds = spec_constrained(get_session(json_target_mode), ids, gspec, temperature=0.0,
                                                           max_tokens=320, grammar_kwargs=dict(initial_mode='active'))
        tps_k = nek / max(dtk, 1e-9); tps_s = nes / max(dts, 1e-9)
        doc_r = (1.0 / max(dts, 1e-9)) / max(1.0 / max(dtk, 1e-9), 1e-12)
        tok_r = tps_s / max(tps_k, 1e-9)
        ratios_tok.append(tok_r); ratios_doc.append(doc_r)
        append(dict(kind='partD_spec_speed167', tier=tier, prompt=pi, spec_mode=json_target_mode,
                    k0_tok_s=round(tps_k, 2), spec_tok_s=round(tps_s, 2),
                    tok_speedup_ratio=round(tok_r, 4), doc_speedup_ratio=round(doc_r, 4),
                    drafted_tokens=int(drafted), k0_wall_s=round(dtk, 4), spec_wall_s=round(dts, 4),
                    peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 4)))
        print(f'[partD {tier}] speed prompt {pi} tok_ratio {tok_r:.3f} doc_ratio {doc_r:.3f} k0 {tps_k:.1f} spec {tps_s:.1f}', flush=True)

    append(dict(kind='partD_summary167', tier=tier, target_mode=json_target_mode,
                schema_valid=schema_valid, schema_total=schema_total,
                tool_valid=tool_valid, tool_total=tool_total,
                all_struct_valid=bool(schema_valid == schema_total and tool_valid == tool_total),
                mean_tok_speedup=round(statistics.mean(ratios_tok), 4),
                median_tok_speedup=round(statistics.median(ratios_tok), 4),
                mean_doc_speedup=round(statistics.mean(ratios_doc), 4)))


if __name__ == '__main__':
    main()
