"""Diagnose live grammar stream + live vision T1 alloc delta in-process."""
from __future__ import annotations
import os, resource
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'
try:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
except Exception:
    pass
import sys, json, time, argparse, base64, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch


def make_args(ckpt, port, spec_mode='lookup', grammar=False, vision_weights=None, max_ctx=8192):
    from welq.engine.offload.config import add_offload_args
    ap = argparse.ArgumentParser()
    add_offload_args(ap)
    ns = ap.parse_args(['--offload', 'tiered', '--vram-budget-gb', '14.0', '--ram-budget-gb', '32.0'])
    ns.checkpoint = str(ckpt); ns.model_dir = None
    ns.host = '127.0.0.1'; ns.port = port
    ns.max_ctx = max_ctx; ns.kv_dtype = 'bf16'
    ns.default_max_tokens = 256; ns.max_tokens = 2048
    ns.lookup = (spec_mode == 'lookup'); ns.spec_mode = spec_mode
    ns.dflash_path = None
    ns.grammar = bool(grammar); ns.vision_weights = vision_weights
    return ns


@torch.no_grad()
def diag_grammar():
    from welq.engine.nemochonk_server import NemoChonkServer
    from welq.chat.nemochonk_v15 import encode_chat, NemoChonkOutputParser
    ckpt = ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw'
    srv = NemoChonkServer(make_args(ckpt, 18981, spec_mode='lookup', grammar=True))
    print('[diag grammar] ready', flush=True)
    schema = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}, 'unit': {'enum': ['c', 'f'], 'type': 'string'}}, 'required': ['city', 'days', 'unit'], 'additionalProperties': False}
    for tag, req in [
        ('schema_t0_eff_low', {'messages': [{'role': 'user', 'content': 'Give weather for Paris for 3 days in c as JSON.'}],
                               'temperature': 0.0, 'max_tokens': 768, 'reasoning_effort': 'low',
                               'response_format': {'type': 'json_schema', 'json_schema': {'name': 'w', 'schema': schema}}}),
        ('jsonobj_t1_eff_low', {'messages': [{'role': 'user', 'content': 'Return a JSON object with a name and value field.'}],
                                'temperature': 1.0, 'top_p': 0.95, 'max_tokens': 768, 'seed': 42, 'reasoning_effort': 'low',
                                'response_format': {'type': 'json_object'}}),
        ('schema_t0_eff_high', {'messages': [{'role': 'user', 'content': 'Give weather for Paris for 3 days in c as JSON.'}],
                                'temperature': 0.0, 'max_tokens': 768,
                                'response_format': {'type': 'json_schema', 'json_schema': {'name': 'w', 'schema': schema}}}),
    ]:
        t0 = time.perf_counter()
        try:
            ids, emb, gspec = srv._prepare_request(req)
            toks = []
            for t in srv.stream(ids, req['max_tokens'], req.get('temperature', 0.0), req.get('top_p', 0.95), 0, req.get('seed'),
                                image_embeds=emb, grammar_spec=gspec):
                toks.append(int(t))
            text = srv.tok.decode(toks, skip_special_tokens=False)
            p = NemoChonkOutputParser(); p.feed(text); p.finish()
            content = (p.content or '').strip()
            ok = False
            try:
                obj = json.loads(content); ok = isinstance(obj, dict)
            except Exception:
                pass
            print(f'[diag grammar] {tag}: toks={len(toks)} wall={time.perf_counter()-t0:.2f}s '
                  f'content_ok={ok} content={content[:160]!r} reasoning_len={len(p.reasoning_content)} '
                  f'tail_tokens={srv.tok.decode(toks[-8:], skip_special_tokens=False)!r}', flush=True)
        except Exception as e:
            import traceback
            print(f'[diag grammar] {tag} ERROR {type(e).__name__}: {e}', flush=True)
            traceback.print_exc()


@torch.no_grad()
def diag_vision():
    from welq.engine.nemochonk_server import NemoChonkServer
    from welq.engine.vision_elastic import ElasticVisionManager, NemoVisionPreprocessor
    from welq.chat.nemochonk_v15 import render_multimodal_text
    from vision_ref167 import make_test_images, VDIR
    from PIL import Image
    ckpt = ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw'
    wp = str(VDIR / 'nemochonk_vision_bf16.safetensors')
    srv = NemoChonkServer(make_args(ckpt, 18982, spec_mode='lookup', grammar=False, vision_weights=wp))

    def snap(tag):
        eng = srv.eng
        d = dict(tag=tag, alloc_gib=round(torch.cuda.memory_allocated() / 2**30, 4),
                 reserved_gib=round(torch.cuda.memory_reserved() / 2**30, 4),
                 dyn_t1_bytes=int(getattr(eng, '_dyn_t1_bytes', 0) or 0),
                 dyn_slab=bool(getattr(eng, '_dyn_t1_slab', None) is not None),
                 bytes_t1=getattr(eng, '_tier_placement', {}).get('bytes_t1'),
                 n_t1=getattr(eng, '_tier_placement', {}).get('n_t1'))
        print('[diag vision]', d, flush=True)
        return d

    snaps = [snap('startup')]
    req = {'messages': [{'role': 'user', 'content': 'Name three primary colors and one French city briefly.'}],
           'temperature': 0.0, 'max_tokens': 48, 'spec_mode': 'lookup', 'reasoning_effort': 'low'}
    toks = list(srv.stream(srv._encode_request(srv, req), 48, 0.0, 0.95, 0, None,
                           grammar_spec=None))
    snaps.append(snap('after_text_before'))
    paths = make_test_images()
    im = Image.open(paths[0]).convert('RGB')
    msgs = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'x'}},
                                           {'type': 'text', 'text': 'What text is shown in this image? Answer concisely after thinking.'}]}]
    rendered = render_multimodal_text(srv.tok, msgs)
    vp = NemoVisionPreprocessor(str(VDIR), srv.tok)
    prep = vp.prepare(rendered, [im])
    ids = [int(x) for x in prep['input_ids']]
    vm = ElasticVisionManager(weights_path=wp, config_dir=str(VDIR))
    snaps.append(snap('before_encode'))
    emb = vm.encode(prep['pixel_values'], prep['image_sizes'], engine=srv.eng)
    snaps.append(snap('after_encode'))
    print('[diag vision] encode stats', vm.last_stats, flush=True)
    # image stream via server.stream (uses prefill_layer_major + eager step)
    toks = list(srv.stream(ids, 96, 0.0, 0.95, 0, None, image_embeds=emb, grammar_spec=None))
    snaps.append(snap('after_image_stream'))
    print('[diag vision] image text', repr(srv.tok.decode(toks, skip_special_tokens=True)[:160]), flush=True)
    # followup text through spec session
    req2 = {'messages': [{'role': 'user', 'content': 'Name three primary colors and one French city briefly.'}],
            'temperature': 0.0, 'max_tokens': 48, 'spec_mode': 'lookup', 'reasoning_effort': 'low'}
    toks2 = list(srv.stream(srv._encode_request(srv, req2), 48, 0.0, 0.95, 0, None, grammar_spec=None))
    snaps.append(snap('after_followup'))
    (ROOT / 'exp_opt/exp_opt167/results/diag_vision_alloc167.json').write_text(json.dumps(snaps, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['grammar', 'vision'], required=True)
    a = ap.parse_args()
    if a.part == 'grammar': diag_grammar()
    else: diag_vision()


if __name__ == '__main__':
    main()
