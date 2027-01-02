"""Shared helpers for exp168 engine/serving gates."""
from __future__ import annotations
import os, sys, json, time, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import numpy as np
import torch
import common168 as C


def render_ids(tok, prompt, enable_thinking=True):
    from welq.chat.sage_a15 import render_sage_text
    txt = render_sage_text(tok, [{'role': 'user', 'content': prompt}],
                           add_generation_prompt=True, enable_thinking=enable_thinking)
    return [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]


def load_tokenizer(tier='2.25'):
    from welq.chat.sage_a15 import load_sage_tokenizer
    return load_sage_tokenizer(str(C.CKPT[tier]))


def make_engine(tier, max_ctx=2048, kv_dtype='fp32', load_mtp=True, verbose=False):
    from welq.engine.sage_engine import SageEngine
    return SageEngine(str(C.CKPT[tier]), max_ctx=max_ctx, kv_dtype=kv_dtype,
                      verbose=verbose, load_mtp=load_mtp)


@torch.no_grad()
def snapshot_state(eng, kv_rows=None):
    """Snapshot GDN state + full attention KV rows [0:kv_rows] (or all) + pos."""
    pos = int(eng.pos.item())
    n = pos + (int(kv_rows) if kv_rows is not None else 0)
    snap = dict(pos=pos, gd=[], kv=[])
    for lay in eng.layers:
        if lay['type'] == 'gdn':
            snap['gd'].append((lay['ssm_state'].clone(), lay['conv_state'].clone()))
        else:
            hi = min(int(lay['kcache'].shape[1]), max(n, 1))
            ent = dict(L=lay['L'], hi=hi, k=lay['kcache'][:, :hi].clone(),
                       v=lay['vcache'][:, :hi].clone())
            if lay.get('kscale') is not None:
                ent['ks'] = lay['kscale'][:, :hi].clone()
                ent['vs'] = lay['vscale'][:, :hi].clone()
            snap['kv'].append(ent)
    snap['hnorm'] = eng.hnorm.clone()
    return snap


@torch.no_grad()
def restore_state(eng, snap):
    gi = 0
    for lay in eng.layers:
        if lay['type'] == 'gdn':
            s, c = snap['gd'][gi]; gi += 1
            lay['ssm_state'].copy_(s); lay['conv_state'].copy_(c)
        else:
            pass
    for ent in snap['kv']:
        lay = eng.layers[ent['L']]
        hi = ent['hi']
        lay['kcache'][:, :hi].copy_(ent['k'])
        lay['vcache'][:, :hi].copy_(ent['v'])
        if lay.get('kscale') is not None and 'ks' in ent:
            lay['kscale'][:, :hi].copy_(ent['ks'])
            lay['vscale'][:, :hi].copy_(ent['vs'])
    eng.pos.fill_(int(snap['pos']))
    eng.hnorm.copy_(snap['hnorm'])


@torch.no_grad()
def k0_generate(eng, ids, n, stop_ids=(248044, 248046)):
    eng.reset_state()
    eng.prefill_chunked(list(ids))
    cur = int(eng.get_argmax())
    out = []
    for _ in range(int(n)):
        if cur in stop_ids:
            break
        out.append(cur)
        eng.run_token(cur, use_graph=True, sync=True)
        cur = int(eng.get_argmax())
    return out


@torch.no_grad()
def spec_generate(eng, ids, n, mode='auto', K=4, seed=1234, stop_ids=(248044, 248046),
                  temperature=0.0, top_p=0.95, top_k=0, grammar_spec=None,
                  enable_thinking=True, tok=None, chunk_size=128):
    from welq.engine.sage_spec import SageSpecSession
    sess = SageSpecSession(eng, mode=mode, K=K, max_k=8, verbose=False, seed=seed)
    if grammar_spec is not None:
        sess.set_grammar(grammar_spec, tokenizer=tok,
                         initial_mode=('think' if enable_thinking else 'active'))
    sess.prefill(list(ids), chunk_size=chunk_size)
    out = []
    recs = []
    while len(out) < int(n):
        if temperature > 0:
            em, rec = sess.step_sampled(temperature=float(temperature),
                                        top_p=float(top_p), top_k=int(top_k))
        else:
            em, rec = sess.step()
        if em:
            recs.append(rec)
        if not em:
            break
        for t in em:
            t = int(t)
            if t in stop_ids:
                return out, recs, sess
            out.append(t)
            if len(out) >= int(n):
                break
    return out[:int(n)], recs, sess


def filtered_probs_row(row, temperature=1.0, top_p=0.95, top_k=0, min_p=0.0):
    from welq.engine.spec_sampling import filter_probs_logits
    return filter_probs_logits(row.float(), temperature=temperature, top_p=top_p,
                               top_k=top_k)
