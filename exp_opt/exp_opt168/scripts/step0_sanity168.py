"""exp168 Step 0: BF16 Sage-A1.5 formatter/sanity probe (multi-turn, scientific, Verification, spawn_subagent)."""
from __future__ import annotations
import os, sys, json, time, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt168/scripts')]
import torch
import numpy as np
import common168 as C
from welq.models.sage_a15_stream import SageA15StreamModel
from welq.chat.sage_a15 import render_sage_text, spawn_subagent_tool_schema


SAMPLES = [
    ('multi_turn', [
        {'role': 'user', 'content': 'Name two primary colors.'},
        {'role': 'assistant', 'content': 'Red and blue.'},
        {'role': 'user', 'content': 'Which one is also the color of a clear sky?'},
        {'role': 'assistant', 'reasoning_content': 'A clear sky is blue.', 'content': 'Blue.'},
    ], None, False),
    ('scientific_reasoning', [
        {'role': 'system', 'content': 'You are a careful scientist.'},
        {'role': 'user', 'content': 'Why does a metal spoon feel colder than a wooden spoon at room temperature?'},
        {'role': 'assistant', 'reasoning_content': 'Both are at room temperature, but metal conducts heat away from the hand faster.',
         'content': 'Metal has much higher thermal conductivity, so it conducts heat away from your skin faster.'},
    ], None, False),
    ('verification', [
        {'role': 'system', 'content': 'You verify arithmetic carefully.'},
        {'role': 'user', 'content': 'Check whether 17 * 23 equals 391.'},
        {'role': 'assistant', 'reasoning_content': '17*23 = 17*20 + 17*3 = 340 + 51 = 391. Correct.',
         'content': 'Yes, 17 * 23 = 391.'},
    ], None, True),
    ('spawn_subagent', [
        {'role': 'system', 'content': 'You can orchestrate subagents.'},
        {'role': 'user', 'content': 'Delegate a short check of the statement 8+5=13 to a verifier.'},
        {'role': 'assistant', 'reasoning_content': 'Use spawn_subagent with the verifier role.',
         'content': '', 'tool_calls': [{'type': 'function', 'function': {
             'name': 'spawn_subagent', 'arguments': {'task': 'Check 8+5=13', 'role': 'verifier'}}}]},
        {'role': 'tool', 'content': 'Verified: 8+5=13 is correct.'},
        {'role': 'user', 'content': 'Report the result briefly.'},
        {'role': 'assistant', 'content': 'The verifier confirmed 8+5=13.'},
    ], [spawn_subagent_tool_schema()], False),
]


@torch.no_grad()
def main():
    out = C.RES / 'step0_sanity168.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time()
    tok = C.load_tok(C.SRC_ROOT)
    model = SageA15StreamModel(C.SRC, device=C.DEV, dtype=torch.bfloat16)
    lens = []; all_ids = []; all_tgt = []
    recs = []
    for name, msgs, tools, verify in SAMPLES:
        enc = C.encode_sage_text(tok, render_sage_text(tok, msgs, add_generation_prompt=False, tools=tools,
                                                       verification=verify, enable_thinking=True))
        # target = all tokens after the final assistant header (the last assistant turn body, including im_end)
        text = render_sage_text(tok, msgs, add_generation_prompt=False, tools=tools, verification=verify,
                                enable_thinking=True)
        enc2 = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(x) for x in enc2['input_ids']]
        offs = enc2['offset_mapping']
        hdr = '<|im_start|>assistant\n'
        starts = []
        pos = 0
        while True:
            i = text.find(hdr, pos)
            if i < 0: break
            starts.append(i + len(hdr)); pos = i + len(hdr)
        a = starts[-1]
        end = text.rfind('<|im_end|>')
        b = end + len('<|im_end|>') if end >= a else len(text)
        tpos = [i for i, (s, e) in enumerate(offs) if e > s and s < b and e > a]
        lens.append(len(ids)); all_ids.append(ids); all_tgt.append(tpos)
        recs.append(dict(name=name, n_tokens=len(ids), n_target=len(tpos),
                         verification=verify, has_tool_call=('<tool_call>' in text),
                         has_verification_tail=('Verification protocol: enabled' in text),
                         has_spawn=('spawn_subagent' in text), text_preview=text[:240]))
        print('[sanity]', name, 'tokens', len(ids), 'target', len(tpos), flush=True)
    Tmax = max(lens); B = len(lens)
    ids = torch.full((B, Tmax), C.EOS, dtype=torch.long)
    am = torch.zeros((B, Tmax), dtype=torch.long)
    valid_t = torch.zeros((B, Tmax), dtype=torch.bool)
    for j, (ids_j, tp) in enumerate(zip(all_ids, all_tgt)):
        L = len(ids_j); ids[j, :L] = torch.tensor(ids_j)
        vals = torch.zeros((L, Tmax - L), dtype=torch.long)
        am[j, :L] = 1; valid_t[j, :L] = True
    hidden = model.embed_ids(ids)
    geom = model.make_batch_geometry(hidden, am)
    for L in range(C.N_LAYERS):
        layer = model.load_layer(L)
        hidden = model.forward_layer(layer, hidden, geom, L)
        model.release_layer(layer)
        if L % 8 == 7 or L == 39:
            print(f'[sanity] layer {L} done {time.time()-t0:.0f}s', flush=True)
    h = model.norm(hidden)
    nlls = []
    for j, (ids_j, tpos) in enumerate(zip(all_ids, all_tgt)):
        rows = h[j, tpos].float()
        # score target tokens at tpos (hidden at pos-1 predicts token at pos)
        pred_pos = [p - 1 for p in tpos if p > 0]
        tgt_ids = [ids_j[p] for p in tpos if p > 0]
        lg = model.logits_rows(h[j, pred_pos])
        lp = torch.log_softmax(lg, dim=-1)
        nll = float(-lp.gather(1, torch.tensor(tgt_ids, device=lg.device)[:, None]).mean().item())
        ppl = math.exp(nll)
        recs[j]['nll'] = round(nll, 5); recs[j]['ppl'] = round(ppl, 4)
        nlls.append(nll)
        print('[sanity]', recs[j]['name'], 'ppl', round(ppl, 4), flush=True)
    summary = dict(kind='sanity168', samples=recs, mean_ppl=round(math.exp(sum(nlls)/len(nlls)), 4),
                   max_ppl=round(math.exp(max(nlls)), 4),
                   sane=bool(max(nlls) < 10.0), wall_s=round(time.time() - t0, 1))
    C.append(out, summary)
    print('SANITY168', json.dumps(summary, sort_keys=True), flush=True)
    assert summary['sane'], 'BF16 sanity PPL unexpectedly high'


if __name__ == '__main__':
    main()
