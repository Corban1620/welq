"""exp146 Step 1 finalize: reload-validate all 40 zero-pickle layer files + exact byte ceilings."""
from __future__ import annotations
import os, sys, json, time, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np, torch
import common146 as C
from safetensors import safe_open
from safetensors.torch import load_file
from welq.quant.nemochonk_packed import (read_layer_file, quantized_entry_nbytes, tensor_nbytes,
    packed_to_words_np, quantized_entry_nbytes)
from welq.codebooks.col256 import words_to_packed


def verify_int6(payload, scales, cols):
    V, rb = payload.shape
    assert rb == cols * 6 // 8 and payload.dtype == torch.uint8 and scales.dtype == torch.float16
    assert torch.isfinite(scales.float()).all() and float(scales.float().min()) > 0
    # unpack/repack equality on all rows in chunks
    ngrp = cols // 8
    bs = torch.arange(6, dtype=torch.int64) * 8
    vs = torch.arange(8, dtype=torch.int64) * 6
    for r0 in range(0, V, 4096):
        r1 = min(V, r0 + 4096)
        p = payload[r0:r1].to(torch.int64).reshape(r1 - r0, ngrp, 6)
        g = (p * (1 << bs)).sum(-1)
        vals = ((g.unsqueeze(-1) >> vs) & 0x3F).reshape(r1 - r0, cols)
        qu = vals.reshape(r1 - r0, ngrp, 8)
        g2 = (qu * (1 << (torch.arange(8, dtype=torch.int64) * 6))).sum(-1)
        by = ((g2.unsqueeze(-1) >> bs) & 0xFF).to(torch.uint8).reshape(r1 - r0, rb)
        assert torch.equal(by, payload[r0:r1]), 'int6 repack mismatch'


def main():
    t0 = time.time()
    bud = C.load_abliter8_budgets()
    out = C.RES / 'step1_integrity146.jsonl'
    if out.exists(): out.unlink()
    layer_recs = []
    tot_layer = 0
    for L in range(40):
        p = C.CKPT / f'layer_{L:02d}.safetensors'
        assert p.exists(), p
        raw, dense, exp, info = read_layer_file(p)
        # raw exact
        raw_bytes = sum(tensor_nbytes(t) for t in raw.values())
        assert raw_bytes == bud['exact'][L], (L, raw_bytes, bud['exact'][L])
        # dense entries repack
        repack_checks = 0
        dense_bytes = 0
        for rel, e in dense.items():
            dense_bytes += quantized_entry_nbytes(e)
            if e['kind'] == 'welq':
                E = int(e['packed'].shape[0]); M, N, k = int(e['M']), int(e['N']), int(e['k']); nt = M // 256
                words = packed_to_words_np(e['packed'].numpy(), E * nt, N, k)
                rp = words_to_packed(words, E * nt, N, k).reshape(tuple(e['packed'].shape))
                assert np.array_equal(rp, e['packed'].numpy()), (L, rel, 'repack')
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min()) > 0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
                repack_checks += 1
            elif e['kind'] == 'int6':
                verify_int6(e['payload'], e['scale'], e['shape'][1]); repack_checks += 1
            elif e['kind'] == 'int8':
                assert e['q'].dtype == torch.int8 and e['scale'].dtype == torch.float16
                assert int(e['q'].abs().max()) <= 127
                assert torch.isfinite(e['scale'].float()).all() and float(e['scale'].float().min()) > 0
                assert int(e['scale'].numel()) == int(e['shape'][0])
                repack_checks += 1
        # expert groups
        expert_bytes = 0; rate_counts = {'w1': {}, 'w2': {}}
        for direction in ('w1', 'w2'):
            cov = []
            for rate_s, grp in exp[direction].items():
                E = len(grp['expert_ids']); M, N, k = int(grp['M']), int(grp['N']), int(grp['k']); nt = M // 256
                assert E == int(grp['packed'].shape[0])
                words = packed_to_words_np(grp['packed'].numpy(), E * nt, N, k)
                rp = words_to_packed(words, E * nt, N, k).reshape(tuple(grp['packed'].shape))
                assert np.array_equal(rp, grp['packed'].numpy()), (L, direction, rate_s, 'repack')
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min()) > 0
                assert torch.isfinite(grp['su'].float()).all() and torch.isfinite(grp['sv'].float()).all()
                expert_bytes += sum(tensor_nbytes(grp[f]) for f in ('packed', 'su', 'sv', 'Delta'))
                repack_checks += 1
                cov.extend(grp['expert_ids'])
                rate_counts[direction][rate_s] = E
            if exp[direction]:
                assert sorted(cov) == list(range(C.N_EXPERTS)), (L, direction, len(cov))
        stored = raw_bytes + dense_bytes + expert_bytes
        assert stored == int(info['stored_bytes']), (L, stored, info['stored_bytes'])
        assert stored <= bud['layer'][L], (L, stored, bud['layer'][L])
        assert dense_bytes <= bud['dense'][L], (L, dense_bytes, bud['dense'][L])
        assert expert_bytes <= bud['expert'][L], (L, expert_bytes, bud['expert'][L])
        assert info.get('bit_error_max', 0.0) == 0.0
        # no-pickle: safetensors only, verify header opens and no torch.load used
        with safe_open(str(p), framework='pt', device='cpu') as f:
            md = dict(f.metadata() or {})
        assert md.get('welq_format') == 'nemochonk_layer146'
        tot_layer += stored
        rec = dict(kind='integrity_layer146', layer=L, stored_bytes=int(stored),
                   layer_ceiling=int(bud['layer'][L]), slack_bytes=int(bud['layer'][L] - stored),
                   raw_bytes=int(raw_bytes), dense_bytes=int(dense_bytes), expert_bytes=int(expert_bytes),
                   dense_ceiling=int(bud['dense'][L]), expert_ceiling=int(bud['expert'][L]),
                   repack_checks=int(repack_checks), bit_error_max=0.0,
                   rate_counts=rate_counts, file_bytes=int(p.stat().st_size),
                   file_sha256=C.sha256_file(p))
        C.append(out, rec); layer_recs.append(rec)
        print(f'[final L{L:02d}] stored={stored}/{bud["layer"][L]} slack={bud["layer"][L]-stored} repack={repack_checks} rates={rate_counts}', flush=True)
    # non-layer buckets
    emb = load_file(str(C.CKPT / 'embed_tokens.safetensors'))
    fin = load_file(str(C.CKPT / 'final.safetensors'))
    lm = load_file(str(C.CKPT / 'lm_head.safetensors'))
    emb_b = sum(tensor_nbytes(t) for t in emb.values())
    fin_b = sum(tensor_nbytes(t) for t in fin.values())
    lm_b = sum(tensor_nbytes(t) for t in lm.values())
    verify_int6(lm['lm_head.payload'], lm['lm_head.scales'], C.HIDDEN)
    assert emb_b <= bud['embed'], (emb_b, bud['embed'])
    assert fin_b <= bud['final'], (fin_b, bud['final'])
    assert lm_b <= bud['lm_head'], (lm_b, bud['lm_head'])
    total_text = emb_b + fin_b + lm_b + tot_layer
    # no pickle/stray files: every weight file in checkpoint dir is safetensors (except JSON/config copies)
    for f in C.CKPT.iterdir():
        if f.is_file():
            assert f.suffix in ('.safetensors', '.json', '.jinja', '.py'), f
            assert f.suffix not in ('.pt', '.pth', '.bin', '.pkl', '.pickle'), f
    # copy tokenizer/config for standalone serving
    import shutil
    for name in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
                 'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'):
        src = C.WORK / 'src_root' / name
        if src.exists():
            shutil.copy2(src, C.CKPT / name)
    cfg = json.loads((C.WORK / 'src_root' / 'config.json').read_text())
    meta_out = dict(
        kind='welq_nemochonk_v146_config', format='nemochonk_layer146',
        model_family='nemochonk', model_repo='mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF',
        baseline_repo='abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-2.18bpw',
        config=cfg, n_layers=40, hidden=3072, vocab=262144, n_experts=512,
        layer_outputs=[], bit_error_all_zero=True, zero_pickle=True,
        buckets=dict(embed_tokens=emb_b, lm_head=lm_b, text_final=fin_b, text_layers=tot_layer),
        ceilings=dict(embed_tokens=bud['embed'], lm_head=bud['lm_head'], text_final=bud['final'],
                      text_layers=bud['text_layers'], text_total_excl_vision_mtp=bud['text_total_excl_vision_mtp']),
        total_text_bytes=int(total_text), total_text_ceiling=int(bud['text_total_excl_vision_mtp']),
        total_text_slack=int(bud['text_total_excl_vision_mtp'] - total_text),
        layer_rate_counts={str(r['layer']): r['rate_counts'] for r in layer_recs})
    (C.CKPT / 'welq_config.json').write_text(json.dumps(meta_out, indent=2, sort_keys=True))
    summary = dict(kind='integrity_summary146', n_layers=40, all_bit_error_zero=True, repack_equal_all=True,
                   total_layer_bytes=int(tot_layer), total_layer_ceiling=int(bud['text_layers']),
                   embed_bytes=int(emb_b), lm_head_bytes=int(lm_b), final_bytes=int(fin_b),
                   total_text_bytes=int(total_text), total_text_ceiling=int(bud['text_total_excl_vision_mtp']),
                   total_text_slack=int(bud['text_total_excl_vision_mtp'] - total_text),
                   max_layer_slack=int(max(r['slack_bytes'] for r in layer_recs)),
                   total_repack_checks=int(sum(r['repack_checks'] for r in layer_recs)),
                   zero_pickle=True, wall_s=round(time.time() - t0, 1))
    for k in ('embed_ok', 'lm_ok', 'layers_ok', 'total_ok'):
        pass
    assert total_text <= bud['text_total_excl_vision_mtp']
    C.append(out, summary)
    print('FINALIZE146', json.dumps(summary, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
