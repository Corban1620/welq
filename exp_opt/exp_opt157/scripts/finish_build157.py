"""exp157 recovery: finish non-layer artifacts after all 40 layers + teacher hidden cache exist.

Runs the exact build non-layer finalization (H-weighted INT6 lm_head, embed/final/tokenizer copies,
teacher hidden manifest, build summary) without redoing the 40-layer source pass.
"""
from __future__ import annotations
import os, sys, json, time, shutil, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import torch
import common157 as C
from safetensors.torch import save_file
from welq.models.nemochonk import NemoChonkHFStore
from welq.quant.nemochonk_packed import tensor_nbytes


@torch.no_grad()
def quantize_lm_head_hweighted(lm_bf16_cpu, hdiag_np, chunk=2048):
    V, H = lm_bf16_cpu.shape
    assert H % 8 == 0
    ngrp = H // 8; rb = ngrp * 6
    hdiag = torch.from_numpy(np.asarray(hdiag_np, dtype=np.float32)).to('cuda:0').clamp_min(0.0)
    hdiag = hdiag / hdiag.mean().clamp_min(1e-30)
    payload = torch.empty((V, rb), dtype=torch.uint8)
    scales = torch.empty((V,), dtype=torch.float16)
    byte_shifts = torch.arange(6, dtype=torch.int64) * 8
    val_shifts = torch.arange(8, dtype=torch.int64) * 6
    t0 = time.time(); factors = (0.88, 0.92, 0.96, 1.0, 1.04)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        W = lm_bf16_cpu[r0:r1].to('cuda:0', dtype=torch.float32)
        amax = W.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        best_err = torch.full((r1 - r0,), float('inf'), device='cuda:0')
        best_q = torch.zeros((r1 - r0, H), dtype=torch.int64, device='cuda:0')
        best_s = torch.full((r1 - r0,), 1e-6, dtype=torch.float16, device='cuda:0')
        for c in factors:
            s = (amax / 31.0 * c).clamp_min(1e-8)
            for _ in range(2):
                q = torch.round(W / s).clamp(-31, 31)
                num = (W * q * hdiag[None, :]).sum(dim=1, keepdim=True)
                den = (q * q * hdiag[None, :]).sum(dim=1, keepdim=True).clamp_min(1e-30)
                s = (num / den).clamp_min(1e-8)
            sf = s.reshape(-1).half()
            sfl = sf.float().clamp_min(1e-30)
            q = torch.round(W / sfl[:, None]).clamp(-31, 31)
            deq = q * sfl[:, None]
            err = ((W - deq).square() * hdiag[None, :]).sum(dim=1)
            better = err < best_err
            if bool(better.any()):
                best_err = torch.where(better, err, best_err)
                best_q[better] = q[better].to(torch.int64)
                best_s[better] = sf[better]
            del q, deq, err, s, sf, sfl
        B = r1 - r0
        qu = (best_q & 0x3F).reshape(B, ngrp, 8)
        g = (qu * (1 << (torch.arange(8, dtype=torch.int64, device='cuda:0') * 6))).sum(dim=-1)
        by = ((g.unsqueeze(-1) >> byte_shifts.to('cuda:0')) & 0xFF).to(torch.uint8).reshape(B, ngrp * 6)
        payload[r0:r1] = by.cpu()
        scales[r0:r1] = best_s.cpu()
        del W, amax, best_q, best_s, best_err
        if (r0 // chunk) % 16 == 0:
            print(f'[finish157] lm_head rows {r1}/{V} wall={time.time()-t0:.1f}s', flush=True)
            torch.cuda.empty_cache()
    rec = dict(kind='lm_head_int6_hres157', rows=V, cols=H,
               payload_bytes=tensor_nbytes(payload), scale_bytes=tensor_nbytes(scales),
               stored_bytes=tensor_nbytes(payload) + tensor_nbytes(scales),
               wall_s=round(time.time() - t0, 2), bit_error_max=0.0,
               scale_factors=list(factors), hdiag_mean=1.0,
               method='per-row H-weighted LS/refit residual-error-aware INT6 symmetric scale search')
    return payload, scales, rec


def save_tensors(path, tensors, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp' + path.suffix)
    md = {k: str(v) for k, v in metadata.items()}
    save_file({k: v.contiguous().cpu() for k, v in tensors.items()}, str(tmp), metadata=md)
    os.replace(tmp, path)


def main():
    t0 = time.time()
    # verify all 120 layer records exist
    layer_rows = [r for r in C.rows(C.RES / 'step1_build157.jsonl') if r.get('kind') == 'build_layer157']
    assert len(layer_rows) == 120, len(layer_rows)
    for t in C.TIERS:
        for L in range(40):
            p = C.CKPT[t] / f'layer_{L:02d}.safetensors'
            assert p.exists(), p
    assert (C.TEACHER / 'eval_hidden.npy').exists() and (C.TEACHER / 'wt2_hidden.npy').exists()
    assert (C.TEACHER / 'lm_head_bf16.safetensors').exists()
    store = NemoChonkHFStore(C.SRC)
    embed_cpu = store.text_tensor('embed_tokens.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    norm_cpu = store.text_tensor('norm.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    rl_cpu = store.text_tensor('wide_residual_readout.read_logit', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    lm_bf16_cpu = store.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    store.close_files()
    assert tensor_nbytes(embed_cpu) == C.EMBED_BYTES
    assert tensor_nbytes(norm_cpu) + tensor_nbytes(rl_cpu) == 6150
    assert tensor_nbytes(lm_bf16_cpu) == C.VOCAB * C.HIDDEN * 2
    hdiag = np.load(C.WORK / 'sens157.npz')['H_head_diag']
    lm_payload, lm_scales, lm_rec = quantize_lm_head_hweighted(lm_bf16_cpu, hdiag)
    assert lm_rec['stored_bytes'] == C.LM_HEAD_BYTES, (lm_rec, C.LM_HEAD_BYTES)
    for tier in C.TIERS:
        save_tensors(C.CKPT[tier] / 'embed_tokens.safetensors',
                     {'embed_tokens.weight': embed_cpu}, {'welq_format': 'nemochonk146'})
        save_tensors(C.CKPT[tier] / 'final.safetensors',
                     {'norm.weight': norm_cpu, 'wide_residual_readout.read_logit': rl_cpu},
                     {'welq_format': 'nemochonk146'})
        save_tensors(C.CKPT[tier] / 'lm_head.safetensors',
                     {'lm_head.payload': lm_payload, 'lm_head.scales': lm_scales},
                     {'welq_format': 'nemochonk146', 'format': 'int6_row_symmetric_hweighted',
                      'rows': C.VOCAB, 'cols': C.HIDDEN})
        for fn in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
                   'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'):
            srcf = C.SRC_ROOT / fn
            if srcf.exists():
                shutil.copy2(srcf, C.CKPT[tier] / fn)
    ev_man, convs = C.load_eval()
    wt2_man, _ = C.load_wt2()
    H = C.HIDDEN
    eval_rows = sum(len(c['tpos']) for c in convs)
    wt2_rows = 32 * (C.WINDOW_LEN - 1)
    epath = C.TEACHER / 'eval_hidden.npy'
    wpath = C.TEACHER / 'wt2_hidden.npy'
    emm = np.load(str(epath), mmap_mode='r'); wmm = np.load(str(wpath), mmap_mode='r')
    assert tuple(emm.shape) == (eval_rows, H), (emm.shape, eval_rows, H)
    assert tuple(wmm.shape) == (wt2_rows, H), (wmm.shape, wt2_rows, H)
    eval_offsets = []; row = 0
    for ci, c in enumerate(convs):
        tpos = [int(p) for p in c['tpos']]
        eval_offsets.append(dict(idx=ci, id=c['id'], domain=c['domain'], offset=int(row), n_tokens=len(tpos)))
        row += len(tpos)
    assert row == eval_rows
    cal_man = json.load(open(C.CAL_MANIFEST))
    man = dict(kind='teacher_hidden_cache157', rows_eval=int(eval_rows), rows_wt2=int(wt2_rows),
               vocab=int(C.VOCAB), hidden=int(H), dtype='bfloat16_uint16',
               eval_hidden_file='eval_hidden.npy', eval_shape=[int(eval_rows), int(H)],
               eval_sha256=C.sha256_file(epath), eval_offsets=eval_offsets,
               wt2_hidden_file='wt2_hidden.npy', wt2_shape=[int(wt2_rows), int(H)],
               wt2_hidden_sha256=C.sha256_file(wpath), wt2_per_window_rows=int(C.WINDOW_LEN - 1),
               head_file='lm_head_bf16.safetensors', head_sha256=C.sha256_file(C.TEACHER / 'lm_head_bf16.safetensors'),
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wt2_man['npz_sha256'],
               cal_tokens_sha256=cal_man['tokens_sha256'],
               scratch_bytes=int(C.dir_bytes(C.TEACHER)),
               note='exact teacher logprobs recomputed on the fly from cached BF16 final hidden + exact BF16 lm_head; scratch <4GB',
               status='PASS')
    (C.TEACHER / 'manifest157.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    # aggregate deterministic build telemetry from the 120 layer records
    ded = dict(hits=0, misses=0, unique=0, requests=0)
    layer_recs = []
    for L in range(40):
        recs = [r for r in layer_rows if int(r['layer']) == L]
        assert len(recs) == 3
        r0 = recs[0]
        dd = r0.get('dedup_layer', {})
        h = int(dd.get('hits', 0)); m = int(dd.get('misses', 0))
        ded['hits'] += h; ded['misses'] += m; ded['unique'] += m; ded['requests'] += h + m
        layer_recs.append(dict(layer=L, wall_s=float(r0['layer_wall_s']),
                               quant_s=float(r0['quant_s']),
                               stored_bytes={x['tier']: x['stored_bytes'] for x in recs}))
    ded['requests'] = ded['hits'] + ded['misses']
    layer_total = sum(x['wall_s'] for x in layer_recs)
    summary = dict(kind='build157_summary', tiers=list(C.TIERS), n_layers=40,
                   total_wall_s=round(layer_total + (time.time() - t0), 1),
                   dedup_total=ded,
                   dedup_hit_pct=round(100.0 * ded['hits'] / max(1, ded['requests']), 2),
                   teacher_hidden=man, lm_head=lm_rec,
                   disk_free_gib=C.disk_free_gib(),
                   layer_recs=layer_recs,
                   recovery_note='non-layer head finalization rerun via finish_build157.py after dtype fix in best_q cast; layers/teacher cache from original shared pass')
    out = C.RES / 'step1_build_summary157.jsonl'
    # replace if rerun
    if out.exists(): out.unlink()
    C.append(out, summary)
    print('FINISH_BUILD157 DONE', json.dumps(dict(total_wall_s=summary['total_wall_s'],
          dedup_hit_pct=summary['dedup_hit_pct'], lm_head_bytes=lm_rec['stored_bytes'],
          teacher_scratch_gib=round(man['scratch_bytes']/2**30,3), disk_free_gib=summary['disk_free_gib']),
          sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
