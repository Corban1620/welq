"""exp158 recovery finalization after all 120 layer files + eval/WT2 teacher hidden
caches were written by the shared 40-layer build pass.

The original build failed at the cal-guard cache serialization (BF16 .numpy());
this script:
  1. re-propagates the 5x(512 train + 256 val) clean-cal guard streams through the
     exact 40-layer source model (same load/dequant path as build158.py) and writes
     cal_tr_pre.npy / cal_val_pre.npy;
  2. writes exact BF16 teacher head + H-weighted INT8 lm_head and non-layer tensors
     for all 3 tiers (same code as build158.py);
  3. writes manifest158.json and build158_summary from the 120 existing layer records.
No layer is re-quantized; existing layer files are read-only here.
"""
from __future__ import annotations
import os, sys, json, time, shutil, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt158/scripts'),
                str(ROOT / 'exp_opt/exp_opt146/scripts')]
import numpy as np
import torch
import torch.nn.functional as F
import common158 as C
import build158 as B
from safetensors.torch import save_file
from welq.models.nemochonk import (NemoChonkTextConfig, NemoChonkHFStore,
                                   dequantize_experts_chunked, wide_read)
from capture_ops146 import decoder_layer_forward_capture
from welq.quant.nemochonk_packed import read_layer_file, tensor_nbytes

DEV = torch.device('cuda:0')


@torch.no_grad()
def recompute_guard_caches():
    cfg = NemoChonkTextConfig.from_json(C.SRC_ROOT / 'config.json')
    store = NemoChonkHFStore(C.SRC)
    embed_gpu = store.text_tensor('embed_tokens.weight', device=DEV, dtype=torch.bfloat16)
    cal = C.load_cal()
    tr_ids = torch.from_numpy(cal[:, C.TRAIN_WIN, :C.STAGE3_TR_SEG].astype(np.int64))
    va_ids = torch.from_numpy(cal[:, C.VAL_WIN, :C.STAGE3_VA_SEG].astype(np.int64))
    x_tr = F.embedding(tr_ids.to(DEV), embed_gpu).to(torch.bfloat16).unsqueeze(2).expand(
        len(C.SOURCES), C.STAGE3_TR_SEG, 3, C.HIDDEN).contiguous()
    x_va = F.embedding(va_ids.to(DEV), embed_gpu).to(torch.bfloat16).unsqueeze(2).expand(
        len(C.SOURCES), C.STAGE3_VA_SEG, 3, C.HIDDEN).contiguous()
    del embed_gpu, tr_ids, va_ids; torch.cuda.empty_cache()
    t0 = time.time()
    for L in range(C.N_LAYERS):
        wp = store.load_layer(L, device=DEV, dtype=torch.bfloat16, experts='packed')
        store.close_files()
        w = {k: v for k, v in wp.items()
             if k not in ('ffn.experts_w1_weight', 'ffn.experts_w1_scale',
                          'ffn.experts_w2_weight', 'ffn.experts_w2_scale')}
        if 'ffn.experts_w1_weight' in wp:
            w['ffn.experts_w1'] = dequantize_experts_chunked(
                wp['ffn.experts_w1_weight'], wp['ffn.experts_w1_scale'], torch.bfloat16, device=DEV)
            w['ffn.experts_w2'] = dequantize_experts_chunked(
                wp['ffn.experts_w2_weight'], wp['ffn.experts_w2_scale'], torch.bfloat16, device=DEV)
        del wp; gc.collect(); torch.cuda.empty_cache()
        spec = cfg.layer_specs[L]
        x_tr = decoder_layer_forward_capture(x_tr, w, cfg, spec, hook=None).to(torch.bfloat16).contiguous()
        x_va = decoder_layer_forward_capture(x_va, w, cfg, spec, hook=None).to(torch.bfloat16).contiguous()
        del w; gc.collect(); torch.cuda.empty_cache()
        if (L + 1) % 8 == 0 or L == 39:
            B.log(f'[finish158] guard stream L{L+1}/40 wall={time.time()-t0:.1f}s')
    read_logit = store.text_tensor('wide_residual_readout.read_logit', device=DEV, dtype=torch.bfloat16)
    store.close_files()
    tr_rows = len(C.SOURCES) * C.STAGE3_TR_SEG
    va_rows = len(C.SOURCES) * C.STAGE3_VA_SEG
    trp = C.TEACHER / 'cal_tr_pre.npy'; vap = C.TEACHER / 'cal_val_pre.npy'
    trmm = np.lib.format.open_memmap(str(trp), mode='w+', dtype=np.uint16, shape=(tr_rows, C.HIDDEN))
    vamm = np.lib.format.open_memmap(str(vap), mode='w+', dtype=np.uint16, shape=(va_rows, C.HIDDEN))
    for si in range(len(C.SOURCES)):
        h = wide_read(x_tr[si:si + 1], read_logit)[0].to('cpu', dtype=torch.bfloat16)
        trmm[si * C.STAGE3_TR_SEG:(si + 1) * C.STAGE3_TR_SEG] = h.view(torch.int16).numpy().view(np.uint16)
        del h
        h = wide_read(x_va[si:si + 1], read_logit)[0].to('cpu', dtype=torch.bfloat16)
        vamm[si * C.STAGE3_VA_SEG:(si + 1) * C.STAGE3_VA_SEG] = h.view(torch.int16).numpy().view(np.uint16)
        del h
    trmm.flush(); vamm.flush(); del trmm, vamm, x_tr, x_va, read_logit
    gc.collect(); torch.cuda.empty_cache()
    B.log(f'[finish158] guard caches written wall={time.time()-t0:.1f}s')


@torch.no_grad()
def main():
    t0 = time.time()
    layer_rows = [r for r in C.rows(C.RES / 'step1_build158.jsonl') if r.get('kind') == 'build_layer158']
    assert len(layer_rows) == 120, len(layer_rows)
    for t in C.TIERS:
        for L in range(40):
            assert (C.CKPT[t] / f'layer_{L:02d}.safetensors').exists(), (t, L)
    # 1) guard stream caches
    recompute_guard_caches()
    # 2) non-layer tensors (identical to build158 tail)
    store = NemoChonkHFStore(C.SRC)
    embed_cpu = store.text_tensor('embed_tokens.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    norm_cpu = store.text_tensor('norm.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    rl_cpu = store.text_tensor('wide_residual_readout.read_logit', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    lm_bf16 = store.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).clone().contiguous()
    store.close_files()
    assert tensor_nbytes(embed_cpu) == C.EMBED_BYTES
    assert tensor_nbytes(norm_cpu) + tensor_nbytes(rl_cpu) == C.FINAL_BYTES
    save_file({'lm_head.weight': lm_bf16, 'norm.weight': norm_cpu},
              str(C.TEACHER / 'lm_head_bf16.safetensors'),
              metadata={'format': 'bf16_teacher_head_exp158'})
    sensz = np.load(C.WORK / 'sens158.npz')
    H_head = sensz['H_head'].astype(np.float32)
    lm_q, lm_scales, lm_rec = B.quantize_lm_head_int8(lm_bf16, H_head, chunk=4096, passes=2)
    assert lm_rec['stored_bytes'] == C.LM_HEAD_BYTES, (lm_rec, C.LM_HEAD_BYTES)
    for tier in C.TIERS:
        B.save_tensors(C.CKPT[tier] / 'embed_tokens.safetensors',
                       {'embed_tokens.weight': embed_cpu}, {'welq_format': 'nemochonk146'})
        B.save_tensors(C.CKPT[tier] / 'final.safetensors',
                       {'norm.weight': norm_cpu, 'wide_residual_readout.read_logit': rl_cpu},
                       {'welq_format': 'nemochonk146'})
        B.save_tensors(C.CKPT[tier] / 'lm_head.safetensors',
                       {'lm_head.weight': lm_q, 'lm_head.scales': lm_scales},
                       {'welq_format': 'nemochonk146', 'format': 'int8_row_symmetric_hweighted',
                        'rows': C.VOCAB, 'cols': C.HIDDEN, 'quant_recipe': 'LDLQ2+BCD2_hfull'})
        for fn in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
                   'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'):
            srcf = C.SRC_ROOT / fn
            if srcf.exists(): shutil.copy2(srcf, C.CKPT[tier] / fn)
    # 3) manifest + summary
    ev_man, convs = C.load_eval()
    wt2_man, _ = C.load_wt2()
    eval_rows = sum(len(c['tpos']) for c in convs)
    wt2_rows = 32 * (C.WINDOW_LEN - 1)
    epath = C.TEACHER / 'eval_hidden.npy'; wpath = C.TEACHER / 'wt2_hidden.npy'
    emm = np.load(str(epath), mmap_mode='r'); wmm = np.load(str(wpath), mmap_mode='r')
    assert tuple(emm.shape) == (eval_rows, C.HIDDEN), (emm.shape, eval_rows)
    assert tuple(wmm.shape) == (wt2_rows, C.HIDDEN), (wmm.shape, wt2_rows)
    # sanity: caches are non-zero and cal pre caches are valid BF16
    assert float(np.abs(emm[:256].astype(np.float32)).sum()) > 0
    assert float(np.abs(wmm[:256].astype(np.float32)).sum()) > 0
    trp = C.TEACHER / 'cal_tr_pre.npy'; vap = C.TEACHER / 'cal_val_pre.npy'
    trmm = np.load(str(trp), mmap_mode='r'); vamm = np.load(str(vap), mmap_mode='r')
    assert tuple(trmm.shape) == (5 * C.STAGE3_TR_SEG, C.HIDDEN)
    assert tuple(vamm.shape) == (5 * C.STAGE3_VA_SEG, C.HIDDEN)
    assert float(np.abs(trmm[:64].astype(np.float32)).sum()) > 0
    assert float(np.abs(vamm[:64].astype(np.float32)).sum()) > 0
    del emm, wmm, trmm, vamm
    eval_offsets = []; row = 0
    for ci, c in enumerate(convs):
        tpos = [int(p) for p in c['tpos']]
        eval_offsets.append(dict(idx=ci, id=c['id'], domain=c['domain'], offset=int(row), n_tokens=len(tpos)))
        row += len(tpos)
    assert row == eval_rows
    cal_man = json.load(open(C.CAL_MANIFEST))
    man = dict(kind='teacher_hidden_cache158', rows_eval=int(eval_rows), rows_wt2=int(wt2_rows),
               vocab=int(C.VOCAB), hidden=int(C.HIDDEN), dtype='bfloat16_uint16',
               eval_hidden_file='eval_hidden.npy', eval_shape=[int(eval_rows), int(C.HIDDEN)],
               eval_sha256=C.sha256_file(epath), eval_offsets=eval_offsets,
               wt2_hidden_file='wt2_hidden.npy', wt2_shape=[int(wt2_rows), int(C.HIDDEN)],
               wt2_hidden_sha256=C.sha256_file(wpath), wt2_per_window_rows=int(C.WINDOW_LEN - 1),
               cal_tr_pre_file='cal_tr_pre.npy', cal_tr_pre_shape=[5 * C.STAGE3_TR_SEG, int(C.HIDDEN)],
               cal_tr_pre_sha256=C.sha256_file(trp),
               cal_val_pre_file='cal_val_pre.npy', cal_val_pre_shape=[5 * C.STAGE3_VA_SEG, int(C.HIDDEN)],
               cal_val_pre_sha256=C.sha256_file(vap),
               head_file='lm_head_bf16.safetensors', head_sha256=C.sha256_file(C.TEACHER / 'lm_head_bf16.safetensors'),
               eval_suite_sha256=ev_man['suite_sha256'], wt2_sha256=wt2_man['npz_sha256'],
               cal_tokens_sha256=cal_man['tokens_sha256'],
               scratch_bytes=int(C.dir_bytes(C.TEACHER)),
               note='exact BF16 teacher eval/WT2 post-norm hidden + cal guard pre-final hidden; exact BF16 lm_head kept for on-the-fly teacher logits',
               status='PASS')
    (C.TEACHER / 'manifest158.json').write_text(json.dumps(man, indent=2, sort_keys=True))
    # dense aggregate recovered exactly from saved layer metadata (one tier carries shared dense8)
    dense_agg = dict(matrices=0, upgraded_welq=0, upgraded_int6=0, refreshed_int8=0,
                     weighted_rel_err_sum=0.0, weighted_rel_err_max=0.0, old_kinds={})
    for L in range(40):
        raw, dense, exp, info = read_layer_file(C.CKPT['2.50'] / f'layer_{L:02d}.safetensors')
        for rel, di in info['dense'].items():
            dense_agg['matrices'] += 1
            ok = str(di.get('old_kind', ''))
            dense_agg['old_kinds'][ok] = dense_agg['old_kinds'].get(ok, 0) + 1
            if ok == 'welq': dense_agg['upgraded_welq'] += 1
            elif ok == 'int6': dense_agg['upgraded_int6'] += 1
            elif ok == 'int8': dense_agg['refreshed_int8'] += 1
            e = float(di['weighted_rel_err'])
            dense_agg['weighted_rel_err_sum'] += e
            dense_agg['weighted_rel_err_max'] = max(dense_agg['weighted_rel_err_max'], e)
        del raw, dense, exp, info
    dense_agg['weighted_rel_err_mean'] = dense_agg['weighted_rel_err_sum'] / max(1, dense_agg['matrices'])
    # dedup + layer summary from existing 120 records
    ded = dict(hits=0, misses=0, unique=0, requests=0)
    layer_recs = []
    for L in range(40):
        recs = [r for r in layer_rows if int(r['layer']) == L]
        assert len(recs) == 3, (L, len(recs))
        r0 = recs[0]
        dd = r0.get('dedup_layer', {})
        h = int(dd.get('hits', 0)); m = int(dd.get('misses', 0))
        ded['hits'] += h; ded['misses'] += m; ded['unique'] += m
        layer_recs.append(dict(layer=L, wall_s=float(r0['layer_wall_s']),
                               quant_s=float(r0['quant_s']),
                               stored_bytes={x['tier']: x['stored_bytes'] for x in recs}))
    ded['requests'] = ded['hits'] + ded['misses']
    layer_total = sum(x['wall_s'] for x in layer_recs)
    summary = dict(kind='build158_summary', tiers=list(C.TIERS), n_layers=40,
                   h_tokens=int(C.H_TOKENS), h_windows=int(C.H_WIN_PER_SOURCE * len(C.SOURCES)),
                   total_wall_s=round(layer_total + (time.time() - t0), 1),
                   dedup_total=ded, dedup_hit_pct=round(100.0 * ded['hits'] / max(1, ded['requests']), 2),
                   dense8=dense_agg, lm_head=lm_rec, teacher_hidden=man,
                   disk_free_gib=C.disk_free_gib(), layer_recs=layer_recs,
                   recovery_note='shared 40-layer pass completed; non-layer guard caches/head finalized via finish_build158.py after BF16 numpy cast fix')
    out = C.RES / 'step1_build_summary158.jsonl'
    if out.exists(): out.unlink()
    C.append(out, summary)
    B.log('FINISH_BUILD158 DONE', wall_s=summary['total_wall_s'],
          dense_matrices=dense_agg['matrices'], dense_werr_mean=round(dense_agg['weighted_rel_err_mean'], 6),
          lm_head=lm_rec['stored_bytes'], disk_free_gib=C.disk_free_gib())


if __name__ == '__main__':
    main()
