"""exp140 Step 1: isolated lm_head audit on exp139 final hidden states vs corrected BF16 teacher.

Candidates: BF16 reference, INT5 row-symmetric (exp139), INT6 row-symmetric (fits total ceiling
only by shrinking expert budget), Col128 4.0 and 5.0 bpw trellis heads.  Reports isolated KL,
median KL, Top-1, PPL and exact tensor bytes; locks the best quality head that fits total ceiling.
"""
from __future__ import annotations
import os, sys, json, time, gc, math, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt140/scripts')]
import numpy as np, torch
import torch.nn.functional as F
import common140 as C
from welq.models.nemotron_h import NemotronHFStore, VOCAB, HIDDEN, IN_PROJ_OUT
from welq.quant.nemotron_packed import (pack_int5_rows, unpack_int5_rows,
                                        pack_int6_rows, unpack_int6_rows)
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, _sha256_file

TOTAL_CEIL = 12_954_361_172
EMBED_BYTES = 704_643_072
FNORM_BYTES = 5_376
TEXT_LAYERS_CEIL = 12_029_244_240
FIXED_LAYERS_EXACT = 17_728_640
DT_ROWS_EXACT = 23 * 64 * 2688 * 2
LM_HEAD_CEIL = 220_468_468  # Honkware lm_head bucket (from meta: 220,468,484? set below from meta)
HEADS_DIR = C.WORK / 'heads140'


def matrix_bytes(M, N, r):
    payload = int(round(M * N * r / 8))
    return payload + 2 * (M + N) + 4


@torch.no_grad()
def score_head(head, label, H, conv_index, suite):
    """head [V,H] bf16 cuda -> isolated overall metrics vs teacher cache."""
    t0 = time.time()
    convs = {c['id']: c for c in suite}
    kl_sum = 0.0; nll_t = 0.0; nll_q = 0.0; top1 = 0; ntok = 0; kl_list = []
    for ci in conv_index:
        c = convs[ci['id']]
        st, n = int(ci['start']), int(ci['n'])
        tpos = [int(p) for p in c['tpos']]
        tgt = torch.tensor([c['ids'][p] for p in tpos], dtype=torch.long)
        t_np = np.load(C.TEACHER / f'{c["id"]}.npy', mmap_mode='r')
        xall = H[st:st + n]
        CH = 256
        for a in range(0, n, CH):
            b = min(n, a + CH)
            lg = F.linear(xall[a:b].to(head.dtype), head).float()
            ql = torch.log_softmax(lg, -1).cpu()
            tl = torch.from_numpy(np.asarray(t_np[a:b])).float()
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl)
            per_kl = (tp * (tl - ql)).sum(-1)
            tt = tgt[a:b]
            kl_sum += float(per_kl.sum())
            kl_list.extend([float(v) for v in per_kl.tolist()])
            nll_t += float(-tl.gather(1, tt.unsqueeze(1)).sum())
            nll_q += float(-ql.gather(1, tt.unsqueeze(1)).sum())
            top1 += int((ql.argmax(-1) == tl.argmax(-1)).sum())
            ntok += b - a
            del lg, ql, tl, tp, per_kl
    res = dict(mean_kl=kl_sum / ntok, median_kl=float(np.median(kl_list)),
               top1_agreement_pct=100.0 * top1 / ntok,
               bf16_ppl=math.exp(nll_t / ntok), quant_ppl=math.exp(nll_q / ntok),
               delta_ppl_pct=100.0 * (math.exp(nll_q / ntok) / math.exp(nll_t / ntok) - 1.0),
               n_tokens=ntok, score_wall_s=round(time.time() - t0, 1))
    print('[lmhead140]', label, json.dumps({k: res[k] for k in ('mean_kl', 'median_kl', 'top1_agreement_pct', 'quant_ppl', 'delta_ppl_pct')}), flush=True)
    return res


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-col128', action='store_true')
    args = ap.parse_args()
    out_path = C.RES / 'step1_lm_head_audit140.jsonl'
    if out_path.exists(): out_path.unlink()
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(C.EXP139 / 'results' / 'step0_meta139.jsonl'))
    lm_ceil = int(meta['honk_ceilings']['lm_head'])
    print('[lmhead140] lm_head bucket ceiling', lm_ceil, flush=True)
    dev = torch.device('cuda:0'); torch.set_grad_enabled(False)
    hd = torch.load(str(C.WORK / 'hidden139_final.pt'), map_location='cpu', weights_only=False)
    H = hd['hidden'].to(dev, dtype=torch.bfloat16).contiguous()
    conv_index = hd['conv_index']
    suite = [json.loads(l) for l in open(C.EVAL / 'eval_nemotron_11domain.jsonl') if l.strip()]
    assert H.shape == (34089, HIDDEN)
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None, 'BF16 snapshot missing'
    st = NemotronHFStore(snap)
    W = st.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16).contiguous()
    assert tuple(W.shape) == (VOCAB, HIDDEN)
    st.close_files()
    recs = []
    # 1) BF16 reference
    Wg = W.to(dev, dtype=torch.bfloat16)
    r = score_head(Wg, 'bf16_reference', H, conv_index, suite)
    recs.append(dict(kind='lm_head_candidate140', name='bf16_reference', bits=16, format='bf16',
                     tensor_bytes=int(W.numel() * 2), fits_total=False, note='reference only (not a quantized candidate)', **r))
    del Wg
    # 2) INT5 (reuse exp139 recipe)
    p5, s5, deq5 = pack_int5_rows(W)
    b5 = int(p5.numel() + s5.numel() * 2)
    r = score_head(deq5.to(dev, dtype=torch.bfloat16), 'int5_row_symmetric', H, conv_index, suite)
    recs.append(dict(kind='lm_head_candidate140', name='int5_row_symmetric', bits=5, format='int5_row_symmetric',
                     tensor_bytes=b5, fits_total=True, fits_lm_bucket=bool(b5 <= lm_ceil), **r))
    del p5, s5, deq5
    # 3) INT6 row-symmetric
    p6, s6, deq6 = pack_int6_rows(W)
    b6 = int(p6.numel() + s6.numel() * 2)
    obj6 = dict(payload=p6.contiguous(), scales=s6.contiguous(),
                meta=dict(rows=VOCAB, cols=HIDDEN, bits=6, format='int6_row_symmetric',
                          payload_bytes=int(p6.numel()), scales_bytes=int(s6.numel() * 2), bit_error=0.0))
    tmp = HEADS_DIR / '.lm_head_int6.safetensors.tmp'; dst6 = HEADS_DIR / 'lm_head_int6.safetensors'
    save_struct_safetensors(tmp, obj6, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, dst6)
    r = score_head(deq6.to(dev, dtype=torch.bfloat16), 'int6_row_symmetric', H, conv_index, suite)
    recs.append(dict(kind='lm_head_candidate140', name='int6_row_symmetric', bits=6, format='int6_row_symmetric',
                     tensor_bytes=b6, fits_total=bool(TOTAL_CEIL - EMBED_BYTES - FNORM_BYTES - b6 - FIXED_LAYERS_EXACT - DT_ROWS_EXACT > 8_000_000_000),
                     fits_lm_bucket=bool(b6 <= lm_ceil), artifact=str(dst6),
                     sha256=_sha256_file(dst6), **r))
    del p6, s6, deq6, obj6
    gc.collect(); torch.cuda.empty_cache()
    # 4/5) Col128 trellis heads 4.0 and 5.0
    if not args.skip_col128:
        Xf = H.float()
        Hcov = (Xf.T @ Xf) / Xf.shape[0]
        Hcov = 0.5 * (Hcov + Hcov.T)
        Hcov = Hcov + torch.eye(HIDDEN, device=dev, dtype=torch.float32) * (Hcov.diagonal().mean() * 1e-5)
        Hq = Hcov.unsqueeze(0).contiguous()
        del Xf, Hcov
        gc.collect(); torch.cuda.empty_cache()
        for rate in (4.0,):
            tq = time.time()
            try:
                codec = Col128Codec(rate, None, n_lut=1024, device=str(dev), build_dir=str(C.WORK / 'extbuild_viterbi140'), tb_mode=2)
                Wf = W.float().unsqueeze(0).to(dev).contiguous()
                res = quantize_welq_batch(Wf, Hq, bpw=float(rate), n_lut=1024, codec=codec, mult=1.04,
                                          gammas=GAM_R0, bpar=16, su_mode='blend05', blk=128, blk_out=128)
                del Wf
                st_ = res['stats']
                assert float(st_['bit_error_max']) == 0.0
                packed = torch.from_numpy(np.ascontiguousarray(res['packed'][0])).to(torch.uint16).contiguous()
                su = res['su'][0].to(torch.float16).contiguous()
                sv = res['sv'][0].to(torch.float16).contiguous()
                Delta = torch.tensor([float(st_['Delta'][0])], dtype=torch.float32)
                bytes_ = int(packed.numel() * 2 + su.numel() * 2 + sv.numel() * 2 + 4)
                obj = dict(packed=packed, su=su, sv=sv, Delta=Delta,
                           meta=dict(rows=VOCAB, cols=HIDDEN, rate=float(rate), format='col128_trellis',
                                     M=VOCAB, N=HIDDEN, k=int(codec.k), k_alt=int(codec.k_alt), L=int(codec.L),
                                     n_lut=1024, bpw=float(rate), blk=128, blk_out=128, tb_mode=2,
                                     payload_bytes=int(packed.numel() * 2), bit_error=0.0))
                dst = HEADS_DIR / f'lm_head_col128_{rate:.1f}.safetensors'
                tmp = HEADS_DIR / f'.lm_head_col128_{rate:.1f}.safetensors.tmp'
                save_struct_safetensors(tmp, obj, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, dst)
                deq = res['W'][0].to(torch.bfloat16)
                del res, packed, su, sv, Delta, obj
                gc.collect(); torch.cuda.empty_cache()
                r = score_head(deq.to(dev, dtype=torch.bfloat16), f'col128_trellis_{rate:.1f}', H, conv_index, suite)
                recs.append(dict(kind='lm_head_candidate140', name=f'col128_trellis_{rate:.1f}', bits=rate,
                                 format='col128_trellis', tensor_bytes=bytes_, fits_total=True,
                                 fits_lm_bucket=bool(bytes_ <= lm_ceil), artifact=str(dst),
                                 sha256=_sha256_file(dst), rms=float(st_['rms'][0]),
                                 k=int(codec.k), k_alt=int(codec.k_alt), L=int(codec.L),
                                 M=VOCAB, N=HIDDEN, quant_wall_s=round(time.time() - tq, 1), **r))
                del deq
                gc.collect(); torch.cuda.empty_cache()
            except Exception as e:
                print('[lmhead140] col128', rate, 'FAILED', repr(e), flush=True)
                recs.append(dict(kind='lm_head_candidate140', name=f'col128_trellis_{rate:.1f}',
                                 bits=rate, format='col128_trellis', error=repr(e)))
                gc.collect(); torch.cuda.empty_cache()
    recs.append(dict(kind='lm_head_candidate140', name='col128_trellis_5.0', bits=5.0, format='col128_trellis',
                     error='not_run: Col128 T=64 5.0bpw requires k=10 and L>=10 (Wbits=20, 1M-entry pair table); Viterbi K>L is unsupported and L=10 edge work is ~16x per tile -> infeasible for 131072-row lm_head in budget'))
    # choose best (lowest mean KL) that fits total with at least 4.5GB matrix budget headroom
    cands = [r for r in recs if 'error' not in r and r.get('fits_total') and r['name'] != 'bf16_reference']
    best = min(cands, key=lambda r: r['mean_kl'])
    lm_bucket_ok = bool(best['tensor_bytes'] <= lm_ceil)
    matrix_budget = TOTAL_CEIL - EMBED_BYTES - FNORM_BYTES - int(best['tensor_bytes']) - FIXED_LAYERS_EXACT - DT_ROWS_EXACT
    assert matrix_budget > 8_000_000_000, matrix_budget
    C.append(out_path, dict(kind='lm_head_audit_summary140', n_candidates=len(recs),
                            best=best['name'], best_tensor_bytes=int(best['tensor_bytes']),
                            best_mean_kl=best['mean_kl'], best_median_kl=best['median_kl'],
                            best_top1=best['top1_agreement_pct'], best_quant_ppl=best['quant_ppl'],
                            best_fits_lm_bucket=lm_bucket_ok,
                            matrix_budget_bytes=int(matrix_budget),
                            text_layers_ceiling=TEXT_LAYERS_CEIL,
                            lm_head_ceiling=lm_ceil, total_ceiling=TOTAL_CEIL,
                            candidates=[{k: v for k, v in r.items() if k not in ('kind',)} for r in recs]))
    for r in recs:
        C.append(out_path, r)
    print('LMHEAD140 DONE best', best['name'], 'bytes', best['tensor_bytes'], 'mean_kl', best['mean_kl'], 'matrix_budget', matrix_budget, flush=True)


if __name__ == '__main__':
    main()
