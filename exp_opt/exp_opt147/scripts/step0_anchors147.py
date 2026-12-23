"""exp147 Step 0: record protected NemoChonk exp146 anchor bytes/quality (zero-new-base-model)."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt147/scripts'))
import common147 as C


def recs(fname):
    p = ROOT / 'exp_opt/exp_opt146/results' / fname
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    out = C.RES / 'step0_anchors147.jsonl'
    if out.exists(): out.unlink()
    integ = [r for r in recs('step1_integrity146.jsonl') if r.get('kind') == 'integrity_summary146'][-1]
    cmp = [r for r in recs('step3_compare146.jsonl') if r.get('kind') == 'compare146'][-1]
    m = cmp.get('metrics', {})
    prefill146 = [r for r in recs('step4_engine_bench146.jsonl') if r.get('kind') == 'engine_prefill2k146'][-1]
    rec = dict(kind='anchor147', base='NemoChonk-Nano-95B-A7B exp146 protected anchor',
               ckpt=str(C.CKPT146), n_layers=integ['n_layers'],
               total_text_bytes=integ['total_text_bytes'], total_text_ceiling=integ['total_text_ceiling'],
               total_layer_bytes=integ['total_layer_bytes'], total_layer_ceiling=integ['total_layer_ceiling'],
               text_slack_bytes=integ['total_text_ceiling'] - integ['total_text_bytes'],
               all_bit_error_zero=integ['all_bit_error_zero'],
               repack_equal_all=integ['repack_equal_all'],
               zero_pickle=integ['zero_pickle'],
               mean_kl=m['mean_kl_welq'], median_kl=m['median_kl_welq'], top1=m['top1_welq'],
               wt2_median_kl=m['wt2_median_kl_welq'], wt2_ppl=m['wt2_ppl_welq'],
               wt2_ppl_abl=m['wt2_ppl_abl'], domain_wins=m['dom_kl_wins'], domain_total=m['dom_total'],
               exp146_prefill2k_tok_s=prefill146['tok_s'])
    C.append(out, rec)
    print('[anchor147]', {k: rec[k] for k in ('n_layers','total_text_bytes','total_text_ceiling','mean_kl','exp146_prefill2k_tok_s')}, flush=True)
    # also copy the exp147 new INT8 artifact metadata lines into a compact record
    meta = json.loads((C.DSPINE_INT8 / 'dspine2_int8_meta.json').read_text())
    C.append(out, dict(kind='anchor147_int8', file_bytes=meta['file_bytes'],
                       artifact_gib=round(meta['file_bytes']/2**30, 6), within_limit=meta['within_limit'],
                       n_exact=meta['n_exact'], n_quant=meta['n_quant'],
                       quant_params=meta['quant_params'], exact_params=meta['exact_params'],
                       rel_l2=meta['rel_l2'], max_row_rel=meta['max_row_rel'],
                       file_sha256=meta['file_sha256']))

if __name__ == '__main__':
    main()
