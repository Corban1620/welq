"""exp149 Step 2 finalize: strict integrity + zero-pickle safetensors conversion.

Verifies every legacy build layer, converts the checkpoint to zero-pickle
`.safetensors` (wlq_qwen4_safetensors_v1), verifies SHA256SUMS and reloads every
safe layer to assert bit_error==0, exact repack equality, exact bytes/ceilings,
rates/cold-floor guard, calibration metadata, and zero-leakage.
"""
from __future__ import annotations
import os, sys, json, time, math, gc, hashlib, argparse, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt149/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import numpy as np
import torch
import common149 as C
from welq.io.checkpoint import (convert_checkpoint, verify_directory,
                                load_struct_safetensors, tensor_map)
from welq.codebooks.col256 import (words_to_packed, packed_to_words,
                                   words_to_packed_frac, packed_to_words_frac)
from packed118 import count_layer_tensor_bytes, tensor_nbytes, packed_to_words_np


def repack_check(packed, E, M, N, k0, k1):
    nt = M // 256
    pk = packed.cpu().numpy()
    if k1 > 0:
        words = packed_to_words_frac(pk.astype(np.uint16), E * nt, N, k0, k1)
        rp = words_to_packed_frac(words, E * nt, N, k0, k1).reshape(tuple(pk.shape))
        assert np.array_equal(rp.astype(np.uint16), pk.astype(np.uint16)), 'frac repack mismatch'
    else:
        words = packed_to_words_np(pk, E * nt, N, k0)
        rp = words_to_packed(words, E * nt, N, k0).reshape(tuple(pk.shape))
        assert np.array_equal(rp.astype(np.uint32), pk.astype(np.uint32)), 'repack mismatch'


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tier', choices=['2.25', '3.0'], required=True)
    ap.add_argument('--keep-pt', action='store_true')
    ap.add_argument('--skip-convert', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    tag = '225' if args.tier == '2.25' else '30'
    spec = C.TIER_SPECS[args.tier]
    pt_dir = C.CKPT_225_PT if args.tier == '2.25' else C.CKPT_30_PT
    safe_dir = C.CKPT_225 if args.tier == '2.25' else C.CKPT_30
    floor = float(spec['floor']); ladder = tuple(spec['ladder'])
    bj = json.load(open(C.WORK / 'data' / ('layer_budgets_225.json' if args.tier == '2.25' else 'layer_budgets_30.json')))
    budgets = {int(i): int(b) for i, b in enumerate(bj['budgets'])}
    if args.tier == '2.25':
        excl_ceil = C.EXCL_225; incl_ceil = C.INCL_225; layer_ceil = C.LAYER_CEIL_225
    else:
        excl_ceil = C.EXCL_30; incl_ceil = C.INCL_30; layer_ceil = C.LAYER_CEIL_30
    assert sum(budgets.values()) == layer_ceil
    out_jsonl = C.RES / f'step2_finalize_{tag}.jsonl'
    if out_jsonl.exists(): out_jsonl.unlink()
    # ---------------- structural check on legacy PT (fast, before conversion) ----------------
    allowed = {f'layer_{L:02d}.pt' for L in range(40)} | {
        'engram_had128_nf4.bin', 'lm_head_int6.bin', 'embed_tokens.bin', 'fixed_text.pt',
        'lm_head_meta.json', 'progress.json'}
    extras = [p.name for p in pt_dir.iterdir() if p.name not in allowed]
    assert not extras, extras
    assert not (pt_dir / 'delta_scale_sidecar.json').exists()
    # ---------------- convert to zero-pickle safetensors ----------------
    conv_rec = None
    if not args.skip_convert:
        if safe_dir.exists():
            shutil.rmtree(safe_dir)
        print(f'[finalize149] converting {pt_dir.name} -> {safe_dir.name} ...', flush=True)
        conv = convert_checkpoint(pt_dir, safe_dir, verify=True, progress=True)
        assert conv['n_layers'] == 40
        conv_rec = {k: v for k, v in conv.items() if k != 'records'}
        conv_rec.update(kind='convert149', tier=args.tier, all_pass_all=True)
        C.append(out_jsonl, conv_rec)
    ver = verify_directory(safe_dir)
    C.append(out_jsonl, dict(kind='verify_safe149', tier=args.tier, **ver))
    print(f'[finalize149] safe verify {ver}', flush=True)

    # ---------------- integrity check over safe layers ----------------
    recs = []; cum_stored = 0; cum_budget = 0; repack_checks = 0; total_tensors = 0
    tot = {r: 0 for r in C.ALL_RATES}
    blogs = {}
    bl_path = C.RES / f'step2_build_{tag}.jsonl'
    if bl_path.exists():
        for r in C.rows(bl_path):
            if r.get('kind') == 'build_layer149':
                blogs[int(r['layer'])] = r
    for L in range(40):
        p = safe_dir / f'layer_{L:02d}.safetensors'
        assert p.exists(), p
        ld = load_struct_safetensors(p)
        assert int(ld['layer']) == L and ld['type'] in ('GDN', 'QSA')
        meta = ld['meta']; assert meta['type'] == ld['type']
        stored = count_layer_tensor_bytes(ld)
        assert stored == int(meta['stored_bytes']), (L, stored, meta['stored_bytes'])
        assert int(meta['bit_error_max']) == 0 and float(meta['bit_error']) == 0.0
        assert meta['tier'] == args.tier and meta['quant_mode'] == 'ultra'
        assert int(meta['cal_valid_tokens']) == C.TOTAL_TARGET
        assert meta['cal_source'] == 'cal_sc_qwen4'
        assert [int(x) for x in meta['cal_bucket_tokens']] == [C.BUCKET_TARGET] * 4
        counts_t = [int(x) for x in meta['counts_t']]; counts_q = [int(x) for x in meta['counts_q']]
        assert sum(counts_t) == 8 * C.TOTAL_TARGET and sum(counts_q) == 8 * C.TOTAL_TARGET
        ctb = np.asarray(meta['counts_t_bucket'], dtype=np.int64)
        cqb = np.asarray(meta['counts_q_bucket'], dtype=np.int64)
        assert ctb.shape == (4, 256) and cqb.shape == (4, 256)
        assert np.array_equal(ctb.sum(axis=0), np.asarray(counts_t))
        assert np.array_equal(cqb.sum(axis=0), np.asarray(counts_q))
        assert [int(ctb[k].sum()) for k in range(4)] == [8 * C.BUCKET_TARGET] * 4
        assert [int(cqb[k].sum()) for k in range(4)] == [8 * C.BUCKET_TARGET] * 4
        assert abs(float(meta['cal_bucket_weight']) * 4 - 1.0) < 1e-9
        assert float(meta['n_prior']) == 2048.0
        assert float(meta['floor']) == floor
        assert [float(x) for x in meta['ladder']] == list(ladder)
        rates_m = [round(float(x), 2) for x in meta['rates']]
        assert len(rates_m) == 256
        assert all(r in C.RATE_BYTES for r in rates_m)
        assert min(rates_m) >= floor - 1e-9
        if args.tier == '3.0':
            assert min(rates_m) >= 3.0 - 1e-9, ('cold floor guard failed', L, min(rates_m))
        # spine tensors
        for rel, e in ld['tensors'].items():
            kind = e['kind']
            if kind == 'raw':
                total_tensors += 1
            elif kind == 'int8':
                assert e['q'].dtype == torch.int8 and e['scale'].dtype == torch.float16
                assert int(e['q'].abs().max()) <= 127 and torch.isfinite(e['scale'].float()).all()
                total_tensors += 1
            elif kind == 'welq':
                assert e.get('v2') and int(e.get('tb_mode', -1)) == 2
                E = int(e['packed'].shape[0]); M = int(e['M']); N = int(e['N']); nt = M // 256
                k0 = int(e['k']); k1 = int(e.get('k_alt', 0) or 0); Lc = int(e['L']); nl = int(e['n_lut'])
                assert (k0, k1, Lc, nl) == (8, 0, 8, 1024), (L, rel, k0, k1, Lc, nl)
                assert tuple(e['packed'].shape) == (E, nt, N // 8, 32, k0)
                repack_check(e['packed'], E, M, N, k0, k1); repack_checks += 1; total_tensors += 1
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min()) > 0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
            else:
                raise ValueError(kind)
        ex = ld['experts']; counts = {}
        for direction in ('gateup', 'down'):
            ids_all = []; counts[direction] = {}
            for rate_s, grp in ex[direction].items():
                rate = round(float(rate_s), 2); ids = list(grp['expert_ids']); E = len(ids)
                assert E > 0 and rate in C.RATE_BYTES
                assert rate >= floor - 1e-9
                M, N = (1024, 2048) if direction == 'gateup' else (2048, 512); nt = M // 256
                k0 = int(grp['k']); k1 = int(grp.get('k_alt', 0) or 0); Lc = int(grp['L']); nl = int(grp['n_lut'])
                assert (k0, k1, Lc, nl) == C.RATE_CODEC[rate], (L, direction, rate, k0, k1, Lc, nl)
                assert grp.get('v2') and int(grp.get('tb_mode', -1)) == 2
                if k1 > 0:
                    lane_words = 9 if k1 == 5 else 11
                    assert tuple(grp['packed'].shape) == (E, nt, N // 8, 32, lane_words), (L, direction, rate_s, tuple(grp['packed'].shape))
                    assert grp['packed'].dtype == torch.uint16, (L, direction, rate_s, grp['packed'].dtype)
                else:
                    assert tuple(grp['packed'].shape) == (E, nt, N // 8, 32, k0), (L, direction, rate_s, tuple(grp['packed'].shape))
                    assert grp['packed'].dtype == torch.uint32, (L, direction, rate_s, grp['packed'].dtype)
                repack_check(grp['packed'], E, M, N, k0, k1); repack_checks += 1; total_tensors += 1
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min()) > 0
                assert torch.isfinite(grp['su'].float()).all() and torch.isfinite(grp['sv'].float()).all()
                ids_all += ids; counts[direction][rate] = E
            assert sorted(ids_all) == list(range(256)), (L, direction)
            assert counts[direction] == counts['gateup']
        for rs in ex['gateup']:
            assert list(ex['gateup'][rs]['expert_ids']) == list(ex['down'][rs]['expert_ids'])
        for r in C.ALL_RATES:
            tot[r] += counts['gateup'].get(round(r, 2), 0)
        # meta rate counts
        for r in C.ALL_RATES:
            key = str(float(r))
            assert int(meta['rate_counts'].get(key, 0)) == counts['gateup'].get(round(r, 2), 0), (L, r, meta['rate_counts'], counts)
        eb = sum(counts['gateup'].get(round(r, 2), 0) * C.RATE_BYTES[round(r, 2)] for r in C.ALL_RATES)
        assert int(meta['expert_bytes']) == eb, (L, meta['expert_bytes'], eb)
        assert stored == int(meta['spine_bytes']) + eb
        cum_stored += stored; cum_budget += int(budgets[L])
        assert cum_stored <= cum_budget, (L, cum_stored, cum_budget)
        assert int(meta['cumulative_stored']) == cum_stored and int(meta['cumulative_budget']) == cum_budget
        recs.append(dict(kind='integrity_layer149', tier=args.tier, layer=L, type=ld['type'],
                         stored_bytes=int(stored), budget=int(budgets[L]),
                         budget_slack=int(budgets[L] - stored), spine_bytes=int(meta['spine_bytes']),
                         expert_bytes=int(eb),
                         rate_counts={str(float(r)): counts['gateup'].get(round(r, 2), 0) for r in C.ALL_RATES},
                         units=int(meta['total_upgrade_units']),
                         bit_error_max=0.0, repack_equal=True,
                         cumulative_stored=int(cum_stored), cumulative_budget=int(cum_budget),
                         carry_after=int(cum_budget - cum_stored),
                         mean_rms_pct=round(100 * float(meta['mean_rms']), 4),
                         max_rms_pct=round(100 * float(meta['max_rms']), 4),
                         cal_hidden_sqnr_db=(float(blogs[L]['cal_hidden_sqnr_db']) if L in blogs else None),
                         cal_hidden_rms_pct=(float(blogs[L]['cal_hidden_rms_pct']) if L in blogs else None),
                         safe_file_bytes=int(p.stat().st_size)))
        del ld; gc.collect()
    assert len(recs) == 40
    # expected repack checks: 40*(number spine welq + 2 * n_rate_groups)
    # not hard-assert count beyond >=400; report exact
    # non-layer / lm_head / assets sizes from safe dir
    nl = load_struct_safetensors(safe_dir / 'non_layer.safetensors')
    nl_tm = tensor_map(nl)
    nl_tensor_bytes = int(sum(v.numel() * v.element_size() for v in nl_tm.values()))
    assert nl_tensor_bytes == C.EMBED_BYTES + C.FIXED_BYTES, (nl_tensor_bytes, C.EMBED_BYTES + C.FIXED_BYTES)
    lm = load_struct_safetensors(safe_dir / 'lm_head_int6.safetensors')
    lm_tm = tensor_map(lm)
    lm_tensor_bytes = int(sum(v.numel() * v.element_size() for v in lm_tm.values()))
    assert lm_tensor_bytes == C.LM_BYTES, (lm_tensor_bytes, C.LM_BYTES)
    del nl, nl_tm, lm, lm_tm; gc.collect()
    # replace engram copy with hardlink to shared frozen ENG_V2_FULL (same bytes/sha)
    eng_safe = safe_dir / 'engram_v2.bin'
    if eng_safe.exists():
        eng_sha = C.sha256_file(eng_safe)
        ref_sha = C.sha256_file(C.ENG_V2_FULL)
        assert eng_sha == ref_sha, (eng_sha, ref_sha)
        if not os.path.samefile(eng_safe, C.ENG_V2_FULL):
            eng_safe.unlink(); os.link(str(C.ENG_V2_FULL), str(eng_safe))
        assert os.path.samefile(eng_safe, C.ENG_V2_FULL)
    else:
        eng_sha = C.sha256_file(C.ENG_V2_FULL)
    eng_bytes = int((safe_dir / 'engram_v2.bin').stat().st_size)
    assert eng_bytes == 10_560_236_544 and eng_bytes <= C.ENG_CEIL
    gpu_excl = cum_stored + C.EMBED_BYTES + C.FIXED_BYTES
    gpu_incl = gpu_excl + C.LM_BYTES
    assert gpu_excl <= excl_ceil, (tier := args.tier, gpu_excl, excl_ceil)
    assert gpu_incl <= incl_ceil
    layer_slack = int(layer_ceil - cum_stored)
    assert 0 <= layer_slack <= 2_000_000, (args.tier, layer_slack)
    # zero-leakage recheck against full manifest from cal_sc manifest
    man = json.load(open(C.CAL_SC_MANIFEST))
    man_sha = hashlib.sha256((ROOT / 'welq/eval/MANIFEST.json').read_bytes()).hexdigest()
    assert man['manifest_sha256'] == man_sha and man['zero_leakage']
    tok = C.load_qwen4_tok()
    idx = C.load_manifest_leak_index()
    tok_pt = torch.load(str(C.CAL_SC), map_location='cpu', weights_only=False)
    assert len(tok_pt['windows']) == 192 and int(sum(len(w) for w in tok_pt['windows'])) == C.TOTAL_TARGET
    bc = [0, 0, 0, 0]
    for w, b in zip(tok_pt['windows'], tok_pt['buckets'].tolist()):
        bc[int(b)] += len(w)
    assert bc == [C.BUCKET_TARGET] * 4
    for i, w in enumerate(tok_pt['windows']):
        txt = tok.decode(w.tolist(), skip_special_tokens=False)
        leaked, why = C.detect_leak(txt, idx)
        assert not leaked, (i, why)
    leak_rec = dict(kind='leakage149', tier=args.tier, manifest_sha256=man_sha,
                    total_tokens=C.TOTAL_TARGET, n_windows=192, bucket_tokens=bc,
                    zero_leakage=True, overlap=0, onpolicy_fraction=man['onpolicy_fraction'],
                    cal_manifest_sha256=C.sha256_file(C.CAL_SC_MANIFEST))
    allowed_safe = ({f'layer_{L:02d}.safetensors' for L in range(40)} |
                    {'engram_v2.bin', 'engram_meta.json', 'lm_head_int6.safetensors',
                     'non_layer.safetensors', 'welq_config.json', 'SHA256SUMS', 'checkpoint_meta.json'})
    extras2 = [p.name for p in safe_dir.iterdir() if p.name not in allowed_safe]
    assert not extras2, extras2
    summary = dict(kind='integrity_global149', tier=args.tier, quant_mode='ultra',
                   layers_present=40, layers_expected=40, bit_error_max=0.0,
                   bit_error_all_zero=True, repack_equal_all=True, repack_checks=int(repack_checks),
                   tensors_checked=int(total_tensors), sidecar_bytes=0,
                   layer_stored_bytes=int(cum_stored), layer_budget_sum=int(cum_budget),
                   layer_final_slack=int(layer_slack),
                   gpu_text_excl_lm_head_bytes=int(gpu_excl),
                   gpu_text_excl_lm_head_gib=round(gpu_excl / 2**30, 6),
                   gpu_text_excl_ceiling=int(excl_ceil), gpu_text_excl_pass=bool(gpu_excl <= excl_ceil),
                   gpu_text_incl_lm_head_bytes=int(gpu_incl),
                   gpu_text_incl_lm_head_gib=round(gpu_incl / 2**30, 6),
                   gpu_text_incl_ceiling=int(incl_ceil), gpu_text_incl_pass=bool(gpu_incl <= incl_ceil),
                   lm_head_bytes=int(C.LM_BYTES), lm_head_ceiling=int(C.LM_BYTES),
                   engram_file_bytes=int(eng_bytes), engram_ceiling=int(C.ENG_CEIL),
                   engram_sha256=eng_sha, engram_pass=bool(eng_bytes <= C.ENG_CEIL),
                   embed_bytes=int(C.EMBED_BYTES), fixed_text_bytes=int(C.FIXED_BYTES),
                   rate_totals={str(float(r)): int(tot[r]) for r in C.ALL_RATES},
                   rate_totals_payload_bytes=int(sum(tot[r] * (C.RATE_BYTES[round(r, 2)] - 0) for r in C.ALL_RATES)),
                   floor=floor, cold_floor_guard=(3.0 if args.tier == '3.0' else None),
                   zero_pickle=True, safe_format='welq_qwen4_safetensors_v1',
                   safe_dir=str(safe_dir), safe_dir_sha256_manifest=C.sha256_file(safe_dir / 'SHA256SUMS'),
                   verify_wall_s=round(time.time() - t0, 1),
                   cal_source='cal_sc_qwen4 on-policy 393,216 tokens (87.5% v127 self-sampled)')
    out = C.RES / f'step2_integrity_{tag}.jsonl'
    with open(out, 'w') as f:
        for r in recs: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(summary, sort_keys=True) + '\n')
        f.write(json.dumps(leak_rec, sort_keys=True) + '\n')
    (safe_dir / 'checkpoint_meta.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    # refresh SHA256SUMS to include checkpoint_meta.json
    lines = []
    for p in sorted(safe_dir.iterdir()):
        if p.name == 'SHA256SUMS': continue
        if p.is_file() or p.is_symlink():
            lines.append(f'{C.sha256_file(p)}  {p.name}')
    (safe_dir / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    summary['safe_dir_sha256_manifest_final'] = C.sha256_file(safe_dir / 'SHA256SUMS')
    print('[finalize149] DONE', json.dumps({k: summary[k] for k in (
        'tier', 'layers_present', 'bit_error_max', 'repack_checks', 'tensors_checked',
        'layer_stored_bytes', 'layer_final_slack', 'gpu_text_excl_lm_head_bytes',
        'gpu_text_excl_ceiling', 'gpu_text_excl_pass', 'gpu_text_incl_pass',
        'rate_totals', 'verify_wall_s')}, sort_keys=True), flush=True)
    if not args.keep_pt:
        # remove legacy build dir after safe conversion verified
        shutil.rmtree(pt_dir, ignore_errors=True)
        print('[finalize149] removed legacy PT build dir', pt_dir, flush=True)


if __name__ == '__main__':
    main()
