"""exp128 Step 1 strict disk-reload integrity for 12GB v128 checkpoint + zero-leakage audit."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts',
           ROOT/'exp_opt/exp_opt128/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from common128 import (RES, WORK, WORK_REAL, V121, V123, V128, ENG_V2_FULL, CAL_BAL, BUDGET_SUM,
                       EXCL_CEIL, INCL_CEIL, LM_CEIL, ENG_CEIL, RATE_BYTES, RATE_CODEC, ALLOC12,
                       P2_GAMMAS, V113_MD5, V95_MD5, sha256_file, md5_file, files_snapshot,
                       load_manifest_leak_index, detect_leak, norm_text, sha, TOTAL_TARGET,
                       BUCKET_TARGET, MANIFEST, MANIFEST127, MIA)
from welq.codebooks.col256 import words_to_packed, packed_to_words, words_to_packed_frac, packed_to_words_frac
from packed118 import count_layer_tensor_bytes, tensor_nbytes, packed_to_words_np


def repack_check(packed, E, M, N, k0, k1):
    nt = M // 256
    pk = packed.cpu().numpy()
    if k1 > 0:
        words = packed_to_words_frac(pk.astype(np.uint16), E * nt, N, k0, k1)
        rp = words_to_packed_frac(words, E * nt, N, k0, k1).reshape(tuple(pk.shape))
        assert np.array_equal(rp.astype(np.uint16), pk), 'frac repack mismatch'
    else:
        words = packed_to_words_np(pk, E * nt, N, k0)
        rp = words_to_packed(words, E * nt, N, k0).reshape(tuple(pk.shape))
        assert np.array_equal(rp.astype(np.uint32), pk), 'repack mismatch'


@torch.no_grad()
def main():
    t0 = time.time()
    metas = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt123/results/step0_mia_meta123.jsonl') if l.strip()]
    budgets = {int(r['layer']): int(r['bytes']) for r in metas
               if r.get('kind') == 'mia_layer123' and r['tag'] == 'v3-12GB'}
    assert len(budgets) == 40 and sum(budgets.values()) == BUDGET_SUM
    lock = [json.loads(l) for l in open(RES / 'step0_lock128.jsonl') if l.strip()][-1]
    assert lock['outcome'] == 'locked', lock
    label = lock['winner']; assert label in ALLOC12, label
    spec = ALLOC12[label]
    gamma_tag = str(spec['gamma_tag'])
    lock_g = [float(x) for x in spec['expert_gammas']]
    assert gamma_tag in ('P2B16', 'P4aB16')
    assert not (V128 / 'delta_scale_sidecar.json').exists()
    allowed = {'layer_%02d.pt' % L for L in range(40)} | {'engram_had128_nf4.bin', 'lm_head_int6.bin',
               'embed_tokens.bin', 'fixed_text.pt', 'lm_head_meta.json', 'progress.json', 'checkpoint_meta.json'}
    extras = [p.name for p in V128.iterdir() if p.name not in allowed]
    assert not extras, extras
    shared = {}
    for name, src in [('engram_had128_nf4.bin', ENG_V2_FULL), ('lm_head_int6.bin', V121 / 'lm_head_int6.bin'),
                      ('embed_tokens.bin', V121 / 'embed_tokens.bin')]:
        dst = V128 / name
        assert os.path.samefile(Path(os.path.realpath(src)), dst), (name, 'not hardlinked to', src)
        try:
            src_s = str(Path(os.path.realpath(src)).relative_to(ROOT))
        except ValueError:
            src_s = str(Path(os.path.realpath(src)))
        shared[name] = dict(bytes=int(dst.stat().st_size), hardlink_samefile=True, source=src_s,
                            nlink=int(dst.stat().st_nlink))
    assert shared['engram_had128_nf4.bin']['bytes'] == 10560236544
    assert shared['lm_head_int6.bin']['bytes'] == 381916160
    assert shared['embed_tokens.bin']['bytes'] == 1017118720
    shared['fixed_text.pt'] = dict(bytes=int((V128 / 'fixed_text.pt').stat().st_size),
                                   hardlink_samefile=False,
                                   source='copy of exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121/fixed_text.pt',
                                   nlink=int((V128 / 'fixed_text.pt').stat().st_nlink))
    assert shared['fixed_text.pt']['bytes'] == 8407228
    assert not (V128 / 'engram_nf4_lut.bin').exists()
    fixed = torch.load(str(V128 / 'fixed_text.pt'), map_location='cpu', weights_only=False)
    fixed_tensor_bytes = int(sum(t.numel() * t.element_size() for t in fixed['tensors'].values()))
    assert fixed_tensor_bytes == 8_404_992, fixed_tensor_bytes
    del fixed
    blog = {int(r['layer']): r for r in (json.loads(l) for l in open(RES / 'step1_build128.jsonl') if l.strip())
            if r.get('kind') == 'build_layer128'}
    assert len(blog) == 40, len(blog)
    recs = []; cum_stored = 0; cum_budget = 0; repack_checks = 0; total_tensors = 0; layer_file_bytes = 0
    tot = {2.0: 0, 2.5: 0, 2.75: 0, 3.0: 0}
    for L in range(40):
        p = V128 / f'layer_{L:02d}.pt'; assert p.exists()
        ld = torch.load(str(p), map_location='cpu', weights_only=False)
        assert ld['layer'] == L and ld['type'] in ('GDN', 'QSA')
        assert ld['format'] == 'welq_qwen4_35b_12gb_v128_layer_v1', ld['format']
        meta = ld['meta']; assert meta['type'] == ld['type']
        stored = count_layer_tensor_bytes(ld)
        assert stored == int(meta['stored_bytes']), (L, stored, meta['stored_bytes'])
        assert int(meta['bit_error_max']) == 0 and float(meta['bit_error']) == 0.0
        assert int(meta['cal_valid_tokens']) == 800000 and meta['cal_source'] == 'cal_bal_qwen4'
        assert [int(x) for x in meta['cal_bucket_tokens']] == [200000] * 4
        assert int(round(float(meta['cal_bucket_weight']) * 4)) == 1
        counts_t = [int(x) for x in meta['counts_t']]; counts_q = [int(x) for x in meta['counts_q']]
        assert sum(counts_t) == 8 * 800000 and sum(counts_q) == 8 * 800000
        ctb = np.asarray(meta['counts_t_bucket'], dtype=np.int64); cqb = np.asarray(meta['counts_q_bucket'], dtype=np.int64)
        assert ctb.shape == (4, 256) and cqb.shape == (4, 256)
        assert np.array_equal(ctb.sum(axis=0), np.asarray(counts_t))
        assert np.array_equal(cqb.sum(axis=0), np.asarray(counts_q))
        assert [int(ctb[k].sum()) for k in range(4)] == [8 * 200000] * 4
        assert [int(cqb[k].sum()) for k in range(4)] == [8 * 200000] * 4
        assert meta['gamma_tag'] == gamma_tag, (L, meta['gamma_tag'], gamma_tag)
        assert [float(x) for x in meta['gammas']] == lock_g, (L, meta['gammas'], lock_g)
        assert meta['spine_gamma_tag'] == 'P2B16' and [float(x) for x in meta['spine_gammas']] == list(P2_GAMMAS)
        assert meta['p2b16_chosen'] == 'P2B16'
        assert int(meta['tb_mode']) == 2 and int(meta['wrap_steps']) == 32
        assert float(meta['n_prior']) == 2048.0
        assert meta['recipe_tag'] == label and meta['allocation'] == label and meta['allocation_policy'] == label
        assert meta['build_source'] == 'exp_opt128'
        rates_m = [float(x) for x in meta['rates']]
        assert len(rates_m) == 256 and all(round(x, 2) in RATE_BYTES for x in rates_m)
        c20 = sum(1 for x in rates_m if abs(x - 2.0) < 1e-9)
        c25 = sum(1 for x in rates_m if abs(x - 2.5) < 1e-9)
        c30 = sum(1 for x in rates_m if abs(x - 3.0) < 1e-9)
        assert c20 + c25 + c30 == 256
        assert int(meta['n_2_0']) == c20 and int(meta['n_2_5']) == c25 and int(meta['n_2_75']) == 0 and int(meta['n_3_0']) == c30
        if spec['mode'] == '25only':
            assert c30 == 0, (L, c30)
        else:
            assert c30 == 2 and c25 >= 0, (L, c30, c25)
        units = c25 + 2 * c30
        assert units == int(meta['target_units'])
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
                assert e.get('v2') and int(e.get('tb_mode', -1)) == 2, (L, rel)
                E = int(e['packed'].shape[0]); M = int(e['M']); N = int(e['N']); nt = M // 256
                k0 = int(e['k']); k1 = int(e.get('k_alt', 0) or 0); Lc = int(e['L']); nl = int(e['n_lut'])
                assert (k0, k1, Lc, nl) == (8, 0, 8, 1024), (L, rel, k0, k1, Lc, nl)
                assert tuple(e['packed'].shape) == (E, nt, N // 8, 32, k0), (L, rel, tuple(e['packed'].shape))
                repack_check(e['packed'], E, M, N, k0, k1); repack_checks += 1; total_tensors += 1
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min()) > 0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
            else:
                raise ValueError(kind)
        ex = ld['experts']; counts = {}; cov = {}
        for direction in ('gateup', 'down'):
            ids_all = []; counts[direction] = {}
            for rate_s, grp in ex[direction].items():
                rate = round(float(rate_s), 2); ids = list(grp['expert_ids']); E = len(ids)
                assert E > 0, (L, direction, rate_s, 'empty group')
                M, N = (1024, 2048) if direction == 'gateup' else (2048, 512); nt = M // 256
                k0 = int(grp['k']); k1 = int(grp.get('k_alt', 0) or 0); Lc = int(grp['L']); nl = int(grp['n_lut'])
                assert rate in RATE_CODEC and (k0, k1, Lc, nl) == RATE_CODEC[rate], (L, direction, rate, k0, k1, Lc, nl)
                assert grp.get('v2') and int(grp.get('tb_mode', -1)) == 2, (L, direction, rate_s)
                assert [float(x) for x in grp.get('gammas', [])] == lock_g, (L, direction, rate_s, grp.get('gammas'))
                exp_last = (k0 + k1) if k1 > 0 else k0
                assert tuple(grp['packed'].shape) == (E, nt, N // 8, 32, exp_last), (L, direction, rate_s)
                repack_check(grp['packed'], E, M, N, k0, k1); repack_checks += 1; total_tensors += 1
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min()) > 0
                assert torch.isfinite(grp['su'].float()).all() and torch.isfinite(grp['sv'].float()).all()
                ids_all += ids; counts[direction][rate] = E
            assert sorted(ids_all) == list(range(256)), (L, direction)
        assert counts['gateup'] == counts['down']
        for rs in ex['gateup']:
            assert list(ex['gateup'][rs]['expert_ids']) == list(ex['down'][rs]['expert_ids'])
        for r in RATE_BYTES:
            tot[r] += counts['gateup'].get(r, 0)
        assert counts['gateup'].get(2.0, 0) == int(meta['n_2_0'])
        assert counts['gateup'].get(2.5, 0) == int(meta['n_2_5'])
        assert counts['gateup'].get(3.0, 0) == int(meta['n_3_0'])
        assert sum(counts['gateup'].values()) == 256
        eb = sum(counts['gateup'].get(r, 0) * RATE_BYTES[r] for r in RATE_BYTES)
        assert int(meta['expert_bytes']) == eb, (L, meta['expert_bytes'], eb)
        units_twice = sum(counts['gateup'].get(r, 0) * int(round(4 * (r - 2.0))) for r in RATE_BYTES)
        assert units_twice == 2 * int(meta['target_units']), (L, units_twice, meta['target_units'])
        assert stored == int(meta['spine_bytes']) + int(meta['expert_bytes'])
        cum_stored += stored; cum_budget += int(budgets[L])
        assert cum_stored <= cum_budget, (L, cum_stored, cum_budget)
        assert int(meta['cumulative_stored']) == cum_stored and int(meta['cumulative_mia']) == cum_budget
        layer_file_bytes += p.stat().st_size
        recs.append(dict(kind='integrity_layer128', layer=L, type=ld['type'], stored_bytes=int(stored),
                         mia_layer_bytes=int(budgets[L]), budget_slack=int(budgets[L] - stored),
                         spine_bytes=int(meta['spine_bytes']), expert_bytes=int(meta['expert_bytes']),
                         rate_counts={str(r): counts['gateup'].get(r, 0) for r in RATE_BYTES},
                         units=int(meta['target_units']), bit_error_max=0.0, repack_equal=True,
                         cumulative_stored=int(cum_stored), cumulative_mia=int(cum_budget),
                         carry_after=int(cum_budget - cum_stored),
                         mean_rms_pct=round(100 * float(meta['mean_rms']), 4),
                         max_rms_pct=round(100 * float(meta['max_rms']), 4),
                         cal_hidden_sqnr_db=float(blog[L]['cal_hidden_sqnr_db']),
                         cal_hidden_rms_pct=float(blog[L]['cal_hidden_rms_pct']),
                         file_bytes=int(p.stat().st_size)))
        del ld; gc.collect()
    # Spine welq tensors: 250 across 40 layers. Expert-group packed tensors: 2 directions x
    # number of rate classes per layer (C1/C3 2 classes -> 4/layer = 160; C2 3 -> 240).
    exp_groups = 2 * (3 if spec['mode'] == '25_30' else 2)
    expected_repack = 250 + 40 * exp_groups
    assert len(recs) == 40 and repack_checks == expected_repack, (len(recs), repack_checks, expected_repack)
    embed_bytes = (V128 / 'embed_tokens.bin').stat().st_size
    fixed_file_bytes = (V128 / 'fixed_text.pt').stat().st_size
    lm_bytes = (V128 / 'lm_head_int6.bin').stat().st_size
    engram_bytes = (V128 / 'engram_had128_nf4.bin').stat().st_size
    gpu_excl = cum_stored + embed_bytes + fixed_tensor_bytes
    gpu_incl = gpu_excl + lm_bytes
    assert gpu_excl <= EXCL_CEIL and gpu_incl <= INCL_CEIL and lm_bytes <= LM_CEIL
    assert engram_bytes <= ENG_CEIL
    eng_sha = sha256_file(V128 / 'engram_had128_nf4.bin')
    rb = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt125/results/step0_engram_rebuild125.jsonl') if l.strip()]
    rb_rec = [r for r in rb if r.get('kind') == 'engram_rebuild125'][0]
    assert eng_sha == rb_rec['sha256'], (eng_sha, rb_rec['sha256'])
    summary = dict(kind='integrity_global128', layers_present=40, layers_expected=40, bit_error_max=0.0,
                   bit_error_all_zero=True, repack_equal_all=True, repack_checks=int(repack_checks),
                   tensors_checked=int(total_tensors), sidecar_bytes=0,
                   layer_stored_bytes=int(cum_stored), layer_budget_sum=int(cum_budget),
                   layer_final_slack=int(cum_budget - cum_stored),
                   gpu_text_excl_lm_head_bytes=int(gpu_excl),
                   gpu_text_excl_lm_head_gib=round(gpu_excl / 2**30, 6),
                   gpu_text_excl_ceiling=int(EXCL_CEIL), gpu_text_excl_pass=bool(gpu_excl <= EXCL_CEIL),
                   gpu_text_incl_lm_head_bytes=int(gpu_incl),
                   gpu_text_incl_lm_head_gib=round(gpu_incl / 2**30, 6),
                   gpu_text_incl_ceiling=int(INCL_CEIL), gpu_text_incl_pass=bool(gpu_incl <= INCL_CEIL),
                   lm_head_bytes=int(lm_bytes), lm_head_ceiling=int(LM_CEIL), lm_head_pass=bool(lm_bytes <= LM_CEIL),
                   engram_file_bytes=int(engram_bytes), engram_ceiling=int(ENG_CEIL),
                   engram_sha256=eng_sha, engram_pass=bool(engram_bytes <= ENG_CEIL),
                   embed_bytes=int(embed_bytes), fixed_text_bytes=int(fixed_tensor_bytes),
                   fixed_file_bytes=int(fixed_file_bytes), shared_assets=shared,
                   n_2_0_total=int(tot[2.0]), n_2_5_total=int(tot[2.5]), n_2_75_total=int(tot[2.75]),
                   n_3_0_total=int(tot[3.0]), layer_file_bytes=int(layer_file_bytes),
                   total_file_bytes_all=int(layer_file_bytes + embed_bytes + fixed_file_bytes + lm_bytes +
                                             engram_bytes + (V128 / 'lm_head_meta.json').stat().st_size),
                   source_cal='exp_opt127 cal_bal_qwen4 (reused verified 800,000 valid tokens = 4 x 200,000)',
                   recipe_tag=label, gamma_tag=gamma_tag,
                   budget_sum=int(BUDGET_SUM), layer_budgets_tag='v3-12GB')
    # protected MD5/snapshots
    prot = []
    for rel, expected, tag in [('exp_opt/exp_opt113/work/welq_col256_v113.pt', V113_MD5, 'v113'),
                               ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', V95_MD5, 'v95')]:
        cands = [ROOT / rel, ROOT / Path(rel).relative_to('exp_opt')]
        p = next(q for q in cands if q.exists()); m = md5_file(p); assert m == expected, (tag, m)
        prot.append(dict(kind='protected_md5_128', tag=tag, path=str(p.relative_to(ROOT)),
                         bytes=int(p.stat().st_size), md5=m, expected_md5=expected, unchanged=True))
    # baseline snapshots captured at exp128 start (v127/v125/v121)
    base_rows = [json.loads(l) for l in open(RES / 'protected_baseline128.jsonl') if l.strip()]
    for tag, d in [('v127', ROOT / 'exp_opt/exp_opt127/work/welq_qwen4_35b_16gb_v127'),
                   ('v125', ROOT / 'exp_opt/exp_opt125/work/welq_qwen4_35b_16gb_v125'),
                   ('v121', ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121')]:
        pv = next(r for r in base_rows if r.get('kind') == 'protected_baseline128_snapshot' and r.get('tag') == tag)
        cur = files_snapshot(d)
        assert set(cur) == set(pv['files']), (tag, set(cur) ^ set(pv['files']))
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        prot.append(dict(kind=f'protected_{tag}_snapshot_128', tag=tag, unchanged=True,
                         n_files=len(cur), files=cur))
    # v118/v123 inherited snapshots from exp125 integrity record
    for tag, d, kind in [
        ('v118', ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118', 'protected_v118_snapshot_125'),
        ('v123', ROOT / 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123', 'protected_v123_snapshot_125')]:
        src_file = ROOT / 'exp_opt/exp_opt125/results/step1_integrity125.jsonl'
        pv = next(r for r in (json.loads(l) for l in open(src_file) if l.strip())
                  if r.get('kind') == kind)
        cur = files_snapshot(d)
        assert set(cur) == set(pv['files']), (tag, set(cur) ^ set(pv['files']))
        for k, v in pv['files'].items():
            assert cur[k] == v, (tag, k, cur[k], v)
        prot.append(dict(kind=f'protected_{tag}_snapshot_128', tag=tag, unchanged=True,
                         n_files=len(cur), files=cur))
    # engine unchanged vs exp126 commit 4a5f6d0 and sha vs exp128 baseline
    engine_files = ['welq/engine/qwen4_engine.py', 'welq/engine/qwen4_prefill.py', 'welq/engine/__init__.py',
                    'welq/kernels/qwen4_decode.hip', 'welq/kernels/gemv_col256.hip', 'welq/cli.py']
    import subprocess
    base = subprocess.run(['git', 'rev-parse', '4a5f6d0^{commit}'], cwd=str(ROOT),
                          capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', 'diff', '--quiet', base, '--'] + engine_files, cwd=str(ROOT))
    assert r.returncode == 0, 'engine modified vs 4a5f6d0'
    eng_base = next(x for x in base_rows if x.get('kind') == 'protected_baseline128_engine')
    eng_hashes = {f: sha256_file(ROOT / f) for f in engine_files}
    assert eng_hashes == eng_base['sha256'], 'engine hash changed vs exp128 baseline'
    prot.append(dict(kind='engine_unchanged128', base_commit_short='4a5f6d0', base_commit=base,
                     paths=engine_files, sha256=eng_hashes, unchanged_vs_4a5f6d0=True))
    # zero-leakage full recheck from saved cal_bal tokens (reused from exp127)
    man_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    cal_rec = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt127/results/step0_cal_bal127.jsonl') if l.strip()
               and json.loads(l).get('kind') == 'cal_bal127'][-1]
    rel_man = cal_rec['manifest_file']
    man_file = ROOT / rel_man
    if not man_file.exists() and rel_man.startswith('exp_opt'):
        cand = ROOT / 'exp_opt' / rel_man
        if cand.exists(): man_file = cand
    assert man_file.exists() and sha256_file(man_file) == cal_rec['manifest_file_sha256']
    cal_man = json.loads(man_file.read_text())
    assert cal_man['manifest_sha256'] == man_sha == cal_rec['manifest_sha256']
    tok_pt = torch.load(str(CAL_BAL), map_location='cpu', weights_only=False)
    assert tok_pt['manifest_sha256'] == man_sha
    assert len(tok_pt['windows']) == 448 and int(tok_pt['lengths'].sum()) == TOTAL_TARGET
    buckets = tok_pt['buckets'].tolist()
    bt = [0, 0, 0, 0]
    for w, b in zip(tok_pt['windows'], buckets): bt[int(b)] += len(w)
    assert bt == [BUCKET_TARGET] * 4, bt
    idx = load_manifest_leak_index()
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    tok = load_qwen4_tokenizer(MIA, extra_deps=ROOT / 'exp_opt/exp_opt115/work/pydeps')
    phs = []; ths = []
    for i, w in enumerate(tok_pt['windows']):
        txt = tok.decode(w.tolist(), skip_special_tokens=False)
        nt = norm_text(txt)
        ph = sha(nt); th = sha(txt)
        assert ph not in idx['prompt_hashes'] and th not in idx['prompt_hashes'], i
        leaked, why = detect_leak(txt, idx, check_word8=False)
        assert not leaked, (i, why)
        phs.append(ph); ths.append(th)
    assert len(set(phs)) == 448 and len(set(ths)) == 448
    assert phs == cal_man['window_prompt_hashes'] and set(ths) == set(cal_man['window_text_hashes'])
    leak = dict(kind='leakage128', manifest_sha256=man_sha, total_tokens=TOTAL_TARGET,
                n_windows=448, bucket_tokens=bt, bucket_window_counts=[64, 128, 128, 128],
                prompt_hash_checked=448, prompt_hash_disjoint=True,
                source_row_hashes_checked=int(cal_man['n_source_rows_used']), row_hash_disjoint=True,
                normalized_64char_substring_checked=448, normalized_64char_ngram_disjoint=True,
                normalized_containment_checked=448, manifest_zero_leakage=True,
                dataset_ids=cal_man['dataset_ids'],
                cal_manifest_sha256=cal_rec['manifest_file_sha256'],
                cal_reused_from='exp_opt127 cal_bal_qwen4 (verified against MANIFEST.json)')
    out = RES / 'step1_integrity128.jsonl'
    with open(out, 'w') as f:
        for r in recs: f.write(json.dumps(r, sort_keys=True) + '\n')
        summary['verify_wall_s'] = round(time.time() - t0, 2)
        f.write(json.dumps(summary, sort_keys=True) + '\n')
        for r in prot: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(leak, sort_keys=True) + '\n')
    (V128 / 'checkpoint_meta.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    (V128 / 'progress.json').write_text(json.dumps(dict(next_layer=40, cumulative_stored=int(cum_stored),
                                                       cumulative_mia=int(cum_budget),
                                                       carry_bytes=int(cum_budget - cum_stored)),
                                                   indent=1, sort_keys=True))
    print(json.dumps({k: summary[k] for k in ['layers_present', 'bit_error_max', 'repack_checks',
        'layer_stored_bytes', 'gpu_text_excl_lm_head_gib', 'gpu_text_excl_pass', 'gpu_text_incl_pass',
        'engram_pass', 'n_2_0_total', 'n_2_5_total', 'n_2_75_total', 'n_3_0_total',
        'layer_final_slack']}, indent=1, sort_keys=True))
    print('INTEGRITY128 DONE', flush=True)


if __name__ == '__main__':
    main()
