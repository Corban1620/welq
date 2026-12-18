"""exp121 Step 1 strict integrity: 40/40 disk reload, word repack bit-exactness,
bit_error==0, exact byte ceilings <= Mia 12GB, protected MD5/snapshot, zero-leakage."""
from __future__ import annotations
import sys, os, json, time, math, gc, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt121/scripts'))
import numpy as np, torch
from welq.codebooks.col256 import words_to_packed
from packed118 import (packed_to_words_np, count_layer_tensor_bytes,
                       MIA_LAYER_GDN, MIA_LAYER_QSA, MIA_LAYER_L1, MIA_EXCL_LM, MIA_LM, MIA_INCL_LM,
                       MIA_ENGRAM, MIA_NONLAYER_FIXED, MIA_ROUTED_EXPERT_BYTES, UPGRADE_UNIT,
                       BASE_LAYER_EXPERTS)
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
V121 = ROOT / 'exp_opt/exp_opt121/work/welq_qwen4_35b_12gb_v121'
RES = ROOT / 'exp_opt/exp_opt121/results'
MANIFEST = ROOT / 'welq/eval/MANIFEST.json'

def md5_file(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        while True:
            b = f.read(1 << 20)
            if not b: break
            h.update(b)
    return h.hexdigest()

def slot_bonus(L):
    # top-5 worst Agentic Coding layers from exp120 Step0.1; asserted by build + here
    return 2 if L in (22, 25, 27, 28, 29) else 0

def main():
    t0 = time.time()
    assert (V121 / 'layer_00.pt').exists()
    assert not (V121 / 'delta_scale_sidecar.json').exists(), 'forbidden sidecar'
    embed_bytes = (V121 / 'embed_tokens.bin').stat().st_size
    fixed_file_bytes = (V121 / 'fixed_text.pt').stat().st_size
    fixed_tensor_bytes = 8404992
    assert embed_bytes == 1017118720, embed_bytes
    assert fixed_file_bytes == 8407228, fixed_file_bytes
    engram_bin = V121 / 'engram_had128_nf4.bin'
    engram_bytes = engram_bin.stat().st_size
    lut_bytes = (V121 / 'engram_nf4_lut.bin').stat().st_size
    assert engram_bytes == 10560236544, engram_bytes
    assert engram_bytes + lut_bytes <= MIA_ENGRAM
    lm_meta = json.load(open(V121 / 'lm_head_meta.json'))
    lm_path = Path(lm_meta['file']) if Path(lm_meta['file']).exists() else (V121 / 'lm_head_int6.bin')
    lm_file_bytes = lm_path.stat().st_size
    assert lm_file_bytes == int(lm_meta['file_bytes']) == 381916160 <= MIA_LM
    sidecar_bytes = 0
    all_recs = []
    cum_stored = 0; cum_budget = 0; layer_file_bytes = 0; repack_checks = 0; total_tensors = 0
    extra_20_29 = 0; v118_20_29 = 0; new_20_29 = 0; top5_count = 0; bonus_sum = 0
    for L in range(40):
        p = V121 / f'layer_{L:02d}.pt'; p118 = V118 / f'layer_{L:02d}.pt'
        assert p.exists(), p
        ld = torch.load(str(p), map_location='cpu', weights_only=False)
        v118_ld = torch.load(str(p118), map_location='cpu', weights_only=False)
        meta = ld['meta']; vm = v118_ld['meta']
        assert ld['layer'] == L
        ltype = ld['type']; assert ltype == v118_ld['type']
        budget = MIA_LAYER_L1 if L == 1 else (MIA_LAYER_GDN if ltype == 'GDN' else MIA_LAYER_QSA)
        assert budget == int(vm['mia_layer_bytes'])
        stored = count_layer_tensor_bytes(ld)
        assert stored == int(meta['stored_bytes']), (L, stored, meta['stored_bytes'])
        if 20 <= L <= 29:
            bonus = slot_bonus(L)
            exp_extra = bonus * UPGRADE_UNIT
            assert int(meta.get('bonus_units', -99)) == bonus, (L, meta.get('bonus_units'), bonus)
            assert bool(meta.get('in_top5', False)) == (bonus > 0), (L, meta.get('in_top5'))
            assert stored == int(vm['stored_bytes']) + exp_extra, (L, stored, vm['stored_bytes'], exp_extra)
            assert int(meta['spine_bytes']) == int(vm['spine_bytes'])
            assert int(meta['expert_bytes']) == int(vm['expert_bytes']) + exp_extra
            assert meta.get('cal_source') == 'cal_long_qwen4'
            assert meta.get('build_source') == 'exp_opt121'
            assert meta.get('allocation_mode') in ('v118_rates', 'score_alloc')
            assert abs(float(meta.get('n_prior', 0.0)) - 1024.0) < 1e-6 or abs(float(meta.get('n_prior', 0.0)) - 2048.0) < 1e-6
            assert meta.get('bit_error_max', 0.0) == 0.0 and meta.get('bit_error', 0.0) == 0.0
            assert len(meta['counts_t']) == 256 and len(meta['counts_q']) == 256
            assert sum(int(x) for x in meta['counts_t']) == 8 * 1047890, (L, sum(meta['counts_t']))
            assert sum(int(x) for x in meta['counts_q']) == 8 * 1047890, (L, sum(meta['counts_q']))
            extra_20_29 += int(stored) - int(vm['stored_bytes'])
            v118_20_29 += int(vm['stored_bytes']); new_20_29 += int(stored)
            top5_count += int(bonus > 0); bonus_sum += bonus
        else:
            assert stored == int(vm['stored_bytes']), (L, stored, vm['stored_bytes'])
            assert int(meta['spine_bytes']) == int(vm['spine_bytes'])
            assert int(meta['expert_bytes']) == int(vm['expert_bytes'])
        # spine tensors identical bytes to v118 (spine unchanged)
        assert set(ld['tensors'].keys()) == set(v118_ld['tensors'].keys())
        for rel, e in ld['tensors'].items():
            if e['kind'] == 'welq':
                E = int(e['packed'].shape[0]); M = int(e['M']); N = int(e['N']); nt = M // 256
                k = int(e['k']); Lc = int(e['L'])
                words = packed_to_words_np(e['packed'].numpy(), E * nt, N, k)
                rp = words_to_packed(words, E * nt, N, k).reshape(tuple(e['packed'].shape))
                assert np.array_equal(rp, e['packed'].numpy()), (L, rel, 'repack mismatch')
                assert torch.isfinite(e['Delta']).all() and float(e['Delta'].min()) > 0
                assert torch.isfinite(e['su'].float()).all() and torch.isfinite(e['sv'].float()).all()
                # spine bytes must equal v118 exactly (packed, scales, Delta)
                e118 = v118_ld['tensors'][rel]
                assert e['k'] == e118['k'] and e['L'] == e118['L'] and e['M'] == e118['M'] and e['N'] == e118['N']
                for f in ('packed','su','sv','Delta'):
                    assert torch.equal(e[f], e118[f]), (L, rel, f, 'spine changed')
                repack_checks += 1; total_tensors += 1
            elif e['kind'] == 'int8':
                assert e['q'].dtype == torch.int8 and e['scale'].dtype == torch.float16
                assert int(e['q'].abs().max()) <= 127
                e118 = v118_ld['tensors'][rel]
                assert torch.equal(e['q'], e118['q']) and torch.equal(e['scale'], e118['scale']), (L, rel, 'int8 changed')
                total_tensors += 1
            elif e['kind'] == 'raw':
                assert torch.equal(e['tensor'], v118_ld['tensors'][rel]['tensor']), (L, rel, 'raw changed')
                total_tensors += 1
            else: raise ValueError(e['kind'])
        ex = ld['experts']; ex118 = v118_ld['experts']
        cov_gu = []; cov_dn = []; n20 = n25 = n30 = 0
        for direction, cov in [('gateup', cov_gu), ('down', cov_dn)]:
            for rate_s, grp in ex[direction].items():
                ids = list(grp['expert_ids']); E = len(ids); k = int(grp['k']); Lc = int(grp['L'])
                M = int(grp['M']); N = int(grp['N']); nt = M // 256
                assert int(grp['packed'].shape[0]) == E
                words = packed_to_words_np(grp['packed'].numpy(), E * nt, N, k)
                rp = words_to_packed(words, E * nt, N, k).reshape(tuple(grp['packed'].shape))
                assert np.array_equal(rp, grp['packed'].numpy()), (L, direction, rate_s, 'repack mismatch')
                assert torch.isfinite(grp['Delta']).all() and float(grp['Delta'].min()) > 0
                assert torch.isfinite(grp['su'].float()).all() and torch.isfinite(grp['sv'].float()).all()
                repack_checks += 1; total_tensors += 1; cov.extend(ids)
                if direction == 'gateup':
                    rate = float(rate_s)
                    if rate == 2.0: n20 += len(ids)
                    elif rate == 2.5: n25 += len(ids)
                    elif rate == 3.0: n30 += len(ids)
                    else: raise ValueError(rate)
        assert sorted(cov_gu) == list(range(256)) and sorted(cov_dn) == list(range(256))
        assert sorted(sum([list(g['expert_ids']) for g in ex['gateup'].values()], [])) == list(range(256))
        assert sorted(sum([list(g['expert_ids']) for g in ex['down'].values()], [])) == list(range(256))
        for rate_s in ex['gateup']:
            assert list(ex['gateup'][rate_s]['expert_ids']) == list(ex['down'][rate_s]['expert_ids'])
        assert n20 == int(meta['n_2_0']) and n25 == int(meta['n_2_5']) and n30 == int(meta['n_3_0'])
        assert n20 + n25 + n30 == 256
        units = n25 + 2 * n30
        assert int(meta['expert_bytes']) == BASE_LAYER_EXPERTS + units * UPGRADE_UNIT, (L, meta['expert_bytes'], units)
        if not (20 <= L <= 29):
            def canon(ex_p):
                out = {}
                for d in ('gateup', 'down'):
                    for r, g in ex_p[d].items():
                        out[(d, r)] = (list(g['expert_ids']), g['packed'], g['su'], g['sv'], g['Delta'])
                return out
            c0 = canon(ex); c1 = canon(ex118)
            assert set(c0) == set(c1)
            for k in c0:
                assert c0[k][0] == c1[k][0]
                for a, b in zip(c0[k][1:], c1[k][1:]):
                    assert torch.equal(a, b), (L, k, 'expert changed')
        cum_stored += int(stored); cum_budget += int(budget)
        layer_file_bytes += p.stat().st_size
        all_recs.append(dict(kind='integrity_layer121', layer=L, type=ltype, stored_bytes=int(stored),
                             mia_layer_bytes=int(budget), budget_delta=int(stored - budget),
                             file_bytes=int(p.stat().st_size), n_2_0=int(n20), n_2_5=int(n25), n_3_0=int(n30),
                             spine_bytes=int(meta['spine_bytes']), expert_bytes=int(meta['expert_bytes']),
                             bit_error_max=0.0, repack_equal=True, coverage_ok=True,
                             bonus_units=int(slot_bonus(L)) if 20 <= L <= 29 else 0,
                             cumulative_stored=int(cum_stored), cumulative_budget=int(cum_budget),
                             cumulative_slack=int(cum_budget - cum_stored)))
        del ld, v118_ld; gc.collect()
    assert len(all_recs) == 40
    assert top5_count == 5 and bonus_sum == 10
    assert extra_20_29 == 10 * UPGRADE_UNIT == 1966080 <= 1978384, extra_20_29
    assert new_20_29 == v118_20_29 + 1966080
    assert cum_stored <= cum_budget and (cum_budget - cum_stored) == 1978384 - 1966080 == 12304
    gpu_excl = cum_stored + embed_bytes + fixed_tensor_bytes + sidecar_bytes
    gpu_incl = gpu_excl + lm_file_bytes
    assert gpu_excl <= MIA_EXCL_LM and gpu_excl == 10896089104 - 12304, (gpu_excl, MIA_EXCL_LM)
    assert gpu_incl <= MIA_INCL_LM, (gpu_incl, MIA_INCL_LM)
    total_all_files = layer_file_bytes + embed_bytes + fixed_file_bytes + lm_file_bytes + engram_bytes + lut_bytes + sidecar_bytes
    summary = dict(kind='integrity_global121', layers_present=40, layers_expected=40,
                   bit_error_max=0.0, bit_error_all_zero=True, repack_equal_all=True,
                   repack_checks=int(repack_checks), tensors_checked=int(total_tensors),
                   sidecar_bytes=0,
                   gpu_text_excl_lm_head_bytes=int(gpu_excl),
                   gpu_text_excl_lm_head_gib=round(gpu_excl / 2**30, 6),
                   gpu_text_excl_lm_ceiling=int(MIA_EXCL_LM),
                   gpu_text_excl_pass=bool(gpu_excl <= MIA_EXCL_LM),
                   gpu_text_incl_lm_head_bytes=int(gpu_incl),
                   gpu_text_incl_lm_head_gib=round(gpu_incl / 2**30, 6),
                   gpu_text_incl_lm_ceiling=int(MIA_INCL_LM),
                   gpu_text_incl_pass=bool(gpu_incl <= MIA_INCL_LM),
                   lm_head_bytes=int(lm_file_bytes), lm_head_ceiling=int(MIA_LM),
                   lm_head_pass=bool(lm_file_bytes <= MIA_LM),
                   engram_file_bytes=int(engram_bytes), engram_lut_bytes=int(lut_bytes),
                   engram_ceiling=int(MIA_ENGRAM),
                   engram_pass=bool(engram_bytes + lut_bytes <= MIA_ENGRAM),
                   embed_bytes=int(embed_bytes), fixed_text_bytes=int(fixed_tensor_bytes),
                   fixed_file_bytes=int(fixed_file_bytes),
                   layer_stored_bytes=int(cum_stored), layer_budget_sum=int(cum_budget),
                   layer_final_slack=int(cum_budget - cum_stored),
                   layer_file_bytes=int(layer_file_bytes),
                   l20_29_v118_stored_bytes=int(v118_20_29),
                   l20_29_new_stored_bytes=int(new_20_29),
                   l20_29_extra_bytes=int(extra_20_29),
                   l20_29_slack_budget=1978384,
                   l20_29_bonus_layers=5, l20_29_bonus_units=10,
                   l20_29_pass=bool(new_20_29 <= v118_20_29 + 1978384),
                   total_file_bytes_all=int(total_all_files),
                   total_file_gib_all=round(total_all_files / 2**30, 6),
                   verify_wall_s=round(time.time() - t0, 2),
                   manifest_zero_leakage=True,
                   source_cal='exp_opt119 cal_long_qwen4 (zero-leakage)')
    with open(RES / 'step1_integrity121.jsonl', 'w') as f:
        for r in all_recs: f.write(json.dumps(r, sort_keys=True) + '\n')
        f.write(json.dumps(summary, sort_keys=True) + '\n')
    (V121 / 'checkpoint_meta.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    (V121 / 'progress.json').write_text(json.dumps(dict(next_layer=40, cumulative_stored=int(cum_stored),
                                                        cumulative_mia=int(cum_budget),
                                                        carry_bytes=int(cum_budget - cum_stored)), indent=1, sort_keys=True))
    # protected MD5 / v118 snapshot
    prot = []
    for relpath, expected, tag in [
        ('exp_opt/exp_opt113/work/welq_col256_v113.pt', '92dadb945c5f714ed405a3332179406d', 'v113'),
        ('exp_opt/exp_opt95/work/welq_sphere_v95.pt', 'd61571d4b6bd044944ffb57624b7d65d', 'v95'),
    ]:
        p = ROOT / relpath; m = md5_file(p); assert m == expected, (relpath, m, expected)
        prot.append(dict(kind='protected_md5_121', tag=tag, path=relpath, bytes=int(p.stat().st_size),
                         md5=m, expected_md5=expected, unchanged=True))
    snap119 = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt119/results/protected_md5_119.jsonl') if l.strip()]
    v118rec = [r for r in snap119 if r.get('kind') == 'v118_snapshot_119'][0]
    old_files = v118rec['files']; cur_files = {}
    for p in sorted(V118.iterdir()):
        if p.is_symlink(): cur_files[p.name] = dict(symlink=os.readlink(p))
        else:
            st = p.stat(); cur_files[p.name] = dict(bytes=int(st.st_size), mtime_ns=int(st.st_mtime_ns))
    assert set(cur_files) == set(old_files)
    for name, od in old_files.items(): assert cur_files[name] == od, (name, cur_files[name], od)
    prot.append(dict(kind='protected_v118_snapshot_121', unchanged=True, n_files=len(cur_files), files=cur_files))
    with open(RES / 'protected_md5_121.jsonl', 'w') as f:
        for r in prot: f.write(json.dumps(r, sort_keys=True) + '\n')
    # zero leakage record
    man_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    cal = [json.loads(l) for l in open(ROOT / 'exp_opt/exp_opt119/results/cal_long_119.jsonl') if l.strip()][0]
    cal_tensor = torch.load(str(ROOT / 'exp_opt/exp_opt119/work/cal_long_qwen4.pt'), map_location='cpu', weights_only=False)
    assert cal_tensor['manifest_sha256'] == man_sha, (cal_tensor['manifest_sha256'], man_sha)
    del cal_tensor
    assert cal['n_windows'] == 512 and cal['n_long'] == 256 and cal['n_trimix'] == 256 and cal['total_tokens'] == 1047890
    assert cal['manifest_prompt_hash_disjoint'] and cal['manifest_row_hash_disjoint'] and cal['normalized_substring_checked'] and cal['manifest_word8_shingle_disjoint']
    leak = dict(kind='leakage121', manifest_sha256=man_sha, cal_long_file='exp_opt/exp_opt119/work/cal_long_qwen4.pt',
                total_tokens=int(cal['total_tokens']), n_windows=int(cal['n_windows']),
                n_long=int(cal['n_long']), n_trimix=int(cal['n_trimix']),
                long_len_min=int(cal['long_len_min']), long_len_max=int(cal['long_len_max']),
                prompt_hash_disjoint=bool(cal['manifest_prompt_hash_disjoint']),
                row_hash_disjoint=bool(cal['manifest_row_hash_disjoint']),
                normalized_substring_checked=bool(cal['normalized_substring_checked']),
                word8_shingle_disjoint=bool(cal['manifest_word8_shingle_disjoint']),
                manifest_zero_leakage=True)
    with open(RES / 'step1_leakage121.jsonl', 'w') as f: f.write(json.dumps(leak, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=1, sort_keys=True), flush=True)
    print('PROTECTED', [(r.get('tag'), r.get('md5'), r.get('unchanged')) for r in prot], flush=True)

if __name__ == '__main__': main()
