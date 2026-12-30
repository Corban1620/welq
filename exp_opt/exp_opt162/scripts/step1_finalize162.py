"""exp159 Step 1 finalize: reload-validate 3 tiers' 40 zero-pickle layers, 14,336 expert pairs,
repack equality, bit_error=0, exact ceilings (<=2 MB slack), monotonic rates, welq_config.json."""
from __future__ import annotations
import os, sys, json, time, hashlib, shutil
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt162/scripts')]
import numpy as np
import torch
import common162 as C
from safetensors import safe_open
from safetensors.torch import load_file
from welq.quant.nemochonk_packed import (read_layer_file, quantized_entry_nbytes, tensor_nbytes,
                                         packed_to_words_np)
from welq.codebooks.col256 import words_to_packed


def verify_int8(q, scales, rows, cols):
    assert q.dtype == torch.int8 and tuple(q.shape) == (rows, cols), (q.dtype, q.shape)
    assert scales.dtype == torch.float16 and scales.numel() == rows and tuple(scales.shape) == (rows,)
    assert torch.isfinite(scales.float()).all() and float(scales.float().min()) > 0
    assert int(q.float().abs().max().item()) <= 127


def check_welq_entry(entry, label):
    E = int(entry['packed'].shape[0]); M, N, k = int(entry['M']), int(entry['N']), int(entry['k'])
    nt = M // 256
    words = packed_to_words_np(entry['packed'].numpy(), E * nt, N, k)
    rp = words_to_packed(words, E * nt, N, k).reshape(tuple(entry['packed'].shape))
    assert np.array_equal(rp, entry['packed'].numpy()), (label, 'repack')
    assert torch.isfinite(entry['Delta']).all() and float(entry['Delta'].min()) > 0
    assert torch.isfinite(entry['su'].float()).all() and torch.isfinite(entry['sv'].float()).all()
    assert entry['packed'].dtype == torch.uint32


def main():
    t0 = time.time()
    out = C.RES / 'step1_integrity162.jsonl'
    if out.exists(): out.unlink()
    ev_man = json.load(open(C.SRC_ROOT / 'config.json'))
    v_infos, v_raw, v_dense_old, v_exp = C.v146_layer_byte_fixed()
    v_specs = [x['spec'] for x in v_infos]
    v_dense_bytes_new = []
    for L in range(C.N_LAYERS):
        b = 0
        for rel, di in v_infos[L]['dense'].items():
            M, N = int(di['shape'][0]), int(di['shape'][1])
            b += int(M * N + 2 * M)
        v_dense_bytes_new.append(b)
    assert sum(v_dense_bytes_new) == C.DENSE8_LAYER_BYTES, sum(v_dense_bytes_new)
    assert sum(v_raw) == C.RAW_LAYER_BYTES
    v_info_cache = {}
    allocs = {t: json.load(open(C.WORK / f'allocation162_{t}.json')) for t in C.TIERS}
    budgets = {t: C.tier_unit_budget(t) for t in C.TIERS}
    all_ok = True
    tier_summaries = {}
    # load hip
    for tier in C.TIERS:
        ck = C.CKPT[tier]
        t1 = time.time()
        total_layer = 0; total_raw = 0; total_dense = 0; total_expert = 0
        total_repacks = 0; layer_recs = []; rate_counts_all = {}
        expert_pairs = 0; group_repacks = 0
        tol = 1e-6
        for L in range(C.N_LAYERS):
            p = ck / f'layer_{L:02d}.safetensors'
            assert p.exists(), p
            raw, dense, exp, info = read_layer_file(p)
            raw_b = sum(tensor_nbytes(t) for t in raw.values())
            assert raw_b == v_raw[L] == int(info['raw_bytes']), (tier, L, raw_b, v_raw[L])
            dense_b = 0; repacks = 0
            assert set(dense) == set(v_infos[L]['dense']), (tier, L, 'dense keys')
            for rel, e in dense.items():
                db = quantized_entry_nbytes(e)
                dense_b += db
                M0, N0 = int(v_infos[L]['dense'][rel]['shape'][0]), int(v_infos[L]['dense'][rel]['shape'][1])
                exp_db = int(M0 * N0 + 2 * M0)
                assert db == exp_db, (tier, L, rel, db, exp_db)
                assert e['kind'] == 'int8', (tier, L, rel, e['kind'])
                assert tuple(e['q'].shape) == (M0, N0)
                verify_int8(e['q'], e['scale'], M0, N0)
                assert int(e['scale'].numel()) == M0
                assert int(e['shape'][0]) == M0 and int(e['shape'][1]) == N0
                repacks += 1
            assert dense_b == v_dense_bytes_new[L] == int(info['dense_bytes']), (tier, L, dense_b)
            exp_b = 0; rc = {'w1': {}, 'w2': {}}
            for direction in ('w1', 'w2'):
                cov = []
                for rate_s, grp in exp[direction].items():
                    rate = float(rate_s)
                    assert any(abs(rate - x) < 1e-9 for x in C.TIER_RATES[tier]), (tier, L, direction, rate)
                    E = len(grp['expert_ids']); M, N, k = int(grp['M']), int(grp['N']), int(grp['k'])
                    nt = M // 256
                    assert E == int(grp['packed'].shape[0])
                    check_welq_entry(grp, f'{tier} L{L} {direction} {rate_s}')
                    exp_b += sum(tensor_nbytes(grp[f]) for f in ('packed', 'su', 'sv', 'Delta'))
                    assert exp_b >= 0
                    nb = sum(tensor_nbytes(grp[f]) for f in ('packed', 'su', 'sv', 'Delta'))
                    assert nb == E * C.welq_stored_bytes(M, N, rate), (tier, L, direction, rate_s, nb, E)
                    cov.extend([int(x) for x in grp['expert_ids']])
                    rc[direction][rate_s] = E
                    repacks += 1; group_repacks += 1
                if v_specs[L]['ffn_type'] == 'moe':
                    assert sorted(cov) == list(range(C.N_EXPERTS)), (tier, L, direction, len(cov), len(set(cov)))
            if v_specs[L]['ffn_type'] == 'moe':
                assert exp['w1'] and exp['w2'], (tier, L, 'missing experts')
                expert_pairs += C.N_EXPERTS
            else:
                assert not exp['w1'] and not exp['w2'], (tier, L, 'unexpected experts')
                assert all(not v for v in rc.values())
            stored = raw_b + dense_b + exp_b
            assert stored == int(info['stored_bytes']), (tier, L, stored, info['stored_bytes'])
            assert float(info.get('bit_error_max', 0.0)) == 0.0
            total_layer += stored; total_raw += raw_b; total_dense += dense_b; total_expert += exp_b
            total_repacks += repacks
            rate_counts_all[str(L)] = rc
            rec = dict(kind='integrity_layer162', tier=tier, layer=L, stored_bytes=int(stored),
                       raw_bytes=int(raw_b), dense_bytes=int(dense_b), expert_bytes=int(exp_b),
                       repack_checks=int(repacks), rate_counts=rc, bit_error_max=0.0,
                       file_bytes=int(p.stat().st_size), file_sha256=C.sha256_file(p))
            C.append(out, rec); layer_recs.append(rec)
            if L % 8 == 7 or L == 39:
                print(f'[final162:{tier}] L{L+1}/40 stored={stored} total_layer={total_layer} '
                      f'expert_pairs={expert_pairs} repacks={total_repacks}', flush=True)
        # non-layer checks
        emb = load_file(str(ck / 'embed_tokens.safetensors'))
        fin = load_file(str(ck / 'final.safetensors'))
        lm = load_file(str(ck / 'lm_head.safetensors'))
        emb_b = sum(tensor_nbytes(t) for t in emb.values())
        fin_b = sum(tensor_nbytes(t) for t in fin.values())
        lm_b = sum(tensor_nbytes(t) for t in lm.values())
        assert emb_b == C.EMBED_BYTES, (tier, emb_b)
        assert fin_b == C.FINAL_BYTES, (tier, fin_b)
        assert lm_b == C.LM_HEAD_BYTES, (tier, lm_b)
        assert set(lm) == {'lm_head.weight', 'lm_head.scales'}, list(lm)
        verify_int8(lm['lm_head.weight'], lm['lm_head.scales'], C.VOCAB, C.HIDDEN)
        total_text = total_layer + emb_b + fin_b + lm_b
        slack = int(C.CEIL[tier]) - total_text
        assert 0 <= slack <= C.CEILING_SLACK_MAX, (tier, total_text, C.CEIL[tier], slack)
        assert total_layer == int(budgets[tier]['raw_layer_bytes'] + budgets[tier]['dense_layer_bytes'] + budgets[tier]['used_expert_bytes']), (
            tier, total_layer, budgets[tier])
        assert expert_pairs == C.N_MOE_LAYERS * C.N_EXPERTS, (tier, expert_pairs)
        # zero sidecars/pickle check
        allowed_prefix = ('layer_', 'embed_tokens.safetensors', 'final.safetensors', 'lm_head.safetensors',
                          'welq_config.json', 'SHA256SUMS', 'progress.json')
        allowed_meta = {'config.json', 'configuration_nemochonk.py', 'generation_config.json',
                        'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'}
        extras = []
        for f in ck.iterdir():
            if f.is_dir():
                extras.append(f.name); continue
            if f.suffix in ('.pt', '.pth', '.bin', '.pkl', '.pickle'):
                raise AssertionError((tier, 'pickle/bin', f.name))
            if f.name in allowed_meta or f.name.startswith(allowed_prefix):
                continue
            extras.append(f.name)
        assert not extras, (tier, extras)
        # write welq_config.json
        config_json = json.load(open(C.SRC_ROOT / 'config.json'))
        wcfg = dict(kind='welq_nemochonk_v162_config', format='nemochonk_layer146',
                    model_family='nemochonk', model_repo=C.SRC_REPO,
                    tier=tier, allocation_file=str(C.WORK / f'allocation162_{tier}.json'),
                    config=config_json, n_layers=40, hidden=3072, vocab=262144, n_experts=512,
                    layer_outputs=[], bit_error_all_zero=True, zero_pickle=True,
                    buckets=dict(embed_tokens=emb_b, lm_head=lm_b, text_final=fin_b,
                                 text_layers=total_layer),
                    ceilings=dict(embed_tokens=C.EMBED_BYTES, lm_head=C.LM_HEAD_BYTES, text_final=C.FINAL_BYTES,
                                  text_layers=int(budgets[tier]['raw_layer_bytes'] + budgets[tier]['dense_layer_bytes'] + budgets[tier]['used_expert_bytes']),
                                  text_total_excl_vision_mtp=int(C.CEIL[tier])),
                    total_text_bytes=int(total_text), total_text_ceiling=int(C.CEIL[tier]),
                    total_text_slack=int(slack),
                    layer_rate_counts=rate_counts_all,
                    recipe=dict(mode='ultra_col256_multibpw_v162_dense8lm8', source_pass='one_shared_40L_pass_all_tiers',
                                hessian='0.80*Hq(v146)+0.20*Ht(teacher)', tb_mode=2,
                                gammas=[0.45, 0.20, 0.08, 0.03], mult=1.08, su_mode='blend05',
                                spine='dense8+lm8 all 312 dense projections + lm_head at H-weighted INT8 LDLQ2+BCD2; raw exact from source',
                                lm_head='H-weighted full-H LDLQ2+BCD2 INT8 (805,830,656 B)',
                                allocator='layer/direction mean-normalized p=0.75 + 2% early-layer prior tie-break',
                                cal='cal_clean_nemochonk_v2 307200 tok (83.3% canonical chat/tools + 16.7% FineWeb-Edu raw prose); 290816 H tokens (15.5% prose H)',
                                dedup_cache='QuantDedupCache active across all 3 tiers',
                                allowed_expert_rates=list(C.TIER_RATES[tier])),
                    files={p.name: dict(bytes=int(p.stat().st_size), sha256=C.sha256_file(p))
                           for p in sorted(ck.iterdir()) if p.is_file() and p.name not in ('SHA256SUMS', 'welq_config.json')})
        (ck / 'welq_config.json').write_text(json.dumps(wcfg, indent=2, sort_keys=True))
        # SHA256SUMS
        lines = []
        for name in sorted(wcfg['files']):
            lines.append(f"{wcfg['files'][name]['sha256']}  {name}")
        (ck / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
        summ = dict(kind='integrity_summary162', tier=tier, n_layers=40,
                    all_bit_error_zero=True, repack_equal_all=True,
                    expert_pairs=int(expert_pairs), expert_group_repacks=int(group_repacks),
                    total_repack_checks=int(total_repacks),
                    total_layer_bytes=int(total_layer), total_raw_bytes=int(total_raw),
                    total_dense_bytes=int(total_dense), total_expert_bytes=int(total_expert),
                    embed_bytes=int(emb_b), lm_head_bytes=int(lm_b), final_bytes=int(fin_b),
                    total_text_bytes=int(total_text), text_ceiling=int(C.CEIL[tier]),
                    text_slack=int(slack), slack_ok=bool(slack <= C.CEILING_SLACK_MAX),
                    zero_pickle=True, wall_s=round(time.time() - t1, 1))
        C.append(out, summ); tier_summaries[tier] = summ
        print('[final162] SUMMARY', tier, json.dumps(summ, sort_keys=True), flush=True)
    # monotonic rate check across tiers
    for tier_a, tier_b in (('2.50', '2.80'), ('2.80', '3.00')):
        for L in range(40):
            la = allocs[tier_a]['layers'].get(str(L))
            lb = allocs[tier_b]['layers'].get(str(L))
            if la is None and lb is None:
                continue
            assert la is not None and lb is not None, (tier_a, tier_b, L)
            for direction in ('w1', 'w2'):
                ra = la[direction]
                rb = lb[direction]
                assert all(float(a) <= float(b) + 1e-9 for a, b in zip(ra, rb)), (tier_a, tier_b, L, direction)
    C.append(out, dict(kind='monotonic_rates162', monotone=True, tiers=list(C.TIERS),
                       check='r_2.50 <= r_2.80 <= r_3.00 per routed matrix'))
    # ensure tokenizer files present in each ckpt (already copied in build)
    for tier in C.TIERS:
        for fn in ('config.json', 'configuration_nemochonk.py', 'generation_config.json',
                   'chat_template.jinja', 'tokenizer_config.json', 'tokenizer.json', 'tekken.json'):
            if not (C.CKPT[tier] / fn).exists():
                shutil.copy2(C.SRC_ROOT / fn, C.CKPT[tier] / fn)
    print('FINALIZE162 DONE wall', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
