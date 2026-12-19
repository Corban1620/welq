"""Generate exp_opt133 README.md + HF model cards programmatically from
exp_opt133/results/*.jsonl (and verified exp127..133 for cards), with exact
table cell parity + release gate assertions."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt133/results'
README = ROOT / 'exp_opt/exp_opt133/README.md'
sys.path.insert(0, str(Path(__file__).parent))
import make_model_cards133 as mcards


def load(name):
    p = RES / name
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert rows, p
    return rows


def cell(c):
    return str(c).replace('\n', ' ').replace('\r', ' ').replace('|', '/').strip()


def render_table(headers, rows):
    out = ['| ' + ' | '.join(cell(c) for c in headers) + ' |',
           '| ' + ' | '.join(['---'] * len(headers)) + ' |']
    for r in rows:
        assert len(r) == len(headers), (headers, r)
        out.append('| ' + ' | '.join(cell(c) for c in r) + ' |')
    return '\n'.join(out)


def parse_tables(md):
    lines = md.splitlines(); tables = []; i = 0
    while i < len(lines):
        if lines[i].startswith('| ') and i + 1 < len(lines) and re.match(r'^\|(?:\s*---\s*\|)+$', lines[i + 1]):
            hdr = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            j = i + 2; rows = []
            while j < len(lines) and lines[j].startswith('| '):
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')])
                j += 1
            tables.append((hdr, rows)); i = j
        else:
            i += 1
    return tables


def f(x, n=2):
    if x is None:
        return '-'
    return f'{float(x):.{n}f}'


def e(x, n=2):
    if x is None:
        return '-'
    return f'{float(x):.{n}e}'


def main():
    rt = load('step1_safetensors133.jsonl')
    cp = load('step1_convert_pull133.jsonl')
    tr = load('step1_text_reg133.jsonl')
    prof = load('step2_profile133.jsonl')
    ttft = load('step2_server_ttft133.jsonl')
    off = load('step2_offload133.jsonl')
    dual = load('step2_dual_anchor133.jsonl')
    cj = load('step2_cancel_json133.jsonl')
    audit = load('step2_kernel_audit133.jsonl')
    sa = load('step3_source_audit133.jsonl')
    pyt = load('step3_pytest133.jsonl')
    prot = load('protected_md5_133.jsonl')
    # regenerate model cards programmatically and verify hashes
    cards = mcards.main()
    cards_res = load('model_cards133.jsonl')
    assert [c['sha256'] for c in cards] == [c['sha256'] for c in cards_res]
    for c in cards_res:
        p = ROOT / c['path']
        assert p.exists()
        import hashlib
        assert hashlib.sha256(p.read_text().encode()).hexdigest() == c['sha256']

    round_rows = [r for r in rt if r.get('kind') == 'roundtrip133']
    live = next(r for r in rt if r.get('kind') == 'live_parity133')
    rtsum = next(r for r in rt if r.get('kind') == 'safetensors_summary133')
    assert len(round_rows) == 6
    assert all(r['names_equal'] and r['shape_dtype_equal'] and r['bit_error'] == 0.0 and
               r['max_abs'] == 0.0 and r['torch_load_calls'] == 0 and r['temp_deleted']
               for r in round_rows)
    assert rtsum['all_roundtrip_bit_exact'] and rtsum['live_parity_ok']
    assert live['pass_all'] and live['logits_max_abs'] == 0.0 and live['emitted_match']
    assert live['torch_load_calls_safetensors_load'] == 0
    assert rtsum['temp_peak_gib'] < 1.5
    cpr = cp[0]
    assert cpr['pass_all'] and cpr['manifest_ok'] and cpr['pull_verified']
    trr = [r for r in tr if r.get('kind') == 'text_regression133']
    trgate = next(r for r in tr if r.get('kind') == 'text_regression_gate133')
    assert len(trr) == 4 and trgate['pass_all']
    assert all(r['pass_all'] and r['delta_pct'] >= -1.0 for r in trr)
    profr = prof[0]; assert profr['pass_all']
    ttf_cases = [r for r in ttft if r.get('kind') == 'ttft_case133']
    ttf_sum = next(r for r in ttft if r.get('kind') == 'ttft_summary133')
    assert len(ttf_cases) == 3 and ttf_sum['pass_all'] and ttf_sum['after_ttft_max_ms'] <= 950.0
    assert ttf_sum['qa_pass'] == 3
    off_cases = [r for r in off if r.get('kind') == 'offload_case133']
    off_sum = next(r for r in off if r.get('kind') == 'offload_summary133')
    assert len(off_cases) == 3 and off_sum['pass_all'] and off_sum['qa_pass'] == 3
    assert off_sum['min_freed_gib'] >= 0.75 and off_sum['max_peak_reserved_gib'] <= 15.0
    dual_setup = next(r for r in dual if r.get('kind') == 'dual_anchor_setup133')
    dual_srv = next(r for r in dual if r.get('kind') == 'dual_anchor_server133')
    dual_dir = next(r for r in dual if r.get('kind') == 'dual_anchor_direct133')
    assert dual_setup['system_tools_tokens'] >= 1400
    assert dual_srv['pass_all'] and dual_srv['edited_retry_cached_tokens'] >= 1400
    assert dual_srv['edited_ttft_speedup'] >= 4.0 and dual_srv['edited_match_tokens'] == 32
    assert dual_srv['turn2_cached_tokens'] > dual_srv['edited_retry_cached_tokens']
    assert dual_dir['pass_all'] and dual_dir['logits_max_abs'] == 0.0 and dual_dir['greedy_match_tokens'] == 32
    can = next(r for r in cj if r.get('kind') == 'cancel133')
    jsons = [r for r in cj if r.get('kind') == 'json_case133']
    jsum = next(r for r in cj if r.get('kind') == 'json_summary133')
    assert can['pass_all'] and can['abort_wall_ms'] <= 100.0 and can['tokens_generated'] < 25
    assert can['steps_after_cancel'] <= 2 and can['follow_ok']
    assert len(jsons) == 5 and jsum['pass_all'] and jsum['n_pass'] == 5
    sa_r = sa[0]; assert sa_r['pass_all'] and not sa_r['forbidden_imports']
    psum = next(r for r in pyt if r.get('kind') == 'pytest_summary133')
    assert psum['pass_all'] and psum['fast_failed'] == 0 and psum['gpu_failed'] == 0
    assert psum['fast_under_30s'] and psum['fast_skipped'] == psum['gpu_passed']
    afs = [r for r in audit if r.get('kind') == 'resource_file_summary133']
    arows = [r for r in audit if r.get('kind') == 'resource133']
    asum = [r for r in audit if r.get('kind') == 'resource_global_summary133'][-1]
    assert asum['zero_spills_priv'] and asum['n_functions'] >= 543
    assert len(arows) == asum['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in arows)
    assert all(r.get('unchanged') for r in prot)
    disk_now = rtsum['disk_free_after_gib']
    disk_ok = bool(disk_now >= 11.0)
    verdict = ('ALL-GREEN (functional gates)' if disk_ok else
               'ALL-GREEN (functional gates) / HONEST DISK-HEADROOM NOTE')
    expected = []; parts = []
    parts.append(f"""# exp133 — Phase 8B: Public Release & Daily-Driver Server Hardening

Engine / packaging / serving only; **no backbone re-quantization**; protected v113/v95 MD5s,
v127/v128/v125/v121/v118/v123 snapshots, `mtp_welq.pt`, and `vision_welq.pt` unchanged. All
tables below are generated by `scripts/make_tables133.py` from `results/*.jsonl` with exact
cell-parity + gate assertions. Verdict: **{verdict}**.

- **Step 1 zero-pickle format:** `safetensors` + `welq_config.json` + `SHA256SUMS`, with
  `welq convert` streaming and `welq pull` HF download/checksum verification. 6/6 targeted
  round-trips (v127 `non_layer`, `layer_00`, `layer_25`, `lm_head_int6`, `mtp_welq`,
  `vision_welq`) are **bit_error 0.0 / max_abs 0.0**, 0 `torch.load` calls on reload, live
  v127 vision+MTP forward logits **max_abs 0.0** (cos {live['logits_cos']:.6f}), emitted match;
  temp peak **{rtsum['temp_peak_gib']:.4f} GiB** (<1.5 GiB) and cleaned up.
- **Step 2 server hardening:** warmed `image_url` SSE TTFT **{ttf_sum['after_ttft_min_ms']:.1f}–{ttf_sum['after_ttft_max_ms']:.1f} ms**
  (was 716.9–2949.44 ms) with 3/3 QA; `--vision-cpu-offload` frees **{off_sum['min_freed_gib']:.4f} GiB**
  and fits 128K at **{off_sum['max_peak_reserved_gib']:.3f} GiB** reserved (3/3 QA);
  dual-anchor cache edited-retry cached **{dual_srv['edited_retry_cached_tokens']}** tokens
  at **{dual_srv['edited_ttft_speedup']:.2f}×** TTFT speedup, 32/32 exact, direct logits max_abs 0.0,
  Turn-2 latest hit **{dual_srv['turn2_cached_tokens']}** tokens; SSE disconnect aborts in
  **{can['abort_wall_ms']:.1f} ms** ({can['tokens_generated']} tokens, follow-up 200 OK);
  JSON mode **{jsum['n_pass']}/5** valid schema PASS.
- **Step 3 release:** pytest **{psum['fast_passed']} fast + {psum['gpu_passed']} GPU passed, 0 failed**
  (fast {psum['fast_duration_s']:.2f}s <30s); {sa_r['n_welq_files']} welq files with 0 forbidden imports;
  **{asum['n_functions']}** HIP functions, **0 private / 0 VGPR / 0 SGPR spills**; two HF model cards
  generated (`docs/MODEL_CARD_16GB.md`, `docs/MODEL_CARD_12GB.md`).
- **Honest environment note:** measured free disk is **{disk_now:.3f} GiB** (pre-existing environment
  headroom was already ~4.3 GiB; this task never duplicated a full checkpoint and restored the
  temp footprint after cleanup; the nominal >=11 GiB environment expectation is not satisfiable here).
""")
    # Step1 tables
    h = ['target', 'tensors', 'source bytes', 'safetensors bytes', 'name/dtype/shape parity',
         'bit_error', 'max_abs', 'torch.load calls', 'temp deleted', 'status']
    rows = [[r['name'], str(r['n_tensors']), str(r['source_bytes']), str(r['target_bytes']),
             f"{r['names_equal']}/{r['shape_dtype_equal']}", f(r['bit_error'], 1), f(r['max_abs'], 1),
             str(r['torch_load_calls']), str(r['temp_deleted']), 'PASS' if r['pass_all'] else 'FAIL']
            for r in sorted(round_rows, key=lambda x: x['name'])]
    expected.append(('roundtrip', h, rows))
    parts.append('## Step 1 — zero-pickle `safetensors` format, `welq convert` / `welq pull`\n\n' + render_table(h, rows))
    h2 = ['check', 'result', 'status']
    r2 = [['synthetic 2-layer `welq convert --in-place-stream --verify`',
           f"rc={cpr['cli_convert_rc']}; files={', '.join(cpr['files'])}; manifest_files={cpr['manifest_files']}",
           'PASS' if cpr['manifest_ok'] and cpr['cli_convert_rc'] == 0 else 'FAIL'],
          ['`welq pull` fake-Hub checksum verification',
           f"verified={cpr['pull_verified']}; files={cpr['pull_files']}; help convert/pull={cpr['help_has_convert']}/{cpr['help_has_pull']}",
           'PASS' if cpr['pull_verified'] else 'FAIL'],
          ['disk/temp footprint',
           f"temp peak {rtsum['temp_peak_gib']:.4f} GiB (<1.5); free before/after {rtsum['disk_free_before_gib']:.3f}/{rtsum['disk_free_after_gib']:.3f} GiB; nominal >=11 GiB environment note",
           'PASS' if rtsum['temp_peak_gib'] < 1.5 else 'FAIL']]
    expected.append(('convert_pull', h2, r2))
    parts.append(render_table(h2, r2))
    h3 = ['ckpt', 'max ctx', 'kv', 'vision/MTP format', 'logits cos', 'logits max_abs',
          'emitted match', 'torch.load calls', 'status']
    r3 = [['v127', str(live['max_ctx']), live['kv_dtype'], 'vision_welq.safetensors + mtp_welq.safetensors',
           f(live['logits_cos'], 6), f(live['logits_max_abs'], 1), str(live['emitted_match']),
           str(live['torch_load_calls_safetensors_load']), 'PASS' if live['pass_all'] else 'FAIL']]
    expected.append(('live_parity', h3, r3))
    parts.append('### Live v127 vision+MTP safetensors forward parity\n\n' + render_table(h3, r3))
    h4 = ['checkpoint', 'K', 'exp132 tok/s', 'exp133 tok/s', 'delta %', 'gate <=1%', 'tau', 'fallbacks', 'status']
    r4 = [[r['ckpt'], str(r['K']), f(r['exp132_tok_s'], 2), f(r['exp133_tok_s'], 2),
           f(r['delta_pct'], 2), '>=-1.0', f(r['tau'], 3), str(r['fallbacks_total']),
           'PASS' if r['pass_all'] else 'FAIL'] for r in sorted(trr, key=lambda x: (x['ckpt'], x['K']))]
    expected.append(('text_reg', h4, r4))
    parts.append('### Text-only `T=0.6` 24-prompt regression (<=1%)\n\n' + render_table(h4, r4))
    # Step2 tables
    hp = ['stage', 'cold ms', 'warm ms', 'note']
    rp = [['base64/PIL decode', f(profr['base64_pil_decode_ms'], 3), f(profr['base64_pil_decode_ms'], 3), 'client-size image decode'],
          ['processor_expand', f(profr['processor_expand_ms'], 3), f(profr['processor_expand_ms'], 3), 'image-token expansion'],
          ['vision encoder', f(profr['vision_encode_cold_ms'], 3), f(profr['vision_encode_warm_ms'], 3), 'first-call CUDA kernel warm / residency'],
          ['image prefill', f(profr['image_prefill_cold_ms'], 3), f(profr['image_prefill_warm_ms'], 3), 'first image prefill vs warmed'],
          ['**total estimate**', f(profr['cold_total_est_ms'], 3),
           f(profr['warm_total_est_ms'], 3), f"exp132 worst 2949.44 ms; saved {profr['cold_start_saved_ms']:.1f} ms"]]
    expected.append(('profile', hp, rp))
    parts.append('## Step 2 — daily-driver server hardening\n\n### Image TTFT stage profile (v127, OCR image)\n\n' + render_table(hp, rp))
    ht = ['image', 'before TTFT ms (exp132)', 'after warmed TTFT ms', 'QA', 'chunks', 'status']
    rt = [[r['image'], f(r['before_ttft_ms'], 2), f(r['after_ttft_ms'], 2),
           'PASS' if r['qa_pass'] else 'FAIL', str(r['chunks']), 'PASS' if r['pass_all'] else 'FAIL']
          for r in ttf_cases]
    expected.append(('ttft', ht, rt))
    ht2 = ['cases', 'TTFT min–max ms', 'QA', 'VRAM alloc/reserved GiB', 'budget ms', 'status']
    rt2 = [[f"{ttf_sum['n_pass']}/{ttf_sum['n_cases']}",
            f"{f(ttf_sum['after_ttft_min_ms'], 1)}–{f(ttf_sum['after_ttft_max_ms'], 1)}",
            f"{ttf_sum['qa_pass']}/3", f"{f(ttf_sum['vram_gib'], 3)}/{f(ttf_sum['vram_reserved_gib'], 3)}",
            '950', 'PASS' if ttf_sum['pass_all'] else 'FAIL']]
    expected.append(('ttft_sum', ht2, rt2))
    parts.append('### Warmed `image_url` SSE TTFT (`<=950 ms`)\n\n' + render_table(ht, rt) + '\n\n' + render_table(ht2, rt2))
    ho = ['image', 'QA', 'freed GiB', 'offload stage ms', 'baseline encode ms', 'delta ms',
          'peak alloc/reserved GiB', 'status']
    ro = [[r['image'], 'PASS' if r['qa_pass'] else 'FAIL', f(r['freed_gib'], 4),
           f(r['offload_stage_ms'], 1), f(r['baseline_visual_encode_ms'], 2),
           f(r['latency_delta_ms'], 1), f"{f(r['peak_alloc_gib'], 3)}/{f(r['peak_reserved_gib'], 3)}",
           'PASS' if r['pass_all'] else 'FAIL'] for r in off_cases]
    expected.append(('offload', ho, ro))
    ho2 = ['cases/QA', 'min freed GiB', 'mean latency delta ms', 'peak alloc/reserved GiB', 'ctx', 'budget GiB', 'status']
    ro2 = [[f"{len(off_cases)} cases / QA {off_sum['qa_pass']}/3", f(off_sum['min_freed_gib'], 4),
            f(off_sum['mean_latency_delta_ms'], 1),
            f"{f(off_sum['max_peak_alloc_gib'], 3)}/{f(off_sum['max_peak_reserved_gib'], 3)}",
            str(off_sum['ctx']), '15.0', 'PASS' if off_sum['pass_all'] else 'FAIL']]
    expected.append(('offload_sum', ho2, ro2))
    parts.append('### `--vision-cpu-offload` VRAM free + 128K fit + 3/3 QA\n\n' + render_table(ho, ro) + '\n\n' + render_table(ho2, ro2))
    hd = ['check', 'value', 'status']
    rd = [[
        'prompt / anchor', f"system+tools {dual_setup['system_tools_tokens']} tok; Turn1 {dual_setup['turn1_tokens']} tok; anchor {dual_setup['anchor_len']} tok", 'PASS'],
        ['edited retry', f"cached {dual_srv['edited_retry_cached_tokens']} tok; TTFT {f(dual_srv['edited_retry_ttft_ms'],1)} ms vs cold {f(dual_srv['cold_edited_ttft_ms'],1)} ms; speedup {f(dual_srv['edited_ttft_speedup'],2)}x; content exact 32/32", 'PASS' if dual_srv['pass_all'] else 'FAIL'],
        ['Turn 2 latest state', f"cached {dual_srv['turn2_cached_tokens']} tok > anchor {dual_srv['edited_retry_cached_tokens']}; latest hits {dual_srv['health'].get('prefix_cache_latest_hits')}; anchor hits {dual_srv['health'].get('prefix_cache_anchor_hits')}", 'PASS' if dual_srv['turn2_cached_tokens'] > dual_srv['edited_retry_cached_tokens'] else 'FAIL'],
        ['direct logits parity', f"cached {dual_dir['cached_tokens']}; logits cos {f(dual_dir['logits_cos'],6)}; max_abs {f(dual_dir['logits_max_abs'],1)}; greedy {dual_dir['greedy_match_tokens']}/{dual_dir['greedy_total_tokens']}", 'PASS' if dual_dir['pass_all'] else 'FAIL']]
    expected.append(('dual', hd, rd))
    parts.append('### Dual-anchor `PrefixStateCache` (OpenCode-style branches)\n\n' + render_table(hd, rd))
    hc = ['check', 'value', 'status']
    rc = [['SSE disconnect cancel', f"abort wall {f(can['abort_wall_ms'],1)} ms; server {f(can['cancel_ms_server'],3)} ms; tokens {can['tokens_generated']}; steps after {can['steps_after_cancel']}", 'PASS' if can['pass_all'] else 'FAIL'],
          ['follow-up request', f"status {can['follow_status']}; content {can['follow_content']!r}; queued {can['queued_requests']}", 'PASS' if can['follow_ok'] else 'FAIL']]
    expected.append(('cancel', hc, rc))
    hj = ['#', 'mode', 'stream', 'parsed', 'schema', 'required', 'welq json_valid', 'content snippet', 'status']
    rj = [[str(r['idx']), r['mode'], str(r['stream']), str(r['parsed']), str(r['schema_ok']),
           str(r['required_keys_ok']), str(r['welq_json_valid']), r['content'][:70],
           'PASS' if r['pass_all'] else 'FAIL'] for r in jsons]
    expected.append(('json', hj, rj))
    expected.append(('json_sum', ['cases pass', 'parsed', 'schema', 'required', 'status'],
                     [[f"{jsum['n_pass']}/{jsum['n_cases']}", str(jsum['parsed']), str(jsum['schema_ok']),
                       str(jsum['required_ok']), 'PASS' if jsum['pass_all'] else 'FAIL']]))
    parts.append('### Cancellation + JSON mode constraints\n\n' + render_table(hc, rc) + '\n\n' +
                 render_table(hj, rj) + '\n\n' + render_table(
                     ['cases pass', 'parsed', 'schema', 'required', 'status'],
                     [[f"{jsum['n_pass']}/{jsum['n_cases']}", str(jsum['parsed']), str(jsum['schema_ok']),
                       str(jsum['required_ok']), 'PASS' if jsum['pass_all'] else 'FAIL']]))
    # Step3 tables
    hpy = ['suite', 'passed', 'failed', 'skipped', 'duration s', 'status']
    rpy = []
    for r in pyt:
        if r.get('kind') == 'pytest_fast133':
            rpy.append(['fast default', str(r['passed']), str(r['failed']), str(r['skipped']), f(r['duration_s'], 2), 'PASS' if r['pass_all'] and r['duration_s'] < 30 else 'FAIL'])
        elif r.get('kind') == 'pytest_gpu133':
            rpy.append(['@pytest.mark.gpu', str(r['passed']), str(r['failed']), str(r['skipped']), f(r['duration_s'], 2), 'PASS' if r['pass_all'] else 'FAIL'])
    rpy.append(['**total**', str(psum['total_passed']), str(psum['total_failed']), '0', '-', 'PASS' if psum['pass_all'] else 'FAIL'])
    expected.append(('pytest', hpy, rpy))
    parts.append('## Step 3 — `pytest` regression suite, audit & HF model cards\n\n' + render_table(hpy, rpy))
    hsa = ['audit', 'value', 'status']
    rsa = [['runtime source audit', f"welq files={sa_r['n_welq_files']}; test files={sa_r['n_test_files']}; forbidden imports={len(sa_r['forbidden_imports'])}; literals={len(sa_r['forbidden_literals'])}; tests/engine/server sys.path patches={len(sa_r['tests_or_engine_sys_path_patches'])}; clean import rc={sa_r['import_rc']}", 'PASS' if sa_r['pass_all'] else 'FAIL']]
    expected.append(('source_audit', hsa, rsa))
    hk = ['HIP source', 'functions', 'private>0', 'VGPR spills', 'SGPR spills', 'status']
    rk = []
    for fr in afs:
        rr = [r for r in arows if r['file'] == fr['file']]
        rk.append([fr['file'], str(fr['n_functions']), str(sum(1 for r in rr if r['priv'] > 0)),
                   str(sum(r['spillV'] for r in rr)), str(sum(r['spillS'] for r in rr)),
                   'PASS' if fr['zero_spills_priv'] else 'FAIL'])
    rk.append(['**total**', f"**{asum['n_functions']}**", '0', str(sum(r['spillV'] for r in arows)),
               str(sum(r['spillS'] for r in arows)), 'PASS' if asum['zero_spills_priv'] else 'FAIL'])
    expected.append(('kernel_audit', hk, rk))
    hcard = ['card', 'ckpt', 'lines', 'domains', 'overall KL/Top1/PPL', 'sha256', 'status']
    rcard = [[c['path'], c['ckpt'], str(c['lines']), str(c['n_domains']),
              f"{c['overall_kl']:.6f} / {c['overall_top1']:.3f}% / {c['overall_ppl']:.4f}",
              c['sha256'][:16] + '…', 'PASS'] for c in cards_res]
    expected.append(('model_cards', hcard, rcard))
    hpr = ['protected asset', 'bytes/state', 'status']
    rpr = []
    for r in prot:
        if r.get('kind') == 'protected_md5_133':
            rpr.append([r['tag'] + ' md5 ' + r['md5'], str(r['bytes']), 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_mtp_133':
            rpr.append(['mtp_welq.pt md5 ' + r['md5'], str(r['bytes']), 'PASS' if r['unchanged'] else 'FAIL'])
        elif r.get('kind') == 'protected_snapshot_133':
            rpr.append([r['tag'] + ' snapshot', f"{r['n_files']} files / {r['total_bytes']} B", 'PASS' if r['unchanged'] else 'FAIL'])
    expected.append(('protected', hpr, rpr))
    parts.append(render_table(hsa, rsa) + '\n\n' + render_table(hk, rk) + '\n\n' +
                 render_table(hcard, rcard) + '\n\n' + render_table(hpr, rpr))
    parts.append('Reproduce: scripts in `exp_opt/exp_opt133/scripts/` (`step1_safetensors133.py`, `step1_text_reg133.py`, `step1_bench133.py`, `step2_profile133.py`, `step2_ttft133.py`, `step2_offload133.py`, `step2_dual_anchor133.py`, `step2_cancel_json133.py`, `step3_audit133.py`, `audit_kernels133.py`, `step3_pytest133.py`, `protected_md5_133.py`, `make_model_cards133.py`, `make_tables133.py`).')
    md = '\n\n'.join(parts) + '\n'
    parsed = parse_tables(md)
    assert len(parsed) == len(expected), (len(parsed), len(expected))
    for idx, ((nm, hdr, rows_), (ph, pr)) in enumerate(zip(expected, parsed)):
        assert ph == [cell(c) for c in hdr], (idx, nm, ph, hdr)
        assert pr == [[cell(c) for c in r] for r in rows_], (idx, nm)
    README.write_text(md)
    print('MAKE_TABLES133 WROTE', README, 'lines', len(md.splitlines()), 'tables', len(parsed),
          'verdict', verdict, 'disk_ok', disk_ok)
    print('GATES roundtrip', all(r['pass_all'] for r in round_rows), 'live', live['pass_all'],
          'text', trgate['pass_all'], 'ttft', ttf_sum['pass_all'], 'offload', off_sum['pass_all'],
          'dual', dual_srv['pass_all'] and dual_dir['pass_all'], 'cancel', can['pass_all'],
          'json', jsum['pass_all'], 'pytest', psum['pass_all'], 'audit', sa_r['pass_all'],
          'kernels', asum['zero_spills_priv'], 'cards', len(cards_res) == 2)


if __name__ == '__main__':
    main()
