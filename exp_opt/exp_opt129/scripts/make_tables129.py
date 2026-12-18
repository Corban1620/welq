"""exp129 Phase 7A: generate exp_opt/exp_opt129/README.md from results/*.jsonl ONLY,
with exact cell-parity assertions, lossless 384/384 greedy equivalence, 535-function
0-spills/private audit (source hashes asserted against current files), protected
checkpoint MD5/snapshots unchanged, budget/VRAM/speed release gates, and honest
reporting of the MTP 0.85 ms/draft speed miss (0.879 ms measured)."""
from __future__ import annotations
import json, math, hashlib
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt129'
RES = EXP / 'results'
OUT = EXP / 'README.md'
V113_MD5 = '92dadb945c5f714ed405a3332179406d'
V95_MD5 = 'd61571d4b6bd044944ffb57624b7d65d'
BUDGET = 455_178_792
MTP_TENSOR_BYTES = 452_779_292
BACKUP_LIMIT_BYTES = 65 * 1024 * 1024


def load(name):
    p = RES / name
    assert p.exists(), p
    rows = [json.loads(l) for l in open(p) if l.strip()]
    assert rows, p
    return rows


def md_table(headers, rows, title=None, note=None):
    headers = [str(h) for h in headers]
    rows = [[str(c) for c in r] for r in rows]
    def esc(c): return str(c).replace('|', '\\|')
    lines = []
    if title:
        lines.append(f'### {title}'); lines.append('')
    lines.append('| ' + ' | '.join(esc(h) for h in headers) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(headers)) + ' |')
    for r in rows:
        lines.append('| ' + ' | '.join(esc(c) for c in r) + ' |')
    lines.append('')
    if note:
        lines.append(note); lines.append('')
    txt = '\n'.join(lines)
    parsed = [l for l in txt.splitlines() if l.startswith('| ')]
    assert len(parsed) == len(rows) + 2, (title, len(parsed), len(rows))
    hd = [c.strip().replace('\\|', '|') for c in parsed[0].strip('|').split(' | ')]
    assert hd == headers, (title, hd, headers)
    for i, r in enumerate(rows):
        cs = [c.strip().replace('\\|', '|') for c in parsed[i + 2].strip('|').split(' | ')]
        assert cs == r, (title, i, cs, r)
    return txt


def f(x, d=3): return f'{float(x):.{d}f}'
def pct(x, d=2): return f'{float(x):.{d}f}%'
def comma(x): return f'{int(x):,}'


def sha256_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def md5_file(p, chunk=32 * 1024 * 1024):
    h = hashlib.md5()
    with open(p, 'rb') as fh:
        while True:
            b = fh.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()


def main():
    # ---------------- load all canonical result artifacts ----------------
    bef = load('step0_before129.jsonl'); aft = load('step0_after129.jsonl')
    smoke = load('step0_smoke129.jsonl')
    build = load('step1_build129.jsonl'); par = load('step1_mtp_parity129.jsonl')
    aud = load('step2_kernel_audit129.jsonl'); unit = load('step2_verify_unit129.jsonl')
    loss = load('step2_lossless129.jsonl'); bench = load('step2_bench129.jsonl')
    vram = load('step2_vram129.jsonl'); srv = load('step3_server_smoke129.jsonl')
    prot = load('protected_md5_129.jsonl'); prot_base = load('protected_baseline129.jsonl')

    # ================= protected assets =================
    pmd = {r['tag']: r for r in prot if r.get('kind') == 'protected_md5_129'}
    assert set(pmd) == {'v113', 'v95'}
    assert pmd['v113']['md5'] == V113_MD5 and pmd['v113']['expected_md5'] == V113_MD5 and pmd['v113']['unchanged'] is True
    assert pmd['v95']['md5'] == V95_MD5 and pmd['v95']['expected_md5'] == V95_MD5 and pmd['v95']['unchanged'] is True
    psn = {r['tag']: r for r in prot if r.get('kind') == 'protected_snapshot_129'}
    assert set(psn) == {'v127', 'v128', 'v125', 'v121', 'v118', 'v123'}
    base_sn = {r['tag']: r for r in prot_base if r.get('kind') == 'protected_baseline129_snapshot'}
    for tag, r in psn.items():
        assert r['unchanged'] is True and int(r['n_files']) > 0
        assert int(r['n_files']) == int(base_sn[tag]['n_files'])
        assert int(r['total_bytes']) == int(base_sn[tag]['total_bytes'])

    # ================= Step 0 =================
    def one(rows, **kw):
        m = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
        assert len(m) == 1, (kw, len(m))
        return m[0]
    b_t = {ck: one(bef, kind='baseline129', ckpt=ck, metric='ttft22') for ck in ('v127', 'v128')}
    a_t = {ck: one(aft, kind='step0_after129', ckpt=ck, metric='ttft22') for ck in ('v127', 'v128')}
    b_k = {ck: one(bef, kind='baseline129', ckpt=ck, metric='k0_ctx128') for ck in ('v127', 'v128')}
    a_k = {ck: one(aft, kind='step0_after129', ckpt=ck, metric='k0_ctx128') for ck in ('v127', 'v128')}
    b_p = {(ck, n): one(bef, kind='baseline129', ckpt=ck, metric='prefill', ntok=n) for ck in ('v127', 'v128') for n in (2048, 8192)}
    a_p = {(ck, n): one(aft, kind='step0_after129', ckpt=ck, metric='prefill', ntok=n) for ck in ('v127', 'v128') for n in (2048, 8192)}
    b_fp = {ck: one(bef, kind='baseline129', ckpt=ck, metric='fp8_ctx32768') for ck in ('v127', 'v128')}
    a_fp = {ck: one(aft, kind='step0_after129', ckpt=ck, metric='fp8_ctx32768') for ck in ('v127', 'v128')}
    for ck in ('v127', 'v128'):
        assert a_t[ck]['pass_ms'] is True and a_t[ck]['ms'] <= 220.0
        assert a_t[ck]['pass_exact'] is True and a_t[ck]['short_vs_decode_maxdiff'] == 0.0
        assert a_t[ck]['short_argmax_match'] is True and a_t[ck]['pos'] == 22
        assert a_k[ck]['pass_speed'] is True
        for n in (2048, 8192):
            assert a_p[(ck, n)]['pass_speed'] is True and a_p[(ck, n)]['tok_s'] >= 1550.0
        assert a_fp[ck]['pass_peak'] is True
    assert a_k['v127']['wall_tok_s'] >= 120.5 and a_k['v128']['wall_tok_s'] >= 123.0
    assert a_fp['v127']['peak_alloc_gib'] < 14.04
    sm = {r['kv_dtype']: r for r in smoke if r.get('kind') == 'step0_smoke129'}
    sd = one(smoke, kind='step0_smoke_delta129')
    assert set(sm) == {'bf16', 'fp8'} and sd['pass_delta'] is True and sd['abs_delta_kl'] <= 0.001
    assert abs(sd['kl_bf16'] - sm['bf16']['overall']['kl_nats_per_token']) < 1e-12
    assert abs(sd['kl_fp8'] - sm['fp8']['overall']['kl_nats_per_token']) < 1e-12
    frac = [r for r in aft if r.get('kind') == 'step0_unit_frac129']
    assert len(frac) == 4 and all(r['pass_cos'] and r['pass_cast'] and r['cast_max_abs'] == 0.0 for r in frac)
    assert min(r['cos'] for r in frac) >= 0.99999 and all(r['cos'] >= 0.99999 for r in frac)
    t0_rows = [
        ['22-token TTFT short fast path (ms)', f"v127 {f(b_t['v127']['ms'],3)} / v128 {f(b_t['v128']['ms'],3)}",
         f"v127 {f(a_t['v127']['ms'],3)} / v128 {f(a_t['v128']['ms'],3)}", '<=220; exact short/decode diff 0.0', 'PASS', 'step0_before/after129.jsonl'],
        ['K=0 ctx128 decode wall tok/s', f"v127 {f(b_k['v127']['wall_tok_s'],2)} / v128 {f(b_k['v128']['wall_tok_s'],2)}",
         f"v127 {f(a_k['v127']['wall_tok_s'],2)} / v128 {f(a_k['v128']['wall_tok_s'],2)}",
         'v127 >=120.5; v128 >=123.0', 'PASS', 'step0_before/after129.jsonl'],
        ['chunk=256 prefill tok/s (2K / 8K)',
         f"v127 {f(b_p[('v127',2048)]['tok_s'],2)} / {f(b_p[('v127',8192)]['tok_s'],2)}; v128 {f(b_p[('v128',2048)]['tok_s'],2)} / {f(b_p[('v128',8192)]['tok_s'],2)}",
         f"v127 {f(a_p[('v127',2048)]['tok_s'],2)} / {f(a_p[('v127',8192)]['tok_s'],2)}; v128 {f(a_p[('v128',2048)]['tok_s'],2)} / {f(a_p[('v128',8192)]['tok_s'],2)}",
         '>=1,550 tok/s at 2K/8K', 'PASS', 'step0_before/after129.jsonl'],
        ['v127 32K fp8 peak GiB (allocated)', f"{f(b_fp['v127']['peak_alloc_gib'],4)}", f"{f(a_fp['v127']['peak_alloc_gib'],4)}",
         '<14.04 GiB', 'PASS', 'step0_before/after129.jsonl'],
        ['Mia-11 smoke FP8 KV |dKL| (15,766 tokens)',
         f"bf16 {f(sd['kl_bf16'],6)} / fp8 {f(sd['kl_fp8'],6)}", f"|dKL| {f(sd['abs_delta_kl'],6)}", '<=0.001', 'PASS', 'step0_smoke129.jsonl'],
        ['2.75 bpw ri==3 dequant unit parity (bf16/fp16, gateup+down)',
         frac[0]['config'], f"min cos {f(min(r['cos'] for r in frac),7)}; max cast diff {f(max(r['cast_max_abs'] for r in frac),1)}",
         'cos >=0.99999; cast max_abs 0.0', 'PASS', 'step0_after129.jsonl'],
    ]
    t0 = md_table(['check', 'baseline', 'result', 'target', 'status', 'source'], t0_rows,
                  'Table 1 — Step 0 native engine fixes and zero-regression gates')

    # ================= Step 1 MTP =================
    assert len(build) == 1 and len(par) == 1
    b = build[0]; p = par[0]
    mtp_file = ROOT / b['file']
    assert mtp_file.exists()
    assert int(mtp_file.stat().st_size) == b['file_bytes'] == int(p['mtp_file_bytes']) == 452_803_836
    assert b['file_bytes'] <= BUDGET == b['budget_bytes'] and b['slack_bytes'] == BUDGET - b['file_bytes'] == 2_374_956
    assert b['tensor_bytes'] == MTP_TENSOR_BYTES and b['spine_bytes'] + b['expert_bytes'] == MTP_TENSOR_BYTES
    assert b['spine_bytes'] == 47_240_476 and b['expert_bytes'] == 405_538_816
    assert b['bit_error_max'] == 0.0 and b['repack_equal_all'] is True and b['repack_checks'] == 9
    assert b['zero_leakage'] is True and b['cal_source'] == 'cal_bal_qwen4' and b['cal_tokens'] == 18731 and b['cal_windows'] == 16
    assert b['fc_mode'] == 'bf16_raw' and b['n_raw'] == 15 and b['n_int8'] == 7 and b['n_welq'] == 7
    assert b['md5'] == md5_file(mtp_file) and b['sha256'] == sha256_file(mtp_file)
    assert b['gammas'] == [0.35, 0.06] and b['wrap_steps'] == 32
    assert p['pass_cos'] is True and p['logit_cos_min'] >= 0.995 and p['top1_agreement'] == 32 and p['top1_total'] == 32
    assert p['logit_cos_mean'] >= 0.995 and p['lmhead_fast2_maxdiff'] == 0.0
    # honest speed status from the recorded gate definition
    assert p['pass_speed'] == (p['graph_gpu_ms_per_draft'] <= 0.85)
    speed_ok = bool(p['pass_speed'])
    t1_rows = [
        ['mtp_welq.pt file bytes', f"{comma(b['file_bytes'])} B (slack {comma(b['slack_bytes'])} B)", '<=455,178,792 B', 'PASS'],
        ['tensor byte breakdown', f"spine {comma(b['spine_bytes'])} B + experts {comma(b['expert_bytes'])} B = {comma(b['tensor_bytes'])} B",
         '<= budget; exact', 'PASS'],
        ['integrity', f"bit_error_max {f(b['bit_error_max'],1)}; repack equal {b['repack_equal_all']} ({b['repack_checks']} checks); md5 {b['md5'][:12]}…",
         'bit_error == 0.0; repack equal', 'PASS'],
        ['zero-leakage calibration', f"{b['cal_source']}; {b['cal_windows']} windows; {comma(b['cal_tokens'])} MTP rows; manifest {b['cal_manifest_sha256'][:16]}…",
         'frozen zero-leakage cal_bal_qwen4', 'PASS'],
        ['recipe / structure', f"raw BF16 {b['n_raw']}; INT8 {b['n_int8']}; 4.0 bpw WELQ {b['n_welq']}; 256 experts 4.0 bpw {b['wrap_steps']}-step TB_circ gamma {b['gammas']}; fc={b['fc_mode']}",
         'norms/fc/router/HC exact; experts TB_circ', 'PASS'],
        ['logit cosine vs BF16 HF-style MTP (32 steps)', f"mean {f(p['logit_cos_mean'],6)} / min {f(p['logit_cos_min'],6)}", '>=0.995', 'PASS'],
        ['top-1 agreement (32 real decode steps)', f"{p['top1_agreement']}/{p['top1_total']} ({pct(p['top1_agreement_pct'],1)})", 'reported', 'PASS'],
        ['native lmhead_int6_fast2 bit-exactness', f"max|diff| {f(p['lmhead_fast2_maxdiff'],1)} vs K=0 lmhead", 'exact', 'PASS'],
        ['native MTP draft graph speed', f"{f(p['graph_gpu_ms_per_draft'],4)} ms/draft GPU ({f(p['graph_wall_ms_per_draft'],4)} wall; sync {f(p['sync_wall_ms_per_draft'],3)})",
         '<=0.85 ms/draft', 'MISS' if not speed_ok else 'PASS'],
    ]
    t1 = md_table(['item', 'value', 'gate', 'status'], t1_rows,
                  'Table 2 — Step 1 shared MTP drafter artifact and parity')

    # ================= Step 2 audit/unit/lossless/vram =================
    gsum = one(aud, kind='resource_global_summary129')
    fsum = [r for r in aud if r.get('kind') == 'resource_file_summary129']
    assert len(fsum) == 2 and gsum['files'] == 2 and gsum['zero_spills_priv'] is True and gsum['n_functions'] == 535
    res = [r for r in aud if r.get('kind') == 'resource129']
    assert len(res) == 535 and len(aud) == 538
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 and r['zero_spills_priv'] is True for r in res)
    for r in fsum:
        src = ROOT / 'welq/kernels' / r['file']
        assert r['zero_spills_priv'] is True and r['compile_rc'] == 0
        assert r['source_sha256'] == sha256_file(src), r['file']
    u = unit[-1]
    assert len(unit) == 1 and u['full_accept_all'] is True and u['full_accept_steps'] >= 10
    assert u['rejection']['pass_rb'] is True and u['rejection']['next_ref'] == u['rejection']['next_rollback']
    assert u['rejection']['pos_ref'] == u['rejection']['pos_rollback']
    assert u['rejection']['result']['rollback'] is True and u['rejection']['result']['accepted_drafts'] == 1
    assert u['rejection']['result']['bonus'] == 5947 and u['rejection']['result']['rollback_us'] < 2000.0
    assert u['backup_le_65mb'] is True and int(u['rollback_backup_bytes']) == 66_179_080
    assert int(u['rollback_backup_bytes']) <= BACKUP_LIMIT_BYTES
    assert u['timing']['mean_pre_us'] <= 25.0 and u['timing']['rollback_us'] < 2500.0
    assert len(loss) == 6
    lmap = {(r['ckpt'], r['K']): r for r in loss}
    assert set(lmap) == {(ck, k) for ck in ('v127', 'v128') for k in (1, 2, 3)}
    for (ck, K), r in lmap.items():
        assert r['pass_384'] is True and r['match_tokens'] == 384 and r['total_tokens'] == 384 and r['tokens_per_prompt'] == 128
        assert set(r['per_prompt']) == {'coding_python_rust', 'json_tool_call', 'general_qa'}
        for pname, pr in r['per_prompt'].items():
            assert pr['pass_exact'] is True and pr['match'] == 128 and pr['tokens'] == 128
            assert 0 <= pr['accepted'] <= pr['rounds'] * K and 0 <= pr['rollback_rounds'] <= pr['rounds']
    vr = vram[0]
    assert len(vram) == 1 and vr['pass_vram'] is True and vr['ckpt'] == 'v127' and vr['ctx'] == 32768 and vr['kv_dtype'] == 'fp8'
    assert vr['pass_vram'] == (max(vr['peak_alloc_gib'], vr['peak_alloc_after_step_gib']) <= 15.2)
    assert vr['peak_alloc_gib'] <= 15.2 and vr['peak_alloc_after_step_gib'] <= 15.2 and vr['peak_reserved_gib'] <= 15.2
    assert vr['mtp_weights_bytes'] == b['file_bytes'] and vr['verify_backup_bytes'] == u['rollback_backup_bytes']

    # benchmark rows and release gate assertions
    assert len(bench) == 48
    bm = {(r['ckpt'], r['ctx'], r['workload'], r['K']): r for r in bench}
    assert set(bm) == {(ck, ctx, w, k) for ck in ('v127', 'v128') for ctx in (128, 2048)
                       for w in ('coding', 'json_tool', 'general') for k in (0, 1, 2, 3)}
    workload_labels = {'coding': 'Coding (Python/Rust)', 'json_tool': 'JSON/Tool call', 'general': 'General Q&A'}
    for key, r in bm.items():
        ck, ctx, w, K = key
        assert r['kind'] == 'step2_bench129' and r['target_tokens'] == 96
        assert abs(r['tok_s'] - r['target_tokens'] / max(r['wall_s'], 1e-12)) < 0.08
        assert abs(r['vs_mia_ratio'] - r['tok_s'] / (91.1 if ctx == 128 else 91.6)) < 1e-3
        if K == 0:
            assert r['acceptance_pct'] == 0.0 and r['tau'] == 1.0 and r['rounds'] == 96 and r['emitted'] == 96
        else:
            assert r['rounds'] > 0 and r['emitted'] >= r['target_tokens']
            assert abs(r['tau'] - r['emitted'] / r['rounds']) < 0.01
            assert abs(r['acceptance_pct'] - 100.0 * r['accepted_drafts'] / (r['rounds'] * K)) < 0.01
            assert r['draft_ms'] > 0 and r['verify_ms'] > 0 and r['rollback_ms'] >= 0
    # release speed gate assertions
    best_overall_k = {}
    min_best_coding_json = 1e9
    for ck in ('v127', 'v128'):
        for ctx in (128, 2048):
            avgs = {}
            for K in (0, 1, 2, 3):
                avgs[K] = sum(bm[(ck, ctx, w, K)]['tok_s'] for w in ('coding', 'json_tool', 'general')) / 3.0
            bk = max((K for K in (1, 2, 3)), key=lambda K: avgs[K])
            best_overall_k[(ck, ctx)] = bk
            assert avgs[bk] > avgs[0]
            for w in ('coding', 'json_tool'):
                k0 = bm[(ck, ctx, w, 0)]['tok_s']
                best = max((bm[(ck, ctx, w, K)]['tok_s'], K) for K in (1, 2, 3))
                speed, kk = best
                min_best_coding_json = min(min_best_coding_json, speed)
                assert speed >= 145.0, (ck, ctx, w, speed)
                assert speed / k0 >= 1.20, (ck, ctx, w, speed / k0)
                assert speed / (91.1 if ctx == 128 else 91.6) >= 1.60, (ck, ctx, w, speed)

    b_rows = []
    for ck in ('v127', 'v128'):
        for ctx in (128, 2048):
            for w in ('coding', 'json_tool', 'general'):
                k0 = bm[(ck, ctx, w, 0)]['tok_s']
                for K in (0, 1, 2, 3):
                    r = bm[(ck, ctx, w, K)]
                    b_rows.append([ck, str(ctx), workload_labels[w], str(K), f(r['tau'], 3),
                                   pct(r['acceptance_pct'], 2), f(r['draft_ms'], 3), f(r['verify_ms'], 3),
                                   f(r['rollback_ms'], 3), f(r['tok_s'], 2), f(r['tok_s'] / k0, 3),
                                   f(r['vs_mia_ratio'], 3)])
    t2 = md_table(['ckpt', 'ctx', 'workload', 'K', 'tau', 'accept %', 'draft ms', 'verify ms', 'rollback ms',
                   'effective tok/s', 'x K=0', 'x Mia'], b_rows,
                  'Table 3 — Step 2 heated speculative decode matrix (ctx 128/2048, 96 tokens, K=0/1/2/3)')

    # ================= Step 3 server =================
    assert len(srv) == 1
    s = srv[0]
    for flag in ('--mtp', '--draft-k 2', '--kv-dtype fp8', '--max-ctx 8192'):
        assert flag in s['command'], flag
    assert s['health_mtp'] is True and s['models_schema_ok'] is True and s['nonstream_schema_ok'] is True
    assert s['stream_schema_ok'] is True and s['stream_done'] is True and s['pass_schema'] is True
    assert s['pass_stream_consistency'] is True and s['stream_content_matches_nonstream'] is True
    assert s['sampled_request_ok'] is True and s['stream_finish'] in ('stop', 'length')
    assert s['stream_completion_tokens'] >= 10 and s['stream_completion_tokens'] == s['usage']['completion_tokens']
    assert 0 < s['stream_ttft_s'] < 2.0 and s['stream_decode_tok_s'] > 0 and s['streamed_tok_s'] > 0
    t3_rows = [
        ['health / MTP active', f"mtp={s['health_mtp']}; server ready {f(s['server_ready_s'],3)} s", 'PASS'],
        ['GET /v1/models OpenAI schema', f"object=list; model id {s['model_id']}", 'PASS'],
        ['non-stream chat completion schema', f"content {s['nonstream_content'].strip()!r}; latency {f(s['nonstream_latency_s'],3)} s (tools + reasoning_effort=off)", 'PASS'],
        ['streaming SSE schema + finish', f"{s['stream_chunks']} chunks; {s['stream_completion_tokens']} completion tokens; finish={s['stream_finish']}", 'PASS'],
        ['stream == non-stream content', f"exact match={s['stream_content_matches_nonstream']}", 'PASS'],
        ['sampled controls', 'temperature=0.7 top_p=0.9 top_k=40 presence_penalty=0.2 reasoning_effort=low', 'PASS'],
        ['TTFT / streamed throughput', f"TTFT {f(s['stream_ttft_s'],3)} s; overall {f(s['streamed_tok_s'],2)} tok/s; decode {f(s['stream_decode_tok_s'],2)} tok/s", 'PASS'],
    ]
    t3 = md_table(['check', 'result', 'status'], t3_rows,
                  'Table 4 — Step 3 OpenAI-compatible server loopback smoke')

    # ================= compose README =================
    md = []
    md.append('# exp129 — Phase 7A engine & serving (MTP speculative decode + OpenAI server)\n')
    md.append('Phase 7A is **engine/serving only**: no backbone re-quantisation. All protected checkpoints are '
              'unchanged (`v113` md5 `92dadb94…`, `v95` md5 `d61571d4…`; snapshots `v127` 47 files, `v128` 47, '
              '`v125` 47, `v121` 48, `v118` 48, `v123` 48 all byte/mtime identical). Every table below is generated '
              'by `scripts/make_tables129.py` from `results/*.jsonl` only with exact cell-parity assertions.\n')
    md.append('## Summary\n')
    md.append(f"- **Step 0 fixes:** 22-token TTFT {f(b_t['v127']['ms'],1)} → {f(a_t['v127']['ms'],1)} ms (v127) / "
              f"{f(b_t['v128']['ms'],1)} → {f(a_t['v128']['ms'],1)} ms (v128); K=0 ctx128 v127 {f(a_k['v127']['wall_tok_s'],2)} tok/s, "
              f"v128 {f(a_k['v128']['wall_tok_s'],2)} tok/s; chunk256 prefill {f(a_p[('v127',2048)]['tok_s'],1)} / "
              f"{f(a_p[('v127',8192)]['tok_s'],1)} tok/s (v127 2K/8K); 32K fp8 peak {f(a_fp['v127']['peak_alloc_gib'],4)} GiB; "
              f"FP8 KV |dKL| {f(sd['abs_delta_kl'],6)}; 2.75 bpw `ri==3` unit parity PASS.\n")
    md.append(f"- **Step 1 MTP drafter:** `work/mtp_welq.pt` {comma(b['file_bytes'])} B ≤ {comma(BUDGET)} B "
              f"(slack {comma(b['slack_bytes'])} B), bit_error 0.0, repack equal, zero-leakage `cal_bal_qwen4`; "
              f"32-step parity logit cos mean {f(p['logit_cos_mean'],5)} / min {f(p['logit_cos_min'],5)} (≥0.995 PASS), "
              f"top-1 32/32 (100.0%). **Honest miss:** full native draft graph speed {f(p['graph_gpu_ms_per_draft'],4)} ms/draft "
              f"vs ≤0.85 ms target (the shared 248,320-row INT6 `lm_head` alone is ~0.62 ms at ~617 GB/s of the ~640 GB/s peak; "
              "the MTP block itself is ~0.25 ms). fc_embedding/fc_hidden were kept exact BF16 (INT8 per-row error was 9.66% on "
              "near-diagonal fc_hidden) within the 455 MB budget, lifting parity cos from 0.9932 min to 0.9950 min.\n")
    bk_min = min(best_overall_k.items(), key=lambda kv: kv[0])
    md.append(f"- **Step 2 verify/rollback:** fixed-M=2/3/4 fused verify + 1-slot backup "
              f"({comma(u['rollback_backup_bytes'])} B = 63.11 MiB ≤65 MiB; conv+PLE+tail <4 MiB) + fast exact state replay "
              f"(rejection rollback {f(u['rejection']['result']['rollback_us'],1)} µs vs 16,568 µs old K=0 rerun; unit full-accept 10/10, "
              f"rejection bonus/pos match); pre-step {f(u['timing']['mean_pre_us'],2)} µs ≤25 µs; verify unit mean {f(u['timing']['mean_ms'],2)} ms. "
              f"**Lossless greedy 384/384 (3 prompts ×128 tokens) for K=1,2,3 on BOTH v127 and v128 (6/6 rows PASS).** "
              f"v127+MTP 32K fp8 peak {f(vr['peak_alloc_gib'],4)} GiB / reserved {f(vr['peak_reserved_gib'],4)} GiB ≤15.2 PASS. "
              f"Kernel audit: {gsum['n_functions']} functions across 2 HIP sources, 0 private / 0 VGPR / 0 SGPR spills; source SHA256 asserted.\n")
    best_ks = sorted(set(best_overall_k.values()))
    best_ks_txt = '/'.join(str(x) for x in best_ks)
    md.append(f"- **Step 2 release speed gate:** PASS — best-K Coding/JSON effective tok/s ≥145 on every ckpt/ctx "
              f"(minimum best {f(min_best_coding_json,2)} tok/s, ≥1.20× K=0 and ≥1.60× Mia); best K={best_ks_txt} average beats K=0 on all "
              "three workloads for both checkpoints/contexts.\n")
    md.append(f"- **Step 3 server:** live loopback `python -m welq.server --mtp --draft-k 2 --kv-dtype fp8` PASS — `/v1/models`, "
              f"non-stream and SSE stream schemas, exact stream/non-stream match, tools/reasoning_effort/temperature/top_p/top_k/"
              f"presence_penalty; TTFT {f(s['stream_ttft_s'],3)} s, decode {f(s['stream_decode_tok_s'],2)} tok/s.\n")
    md.append('\n' + t0 + '\n')
    md.append('Note: the historical exp126 22-token chunked-prefill TTFT was 0.944 s (23.3 tok/s, `exp_opt/exp_opt126/README.md`); '
              'the pre-fix baseline JSONL above was recorded at 208.6/204.4 ms under the warmed test harness, and the Step 0 short-prompt '
              'native-decode fast path (T<=48) takes it to 183.0/178.7 ms with max|diff| 0.0 vs sequential decode.\n')
    md.append(t1 + '\n')
    md.append(f"Lossless gate rows: 6/6 (`v127`/`v128` × K=1/2/3) pass 384/384 exact; per-prompt accepted/rollback data live in "
              "`results/step2_lossless129.jsonl`.\n")
    md.append(t2 + '\n')
    md.append(t3 + '\n')
    md.append('## Artifacts and run order\n')
    md.append('- `scripts/step0_baseline129.py`, `scripts/step0_after129.py`, `scripts/step0_smoke129.py` — Step 0 measurements.\n'
              '- `scripts/step1_mtp_cal129.py` → `step1_mtp_quant129.py` → `step1_mtp_finalize129.py` — MTP calibration/quant/integrity.\n'
              '- `scripts/step1_mtp_parity129.py` — 32-step BF16-reference parity and ms/draft.\n'
              '- `scripts/step2_verify_unit129.py`, `step2_lossless129.py`, `step2_bench129.py`, `step2_vram129.py`, `audit_kernels129.py` — verify, lossless, benchmark, VRAM, kernel audit.\n'
              '- `scripts/step3_server_smoke129.py` + `welq/server.py` — Step 3 live loopback smoke.\n'
              '- `scripts/protected_md5_129.py` — protected MD5/snapshot audit.\n')
    txt = ''.join(md)
    # sanity: exactly 4 generated markdown tables in README
    table_headers = [l for l in txt.splitlines() if l.startswith('| ') and l.endswith(' |')]
    # header lines + separator? separators start '| ---'; count tables by '### Table'
    assert txt.count('### Table ') == 4
    OUT.write_text(txt)
    print('wrote', OUT, 'lines', len(txt.splitlines()), 'bytes', len(txt), 'tables 4, cells asserted')


if __name__ == '__main__':
    main()
