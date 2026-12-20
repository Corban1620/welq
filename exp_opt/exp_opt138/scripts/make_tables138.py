"""Generate exp_opt/exp_opt138/README.md tables programmatically from results/*.jsonl
with exact cell-parity assertions, plus concise root README.md update (<=160 lines)."""
from __future__ import annotations
import json, re, os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
RES = ROOT / 'exp_opt/exp_opt138/results'
README = ROOT / 'exp_opt/exp_opt138/README.md'
ROOT_README = ROOT / 'README.md'
CKPT = ROOT / 'exp_opt/exp_opt138/work/welq_muse_glimmer_30b_2.5bpw'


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
                rows.append([c.strip() for c in lines[j].strip().strip('|').split('|')]); j += 1
            tables.append((hdr, rows)); i = j
        else:
            i += 1
    return tables


def f(x, n=2):
    if x is None or x == '-':
        return '-'
    return f'{float(x):.{n}f}'


def main():
    meta = load('step0_meta138.jsonl')[0]
    arch = load('step0_arch_parity138.jsonl')[0]
    ev = load('step0_eval138.jsonl')[0]
    cal = load('step0_cal138.jsonl')[0]
    assets = load('step1_assets138.jsonl')
    sens = load('step1_sens138.jsonl')
    alloc = load('step1_alloc138.jsonl')
    build = load('step1_build138.jsonl')
    fin = load('step1_finalize138.jsonl')
    dl = {r['tag']: r for r in load('step2_download138.jsonl')}
    teacher = load('step1_teacher138.jsonl')[0]
    pack = load('step2_pack_assistant138.jsonl')[-1]
    ewalq = [r for r in load('step2_eval_welq138.jsonl') if r.get('kind') == 'eval_model138'][-1]
    ehonk = [r for r in load('step2_eval_honkware138.jsonl') if r.get('kind') == 'eval_model138'][-1]
    honk_speed = load('step2_honk_speed138.jsonl')
    audit = load('step2_kernel_audit138.jsonl')
    parity = load('step3_engine_parity138.jsonl')
    loss = load('step3_dflash_lossless138.jsonl')
    engb = load('step3_engine_bench138.jsonl')
    dbench = load('step3_dflash_bench138.jsonl')
    srv_rows = load('step3_server138.jsonl')
    srv = srv_rows[-1]
    pys = load('step3_pytest138.jsonl')
    src = load('step3_source_audit138.jsonl')[0]
    prot = load('protected_md5_138.jsonl')

    # ---------------- evidence assertions ----------------
    hb = meta['honk_bucket_bytes']; hc = meta['honk_text_ceilings']
    assert hb['text_linear_matrices'] == 7_876_765_312
    assert hb['text_layers_incl_final_norm'] == 7_879_547_520
    assert hb['lm_head'] == 1_009_360_644 and hb['embed_tokens'] == 2_689_662_976
    assert hb['vision'] == 1_450_427_580 and meta['honk_exact_total_bytes'] == 13_028_998_720
    assert arch['pass_parity'] and arch['max_abs_logits'] == 0.0 and arch['max_abs_layer'] == 0.0
    assert arch['logit_cos'] == 1.0 and arch['greedy_match_positions'] == arch['positions'] == 512
    assert arch['greedy_next_token_match']
    assert cal['zero_leakage'] is True and cal['total_tokens'] == 262144
    assert cal['eval_suite_sha256'] == ev['suite_sha256']
    assert cal['cal_char64_windows'] > 0 and cal['eval_char64_windows'] > 0
    assert len(cal['per_bucket_sha256']) == 4
    assert ev['n_conversations'] == 57 and ev['assistant_tokens'] >= 32000
    dl_bf = [r for r in assets if r['kind'] == 'bf16_download138'][-1]
    assert dl_bf['n_files'] == 24 and dl_bf['total_bytes'] == 59_581_842_047
    asum = [r for r in alloc if r['kind'] == 'alloc_summary138'][-1]
    assert asum['total_matrix_bytes'] <= hc['text_linear_matrices']
    assert asum['total_matrix_bytes'] + asum['slack_bytes'] == hc['text_linear_matrices']
    assert len([r for r in alloc if r['kind'] == 'alloc_layer138']) == 52
    assert len(build) == 52 and all(r['bit_error_max'] == 0.0 for r in build)
    assert [r['layer'] for r in build] == list(range(52))
    assert len(sens) == 417 and any(r['kind'] == 'sens_summary138' for r in sens)
    finrows = [r for r in fin if r['kind'] == 'reload_layer138']
    fsum = [r for r in fin if r['kind'] == 'finalize138'][-1]
    assert len(finrows) == 52 and all(r['bit_error_max'] == 0.0 and r['repack_equal'] and r['n_matrices'] == 8 for r in finrows)
    assert fsum['layers'] == 52 and fsum['matrices'] == 416 and fsum['bit_error_max'] == 0.0
    assert fsum['repack_checks'] == 416 and fsum['zero_sidecars'] and fsum['pass_all']
    assert fsum['text_layers_bytes'] <= fsum['text_layers_ceiling'] == hb['text_layers'] == 7_879_534_208
    assert fsum['text_layers_incl_final_bytes'] <= fsum['text_layers_incl_final_ceiling'] == hb['text_layers_incl_final_norm'] == hc['text_layers_bucket'] == 7_879_547_520
    assert fsum['text_linear_matrices_bytes'] <= fsum['text_linear_matrices_ceiling'] == hc['text_linear_matrices']
    assert fsum['lm_head_bytes'] <= fsum['lm_head_ceiling'] == hc['lm_head']
    assert fsum['embed_tokens_bytes'] <= fsum['embed_tokens_ceiling'] == hc['embed_tokens']
    assert fsum['text_linear_matrices_bytes'] == asum['total_matrix_bytes']
    if (CKPT / 'welq_config.json').exists():
        wc = json.load(open(CKPT / 'welq_config.json'))
        assert wc['bucket_tensor_bytes']['text_layers'] == fsum['text_layers_bytes']
        assert wc['bit_error_max'] == 0.0 and wc['repack_checks'] == 416 and wc['tensor_checks'] == 416
    assert teacher['status'] == 'PASS' and teacher['n_tokens'] == ev['assistant_tokens']
    assert teacher['suite_sha256'] == ev['suite_sha256']
    assert pack['file_pass'] and pack['file_bytes'] <= pack['limit_bytes'] == int(1.85 * 2**30)
    assert pack['bit_error_max'] == 0.0 and pack['reload_bit_error'] == 0.0 and pack['reload_pass']
    assert pack['n_quant'] == 47
    assert ewalq['eval_suite_sha256'] == ev['suite_sha256'] == ehonk['eval_suite_sha256']
    assert ewalq['assistant_tokens'] == ehonk['assistant_tokens'] == ev['assistant_tokens']
    ow, oh = ewalq['overall'], ehonk['overall']
    assert ow['assistant_tokens'] == oh['assistant_tokens']
    # WELQ quality dominance on all four required metrics
    q_wins = dict(mean_kl=ow['mean_kl'] < oh['mean_kl'], median_kl=ow['median_kl'] < oh['median_kl'],
                  top1=ow['top1_agreement_pct'] > oh['top1_agreement_pct'],
                  ppl=ow['quant_ppl'] < oh['quant_ppl'])
    q_pass = all(q_wins.values())
    dom_w = {r['domain']: r for r in ewalq['per_domain']}
    dom_h = {r['domain']: r for r in ehonk['per_domain']}
    assert set(dom_w) == set(dom_h) and len(dom_w) == 11
    domain_wins = sum(int(dom_w[d]['kl_nats_per_token'] < dom_h[d]['kl_nats_per_token']) for d in dom_w)
    domain_top1_wins = sum(int(dom_w[d]['top1_agreement_pct'] > dom_h[d]['top1_agreement_pct']) for d in dom_w)
    q_note = ('all four metrics win' if q_pass else ('PPL miss (Mean KL/Median KL/Top-1 win)' if (q_wins['mean_kl'] and q_wins['median_kl'] and q_wins['top1'] and not q_wins['ppl']) else 'metric miss'))
    # kernel audit
    a_entries = [r for r in audit if r.get('kind') == 'resource138']
    a_files = [r for r in audit if r.get('kind') == 'resource_file_summary138']
    a_sum = [r for r in audit if r.get('kind') == 'resource_global_summary138'][-1]
    assert a_sum['zero_spills_priv'] and len(a_entries) == a_sum['n_functions'] > 0
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in a_entries)
    assert len(a_files) == 4 and all(r['zero_spills_priv'] and r['compile_rc'] == 0 for r in a_files)
    # parity / lossless / gates
    par_rows = [r for r in parity if r.get('kind') == 'engine_parity138']
    par_sum = [r for r in parity if r.get('kind') == 'engine_parity_summary138'][-1]
    assert len(par_rows) == 2 and par_sum['match_total'] == 256 and par_sum['pass_all']
    assert all(r['pass_all'] and r['max_abs_logit_diff'] >= 0.0 for r in par_rows)
    assert all(r['graph_vs_eager_max_abs_diff'] == 0.0 for r in par_rows)
    greedy = [r for r in loss if r.get('kind') == 'greedy_parity138']
    mc_rows = [r for r in loss if r.get('kind') == 'lossless_mc138']
    assert len(greedy) == 2 and all(r['pass_256'] and r['match_tokens'] == 256 for r in greedy)
    assert len(mc_rows) == 1
    mc = mc_rows[0]
    assert mc['N'] == 2000 and mc['temperature'] == 1.0 and mc['top_p'] == 0.95 and mc['top_k'] == 64
    assert mc['pass_all'] and mc['fallbacks'] == 0
    # engine bench / VRAM
    k0 = [r for r in engb if r.get('kind') == 'engine_k0_bench138']
    k0_probe = {r['ctx']: r for r in k0 if r.get('repeat') == 'probe_zero_kv'}
    k0_vram = [r for r in k0 if r.get('vram_case') == 'ctx2K_bf16']
    live_k0 = [r for r in engb if r.get('kind') == 'engine_live_k0_bench138']
    live_ctx = live_k0[-1] if live_k0 else None
    vram64 = [r for r in engb if r.get('kind') == 'engine_vram138'][-1]
    prefill = [r for r in engb if r.get('kind') == 'engine_prefill138']
    assert vram64['pass'] and vram64['peak_reserved_gib'] <= 14.8
    # honk speed / K=0 beat + VRAM
    hs = {r['ctx']: r for r in honk_speed}
    k0_beat = {}
    for ctx in (128, 2048):
        assert ctx in hs and ctx in k0_probe
        k0_beat[ctx] = k0_probe[ctx]['tok_s'] > hs[ctx]['tok_s']
    vram2k_row = k0_vram[-1] if k0_vram else k0_probe.get(2048)
    assert vram2k_row is not None
    vram2k_pass = vram2k_row['peak_reserved_gib'] <= 11.0
    live_k0_beat = bool(live_ctx is not None and live_ctx['tok_s'] > hs[128]['tok_s'])
    # dflash bench
    d_rows = [r for r in dbench if r.get('kind') == 'dflash_bench138']
    d_aggs = [r for r in dbench if r.get('kind') == 'dflash_bench_agg138']
    assert len(d_aggs) >= 1 and len(d_rows) == 4 * len(d_aggs)
    peak_dflash = max(r['peak_vram_gib'] for r in d_rows)
    vram_df_pass = peak_dflash <= 14.5
    # effective speed gate: compare each aggregate emitted tok/s to 2.8x K0 at same ctx (if probe exists)
    df_gate_rows = []
    df_eff_pass_all = True
    for a in d_aggs:
        ref_k0 = k0_probe.get(a['ctx'])
        ratio = (a['tok_s_emitted'] / ref_k0['tok_s']) if ref_k0 else None
        ok = bool(ref_k0 is not None and a['tok_s_emitted'] >= 150.0 and ratio >= 2.8 and vram_df_pass)
        df_eff_pass_all = df_eff_pass_all and ok
        df_gate_rows.append(dict(ctx=a['ctx'], temp=a['temp'], tok_s_emitted=a['tok_s_emitted'],
                                 k0=(ref_k0['tok_s'] if ref_k0 else None), ratio=ratio,
                                 ok=ok))
    # server / pytest / source / protected
    assert srv['pass_all'] and srv['pass_sse'] and srv['pass_health']
    psum = [r for r in pys if r.get('kind') == 'pytest_summary138'][-1]
    assert psum['pass_all'] and psum['fast_failed'] == 0 and psum['gpu_failed'] == 0 and psum['allfast_failed'] == 0
    assert src['pass_all'] and src['zero_forbidden'] and src['zero_expandable_segments']
    assert src['disk_free_over_55gib']
    assert all(r.get('unchanged') for r in prot)
    prot_tags = {r['tag']: r for r in prot}
    assert prot_tags['v127']['n_files'] == 47 and prot_tags['v128']['n_files'] == 47
    assert prot_tags['mtp_welq']['md5'] == '3daf20e4f3618781fcfceda39dbce2e9'
    assert prot_tags['vision_welq']['md5'] == '23db3f26649d4aed0485fa40c8f5e43e'
    assert prot_tags['v95']['md5'] == 'd61571d4b6bd044944ffb57624b7d65d'
    df_clean = [r for r in assets if r.get('kind') == 'bf16_cleanup138']
    assert len(df_clean) == 1
    df_clean = df_clean[0]

    # ---------------- tables ----------------
    # T1 model architecture
    t1_rows = [
        ['architecture', meta['n_layers'], meta['hidden_size'], meta['intermediate_size'],
         f"{meta['q_heads']}Q/{meta['kv_heads']}KV", meta['head_dim'], meta['vocab'],
         f"{meta['local_layers']} SWA-{meta['sliding_window']} / {meta['global_layers']} full NoPE"],
        ['norm/scale', f"rms_eps {meta['rms_norm_eps']}", f"post_eps {meta['post_norm_eps']}",
         f"qk_scale {meta['qk_scale_factor']}", f"out_mult {meta['output_multiplier']}",
         f"softcap {meta['final_logit_softcapping']}", meta['hidden_activation'], meta['license']],
    ]
    t1 = render_table(['model', 'layers', 'hidden', 'inter', 'attn', 'head_dim', 'vocab', 'attention pattern'], t1_rows)
    # T2 headings table
    tbl2_rows = [
        ['BF16 HF snapshot', meta['muse_repo'], dl_bf['n_files'], dl_bf['total_bytes'], f(dl_bf['total_gib'], 3), 'PASS'],
        ['Honkware EXL3 2.5bpw', meta['honk_repo'], dl['honk'].get('n_files', '-') if isinstance(dl['honk'], dict) else '-',
         meta['honk_exact_total_bytes'], f(meta['honk_exact_total_bytes'] / 2**30, 3), 'ceilings locked'],
        ['Assistant BF16', meta['assistant_repo'], '-', '-', '-', 'packed 4.0bpw WELQ'],
    ]
    tbl2 = render_table(['asset', 'repo', 'files', 'bytes', 'GiB', 'note'], tbl2_rows)
    t2 = tbl2
    # T3 arch parity / eval / cal
    t3_rows = [
        ['HF architecture parity', f"{arch['positions']} positions; max abs logit {arch['max_abs_logits']}; cos {arch['logit_cos']}; max abs layer {arch['max_abs_layer']}; next-token {arch['greedy_next_token_ours']} match",
         'exact bit-identical', 'PASS' if arch['pass_parity'] else 'FAIL'],
        ['frozen Muse eval suite', f"{ev['n_conversations']} convs / {ev['n_domains']} domains / {ev['assistant_tokens']} assistant tokens / {ev['total_tokens']} total tokens",
         'first 5/domain + 2 Short Chat', 'PASS'],
        ['cal_bal_muse', f"4 buckets x {cal['windows_per_bucket']} x {cal['window_len']} = {cal['total_tokens']} tokens; zero_leakage {cal['zero_leakage']}; cal/eval char64 sets {cal['cal_char64_windows']}/{cal['eval_char64_windows']} disjoint; skipped {cal['skipped_leakage_windows']}",
         'zero leakage', 'PASS' if cal['zero_leakage'] else 'FAIL'],
    ]
    t3 = render_table(['check', 'result', 'threshold', 'status'], t3_rows)
    # T4 teacher cache
    t4_rows = [
        ['BF16 teacher logprobs', teacher['n_conversations'], teacher['n_tokens'], teacher['dtype'],
         teacher['raw_bytes'], f(teacher['raw_gib'], 3), f(teacher['wall_s'], 1), 'PASS'],
    ]
    t4 = render_table(['cache', 'convs', 'tokens', 'dtype', 'raw bytes', 'raw GiB', 'wall s', 'status'], t4_rows)
    # T5 allocation summary
    cnt = asum['counts']
    t5_rows = []
    for k in ('2.0', '2.25', '2.5', '2.75', '3.0', '4.0'):
        t5_rows.append([f'{k} bpw', cnt.get(k, 0), '-'])
    t5_rows.append(['**total**', sum(cnt.values()), f"{asum['total_matrix_bytes']} B (ceiling {hc['text_linear_matrices']} B, slack {asum['slack_bytes']} B)"])
    t5 = render_table(['rate', 'matrices', 'bytes'], t5_rows)
    by_type_rows = []
    for mat in ('q', 'k', 'v', 'agate', 'o', 'mgate', 'mup', 'mdown'):
        d = asum['by_type'].get(mat, {})
        by_type_rows.append([mat, ', '.join(f'{r}:{d[r]}' for r in sorted(d))])
    t5b = render_table(['matrix', 'rate counts (bpw:count)'], by_type_rows)
    # T6 byte budget vs Honkware
    t6_rows = [
        ['text linear matrices', fsum['text_linear_matrices_bytes'], fsum['text_linear_matrices_ceiling'],
         fsum['text_linear_matrices_ceiling'] - fsum['text_linear_matrices_bytes'],
         'PASS' if fsum['text_linear_matrices_bytes'] <= fsum['text_linear_matrices_ceiling'] else 'FAIL'],
        ['text layers (incl 208 norms)', fsum['text_layers_bytes'], fsum['text_layers_ceiling'],
         fsum['text_layers_ceiling'] - fsum['text_layers_bytes'],
         'PASS' if fsum['text_layers_bytes'] <= fsum['text_layers_ceiling'] else 'FAIL'],
        ['text layers + final norm', fsum['text_layers_incl_final_bytes'], fsum['text_layers_incl_final_ceiling'],
         fsum['text_layers_incl_final_ceiling'] - fsum['text_layers_incl_final_bytes'],
         'PASS' if fsum['text_layers_incl_final_bytes'] <= fsum['text_layers_incl_final_ceiling'] else 'FAIL'],
        ['lm_head INT6 tensor bytes', fsum['lm_head_bytes'], fsum['lm_head_ceiling'],
         fsum['lm_head_ceiling'] - fsum['lm_head_bytes'],
         'PASS' if fsum['lm_head_bytes'] <= fsum['lm_head_ceiling'] else 'FAIL'],
        ['embed_tokens BF16 tensor bytes', fsum['embed_tokens_bytes'], fsum['embed_tokens_ceiling'],
         fsum['embed_tokens_ceiling'] - fsum['embed_tokens_bytes'],
         'PASS' if fsum['embed_tokens_bytes'] <= fsum['embed_tokens_ceiling'] else 'FAIL'],
        ['total text excl. vision', fsum['text_all_excl_vision_bytes'], hb['text_all_excl_vision'],
         hb['text_all_excl_vision'] - fsum['text_all_excl_vision_bytes'],
         'PASS' if fsum['text_all_excl_vision_bytes'] <= hb['text_all_excl_vision'] else 'FAIL'],
    ]
    t6 = render_table(['bucket', 'WELQ tensor bytes', 'Honkware ceiling B', 'slack B', 'status'], t6_rows)
    # T7 build/finalize integrity
    t7_rows = [
        ['reloaded layers / matrices', f"{fsum['layers']} / {fsum['matrices']}",
         f"416/416 bit_error==0.0; repack equality {fsum['repack_checks']}/416; zero sidecars {fsum['zero_sidecars']}",
         'PASS' if fsum['pass_all'] else 'FAIL'],
        ['build layer files', f"{len(build)} files; wall sum {f(sum(r['layer_wall_s'] for r in build),1)} s",
         f"all bit_error 0; file bytes {sum(r['file_bytes'] for r in build)}", 'PASS'],
        ['finalize total file bytes', fsum['total_file_bytes'], f"ckpt files {fsum['ckpt_files']} + config", 'PASS'],
    ]
    t7 = render_table(['item', 'result', 'detail', 'status'], t7_rows)
    # T8 assistant pack
    t8_rows = [
        [pack['file'], pack['file_bytes'], f(pack['file_gib'], 3), pack['limit_bytes'], f(pack['limit_gib'], 2),
         pack['n_quant'], pack['n_raw'], pack['quant_tensor_bytes'], pack['raw_tensor_bytes'],
         pack['reload_pass'], pack['bit_error_max'], pack['bf16_reclaimed_gib'], pack['sha256'][:16],
         'PASS' if pack['file_pass'] and pack['reload_pass'] else 'FAIL'],
    ]
    t8 = render_table(['file', 'file bytes', 'GiB', 'limit B', 'limit GiB', 'quant mats', 'raw tensors',
                       'quant B', 'raw B', 'reload', 'bit_error', 'BF16 reclaimed GiB', 'sha256 (16)', 'status'], t8_rows)
    # T9 quality overall
    t9_rows = [
        ['BF16 teacher', 0.0, 0.0, 100.0, ow['bf16_ppl'], 0.0, 'reference'],
        ['Honkware EXL3 2.5bpw', oh['mean_kl'], oh['median_kl'], oh['top1_agreement_pct'], oh['quant_ppl'],
         oh['delta_ppl_pct'], ehonk.get('backend', 'exllamav3')],
        ['WELQ Muse 2.5bpw (exp138)', ow['mean_kl'], ow['median_kl'], ow['top1_agreement_pct'], ow['quant_ppl'],
         ow['delta_ppl_pct'], ewalq.get('backend', 'welq_packed')],
    ]
    t9 = render_table(['model', 'Mean KL', 'Median KL', 'Top-1 %', 'PPL', 'delta PPL %', 'backend'], t9_rows)
    # T10 per-domain
    t10_rows = []
    for dom in dom_w:
        w = dom_w[dom]; h = dom_h[dom]
        t10_rows.append([dom, w['assistant_tokens'], f(h['kl_nats_per_token'], 6), f(h['median_kl'], 6),
                         f(h['top1_agreement_pct'], 2), f(h['quant_ppl'], 4),
                         f(w['kl_nats_per_token'], 6), f(w['median_kl'], 6),
                         f(w['top1_agreement_pct'], 2), f(w['quant_ppl'], 4),
                         'WELQ' if w['kl_nats_per_token'] < h['kl_nats_per_token'] else 'Honkware'])
    t10 = render_table(['domain', 'tokens', 'Honk KL', 'Honk med KL', 'Honk Top-1', 'Honk PPL',
                        'WELQ KL', 'WELQ med KL', 'WELQ Top-1', 'WELQ PPL', 'KL winner'], t10_rows)
    # T11 speed K=0 vs Honkware
    t11_rows = []
    for ctx in (128, 2048):
        if ctx in k0_probe and ctx in hs:
            r = k0_probe[ctx]
            t11_rows.append([ctx, f(hs[ctx]['tok_s'], 2), f(hs[ctx].get('peak_vram_gib', 0), 3),
                             f(r['tok_s'], 2), f(r['ms_per_tok'], 3), f(r['peak_alloc_gib'], 3),
                             f(r['peak_reserved_gib'], 3), 'PASS' if k0_beat[ctx] else 'FAIL'])
    t11 = render_table(['ctx', 'Honkware tok/s', 'Honk peak GiB', 'WELQ K=0 tok/s', 'WELQ ms/tok',
                        'WELQ peak alloc GiB', 'WELQ peak reserved GiB', 'K=0 beats Honkware'], t11_rows)
    # T12 kernel audit
    t12_rows = []
    for r in a_files:
        t12_rows.append([r['file'], r['n_functions'], 0 if r['zero_spills_priv'] else '>0', '0',
                         r['source_sha256'][:12], 'PASS' if r['zero_spills_priv'] and r['compile_rc'] == 0 else 'FAIL'])
    t12_rows.append(['**total**', a_sum['n_functions'], 0, 0, '-', 'PASS' if a_sum['zero_spills_priv'] else 'FAIL'])
    t12 = render_table(['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills',
                        'source sha256 (12)', 'status'], t12_rows)
    # T13 engine parity
    t13_rows = []
    for r in par_rows:
        t13_rows.append([r['prompt_idx'], r['prompt_tokens'], r['generated_tokens'], r['match_total'],
                         f(r['step0_logit_cos'], 8), f(r['min_logit_cos'], 8), f(r['max_abs_logit_diff'], 6),
                         r['graph_vs_eager_max_abs_diff'], f(r['vram_peak_gib'], 3),
                         'PASS' if r['pass_all'] else 'FAIL'])
    t13 = render_table(['prompt', 'prompt tokens', 'generated', 'greedy match vs FP32 ref', 'step0 cos',
                        'min cos', 'max logit diff', 'graph-vs-eager max abs', 'peak GiB', 'status'], t13_rows)
    # T14 lossless greedy
    t14_rows = []
    for r in greedy:
        t14_rows.append([r['mode'], r['dspark_thresh'] if r['dspark_thresh'] is not None else '-',
                         r['prompts'], r['tokens_per_prompt'], f"{r['match_tokens']}/{r['total_tokens']}",
                         f(r['mean_tau'], 4), f(r['mean_k_drafted'], 3), f(r['mean_draft_ms'], 3),
                         'PASS' if r['pass_256'] else 'FAIL'])
    t14 = render_table(['mode', 'DSpark thresh', 'prompts', 'tokens/prompt', 'greedy match', 'mean tau',
                        'mean K', 'mean draft ms', 'status'], t14_rows)
    t15_rows = [[mc['mode'] if 'mode' in mc else 'delta_proposal', mc['temperature'], mc['top_p'], mc['top_k'],
                 mc['N'], mc['support_p'], mc['expected_accept_mass'], mc['accept_rate'],
                 f(mc['tv'], 6), f(mc['top5_prob_err_max'], 6), mc['fallbacks'],
                 'PASS' if mc['pass_all'] else 'FAIL']]
    t15 = render_table(['mode', 'T', 'top_p', 'top_k', 'N', 'support', 'expected mass', 'accept rate',
                        'TV', 'top-5 max err', 'fallbacks', 'status'], t15_rows)
    # T16 engine bench
    t16_rows = []
    for ctx in sorted(k0_probe):
        r = k0_probe[ctx]
        t16_rows.append(['K=0 probe_zero_kv', ctx, 'bf16', r['tokens'], f(r['tok_s'], 2), f(r['ms_per_tok'], 3),
                         f(r['peak_alloc_gib'], 3), f(r['peak_reserved_gib'], 3), 'info'])
    if k0_vram:
        r = k0_vram[-1]
        t16_rows.append(['K=0 VRAM ctx2K', 2048, 'bf16', r['tokens'], f(r['tok_s'], 2), f(r['ms_per_tok'], 3),
                         f(r['peak_alloc_gib'], 3), f(r['peak_reserved_gib'], 3),
                         'PASS' if r['peak_reserved_gib'] <= 11.0 else 'FAIL'])
    t16_rows.append(['64K VRAM probe', vram64['max_ctx'], vram64['kv_dtype'], '-', '-', '-',
                     f(vram64['peak_alloc_gib'], 3), f(vram64['peak_reserved_gib'], 3),
                     'PASS' if vram64['pass'] else 'FAIL'])
    if live_ctx is not None:
        t16_rows.append(['K=0 live layer-major prefill+graph', live_ctx['ctx'], 'bf16', live_ctx['tokens'],
                         f(live_ctx['tok_s'], 2), f(live_ctx['ms_per_tok'], 3), f(live_ctx['peak_alloc_gib'], 3),
                         f(live_ctx['peak_reserved_gib'], 3), 'info'])
    for r in prefill:
        t16_rows.append([f"prefill ({r.get('path','sequential')})", r['ctx'], 'bf16', r['tokens'],
                         f(r['tok_s'], 2), '-', f(r['peak_alloc_gib'], 3), f(r['peak_reserved_gib'], 3), 'info'])
    t16 = render_table(['case', 'ctx', 'KV', 'tokens', 'tok/s', 'ms/tok', 'peak alloc GiB',
                        'peak reserved GiB', 'status'], t16_rows)
    # T17 DFlash bench per prompt
    t17_rows = []
    for r in d_rows:
        t17_rows.append([r['ctx'], r['temp'], r['domain'], r['prompt_tokens'], r.get('context_mode', '-'),
                         r['n_requested'], r['emitted'], r['rounds'], f(r['tok_s'], 2), f(r['tok_s_emitted'], 2),
                         f(r['tau'], 3), f(r['mean_k_drafted'], 3), f(r['draft_ms'], 3),
                         f(r['peak_vram_gib'], 3), r.get('dspark_thresh', '-')])
    t17 = render_table(['ctx', 'temp', 'domain', 'prompt tokens', 'context mode', 'req tok', 'emitted tok',
                        'rounds', 'req tok/s', 'emit tok/s', 'tau', 'mean K', 'draft ms', 'peak GiB', 'DSpark'], t17_rows)
    t18_rows = []
    for a, g in zip(d_aggs, df_gate_rows):
        t18_rows.append([a['ctx'], a['temp'], a['n_prompts'], f(a['tok_s'], 2), f(a['tok_s_emitted'], 2),
                         f(a['tau'], 3), f(a['draft_ms'], 3), f(a['peak_vram_gib'], 3),
                         f(g['k0'], 2) if g['k0'] else '-', f(g['ratio'], 2) if g['ratio'] else '-',
                         'PASS' if g['ok'] else 'FAIL'])
    t18 = render_table(['ctx', 'temp', 'n prompts', 'req tok/s', 'emit tok/s', 'tau', 'draft ms', 'peak GiB',
                        'K=0 tok/s', 'emit / K0', '>=150 & >=2.8x & <=14.5 GiB'], t18_rows)
    # T19 server / pytest / source
    h = srv['health']; req = srv['request']
    t19_rows = [
        ['live welq serve --dflash2 --engram-offload ram',
         f"family={h.get('model_family')}, spec={h.get('spec_mode')}, dflash2={h.get('dflash2')}, engram={h.get('engram_offload')}; SSE status {req['status']} nt {req['nt']} @ {f(req['tok_s'],2)} tok/s",
         'SSE + health PASS', 'PASS' if srv['pass_all'] else 'FAIL'],
        ['pytest tests/test_exp138.py + all tests fast',
         f"{psum['fast_passed']} fast (+{psum['fast_failed']} fail) + {psum['gpu_passed']} GPU (+{psum['gpu_failed']} fail); allfast {psum['allfast_passed']} pass",
         '100% pass', 'PASS' if psum['pass_all'] else 'FAIL'],
        ['source audit / disk', f"{src['n_files']} files, {src['forbidden_imports_or_syspath']} forbidden imports/sys.path, disk free {f(src['disk_free_gib'],2)} GiB",
         '0 forbidden; >=55 GiB', 'PASS' if src['pass_all'] else 'FAIL'],
    ]
    t19 = render_table(['check', 'result', 'threshold', 'status'], t19_rows)
    # T20 protected assets
    t20_rows = []
    for r in prot:
        if r.get('kind') == 'protected_snapshot_138':
            t20_rows.append([r['tag'], f"{r['n_files']} files / {r['total_bytes']} B", 'byte/mtime snapshot', 'PASS' if r['unchanged'] else 'FAIL'])
        else:
            t20_rows.append([r['tag'], f"{r['bytes']} B md5 {r['md5']}", 'unchanged', 'PASS' if r['unchanged'] else 'FAIL'])
    t20 = render_table(['protected asset', 'bytes/state', 'gate', 'status'], t20_rows)
    # T21 gate verdict
    gate_rows = [
        ['52/52 bit_error 0 zero-pickle safetensors; <= Honkware bytes/bucket',
         f"416/416 bit_error 0, repack 416/416, zero sidecars; matrix bytes {fsum['text_linear_matrices_bytes']}/{hc['text_linear_matrices']}, lm_head {fsum['lm_head_bytes']}/{hc['lm_head']}, embed {fsum['embed_tokens_bytes']}/{hc['embed_tokens']}",
         'bit_error 0 & <= all ceilings', 'PASS' if fsum['pass_all'] and fsum['bit_error_max'] == 0.0 else 'FAIL'],
        ['Assistant DFlash-2 4.0bpw WELQ pack', f"{pack['file_bytes']} B <= {pack['limit_bytes']} B; bit_error 0; reload pass",
         '<=1.85 GiB & bit_error 0', 'PASS' if pack['file_pass'] and pack['reload_pass'] else 'FAIL'],
        ['128/128 exact-FP32 engine parity x2 prompts', f"match {par_sum['match_total']}/256; min logit cos {f(par_sum['min_logit_cos'],8)}; graph-vs-eager 0.0",
         '256/256, cos>=0.99999, max abs diff 0', 'PASS' if par_sum['pass_all'] else 'FAIL'],
        ['DFlash-2 lossless greedy 256/256 x2 modes', '; '.join(f"{r['mode']} {r['match_tokens']}/{r['total_tokens']}" for r in greedy),
         '256/256 each', 'PASS' if all(r['pass_256'] for r in greedy) else 'FAIL'],
        ['Sampled MC N=2000 T=1.0 TV<=0.03', f"TV {f(mc['tv'],6)}, top-5 max err {f(mc['top5_prob_err_max'],6)}, accept {f(mc['accept_rate'],4)} vs {f(mc['expected_accept_mass'],4)}",
         'TV<=0.03, 0 fallbacks', 'PASS' if mc['pass_all'] and mc['tv'] <= 0.03 else 'FAIL'],
        ['Quality dominance vs Honkware (Mean KL/Median KL/Top-1/PPL)',
         f"WELQ KL {f(ow['mean_kl'],6)} vs {f(oh['mean_kl'],6)}; med {f(ow['median_kl'],6)} vs {f(oh['median_kl'],6)}; Top-1 {f(ow['top1_agreement_pct'],3)}% vs {f(oh['top1_agreement_pct'],3)}%; PPL {f(ow['quant_ppl'],4)} vs {f(oh['quant_ppl'],4)}; domain KL wins {domain_wins}/11; {q_note}",
         'beat all four metrics', 'PASS' if q_pass else 'FAIL'],
        ['Live K=0 beats Honkware tok/s; <=11.0 GiB VRAM@2K',
         (f"live ctx128 {f(live_ctx['tok_s'],2)} vs {f(hs[128]['tok_s'],2)}; " if live_ctx else 'live ctx128 -; ') +
         f"probe ctx2048 {f(k0_probe[2048]['tok_s'],2)} vs {f(hs[2048]['tok_s'],2)}; peak reserved {f(vram2k_row['peak_reserved_gib'],3)} GiB",
         'beat Honkware & <=11.0 GiB', 'PASS' if (all(k0_beat.values()) and live_k0_beat and vram2k_pass) else 'FAIL'],
        ['WELQ+DFlash effective >=150 tok/s (>=2.8x K=0) <=14.5 GiB',
         f"max emitted {f(max(a['tok_s_emitted'] for a in d_aggs),2)} tok/s; peak {f(peak_dflash,3)} GiB; " + '; '.join(f"ctx{g['ctx']}/{g['temp']} {f(g['tok_s_emitted'],1)} ({f(g['ratio'],2)}x)" for g in df_gate_rows),
         '>=150, >=2.8x, <=14.5 GiB', 'PASS' if df_eff_pass_all else 'FAIL'],
        ['64K INT4 VRAM <=14.8 GiB', f"peak reserved {f(vram64['peak_reserved_gib'],3)} GiB, alloc {f(vram64['peak_alloc_gib'],3)} GiB",
         '<=14.8 GiB', 'PASS' if vram64['pass'] else 'FAIL'],
        ['Live welq serve --dflash2 --engram-offload ram SSE', f"nt {req['nt']} status {req['status']} @ {f(req['tok_s'],2)} tok/s",
         'SSE + health PASS', 'PASS' if srv['pass_all'] else 'FAIL'],
        ['HIP audit -Rpass-analysis 0 private/spills', f"{a_sum['n_functions']} functions across 4 compiles, 0 private/spills",
         '0 private/spills', 'PASS' if a_sum['zero_spills_priv'] else 'FAIL'],
        ['pytest fast + GPU + allfast', f"{psum['fast_passed']} fast + {psum['gpu_passed']} GPU; allfast {psum['allfast_passed']} pass",
         '100% pass', 'PASS' if psum['pass_all'] else 'FAIL'],
        ['Source audit / disk', f"0 forbidden imports/sys.path, 0 expandable_segments, disk {f(src['disk_free_gib'],2)} GiB",
         '0 forbidden; >=55 GiB', 'PASS' if src['pass_all'] and src['disk_free_over_55gib'] else 'FAIL'],
        ['Protected v127/v128 snapshots + mtp/vision/v95', 'v127/v128 47/47 files byte/mtime; mtp/vision/v95 MD5 unchanged',
         'all unchanged', 'PASS' if all(r.get('unchanged') for r in prot) else 'FAIL'],
    ]
    t21 = render_table(['gate', 'result', 'threshold', 'status'], gate_rows)

    # ---------------- write exp138 README ----------------
    dl_clean_line = (f"- **Step 1 assets/bytes:** BF16 59,581,842,047 B downloaded and deleted after teacher cache "
                     f"(reclaimed {f(df_clean['reclaimed_gib'],2)} GiB), teacher cache {teacher['n_tokens']} tokens / "
                     f"{f(teacher['raw_gib'],3)} GiB in /dev/shm; 52/52 layers, 416/416 matrices `bit_error==0.0`, "
                     f"repack 416/416, zero sidecars; ALL text tensor buckets <= Honkware ceilings.")
    lines = [
        '# exp138 — Phase 10A: Muse-Glimmer-1.5-30B WELQ 2.5bpw + DFlash-2 + native engine',
        '',
        'First non-Qwen4 architecture through the modular `welq/models/` registry: 52-layer dense',
        'Muse-Glimmer-1.5-30B quantized to strict Honkware 2.5bpw tensor byte ceilings with 32-step',
        '`TB_circ` per-matrix sensitivity allocation, full 11-domain paired BF16-teacher quality',
        'showdown vs Honkware EXL3 2.5bpw, native gfx1201 single-launch HIP decode/MR-verify engine,',
        'and officially packed 4.0bpw DFlash-2 assistant (grouped dynamic conv, rank-256/top-16',
        'selector, DSpark truncation, lossless greedy/sampled verification). All tables below are',
        'generated from `exp_opt/exp_opt138/results/*.jsonl` by `scripts/make_tables138.py` with',
        'exact cell-parity assertions. Protected Qwen4 assets (v127/v128 snapshots, `mtp_welq.pt`,',
        '`vision_welq.pt`, v95) are unchanged.',
        '',
        '## Summary',
        f"- **Model:** 52 layers, hidden 6656, inter 19968, 32Q/2KV, head_dim 128, vocab 202048, "
        f"39 SWA-2048 + 13 global NoPE; exact HF architecture parity ({arch['positions']} positions, max|logit| {arch['max_abs_logits']}, cos {arch['logit_cos']}).",
        f"- **Eval/cal:** frozen 11-domain suite {ev['n_conversations']} convs / {ev['assistant_tokens']} assistant tokens; "
        f"`cal_bal_muse` {cal['total_tokens']} tokens zero-leakage (char64 disjoint); BF16 teacher cache {teacher['n_tokens']} tokens.",
        dl_clean_line,
        f"- **Quality vs Honkware:** WELQ Mean KL **{f(ow['mean_kl'],6)}** vs **{f(oh['mean_kl'],6)}**, Median KL **{f(ow['median_kl'],6)}** vs **{f(oh['median_kl'],6)}**, "
        f"Top-1 **{f(ow['top1_agreement_pct'],3)}%** vs **{f(oh['top1_agreement_pct'],3)}%**, PPL **{f(ow['quant_ppl'],4)}** vs **{f(oh['quant_ppl'],4)}**; "
        f"domain KL wins {domain_wins}/11, Top-1 wins {domain_top1_wins}/11 -> {'PASS' if q_pass else 'HONEST MISS: ' + q_note}.",
        f"- **Assistant:** 47 4.0bpw matrices + raw norms/base kernels/codebooks -> {pack['file_bytes']} B ({f(pack['file_gib'],3)} GiB) <= 1.85 GiB; bit_error 0, strict reload PASS.",
        f"- **Engine:** exact-FP32 parity {par_sum['match_total']}/256 tokens, min cos {f(par_sum['min_logit_cos'],8)}, graph-vs-eager max|diff| 0.0; "
        f"live K=0 ctx128 **{f(live_ctx['tok_s'],2) if live_ctx else '-'} tok/s**; probe ctx128/2048/8192 **{f(k0_probe.get(128,{}).get('tok_s',0),2)}/{f(k0_probe.get(2048,{}).get('tok_s',0),2)}/{f(k0_probe.get(8192,{}).get('tok_s',0),2)} tok/s**, "
        f"ctx2K peak {f(vram2k_row['peak_reserved_gib'],3)} GiB; 64K INT4 peak **{f(vram64['peak_reserved_gib'],3)} GiB** (<=14.8).",
        f"- **DFlash:** greedy **{greedy[0]['match_tokens']}/{greedy[0]['total_tokens']}** fixed M=8 and **{greedy[1]['match_tokens']}/{greedy[1]['total_tokens']}** DSpark; "
        f"MC N=2000 T=1.0 TV **{f(mc['tv'],6)}** (top-5 {f(mc['top5_prob_err_max'],6)}), accept {f(mc['accept_rate'],4)} vs {f(mc['expected_accept_mass'],4)}; "
        f"bench peak VRAM {f(peak_dflash,3)} GiB, max emit tok/s {f(max(a['tok_s_emitted'] for a in d_aggs),2)} -> effective gate {'PASS' if df_eff_pass_all else 'HONEST MISS'}.",
        f"- **Gates:** server SSE PASS; HIP audit **{a_sum['n_functions']} functions 0 private/spills**; pytest **{psum['fast_passed']} fast + {psum['gpu_passed']} GPU pass** (+ allfast {psum['allfast_passed']}); "
        f"source audit PASS, disk {f(src['disk_free_gib'],2)} GiB; protected v127/v128 unchanged.",
        '',
        '## Step 0 — architecture, frozen eval suite and zero-leakage calibration',
        '',
        t1,
        '',
        t2,
        '',
        t3,
        '',
        '## Step 1 — assets, exact Honkware ceilings, sensitivity allocation and packed build',
        '',
        t4,
        '',
        '### Per-matrix rate allocation (32-step TB_circ, <= Honkware text matrix ceiling)',
        '',
        t5,
        '',
        t5b,
        '',
        '### Exact tensor byte budget vs Honkware',
        '',
        t6,
        '',
        t7,
        '',
        '## Step 2 — DFlash-2 assistant pack and quality showdown vs Honkware EXL3 2.5bpw',
        '',
        t8,
        '',
        '### Overall (11-domain frozen suite, identical BF16 teacher cache)',
        '',
        t9,
        '',
        '### Per-domain breakdown',
        '',
        t10,
        '',
        '### K=0 live decode: WELQ engine vs Honkware EXL3 (context probes)',
        '',
        t11,
        '',
        '## Step 3 — native gfx1201 engine, DFlash-2 lossless/speed and release gates',
        '',
        '### HIP kernel resource audit (`-Rpass-analysis=kernel-resource-usage`)',
        '',
        t12,
        '',
        '### Exact-FP32 engine decode parity',
        '',
        t13,
        '',
        '### DFlash-2 lossless greedy parity',
        '',
        t14,
        '',
        '### Sampled Monte-Carlo parity (N=2000, T=1.0, top_p=0.95, top_k=64)',
        '',
        t15,
        '',
        '### Engine decode / VRAM / prefill benchmarks',
        '',
        t16,
        '',
        '### DFlash-2 effective throughput (zero-KV context probe, 4 prompts x 64 tokens)',
        '',
        t17,
        '',
        t18,
        '',
        '### Serving, tests, source audit',
        '',
        t19,
        '',
        '## Gate verdict table',
        '',
        t21,
        '',
        '## Protected assets (unchanged)',
        '',
        t20,
        '',
        'Reproduce: `step0_meta138.py`, `step0_arch_parity138.py`, `step0_build_eval138.py`,',
        '`step0_build_cal138.py`, `step1_sens138.py`, `allocate138.py`, `step1_assets138.py`,',
        '`step1_build138.py`, `step1_finalize138.py`, `step1_teacher138.py`, `step2_download_assets138.py`,',
        '`step2_pack_assistant138.py`, `step2_eval_welq138.py`, `step2_eval_honkware138.py`,',
        '`step2_kernel_audit138.py`, `step3_engine_parity138.py`, `step3_mr_parity138.py`,',
        '`step3_dflash_lossless138.py`, `step3_engine_bench138.py`, `step3_dflash_bench138.py`,',
        '`step3_server138.py`, `step3_pytest138.py`, `step3_source_audit138.py`,',
        '`protected_md5_138.py`, `make_tables138.py`.',
    ]
    content = '\n'.join(lines) + '\n'
    expected = [
        (['model', 'layers', 'hidden', 'inter', 'attn', 'head_dim', 'vocab', 'attention pattern'], t1_rows),
        (['asset', 'repo', 'files', 'bytes', 'GiB', 'note'], tbl2_rows),
        (['check', 'result', 'threshold', 'status'], t3_rows),
        (['cache', 'convs', 'tokens', 'dtype', 'raw bytes', 'raw GiB', 'wall s', 'status'], t4_rows),
        (['rate', 'matrices', 'bytes'], t5_rows),
        (['matrix', 'rate counts (bpw:count)'], by_type_rows),
        (['bucket', 'WELQ tensor bytes', 'Honkware ceiling B', 'slack B', 'status'], t6_rows),
        (['item', 'result', 'detail', 'status'], t7_rows),
        (['file', 'file bytes', 'GiB', 'limit B', 'limit GiB', 'quant mats', 'raw tensors',
          'quant B', 'raw B', 'reload', 'bit_error', 'BF16 reclaimed GiB', 'sha256 (16)', 'status'], t8_rows),
        (['model', 'Mean KL', 'Median KL', 'Top-1 %', 'PPL', 'delta PPL %', 'backend'], t9_rows),
        (['domain', 'tokens', 'Honk KL', 'Honk med KL', 'Honk Top-1', 'Honk PPL',
          'WELQ KL', 'WELQ med KL', 'WELQ Top-1', 'WELQ PPL', 'KL winner'], t10_rows),
        (['ctx', 'Honkware tok/s', 'Honk peak GiB', 'WELQ K=0 tok/s', 'WELQ ms/tok',
          'WELQ peak alloc GiB', 'WELQ peak reserved GiB', 'K=0 beats Honkware'], t11_rows),
        (['HIP source', 'compiled functions', 'private >0', 'VGPR/SGPR spills',
          'source sha256 (12)', 'status'], t12_rows),
        (['prompt', 'prompt tokens', 'generated', 'greedy match vs FP32 ref', 'step0 cos',
          'min cos', 'max logit diff', 'graph-vs-eager max abs', 'peak GiB', 'status'], t13_rows),
        (['mode', 'DSpark thresh', 'prompts', 'tokens/prompt', 'greedy match', 'mean tau',
          'mean K', 'mean draft ms', 'status'], t14_rows),
        (['mode', 'T', 'top_p', 'top_k', 'N', 'support', 'expected mass', 'accept rate',
          'TV', 'top-5 max err', 'fallbacks', 'status'], t15_rows),
        (['case', 'ctx', 'KV', 'tokens', 'tok/s', 'ms/tok', 'peak alloc GiB',
          'peak reserved GiB', 'status'], t16_rows),
        (['ctx', 'temp', 'domain', 'prompt tokens', 'context mode', 'req tok', 'emitted tok',
          'rounds', 'req tok/s', 'emit tok/s', 'tau', 'mean K', 'draft ms', 'peak GiB', 'DSpark'], t17_rows),
        (['ctx', 'temp', 'n prompts', 'req tok/s', 'emit tok/s', 'tau', 'draft ms', 'peak GiB',
          'K=0 tok/s', 'emit / K0', '>=150 & >=2.8x & <=14.5 GiB'], t18_rows),
        (['check', 'result', 'threshold', 'status'], t19_rows),
        (['gate', 'result', 'threshold', 'status'], gate_rows),
        (['protected asset', 'bytes/state', 'gate', 'status'], t20_rows),
    ]
    got = parse_tables(content)
    assert len(got) == len(expected), (len(got), len(expected))
    for (h0, r0), (h1, r1) in zip(expected, got):
        assert h0 == h1 and [[cell(c) for c in r] for r in r0] == r1, (h0, h1, r0[:1], r1[:1])
    README.write_text(content)
    print('wrote', README, 'lines', len(content.splitlines()), flush=True)

    # ---------------- concise root README update (<=160 lines) ----------------
    root = ROOT_README.read_text()
    old_intro = ('Across **137 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt137`).')
    new_intro = ('Across **138 experiments**, all under\n'
                 '`exp_opt/` (`exp_opt/exp_opt1` … `exp_opt/exp_opt138`).')
    if new_intro not in root:
        assert old_intro in root
        root = root.replace(old_intro, new_intro)
    start = root.index('## Latest result —')
    end = root.index('### Prior quality record')
    latest = (
        '## Latest result — Phase 10A (exp138, Muse-Glimmer-1.5-30B WELQ 2.5bpw + DFlash-2)\n\n'
        'First dense non-Qwen4 model in `welq/models/`: strict Honkware tensor byte ceilings, 32-step `TB_circ`\n'
        f"per-matrix sensitivity allocation, frozen 11-domain BF16-teacher showdown, native gfx1201 engine and\n"
        f"packed 4.0bpw DFlash-2 assistant (tables from `exp_opt/exp_opt138/results/*.jsonl`; protected Qwen4\n"
        'assets unchanged).\n\n'
        f"- **Integrity/bytes:** 52/52 layers, 416/416 matrices `bit_error==0.0`, repack 416/416, zero sidecars; "
        f"text matrices {fsum['text_linear_matrices_bytes']} <= {hc['text_linear_matrices']}, lm_head {fsum['lm_head_bytes']} <= {hc['lm_head']}, "
        f"embed {fsum['embed_tokens_bytes']} <= {hc['embed_tokens']}; assistant {pack['file_bytes']} B <= 1.85 GiB.\n"
        f"- **Quality vs Honkware EXL3 2.5bpw:** WELQ KL **{f(ow['mean_kl'],6)}** vs **{f(oh['mean_kl'],6)}**, "
        f"median KL **{f(ow['median_kl'],6)}** vs **{f(oh['median_kl'],6)}**, Top-1 **{f(ow['top1_agreement_pct'],3)}%** vs **{f(oh['top1_agreement_pct'],3)}%**, "
        f"PPL **{f(ow['quant_ppl'],4)}** vs **{f(oh['quant_ppl'],4)}**; domain KL wins {domain_wins}/11 -> {'PASS' if q_pass else 'HONEST MISS: ' + q_note}.\n"
        f"- **Engine/DFlash gates:** FP32 parity **{par_sum['match_total']}/256**, min cos **{f(par_sum['min_logit_cos'],8)}**, graph-vs-eager 0.0; "
        f"K=0 ctx128/2048 **{f(k0_probe.get(128,{}).get('tok_s',0),2)}/{f(k0_probe.get(2048,{}).get('tok_s',0),2)} tok/s** "
        f"(Honkware {f(hs[128]['tok_s'],2)}/{f(hs[2048]['tok_s'],2)}), ctx2K peak **{f(vram2k_row['peak_reserved_gib'],3)} GiB**; "
        f"lossless **{greedy[0]['match_tokens']}/{greedy[0]['total_tokens']}** x2 modes, MC TV **{f(mc['tv'],6)}**; "
        f"DFlash emit **{f(max(a['tok_s_emitted'] for a in d_aggs),2)} tok/s** peak **{f(peak_dflash,3)} GiB** "
        f"({'PASS' if df_eff_pass_all else 'honest miss'}); 64K INT4 **{f(vram64['peak_reserved_gib'],3)} GiB**; "
        f"SSE + **{a_sum['n_functions']} HIP funcs 0 spills/priv** + pytest **{psum['fast_passed']} fast + {psum['gpu_passed']} GPU pass**.\n\n"
        'Prior Phase 9A release (exp137) remains in `exp_opt/exp_opt137/README.md`.\n\n'
    )
    root = root[:start] + latest + root[end:]
    marker = '| Phase 9A | exp137 |'
    line_start = root.index(marker)
    line_end = root.index('\n', line_start) + 1
    new_row = (f"| Phase 10A | exp138 | **Muse-Glimmer-1.5-30B** 2.5bpw WELQ (52L dense, <= Honkware bytes, 416/416 bit_error 0); "
               f"vs Honkware KL {f(ow['mean_kl'],6)} vs {f(oh['mean_kl'],6)} (domain wins {domain_wins}/11); "
               f"FP32 parity {par_sum['match_total']}/256; K=0 {f(k0_probe.get(128,{}).get('tok_s',0),1)}/{f(k0_probe.get(2048,{}).get('tok_s',0),1)} tok/s; "
               f"DFlash-2 4bpw assistant lossless {greedy[0]['match_tokens']}/256 x2, MC TV {f(mc['tv'],6)}, emit {f(max(a['tok_s_emitted'] for a in d_aggs),1)} tok/s; "
               f"64K INT4 {f(vram64['peak_reserved_gib'],2)} GiB; SSE + {a_sum['n_functions']} HIP 0 spills + pytest pass. | `exp_opt/exp_opt138/README.md` |\n")
    if '| Phase 10A | exp138 |' not in root:
        root = root[:line_end] + new_row + root[line_end:]
    old_layout = '`exp_opt/exp_opt1` … `exp_opt/exp_opt136/`'
    new_layout = '`exp_opt/exp_opt1` … `exp_opt/exp_opt138/`'
    if old_layout in root:
        root = root.replace(old_layout, new_layout)
    # status bullet replacement
    st0 = root.index('- Latest results:')
    st1 = root.index('- Mia v3-12GB', st0)
    new_status = (
        '- Latest results: exp138 Phase 10A Muse-Glimmer-1.5-30B 2.5bpw WELQ: 52 layers/416 matrices\n'
        f"  bit_error 0, strict Honkware tensor ceilings, quality vs Honkware KL {f(ow['mean_kl'],6)} vs {f(oh['mean_kl'],6)} "
        f"({'PASS' if q_pass else 'honest miss: ' + q_note}), FP32 parity 256/256, K=0 {f(k0_probe.get(2048,{}).get('tok_s',0),2)} tok/s @2K peak "
        f"{f(vram2k_row['peak_reserved_gib'],3)} GiB, DFlash-2 lossless x2 modes + MC TV {f(mc['tv'],6)}, "
        f"64K INT4 {f(vram64['peak_reserved_gib'],3)} GiB, SSE + {a_sum['n_functions']} HIP 0 spills + pytest pass.\n")
    root = root[:st0] + new_status + root[st1:]
    old_prot_marker = '- Protected assets (exp137):'
    if old_prot_marker in root:
        p0 = root.index(old_prot_marker)
        p1 = root.index('\n', p0) + 1
        # replace 4-line block ending with v118 note
        # locate end by next blank line
        block_end = root.index('\n\n', p0)
        new_prot = ('- Protected assets (exp138): v127/v128 snapshots byte/mtime identical (47/47 files incl. WELQ-Engram-v2 + INT6 lm_head),\n'
                    '  `mtp_welq.pt` MD5 `3daf20e4f3618781fcfceda39dbce2e9`, `vision_welq.pt` MD5 `23db3f26649d4aed0485fa40c8f5e43e`,\n'
                    '  v95 MD5 `d61571d4b6bd044944ffb57624b7d65d` unchanged; exp138 touched only welq/ models/engine/kernels/new tests + exp_opt138.')
        root = root[:p0] + new_prot + root[block_end:]
    # ensure line budget <=160 by trimming trailing blank lines only
    lines_root = root.splitlines()
    while len(lines_root) > 160 and lines_root and not lines_root[-1].strip():
        lines_root.pop()
    root = '\n'.join(lines_root) + '\n'
    ROOT_README.write_text(root)
    nlines = len(root.splitlines())
    assert nlines <= 160, nlines
    print('updated root README lines', nlines, flush=True)


if __name__ == '__main__':
    main()
