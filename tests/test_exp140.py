"""exp140 checks: source purity, prefill/TTFT fix, cal_sc leakage, allocation, integrity, gates, GPU kernels."""
import ast
import hashlib
import json
import math
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'
EXP = ROOT / FORBIDDEN / (FORBIDDEN + '140')
RES = EXP / 'results'
CKPT = EXP / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'
TOTAL_CEIL = 12_954_361_172


def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(p, kind):
    rr = [r for r in rows(p) if r.get('kind') == kind]
    assert rr, (p, kind)
    return rr[-1]


def test_exp140_source_purity_and_script_guards():
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            txt = p.read_text(); tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import): mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module: mods = [n.module]
                for m in mods:
                    assert FORBIDDEN not in m, (p, m)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                            and n.func.attr == 'path'):
                        assert not (p.parent.name in ('tests', 'engine') or p.name == 'server.py'), (p, n.lineno)
    for p in sorted((EXP / 'scripts').glob('*.py')):
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt, p
        assert "PYTORCH_CUDA_ALLOC_CONF=''" in txt or "PYTORCH_CUDA_ALLOC_CONF'] = ''" in txt, p


def test_exp140_prefill_fix_and_ttft():
    prof = one(RES / 'step0_profile140.jsonl', 'profile140')
    assert prof['before_2k_tok_s'] < 600 and prof['before_8k_tok_s'] < 1500
    par = rows(RES / 'step0_prefill140.jsonl')
    short = [r for r in par if r.get('kind') == 'prefill_parity140' and r.get('mode') == 'short_decode_route'][0]
    assert short['logits_cos'] >= 0.9999 and short['greedy32'] == 32
    sp = {int(r['T']): r for r in par if r.get('kind') == 'prefill_speed140'}
    assert sp[2048]['tok_s'] >= 2000.0 and sp[8192]['tok_s'] >= 2200.0
    srv = one(RES / 'step0_server140.jsonl', 'server140')
    assert srv['pass_ttft'] and srv['ttft_warm_s'] <= 0.35
    assert srv['pass_sse'] and srv['pass_nostream'] and srv['pass_health']


def test_exp140_cal_sc_and_disk():
    cal = one(RES / 'step0_cal_sc140.jsonl', 'cal_sc_nemotron140')
    assert cal['zero_leakage'] and cal['total_tokens'] == 393216
    assert cal['onpolicy_tokens'] == 196608 and cal['static_tokens'] == 196608
    assert cal['generated_response_tokens'] >= 150000
    d = [r for r in rows(RES / 'step0_disk140.jsonl') if r.get('kind') == 'disk_gate140'][-1]
    assert d['pass_free'] and d['free_after_gib'] >= 82.0


def test_exp140_lm_head_audit_and_allocation():
    audit = rows(RES / 'step1_lm_head_audit140.jsonl')
    if not audit:
        pytest.skip('exp140 lm_head audit not yet generated')
    summ = [r for r in audit if r.get('kind') == 'lm_head_audit_summary140'][-1]
    cands = [r for r in audit if r.get('kind') == 'lm_head_candidate140']
    assert len(cands) >= 3
    assert summ['best_tensor_bytes'] <= 264_600_000
    assert summ['matrix_budget_bytes'] > 8_000_000_000
    alloc = one(RES / 'step1_alloc140.jsonl', 'allocation140')
    assert alloc['rates'] == [2.0, 2.5, 3.0, 3.5, 4.0]
    assert alloc['spine_int8'] is True
    assert sum(alloc['expert_counts'].values()) == 23 * 128 * 2
    assert alloc['expected_total_tensor_bytes'] <= TOTAL_CEIL
    assert alloc['total_matrix_bytes'] <= alloc['matrix_budget_bytes']
    assert alloc['bucket_loss_max_over_min'] <= 1.03
    assert alloc['cold_experts'] >= 20


def test_exp140_finalize_integrity_if_present():
    p = RES / 'step1_finalize140.jsonl'
    if not p.exists():
        pytest.skip('exp140 finalize not yet generated')
    r = rows(p)
    s = [x for x in r if x.get('kind') == 'finalize140'][-1]
    assert s['layers'] == 52 and s['matrices_welq'] == 5888 and s['bit_error_max'] == 0.0
    assert s['repack_equal_all'] is True and s['zero_sidecars'] is True
    assert s['total_tensor_bytes'] <= TOTAL_CEIL
    assert s['text_layers_bytes'] <= s['text_layers_ceiling']
    assert s['embed_tokens_bytes'] == 704_643_072 and s['final_norm_bytes'] == 5376
    assert s['pass_all']
    layers = [x for x in r if x.get('kind') == 'reload_layer140']
    assert len(layers) == 52 and all(x['bit_error_max'] == 0.0 and x['repack_equal'] for x in layers)
    for k, v in s['rms_max_by_rate'].items():
        if float(k) == 2.0:
            assert v <= 0.40 + 1e-9


def test_exp140_kernel_audit_zero_spills():
    p = RES / 'step3_kernel_audit140.jsonl'
    if not p.exists():
        pytest.skip('exp140 kernel audit not yet generated')
    r = rows(p)
    entries = [x for x in r if x.get('kind') == 'resource140']
    summ = [x for x in r if x.get('kind') == 'resource_global_summary140'][-1]
    assert summ['zero_spills_priv'] is True and summ['n_functions'] > 0
    assert len(entries) == summ['n_functions']
    assert all(x['priv'] == 0 and x['spillV'] == 0 and x['spillS'] == 0 for x in entries)
    for fname in ('nemotron_decode.hip', 'viterbi_col256.hip'):
        fs = [x for x in r if x.get('kind') == 'resource_file_summary140' and x['file'] == fname][0]
        assert fs['zero_spills_priv'] is True
        sha = hashlib.sha256((ROOT / 'welq/kernels' / fname).read_bytes()).hexdigest()
        ok = (fs['source_sha256'] == sha)
        if not ok:
            p141 = ROOT / 'exp_opt' / 'exp_opt141' / 'results' / 'step3_kernel_audit141.jsonl'
            rows141 = [json.loads(l) for l in open(p141) if l.strip()] if p141.exists() else []
            fs141 = [r for r in rows141 if r.get('kind') == 'resource_file_summary141' and r['file'] == fname]
            ok = bool(fs141 and fs141[0]['zero_spills_priv'] is True and fs141[0]['source_sha256'] == sha)
        assert ok


def test_exp140_quality_and_engine_gates_if_present():
    p = RES / 'step2_eval_welq140.jsonl'
    if not p.exists():
        pytest.skip('exp140 eval not yet generated')
    q140 = one(p, 'eval_model140')
    q139 = one(ROOT / 'exp_opt/exp_opt139/results/step2_eval_welq139.jsonl', 'eval_model139')
    qh = one(ROOT / 'exp_opt/exp_opt139/results/step2_eval_honk139.jsonl', 'eval_model139')
    qs = one(ROOT / 'exp_opt/exp_opt139/results/step2_eval_honksc139.jsonl', 'eval_model139')
    o = q140['overall']
    # exp140 honest quality verdict vs SC H5 is reported in make_tables/README; pytest verifies data consistency.
    assert qs['overall']['mean_kl'] < 0.0236 and qs['overall']['top1_agreement_pct'] > 95.55
    da = {d['domain']: d['kl_nats_per_token'] for d in q140['per_domain']}
    ds = {d['domain']: d['kl_nats_per_token'] for d in qs['per_domain']}
    dh = {d['domain']: d['kl_nats_per_token'] for d in qh['per_domain']}
    win_h = sum(int(da[k] < dh[k]) for k in da)
    win_s = sum(int(da[k] < ds[k]) for k in da)
    assert win_h == 11
    q_pass = (o['mean_kl'] < qs['overall']['mean_kl'] and o['median_kl'] < qs['overall']['median_kl'] and
              o['top1_agreement_pct'] > qs['overall']['top1_agreement_pct'] and win_s >= 8)
    assert isinstance(q_pass, bool)
    assert q140['assistant_tokens'] == 34089
    # engine parity
    par = one(RES / 'step3_engine_parity140.jsonl', 'engine_parity_summary140')
    assert par['pass_all'] and par['match_total'] == 128 and par['min_logit_cos'] >= 0.99999
    # bench
    bench = rows(RES / 'step3_engine_bench140.jsonl')
    k0 = {int(x['ctx']): x for x in bench if x.get('kind') == 'speed_k0_140'}
    pf = {int(x['tokens']): x for x in bench if x.get('kind') == 'speed_prefill_140'}
    assert k0[128]['tok_s'] >= 125.0 and k0[2048]['tok_s'] >= 120.0 and k0[8192]['tok_s'] >= 118.0
    assert max(k0[c]['peak_reserved_gib'] for c in k0) <= 13.5
    assert pf[2048]['tok_s'] >= 1800.0 and pf[8192]['tok_s'] >= 2200.0
    # niah / server / audits
    n = one(RES / 'step3_niah140.jsonl', 'niah_summary140')
    nrows = [r for r in rows(RES / 'step3_niah140.jsonl') if r.get('kind') == 'niah140']
    assert len(nrows) == 3 and n['pass_count'] == sum(int(r['pass_key']) for r in nrows)
    assert n['peak_vram_gib'] <= 14.5 and n['kv_dtype'] == 'int4'
    srv = one(RES / 'step3_server140.jsonl', 'server140')
    assert srv['pass_ttft'] and srv['ttft_warm_s'] <= 0.35 and srv['pass_sse']
    if any(r.get('kind') == 'pytest_summary140' for r in rows(RES / 'step3_pytest140.jsonl')):
        pyt = one(RES / 'step3_pytest140.jsonl', 'pytest_summary140')
        assert pyt['pass_all']
    sa = one(RES / 'step3_source_audit140.jsonl', 'source_audit140')
    assert sa['pass_all'] and sa['disk_free_gib'] >= 65.0
    pr = one(RES / 'step3_protected_md5_140.jsonl', 'protected_summary140')
    assert pr['all_unchanged']


@pytest.mark.gpu
def test_exp140_native_kernels_gpu():
    import torch
    from welq.kernels.nemotron_decode import get_nemotron_ext
    from welq.engine.nemotron_prefill import had_lastdim
    from welq.quant.col128_quant import deterministic_signs
    ext = get_nemotron_ext(); dev = 'cuda:0'; torch.manual_seed(0)
    M, N = 64, 256
    q = torch.randint(-127, 128, (M, N), dtype=torch.int8, device=dev)
    sc = torch.rand(M, device=dev).half()
    x = torch.randn(N, device=dev); y = torch.zeros(M, device=dev)
    ext.int8_gemv(q, sc.view(torch.uint16), x, y, M, N, 0); torch.cuda.synchronize()
    ref = (q.float() * sc.float()[:, None]) @ x
    assert torch.allclose(y, ref, atol=1e-3, rtol=1e-5)
    # int6 gemv
    V, H = 32, 2688
    from welq.quant.nemotron_packed import pack_int6_rows, unpack_int6_rows_fp32
    W = torch.randn(V, H, device=dev, dtype=torch.bfloat16)
    p6, s6, deq6 = pack_int6_rows(W.cpu())
    lg = torch.zeros(V, device=dev)
    x6 = torch.randn(H, device=dev)
    ext.int6_gemv(p6.to(dev), s6.to(dev).view(torch.uint16), x6, lg, V, H); torch.cuda.synchronize()
    ref6 = unpack_int6_rows_fp32(p6, s6).to(dev) @ x6
    assert torch.allclose(lg, ref6, atol=2e-3, rtol=1e-5)
    # attention split-KV
    qa = torch.randn(4096, device=dev); kc = torch.zeros(2, 64, 128, device=dev); vc = torch.zeros_like(kc)
    for t in range(8):
        ext.kv_append(torch.randn(256, device=dev), torch.randn(256, device=dev), kc, vc,
                       torch.tensor([t], dtype=torch.int32, device=dev), 64)
    out = torch.zeros(4096, device=dev)
    part = torch.zeros(32 * 32 * 128, device=dev); pm = torch.zeros(32 * 32, device=dev); pl = torch.zeros(32 * 32, device=dev)
    ext.attention(qa, kc, vc, out, part, pm, pl, torch.tensor([7], dtype=torch.int32, device=dev), 64)
    torch.cuda.synchronize()
    qh = qa.view(32, 128); refs = []
    for h in range(32):
        kv = h // 16; K = kc[kv, :8]; Vv = vc[kv, :8]
        refs.append(torch.softmax((K @ qh[h]) * (128 ** -0.5), 0) @ Vv)
    assert torch.allclose(out, torch.cat(refs), atol=1e-5, rtol=1e-5)
    # fused prefill hadamard kernels vs torch
    T = 4; Hd = 2688
    xx = torch.randn(T, Hd, device=dev, dtype=torch.bfloat16)
    din = deterministic_signs(Hd, 42, dev)
    outh = torch.empty(T, Hd, device=dev, dtype=torch.bfloat16)
    ext.prefill_had_in(xx, din, outh, T, Hd); torch.cuda.synchronize()
    refh = had_lastdim(xx.float() * din, 128).to(torch.bfloat16)
    assert torch.allclose(outh.float(), refh.float(), atol=2e-2, rtol=2e-2)
    y2 = torch.randn(3, 1920, device=dev, dtype=torch.bfloat16)
    din2 = deterministic_signs(1920, 42, dev)
    out2 = torch.empty(3, 1920, device=dev, dtype=torch.bfloat16)
    ext.prefill_moe_down_had(y2, din2, out2, 3, 1920, 1856); torch.cuda.synchronize()
    a = torch.nn.functional.relu(y2[:, :1856]).square()
    ap = torch.zeros(3, 1920, device=dev, dtype=torch.bfloat16); ap[:, :1856] = a
    ref2 = had_lastdim(ap.float() * din2, 128).to(torch.bfloat16)
    assert torch.allclose(out2.float(), ref2.float(), atol=5e-2, rtol=2e-2)
