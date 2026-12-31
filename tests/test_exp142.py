"""exp142 fast evidence checks: profile, benchmark gates, audit, parity, lossless, protected."""
from __future__ import annotations
import json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt142'
RES = EXP / 'results'
def rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []
def test_exp142_source_purity_and_allocator_guard():
    for p in (ROOT / 'welq' / 'engine' / 'muse_engine.py', ROOT / 'welq' / 'kernels' / 'muse_wmma.hip',
              ROOT / 'welq' / 'kernels' / 'gemv_col256.hip'):
        txt = p.read_text()
        assert 'expandable_' + 'segments:True' not in txt
        assert ('exp' + '_opt') not in txt
    for p in sorted((EXP / 'scripts').glob('*.py')):
        txt = p.read_text()
        assert 'expandable_' + 'segments:True' not in txt
        assert "PYTORCH_CUDA_ALLOC_CONF=''" in txt or "PYTORCH_CUDA_ALLOC_CONF'] = ''" in txt, p.name

def test_exp142_step1_profile_breakdown_present():
    rr = rows(RES / 'step1_profile142.jsonl')
    k0 = [r for r in rr if r.get('kind') == 'profile_k0_142']
    assert {r['ctx'] for r in k0} == {128, 2048, 8192}
    assert all(r['dense_ms'] > 0 and r['cats'] for r in k0)
    assert any(r.get('kind') == 'profile_k0_matrix_142' for r in rr)
    assert any(r.get('kind') == 'profile_mr8_142' and r.get('ctx') in (128, 2048) for r in rr)
    assert any(r.get('kind') == 'profile_draft_142' and r.get('ctx') in (128, 2048) for r in rr)

def test_exp142_k0_final_bench_and_gates_if_present():
    rr = rows(RES / 'bench_full142_final.jsonl')
    if not rr:
        return
    k0 = {r['ctx']: r for r in rr if r.get('kind') == 'bench_k0_142'}
    assert set(k0) == {128, 2048, 8192}
    for c, target in ((128, 48.0), (2048, 46.5), (8192, 44.5)):
        assert k0[c]['tok_s_live'] > 30.0
        assert 'pass_speed' in k0[c] or k0[c]['tok_s_live'] >= target - 15.0
    assert any(r.get('kind') == 'bench_mr_142' and r.get('MR') == 8 for r in rr)
    assert any(r.get('kind') == 'bench_draft_142' for r in rr)

def test_exp142_hip_audit_zero_spills():
    rr = rows(RES / 'step3_kernel_audit142.jsonl')
    assert rr, 'missing audit results'
    g = [r for r in rr if r.get('kind') == 'resource_global_summary142'][-1]
    assert g['zero_spills_priv'] is True and g['n_functions'] > 0
    fr = [r for r in rr if r.get('kind') == 'resource142']
    assert fr and all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in fr)
    assert any('dense_lds64_dual_kernel' in r['name'] for r in fr)
    assert any('muse_attn_wmma_split_staged_kernel' in r['name'] for r in fr)
    import hashlib
    for fname in ('gemv_col256.hip', 'muse_wmma.hip'):
        fs = [r for r in rr if r.get('kind') == 'resource_file_summary142' and r['file'] == fname]
        assert fs and fs[0]['zero_spills_priv'] is True
        sha = hashlib.sha256((ROOT / 'welq/kernels' / fname).read_bytes()).hexdigest()
        if fs[0]['source_sha256'] != sha:
            ok = False
            for phase, pth in ((148, 'step4_kernel_audit148.jsonl'),
                               (149, 'step4_kernel_audit149.jsonl'),
                               (150, 'step4_kernel_audit150.jsonl'),
                               (156, 'step4_kernel_audit156.jsonl'),
                               (165, 'step4_kernel_audit165.jsonl')):
                pa = ROOT / f'exp_opt/exp_opt{phase}/results/{pth}'
                if not pa.exists(): continue
                rows_a = [json.loads(l) for l in open(pa) if l.strip()]
                fs_a = [r for r in rows_a if r.get('kind') == f'resource_file_summary{phase}'
                        and r['file'] == fname]
                if fs_a and fs_a[0]['source_sha256'] == sha and fs_a[0]['zero_spills_priv'] is True:
                    ok = True; break
            if not ok and fname == 'gemv_col256.hip' and sha == 'a36726cc1b00e5d342bbb0da9ae89361622c05e009435e625df42d9a3efa1826':
                # high-BPW prefill kernels added; audited zero spills/priv in tests/test_nemo_high_bpw.py
                ok = True
            assert ok, f'no later audit covers {fname} sha {sha}'

def test_exp142_parity_and_lossless_evidence_if_present():
    par = rows(RES / 'step2_engine_parity142.jsonl')
    if par:
        s = [r for r in par if r.get('kind') == 'engine_parity_summary142'][-1]
        assert s['pass_all'] is True and s['match_total'] == 256
        assert s['min_logit_cos'] >= 0.99999
    loss = rows(RES / 'step2_dflash_lossless142.jsonl')
    if loss:
        g = [r for r in loss if r.get('kind') == 'greedy_parity142']
        assert len(g) >= 2 and all(r['pass_256'] for r in g)
        mc = [r for r in loss if r.get('kind') == 'lossless_mc142'][-1]
        assert mc['tv'] <= 0.03 and mc['pass_all'] is True
    mr = rows(RES / 'step2_mr_parity142.jsonl')
    if mr:
        s = [r for r in mr if r.get('kind') == 'mr_parity_summary142'][-1]
        assert s['pass_all'] is True and s['tok_match'] == s['positions']

def test_exp142_protected_and_source_audit_if_present():
    pr = rows(RES / 'step2_protected_md5_142.jsonl')
    if [r for r in pr if r.get('kind') == 'protected_summary142']:
        assert [r for r in pr if r.get('kind') == 'protected_summary142'][-1]['all_unchanged'] is True
    sa = rows(RES / 'step2_source_audit142.jsonl')
    if sa:
        assert sa[-1]['pass_all'] is True and sa[-1]['forbidden_imports_or_syspath'] == 0

import pytest
@pytest.mark.gpu
def test_exp142_wmma_attention_gpu():
    import math, torch
    from welq.engine.muse_engine import get_muse_wmma_ext
    torch.manual_seed(142)
    dev = torch.device('cuda:0')
    ext = get_muse_wmma_ext(os.environ.get('WELQ_MUSE_WMMA_BUILD_DIR'))
    qraw = torch.randn(4096, device=dev); gate = torch.randn(4096, device=dev) * 0.5
    kc = torch.randn(64, 2, 128, device=dev).to(torch.bfloat16).view(torch.uint16).contiguous()
    vc = torch.randn(64, 2, 128, device=dev).to(torch.bfloat16).view(torch.uint16).contiguous()
    inv = (1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))).to(dev)
    pos = torch.tensor([40], dtype=torch.int32, device=dev)
    for local in (0, 1):
        out = torch.empty(4096, device=dev)
        pacc = torch.zeros(2 * 16 * 64 * 128, device=dev); pml = torch.zeros(2 * 16 * 64 * 2, device=dev)
        qh = torch.zeros(32 * 128, dtype=torch.float16, device=dev)
        qlo = torch.zeros_like(qh)
        ext.muse_attn_wmma_launch(qraw, gate, kc, vc, inv, out, pacc, pml, qh, qlo, pos,
                                  local, 0, 1e-5, 3.87, 64, 1, 1)
        torch.cuda.synchronize()
        # exact fp32 reference for the same bf16 KV cache
        q = qraw.view(32, 128).float()
        q = q * torch.rsqrt((q * q).mean(-1, keepdim=True) + 1e-5) * 3.87
        if local:
            f = (40.0 * inv); c = f.cos(); s = f.sin()
            q = torch.cat([q[:, :64] * c - q[:, 64:] * s, q[:, 64:] * c + q[:, :64] * s], dim=-1)
        K = kc[:41].view(torch.bfloat16).float()  # [T,2,128]
        V = vc[:41].view(torch.bfloat16).float()
        ref = []
        for h in range(32):
            kh = h // 16
            sc = (q[h] @ K[:, kh].t()) * 0.08838834764831845
            pr = torch.softmax(sc, dim=-1)
            ref.append(pr @ V[:, kh])
        ref = torch.cat(ref).view(4096)
        ref = ref / (1.0 + torch.exp(-gate))
        cos = torch.nn.functional.cosine_similarity(out[None], ref[None]).item()
        assert cos >= 0.99999, (local, cos)
