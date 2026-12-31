"""exp148 fast checks: MR16 engine support, WMMA MR attention kernels, profile/parity/audit results."""
from __future__ import annotations
import json, os
from pathlib import Path
import pytest, torch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'exp_opt' / 'exp_opt148' / 'results'


def rows(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def test_exp148_source_symbols_and_guardrails():
    eng = (ROOT / 'welq/engine/muse_engine.py').read_text()
    assert 'MRMAX = 16' in eng and 'mr_wmma_pacc' in eng
    assert ('muse_attn_wmma_mr_launch' in eng or 'muse_attn_wmma_mr_v2_launch' in eng)
    wmma = (ROOT / 'welq/kernels/muse_wmma.hip').read_text()
    for sym in ('muse_attn_wmma_qprep_mr_kernel', 'muse_attn_wmma_split_staged_mr_kernel',
                'muse_attn_wmma_combine_mr_kernel', 'muse_attn_wmma_mr_launch'):
        assert sym in wmma
    df = (ROOT / 'welq/engine/muse_dflash2.py').read_text()
    assert 'assert 1 <= self.max_draft <= 15' in df and 'capture_mr_graphs((2, 4, 8, 16)' in df
    for p in (ROOT / 'welq/engine/muse_engine.py', ROOT / 'welq/kernels/muse_wmma.hip',
              ROOT / 'welq/engine/muse_dflash2.py'):
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt
        assert ('exp' + '_opt') not in txt
    for p in sorted((ROOT / 'exp_opt/exp_opt148/scripts').glob('*.py')):
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt
        assert "PYTORCH_CUDA_ALLOC_CONF" in txt, p.name


def test_exp148_step0_profile_present():
    rr = rows('step0_profile148.jsonl')
    k0 = [r for r in rr if r.get('kind') == 'profile_k0_148']
    assert {r['ctx'] for r in k0} == {128, 2048, 8192}
    assert all(r['dense_ms'] > 0 and r['cats'] for r in k0)
    assert any(r.get('kind') == 'profile_mr8_148' for r in rr)
    dr = rows('step0_profile_draft148.jsonl')
    assert any(r.get('kind') in ('profile_draft_142', 'profile_draft_148') for r in dr)


def test_exp148_mr_parity_and_attn_if_present():
    rr = rows('step2_mr_parity148.jsonl')
    if not rr:
        return
    sums = [r for r in rr if r.get('kind') == 'mr_parity_summary148']
    assert {r['MR'] for r in sums} == {8, 16}
    assert all(r['pass_all'] and r['tok_match'] == r['positions'] for r in sums)
    assert all(r['min_cos'] >= 0.99999 for r in sums)
    att = [r for r in rr if r.get('kind') == 'mr_attn148']
    assert att and all(r['attn_total_ms'] > 0 for r in att)


def test_exp148_parity_lossless_audits_if_present():
    p = rows('step2_engine_parity148.jsonl')
    if p:
        s = [r for r in p if r.get('kind') == 'engine_parity_summary148'][-1]
        assert s['pass_all'] and s['match_total'] == 256 and s['min_logit_cos'] >= 0.99999
    l = rows('step2_dflash_lossless148.jsonl')
    if l:
        g = [r for r in l if r.get('kind') == 'greedy_parity148']
        assert {r['mode'] for r in g} == {'dflash2_fixed_m8', 'dflash2_fixed_m16',
                                          'dflash2_dspark_m8', 'dflash2_dspark_m16'}
        assert all(r['pass_256'] for r in g)
        mc = [r for r in l if r.get('kind') == 'lossless_mc148'][-1]
        assert mc['pass_all'] and mc['tv'] <= 0.03
    a = rows('step4_kernel_audit148.jsonl')
    if a:
        g = [r for r in a if r.get('kind') == 'resource_global_summary148'][-1]
        assert g['zero_spills_priv'] and g['n_functions'] > 0
        fr = [r for r in a if r.get('kind') == 'resource148']
        assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in fr)
    pr = rows('step4_protected_md5_148.jsonl')
    if pr:
        assert [r for r in pr if r.get('kind') == 'protected_summary148'][-1]['all_unchanged']
    sa = rows('step4_source_audit148.jsonl')
    if sa:
        assert sa[-1]['pass_all'] and sa[-1]['stream_creates'] <= 2


@pytest.mark.gpu
def test_exp148_gpu_mr16_wmma_launch():
    if os.environ.get('WELQ_RUN_GPU_TESTS') != '1':
        pytest.skip('set WELQ_RUN_GPU_TESTS=1 for GPU test')
    from welq.engine.muse_engine import get_muse_wmma_ext
    ext = get_muse_wmma_ext(os.environ.get('WELQ_MUSE_WMMA_BUILD_DIR'))
    dev = torch.device('cuda:0'); MR = 16
    q = torch.randn((16, 4096), device=dev)
    gate = torch.randn((16, 4096), device=dev) * 0.5
    kc = torch.zeros((64, 2, 128), dtype=torch.uint16, device=dev)
    vc = torch.zeros_like(kc)
    inv = (1.0 / (500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))).to(dev)
    out = torch.empty((16, 4096), device=dev)
    pacc = torch.zeros(16 * 32 * 64 * 128, device=dev)
    pml = torch.zeros(16 * 32 * 64 * 2, device=dev)
    qh = torch.zeros((16, 32, 128), dtype=torch.float16, device=dev)
    qlo = torch.zeros_like(qh)
    pos = torch.tensor([4], dtype=torch.int32, device=dev)
    ext.muse_attn_wmma_mr_launch(q, gate, kc, vc, inv, out, pacc, pml, qh, qlo, pos,
                                 0, 0, 1e-5, 3.87, 64, 1, 1, MR)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
