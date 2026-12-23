"""exp137 checks: source purity, offload policy, DSpark selection, audit results,
lossless evidence, and GPU kernel parity for DFlash-2 attention / QK-RoPE / batched QSA."""
import ast
import hashlib
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'
RES = ROOT / FORBIDDEN / (FORBIDDEN + '137') / 'results'


def test_exp137_source_purity_and_allocator_guard():
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            txt = p.read_text()
            tree = ast.parse(txt)
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mods = [n.module]
                for m in mods:
                    assert FORBIDDEN not in m, (p, m)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                    if (isinstance(n.func.value, ast.Name) and n.func.value.id == 'sys'
                            and n.func.attr == 'path'):
                        assert not (p.parent.name in ('tests', 'engine') or p.name == 'server.py'), (p, n.lineno)
    for p in sorted((ROOT / FORBIDDEN / (FORBIDDEN + '137') / 'scripts').glob('*.py')):
        if p.name == 'step0_disk137.py':
            continue
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt, p
        assert "PYTORCH_CUDA_ALLOC_CONF=''" in txt or "PYTORCH_CUDA_ALLOC_CONF'] = ''" in txt, p


def test_exp137_kernel_audit_zero_spills():
    p = RES / 'step2_kernel_audit137.jsonl'
    if not p.exists():
        pytest.skip('exp137 kernel audit not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource137']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary137'][-1]
    assert summary['zero_spills_priv'] is True
    assert len(entries) == summary['n_functions'] and summary['n_functions'] > 0
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)
    src = (ROOT / 'welq/kernels/qwen4_decode.hip').read_bytes()
    sha = hashlib.sha256(src).hexdigest()
    fs = [r for r in rows if r.get('kind') == 'resource_file_summary137' and r['file'] == 'qwen4_decode.hip'][0]
    if fs['source_sha256'] != sha:
        # later phases (exp143 offload kernels, exp145 QSA indexer/tail kernels) extend
        # qwen4_decode.hip; accept any later kernel resource audit covering this source
        # with 0 private / 0 spills.
        ok = False
        for phase, pth in ((143, 'step3_kernel_audit143.jsonl'),
                           (145, 'step7_kernel_audit145.jsonl'),
                           (147, 'step5_kernel_audit147.jsonl'),
                           (149, 'step4_kernel_audit149.jsonl')):
            pa = ROOT / f'exp_opt/exp_opt{phase}/results/{pth}'
            if not pa.exists():
                continue
            rows_a = [json.loads(l) for l in open(pa) if l.strip()]
            fs_a = [r for r in rows_a if r.get('kind') == f'resource_file_summary{phase}'
                    and r['file'] == 'qwen4_decode.hip']
            if fs_a and fs_a[0]['source_sha256'] == sha and fs_a[0]['zero_spills_priv'] is True:
                ok = True
                break
        assert ok, f'no later audit covers qwen4_decode.hip sha {sha}'


def test_exp137_offload_policy_and_source_contract():
    from welq.engine.qwen4_engine import choose_engram_mode, _mem_available_bytes
    G = 2 ** 30
    assert choose_engram_mode(10 * G, 20 * G, 'auto') == 'ram'
    assert choose_engram_mode(10 * G, 13 * G, 'auto') == 'nvme'
    assert choose_engram_mode(10 * G, 14 * G + 1, 'auto') == 'ram'
    assert choose_engram_mode(1 * G, 100 * G, 'ram') == 'ram'
    assert choose_engram_mode(1 * G, 100 * G, 'nvme') == 'nvme'
    assert _mem_available_bytes() > 0
    src = (ROOT / 'welq/engine/qwen4_engine.py').read_text()
    for token in ('POSIX_FADV_RANDOM', 'preadv', 'gather_engram_batch_host', 'engram_offload'):
        assert token in src, token


def test_exp137_dspark_select_k_rules():
    from welq.engine.qwen4_dflash_spec import Qwen4DFlashSession
    d = object.__new__(Qwen4DFlashSession)
    d.max_draft = 7; d.dspark_thresh = None
    assert Qwen4DFlashSession._select_k(d, [0.01] * 7) == 7
    d.dspark_thresh = 0.3
    # products: .9, .72, .504, .2528 -> stop at K=3
    confs = [0.9, 0.8, 0.7, 0.5016, 0.9, 0.9, 0.9]
    assert Qwen4DFlashSession._select_k(d, confs) == 3
    assert Qwen4DFlashSession._select_k(d, [0.1] * 7) == 1
    d.dspark_thresh = 0.0
    assert Qwen4DFlashSession._select_k(d, confs) == 7


def test_exp137_lossless_evidence_if_present():
    p = RES / 'step1_lossless137.jsonl'
    if not p.exists():
        pytest.skip('exp137 lossless results not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    g = [r for r in rows if r.get('kind') == 'greedy_parity137']
    if not g:
        pytest.skip('exp137 greedy results not yet generated')
    assert len(g) == 6
    assert all(r['pass_384'] and r['match_tokens'] == 384 and r['total_tokens'] == 384 for r in g)
    assert {r['ckpt'] for r in g} == {'v127', 'v128'}
    assert {r['mode'] for r in g} == {'dflash2_fixed_m8', 'dflash2_dspark', 'dmtp_fixed_m8'}
    mc = [r for r in rows if r.get('kind') == 'lossless_mc137']
    if mc:
        assert len(mc) == 4
        for r in mc:
            assert r['N'] == 2000 and r['fallbacks'] == 0
            assert r['tv'] <= 0.03 and r['top5_prob_err_max'] <= 0.015 and r['pass_all']


@pytest.mark.gpu
def test_dflash_qknorm_rope_kernel_gpu():
    import torch
    from welq.engine.qwen4_engine import get_decode_ext
    ext = get_decode_ext(); dev = 'cuda'
    torch.manual_seed(137)
    B = 8
    qkv = torch.randn((B, 2560), device=dev, dtype=torch.float32)
    qn = torch.randn((128,), device=dev) * 0.1 + 1.0
    kn = torch.randn((128,), device=dev) * 0.1 + 1.0
    rates = (1e7 ** (-torch.arange(64, device=dev, dtype=torch.float32) / 64.0)).contiguous()
    places = torch.arange(B, device=dev, dtype=torch.float32) + 17.0
    q = torch.empty((B, 16, 128), device=dev); k = torch.empty((B, 2, 128), device=dev)
    v = torch.empty((B, 2, 128), device=dev)
    ext.dflash_qknorm_rope(qkv, qn, kn, rates, places, q, k, v, 2560, 1e-6)
    torch.cuda.synchronize()
    def rms(x, w):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w
    def rope(x, pos):
        half = 64; a = x[..., :half]; b = x[..., half:]
        ang = pos[:, None, None] * rates[None, None, :]
        c, s = ang.cos(), ang.sin()
        return torch.cat((a * c - b * s, a * s + b * c), dim=-1)
    qr = rms(qkv[:, :2048].reshape(B, 16, 128), qn)
    qr = rope(qr, places)
    kr = rms(qkv[:, 2048:2304].reshape(B, 2, 128), kn)
    kr = rope(kr, places)
    vr = qkv[:, 2304:2560].reshape(B, 2, 128)
    assert torch.allclose(q, qr, atol=2e-5, rtol=2e-5)
    assert torch.allclose(k, kr, atol=2e-5, rtol=2e-5)
    assert torch.equal(v, vr)


@pytest.mark.gpu
def test_dflash_attention_kernel_gpu():
    import torch
    from welq.engine.qwen4_engine import get_decode_ext
    ext = get_decode_ext(); dev = 'cuda'
    torch.manual_seed(138)
    B, H, KV, HD, W = 8, 16, 2, 128, 2048
    q = torch.randn((B, H, HD), device=dev) * 0.1
    kn = torch.randn((B, KV, HD), device=dev) * 0.1
    vn = torch.randn((B, KV, HD), device=dev) * 0.1
    kc = (torch.randn((KV, W, HD), device=dev) * 0.1).to(torch.bfloat16)
    vc = (torch.randn((KV, W, HD), device=dev) * 0.1).to(torch.bfloat16)
    valid = 37
    ctxv = torch.tensor([valid], dtype=torch.int32, device=dev)
    out = torch.empty((B, H * HD), device=dev)
    pacc = torch.empty((KV, 32, 64, HD), device=dev)
    pm = torch.empty((KV, 32, 64), device=dev); pl = torch.empty_like(pm)
    ext.dflash_attn(q, kn, vn, kc, vc, ctxv, pacc, pm, pl, out, W)
    torch.cuda.synchronize()
    scale = HD ** -0.5
    out_ref = torch.zeros_like(out)
    for t in range(B):
        for h in range(H):
            kh = h // 8; sh = h % 8
            far = (q[t, h] @ kc[kh, :valid].float().T) * scale
            near = (q[t, h] @ kn[:t + 1, kh].T) * scale
            w = torch.softmax(torch.cat((far, near), dim=-1), dim=-1)
            o = w[:valid] @ vc[kh, :valid].float() + w[valid:] @ vn[:t + 1, kh]
            out_ref[t, h * HD:(h + 1) * HD] = o
    cos = torch.nn.functional.cosine_similarity(out.flatten(), out_ref.flatten(), 0).item()
    max_abs = (out - out_ref).abs().max().item()
    assert cos >= 0.99999, cos
    assert max_abs <= 2e-4, max_abs


@pytest.mark.gpu
def test_qsa_batched_pass1_pass2_matches_per_token_gpu():
    import torch
    from welq.engine.qwen4_engine import get_decode_ext
    ext = get_decode_ext(); dev = 'cuda'
    torch.manual_seed(139)
    M = 4
    qbuf = torch.randn((M, 4096), device=dev) * 0.2
    sel = torch.zeros((M, 2051), dtype=torch.int32, device=dev)
    pos = torch.tensor([5, 6, 7, 8], dtype=torch.int32, device=dev)
    W = 32
    kc = (torch.randn((W, 2, 256), device=dev) * 0.2).to(torch.bfloat16)
    vc = (torch.randn((W, 2, 256), device=dev) * 0.2).to(torch.bfloat16)
    ks = torch.zeros((W, 2), dtype=torch.float16, device=dev)
    vs = torch.zeros((W, 2), dtype=torch.float16, device=dev)
    pacc_m = torch.empty((M, 512, 256), device=dev)
    pm_m = torch.empty((M, 512), device=dev); pl_m = torch.empty_like(pm_m)
    ext.qsa_attn_pass1_m(qbuf, kc, vc, ks, vs, sel, pos, pacc_m, pm_m, pl_m, 1, M)
    attn_m = torch.empty((M, 4096), device=dev)
    ext.qsa_attn_pass2_slots(pacc_m, pm_m, pl_m, attn_m, M)
    torch.cuda.synchronize()
    pacc = torch.empty((512, 256), device=dev)
    pm = torch.empty((512,), device=dev); pl = torch.empty_like(pm)
    ref = torch.empty((M, 4096), device=dev)
    for t in range(M):
        ext.qsa_attn_pass1(qbuf[t], kc, vc, ks, vs, sel[t], pos[t:t + 1], pacc, pm, pl, 1)
        ext.qsa_attn_pass2(pacc, pm, pl, ref[t])
    torch.cuda.synchronize()
    assert torch.allclose(attn_m, ref, atol=1e-5, rtol=1e-5), float((attn_m - ref).abs().max())
