"""exp138 checks: multi-architecture registry, Muse byte ceilings, source purity,
kernel audit, DSpark selector, lossless/quality evidence, and GPU kernel parities."""
import ast
import hashlib
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'
EXP = ROOT / FORBIDDEN / (FORBIDDEN + '138')
RES = EXP / 'results'
CKPT = EXP / 'work' / 'welq_muse_glimmer_30b_2.5bpw'


def test_exp138_source_purity_and_allocator_guard():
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
    for p in sorted((EXP / 'scripts').glob('*.py')):
        txt = p.read_text()
        assert ('expandable_' + 'segments:True') not in txt, p
        assert "PYTORCH_CUDA_ALLOC_CONF=''" in txt or "PYTORCH_CUDA_ALLOC_CONF'] = ''" in txt, p


def test_exp138_registry_and_arch_spec():
    from welq.models.registry import detect_model_family, MODEL_FAMILIES
    assert MODEL_FAMILIES == ('qwen4_moe', 'muse_glimmer_dense', 'nemotron_h', 'sage_a15', 'qwen3_5_moe')
    assert detect_model_family(ROOT / FORBIDDEN / (FORBIDDEN + '127') / 'work' / 'welq_qwen4_35b_16gb_v127') == 'qwen4_moe'
    if (CKPT / 'welq_config.json').exists():
        assert detect_model_family(CKPT) == 'muse_glimmer_dense'
        cfg = json.load(open(CKPT / 'welq_config.json'))
        tc = cfg['text_config']
        assert tc['num_hidden_layers'] == 52 and tc['hidden_size'] == 6656
        assert tc['intermediate_size'] == 19968 and tc['num_attention_heads'] == 32
        assert tc['num_key_value_heads'] == 2 and tc['head_dim'] == 128
        assert tc['vocab_size'] == 202048 and tc['sliding_window'] == 2048
        assert tc['layer_types'].count('sliding_attention') == 39 and tc['layer_types'].count('full_attention') == 13
        assert tc['layer_rope_theta'].count(500000.0) == 39 and tc['layer_rope_theta'].count(0) == 13
        assert abs(tc['qk_scale_factor'] - 3.87) < 1e-9
        assert abs(tc['output_multiplier'] - 0.19611613513818404) < 1e-12
        assert tc['post_norm_eps'] == 1e-8 and tc['rms_norm_eps'] == 1e-5


def test_exp138_byte_ceilings_and_integrity_if_present():
    p = RES / 'step1_finalize138.jsonl'
    if not p.exists():
        pytest.skip('exp138 finalize results not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    s = [r for r in rows if r.get('kind') == 'finalize138'][-1]
    assert s['layers'] == 52 and s['matrices'] == 416 and s['bit_error_max'] == 0.0
    assert s['repack_equal_all'] is True and s['zero_sidecars'] is True
    assert s['text_layers_bytes'] <= s['text_layers_ceiling'] == 7_879_534_208
    assert s['text_layers_incl_final_bytes'] <= s['text_layers_incl_final_ceiling'] == 7_879_547_520
    assert s['lm_head_bytes'] <= s['lm_head_ceiling'] == 1_009_360_644
    assert s['embed_tokens_bytes'] <= s['embed_tokens_ceiling'] == 2_689_662_976
    assert s['pass_all']
    layers = [r for r in rows if r.get('kind') == 'reload_layer138']
    assert len(layers) == 52
    assert all(r['bit_error_max'] == 0.0 and r['repack_equal'] and r['n_matrices'] == 8 for r in layers)


def test_exp138_kernel_audit_zero_spills():
    p = RES / 'step2_kernel_audit138.jsonl'
    if not p.exists():
        pytest.skip('exp138 kernel audit not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource138']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary138'][-1]
    assert summary['zero_spills_priv'] is True and summary['n_functions'] > 0
    assert len(entries) == summary['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)
    fs = [r for r in rows if r.get('kind') == 'resource_file_summary138' and r['file'] == 'muse_decode.hip'][0]
    sha = hashlib.sha256((ROOT / 'welq/kernels/muse_decode.hip').read_bytes()).hexdigest()
    # exp138b (Phase 10B) extends the Muse kernels; exp138b owns the current-source audit hash.
    if not (ROOT / FORBIDDEN / (FORBIDDEN + '138b') / 'results' / 'step2_kernel_audit138b.jsonl').exists():
        assert fs['source_sha256'] == sha


def test_exp138_dspark_select_k():
    from welq.engine.muse_dflash2 import MuseDFlash2
    d = object.__new__(MuseDFlash2)
    assert d.select_k([0.1] * 15, None, max_k=7) == 7
    confs = [0.9, 0.8, 0.7, 0.5016, 0.9, 0.9, 0.9]
    assert d.select_k(confs, 0.3, max_k=7) == 3
    assert d.select_k([0.1] * 7, 0.3, max_k=7) == 1
    assert d.select_k(confs, 0.0, max_k=7) == 7


def test_exp138_lossless_and_quality_evidence_if_present():
    p = RES / 'step3_dflash_lossless138.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        g = [r for r in rows if r.get('kind') == 'greedy_parity138']
        if g:
            assert len(g) == 2 and all(r['match_tokens'] == 256 and r['pass_256'] for r in g)
        mc = [r for r in rows if r.get('kind') == 'lossless_mc138']
        if mc:
            r = mc[-1]
            assert r['N'] == 2000 and r['temperature'] == 1.0 and r['top_p'] == 0.95 and r['top_k'] == 64
            assert r['tv'] <= 0.03 and r['top5_prob_err_max'] <= 0.015 and r['pass_all']
    ap = RES / 'step2_pack_assistant138.jsonl'
    if ap.exists():
        r = [json.loads(l) for l in open(ap) if l.strip()][-1]
        assert r['file_pass'] and r['file_bytes'] <= int(1.85 * 2**30)
        assert r['bit_error_max'] == 0.0 and r['reload_pass']


@pytest.mark.gpu
def test_muse_decode_kernels_gpu():
    import torch
    from welq.engine.muse_engine import get_muse_ext
    ext = get_muse_ext(str(EXP / 'work/extbuild_muse138'))
    dev = 'cuda'
    torch.manual_seed(138)
    # RMSNorm centered / standard / weightless + Hadamard512
    N = 6656
    x = torch.randn(N, device=dev, dtype=torch.float32) * 0.1
    w = torch.randn(N, device=dev, dtype=torch.float32) * 0.05 + 1.0
    out = torch.empty_like(x)
    ext.muse_rmsnorm(x, w, out, N, 1e-5, 1)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean() + 1e-5) * (1.0 + w)
    assert torch.allclose(out, ref, atol=2e-5, rtol=2e-5)
    ext.muse_rmsnorm(x, w, out, N, 1e-5, 2)
    ref2 = x.float() * torch.rsqrt(x.float().pow(2).mean() + 1e-5)
    assert torch.allclose(out, ref2, atol=2e-5, rtol=2e-5)
    signs = torch.where(torch.rand(N, device=dev) > 0.5, 1.0, -1.0)
    xr = torch.empty_like(x)
    ext.muse_had512(x, signs, xr, N)
    # torch reference block512 normalized Hadamard
    h = torch.ones(1, 1, device=dev)
    while h.shape[1] < 512:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = (h / (512 ** 0.5)).to(dev)
    ref3 = torch.cat([h @ (x[i:i + 512] * signs[i:i + 512]) for i in range(0, N, 512)])
    assert torch.allclose(xr, ref3, atol=2e-5, rtol=2e-5)
    # SiLU mul
    g = torch.randn(19968, device=dev); u = torch.randn(19968, device=dev)
    act = torch.empty_like(g)
    ext.muse_silu_mul(g, u, act, 19968)
    assert torch.allclose(act, torch.nn.functional.silu(g) * u, atol=1e-6, rtol=1e-6)
    # INT6 lmhead kernel over synthetic rows (V=64, H=6656, MR=16)
    from welq.models.muse_glimmer import pack_int6_rows, unpack_int6_rows
    W = torch.randn(64, 6656, device=dev) * 0.01
    payload, scales, _, be = pack_int6_rows(W)
    assert be == 0.0
    xin = torch.randn(16, 6656, device=dev)
    lg = torch.empty((16, 64), dtype=torch.float32, device=dev)
    ext.muse_lmhead_int6(payload, scales, xin, lg, 64, 16)
    ref_lg = xin.float() @ unpack_int6_rows(payload.cpu(), scales.cpu()).t().to(dev)
    assert torch.allclose(lg, ref_lg, atol=1e-2, rtol=2e-2), (lg - ref_lg).abs().max()
