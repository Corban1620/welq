"""exp139 checks: source purity, Nemotron registry/geometry, integrity/audit/parity evidence, GPU kernels."""
import ast
import hashlib
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'
EXP = ROOT / FORBIDDEN / (FORBIDDEN + '139')
RES = EXP / 'results'
CKPT = EXP / 'work' / 'welq_nemotron_cascade3_30b_3.0bpw'


def test_exp139_source_purity_and_script_guards():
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


def test_exp139_registry_geometry_and_allocation():
    from welq.models.registry import MODEL_FAMILIES, detect_model_family
    assert MODEL_FAMILIES == ('qwen4_moe', 'muse_glimmer_dense', 'nemotron_h', 'sage_a15', 'qwen3_5_moe')
    if (CKPT / 'welq_config.json').exists():
        assert detect_model_family(CKPT) == 'nemotron_h'
    p = RES / 'step1_alloc139.jsonl'
    if p.exists():
        r = json.loads(open(p).read().strip().splitlines()[-1])
        assert r['kind'] == 'allocation139'
        assert r['spine_int8'] is True and r['total_matrix_bytes'] <= r['matrix_budget_bytes']
        assert sum(r['expert_counts'].values()) == 23 * 128 * 2
        assert r['recipe']['tile'] == 'Col128 T=64' and r['recipe']['p2b16'] is True
        assert r['bucket_loss_max_over_min'] <= 1.02


def test_exp139_finalize_byte_ceilings_if_present():
    p = RES / 'step1_finalize139.jsonl'
    if not p.exists(): pytest.skip('exp139 finalize not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    s = [r for r in rows if r.get('kind') == 'finalize139'][-1]
    assert s['layers'] == 52 and s['matrices_welq'] == 5888 and s['bit_error_max'] == 0.0
    assert s['repack_equal_all'] is True and s['zero_sidecars'] is True
    assert s['text_layers_bytes'] <= s['text_layers_ceiling'] == 12_029_244_240
    assert s['embed_tokens_bytes'] <= s['embed_tokens_ceiling'] == 704_643_072
    assert s['lm_head_bytes'] <= s['lm_head_ceiling'] == 220_468_484
    assert s['total_tensor_bytes'] <= s['total_ceiling'] == 12_954_361_172
    assert s['pass_all']
    layers = [r for r in rows if r.get('kind') == 'reload_layer139']
    assert len(layers) == 52 and all(r['bit_error_max'] == 0.0 and r['repack_equal'] for r in layers)


def test_exp139_kernel_audit_zero_spills():
    p = RES / 'step3_kernel_audit139.jsonl'
    if not p.exists(): pytest.skip('exp139 kernel audit not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource139']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary139'][-1]
    assert summary['zero_spills_priv'] is True and summary['n_functions'] > 0
    assert len(entries) == summary['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)
    # exp140 evolved nemotron_decode.hip/viterbi_col256.hip; allow the newer exp140 audit hash
    p140 = ROOT / 'exp_opt' / 'exp_opt140' / 'results' / 'step3_kernel_audit140.jsonl'
    rows140 = [json.loads(l) for l in open(p140) if l.strip()] if p140.exists() else []
    for fname in ('nemotron_decode.hip', 'viterbi_col256.hip'):
        fs = [r for r in rows if r.get('kind') == 'resource_file_summary139' and r['file'] == fname][0]
        assert fs['zero_spills_priv'] is True
        sha = hashlib.sha256((ROOT / 'welq/kernels' / fname).read_bytes()).hexdigest()
        if fs['source_sha256'] != sha:
            fs140 = [r for r in rows140 if r.get('kind') == 'resource_file_summary140' and r['file'] == fname]
            ok = bool(fs140 and fs140[0]['zero_spills_priv'] is True and fs140[0]['source_sha256'] == sha)
            if not ok:
                p141 = ROOT / 'exp_opt' / 'exp_opt141' / 'results' / 'step3_kernel_audit141.jsonl'
                rows141 = [json.loads(l) for l in open(p141) if l.strip()] if p141.exists() else []
                fs141 = [r for r in rows141 if r.get('kind') == 'resource_file_summary141' and r['file'] == fname]
                ok = bool(fs141 and fs141[0]['zero_spills_priv'] is True and fs141[0]['source_sha256'] == sha)
            assert ok


def test_exp139_engine_parity_and_bench_evidence_if_present():
    p = RES / 'step3_engine_parity139.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        per = [r for r in rows if r.get('kind') == 'engine_parity139']
        if per:
            assert len(per) == 2
            assert sum(r['greedy_match_reference'] for r in per) == 128
            assert all(r['step0_logit_cos'] >= 0.99999 and r['min_logit_cos'] >= 0.99999 for r in per)
            assert all(r['graph_vs_eager_max_abs_diff'] == 0.0 for r in per)
    p = RES / 'step3_niah139.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        s = [r for r in rows if r.get('kind') == 'niah_summary139']
        if s:
            assert s[-1]['pass_count'] == 3 and s[-1]['peak_vram_gib'] <= 14.5


@pytest.mark.gpu
def test_exp139_native_kernels_gpu():
    import torch
    from welq.kernels.nemotron_decode import get_nemotron_ext
    ext = get_nemotron_ext()
    dev = 'cuda:0'; torch.manual_seed(0)
    M, N = 64, 256
    q = torch.randint(-127, 128, (M, N), dtype=torch.int8, device=dev)
    sc = torch.rand(M, device=dev).half()
    x = torch.randn(N, device=dev)
    y = torch.zeros(M, device=dev)
    ext.int8_gemv(q, sc.view(torch.uint16), x, y, M, N, 0)
    torch.cuda.synchronize()
    ref = (q.float() * sc.float()[:, None]) @ x
    assert torch.allclose(y, ref, atol=1e-3, rtol=1e-5)
    # attention kernel parity
    qa = torch.randn(4096, device=dev); k = torch.randn(256, device=dev); v = torch.randn(256, device=dev)
    kc = torch.zeros(2, 64, 128, device=dev); vc = torch.zeros_like(kc)
    for t in range(8):
        ext.kv_append(k, v, kc, vc, torch.tensor([t], dtype=torch.int32, device=dev), 64)
    out = torch.zeros(4096, device=dev)
    part = torch.zeros(32 * 32 * 128, device=dev); pm = torch.zeros(32 * 32, device=dev); pl = torch.zeros(32 * 32, device=dev)
    ext.attention(qa, kc, vc, out, part, pm, pl, torch.tensor([7], dtype=torch.int32, device=dev), 64)
    torch.cuda.synchronize()
    qh = qa.view(32, 128)
    refs = []
    for h in range(32):
        kv = h // 16
        K = kc[kv, :8]; Vv = vc[kv, :8]
        refs.append(torch.softmax((K @ qh[h]) * (128 ** -0.5), 0) @ Vv)
    assert torch.allclose(out, torch.cat(refs), atol=1e-5, rtol=1e-5)
