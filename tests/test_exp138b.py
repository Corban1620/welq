"""exp138b checks: source purity, fast prefill unit, audit/spills, parity/lossless evidence, GPU kernel parities."""
import ast
import hashlib
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = 'exp' + '_opt'
EXP = ROOT / FORBIDDEN / (FORBIDDEN + '138b')
RES = EXP / 'results'
CKPT = ROOT / FORBIDDEN / (FORBIDDEN + '138') / 'work' / 'welq_muse_glimmer_30b_2.5bpw'


def test_exp138b_source_purity_and_allocator_guard():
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


def test_exp138b_prefill_unit_evidence():
    p = RES / 'step2_prefill_unit138b.jsonl'
    if not p.exists(): pytest.skip('prefill unit not yet run')
    r = json.loads(open(p).read().strip().splitlines()[-1])
    assert r['kind'] == 'prefill_unit138b' and r['pass_all']
    assert r['fast_vs_seq_logit_cos'] >= 0.9999 and r['next8_match'] >= 6 and r['taps_finite']


def test_exp138b_kernel_audit_zero_spills():
    p = RES / 'step2_kernel_audit138b.jsonl'
    if not p.exists(): pytest.skip('exp138b kernel audit not yet generated')
    rows = [json.loads(l) for l in open(p) if l.strip()]
    entries = [r for r in rows if r.get('kind') == 'resource138b']
    summary = [r for r in rows if r.get('kind') == 'resource_global_summary138b'][-1]
    assert summary['zero_spills_priv'] is True and summary['n_functions'] > 0
    assert len(entries) == summary['n_functions']
    assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)
    for fname in ('muse_decode.hip', 'muse_mr.hip', 'gemv_col256.hip'):
        fs = [r for r in rows if r.get('kind') == 'resource_file_summary138b' and r['file'] == fname][0]
        assert fs['zero_spills_priv'] is True
        if fname == 'gemv_col256.hip':
            # shared kernel extended by exp142 (audited separately in exp142)
            continue
        sha = hashlib.sha256((ROOT / 'welq/kernels' / fname).read_bytes()).hexdigest()
        if fs['source_sha256'] != sha:
            ok = False
            p150 = ROOT / 'exp_opt' / 'exp_opt150' / 'results' / 'step4_kernel_audit150.jsonl'
            if p150.exists():
                rr150 = [json.loads(l) for l in open(p150) if l.strip()]
                f150 = [r for r in rr150 if r.get('kind') == 'resource_file_summary150'
                        and r['file'] == fname]
                if f150 and f150[0]['source_sha256'] == sha and f150[0]['zero_spills_priv'] is True:
                    ok = True
            assert ok, f'no later audit covers {fname} sha {sha}'


def test_exp138b_parity_lossless_evidence_if_present():
    p = RES / 'step2_engine_parity138b.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        per = [r for r in rows if r.get('kind') == 'engine_parity138b']
        if per:
            assert len(per) == 2
            assert sum(r['greedy_match_engine'] for r in per) == 256
            assert all(r['step0_logit_cos'] >= 0.99999 and r['min_logit_cos'] >= 0.99999 for r in per)
    p = RES / 'step2_mr_parity138b.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        if rows:
            assert rows[-1]['kind'] == 'mr_parity_summary138b' and rows[-1]['pass_all']
    p = RES / 'step2_dflash_lossless138b.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        g = [r for r in rows if r.get('kind') == 'greedy_parity138b']
        if g:
            assert len(g) == 2 and all(r['match_tokens'] == 256 and r['pass_256'] for r in g)
        mc = [r for r in rows if r.get('kind') == 'lossless_mc138b']
        if mc:
            r = mc[-1]
            assert r['N'] == 2000 and r['temperature'] == 1.0 and r['top_p'] == 0.95 and r['top_k'] == 64
            assert r['tv'] <= 0.03 and r['top5_prob_err_max'] <= 0.015 and r['pass_all']


def test_exp138b_bench_and_server_evidence_if_present():
    p = RES / 'step2_bench138b.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in open(p) if l.strip()]
        pf = [r for r in rows if r.get('kind') == 'speed_prefill_138b']
        if pf:
            assert all(r['tok_s'] >= 1000.0 for r in pf)
        df = [r for r in rows if r.get('kind') == 'speed_dflash_agg_138b']
        if df:
            assert all(r['peak_reserved_gib'] <= 14.5 for r in df)
    p = RES / 'step2_server138b.jsonl'
    if p.exists():
        r = [json.loads(l) for l in open(p) if l.strip()][-1]
        assert r['pass_health'] and r['pass_sse'] and r['pass_warmed_ttft']


@pytest.mark.gpu
def test_muse_optimized_kernels_gpu():
    import torch
    from welq.engine.muse_engine import MuseEngine
    from welq.models.muse_glimmer import pack_int6_rows, unpack_int6_rows
    exp138 = ROOT / FORBIDDEN / (FORBIDDEN + '138') / 'work'
    eng = MuseEngine(str(CKPT), max_ctx=256, kv_dtype='bf16', verbose=False,
                     build_dir=str(exp138 / 'extbuild_muse138'),
                     gemv_build_root=str(exp138 / 'extbuild_gemv138'),
                     embed_host=True, mr_build_dir=str(exp138 / 'extbuild_muse_mr138'))
    dev = eng.dev; ext = eng.ext
    torch.manual_seed(138)
    # fused norm/had and silu/had parity
    H = eng.H; x = torch.randn(H, device=dev); w = torch.randn(H, device=dev) * 0.1
    signs = eng.signs[H]; o1 = torch.empty_like(x); o2 = torch.empty_like(x)
    ext.muse_rmsnorm(x, w, o1, H, 1e-5, 1); ext.muse_had512(o1, signs, o1, H)
    ext.muse_norm_had512(x, w, signs, o2, H, 1e-5)
    assert torch.allclose(o1, o2, atol=1e-5, rtol=1e-5)
    # lmhead v2 MR1 and dot2 MR16 vs exact reference
    V = 64; W = torch.randn(V, 6656, device=dev) * 0.01
    payload, scales, _, be = pack_int6_rows(W); assert be == 0.0
    xin = torch.randn(16, 6656, device=dev)
    lg = torch.empty((16, V), dtype=torch.float32, device=dev)
    ext.muse_lmhead_int6_v2(payload, scales, xin, lg, V, 1)
    ref = xin[:1].float() @ unpack_int6_rows(payload.cpu(), scales.cpu()).t().to(dev)
    assert torch.allclose(lg[0], ref[0], atol=2e-2, rtol=3e-2), (lg[0] - ref[0]).abs().max()
    xh2 = torch.empty((16 * (6656 // 2),), dtype=torch.int32, device=dev)
    lg16 = torch.empty((16, V), dtype=torch.float32, device=dev)
    ext.muse_lmhead_prep_xh2(xin, xh2, 16, 6656)
    ext.muse_lmhead_dot2_mr16(payload, scales, xh2, lg16, V)
    ref16 = xin.float() @ unpack_int6_rows(payload.cpu(), scales.cpu()).t().to(dev)
    cos16 = torch.nn.functional.cosine_similarity(lg16.flatten()[None], ref16.flatten()[None]).item()
    assert cos16 >= 0.9995, cos16
    # split-KV attention vs legacy decode attention
    lay = eng.layers[0]
    lay['kc'].view(torch.bfloat16).normal_(0, 1); lay['vc'].view(torch.bfloat16).normal_(0, 1)
    pos = torch.tensor([200], dtype=torch.int32, device=dev)
    q = torch.randn(4096, device=dev); gate = torch.randn(4096, device=dev)
    out_o = torch.empty(4096, device=dev); out_n = torch.empty(4096, device=dev)
    ext.muse_attn_decode(q, gate, lay['kc'], lay['vc'], lay['ks'], lay['vs'], eng.inv_freq, out_o,
                         pos, 1, 0, 1e-5, 3.87)
    ext.muse_attn_split(q, gate, lay['kc'], lay['vc'], lay['ks'], lay['vs'], eng.inv_freq, out_n,
                        eng.attn_pacc, eng.attn_pml, pos, 1, 0, 1e-5, 3.87)
    torch.cuda.synchronize()
    cos = torch.nn.functional.cosine_similarity(out_o[None], out_n[None]).item()
    assert cos >= 0.99999 and float((out_o - out_n).abs().max()) <= 2e-4
