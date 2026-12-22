"""exp145 checks: packed DSpine2 artifact, tiered KV constants/host decode, source purity, evidence."""
import ast
import hashlib
import json
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORB = 'exp' + '_opt'
EXP = ROOT / FORB / (FORB + '145')
RES = EXP / 'results'
PACKED = EXP / 'work' / 'welq_dspine2_draft_v145'
LIMIT_GIB = 0.45


def _rows(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def test_exp145_pack_artifact_constraints():
    meta = json.loads((PACKED / 'dspine2_packed_meta.json').read_text())
    st = PACKED / 'dspine2_packed.safetensors'
    assert st.exists() and st.stat().st_size <= int(LIMIT_GIB * 2**30)
    assert meta['artifact_bytes'] <= int(LIMIT_GIB * 2**30)
    assert meta['bit_error_max'] == 0.0
    cfg = meta['config']['dspine2_config']
    assert cfg['block_size'] == 8 and cfg['k_sel'] == 2048 and cfg['w_loc'] == 512
    rows = _rows(RES / 'step1_pack.jsonl')
    if rows:
        r = rows[-1]
        assert r['kind'] == 'step1_pack' and r['pass_all'] if 'pass_all' in r else r['within_limit']
        assert r['packed_bpw'] == 4.0 and r['bit_error_max'] == 0.0
        assert r['artifact_bytes'] <= int(LIMIT_GIB * 2**30)
        assert r['file_sha256'] == hashlib.sha256(st.read_bytes()).hexdigest()


def test_exp145_source_purity_and_no_forbidden_exp_imports():
    for base in (ROOT / 'welq', ROOT / 'tests'):
        for p in sorted(base.rglob('*.py')):
            tree = ast.parse(p.read_text())
            for n in ast.walk(tree):
                mods = []
                if isinstance(n, ast.Import):
                    mods = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.module:
                    mods = [n.module]
                for m in mods:
                    assert FORB not in m, (p, m)
                if isinstance(n, ast.Attribute) and n.attr == 'path':
                    if isinstance(n.value, ast.Name) and n.value.id == 'sys':
                        raise AssertionError(f'sys.path patch in {p}:{getattr(n, "lineno", "?")}')
    xseg = 'expandable' + '_segments'
    for ext in ('*.py',):
        for p in sorted((ROOT / 'welq').rglob(ext)):
            assert xseg not in p.read_text(), p
    for p in sorted((EXP / 'scripts').glob('*.py')):
        assert xseg not in p.read_text(), p
    # touched HIP sources exist and are non-empty
    for name in ('tiered_kv.hip', 'qwen4_decode.hip'):
        assert (ROOT / 'welq/kernels' / name).stat().st_size > 1000


def test_exp145_tiered_stage_and_dspark_units():
    # staging buffer bound: <=12 MiB for 8 query rows x 2051 sparse int4 rows
    rows = 8 * 2051
    nbytes = rows * (256 + 256 + 32 + 32)
    assert nbytes <= 12 * 1024 * 1024
    # DSpark cumulative-confidence truncation semantics (M in 2..8)
    from welq.engine.qwen4_dspine2_spec import Qwen4DSpine2Session
    s = Qwen4DSpine2Session.__new__(Qwen4DSpine2Session)
    s.dspark_thresh = 0.3; s.max_draft = 7
    assert s._select_k([0.9] * 7) == 7
    assert s._select_k([0.2] * 7) == 1
    assert s._select_k([0.8, 0.8, 0.1, 0.9, 0.9, 0.9, 0.9]) == 2
    s.dspark_thresh = None
    assert s._select_k([0.01] * 7) == 7
    # host-tiered int4 row decode path (CPU tensors): exact signed nibble + scales
    import torch
    from welq.engine.qwen4_dspine2_spec import DSpine2TargetAdapter
    a = DSpine2TargetAdapter.__new__(DSpine2TargetAdapter)
    a.kv_mode = 3
    n = 2
    kc = torch.zeros((8, 2, 128), dtype=torch.uint8)
    vc = torch.zeros((8, 2, 128), dtype=torch.uint8)
    ks = torch.ones((8, 2, 8), dtype=torch.float16)
    vs = torch.ones((8, 2, 8), dtype=torch.float16)
    # nibble values: low=1, high=0xF (-1) packed in byte 0xF1 -> [1, -1] for dims 0,1
    kc[3, 0, 0] = 0xF1; kc[3, 1, 1] = 0xF1
    vc[3, 0, 2] = 0xF1
    lay = dict(kcache=kc, vcache=vc, kscale=ks, vscale=vs)
    k, v = a._decode_cache_rows(lay, torch.tensor([3], dtype=torch.int32))
    assert k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
    assert k.shape == (1, 2, 256) and v.shape == (1, 2, 256)
    assert float(k[0, 0, 0]) == 1.0 and float(k[0, 0, 1]) == -1.0
    assert float(k[0, 1, 2]) == 1.0 and float(k[0, 1, 3]) == -1.0
    assert float(v[0, 0, 4]) == 1.0 and float(v[0, 0, 5]) == -1.0


def test_exp145_evidence_step1_step2():
    p = _rows(RES / 'step1_parity.jsonl')
    assert p, 'step1_parity missing'
    impl = [r for r in p if r.get('pass_all')]
    assert impl and impl[-1]['exact_7tok_rows'] == 16 and impl[-1]['steps'] == 16
    assert impl[-1]['logit_cos_min'] >= 0.999 and impl[-1]['logit_cos_mean'] >= 0.999
    # BF16-source quantization delta is recorded explicitly, never hidden
    assert any((not r.get('pass_all', False)) for r in p)
    g = [r for r in _rows(RES / 'step2_lossless145.jsonl') if r.get('kind') == 'lossless_greedy145']
    if g:
        for r in g:
            assert r['total_tokens'] == 384 and r['pass_384'], r
    mc = [r for r in _rows(RES / 'step2_lossless145.jsonl') if r.get('kind') == 'lossless_mc145']
    if mc:
        r = mc[-1]
        assert r['N'] == 2000 and r['temperature'] == 1.0 and r['top_p'] == 0.95
        assert r['tv'] <= 0.03 and r['top5_prob_err_max'] <= 0.015 and r['fallbacks'] == 0


def test_exp145_evidence_step3_step4_step5_server_audit():
    t = _rows(RES / 'step3_tiered_parity145.jsonl')
    if t:
        for r in t:
            assert r['pass_logits'] and r['pass_k0_tokens'], r
            if 'dspine_match_k0' in r:
                assert r['pass_dspine_tokens'], r
    md = _rows(RES / 'step4_bench_md145.jsonl')
    if md:
        cats = {'Code-Edit/Diff', 'Code Gen', 'Tools/JSON', 'Math/Reasoning', 'General Chat'}
        for mode in ('k0', 'mtp', 'dflash2', 'dspine2_fixed', 'dspine2_adaptive'):
            rows = [r for r in md if r.get('kind') == 'bench_md145' and r.get('mode') == mode]
            if rows:
                for c in cats:
                    assert len([r for r in rows if r['category'] == c]) >= 4, (mode, c)
                assert all(r['temperature'] == 1.0 and r['top_p'] == 0.95 for r in rows)
    ul = _rows(RES / 'step5_ultralong145.jsonl')
    if ul:
        assert all(r['peak_reserved_gib'] <= 15.8 for r in ul)
        assert all(r['niah_exact'] for r in ul)
    srv = _rows(RES / 'step6_server145.jsonl')
    if srv:
        r = srv[-1]
        assert r['pass_http'] and r['ready'] and r['warmed_ttft_ms'] <= 2000.0
    aud = _rows(RES / 'step7_kernel_audit145.jsonl')
    if aud:
        summ = [r for r in aud if r.get('kind') == 'resource_global_summary145'][-1]
        assert summ['zero_spills_priv'] and summ['n_functions'] > 0
        entries = [r for r in aud if r.get('kind') == 'resource145']
        assert len(entries) == summ['n_functions']
        assert all(r['priv'] == 0 and r['spillV'] == 0 and r['spillS'] == 0 for r in entries)
    prot = _rows(RES / 'step1_protected_md5_145.jsonl')
    if prot:
        assert [r for r in prot if r.get('kind') == 'protected_summary145'][-1]['all_unchanged']
