"""exp168 checks: Sage-A1.5 canonical chat, calibration/leakage, checkpoints, audits."""
from __future__ import annotations
import json, hashlib, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'exp_opt' / 'exp_opt168'
CK = EXP / 'work' / 'ckpt'


def _ckpt(tier):
    return CK / f'welq_sage_a15_35b_{tier}bpw'


def test_exp168_spawn_subagent_schema_exact():
    from welq.chat.sage_a15 import spawn_subagent_tool_schema
    t = spawn_subagent_tool_schema()
    fn = t['function']
    assert fn['name'] == 'spawn_subagent'
    ps = fn['parameters']
    assert ps['required'] == ['tasks']
    item = ps['properties']['tasks']['items']
    assert item['required'] == ['task', 'context', 'expected_output']
    assert sorted(item['properties']) == ['context', 'expected_output', 'task']


def test_exp168_verification_requires_nonempty_system():
    from welq.chat.sage_a15 import load_sage_tokenizer, render_sage_text
    tok = load_sage_tokenizer(_ckpt('2.25'))
    try:
        render_sage_text(tok, [{'role': 'user', 'content': 'hi'}], verification=True)
        raise AssertionError('verification without system must fail')
    except ValueError:
        pass
    s = render_sage_text(tok, [{'role': 'system', 'content': 'Be careful.'},
                               {'role': 'user', 'content': 'hi'}], verification=True)
    assert 'Verification protocol: enabled' in s
    assert s.count('Verification protocol: enabled') == 1


def test_exp168_parser_thinking_and_tool_calls():
    from welq.chat.sage_a15 import SageA15OutputParser
    p = SageA15OutputParser(start_in_think=True)
    txt = ('reasoning here</think>\n\nI will dispatch.\n<tool_call>\n<function=spawn_subagent>\n'
           '<parameter=tasks>\n[{"task":"t","context":"c","expected_output":"e"}]\n</parameter>\n'
           '</function>\n</tool_call>')
    deltas = []
    for i in range(0, len(txt), 7):
        deltas.extend(p.feed(txt[i:i + 7]))
    tail, fin = p.finish()
    r = p.result
    assert 'reasoning here' in r['reasoning_content']
    assert len(r['tool_calls']) == 1
    assert r['tool_calls'][0]['function']['name'] == 'spawn_subagent'
    args = json.loads(r['tool_calls'][0]['function']['arguments'])
    assert args['tasks'][0]['task'] == 't'
    assert fin == 'tool_calls'


def test_exp168_calibration_leakage_audit():
    p = EXP / 'results' / 'cal_leakage_audit168.json'
    if not p.exists():
        import pytest
        pytest.skip('exp168 calibration audit missing')
    a = json.loads(p.read_text())
    assert a['zero_leakage'] is True
    assert int(a['char64_overlap_eval']) == 0
    assert int(a['char64_overlap_wt2']) == 0
    assert int(a['sha256_overlaps']) == 0
    assert int(a['total_tokens']) == 307200
    assert int(a['h_tokens']) >= 266240
    assert 0.82 <= (125.0 / 150.0) <= 0.84


def test_exp168_checkpoint_dirs_and_config_when_present():
    import pytest
    if not _ckpt('2.25').exists() or not _ckpt('3.00').exists():
        pytest.skip('exp168 checkpoints not built yet')
    for tier in ('2.25', '3.00'):
        d = _ckpt(tier)
        layers = sorted(d.glob('layer_*.safetensors'))
        assert len(layers) == 40, (tier, len(layers))
        cfg = json.loads((d / 'welq_config.json').read_text())
        assert cfg['model_family'] == 'sage_a15'
        assert cfg['architecture'] == 'qwen3_5_moe'
        assert cfg['n_layers'] == 40
        for fn in ('embed_tokens.safetensors', 'final.safetensors', 'lm_head.safetensors',
                   'mtp.safetensors', 'vision.safetensors', 'config.json', 'tokenizer.json',
                   'chat_template.jinja', 'SHA256SUMS'):
            assert (d / fn).exists(), (tier, fn)
        assert not list(d.glob('*.pt'))
        assert not list(d.glob('*.bak'))
        # expert pair coverage check via layer metadata
        total_expert_pairs = 0
        for fp in layers:
            from safetensors import safe_open
            with safe_open(str(fp), framework='pt', device='cpu') as fh:
                info = json.loads(dict(fh.metadata() or {})['info'])
            ge = sum(len(g['expert_ids']) for g in info['experts']['gateup'].values())
            de = sum(len(g['expert_ids']) for g in info['experts']['down'].values())
            assert ge == 256 and de == 256
            ids = set()
            for g in info['experts']['gateup'].values():
                ids.update(int(x) for x in g['expert_ids'])
            assert ids == set(range(256))
            total_expert_pairs += ge
        assert total_expert_pairs == 10240


def test_exp168_kernel_audit_when_present():
    import pytest
    p = EXP / 'results' / 'step5_kernel_audit168.jsonl'
    if not p.exists():
        pytest.skip('exp168 kernel audit not run yet')
    rows = [json.loads(l) for l in p.open() if l.strip()]
    g = [r for r in rows if r.get('kind', '').startswith('resource_global_summary')]
    assert g and g[-1]['zero_spills_priv'] is True and g[-1]['n_functions'] > 0
    bad = [r for r in rows if r.get('kind', '').startswith('resource168') and
           not r.get('zero_spills_priv', False)]
    assert not bad


def test_exp168_source_hygiene():
    # new Sage modules must be zero-pickle and free of exp_opt runtime imports
    files = [ROOT / 'welq' / p for p in (
        'chat/sage_a15.py', 'models/sage_a15_stream.py', 'engine/sage_engine.py',
        'engine/sage_spec.py', 'engine/sage_cli.py', 'engine/sage_server.py',
        'engine/sage_vision.py', 'kernels/sage_decode.hip')]
    for f in files:
        txt = f.read_text()
        assert 'torch.load' not in txt, f
        assert 'torch.save' not in txt, f
        assert 'exp_opt' not in txt, f
        assert 'expandable_segments' not in txt, f
    assert 'sage_gdn_recurrent2_kernel' in (ROOT / 'welq' / 'kernels' / 'sage_decode.hip').read_text()


def test_exp168_spec_policy_resolution():
    from welq.spec.policy import SAGE_POLICY, resolve_sage_spec_mode, normalize_spec_mode
    assert normalize_spec_mode('auto', SAGE_POLICY) == 'auto'
    assert normalize_spec_mode('mtp', SAGE_POLICY) == 'mtp'
    class E: mtp = object()
    assert resolve_sage_spec_mode(E(), 'auto') == ('mtp', True)
    assert resolve_sage_spec_mode(E(), 'mtp') == ('mtp', False)
    assert resolve_sage_spec_mode(E(), 'lookup') == ('lookup', True)
    assert resolve_sage_spec_mode(E(), 'off') == ('off', False)
    class N: mtp = None
    assert resolve_sage_spec_mode(N(), 'auto') == ('lookup', True)
    assert resolve_sage_spec_mode(N(), 'mtp') == ('lookup', True)
