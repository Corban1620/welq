"""exp153 fast tests: INT8 DFlash pack + M>1 verify method surface."""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]

def test_dflash_int8_pack_invariants():
    d = ROOT / 'exp_opt/exp_opt153/work/welq_nemochonk_dflash2_int8'
    p = d / 'model_int8.safetensors'
    if not p.exists():
        import pytest; pytest.skip('dflash pack missing')
    assert p.stat().st_size <= int(0.98 * 2**30)
    cfg = json.loads((d / 'welq_dflash2_int8_config.json').read_text())
    assert cfg['source'] == 'TensorFold/NemoChonk-Nano-95B-A7B-DFlash2'
    c2 = json.loads((d / 'config.json').read_text())
    assert c2['dflash_config']['target_layer_ids'] == [0, 10, 19, 29, 39]
    from safetensors import safe_open
    with safe_open(str(p), framework='pt', device='cpu') as f:
        ks = list(f.keys())
        assert len(ks) > 80
        assert any(k.endswith('.q') for k in ks)

def test_multi_token_verify_method_surface():
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.nemotron_engine import NemotronEngine
    for cls in (NemoChonkEngine, NemotronEngine):
        for name in ('snapshot_recurrent', 'restore_recurrent', 'verify_tokens', 'rollback_verify'):
            assert hasattr(cls, name), (cls.__name__, name)
