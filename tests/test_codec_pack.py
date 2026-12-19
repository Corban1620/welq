import numpy as np
import torch

from welq.codebooks.col256 import make_emit
from welq.quant.moe_quant import deterministic_signs
from welq.engine.spec_sampling import filter_probs_logits, sample_next_token
from welq.server import validate_json_response


def test_col256_emit_deterministic_shapes():
    e7, lut7 = make_emit(4, 10, 128)
    e10, lut10 = make_emit(8, 8, 1024)
    assert e7.shape == (16384, 2) and lut7.shape == (128,)
    assert e10.shape == (65536, 2) and lut10.shape == (1024,)
    e7b, lut7b = make_emit(4, 10, 128)
    assert np.array_equal(e7, e7b) and np.array_equal(lut7, lut7b)
    assert np.isfinite(np.asarray(lut10, dtype=np.float32)).all()


def test_deterministic_signs_and_sampling_filter():
    s1 = deterministic_signs(2048, device='cpu')
    s2 = deterministic_signs(2048, device='cpu')
    assert torch.equal(s1, s2) and s1.shape == (2048,)
    assert set(s1.unique().tolist()).issubset({-1.0, 1.0})
    logits = torch.tensor([1.0, 3.0, 2.0, 0.0])
    probs = filter_probs_logits(logits, temperature=1.0, top_p=0.8, top_k=0)
    assert abs(float(probs.sum()) - 1.0) < 1e-6
    assert int(probs.argmax()) == 1
    t = sample_next_token(logits, temperature=1.0, top_p=1.0, top_k=1)
    assert int(t) == 1


def test_json_response_validation_schema():
    rf = {'type': 'json_schema', 'json_schema': {'schema': {
        'type': 'object', 'required': ['name', 'n'],
        'properties': {'name': {'type': 'string'}, 'n': {'type': 'integer'}}}}}
    ok, obj, err = validate_json_response('{"name": "a", "n": 2}', rf)
    assert ok and obj == {'name': 'a', 'n': 2}
    bad, _o, _e = validate_json_response('{"name": "a"}', rf)
    assert not bad
    bad2, _o, _e = validate_json_response('not json', rf)
    assert not bad2
