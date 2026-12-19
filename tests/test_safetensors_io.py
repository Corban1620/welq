import json
import shutil
from pathlib import Path

import pytest
import torch

from welq.io.checkpoint import (
    FORMAT, compare_structs, convert_checkpoint, load_struct_safetensors,
    pull_hf_checkpoint, save_struct_safetensors, verify_directory,
)


def _instr_forbidden(monkeypatch):
    calls = {'n': 0}
    orig = torch.load

    def bad(*a, **k):
        calls['n'] += 1
        raise AssertionError('torch.load must not be called on safetensors path')
    monkeypatch.setattr(torch, 'load', bad)
    return calls, orig


def test_struct_roundtrip_zero_torch_load(tmp_path, monkeypatch):
    obj = {
        'meta': {'name': 'x', 'flags': [True, None, 1.5]},
        'tensors': {
            'bf16': torch.randn(3, 4, dtype=torch.bfloat16),
            'u16': torch.randint(0, 60000, (7,), dtype=torch.uint16),
            'i8': torch.randint(-100, 100, (5,), dtype=torch.int8),
            'f16': torch.randn(2, 2, dtype=torch.float16),
        },
        'list': [torch.arange(4, dtype=torch.int32), torch.tensor([True, False])],
    }
    p = tmp_path / 'x.safetensors'
    info = save_struct_safetensors(p, obj)
    assert info['n_tensors'] == 6
    calls, _ = _instr_forbidden(monkeypatch)
    got = load_struct_safetensors(p)
    assert calls['n'] == 0
    cmp = compare_structs(obj, got)
    assert cmp['names_equal'] and cmp['shape_dtype_equal']
    assert cmp['bit_error'] == 0.0 and cmp['max_abs'] == 0.0


def _make_synth_pt(src: Path):
    src.mkdir(parents=True, exist_ok=True)
    torch.save({'format': 'layertest', 'layer': 0,
                'tensors': {'a.weight': {'kind': 'raw',
                                         'tensor': torch.randn(4, 3, dtype=torch.bfloat16)}},
                'experts': {}, 'meta': {'tb_mode': 2}}, str(src / 'layer_00.pt'))
    torch.save({'format': 'layertest', 'layer': 1,
                'tensors': {'b.weight': {'kind': 'raw',
                                         'tensor': torch.randint(0, 50, (5,), dtype=torch.uint16)}},
                'experts': {}, 'meta': {'tb_mode': 2}}, str(src / 'layer_01.pt'))
    torch.save({'tensors': {'hc_norm.weight': torch.randn(8, dtype=torch.bfloat16)}},
               str(src / 'fixed_text.pt'))
    import numpy as np
    (np.arange(16 * 2048, dtype=np.uint16) % 997).tofile(src / 'embed_tokens.bin')
    V, cols = 4, 16
    pb = V * cols * 6 // 8
    meta = dict(rows=V, cols=cols, payload_bytes=pb, scales_offset=pb,
                scales_bytes=V * 2, file=str(src / 'lm_head_int6.bin'))
    (src / 'lm_head_int6.bin').write_bytes(bytes(range(256))[:pb + 2 * V])
    (src / 'lm_head_meta.json').write_text(json.dumps(meta))
    (src / 'engram_had128_nf4.bin').write_bytes(b'\x02' * (66 * 8))
    (src / 'checkpoint_meta.json').write_text('{"x": 1}')


def test_convert_synthetic_2layer_manifest_and_zero_pickle_load(tmp_path, monkeypatch):
    src = tmp_path / 'src'; dst = tmp_path / 'dst'
    _make_synth_pt(src)
    src_snapshot = {p.name: p.read_bytes() for p in src.iterdir()}
    summary = convert_checkpoint(src, dst, verify=True, in_place_stream=True, progress=False)
    assert summary['n_layers'] == 2 and summary['verify'] is True
    for name in ('welq_config.json', 'SHA256SUMS', 'non_layer.safetensors',
                 'lm_head_int6.safetensors', 'layer_00.safetensors', 'layer_01.safetensors',
                 'engram_v2.bin', 'engram_meta.json'):
        assert (dst / name).exists(), name
    assert {p.name: p.read_bytes() for p in src.iterdir()} == src_snapshot
    ver = verify_directory(dst)
    assert ver['ok'] and ver['n_files'] == 5
    ref0 = torch.load(str(src / 'layer_00.pt'), map_location='cpu', weights_only=False)
    calls, _ = _instr_forbidden(monkeypatch)
    layer0 = load_struct_safetensors(dst / 'layer_00.safetensors')
    layer1 = load_struct_safetensors(dst / 'layer_01.safetensors')
    non = load_struct_safetensors(dst / 'non_layer.safetensors')
    lm = load_struct_safetensors(dst / 'lm_head_int6.safetensors')
    assert calls['n'] == 0
    assert torch.equal(layer0['tensors']['a.weight']['tensor'].contiguous().view(torch.uint8),
                       ref0['tensors']['a.weight']['tensor'].contiguous().view(torch.uint8))
    assert tuple(layer1['tensors']['b.weight']['tensor'].shape) == (5,)
    assert non['embed_tokens'].dtype == torch.uint16
    assert set(lm.keys()) == {'meta', 'payload', 'scales'}
    # tamper detection
    p = dst / 'layer_01.safetensors'
    p.write_bytes(p.read_bytes() + b'x')
    with pytest.raises(ValueError):
        verify_directory(dst)


def test_convert_refuses_src_equal_dst(tmp_path):
    src = tmp_path / 'src'
    _make_synth_pt(src)
    with pytest.raises(ValueError):
        convert_checkpoint(src, src, progress=False)


def test_pull_uses_hub_and_checks_manifest(tmp_path, monkeypatch):
    src = tmp_path / 'src'; dst = tmp_path / 'dst'
    _make_synth_pt(src)
    built = tmp_path / 'built'
    convert_checkpoint(src, built, verify=False, progress=False)
    import huggingface_hub

    def fake_snapshot_download(repo_id=None, local_dir=None, **kw):
        shutil.copytree(built, local_dir, dirs_exist_ok=True)
        return local_dir
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fake_snapshot_download)
    res = pull_hf_checkpoint('synthetic/test', dst)
    assert res['verified'] is True
    assert res['verify']['n_files'] == 5


@pytest.mark.gpu
def test_gpu_bf16_safetensors_roundtrip(tmp_path):
    import torch
    assert torch.cuda.is_available(), 'GPU test requires RX 9070 XT / CUDA device'
    t = torch.randn(64, 64, dtype=torch.bfloat16, device='cuda')
    obj = {'x': t.cpu()}
    p = tmp_path / 'gpu.safetensors'
    save_struct_safetensors(p, obj)
    got = load_struct_safetensors(p, device='cuda')['x']
    assert got.device.type == 'cuda'
    assert torch.equal(got.cpu().contiguous().view(torch.uint8),
                       t.cpu().contiguous().view(torch.uint8))
