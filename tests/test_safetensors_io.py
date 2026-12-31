import json
import shutil
from pathlib import Path

import pytest
import torch

from welq.io.checkpoint import (
    FORMAT, compare_structs, convert_checkpoint, load_any_struct,
    load_struct_safetensors, pull_hf_checkpoint, save_struct_safetensors,
    verify_directory,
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


def _make_safe_ckpt(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    obj = {'x': torch.arange(12, dtype=torch.int32).reshape(3, 4)}
    info = save_struct_safetensors(dst / 'non_layer.safetensors', obj)
    files = {'non_layer.safetensors': {'bytes': info['bytes'], 'sha256': info['sha256'],
                                       'n_tensors': info['n_tensors']}}
    cfg = dict(format=FORMAT, layers=[], files=files, engram_meta=None,
               lm_head_meta=None, has_mtp=False, has_vision=False)
    (dst / 'welq_config.json').write_text(json.dumps(cfg, indent=1, sort_keys=True) + '\n')
    lines = [f"{info['sha256']}  non_layer.safetensors"]
    import hashlib
    lines.append(hashlib.sha256((dst / 'welq_config.json').read_bytes()).hexdigest() + '  welq_config.json')
    (dst / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    return dst


def test_legacy_pickle_paths_rejected_zero_torch_load(tmp_path, monkeypatch):
    src = tmp_path / 'legacy'; src.mkdir()
    (src / 'layer_00.pt').write_bytes(b'not a pickle')
    calls, _ = _instr_forbidden(monkeypatch)
    with pytest.raises(RuntimeError):
        load_any_struct(src / 'layer_00.pt')
    with pytest.raises(RuntimeError):
        convert_checkpoint(src, tmp_path / 'dst', verify=False, progress=False)
    assert calls['n'] == 0


def test_verify_safetensors_directory_tamper_and_zero_torch_load(tmp_path, monkeypatch):
    built = _make_safe_ckpt(tmp_path / 'built')
    assert load_struct_safetensors(built / 'non_layer.safetensors')['x'].shape == (3, 4)
    calls, _ = _instr_forbidden(monkeypatch)
    ver = verify_directory(built)
    assert ver['ok'] and ver['n_files'] == 1
    # tamper detection
    p = built / 'non_layer.safetensors'
    p.write_bytes(p.read_bytes() + b'x')
    with pytest.raises(ValueError):
        verify_directory(built)
    assert calls['n'] == 0


def test_convert_refuses_src_equal_dst(tmp_path):
    src = tmp_path / 'src'; src.mkdir()
    with pytest.raises(ValueError):
        convert_checkpoint(src, src, progress=False)


def test_pull_uses_hub_and_checks_manifest(tmp_path, monkeypatch):
    built = _make_safe_ckpt(tmp_path / 'built')
    dst = tmp_path / 'dst'
    import huggingface_hub

    def fake_snapshot_download(repo_id=None, local_dir=None, **kw):
        shutil.copytree(built, local_dir, dirs_exist_ok=True)
        return local_dir
    monkeypatch.setattr(huggingface_hub, 'snapshot_download', fake_snapshot_download)
    res = pull_hf_checkpoint('synthetic/test', dst)
    assert res['verified'] is True
    assert res['verify']['n_files'] == 1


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
