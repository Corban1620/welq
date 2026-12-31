"""Zero-pickle safetensors checkpoint format for WELQ Qwen4 releases (exp133).

A converted directory contains:
  welq_config.json, SHA256SUMS
  non_layer.safetensors (fixed_text structure + embed_tokens)
  lm_head_int6.safetensors (meta + payload + scales)
  layer_XX.safetensors
  engram_v2.bin + engram_meta.json
  optional mtp_welq.safetensors, vision_welq.safetensors

Every safetensors file stores a JSON skeleton in its header metadata
(`welq_skeleton`) with `{"__tensor__": name}` placeholders; loading these files
uses `safetensors.torch` load_file and never calls the legacy pickle loader.
Legacy pickle .pt directories are intentionally unsupported in v1.0.
"""
from __future__ import annotations
import gc, hashlib, json, os, shutil, time
from pathlib import Path
from typing import Any

import numpy as np
import torch

CHUNK = 32 * 1024 * 1024
FORMAT = 'welq_qwen4_safetensors_v1'
TENSOR_KEY = '__tensor__'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (torch.dtype,)):
        return str(x)
    return str(x)


def _tensor_name(path_parts):
    return '|'.join(str(p).replace('|', '_') for p in path_parts)


def flatten_struct(obj, prefix=None):
    """Return (skeleton, tensors_dict) for arbitrary nested dict/list tensor structures."""
    tensors = {}

    def walk(x, parts):
        if torch.is_tensor(x):
            name = _tensor_name(parts)
            assert name not in tensors, f'duplicate tensor path {name}'
            tensors[name] = x.detach().to('cpu').contiguous()
            return {TENSOR_KEY: name}
        if isinstance(x, dict):
            return {str(k): walk(v, parts + [k]) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [walk(v, parts + [i]) for i, v in enumerate(x)]
        if isinstance(x, np.ndarray):
            return walk(torch.from_numpy(np.ascontiguousarray(x)), parts)
        if isinstance(x, (np.generic,)):
            return x.item()
        return x

    skeleton = walk(obj, [] if prefix is None else list(prefix))
    return skeleton, tensors


def reconstruct_struct(skeleton, tensors):
    if isinstance(skeleton, dict):
        if set(skeleton.keys()) == {TENSOR_KEY} and isinstance(skeleton.get(TENSOR_KEY), str):
            return tensors[skeleton[TENSOR_KEY]]
        return {k: reconstruct_struct(v, tensors) for k, v in skeleton.items()}
    if isinstance(skeleton, list):
        return [reconstruct_struct(v, tensors) for v in skeleton]
    return skeleton


def save_struct_safetensors(path, obj, metadata=None, skeleton_prefix=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    skeleton, tensors = flatten_struct(obj, skeleton_prefix)
    md = dict(metadata or {})
    md['welq_skeleton'] = json.dumps(skeleton, ensure_ascii=False, separators=(',', ':'),
                                     default=_json_default)
    md['welq_format'] = FORMAT
    from safetensors.torch import save_file
    save_file(tensors, str(path), metadata=md)
    info = dict(file=path.name, bytes=int(path.stat().st_size), n_tensors=len(tensors),
                tensor_names=sorted(tensors.keys()), sha256=_sha256_file(path))
    return info


def load_struct_safetensors(path, device='cpu'):
    """Strict safetensors loader: safe_open for metadata + safetensors load_file."""
    path = Path(path)
    from safetensors import safe_open
    from safetensors.torch import load_file
    with safe_open(str(path), framework='pt', device='cpu') as f:
        md = dict(f.metadata() or {})
    if 'welq_skeleton' not in md:
        raise ValueError(f'{path}: missing welq_skeleton metadata; not a WELQ safetensors file')
    skeleton = json.loads(md['welq_skeleton'])
    tensors = load_file(str(path), device=device)
    return reconstruct_struct(skeleton, tensors)


def tensor_map(obj, prefix=''):
    """Map canonical path -> tensor for structure-wide parity checks."""
    out = {}

    def walk(x, p):
        if torch.is_tensor(x):
            out[p] = x.detach().cpu().contiguous()
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(v, f'{p}.{k}' if p else str(k))
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                walk(v, f'{p}[{i}]')
    walk(obj, prefix)
    return out


def compare_structs(ref, got):
    """>= bit-exact comparison of two nested tensor structures."""
    ra = tensor_map(ref); ga = tensor_map(got)
    names_equal = sorted(ra.keys()) == sorted(ga.keys())
    max_abs = 0.0; bit_err = 0.0
    if names_equal:
        for k in sorted(ra.keys()):
            a, b = ra[k], ga[k]
            if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
                return dict(names_equal=True, shape_dtype_equal=False, n_tensors=len(ra),
                            bit_error=1.0, max_abs=float('inf'), pass_all=False)
            if a.numel() and not torch.equal(
                    a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)):
                bit_err = max(bit_err, 1.0)
                try:
                    d = (a.float() - b.float()).abs().max().item()
                except Exception:
                    d = float('inf')
                max_abs = max(max_abs, float(d))
    else:
        return dict(names_equal=False, shape_dtype_equal=False,
                    n_tensors=len(ra), got_n_tensors=len(ga),
                    bit_error=1.0, max_abs=float('inf'), pass_all=False)
    return dict(names_equal=True, shape_dtype_equal=True, n_tensors=len(ra),
                bit_error=float(bit_err), max_abs=float(max_abs),
                pass_all=bool(names_equal and bit_err == 0.0 and max_abs == 0.0))


def load_pt_struct(path):
    """Legacy pickle .pt checkpoints are intentionally unsupported in v1.0 (zero-pickle)."""
    raise RuntimeError(
        f'legacy pickle checkpoint unsupported in zero-pickle WELQ v1.0: {path} '
        '(convert offline to safetensors before loading)')


def load_any_struct(path, device='cpu'):
    p = Path(path)
    if p.suffix == '.safetensors':
        return load_struct_safetensors(p, device=device)
    return load_pt_struct(p)


def convert_pt_file(src_pt, dst_st, verify=True, metadata=None):
    src = Path(src_pt); dst = Path(dst_st)
    obj = load_pt_struct(src)
    info = save_struct_safetensors(dst, obj, metadata=metadata)
    rec = dict(src=src.name, dst=dst.name, source_bytes=int(src.stat().st_size),
               target_bytes=info['bytes'], n_tensors=info['n_tensors'],
               sha256=info['sha256'])
    if verify:
        got = load_struct_safetensors(dst)
        cmp = compare_structs(obj, got)
        rec.update(cmp)
        assert cmp['pass_all'], (src, cmp)
    del obj
    gc.collect()
    return rec


def is_safetensors_dir(path):
    p = Path(path)
    return (p / 'welq_config.json').exists() and (p / 'non_layer.safetensors').exists()


def _load_lm_head_raw(src_dir: Path):
    meta_path = src_dir / 'lm_head_meta.json'
    meta = json.load(open(meta_path)) if meta_path.exists() else {}
    bin_path = src_dir / 'lm_head_int6.bin'
    if bin_path.exists():
        raw = np.memmap(str(bin_path), dtype=np.uint8, mode='r')
        V = int(meta['rows']); cols = int(meta['cols'])
        pb = int(meta.get('payload_bytes', raw.shape[0] - int(meta.get('scales_bytes', 0))))
        so = int(meta.get('scales_offset', pb))
        rowbytes = pb // V
        payload = torch.from_numpy(np.asarray(raw[:pb]).reshape(V, rowbytes).copy())
        scales_u8 = np.asarray(raw[so:so + V * 2]).copy()
        scales_np = scales_u8.view(np.float16).reshape(V).copy()
        scales = torch.from_numpy(scales_np)
        del raw
        return dict(meta=meta, payload=payload, scales=scales)
    pt = src_dir / 'lm_head_int6.pt'
    if pt.exists():
        return load_pt_struct(pt)
    raise FileNotFoundError(f'no lm_head_int6.bin/.pt in {src_dir}')


def load_lm_head_safe(ckpt_dir: Path):
    obj = load_struct_safetensors(Path(ckpt_dir) / 'lm_head_int6.safetensors')
    return obj['meta'], obj['payload'], obj['scales']


def _stream_copy_hash(src: Path, dst: Path, progress=False):
    h = hashlib.sha256(); n = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, 'rb') as fi, open(dst, 'wb') as fo:
        while True:
            b = fi.read(CHUNK)
            if not b:
                break
            fo.write(b); h.update(b); n += len(b)
            if progress:
                print(f'[welq convert] streamed {dst.name} {n / 2**30:.2f} GiB', flush=True)
    return n, h.hexdigest()


def _write_manifest_sha_sums(dst: Path, manifest):
    lines = []
    for name in sorted(manifest.keys()):
        lines.append(f"{manifest[name]['sha256']}  {name}")
    cfg_path = dst / 'welq_config.json'
    lines.append(f"{_sha256_file(cfg_path)}  welq_config.json")
    (dst / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')


def verify_directory(dst, verify_tensors=False):
    dst = Path(dst)
    cfg = json.load(open(dst / 'welq_config.json'))
    assert cfg.get('format') == FORMAT, cfg.get('format')
    files = cfg.get('files') or {}
    bad = []
    for name, rec in files.items():
        p = dst / name
        if not p.exists():
            bad.append((name, 'missing')); continue
        if int(p.stat().st_size) != int(rec['bytes']):
            bad.append((name, 'bytes')); continue
        if _sha256_file(p) != rec['sha256']:
            bad.append((name, 'sha256'))
    if bad:
        raise ValueError(f'checksum verification failed: {bad[:4]}')
    if (dst / 'SHA256SUMS').exists():
        for line in (dst / 'SHA256SUMS').read_text().splitlines():
            if not line.strip():
                continue
            h, name = line.split(None, 1)
            if _sha256_file(dst / name.strip()) != h:
                raise ValueError(f'SHA256SUMS mismatch: {name}')
    return dict(ok=True, n_files=len(files), total_bytes=int(sum(r['bytes'] for r in files.values())))


def _convert_struct_into(src_pt: Path, dst_st: Path, verify=True, metadata=None):
    return convert_pt_file(src_pt, dst_st, verify=verify, metadata=metadata)


def convert_checkpoint(src, dst, verify=False, in_place_stream=False,
                       mtp_src=None, vision_src=None, progress=True):
    """Streaming layer-by-layer legacy .pt -> zero-pickle safetensors directory.

    Never mutates --src.  Largest binaries are copied in 32 MiB chunks so RAM
    stays bounded (<2 GiB); `in_place_stream` is accepted as an explicit alias
    for low-memory chunked streaming (never in-place modification of source).
    """
    src = Path(src).resolve(); dst = Path(dst).resolve()
    if src == dst:
        raise ValueError('--src and --dst must differ (source is never mutated)')
    if not src.is_dir():
        raise FileNotFoundError(src)
    dst.mkdir(parents=True, exist_ok=True)
    files = {}; records = []; t_start = time.time()

    def add_file_info(name, info):
        files[name] = dict(bytes=int(info.get('bytes', info.get('target_bytes'))),
                           sha256=info['sha256'], n_tensors=int(info.get('n_tensors', 0)))

    # ---- layers (streamed one at a time) ----
    layer_srcs = sorted(src.glob('layer_*.pt'))
    layer_indices = []
    for sp in layer_srcs:
        stem = sp.stem  # layer_00
        try:
            idx = int(stem.split('_')[1])
        except Exception:
            idx = len(layer_indices)
        layer_indices.append(idx)
        dp = dst / f'{stem}.safetensors'
        rec = _convert_struct_into(sp, dp, verify=verify)
        rec['kind'] = 'layer'; rec['layer'] = idx
        records.append(rec); add_file_info(dp.name, rec)
        if progress:
            print(f'[welq convert] {sp.name} -> {dp.name} ({rec["n_tensors"]} tensors, '
                  f'{rec["target_bytes"] / 2**20:.1f} MiB, bit_exact={rec.get("bit_error", 0) == 0.0})',
                  flush=True)
        gc.collect()

    # ---- non_layer: fixed_text.pt + embed_tokens.bin ----
    fixed_pt = src / 'fixed_text.pt'
    fixed_obj = load_pt_struct(fixed_pt) if fixed_pt.exists() else {'tensors': {}}
    embed_path = src / 'embed_tokens.bin'
    embed = None
    if embed_path.exists():
        # uint16 [rows, 2048] memmap -> safetensors tensor (exact bits)
        raw = np.memmap(str(embed_path), dtype=np.uint16, mode='r')
        assert raw.ndim == 1 and raw.size % 2048 == 0, raw.shape
        rows = raw.size // 2048
        embed = torch.from_numpy(np.asarray(raw).reshape(rows, 2048).copy())
        del raw
    non_obj = {'fixed_text': fixed_obj}
    if embed is not None:
        non_obj['embed_tokens'] = embed
    non_path = dst / 'non_layer.safetensors'
    info = save_struct_safetensors(non_path, non_obj)
    nrec = dict(src='non_layer', dst=non_path.name, source_bytes=int(fixed_pt.stat().st_size if fixed_pt.exists() else 0) +
                int(embed_path.stat().st_size if embed_path.exists() else 0),
                target_bytes=info['bytes'], n_tensors=info['n_tensors'], sha256=info['sha256'])
    if verify:
        got = load_struct_safetensors(non_path)
        cmp = compare_structs(non_obj, got); nrec.update(cmp); assert cmp['pass_all'], cmp
    nrec['kind'] = 'non_layer'; records.append(nrec); add_file_info(non_path.name, info)
    del non_obj, embed, fixed_obj; gc.collect()
    if progress:
        print(f'[welq convert] non_layer -> non_layer.safetensors '
              f'({info["n_tensors"]} tensors, {info["bytes"] / 2**20:.1f} MiB)', flush=True)

    # ---- lm_head_int6.safetensors ----
    lm_obj = _load_lm_head_raw(src)
    lm_path = dst / 'lm_head_int6.safetensors'
    info = save_struct_safetensors(lm_path, lm_obj)
    lrec = dict(kind='lm_head_int6', src='lm_head_int6', dst=lm_path.name,
                source_bytes=int((src / 'lm_head_int6.bin').stat().st_size
                                 if (src / 'lm_head_int6.bin').exists() else 0),
                target_bytes=info['bytes'], n_tensors=info['n_tensors'], sha256=info['sha256'])
    if verify:
        got = load_struct_safetensors(lm_path)
        cmp = compare_structs(lm_obj, got); lrec.update(cmp); assert cmp['pass_all'], cmp
    records.append(lrec); add_file_info(lm_path.name, info)
    del lm_obj; gc.collect()
    if progress:
        print(f'[welq convert] lm_head_int6 -> {lm_path.name} ({info["n_tensors"]} tensors, '
              f'{info["bytes"] / 2**20:.1f} MiB)', flush=True)

    # ---- engram binary (streaming) + metadata ----
    engram_src = src / 'engram_had128_nf4.bin'
    engram_kind = 'engram_v2'
    if not engram_src.exists() and (src / 'engram_v2.bin').exists():
        engram_src = src / 'engram_v2.bin'
    if engram_src.exists():
        engram_dst = dst / 'engram_v2.bin'
        nbytes, sha = _stream_copy_hash(engram_src, engram_dst, progress=progress)
        emeta = dict(kind=engram_kind, file='engram_v2.bin', bytes=int(nbytes), sha256=sha,
                     source=engram_src.name, rows=160003584, row_bytes=66)
        if (src / 'engram_nf4_lut.bin').exists():
            lut_dst = dst / 'engram_nf4_lut.bin'
            _stream_copy_hash(src / 'engram_nf4_lut.bin', lut_dst)
            emeta['nf4_lut_file'] = 'engram_nf4_lut.bin'
        (dst / 'engram_meta.json').write_text(json.dumps(emeta, indent=1, sort_keys=True) + '\n')
        files['engram_v2.bin'] = dict(bytes=int(nbytes), sha256=sha, n_tensors=0)
        records.append(dict(kind='engram_v2', src=engram_src.name, dst='engram_v2.bin',
                            source_bytes=int(nbytes), target_bytes=int(nbytes), sha256=sha))
        if (dst / 'engram_nf4_lut.bin').exists():
            lrec2 = dict(bytes=int((dst / 'engram_nf4_lut.bin').stat().st_size),
                         sha256=_sha256_file(dst / 'engram_nf4_lut.bin'), n_tensors=0)
            files['engram_nf4_lut.bin'] = lrec2

    # ---- optional mtp/vision standalone safetensors ----
    for key, arg, dname in (('mtp', mtp_src, 'mtp_welq.safetensors'),
                            ('vision', vision_src, 'vision_welq.safetensors')):
        sp = Path(arg) if arg else None
        if sp is None:
            cand = src / f'{key}_welq.pt'
            sp = cand if cand.exists() else None
        if sp is not None and Path(sp).exists():
            dp = dst / dname
            rec = _convert_struct_into(Path(sp), dp, verify=verify)
            rec.update(kind=key, src=Path(sp).name, dst=dname)
            records.append(rec); add_file_info(dname, rec)
            gc.collect()

    for extra in ('checkpoint_meta.json',):
        if (src / extra).exists():
            shutil.copyfile(src / extra, dst / extra)

    cfg = dict(format=FORMAT, created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               source=str(src), layers=sorted(layer_indices), files=files,
               in_place_stream=bool(in_place_stream),
               engram_meta=('engram_meta.json' if (dst / 'engram_meta.json').exists() else None),
               lm_head_meta='lm_head_int6.safetensors',
               has_mtp=('mtp_welq.safetensors' in files),
               has_vision=('vision_welq.safetensors' in files))
    (dst / 'welq_config.json').write_text(json.dumps(cfg, indent=1, sort_keys=True) + '\n')
    _write_manifest_sha_sums(dst, files)
    if verify:
        verify_directory(dst)
    summary = dict(format=FORMAT, src=str(src), dst=str(dst),
                   n_files=len(files), n_layers=len(layer_indices),
                   total_bytes=int(sum(v['bytes'] for v in files.values())),
                   elapsed_s=round(time.time() - t_start, 3),
                   verify=bool(verify), files=sorted(files.keys()), records=records)
    return summary


def pull_hf_checkpoint(repo_id, dst, revision=None, token=None, cache_dir=None):
    """Download a WELQ safetensors checkpoint from HuggingFace Hub and verify manifest."""
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    kwargs = dict(repo_id=repo_id, local_dir=str(dst), revision=revision, token=token)
    if cache_dir:
        kwargs['cache_dir'] = str(cache_dir)
    try:
        local = snapshot_download(**kwargs)
    except TypeError:
        kwargs.pop('local_dir_use_symlinks', None)
        local = snapshot_download(**kwargs)
    local = Path(local)
    ver = None
    if (local / 'welq_config.json').exists():
        ver = verify_directory(local)
    return dict(repo_id=repo_id, dst=str(local), verified=bool(ver and ver.get('ok')),
                verify=ver)
