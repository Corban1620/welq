"""Strip the converter-appended MTP block (blk.40.*) from a GGUF for the bundled
llama.cpp build (which treats block_count=41 last layer as recurrent), preserving
all main-model tensor bytes, quantization types, and metadata verbatim except
block_count->40 and nextn_predict_layers->0."""
from __future__ import annotations
import sys, struct, os, time
from pathlib import Path
import gguf

ALIGN = 32


def filter_gguf(src, dst):
    src = Path(src); dst = Path(dst)
    t0 = time.time()
    r = gguf.GGUFReader(str(src))
    magic, version, tcount, kcount = struct.unpack('<IIQQ', Path(src).read_bytes()[:24])
    assert magic == 0x46554747 and version == 3
    tensor_start = min(t.field.offset for t in r.tensors)
    info_end = r.data_offset
    old_data_off = r.data_offset
    kept = [t for t in r.tensors if not t.name.startswith('blk.40.')]
    drop = [t for t in r.tensors if t.name.startswith('blk.40.')]
    assert len(kept) + len(drop) == len(r.tensors)
    # all drop tensors must be after kept in info order and in data section
    byoff = sorted(r.tensors, key=lambda t: t.field.offset)
    first_drop_info = min(t.field.offset for t in drop)
    assert all(t.field.offset < first_drop_info for t in kept)
    # raw tensor info bytes for kept tensors = spans up to next tensor info
    offs = [t.field.offset for t in byoff] + [info_end]
    span = {}
    for i, t in enumerate(byoff):
        span[t.name] = bytes(Path(src).read_bytes()[offs[i]:offs[i+1]]) if False else None
    # read source pieces efficiently
    with open(src, 'rb') as f:
        f.seek(tensor_start)
        info_region = f.read(info_end - tensor_start)
        # build new info by slicing info_region using relative offsets
        rel_offs = [t.field.offset - tensor_start for t in byoff] + [info_end - tensor_start]
        new_info = bytearray()
        for i, t in enumerate(byoff):
            if t.name.startswith('blk.40.'):
                continue
            new_info += info_region[rel_offs[i]:rel_offs[i+1]]
        # metadata
        f.seek(0); hdr = f.read(24)
        f.seek(24); meta = bytearray(f.read(tensor_start - 24))
        for key, newval in (('qwen35moe.block_count', 40), ('qwen35moe.nextn_predict_layers', 0)):
            if key not in r.fields:
                continue
            fld = r.fields[key]
            abs_off = fld.offset
            # field.offset points at key-length u64
            kb = bytes(meta[abs_off - 24:abs_off - 24 + 8 + len(key) + 4 + 4])
            klen = struct.unpack('<Q', kb[:8])[0]
            assert klen == len(key) and kb[8:8 + klen].decode() == key
            voff = abs_off + 8 + klen + 4 - 24
            struct.pack_into('<I', meta, voff, int(newval))
        data_start_kept = old_data_off
        kept_end = max(t.data_offset + t.n_bytes for t in kept)
        # ensure no dropped tensor data occurs before kept_end
        assert all(t.data_offset >= kept_end for t in drop)
        new_tcount = len(kept)
        new_hdr = struct.pack('<IIQQ', magic, version, new_tcount, kcount)
        prefix = new_hdr + bytes(meta) + bytes(new_info)
        pad = (-len(prefix)) % ALIGN
        new_data_off = len(prefix) + pad
        nbytes = kept_end - data_start_kept
        with open(dst, 'wb') as fo:
            fo.write(prefix + b'\x00' * pad)
            f.seek(data_start_kept)
            left = nbytes; pos = 0
            while left > 0:
                chunk = f.read(min(64 * 1024 * 1024, left))
                if not chunk: raise IOError('short read')
                fo.write(chunk); left -= len(chunk); pos += len(chunk)
                if pos % (512 * 1024 * 1024) == 0:
                    print(f'[filter_gguf] {src.name} copied {pos/2**30:.1f} GiB', flush=True)
            # pad end to alignment optional
            endpad = (-fo.tell()) % ALIGN
            if endpad: fo.write(b'\x00' * endpad)
        os.fsync(open(dst, 'rb').fileno()) if False else None
    r2 = gguf.GGUFReader(str(dst))
    assert len(r2.tensors) == new_tcount
    assert all(not t.name.startswith('blk.40.') for t in r2.tensors)
    assert r2.fields['qwen35moe.block_count'].contents() == 40
    print(f'[filter_gguf] {src.name} -> {dst.name}: {len(r.tensors)} -> {len(kept)} tensors, '
          f'{src.stat().st_size} -> {dst.stat().st_size} bytes, wall={time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    filter_gguf(sys.argv[1], sys.argv[2])
