"""exp120: assemble v120 checkpoint directory from v118 via hardlinks/symlinks;
L20-29 layer_XX.pt files will be replaced/overwritten by build_v120120.py."""
from __future__ import annotations
import sys, os, json, shutil, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
V120 = ROOT / 'exp_opt/exp_opt120/work/welq_qwen4_35b_12gb_v120'

def link_or_copy(src, dst):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    try:
        os.link(os.path.realpath(src), dst)
    except OSError:
        shutil.copyfile(os.path.realpath(src), dst)

def main():
    V120.mkdir(parents=True, exist_ok=True)
    assert not (V120 / 'delta_scale_sidecar.json').exists()
    for L in range(40):
        name = f'layer_{L:02d}.pt'
        dst = V120 / name
        if 20 <= L <= 29:
            # keep existing fresh v120 layer if present, else placeholder link (will be overwritten)
            if not dst.exists():
                link_or_copy(V118 / name, dst)
        else:
            link_or_copy(V118 / name, dst)
    for name in ['fixed_text.pt', 'lm_head_meta.json', 'engram_nf4_lut.bin']:
        shutil.copyfile(V118 / name, V120 / name)
    for name in ['embed_tokens.bin', 'engram_had128_nf4.bin', 'lm_head_int6.bin']:
        dst = V120 / name
        if dst.exists() or dst.is_symlink(): dst.unlink()
        os.symlink(os.path.realpath(V118 / name), dst)
    print('v120 dir ready', V120, flush=True)

if __name__ == '__main__':
    main()
