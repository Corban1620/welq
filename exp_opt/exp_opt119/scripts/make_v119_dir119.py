"""exp119 Step A.2: assemble surgical v119 checkpoint directory from v118 via hardlinks/
symlinks plus overridden layer files and optional tiny Delta-scale sidecar; never modifies v118."""
from __future__ import annotations
import sys, os, json, shutil, hashlib, argparse, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'
V119 = ROOT / 'exp_opt/exp_opt119/work/welq_qwen4_35b_12gb_v119'

def link_or_copy(src, dst, copy=False):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    if copy:
        shutil.copyfile(src, dst)
    else:
        try:
            os.link(os.path.realpath(src), dst)
        except OSError:
            shutil.copyfile(os.path.realpath(src), dst)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--overrides', default=None, help='dir with replacement layer_XX.pt / files')
    ap.add_argument('--sidecar', default=None, help='delta sidecar json copied into v119')
    ap.add_argument('--out', default=str(V119))
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ov = Path(args.overrides) if args.overrides else None
    # link layer files, overridden ones copied from overrides dir
    for L in range(40):
        name = f'layer_{L:02d}.pt'
        src_ov = (ov / name) if ov and (ov / name).exists() else None
        dst = out / name
        if dst.exists() or dst.is_symlink(): dst.unlink()
        if src_ov is not None:
            os.link(str(src_ov), str(dst)) if os.path.realpath(src_ov).startswith(str(out)) else shutil.copyfile(src_ov, dst)
        else:
            os.link(os.path.realpath(V118 / name), dst)
    for name in ['fixed_text.pt', 'lm_head_meta.json', 'engram_nf4_lut.bin', 'progress.json', 'checkpoint_meta.json']:
        if ov and (ov / name).exists():
            shutil.copyfile(ov / name, out / name)
        else:
            shutil.copyfile(V118 / name, out / name)
    for name in ['embed_tokens.bin', 'engram_had128_nf4.bin', 'lm_head_int6.bin']:
        if ov and (ov / name).exists():
            link_or_copy(ov / name, out / name)
        else:
            if (out / name).exists() or (out / name).is_symlink(): (out / name).unlink()
            os.symlink(os.path.realpath(V118 / name), out / name)
    if args.sidecar:
        shutil.copyfile(args.sidecar, out / 'delta_scale_sidecar.json')
    print('v119 dir assembled', out, flush=True)

if __name__ == '__main__':
    main()
