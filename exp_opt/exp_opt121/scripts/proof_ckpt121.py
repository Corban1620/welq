"""exp121 Step 0 proof checkpoint directory assembly for R1b/R1c (v118 hardlinks + L25 candidate)."""
from __future__ import annotations
import sys, os, json, shutil, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt121'; WORK = EXP / 'work'; RES = EXP / 'results'
V118 = ROOT / 'exp_opt/exp_opt118/work/welq_qwen4_35b_12gb_v118'

def link_file(src, dst):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    os.link(os.path.realpath(src), dst)

def symlink_file(src, dst):
    if dst.exists() or dst.is_symlink(): dst.unlink()
    os.symlink(os.path.realpath(src), dst)

def assemble(tag, Lstar=25):
    cand = WORK / f'proof_{tag}_L{Lstar:02d}.pt'
    assert cand.exists(), cand
    out = WORK / f'proof_ckpt_{tag}'
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    for L in range(40):
        name = f'layer_{L:02d}.pt'
        link_file(cand if L == Lstar else V118 / name, out / name)
    for name in ['fixed_text.pt', 'lm_head_meta.json', 'engram_nf4_lut.bin', 'progress.json', 'checkpoint_meta.json']:
        if (V118 / name).exists(): shutil.copyfile(V118 / name, out / name)
    for name in ['embed_tokens.bin', 'engram_had128_nf4.bin', 'lm_head_int6.bin']:
        symlink_file(V118 / name, out / name)
    assert not (out / 'delta_scale_sidecar.json').exists()
    print('assembled', tag, out, flush=True)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--layer', type=int, default=25); args = ap.parse_args()
    for tag in ('R1b','R1c'): assemble(tag, args.layer)
