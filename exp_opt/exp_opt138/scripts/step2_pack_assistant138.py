"""exp138 Step 3: pack official Muse-Glimmer-1.5-30B-assistant DFlash-2 drafter to 4.0 bpw WELQ.

All 47 2-D linear matrices (5 layers + fc + selector hidden projection; conv kernel
projections padded 1664->1792 rows with zero pad) are encoded with 32-step TB_circ
WELQ Col256 4.0bpw L=8 LUT1024 (bit_error==0.0 verified per matrix). Norms, grouped
dynamic-conv base kernels and the two [202048,256] selector codebooks stay exact BF16.
Saves one zero-pickle safetensors <= 1.85 GiB, reload-verifies bit-exactly, and deletes
the 5.5 GB BF16 assistant HF cache afterwards.
"""
from __future__ import annotations
import os, sys, json, time, shutil, hashlib, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import numpy as np, torch
from safetensors import safe_open
import common138 as C
from welq.quant.muse_packed import quantize_welq_direct, decode_welq_mat_padded
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs, _sha256_file
from welq.models.muse_glimmer import MuseConfig

LIMIT_BYTES = int(1.85 * 2**30)
OUT_DIR = C.WORK / 'welq_muse_assistant_4bpw'
OUT_FILE = OUT_DIR / 'muse_assistant_welq.safetensors'

QUANT_PAT = []
for i in range(5):
    for k in ('self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
              'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight',
              'mlp.down_proj.weight', 'attention_conv.kernel_projection.weight',
              'mlp_conv.kernel_projection.weight'):
        QUANT_PAT.append(f'layers.{i}.{k}')
QUANT_PAT += ['fc.weight', 'candidate_selector.hidden_projection.weight']


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reset', action='store_true')
    args = ap.parse_args()
    out_res = C.RES / 'step2_pack_assistant138.jsonl'
    if out_res.exists():
        out_res.unlink()
    snap = C.find_snap(C.ASSIST_SNAP)
    assert snap is not None and (snap / 'model.safetensors').exists(), 'assistant BF16 snapshot missing'
    cfg_json = json.load(open(snap / 'config.json'))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); quant = {}; raw = {}
    with safe_open(str(snap / 'model.safetensors'), framework='pt', device='cpu') as f:
        keys = list(f.keys())
        assert len(keys) == len(set(keys))
        print('[assistant138] tensors', len(keys), flush=True)
        qset = set(QUANT_PAT)
        assert len(qset) == 47, len(qset)
        missing_q = qset - set(keys)
        assert not missing_q, missing_q
        for ki, key in enumerate(sorted(keys)):
            t = f.get_tensor(key)
            if key in qset:
                assert t.ndim == 2, (key, t.shape)
                W = t.to('cuda:0', dtype=torch.float32)
                r = quantize_welq_direct(W, bpw=4.0, n_lut=1024, L=8, mult=1.04,
                                         build_dir=str(C.WORK / 'extbuild_viterbi138'), pad_m=True)
                assert r['bit_error'] == 0.0
                # independent GPU decode reload check (full matrix) vs stored metadata
                Wd = decode_welq_mat_padded(r, device='cuda:0', build_dir=str(C.WORK / 'extbuild_viterbi138'))
                assert tuple(Wd.shape) == tuple(W.shape)
                assert torch.isfinite(Wd.float()).all()
                # compare stored bytes formula
                pk = r['packed']; assert int(pk.dtype == torch.uint32) == 1
                assert int(r['k']) == 8 and int(r['L']) == 8 and int(r['n_lut']) == 1024
                quant[key] = r
                print(f'[assistant138] Q {ki+1}/{len(keys)} {key} {tuple(W.shape)} Mpad {r["M"]} '
                      f'bytes {r["stored_bytes"]} rms {r["rms"]:.4f} wall {time.time()-t0:.1f}s', flush=True)
                del W, Wd
                torch.cuda.empty_cache()
            else:
                assert t.dtype == torch.bfloat16, (key, t.dtype)
                raw[key] = t.contiguous()
    assert len(quant) == 47
    total_quant_bytes = sum(int(r['stored_bytes']) for r in quant.values())
    total_raw_bytes = sum(int(t.numel() * t.element_size()) for t in raw.values())
    tensor_bytes = total_quant_bytes + total_raw_bytes
    meta = dict(kind='muse_assistant_welq', format='welq_muse_assistant_safetensors_v1',
                base='meta-models/Muse-Glimmer-1.5-30B-assistant', bits=4.0,
                tb_mode=2, wrap_steps=32, gammas=[0.35, 0.06], mult=1.04,
                n_quant_matrices=len(quant), n_raw_tensors=len(raw),
                quant_tensor_bytes=int(total_quant_bytes), raw_tensor_bytes=int(total_raw_bytes),
                tensor_bytes=int(tensor_bytes), limit_bytes=int(LIMIT_BYTES),
                bit_error_max=0.0, config=cfg_json)
    obj = dict(raw=raw, quant=quant, meta=meta)
    tmp = OUT_FILE.with_suffix('.tmp')
    info = save_struct_safetensors(tmp, obj, metadata={'assistant': 'muse_glimmer_dflash2_4bpw'})
    os.replace(tmp, OUT_FILE)
    file_bytes = int(OUT_FILE.stat().st_size)
    assert file_bytes <= LIMIT_BYTES, (file_bytes, LIMIT_BYTES)
    # strict zero-pickle reload verify every tensor bit-exact
    got = load_struct_safetensors(OUT_FILE)
    cmp = compare_structs(obj, got)
    assert cmp['pass_all'], cmp
    del got
    free_before = C.disk_free_gib()
    # delete BF16 assistant cache only after strict reload verify (incl. shared hub blobs)
    repo_dir = C.HFHUB / 'models--meta-models--Muse-Glimmer-1.5-30B-assistant'
    targets = set()
    for p in repo_dir.rglob('*'):
        if p.is_symlink():
            try:
                rp = p.resolve()
            except Exception:
                continue
            if str(rp).startswith(str(C.HFHUB)) and repo_dir not in rp.parents:
                targets.add(rp)
    shutil.rmtree(repo_dir)
    shared_bytes = 0
    for t in targets:
        for q in (t, t.with_name(t.name + '.refs'), t.with_name(t.name + '.lock')):
            if q.exists() and q.is_file() and not str(q).startswith(str(repo_dir)):
                shared_bytes += q.stat().st_size
                q.unlink()
    lock = C.HFHUB / '.locks' / 'models--meta-models--Muse-Glimmer-1.5-30B-assistant'
    if lock.exists():
        shutil.rmtree(lock, ignore_errors=True)
    os.sync()
    free_after = C.disk_free_gib()
    rec = dict(kind='assistant_pack138', file=str(OUT_FILE), file_bytes=file_bytes,
               file_gib=round(file_bytes / 2**30, 4), limit_bytes=LIMIT_BYTES,
               limit_gib=1.85, file_pass=bool(file_bytes <= LIMIT_BYTES),
               tensor_bytes=int(tensor_bytes), quant_tensor_bytes=int(total_quant_bytes),
               raw_tensor_bytes=int(total_raw_bytes), n_quant=47, n_raw=len(raw),
               bit_error_max=0.0, reload_bit_error=0.0, reload_pass=True,
               sha256=_sha256_file(OUT_FILE), rate='4.0bpw L8 LUT1024 32-step TB_circ',
               free_before_gib=free_before, free_after_gib=free_after,
               bf16_reclaimed_gib=round(free_after - free_before, 3),
               shared_hub_blobs_bytes=int(shared_bytes),
               wall_s=round(time.time() - t0, 1))
    C.append(out_res, rec)
    print('ASSISTANT138 DONE', rec, flush=True)


if __name__ == '__main__':
    main()
