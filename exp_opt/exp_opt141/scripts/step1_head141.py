"""exp141 Step 1: build exact 220,468,484 B high-fidelity lm_head = Col128 4.0 + H-weighted 1-bit residual."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt141/scripts')]
import torch, numpy as np
import common141 as C
from welq.io.checkpoint import load_struct_safetensors, save_struct_safetensors, _sha256_file
from welq.quant.nemotron_packed import decode_welq_col128
from welq.models.nemotron_h import NemotronHFStore, VOCAB, HIDDEN

@torch.no_grad()
def main():
    out = C.RES / 'step1_head141.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time(); dev = 'cuda:0'; torch.set_grad_enabled(False)
    base_p = C.WORK / 'heads141' / 'lm_head_col128.safetensors'; assert base_p.exists()
    Hp = C.WORK / 'head_H_cal.pt'; assert Hp.exists(), Hp
    H = torch.load(str(Hp), map_location='cpu', weights_only=False)['H'].to(dev, dtype=torch.float32)
    assert H.shape == (HIDDEN, HIDDEN)
    base = load_struct_safetensors(base_p)
    meta = dict(M=VOCAB, N=HIDDEN, k=8, k_alt=0, L=8, n_lut=1024, bpw=4.0, blk=128, blk_out=128)
    W4 = decode_welq_col128(base['packed'], base['su'], base['sv'], base['Delta'], meta, dev,
                            str(C.WORK / 'extbuild_viterbi141'), out_dtype=torch.float32)
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None
    st = NemotronHFStore(snap)
    Wb = st.tensor('lm_head.weight', device=dev, dtype=torch.bfloat16).float()
    st.close_files(); assert tuple(Wb.shape) == (VOCAB, HIDDEN)
    Nres = 2672; nbytes = Nres // 8
    signs = torch.empty((VOCAB, nbytes), dtype=torch.uint8, device=dev)
    rscale = torch.empty((VOCAB,), dtype=torch.float16, device=dev)
    base_mse = 0.0; res_mse = 0.0; res_unwt_mse = 0.0
    CH = 4096
    for r0 in range(0, VOCAB, CH):
        r1 = min(VOCAB, r0 + CH); R = Wb[r0:r1] - W4[r0:r1]
        Rr = R[:, :Nres]; sgn = (Rr > 0)
        bits = sgn.to(torch.uint8).reshape(r1 - r0, nbytes, 8)
        shifts = torch.arange(8, device=dev, dtype=torch.uint8)
        signs[r0:r1] = (bits << shifts[None, None, :]).sum(dim=-1, dtype=torch.uint8)
        # Hessian-weighted optimal per-row residual scale: c = (s^T H R)/(s^T H s)
        Sp = torch.zeros((r1 - r0, HIDDEN), dtype=torch.float32, device=dev)
        Sp[:, :Nres] = torch.where(sgn, 1.0, -1.0)
        Rp = torch.zeros((r1 - r0, HIDDEN), dtype=torch.float32, device=dev); Rp[:, :Nres] = Rr
        HRT = H @ Rp.T; HST = H @ Sp.T   # [H,n]
        num = (Sp * HRT.T).sum(1); den = (Sp * HST.T).sum(1).clamp_min(1e-30)
        c = (num / den).clamp_min(1e-12)
        sc = c.half(); rscale[r0:r1] = sc
        scf = sc.float()[:, None]
        qw = torch.where(sgn, scf, -scf)
        base_mse += float((R * R).sum().item())
        res_mse += float(((Rr - qw) ** 2).sum().item() + (R[:, Nres:] ** 2).sum().item())
        del R, Rr, sgn, bits, Sp, Rp, HRT, HST, qw
    del W4, Wb, H; torch.cuda.empty_cache()
    obj = dict(packed=base['packed'].contiguous(), su=base['su'].contiguous(),
               sv=base['sv'].contiguous(), Delta=base['Delta'].contiguous(),
               signs=signs.cpu().contiguous(), rscale=rscale.cpu().contiguous(),
               meta=dict(rows=VOCAB, cols=HIDDEN, residual_cols=Nres, bits=4.0, effective_bpw=5.0,
                         residual_scale='hessian_weighted_cal_mix'))
    dst = C.WORK / 'heads141' / 'lm_head_col128_res.safetensors'
    tmp = C.WORK / 'heads141' / '.lm_head_col128_res.safetensors.tmp'
    save_struct_safetensors(tmp, obj, metadata={'model_family': 'nemotron_h'}); os.replace(tmp, dst)
    got = load_struct_safetensors(dst)
    tb = int(got['packed'].numel()*2 + got['su'].numel()*2 + got['sv'].numel()*2 + 4 + got['signs'].numel() + got['rscale'].numel()*2)
    assert tb == 220_468_484, tb
    rec = dict(kind='head141', tensor_bytes=tb, base_bytes=int(base['packed'].numel()*2+base['su'].numel()*2+base['sv'].numel()*2+4),
               signs_bytes=int(got['signs'].numel()), rscale_bytes=int(got['rscale'].numel()*2),
               residual_cols=Nres, base_mse=base_mse, residual_mse=res_mse,
               mse_reduction_pct=round(100.0*(1.0-res_mse/max(base_mse,1e-30)), 3),
               rscale_mean=float(got['rscale'].float().mean().item()),
               sha256=_sha256_file(dst), wall_s=round(time.time()-t0, 1))
    C.append(out, rec)
    print('HEAD141 DONE', json.dumps({k: rec[k] for k in ('tensor_bytes','mse_reduction_pct','rscale_mean','wall_s')}), flush=True)

if __name__ == '__main__':
    main()
