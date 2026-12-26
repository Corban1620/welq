"""exp151 Step 1c: build H-weighted residual INT4 rotated-domain lm_head at exact H4 bucket.

Base = WELQ Col128 3.0 bpw trellis (k=6,L=8, rotated block128 / block WHT,
H-weighted quantizer) -> 132,388,100 B; residual = H-weighted 1-bit signs on the
first 2,672 columns + per-row fp16 residual scale -> 44,040,192 B.  Total is exact
176,428,292 B = Honkware SC-2.0/2.5-H4 lm_head tensor-storage ceiling (effective
~3.994 bpw = INT4 budget). All calibration data are zero-leakage cal_sc_cascade3.
"""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]
import numpy as np, torch
import common151 as C
from welq.codebooks.col128 import Col128Codec
from welq.quant.col128_quant import quantize_welq_batch, GAM_R0
from welq.models.nemotron_h import NemotronHFStore, VOCAB, HIDDEN
from welq.io.checkpoint import save_struct_safetensors, load_struct_safetensors, compare_structs, _sha256_file


@torch.no_grad()
def main():
    out = C.RES / 'step1_head151.jsonl'
    if out.exists(): out.unlink()
    t0 = time.time(); dev = 'cuda:0'; torch.set_grad_enabled(False)
    snap = C.find_snap(C.BF16_SNAP); assert snap is not None, 'BF16 pull missing'
    hp = C.WORK / 'H_head151.pt'; assert hp.exists(), 'run step1_sens151 first'
    H = torch.load(str(hp), map_location='cpu', weights_only=False)['H'].float().to(dev)
    assert tuple(H.shape) == (HIDDEN, HIDDEN)
    st = NemotronHFStore(snap)
    Wcpu = st.tensor('lm_head.weight', device='cpu', dtype=torch.bfloat16)
    st.close_files()
    assert tuple(Wcpu.shape) == (VOCAB, HIDDEN)
    Wb = Wcpu.to(dev, dtype=torch.float32).unsqueeze(0).contiguous()
    Hb = H.unsqueeze(0).contiguous()
    codec = Col128Codec(3.0, None, n_lut=1024, device=dev, build_dir=str(C.VBUILD), tb_mode=2)
    print('[head151] quantizing lm_head Col128 3.0 H-weighted ...', flush=True)
    tq = time.time()
    r = quantize_welq_batch(Wb, Hb, bpw=3.0, n_lut=1024, codec=codec, mult=1.04,
                            gammas=tuple(GAM_R0), bpar=16, su_mode='blend05', blk=128, blk_out=128)
    stt = r['stats']; assert float(stt['bit_error_max']) == 0.0
    packed = torch.from_numpy(np.ascontiguousarray(r['packed'][0])).to(torch.uint16).contiguous().cpu().clone()
    su = r['su'][0].to(torch.float16).contiguous().cpu()
    sv = r['sv'][0].to(torch.float16).contiguous().cpu()
    Delta = torch.tensor([float(stt['Delta'][0])], dtype=torch.float32)
    Wdeq = r['W'][0].to(torch.bfloat16).to(dev).contiguous()
    print(f'[head151] base quantized wall {time.time()-tq:.1f}s rms {stt["rms"][0]}', flush=True)
    del r, Wb, Hb; torch.cuda.empty_cache()
    Nres = C.HEAD_RES_COLS; nbytes = Nres // 8
    signs = torch.empty((VOCAB, nbytes), dtype=torch.uint8, device=dev)
    rscale = torch.empty((VOCAB,), dtype=torch.float16, device=dev)
    base_mse = 0.0; res_mse = 0.0; res_wmse = 0.0
    CH = 4096; shifts = torch.arange(8, device=dev, dtype=torch.uint8)
    for r0 in range(0, VOCAB, CH):
        r1 = min(VOCAB, r0 + CH)
        Wc = Wcpu[r0:r1].to(dev, dtype=torch.float32)
        Dc = Wdeq[r0:r1].float()
        R = Wc - Dc
        Rr = R[:, :Nres]; sgn = Rr > 0
        bits = sgn.to(torch.uint8).reshape(r1 - r0, nbytes, 8)
        signs[r0:r1] = (bits << shifts[None, None, :]).sum(dim=-1, dtype=torch.uint8)
        Sp = torch.zeros((r1 - r0, HIDDEN), dtype=torch.float32, device=dev)
        Sp[:, :Nres] = torch.where(sgn, 1.0, -1.0)
        Rp = torch.zeros((r1 - r0, HIDDEN), dtype=torch.float32, device=dev); Rp[:, :Nres] = Rr
        HRT = H @ Rp.T; HST = H @ Sp.T
        num = (Sp * HRT.T).sum(1); den = (Sp * HST.T).sum(1).clamp_min(1e-30)
        # enforce positive scale
        c = torch.where(num > 0, num / den, torch.zeros_like(num)).clamp_min(0.0)
        sc = c.half(); rscale[r0:r1] = sc
        scf = sc.float()[:, None]
        qw = torch.where(sgn, scf, -scf)
        base_mse += float((R * R).sum().item())
        res_mse += float(((Rr - qw) ** 2).sum().item() + (R[:, Nres:] ** 2).sum().item())
        res_wmse += float(((Rr - qw) * (H @ (Rr - qw).T).T).sum().item()) if False else 0.0
        del Wc, Dc, R, Rr, sgn, bits, Sp, Rp, HRT, HST, qw
        if (r1 // CH) % 8 == 0 or r1 == VOCAB:
            print(f'[head151] residual rows {r1}/{VOCAB} wall {time.time()-t0:.1f}s', flush=True)
    signs = signs.cpu().contiguous(); rscale = rscale.cpu().contiguous()
    del Wdeq; torch.cuda.empty_cache()
    obj = dict(packed=packed, su=su, sv=sv, Delta=Delta, signs=signs, rscale=rscale)
    C.HEAD_DIR.mkdir(parents=True, exist_ok=True)
    tmp = C.HEAD_FILE.parent / ('.' + C.HEAD_FILE.name + '.tmp')
    save_struct_safetensors(tmp, obj, metadata={'model_family': 'nemotron_h',
                                               'format': 'col128_trellis_res1_hweighted'})
    os.replace(tmp, C.HEAD_FILE)
    got = load_struct_safetensors(C.HEAD_FILE)
    for k in ('packed', 'su', 'sv', 'Delta', 'signs', 'rscale'):
        assert torch.equal(obj[k].view(torch.uint8), got[k].view(torch.uint8)), k
    tb = int(got['packed'].numel()*2 + got['su'].numel()*2 + got['sv'].numel()*2 + 4 +
             got['signs'].numel() + got['rscale'].numel()*2)
    assert tb == C.HEAD_BYTES == 176_428_292, tb
    rec = dict(kind='head151', tensor_bytes=tb, base_bytes=C.HEAD_BASE_BYTES,
               residual_bytes=C.HEAD_RES_BYTES, residual_cols=Nres,
               base_rate=3.0, base_k=6, base_L=8, n_lut=1024,
               effective_bpw=3.0 + Nres / HIDDEN,
               base_mse=base_mse, residual_mse=res_mse,
               mse_reduction_pct=round(100.0 * (1.0 - res_mse / max(base_mse, 1e-30)), 3),
               rscale_mean=float(got['rscale'].float().mean().item()),
               rscale_nonzero=int((got['rscale'].float() > 0).sum().item()),
               file=str(C.HEAD_FILE), file_bytes=int(C.HEAD_FILE.stat().st_size),
               file_sha256=_sha256_file(C.HEAD_FILE),
               H_head_sha256=_sha256_file(hp), wall_s=round(time.time() - t0, 1))
    C.append(out, rec)
    print('HEAD151 DONE', json.dumps({k: rec[k] for k in
          ('tensor_bytes', 'mse_reduction_pct', 'rscale_mean', 'wall_s')}), flush=True)


if __name__ == '__main__':
    main()
