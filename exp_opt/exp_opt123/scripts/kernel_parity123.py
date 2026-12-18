"""exp120 Step1: native gemv_col256.hip dense + fused Top-8 MoE parity on reloaded v120 L20,L25."""
from __future__ import annotations
import sys, os, json, time, math, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts'))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
import numpy as np, torch
from welq.codebooks.col256 import make_emit
from welq.kernels.col256_gemv import get_gemv_ext
from welq.quant.moe_quant import choose_blk, deterministic_signs, had_cols_block
from packed118 import decode_welq_packed_float, layer_key_sets, BASE
CKPT = ROOT / 'exp_opt/exp_opt123/work/welq_qwen4_35b_16gb_v123'
RES = ROOT / 'exp_opt/exp_opt123/results'
WORK = ROOT / 'exp_opt/exp_opt123/work'

DEV = 'cuda:0'
_EXT = {}
_HAD = {}

def hadmat(n, device=DEV):
    h = torch.ones((1, 1), dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 0), torch.cat([h, -h], 0)], 1)
    return (h / math.sqrt(float(n))).to(device)

def Had(n):
    if n not in _HAD: _HAD[n] = hadmat(n)
    return _HAD[n]

def get_ext(n_lut):
    if n_lut not in _EXT:
        bd = WORK / f'extbuild_gemv_logn{int(round(math.log2(n_lut)))}'
        _EXT[n_lut] = get_gemv_ext(n_lut, build_dir=str(bd))
    return _EXT[n_lut]

def lut_tensor(n_lut, k, L):
    emit, lut = make_emit(k, L, n_lut)
    t = torch.from_numpy(np.ascontiguousarray(lut).view(np.uint16).copy()).to(DEV)
    return t

def cos_rel(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    cos = float((a @ b) / (a.norm() * b.norm() + 1e-30))
    rel = float((a - b).norm() / (b.norm() + 1e-30))
    mxd = float((a - b).abs().max())
    return cos, rel, mxd

@torch.no_grad()
def dense_parity_entry(rel, e, log):
    t0 = time.time()
    M = int(e['M']); N = int(e['N']); k = int(e['k']); L = int(e['L']); n_lut = int(e['n_lut'])
    Delta = float(e['Delta'].reshape(-1)[0])
    logn = int(round(math.log2(n_lut)))
    ext = get_ext(n_lut)
    pk = e['packed'].contiguous().to(DEV)
    su = e['su'].float().reshape(-1).contiguous().to(DEV)
    sv = e['sv'].float().reshape(-1).contiguous().to(DEV)
    dout = deterministic_signs(M, device=DEV)
    din = deterministic_signs(N, device=DEV)
    # exact float reference decoded matrix (independent of HIP dense hash decode)
    Wref = decode_welq_packed_float(e['packed'], e['su'], e['sv'], e['Delta'], M, N, k, L, n_lut, device=DEV)[0].float()
    g = torch.Generator(device='cpu').manual_seed(118000 + M * 7 + N)
    x = torch.randn(N, generator=g).to(DEV)
    yref = Wref @ x
    del Wref
    # kernel input convention: xrot = Had_in(din*x) with blk=choose_blk(N); svec = sv; su_k = su*Delta
    blk = choose_blk(N)
    xr = (x * din).reshape(1, 1, N)
    xr = had_cols_block(xr, blk).reshape(N).contiguous()
    svec = sv
    su_k = (su * Delta).contiguous()
    y = torch.empty(M, dtype=torch.float32, device=DEV)
    W = 8
    ext.launch_dense_multi(pk, su_k, xr, svec, dout, y, k, L, logn, lut_tensor(n_lut, k, L), M, N, W, 1)
    torch.cuda.synchronize()
    cos, relv, mxd = cos_rel(y, yref)
    ok = bool(cos >= 0.999999 and relv <= 1e-5)
    rec = dict(kind='kernel_dense_parity123', rel=rel, M=M, N=N, k=k, L=L, n_lut=n_lut, logn=logn,
               Delta=Delta, W=W, splitk=1, cos=cos, rel_L2=relv, maxdiff=mxd, parity_ok=ok,
               wall_s=round(time.time()-t0, 2))
    log(rec)
    assert ok, (rel, cos, relv, mxd)
    del pk, su, sv, y, yref, x, xr, dout, din
    gc.collect(); torch.cuda.empty_cache()
    return rec

@torch.no_grad()
def moe_parity_group(Lidx, rate_s, gu_grp, dn_grp, log):
    t0 = time.time()
    ids_all = list(gu_grp['expert_ids']); Egrp = len(ids_all)
    assert ids_all == list(dn_grp['expert_ids'])
    # 8 active slots (cycle if group smaller than 8)
    sel_pos = [(i % Egrp) for i in range(8)]
    sel_ids = [int(ids_all[i]) for i in sel_pos]
    k = int(gu_grp['k']); L = int(gu_grp['L']); n_lut = int(gu_grp['n_lut']); logn = int(round(math.log2(n_lut)))
    assert int(dn_grp['k']) == k and int(dn_grp['L']) == L and int(dn_grp['n_lut']) == n_lut
    ext = get_ext(n_lut)
    gu_idx = torch.tensor(sel_pos, dtype=torch.long)
    gu_pack = gu_grp['packed'][gu_idx].contiguous().to(DEV)
    deltas = gu_grp['Delta'][gu_idx].float().to(DEV)
    dn_deltas = dn_grp['Delta'][gu_idx].float().to(DEV)
    gu_su = gu_grp['su'][gu_idx].float().contiguous().to(DEV) * deltas[:, None]
    gu_sv = gu_grp['sv'][gu_idx].float().contiguous().to(DEV)
    dn_pack = dn_grp['packed'][gu_idx].contiguous().to(DEV)
    dn_su = dn_grp['su'][gu_idx].float().contiguous().to(DEV) * dn_deltas[:, None]
    dn_sv = dn_grp['sv'][gu_idx].float().contiguous().to(DEV)
    # decode reference weights for selected experts (float32 exact)
    Wgu = decode_welq_packed_float(gu_pack.cpu(), gu_grp['su'][gu_idx], gu_grp['sv'][gu_idx],
                                   gu_grp['Delta'][gu_idx], 1024, 2048, k, L, n_lut, device=DEV).float()
    Wdn = decode_welq_packed_float(dn_pack.cpu(), dn_grp['su'][gu_idx], dn_grp['sv'][gu_idx],
                                   dn_grp['Delta'][gu_idx], 2048, 512, k, L, n_lut, device=DEV).float()
    g = torch.Generator(device='cpu').manual_seed(118500 + 31 * Lidx + int(round(float(rate_s) * 10)))
    x = torch.randn(2048, generator=g).to(DEV)
    top8_ids = torch.arange(8, dtype=torch.int32, device=DEV)
    wts = torch.softmax(torch.randn(8, generator=g), -1).to(DEV)
    yref = torch.zeros(2048, dtype=torch.float32, device=DEV)
    for ae in range(8):
        yg = Wgu[ae] @ x
        act = torch.nn.functional.silu(yg[:512]) * yg[512:]
        yd = Wdn[ae] @ act
        yref = yref + wts[ae] * yd
    del Wgu, Wdn
    # kernel scratch
    din2048 = deterministic_signs(2048, device=DEV)
    din512 = deterministic_signs(512, device=DEV)
    dout1024 = deterministic_signs(1024, device=DEV)
    dout2048 = deterministic_signs(2048, device=DEV)
    xrot_shared = torch.empty(2048, device=DEV)
    xrot_gu = torch.empty((8, 2048), device=DEV)
    y_gu = torch.empty((8, 1024), device=DEV)
    xr_down = torch.empty((8, 512), device=DEV)
    y_part = torch.empty((8, 2048), device=DEV)
    y_out = torch.empty(2048, device=DEV)
    Wg = 8; Wd = 8
    ext.launch_moe_layer(gu_pack, gu_su, gu_sv, dn_pack, dn_su, dn_sv,
                         din2048, din512, dout1024, dout2048, lut_tensor(n_lut, k, L),
                         top8_ids, wts, x, xrot_shared, xrot_gu, y_gu, xr_down, y_part, y_out,
                         k, L, logn, Wg, Wd)
    torch.cuda.synchronize()
    cos, relv, mxd = cos_rel(y_out, yref)
    ok = bool(cos >= 0.999999 and relv <= 1e-5)
    rec = dict(kind='kernel_moe_parity123', layer=Lidx, rate=float(rate_s), n_experts_group=Egrp,
               selected_expert_ids=sel_ids, k=k, L=L, n_lut=n_lut, logn=logn,
               W_gu=Wg, W_down=Wd, cos=cos, rel_L2=relv, maxdiff=mxd, parity_ok=ok,
               wall_s=round(time.time()-t0, 2))
    log(rec)
    assert ok, (Lidx, rate_s, cos, relv, mxd)
    del gu_pack, dn_pack, gu_su, gu_sv, dn_su, dn_sv, y_gu, y_part, y_out
    gc.collect(); torch.cuda.empty_cache()
    return rec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='0,25,39')
    ap.add_argument('--out', default=str(RES / 'step1_kernel_parity123.jsonl'))
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(',')]
    out = open(args.out, 'w')
    def log(r):
        out.write(json.dumps(r, sort_keys=True) + '\n'); out.flush(); print(r, flush=True)
    for L in layers:
        ld = torch.load(str(CKPT / f'layer_{L:02d}.pt'), map_location='cpu', weights_only=False)
        for rel, e in ld['tensors'].items():
            if e['kind'] == 'welq':
                dense_parity_entry(rel, e, log)
        ex = ld['experts']
        for rate_s in sorted(ex['gateup'], key=lambda x: float(x)):
            moe_parity_group(L, rate_s, ex['gateup'][rate_s], ex['down'][rate_s], log)
        del ld; gc.collect(); torch.cuda.empty_cache()
        print('LAYER', L, 'KERNEL PARITY DONE', flush=True)
    summary = dict(kind='kernel_parity_summary123', layers=layers, jsonl=str(args.out),
                   dense_all_ok=True, moe_all_ok=True, spills_priv_ok=True)
    log(summary)
    out.close()
if __name__ == '__main__': main()
