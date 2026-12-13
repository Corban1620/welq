# exp_opt74 — Bit-Budget Audit of bcd_v71 + Strictly-Packable GH-BCD Stage 1

Verdict up front: **Stage 1 gate FAILS** (parity leg passes 10/10; SQNR, RMS and
runtime legs fail). No Stage 2 run. The packed 2.0106 bpw format is real and
parities exactly — but strictly-packable BCD cannot reproduce exp72/73 quality:
the HF-domain per-block scale freedom is exactly where the gains live.

## Part 1 — Exact code audit (exp71/72/73 sources)

### iter0 dequantization (diag60.quantize_incoh_mode + incoh.regularize_sign + exp55 Dc wrapper)
Engine orientation Wt [k=in, n=out]; Dc [k] over input rows (cap15, alpha .25):
```
forward: x = Ws*dout[None,:]; sv_pre=(block_rms(x,0)/mean) [1,n]; x/=sv_pre
         x = Had1(x); x*=din[:,None]; su_pre=block_rms(x,1) [k,1]; x/=su_pre
         x = Had0(x); x/=g (scalar e8p_g_scale); LDLQ-encode blocks of 8 along cols -> idx
inverse: y = Had0(C[idx]); y *= su_pre; y *= din; y = Had1(y); y *= sv_pre; y *= dout
         refit_gpu: y *= c[None,:] (cols), y *= r[:,None] (rows), 2 rounds
         su2 = su_pre*r_total [k,1]->[M],  sv2 = sv_pre*c_total [1,n]->[N]   (M=k=input, N=n=output)
dequant: W_engine = ( Had1( din * su2 * Had0(C[idx]) ) * sv2 * dout ) / Dc
```
Had0/Had1 = block-128 orthonormal Sylvester Hadamards (cslq.quantize.preapply_had).
**su2 sits INSIDE between H_L=Had0 and H_R=Had1; sv2 sits OUTSIDE H_R; Dc [M=input]
outermost.** (User notation "Dc[N]" only matches under HF naming M=out,N=in.)
g is folded into refit scales (verified: packed decode without g matches dense
iter0 to <=6.1e-4, exp73 Part 4).

### bcd_v71 update (fastbcd71.py, HF orientation Wm [out,in])
Per (row, block jj) visit, recomputed on the fly and **never stored**:
```
cstar = Eb + Gb @ invs[bi]                       # [M,8] Newton target
s     = (RMS(cstar,dim=1)/crms).clamp_min(1e-8)  # [M] PER-ROW-PER-BLOCK-VISIT scalar
q     = s * C[best_idx];  dc = q - Eb;  if dJ<0: What[:,b:b+8] += dc   (block becomes s*C[best] exactly)
```
So: per-block scale, shape **[M] per visit** (equivalently an [M,N//8] array if
materialized — it is NOT stored, NOT in any packed artifact). Untouched blocks
keep iter0 lattice values; touched blocks are s*C[best] in HF space.

### True effective bpw of exp72/exp73
**Not 2.0106.** Reconstructing model_v73 from packed form would require, per
BCD-accepted (row,block): HF index (16b) + scale s fp16 (16b) = 32b/8 weights.
Acceptance mask/indices/scales were never saved, so the exact value is
**unrecoverable from artifacts**; bounds: **(2.0106, 6.0106] bpw** (lower bound
strict because BCD changed every matrix, L1 RMS diff 0.23-0.42 vs iter0; upper
bound = all blocks accepted). As shipped, v73 is a BF16 imprint (16 bpw file).

### Why exp73 Part 4 diff was 0.079..0.447
Packed decode = iter0 lattice point. Imprint = iter0 + sum of accepted BCD
replacements (s*C[best]-prev) in HF space. Diff = BCD delta (packed<->iter0
measured <=6.1e-4 = fp16 scale rounding; the 0.079..0.447 is pure BCD delta).

## Part 2 — bcd_v74_packed design (scripts/packed74.py)
Branch resolution: su2 inside H_L/H_R, sv2 outside H_R => implemented the
branch-2 folding in encoded domain: scales/signs/Dc frozen inside linear decode
operator phi(D)=A_r * Had1(Had0(D)) * s_c (A_r=su2*din/Dc, s_c=sv2*dout); BCD
updates ONLY idx. Exact transformed Hessian: Henc=Had0^T(A H A)Had0 (diag +
128-row-block off-diags HencB), column metric Mc=Had1^T diag(s_c^2) Had1
(8x8 diagonal blocks). Per block: exact dJ = h_r*(d^T Mc d) + d.G_block
(verified vs brute force, debug74.py). Sequential jj with exact global dG
updates (verified relerr ~1e-5, debug74c). **Jacobi-within-jj across H-coupled
encoded rows explodes** (exact search: 95% isolated-improving yet J x1e5,
debug74f) — acceptance therefore also requires a block-local Cauchy-Schwarz
cross-talk margin (superset-safe), plus pass-level exact-J and RMS reverts.
iter0: strict fp32 grams + damping base floor 0 (exp73 fix). 1D refit ablation:
post-hoc refit on L0k/L1q/L1k changes SQNR <=0.002 dB (scales already at refit
fixed point; between-pass hook never triggered because pass0 RMS-reverts).

## Part 3 — 10-module diagnostic (results/diag74.jsonl; metrics on W_unpacked)
H_eval SQNR unless noted. Parity = max|W_unpacked - W_bcd| (fp32 scales).

| module | iter0 evl (rms) | W_unpacked evl/cal (rms, maxd) | parity | BCD_sec | imprint73 evl | EXL3 evl |
|---|---|---|---|---|---|---|
| L0 q | 24.232 (.3877) | 24.232/25.007 (.3877,.1417) | 2.7e-4 | 3.22 | 24.815 | 24.833 |
| L0 k | 25.286 (.3869) | 25.286/26.096 (.3869,.1094) | 2.8e-4 | 0.73 | 26.710 | 25.900 |
| L1 q | 26.563 (.3723) | 26.563/26.981 (.3723,.1243) | 1.6e-4 | 2.40 | 27.354 | 27.045 |
| L1 k | 26.814 (.3691) | 26.814/27.248 (.3691,.1495) | 1.5e-4 | 0.58 | 27.570 | 27.284 |
| L1 gate | 40.723 (.2717) | 40.791/41.037 (.2722,.1424) | 2.4e-4 | 8.46 | 43.692 | 42.230 |
| L2 gate | 40.594 (.3059) | 40.854/41.075 (.3071,.3627) | 3.1e-4 | 8.88 | 44.634 | 42.199 |
| L3 gate | 37.196 (.2798) | 37.251/37.487 (.2802,.1413) | 2.7e-4 | 8.42 | 39.782 | 38.132 |
| L1 down | 16.638 (.3386) | 16.638/18.642 (.3386,.8069) | 7.4e-4 | 4.55 | 19.986 | 17.987 |
| L2 down | 17.287 (.3081) | 17.287/18.803 (.3081,.5966) | 3.8e-4 | 3.62 | 19.985 | 18.339 |
| L35 down | 22.964 (.3755) | 22.964/25.424 (.3755,.2859) | 4.1e-4 | 9.45 | 24.342 | 23.480 |

Packed BCD gains over its own iter0: +0.00..+0.26 dB (gates only; attn/downs
RMS-revert to iter0). HF BCD (imprint73) gains +0.6..+3.9 dB over same iter0s.

## Stage 1 gate verdict
- Parity <=1e-3 all 10: **PASS** (max 7.43e-4). Zero hidden scales confirmed.
- SQNR beats EXL3 >=8/10 incl. L0k/L1q/L1k/L1down/L35down: **FAIL (0/10)**.
- RMS <=33.5% all: **FAIL** (L0q .388, L0k .387, L1q .372, L1k .369, L1down .339, L35 .376).
- BCD_sec <=6.5s gate/down: **FAIL** (gates 8.4-8.9s, L35down 9.45s).
=> **No Stage 2.** Structural conclusion: at strict 2.0106 bpw, encoded-domain
BCD with frozen 1D scales is near-no-op (LDLQ iter0 already locally optimal;
safe Jacobi acceptance ~0 blocks; exact Gauss-Seidel per-row too slow).
Beating EXL3 in packed form needs a better iter0 (e.g. floor0 already helps:
L0k 20.74->25.29 evl... cal 26.10) or acceptance of per-block scale cost.
Note floor-0 iter0 RMS inflation (0.37-0.39 on attn) breaks the RMS leg by
itself — rung selection by RMS would trade SQNR back.

Artifacts: scripts/{packed74,diag74,debug74*,refit74}.py; results/{diag74.jsonl,refit74.json}; work/{grams74.pt,packed_*.pt}.
