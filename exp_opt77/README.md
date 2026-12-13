# exp_opt77 — Infinity-Cache Codebook Bake-Off + Strictly-Packed Real-Layer Test

## Part 1 — N(0,1) bake-off (G_test 4096x4096 seed123, H=I; fit on separate G_train)
All SQNR/RMS reconstructed strictly from packed representations. LUT MB = MiB fp16.

| bench | codebook | SQNR dB | RMS % | LUT MB | bpw (coding) |
|---|---|---|---|---|---|
| B0 raw (beta=1) | C_old 65536x8 | 10.353 | 30.364 | 1.0 | 2.000 |
| B0 + beta* | C_old | 10.362 | 30.333 | 1.0 | 2.000 |
| B1a centered | E8_exact 65536 lowest-norm (Delta .979) | 10.388 | 30.242 | 1.0 | 2.000 |
| B1a shifted+.25 | E8+c0 (Delta .979) | 10.388 | 30.242 | 1.0 | 2.000 |
| B1b | E8_Lloyd 1MB (2ep x 20M, active .884) | 10.378 | 30.275 | 1.0 | 2.000 |
| B2 SF_VQ16 | sign-factored 65536x16 (4ep x 20M, active 1.000) | **10.473** | 29.945 | 2.0 | 2.000 |
| B2 SF_VQ12 | sign-factored 4096x12 (active 1.000) | 10.313 | 30.502 | 0.094 | 2.000 |
| B3a Sphere4 (32D, theory) | shell-sum <=32 (62.83 bits) | 11.168 | 27.643 | 8.0 LUT | 2.000 |
| B3a Sphere8 (64D, theory) | shell-sum <=64 (127.84 bits) | 11.497 | 26.618 | 8.0 LUT | 2.000 |
| B3b Pool4 (practical) | 64 modes x uint64, Delta 1.0825 | 9.912 | 31.945 | 8.0 | 2.000 |

Findings:
- B0 baseline confirmed exactly (10.353/30.364 raw).
- Exact E8 (centered or +.25 coset — identical by symmetry) beats C_old by only
  +0.035 dB; Lloyd from exact init is a wash (10.378; scale grid-edge artifact
  s=0.8 x beta=1.2754 ~= 1.02 effective). 8-D 16-bit Gaussian VQ is saturated ~10.39.
- **SF_VQ16 is the best practical codebook: 10.473 (+0.120 over B0-raw)** — sign
  factoring gives exact NN over 4.29B signed points. Still below the +0.20 dB bar.
- B3a confirms the shaping ceiling: Sphere4 11.168 / Sphere8 11.497 dB (shell
  counts via 240*sigma_3(k) convolution; Smax=32/64). Practical Pool4 captures
  none of it (9.912): 64 fixed modes at Sigma=58 bits + clamping lose ~1.25 dB
  vs the shell bound — mode-set restriction dominates. B3c not triggered (<=10.75).
- Conway-Sloane Q_E8 verified exact vs brute force (never worse; rank hash exact).
  Pool4 pack/unpack round-trip exact (0 mismatches); encode 11.4s / 524288 groups.

Bugs found & fixed (honest log): assign_chunked took argmax(dot) before the
-|c|^2 term (SF starvation 4.5% active -> fixed scoring, 100% active);
fit_beta fp16 overflow ((Q*Q).sum() in fp16 -> beta=0); Sinkhorn su composition;
rot_hessian76 diag order; mrms76 sv placement. All verified post-fix.

**Test 2b eligibility: FAILED.** Best practical O(1) codebook SF_VQ16 = +0.120 dB
< +0.20 dB threshold (B3a numbers are theoretical shell bounds, not packable
bitfield formats). Test 2b therefore NOT run, per spec gate.

## Part 2 — Real-layer Stage 1 (5 modules, exp76 M1 layout, P4 3G1L_P322)
Test 2a: per-module smallest damp_rel in [.02,.05,.1,.25,.5] with iter0 RMS<=32.5%
(no H_eval peeking); Dc(a15,cap8) only if H_cal beats Dc-off AND RMS<=32.5%.
All metrics on W_unpacked (parity vs W_bcd). Packed bpw: 2.00749 (sv on, Dc off,
model-wide nominal); 2.01055 if Dc stored for all.

| module | damp | Dc | iter0 evl (rms) | **2a W_unpacked evl** (rms,maxd) | parity | BCD_s | exp76 evl | EXL3 evl (D) |
|---|---|---|---|---|---|---|---|---|
| L0 k | 0.50 | off | 25.244 (.323) | **25.257** (.335,.081) | 0.0 | 1.21 | 25.331 | 25.900 (-0.64) |
| L1 q | 0.50 | off | 25.589 (.320) | **26.499** (.333,.065) | 0.0 | 1.78 | 26.651 | 27.045 (-0.55) |
| L1 gate | 0.10 | off | 41.333 (.317) | **42.181** (.321,.056) | 0.0 | 3.34 | 41.858 | 42.230 (-0.05) |
| L1 down | 0.50 | off | 20.319 (.329) | **19.216** (.332,.182) | 0.0 | 2.05 | 19.816 | 17.987 (+1.23) |
| L35 down | 0.10 | **on** | 23.478 (.320) | **22.526** (.323,.622) | 6.0e-4 | 4.48 | 22.314 | 23.480 (-0.95) |

Notes: damp scans (iter0 RMS by damp .02/.05/.1/.25/.5): L0k .395/.372/.355/.335/.323;
L1q .392/.367/.349/.330/.320; L1gate .343/.326/.317/.310/.307; L1down .410/.381/.362/.342/.329
(0.5 still >.325 — chosen as min-RMS fallback, BCD checkpoint kept final RMS .332);
L35 .347/.329/.319/.311/.308. Dc(a15) rejected on L0k/L1q/L1gate/L1down (cal worse
or RMS>.325; L1down Dc RMS .628 catastrophic), accepted only L35down (cal +0.00x,
RMS .320) where parity 6.0e-4 shows real Dc fp16 rounding. 2a vs exp76: L1gate
+0.32 (42.18 vs 41.86), L35 +0.21 (22.53 vs 22.31, Dc on), L1down -0.60 (P4 vs P5),
attn ~equal. Beats EXL3 on 1/5 (L1down). Test 2b: **not run — ineligible** (above).

Artifacts: scripts/{e8lib77,bakeoff77,bakeoff77b,diag77,smoke77,dbg77*}.py;
results/{bakeoff77,bakeoff77b,diag77}.jsonl; work/{E8_exact,E8_lloyd,Cpos16,Cpos12,E8_LUT,pool4_modes,packed2a_*}.pt.
