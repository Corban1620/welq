# exp82 — Universal blk4096 check + proactive damp -> gated Stage 2 (NOT triggered)

**Stage 1 gate: FAIL on SQNR win-count only** (8/10 core <9; L0q -0.011 dB,
L35down -0.356 dB). Parity, RMS, runtime, bpw legs PASS. Stage 2 not run.

Config selected by mini-ablation: InitB-K17sub, mult 1.04, BCD P4a
[0.45,0.20,0.08,0.03] 3G1L + proactive damp (adopted), blk128 for attn_qkv
and mlp_gu families, blk4096 for o_down, Dc(a12,cap6) conditional per module
(accepted on none in Step 2 final config except none — L35/L16o/L23down Dc
tests rejected by RMS/cal rule; L23down Dc was accepted in mini VarB but in
Step2 Dc test at blk4096/damp* it did not pass cal+RMS rule), post-BCD su refit.

Step 0 (exp81 ground truth, diag80.jsonl verbatim): core wins 9/10, RMS max
.3344, BCD max 6.16s, parity 0.0 (Dc off), L35down 22.701/.3172 BCD 6.16s.

Mini-ablation findings: blk4096 vs blk128 tied on q/gate/up (-0.02..-0.15 dB
for 4096; families keep blk128 except o_down locked 4096 from exp81).
Proactive damp: L1down 6.06->4.93s (evl +0.05), L2down 6.05->4.92s (evl -0.02)
— adopted. Paired exchange (exp81) already rejected; not retested.

Gate tally (core 10): parity PASS (bit_error 0.0 all, bpw 2.00629 <=2.009);
RMS PASS 10/10 (max .3350); BCD_s PASS 10/10 core (max 4.95s; projected
252-matrix BCD ~13.0 min <=14.0); SQNR FAIL (wins 8/10 <9 — L0q -0.011 and
L35down -0.356 losses; mean14 +0.665 PASS, L35>=-0.80 PASS).
Spots (not gated): all four lose narrowly (-0.04..-0.79).

Tables below generated programmatically from diag82.jsonl/step1_82.jsonl
(scripts/make_tables82.py; delta asserted consistent per row).

### Step 1 mini-ablation (blk128 vs blk4096 by family; proactive on downs)

| module | blk128 evl (rms) | blk4096 evl (rms) | delta4096-128 |
|---|---|---|---|
| L0.q_proj | 24.817 (0.3295) | 24.801 (0.3280) | -0.016 |
| L1.q_proj | 27.164 (0.3299) | 27.030 (0.3233) | -0.134 |
| L1.gate_proj | 42.917 (0.3122) | 42.766 (0.3091) | -0.151 |
| L7.up_proj | 13.035 (0.3136) | 13.022 (0.3137) | -0.013 |
| L16.gate_proj | 18.468 (0.3227) | 18.435 (0.3224) | -0.033 |

Proactive-damp on downs (blk4096):

| module | no-proactive evl (BCD_s) | proactive evl (BCD_s) |
|---|---|---|
| L1.down_proj | 21.371 (6.06s) | 21.421 (4.93s) |
| L2.down_proj | 22.234 (6.05s) | 22.217 (4.92s) |

### Step 2 — 14-module Stage 1 (verified from diag82.jsonl)

| module | blk | damp | Dc | iter0 evl (rms) | W_unpacked evl/cal (rms, maxd) | D vs EXL3 | parity | iter0_s | BCD_s |
|---|---|---|---|---|---|---|---|---|---|
| L0.q_proj | 128 | 0.2 | False | 24.523 (0.3255) | 24.822/25.526 (0.3278,0.137) | -0.011 | 0e+00 | 1.3 | 1.74 |
| L0.k_proj | 128 | 0.2 | False | 25.631 (0.3256) | 25.909/26.660 (0.3282,0.057) | +0.009 | 0e+00 | 1.2 | 1.11 |
| L1.q_proj | 128 | 0.2 | False | 26.631 (0.3237) | 27.166/27.538 (0.3299,0.080) | +0.121 | 0e+00 | 1.3 | 1.55 |
| L1.k_proj | 128 | 0.2 | False | 26.879 (0.3236) | 27.440/27.839 (0.3300,0.055) | +0.156 | 0e+00 | 1.2 | 1.08 |
| L1.gate_proj | 128 | 0.05 | False | 40.195 (0.3141) | 42.917/43.275 (0.3122,0.063) | +0.687 | 0e+00 | 1.7 | 3.29 |
| L2.gate_proj | 128 | 0.05 | False | 34.096 (0.3138) | 43.505/43.876 (0.3146,0.224) | +1.306 | 0e+00 | 1.7 | 3.27 |
| L3.gate_proj | 128 | 0.05 | False | 37.749 (0.3122) | 38.869/39.242 (0.3098,0.065) | +0.737 | 0e+00 | 1.7 | 3.25 |
| L1.down_proj | 4096 | 0.38 | False | 20.881 (0.3224) | 21.461/23.809 (0.3336,0.101) | +3.474 | 0e+00 | 4.8 | 4.95 |
| L2.down_proj | 4096 | 0.38 | False | 21.579 (0.3221) | 22.272/24.259 (0.3332,0.081) | +3.933 | 0e+00 | 4.8 | 4.93 |
| L35.down_proj | 4096 | 0.05 | False | 23.211 (0.3172) | 23.124/24.459 (0.3138,0.118) | -0.356 | 0e+00 | 4.8 | 4.94 |
| L16.o_proj | 4096 | 0.15 | False | 13.701 (0.3266) | 13.900/14.472 (0.3255,0.053) | -0.223 | 0e+00 | 1.3 | 1.55 |
| L7.up_proj | 128 | 0.05 | False | 12.817 (0.3204) | 13.058/13.626 (0.3119,0.099) | -0.254 | 0e+00 | 1.7 | 3.31 |
| L16.gate_proj | 128 | 0.1 | False | 18.260 (0.3229) | 18.477/18.902 (0.3219,0.112) | -0.136 | 0e+00 | 1.7 | 3.29 |
| L23.down_proj | 4096 | 0.2 | False | 14.280 (0.3253) | 14.475/15.029 (0.3261,0.063) | -0.103 | 0e+00 | 4.8 | 4.94 |

Gate tally: core_wins=8/10 mean14_delta=+0.667 L35_delta=-0.356 rms_ok=14/14 sec_ok=14/14 parity_ok=14/14 projected_BCD_min=12.96

Stage 2 NOT triggered (gate leg 4 fails on win count). Remaining gaps are
narrow: L0q (-0.011 dB, coin-flip), L35down (-0.356 dB; Dc at blk4096 gives
cal +2.4 dB but iter0 RMS .38-.43 fails the <=32.8% rule). All other legs pass
with margin (BCD <=4.95s everywhere, RMS <=.3350, parity exact 0.0).

Artifacts: scripts/{packed82,diag82_step1,diag82,make_tables82}.py;
results/{step1_82,diag82}.jsonl + selection/bpw/tables; work/packed_*.pt.
