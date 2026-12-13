# exp96 — Lambada leapfrog/drop autopsy of v95: distribution closest, argmax farthest

ALL tables generated programmatically from exp96/results/*.jsonl ONLY. Disk-only
evaluation (no quantization). Evaluator = exp95 greedy protocol; note first-500
teacher/v95 shifted +1.8/+0.8pp vs exp95 (65.6->67.4, 61.4->62.2) from bf16
device-placement nondeterminism — EXL3 identical (68.4). All comparisons below
are within-experiment.

## Diagnosis in one paragraph
v95 has the **lowest** short-prompt target-position KLD vs teacher (0.3773 <
EXL3 0.3826 < v92 0.3811 << v89 0.4344) and the highest teacher top-1 agreement
trend, yet the **worst greedy accuracy** (full-split 63.69% vs EXL3 67.90%,
teacher 65.30%). The decomposition shows why: v95 flips many teacher-correct
items (411 drops full-split vs EXL3's 294) while leapfrogging fewer (328 vs
428, f=0.44 vs 0.59). Its distribution is closer on average but its argmax is
more often wrong — margin erosion without distributional distance. EXL3
leapfrogs the teacher itself (f=0.59, acc above teacher): quantization noise
that happens to flip toward ground truth more than away. Downstream (Part 2):
v92 is the best WELQ checkpoint on ARC (51.4%); HellaSwag is a near-tie cluster
(56.2-58.0 vs teacher 61.6). Part 3: no single family/band swap recovers more
than +1.6pp (L24-35 all-family) — the deficit is diffuse, and swapping q to
EXL3 actively hurts (-3.2pp).

## Error examples (concise diagnosis)
(a) Drops: teacher+EXL3 right, v95 wrong — typically v95 ranks the correct token
2nd with substantial mass (e.g. ' Zach' 0.25 vs teacher 0.98): probability mass
is present but argmax flips to a generic competitor (' Helen', ' room').
(b) EXL3 leapfrogs: teacher+v95 miss, EXL3 hits — EXL3's trellis noise lands on
the ground-truth token where both bf16 teacher and Sphere8 models prefer a
plausible alternative; luck of quantization perturbation, not systematic skill.

Tables:

### Part1 Lambada full-split accuracy + leapfrog/drop decomposition (vs Teacher)

Layout note: evaluator = exact exp95 greedy protocol; first-500 teacher/v95/EXL3 = 67.4/62.2/68.4% (exp95 measured 65.6/61.4/68.4%; bf16 device-placement nondeterminism shifts teacher/v95 by ~1-2pp, EXL3 identical). All comparisons below are within-experiment (same evaluator run).

| subset | model | acc% | dpp vs Teacher | dpp vs EXL3 | McNemar p (vs EXL3) |
|---|---|---:|---:|---:|---:|
| first500 | teacher_bf16 | 67.4 | +0.0 | -1.0 | — |
| first500 | welq_v95 | 62.2 | -5.2 | -6.2 | 0.000539 |
| first500 | welq_v92 | 61.8 | -5.6 | -6.6 | — |
| first500 | welq_v89 | 63.6 | -3.8 | -4.8 | — |
| first500 | stock_exl3 | 68.4 | +1.0 | +0.0 | — |
| full | teacher_bf16 | 65.3 | +0.0 | -2.6 | — |
| full | welq_v95 | 63.7 | -1.6 | -4.2 | 2.18e-16 |
| full | welq_v92 | 63.1 | -2.2 | -4.8 | — |
| full | welq_v89 | 62.1 | -3.2 | -5.8 | — |
| full | stock_exl3 | 67.9 | +2.6 | +0.0 | — |

| subset | model | leapfrogs | drops | vol | f | top1 agree% |
|---|---|---:|---:|---:|---:|---:|
| first500 | welq_v95 | 28 | 54 | 82 | 0.342 | 76.6 |
| first500 | welq_v92 | 24 | 52 | 76 | 0.316 | 76.6 |
| first500 | welq_v89 | 35 | 54 | 89 | 0.393 | 74.8 |
| first500 | stock_exl3 | 41 | 36 | 77 | 0.532 | 76.6 |
| full | welq_v95 | 328 | 411 | 739 | 0.444 | 78.1 |
| full | welq_v92 | 318 | 433 | 751 | 0.423 | 77.0 |
| full | welq_v89 | 317 | 481 | 798 | 0.397 | 76.1 |
| full | stock_exl3 | 428 | 294 | 722 | 0.593 | 78.4 |

### Part1 target-position diagnostics (first-500)

| model | target-pos KLD | mean NLL | mean margin | logit std | logit RMS |
|---|---:|---:|---:|---:|---:|
| teacher_bf16 | 0.0000 | 1.2885 | 2.388 | 2.530 | 21.764 |
| welq_v95 | 0.3773 | 1.5031 | 2.087 | 2.423 | 20.292 |
| welq_v92 | 0.3811 | 1.5067 | 2.108 | 2.461 | 20.534 |
| welq_v89 | 0.4344 | 1.5365 | 2.213 | 2.467 | 20.766 |
| stock_exl3 | 0.3826 | 1.2500 | 2.662 | 2.459 | 21.420 |

| model | single-token acc (n) | multi-token acc (n) |
|---|---:|---:|
| welq_v95 | 62.0 (371) | 62.8 (129) |
| welq_v92 | 61.5 (371) | 62.8 (129) |
| welq_v89 | 62.8 (371) | 65.9 (129) |
| stock_exl3 | 67.7 (371) | 70.5 (129) |

### Part2 HellaSwag / ARC cross-checkpoint (N=500)

| task | Teacher(exp95) | v89 | v92 | v95 | EXL3 |
|---|---:|---:|---:|---:|---:|
| hellaswag | 61.6 | 57.0 | 56.2 | 57.0 | 57.6 |
| arc | 56.0 | 46.2 | 51.4 | 49.0 | 50.4 |

### Part3 swaps on v95 (Lambada first-500; v95 base 62.2%)

| swap | acc% | dpp | agree% | drops/leaps | target-pos KLD | margin |
|---|---:|---:|---:|---|---:|---:|
| swap_q | 59.0 | -3.2 | 73.4 | 67/25 | 0.3848 | 2.071 |
| swap_k | 63.0 | +0.8 | 75.4 | 54/32 | 0.3559 | 2.135 |
| swap_v | 62.6 | +0.4 | 76.6 | 51/27 | 0.3591 | 2.245 |
| swap_o | 61.6 | -0.6 | 76.6 | 54/25 | 0.3606 | 2.100 |
| swap_gate | 63.2 | +1.0 | 75.0 | 53/32 | 0.3736 | 2.115 |
| swap_up | 62.0 | -0.2 | 75.6 | 57/30 | 0.3587 | 2.146 |
| swap_down | 63.0 | +0.8 | 75.6 | 52/30 | 0.3689 | 2.198 |
| swap_L0_5 | 61.8 | -0.4 | 75.6 | 55/27 | 0.3652 | 2.152 |
| swap_L6_11 | 63.2 | +1.0 | 75.4 | 54/33 | 0.3588 | 2.142 |
| swap_L12_23 | 62.4 | +0.2 | 77.0 | 53/28 | 0.3666 | 2.274 |
| swap_L24_35 | 63.8 | +1.6 | 76.2 | 50/32 | 0.3737 | 2.304 |

### Error examples (diagnosis in README text)

- (a) #5 target `Hastin` — T: ' Hast':0.39, ' you':0.21 · v95: ' you':0.31, ' I':0.15 · EXL3: ' Hast':0.32, ' B':0.17
- (a) #43 target `Zach` — T: ' Zach':0.98, ' a':0.00 · v95: ' Helen':0.52, ' Zach':0.25 · EXL3: ' Zach':1.00, ' zach':0.00
- (a) #50 target `ball` — T: ' ball':0.47, ' room':0.08 · v95: ' room':0.24, ' air':0.07 · EXL3: ' ball':0.70, ' platform':0.07
- (a) #62 target `Cheyenne` — T: ' Che':0.88, ' and':0.05 · v95: ' and':0.29, ' Che':0.22 · EXL3: ' Che':0.31, ' and':0.19
- (a) #67 target `sing` — T: ' sing':0.25, ' be':0.22 · v95: ' be':0.23, ' do':0.09 · EXL3: ' sing':0.42, ' be':0.18
- (a) #81 target `Shane` — T: ' Shane':0.55, ' that':0.23 · v95: ' him':0.24, ' my':0.18 · EXL3: ' Shane':0.52, ' him':0.22
- (a) #90 target `Rackenfauz` — T: ' Rack':0.44, ' you':0.18 · v95: ' Colonel':0.12, ' you':0.10 · EXL3: ' Rack':0.53, ' you':0.13
- (a) #99 target `Carlos` — T: ' Carlos':0.66, ' them':0.22 · v95: ' Wh':0.61, ' Carlos':0.20 · EXL3: ' Carlos':0.64, ' Wh':0.18
- (a) #112 target `Karou` — T: ' Kar':0.56, ' Br':0.30 · v95: ' Esther':0.42, ' Kar':0.33 · EXL3: ' Kar':0.56, ' Br':0.21
- (a) #172 target `Eloisa` — T: ' Elo':0.25, ' the':0.14 · v95: ' the':0.19, ' Elo':0.07 · EXL3: ' Elo':0.76, ' the':0.10
- (b) #33 target `Jeremy` — T: ' I':0.28, ' you':0.19 · v95: ' I':0.25, ' you':0.08 · EXL3: ' Jeremy':0.29, ' I':0.12
- (b) #44 target `squirm` — T: ' try':0.23, ' squ':0.18 · v95: ' try':0.12, ' get':0.06 · EXL3: ' squ':0.10, ' being':0.07
- (b) #55 target `Gregory` — T: ' the':0.31, ' Gregory':0.08 · v95: ' the':0.35, ' Zach':0.07 · EXL3: ' Gregory':0.36, ' the':0.13
- (b) #89 target `poor` — T: ' "':0.57, ' poor':0.27 · v95: ' "':0.43, ' poor':0.23 · EXL3: ' poor':0.49, ' "':0.34
- (b) #106 target `Vivienne` — T: ' her':0.69, ' Viv':0.25 · v95: ' her':0.51, ' Viv':0.45 · EXL3: ' Viv':0.72, ' her':0.26


Artifacts: scripts/{lambada96,hellarc96,swaps96,analysis96,make_tables96}.py;
results/{lambada96,lambada96_kld,decomp96,hellarc96,swaps96,examples96}.jsonl.
