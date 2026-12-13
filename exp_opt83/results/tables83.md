### Head-to-head WT2 (20x1024, 20,460 tokens)

| model | PPL | KLD |
|---|---:|---:|
| BF16 teacher | 10.213 | 0.0000 |
| **WELQ-Sphere exp83 (packed 2.00629 bpw, unpacked from disk)** | **12.788** | **0.3496** |
| Stock EXL3 2.00 bpw | 12.096 | 0.3116 |
| exp55 (prior packable baseline) | 14.293 | 0.6012 |

### Per-projection summary (252 modules, H_cal)

| proj | n | SQNR mean/min | RMS mean/max | mean D dB | wins |
|---|---|---|---|---|---|
| q_proj | 36 | 22.875 / 21.294 | 32.61% / 32.99% | +0.439 | 33/36 |
| k_proj | 36 | 22.139 / 20.026 | 32.67% / 33.03% | +0.556 | 36/36 |
| v_proj | 36 | 16.354 / 14.145 | 32.60% / 32.98% | +0.238 | 24/36 |
| o_proj | 36 | 16.637 / 14.471 | 32.64% / 32.99% | +1.314 | 34/36 |
| gate_proj | 36 | 22.391 / 17.685 | 32.20% / 33.36% | +0.771 | 36/36 |
| up_proj | 36 | 16.535 / 13.626 | 32.09% / 33.32% | +0.549 | 34/36 |
| down_proj | 36 | 17.531 / 13.913 | 32.50% / 33.48% | +1.483 | 35/36 |

### Top 15 worst modules (WELQ - EXL3, H_cal SQNR)

| module | WELQ SQNR | EXL3 SQNR | D dB | RMS | maxd |
|---|---:|---:|---:|---:|---:|
| model.layers.3.mlp.up_proj | 20.771 | 21.347 | -0.576 | 30.90% | 0.036 |
| model.layers.1.mlp.up_proj | 23.178 | 23.528 | -0.350 | 31.00% | 0.031 |
| model.layers.16.mlp.down_proj | 37.460 | 37.804 | -0.344 | 29.25% | 0.096 |
| model.layers.21.self_attn.v_proj | 16.168 | 16.474 | -0.306 | 32.67% | 0.059 |
| model.layers.22.self_attn.v_proj | 14.683 | 14.988 | -0.305 | 32.58% | 0.075 |
| model.layers.20.self_attn.v_proj | 16.369 | 16.602 | -0.233 | 32.41% | 0.057 |
| model.layers.23.self_attn.v_proj | 15.072 | 15.292 | -0.220 | 32.57% | 0.059 |
| model.layers.19.self_attn.v_proj | 15.837 | 16.053 | -0.216 | 32.31% | 0.060 |
| model.layers.24.self_attn.v_proj | 15.673 | 15.887 | -0.214 | 32.88% | 0.061 |
| model.layers.24.self_attn.q_proj | 22.515 | 22.639 | -0.124 | 32.84% | 0.061 |
| model.layers.18.self_attn.v_proj | 16.940 | 17.060 | -0.120 | 32.41% | 0.056 |
| model.layers.15.self_attn.o_proj | 15.013 | 15.101 | -0.088 | 32.35% | 0.050 |
| model.layers.21.self_attn.o_proj | 14.531 | 14.587 | -0.056 | 32.48% | 0.049 |
| model.layers.21.self_attn.q_proj | 22.119 | 22.173 | -0.054 | 32.60% | 0.059 |
| model.layers.17.self_attn.v_proj | 16.522 | 16.565 | -0.043 | 32.46% | 0.057 |

max|dW|>0.5 outliers: 1: model.layers.6.self_attn.q_proj=0.514
