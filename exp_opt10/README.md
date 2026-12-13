# exp_opt10 — State Space Model Quantiser (SSMQ)

Linear SSM (d_state=8) with fully vectorised A/B/C: hidden state h_t = A h_{t-1} + B q_{t-1} predicts the current weight from stored 2-bit symbols; only the residual is quantised. Encoding uses a Hillis–Steele associative scan (parallel prefix); decode replays the same recurrence from stored symbols. Paired with global-KL sensitivity weighting, block-LDLQ feedback and scale refit. No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

Best held-out SQNR: **9.313 dB** — below the 10 dB floor and the 2-bit Lloyd-Max reference (9.30 dB) is essentially matched, i.e. the SSM predictor gives no shaping gain on memoryless Gaussians (nothing to predict).

## Full-matrix harness (2.0078 bpw)

| config | L0 H-SQNR | L0 KL | L10 H-SQNR | L10 KL |
|---|---:|---:|---:|---:|
| fb=1.0 | 26.912 dB | 0.002040 | 31.145 dB | 0.000777 |
| fb=1.2 | 27.299 dB | 0.001866 | — | — |

Below E8P (28.190 / 32.393) and far below QTIP (30.564 / 34.817). Over-unity feedback gave +0.39 dB on L0 but did not close the gap. Diagnosis: a linear predictor driven only by already-stored quantised symbols cannot shape a memoryless source, and on real weights the Hadamard-regularised column sequence carries too little exploitable correlation to overcome the 2-bit scalar quantisation floor.
