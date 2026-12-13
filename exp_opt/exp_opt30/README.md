# exp_opt30 — WELQ-8D-Phase (dynamic rotor codebook)

Initialised from the verified 1 MB Gosset E8 checkpoint in `exp_opt29/work`
(65,536 fp16 8-D vectors = 1,048,576 bytes). The 16-bit token selects a base
vector; a simulated wave-lane cascade passes the previous lane's reconstruction
as a carry vector, which drives an inline Householder rotor
u = normalize(a*carry + b), H = I - 2uu^T, w_hat = E8_vector @ H + fb*carry.
Entirely register-native arithmetic; no CUDA authored, no conversion.

## 30-generation real-weight pass

Best L0 proxy 10.370 dB with fb=1.057, a=0.0689, learned b vector. Full matrix:
L0 27.332 dB / KL 0.001851; L10 31.592 dB / KL 0.000701.

Regression versus static WELQ-8D (29.501 / 34.043): the dynamic rotor twists
the E8 codebook away from the Hessian-aligned geometry that the static Lloyd
refinement had fitted; the 8-block proxy prefers small rotor angles but this
does not transfer to the full matrix. No gate passed; the ~1 dB gap to QTIP
remains. No fabrication; all numbers from the exact harness.
