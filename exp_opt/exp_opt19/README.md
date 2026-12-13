# exp_opt19 — Wavefront-Leaped Vector Quantiser (WLVQ)

Four residual VQ stages, 256 centroids in 16-D each: 4*256*16 floats =
65,536 bytes = exactly 64 KB for Infinity-Cache residency; 8+8+8+8 = 32 bits
per 16 weights = 2.00 bpw. Horizontal lane leap simulates RDNA4 wave-shuffle:
each 32-row wave lane subtracts a scaled copy of the previous lane's
reconstructed vector, deterministic from stored indices (bit-exact decode
verified). No CUDA, no conversion.

## Gate 0 (i.i.d. N(0,1))

Held-out 9.31 dB (train 9.61 with 100k samples, 6 Lloyd iterations); with the
small proxy training set, train 10.50 / test 9.25 — the RVQ overfits. The
4-stage 256-centroid product saturates at the scalar ceiling; no shaping gain.

## 30-generation real-weight pass

Best L0 proxy 8.978 dB (fb ~1.03–1.36, leap 0.02–0.43). Full-matrix results:
L0 27.547 dB / KL 0.001763; L10 31.978 dB / KL 0.000642.

Below WELQ 1.0 (28.378 / 32.439) and QTIP (30.564 / 34.817). No target cleared.
Diagnosis: the lane leap couples independent rows and hurts slightly; 64 KB of
centroids is only 256 points per 16-D stage, too coarse to create high-dimensional
shaping. A 2^32-index spherical shell code is needed for the geometry to pay off.
