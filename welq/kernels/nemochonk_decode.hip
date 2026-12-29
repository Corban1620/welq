// exp146 Phase 14A NemoChonk-Nano-95B native gfx1201 decode kernels.
// GDP token step / scan recurrence, SparseMQA NoPE decode attention with DSA
// Lightning Indexer score + top-2048 mask, row-symmetric INT8/INT6 GEMV, and
// the block-Hadamard/sign input transform used by WELQ Col256 dense GEMV.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define NH 24
#define NP 3
#define NDK 128
#define NDV 64
#define DQ (NH * NDK)
#define DK (NH * NP * NDK)
#define DV (NH * NP * NDV)
#define DO (NH * NDV)
#define DTOT (DQ + DK + DV)

__device__ __forceinline__ float bf2f(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  return __uint_as_float(u);
}
__device__ __forceinline__ float h2f(uint16_t b) {
  __half h = *reinterpret_cast<__half*>(&b);
  return __half2float(h);
}
__device__ __forceinline__ float bf16_round_f(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  return __uint_as_float(u);
}
__device__ __forceinline__ float e4m3_to_f(uint8_t b) {
  uint32_t s = (b >> 7) & 1u;
  uint32_t e = (b >> 3) & 15u;
  uint32_t m = b & 7u;
  float v;
  if (e == 0) v = ldexpf((float)m, -9);          // subnormal m/8 * 2^-6
  else if (e == 15) v = (m == 7) ? 0.0f : 448.0f; // 0x7F/0xFF -> 0, else max finite
  else v = ldexpf(1.0f + (float)m / 8.0f, (int)e - 7);
  return s ? -v : v;
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

static inline int nemo_tab_logn(const torch::Tensor& tab) {
  return (tab.numel() == 128) ? 7 : 10;
}

// exp157 high-BPW (3.5/4.0 bpw, k=7/8) magnitude LUTs for hash emit (2.25 KiB).
// Values are bit-identical to welq.codebooks.col256.build_lut(128/1024).
__device__ __constant__ uint16_t NEMO_MAG128[128] = {
  0x1d03, 0x2385, 0x2644, 0x2863, 0x29a4, 0x2ae6, 0x2c13, 0x2cb4, 0x2d55, 0x2df6, 0x2e97, 0x2f39, 0x2fda, 0x303e, 0x308f, 0x30e0,
  0x3131, 0x3183, 0x31d4, 0x3226, 0x3278, 0x32c9, 0x331c, 0x336e, 0x33c0, 0x340a, 0x3433, 0x345d, 0x3486, 0x34b0, 0x34da, 0x3504,
  0x352e, 0x3559, 0x3583, 0x35ae, 0x35d9, 0x3603, 0x362f, 0x365a, 0x3685, 0x36b1, 0x36dd, 0x3709, 0x3735, 0x3762, 0x378f, 0x37bb,
  0x37e9, 0x380b, 0x3822, 0x3839, 0x3850, 0x3867, 0x387f, 0x3896, 0x38ae, 0x38c6, 0x38de, 0x38f6, 0x390e, 0x3927, 0x3940, 0x3959,
  0x3972, 0x398b, 0x39a5, 0x39bf, 0x39d9, 0x39f3, 0x3a0e, 0x3a29, 0x3a44, 0x3a5f, 0x3a7b, 0x3a97, 0x3ab3, 0x3ad0, 0x3aed, 0x3b0a,
  0x3b28, 0x3b46, 0x3b64, 0x3b83, 0x3ba3, 0x3bc3, 0x3be3, 0x3c02, 0x3c13, 0x3c24, 0x3c35, 0x3c46, 0x3c58, 0x3c6b, 0x3c7d, 0x3c90,
  0x3ca4, 0x3cb8, 0x3ccc, 0x3ce1, 0x3cf6, 0x3d0c, 0x3d23, 0x3d3a, 0x3d52, 0x3d6a, 0x3d84, 0x3d9e, 0x3dba, 0x3dd6, 0x3df4, 0x3e13,
  0x3e33, 0x3e56, 0x3e7a, 0x3ea0, 0x3ec9, 0x3ef5, 0x3f24, 0x3f58, 0x3f91, 0x3fd0, 0x400c, 0x4037, 0x406a, 0x40ac, 0x410a, 0x41c5
};
__device__ __constant__ uint16_t NEMO_MAG1024[1024] = {
  0x1103, 0x1785, 0x1a44, 0x1c63, 0x1da4, 0x1ee5, 0x2013, 0x20b3, 0x2154, 0x21f4, 0x2295, 0x2335, 0x23d5, 0x243b, 0x248b, 0x24db,
  0x252c, 0x257c, 0x25cc, 0x261c, 0x266d, 0x26bd, 0x270d, 0x275d, 0x27ad, 0x27fe, 0x2827, 0x284f, 0x2877, 0x289f, 0x28c8, 0x28f0,
  0x2918, 0x2940, 0x2968, 0x2990, 0x29b8, 0x29e1, 0x2a09, 0x2a31, 0x2a59, 0x2a81, 0x2aa9, 0x2ad1, 0x2afa, 0x2b22, 0x2b4a, 0x2b72,
  0x2b9a, 0x2bc2, 0x2beb, 0x2c09, 0x2c1e, 0x2c32, 0x2c46, 0x2c5a, 0x2c6e, 0x2c82, 0x2c96, 0x2caa, 0x2cbe, 0x2cd2, 0x2ce7, 0x2cfb,
  0x2d0f, 0x2d23, 0x2d37, 0x2d4b, 0x2d5f, 0x2d73, 0x2d87, 0x2d9c, 0x2db0, 0x2dc4, 0x2dd8, 0x2dec, 0x2e00, 0x2e14, 0x2e29, 0x2e3d,
  0x2e51, 0x2e65, 0x2e79, 0x2e8d, 0x2ea2, 0x2eb6, 0x2eca, 0x2ede, 0x2ef2, 0x2f06, 0x2f1b, 0x2f2f, 0x2f43, 0x2f57, 0x2f6b, 0x2f7f,
  0x2f94, 0x2fa8, 0x2fbc, 0x2fd0, 0x2fe4, 0x2ff9, 0x3006, 0x3011, 0x301b, 0x3025, 0x302f, 0x3039, 0x3043, 0x304d, 0x3057, 0x3061,
  0x306c, 0x3076, 0x3080, 0x308a, 0x3094, 0x309e, 0x30a8, 0x30b2, 0x30bd, 0x30c7, 0x30d1, 0x30db, 0x30e5, 0x30ef, 0x30f9, 0x3104,
  0x310e, 0x3118, 0x3122, 0x312c, 0x3136, 0x3141, 0x314b, 0x3155, 0x315f, 0x3169, 0x3173, 0x317e, 0x3188, 0x3192, 0x319c, 0x31a6,
  0x31b0, 0x31bb, 0x31c5, 0x31cf, 0x31d9, 0x31e3, 0x31ee, 0x31f8, 0x3202, 0x320c, 0x3216, 0x3221, 0x322b, 0x3235, 0x323f, 0x324a,
  0x3254, 0x325e, 0x3268, 0x3272, 0x327d, 0x3287, 0x3291, 0x329b, 0x32a6, 0x32b0, 0x32ba, 0x32c4, 0x32cf, 0x32d9, 0x32e3, 0x32ed,
  0x32f8, 0x3302, 0x330c, 0x3316, 0x3321, 0x332b, 0x3335, 0x3340, 0x334a, 0x3354, 0x335e, 0x3369, 0x3373, 0x337d, 0x3388, 0x3392,
  0x339c, 0x33a7, 0x33b1, 0x33bb, 0x33c6, 0x33d0, 0x33da, 0x33e5, 0x33ef, 0x33f9, 0x3402, 0x3407, 0x340c, 0x3411, 0x3417, 0x341c,
  0x3421, 0x3426, 0x342b, 0x3430, 0x3436, 0x343b, 0x3440, 0x3445, 0x344a, 0x3450, 0x3455, 0x345a, 0x345f, 0x3464, 0x346a, 0x346f,
  0x3474, 0x3479, 0x347e, 0x3484, 0x3489, 0x348e, 0x3493, 0x3499, 0x349e, 0x34a3, 0x34a8, 0x34ad, 0x34b3, 0x34b8, 0x34bd, 0x34c2,
  0x34c8, 0x34cd, 0x34d2, 0x34d7, 0x34dd, 0x34e2, 0x34e7, 0x34ec, 0x34f2, 0x34f7, 0x34fc, 0x3501, 0x3507, 0x350c, 0x3511, 0x3517,
  0x351c, 0x3521, 0x3526, 0x352c, 0x3531, 0x3536, 0x353b, 0x3541, 0x3546, 0x354b, 0x3551, 0x3556, 0x355b, 0x3561, 0x3566, 0x356b,
  0x3570, 0x3576, 0x357b, 0x3580, 0x3586, 0x358b, 0x3590, 0x3596, 0x359b, 0x35a0, 0x35a6, 0x35ab, 0x35b0, 0x35b6, 0x35bb, 0x35c0,
  0x35c6, 0x35cb, 0x35d0, 0x35d6, 0x35db, 0x35e1, 0x35e6, 0x35eb, 0x35f1, 0x35f6, 0x35fb, 0x3601, 0x3606, 0x360c, 0x3611, 0x3616,
  0x361c, 0x3621, 0x3626, 0x362c, 0x3631, 0x3637, 0x363c, 0x3642, 0x3647, 0x364c, 0x3652, 0x3657, 0x365d, 0x3662, 0x3667, 0x366d,
  0x3672, 0x3678, 0x367d, 0x3683, 0x3688, 0x368e, 0x3693, 0x3698, 0x369e, 0x36a3, 0x36a9, 0x36ae, 0x36b4, 0x36b9, 0x36bf, 0x36c4,
  0x36ca, 0x36cf, 0x36d5, 0x36da, 0x36e0, 0x36e5, 0x36eb, 0x36f0, 0x36f6, 0x36fb, 0x3701, 0x3706, 0x370c, 0x3711, 0x3717, 0x371c,
  0x3722, 0x3727, 0x372d, 0x3733, 0x3738, 0x373e, 0x3743, 0x3749, 0x374e, 0x3754, 0x3759, 0x375f, 0x3765, 0x376a, 0x3770, 0x3775,
  0x377b, 0x3781, 0x3786, 0x378c, 0x3791, 0x3797, 0x379d, 0x37a2, 0x37a8, 0x37ad, 0x37b3, 0x37b9, 0x37be, 0x37c4, 0x37ca, 0x37cf,
  0x37d5, 0x37db, 0x37e0, 0x37e6, 0x37eb, 0x37f1, 0x37f7, 0x37fd, 0x3801, 0x3804, 0x3807, 0x380a, 0x380c, 0x380f, 0x3812, 0x3815,
  0x3818, 0x381b, 0x381e, 0x3820, 0x3823, 0x3826, 0x3829, 0x382c, 0x382f, 0x3832, 0x3835, 0x3837, 0x383a, 0x383d, 0x3840, 0x3843,
  0x3846, 0x3849, 0x384c, 0x384f, 0x3851, 0x3854, 0x3857, 0x385a, 0x385d, 0x3860, 0x3863, 0x3866, 0x3869, 0x386c, 0x386f, 0x3871,
  0x3874, 0x3877, 0x387a, 0x387d, 0x3880, 0x3883, 0x3886, 0x3889, 0x388c, 0x388f, 0x3892, 0x3895, 0x3898, 0x389b, 0x389e, 0x38a1,
  0x38a4, 0x38a7, 0x38a9, 0x38ac, 0x38af, 0x38b2, 0x38b5, 0x38b8, 0x38bb, 0x38be, 0x38c1, 0x38c4, 0x38c7, 0x38ca, 0x38cd, 0x38d0,
  0x38d3, 0x38d6, 0x38d9, 0x38dc, 0x38df, 0x38e2, 0x38e5, 0x38e8, 0x38eb, 0x38ee, 0x38f2, 0x38f5, 0x38f8, 0x38fb, 0x38fe, 0x3901,
  0x3904, 0x3907, 0x390a, 0x390d, 0x3910, 0x3913, 0x3916, 0x3919, 0x391c, 0x391f, 0x3922, 0x3926, 0x3929, 0x392c, 0x392f, 0x3932,
  0x3935, 0x3938, 0x393b, 0x393e, 0x3941, 0x3944, 0x3948, 0x394b, 0x394e, 0x3951, 0x3954, 0x3957, 0x395a, 0x395d, 0x3961, 0x3964,
  0x3967, 0x396a, 0x396d, 0x3970, 0x3974, 0x3977, 0x397a, 0x397d, 0x3980, 0x3983, 0x3987, 0x398a, 0x398d, 0x3990, 0x3993, 0x3997,
  0x399a, 0x399d, 0x39a0, 0x39a3, 0x39a7, 0x39aa, 0x39ad, 0x39b0, 0x39b3, 0x39b7, 0x39ba, 0x39bd, 0x39c0, 0x39c4, 0x39c7, 0x39ca,
  0x39cd, 0x39d1, 0x39d4, 0x39d7, 0x39db, 0x39de, 0x39e1, 0x39e4, 0x39e8, 0x39eb, 0x39ee, 0x39f2, 0x39f5, 0x39f8, 0x39fb, 0x39ff,
  0x3a02, 0x3a05, 0x3a09, 0x3a0c, 0x3a0f, 0x3a13, 0x3a16, 0x3a19, 0x3a1d, 0x3a20, 0x3a24, 0x3a27, 0x3a2a, 0x3a2e, 0x3a31, 0x3a34,
  0x3a38, 0x3a3b, 0x3a3f, 0x3a42, 0x3a45, 0x3a49, 0x3a4c, 0x3a50, 0x3a53, 0x3a57, 0x3a5a, 0x3a5d, 0x3a61, 0x3a64, 0x3a68, 0x3a6b,
  0x3a6f, 0x3a72, 0x3a76, 0x3a79, 0x3a7d, 0x3a80, 0x3a83, 0x3a87, 0x3a8a, 0x3a8e, 0x3a91, 0x3a95, 0x3a99, 0x3a9c, 0x3aa0, 0x3aa3,
  0x3aa7, 0x3aaa, 0x3aae, 0x3ab1, 0x3ab5, 0x3ab8, 0x3abc, 0x3ac0, 0x3ac3, 0x3ac7, 0x3aca, 0x3ace, 0x3ad2, 0x3ad5, 0x3ad9, 0x3adc,
  0x3ae0, 0x3ae4, 0x3ae7, 0x3aeb, 0x3aef, 0x3af2, 0x3af6, 0x3afa, 0x3afd, 0x3b01, 0x3b05, 0x3b08, 0x3b0c, 0x3b10, 0x3b13, 0x3b17,
  0x3b1b, 0x3b1e, 0x3b22, 0x3b26, 0x3b2a, 0x3b2d, 0x3b31, 0x3b35, 0x3b39, 0x3b3c, 0x3b40, 0x3b44, 0x3b48, 0x3b4c, 0x3b4f, 0x3b53,
  0x3b57, 0x3b5b, 0x3b5f, 0x3b63, 0x3b66, 0x3b6a, 0x3b6e, 0x3b72, 0x3b76, 0x3b7a, 0x3b7e, 0x3b81, 0x3b85, 0x3b89, 0x3b8d, 0x3b91,
  0x3b95, 0x3b99, 0x3b9d, 0x3ba1, 0x3ba5, 0x3ba9, 0x3bad, 0x3bb1, 0x3bb5, 0x3bb9, 0x3bbd, 0x3bc1, 0x3bc5, 0x3bc9, 0x3bcd, 0x3bd1,
  0x3bd5, 0x3bd9, 0x3bdd, 0x3be1, 0x3be5, 0x3be9, 0x3bed, 0x3bf1, 0x3bf5, 0x3bfa, 0x3bfe, 0x3c01, 0x3c03, 0x3c05, 0x3c07, 0x3c09,
  0x3c0b, 0x3c0d, 0x3c0f, 0x3c12, 0x3c14, 0x3c16, 0x3c18, 0x3c1a, 0x3c1c, 0x3c1e, 0x3c20, 0x3c23, 0x3c25, 0x3c27, 0x3c29, 0x3c2b,
  0x3c2d, 0x3c2f, 0x3c32, 0x3c34, 0x3c36, 0x3c38, 0x3c3a, 0x3c3d, 0x3c3f, 0x3c41, 0x3c43, 0x3c45, 0x3c48, 0x3c4a, 0x3c4c, 0x3c4e,
  0x3c50, 0x3c53, 0x3c55, 0x3c57, 0x3c5a, 0x3c5c, 0x3c5e, 0x3c60, 0x3c63, 0x3c65, 0x3c67, 0x3c69, 0x3c6c, 0x3c6e, 0x3c70, 0x3c73,
  0x3c75, 0x3c77, 0x3c7a, 0x3c7c, 0x3c7e, 0x3c81, 0x3c83, 0x3c86, 0x3c88, 0x3c8a, 0x3c8d, 0x3c8f, 0x3c91, 0x3c94, 0x3c96, 0x3c99,
  0x3c9b, 0x3c9e, 0x3ca0, 0x3ca2, 0x3ca5, 0x3ca7, 0x3caa, 0x3cac, 0x3caf, 0x3cb1, 0x3cb4, 0x3cb6, 0x3cb9, 0x3cbb, 0x3cbe, 0x3cc0,
  0x3cc3, 0x3cc6, 0x3cc8, 0x3ccb, 0x3ccd, 0x3cd0, 0x3cd2, 0x3cd5, 0x3cd8, 0x3cda, 0x3cdd, 0x3cdf, 0x3ce2, 0x3ce5, 0x3ce7, 0x3cea,
  0x3ced, 0x3cef, 0x3cf2, 0x3cf5, 0x3cf7, 0x3cfa, 0x3cfd, 0x3d00, 0x3d02, 0x3d05, 0x3d08, 0x3d0b, 0x3d0d, 0x3d10, 0x3d13, 0x3d16,
  0x3d19, 0x3d1b, 0x3d1e, 0x3d21, 0x3d24, 0x3d27, 0x3d2a, 0x3d2d, 0x3d30, 0x3d32, 0x3d35, 0x3d38, 0x3d3b, 0x3d3e, 0x3d41, 0x3d44,
  0x3d47, 0x3d4a, 0x3d4d, 0x3d50, 0x3d53, 0x3d56, 0x3d59, 0x3d5c, 0x3d5f, 0x3d63, 0x3d66, 0x3d69, 0x3d6c, 0x3d6f, 0x3d72, 0x3d75,
  0x3d79, 0x3d7c, 0x3d7f, 0x3d82, 0x3d85, 0x3d89, 0x3d8c, 0x3d8f, 0x3d93, 0x3d96, 0x3d99, 0x3d9d, 0x3da0, 0x3da3, 0x3da7, 0x3daa,
  0x3dae, 0x3db1, 0x3db4, 0x3db8, 0x3dbb, 0x3dbf, 0x3dc2, 0x3dc6, 0x3dca, 0x3dcd, 0x3dd1, 0x3dd4, 0x3dd8, 0x3ddc, 0x3ddf, 0x3de3,
  0x3de7, 0x3dea, 0x3dee, 0x3df2, 0x3df6, 0x3dfa, 0x3dfd, 0x3e01, 0x3e05, 0x3e09, 0x3e0d, 0x3e11, 0x3e15, 0x3e19, 0x3e1d, 0x3e21,
  0x3e25, 0x3e29, 0x3e2d, 0x3e31, 0x3e35, 0x3e3a, 0x3e3e, 0x3e42, 0x3e46, 0x3e4b, 0x3e4f, 0x3e53, 0x3e58, 0x3e5c, 0x3e61, 0x3e65,
  0x3e6a, 0x3e6e, 0x3e73, 0x3e77, 0x3e7c, 0x3e81, 0x3e85, 0x3e8a, 0x3e8f, 0x3e94, 0x3e99, 0x3e9e, 0x3ea3, 0x3ea8, 0x3ead, 0x3eb2,
  0x3eb7, 0x3ebc, 0x3ec1, 0x3ec6, 0x3ecc, 0x3ed1, 0x3ed6, 0x3edc, 0x3ee1, 0x3ee7, 0x3eec, 0x3ef2, 0x3ef8, 0x3efd, 0x3f03, 0x3f09,
  0x3f0f, 0x3f15, 0x3f1b, 0x3f21, 0x3f27, 0x3f2d, 0x3f34, 0x3f3a, 0x3f41, 0x3f47, 0x3f4e, 0x3f54, 0x3f5b, 0x3f62, 0x3f69, 0x3f70,
  0x3f77, 0x3f7e, 0x3f85, 0x3f8d, 0x3f94, 0x3f9c, 0x3fa4, 0x3fac, 0x3fb3, 0x3fbc, 0x3fc4, 0x3fcc, 0x3fd4, 0x3fdd, 0x3fe6, 0x3fef,
  0x3ff8, 0x4000, 0x4005, 0x400a, 0x400f, 0x4014, 0x4019, 0x401e, 0x4023, 0x4029, 0x402e, 0x4034, 0x4039, 0x403f, 0x4045, 0x404c,
  0x4052, 0x4059, 0x405f, 0x4066, 0x406d, 0x4075, 0x407c, 0x4084, 0x408c, 0x4095, 0x409e, 0x40a7, 0x40b0, 0x40ba, 0x40c5, 0x40d0,
  0x40dc, 0x40e8, 0x40f5, 0x4103, 0x4112, 0x4122, 0x4134, 0x4147, 0x415d, 0x4175, 0x4191, 0x41b2, 0x41db, 0x4210, 0x425d, 0x42f9
};

template<int LOGN>
__device__ __forceinline__ uint32_t nemo_hash_emit(uint32_t W) {
  uint32_t h = W * 0x2C1B3C6Du;
  h ^= h >> 16;
  uint32_t b0 = h >> 24, b1 = (h >> 16) & 255u;
  uint32_t m0, m1;
  if constexpr (LOGN == 7) {
    m0 = b0 & 127u; m1 = b1 & 127u;
  } else {
    constexpr int EX = LOGN - 7;
    constexpr uint32_t EXM = (1u << EX) - 1u;
    m0 = ((b0 & 127u) << EX) | ((h >> (16 - EX)) & EXM);
    m1 = ((b1 & 127u) << EX) | ((h >> (16 - 2 * EX)) & EXM);
  }
  const uint16_t* mag = (LOGN == 7) ? NEMO_MAG128 : NEMO_MAG1024;
  uint32_t v0 = (uint32_t)mag[m0] ^ ((b0 & 128u) ? 0x8000u : 0u);
  uint32_t v1 = (uint32_t)mag[m1] ^ ((b1 & 128u) ? 0x8000u : 0u);
  return v0 | (v1 << 16);
}

template<int LOGN>
__device__ __forceinline__ uint32_t nemo_hash_emit_s(uint32_t W, const uint16_t* __restrict__ mag) {
  uint32_t h = W * 0x2C1B3C6Du;
  h ^= h >> 16;
  uint32_t b0 = h >> 24, b1 = (h >> 16) & 255u;
  uint32_t m0, m1;
  if constexpr (LOGN == 7) {
    m0 = b0 & 127u; m1 = b1 & 127u;
  } else {
    constexpr int EX = LOGN - 7;
    constexpr uint32_t EXM = (1u << EX) - 1u;
    m0 = ((b0 & 127u) << EX) | ((h >> (16 - EX)) & EXM);
    m1 = ((b1 & 127u) << EX) | ((h >> (16 - 2 * EX)) & EXM);
  }
  uint32_t v0 = (uint32_t)mag[m0] ^ ((b0 & 128u) ? 0x8000u : 0u);
  uint32_t v1 = (uint32_t)mag[m1] ^ ((b1 & 128u) ? 0x8000u : 0u);
  return v0 | (v1 << 16);
}

// ---------------------------------------------------------------------------
// Block-Hadamard + deterministic signs on rows: out[t] = H_blk(din * x[t])
// x/out: float32 [MR, N]; signs: float32 [N]; N % blk == 0; blk in {128,512,2048}
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) prewht_sign_kernel(const float* __restrict__ x,
    const float* __restrict__ signs, float* __restrict__ out, int MR, int N, int blk) {
  __shared__ float buf[2048];
  int t = blockIdx.y;
  if (t >= MR) return;
  int chunk = blockIdx.x;
  int base = chunk * blk;
  int tid = threadIdx.x;
  for (int i = tid; i < blk; i += 256) {
    buf[i] = x[(size_t)t * N + base + i] * signs[base + i];
  }
  __syncthreads();
  for (int stage = 1; stage < blk; stage <<= 1) {
    for (int p = tid; p < (blk >> 1); p += 256) {
      int g = p / stage;
      int off = p - g * stage;
      int i0 = g * (stage << 1) + off;
      int i1 = i0 + stage;
      float a = buf[i0], b = buf[i1];
      buf[i0] = a + b;
      buf[i1] = a - b;
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)blk);
  for (int i = tid; i < blk; i += 256) {
    out[(size_t)t * N + base + i] = buf[i] * sc;
  }
}

// ---------------------------------------------------------------------------
// GDP token step (T=1): causal conv1d (k=4, state=3) + SiLU + per-head q/k
// normalize + log-decay + P Householder updates + per-head gated RMSNorm.
// One block (128 threads) per head, 24 blocks.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float block_reduce_128(float v, float* red, int tid) {
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float out = (tid < 4) ? red[tid] : 0.0f;
  if (warp == 0) {
    for (int off = 2; off > 0; off >>= 1) out += __shfl_down(out, off);
    if (tid == 0) red[0] = out;
  }
  __syncthreads();
  float r = red[0];
  __syncthreads();
  return r;
}

__global__ void __launch_bounds__(128) gdp_step_kernel(
    const float* __restrict__ q0, const float* __restrict__ k0,
    const float* __restrict__ v0, const float* __restrict__ z,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ w_conv, float* __restrict__ conv_state,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm, float* __restrict__ recur_state,
    float* __restrict__ out_u, float eps, float decay_lb) {
  __shared__ float sq[NDK];
  __shared__ float skb[NP * NDK];
  __shared__ float svb[NP * NDV];
  __shared__ float state[NDV * NDK];
  __shared__ float deltas[NDV];
  __shared__ float su[NDV];
  __shared__ float red[4];
  int h = blockIdx.x;
  int tid = threadIdx.x;

  // Load recurrence state for this head and apply log-decay
  float ah = a[h];
  float Alog = A_log[h];
  float dtb = dt_bias[h];
  float g = -expf(Alog) * softplus_f(ah + dtb);
  if (g < decay_lb) g = decay_lb;
  float decay = expf(g);
  for (int idx = tid; idx < NDV * NDK; idx += 128) {
    state[idx] = recur_state[(size_t)h * NDV * NDK + idx] * decay;
  }

  // Causal conv1d + SiLU for this head's q, k, v channels; update conv state.
  for (int cl = tid; cl < NDK + NP * NDK + NP * NDV; cl += 128) {
    int c_global;
    float newv;
    float* dst;
    if (cl < NDK) {
      c_global = h * NDK + cl;
      newv = q0[c_global];
      dst = &sq[cl];
    } else if (cl < NDK + NP * NDK) {
      int kl = cl - NDK;
      c_global = DQ + h * NP * NDK + kl;
      newv = k0[h * NP * NDK + kl];
      dst = &skb[kl];
    } else {
      int vl = cl - NDK - NP * NDK;
      c_global = DQ + DK + h * NP * NDV + vl;
      newv = v0[h * NP * NDV + vl];
      dst = &svb[vl];
    }
    const float* st = conv_state + (size_t)c_global * 3;
    const float* wc = w_conv + (size_t)c_global * 4;
    float c0 = st[0], c1 = st[1], c2 = st[2];
    float acc = c0 * wc[0] + c1 * wc[1] + c2 * wc[2] + newv * wc[3];
    *dst = silu_f(acc);
    float* stw = conv_state + (size_t)c_global * 3;
    stw[0] = c1; stw[1] = c2; stw[2] = newv;
  }
  __syncthreads();

  // q L2 normalize in fp32 (eps=1e-6) and scale by Dk^-0.5
  float qval = (tid < NDK) ? sq[tid] : 0.0f;
  float qsum = block_reduce_128(qval * qval, red, tid);
  if (tid < NDK) sq[tid] = qval * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);

  // k L2 normalize per Householder slot
  for (int p = 0; p < NP; ++p) {
    float kv = (tid < NDK) ? skb[p * NDK + tid] : 0.0f;
    float ksum = block_reduce_128(kv * kv, red, tid);
    if (tid < NDK) skb[p * NDK + tid] = kv * rsqrtf(ksum + 1e-6f);
  }

  // P Householder state updates
  for (int p = 0; p < NP; ++p) {
    float beta = sigmoid_f(b[h * NP + p]);
    if (tid < NDV) {
      float pred = 0.0f;
      float* row = &state[tid * NDK];
      for (int dk = 0; dk < NDK; ++dk) pred = fmaf(row[dk], skb[p * NDK + dk], pred);
      deltas[tid] = (svb[p * NDV + tid] - pred) * beta;
    }
    __syncthreads();
    for (int idx = tid; idx < NDV * NDK; idx += 128) {
      int dv = idx / NDK;
      int dk = idx - dv * NDK;
      state[idx] = fmaf(deltas[dv], skb[p * NDK + dk], state[idx]);
    }
    __syncthreads();
  }

  // Output o = state @ qn, gate + per-head RMSNorm, write u
  if (tid < NDV) {
    float o = 0.0f;
    const float* row = &state[tid * NDK];
    for (int dk = 0; dk < NDK; ++dk) o = fmaf(row[dk], sq[dk], o);
    float zv = z[h * NDV + tid];
    su[tid] = o * silu_f(zv);
  }
  __syncthreads();
  float uval = (tid < NDV) ? su[tid] : 0.0f;
  float usum = block_reduce_128(uval * uval, red, tid);
  if (tid < NDV) {
    float o = su[tid] * rsqrtf(usum / (float)NDV + eps) * o_norm[h * NDV + tid];
    out_u[h * NDV + tid] = o;
  }
  // write back state
  for (int idx = tid; idx < NDV * NDK; idx += 128) {
    recur_state[(size_t)h * NDV * NDK + idx] = state[idx];
  }
}

// ---------------------------------------------------------------------------
// GDP scan for a chunk of T tokens (post conv+SiLU q/k/v tilde inputs).
// qt: [T, DQ]; kt: [T, DK]; vt: [T, DV]; z: [T, DO]; a: [T, NH]; b: [T, NH*NP];
// out_u: [T, DO]. One block per head, 128 threads, sequential over T.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) gdp_scan_kernel(
    const float* __restrict__ qt, const float* __restrict__ kt,
    const float* __restrict__ vt, const float* __restrict__ z,
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm, float* __restrict__ recur_state,
    float* __restrict__ out_u, int T, float eps, float decay_lb) {
  __shared__ float sq[NDK];
  __shared__ float skb[NP * NDK];
  __shared__ float svb[NP * NDV];
  __shared__ float state[NDV * NDK];
  __shared__ float deltas[NDV];
  __shared__ float su[NDV];
  __shared__ float red[4];
  int h = blockIdx.x;
  int tid = threadIdx.x;
  for (int idx = tid; idx < NDV * NDK; idx += 128) {
    state[idx] = recur_state[(size_t)h * NDV * NDK + idx];
  }
  __syncthreads();
  for (int t = 0; t < T; ++t) {
    float ah = a[(size_t)t * NH + h];
    float g = -expf(A_log[h]) * softplus_f(ah + dt_bias[h]);
    if (g < decay_lb) g = decay_lb;
    float decay = expf(g);
    for (int idx = tid; idx < NDV * NDK; idx += 128) state[idx] *= decay;
    for (int i = tid; i < NDK; i += 128) sq[i] = qt[(size_t)t * DQ + h * NDK + i];
    for (int p = 0; p < NP; ++p) {
      for (int i = tid; i < NDK; i += 128) skb[p * NDK + i] = kt[(size_t)t * DK + (h * NP + p) * NDK + i];
      for (int i = tid; i < NDV; i += 128) svb[p * NDV + i] = vt[(size_t)t * DV + (h * NP + p) * NDV + i];
    }
    __syncthreads();
    float qval = (tid < NDK) ? sq[tid] : 0.0f;
    float qsum = block_reduce_128(qval * qval, red, tid);
    if (tid < NDK) sq[tid] = qval * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);
    for (int p = 0; p < NP; ++p) {
      float kv = (tid < NDK) ? skb[p * NDK + tid] : 0.0f;
      float ksum = block_reduce_128(kv * kv, red, tid);
      if (tid < NDK) skb[p * NDK + tid] = kv * rsqrtf(ksum + 1e-6f);
    }
    for (int p = 0; p < NP; ++p) {
      float beta = sigmoid_f(b[(size_t)t * (NH * NP) + h * NP + p]);
      if (tid < NDV) {
        float pred = 0.0f;
        const float* row = &state[tid * NDK];
        for (int dk = 0; dk < NDK; ++dk) pred = fmaf(row[dk], skb[p * NDK + dk], pred);
        deltas[tid] = (svb[p * NDV + tid] - pred) * beta;
      }
      __syncthreads();
      for (int idx = tid; idx < NDV * NDK; idx += 128) {
        int dv = idx / NDK;
        int dk = idx - dv * NDK;
        state[idx] = fmaf(deltas[dv], skb[p * NDK + dk], state[idx]);
      }
      __syncthreads();
    }
    if (tid < NDV) {
      float o = 0.0f;
      const float* row = &state[tid * NDK];
      for (int dk = 0; dk < NDK; ++dk) o = fmaf(row[dk], sq[dk], o);
      su[tid] = o * silu_f(z[(size_t)t * DO + h * NDV + tid]);
    }
    __syncthreads();
    float uval = (tid < NDV) ? su[tid] : 0.0f;
    float usum = block_reduce_128(uval * uval, red, tid);
    if (tid < NDV) {
      out_u[(size_t)t * DO + h * NDV + tid] =
          su[tid] * rsqrtf(usum / (float)NDV + eps) * o_norm[h * NDV + tid];
    }
    __syncthreads();
  }
  for (int idx = tid; idx < NDV * NDK; idx += 128) {
    recur_state[(size_t)h * NDV * NDK + idx] = state[idx];
  }
}

// ---------------------------------------------------------------------------
// DSA Lightning Indexer scores: q_idx [4,128] fp32, w_idx [4] fp32,
// k_idx [kv_len,128] fp32 -> scores [kv_len] fp32; positions > pos -> -inf.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) dsa_scores_kernel(const float* __restrict__ q_idx,
    const float* __restrict__ w_idx, const float* __restrict__ k_idx,
    float* __restrict__ scores, int kv_len, int pos) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= kv_len) return;
  if (t > pos) { scores[t] = -1e30f; return; }
  const float* kt = k_idx + (size_t)t * 128;
  float s = 0.0f;
  for (int h = 0; h < 4; ++h) {
    const float* qh = q_idx + h * 128;
    float d = 0.0f;
    for (int i = 0; i < 128; ++i) d = fmaf(qh[i], kt[i], d);
    if (d > 0.0f) s += d * w_idx[h];
  }
  scores[t] = s;
}

// Radix-select top-K keep mask over float32 scores.
__device__ __forceinline__ uint32_t score_key(float s) {
  uint32_t u = __float_as_uint(s);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(1024) dsa_topk_mask_kernel(const float* __restrict__ scores,
    uint8_t* __restrict__ keep, int kv_len, int topk) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_above;
  __shared__ int s_bin;
  int tid = threadIdx.x;
  uint32_t prefix = 0u;
  uint32_t krem = (uint32_t)topk;
  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    for (int i = tid; i < 256; i += 1024) hist[i] = 0u;
    __syncthreads();
    uint32_t match_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    for (int i = tid; i < kv_len; i += 1024) {
      uint32_t key = score_key(scores[i]);
      if (pass == 0 || (key & match_hi) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        uint32_t c = hist[bin];
        if (cum + c >= krem) { s_bin = bin; s_above = cum; break; }
        cum += c;
      }
    }
    __syncthreads();
    prefix |= ((uint32_t)s_bin) << shift;
    krem -= s_above;
    __syncthreads();
  }
  uint32_t cutoff = prefix;
  for (int i = tid; i < kv_len; i += 1024) {
    uint32_t key = score_key(scores[i]);
    keep[i] = (key >= cutoff) ? (uint8_t)1 : (uint8_t)0;
  }
}

// ---------------------------------------------------------------------------
// Sparse MQA decode attention: 16 Q heads x head_dim 256 over single KV head.
// One block of 512 threads = 16 warps, one warp per head; each lane owns 8 dims.
// kv_mode: 0 bf16, 1 fp8 e4m3, 2 int4 (nibbles + per-row fp32 scale), 3 fp32.
// ---------------------------------------------------------------------------
template<int KVMODE>
__device__ __forceinline__ void load_kv_pair(const void* kc, const void* vc,
    const float* ksc, const float* vsc, int t, int d, float& kout, float& vout) {
  if (KVMODE == 0) {
    kout = bf2f(reinterpret_cast<const uint16_t*>(kc)[(size_t)t * 256 + d]);
    vout = bf2f(reinterpret_cast<const uint16_t*>(vc)[(size_t)t * 256 + d]);
  } else if (KVMODE == 1) {
    kout = e4m3_to_f(reinterpret_cast<const uint8_t*>(kc)[(size_t)t * 256 + d]);
    vout = e4m3_to_f(reinterpret_cast<const uint8_t*>(vc)[(size_t)t * 256 + d]);
  } else if (KVMODE == 2) {
    int byte = d >> 1;
    uint8_t kb = reinterpret_cast<const uint8_t*>(kc)[(size_t)t * 128 + byte];
    uint8_t vb = reinterpret_cast<const uint8_t*>(vc)[(size_t)t * 128 + byte];
    int kn = (d & 1) ? ((kb >> 4) & 15) : (kb & 15);
    int vn = (d & 1) ? ((vb >> 4) & 15) : (vb & 15);
    if (kn >= 8) kn -= 16;
    if (vn >= 8) vn -= 16;
    kout = (float)kn * (ksc ? ksc[t] : 1.0f);
    vout = (float)vn * (vsc ? vsc[t] : 1.0f);
  } else {
    kout = reinterpret_cast<const float*>(kc)[(size_t)t * 256 + d];
    vout = reinterpret_cast<const float*>(vc)[(size_t)t * 256 + d];
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) sparse_mqa_attn_kernel(const float* __restrict__ q,
    const void* __restrict__ kc, const void* __restrict__ vc,
    const float* __restrict__ kscale, const float* __restrict__ vscale,
    const uint8_t* __restrict__ keep, float* __restrict__ out, int kv_len) {
  constexpr int NW = 8;
  __shared__ float s_m[NW];
  __shared__ float s_l[NW];
  __shared__ float s_acc[NW][256];
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float scale = 0.0625f;
  int d0 = lane * 8;
  float qv[8];
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    qv[i] = q[h * 256 + d0 + i];
    acc[i] = 0.0f;
  }
  float m = -1e30f;
  float l = 0.0f;
  for (int t = warp; t < kv_len; t += NW) {
    if (keep != nullptr && keep[t] == 0) continue;
    float kk[8], vv[8];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      load_kv_pair<KVMODE>(kc, vc, kscale, vscale, t, d0 + i, kk[i], vv[i]);
      dot = fmaf(qv[i], kk[i], dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    float sc = dot * scale;
    float mn = fmaxf(m, sc);
    float alpha = expf(m - mn);
    float p = (keep != nullptr && keep[t] == 0) ? 0.0f : expf(sc - mn);
    l = l * alpha + p;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vv[i], acc[i] * alpha);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
  #pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][d0 + i] = acc[i];
  __syncthreads();
  if (warp == 0) {
    float mmax = s_m[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) mmax = fmaxf(mmax, s_m[w]);
    float lsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) lsum += s_l[w] * expf(s_m[w] - mmax);
    float inv = 1.0f / (lsum + 1e-20f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        float e = expf(s_m[w] - mmax);
        v += s_acc[w][d0 + i] * e;
      }
      out[h * 256 + d0 + i] = v * inv;
    }
  }
}

// ---------------------------------------------------------------------------
// Row-symmetric INT8 / INT6 GEMV (BF16-rounded decoded weight semantics)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) int8_gemv_kernel(const int8_t* __restrict__ q,
    const uint16_t* __restrict__ scales, const float* __restrict__ x,
    float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  const int8_t* qr = q + (size_t)row * N;
  float sc = h2f(scales[row]);
  float acc = 0.0f;
  for (int g = lane; g < (N >> 3); g += 32) {
    uint64_t v = *reinterpret_cast<const uint64_t*>(qr + g * 8);
    const float* xp = x + g * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int8_t qi = (int8_t)((v >> (8 * i)) & 0xffu);
      float w = bf16_round_f((float)qi * sc);
      acc = fmaf(w, xp[i], acc);
    }
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if (lane == 0) y[row] = acc;
}

__global__ void __launch_bounds__(256) int6_gemv_kernel(const uint8_t* __restrict__ payload,
    const uint16_t* __restrict__ scales, const float* __restrict__ x,
    float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  int rb = (N >> 3) * 6;
  const uint8_t* pr = payload + (size_t)row * rb;
  float sc = h2f(scales[row]);
  __shared__ uint16_t tab[8][64];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int idx = lane + j * 32;
    int raw = idx; // table indexed by raw 6-bit two's-complement value
    int q = (raw >= 32) ? (raw - 64) : raw;
    uint32_t bits = __float_as_uint(bf16_round_f((float)q * sc));
    tab[warp][raw] = (uint16_t)(bits >> 16);
  }
  __syncwarp();
  float acc = 0.0f;
  int ngrp = N >> 3;
  for (int g = lane; g < ngrp; g += 32) {
    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr + g * 6);
    uint64_t v = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
    const float* xp = x + g * 8;
    float4 xa = *reinterpret_cast<const float4*>(xp);
    float4 xb = *reinterpret_cast<const float4*>(xp + 4);
    float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t raw = (uint32_t)((v >> (i * 6)) & 63u);
      uint32_t bits = (uint32_t)tab[warp][raw] << 16;
      acc = fmaf(__uint_as_float(bits), xv[i], acc);
    }
  }
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if (lane == 0) y[row] = acc;
}

// ---------------------------------------------------------------------------
// C++ launchers
// ---------------------------------------------------------------------------
static hipStream_t cur_stream() { return at::cuda::getCurrentCUDAStream().stream(); }

void launch_prewht_sign(torch::Tensor x, torch::Tensor signs, torch::Tensor out,
                        int64_t MR, int64_t N, int64_t blk) {
  dim3 grid((unsigned)(N / blk), (unsigned)MR);
  prewht_sign_kernel<<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), signs.data_ptr<float>(), out.data_ptr<float>(),
      (int)MR, (int)N, (int)blk);
}

void launch_gdp_step(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor a, torch::Tensor b, torch::Tensor w_conv,
    torch::Tensor conv_state, torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor o_norm, torch::Tensor recur_state, torch::Tensor out_u,
    double eps, double decay_lb) {
  gdp_step_kernel<<<NH, 128, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(),
      w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(),
      o_norm.data_ptr<float>(), recur_state.data_ptr<float>(),
      out_u.data_ptr<float>(), (float)eps, (float)decay_lb);
}

void launch_gdp_scan(torch::Tensor qt, torch::Tensor kt, torch::Tensor vt,
    torch::Tensor z, torch::Tensor a, torch::Tensor b, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, int64_t T, double eps, double decay_lb) {
  gdp_scan_kernel<<<NH, 128, 0, cur_stream()>>>(
      qt.data_ptr<float>(), kt.data_ptr<float>(), vt.data_ptr<float>(),
      z.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (int)T, (float)eps, (float)decay_lb);
}

void launch_dsa_scores(torch::Tensor q_idx, torch::Tensor w_idx, torch::Tensor k_idx,
                       torch::Tensor scores, int64_t kv_len, int64_t pos) {
  int grid = ((int)kv_len + 255) / 256;
  dsa_scores_kernel<<<grid, 256, 0, cur_stream()>>>(
      q_idx.data_ptr<float>(), w_idx.data_ptr<float>(), k_idx.data_ptr<float>(),
      scores.data_ptr<float>(), (int)kv_len, (int)pos);
}

void launch_dsa_topk_mask(torch::Tensor scores, torch::Tensor keep,
                          int64_t kv_len, int64_t topk) {
  dsa_topk_mask_kernel<<<1, 1024, 0, cur_stream()>>>(
      scores.data_ptr<float>(), (uint8_t*)keep.data_ptr(), (int)kv_len, (int)topk);
}

void launch_sparse_mqa_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor kscale, torch::Tensor vscale, torch::Tensor keep,
    torch::Tensor out, int64_t kv_len, int64_t kv_mode) {
  const uint8_t* kp = keep.numel() > 0 ? (const uint8_t*)keep.data_ptr() : nullptr;
  const float* ks = kscale.numel() > 0 ? kscale.data_ptr<float>() : nullptr;
  const float* vs = vscale.numel() > 0 ? vscale.data_ptr<float>() : nullptr;
  hipStream_t st = cur_stream();
  if (kv_mode == 0) {
    sparse_mqa_attn_kernel<0><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), (int)kv_len);
  } else if (kv_mode == 1) {
    sparse_mqa_attn_kernel<1><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), (int)kv_len);
  } else if (kv_mode == 2) {
    sparse_mqa_attn_kernel<2><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), (int)kv_len);
  } else {
    sparse_mqa_attn_kernel<3><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), (int)kv_len);
  }
}

void launch_int8_gemv(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
                      torch::Tensor y, int64_t M, int64_t N) {
  int grid = ((int)M + 7) / 8;
  int8_gemv_kernel<<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), (int)M, (int)N);
}

void launch_int6_gemv(torch::Tensor payload, torch::Tensor scales, torch::Tensor x,
                      torch::Tensor y, int64_t M, int64_t N) {
  int grid = ((int)M + 7) / 8;
  int6_gemv_kernel<<<grid, 256, 0, cur_stream()>>>(
      (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), (int)M, (int)N);
}


// ---------------------------------------------------------------------------
// Corrected direct-pair-table LDS64 expert GEMV kernels (tb_mode=0 lane0 start).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t nemo_prev_lane(uint32_t v, int lane) {
  uint32_t r = (uint32_t)__builtin_amdgcn_ds_bpermute((((lane - 1) & 31) << 2), v);
  return (lane == 0) ? 0u : r;
}

template<int K, int L>
__global__ void __launch_bounds__(256) nemo_lds64_row_kernel(
    const uint32_t* __restrict__ packed, const float* __restrict__ xrot,
    const float* __restrict__ svec, float* __restrict__ part,
    int M, int N, int sk, int total_work, const uint32_t* __restrict__ tab) {
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  {
    const uint4* src = (const uint4*)tab;
    uint4* dst = (uint4*)s_tab;
    for (int i = tid; i < 4096; i += 256) dst[i] = src[i];
  }
  __syncthreads();
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (1u << BP) - 1u;
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t segv = w[wi] >> off;
        if (off && wi + 1 < K) segv |= w[wi + 1] << (32 - off);
        segv &= MASKBP;
        uint32_t prev = pw[wi] >> off;
        if (off && wi + 1 < K) prev |= pw[wi + 1] << (32 - off);
        prev &= MASKBP;
        uint32_t bits32 = ((uint32_t)segv << L) | ((uint32_t)prev >> (BP - L));
        float xe = xrot[cg * 8 + c] * svec[cg * 8 + c];
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd = (bits32 >> (sl * K)) & WMASK;
          uint32_t wb = s_tab[Wd];
          __half2 hv = *reinterpret_cast<const __half2*>(&wb);
          float2 f = __half22float2(hv);
          acc[sl * 2 + 0] = fmaf(f.x, xe, acc[sl * 2 + 0]);
          acc[sl * 2 + 1] = fmaf(f.y, xe, acc[sl * 2 + 1]);
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    float* po = part + (size_t)seg * M + row0;
    #pragma unroll
    for (int i = 0; i < 8; i++) po[i] = acc[i];
  }
}


template<int K, int L, int MR>
__global__ void __launch_bounds__(256) nemo_lds64_mr_batch_kernel(
    const uint32_t* __restrict__ packed, const uint32_t* __restrict__ xp,
    float* __restrict__ part, int M, int N, int sk, int total_work,
    const uint32_t* __restrict__ tab) {
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  {
    const uint4* src = (const uint4*)tab;
    uint4* dst = (uint4*)s_tab;
    for (int i = tid; i < 4096; i += 256) dst[i] = src[i];
  }
  __syncthreads();
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (1u << BP) - 1u;
  int ncg = N >> 3;
  int tg = blockIdx.z;
  int MRtot = gridDim.z * MR;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[MR][8];
    #pragma unroll
    for (int t = 0; t < MR; t++) for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      uint32_t segv[8];
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t a = w[wi] >> off;
        if (off && wi + 1 < K) a |= w[wi + 1] << (32 - off);
        a &= MASKBP;
        uint32_t b = pw[wi] >> off;
        if (off && wi + 1 < K) b |= pw[wi + 1] << (32 - off);
        b &= MASKBP;
        segv[c] = ((uint32_t)a << L) | ((uint32_t)b >> (BP - L));
      }
      #pragma unroll
      for (int cp = 0; cp < 4; cp++) {
        int c0 = cp * 2, c1 = c0 + 1;
        uint32_t bits0 = segv[c0], bits1 = segv[c1];
        uint32_t xr[MR];
        const uint32_t* xpp = xp + (size_t)(cg * 4 + cp) * MRtot + tg * MR;
        if constexpr (MR == 8) {
          uint4 v0 = *reinterpret_cast<const uint4*>(xpp);
          uint4 v1 = *reinterpret_cast<const uint4*>(xpp + 4);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
          xr[4]=v1.x; xr[5]=v1.y; xr[6]=v1.z; xr[7]=v1.w;
        } else if constexpr (MR == 4) {
          uint4 v0 = *reinterpret_cast<const uint4*>(xpp);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
        } else {
          #pragma unroll
          for (int t = 0; t < MR; t++) xr[t] = xpp[t];
        }
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd0 = (bits0 >> (sl * K)) & WMASK;
          uint32_t Wd1 = (bits1 >> (sl * K)) & WMASK;
          uint32_t b0 = s_tab[Wd0], b1 = s_tab[Wd1];
          uint32_t e_raw = (b0 & 0xFFFFu) | (b1 << 16);
          uint32_t o_raw = (b0 >> 16) | (b1 & 0xFFFF0000u);
          __half2 eh = *reinterpret_cast<const __half2*>(&e_raw);
          __half2 oh = *reinterpret_cast<const __half2*>(&o_raw);
          #pragma unroll
          for (int t = 0; t < MR; t++) {
            __half2 xh = *reinterpret_cast<const __half2*>(&xr[t]);
            acc[t][sl * 2 + 0] = amd_mixed_dot(eh, xh, acc[t][sl * 2 + 0], false);
            acc[t][sl * 2 + 1] = amd_mixed_dot(oh, xh, acc[t][sl * 2 + 1], false);
          }
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    #pragma unroll
    for (int t = 0; t < MR; t++) {
      float* po = part + ((size_t)(tg * MR + t) * sk + seg) * M + row0;
      #pragma unroll
      for (int i = 0; i < 8; i++) po[i] = acc[t][i];
    }
  }
}

template<int MR> __global__ void __launch_bounds__(128) nemo_lds64_epi_kernel(const float*, const float*, const float*, float*, int, int);
template<int K, int L, int LOGN>
void nemo_lds64_row_high_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn);
template<int K, int L, int MR, bool BATCH, int LOGN>
void nemo_lds64_mr_high_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int M, int N, int sk, int gridn, int ng);
template<int K, int L, int MR>
void nemo_lds64_mr_batch_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int M, int N, int sk, int gridn, int ng) {
  int total = (M / 256) * sk;
  hipStream_t st = cur_stream();
  dim3 gr(gridn, 1, ng);
  nemo_lds64_mr_batch_kernel<K, L, MR><<<gr, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), (const uint32_t*)xp.data_ptr(),
      part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M + 127) / 128, ng * MR);
  nemo_lds64_epi_kernel<MR><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
}

void launch_nemo_lds64_mr_batch(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t MR_, int64_t sk_, int64_t gridn,
    int64_t ng_) {
  int M = (int)M_, N = (int)N_, sk = (int)sk_, ng = (int)ng_;
  int logn = nemo_tab_logn(tab);
  #define NLDSB(KK, LL, RR) if (k_ == KK && L_ == LL && MR_ == RR) return nemo_lds64_mr_batch_t<KK, LL, RR>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn, ng);
  #define NLDSB2(KK, LL) NLDSB(KK, LL, 2) NLDSB(KK, LL, 4) NLDSB(KK, LL, 8)
  NLDSB2(4, 10) NLDSB2(5, 9) NLDSB2(6, 8)
  #undef NLDSB2
  #undef NLDSB
  #define NLDSBH(KK, LL, RR) if (k_ == KK && L_ == LL && MR_ == RR) { if (logn == 7) return nemo_lds64_mr_high_t<KK, LL, RR, true, 7>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn, ng); else return nemo_lds64_mr_high_t<KK, LL, RR, true, 10>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn, ng); }
  #define NLDSB2H(KK, LL) NLDSBH(KK, LL, 2) NLDSBH(KK, LL, 4) NLDSBH(KK, LL, 8)
  NLDSB2H(7, 8) NLDSB2H(8, 8) NLDSB2H(8, 9)
  #undef NLDSB2H
  #undef NLDSBH
  TORCH_CHECK(false, "nemo_lds64_mr_batch unsupported k/L/MR");
}

template<int K, int L, int MR>
__global__ void __launch_bounds__(256) nemo_lds64_mr_kernel(
    const uint32_t* __restrict__ packed, const uint32_t* __restrict__ xp,
    float* __restrict__ part, int M, int N, int sk, int total_work,
    const uint32_t* __restrict__ tab) {
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  {
    const uint4* src = (const uint4*)tab;
    uint4* dst = (uint4*)s_tab;
    for (int i = tid; i < 4096; i += 256) dst[i] = src[i];
  }
  __syncthreads();
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (1u << BP) - 1u;
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[MR][8];
    #pragma unroll
    for (int t = 0; t < MR; t++) for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      uint32_t segv[8], prev[8];
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t a = w[wi] >> off;
        if (off && wi + 1 < K) a |= w[wi + 1] << (32 - off);
        a &= MASKBP;
        uint32_t b = pw[wi] >> off;
        if (off && wi + 1 < K) b |= pw[wi + 1] << (32 - off);
        b &= MASKBP;
        segv[c] = ((uint32_t)a << L) | ((uint32_t)b >> (BP - L));
      }
      #pragma unroll
      for (int cp = 0; cp < 4; cp++) {
        int c0 = cp * 2, c1 = c0 + 1;
        uint32_t bits0 = segv[c0], bits1 = segv[c1];
        uint32_t xr[MR];
        const uint32_t* xpp = xp + (size_t)(cg * 4 + cp) * MR;
        if constexpr (MR == 8) {
          uint4 v0 = *reinterpret_cast<const uint4*>(xpp);
          uint4 v1 = *reinterpret_cast<const uint4*>(xpp + 4);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
          xr[4]=v1.x; xr[5]=v1.y; xr[6]=v1.z; xr[7]=v1.w;
        } else if constexpr (MR == 4) {
          uint4 v0 = *reinterpret_cast<const uint4*>(xpp);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
        } else {
          #pragma unroll
          for (int t = 0; t < MR; t++) xr[t] = xpp[t];
        }
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd0 = (bits0 >> (sl * K)) & WMASK;
          uint32_t Wd1 = (bits1 >> (sl * K)) & WMASK;
          uint32_t b0 = s_tab[Wd0], b1 = s_tab[Wd1];
          uint32_t e_raw = (b0 & 0xFFFFu) | (b1 << 16);
          uint32_t o_raw = (b0 >> 16) | (b1 & 0xFFFF0000u);
          __half2 eh = *reinterpret_cast<const __half2*>(&e_raw);
          __half2 oh = *reinterpret_cast<const __half2*>(&o_raw);
          #pragma unroll
          for (int t = 0; t < MR; t++) {
            __half2 xh = *reinterpret_cast<const __half2*>(&xr[t]);
            acc[t][sl * 2 + 0] = amd_mixed_dot(eh, xh, acc[t][sl * 2 + 0], false);
            acc[t][sl * 2 + 1] = amd_mixed_dot(oh, xh, acc[t][sl * 2 + 1], false);
          }
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    #pragma unroll
    for (int t = 0; t < MR; t++) {
      float* po = part + ((size_t)t * sk + seg) * M + row0;
      #pragma unroll
      for (int i = 0; i < 8; i++) po[i] = acc[t][i];
    }
  }
}

template<int MR>
__global__ void __launch_bounds__(128) nemo_lds64_epi_kernel(
    const float* __restrict__ part, const float* __restrict__ su,
    const float* __restrict__ dout, float* __restrict__ y, int M, int sk) {
  __shared__ float s[4][32];
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  int t = blockIdx.y;
  float v = 0.f;
  if (row < M) {
    const float* pt = part + (size_t)t * sk * M;
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += pt[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) {
    int m = 1 << st; float oth = __shfl_xor(v, m);
    v = ((tid & m) ? (oth - v) : (v + oth));
  }
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) y[(size_t)t * M + row] = v * 0.08838834764831845f * dout[row];
}

// ---- exp157 high-BPW (3.5/4.0 bpw, k=7/k=8) direct-row kernels ----
// Uses uint64 bit windows and hash+LUT codebook emission; exact codebook values,
// no 64KiB pair table (Wd needs 15/16 bits for L=8,k=7/8).
template<int K, int L, int LOGN>
__global__ void __launch_bounds__(256) nemo_lds64_row_high_kernel(
    const uint32_t* __restrict__ packed, const float* __restrict__ xrot,
    const float* __restrict__ svec, float* __restrict__ part,
    int M, int N, int sk, int total_work, const uint32_t* __restrict__ tab) {
  (void)tab;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (BP == 32) ? 0xFFFFFFFFu : ((uint32_t)((1ULL << BP) - 1ULL));
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t segv = w[wi] >> off;
        if (off && wi + 1 < K) segv |= w[wi + 1] << (32 - off);
        segv &= MASKBP;
        uint32_t prev = pw[wi] >> off;
        if (off && wi + 1 < K) prev |= pw[wi + 1] << (32 - off);
        prev &= MASKBP;
        uint64_t bits64 = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
        float xe = xrot[cg * 8 + c] * svec[cg * 8 + c];
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd = (uint32_t)((bits64 >> (sl * K)) & (uint64_t)WMASK);
          uint32_t wb = nemo_hash_emit<LOGN>(Wd);
          __half2 hv = *reinterpret_cast<const __half2*>(&wb);
          float2 f = __half22float2(hv);
          acc[sl * 2 + 0] = fmaf(f.x, xe, acc[sl * 2 + 0]);
          acc[sl * 2 + 1] = fmaf(f.y, xe, acc[sl * 2 + 1]);
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    float* po = part + (size_t)seg * M + row0;
    #pragma unroll
    for (int i = 0; i < 8; i++) po[i] = acc[i];
  }
}

template<int K, int L, int MR, bool BATCH, int LOGN>
__global__ void __launch_bounds__(256) nemo_lds64_mr_high_kernel(
    const uint32_t* __restrict__ packed, const uint32_t* __restrict__ xp,
    float* __restrict__ part, int M, int N, int sk, int total_work,
    const uint32_t* __restrict__ tab) {
  (void)tab;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tg = BATCH ? blockIdx.z : 0;
  int MRtot = BATCH ? (int)gridDim.z * MR : MR;
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (BP == 32) ? 0xFFFFFFFFu : ((uint32_t)((1ULL << BP) - 1ULL));
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[MR][8];
    #pragma unroll
    for (int t = 0; t < MR; t++) for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      uint64_t segv[8];
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t a = w[wi] >> off;
        if (off && wi + 1 < K) a |= w[wi + 1] << (32 - off);
        a &= MASKBP;
        uint32_t b = pw[wi] >> off;
        if (off && wi + 1 < K) b |= pw[wi + 1] << (32 - off);
        b &= MASKBP;
        segv[c] = ((uint64_t)a << L) | ((uint64_t)b >> (BP - L));
      }
      #pragma unroll
      for (int cp = 0; cp < 4; cp++) {
        uint64_t bits0 = segv[cp * 2], bits1 = segv[cp * 2 + 1];
        uint32_t xr[MR];
        const uint32_t* xpp = xp + (size_t)(cg * 4 + cp) * MRtot + tg * MR;
        if constexpr (MR == 8) {
          uint4 v0 = *reinterpret_cast<const uint4*>(xpp);
          uint4 v1 = *reinterpret_cast<const uint4*>(xpp + 4);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
          xr[4]=v1.x; xr[5]=v1.y; xr[6]=v1.z; xr[7]=v1.w;
        } else if constexpr (MR == 4) {
          uint4 v0 = *reinterpret_cast<const uint4*>(xpp);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
        } else {
          #pragma unroll
          for (int t = 0; t < MR; t++) xr[t] = xpp[t];
        }
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd0 = (uint32_t)((bits0 >> (sl * K)) & (uint64_t)WMASK);
          uint32_t Wd1 = (uint32_t)((bits1 >> (sl * K)) & (uint64_t)WMASK);
          uint32_t b0 = nemo_hash_emit<LOGN>(Wd0), b1 = nemo_hash_emit<LOGN>(Wd1);
          uint32_t e_raw = (b0 & 0xFFFFu) | (b1 << 16);
          uint32_t o_raw = (b0 >> 16) | (b1 & 0xFFFF0000u);
          __half2 eh = *reinterpret_cast<const __half2*>(&e_raw);
          __half2 oh = *reinterpret_cast<const __half2*>(&o_raw);
          #pragma unroll
          for (int t = 0; t < MR; t++) {
            __half2 xh = *reinterpret_cast<const __half2*>(&xr[t]);
            acc[t][sl * 2 + 0] = amd_mixed_dot(eh, xh, acc[t][sl * 2 + 0], false);
            acc[t][sl * 2 + 1] = amd_mixed_dot(oh, xh, acc[t][sl * 2 + 1], false);
          }
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    #pragma unroll
    for (int t = 0; t < MR; t++) {
      float* po;
      if constexpr (BATCH) po = part + ((size_t)(tg * MR + t) * sk + seg) * M + row0;
      else po = part + ((size_t)t * sk + seg) * M + row0;
      #pragma unroll
      for (int i = 0; i < 8; i++) po[i] = acc[t][i];
    }
  }
}

template<int K, int L, int LOGN>
void nemo_lds64_row_high_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn) {
  int total = (M / 256) * sk;
  hipStream_t st = cur_stream();
  nemo_lds64_row_high_kernel<K, L, LOGN><<<gridn, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
      part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M + 127) / 128, 1);
  nemo_lds64_epi_kernel<1><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
}

template<int K, int L, int MR, bool BATCH, int LOGN>
void nemo_lds64_mr_high_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int M, int N, int sk, int gridn, int ng) {
  int total = (M / 256) * sk;
  hipStream_t st = cur_stream();
  if constexpr (BATCH) {
    dim3 gr(gridn, 1, ng);
    nemo_lds64_mr_high_kernel<K, L, MR, true, LOGN><<<gr, 256, 0, st>>>(
        (const uint32_t*)packed.data_ptr(), (const uint32_t*)xp.data_ptr(),
        part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
    dim3 eg((M + 127) / 128, ng * MR);
    nemo_lds64_epi_kernel<MR><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
        dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
  } else {
    nemo_lds64_mr_high_kernel<K, L, MR, false, LOGN><<<gridn, 256, 0, st>>>(
        (const uint32_t*)packed.data_ptr(), (const uint32_t*)xp.data_ptr(),
        part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
    dim3 eg((M + 127) / 128, MR);
    nemo_lds64_epi_kernel<MR><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
        dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
  }
}

// High-precision MR verify path: fp32 x/sv accumulation matching the M=1 row
// kernel operation order (used by engine _expert_gemv for M=2..8 on k>=7).
template<int K, int L, int MR, int LOGN>
__global__ void __launch_bounds__(256) nemo_lds64_mr_f32_high_kernel(
    const uint32_t* __restrict__ packed, const float* __restrict__ xrot,
    const float* __restrict__ svec, float* __restrict__ part,
    int M, int N, int sk, int total_work) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (uint32_t)((1ULL << BP) - 1ULL);
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[MR][8];
    #pragma unroll
    for (int t = 0; t < MR; t++)
      #pragma unroll
      for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t segv = w[wi] >> off;
        if (off && wi + 1 < K) segv |= w[wi + 1] << (32 - off);
        segv &= MASKBP;
        uint32_t prev = pw[wi] >> off;
        if (off && wi + 1 < K) prev |= pw[wi + 1] << (32 - off);
        prev &= MASKBP;
        uint64_t bits64 = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
        int idx = cg * 8 + c;
        float sv = svec[idx];
        float xe[MR];
        #pragma unroll
        for (int t = 0; t < MR; t++) xe[t] = xrot[(size_t)t * N + idx] * sv;
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd = (uint32_t)((bits64 >> (sl * K)) & (uint64_t)WMASK);
          uint32_t wb = nemo_hash_emit<LOGN>(Wd);
          __half2 hv = *reinterpret_cast<const __half2*>(&wb);
          float2 f = __half22float2(hv);
          #pragma unroll
          for (int t = 0; t < MR; t++) {
            acc[t][sl * 2 + 0] = fmaf(f.x, xe[t], acc[t][sl * 2 + 0]);
            acc[t][sl * 2 + 1] = fmaf(f.y, xe[t], acc[t][sl * 2 + 1]);
          }
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    #pragma unroll
    for (int t = 0; t < MR; t++) {
      float* po = part + ((size_t)t * sk + seg) * M + row0;
      #pragma unroll
      for (int i = 0; i < 8; i++) po[i] = acc[t][i];
    }
  }
}

template<int K, int L, int MR, int LOGN>
void nemo_lds64_mr_f32_high_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    int M, int N, int sk, int gridn) {
  int total = (M / 256) * sk;
  hipStream_t st = cur_stream();
  nemo_lds64_mr_f32_high_kernel<K, L, MR, LOGN><<<gridn, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
      part.data_ptr<float>(), M, N, sk, total);
  dim3 eg((M + 127) / 128, MR);
  nemo_lds64_epi_kernel<MR><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
}

void launch_nemo_lds64_mr_f32_high(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t MR_,
    int64_t sk_, int64_t gridn) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  int logn = nemo_tab_logn(tab);
  #define HIF(KK,LL,RR,LG) if(k_==KK && L_==LL && MR_==RR && logn==LG) return nemo_lds64_mr_f32_high_t<KK,LL,RR,LG>(packed,su,xrot,svec,dout,y,part,M,N,sk,(int)gridn);
  #define HIAL(KK,LL,RR) HIF(KK,LL,RR,7) HIF(KK,LL,RR,10)
  #define HIK(KK,LL) HIAL(KK,LL,2) HIAL(KK,LL,4) HIAL(KK,LL,8)
  HIK(7,8) HIK(8,8) HIK(8,9)
  #undef HIK
  #undef HIAL
  #undef HIF
  TORCH_CHECK(false, "nemo_lds64_mr_f32_high unsupported k/L/MR/logn");
}

template<int K, int L>
void nemo_lds64_row_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn) {
  int total = (M / 256) * sk;
  hipStream_t st = cur_stream();
  nemo_lds64_row_kernel<K, L><<<gridn, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
      part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M + 127) / 128, 1);
  nemo_lds64_epi_kernel<1><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
}

template<int K, int L, int MR>
void nemo_lds64_mr_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int M, int N, int sk, int gridn) {
  int total = (M / 256) * sk;
  hipStream_t st = cur_stream();
  nemo_lds64_mr_kernel<K, L, MR><<<gridn, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), (const uint32_t*)xp.data_ptr(),
      part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M + 127) / 128, MR);
  nemo_lds64_epi_kernel<MR><<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
}

void launch_nemo_lds64(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_, int64_t gridn) {
  int M = (int)M_, N = (int)N_, sk = (int)sk_;
  int logn = nemo_tab_logn(tab);
  #define NLDS1(KK, LL) if (k_ == KK && L_ == LL) return nemo_lds64_row_t<KK, LL>(packed, su, xrot, svec, dout, y, part, tab, M, N, sk, (int)gridn);
  NLDS1(4, 10) NLDS1(5, 9) NLDS1(6, 8)
  #undef NLDS1
  #define NLDS1H(KK, LL) if (k_ == KK && L_ == LL) { if (logn == 7) return nemo_lds64_row_high_t<KK, LL, 7>(packed, su, xrot, svec, dout, y, part, tab, M, N, sk, (int)gridn); else return nemo_lds64_row_high_t<KK, LL, 10>(packed, su, xrot, svec, dout, y, part, tab, M, N, sk, (int)gridn); }
  NLDS1H(7, 8) NLDS1H(8, 8) NLDS1H(8, 9)
  #undef NLDS1H
  TORCH_CHECK(false, "nemo_lds64 unsupported k/L");
}

void launch_nemo_lds64_mr(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t MR_, int64_t sk_, int64_t gridn) {
  int M = (int)M_, N = (int)N_, sk = (int)sk_;
  int logn = nemo_tab_logn(tab);
  #define NLDSM(KK, LL, RR) if (k_ == KK && L_ == LL && MR_ == RR) return nemo_lds64_mr_t<KK, LL, RR>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn);
  #define NLDSK(KK, LL) NLDSM(KK, LL, 2) NLDSM(KK, LL, 4) NLDSM(KK, LL, 8)
  NLDSK(4, 10) NLDSK(5, 9) NLDSK(6, 8)
  #undef NLDSK
  #undef NLDSM
  #define NLDSMH(KK, LL, RR) if (k_ == KK && L_ == LL && MR_ == RR) { if (logn == 7) return nemo_lds64_mr_high_t<KK, LL, RR, false, 7>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn, 1); else return nemo_lds64_mr_high_t<KK, LL, RR, false, 10>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn, 1); }
  #define NLDSKH(KK, LL) NLDSMH(KK, LL, 2) NLDSMH(KK, LL, 4) NLDSMH(KK, LL, 8)
  NLDSKH(7, 8) NLDSKH(8, 8) NLDSKH(8, 9)
  #undef NLDSKH
  #undef NLDSMH
  TORCH_CHECK(false, "nemo_lds64_mr unsupported k/L/MR");
}


// exp155 decode fusion kernels (zero-spill): rmsnorm, clamped_relu2, wide_read/write,
// and fused LDS64 epi + ReLU^2 (w1) / epi + router-weighted accumulate (w2).
__global__ void __launch_bounds__(256) rmsnorm_vec_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
    int N, float eps) {
  __shared__ float red[256];
  int tid = threadIdx.x;
  float ss = 0.0f;
  for (int i = tid; i < N; i += 256) { float v = x[i]; ss += v * v; }
  red[tid] = ss; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 256) out[i] = x[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) clamped_relu2_kernel(
    const float* __restrict__ x, float* __restrict__ out, int N, float clamp_scale) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= N) return;
  float c = clamp_scale * tanhf(x[i] / clamp_scale);
  c = c > 0.0f ? c : 0.0f;
  out[i] = c * c;
}

__global__ void __launch_bounds__(256) wide_read_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    float* __restrict__ out, int N) {
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  for (int i = blockIdx.x * 256 + threadIdx.x; i < N; i += gridDim.x * 256) {
    out[i] = a0 * streams[i] + a1 * streams[N + i] + a2 * streams[2 * N + i];
  }
}

__global__ void __launch_bounds__(256) wide_write_kernel(
    const float* __restrict__ streams, const float* __restrict__ update,
    const float* __restrict__ wlogit, const float* __restrict__ rlogit,
    float* __restrict__ out, int N, float max_forget) {
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  for (int i = blockIdx.x * 256 + threadIdx.x; i < N; i += gridDim.x * 256) {
    float u = update[i];
    out[i] = g0 * streams[i] + w0 * u;
    out[N + i] = g1 * streams[N + i] + w1 * u;
    out[2 * N + i] = g2 * streams[2 * N + i] + w2 * u;
  }
}

__global__ void __launch_bounds__(128) nemo_lds64_epi_relu2_kernel(
    const float* __restrict__ part, const float* __restrict__ su,
    const float* __restrict__ dout, float* __restrict__ y, int M, int sk,
    float clamp_scale) {
  __shared__ float s[4][32];
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  int t = blockIdx.y;
  float v = 0.f;
  if (row < M) {
    const float* pt = part + (size_t)t * sk * M;
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += pt[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) {
    int m = 1 << st; float oth = __shfl_xor(v, m);
    v = ((tid & m) ? (oth - v) : (v + oth));
  }
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) {
    float z = v * 0.08838834764831845f * dout[row];
    float c = clamp_scale * tanhf(z / clamp_scale);
    c = c > 0.0f ? c : 0.0f;
    y[(size_t)t * M + row] = c * c;
  }
}

__global__ void __launch_bounds__(128) nemo_lds64_epi_acc_kernel(
    const float* __restrict__ part, const float* __restrict__ su,
    const float* __restrict__ dout, float* __restrict__ zacc, int M, int sk,
    float alpha, int add_flag) {
  __shared__ float s[4][32];
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  int t = blockIdx.y;
  float v = 0.f;
  if (row < M) {
    const float* pt = part + (size_t)t * sk * M;
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += pt[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) {
    int m = 1 << st; float oth = __shfl_xor(v, m);
    v = ((tid & m) ? (oth - v) : (v + oth));
  }
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) {
    float y = v * 0.08838834764831845f * dout[row];
    float* dst = zacc + (size_t)t * M + row;
    *dst = add_flag ? (*dst + alpha * y) : (alpha * y);
  }
}

void launch_rmsnorm_vec(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t N, double eps) {
  hipStream_t st = cur_stream();
  rmsnorm_vec_kernel<<<1, 256, 0, st>>>(x.data_ptr<float>(), w.data_ptr<float>(),
      out.data_ptr<float>(), (int)N, (float)eps);
}
void launch_clamped_relu2(torch::Tensor x, torch::Tensor out, int64_t N, double clamp_scale) {
  hipStream_t st = cur_stream();
  clamped_relu2_kernel<<<((int)N + 255) / 256, 256, 0, st>>>(x.data_ptr<float>(),
      out.data_ptr<float>(), (int)N, (float)clamp_scale);
}
void launch_wide_read(torch::Tensor streams, torch::Tensor logit, torch::Tensor out, int64_t N) {
  hipStream_t st = cur_stream();
  int grid = ((int)N + 255) / 256; if (grid > 32) grid = 32;
  wide_read_kernel<<<grid, 256, 0, st>>>(streams.data_ptr<float>(), logit.data_ptr<float>(),
      out.data_ptr<float>(), (int)N);
}
void launch_wide_write(torch::Tensor streams, torch::Tensor update, torch::Tensor wlogit,
    torch::Tensor rlogit, torch::Tensor out, int64_t N, double max_forget) {
  hipStream_t st = cur_stream();
  int grid = ((int)N + 255) / 256; if (grid > 32) grid = 32;
  wide_write_kernel<<<grid, 256, 0, st>>>(streams.data_ptr<float>(), update.data_ptr<float>(),
      wlogit.data_ptr<float>(), rlogit.data_ptr<float>(), out.data_ptr<float>(),
      (int)N, (float)max_forget);
}

template<int K, int L, int LOGN>
void nemo_lds64_w1_act_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn, float clamp_scale) {
  int total = (M / 256) * sk; hipStream_t st = cur_stream();
  if constexpr (K >= 7) {
    nemo_lds64_row_high_kernel<K, L, LOGN><<<gridn, 256, 0, st>>>(
        (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
        part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  } else {
    nemo_lds64_row_kernel<K, L><<<gridn, 256, 0, st>>>(
        (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
        part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  }
  dim3 eg((M + 127) / 128, 1);
  nemo_lds64_epi_relu2_kernel<<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk, clamp_scale);
}
void launch_nemo_lds64_w1_act(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_,
    int64_t gridn, double clamp_scale) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  int logn = nemo_tab_logn(tab);
  #define NW1(KK,LL) if(k_==KK && L_==LL) return nemo_lds64_w1_act_t<KK,LL,0>(packed,su,xrot,svec,dout,y,part,tab,M,N,sk,(int)gridn,(float)clamp_scale);
  #define NW1H(KK,LL) if(k_==KK && L_==LL) { if(logn==7) return nemo_lds64_w1_act_t<KK,LL,7>(packed,su,xrot,svec,dout,y,part,tab,M,N,sk,(int)gridn,(float)clamp_scale); else return nemo_lds64_w1_act_t<KK,LL,10>(packed,su,xrot,svec,dout,y,part,tab,M,N,sk,(int)gridn,(float)clamp_scale); }
  NW1(4,10) NW1(5,9) NW1(6,8)
  #undef NW1
  NW1H(7,8) NW1H(8,8) NW1H(8,9)
  #undef NW1H
  TORCH_CHECK(false, "nemo_lds64_w1_act unsupported k/L");
}
template<int K, int L, int LOGN>
void nemo_lds64_w2_acc_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor zacc, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn, float alpha, int add_flag) {
  int total = (M / 256) * sk; hipStream_t st = cur_stream();
  if constexpr (K >= 7) {
    nemo_lds64_row_high_kernel<K, L, LOGN><<<gridn, 256, 0, st>>>(
        (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
        part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  } else {
    nemo_lds64_row_kernel<K, L><<<gridn, 256, 0, st>>>(
        (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
        part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  }
  dim3 eg((M + 127) / 128, 1);
  nemo_lds64_epi_acc_kernel<<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), zacc.data_ptr<float>(), M, sk, alpha, add_flag);
}
void launch_nemo_lds64_w2_acc(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor zacc, torch::Tensor part,
    torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_,
    int64_t gridn, double alpha, int64_t add_flag) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  int logn = nemo_tab_logn(tab);
  #define NW2(KK,LL) if(k_==KK && L_==LL) return nemo_lds64_w2_acc_t<KK,LL,0>(packed,su,xrot,svec,dout,zacc,part,tab,M,N,sk,(int)gridn,(float)alpha,(int)add_flag);
  #define NW2H(KK,LL) if(k_==KK && L_==LL) { if(logn==7) return nemo_lds64_w2_acc_t<KK,LL,7>(packed,su,xrot,svec,dout,zacc,part,tab,M,N,sk,(int)gridn,(float)alpha,(int)add_flag); else return nemo_lds64_w2_acc_t<KK,LL,10>(packed,su,xrot,svec,dout,zacc,part,tab,M,N,sk,(int)gridn,(float)alpha,(int)add_flag); }
  NW2(4,10) NW2(5,9) NW2(6,8)
  #undef NW2
  NW2H(7,8) NW2H(8,8) NW2H(8,9)
  #undef NW2H
  TORCH_CHECK(false, "nemo_lds64_w2_acc unsupported k/L");
}


// exp155b gridDim.z batched MoE decode kernels (zero-spill)
// desc[16] per expert: 0 w1_packed,1 w1_svec,2 w1_xrot,3 w1_part,4 w1_su,5 w1_dout,6 h_out,
// 8 w2_packed,9 w2_svec,10 w2_xrot,11 w2_part,12 w2_su,13 w2_dout,14 y_out,15 alpha_bits
#define NEMO_DESC_STRIDE 16
__device__ __forceinline__ const float* desc_f(const int64_t* d, int idx) {
  return reinterpret_cast<const float*>((uintptr_t)d[idx]);
}
__device__ __forceinline__ float* desc_fw(const int64_t* d, int idx) {
  return reinterpret_cast<float*>((uintptr_t)d[idx]);
}

template<int K, int L, int LOGN>
__global__ void __launch_bounds__(256) nemo_lds64_row_batched_high_kernel(
    const int64_t* __restrict__ desc, int zoff, int doff,
    int M, int N, int sk, int total_work, const uint32_t* __restrict__ tab) {
  (void)tab;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t* d = desc + (zoff + blockIdx.z) * NEMO_DESC_STRIDE;
  const uint32_t* packed = reinterpret_cast<const uint32_t*>((uintptr_t)d[doff + 0]);
  const float* svec = desc_f(d, doff + 1);
  const float* xrot = desc_f(d, doff + 2);
  float* part = desc_fw(d, doff + 3);
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (BP == 32) ? 0xFFFFFFFFu : ((uint32_t)((1ULL << BP) - 1ULL));
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t segv = w[wi] >> off;
        if (off && wi + 1 < K) segv |= w[wi + 1] << (32 - off);
        segv &= MASKBP;
        uint32_t prev = pw[wi] >> off;
        if (off && wi + 1 < K) prev |= pw[wi + 1] << (32 - off);
        prev &= MASKBP;
        uint64_t bits64 = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
        float xe = xrot[cg * 8 + c] * svec[cg * 8 + c];
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd = (uint32_t)((bits64 >> (sl * K)) & (uint64_t)WMASK);
          uint32_t wb = nemo_hash_emit<LOGN>(Wd);
          __half2 hv = *reinterpret_cast<const __half2*>(&wb);
          float2 f = __half22float2(hv);
          acc[sl * 2 + 0] = fmaf(f.x, xe, acc[sl * 2 + 0]);
          acc[sl * 2 + 1] = fmaf(f.y, xe, acc[sl * 2 + 1]);
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    float* po = part + (size_t)seg * M + row0;
    #pragma unroll
    for (int i = 0; i < 8; i++) po[i] = acc[i];
  }
}

template<int K, int L>
__global__ void __launch_bounds__(256) nemo_lds64_row_batched_kernel(
    const int64_t* __restrict__ desc, int zoff, int doff,
    int M, int N, int sk, int total_work, const uint32_t* __restrict__ tab) {
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  {
    const uint4* src = (const uint4*)tab;
    uint4* dst = (uint4*)s_tab;
    for (int i = tid; i < 4096; i += 256) dst[i] = src[i];
  }
  __syncthreads();
  const int64_t* d = desc + (zoff + blockIdx.z) * NEMO_DESC_STRIDE;
  const uint32_t* packed = reinterpret_cast<const uint32_t*>((uintptr_t)d[doff + 0]);
  const float* svec = desc_f(d, doff + 1);
  const float* xrot = desc_f(d, doff + 2);
  float* part = desc_fw(d, doff + 3);
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  constexpr uint32_t MASKBP = (1u << BP) - 1u;
  int ncg = N >> 3;
  for (int work = blockIdx.x * 8 + warp; work < total_work; work += gridDim.x * 8) {
    int tr = work / sk, seg = work - tr * sk;
    const uint32_t* prow = packed + (size_t)tr * ncg * K * 32;
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
    int base = ncg / sk, rem = ncg - base * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int cg = cg0; cg < cg1; cg++) {
      const uint32_t* p = prow + (size_t)cg * K * 32 + lane;
      uint32_t w[K], pw[K];
      #pragma unroll
      for (int j = 0; j < K; j++) w[j] = p[j * 32];
      #pragma unroll
      for (int j = 0; j < K; j++) pw[j] = nemo_prev_lane(w[j], lane);
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        int bit = c * BP, wi = bit >> 5, off = bit & 31;
        uint32_t segv = w[wi] >> off;
        if (off && wi + 1 < K) segv |= w[wi + 1] << (32 - off);
        segv &= MASKBP;
        uint32_t prev = pw[wi] >> off;
        if (off && wi + 1 < K) prev |= pw[wi + 1] << (32 - off);
        prev &= MASKBP;
        uint32_t bits32 = ((uint32_t)segv << L) | ((uint32_t)prev >> (BP - L));
        float xe = xrot[cg * 8 + c] * svec[cg * 8 + c];
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
          uint32_t Wd = (bits32 >> (sl * K)) & WMASK;
          uint32_t wb = s_tab[Wd];
          __half2 hv = *reinterpret_cast<const __half2*>(&wb);
          float2 f = __half22float2(hv);
          acc[sl * 2 + 0] = fmaf(f.x, xe, acc[sl * 2 + 0]);
          acc[sl * 2 + 1] = fmaf(f.y, xe, acc[sl * 2 + 1]);
        }
      }
    }
    int row0 = tr * 256 + lane * 8;
    float* po = part + (size_t)seg * M + row0;
    #pragma unroll
    for (int i = 0; i < 8; i++) po[i] = acc[i];
  }
}

__global__ void __launch_bounds__(128) nemo_lds64_w1_epi_batched_kernel(
    const int64_t* __restrict__ desc, int zoff, int M, int sk, float clamp_scale) {
  __shared__ float s[4][32];
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  const int64_t* d = desc + (zoff + blockIdx.z) * NEMO_DESC_STRIDE;
  const float* part = desc_f(d, 3);
  const float* su = desc_f(d, 4);
  const float* dout = desc_f(d, 5);
  float* y = desc_fw(d, 6);
  float v = 0.f;
  if (row < M) {
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += part[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) { int m = 1 << st; float oth = __shfl_xor(v, m); v = ((tid & m) ? (oth - v) : (v + oth)); }
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) {
    float z = v * 0.08838834764831845f * dout[row];
    float c = clamp_scale * tanhf(z / clamp_scale);
    c = c > 0.0f ? c : 0.0f;
    y[row] = c * c;
  }
}

__global__ void __launch_bounds__(128) nemo_lds64_w2_epi_batched_kernel(
    const int64_t* __restrict__ desc, int zoff, int M, int sk) {
  __shared__ float s[4][32];
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  const int64_t* d = desc + (zoff + blockIdx.z) * NEMO_DESC_STRIDE;
  const float* part = desc_f(d, 11);
  const float* su = desc_f(d, 12);
  const float* dout = desc_f(d, 13);
  float* y = desc_fw(d, 14);
  float v = 0.f;
  if (row < M) {
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += part[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) { int m = 1 << st; float oth = __shfl_xor(v, m); v = ((tid & m) ? (oth - v) : (v + oth)); }
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) y[row] = v * 0.08838834764831845f * dout[row];
}

__global__ void __launch_bounds__(256) prewht_batched_w2_kernel(
    const int64_t* __restrict__ desc, const float* __restrict__ signs,
    int N, int blk) {
  __shared__ float buf0[2048];
  __shared__ float buf1[2048];
  int t = blockIdx.z, chunk = blockIdx.x;
  const int64_t* d = desc + t * NEMO_DESC_STRIDE;
  const float* x = desc_f(d, 6);
  float* out = desc_fw(d, 10);
  int base = chunk * blk, tid = threadIdx.x;
  for (int i = tid; i < blk; i += 256) buf0[i] = x[base + i] * signs[base + i];
  __syncthreads();
  float* src = buf0; float* dst = buf1;
  for (int stage = 1; stage < blk; stage <<= 1) {
    for (int p = tid; p < (blk >> 1); p += 256) {
      int g = p / stage, off = p - g * stage;
      int i0 = g * (stage << 1) + off, i1 = i0 + stage;
      float a = src[i0], b = src[i1];
      dst[i0] = a + b; dst[i1] = a - b;
    }
    __syncthreads();
    float* tmp = src; src = dst; dst = tmp;
  }
  float sc = rsqrtf((float)blk);
  for (int i = tid; i < blk; i += 256) out[base + i] = src[i] * sc;
}
__global__ void __launch_bounds__(256) moe_reduce_batched_kernel(
    const int64_t* __restrict__ desc, int nexp, int M, float* __restrict__ zacc) {
  int row = blockIdx.x * 256 + threadIdx.x;
  if (row >= M) return;
  float acc = 0.f;
  for (int e = 0; e < nexp; e++) {
    const int64_t* d = desc + e * NEMO_DESC_STRIDE;
    const float* y = desc_f(d, 14);
    uint32_t ab = (uint32_t)d[15];
    float alpha = __uint_as_float(ab);
    acc += alpha * y[row];
  }
  zacc[row] = acc;
}

template<int K, int L>
void nemo_lds64_row_batched_t(torch::Tensor desc, int zoff, int doff, int ng, int M, int N, int sk,
    int gridn, torch::Tensor tab) {
  int total = (M / 256) * sk;
  dim3 g((unsigned)gridn, 1, (unsigned)ng);
  nemo_lds64_row_batched_kernel<K, L><<<g, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), zoff, doff, M, N, sk, total,
      (const uint32_t*)tab.data_ptr());
}
template<int K, int L, int LOGN>
void nemo_lds64_row_batched_high_t(torch::Tensor desc, int zoff, int doff, int ng, int M, int N,
    int sk, int gridn, torch::Tensor tab) {
  int total = (M / 256) * sk;
  dim3 g((unsigned)gridn, 1, (unsigned)ng);
  nemo_lds64_row_batched_high_kernel<K, L, LOGN><<<g, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), zoff, doff, M, N, sk, total,
      (const uint32_t*)tab.data_ptr());
}
void launch_nemo_lds64_row_batched(torch::Tensor desc, int64_t zoff, int64_t doff, int64_t ng,
    int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_, int64_t gridn, torch::Tensor tab) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  int logn = nemo_tab_logn(tab);
  #define NRB(KK,LL) if(k_==KK && L_==LL) return nemo_lds64_row_batched_t<KK,LL>(desc,(int)zoff,(int)doff,(int)ng,M,N,sk,(int)gridn,tab);
  NRB(4,10) NRB(5,9) NRB(6,8)
  #undef NRB
  #define NRBH(KK,LL) if(k_==KK && L_==LL) { if(logn==7) return nemo_lds64_row_batched_high_t<KK,LL,7>(desc,(int)zoff,(int)doff,(int)ng,M,N,sk,(int)gridn,tab); else return nemo_lds64_row_batched_high_t<KK,LL,10>(desc,(int)zoff,(int)doff,(int)ng,M,N,sk,(int)gridn,tab); }
  NRBH(7,8) NRBH(8,8) NRBH(8,9)
  #undef NRBH
  TORCH_CHECK(false, "row_batched unsupported k/L");
}
void launch_nemo_lds64_w1_epi_batched(torch::Tensor desc, int64_t zoff, int64_t ng,
    int64_t M_, int64_t sk_, double clamp_scale) {
  int M=(int)M_, sk=(int)sk_;
  dim3 g((M + 127) / 128, 1, (unsigned)ng);
  nemo_lds64_w1_epi_batched_kernel<<<g, 128, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)zoff, M, sk, (float)clamp_scale);
}
void launch_nemo_lds64_w2_epi_batched(torch::Tensor desc, int64_t zoff, int64_t ng,
    int64_t M_, int64_t sk_) {
  int M=(int)M_, sk=(int)sk_;
  dim3 g((M + 127) / 128, 1, (unsigned)ng);
  nemo_lds64_w2_epi_batched_kernel<<<g, 128, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)zoff, M, sk);
}
void launch_prewht_batched_w2(torch::Tensor desc, int64_t ng, torch::Tensor signs,
    int64_t N_, int64_t blk_) {
  int N=(int)N_, blk=(int)blk_;
  dim3 g((unsigned)(N / blk), 1, (unsigned)ng);
  prewht_batched_w2_kernel<<<g, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), signs.data_ptr<float>(), N, blk);
}
void launch_moe_reduce_batched(torch::Tensor desc, int64_t nexp, int64_t M_, torch::Tensor zacc) {
  int M=(int)M_;
  moe_reduce_batched_kernel<<<((M + 255) / 256), 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)nexp, M, zacc.data_ptr<float>());
}


// exp155c decode fusion: wide_read + RMSNorm, MoE reduce + RMSNorm
__device__ __forceinline__ float warp_sum32(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
  return v;
}

__global__ void __launch_bounds__(1024) wide_read_rmsnorm_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    const float* __restrict__ weight, float* __restrict__ out, int N, float eps) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float v = a0 * streams[i] + a1 * streams[N + i] + a2 * streams[2 * N + i];
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) out[i] = buf[i] * inv * weight[i];
}

__global__ void __launch_bounds__(1024) moe_reduce_rmsnorm_batched_kernel(
    const int64_t* __restrict__ desc, int nexp, int M,
    const float* __restrict__ weight, float* __restrict__ out, float eps,
    float a0, float a1, float a2, float a3, float a4,
    float a5, float a6, float a7, float a8, float a9) {
  __shared__ float buf[1024];
  __shared__ float red[32];
  float aa[10] = {a0,a1,a2,a3,a4,a5,a6,a7,a8,a9};
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float ss = 0.0f;
  for (int row = tid; row < M; row += 1024) {
    float acc = 0.f;
    for (int e = 0; e < nexp; e++) {
      const int64_t* d = desc + e * NEMO_DESC_STRIDE;
      const float* y = desc_f(d, 14);
      acc += aa[e] * y[row];
    }
    buf[row] = acc; ss += acc * acc;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)M + eps);
  for (int row = tid; row < M; row += 1024) out[row] = buf[row] * inv * weight[row];
}

// Graph-safe GPU descriptor gather for the MoE post trunk (exp156 decode graph).
__global__ void __launch_bounds__(256) moe_gather_desc_kernel(
    const int64_t* __restrict__ rows_tpl,
    const int64_t* __restrict__ expert_tbl,
    const int64_t* __restrict__ route_ids,
    int64_t* __restrict__ desc,
    int64_t* __restrict__ saved_routes,
    int layer, int nexp,
    int64_t p1_base, int64_t h_base, int64_t x2_base, int64_t p2_base, int64_t y_base,
    int64_t p1_stride, int64_t p2_stride) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nexp * 16) return;
  int rank = idx >> 4, field = idx & 15;
  int eid = (int)route_ids[rank];
  int64_t v = rows_tpl[((int64_t)layer * 512 + eid) * 16 + field];
  if (field == 0) v = expert_tbl[((int64_t)layer * 512 + eid) * 2 + 0];
  else if (field == 8) v = expert_tbl[((int64_t)layer * 512 + eid) * 2 + 1];
  else if (field == 3) v = p1_base + (int64_t)rank * p1_stride;
  else if (field == 6) v = h_base + (int64_t)rank * (4096 * 4);
  else if (field == 10) v = x2_base + (int64_t)rank * (4096 * 4);
  else if (field == 11) v = p2_base + (int64_t)rank * p2_stride;
  else if (field == 14) v = y_base + (int64_t)rank * (768 * 4);
  desc[rank * 16 + field] = v;
  if (field == 0) saved_routes[layer * 16 + rank] = eid;
}

void launch_moe_gather_desc(torch::Tensor rows_tpl, torch::Tensor expert_tbl,
    torch::Tensor route_ids, torch::Tensor desc, torch::Tensor saved_routes,
    int64_t layer_, int64_t nexp_, int64_t p1_base, int64_t h_base, int64_t x2_base,
    int64_t p2_base, int64_t y_base, int64_t p1_stride, int64_t p2_stride) {
  int nexp = (int)nexp_;
  int tot = nexp * 16;
  int blocks = (tot + 255) / 256;
  moe_gather_desc_kernel<<<blocks, 256, 0, cur_stream()>>>(
      (const int64_t*)rows_tpl.data_ptr(), (const int64_t*)expert_tbl.data_ptr(),
      (const int64_t*)route_ids.data_ptr(), (int64_t*)desc.data_ptr(),
      (int64_t*)saved_routes.data_ptr(), (int)layer_, nexp,
      p1_base, h_base, x2_base, p2_base, y_base, p1_stride, p2_stride);
}

// Device-weight variant of moe_reduce_rmsnorm_batched for graph capture.
__global__ void __launch_bounds__(1024) moe_reduce_rmsnorm_batched_dev_kernel(
    const int64_t* __restrict__ desc, int nexp, int M,
    const float* __restrict__ weight, float* __restrict__ out, float eps,
    const float* __restrict__ alphas) {
  __shared__ float buf[1024];
  __shared__ float red[32];
  float aa[10];
  #pragma unroll
  for (int i = 0; i < 10; i++) aa[i] = (i < nexp) ? alphas[i] : 0.f;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float ss = 0.0f;
  for (int row = tid; row < M; row += 1024) {
    float acc = 0.f;
    for (int e = 0; e < nexp; e++) {
      const int64_t* d = desc + e * NEMO_DESC_STRIDE;
      const float* y = desc_f(d, 14);
      acc += aa[e] * y[row];
    }
    buf[row] = acc; ss += acc * acc;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)M + eps);
  for (int row = tid; row < M; row += 1024) out[row] = buf[row] * inv * weight[row];
}

void launch_moe_reduce_rmsnorm_batched_dev(torch::Tensor desc, int64_t nexp, int64_t M,
    torch::Tensor weight, torch::Tensor out, double eps, torch::Tensor alphas) {
  moe_reduce_rmsnorm_batched_dev_kernel<<<1, 1024, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)nexp, (int)M, weight.data_ptr<float>(),
      out.data_ptr<float>(), (float)eps, alphas.data_ptr<float>());
}

void launch_wide_read_rmsnorm(torch::Tensor streams, torch::Tensor logit,
    torch::Tensor weight, torch::Tensor out, int64_t N, double eps) {
  wide_read_rmsnorm_kernel<<<1, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit.data_ptr<float>(), weight.data_ptr<float>(),
      out.data_ptr<float>(), (int)N, (float)eps);
}
void launch_moe_reduce_rmsnorm_batched(torch::Tensor desc, int64_t nexp, int64_t M,
    torch::Tensor weight, torch::Tensor out, double eps, std::vector<double> alphas) {
  float a[10] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  int na = (int)alphas.size(); if (na > 10) na = 10;
  for (int i = 0; i < na; i++) a[i] = (float)alphas[i];
  moe_reduce_rmsnorm_batched_kernel<<<1, 1024, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)nexp, (int)M, weight.data_ptr<float>(),
      out.data_ptr<float>(), (float)eps,
      a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]);
}

__global__ void __launch_bounds__(1024) wide_write_read_norm_kernel(
    const float* __restrict__ streams, const float* __restrict__ update,
    const float* __restrict__ wlogit, const float* __restrict__ rlogit,
    const float* __restrict__ flogit, const float* __restrict__ weight,
    float* __restrict__ out_streams, float* __restrict__ out_norm,
    int N, float max_forget, float eps) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  float a0 = sigmoid_f(flogit[0]), a1 = sigmoid_f(flogit[1]), a2 = sigmoid_f(flogit[2]);
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float u = update[i];
    float s0 = g0 * streams[i] + w0 * u;
    float s1 = g1 * streams[N + i] + w1 * u;
    float s2 = g2 * streams[2 * N + i] + w2 * u;
    out_streams[i] = s0; out_streams[N + i] = s1; out_streams[2 * N + i] = s2;
    float v = a0 * s0 + a1 * s1 + a2 * s2;
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) out_norm[i] = buf[i] * inv * weight[i];
}
void launch_wide_write_read_norm(torch::Tensor streams, torch::Tensor update,
    torch::Tensor wlogit, torch::Tensor rlogit, torch::Tensor flogit,
    torch::Tensor weight, torch::Tensor out_streams, torch::Tensor out_norm,
    int64_t N, double max_forget, double eps) {
  wide_write_read_norm_kernel<<<1, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), update.data_ptr<float>(), wlogit.data_ptr<float>(),
      rlogit.data_ptr<float>(), flogit.data_ptr<float>(), weight.data_ptr<float>(),
      out_streams.data_ptr<float>(), out_norm.data_ptr<float>(), (int)N,
      (float)max_forget, (float)eps);
}

// ---- Fused producer + block-Hadamard prewht kernels (exp156 decode) ----
template<int BLK>
__device__ __forceinline__ void hadamard_store_parallel(float* buf, float* __restrict__ pw,
    int N, int tid, int nthr) {
  int nchunks = N / BLK;
  int half = BLK >> 1;
  int total = nchunks * half;
  #pragma unroll
  for (int stage = 1; stage < BLK; stage <<= 1) {
    for (int pp = tid; pp < total; pp += nthr) {
      int c = pp / half;
      int p = pp - c * half;
      int g = p / stage;
      int off = p - g * stage;
      int base = c * BLK;
      int i0 = base + g * (stage << 1) + off;
      int i1 = i0 + stage;
      float a = buf[i0], b = buf[i1];
      buf[i0] = a + b; buf[i1] = a - b;
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)BLK);
  for (int i = tid; i < N; i += nthr) pw[i] = buf[i] * sc;
  __syncthreads();
}

__global__ void __launch_bounds__(1024) wide_read_rmsnorm_pw_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    const float* __restrict__ weight, float* __restrict__ out, int N, float eps,
    const float* __restrict__ signs, float* __restrict__ pw, int blk) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float v = a0 * streams[i] + a1 * streams[N + i] + a2 * streams[2 * N + i];
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    float xv = buf[i] * inv * weight[i];
    out[i] = xv;
    buf[i] = xv * signs[i];
  }
  __syncthreads();
  if (blk == 512) hadamard_store_parallel<512>(buf, pw, N, tid, 1024);
  else hadamard_store_parallel<2048>(buf, pw, N, tid, 1024);
}

__global__ void __launch_bounds__(1024) wide_read_rmsnorm2_pw_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ logit1, const float* __restrict__ weight1,
    const float* __restrict__ logit2, const float* __restrict__ weight2,
    float* __restrict__ out1, float* __restrict__ out2, int N, float eps,
    const float* __restrict__ signs, float* __restrict__ pw1, float* __restrict__ pw2,
    int pw2_flag, int blk) {
  __shared__ float buf1[3072];
  __shared__ float buf2[3072];
  __shared__ float red1[32];
  __shared__ float red2[32];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float a0 = sigmoid_f(logit1[0]), a1 = sigmoid_f(logit1[1]), a2 = sigmoid_f(logit1[2]);
  float b0 = sigmoid_f(logit2[0]), b1 = sigmoid_f(logit2[1]), b2 = sigmoid_f(logit2[2]);
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float x0 = streams[i], x1 = streams[N + i], x2 = streams[2 * N + i];
    float v1 = a0 * x0 + a1 * x1 + a2 * x2;
    float v2 = b0 * x0 + b1 * x1 + b2 * x2;
    buf1[i] = v1; buf2[i] = v2; s1 += v1 * v1; s2 += v2 * v2;
  }
  s1 = warp_sum32(s1); s2 = warp_sum32(s2);
  if (lane == 0) { red1[warp] = s1; red2[warp] = s2; }
  __syncthreads();
  if (warp == 0) {
    float v1 = (lane < 32) ? red1[lane] : 0.0f;
    float v2 = (lane < 32) ? red2[lane] : 0.0f;
    v1 = warp_sum32(v1); v2 = warp_sum32(v2);
    if (lane == 0) { red1[0] = v1; red2[0] = v2; }
  }
  __syncthreads();
  float inv1 = rsqrtf(red1[0] / (float)N + eps);
  float inv2 = rsqrtf(red2[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    float xv1 = buf1[i] * inv1 * weight1[i];
    float xv2 = buf2[i] * inv2 * weight2[i];
    out1[i] = xv1; out2[i] = xv2;
    buf1[i] = xv1 * signs[i];
    buf2[i] = xv2 * signs[i];
  }
  __syncthreads();
  if (blk == 512) {
    hadamard_store_parallel<512>(buf1, pw1, N, tid, 1024);
    if (pw2_flag) hadamard_store_parallel<512>(buf2, pw2, N, tid, 1024);
  } else {
    hadamard_store_parallel<2048>(buf1, pw1, N, tid, 1024);
    if (pw2_flag) hadamard_store_parallel<2048>(buf2, pw2, N, tid, 1024);
  }
}

__global__ void __launch_bounds__(1024) wide_write_read_norm_pw_kernel(
    const float* __restrict__ streams, const float* __restrict__ update,
    const float* __restrict__ wlogit, const float* __restrict__ rlogit,
    const float* __restrict__ flogit, const float* __restrict__ weight,
    float* __restrict__ out_streams, float* __restrict__ out_norm,
    int N, float max_forget, float eps,
    const float* __restrict__ signs, float* __restrict__ pw, int blk) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  float a0 = sigmoid_f(flogit[0]), a1 = sigmoid_f(flogit[1]), a2 = sigmoid_f(flogit[2]);
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float u = update[i];
    float s0 = g0 * streams[i] + w0 * u;
    float s1 = g1 * streams[N + i] + w1 * u;
    float s2 = g2 * streams[2 * N + i] + w2 * u;
    out_streams[i] = s0; out_streams[N + i] = s1; out_streams[2 * N + i] = s2;
    float v = a0 * s0 + a1 * s1 + a2 * s2;
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    float xv = buf[i] * inv * weight[i];
    out_norm[i] = xv;
    buf[i] = xv * signs[i];
  }
  __syncthreads();
  if (blk == 512) hadamard_store_parallel<512>(buf, pw, N, tid, 1024);
  else hadamard_store_parallel<2048>(buf, pw, N, tid, 1024);
}

__global__ void __launch_bounds__(1024) clamped_relu2_pw_kernel(
    const float* __restrict__ x, float* __restrict__ out, int N, float clamp_scale,
    const float* __restrict__ signs, float* __restrict__ pw, int blk) {
  __shared__ float buf[2048];
  int tid = threadIdx.x;
  int base = blockIdx.x * blk;
  for (int j = tid; j < blk; j += 1024) {
    int idx = base + j;
    float c = clamp_scale * tanhf(x[idx] / clamp_scale);
    c = c > 0.0f ? c : 0.0f;
    float xv = c * c;
    out[idx] = xv;
    buf[j] = xv * signs[idx];
  }
  __syncthreads();
  #pragma unroll
  for (int stage = 1; stage < 2048; stage <<= 1) {
    if (stage >= blk) break;
    for (int p = tid; p < (blk >> 1); p += 1024) {
      int g = p / stage;
      int off = p - g * stage;
      int i0 = g * (stage << 1) + off;
      int i1 = i0 + stage;
      float a = buf[i0], b = buf[i1];
      buf[i0] = a + b; buf[i1] = a - b;
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)blk);
  for (int j = tid; j < blk; j += 1024) pw[base + j] = buf[j] * sc;
}

void launch_wide_read_rmsnorm_pw(torch::Tensor streams, torch::Tensor logit,
    torch::Tensor weight, torch::Tensor out, double eps, torch::Tensor signs,
    torch::Tensor pw, int64_t N_, int64_t blk_) {
  wide_read_rmsnorm_pw_kernel<<<1, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit.data_ptr<float>(), weight.data_ptr<float>(),
      out.data_ptr<float>(), (int)N_, (float)eps, signs.data_ptr<float>(),
      pw.data_ptr<float>(), (int)blk_);
}
void launch_wide_read_rmsnorm2_pw(torch::Tensor streams, torch::Tensor logit1,
    torch::Tensor weight1, torch::Tensor logit2, torch::Tensor weight2,
    torch::Tensor out1, torch::Tensor out2, double eps, torch::Tensor signs,
    torch::Tensor pw1, torch::Tensor pw2, int64_t pw2_flag, int64_t N_, int64_t blk_) {
  wide_read_rmsnorm2_pw_kernel<<<1, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit1.data_ptr<float>(), weight1.data_ptr<float>(),
      logit2.data_ptr<float>(), weight2.data_ptr<float>(), out1.data_ptr<float>(),
      out2.data_ptr<float>(), (int)N_, (float)eps, signs.data_ptr<float>(),
      pw1.data_ptr<float>(), pw2.data_ptr<float>(), (int)pw2_flag, (int)blk_);
}
void launch_wide_write_read_norm_pw(torch::Tensor streams, torch::Tensor update,
    torch::Tensor wlogit, torch::Tensor rlogit, torch::Tensor flogit,
    torch::Tensor weight, torch::Tensor out_streams, torch::Tensor out_norm,
    double max_forget, double eps, torch::Tensor signs, torch::Tensor pw,
    int64_t N_, int64_t blk_) {
  wide_write_read_norm_pw_kernel<<<1, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), update.data_ptr<float>(), wlogit.data_ptr<float>(),
      rlogit.data_ptr<float>(), flogit.data_ptr<float>(), weight.data_ptr<float>(),
      out_streams.data_ptr<float>(), out_norm.data_ptr<float>(), (int)N_,
      (float)max_forget, (float)eps, signs.data_ptr<float>(), pw.data_ptr<float>(), (int)blk_);
}
void launch_clamped_relu2_pw(torch::Tensor x, torch::Tensor out, int64_t N,
    double clamp_scale, torch::Tensor signs, torch::Tensor pw, int64_t blk_) {
  int blk = (int)blk_;
  int grid = ((int)N + blk - 1) / blk;
  clamped_relu2_pw_kernel<<<grid, 1024, 0, cur_stream()>>>(
      x.data_ptr<float>(), out.data_ptr<float>(), (int)N, (float)clamp_scale,
      signs.data_ptr<float>(), pw.data_ptr<float>(), blk);
}

// exp155d fused router: sigmoid + bias + deterministic top-10 + normalized routed weights
__global__ void __launch_bounds__(256) router_topk10_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int64_t* __restrict__ idx_out, float* __restrict__ w_out, float scale) {
  __shared__ float raw[512];
  __shared__ float sel[512];
  __shared__ float rv[8];
  __shared__ int ri[8];
  __shared__ int top[10];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 512; i += 256) {
    float s = 1.0f / (1.0f + expf(-logits[i]));
    raw[i] = s; sel[i] = s + biases[i];
  }
  __syncthreads();
  for (int k = 0; k < 10; k++) {
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < 512; i += 256) {
      float v = sel[i];
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down(bv, off);
      int oi = __shfl_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? rv[lane] : -1e30f;
      int id = (lane < 8) ? ri[lane] : 0;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_down(v, off);
        int oi = __shfl_down(id, off);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0) { top[k] = id; sel[id] = -1e30f; idx_out[k] = (int64_t)id; }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.f, wl[10];
    for (int k = 0; k < 10; k++) { float w = raw[top[k]]; wl[k] = w; sum += w; }
    float inv = scale / fmaxf(sum, 1e-20f);
    for (int k = 0; k < 10; k++) w_out[k] = wl[k] * inv;
  }
}
void launch_router_topk10(torch::Tensor logits, torch::Tensor biases,
    torch::Tensor idx_out, torch::Tensor w_out, double scale) {
  router_topk10_kernel<<<1, 256, 0, cur_stream()>>>(
      logits.data_ptr<float>(), biases.data_ptr<float>(),
      (int64_t*)idx_out.data_ptr(), w_out.data_ptr<float>(), (float)scale);
}


__global__ void __launch_bounds__(1024) wide_read_rmsnorm2_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ logit1, const float* __restrict__ weight1,
    const float* __restrict__ logit2, const float* __restrict__ weight2,
    float* __restrict__ out1, float* __restrict__ out2, int N, float eps) {
  __shared__ float buf1[3072];
  __shared__ float buf2[3072];
  __shared__ float red1[32];
  __shared__ float red2[32];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float a0 = sigmoid_f(logit1[0]), a1 = sigmoid_f(logit1[1]), a2 = sigmoid_f(logit1[2]);
  float b0 = sigmoid_f(logit2[0]), b1 = sigmoid_f(logit2[1]), b2 = sigmoid_f(logit2[2]);
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float x0 = streams[i], x1 = streams[N + i], x2 = streams[2 * N + i];
    float v1 = a0 * x0 + a1 * x1 + a2 * x2;
    float v2 = b0 * x0 + b1 * x1 + b2 * x2;
    buf1[i] = v1; buf2[i] = v2; s1 += v1 * v1; s2 += v2 * v2;
  }
  s1 = warp_sum32(s1); s2 = warp_sum32(s2);
  if (lane == 0) { red1[warp] = s1; red2[warp] = s2; }
  __syncthreads();
  if (warp == 0) {
    float v1 = (lane < 32) ? red1[lane] : 0.0f;
    float v2 = (lane < 32) ? red2[lane] : 0.0f;
    v1 = warp_sum32(v1); v2 = warp_sum32(v2);
    if (lane == 0) { red1[0] = v1; red2[0] = v2; }
  }
  __syncthreads();
  float inv1 = rsqrtf(red1[0] / (float)N + eps);
  float inv2 = rsqrtf(red2[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    out1[i] = buf1[i] * inv1 * weight1[i];
    out2[i] = buf2[i] * inv2 * weight2[i];
  }
}
void launch_wide_read_rmsnorm2(torch::Tensor streams, torch::Tensor logit1,
    torch::Tensor weight1, torch::Tensor logit2, torch::Tensor weight2,
    torch::Tensor out1, torch::Tensor out2, int64_t N, double eps) {
  wide_read_rmsnorm2_kernel<<<1, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit1.data_ptr<float>(), weight1.data_ptr<float>(),
      logit2.data_ptr<float>(), weight2.data_ptr<float>(), out1.data_ptr<float>(),
      out2.data_ptr<float>(), (int)N, (float)eps);
}


// ===========================================================================
// exp156 added kernels (graph-safe decode + batched MoE + faster GEMV)
// ===========================================================================
__device__ __forceinline__ uint16_t f2bf16_bits(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  u &= 0xFFFF0000u;
  return (uint16_t)(u >> 16);
}

__global__ void broadcast3_kernel(const float* __restrict__ emb,
                                  float* __restrict__ streams, int N) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= N) return;
  float v = emb[i];
  streams[i] = v;
  streams[N + i] = v;
  streams[2 * N + i] = v;
}

__global__ void __launch_bounds__(256) layernorm_vec_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ out, int N, float eps) {
  __shared__ float buf[3072];
  __shared__ float red[256];
  int tid = threadIdx.x;
  float s = 0.0f;
  for (int i = tid; i < N; i += 256) { float v = x[i]; buf[i] = v; s += v; }
  red[tid] = s; __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) red[tid] += red[tid + st];
    __syncthreads();
  }
  float mean = red[0] / (float)N;
  float ss = 0.0f;
  for (int i = tid; i < N; i += 256) { float d = buf[i] - mean; ss += d * d; }
  red[tid] = ss; __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (tid < st) red[tid] += red[tid + st];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 256) {
    out[i] = (buf[i] - mean) * inv * w[i] + b[i];
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) kv_store_decode_kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ kidx, void* __restrict__ kc, void* __restrict__ vc,
    float* __restrict__ idxk, const int* __restrict__ pos_buf) {
  int tid = threadIdx.x;
  int pos = *pos_buf;
  if (tid < 256) {
    if constexpr(KVMODE == 0) {
      ((uint16_t*)kc)[(size_t)pos * 256 + tid] = f2bf16_bits(k[tid]);
      ((uint16_t*)vc)[(size_t)pos * 256 + tid] = f2bf16_bits(v[tid]);
    } else {
      ((float*)kc)[(size_t)pos * 256 + tid] = k[tid];
      ((float*)vc)[(size_t)pos * 256 + tid] = v[tid];
    }
  }
  if (tid < 128) idxk[(size_t)pos * 128 + tid] = kidx[tid];
}

__global__ void __launch_bounds__(256) dsa_scores_dyn_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const float* __restrict__ k_idx, float* __restrict__ scores,
    const int* __restrict__ pos_buf) {
  int pos = *pos_buf;
  int kv_len = pos + 1;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= kv_len) return;
  const float* kt = k_idx + (size_t)t * 128;
  float s = 0.0f;
  for (int h = 0; h < 4; ++h) {
    const float* qh = q_idx + h * 128;
    float d = 0.0f;
    for (int i = 0; i < 128; ++i) d = fmaf(qh[i], kt[i], d);
    if (d > 0.0f) s += d * w_idx[h];
  }
  scores[t] = s;
}

__global__ void __launch_bounds__(256) dsa_scores_dyn_scaled_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const float* __restrict__ k_idx, float* __restrict__ scores,
    const int* __restrict__ pos_buf, float wscale) {
  int pos = *pos_buf;
  int kv_len = pos + 1;
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= kv_len) return;
  const float* kt = k_idx + (size_t)t * 128;
  float s = 0.0f;
  for (int h = 0; h < 4; ++h) {
    const float* qh = q_idx + h * 128;
    float d = 0.0f;
    for (int i = 0; i < 128; ++i) d = fmaf(qh[i], kt[i], d);
    if (d > 0.0f) s += d * (w_idx[h] * wscale);
  }
  scores[t] = s;
}

__global__ void __launch_bounds__(1024) dsa_topk_mask_dyn_kernel(
    const float* __restrict__ scores, uint8_t* __restrict__ keep,
    const int* __restrict__ pos_buf, int topk) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_above;
  __shared__ int s_bin;
  int tid = threadIdx.x;
  int pos = *pos_buf;
  int kv_len = pos + 1;
  if (kv_len <= topk) {
    for (int i = tid; i < kv_len; i += 1024) keep[i] = (uint8_t)1;
    return;
  }
  uint32_t prefix = 0u;
  uint32_t krem = (uint32_t)topk;
  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    for (int i = tid; i < 256; i += 1024) hist[i] = 0u;
    __syncthreads();
    uint32_t match_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    for (int i = tid; i < kv_len; i += 1024) {
      uint32_t key = score_key(scores[i]);
      if (pass == 0 || (key & match_hi) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        uint32_t c = hist[bin];
        if (cum + c >= krem) { s_bin = bin; s_above = cum; break; }
        cum += c;
      }
    }
    __syncthreads();
    prefix |= ((uint32_t)s_bin) << shift;
    krem -= s_above;
    __syncthreads();
  }
  uint32_t cutoff = prefix;
  for (int i = tid; i < kv_len; i += 1024) {
    uint32_t key = score_key(scores[i]);
    keep[i] = (key >= cutoff) ? (uint8_t)1 : (uint8_t)0;
  }
}

// Fused cutoff + ascending compact selected-index list (avoids sparse attention
// scanning all kv_len entries at long context).
__global__ void __launch_bounds__(1024) dsa_topk_index_dyn_kernel(
    const float* __restrict__ scores, uint8_t* __restrict__ keep,
    int* __restrict__ idx_out, int* __restrict__ count_out,
    const int* __restrict__ pos_buf, int topk) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_above;
  __shared__ int s_bin;
  __shared__ int s_scan[1024];
  int tid = threadIdx.x;
  int pos = *pos_buf;
  int kv_len = pos + 1;
  if (kv_len <= topk) {
    for (int i = tid; i < kv_len; i += 1024) {
      keep[i] = (uint8_t)1;
      idx_out[i] = i;
    }
    if (tid == 0) count_out[0] = kv_len;
    return;
  }
  uint32_t prefix = 0u;
  uint32_t krem = (uint32_t)topk;
  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    for (int i = tid; i < 256; i += 1024) hist[i] = 0u;
    __syncthreads();
    uint32_t match_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    for (int i = tid; i < kv_len; i += 1024) {
      uint32_t key = score_key(scores[i]);
      if (pass == 0 || (key & match_hi) == prefix) {
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
      }
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        uint32_t c = hist[bin];
        if (cum + c >= krem) { s_bin = bin; s_above = cum; break; }
        cum += c;
      }
    }
    __syncthreads();
    prefix |= ((uint32_t)s_bin) << shift;
    krem -= s_above;
    __syncthreads();
  }
  uint32_t cutoff = prefix;
  int chunk = (kv_len + 1023) / 1024;
  int lo = tid * chunk;
  int hi = lo + chunk; if (hi > kv_len) hi = kv_len;
  int c = 0;
  for (int i = lo; i < hi; ++i) {
    uint32_t key = score_key(scores[i]);
    if (key >= cutoff) ++c;
  }
  s_scan[tid] = c;
  __syncthreads();
  for (int off = 1; off < 1024; off <<= 1) {
    int v = (tid >= off) ? s_scan[tid - off] : 0;
    __syncthreads();
    s_scan[tid] += v;
    __syncthreads();
  }
  int base = (tid > 0) ? s_scan[tid - 1] : 0;
  int w = base;
  for (int i = lo; i < hi; ++i) {
    uint32_t key = score_key(scores[i]);
    if (key >= cutoff) { keep[i] = (uint8_t)1; idx_out[w++] = i; }
    else keep[i] = (uint8_t)0;
  }
  if (tid == 0) count_out[0] = s_scan[1023];
}

template<int KVMODE>
__global__ void __launch_bounds__(256) sparse_mqa_attn_dyn_kernel(
    const float* __restrict__ q, const void* __restrict__ kc,
    const void* __restrict__ vc, const float* __restrict__ kscale,
    const float* __restrict__ vscale, const uint8_t* __restrict__ keep,
    float* __restrict__ out, const int* __restrict__ pos_buf) {
  constexpr int NW = 8;
  __shared__ float s_m[NW];
  __shared__ float s_l[NW];
  __shared__ float s_acc[NW][256];
  int kv_len = *pos_buf + 1;
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float scale = 0.0625f;
  int d0 = lane * 8;
  float qv[8];
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { qv[i] = q[h * 256 + d0 + i]; acc[i] = 0.0f; }
  float m = -1e30f;
  float l = 0.0f;
  for (int t = warp; t < kv_len; t += NW) {
    if (keep != nullptr && keep[t] == 0) continue;
    float kk[8], vv[8];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      load_kv_pair<KVMODE>(kc, vc, kscale, vscale, t, d0 + i, kk[i], vv[i]);
      dot = fmaf(qv[i], kk[i], dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    float sc = dot * scale;
    float mn = fmaxf(m, sc);
    float alpha = expf(m - mn);
    float p = expf(sc - mn);
    l = l * alpha + p;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vv[i], acc[i] * alpha);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
  #pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][d0 + i] = acc[i];
  __syncthreads();
  if (warp == 0) {
    float mmax = s_m[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) mmax = fmaxf(mmax, s_m[w]);
    float lsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) lsum += s_l[w] * expf(s_m[w] - mmax);
    float inv = 1.0f / (lsum + 1e-20f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        float e = expf(s_m[w] - mmax);
        v += s_acc[w][d0 + i] * e;
      }
      out[h * 256 + d0 + i] = v * inv;
    }
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) sparse_mqa_attn_idx_dyn_kernel(
    const float* __restrict__ q, const void* __restrict__ kc,
    const void* __restrict__ vc, const float* __restrict__ kscale,
    const float* __restrict__ vscale, const int* __restrict__ idx,
    const int* __restrict__ count_buf, float* __restrict__ out,
    const int* __restrict__ pos_buf) {
  constexpr int NW = 8;
  __shared__ float s_m[NW];
  __shared__ float s_l[NW];
  __shared__ float s_acc[NW][256];
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float scale = 0.0625f;
  int d0 = lane * 8;
  int n = count_buf[0];
  float qv[8];
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { qv[i] = q[h * 256 + d0 + i]; acc[i] = 0.0f; }
  float m = -1e30f;
  float l = 0.0f;
  for (int ii = warp; ii < n; ii += NW) {
    int t = idx[ii];
    float kk[8], vv[8];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      load_kv_pair<KVMODE>(kc, vc, kscale, vscale, t, d0 + i, kk[i], vv[i]);
      dot = fmaf(qv[i], kk[i], dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    float sc = dot * scale;
    float mn = fmaxf(m, sc);
    float alpha = expf(m - mn);
    float p = expf(sc - mn);
    l = l * alpha + p;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vv[i], acc[i] * alpha);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
  #pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][d0 + i] = acc[i];
  __syncthreads();
  if (warp == 0) {
    float mmax = s_m[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) mmax = fmaxf(mmax, s_m[w]);
    float lsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) lsum += s_l[w] * expf(s_m[w] - mmax);
    float inv = 1.0f / (lsum + 1e-20f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        float e = expf(s_m[w] - mmax);
        v += s_acc[w][d0 + i] * e;
      }
      out[h * 256 + d0 + i] = v * inv;
    }
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) sparse_mqa_attn_idx_split_kernel(
    const float* __restrict__ q, const void* __restrict__ kc,
    const void* __restrict__ vc, const float* __restrict__ kscale,
    const float* __restrict__ vscale, const int* __restrict__ idx,
    const int* __restrict__ count_buf, float* __restrict__ pm,
    float* __restrict__ pl, float* __restrict__ pacc, int nsplits) {
  constexpr int NW = 8;
  __shared__ float s_m[NW];
  __shared__ float s_l[NW];
  __shared__ float s_acc[NW][256];
  int h = blockIdx.x;
  int sp = blockIdx.y;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float scale = 0.0625f;
  int d0 = lane * 8;
  int n = count_buf[0];
  int start = (int)(((long long)n * sp) / (long long)nsplits);
  int end = (int)(((long long)n * (sp + 1)) / (long long)nsplits);
  float qv[8];
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { qv[i] = q[h * 256 + d0 + i]; acc[i] = 0.0f; }
  float m = -1e30f;
  float l = 0.0f;
  for (int ii = start + warp; ii < end; ii += NW) {
    int t = idx[ii];
    float kk[8], vv[8];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      load_kv_pair<KVMODE>(kc, vc, kscale, vscale, t, d0 + i, kk[i], vv[i]);
      dot = fmaf(qv[i], kk[i], dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    float sc = dot * scale;
    float mn = fmaxf(m, sc);
    float alpha = expf(m - mn);
    float p = expf(sc - mn);
    l = l * alpha + p;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vv[i], acc[i] * alpha);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
  #pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][d0 + i] = acc[i];
  __syncthreads();
  if (warp == 0) {
    float mmax = s_m[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) mmax = fmaxf(mmax, s_m[w]);
    float lsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) lsum += s_l[w] * expf(s_m[w] - mmax);
    int slot = h * nsplits + sp;
    if (lane == 0) { pm[slot] = mmax; pl[slot] = lsum; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        float e = expf(s_m[w] - mmax);
        v += s_acc[w][d0 + i] * e;
      }
      pacc[(size_t)slot * 256 + d0 + i] = v;
    }
  }
}

__global__ void __launch_bounds__(256) sparse_mqa_attn_idx_combine_kernel(
    const float* __restrict__ pm, const float* __restrict__ pl,
    const float* __restrict__ pacc, float* __restrict__ out, int nsplits) {
  int h = blockIdx.x;
  int d = threadIdx.x;
  float mmax = -1e30f;
  for (int s = 0; s < nsplits; ++s) mmax = fmaxf(mmax, pm[h * nsplits + s]);
  float lsum = 0.0f;
  for (int s = 0; s < nsplits; ++s) {
    lsum += pl[h * nsplits + s] * expf(pm[h * nsplits + s] - mmax);
  }
  float inv = 1.0f / (lsum + 1e-20f);
  float v = 0.0f;
  for (int s = 0; s < nsplits; ++s) {
    v += pacc[(size_t)(h * nsplits + s) * 256 + d] * expf(pm[h * nsplits + s] - mmax);
  }
  out[h * 256 + d] = v * inv;
}

__global__ void __launch_bounds__(256) wide_write2_kernel(
    const float* __restrict__ streams, const float* __restrict__ upd1,
    const float* __restrict__ upd2, const float* __restrict__ wlogit,
    const float* __restrict__ rlogit, float* __restrict__ out, int N,
    float max_forget) {
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  for (int i = blockIdx.x * 256 + threadIdx.x; i < N; i += gridDim.x * 256) {
    float u = upd1[i] + upd2[i];
    out[i] = g0 * streams[i] + w0 * u;
    out[N + i] = g1 * streams[N + i] + w1 * u;
    out[2 * N + i] = g2 * streams[2 * N + i] + w2 * u;
  }
}

void launch_broadcast3(torch::Tensor emb, torch::Tensor streams, int64_t N) {
  broadcast3_kernel<<<(unsigned)((N + 255) / 256), 256, 0, cur_stream()>>>(
      emb.data_ptr<float>(), streams.data_ptr<float>(), (int)N);
}
void launch_layernorm_vec(torch::Tensor x, torch::Tensor w, torch::Tensor b,
                          torch::Tensor out, int64_t N, double eps) {
  layernorm_vec_kernel<<<1, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), w.data_ptr<float>(), b.data_ptr<float>(),
      out.data_ptr<float>(), (int)N, (float)eps);
}
void launch_kv_store_decode(torch::Tensor k, torch::Tensor v, torch::Tensor kidx,
                            torch::Tensor kc, torch::Tensor vc, torch::Tensor idxk,
                            torch::Tensor pos_buf, int64_t kv_mode) {
  if (kv_mode == 0) {
    kv_store_decode_kernel<0><<<1, 256, 0, cur_stream()>>>(
        k.data_ptr<float>(), v.data_ptr<float>(), kidx.data_ptr<float>(),
        (void*)kc.data_ptr(), (void*)vc.data_ptr(), idxk.data_ptr<float>(),
        (const int*)pos_buf.data_ptr());
  } else if (kv_mode == 3) {
    kv_store_decode_kernel<3><<<1, 256, 0, cur_stream()>>>(
        k.data_ptr<float>(), v.data_ptr<float>(), kidx.data_ptr<float>(),
        (void*)kc.data_ptr(), (void*)vc.data_ptr(), idxk.data_ptr<float>(),
        (const int*)pos_buf.data_ptr());
  } else {
    TORCH_CHECK(false, "kv_store_decode supports kv_mode 0 (bf16) and 3 (fp32)");
  }
}
void launch_dsa_scores_dyn(torch::Tensor q_idx, torch::Tensor w_idx, torch::Tensor k_idx,
                           torch::Tensor scores, torch::Tensor pos_buf, int64_t max_blocks) {
  dsa_scores_dyn_kernel<<<(unsigned)max_blocks, 256, 0, cur_stream()>>>(
      q_idx.data_ptr<float>(), w_idx.data_ptr<float>(), k_idx.data_ptr<float>(),
      scores.data_ptr<float>(), (const int*)pos_buf.data_ptr());
}
void launch_dsa_scores_dyn_scaled(torch::Tensor q_idx, torch::Tensor w_idx, torch::Tensor k_idx,
                                 torch::Tensor scores, torch::Tensor pos_buf, int64_t max_blocks,
                                 double wscale) {
  dsa_scores_dyn_scaled_kernel<<<(unsigned)max_blocks, 256, 0, cur_stream()>>>(
      q_idx.data_ptr<float>(), w_idx.data_ptr<float>(), k_idx.data_ptr<float>(),
      scores.data_ptr<float>(), (const int*)pos_buf.data_ptr(), (float)wscale);
}
void launch_dsa_topk_mask_dyn(torch::Tensor scores, torch::Tensor keep,
                              torch::Tensor pos_buf, int64_t topk) {
  dsa_topk_mask_dyn_kernel<<<1, 1024, 0, cur_stream()>>>(
      scores.data_ptr<float>(), (uint8_t*)keep.data_ptr(),
      (const int*)pos_buf.data_ptr(), (int)topk);
}
void launch_dsa_topk_index_dyn(torch::Tensor scores, torch::Tensor keep,
                               torch::Tensor idx, torch::Tensor count,
                               torch::Tensor pos_buf, int64_t topk) {
  dsa_topk_index_dyn_kernel<<<1, 1024, 0, cur_stream()>>>(
      scores.data_ptr<float>(), (uint8_t*)keep.data_ptr(),
      (int*)idx.data_ptr(), (int*)count.data_ptr(),
      (const int*)pos_buf.data_ptr(), (int)topk);
}
void launch_sparse_mqa_attn_idx_dyn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor kscale, torch::Tensor vscale, torch::Tensor idx,
    torch::Tensor count, torch::Tensor out, torch::Tensor pos_buf, int64_t kv_mode) {
  const int* ip = (const int*)idx.data_ptr();
  const int* cp = (const int*)count.data_ptr();
  const float* ks = kscale.numel() > 0 ? kscale.data_ptr<float>() : nullptr;
  const float* vs = vscale.numel() > 0 ? vscale.data_ptr<float>() : nullptr;
  const int* pb = (const int*)pos_buf.data_ptr();
  hipStream_t st = cur_stream();
  if (kv_mode == 0) {
    sparse_mqa_attn_idx_dyn_kernel<0><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, ip, cp,
        out.data_ptr<float>(), pb);
  } else if (kv_mode == 3) {
    sparse_mqa_attn_idx_dyn_kernel<3><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, ip, cp,
        out.data_ptr<float>(), pb);
  } else {
    TORCH_CHECK(false, "sparse_mqa_attn_idx_dyn supports kv_mode 0 and 3");
  }
}
template<int KVMODE>
__global__ void __launch_bounds__(256) sparse_mqa_attn_batch_kernel(
    const float* __restrict__ q, const void* __restrict__ kc,
    const void* __restrict__ vc, const float* __restrict__ kscale,
    const float* __restrict__ vscale, const uint8_t* __restrict__ keep,
    float* __restrict__ out, const int* __restrict__ pos_rows) {
  constexpr int NW = 8;
  __shared__ float s_m[NW];
  __shared__ float s_l[NW];
  __shared__ float s_acc[NW][256];
  int tok = blockIdx.y;
  int kv_len = pos_rows[tok] + 1;
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5;
  int lane = tid & 31;
  const float scale = 0.0625f;
  int d0 = lane * 8;
  const float* qb = q + (size_t)tok * 4096 + h * 256;
  float qv[8];
  float acc[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { qv[i] = qb[d0 + i]; acc[i] = 0.0f; }
  float m = -1e30f;
  float l = 0.0f;
  for (int t = warp; t < kv_len; t += NW) {
    if (keep != nullptr && keep[t] == 0) continue;
    float kk[8], vv[8];
    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      load_kv_pair<KVMODE>(kc, vc, kscale, vscale, t, d0 + i, kk[i], vv[i]);
      dot = fmaf(qv[i], kk[i], dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    float sc = dot * scale;
    float mn = fmaxf(m, sc);
    float alpha = expf(m - mn);
    float p = expf(sc - mn);
    l = l * alpha + p;
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(p, vv[i], acc[i] * alpha);
    m = mn;
  }
  if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
  #pragma unroll
  for (int i = 0; i < 8; ++i) s_acc[warp][d0 + i] = acc[i];
  __syncthreads();
  if (warp == 0) {
    float mmax = s_m[0];
    #pragma unroll
    for (int w = 1; w < NW; ++w) mmax = fmaxf(mmax, s_m[w]);
    float lsum = 0.0f;
    #pragma unroll
    for (int w = 0; w < NW; ++w) lsum += s_l[w] * expf(s_m[w] - mmax);
    float inv = 1.0f / (lsum + 1e-20f);
    float* ob = out + (size_t)tok * 4096 + h * 256;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      float v = 0.0f;
      #pragma unroll
      for (int w = 0; w < NW; ++w) {
        float e = expf(s_m[w] - mmax);
        v += s_acc[w][d0 + i] * e;
      }
      ob[d0 + i] = v * inv;
    }
  }
}
void launch_sparse_mqa_attn_batch(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor kscale, torch::Tensor vscale, torch::Tensor keep,
    torch::Tensor out, torch::Tensor pos_rows, int64_t M_, int64_t kv_mode) {
  const uint8_t* kp = keep.numel() > 0 ? (const uint8_t*)keep.data_ptr() : nullptr;
  const float* ks = kscale.numel() > 0 ? kscale.data_ptr<float>() : nullptr;
  const float* vs = vscale.numel() > 0 ? vscale.data_ptr<float>() : nullptr;
  const int* pr = (const int*)pos_rows.data_ptr();
  hipStream_t st = cur_stream();
  dim3 grid(16, (unsigned)M_);
  if (kv_mode == 0) {
    sparse_mqa_attn_batch_kernel<0><<<grid, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), pr);
  } else if (kv_mode == 3) {
    sparse_mqa_attn_batch_kernel<3><<<grid, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), pr);
  } else {
    TORCH_CHECK(false, "sparse_mqa_attn_batch supports kv_mode 0 and 3");
  }
}
void launch_sparse_mqa_attn_idx_split(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor kscale, torch::Tensor vscale, torch::Tensor idx,
    torch::Tensor count, torch::Tensor out, torch::Tensor pos_buf,
    torch::Tensor pm, torch::Tensor pl, torch::Tensor pacc, int64_t kv_mode,
    int64_t splits) {
  const int* ip = (const int*)idx.data_ptr();
  const int* cp = (const int*)count.data_ptr();
  const float* ks = kscale.numel() > 0 ? kscale.data_ptr<float>() : nullptr;
  const float* vs = vscale.numel() > 0 ? vscale.data_ptr<float>() : nullptr;
  int S = (int)splits;
  hipStream_t st = cur_stream();
  float* pmp = pm.data_ptr<float>();
  float* plp = pl.data_ptr<float>();
  float* pap = pacc.data_ptr<float>();
  if (kv_mode == 0) {
    sparse_mqa_attn_idx_split_kernel<0><<<dim3(16, S), 256, 0, st>>>(
        q.data_ptr<float>(), (const void*)kc.data_ptr(), (const void*)vc.data_ptr(),
        ks, vs, ip, cp, pmp, plp, pap, S);
  } else if (kv_mode == 3) {
    sparse_mqa_attn_idx_split_kernel<3><<<dim3(16, S), 256, 0, st>>>(
        q.data_ptr<float>(), (const void*)kc.data_ptr(), (const void*)vc.data_ptr(),
        ks, vs, ip, cp, pmp, plp, pap, S);
  } else {
    TORCH_CHECK(false, "sparse_mqa_attn_idx_split supports kv_mode 0 and 3");
  }
  sparse_mqa_attn_idx_combine_kernel<<<16, 256, 0, st>>>(
      pmp, plp, pap, out.data_ptr<float>(), S);
}
void launch_sparse_mqa_attn_dyn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor kscale, torch::Tensor vscale, torch::Tensor keep,
    torch::Tensor out, torch::Tensor pos_buf, int64_t kv_mode) {
  const uint8_t* kp = keep.numel() > 0 ? (const uint8_t*)keep.data_ptr() : nullptr;
  const float* ks = kscale.numel() > 0 ? kscale.data_ptr<float>() : nullptr;
  const float* vs = vscale.numel() > 0 ? vscale.data_ptr<float>() : nullptr;
  const int* pb = (const int*)pos_buf.data_ptr();
  hipStream_t st = cur_stream();
  if (kv_mode == 0) {
    sparse_mqa_attn_dyn_kernel<0><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), pb);
  } else if (kv_mode == 3) {
    sparse_mqa_attn_dyn_kernel<3><<<16, 256, 0, st>>>(q.data_ptr<float>(),
        (const void*)kc.data_ptr(), (const void*)vc.data_ptr(), ks, vs, kp,
        out.data_ptr<float>(), pb);
  } else {
    TORCH_CHECK(false, "sparse_mqa_attn_dyn supports kv_mode 0 and 3");
  }
}
void launch_wide_write2(torch::Tensor streams, torch::Tensor upd1, torch::Tensor upd2,
    torch::Tensor wlogit, torch::Tensor rlogit, torch::Tensor out, int64_t N,
    double max_forget) {
  int n = (int)N;
  wide_write2_kernel<<<(n + 255) / 256, 256, 0, cur_stream()>>>(
      streams.data_ptr<float>(), upd1.data_ptr<float>(), upd2.data_ptr<float>(),
      wlogit.data_ptr<float>(), rlogit.data_ptr<float>(), out.data_ptr<float>(),
      n, (float)max_forget);
}

// generic all-expert batched MoE row/epi kernels
__global__ void __launch_bounds__(256) nemo_lds64_row_batched_all_kernel(
    const int64_t* __restrict__ desc, int doff, int ng, int M, int N,
    const uint32_t* __restrict__ tab7, const uint32_t* __restrict__ tab10) {
  if ((int)blockIdx.z >= ng) return;
  const int64_t* d = desc + (size_t)blockIdx.z * NEMO_DESC_STRIDE;
  uint32_t meta = (uint32_t)d[7 + doff];
  int K = (int)(meta & 15u);
  int L = (int)((meta >> 4) & 15u);
  int logn = (int)((meta >> 8) & 15u);
  int sk = (int)((meta >> 16) & 255u);
  if (K > 6) return;
  int total = (M / 256) * sk;
  if ((int)blockIdx.x * 8 >= total) return;
  __shared__ __align__(16) uint32_t s_tab[16384];
  const uint4* src = (const uint4*)((logn == 7) ? tab7 : tab10);
  uint4* dst = (uint4*)s_tab;
  for (int i = threadIdx.x; i < 4096; i += 256) dst[i] = src[i];
  __syncthreads();
  const uint32_t* packed = reinterpret_cast<const uint32_t*>((uintptr_t)d[doff + 0]);
  const float* svec = desc_f(d, doff + 1);
  const float* xrot = desc_f(d, doff + 2);
  float* part = desc_fw(d, doff + 3);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int ncg = N >> 3;
#define NEMO_ROW_ALL_BODY(KK, LL) do { \
  constexpr int BP = 4 * KK; \
  constexpr uint32_t WMASK = (1u << (LL + KK)) - 1u; \
  constexpr uint32_t MASKBP = (1u << BP) - 1u; \
  for (int work = (int)blockIdx.x * 8 + warp; work < total; work += (int)gridDim.x * 8) { \
    int tr = work / sk, seg = work - tr * sk; \
    const uint32_t* prow = packed + (size_t)tr * ncg * KK * 32; \
    float acc[8]; \
    _Pragma("unroll") for (int i = 0; i < 8; i++) acc[i] = 0.f; \
    int base = ncg / sk, rem = ncg - base * sk; \
    int cg0 = seg * base + (seg < rem ? seg : rem); \
    int cg1 = cg0 + base + (seg < rem ? 1 : 0); \
    for (int cg = cg0; cg < cg1; cg++) { \
      const uint32_t* p = prow + (size_t)cg * KK * 32 + lane; \
      uint32_t w[KK], pw[KK]; \
      _Pragma("unroll") for (int j = 0; j < KK; j++) w[j] = p[j * 32]; \
      _Pragma("unroll") for (int j = 0; j < KK; j++) pw[j] = nemo_prev_lane(w[j], lane); \
      _Pragma("unroll") for (int c = 0; c < 8; c++) { \
        int bit = c * BP, wi = bit >> 5, off = bit & 31; \
        uint32_t segv = w[wi] >> off; \
        if (off && wi + 1 < KK) segv |= w[wi + 1] << (32 - off); \
        segv &= MASKBP; \
        uint32_t prev = pw[wi] >> off; \
        if (off && wi + 1 < KK) prev |= pw[wi + 1] << (32 - off); \
        prev &= MASKBP; \
        uint32_t bits32 = ((uint32_t)segv << LL) | ((uint32_t)prev >> (BP - LL)); \
        float xe = xrot[cg * 8 + c] * svec[cg * 8 + c]; \
        _Pragma("unroll") for (int sl = 0; sl < 4; sl++) { \
          uint32_t Wd = (bits32 >> (sl * KK)) & WMASK; \
          uint32_t wb = s_tab[Wd]; \
          __half2 hv = *reinterpret_cast<const __half2*>(&wb); \
          float2 f = __half22float2(hv); \
          acc[sl * 2 + 0] = fmaf(f.x, xe, acc[sl * 2 + 0]); \
          acc[sl * 2 + 1] = fmaf(f.y, xe, acc[sl * 2 + 1]); \
        } \
      } \
    } \
    int row0 = tr * 256 + lane * 8; \
    float* po = part + (size_t)seg * M + row0; \
    _Pragma("unroll") for (int i = 0; i < 8; i++) po[i] = acc[i]; \
  } \
} while(0)
  if (K == 4 && L == 10) { NEMO_ROW_ALL_BODY(4, 10); }
  else if (K == 5 && L == 9) { NEMO_ROW_ALL_BODY(5, 9); }
  else if (K == 6 && L == 8) { NEMO_ROW_ALL_BODY(6, 8); }
#undef NEMO_ROW_ALL_BODY
}

__global__ void __launch_bounds__(256) nemo_lds64_row_batched_all_high_kernel(
    const int64_t* __restrict__ desc, int doff, int ng, int M, int N) {
  int z = (int)blockIdx.z;
  if (z >= ng) return;
  const int64_t* d = desc + (size_t)z * NEMO_DESC_STRIDE;
  uint32_t meta = (uint32_t)d[7 + doff];
  int K = (int)(meta & 15u), L = (int)((meta >> 4) & 15u);
  int logn = (int)((meta >> 8) & 15u), sk = (int)((meta >> 16) & 255u);
  if (K < 7) return;
  int total = (M / 256) * sk;
  if ((int)blockIdx.x * 8 >= total) return;
  const uint32_t* packed = reinterpret_cast<const uint32_t*>((uintptr_t)d[doff + 0]);
  const float* svec = desc_f(d, doff + 1);
  const float* xrot = desc_f(d, doff + 2);
  float* part = desc_fw(d, doff + 3);
  __shared__ uint16_t s_mag[1024];
  if (logn == 7) {
    for (int i = threadIdx.x; i < 128; i += 256) s_mag[i] = NEMO_MAG128[i];
  } else {
    for (int i = threadIdx.x; i < 1024; i += 256) s_mag[i] = NEMO_MAG1024[i];
  }
  __syncthreads();
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int ncg = N >> 3;
#define NEMO_ROW_ALL_HIGH(KK, LL, LG) do { \
  constexpr int BP = 4 * KK; \
  constexpr uint32_t WMASK = (1u << (LL + KK)) - 1u; \
  constexpr uint32_t MASKBP = (BP == 32) ? 0xFFFFFFFFu : ((uint32_t)((1ULL << BP) - 1ULL)); \
  for (int work = (int)blockIdx.x * 8 + warp; work < total; work += (int)gridDim.x * 8) { \
    int tr = work / sk, seg = work - tr * sk; \
    const uint32_t* prow = packed + (size_t)tr * ncg * KK * 32; \
    float acc[8]; \
    _Pragma("unroll") for (int i = 0; i < 8; i++) acc[i] = 0.f; \
    int base = ncg / sk, rem = ncg - base * sk; \
    int cg0 = seg * base + (seg < rem ? seg : rem); \
    int cg1 = cg0 + base + (seg < rem ? 1 : 0); \
    for (int cg = cg0; cg < cg1; cg++) { \
      const uint32_t* p = prow + (size_t)cg * KK * 32 + lane; \
      uint32_t w[KK], pw[KK]; \
      _Pragma("unroll") for (int j = 0; j < KK; j++) w[j] = p[j * 32]; \
      _Pragma("unroll") for (int j = 0; j < KK; j++) pw[j] = nemo_prev_lane(w[j], lane); \
      _Pragma("unroll") for (int c = 0; c < 8; c++) { \
        int bit = c * BP, wi = bit >> 5, off = bit & 31; \
        uint32_t segv = w[wi] >> off; \
        if (off && wi + 1 < KK) segv |= w[wi + 1] << (32 - off); \
        segv &= MASKBP; \
        uint32_t prev = pw[wi] >> off; \
        if (off && wi + 1 < KK) prev |= pw[wi + 1] << (32 - off); \
        prev &= MASKBP; \
        uint64_t bits64 = ((uint64_t)segv << LL) | ((uint64_t)prev >> (BP - LL)); \
        float xe = xrot[cg * 8 + c] * svec[cg * 8 + c]; \
        _Pragma("unroll") for (int sl = 0; sl < 4; sl++) { \
          uint32_t Wd = (uint32_t)((bits64 >> (sl * KK)) & (uint64_t)WMASK); \
          uint32_t wb = nemo_hash_emit_s<LG>(Wd, s_mag); \
          __half2 hv = *reinterpret_cast<const __half2*>(&wb); \
          float2 f = __half22float2(hv); \
          acc[sl * 2 + 0] = fmaf(f.x, xe, acc[sl * 2 + 0]); \
          acc[sl * 2 + 1] = fmaf(f.y, xe, acc[sl * 2 + 1]); \
        } \
      } \
    } \
    int row0 = tr * 256 + lane * 8; \
    float* po = part + (size_t)seg * M + row0; \
    _Pragma("unroll") for (int i = 0; i < 8; i++) po[i] = acc[i]; \
  } \
} while(0)
  if (K == 7 && L == 8) { if (logn == 7) { NEMO_ROW_ALL_HIGH(7, 8, 7); } else { NEMO_ROW_ALL_HIGH(7, 8, 10); } }
  else if (K == 8 && L == 8) { if (logn == 7) { NEMO_ROW_ALL_HIGH(8, 8, 7); } else { NEMO_ROW_ALL_HIGH(8, 8, 10); } }
  else if (K == 8 && L == 9) { if (logn == 7) { NEMO_ROW_ALL_HIGH(8, 9, 7); } else { NEMO_ROW_ALL_HIGH(8, 9, 10); } }
#undef NEMO_ROW_ALL_HIGH
}

__global__ void __launch_bounds__(128) nemo_lds64_w1_epi_batched_all_kernel(
    const int64_t* __restrict__ desc, int ng, int M, float clamp_scale) {
  if ((int)blockIdx.z >= ng) return;
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  const int64_t* d = desc + (size_t)blockIdx.z * NEMO_DESC_STRIDE;
  uint32_t meta = (uint32_t)d[7];
  int sk = (int)((meta >> 16) & 255u);
  const float* part = desc_f(d, 3);
  const float* su = desc_f(d, 4);
  const float* dout = desc_f(d, 5);
  float* y = desc_fw(d, 6);
  float v = 0.f;
  if (row < M) {
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += part[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) { int m = 1 << st; float oth = __shfl_xor(v, m); v = ((tid & m) ? (oth - v) : (v + oth)); }
  __shared__ float s[4][32];
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) {
    float z = v * 0.08838834764831845f * dout[row];
    float c = clamp_scale * tanhf(z / clamp_scale);
    c = c > 0.0f ? c : 0.0f;
    y[row] = c * c;
  }
}

__global__ void __launch_bounds__(128) nemo_lds64_w2_epi_batched_all_kernel(
    const int64_t* __restrict__ desc, int ng, int M) {
  if ((int)blockIdx.z >= ng) return;
  int row0 = blockIdx.x * 128, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, row = row0 + tid;
  const int64_t* d = desc + (size_t)blockIdx.z * NEMO_DESC_STRIDE;
  uint32_t meta = (uint32_t)d[15];
  int sk = (int)((meta >> 16) & 255u);
  const float* part = desc_f(d, 11);
  const float* su = desc_f(d, 12);
  const float* dout = desc_f(d, 13);
  float* y = desc_fw(d, 14);
  float v = 0.f;
  if (row < M) {
    #pragma unroll 4
    for (int sp = 0; sp < sk; sp++) v += part[(size_t)sp * M + row];
    v *= su[row];
  }
  #pragma unroll
  for (int st = 0; st < 5; st++) { int m = 1 << st; float oth = __shfl_xor(v, m); v = ((tid & m) ? (oth - v) : (v + oth)); }
  __shared__ float s[4][32];
  s[warp][lane] = v; __syncthreads();
  float oth = s[warp ^ 1][lane]; float u = v; v = ((warp & 1) ? (oth - u) : (u + oth)); __syncthreads();
  s[warp][lane] = v; __syncthreads();
  float oth2 = s[warp ^ 2][lane]; v = ((warp & 2) ? (oth2 - v) : (v + oth2));
  if (row < M) y[row] = v * 0.08838834764831845f * dout[row];
}

void launch_nemo_lds64_row_batched_all_low(torch::Tensor desc, int64_t doff, int64_t ng,
    int64_t M_, int64_t N_, int64_t gridn, torch::Tensor tab7, torch::Tensor tab10) {
  dim3 g((unsigned)gridn, 1, (unsigned)ng);
  nemo_lds64_row_batched_all_kernel<<<g, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)doff, (int)ng, (int)M_, (int)N_,
      (const uint32_t*)tab7.data_ptr(), (const uint32_t*)tab10.data_ptr());
}
void launch_nemo_lds64_row_batched_all_high(torch::Tensor desc, int64_t doff, int64_t ng,
    int64_t M_, int64_t N_, int64_t gridn) {
  dim3 g((unsigned)gridn, 1, (unsigned)ng);
  nemo_lds64_row_batched_all_high_kernel<<<g, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)doff, (int)ng, (int)M_, (int)N_);
}
void launch_nemo_lds64_row_batched_all(torch::Tensor desc, int64_t doff, int64_t ng,
    int64_t M_, int64_t N_, int64_t gridn, torch::Tensor tab7, torch::Tensor tab10) {
  launch_nemo_lds64_row_batched_all_low(desc,doff,ng,M_,N_,gridn,tab7,tab10);
  launch_nemo_lds64_row_batched_all_high(desc,doff,ng,M_,N_,gridn);
}
void launch_nemo_lds64_w1_epi_batched_all(torch::Tensor desc, int64_t ng,
    int64_t M_, double clamp_scale) {
  int M=(int)M_;
  dim3 g((M + 127) / 128, 1, (unsigned)ng);
  nemo_lds64_w1_epi_batched_all_kernel<<<g, 128, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)ng, M, (float)clamp_scale);
}
void launch_nemo_lds64_w2_epi_batched_all(torch::Tensor desc, int64_t ng, int64_t M_) {
  int M=(int)M_;
  dim3 g((M + 127) / 128, 1, (unsigned)ng);
  nemo_lds64_w2_epi_batched_all_kernel<<<g, 128, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)ng, M);
}

// fast int8 GEMV (uint4 loads, 4 accumulators)
__global__ void __launch_bounds__(256) int8_gemv_v2_kernel(const int8_t* __restrict__ q,
    const uint16_t* __restrict__ scales, const float* __restrict__ x,
    float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  const int8_t* qr = q + (size_t)row * N;
  float sc = h2f(scales[row]);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int off = lane * 16; off < N; off += 512) {
    uint4 v = *reinterpret_cast<const uint4*>(qr + off);
    const float* xp = x + off;
    float4 x0 = *reinterpret_cast<const float4*>(xp);
    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    float xv[16] = {x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w,
                    x2.x,x2.y,x2.z,x2.w,x3.x,x3.y,x3.z,x3.w};
    uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      uint32_t wv = ws[k];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = k * 4 + i;
        float qi = (float)(int8_t)((wv >> (8 * i)) & 0xffu);
        float w = bf16_round_f(qi * sc);
        if ((idx & 3) == 0) a0 = fmaf(w, xv[idx], a0);
        else if ((idx & 3) == 1) a1 = fmaf(w, xv[idx], a1);
        else if ((idx & 3) == 2) a2 = fmaf(w, xv[idx], a2);
        else a3 = fmaf(w, xv[idx], a3);
      }
    }
  }
  float acc = (a0 + a1) + (a2 + a3);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if (lane == 0) y[row] = acc;
}

// Fused routed-up int8 GEMV + wide residual write (exp156)
__global__ void __launch_bounds__(256) int8_gemv_v2_wide_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, const float* __restrict__ upd2,
    const float* __restrict__ streams, const float* __restrict__ wlogit,
    const float* __restrict__ rlogit, float* __restrict__ out,
    int M, int N, float max_forget) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  const int8_t* qr = q + (size_t)row * N;
  float sc = h2f(scales[row]);
  float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
  for (int off = lane * 16; off < N; off += 512) {
    uint4 v = *reinterpret_cast<const uint4*>(qr + off);
    const float* xp = x + off;
    float4 x0 = *reinterpret_cast<const float4*>(xp);
    float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
    float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
    float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
    float xv[16] = {x0.x,x0.y,x0.z,x0.w,x1.x,x1.y,x1.z,x1.w,
                    x2.x,x2.y,x2.z,x2.w,x3.x,x3.y,x3.z,x3.w};
    uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      uint32_t wv = ws[k];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = k * 4 + i;
        float qi = (float)(int8_t)((wv >> (8 * i)) & 0xffu);
        float w = bf16_round_f(qi * sc);
        if ((idx & 3) == 0) a0 = fmaf(w, xv[idx], a0);
        else if ((idx & 3) == 1) a1 = fmaf(w, xv[idx], a1);
        else if ((idx & 3) == 2) a2 = fmaf(w, xv[idx], a2);
        else a3 = fmaf(w, xv[idx], a3);
      }
    }
  }
  float acc = (a0 + a1) + (a2 + a3);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if (lane == 0) {
    float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
          w2 = 2.0f * sigmoid_f(wlogit[2]);
    float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
    float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
    float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
    float u = acc + upd2[row];
    out[row] = g0 * streams[row] + w0 * u;
    out[M + row] = g1 * streams[M + row] + w1 * u;
    out[2 * M + row] = g2 * streams[2 * M + row] + w2 * u;
  }
}

void launch_int8_gemv_v2_wide(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
    torch::Tensor upd2, torch::Tensor streams, torch::Tensor wlogit, torch::Tensor rlogit,
    torch::Tensor out, int64_t M, int64_t N, double max_forget) {
  int grid = ((int)M + 7) / 8;
  int8_gemv_v2_wide_kernel<<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), upd2.data_ptr<float>(), streams.data_ptr<float>(),
      wlogit.data_ptr<float>(), rlogit.data_ptr<float>(), out.data_ptr<float>(),
      (int)M, (int)N, (float)max_forget);
}

// Fused prewht_sign(z_in) + MoE descriptor gather (exp156 full decode graph).
__global__ void __launch_bounds__(256) prewht_sign_gather_kernel(
    const float* __restrict__ x, const float* __restrict__ signs,
    float* __restrict__ out, int MR, int N, int blk,
    const int64_t* __restrict__ rows_tpl, const int64_t* __restrict__ expert_tbl,
    const int64_t* __restrict__ route_ids, int64_t* __restrict__ desc,
    int64_t* __restrict__ saved_routes, int layer, int nexp,
    int64_t p1_base, int64_t h_base, int64_t x2_base, int64_t p2_base, int64_t y_base,
    int64_t p1_stride, int64_t p2_stride) {
  if (blockIdx.x == gridDim.x - 1) {
    int idx = threadIdx.x;
    if (idx >= nexp * 16) return;
    int rank = idx >> 4, field = idx & 15;
    int eid = (int)route_ids[rank];
    int64_t v = rows_tpl[((int64_t)layer * 512 + eid) * 16 + field];
    if (field == 0) v = expert_tbl[((int64_t)layer * 512 + eid) * 2 + 0];
    else if (field == 8) v = expert_tbl[((int64_t)layer * 512 + eid) * 2 + 1];
    else if (field == 3) v = p1_base + (int64_t)rank * p1_stride;
    else if (field == 6) v = h_base + (int64_t)rank * (4096 * 4);
    else if (field == 10) v = x2_base + (int64_t)rank * (4096 * 4);
    else if (field == 11) v = p2_base + (int64_t)rank * p2_stride;
    else if (field == 14) v = y_base + (int64_t)rank * (768 * 4);
    desc[rank * 16 + field] = v;
    if (field == 0) saved_routes[layer * 16 + rank] = eid;
    return;
  }
  __shared__ float buf[2048];
  int t = blockIdx.y;
  if (t >= MR) return;
  int chunk = blockIdx.x;
  int base = chunk * blk;
  int tid = threadIdx.x;
  for (int i = tid; i < blk; i += 256) {
    buf[i] = x[(size_t)t * N + base + i] * signs[base + i];
  }
  __syncthreads();
  for (int stage = 1; stage < blk; stage <<= 1) {
    for (int p = tid; p < (blk >> 1); p += 256) {
      int g = p / stage;
      int off = p - g * stage;
      int i0 = g * (stage << 1) + off;
      int i1 = i0 + stage;
      float a = buf[i0], b = buf[i1];
      buf[i0] = a + b;
      buf[i1] = a - b;
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)blk);
  for (int i = tid; i < blk; i += 256) out[(size_t)t * N + base + i] = buf[i] * sc;
}

void launch_prewht_sign_gather(torch::Tensor x, torch::Tensor signs, torch::Tensor out,
    int64_t MR_, int64_t N_, int64_t blk_,
    torch::Tensor rows_tpl, torch::Tensor expert_tbl, torch::Tensor route_ids,
    torch::Tensor desc, torch::Tensor saved_routes, int64_t layer_, int64_t nexp_,
    int64_t p1_base, int64_t h_base, int64_t x2_base, int64_t p2_base, int64_t y_base,
    int64_t p1_stride, int64_t p2_stride) {
  int MR=(int)MR_, N=(int)N_, blk=(int)blk_, nexp=(int)nexp_;
  dim3 g((unsigned)(N / blk + 1), (unsigned)MR);
  prewht_sign_gather_kernel<<<g, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), signs.data_ptr<float>(), out.data_ptr<float>(),
      MR, N, blk,
      (const int64_t*)rows_tpl.data_ptr(), (const int64_t*)expert_tbl.data_ptr(),
      (const int64_t*)route_ids.data_ptr(), (int64_t*)desc.data_ptr(),
      (int64_t*)saved_routes.data_ptr(), (int)layer_, nexp,
      p1_base, h_base, x2_base, p2_base, y_base, p1_stride, p2_stride);
}

__global__ void __launch_bounds__(256) raw_gemv_kernel(const float* __restrict__ x,
    const float* __restrict__ W, float* __restrict__ y, int K, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= K) return;
  const float* wr = W + (size_t)row * N;
  float acc = 0.f;
  for (int i = lane * 4; i < N; i += 128) {
    float4 w = *reinterpret_cast<const float4*>(wr + i);
    float4 xv = *reinterpret_cast<const float4*>(x + i);
    acc = fmaf(w.x, xv.x, acc);
    acc = fmaf(w.y, xv.y, acc);
    acc = fmaf(w.z, xv.z, acc);
    acc = fmaf(w.w, xv.w, acc);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
  if (lane == 0) y[row] = acc;
}

__global__ void __launch_bounds__(32) router_topk10_fast_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int64_t* __restrict__ idx_out, float* __restrict__ w_out, float scale) {
  __shared__ float s_raw[512];
  __shared__ float s_sel[512];
  __shared__ int s_top[10];
  int lane = threadIdx.x;
  int base = lane * 16;
  #pragma unroll
  for (int j = 0; j < 16; j++) {
    int idx = base + j;
    float r = 1.0f / (1.0f + expf(-logits[idx]));
    s_raw[idx] = r;
    s_sel[idx] = r + biases[idx];
  }
  __syncwarp();
  for (int k = 0; k < 10; k++) {
    float bv = -1e30f; int bi = 1 << 30;
    #pragma unroll
    for (int j = 0; j < 16; j++) {
      int idx = base + j;
      float v = s_sel[idx];
      if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_xor(bv, off);
      int oi = __shfl_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) s_top[k] = bi;
    if ((bi >> 4) == lane) s_sel[bi] = -1e30f;
    __syncwarp();
  }
  if (lane == 0) {
    float sum = 0.f, wl[10];
    for (int k = 0; k < 10; k++) {
      int id = s_top[k];
      idx_out[k] = (int64_t)id;
      wl[k] = s_raw[id];
      sum += wl[k];
    }
    float inv = scale / fmaxf(sum, 1e-20f);
    for (int k = 0; k < 10; k++) w_out[k] = wl[k] * inv;
  }
}

__global__ void __launch_bounds__(128) gdp_step_fused_kernel(
    const float* __restrict__ q0, const float* __restrict__ k0,
    const float* __restrict__ v0, const float* __restrict__ z,
    const float* __restrict__ W_decay, const float* __restrict__ W_beta,
    const float* __restrict__ xi, const float* __restrict__ w_conv,
    float* __restrict__ conv_state, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const float* __restrict__ o_norm,
    float* __restrict__ recur_state, float* __restrict__ out_u,
    float eps, float decay_lb, int N,
    const float* __restrict__ pw_signs, float* __restrict__ pw_out,
    int* __restrict__ pw_ctr, int* __restrict__ pw_done) {
  __shared__ float sq[NDK];
  __shared__ float skb[NP * NDK];
  __shared__ float svb[NP * NDV];
  __shared__ float state[NDV * NDK];
  __shared__ float deltas[NDV];
  __shared__ float su[NDV];
  __shared__ float red[4];
  __shared__ float s_ab[4];
  __shared__ float pbuf[512];
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  if (h >= NH) {
    int base = (h - NH) * 512;
    if (tid == 0) { while (atomicAdd(pw_ctr, 0) < NH) {} }
    __syncthreads();
    __threadfence();
    for (int i = tid; i < 512; i += 128) {
      float v = atomicAdd((float*)&out_u[base + i], 0.0f);
      pbuf[i] = v * pw_signs[base + i];
    }
    __syncthreads();
    for (int stage = 1; stage < 512; stage <<= 1) {
      for (int p = tid; p < 256; p += 128) {
        int g = p / stage;
        int off = p - g * stage;
        int i0 = g * (stage << 1) + off;
        int i1 = i0 + stage;
        float a = pbuf[i0], b = pbuf[i1];
        pbuf[i0] = a + b; pbuf[i1] = a - b;
      }
      __syncthreads();
    }
    float sc = rsqrtf(512.0f);
    for (int i = tid; i < 512; i += 128) pw_out[base + i] = pbuf[i] * sc;
    if (tid == 0) {
      __threadfence();
      int d = atomicAdd(pw_done, 1);
      if (d == 2) { *pw_ctr = 0; *pw_done = 0; __threadfence(); }
    }
    return;
  }
  const float* wr = (warp == 0) ? (W_decay + (size_t)h * N)
                                : (W_beta + (size_t)(h * NP + warp - 1) * N);
  float dot = 0.f;
  for (int i = lane * 4; i < N; i += 128) {
    float4 w = *reinterpret_cast<const float4*>(wr + i);
    float4 xv = *reinterpret_cast<const float4*>(xi + i);
    dot = fmaf(w.x, xv.x, dot); dot = fmaf(w.y, xv.y, dot);
    dot = fmaf(w.z, xv.z, dot); dot = fmaf(w.w, xv.w, dot);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
  if (lane == 0) s_ab[warp] = dot;
  __syncthreads();
  float ah = s_ab[0];
  float bv[NP] = {s_ab[1], s_ab[2], s_ab[3]};
  float Alog = A_log[h];
  float dtb = dt_bias[h];
  float g = -expf(Alog) * softplus_f(ah + dtb);
  if (g < decay_lb) g = decay_lb;
  float decay = expf(g);
  for (int idx = tid; idx < NDV * NDK; idx += 128) {
    state[idx] = recur_state[(size_t)h * NDV * NDK + idx] * decay;
  }
  for (int cl = tid; cl < NDK + NP * NDK + NP * NDV; cl += 128) {
    int c_global; float newv; float* dst;
    if (cl < NDK) {
      c_global = h * NDK + cl; newv = q0[c_global]; dst = &sq[cl];
    } else if (cl < NDK + NP * NDK) {
      int kl = cl - NDK; c_global = DQ + h * NP * NDK + kl;
      newv = k0[h * NP * NDK + kl]; dst = &skb[kl];
    } else {
      int vl = cl - NDK - NP * NDK; c_global = DQ + DK + h * NP * NDV + vl;
      newv = v0[h * NP * NDV + vl]; dst = &svb[vl];
    }
    const float* st = conv_state + (size_t)c_global * 3;
    const float* wc = w_conv + (size_t)c_global * 4;
    float c0 = st[0], c1 = st[1], c2 = st[2];
    float acc = c0 * wc[0] + c1 * wc[1] + c2 * wc[2] + newv * wc[3];
    *dst = silu_f(acc);
    float* stw = conv_state + (size_t)c_global * 3;
    stw[0] = c1; stw[1] = c2; stw[2] = newv;
  }
  __syncthreads();
  float qval = (tid < NDK) ? sq[tid] : 0.0f;
  float qsum = block_reduce_128(qval * qval, red, tid);
  if (tid < NDK) sq[tid] = qval * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);
  for (int p = 0; p < NP; ++p) {
    float kv = (tid < NDK) ? skb[p * NDK + tid] : 0.0f;
    float ksum = block_reduce_128(kv * kv, red, tid);
    if (tid < NDK) skb[p * NDK + tid] = kv * rsqrtf(ksum + 1e-6f);
  }
  for (int p = 0; p < NP; ++p) {
    float beta = sigmoid_f(bv[p]);
    if (tid < NDV) {
      float pred = 0.0f;
      float* row = &state[tid * NDK];
      for (int dk = 0; dk < NDK; ++dk) pred = fmaf(row[dk], skb[p * NDK + dk], pred);
      deltas[tid] = (svb[p * NDV + tid] - pred) * beta;
    }
    __syncthreads();
    for (int idx = tid; idx < NDV * NDK; idx += 128) {
      int dv = idx / NDK; int dk = idx - dv * NDK;
      state[idx] = fmaf(deltas[dv], skb[p * NDK + dk], state[idx]);
    }
    __syncthreads();
  }
  if (tid < NDV) {
    float o = 0.0f;
    const float* row = &state[tid * NDK];
    for (int dk = 0; dk < NDK; ++dk) o = fmaf(row[dk], sq[dk], o);
    float zv = z[h * NDV + tid];
    su[tid] = o * silu_f(zv);
  }
  __syncthreads();
  float uval = (tid < NDV) ? su[tid] : 0.0f;
  float usum = block_reduce_128(uval * uval, red, tid);
  if (tid < NDV) {
    float o = su[tid] * rsqrtf(usum / (float)NDV + eps) * o_norm[h * NDV + tid];
    out_u[h * NDV + tid] = o;
  }
  for (int idx = tid; idx < NDV * NDK; idx += 128) {
    recur_state[(size_t)h * NDV * NDK + idx] = state[idx];
  }
  if (pw_ctr != nullptr) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(pw_ctr, 1);
  }
}

void launch_int8_gemv_v2(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
                         torch::Tensor y, int64_t M, int64_t N) {
  int grid = ((int)M + 7) / 8;
  int8_gemv_v2_kernel<<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), (int)M, (int)N);
}
void launch_raw_gemv(torch::Tensor x, torch::Tensor W, torch::Tensor y,
                     int64_t K, int64_t N) {
  int grid = ((int)K + 7) / 8;
  raw_gemv_kernel<<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), W.data_ptr<float>(), y.data_ptr<float>(), (int)K, (int)N);
}
void launch_router_topk10_fast(torch::Tensor logits, torch::Tensor biases,
    torch::Tensor idx_out, torch::Tensor w_out, double scale) {
  router_topk10_fast_kernel<<<1, 32, 0, cur_stream()>>>(
      logits.data_ptr<float>(), biases.data_ptr<float>(),
      (int64_t*)idx_out.data_ptr(), w_out.data_ptr<float>(), (float)scale);
}
__device__ __forceinline__ float block_reduce_256(float v, float* red, int tid) {
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float out = (tid < 8) ? red[tid] : 0.0f;
  if (warp == 0) {
    for (int off = 4; off > 0; off >>= 1) out += __shfl_down(out, off);
    if (tid == 0) red[0] = out;
  }
  __syncthreads();
  float r = red[0];
  __syncthreads();
  return r;
}

__global__ void __launch_bounds__(256) gdp_step_fused_opt_kernel(
    const float* __restrict__ q0, const float* __restrict__ k0,
    const float* __restrict__ v0, const float* __restrict__ z,
    const float* __restrict__ W_decay, const float* __restrict__ W_beta,
    const float* __restrict__ xi, const float* __restrict__ w_conv,
    float* __restrict__ conv_state, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const float* __restrict__ o_norm,
    float* __restrict__ recur_state, float* __restrict__ out_u,
    float eps, float decay_lb, int N,
    const float* __restrict__ pw_signs, float* __restrict__ pw_out,
    int* __restrict__ pw_ctr, int* __restrict__ pw_done) {
  __shared__ float sq[NDK];
  __shared__ float skb[NP * NDK];
  __shared__ float svb[NP * NDV];
  __shared__ float state[NDV * NDK];
  __shared__ float deltas[NDV];
  __shared__ float su[NDV];
  __shared__ float red[8];
  __shared__ float s_ab[8];
  __shared__ float pbuf[512];
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  if (h >= NH) {
    int base = (h - NH) * 512;
    if (tid == 0) { while (atomicAdd(pw_ctr, 0) < NH) {} }
    __syncthreads();
    __threadfence();
    for (int i = tid; i < 512; i += 256) {
      float v = atomicAdd((float*)&out_u[base + i], 0.0f);
      pbuf[i] = v * pw_signs[base + i];
    }
    __syncthreads();
    for (int stage = 1; stage < 512; stage <<= 1) {
      for (int p = tid; p < 256; p += 256) {
        int g = p / stage;
        int off = p - g * stage;
        int i0 = g * (stage << 1) + off;
        int i1 = i0 + stage;
        float a = pbuf[i0], b = pbuf[i1];
        pbuf[i0] = a + b; pbuf[i1] = a - b;
      }
      __syncthreads();
    }
    float sc = rsqrtf(512.0f);
    for (int i = tid; i < 512; i += 256) pw_out[base + i] = pbuf[i] * sc;
    if (tid == 0) {
      __threadfence();
      int d = atomicAdd(pw_done, 1);
      if (d == 2) { *pw_ctr = 0; *pw_done = 0; __threadfence(); }
    }
    return;
  }
  int row = warp & 3, part = warp >> 2;
  const float* wr = (row == 0) ? (W_decay + (size_t)h * N)
                               : (W_beta + (size_t)(h * NP + row - 1) * N);
  float dot = 0.f;
  for (int i = part * 128 + lane * 4; i < N; i += 256) {
    float4 w = *reinterpret_cast<const float4*>(wr + i);
    float4 xv = *reinterpret_cast<const float4*>(xi + i);
    dot = fmaf(w.x, xv.x, dot); dot = fmaf(w.y, xv.y, dot);
    dot = fmaf(w.z, xv.z, dot); dot = fmaf(w.w, xv.w, dot);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
  if (lane == 0) s_ab[row * 2 + part] = dot;
  __syncthreads();
  float ah = s_ab[0] + s_ab[1];
  float bv[NP] = {s_ab[2] + s_ab[3], s_ab[4] + s_ab[5], s_ab[6] + s_ab[7]};
  float Alog = A_log[h];
  float dtb = dt_bias[h];
  float g = -expf(Alog) * softplus_f(ah + dtb);
  if (g < decay_lb) g = decay_lb;
  float decay = expf(g);
  for (int idx = tid; idx < NDV * NDK; idx += 256) {
    state[idx] = recur_state[(size_t)h * NDV * NDK + idx] * decay;
  }
  for (int cl = tid; cl < NDK + NP * NDK + NP * NDV; cl += 256) {
    int c_global; float newv; float* dst;
    if (cl < NDK) {
      c_global = h * NDK + cl; newv = q0[c_global]; dst = &sq[cl];
    } else if (cl < NDK + NP * NDK) {
      int kl = cl - NDK; c_global = DQ + h * NP * NDK + kl;
      newv = k0[h * NP * NDK + kl]; dst = &skb[kl];
    } else {
      int vl = cl - NDK - NP * NDK; c_global = DQ + DK + h * NP * NDV + vl;
      newv = v0[h * NP * NDV + vl]; dst = &svb[vl];
    }
    const float* st = conv_state + (size_t)c_global * 3;
    const float* wc = w_conv + (size_t)c_global * 4;
    float c0 = st[0], c1 = st[1], c2 = st[2];
    float acc = c0 * wc[0] + c1 * wc[1] + c2 * wc[2] + newv * wc[3];
    *dst = silu_f(acc);
    float* stw = conv_state + (size_t)c_global * 3;
    stw[0] = c1; stw[1] = c2; stw[2] = newv;
  }
  __syncthreads();
  float qval = (tid < NDK) ? sq[tid] : 0.0f;
  float qsum = block_reduce_256(qval * qval, red, tid);
  if (tid < NDK) sq[tid] = qval * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);
  for (int p = 0; p < NP; ++p) {
    float kv = (tid < NDK) ? skb[p * NDK + tid] : 0.0f;
    float ksum = block_reduce_256(kv * kv, red, tid);
    if (tid < NDK) skb[p * NDK + tid] = kv * rsqrtf(ksum + 1e-6f);
  }
  int dv = tid >> 2, sub = tid & 3;
  for (int p = 0; p < NP; ++p) {
    float beta = sigmoid_f(bv[p]);
    float pred = 0.0f;
    if (dv < NDV) {
      const float* rowp = &state[dv * NDK];
      const float* kp = &skb[p * NDK];
      for (int dk = sub; dk < NDK; dk += 4) pred = fmaf(rowp[dk], kp[dk], pred);
    }
    pred += __shfl_down(pred, 2);
    pred += __shfl_down(pred, 1);
    if (dv < NDV && sub == 0) deltas[dv] = (svb[p * NDV + dv] - pred) * beta;
    __syncthreads();
    for (int idx = tid; idx < NDV * NDK; idx += 256) {
      int dvi = idx >> 7, dki = idx & 127;
      state[idx] = fmaf(deltas[dvi], skb[p * NDK + dki], state[idx]);
    }
    __syncthreads();
  }
  float o = 0.0f;
  if (dv < NDV) {
    const float* rowp = &state[dv * NDK];
    for (int dk = sub; dk < NDK; dk += 4) o = fmaf(rowp[dk], sq[dk], o);
  }
  o += __shfl_down(o, 2);
  o += __shfl_down(o, 1);
  if (dv < NDV && sub == 0) {
    float zv = z[h * NDV + dv];
    su[dv] = o * silu_f(zv);
  }
  __syncthreads();
  float uval = (tid < NDV) ? su[tid] : 0.0f;
  float usum = block_reduce_256(uval * uval, red, tid);
  if (tid < NDV) {
    float ov = su[tid] * rsqrtf(usum / (float)NDV + eps) * o_norm[h * NDV + tid];
    out_u[h * NDV + tid] = ov;
  }
  for (int idx = tid; idx < NDV * NDK; idx += 256) {
    recur_state[(size_t)h * NDV * NDK + idx] = state[idx];
  }
  if (pw_ctr != nullptr) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(pw_ctr, 1);
  }
}

__device__ __forceinline__ float block_reduce_512(float v, float* red, int tid) {
  int lane = tid & 31, warp = tid >> 5;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float out = (tid < 16) ? red[tid] : 0.0f;
  if (warp == 0) {
    for (int off = 8; off > 0; off >>= 1) out += __shfl_down(out, off);
    if (tid == 0) red[0] = out;
  }
  __syncthreads();
  float r = red[0];
  __syncthreads();
  return r;
}

__global__ void __launch_bounds__(512) gdp_step_fused_opt512_kernel(
    const float* __restrict__ q0, const float* __restrict__ k0,
    const float* __restrict__ v0, const float* __restrict__ z,
    const float* __restrict__ W_decay, const float* __restrict__ W_beta,
    const float* __restrict__ xi, const float* __restrict__ w_conv,
    float* __restrict__ conv_state, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const float* __restrict__ o_norm,
    float* __restrict__ recur_state, float* __restrict__ out_u,
    float eps, float decay_lb, int N,
    const float* __restrict__ pw_signs, float* __restrict__ pw_out,
    int* __restrict__ pw_ctr, int* __restrict__ pw_done) {
  __shared__ float sq[NDK];
  __shared__ float skb[NP * NDK];
  __shared__ float svb[NP * NDV];
  __shared__ float state[NDV * NDK];
  __shared__ float deltas[NDV];
  __shared__ float su[NDV];
  __shared__ float red[16];
  __shared__ float s_ab[16];
  __shared__ float pbuf[512];
  int h = blockIdx.x;
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  if (h >= NH) {
    int base = (h - NH) * 512;
    if (tid == 0) { while (atomicAdd(pw_ctr, 0) < NH) {} }
    __syncthreads();
    __threadfence();
    if (tid < 512) pbuf[tid] = atomicAdd((float*)&out_u[base + tid], 0.0f) * pw_signs[base + tid];
    __syncthreads();
    for (int stage = 1; stage < 512; stage <<= 1) {
      if (tid < 256) {
        int g = tid / stage;
        int off = tid - g * stage;
        int i0 = g * (stage << 1) + off;
        int i1 = i0 + stage;
        float a = pbuf[i0], b = pbuf[i1];
        pbuf[i0] = a + b; pbuf[i1] = a - b;
      }
      __syncthreads();
    }
    float sc = rsqrtf(512.0f);
    if (tid < 512) pw_out[base + tid] = pbuf[tid] * sc;
    if (tid == 0) {
      __threadfence();
      int d = atomicAdd(pw_done, 1);
      if (d == 2) { *pw_ctr = 0; *pw_done = 0; __threadfence(); }
    }
    return;
  }
  int row = warp & 3, part = warp >> 2;
  const float* wr = (row == 0) ? (W_decay + (size_t)h * N)
                               : (W_beta + (size_t)(h * NP + row - 1) * N);
  float dot = 0.f;
  for (int i = part * 128 + lane * 4; i < N; i += 512) {
    float4 w = *reinterpret_cast<const float4*>(wr + i);
    float4 xv = *reinterpret_cast<const float4*>(xi + i);
    dot = fmaf(w.x, xv.x, dot); dot = fmaf(w.y, xv.y, dot);
    dot = fmaf(w.z, xv.z, dot); dot = fmaf(w.w, xv.w, dot);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
  if (lane == 0) s_ab[row * 4 + part] = dot;
  __syncthreads();
  float ah = (s_ab[0] + s_ab[1]) + (s_ab[2] + s_ab[3]);
  float bv[NP];
  #pragma unroll
  for (int p = 0; p < NP; ++p) {
    int o = (p + 1) * 4;
    bv[p] = (s_ab[o] + s_ab[o + 1]) + (s_ab[o + 2] + s_ab[o + 3]);
  }
  float Alog = A_log[h];
  float dtb = dt_bias[h];
  float g = -expf(Alog) * softplus_f(ah + dtb);
  if (g < decay_lb) g = decay_lb;
  float decay = expf(g);
  for (int idx = tid; idx < NDV * NDK; idx += 512) {
    state[idx] = recur_state[(size_t)h * NDV * NDK + idx] * decay;
  }
  for (int cl = tid; cl < NDK + NP * NDK + NP * NDV; cl += 512) {
    int c_global; float newv; float* dst;
    if (cl < NDK) {
      c_global = h * NDK + cl; newv = q0[c_global]; dst = &sq[cl];
    } else if (cl < NDK + NP * NDK) {
      int kl = cl - NDK; c_global = DQ + h * NP * NDK + kl;
      newv = k0[h * NP * NDK + kl]; dst = &skb[kl];
    } else {
      int vl = cl - NDK - NP * NDK; c_global = DQ + DK + h * NP * NDV + vl;
      newv = v0[h * NP * NDV + vl]; dst = &svb[vl];
    }
    const float* st = conv_state + (size_t)c_global * 3;
    const float* wc = w_conv + (size_t)c_global * 4;
    float c0 = st[0], c1 = st[1], c2 = st[2];
    float acc = c0 * wc[0] + c1 * wc[1] + c2 * wc[2] + newv * wc[3];
    *dst = silu_f(acc);
    float* stw = conv_state + (size_t)c_global * 3;
    stw[0] = c1; stw[1] = c2; stw[2] = newv;
  }
  __syncthreads();
  float qval = (tid < NDK) ? sq[tid] : 0.0f;
  float qsum = block_reduce_512(qval * qval, red, tid);
  if (tid < NDK) sq[tid] = qval * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);
  for (int p = 0; p < NP; ++p) {
    float kv = (tid < NDK) ? skb[p * NDK + tid] : 0.0f;
    float ksum = block_reduce_512(kv * kv, red, tid);
    if (tid < NDK) skb[p * NDK + tid] = kv * rsqrtf(ksum + 1e-6f);
  }
  int dv = tid >> 3, sub = tid & 7;
  for (int p = 0; p < NP; ++p) {
    float beta = sigmoid_f(bv[p]);
    float pred = 0.0f;
    if (dv < NDV) {
      const float* rowp = &state[dv * NDK];
      const float* kp = &skb[p * NDK];
      for (int dk = sub; dk < NDK; dk += 8) pred = fmaf(rowp[dk], kp[dk], pred);
    }
    pred += __shfl_down(pred, 4);
    pred += __shfl_down(pred, 2);
    pred += __shfl_down(pred, 1);
    if (dv < NDV && sub == 0) deltas[dv] = (svb[p * NDV + dv] - pred) * beta;
    __syncthreads();
    for (int idx = tid; idx < NDV * NDK; idx += 512) {
      int dvi = idx >> 7, dki = idx & 127;
      state[idx] = fmaf(deltas[dvi], skb[p * NDK + dki], state[idx]);
    }
    __syncthreads();
  }
  float o = 0.0f;
  if (dv < NDV) {
    const float* rowp = &state[dv * NDK];
    for (int dk = sub; dk < NDK; dk += 8) o = fmaf(rowp[dk], sq[dk], o);
  }
  o += __shfl_down(o, 4);
  o += __shfl_down(o, 2);
  o += __shfl_down(o, 1);
  if (dv < NDV && sub == 0) {
    float zv = z[h * NDV + dv];
    su[dv] = o * silu_f(zv);
  }
  __syncthreads();
  float uval = (tid < NDV) ? su[tid] : 0.0f;
  float usum = block_reduce_512(uval * uval, red, tid);
  if (tid < NDV) {
    float ov = su[tid] * rsqrtf(usum / (float)NDV + eps) * o_norm[h * NDV + tid];
    out_u[h * NDV + tid] = ov;
  }
  for (int idx = tid; idx < NDV * NDK; idx += 512) {
    recur_state[(size_t)h * NDV * NDK + idx] = state[idx];
  }
  if (pw_ctr != nullptr) {
    __syncthreads();
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(pw_ctr, 1);
  }
}

// exp157 batched verify GDP: process M sequential tokens in one persistent block/head,
// keeping the 64x128 recurrence state resident in shared memory (bit-exact same ops per token).
__global__ void __launch_bounds__(512) gdp_step_fused_opt512_m_kernel(
    const float* __restrict__ q_all, const float* __restrict__ k_all,
    const float* __restrict__ v_all, const float* __restrict__ z_all,
    const float* __restrict__ W_decay, const float* __restrict__ W_beta,
    const float* __restrict__ xi_all, const float* __restrict__ w_conv,
    const float* __restrict__ conv_in, float* __restrict__ conv_out,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const float* __restrict__ o_norm,
    const float* __restrict__ recur_in, float* __restrict__ recur_out,
    float* __restrict__ out_u_all,
    float eps, float decay_lb, int N, int M) {
  __shared__ float sq[NDK];
  __shared__ float skb[NP * NDK];
  __shared__ float svb[NP * NDV];
  __shared__ float state[NDV * NDK];
  __shared__ float deltas[NDV];
  __shared__ float su[NDV];
  __shared__ float red[16];
  __shared__ float s_ab[16];
  int h = blockIdx.x;
  if (h >= NH) return;
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  int row = warp & 3, part = warp >> 2;
  const float* wr = (row == 0) ? (W_decay + (size_t)h * N)
                               : (W_beta + (size_t)(h * NP + row - 1) * N);
  const float* rs_in_h = recur_in + (size_t)h * NDV * NDK;
  float* rs_out_h = recur_out + (size_t)h * NDV * NDK;
  for (int ti = 0; ti < M; ++ti) {
    const float* xi = xi_all + (size_t)ti * N;
    const float* q0 = q_all + (size_t)ti * DQ;
    const float* k0 = k_all + (size_t)ti * DK;
    const float* v0 = v_all + (size_t)ti * DV;
    const float* z = z_all + (size_t)ti * DO;
    float* out_u = out_u_all + (size_t)ti * DO;
    float dot = 0.f;
    for (int i = part * 128 + lane * 4; i < N; i += 512) {
      float4 w = *reinterpret_cast<const float4*>(wr + i);
      float4 xv = *reinterpret_cast<const float4*>(xi + i);
      dot = fmaf(w.x, xv.x, dot); dot = fmaf(w.y, xv.y, dot);
      dot = fmaf(w.z, xv.z, dot); dot = fmaf(w.w, xv.w, dot);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    if (lane == 0) s_ab[row * 4 + part] = dot;
    __syncthreads();
    float ah = (s_ab[0] + s_ab[1]) + (s_ab[2] + s_ab[3]);
    float bv[NP];
    #pragma unroll
    for (int p = 0; p < NP; ++p) {
      int o = (p + 1) * 4;
      bv[p] = (s_ab[o] + s_ab[o + 1]) + (s_ab[o + 2] + s_ab[o + 3]);
    }
    float Alog = A_log[h];
    float dtb = dt_bias[h];
    float g = -expf(Alog) * softplus_f(ah + dtb);
    if (g < decay_lb) g = decay_lb;
    float decay = expf(g);
    if (ti == 0) {
      for (int idx = tid; idx < NDV * NDK; idx += 512) state[idx] = rs_in_h[idx] * decay;
    } else {
      for (int idx = tid; idx < NDV * NDK; idx += 512) state[idx] = state[idx] * decay;
    }
    for (int cl = tid; cl < NDK + NP * NDK + NP * NDV; cl += 512) {
      int c_global; float newv; float* dst;
      if (cl < NDK) {
        c_global = h * NDK + cl; newv = q0[c_global]; dst = &sq[cl];
      } else if (cl < NDK + NP * NDK) {
        int kl = cl - NDK; c_global = DQ + h * NP * NDK + kl;
        newv = k0[h * NP * NDK + kl]; dst = &skb[kl];
      } else {
        int vl = cl - NDK - NP * NDK; c_global = DQ + DK + h * NP * NDV + vl;
        newv = v0[h * NP * NDV + vl]; dst = &svb[vl];
      }
      const float* cin = (ti == 0) ? conv_in : conv_out;
      const float* st = cin + (size_t)c_global * 3;
      const float* wc = w_conv + (size_t)c_global * 4;
      float c0 = st[0], c1 = st[1], c2 = st[2];
      float acc = c0 * wc[0] + c1 * wc[1] + c2 * wc[2] + newv * wc[3];
      *dst = silu_f(acc);
      float* stw = conv_out + (size_t)c_global * 3;
      stw[0] = c1; stw[1] = c2; stw[2] = newv;
    }
    __syncthreads();
    float qval = (tid < NDK) ? sq[tid] : 0.0f;
    float qsum = block_reduce_512(qval * qval, red, tid);
    if (tid < NDK) sq[tid] = qval * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);
    for (int p = 0; p < NP; ++p) {
      float kv = (tid < NDK) ? skb[p * NDK + tid] : 0.0f;
      float ksum = block_reduce_512(kv * kv, red, tid);
      if (tid < NDK) skb[p * NDK + tid] = kv * rsqrtf(ksum + 1e-6f);
    }
    int dv = tid >> 3, sub = tid & 7;
    for (int p = 0; p < NP; ++p) {
      float beta = sigmoid_f(bv[p]);
      float pred = 0.0f;
      if (dv < NDV) {
        const float* rowp = &state[dv * NDK];
        const float* kp = &skb[p * NDK];
        for (int dk = sub; dk < NDK; dk += 8) pred = fmaf(rowp[dk], kp[dk], pred);
      }
      pred += __shfl_down(pred, 4);
      pred += __shfl_down(pred, 2);
      pred += __shfl_down(pred, 1);
      if (dv < NDV && sub == 0) deltas[dv] = (svb[p * NDV + dv] - pred) * beta;
      __syncthreads();
      for (int idx = tid; idx < NDV * NDK; idx += 512) {
        int dvi = idx >> 7, dki = idx & 127;
        state[idx] = fmaf(deltas[dvi], skb[p * NDK + dki], state[idx]);
      }
      __syncthreads();
    }
    float o = 0.0f;
    if (dv < NDV) {
      const float* rowp = &state[dv * NDK];
      for (int dk = sub; dk < NDK; dk += 8) o = fmaf(rowp[dk], sq[dk], o);
    }
    o += __shfl_down(o, 4);
    o += __shfl_down(o, 2);
    o += __shfl_down(o, 1);
    if (dv < NDV && sub == 0) {
      float zv = z[h * NDV + dv];
      su[dv] = o * silu_f(zv);
    }
    __syncthreads();
    float uval = (tid < NDV) ? su[tid] : 0.0f;
    float usum = block_reduce_512(uval * uval, red, tid);
    if (tid < NDV) {
      float ov = su[tid] * rsqrtf(usum / (float)NDV + eps) * o_norm[h * NDV + tid];
      out_u[h * NDV + tid] = ov;
    }
    __syncthreads();
  }
  for (int idx = tid; idx < NDV * NDK; idx += 512) rs_out_h[idx] = state[idx];
}
void launch_gdp_step_fused_opt512_m(torch::Tensor q_all, torch::Tensor k_all,
    torch::Tensor v_all, torch::Tensor z_all, torch::Tensor W_decay, torch::Tensor W_beta,
    torch::Tensor xi_all, torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u_all, double eps, double decay_lb, int64_t N, int64_t M_) {
  gdp_step_fused_opt512_m_kernel<<<NH, 512, 0, cur_stream()>>>(
      q_all.data_ptr<float>(), k_all.data_ptr<float>(), v_all.data_ptr<float>(),
      z_all.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi_all.data_ptr<float>(), w_conv.data_ptr<float>(),
      conv_state.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), recur_state.data_ptr<float>(),
      out_u_all.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N, (int)M_);
}
void launch_gdp_step_fused_opt512_m_io(torch::Tensor q_all, torch::Tensor k_all,
    torch::Tensor v_all, torch::Tensor z_all, torch::Tensor W_decay, torch::Tensor W_beta,
    torch::Tensor xi_all, torch::Tensor w_conv,
    torch::Tensor conv_in, torch::Tensor conv_out, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm,
    torch::Tensor recur_in, torch::Tensor recur_out,
    torch::Tensor out_u_all, double eps, double decay_lb, int64_t N, int64_t M_) {
  gdp_step_fused_opt512_m_kernel<<<NH, 512, 0, cur_stream()>>>(
      q_all.data_ptr<float>(), k_all.data_ptr<float>(), v_all.data_ptr<float>(),
      z_all.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi_all.data_ptr<float>(), w_conv.data_ptr<float>(),
      conv_in.data_ptr<float>(), conv_out.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_in.data_ptr<float>(), recur_out.data_ptr<float>(),
      out_u_all.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N, (int)M_);
}

void launch_gdp_step_fused_opt512(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor W_decay, torch::Tensor W_beta, torch::Tensor xi,
    torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, double eps, double decay_lb, int64_t N) {
  gdp_step_fused_opt512_kernel<<<NH, 512, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N, nullptr, nullptr, nullptr, nullptr);
}
void launch_gdp_step_fused_opt512_pw(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor W_decay, torch::Tensor W_beta, torch::Tensor xi,
    torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, double eps, double decay_lb, int64_t N,
    torch::Tensor pw_signs, torch::Tensor pw_out, torch::Tensor counters) {
  int* ctr = (int*)counters.data_ptr();
  gdp_step_fused_opt512_kernel<<<NH + 3, 512, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N,
      pw_signs.data_ptr<float>(), pw_out.data_ptr<float>(), ctr, ctr + 1);
}

void launch_gdp_step_fused_opt(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor W_decay, torch::Tensor W_beta, torch::Tensor xi,
    torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, double eps, double decay_lb, int64_t N) {
  gdp_step_fused_opt_kernel<<<NH, 256, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N, nullptr, nullptr, nullptr, nullptr);
}
void launch_gdp_step_fused_opt_pw(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor W_decay, torch::Tensor W_beta, torch::Tensor xi,
    torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, double eps, double decay_lb, int64_t N,
    torch::Tensor pw_signs, torch::Tensor pw_out, torch::Tensor counters) {
  int* ctr = (int*)counters.data_ptr();
  gdp_step_fused_opt_kernel<<<NH + 3, 256, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N,
      pw_signs.data_ptr<float>(), pw_out.data_ptr<float>(), ctr, ctr + 1);
}

void launch_gdp_step_fused(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor W_decay, torch::Tensor W_beta, torch::Tensor xi,
    torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, double eps, double decay_lb, int64_t N) {
  gdp_step_fused_kernel<<<NH, 128, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N,
      nullptr, nullptr, nullptr, nullptr);
}
void launch_gdp_step_fused_pw(torch::Tensor q0, torch::Tensor k0, torch::Tensor v0,
    torch::Tensor z, torch::Tensor W_decay, torch::Tensor W_beta, torch::Tensor xi,
    torch::Tensor w_conv, torch::Tensor conv_state, torch::Tensor A_log,
    torch::Tensor dt_bias, torch::Tensor o_norm, torch::Tensor recur_state,
    torch::Tensor out_u, double eps, double decay_lb, int64_t N,
    torch::Tensor pw_signs, torch::Tensor pw_out, torch::Tensor counters) {
  int* ctr = (int*)counters.data_ptr();
  gdp_step_fused_kernel<<<NH + 3, 128, 0, cur_stream()>>>(
      q0.data_ptr<float>(), k0.data_ptr<float>(), v0.data_ptr<float>(),
      z.data_ptr<float>(), W_decay.data_ptr<float>(), W_beta.data_ptr<float>(),
      xi.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), o_norm.data_ptr<float>(),
      recur_state.data_ptr<float>(), out_u.data_ptr<float>(),
      (float)eps, (float)decay_lb, (int)N,
      pw_signs.data_ptr<float>(), pw_out.data_ptr<float>(), ctr, ctr + 1);
}


// ===========================================================================
// exp156 layer-major prefill kernels (fused gather/prewht/GDP/wide/norms/int dequant)
// ===========================================================================
__device__ __forceinline__ uint16_t f32_to_h16(float v) {
  __half h = __float2half_rn(v);
  return *reinterpret_cast<uint16_t*>(&h);
}
__global__ void __launch_bounds__(256) prefill_dequant_int8_T_f16_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scale,
    uint16_t* __restrict__ out, int M, int N) {
  __shared__ uint16_t s[32][33];
  int tid = threadIdx.x;
  int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
  for(int t = tid; t < 1024; t += 256) {
    int mi = t >> 5, ni = t & 31;
    int m = m0 + mi, n = n0 + ni;
    uint16_t v = 0;
    if(m < M && n < N) {
      float sc = h2f(scale[m]);
      float x = (float)q[(size_t)m * N + n] * sc;
      v = f32_to_h16(bf16_round_f(x));
    }
    s[mi][ni] = v;
  }
  __syncthreads();
  for(int t = tid; t < 1024; t += 256) {
    int ni = t >> 5, mi = t & 31;
    int n = n0 + ni, m = m0 + mi;
    if(n < N && m < M) out[(size_t)n * M + m] = s[mi][ni];
  }
}
__global__ void __launch_bounds__(256) prefill_dequant_int6_T_f16_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scale,
    uint16_t* __restrict__ out, int M, int N) {
  __shared__ uint16_t s[32][33];
  int tid = threadIdx.x;
  int rb = (N * 6) >> 3;
  int m0 = blockIdx.y * 32, n0 = blockIdx.x * 32;
  for(int t = tid; t < 1024; t += 256) {
    int mi = t >> 5, ni = t & 31;
    int m = m0 + mi, n = n0 + ni;
    uint16_t v = 0;
    if(m < M && n < N) {
      int bit = n * 6, by = bit >> 3, off = bit & 7;
      const uint8_t* row = payload + (size_t)m * rb;
      uint32_t b0 = row[by];
      uint32_t b1 = (by + 1 < rb) ? row[by + 1] : 0u;
      uint32_t g = (b0 | (b1 << 8)) >> off;
      int sv = (int)(g & 63u);
      if(sv >= 32) sv -= 64;
      float sc = h2f(scale[m]);
      v = f32_to_h16(bf16_round_f((float)sv * sc));
    }
    s[mi][ni] = v;
  }
  __syncthreads();
  for(int t = tid; t < 1024; t += 256) {
    int ni = t >> 5, mi = t & 31;
    int n = n0 + ni, m = m0 + mi;
    if(n < N && m < M) out[(size_t)n * M + m] = s[mi][ni];
  }
}
__global__ void __launch_bounds__(256) prefill_wide_read_batch_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    float* __restrict__ out, int T, int N) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if(i >= N || t >= T) return;
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  size_t base = (size_t)t * 3 * N + i;
  out[(size_t)t * N + i] = a0 * streams[base] + a1 * streams[base + N] + a2 * streams[base + 2 * N];
}
__global__ void __launch_bounds__(256) prefill_wide_write_batch_kernel(
    float* __restrict__ streams, const float* __restrict__ update,
    const float* __restrict__ wlogit, const float* __restrict__ rlogit,
    int T, int N, float max_forget) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if(i >= N || t >= T) return;
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  float u = update[(size_t)t * N + i];
  size_t base = (size_t)t * 3 * N + i;
  streams[base] = g0 * streams[base] + w0 * u;
  streams[base + N] = g1 * streams[base + N] + w1 * u;
  streams[base + 2 * N] = g2 * streams[base + 2 * N] + w2 * u;
}
__global__ void __launch_bounds__(256) prefill_rmsnorm_batch_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int T, int N, float eps) {
  __shared__ float red[8];
  int row = blockIdx.x;
  if(row >= T) return;
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* xr = x + (size_t)row * N;
  float sum = 0.0f;
  for(int i = tid; i < N; i += 256) { float v = xr[i]; sum = fmaf(v, v, sum); }
  for(int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off);
  if(lane == 0) red[warp] = sum;
  __syncthreads();
  float tot = 0.0f;
  if(tid < 32) {
    tot = (tid < 8) ? red[tid] : 0.0f;
    for(int off = 4; off > 0; off >>= 1) tot += __shfl_xor(tot, off);
    if(tid == 0) red[0] = tot;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  float* yr = out + (size_t)row * N;
  for(int i = tid; i < N; i += 256) yr[i] = xr[i] * inv * w[i];
}
__global__ void __launch_bounds__(256) prefill_clamp_relu2_batch_kernel(
    float* __restrict__ x, size_t total, float clamp_scale) {
  size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if(i >= total) return;
  float v = x[i];
  float c = clamp_scale * tanhf(v / clamp_scale);
  x[i] = (c > 0.0f) ? (c * c) : 0.0f;
}
template<int BLK, int TH>
__global__ void __launch_bounds__(TH) prefill_gather_prewht_f16_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ offsets,
    const int64_t* __restrict__ eids, const float* __restrict__ din,
    uint16_t* __restrict__ out, int mc, int N, int B) {
  __shared__ float s[BLK];
  int row = blockIdx.x;
  int base = blockIdx.y * BLK;
  int tid = threadIdx.x;
  if(row >= B * mc) return;
  int b = row / mc, j = row - b * mc;
  int eid = (int)eids[b];
  int cnt = counts[eid];
  uint16_t* dst = out + (size_t)row * N + base;
  if(j >= cnt) {
    for(int i = tid; i < BLK; i += TH) dst[i] = 0;
    return;
  }
  int idx = offsets[eid] + j;
  int tok = sorted_tok[idx];
  const float* xr = x + (size_t)tok * N + base;
  const float* dr = din + base;
  for(int i = tid; i < BLK; i += TH) s[i] = xr[i] * dr[i];
  __syncthreads();
  for(int step = 1; step < BLK; step <<= 1) {
    for(int i = tid; i < BLK; i += TH) {
      if((i & step) == 0) {
        int j2 = i | step;
        float a = s[i], b2 = s[j2];
        s[i] = a + b2; s[j2] = a - b2;
      }
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)BLK);
  for(int i = tid; i < BLK; i += TH) dst[i] = f32_to_h16(s[i] * sc);
}
template<int BLK, int TH>
__global__ void __launch_bounds__(TH) prefill_act_prewht_f16_kernel(
    const float* __restrict__ x, const float* __restrict__ din,
    uint16_t* __restrict__ out, int rows, int N, float clamp_scale) {
  __shared__ float s[BLK];
  int row = blockIdx.x;
  int base = blockIdx.y * BLK;
  int tid = threadIdx.x;
  if(row >= rows) return;
  const float* xr = x + (size_t)row * N + base;
  const float* dr = din + base;
  for(int i = tid; i < BLK; i += TH) {
    float v = xr[i];
    float c = clamp_scale * tanhf(v / clamp_scale);
    float act = (c > 0.0f) ? (c * c) : 0.0f;
    s[i] = act * dr[i];
  }
  __syncthreads();
  for(int step = 1; step < BLK; step <<= 1) {
    for(int i = tid; i < BLK; i += TH) {
      if((i & step) == 0) {
        int j2 = i | step;
        float a = s[i], b2 = s[j2];
        s[i] = a + b2; s[j2] = a - b2;
      }
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)BLK);
  uint16_t* dst = out + (size_t)row * N + base;
  for(int i = tid; i < BLK; i += TH) dst[i] = f32_to_h16(s[i] * sc);
}
// exp156 prefill DSA topk + sparse attention (bf16 KV, T<=8192)
__global__ void __launch_bounds__(512) prefill_dsa_topk_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const float* __restrict__ k_idx, int32_t* __restrict__ topk_out,
    int T, int topk) {
  __shared__ float s_scores[8192];
  __shared__ float s_q[512];
  __shared__ float s_w[4];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_bin, s_above;
  __shared__ int s_pos;
  int t = blockIdx.x, tid = threadIdx.x;
  if(t >= T) return;
  for(int i = tid; i < 512; i += 512) s_q[i] = q_idx[(size_t)t * 512 + i];
  if(tid < 4) s_w[tid] = w_idx[(size_t)t * 4 + tid];
  __syncthreads();
  const float* kbase = k_idx;
  for(int i = tid; i < T; i += 512) {
    float s;
    if(i > t) {
      s = -1e30f;
    } else {
      const float* kp = kbase + (size_t)i * 128;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      #pragma unroll 4
      for(int d = 0; d < 128; ++d) {
        float kd = kp[d];
        a0 = fmaf(s_q[d], kd, a0);
        a1 = fmaf(s_q[128 + d], kd, a1);
        a2 = fmaf(s_q[256 + d], kd, a2);
        a3 = fmaf(s_q[384 + d], kd, a3);
      }
      s = fmaxf(a0, 0.0f) * s_w[0] + fmaxf(a1, 0.0f) * s_w[1]
        + fmaxf(a2, 0.0f) * s_w[2] + fmaxf(a3, 0.0f) * s_w[3];
    }
    s_scores[i] = s;
  }
  __syncthreads();
  uint32_t prefix = 0u, krem = (uint32_t)topk;
  for(int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    for(int i = tid; i < 256; i += 512) hist[i] = 0u;
    __syncthreads();
    uint32_t match_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    for(int i = tid; i < T; i += 512) {
      uint32_t key = score_key(s_scores[i]);
      if(pass == 0 || (key & match_hi) == prefix)
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if(tid == 0) {
      uint32_t cum = 0u;
      for(int bin = 255; bin >= 0; --bin) {
        uint32_t c = hist[bin];
        if(cum + c >= krem) { s_bin = (uint32_t)bin; s_above = cum; break; }
        cum += c;
      }
    }
    __syncthreads();
    prefix |= ((uint32_t)s_bin) << shift;
    krem -= s_above;
    __syncthreads();
  }
  uint32_t cutoff = prefix;
  if(tid == 0) s_pos = 0;
  __syncthreads();
  int32_t* dst = topk_out + (size_t)t * topk;
  for(int i = tid; i < T; i += 512) {
    uint32_t key = score_key(s_scores[i]);
    if(key > cutoff) {
      int p = atomicAdd(&s_pos, 1);
      if(p < topk) dst[p] = i;
    }
  }
  __syncthreads();
  int gt = s_pos;
  if(gt > topk) gt = topk;
  if(tid == 0) s_pos = gt;
  __syncthreads();
  for(int i = tid; i < T; i += 512) {
    uint32_t key = score_key(s_scores[i]);
    if(key == cutoff) {
      int p = atomicAdd(&s_pos, 1);
      if(p < topk) dst[p] = i;
    }
  }
}
__global__ void __launch_bounds__(512) prefill_dsa_attn_bf16_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc, const int32_t* __restrict__ topk_idx,
    float* __restrict__ out, int T, int topk) {
  __shared__ uint16_t sk[32][256];
  __shared__ uint16_t sv[32][256];
  __shared__ int32_t sidx[32];
  int t = blockIdx.x, tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  if(t >= T || warp >= 16) return;
  float qv[8], acc[8];
  {
    const float* qp = q + (size_t)t * 4096 + warp * 256 + lane * 8;
    float4 q0 = *reinterpret_cast<const float4*>(qp);
    float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
    qv[0]=q0.x; qv[1]=q0.y; qv[2]=q0.z; qv[3]=q0.w;
    qv[4]=q1.x; qv[5]=q1.y; qv[6]=q1.z; qv[7]=q1.w;
  }
  #pragma unroll
  for(int i = 0; i < 8; ++i) acc[i] = 0.0f;
  float m = -1e30f, l = 0.0f;
  const int32_t* tidx = topk_idx + (size_t)t * topk;
  for(int c0 = 0; c0 < topk; c0 += 32) {
    int n = topk - c0; if(n > 32) n = 32;
    if(tid < n) sidx[tid] = tidx[c0 + tid];
    __syncthreads();
    for(int p = tid; p < n * 32; p += 512) {
      int k = p >> 5, g = p & 31;
      int kk = sidx[k];
      uint4 rk = make_uint4(0u, 0u, 0u, 0u), rv = rk;
      if(kk <= t) {
        rk = *reinterpret_cast<const uint4*>(kc + (size_t)kk * 256 + g * 8);
        rv = *reinterpret_cast<const uint4*>(vc + (size_t)kk * 256 + g * 8);
      }
      *reinterpret_cast<uint4*>(&sk[k][g * 8]) = rk;
      *reinterpret_cast<uint4*>(&sv[k][g * 8]) = rv;
    }
    __syncthreads();
    for(int k = 0; k < n; ++k) {
      int kk = sidx[k];
      if(kk > t) continue;
      int d0 = lane * 8;
      uint4 rk = *reinterpret_cast<const uint4*>(&sk[k][d0]);
      float dot = 0.0f;
      dot = fmaf(qv[0], bf2f((uint16_t)(rk.x & 0xFFFFu)), dot);
      dot = fmaf(qv[1], bf2f((uint16_t)(rk.x >> 16)), dot);
      dot = fmaf(qv[2], bf2f((uint16_t)(rk.y & 0xFFFFu)), dot);
      dot = fmaf(qv[3], bf2f((uint16_t)(rk.y >> 16)), dot);
      dot = fmaf(qv[4], bf2f((uint16_t)(rk.z & 0xFFFFu)), dot);
      dot = fmaf(qv[5], bf2f((uint16_t)(rk.z >> 16)), dot);
      dot = fmaf(qv[6], bf2f((uint16_t)(rk.w & 0xFFFFu)), dot);
      dot = fmaf(qv[7], bf2f((uint16_t)(rk.w >> 16)), dot);
      #pragma unroll
      for(int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
      float sc = dot * 0.0625f;
      float mn = fmaxf(m, sc);
      float alpha = __expf(m - mn);
      float pr = __expf(sc - mn);
      l = l * alpha + pr;
      uint4 rv = *reinterpret_cast<const uint4*>(&sv[k][d0]);
      acc[0] = fmaf(pr, bf2f((uint16_t)(rv.x & 0xFFFFu)), acc[0] * alpha);
      acc[1] = fmaf(pr, bf2f((uint16_t)(rv.x >> 16)), acc[1] * alpha);
      acc[2] = fmaf(pr, bf2f((uint16_t)(rv.y & 0xFFFFu)), acc[2] * alpha);
      acc[3] = fmaf(pr, bf2f((uint16_t)(rv.y >> 16)), acc[3] * alpha);
      acc[4] = fmaf(pr, bf2f((uint16_t)(rv.z & 0xFFFFu)), acc[4] * alpha);
      acc[5] = fmaf(pr, bf2f((uint16_t)(rv.z >> 16)), acc[5] * alpha);
      acc[6] = fmaf(pr, bf2f((uint16_t)(rv.w & 0xFFFFu)), acc[6] * alpha);
      acc[7] = fmaf(pr, bf2f((uint16_t)(rv.w >> 16)), acc[7] * alpha);
      m = mn;
    }
    __syncthreads();
  }
  float inv = 1.0f / fmaxf(l, 1e-20f);
  float* op = out + (size_t)t * 4096 + warp * 256 + lane * 8;
  #pragma unroll
  for(int i = 0; i < 8; ++i) op[i] = acc[i] * inv;
}
__global__ void __launch_bounds__(256) prefill_split_f16_pair_kernel(
    const float* __restrict__ x, uint16_t* __restrict__ out_hi,
    uint16_t* __restrict__ out_lo, size_t n) {
  size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  if(i >= n) return;
  float v = x[i];
  __half h = __float2half_rn(v);
  out_hi[i] = *reinterpret_cast<uint16_t*>(&h);
  __half hl = __float2half_rn(v - __half2float(h));
  out_lo[i] = *reinterpret_cast<uint16_t*>(&hl);
}
template<int BLK, int TH>
__global__ void __launch_bounds__(TH) prefill_gather_prewht_f16_pair_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ offsets,
    const int64_t* __restrict__ eids, const float* __restrict__ din,
    uint16_t* __restrict__ out_hi, uint16_t* __restrict__ out_lo, int mc, int N, int B) {
  __shared__ float s[BLK];
  int row = blockIdx.x;
  int base = blockIdx.y * BLK;
  int tid = threadIdx.x;
  if(row >= B * mc) return;
  int b = row / mc, j = row - b * mc;
  int eid = (int)eids[b];
  int cnt = counts[eid];
  uint16_t* dh = out_hi + (size_t)row * N + base;
  uint16_t* dl = out_lo + (size_t)row * N + base;
  if(j >= cnt) {
    for(int i = tid; i < BLK; i += TH) { dh[i] = 0; dl[i] = 0; }
    return;
  }
  int idx = offsets[eid] + j;
  int tok = sorted_tok[idx];
  const float* xr = x + (size_t)tok * N + base;
  const float* dr = din + base;
  for(int i = tid; i < BLK; i += TH) s[i] = xr[i] * dr[i];
  __syncthreads();
  for(int step = 1; step < BLK; step <<= 1) {
    for(int i = tid; i < BLK; i += TH) {
      if((i & step) == 0) {
        int j2 = i | step;
        float a = s[i], b2 = s[j2];
        s[i] = a + b2; s[j2] = a - b2;
      }
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)BLK);
  for(int i = tid; i < BLK; i += TH) {
    float v = s[i] * sc;
    __half h = __float2half_rn(v);
    dh[i] = *reinterpret_cast<uint16_t*>(&h);
    __half hl = __float2half_rn(v - __half2float(h));
    dl[i] = *reinterpret_cast<uint16_t*>(&hl);
  }
}
template<int BLK, int TH>
__global__ void __launch_bounds__(TH) prefill_act_prewht_f16_pair_kernel(
    const float* __restrict__ x, const float* __restrict__ din,
    uint16_t* __restrict__ out_hi, uint16_t* __restrict__ out_lo,
    int rows, int N, float clamp_scale) {
  __shared__ float s[BLK];
  int row = blockIdx.x;
  int base = blockIdx.y * BLK;
  int tid = threadIdx.x;
  if(row >= rows) return;
  const float* xr = x + (size_t)row * N + base;
  const float* dr = din + base;
  for(int i = tid; i < BLK; i += TH) {
    float v = xr[i];
    float c = clamp_scale * tanhf(v / clamp_scale);
    float act = (c > 0.0f) ? (c * c) : 0.0f;
    s[i] = act * dr[i];
  }
  __syncthreads();
  for(int step = 1; step < BLK; step <<= 1) {
    for(int i = tid; i < BLK; i += TH) {
      if((i & step) == 0) {
        int j2 = i | step;
        float a = s[i], b2 = s[j2];
        s[i] = a + b2; s[j2] = a - b2;
      }
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)BLK);
  uint16_t* dh = out_hi + (size_t)row * N + base;
  uint16_t* dl = out_lo + (size_t)row * N + base;
  for(int i = tid; i < BLK; i += TH) {
    float v = s[i] * sc;
    __half h = __float2half_rn(v);
    dh[i] = *reinterpret_cast<uint16_t*>(&h);
    __half hl = __float2half_rn(v - __half2float(h));
    dl[i] = *reinterpret_cast<uint16_t*>(&hl);
  }
}
template<bool PAIR>
__global__ void __launch_bounds__(256) prefill_act_prewht_had2048_kernel(
    const float* __restrict__ x, const float* __restrict__ din,
    uint16_t* __restrict__ out_hi, uint16_t* __restrict__ out_lo,
    int rows, int N, float clamp_scale) {
  __shared__ float sh[2048];
  int row = blockIdx.x;
  int base = blockIdx.y * 2048;
  int tid = threadIdx.x;
  if(row >= rows) return;
  int t0 = tid * 8;
  const float* xr = x + (size_t)row * N + base + t0;
  const float* dr = din + base + t0;
  float v[8];
  #pragma unroll
  for(int i = 0; i < 8; ++i) {
    float val = xr[i];
    float c = clamp_scale * tanhf(val / clamp_scale);
    float act = (c > 0.0f) ? (c * c) : 0.0f;
    v[i] = act * dr[i];
  }
  // low 3 bits (within-thread) FWT
  #pragma unroll
  for(int i = 0; i < 8; i += 2) { float a = v[i], b = v[i+1]; v[i] = a+b; v[i+1] = a-b; }
  #pragma unroll
  for(int i = 0; i < 8; i += 4) {
    float a = v[i], b = v[i+2]; v[i] = a+b; v[i+2] = a-b;
    float c = v[i+1], d = v[i+3]; v[i+1] = c+d; v[i+3] = c-d;
  }
  {
    float a = v[0], b = v[4]; v[0] = a+b; v[4] = a-b;
    float c = v[1], d = v[5]; v[1] = c+d; v[5] = c-d;
    float e = v[2], f = v[6]; v[2] = e+f; v[6] = e-f;
    float g = v[3], h = v[7]; v[3] = g+h; v[7] = g-h;
  }
  // lane bits 0..4 (steps 8..128)
  int lane = tid & 31;
  #pragma unroll
  for(int mask = 1; mask <= 16; mask <<= 1) {
    #pragma unroll
    for(int i = 0; i < 8; ++i) {
      float oth = __shfl_xor(v[i], mask);
      v[i] = (lane & mask) ? (oth - v[i]) : (v[i] + oth);
    }
  }
  #pragma unroll
  for(int i = 0; i < 8; ++i) sh[tid * 8 + i] = v[i];
  __syncthreads();
  // warp bits 0..2 (steps 256..1024): thread tid handles group (lane_g, j_g)
  int lane_g = tid >> 3, j_g = tid & 7;
  float a[8];
  #pragma unroll
  for(int w = 0; w < 8; ++w) a[w] = sh[(w * 32 + lane_g) * 8 + j_g];
  #pragma unroll
  for(int i = 0; i < 8; i += 2) { float u = a[i], z = a[i+1]; a[i] = u+z; a[i+1] = u-z; }
  #pragma unroll
  for(int i = 0; i < 8; i += 4) {
    float u = a[i], z = a[i+2]; a[i] = u+z; a[i+2] = u-z;
    float u2 = a[i+1], z2 = a[i+3]; a[i+1] = u2+z2; a[i+3] = u2-z2;
  }
  {
    float u = a[0], z = a[4]; a[0] = u+z; a[4] = u-z;
    float u2 = a[1], z2 = a[5]; a[1] = u2+z2; a[5] = u2-z2;
    float u3 = a[2], z3 = a[6]; a[2] = u3+z3; a[6] = u3-z3;
    float u4 = a[3], z4 = a[7]; a[3] = u4+z4; a[7] = u4-z4;
  }
  #pragma unroll
  for(int w = 0; w < 8; ++w) sh[(w * 32 + lane_g) * 8 + j_g] = a[w];
  __syncthreads();
  float sc = rsqrtf(2048.0f);
  size_t o = (size_t)row * N + base + t0;
  uint32_t hp[4], lp[4];
  #pragma unroll
  for(int pp = 0; pp < 4; ++pp) {
    float v0 = sh[tid * 8 + pp * 2] * sc;
    float v1 = sh[tid * 8 + pp * 2 + 1] * sc;
    __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
    uint16_t b0 = *reinterpret_cast<uint16_t*>(&h0);
    uint16_t b1 = *reinterpret_cast<uint16_t*>(&h1);
    hp[pp] = (uint32_t)b0 | ((uint32_t)b1 << 16);
    if constexpr(PAIR) {
      __half l0 = __float2half_rn(v0 - __half2float(h0));
      __half l1 = __float2half_rn(v1 - __half2float(h1));
      uint16_t c0 = *reinterpret_cast<uint16_t*>(&l0);
      uint16_t c1 = *reinterpret_cast<uint16_t*>(&l1);
      lp[pp] = (uint32_t)c0 | ((uint32_t)c1 << 16);
    }
  }
  *reinterpret_cast<uint4*>(out_hi + o) = make_uint4(hp[0], hp[1], hp[2], hp[3]);
  if constexpr(PAIR) {
    *reinterpret_cast<uint4*>(out_lo + o) = make_uint4(lp[0], lp[1], lp[2], lp[3]);
  }
}
__global__ void __launch_bounds__(256) prefill_moe_gather_prewht_sv_f16_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ offsets,
    const int64_t* __restrict__ eids, const float* __restrict__ din,
    const float* __restrict__ sv_all, uint16_t* __restrict__ out,
    int mc, int N, int B) {
  __shared__ float s[256];
  int row = blockIdx.x;
  int base = blockIdx.y * 256;
  int tid = threadIdx.x;
  if(row >= B * mc) return;
  int b = row / mc, j = row - b * mc;
  int eid = (int)eids[b];
  uint16_t* dst = out + (size_t)row * N + base;
  if(j >= counts[eid]) {
    dst[tid] = 0; return;
  }
  int tok = sorted_tok[offsets[eid] + j];
  const float* xr = x + (size_t)tok * N + base;
  const float* dr = din + base;
  s[tid] = xr[tid] * dr[tid];
  __syncthreads();
  for(int step = 1; step < 256; step <<= 1) {
    if((tid & step) == 0) {
      int j2 = tid | step;
      float a = s[tid], b2 = s[j2];
      s[tid] = a + b2; s[j2] = a - b2;
    }
    __syncthreads();
  }
  float sc = rsqrtf(256.0f);
  float sv = sv_all[(size_t)eid * N + base + tid];
  dst[tid] = f32_to_h16(s[tid] * sc * sv);
}
__device__ __forceinline__ float clamp_relu2_f(float v, float cs) {
  float c = cs * tanhf(v / cs);
  return (c > 0.0f) ? (c * c) : 0.0f;
}
__global__ void __launch_bounds__(256) prefill_moe_epi1_h128_clamp_kernel(
    float* __restrict__ D, const float* __restrict__ su_all,
    const float* __restrict__ dout, const int64_t* __restrict__ eids,
    int rows, int mc, float clamp_scale) {
  int row = blockIdx.x;
  if(row >= rows) return;
  int b = row / mc;
  int eid = (int)eids[b];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* su = su_all + (size_t)eid * 4096;
  float* rp = D + (size_t)row * 4096;
  #pragma unroll
  for(int it = 0; it < 4; ++it) {
    int mb = it * 8 + warp;
    int base = mb * 128 + lane * 4;
    float4 a = *reinterpret_cast<const float4*>(rp + base);
    float v0 = a.x * su[base + 0], v1 = a.y * su[base + 1];
    float v2 = a.z * su[base + 2], v3 = a.w * su[base + 3];
    { float x = v0 + v1, y = v0 - v1, z = v2 + v3, w = v2 - v3;
      v0 = x + z; v1 = y + w; v2 = x - z; v3 = y - w; }
    #pragma unroll
    for(int st = 0; st < 5; ++st) {
      int m = 1 << st;
      float o0 = __shfl_xor(v0, m), o1 = __shfl_xor(v1, m);
      float o2 = __shfl_xor(v2, m), o3 = __shfl_xor(v3, m);
      if(lane & m) {
        v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
      } else {
        v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
      }
    }
    float sc = 0.08838834764831845f;
    v0 = clamp_relu2_f(v0 * sc * dout[base + 0], clamp_scale);
    v1 = clamp_relu2_f(v1 * sc * dout[base + 1], clamp_scale);
    v2 = clamp_relu2_f(v2 * sc * dout[base + 2], clamp_scale);
    v3 = clamp_relu2_f(v3 * sc * dout[base + 3], clamp_scale);
    *reinterpret_cast<float4*>(rp + base) = make_float4(v0, v1, v2, v3);
  }
}
__global__ void __launch_bounds__(256) prefill_moe_epi2_h128_kernel(
    float* __restrict__ D, const float* __restrict__ su_all,
    const float* __restrict__ dout, const int64_t* __restrict__ eids,
    int rows, int mc) {
  int row = blockIdx.x;
  if(row >= rows) return;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if(warp >= 6) return;
  int b = row / mc;
  int eid = (int)eids[b];
  const float* su = su_all + (size_t)eid * 768;
  float* rp = D + (size_t)row * 768;
  int base = warp * 128 + lane * 4;
  float4 a = *reinterpret_cast<const float4*>(rp + base);
  float v0 = a.x * su[base + 0], v1 = a.y * su[base + 1];
  float v2 = a.z * su[base + 2], v3 = a.w * su[base + 3];
  { float x = v0 + v1, y = v0 - v1, z = v2 + v3, w = v2 - v3;
    v0 = x + z; v1 = y + w; v2 = x - z; v3 = y - w; }
  #pragma unroll
  for(int st = 0; st < 5; ++st) {
    int m = 1 << st;
    float o0 = __shfl_xor(v0, m), o1 = __shfl_xor(v1, m);
    float o2 = __shfl_xor(v2, m), o3 = __shfl_xor(v3, m);
    if(lane & m) {
      v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
    } else {
      v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
    }
  }
  float sc = 0.08838834764831845f;
  *reinterpret_cast<float4*>(rp + base) = make_float4(
      v0 * sc * dout[base + 0], v1 * sc * dout[base + 1],
      v2 * sc * dout[base + 2], v3 * sc * dout[base + 3]);
}
__global__ void __launch_bounds__(256) prefill_moe_act_prewht_sv_had2048_kernel(
    const float* __restrict__ x, const float* __restrict__ din,
    const float* __restrict__ sv_all, const int64_t* __restrict__ eids,
    uint16_t* __restrict__ out, int rows, int mc, int N) {
  __shared__ float sh[2048];
  int row = blockIdx.x;
  int base = blockIdx.y * 2048;
  int tid = threadIdx.x;
  if(row >= rows) return;
  int b = row / mc;
  int eid = (int)eids[b];
  int t0 = tid * 8;
  const float* xr = x + (size_t)row * N + base + t0;
  const float* dr = din + base + t0;
  float v[8];
  #pragma unroll
  for(int i = 0; i < 8; ++i) v[i] = xr[i] * dr[i];
  #pragma unroll
  for(int i = 0; i < 8; i += 2) { float a = v[i], b2 = v[i+1]; v[i] = a+b2; v[i+1] = a-b2; }
  #pragma unroll
  for(int i = 0; i < 8; i += 4) {
    float a = v[i], b2 = v[i+2]; v[i] = a+b2; v[i+2] = a-b2;
    float c = v[i+1], d = v[i+3]; v[i+1] = c+d; v[i+3] = c-d;
  }
  {
    float a = v[0], b2 = v[4]; v[0] = a+b2; v[4] = a-b2;
    float c = v[1], d = v[5]; v[1] = c+d; v[5] = c-d;
    float e = v[2], f = v[6]; v[2] = e+f; v[6] = e-f;
    float g = v[3], h = v[7]; v[3] = g+h; v[7] = g-h;
  }
  int lane = tid & 31;
  #pragma unroll
  for(int mask = 1; mask <= 16; mask <<= 1) {
    #pragma unroll
    for(int i = 0; i < 8; ++i) {
      float oth = __shfl_xor(v[i], mask);
      v[i] = (lane & mask) ? (oth - v[i]) : (v[i] + oth);
    }
  }
  #pragma unroll
  for(int i = 0; i < 8; ++i) sh[tid * 8 + i] = v[i];
  __syncthreads();
  int lane_g = tid >> 3, j_g = tid & 7;
  float a[8];
  #pragma unroll
  for(int w = 0; w < 8; ++w) a[w] = sh[(w * 32 + lane_g) * 8 + j_g];
  #pragma unroll
  for(int i = 0; i < 8; i += 2) { float u = a[i], z = a[i+1]; a[i] = u+z; a[i+1] = u-z; }
  #pragma unroll
  for(int i = 0; i < 8; i += 4) {
    float u = a[i], z = a[i+2]; a[i] = u+z; a[i+2] = u-z;
    float u2 = a[i+1], z2 = a[i+3]; a[i+1] = u2+z2; a[i+3] = u2-z2;
  }
  {
    float u = a[0], z = a[4]; a[0] = u+z; a[4] = u-z;
    float u2 = a[1], z2 = a[5]; a[1] = u2+z2; a[5] = u2-z2;
    float u3 = a[2], z3 = a[6]; a[2] = u3+z3; a[6] = u3-z3;
    float u4 = a[3], z4 = a[7]; a[3] = u4+z4; a[7] = u4-z4;
  }
  #pragma unroll
  for(int w = 0; w < 8; ++w) sh[(w * 32 + lane_g) * 8 + j_g] = a[w];
  __syncthreads();
  float sc = rsqrtf(2048.0f);
  const float* svp = sv_all + (size_t)eid * N + base + t0;
  size_t o = (size_t)row * N + base + t0;
  uint32_t hp[4];
  #pragma unroll
  for(int pp = 0; pp < 4; ++pp) {
    int i0 = pp * 2, i1 = i0 + 1;
    uint16_t b0 = f32_to_h16(sh[tid * 8 + i0] * sc * svp[i0]);
    uint16_t b1 = f32_to_h16(sh[tid * 8 + i1] * sc * svp[i1]);
    hp[pp] = (uint32_t)b0 | ((uint32_t)b1 << 16);
  }
  *reinterpret_cast<uint4*>(out + o) = make_uint4(hp[0], hp[1], hp[2], hp[3]);
}
__global__ void __launch_bounds__(256) prefill_moe_scatter_store_kernel(
    const float* __restrict__ D2, const float* __restrict__ sorted_w,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ offsets,
    const int64_t* __restrict__ eids, float* __restrict__ y_assigned,
    int mc, int M, int B) {
  int row = blockIdx.x;
  if(row >= B * mc) return;
  int b = row / mc, j = row - b * mc;
  int eid = (int)eids[b];
  int cnt = counts[eid];
  if(j >= cnt) return;
  int pos = offsets[eid] + j;
  int col = blockIdx.y * 256 + threadIdx.x;
  if(col >= M) return;
  y_assigned[(size_t)pos * M + col] = D2[(size_t)row * M + col] * sorted_w[pos];
}
__global__ void __launch_bounds__(256) prefill_moe_reduce10_kernel(
    const float* __restrict__ y_assigned, const int32_t* __restrict__ inv_order,
    float* __restrict__ z_out, int T, int M, int ktop) {
  int t = blockIdx.x;
  if(t >= T) return;
  int col = blockIdx.y * 256 + threadIdx.x;
  if(col >= M) return;
  float sum = 0.0f;
  const int32_t* ip = inv_order + (size_t)t * ktop;
  for(int s = 0; s < ktop; ++s) {
    int pos = ip[s];
    sum += y_assigned[(size_t)pos * M + col];
  }
  z_out[(size_t)t * M + col] = sum;
}
__global__ void __launch_bounds__(256) prefill_moe_scatter_add_kernel(
    const float* __restrict__ D2, const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets, const int64_t* __restrict__ eids,
    float* __restrict__ z_out, int mc, int M, int B) {
  int row = blockIdx.x;
  if(row >= B * mc) return;
  int b = row / mc, j = row - b * mc;
  int eid = (int)eids[b];
  int cnt = counts[eid];
  if(j >= cnt) return;
  int idx = offsets[eid] + j;
  int tok = sorted_tok[idx];
  float wt = sorted_w[idx];
  int col = blockIdx.y * 256 + threadIdx.x;
  if(col >= M) return;
  atomicAdd(&z_out[(size_t)tok * M + col], D2[(size_t)row * M + col] * wt);
}
__global__ void __launch_bounds__(256) prefill_gdp_conv_silu_out_kernel(
    const float* __restrict__ x, const float* __restrict__ w_conv,
    const float* __restrict__ conv_state, float* __restrict__ out,
    int woff, int C, int T) {
  int c = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if(c >= C || t >= T) return;
  int idx = woff + c;
  const float* wc = w_conv + (size_t)idx * 4;
  float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
  float cur = x[(size_t)t * C + c];
  float a0, a1, a2;
  if(t >= 3) {
    a0 = x[(size_t)(t - 3) * C + c];
    a1 = x[(size_t)(t - 2) * C + c];
    a2 = x[(size_t)(t - 1) * C + c];
  } else {
    const float* st = conv_state + (size_t)idx * 3;
    if(t == 0) { a0 = st[0]; a1 = st[1]; a2 = st[2]; }
    else {
      float s0 = st[0], s1 = st[1], s2 = st[2];
      float x0 = x[c];
      if(t == 1) { a0 = s1; a1 = s2; a2 = x0; }
      else { float x1 = x[(size_t)C + c]; a0 = s2; a1 = x0; a2 = x1; }
    }
  }
  float acc = fmaf(a0, w0, fmaf(a1, w1, fmaf(a2, w2, cur * w3)));
  out[(size_t)t * C + c] = silu_f(acc);
}
__global__ void __launch_bounds__(256) prefill_gdp_conv_silu_inplace_kernel(
    float* __restrict__ x, const float* __restrict__ w_conv,
    float* __restrict__ conv_state, int woff, int C, int T) {
  int g = blockIdx.x * blockDim.x + threadIdx.x;
  if(g >= C) return;
  int idx = woff + g;
  const float* wc = w_conv + (size_t)idx * 4;
  float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
  float* st = conv_state + (size_t)idx * 3;
  float s0 = st[0], s1 = st[1], s2 = st[2];
  for(int t = 0; t < T; ++t) {
    size_t o = (size_t)t * C + g;
    float cur = x[o];
    float acc = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
    x[o] = silu_f(acc);
    s0 = s1; s1 = s2; s2 = cur;
  }
  st[0] = s0; st[1] = s1; st[2] = s2;
}
__global__ void __launch_bounds__(128) prefill_gdp_prep_qk_inplace_kernel(
    float* __restrict__ qt, float* __restrict__ kt, int T) {
  __shared__ float red[4];
  int tid = threadIdx.x;
  int t = blockIdx.x, h = blockIdx.y;
  float* qp = qt + (size_t)t * DQ + h * NDK;
  float qv = qp[tid];
  float qsum = block_reduce_128(qv * qv, red, tid);
  qp[tid] = qv * rsqrtf(qsum + 1e-6f) * rsqrtf((float)NDK);
  #pragma unroll
  for(int p = 0; p < NP; ++p) {
    float* kp = kt + (size_t)t * DK + (h * NP + p) * NDK;
    float kv = kp[tid];
    float ksum = block_reduce_128(kv * kv, red, tid);
    kp[tid] = kv * rsqrtf(ksum + 1e-6f);
  }
}
__global__ void __launch_bounds__(256) prefill_gdp_decay_inplace_kernel(
    float* __restrict__ a, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, int T, float decay_lb) {
  int idx = blockIdx.x * 256 + threadIdx.x;
  if(idx >= T * NH) return;
  int h = idx % NH;
  float g = -expf(A_log[h]) * softplus_f(a[idx] + dt_bias[h]);
  if(g < decay_lb) g = decay_lb;
  a[idx] = expf(g);
}
__global__ void __launch_bounds__(256) prefill_gdp_beta_silu_inplace_kernel(
    float* __restrict__ b, float* __restrict__ z, int T, int DO_) {
  int idx = blockIdx.x * 256 + threadIdx.x;
  int total = T * (NH * NP + DO_);
  if(idx >= total) return;
  if(idx < T * NH * NP) b[idx] = sigmoid_f(b[idx]);
  else {
    int zi = idx - T * NH * NP;
    float v = z[zi];
    z[zi] = v * sigmoid_f(v);
  }
}
__global__ void __launch_bounds__(128) prefill_gdp_scan_fast_kernel(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ vt, const float* __restrict__ decay,
    const float* __restrict__ beta, const float* __restrict__ zg,
    float* __restrict__ recur_state, float* __restrict__ raw_out, int T) {
  int tid = threadIdx.x;
  int dv_local = tid >> 4, lane16 = tid & 15;
  int dv = blockIdx.x * 8 + dv_local;
  int h = blockIdx.y;
  float s[8];
  size_t sidx = ((size_t)h * NDV + dv) * NDK + lane16 * 8;
  #pragma unroll
  for(int j = 0; j < 8; ++j) s[j] = recur_state[sidx + j];
  for(int t = 0; t < T; ++t) {
    float d = decay[(size_t)t * NH + h];
    #pragma unroll
    for(int j = 0; j < 8; ++j) s[j] *= d;
    #pragma unroll
    for(int p = 0; p < NP; ++p) {
      const float* kp = kn + (size_t)t * DK + (h * NP + p) * NDK + lane16 * 8;
      float kv[8];
      float4 k0 = *reinterpret_cast<const float4*>(kp);
      float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
      kv[0]=k0.x; kv[1]=k0.y; kv[2]=k0.z; kv[3]=k0.w;
      kv[4]=k1.x; kv[5]=k1.y; kv[6]=k1.z; kv[7]=k1.w;
      float part = 0.0f;
      #pragma unroll
      for(int j = 0; j < 8; ++j) part = fmaf(s[j], kv[j], part);
      part += __shfl_xor(part, 8);
      part += __shfl_xor(part, 4);
      part += __shfl_xor(part, 2);
      part += __shfl_xor(part, 1);
      float bt = beta[(size_t)t * (NH * NP) + h * NP + p];
      float vv = vt[(size_t)t * DV + (h * NP + p) * NDV + dv];
      float delta = (vv - part) * bt;
      #pragma unroll
      for(int j = 0; j < 8; ++j) s[j] = fmaf(delta, kv[j], s[j]);
    }
    const float* qp = qn + (size_t)t * DQ + h * NDK + lane16 * 8;
    float4 q0 = *reinterpret_cast<const float4*>(qp);
    float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
    float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    float o = 0.0f;
    #pragma unroll
    for(int j = 0; j < 8; ++j) o = fmaf(s[j], qv[j], o);
    o += __shfl_xor(o, 8);
    o += __shfl_xor(o, 4);
    o += __shfl_xor(o, 2);
    o += __shfl_xor(o, 1);
    if(lane16 == 0) {
      size_t oi = (size_t)t * DO + h * NDV + dv;
      raw_out[oi] = o * zg[oi];
    }
  }
  #pragma unroll
  for(int j = 0; j < 8; ++j) recur_state[sidx + j] = s[j];
}
__global__ void __launch_bounds__(256) prefill_gdp_out_norm_inplace_kernel(
    float* __restrict__ raw, const float* __restrict__ o_norm, int T, float eps) {
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int h = blockIdx.y * 8 + warp;
  int t = blockIdx.x;
  if(h >= NH) return;
  size_t base = (size_t)t * DO + h * NDV;
  float v0 = raw[base + lane];
  float v1 = raw[base + lane + 32];
  float ss = v0 * v0 + v1 * v1;
  for(int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
  float inv = rsqrtf(ss / (float)NDV + eps);
  raw[base + lane] = v0 * inv * o_norm[h * NDV + lane];
  raw[base + lane + 32] = v1 * inv * o_norm[h * NDV + lane + 32];
}
void launch_prefill_dequant_int8_T_f16(torch::Tensor q, torch::Tensor scale,
        torch::Tensor out, int64_t M_, int64_t N_) {
  int M = (int)M_, N = (int)N_;
  dim3 grid((N + 31) / 32, (M + 31) / 32);
  prefill_dequant_int8_T_f16_kernel<<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scale.data_ptr(),
      (uint16_t*)out.data_ptr(), M, N);
}
void launch_prefill_dequant_int6_T_f16(torch::Tensor payload, torch::Tensor scale,
        torch::Tensor out, int64_t M_, int64_t N_) {
  int M = (int)M_, N = (int)N_;
  dim3 grid((N + 31) / 32, (M + 31) / 32);
  prefill_dequant_int6_T_f16_kernel<<<grid, 256, 0, cur_stream()>>>(
      (const uint8_t*)payload.data_ptr(), (const uint16_t*)scale.data_ptr(),
      (uint16_t*)out.data_ptr(), M, N);
}
void launch_prefill_wide_read_batch(torch::Tensor streams, torch::Tensor logit,
        torch::Tensor out, int64_t T_, int64_t N_) {
  int T = (int)T_, N = (int)N_;
  dim3 grid((N + 255) / 256, T);
  prefill_wide_read_batch_kernel<<<grid, 256, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit.data_ptr<float>(), out.data_ptr<float>(), T, N);
}
void launch_prefill_wide_write_batch(torch::Tensor streams, torch::Tensor update,
        torch::Tensor wlogit, torch::Tensor rlogit, int64_t T_, int64_t N_, double max_forget) {
  int T = (int)T_, N = (int)N_;
  dim3 grid((N + 255) / 256, T);
  prefill_wide_write_batch_kernel<<<grid, 256, 0, cur_stream()>>>(
      streams.data_ptr<float>(), update.data_ptr<float>(),
      wlogit.data_ptr<float>(), rlogit.data_ptr<float>(), T, N, (float)max_forget);
}
void launch_prefill_rmsnorm_batch(torch::Tensor x, torch::Tensor w,
        torch::Tensor out, int64_t T_, int64_t N_, double eps) {
  int T = (int)T_, N = (int)N_;
  prefill_rmsnorm_batch_kernel<<<T, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), T, N, (float)eps);
}
void launch_prefill_clamp_relu2_batch(torch::Tensor x, double clamp_scale) {
  size_t total = (size_t)x.numel();
  prefill_clamp_relu2_batch_kernel<<<(unsigned)((total + 255) / 256), 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), total, (float)clamp_scale);
}
void launch_prefill_moe_gather_prewht_f16(torch::Tensor x, torch::Tensor sorted_tok,
        torch::Tensor counts, torch::Tensor offsets, torch::Tensor eids,
        torch::Tensor din, torch::Tensor out, int64_t mc_, int64_t N_, int64_t B_, int64_t blk_) {
  int mc = (int)mc_, N = (int)N_, B = (int)B_, blk = (int)blk_;
  dim3 grid(B * mc, N / blk);
  if(blk == 256) prefill_gather_prewht_f16_kernel<256, 256><<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), sorted_tok.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(), eids.data_ptr<int64_t>(), din.data_ptr<float>(),
      (uint16_t*)out.data_ptr(), mc, N, B);
  else if(blk == 512) prefill_gather_prewht_f16_kernel<512, 256><<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), sorted_tok.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(), eids.data_ptr<int64_t>(), din.data_ptr<float>(),
      (uint16_t*)out.data_ptr(), mc, N, B);
  else TORCH_CHECK(false, "gather_prewht unsupported blk");
}
void launch_prefill_act_prewht_f16(torch::Tensor x, torch::Tensor din, torch::Tensor out,
        int64_t rows_, int64_t N_, int64_t blk_, double clamp_scale) {
  int rows = (int)rows_, N = (int)N_, blk = (int)blk_;
  dim3 grid(rows, N / blk);
  if(blk == 2048) prefill_act_prewht_had2048_kernel<false><<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), (uint16_t*)out.data_ptr(),
      (uint16_t*)out.data_ptr(), rows, N, (float)clamp_scale);
  else if(blk == 256) prefill_act_prewht_f16_kernel<256, 256><<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), (uint16_t*)out.data_ptr(), rows, N, (float)clamp_scale);
  else TORCH_CHECK(false, "act_prewht unsupported blk");
}
void launch_prefill_moe_scatter_add(torch::Tensor D2, torch::Tensor sorted_tok,
        torch::Tensor sorted_w, torch::Tensor counts, torch::Tensor offsets,
        torch::Tensor eids, torch::Tensor z_out, int64_t mc_, int64_t M_, int64_t B_) {
  int mc = (int)mc_, M = (int)M_, B = (int)B_;
  dim3 grid(B * mc, (M + 255) / 256);
  prefill_moe_scatter_add_kernel<<<grid, 256, 0, cur_stream()>>>(
      D2.data_ptr<float>(), sorted_tok.data_ptr<int32_t>(), sorted_w.data_ptr<float>(),
      counts.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), eids.data_ptr<int64_t>(),
      z_out.data_ptr<float>(), mc, M, B);
}
void launch_prefill_dsa_topk(torch::Tensor q_idx, torch::Tensor w_idx,
        torch::Tensor k_idx, torch::Tensor topk_out, int64_t T_, int64_t topk_) {
  int T = (int)T_;
  prefill_dsa_topk_kernel<<<T, 512, 0, cur_stream()>>>(
      q_idx.data_ptr<float>(), w_idx.data_ptr<float>(), k_idx.data_ptr<float>(),
      topk_out.data_ptr<int32_t>(), T, (int)topk_);
}
void launch_prefill_dsa_attn_bf16(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
        torch::Tensor topk_idx, torch::Tensor out, int64_t T_, int64_t topk_) {
  int T = (int)T_;
  prefill_dsa_attn_bf16_kernel<<<T, 512, 0, cur_stream()>>>(
      q.data_ptr<float>(), (const uint16_t*)kc.data_ptr(), (const uint16_t*)vc.data_ptr(),
      topk_idx.data_ptr<int32_t>(), out.data_ptr<float>(), T, (int)topk_);
}
void launch_prefill_split_f16_pair(torch::Tensor x, torch::Tensor out_hi, torch::Tensor out_lo) {
  size_t n = (size_t)x.numel();
  prefill_split_f16_pair_kernel<<<(unsigned)((n + 255) / 256), 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), (uint16_t*)out_hi.data_ptr(), (uint16_t*)out_lo.data_ptr(), n);
}
void launch_prefill_moe_gather_prewht_f16_pair(torch::Tensor x, torch::Tensor sorted_tok,
        torch::Tensor counts, torch::Tensor offsets, torch::Tensor eids,
        torch::Tensor din, torch::Tensor out_hi, torch::Tensor out_lo,
        int64_t mc_, int64_t N_, int64_t B_, int64_t blk_) {
  int mc = (int)mc_, N = (int)N_, B = (int)B_, blk = (int)blk_;
  dim3 grid(B * mc, N / blk);
  if(blk == 256) prefill_gather_prewht_f16_pair_kernel<256, 256><<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), sorted_tok.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(), eids.data_ptr<int64_t>(), din.data_ptr<float>(),
      (uint16_t*)out_hi.data_ptr(), (uint16_t*)out_lo.data_ptr(), mc, N, B);
  else TORCH_CHECK(false, "gather_prewht_pair unsupported blk");
}
void launch_prefill_act_prewht_f16_pair(torch::Tensor x, torch::Tensor din,
        torch::Tensor out_hi, torch::Tensor out_lo,
        int64_t rows_, int64_t N_, int64_t blk_, double clamp_scale) {
  int rows = (int)rows_, N = (int)N_, blk = (int)blk_;
  dim3 grid(rows, N / blk);
  if(blk == 2048) prefill_act_prewht_had2048_kernel<true><<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), (uint16_t*)out_hi.data_ptr(),
      (uint16_t*)out_lo.data_ptr(), rows, N, (float)clamp_scale);
  else TORCH_CHECK(false, "act_prewht_pair unsupported blk");
}
void launch_prefill_moe_gather_prewht_sv_f16(torch::Tensor x, torch::Tensor sorted_tok,
        torch::Tensor counts, torch::Tensor offsets, torch::Tensor eids,
        torch::Tensor din, torch::Tensor sv_all, torch::Tensor out,
        int64_t mc_, int64_t N_, int64_t B_) {
  int mc = (int)mc_, N = (int)N_, B = (int)B_;
  dim3 grid(B * mc, N / 256);
  prefill_moe_gather_prewht_sv_f16_kernel<<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), sorted_tok.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(), eids.data_ptr<int64_t>(), din.data_ptr<float>(),
      sv_all.data_ptr<float>(), (uint16_t*)out.data_ptr(), mc, N, B);
}
void launch_prefill_moe_epi1_h128_clamp(torch::Tensor D, torch::Tensor su_all,
        torch::Tensor dout, torch::Tensor eids, int64_t rows_, int64_t mc_, double clamp_scale) {
  int rows = (int)rows_;
  prefill_moe_epi1_h128_clamp_kernel<<<rows, 256, 0, cur_stream()>>>(
      D.data_ptr<float>(), su_all.data_ptr<float>(), dout.data_ptr<float>(),
      eids.data_ptr<int64_t>(), rows, (int)mc_, (float)clamp_scale);
}
void launch_prefill_moe_epi2_h128(torch::Tensor D, torch::Tensor su_all,
        torch::Tensor dout, torch::Tensor eids, int64_t rows_, int64_t mc_) {
  int rows = (int)rows_;
  prefill_moe_epi2_h128_kernel<<<rows, 256, 0, cur_stream()>>>(
      D.data_ptr<float>(), su_all.data_ptr<float>(), dout.data_ptr<float>(),
      eids.data_ptr<int64_t>(), rows, (int)mc_);
}
void launch_prefill_moe_act_prewht_sv_had2048(torch::Tensor x, torch::Tensor din,
        torch::Tensor sv_all, torch::Tensor eids, torch::Tensor out,
        int64_t rows_, int64_t mc_, int64_t N_) {
  int rows = (int)rows_, N = (int)N_;
  dim3 grid(rows, N / 2048);
  prefill_moe_act_prewht_sv_had2048_kernel<<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), sv_all.data_ptr<float>(),
      eids.data_ptr<int64_t>(), (uint16_t*)out.data_ptr(), rows, (int)mc_, N);
}
void launch_prefill_moe_scatter_store(torch::Tensor D2, torch::Tensor sorted_w,
        torch::Tensor counts, torch::Tensor offsets, torch::Tensor eids,
        torch::Tensor y_assigned, int64_t mc_, int64_t M_, int64_t B_) {
  int mc = (int)mc_, M = (int)M_, B = (int)B_;
  dim3 grid(B * mc, (M + 255) / 256);
  prefill_moe_scatter_store_kernel<<<grid, 256, 0, cur_stream()>>>(
      D2.data_ptr<float>(), sorted_w.data_ptr<float>(), counts.data_ptr<int32_t>(),
      offsets.data_ptr<int32_t>(), eids.data_ptr<int64_t>(), y_assigned.data_ptr<float>(),
      mc, M, B);
}
void launch_prefill_moe_reduce10(torch::Tensor y_assigned, torch::Tensor inv_order,
        torch::Tensor z_out, int64_t T_, int64_t M_, int64_t ktop_) {
  int T = (int)T_, M = (int)M_;
  dim3 grid(T, (M + 255) / 256);
  prefill_moe_reduce10_kernel<<<grid, 256, 0, cur_stream()>>>(
      y_assigned.data_ptr<float>(), inv_order.data_ptr<int32_t>(),
      z_out.data_ptr<float>(), T, M, (int)ktop_);
}
void launch_prefill_gdp_conv_silu_out(torch::Tensor x, torch::Tensor w_conv,
        torch::Tensor conv_state, torch::Tensor out, int64_t woff, int64_t C_, int64_t T_) {
  int C = (int)C_, T = (int)T_;
  dim3 grid((C + 255) / 256, T);
  prefill_gdp_conv_silu_out_kernel<<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      out.data_ptr<float>(), (int)woff, C, T);
}
void launch_prefill_gdp_conv_silu_inplace(torch::Tensor x, torch::Tensor w_conv,
        torch::Tensor conv_state, int64_t woff, int64_t C_, int64_t T_) {
  int C = (int)C_, T = (int)T_;
  prefill_gdp_conv_silu_inplace_kernel<<<(C + 255) / 256, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), w_conv.data_ptr<float>(), conv_state.data_ptr<float>(),
      (int)woff, C, T);
}
void launch_prefill_gdp_prep_qk_inplace(torch::Tensor qt, torch::Tensor kt, int64_t T_) {
  dim3 grid((int)T_, NH);
  prefill_gdp_prep_qk_inplace_kernel<<<grid, 128, 0, cur_stream()>>>(
      qt.data_ptr<float>(), kt.data_ptr<float>(), (int)T_);
}
void launch_prefill_gdp_decay_inplace(torch::Tensor a, torch::Tensor A_log,
        torch::Tensor dt_bias, int64_t T_, double decay_lb) {
  int total = (int)T_ * NH;
  prefill_gdp_decay_inplace_kernel<<<(total + 255) / 256, 256, 0, cur_stream()>>>(
      a.data_ptr<float>(), A_log.data_ptr<float>(), dt_bias.data_ptr<float>(), (int)T_, (float)decay_lb);
}
void launch_prefill_gdp_beta_silu_inplace(torch::Tensor b, torch::Tensor z, int64_t T_) {
  int total = (int)T_ * (NH * NP + DO);
  prefill_gdp_beta_silu_inplace_kernel<<<(total + 255) / 256, 256, 0, cur_stream()>>>(
      b.data_ptr<float>(), z.data_ptr<float>(), (int)T_, DO);
}
void launch_prefill_gdp_scan_fast(torch::Tensor qn, torch::Tensor kn, torch::Tensor vt,
        torch::Tensor decay, torch::Tensor beta, torch::Tensor zg,
        torch::Tensor recur_state, torch::Tensor raw_out, int64_t T_) {
  dim3 grid(8, NH);
  prefill_gdp_scan_fast_kernel<<<grid, 128, 0, cur_stream()>>>(
      qn.data_ptr<float>(), kn.data_ptr<float>(), vt.data_ptr<float>(),
      decay.data_ptr<float>(), beta.data_ptr<float>(), zg.data_ptr<float>(),
      recur_state.data_ptr<float>(), raw_out.data_ptr<float>(), (int)T_);
}
void launch_prefill_gdp_out_norm_inplace(torch::Tensor raw, torch::Tensor o_norm,
        int64_t T_, double eps) {
  dim3 grid((int)T_, 3);
  prefill_gdp_out_norm_inplace_kernel<<<grid, 256, 0, cur_stream()>>>(
      raw.data_ptr<float>(), o_norm.data_ptr<float>(), (int)T_, (float)eps);
}

// ===========================================================================
// exp157: Batched MR linear GEMV kernels (target verify and drafter)
// ===========================================================================
template<int MR>
__global__ void __launch_bounds__(256) int8_gemv_v2_mr_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  const int8_t* qr = q + (size_t)row * N;
  float sc = h2f(scales[row]);
  float a[MR][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) { a[mr][0]=0.f; a[mr][1]=0.f; a[mr][2]=0.f; a[mr][3]=0.f; }
  for (int off = lane * 16; off < N; off += 512) {
    uint4 v = *reinterpret_cast<const uint4*>(qr + off);
    uint32_t ws[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      uint32_t wv = ws[k];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = k * 4 + i;
        float qi = (float)(int8_t)((wv >> (8 * i)) & 0xffu);
        float w = bf16_round_f(qi * sc);
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          const float* xp = x + (size_t)mr * N + off;
          a[mr][idx & 3] = fmaf(w, xp[idx], a[mr][idx & 3]);
        }
      }
    }
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float acc = (a[mr][0] + a[mr][1]) + (a[mr][2] + a[mr][3]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0) y[(size_t)mr * M + row] = acc;
  }
}

// exp158: register-tiled R=2 output-row int8 MR GEMV.  Each warp computes
// two rows and shares every x float4 load between both rows, halving L1 x
// traffic vs the R=1 kernel while preserving the exact per-bin FMA order.
template<int MR>
__global__ void __launch_bounds__(256) int8_gemv_v2_mr_r2_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row0 = blockIdx.x * 16 + warp * 2;
  if (row0 >= M) return;
  bool act1 = (row0 + 1) < M;
  const int8_t* qr0 = q + (size_t)row0 * N;
  const int8_t* qr1 = q + (size_t)(act1 ? (row0 + 1) : row0) * N;
  float sc0 = h2f(scales[row0]);
  float sc1 = act1 ? h2f(scales[row0 + 1]) : 0.f;
  float a0[MR][4], a1[MR][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    a0[mr][0]=0.f; a0[mr][1]=0.f; a0[mr][2]=0.f; a0[mr][3]=0.f;
    a1[mr][0]=0.f; a1[mr][1]=0.f; a1[mr][2]=0.f; a1[mr][3]=0.f;
  }
  for (int off = lane * 16; off < N; off += 512) {
    uint4 v0 = *reinterpret_cast<const uint4*>(qr0 + off);
    uint4 v1 = *reinterpret_cast<const uint4*>(qr1 + off);
    uint32_t ws0[4] = {v0.x, v0.y, v0.z, v0.w};
    uint32_t ws1[4] = {v1.x, v1.y, v1.z, v1.w};
    float wf0[16], wf1[16];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      uint32_t wv0 = ws0[k], wv1 = ws1[k];
      #pragma unroll
      for (int i = 0; i < 4; i++) {
        int idx = k * 4 + i;
        wf0[idx] = bf16_round_f((float)(int8_t)((wv0 >> (8 * i)) & 0xffu) * sc0);
        wf1[idx] = bf16_round_f((float)(int8_t)((wv1 >> (8 * i)) & 0xffu) * sc1);
      }
    }
    #pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      const float* xp = x + (size_t)mr * N + off;
      float4 x0 = *reinterpret_cast<const float4*>(xp);
      float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
      float4 x2 = *reinterpret_cast<const float4*>(xp + 8);
      float4 x3 = *reinterpret_cast<const float4*>(xp + 12);
      a0[mr][0] = fmaf(wf0[0], x0.x, a0[mr][0]); a0[mr][1] = fmaf(wf0[1], x0.y, a0[mr][1]);
      a0[mr][2] = fmaf(wf0[2], x0.z, a0[mr][2]); a0[mr][3] = fmaf(wf0[3], x0.w, a0[mr][3]);
      a0[mr][0] = fmaf(wf0[4], x1.x, a0[mr][0]); a0[mr][1] = fmaf(wf0[5], x1.y, a0[mr][1]);
      a0[mr][2] = fmaf(wf0[6], x1.z, a0[mr][2]); a0[mr][3] = fmaf(wf0[7], x1.w, a0[mr][3]);
      a0[mr][0] = fmaf(wf0[8], x2.x, a0[mr][0]); a0[mr][1] = fmaf(wf0[9], x2.y, a0[mr][1]);
      a0[mr][2] = fmaf(wf0[10], x2.z, a0[mr][2]); a0[mr][3] = fmaf(wf0[11], x2.w, a0[mr][3]);
      a0[mr][0] = fmaf(wf0[12], x3.x, a0[mr][0]); a0[mr][1] = fmaf(wf0[13], x3.y, a0[mr][1]);
      a0[mr][2] = fmaf(wf0[14], x3.z, a0[mr][2]); a0[mr][3] = fmaf(wf0[15], x3.w, a0[mr][3]);
      a1[mr][0] = fmaf(wf1[0], x0.x, a1[mr][0]); a1[mr][1] = fmaf(wf1[1], x0.y, a1[mr][1]);
      a1[mr][2] = fmaf(wf1[2], x0.z, a1[mr][2]); a1[mr][3] = fmaf(wf1[3], x0.w, a1[mr][3]);
      a1[mr][0] = fmaf(wf1[4], x1.x, a1[mr][0]); a1[mr][1] = fmaf(wf1[5], x1.y, a1[mr][1]);
      a1[mr][2] = fmaf(wf1[6], x1.z, a1[mr][2]); a1[mr][3] = fmaf(wf1[7], x1.w, a1[mr][3]);
      a1[mr][0] = fmaf(wf1[8], x2.x, a1[mr][0]); a1[mr][1] = fmaf(wf1[9], x2.y, a1[mr][1]);
      a1[mr][2] = fmaf(wf1[10], x2.z, a1[mr][2]); a1[mr][3] = fmaf(wf1[11], x2.w, a1[mr][3]);
      a1[mr][0] = fmaf(wf1[12], x3.x, a1[mr][0]); a1[mr][1] = fmaf(wf1[13], x3.y, a1[mr][1]);
      a1[mr][2] = fmaf(wf1[14], x3.z, a1[mr][2]); a1[mr][3] = fmaf(wf1[15], x3.w, a1[mr][3]);
    }
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float c0 = (a0[mr][0] + a0[mr][1]) + (a0[mr][2] + a0[mr][3]);
    float c1 = (a1[mr][0] + a1[mr][1]) + (a1[mr][2] + a1[mr][3]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      c0 += __shfl_xor(c0, off);
      c1 += __shfl_xor(c1, off);
    }
    if (lane == 0) {
      y[(size_t)mr * M + row0] = c0;
      if (act1) y[(size_t)mr * M + row0 + 1] = c1;
    }
  }
}

// exp158: R=2 row GEMV with block-shared x staging in LDS.  Same bit-exact
// per-bin FMA order as int8_gemv_v2_mr_r2_kernel; each of the 8 warps still
// computes two rows, while the 16 rows of a block share one coalesced load of
// each 512-column x tile instead of re-reading it in every warp.
template<int MR>
__global__ void __launch_bounds__(256) int8_gemv_v2_mr_r2s_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ float sx[MR][32 * 17];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = blockIdx.x * 16 + warp * 2;
  bool act0 = row0 < M;
  bool act1 = (row0 + 1) < M;
  int rr0 = act0 ? row0 : 0;
  int rr1 = act1 ? (row0 + 1) : 0;
  const int8_t* qr0 = q + (size_t)rr0 * N;
  const int8_t* qr1 = q + (size_t)rr1 * N;
  float sc0 = act0 ? h2f(scales[rr0]) : 0.f;
  float sc1 = act1 ? h2f(scales[rr1]) : 0.f;
  float a0[MR][4], a1[MR][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    a0[mr][0]=0.f; a0[mr][1]=0.f; a0[mr][2]=0.f; a0[mr][3]=0.f;
    a1[mr][0]=0.f; a1[mr][1]=0.f; a1[mr][2]=0.f; a1[mr][3]=0.f;
  }
  for (int k0 = 0; k0 < N; k0 += 512) {
    int valid = N - k0; if (valid > 512) valid = 512;
    for (int idx = tid; idx < MR * 128; idx += 256) {
      int mr = idx >> 7, ch = idx & 127;
      int col = ch * 4;
      float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col < valid) {
        xv = *reinterpret_cast<const float4*>(x + (size_t)mr * N + k0 + col);
      }
      int blk = ch >> 2, off = (ch & 3) * 4;
      float* sp = &sx[mr][blk * 17 + off];
      sp[0] = xv.x; sp[1] = xv.y; sp[2] = xv.z; sp[3] = xv.w;
    }
    __syncthreads();
    int off = k0 + lane * 16;
    if ((act0 || act1) && off < N) {
      uint4 v0 = *reinterpret_cast<const uint4*>(qr0 + off);
      uint4 v1 = *reinterpret_cast<const uint4*>(qr1 + off);
      // Low-live-range form: rotate the 128-bit weight words through a small
      // non-unrolled loop over the four 4-weight groups; accumulators stay in
      // VGPRs (same per-accumulator FMA order, ~40 fewer VGPRs -> 2 blocks/CU).
      #pragma unroll 1
      for (int k = 0; k < 4; k++) {
        uint32_t wv0 = v0.x, wv1 = v1.x;
        v0.x = v0.y; v0.y = v0.z; v0.z = v0.w;
        v1.x = v1.y; v1.y = v1.z; v1.z = v1.w;
        float w0[4], w1[4];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          w0[i] = bf16_round_f((float)(int8_t)((wv0 >> (8 * i)) & 0xffu) * sc0);
          w1[i] = bf16_round_f((float)(int8_t)((wv1 >> (8 * i)) & 0xffu) * sc1);
        }
        #pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          const float* xp = &sx[mr][lane * 17 + k * 4];
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            float xj = xp[i];
            a0[mr][i] = fmaf(w0[i], xj, a0[mr][i]);
            a1[mr][i] = fmaf(w1[i], xj, a1[mr][i]);
          }
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float c0 = (a0[mr][0] + a0[mr][1]) + (a0[mr][2] + a0[mr][3]);
    float c1 = (a1[mr][0] + a1[mr][1]) + (a1[mr][2] + a1[mr][3]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      c0 += __shfl_xor(c0, o);
      c1 += __shfl_xor(c1, o);
    }
    if (lane == 0) {
      if (act0) y[(size_t)mr * M + row0] = c0;
      if (act1) y[(size_t)mr * M + row0 + 1] = c1;
    }
  }
}
// exp158: R=2 row GEMV with block-shared x staging in LDS.  Same bit-exact
// per-bin FMA order as int8_gemv_v2_mr_r2_kernel; each of the 8 warps still
// computes two rows, while the 16 rows of a block share one coalesced load of
// each 512-column x tile instead of re-reading it in every warp.
template<int MR>
__global__ void __launch_bounds__(512) int8_gemv_v2_mr_r2s512_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ float sx[MR][32 * 17];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = blockIdx.x * 32 + warp * 2;
  bool act0 = row0 < M;
  bool act1 = (row0 + 1) < M;
  int rr0 = act0 ? row0 : 0;
  int rr1 = act1 ? (row0 + 1) : 0;
  const int8_t* qr0 = q + (size_t)rr0 * N;
  const int8_t* qr1 = q + (size_t)rr1 * N;
  float sc0 = act0 ? h2f(scales[rr0]) : 0.f;
  float sc1 = act1 ? h2f(scales[rr1]) : 0.f;
  float a0[MR][4], a1[MR][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    a0[mr][0]=0.f; a0[mr][1]=0.f; a0[mr][2]=0.f; a0[mr][3]=0.f;
    a1[mr][0]=0.f; a1[mr][1]=0.f; a1[mr][2]=0.f; a1[mr][3]=0.f;
  }
  for (int k0 = 0; k0 < N; k0 += 512) {
    int valid = N - k0; if (valid > 512) valid = 512;
    for (int idx = tid; idx < MR * 128; idx += 512) {
      int mr = idx >> 7, ch = idx & 127;
      int col = ch * 4;
      float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (col < valid) {
        xv = *reinterpret_cast<const float4*>(x + (size_t)mr * N + k0 + col);
      }
      int blk = ch >> 2, off = (ch & 3) * 4;
      float* sp = &sx[mr][blk * 17 + off];
      sp[0] = xv.x; sp[1] = xv.y; sp[2] = xv.z; sp[3] = xv.w;
    }
    __syncthreads();
    int off = k0 + lane * 16;
    if ((act0 || act1) && off < N) {
      uint4 v0 = *reinterpret_cast<const uint4*>(qr0 + off);
      uint4 v1 = *reinterpret_cast<const uint4*>(qr1 + off);
      uint32_t ws0[4] = {v0.x, v0.y, v0.z, v0.w};
      uint32_t ws1[4] = {v1.x, v1.y, v1.z, v1.w};
      float wf0[16], wf1[16];
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        uint32_t wv0 = ws0[k], wv1 = ws1[k];
        #pragma unroll
        for (int i = 0; i < 4; i++) {
          int j = k * 4 + i;
          wf0[j] = bf16_round_f((float)(int8_t)((wv0 >> (8 * i)) & 0xffu) * sc0);
          wf1[j] = bf16_round_f((float)(int8_t)((wv1 >> (8 * i)) & 0xffu) * sc1);
        }
      }
      #pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        const float* xp = &sx[mr][lane * 17];
        #pragma unroll
        for (int j = 0; j < 16; j++) {
          float xj = xp[j];
          a0[mr][j & 3] = fmaf(wf0[j], xj, a0[mr][j & 3]);
          a1[mr][j & 3] = fmaf(wf1[j], xj, a1[mr][j & 3]);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float c0 = (a0[mr][0] + a0[mr][1]) + (a0[mr][2] + a0[mr][3]);
    float c1 = (a1[mr][0] + a1[mr][1]) + (a1[mr][2] + a1[mr][3]);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      c0 += __shfl_xor(c0, o);
      c1 += __shfl_xor(c1, o);
    }
    if (lane == 0) {
      if (act0) y[(size_t)mr * M + row0] = c0;
      if (act1) y[(size_t)mr * M + row0 + 1] = c1;
    }
  }
}

template<int MR>
__global__ void __launch_bounds__(256) int6_gemv_mr_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  int rb = (N >> 3) * 6;
  const uint8_t* pr = payload + (size_t)row * rb;
  float sc = h2f(scales[row]);
  __shared__ uint16_t tab[8][64];
  #pragma unroll
  for (int j = 0; j < 2; ++j) {
    int raw = lane + j * 32;
    int qv = (raw >= 32) ? (raw - 64) : raw;
    uint32_t bits = __float_as_uint(bf16_round_f((float)qv * sc));
    tab[warp][raw] = (uint16_t)(bits >> 16);
  }
  __syncwarp();
  float acc[MR];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  int ngrp = N >> 3;
  for (int g = lane; g < ngrp; g += 32) {
    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr + g * 6);
    uint64_t v = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
    int off = g * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t raw = (uint32_t)((v >> (i * 6)) & 63u);
      uint32_t bits = (uint32_t)tab[warp][raw] << 16;
      float w = __uint_as_float(bits);
      #pragma unroll
      for (int mr = 0; mr < MR; mr++)
        acc[mr] = fmaf(w, x[(size_t)mr * N + off + i], acc[mr]);
    }
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0) y[(size_t)mr * M + row] = a;
  }
}

template<int MR>
__global__ void __launch_bounds__(256) int8_gemv_f32s_mr_kernel(
    const int8_t* __restrict__ q, const float* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= M) return;
  float sf = scales[row];
  const int8_t* wr = q + (size_t)row * N;
  float acc[MR];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  for (int j = lane * 8; j < N; j += 256) {
    uint2 qv = *reinterpret_cast<const uint2*>(wr + j);
    uint32_t u[2] = {qv.x, qv.y};
    #pragma unroll
    for (int t2 = 0; t2 < 2; t2++) {
      uint32_t pp = u[t2];
      float w0 = (float)(int8_t)(pp & 0xFFu) * sf;
      float w1 = (float)(int8_t)((pp >> 8) & 0xFFu) * sf;
      float w2 = (float)(int8_t)((pp >> 16) & 0xFFu) * sf;
      float w3 = (float)(int8_t)((pp >> 24) & 0xFFu) * sf;
      int off = j + 4 * t2;
      #pragma unroll
      for (int mr = 0; mr < MR; mr++) {
        const float* xr = x + (size_t)mr * N + off;
        float a = acc[mr];
        a = fmaf(w0, xr[0], a);
        a = fmaf(w1, xr[1], a);
        a = fmaf(w2, xr[2], a);
        a = fmaf(w3, xr[3], a);
        acc[mr] = a;
      }
    }
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0) y[(size_t)mr * M + row] = a;
  }
}

#define GI8MR(MR_) if (mr == MR_) return gi8mr<MR_>(q, scales, x, y, M, N);
template<int MR>
void gi8mr(torch::Tensor q, torch::Tensor scales, torch::Tensor x, torch::Tensor y,
           int M, int N) {
  int grid = (M + 7) / 8;
  int8_gemv_v2_mr_kernel<MR><<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int8_gemv_v2_mr(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_;
  GI8MR(2) GI8MR(4) GI8MR(8) GI8MR(16)
  TORCH_CHECK(false, "int8_gemv_v2_mr unsupported MR");
}
#undef GI8MR
#define GI6MR(MR_) if (mr == MR_) return gi6mr<MR_>(payload, scales, x, y, M, N);
template<int MR>
void gi6mr(torch::Tensor payload, torch::Tensor scales, torch::Tensor x, torch::Tensor y,
           int M, int N) {
  int grid = (M + 7) / 8;
  int6_gemv_mr_kernel<MR><<<grid, 256, 0, cur_stream()>>>(
      (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
#define GI8MRR2(MR_) if (mr == MR_) { int grid=((int)M_+15)/16; int8_gemv_v2_mr_r2_kernel<MR_><<<grid,256,0,cur_stream()>>>((const int8_t*)q.data_ptr(),(const uint16_t*)scales.data_ptr(),x.data_ptr<float>(),y.data_ptr<float>(),(int)M_,(int)N_); return; }
void launch_int8_gemv_v2_mr_r2(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int mr=(int)mr_;
  GI8MRR2(2) GI8MRR2(4) GI8MRR2(8) GI8MRR2(16)
  TORCH_CHECK(false, "int8_gemv_v2_mr_r2 unsupported MR");
}
#undef GI8MRR2
#define GI8MRR2S(MR_) if (mr == MR_) { int grid=((int)M_+15)/16; int8_gemv_v2_mr_r2s_kernel<MR_><<<grid,256,0,cur_stream()>>>((const int8_t*)q.data_ptr(),(const uint16_t*)scales.data_ptr(),x.data_ptr<float>(),y.data_ptr<float>(),(int)M_,(int)N_); return; }
void launch_int8_gemv_v2_mr_r2s(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int mr=(int)mr_;
  GI8MRR2S(2) GI8MRR2S(4) GI8MRR2S(8) GI8MRR2S(16)
  TORCH_CHECK(false, "int8_gemv_v2_mr_r2s unsupported MR");
}
#undef GI8MRR2S
#define GI8MRR2S512(MR_) if (mr == MR_) { int grid=((int)M_+31)/32; int8_gemv_v2_mr_r2s512_kernel<MR_><<<grid,512,0,cur_stream()>>>((const int8_t*)q.data_ptr(),(const uint16_t*)scales.data_ptr(),x.data_ptr<float>(),y.data_ptr<float>(),(int)M_,(int)N_); return; }
void launch_int8_gemv_v2_mr_r2s512(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int mr=(int)mr_;
  GI8MRR2S512(8)
  TORCH_CHECK(false, "int8_gemv_v2_mr_r2s512 unsupported MR");
}
#undef GI8MRR2S512
void launch_int6_gemv_mr(torch::Tensor payload, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_;
  GI6MR(2) GI6MR(4) GI6MR(8) GI6MR(16)
  TORCH_CHECK(false, "int6_gemv_mr unsupported MR");
}
#undef GI6MR
#define GI8F(MR_) if (mr == MR_) return gi8f<MR_>(q, scales, x, y, M, N);
template<int MR>
void gi8f(torch::Tensor q, torch::Tensor scales, torch::Tensor x, torch::Tensor y,
          int M, int N) {
  int grid = (M + 7) / 8;
  int8_gemv_f32s_mr_kernel<MR><<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), scales.data_ptr<float>(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int8_gemv_f32s_mr(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_;
  GI8F(8) GI8F(16)
  TORCH_CHECK(false, "int8_gemv_f32s_mr unsupported MR");
}
#undef GI8F


__global__ void __launch_bounds__(1024) moe_reduce_rmsnorm_multi_kernel(
    const int64_t* __restrict__ desc, int ntok, int nexp, int M,
    const float* __restrict__ weights, const float* __restrict__ normw,
    float* __restrict__ out, float eps) {
  __shared__ float buf[1024];
  __shared__ float red[32];
  int tok = blockIdx.x, tid = threadIdx.x;
  if (tok >= ntok) return;
  int lane = tid & 31, warp = tid >> 5;
  float ss = 0.0f;
  for (int row = tid; row < M; row += 1024) {
    float acc = 0.0f;
    for (int e = 0; e < nexp; ++e) {
      const int64_t* d = desc + (size_t)(tok * nexp + e) * NEMO_DESC_STRIDE;
      const float* y = desc_f(d, 14);
      acc += weights[(size_t)tok * nexp + e] * y[row];
    }
    buf[row] = acc;
    ss += acc * acc;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)M + eps);
  for (int row = tid; row < M; row += 1024)
    out[(size_t)tok * M + row] = buf[row] * inv * normw[row];
}
void launch_moe_reduce_rmsnorm_multi(torch::Tensor desc, int64_t ntok, int64_t nexp,
        int64_t M_, torch::Tensor weights, torch::Tensor normw, torch::Tensor out, double eps) {
  moe_reduce_rmsnorm_multi_kernel<<<(int)ntok, 1024, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)ntok, (int)nexp, (int)M_,
      weights.data_ptr<float>(), normw.data_ptr<float>(), out.data_ptr<float>(), (float)eps);
}

// exp157 batch-wide-read/write + RMSNorm kernels; per-row arithmetic mirrors decode kernels.
__global__ void __launch_bounds__(1024) ver_wide_read_rmsnorm_batch_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    const float* __restrict__ weight, float* __restrict__ out, int N, float eps) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* sr = streams + (size_t)row * 3 * N;
  float* orow = out + (size_t)row * N;
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float v = a0 * sr[i] + a1 * sr[N + i] + a2 * sr[2 * N + i];
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) orow[i] = buf[i] * inv * weight[i];
}
__global__ void __launch_bounds__(1024) ver_wide_read_rmsnorm_pw_batch_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    const float* __restrict__ weight, float* __restrict__ out,
    const float* __restrict__ signs, float* __restrict__ pw,
    int N, float eps, int blk) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* sr = streams + (size_t)row * 3 * N;
  float* orow = out + (size_t)row * N;
  float* prow = pw + (size_t)row * N;
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float v = a0 * sr[i] + a1 * sr[N + i] + a2 * sr[2 * N + i];
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    float xv = buf[i] * inv * weight[i];
    orow[i] = xv;
    buf[i] = xv * signs[i];
  }
  __syncthreads();
  if (blk == 512) hadamard_store_parallel<512>(buf, prow, N, tid, 1024);
  else hadamard_store_parallel<2048>(buf, prow, N, tid, 1024);
}
__global__ void __launch_bounds__(1024) ver_wide_read_rmsnorm2_pw_batch_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ logit1, const float* __restrict__ weight1,
    const float* __restrict__ logit2, const float* __restrict__ weight2,
    float* __restrict__ out1, float* __restrict__ out2,
    const float* __restrict__ signs, float* __restrict__ pw1, float* __restrict__ pw2,
    int N, float eps, int blk) {
  __shared__ float buf1[3072];
  __shared__ float buf2[3072];
  __shared__ float red1[32];
  __shared__ float red2[32];
  int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float* sr = streams + (size_t)row * 3 * N;
  float* o1 = out1 + (size_t)row * N;
  float* o2 = out2 + (size_t)row * N;
  float* p1 = pw1 + (size_t)row * N;
  float* p2 = pw2 + (size_t)row * N;
  float a0 = sigmoid_f(logit1[0]), a1 = sigmoid_f(logit1[1]), a2 = sigmoid_f(logit1[2]);
  float b0 = sigmoid_f(logit2[0]), b1 = sigmoid_f(logit2[1]), b2 = sigmoid_f(logit2[2]);
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float x0 = sr[i], x1 = sr[N + i], x2 = sr[2 * N + i];
    float v1 = a0 * x0 + a1 * x1 + a2 * x2;
    float v2 = b0 * x0 + b1 * x1 + b2 * x2;
    buf1[i] = v1; buf2[i] = v2; s1 += v1 * v1; s2 += v2 * v2;
  }
  s1 = warp_sum32(s1); s2 = warp_sum32(s2);
  if (lane == 0) { red1[warp] = s1; red2[warp] = s2; }
  __syncthreads();
  if (warp == 0) {
    float v1 = (lane < 32) ? red1[lane] : 0.0f;
    float v2 = (lane < 32) ? red2[lane] : 0.0f;
    v1 = warp_sum32(v1); v2 = warp_sum32(v2);
    if (lane == 0) { red1[0] = v1; red2[0] = v2; }
  }
  __syncthreads();
  float inv1 = rsqrtf(red1[0] / (float)N + eps);
  float inv2 = rsqrtf(red2[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    float xv1 = buf1[i] * inv1 * weight1[i];
    float xv2 = buf2[i] * inv2 * weight2[i];
    o1[i] = xv1; o2[i] = xv2;
    buf1[i] = xv1 * signs[i];
    buf2[i] = xv2 * signs[i];
  }
  __syncthreads();
  if (blk == 512) {
    hadamard_store_parallel<512>(buf1, p1, N, tid, 1024);
    hadamard_store_parallel<512>(buf2, p2, N, tid, 1024);
  } else {
    hadamard_store_parallel<2048>(buf1, p1, N, tid, 1024);
    hadamard_store_parallel<2048>(buf2, p2, N, tid, 1024);
  }
}
__global__ void __launch_bounds__(1024) ver_wide_write_read_norm_pw_batch_kernel(
    float* __restrict__ streams, const float* __restrict__ update,
    const float* __restrict__ wlogit, const float* __restrict__ rlogit,
    const float* __restrict__ flogit, const float* __restrict__ weight,
    float* __restrict__ out_norm, const float* __restrict__ signs, float* __restrict__ pw,
    int N, float max_forget, float eps, int blk) {
  __shared__ float buf[4096];
  __shared__ float red[32];
  int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* sr = streams + (size_t)row * 3 * N;
  const float* ur = update + (size_t)row * N;
  float* onorm = out_norm + (size_t)row * N;
  float* prow = pw + (size_t)row * N;
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  float a0 = sigmoid_f(flogit[0]), a1 = sigmoid_f(flogit[1]), a2 = sigmoid_f(flogit[2]);
  float ss = 0.0f;
  for (int i = tid; i < N; i += 1024) {
    float u = ur[i];
    float s0 = g0 * sr[i] + w0 * u;
    float s1 = g1 * sr[N + i] + w1 * u;
    float s2 = g2 * sr[2 * N + i] + w2 * u;
    sr[i] = s0; sr[N + i] = s1; sr[2 * N + i] = s2;
    float v = a0 * s0 + a1 * s1 + a2 * s2;
    buf[i] = v; ss += v * v;
  }
  ss = warp_sum32(ss);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 32) ? red[lane] : 0.0f;
    v = warp_sum32(v);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 1024) {
    float xv = buf[i] * inv * weight[i];
    onorm[i] = xv;
    buf[i] = xv * signs[i];
  }
  __syncthreads();
  if (blk == 512) hadamard_store_parallel<512>(buf, prow, N, tid, 1024);
  else hadamard_store_parallel<2048>(buf, prow, N, tid, 1024);
}
void launch_ver_wide_read_rmsnorm(torch::Tensor streams, torch::Tensor logit,
        torch::Tensor weight, torch::Tensor out, int64_t M_, int64_t N_, double eps) {
  int M=(int)M_, N=(int)N_;
  ver_wide_read_rmsnorm_batch_kernel<<<M, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit.data_ptr<float>(), weight.data_ptr<float>(),
      out.data_ptr<float>(), N, (float)eps);
}
void launch_ver_wide_read_rmsnorm_pw(torch::Tensor streams, torch::Tensor logit,
        torch::Tensor weight, torch::Tensor out, torch::Tensor signs, torch::Tensor pw,
        int64_t M_, int64_t N_, double eps, int64_t blk_) {
  int M=(int)M_, N=(int)N_, blk=(int)blk_;
  ver_wide_read_rmsnorm_pw_batch_kernel<<<M, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit.data_ptr<float>(), weight.data_ptr<float>(),
      out.data_ptr<float>(), signs.data_ptr<float>(), pw.data_ptr<float>(), N, (float)eps, blk);
}
void launch_ver_wide_read_rmsnorm2_pw(torch::Tensor streams,
        torch::Tensor logit1, torch::Tensor weight1, torch::Tensor logit2, torch::Tensor weight2,
        torch::Tensor out1, torch::Tensor out2, torch::Tensor signs,
        torch::Tensor pw1, torch::Tensor pw2, int64_t M_, int64_t N_, double eps, int64_t blk_) {
  int M=(int)M_, N=(int)N_, blk=(int)blk_;
  ver_wide_read_rmsnorm2_pw_batch_kernel<<<M, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit1.data_ptr<float>(), weight1.data_ptr<float>(),
      logit2.data_ptr<float>(), weight2.data_ptr<float>(), out1.data_ptr<float>(),
      out2.data_ptr<float>(), signs.data_ptr<float>(), pw1.data_ptr<float>(),
      pw2.data_ptr<float>(), N, (float)eps, blk);
}
void launch_ver_wide_write_read_norm_pw(torch::Tensor streams, torch::Tensor update,
        torch::Tensor wlogit, torch::Tensor rlogit, torch::Tensor flogit,
        torch::Tensor weight, torch::Tensor out_norm, torch::Tensor signs, torch::Tensor pw,
        int64_t M_, int64_t N_, double max_forget, double eps, int64_t blk_) {
  int M=(int)M_, N=(int)N_, blk=(int)blk_;
  ver_wide_write_read_norm_pw_batch_kernel<<<M, 1024, 0, cur_stream()>>>(
      streams.data_ptr<float>(), update.data_ptr<float>(), wlogit.data_ptr<float>(),
      rlogit.data_ptr<float>(), flogit.data_ptr<float>(), weight.data_ptr<float>(),
      out_norm.data_ptr<float>(), signs.data_ptr<float>(), pw.data_ptr<float>(),
      N, (float)max_forget, (float)eps, blk);
}

// exp157 fast verify helpers: bit-identical MR gate GEMV, batch router, GPU desc gather.
template<int MR>
__global__ void __launch_bounds__(256) raw_gemv_mr_kernel(const float* __restrict__ x,
    const float* __restrict__ W, float* __restrict__ y, int K, int N) {
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int row = blockIdx.x * 8 + warp;
  if (row >= K) return;
  const float* wr = W + (size_t)row * N;
  float acc[MR];
  #pragma unroll
  for (int m = 0; m < MR; m++) acc[m] = 0.f;
  for (int i = lane * 4; i < N; i += 128) {
    float4 w = *reinterpret_cast<const float4*>(wr + i);
    #pragma unroll
    for (int m = 0; m < MR; m++) {
      const float* xr = x + (size_t)m * N + i;
      acc[m] = fmaf(w.x, xr[0], acc[m]);
      acc[m] = fmaf(w.y, xr[1], acc[m]);
      acc[m] = fmaf(w.z, xr[2], acc[m]);
      acc[m] = fmaf(w.w, xr[3], acc[m]);
    }
  }
  #pragma unroll
  for (int m = 0; m < MR; m++) {
    float a = acc[m];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0) y[(size_t)m * K + row] = a;
  }
}
void launch_raw_gemv_mr(torch::Tensor x, torch::Tensor W, torch::Tensor y,
                        int64_t K_, int64_t N_, int64_t mr_) {
  int K=(int)K_, N=(int)N_, mr=(int)mr_; int grid=((int)K+7)/8;
  if (mr==2) raw_gemv_mr_kernel<2><<<grid,256,0,cur_stream()>>>(x.data_ptr<float>(),W.data_ptr<float>(),y.data_ptr<float>(),K,N);
  else if (mr==4) raw_gemv_mr_kernel<4><<<grid,256,0,cur_stream()>>>(x.data_ptr<float>(),W.data_ptr<float>(),y.data_ptr<float>(),K,N);
  else if (mr==8) raw_gemv_mr_kernel<8><<<grid,256,0,cur_stream()>>>(x.data_ptr<float>(),W.data_ptr<float>(),y.data_ptr<float>(),K,N);
  else TORCH_CHECK(false,"raw_gemv_mr unsupported MR");
}
__global__ void __launch_bounds__(256) router_topk10_m_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int64_t* __restrict__ idx_out, float* __restrict__ w_out, float scale) {
  __shared__ float raw[512];
  __shared__ float sel[512];
  __shared__ float rv[8];
  __shared__ int ri[8];
  __shared__ int top[10];
  int tok = blockIdx.x;
  const float* lg = logits + (size_t)tok * 512;
  int64_t* io = idx_out + (size_t)tok * 10;
  float* wo = w_out + (size_t)tok * 10;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < 512; i += 256) {
    float s = 1.0f / (1.0f + expf(-lg[i]));
    raw[i] = s; sel[i] = s + biases[i];
  }
  __syncthreads();
  for (int k = 0; k < 10; k++) {
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < 512; i += 256) {
      float v = sel[i];
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float ov = __shfl_down(bv, off);
      int oi = __shfl_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[warp] = bv; ri[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
      float v = (lane < 8) ? rv[lane] : -1e30f;
      int id = (lane < 8) ? ri[lane] : 0;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        float ov = __shfl_down(v, off);
        int oi = __shfl_down(id, off);
        if (ov > v || (ov == v && oi < id)) { v = ov; id = oi; }
      }
      if (lane == 0) { top[k] = id; sel[id] = -1e30f; io[k] = (int64_t)id; }
    }
    __syncthreads();
  }
  if (tid == 0) {
    float sum = 0.f, wl[10];
    for (int k = 0; k < 10; k++) { float w = raw[top[k]]; wl[k] = w; sum += w; }
    float inv = scale / fmaxf(sum, 1e-20f);
    for (int k = 0; k < 10; k++) wo[k] = wl[k] * inv;
  }
}
void launch_router_topk10_m(torch::Tensor logits, torch::Tensor biases,
    torch::Tensor idx_out, torch::Tensor w_out, double scale, int64_t ntok) {
  router_topk10_m_kernel<<<(int)ntok, 256, 0, cur_stream()>>>(
      logits.data_ptr<float>(), biases.data_ptr<float>(),
      (int64_t*)idx_out.data_ptr(), w_out.data_ptr<float>(), (float)scale);
}
__global__ void __launch_bounds__(256) ver_moe_gather_desc_kernel(
    const int64_t* __restrict__ rows_tpl, const int64_t* __restrict__ expert_tbl,
    const int64_t* __restrict__ route_ids, int64_t* __restrict__ desc,
    int layer, int ntok, int64_t xrot_base,
    int64_t p1_base, int64_t h_base, int64_t x2_base, int64_t p2_base, int64_t y_base,
    int64_t p1_stride, int64_t p2_stride) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = ntok * 10 * 16;
  if (idx >= tot) return;
  int rank = idx >> 4, field = idx & 15;
  int tok = rank / 10;
  int eid = (int)route_ids[rank];
  int64_t v = rows_tpl[((int64_t)layer * 512 + eid) * 16 + field];
  if (field == 0) v = expert_tbl[((int64_t)layer * 512 + eid) * 2 + 0];
  else if (field == 8) v = expert_tbl[((int64_t)layer * 512 + eid) * 2 + 1];
  else if (field == 2) v = xrot_base + (int64_t)tok * (768 * 4);
  else if (field == 3) v = p1_base + (int64_t)rank * p1_stride;
  else if (field == 6) v = h_base + (int64_t)rank * (4096 * 4);
  else if (field == 10) v = x2_base + (int64_t)rank * (4096 * 4);
  else if (field == 11) v = p2_base + (int64_t)rank * p2_stride;
  else if (field == 14) v = y_base + (int64_t)rank * (768 * 4);
  desc[rank * 16 + field] = v;
}
void launch_ver_moe_gather_desc(torch::Tensor rows_tpl, torch::Tensor expert_tbl,
    torch::Tensor route_ids, torch::Tensor desc, int64_t layer_, int64_t ntok_,
    int64_t xrot_base, int64_t p1_base, int64_t h_base, int64_t x2_base,
    int64_t p2_base, int64_t y_base, int64_t p1_stride, int64_t p2_stride) {
  int ntok=(int)ntok_;
  int tot = ntok * 10 * 16;
  int blocks = (tot + 255) / 256;
  ver_moe_gather_desc_kernel<<<blocks, 256, 0, cur_stream()>>>(
      (const int64_t*)rows_tpl.data_ptr(), (const int64_t*)expert_tbl.data_ptr(),
      (const int64_t*)route_ids.data_ptr(), (int64_t*)desc.data_ptr(),
      (int)layer_, ntok, xrot_base, p1_base, h_base, x2_base, p2_base, y_base,
      p1_stride, p2_stride);
}


// exp158: copy T2 (pinned-host) expert packed pairs into a per-layer GPU
// scratch slot with coalesced uint4 loads, then repoint the group descriptors
// at the GPU copy.  The verifier expert table marks T2 pointers with bit 63.
// A small fixed grid loops over the active groups so idle T1 groups do not
// create thousands of empty blocks in the verify graph.
__global__ void __launch_bounds__(256) ver_moe_t2_prefetch_kernel(
    int64_t* __restrict__ desc, const int* __restrict__ g_rank,
    const int* __restrict__ ngp, uint8_t* __restrict__ scratch,
    int64_t stride) {
  int ng = ngp[0];
  long gtid = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long gstride = (long)gridDim.x * blockDim.x;
  const uint64_t T2BIT = 1ULL << 63;
  for (int g = 0; g < ng; g++) {
    int r0 = g_rank[g * 8];
    if (r0 < 0) continue;
    int64_t* d0 = desc + (size_t)r0 * NEMO_DESC_STRIDE;
    uint64_t p1 = (uint64_t)d0[0];
    if (!(p1 & T2BIT)) continue;
    uint64_t k1 = (uint64_t)(d0[7] & 15);
    uint64_t k2 = (uint64_t)(d0[15] & 15);
    uint64_t bytes1 = 196608ULL * k1;
    uint64_t total = bytes1 + 196608ULL * k2;
    const uint4* src = (const uint4*)(uintptr_t)(p1 & ~T2BIT);
    uint64_t dst_addr = (uint64_t)(uintptr_t)(scratch + (size_t)g * stride);
    uint4* dst = (uint4*)(uintptr_t)dst_addr;
    long n16 = (long)(total >> 4);
    for (long i = gtid; i < n16; i += gstride) dst[i] = src[i];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      for (int j = 0; j < 8; j++) {
        int rk = g_rank[g * 8 + j];
        if (rk < 0) break;
        desc[(size_t)rk * NEMO_DESC_STRIDE + 0] = (int64_t)dst_addr;
        desc[(size_t)rk * NEMO_DESC_STRIDE + 8] = (int64_t)(dst_addr + bytes1);
      }
    }
  }
}
void launch_ver_moe_t2_prefetch(torch::Tensor desc, torch::Tensor g_rank,
    torch::Tensor ng, torch::Tensor scratch, int64_t stride_, int64_t blocks_) {
  ver_moe_t2_prefetch_kernel<<<(unsigned)blocks_, 256, 0, cur_stream()>>>(
      (int64_t*)desc.data_ptr(), (const int*)g_rank.data_ptr(),
      (const int*)ng.data_ptr(), (uint8_t*)scratch.data_ptr(), (int64_t)stride_);
}
// exp157 unique-expert grouping for batched verify MoE (reuses decoded weights across tokens).
__global__ void __launch_bounds__(256) ver_moe_make_groups_kernel(
    const int64_t* __restrict__ route_ids, int ntok,
    int* __restrict__ g_rank, int* __restrict__ ng_out) {
  __shared__ int ids[80], first[80], slot[80], grp[80];
  int tid = threadIdx.x;
  for (int i = tid; i < 640; i += 256) g_rank[i] = -1;
  int nr = ntok * 10;
  for (int i = tid; i < nr; i += 256) ids[i] = (int)route_ids[i];
  __syncthreads();
  if (tid < nr) {
    int eid = ids[tid];
    int f = tid;
    for (int j = 0; j < tid; j++) if (ids[j] == eid) { f = j; break; }
    int sl = 0;
    for (int j = 0; j < tid; j++) if (ids[j] == eid) sl++;
    first[tid] = f;
    slot[tid] = sl;
  }
  __syncthreads();
  if (tid == 0) {
    int ng = 0;
    for (int j = 0; j < nr; j++) {
      if (first[j] == j) grp[j] = ng++;
      else grp[j] = grp[first[j]];
    }
    ng_out[0] = ng;
  }
  __syncthreads();
  if (tid < nr) g_rank[grp[tid] * 8 + slot[tid]] = tid;
}
void launch_ver_moe_make_groups(torch::Tensor route_ids, int64_t ntok_,
    torch::Tensor g_rank, torch::Tensor ng_out) {
  ver_moe_make_groups_kernel<<<1, 256, 0, cur_stream()>>>(
      (const int64_t*)route_ids.data_ptr(), (int)ntok_,
      (int*)g_rank.data_ptr(), (int*)ng_out.data_ptr());
}
template<int KK, int LL, int NT>
__device__ __forceinline__ void ver_moe_group_body(
    const int64_t* __restrict__ desc, const int* __restrict__ g_rank,
    int g, int p0, int doff, int M, int N, int tr, int seg,
    const uint32_t* __restrict__ s_tab,
    const uint32_t* __restrict__ packed, const float* __restrict__ svec,
    int lane, int cg0, int cg1) {
  constexpr int BP = 4 * KK;
  constexpr uint32_t WMASK = (1u << (LL + KK)) - 1u;
  constexpr uint32_t MASKBP = (1u << BP) - 1u;
  const float* xr[NT];
  float* pr[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    int rk = g_rank[g * 8 + p0 + t];
    const int64_t* dk = desc + (size_t)rk * NEMO_DESC_STRIDE;
    xr[t] = desc_f(dk, doff + 2);
    pr[t] = desc_fw(dk, doff + 3);
  }
  int ncg = N >> 3;
  const uint32_t* prow = packed + (size_t)tr * ncg * KK * 32;
  float acc[NT][8];
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
  for (int cg = cg0; cg < cg1; cg++) {
    const uint32_t* p = prow + (size_t)cg * KK * 32 + lane;
    uint32_t w[KK], pw[KK];
#pragma unroll
    for (int j = 0; j < KK; j++) w[j] = p[j * 32];
#pragma unroll
    for (int j = 0; j < KK; j++) pw[j] = nemo_prev_lane(w[j], lane);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      int bit = c * BP, wi = bit >> 5, off = bit & 31;
      uint32_t segv = w[wi] >> off;
      if (off && wi + 1 < KK) segv |= w[wi + 1] << (32 - off);
      segv &= MASKBP;
      uint32_t prev = pw[wi] >> off;
      if (off && wi + 1 < KK) prev |= pw[wi + 1] << (32 - off);
      prev &= MASKBP;
      uint32_t bits32 = ((uint32_t)segv << LL) | ((uint32_t)prev >> (BP - LL));
      int idx = cg * 8 + c;
      float sv = svec[idx];
      float xe[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) xe[t] = xr[t][idx] * sv;
#pragma unroll
      for (int sl = 0; sl < 4; sl++) {
        uint32_t Wd = (bits32 >> (sl * KK)) & WMASK;
        uint32_t wb = s_tab[Wd];
        __half2 hv = *reinterpret_cast<const __half2*>(&wb);
        float2 f = __half22float2(hv);
#pragma unroll
        for (int t = 0; t < NT; t++) {
          acc[t][sl * 2 + 0] = fmaf(f.x, xe[t], acc[t][sl * 2 + 0]);
          acc[t][sl * 2 + 1] = fmaf(f.y, xe[t], acc[t][sl * 2 + 1]);
        }
      }
    }
  }
  int row0 = tr * 256 + lane * 8;
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float* po = pr[t] + (size_t)seg * M + row0;
#pragma unroll
    for (int i = 0; i < 8; i++) po[i] = acc[t][i];
  }
}

__device__ __forceinline__ void ver_moe_group_body_high(
    const int64_t* __restrict__ desc, const int* __restrict__ g_rank,
    int g, int p0, int doff, int M, int N, int tr, int seg,
    const uint32_t* __restrict__ packed, const float* __restrict__ svec,
    int lane, int cg0, int cg1, int KK, int LL, int LG, int NT) {
  // compiled per (KK,LL,NT,LG) below through templates; this wrapper unused
  (void)desc;(void)g_rank;(void)g;(void)p0;(void)doff;(void)M;(void)N;(void)tr;(void)seg;
  (void)packed;(void)svec;(void)lane;(void)cg0;(void)cg1;(void)KK;(void)LL;(void)LG;(void)NT;
}
template<int KK, int LL, int NT, int LG>
__device__ __forceinline__ void ver_moe_group_body_h(
    const int64_t* __restrict__ desc, const int* __restrict__ g_rank,
    int g, int p0, int doff, int M, int N, int tr, int seg,
    const uint32_t* __restrict__ packed, const float* __restrict__ svec,
    int lane, int cg0, int cg1, const uint16_t* __restrict__ mag) {
  constexpr int BP = 4 * KK;
  constexpr uint32_t WMASK = (1u << (LL + KK)) - 1u;
  constexpr uint32_t MASKBP = (BP == 32) ? 0xFFFFFFFFu : ((uint32_t)((1ULL << BP) - 1ULL));
  const float* xr[NT];
  float* pr[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) {
    int rk = g_rank[g * 8 + p0 + t];
    const int64_t* dk = desc + (size_t)rk * NEMO_DESC_STRIDE;
    xr[t] = desc_f(dk, doff + 2);
    pr[t] = desc_fw(dk, doff + 3);
  }
  int ncg = N >> 3;
  const uint32_t* prow = packed + (size_t)tr * ncg * KK * 32;
  float acc[NT][8];
#pragma unroll
  for (int t = 0; t < NT; t++)
#pragma unroll
    for (int i = 0; i < 8; i++) acc[t][i] = 0.f;
  for (int cg = cg0; cg < cg1; cg++) {
    const uint32_t* p = prow + (size_t)cg * KK * 32 + lane;
    uint32_t w[KK], pw[KK];
#pragma unroll
    for (int j = 0; j < KK; j++) w[j] = p[j * 32];
#pragma unroll
    for (int j = 0; j < KK; j++) pw[j] = nemo_prev_lane(w[j], lane);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      int bit = c * BP, wi = bit >> 5, off = bit & 31;
      uint32_t segv = w[wi] >> off;
      if (off && wi + 1 < KK) segv |= w[wi + 1] << (32 - off);
      segv &= MASKBP;
      uint32_t prev = pw[wi] >> off;
      if (off && wi + 1 < KK) prev |= pw[wi + 1] << (32 - off);
      prev &= MASKBP;
      uint64_t bits64 = ((uint64_t)segv << LL) | ((uint64_t)prev >> (BP - LL));
      int idx = cg * 8 + c;
      float sv = svec[idx];
      float xe[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) xe[t] = xr[t][idx] * sv;
#pragma unroll
      for (int sl = 0; sl < 4; sl++) {
        uint32_t Wd = (uint32_t)((bits64 >> (sl * KK)) & (uint64_t)WMASK);
        uint32_t wb = nemo_hash_emit_s<LG>(Wd, mag);
        __half2 hv = *reinterpret_cast<const __half2*>(&wb);
        float2 f = __half22float2(hv);
#pragma unroll
        for (int t = 0; t < NT; t++) {
          acc[t][sl * 2 + 0] = fmaf(f.x, xe[t], acc[t][sl * 2 + 0]);
          acc[t][sl * 2 + 1] = fmaf(f.y, xe[t], acc[t][sl * 2 + 1]);
        }
      }
    }
  }
  int row0 = tr * 256 + lane * 8;
#pragma unroll
  for (int t = 0; t < NT; t++) {
    float* po = pr[t] + (size_t)seg * M + row0;
#pragma unroll
    for (int i = 0; i < 8; i++) po[i] = acc[t][i];
  }
}

__global__ void __launch_bounds__(512) ver_moe_group_row_high_kernel(
    const int64_t* __restrict__ desc, const int* __restrict__ g_rank,
    const int* __restrict__ ngp, int doff, int M, int N) {
  int g = blockIdx.z;
  if (g >= ngp[0]) return;
  int nk = 0;
  while (nk < 8 && g_rank[g * 8 + nk] >= 0) nk++;
  if (nk <= 0) return;
  int r0 = g_rank[g * 8];
  const int64_t* d0 = desc + (size_t)r0 * NEMO_DESC_STRIDE;
  uint32_t meta = (uint32_t)d0[7 + doff];
  int K = (int)(meta & 15u), L = (int)((meta >> 4) & 15u), logn = (int)((meta >> 8) & 15u);
  int sk = (int)((meta >> 16) & 255u);
  if (K < 7) return;
  int total = (M / 256) * sk;
  if ((int)blockIdx.x * 16 >= total) return;
  __shared__ uint16_t s_mag[1024];
  if (logn == 7) {
    for (int i = threadIdx.x; i < 128; i += 512) s_mag[i] = NEMO_MAG128[i];
  } else {
    for (int i = threadIdx.x; i < 1024; i += 512) s_mag[i] = NEMO_MAG1024[i];
  }
  __syncthreads();
  const uint32_t* packed = reinterpret_cast<const uint32_t*>((uintptr_t)d0[doff + 0]);
  const float* svec = desc_f(d0, doff + 1);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int ncg = N >> 3;
  int base = ncg / sk, rem = ncg - base * sk;
  for (int work = (int)blockIdx.x * 16 + warp; work < total; work += (int)gridDim.x * 16) {
    int tr = work / sk, seg = work - tr * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int p0 = 0; p0 < nk; p0 += 4) {
      int nt = nk - p0; if (nt > 4) nt = 4;
#define VER_GRP_HIGH_CALL(KK, LL, LG) \
      switch (nt) { \
        case 1: ver_moe_group_body_h<KK, LL, 1, LG>(desc, g_rank, g, p0, doff, M, N, tr, seg, packed, svec, lane, cg0, cg1, s_mag); break; \
        case 2: ver_moe_group_body_h<KK, LL, 2, LG>(desc, g_rank, g, p0, doff, M, N, tr, seg, packed, svec, lane, cg0, cg1, s_mag); break; \
        case 3: ver_moe_group_body_h<KK, LL, 3, LG>(desc, g_rank, g, p0, doff, M, N, tr, seg, packed, svec, lane, cg0, cg1, s_mag); break; \
        default: ver_moe_group_body_h<KK, LL, 4, LG>(desc, g_rank, g, p0, doff, M, N, tr, seg, packed, svec, lane, cg0, cg1, s_mag); break; \
      }
      if (K == 7 && L == 8) { if (logn == 7) { VER_GRP_HIGH_CALL(7, 8, 7); } else { VER_GRP_HIGH_CALL(7, 8, 10); } }
      else if (K == 8 && L == 8) { if (logn == 7) { VER_GRP_HIGH_CALL(8, 8, 7); } else { VER_GRP_HIGH_CALL(8, 8, 10); } }
      else if (K == 8 && L == 9) { if (logn == 7) { VER_GRP_HIGH_CALL(8, 9, 7); } else { VER_GRP_HIGH_CALL(8, 9, 10); } }
#undef VER_GRP_HIGH_CALL
    }
  }
}

__global__ void __launch_bounds__(512) ver_moe_group_row_kernel(
    const int64_t* __restrict__ desc, const int* __restrict__ g_rank,
    const int* __restrict__ ngp, int doff, int M, int N,
    const uint32_t* __restrict__ tab7, const uint32_t* __restrict__ tab10) {
  int g = blockIdx.z;
  if (g >= ngp[0]) return;
  int nk = 0;
  while (nk < 8 && g_rank[g * 8 + nk] >= 0) nk++;
  if (nk <= 0) return;
  int r0 = g_rank[g * 8];
  const int64_t* d0 = desc + (size_t)r0 * NEMO_DESC_STRIDE;
  uint32_t meta = (uint32_t)d0[7 + doff];
  int K = (int)(meta & 15u), L = (int)((meta >> 4) & 15u), logn = (int)((meta >> 8) & 15u);
  int sk = (int)((meta >> 16) & 255u);
  if (K > 6) return;
  int total = (M / 256) * sk;
  if ((int)blockIdx.x * 16 >= total) return;
  __shared__ __align__(16) uint32_t s_tab[16384];
  const uint4* src = (const uint4*)((logn == 7) ? tab7 : tab10);
  uint4* dst = (uint4*)s_tab;
  for (int i = threadIdx.x; i < 4096; i += 512) dst[i] = src[i];
  __syncthreads();
  const uint32_t* packed = reinterpret_cast<const uint32_t*>((uintptr_t)d0[doff + 0]);
  const float* svec = desc_f(d0, doff + 1);
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  int ncg = N >> 3;
  int base = ncg / sk, rem = ncg - base * sk;
  for (int work = (int)blockIdx.x * 16 + warp; work < total; work += (int)gridDim.x * 16) {
    int tr = work / sk, seg = work - tr * sk;
    int cg0 = seg * base + (seg < rem ? seg : rem);
    int cg1 = cg0 + base + (seg < rem ? 1 : 0);
    for (int p0 = 0; p0 < nk; p0 += 4) {
      int nt = nk - p0; if (nt > 4) nt = 4;
#define VER_GRP_CALL(KK, LL) \
      switch (nt) { \
        case 1: ver_moe_group_body<KK, LL, 1>(desc, g_rank, g, p0, doff, M, N, tr, seg, s_tab, packed, svec, lane, cg0, cg1); break; \
        case 2: ver_moe_group_body<KK, LL, 2>(desc, g_rank, g, p0, doff, M, N, tr, seg, s_tab, packed, svec, lane, cg0, cg1); break; \
        case 3: ver_moe_group_body<KK, LL, 3>(desc, g_rank, g, p0, doff, M, N, tr, seg, s_tab, packed, svec, lane, cg0, cg1); break; \
        default: ver_moe_group_body<KK, LL, 4>(desc, g_rank, g, p0, doff, M, N, tr, seg, s_tab, packed, svec, lane, cg0, cg1); break; \
      }
      if (K == 4 && L == 10) { VER_GRP_CALL(4, 10); }
      else if (K == 5 && L == 9) { VER_GRP_CALL(5, 9); }
      else if (K == 6 && L == 8) { VER_GRP_CALL(6, 8); }
#undef VER_GRP_CALL
    }
  }
}
void launch_ver_moe_group_row_low(torch::Tensor desc, torch::Tensor g_rank, torch::Tensor ng,
    int64_t doff_, int64_t ngmax_, int64_t M_, int64_t N_, int64_t gridn_,
    torch::Tensor tab7, torch::Tensor tab10) {
  dim3 g((unsigned)gridn_, 1, (unsigned)ngmax_);
  ver_moe_group_row_kernel<<<g, 512, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (const int*)g_rank.data_ptr(),
      (const int*)ng.data_ptr(), (int)doff_, (int)M_, (int)N_,
      (const uint32_t*)tab7.data_ptr(), (const uint32_t*)tab10.data_ptr());
}
void launch_ver_moe_group_row_high(torch::Tensor desc, torch::Tensor g_rank, torch::Tensor ng,
    int64_t doff_, int64_t ngmax_, int64_t M_, int64_t N_, int64_t gridn_) {
  dim3 g((unsigned)gridn_, 1, (unsigned)ngmax_);
  ver_moe_group_row_high_kernel<<<g, 512, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (const int*)g_rank.data_ptr(),
      (const int*)ng.data_ptr(), (int)doff_, (int)M_, (int)N_);
}
void launch_ver_moe_group_row(torch::Tensor desc, torch::Tensor g_rank, torch::Tensor ng,
    int64_t doff_, int64_t ngmax_, int64_t M_, int64_t N_, int64_t gridn_,
    torch::Tensor tab7, torch::Tensor tab10) {
  launch_ver_moe_group_row_low(desc,g_rank,ng,doff_,ngmax_,M_,N_,gridn_,tab7,tab10);
  launch_ver_moe_group_row_high(desc,g_rank,ng,doff_,ngmax_,M_,N_,gridn_);
}
// exp157 tiled MR linear kernels: 32 output rows per block share x via LDS (bit-identical order).
template<int MR>
__global__ void __launch_bounds__(1024) int8_gemv_v2_mr_tiled_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ float sx[MR][32 * 17];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row = blockIdx.x * 32 + warp;
  bool active = row < M;
  const int8_t* qr = q + (size_t)(active ? row : 0) * N;
  float sc = active ? h2f(scales[row]) : 0.f;
  float a[MR][4];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) { a[mr][0]=0.f; a[mr][1]=0.f; a[mr][2]=0.f; a[mr][3]=0.f; }
  for (int k0 = 0; k0 < N; k0 += 512) {
    int valid = (N - k0 < 512) ? (N - k0) : 512;
    for (int idx = tid; idx < MR * 512; idx += 1024) {
      int mr = idx >> 9, j = idx & 511;
      sx[mr][(j >> 4) * 17 + (j & 15)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    if (active) {
      int off = k0 + lane * 16;
      if (off < N) {
        uint4 v = *reinterpret_cast<const uint4*>(qr + off);
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          uint32_t wv = ws[k];
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            int idx = k * 4 + i;
            float qi = (float)(int8_t)((wv >> (8 * i)) & 0xffu);
            float w = bf16_round_f(qi * sc);
            #pragma unroll
            for (int mr = 0; mr < MR; mr++)
              a[mr][idx & 3] = fmaf(w, sx[mr][lane * 17 + idx], a[mr][idx & 3]);
          }
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float acc = (a[mr][0] + a[mr][1]) + (a[mr][2] + a[mr][3]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
    if (lane == 0 && active) y[(size_t)mr * M + row] = acc;
  }
}
template<int MR>
__global__ void __launch_bounds__(1024) int6_gemv_mr_tiled_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ float sx[MR][32 * 9];
  __shared__ uint16_t tab[32][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row = blockIdx.x * 32 + warp;
  bool active = row < M;
  int rb = (N >> 3) * 6;
  const uint8_t* pr = payload + (size_t)(active ? row : 0) * rb;
  float sc = active ? h2f(scales[row]) : 0.f;
  if (active) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      int raw = lane + j * 32;
      int qv = (raw >= 32) ? (raw - 64) : raw;
      uint32_t bits = __float_as_uint(bf16_round_f((float)qv * sc));
      tab[warp][raw] = (uint16_t)(bits >> 16);
    }
    __syncwarp();
  }
  float acc[MR];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += 1024) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    if (active) {
      int g = (k0 >> 3) + lane;
      if (g < ngrp) {
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr + g * 6);
        uint64_t v = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          uint32_t raw = (uint32_t)((v >> (i * 6)) & 63u);
          uint32_t bits = (uint32_t)tab[warp][raw] << 16;
          float w = __uint_as_float(bits);
          #pragma unroll
          for (int mr = 0; mr < MR; mr++)
            acc[mr] = fmaf(w, sx[mr][lane * 9 + i], acc[mr]);
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0 && active) y[(size_t)mr * M + row] = a;
  }
}
template<int MR>
__global__ void __launch_bounds__(1024) int8_gemv_f32s_mr_tiled_kernel(
    const int8_t* __restrict__ q, const float* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ float sx[MR][32 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row = blockIdx.x * 32 + warp;
  bool active = row < M;
  float sf = active ? scales[row] : 0.f;
  const int8_t* wr = q + (size_t)(active ? row : 0) * N;
  float acc[MR];
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += 1024) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    if (active) {
      int j = k0 + lane * 8;
      if (j < N) {
        uint2 qv = *reinterpret_cast<const uint2*>(wr + j);
        uint32_t u[2] = {qv.x, qv.y};
        #pragma unroll
        for (int t2 = 0; t2 < 2; t2++) {
          uint32_t pp = u[t2];
          float w0 = (float)(int8_t)(pp & 0xFFu) * sf;
          float w1 = (float)(int8_t)((pp >> 8) & 0xFFu) * sf;
          float w2 = (float)(int8_t)((pp >> 16) & 0xFFu) * sf;
          float w3 = (float)(int8_t)((pp >> 24) & 0xFFu) * sf;
          #pragma unroll
          for (int mr = 0; mr < MR; mr++) {
            float a = acc[mr];
            a = fmaf(w0, sx[mr][lane * 9 + 4 * t2 + 0], a);
            a = fmaf(w1, sx[mr][lane * 9 + 4 * t2 + 1], a);
            a = fmaf(w2, sx[mr][lane * 9 + 4 * t2 + 2], a);
            a = fmaf(w3, sx[mr][lane * 9 + 4 * t2 + 3], a);
            acc[mr] = a;
          }
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0 && active) y[(size_t)mr * M + row] = a;
  }
}

// exp157 v2: multi-row-per-warp int8 GEMV (shared x tile + R-row weight reuse).
// Large-MR instantiations tile the output rows in MR chunks of <=8 to keep
// accumulator registers bounded (zero VGPR spills for MR=16,R=2).
template<int MR, int R>
__global__ void __launch_bounds__(256) int8_gemv_v2_mr_v2_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  constexpr int MRC = (MR > 8) ? 8 : MR;
  __shared__ float sx[MRC][32 * 17];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  bool active[R];
  const int8_t* qr[R];
  float sc[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    qr[r] = q + (size_t)rr * N;
    sc[r] = active[r] ? h2f(scales[rr]) : 0.f;
  }
  for (int mb = 0; mb < MR; mb += MRC) {
    float a[R][MRC][4];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
      for (int mr = 0; mr < MRC; mr++) {
        a[r][mr][0] = 0.f; a[r][mr][1] = 0.f; a[r][mr][2] = 0.f; a[r][mr][3] = 0.f;
      }
    }
    for (int k0 = 0; k0 < N; k0 += 512) {
      int valid = (N - k0 < 512) ? (N - k0) : 512;
      for (int idx = tid; idx < MRC * 512; idx += 256) {
        int mr = idx >> 9, j = idx & 511;
        sx[mr][(j >> 4) * 17 + (j & 15)] = (j < valid) ? x[(size_t)(mb + mr) * N + k0 + j] : 0.f;
      }
      __syncthreads();
      int off = k0 + lane * 16;
      if (off < N) {
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint4 v = *reinterpret_cast<const uint4*>(qr[r] + off);
          uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int k = 0; k < 4; k++) {
            uint32_t wv = ws[k];
#pragma unroll
            for (int i = 0; i < 4; i++) {
              float qi = (float)(int8_t)((wv >> (8 * i)) & 0xffu);
              float w = bf16_round_f(qi * sc[r]);
              int sp = lane * 17 + k * 4 + i;
#pragma unroll
              for (int mr = 0; mr < MRC; mr++)
                a[r][mr][i] = fmaf(w, sx[mr][sp], a[r][mr][i]);
            }
          }
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      int row = row0 + r;
#pragma unroll
      for (int mr = 0; mr < MRC; mr++) {
        float acc = (a[r][mr][0] + a[r][mr][1]) + (a[r][mr][2] + a[r][mr][3]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off);
        if (lane == 0 && active[r]) y[(size_t)(mb + mr) * M + row] = acc;
      }
    }
  }
}
template<int MR, int R>
void launch_int8_v2_mr_v2(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int M, int N) {
  int grid = (M + (8 * R) - 1) / (8 * R);
  int8_gemv_v2_mr_v2_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int8_gemv_v2_mr_v2(torch::Tensor q, torch::Tensor scales,
        torch::Tensor x, torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_, int64_t rows_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_, rows=(int)rows_;
  #define GI8V2(MR_,R_) if (mr==MR_ && rows==R_) return launch_int8_v2_mr_v2<MR_,R_>(q,scales,x,y,M,N);
  GI8V2(2,2) GI8V2(2,4) GI8V2(4,2) GI8V2(4,4) GI8V2(8,2) GI8V2(8,4) GI8V2(16,2)
  #undef GI8V2
  TORCH_CHECK(false, "int8_gemv_v2_mr_v2 unsupported MR/rows");
}
// exp157 v2: multi-row-per-warp int6 GEMV (shared x tile + R-row weight reuse).
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_v2_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][32 * 9];
  __shared__ uint16_t tab[W][R][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  float sc[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    sc[r] = active[r] ? h2f(scales[rr]) : 0.f;
    int q0 = lane;
    int q1 = lane - 32;
    tab[warp][r][lane] = (uint16_t)(__float_as_uint(bf16_round_f((float)q0 * sc[r])) >> 16);
    tab[warp][r][lane + 32] = (uint16_t)(__float_as_uint(bf16_round_f((float)q1 * sc[r])) >> 16);
  }
  __syncwarp();
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int g = (k0 >> 3) + lane;
    if (g < ngrp) {
      uint64_t v[R];
      const uint16_t* b16p[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        b16p[r] = reinterpret_cast<const uint16_t*>(pr[r] + g * 6);
        v[r] = (uint64_t)b16p[r][0] | ((uint64_t)b16p[r][1] << 16) | ((uint64_t)b16p[r][2] << 32);
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float wv[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
          uint32_t bits = (uint32_t)tab[warp][r][raw] << 16;
          wv[r] = __uint_as_float(bits);
        }
        int sp = lane * 9 + i;
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          float xv = sx[mr][sp];
#pragma unroll
          for (int r = 0; r < R; r++)
            acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + row] = a;
    }
  }
}
// exp157 int6 v3: on-the-fly bf16-rounded dequant (bit-exact to LUT), 256-K chunks.
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_v3_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][32 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  float sc[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    sc[r] = active[r] ? h2f(scales[rr]) : 0.f;
  }
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int g = (k0 >> 3) + lane;
    if (g < ngrp) {
      uint64_t v[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr[r] + g * 6);
        v[r] = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float wv[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
          int q = (int)(raw ^ 32u) - 32;
          wv[r] = bf16_round_f((float)q * sc[r]);
        }
        int sp = lane * 9 + i;
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          float xv = sx[mr][sp];
#pragma unroll
          for (int r = 0; r < R; r++)
            acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + lr] = a;
    }
  }
}
// exp157 int6 v4: on-the-fly dequant + 512-K chunks (halved syncs, larger x tile).
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_v4_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][64 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  float sc[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    sc[r] = active[r] ? h2f(scales[rr]) : 0.f;
  }
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 512) {
    int valid = (N - k0 < 512) ? (N - k0) : 512;
    for (int idx = tid; idx < MR * 512; idx += 256) {
      int mr = idx >> 9, j = idx & 511;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int gbase = (k0 >> 3) + lane;
#pragma unroll
    for (int gg = 0; gg < 2; gg++) {
      int g = gbase + gg * 32;
      if (g < ngrp) {
        uint64_t v[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr[r] + g * 6);
          v[r] = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float wv[R];
#pragma unroll
          for (int r = 0; r < R; r++) {
            uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
            int q = (int)(raw ^ 32u) - 32;
            wv[r] = bf16_round_f((float)q * sc[r]);
          }
          int sp = (gg * 32 + lane) * 9 + i;
#pragma unroll
          for (int mr = 0; mr < MR; mr++) {
            float xv = sx[mr][sp];
#pragma unroll
            for (int r = 0; r < R; r++)
              acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + lr] = a;
    }
  }
}
// exp157 int6 v2c: shared LUT + 512-K chunks.
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_v2c_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][64 * 9];
  __shared__ uint16_t tab[W][R][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    float sc = active[r] ? h2f(scales[rr]) : 0.f;
    int q0 = lane;
    int q1 = lane - 32;
    tab[warp][r][lane] = (uint16_t)(__float_as_uint(bf16_round_f((float)q0 * sc)) >> 16);
    tab[warp][r][lane + 32] = (uint16_t)(__float_as_uint(bf16_round_f((float)q1 * sc)) >> 16);
  }
  __syncwarp();
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 512) {
    int valid = (N - k0 < 512) ? (N - k0) : 512;
    for (int idx = tid; idx < MR * 512; idx += 256) {
      int mr = idx >> 9, j = idx & 511;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int gbase = (k0 >> 3) + lane;
#pragma unroll
    for (int gg = 0; gg < 2; gg++) {
      int g = gbase + gg * 32;
      if (g < ngrp) {
        uint64_t v[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr[r] + g * 6);
          v[r] = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
          float wv[R];
#pragma unroll
          for (int r = 0; r < R; r++) {
            uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
            uint32_t bits = (uint32_t)tab[warp][r][raw] << 16;
            wv[r] = __uint_as_float(bits);
          }
          int sp = (gg * 32 + lane) * 9 + i;
#pragma unroll
          for (int mr = 0; mr < MR; mr++) {
            float xv = sx[mr][sp];
#pragma unroll
            for (int r = 0; r < R; r++)
              acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
          }
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + lr] = a;
    }
  }
}
// exp157 int6 v5: shared LUT + 64-bit unaligned group load (safe tail) 256-K chunks.
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_v5_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][32 * 9];
  __shared__ uint16_t tab[W][R][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    float sc = active[r] ? h2f(scales[rr]) : 0.f;
    int q0 = lane;
    int q1 = lane - 32;
    tab[warp][r][lane] = (uint16_t)(__float_as_uint(bf16_round_f((float)q0 * sc)) >> 16);
    tab[warp][r][lane + 32] = (uint16_t)(__float_as_uint(bf16_round_f((float)q1 * sc)) >> 16);
  }
  __syncwarp();
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int g = (k0 >> 3) + lane;
    if (g < ngrp) {
      uint64_t v[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint8_t* pb = pr[r] + g * 6;
        if (g + 1 < ngrp) {
          v[r] = *reinterpret_cast<const uint64_t*>(pb);
        } else {
          uint32_t lo = *reinterpret_cast<const uint32_t*>(pb);
          uint16_t hi = *reinterpret_cast<const uint16_t*>(pb + 4);
          v[r] = (uint64_t)lo | ((uint64_t)hi << 32);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float wv[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
          uint32_t bits = (uint32_t)tab[warp][r][raw] << 16;
          wv[r] = __uint_as_float(bits);
        }
        int sp = lane * 9 + i;
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          float xv = sx[mr][sp];
#pragma unroll
          for (int r = 0; r < R; r++)
            acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + lr] = a;
    }
  }
}
// exp157 int6 v6: shared LUT + ld32+ld16 group load.
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_v6_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][32 * 9];
  __shared__ uint16_t tab[W][R][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    float sc = active[r] ? h2f(scales[rr]) : 0.f;
    int q0 = lane;
    int q1 = lane - 32;
    tab[warp][r][lane] = (uint16_t)(__float_as_uint(bf16_round_f((float)q0 * sc)) >> 16);
    tab[warp][r][lane + 32] = (uint16_t)(__float_as_uint(bf16_round_f((float)q1 * sc)) >> 16);
  }
  __syncwarp();
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int g = (k0 >> 3) + lane;
    if (g < ngrp) {
      uint64_t v[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint8_t* pb = pr[r] + g * 6;
        if (g + 1 < ngrp) {
          uint32_t lo = *reinterpret_cast<const uint32_t*>(pb);
          uint16_t hi = *reinterpret_cast<const uint16_t*>(pb + 4);
          v[r] = (uint64_t)lo | ((uint64_t)hi << 32);
        } else {
          uint32_t lo = *reinterpret_cast<const uint32_t*>(pb);
          uint16_t hi = *reinterpret_cast<const uint16_t*>(pb + 4);
          v[r] = (uint64_t)lo | ((uint64_t)hi << 32);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float wv[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
          uint32_t bits = (uint32_t)tab[warp][r][raw] << 16;
          wv[r] = __uint_as_float(bits);
        }
        int sp = lane * 9 + i;
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          float xv = sx[mr][sp];
#pragma unroll
          for (int r = 0; r < R; r++)
            acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + lr] = a;
    }
  }
}
// exp157 int6 v7: configurable warps/block (W) and rows/warp (R), ld32+16 load.
template<int MR, int R, int W>
__global__ void __launch_bounds__(W * 32) int6_gemv_mr_v7_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ float sx[MR][32 * 9];
  __shared__ uint16_t tab[W][R][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    int rr = active[r] ? row : 0;
    pr[r] = payload + (size_t)rr * rb;
    float sc = active[r] ? h2f(scales[rr]) : 0.f;
    int q0 = lane;
    int q1 = lane - 32;
    tab[warp][r][lane] = (uint16_t)(__float_as_uint(bf16_round_f((float)q0 * sc)) >> 16);
    tab[warp][r][lane + 32] = (uint16_t)(__float_as_uint(bf16_round_f((float)q1 * sc)) >> 16);
  }
  __syncwarp();
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int idx = tid; idx < MR * 256; idx += W * 32) {
      int mr = idx >> 8, j = idx & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int g = (k0 >> 3) + lane;
    if (g < ngrp) {
      uint64_t v[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint8_t* pb = pr[r] + g * 6;
        uint32_t lo = *reinterpret_cast<const uint32_t*>(pb);
        uint16_t hi = *reinterpret_cast<const uint16_t*>(pb + 4);
        v[r] = (uint64_t)lo | ((uint64_t)hi << 32);
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float wv[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
          uint32_t bits = (uint32_t)tab[warp][r][raw] << 16;
          wv[r] = __uint_as_float(bits);
        }
        int sp = lane * 9 + i;
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          float xv = sx[mr][sp];
#pragma unroll
          for (int r = 0; r < R; r++)
            acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + lr] = a;
    }
  }
}
enum Int6Var { I6_V3 = 0, I6_V4 = 1, I6_V2C = 2, I6_V5 = 3, I6_V6 = 4, I6_V7W4 = 5, I6_V7W16R4 = 6, I6_V7W8R4 = 7 };
template<int MR, int R, int VAR>
void launch_int6_var_t(torch::Tensor payload, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int M, int N) {
  int grid = (M + (8 * R) - 1) / (8 * R);
  if (VAR == I6_V3) {
    int6_gemv_mr_v3_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else if (VAR == I6_V4) {
    int6_gemv_mr_v4_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else if (VAR == I6_V2C) {
    int6_gemv_mr_v2c_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else if (VAR == I6_V5) {
    int6_gemv_mr_v5_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else if (VAR == I6_V6) {
    int6_gemv_mr_v6_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else if (VAR == I6_V7W4) {
    int g = (M + (4 * R) - 1) / (4 * R);
    int6_gemv_mr_v7_kernel<MR, R, 4><<<g, 128, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else if (VAR == I6_V7W16R4) {
    int g = (M + (16 * 4) - 1) / (16 * 4);
    int6_gemv_mr_v7_kernel<MR, 4, 16><<<g, 512, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  } else {
    int g = (M + (8 * 4) - 1) / (8 * 4);
    int6_gemv_mr_v7_kernel<MR, 4, 8><<<g, 256, 0, cur_stream()>>>(
        (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
        x.data_ptr<float>(), y.data_ptr<float>(), M, N);
  }
}
void launch_int6_gemv_mr_var(torch::Tensor payload, torch::Tensor scales,
        torch::Tensor x, torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_,
        int64_t rows_, int64_t var_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_, rows=(int)rows_, var=(int)var_;
  #define GI6VAR(MR_,R_,V_) if (mr==MR_ && rows==R_ && var==V_) return launch_int6_var_t<MR_,R_,V_>(payload,scales,x,y,M,N);
  GI6VAR(4,8,0) GI6VAR(8,8,0) GI6VAR(4,8,1) GI6VAR(8,8,1) GI6VAR(4,8,2) GI6VAR(8,8,2) GI6VAR(4,8,3) GI6VAR(8,8,3) GI6VAR(4,8,4) GI6VAR(8,8,4) GI6VAR(4,4,4) GI6VAR(8,4,4) GI6VAR(4,8,5) GI6VAR(8,8,5) GI6VAR(4,8,6) GI6VAR(8,8,6) GI6VAR(4,8,7) GI6VAR(8,8,7)
  #undef GI6VAR
  TORCH_CHECK(false, "int6_gemv_mr_var unsupported");
}
template<int MR, int R>
void launch_int6_mr_v2(torch::Tensor payload, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int M, int N) {
  int grid = (M + (8 * R) - 1) / (8 * R);
  int6_gemv_mr_v2_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
      (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int6_gemv_mr_v2(torch::Tensor payload, torch::Tensor scales,
        torch::Tensor x, torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_, int64_t rows_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_, rows=(int)rows_;
  #define GI6V2(MR_,R_) if (mr==MR_ && rows==R_) return launch_int6_mr_v2<MR_,R_>(payload,scales,x,y,M,N);
  GI6V2(4,2) GI6V2(4,4) GI6V2(4,8) GI6V2(8,2) GI6V2(8,4) GI6V2(8,8) GI6V2(2,2) GI6V2(16,2)
  #undef GI6V2
  TORCH_CHECK(false, "int6_gemv_mr_v2 unsupported MR/rows");
}
void launch_int8_gemv_v2_mr_tiled(torch::Tensor q, torch::Tensor scales,
        torch::Tensor x, torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_; int grid=(M+31)/32;
  #define GI8T(MR_) if (mr==MR_) { int8_gemv_v2_mr_tiled_kernel<MR_><<<grid,1024,0,cur_stream()>>>((const int8_t*)q.data_ptr(),(const uint16_t*)scales.data_ptr(),x.data_ptr<float>(),y.data_ptr<float>(),M,N); return; }
  GI8T(2) GI8T(4) GI8T(8) GI8T(16)
  #undef GI8T
  TORCH_CHECK(false,"int8_gemv_v2_mr_tiled unsupported MR");
}
void launch_int6_gemv_mr_tiled(torch::Tensor payload, torch::Tensor scales,
        torch::Tensor x, torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_; int grid=(M+31)/32;
  #define GI6T(MR_) if (mr==MR_) { int6_gemv_mr_tiled_kernel<MR_><<<grid,1024,0,cur_stream()>>>((const uint8_t*)payload.data_ptr(),(const uint16_t*)scales.data_ptr(),x.data_ptr<float>(),y.data_ptr<float>(),M,N); return; }
  GI6T(2) GI6T(4) GI6T(8) GI6T(16)
  #undef GI6T
  TORCH_CHECK(false,"int6_gemv_mr_tiled unsupported MR");
}
void launch_int8_gemv_f32s_mr_tiled(torch::Tensor q, torch::Tensor scales,
        torch::Tensor x, torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_; int grid=(M+31)/32;
  #define GI8FT(MR_) if (mr==MR_) { int8_gemv_f32s_mr_tiled_kernel<MR_><<<grid,1024,0,cur_stream()>>>((const int8_t*)q.data_ptr(),scales.data_ptr<float>(),x.data_ptr<float>(),y.data_ptr<float>(),M,N); return; }
  GI8FT(8) GI8FT(16)
  #undef GI8FT
  TORCH_CHECK(false,"int8_gemv_f32s_mr_tiled unsupported MR");
}


// ===========================================================================
// exp157 DFlash fused norms / qk-norm+RoPE / SwiGLU.
__global__ void __launch_bounds__(256) df2_rmsnorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ out, int rows, int N, float eps) {
  __shared__ float red[8];
  int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * N;
  float ss = 0.f;
  for (int i = tid; i < N; i += 256) { float v = xr[i]; ss = fmaf(v, v, ss); }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor(v, off);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / (float)N + eps);
  float* orow = out + (size_t)r * N;
  for (int i = tid; i < N; i += 256) orow[i] = xr[i] * inv * w[i];
}
void launch_df2_rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor out,
        int64_t rows_, int64_t N_, double eps) {
  df2_rmsnorm_kernel<<<(int)rows_, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(),
      (int)rows_, (int)N_, (float)eps);
}

__global__ void __launch_bounds__(32) df2_qknorm_rope_kernel(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ qw, const float* __restrict__ kw,
    const float* __restrict__ invfreq, const int32_t* __restrict__ pos_buf,
    int B, int rope) {
  int bi = blockIdx.x;
  int row = bi / 32, hh = bi % 32;
  if (row >= B) return;
  int lane = threadIdx.x;
  int is_q = hh < 24;
  int head = is_q ? hh : hh - 24;
  float* base = is_q ? (q + ((size_t)row * 24 + head) * 128)
                     : (k + ((size_t)row * 8 + head) * 128);
  const float* w = is_q ? qw : kw;
  __shared__ float sh[128];
  float4 v = *reinterpret_cast<const float4*>(base + lane * 4);
  float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off);
  float inv = rsqrtf(ss / 128.0f + 1e-6f);
  int d0 = lane * 4;
  sh[d0 + 0] = v.x * inv * w[d0 + 0];
  sh[d0 + 1] = v.y * inv * w[d0 + 1];
  sh[d0 + 2] = v.z * inv * w[d0 + 2];
  sh[d0 + 3] = v.w * inv * w[d0 + 3];
  __syncwarp();
  float p = (float)(pos_buf[0] + row);
  if (rope) {
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int d = d0 + j;
      int i = d & 63;
      float ang = p * invfreq[i];
      float cs = cosf(ang), sn = sinf(ang);
      float rot = (d < 64) ? -sh[d + 64] : sh[d - 64];
      o[j] = sh[d] * cs + rot * sn;
    }
    base[d0 + 0] = o[0]; base[d0 + 1] = o[1];
    base[d0 + 2] = o[2]; base[d0 + 3] = o[3];
  } else {
    base[d0 + 0] = sh[d0 + 0]; base[d0 + 1] = sh[d0 + 1];
    base[d0 + 2] = sh[d0 + 2]; base[d0 + 3] = sh[d0 + 3];
  }
}
void launch_df2_qknorm_rope(torch::Tensor q, torch::Tensor k, torch::Tensor qw,
        torch::Tensor kw, torch::Tensor invfreq, torch::Tensor pos_buf,
        int64_t B_, int64_t rope_) {
  df2_qknorm_rope_kernel<<<(int)(B_ * 32), 32, 0, cur_stream()>>>(
      q.data_ptr<float>(), k.data_ptr<float>(), qw.data_ptr<float>(),
      kw.data_ptr<float>(), invfreq.data_ptr<float>(),
      (const int32_t*)pos_buf.data_ptr(), (int)B_, (int)rope_);
}

__global__ void __launch_bounds__(256) df2_swiglu_kernel(
    const float* __restrict__ g, const float* __restrict__ u,
    float* __restrict__ out, int N) {
  int c = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (c >= N) return;
  size_t idx = (size_t)r * N + c;
  float gv = g[idx];
  out[idx] = (gv / (1.0f + expf(-gv))) * u[idx];
}
void launch_df2_swiglu(torch::Tensor g, torch::Tensor u, torch::Tensor out,
        int64_t rows_, int64_t N_) {
  dim3 grid((unsigned)((N_ + 255) / 256), (unsigned)rows_);
  df2_swiglu_kernel<<<grid, 256, 0, cur_stream()>>>(
      g.data_ptr<float>(), u.data_ptr<float>(), out.data_ptr<float>(),
      (int)N_);
}

// exp157 FP16 weight GEMV (fdot2) for exact-BF16->FP16 conv projections.
template<int MR>
__global__ void __launch_bounds__(256) half_fdot2_mr_kernel(
    const __half* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ y, int M, int N) {
  __shared__ __half2 sx[MR][32 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row = blockIdx.x * 8 + warp;
  bool active = row < M;
  const __half* wr = w + (size_t)(active ? row : 0) * N;
  float acc[MR];
#pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  for (int k0 = 0; k0 < N; k0 += 512) {
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, p = idx & 255;
      int ln = p >> 3, j = p & 7;
      int c = k0 + p * 2;
      __half2 hv = (c + 1 < N) ? __floats2half2_rn(x[(size_t)mr * N + c],
                                                    x[(size_t)mr * N + c + 1])
                                : __floats2half2_rn(x[(size_t)mr * N + c], 0.f);
      sx[mr][ln * 9 + j] = hv;
    }
    __syncthreads();
    int off = k0 + lane * 16;
    if (active && off < N) {
      uint4 v0 = *reinterpret_cast<const uint4*>(wr + off);
      uint4 v1 = *reinterpret_cast<const uint4*>(wr + off + 8);
      uint32_t ww[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        __half2 w2 = *reinterpret_cast<const __half2*>(&ww[j]);
        __half2 xv[MR];
#pragma unroll
        for (int mr = 0; mr < MR; mr++) xv[mr] = sx[mr][lane * 9 + j];
#pragma unroll
        for (int mr = 0; mr < MR; mr++)
          acc[mr] = __builtin_amdgcn_fdot2(w2, xv[mr], acc[mr], false);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0 && active) y[(size_t)mr * M + row] = a;
  }
}
template<int MR>
void launch_half_fdot2_MR(torch::Tensor w, torch::Tensor x, torch::Tensor y, int M, int N) {
  int grid = (M + 7) / 8;
  half_fdot2_mr_kernel<MR><<<grid, 256, 0, cur_stream()>>>(
      (const __half*)w.data_ptr(), x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_half_fdot2_mr(torch::Tensor w, torch::Tensor x, torch::Tensor y,
        int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_;
  if (mr==2) return launch_half_fdot2_MR<2>(w,x,y,M,N);
  if (mr==4) return launch_half_fdot2_MR<4>(w,x,y,M,N);
  if (mr==8) return launch_half_fdot2_MR<8>(w,x,y,M,N);
  if (mr==16) return launch_half_fdot2_MR<16>(w,x,y,M,N);
  TORCH_CHECK(false, "half_fdot2_mr unsupported MR");
}

// exp157 shortlist int6 GEMV: row gather via int32 shortlist ids [K].
template<int MR, int R>
__global__ void __launch_bounds__(256) int6_gemv_mr_short_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const int32_t* __restrict__ row_ids, const float* __restrict__ x,
    float* __restrict__ y, int K, int N) {
  constexpr int W = 8;
  __shared__ float sx[MR][32 * 9];
  __shared__ uint16_t tab[W][R][64];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (W * R) + warp * R;
  int rb = (N >> 3) * 6;
  const uint8_t* pr[R];
  bool active[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
    active[r] = lr < K;
    int vr = active[r] ? row_ids[lr] : 0;
    pr[r] = payload + (size_t)vr * rb;
    float sc = active[r] ? h2f(scales[vr]) : 0.f;
    int q0 = lane;
    int q1 = lane - 32;
    tab[warp][r][lane] = (uint16_t)(__float_as_uint(bf16_round_f((float)q0 * sc)) >> 16);
    tab[warp][r][lane + 32] = (uint16_t)(__float_as_uint(bf16_round_f((float)q1 * sc)) >> 16);
  }
  __syncwarp();
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  int ngrp = N >> 3;
  for (int k0 = 0; k0 < N; k0 += 256) {
    int valid = (N - k0 < 256) ? (N - k0) : 256;
    for (int i = tid; i < MR * 256; i += 256) {
      int mr = i >> 8, j = i & 255;
      sx[mr][(j >> 3) * 9 + (j & 7)] = (j < valid) ? x[(size_t)mr * N + k0 + j] : 0.f;
    }
    __syncthreads();
    int g = (k0 >> 3) + lane;
    if (g < ngrp) {
      uint64_t v[R];
#pragma unroll
      for (int r = 0; r < R; r++) {
        const uint16_t* b16 = reinterpret_cast<const uint16_t*>(pr[r] + g * 6);
        v[r] = (uint64_t)b16[0] | ((uint64_t)b16[1] << 16) | ((uint64_t)b16[2] << 32);
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float wv[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t raw = (uint32_t)((v[r] >> (i * 6)) & 63u);
          uint32_t bits = (uint32_t)tab[warp][r][raw] << 16;
          wv[r] = __uint_as_float(bits);
        }
        int sp = lane * 9 + i;
#pragma unroll
        for (int mr = 0; mr < MR; mr++) {
          float xv = sx[mr][sp];
#pragma unroll
          for (int r = 0; r < R; r++)
            acc[r][mr] = fmaf(wv[r], xv, acc[r][mr]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int lr = row0 + r;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * K + lr] = a;
    }
  }
}
template<int MR, int R>
void launch_int6_short_MR(torch::Tensor payload, torch::Tensor scales, torch::Tensor row_ids,
        torch::Tensor x, torch::Tensor y, int K, int N) {
  int grid = (K + (8 * R) - 1) / (8 * R);
  int6_gemv_mr_short_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
      (const uint8_t*)payload.data_ptr(), (const uint16_t*)scales.data_ptr(),
      (const int32_t*)row_ids.data_ptr(), x.data_ptr<float>(), y.data_ptr<float>(), K, N);
}
void launch_int6_gemv_mr_short(torch::Tensor payload, torch::Tensor scales,
        torch::Tensor row_ids, torch::Tensor x, torch::Tensor y,
        int64_t K_, int64_t N_, int64_t mr_, int64_t rows_) {
  int K=(int)K_, N=(int)N_, mr=(int)mr_, rows=(int)rows_;
  #define GI6S(MR_,R_) if (mr==MR_ && rows==R_) return launch_int6_short_MR<MR_,R_>(payload,scales,row_ids,x,y,K,N);
  GI6S(4,8) GI6S(8,8) GI6S(4,4) GI6S(8,4) GI6S(2,8) GI6S(16,4)
  #undef GI6S
  TORCH_CHECK(false, "int6_gemv_mr_short unsupported MR/rows");
}
// exp157 DFlash-2 native kernels: activation quantize, sdot4 MR GEMV,
// grouped dynamic conv, and sliding/global block attention.
// ===========================================================================
__global__ void __launch_bounds__(256) quantize_rows_i8_kernel(
    const float* __restrict__ x, int8_t* __restrict__ xq,
    float* __restrict__ xs, int rows, int N) {
  __shared__ float red[8];
  int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * N;
  float am = 0.f;
  for (int i = tid; i < N; i += 256) am = fmaxf(am, fabsf(xr[i]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
  if (lane == 0) red[warp] = am;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? red[lane] : 0.f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off));
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  float amax = red[0];
  float sc = amax > 0.f ? amax / 127.0f : 1.f;
  float inv = 1.0f / sc;
  int8_t* qr = xq + (size_t)r * N;
  for (int i = tid; i < N; i += 256) {
    int iv = __float2int_rn(xr[i] * inv);
    iv = iv > 127 ? 127 : (iv < -127 ? -127 : iv);
    qr[i] = (int8_t)iv;
  }
  if (tid == 0) xs[r] = sc;
}
void launch_quantize_rows_i8(torch::Tensor x, torch::Tensor xq, torch::Tensor xs,
        int64_t rows_, int64_t N_) {
  quantize_rows_i8_kernel<<<(int)rows_, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), (int8_t*)xq.data_ptr(), xs.data_ptr<float>(),
      (int)rows_, (int)N_);
}

template<int MR>
__global__ void __launch_bounds__(256) int8_fdot2_mr_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ __half2 sx[MR][32 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row = blockIdx.x * 8 + warp;
  bool active = row < M;
  const int8_t* qr = q + (size_t)(active ? row : 0) * N;
  float acc[MR];
#pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  for (int k0 = 0; k0 < N; k0 += 512) {
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, p = idx & 255;
      int ln = p >> 3, j = p & 7;
      int c = k0 + p * 2;
      __half2 hv = (c + 1 < N) ? __floats2half2_rn(x[(size_t)mr * N + c],
                                                    x[(size_t)mr * N + c + 1])
                                : __floats2half2_rn(x[(size_t)mr * N + c], 0.f);
      sx[mr][ln * 9 + j] = hv;
    }
    __syncthreads();
    int off = k0 + lane * 16;
    if (active && off < N) {
      uint4 v = *reinterpret_cast<const uint4*>(qr + off);
      uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint32_t w = ws[j >> 1];
        int sh = (j & 1) * 16;
        int q0 = (int)(int8_t)((w >> sh) & 0xffu);
        int q1 = (int)(int8_t)((w >> (sh + 8)) & 0xffu);
        __half2 w2 = __floats2half2_rn((float)q0, (float)q1);
#pragma unroll
        for (int mr = 0; mr < MR; mr++)
          acc[mr] = __builtin_amdgcn_fdot2(w2, sx[mr][lane * 9 + j], acc[mr], false);
      }
    }
    __syncthreads();
  }
  float scw = active ? h2f(scales[row]) : 0.f;
#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0 && active) y[(size_t)mr * M + row] = a * scw;
  }
}
// exp157 int8 fdot2 tiled: 32 output rows share x tile in LDS (bit-exact to int8_fdot2_mr).
template<int MR>
__global__ void __launch_bounds__(1024) int8_fdot2_mr_tiled_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ __half2 sx[MR][32 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row = (int)blockIdx.x * 32 + warp;
  bool active = row < M;
  const int8_t* qr = q + (size_t)(active ? row : 0) * N;
  float acc[MR];
#pragma unroll
  for (int mr = 0; mr < MR; mr++) acc[mr] = 0.f;
  for (int k0 = 0; k0 < N; k0 += 512) {
    for (int idx = tid; idx < MR * 256; idx += 1024) {
      int mr = idx >> 8, p = idx & 255;
      int ln = p >> 3, j = p & 7;
      int c = k0 + p * 2;
      __half2 hv = (c + 1 < N) ? __floats2half2_rn(x[(size_t)mr * N + c],
                                                    x[(size_t)mr * N + c + 1])
                                : __floats2half2_rn(x[(size_t)mr * N + c], 0.f);
      sx[mr][ln * 9 + j] = hv;
    }
    __syncthreads();
    int off = k0 + lane * 16;
    if (active && off < N) {
      uint4 v = *reinterpret_cast<const uint4*>(qr + off);
      uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint32_t w = ws[j >> 1];
        int sh = (j & 1) * 16;
        int q0 = (int)(int8_t)((w >> sh) & 0xffu);
        int q1 = (int)(int8_t)((w >> (sh + 8)) & 0xffu);
        __half2 w2 = __floats2half2_rn((float)q0, (float)q1);
#pragma unroll
        for (int mr = 0; mr < MR; mr++)
          acc[mr] = __builtin_amdgcn_fdot2(w2, sx[mr][lane * 9 + j], acc[mr], false);
      }
    }
    __syncthreads();
  }
  float scw = active ? h2f(scales[row]) : 0.f;
#pragma unroll
  for (int mr = 0; mr < MR; mr++) {
    float a = acc[mr];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
    if (lane == 0 && active) y[(size_t)mr * M + row] = a * scw;
  }
}
template<int MR>
void launch_int8_fdot2_tiled_MR(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int M, int N) {
  int grid = (M + 31) / 32;
  int8_fdot2_mr_tiled_kernel<MR><<<grid, 1024, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int8_fdot2_mr_tiled(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_;
  if (mr==2) return launch_int8_fdot2_tiled_MR<2>(q,scales,x,y,M,N);
  if (mr==4) return launch_int8_fdot2_tiled_MR<4>(q,scales,x,y,M,N);
  if (mr==8) return launch_int8_fdot2_tiled_MR<8>(q,scales,x,y,M,N);
  if (mr==16) return launch_int8_fdot2_tiled_MR<16>(q,scales,x,y,M,N);
  TORCH_CHECK(false, "int8_fdot2_mr_tiled unsupported MR");
}

template<int MR>
void launch_int8_fdot2_MR(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int M, int N) {
  int grid = (M + 7) / 8;
  int8_fdot2_mr_kernel<MR><<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int8_fdot2_mr(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_;
  if (mr==2) return launch_int8_fdot2_MR<2>(q,scales,x,y,M,N);
  if (mr==4) return launch_int8_fdot2_MR<4>(q,scales,x,y,M,N);
  if (mr==8) return launch_int8_fdot2_MR<8>(q,scales,x,y,M,N);
  if (mr==16) return launch_int8_fdot2_MR<16>(q,scales,x,y,M,N);
  TORCH_CHECK(false, "int8_fdot2_mr unsupported MR");
}

template<int MR, int R>
__global__ void __launch_bounds__(256) int8_fdot2_mr_v2_kernel(
    const int8_t* __restrict__ q, const uint16_t* __restrict__ scales,
    const float* __restrict__ x, float* __restrict__ y, int M, int N) {
  __shared__ __half2 sx[MR][32 * 9];
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int row0 = (int)blockIdx.x * (8 * R) + warp * R;
  bool active[R];
  const int8_t* qr[R];
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    active[r] = row < M;
    qr[r] = q + (size_t)(active[r] ? row : 0) * N;
  }
  float acc[R][MR];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int mr = 0; mr < MR; mr++) acc[r][mr] = 0.f;
  for (int k0 = 0; k0 < N; k0 += 512) {
    for (int idx = tid; idx < MR * 256; idx += 256) {
      int mr = idx >> 8, p = idx & 255;
      int ln = p >> 3, j = p & 7;
      int c = k0 + p * 2;
      __half2 hv = (c + 1 < N) ? __floats2half2_rn(x[(size_t)mr * N + c],
                                                    x[(size_t)mr * N + c + 1])
                                : __floats2half2_rn(x[(size_t)mr * N + c], 0.f);
      sx[mr][ln * 9 + j] = hv;
    }
    __syncthreads();
    int off = k0 + lane * 16;
    if (off < N) {
      uint4 v[R];
      uint32_t ws[R][4];
#pragma unroll
      for (int r = 0; r < R; r++) {
        v[r] = *reinterpret_cast<const uint4*>(qr[r] + off);
        ws[r][0] = v[r].x; ws[r][1] = v[r].y; ws[r][2] = v[r].z; ws[r][3] = v[r].w;
      }
#pragma unroll
      for (int j = 0; j < 8; j++) {
        __half2 w2[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
          uint32_t w = ws[r][j >> 1];
          int sh = (j & 1) * 16;
          int q0 = (int)(int8_t)((w >> sh) & 0xffu);
          int q1 = (int)(int8_t)((w >> (sh + 8)) & 0xffu);
          w2[r] = __floats2half2_rn((float)q0, (float)q1);
        }
        __half2 xv[MR];
#pragma unroll
        for (int mr = 0; mr < MR; mr++) xv[mr] = sx[mr][lane * 9 + j];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
          for (int mr = 0; mr < MR; mr++)
            acc[r][mr] = __builtin_amdgcn_fdot2(w2[r], xv[mr], acc[r][mr], false);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    int row = row0 + r;
    float scw = active[r] ? h2f(scales[row]) : 0.f;
#pragma unroll
    for (int mr = 0; mr < MR; mr++) {
      float a = acc[r][mr];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off);
      if (lane == 0 && active[r]) y[(size_t)mr * M + row] = a * scw;
    }
  }
}
template<int MR, int R>
void launch_int8_fdot2_v2_MR(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int M, int N) {
  int grid = (M + (8 * R) - 1) / (8 * R);
  int8_fdot2_mr_v2_kernel<MR, R><<<grid, 256, 0, cur_stream()>>>(
      (const int8_t*)q.data_ptr(), (const uint16_t*)scales.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), M, N);
}
void launch_int8_fdot2_mr_v2(torch::Tensor q, torch::Tensor scales, torch::Tensor x,
        torch::Tensor y, int64_t M_, int64_t N_, int64_t mr_, int64_t rows_) {
  int M=(int)M_, N=(int)N_, mr=(int)mr_, rows=(int)rows_;
  #define GFD(MR_,R_) if (mr==MR_ && rows==R_) return launch_int8_fdot2_v2_MR<MR_,R_>(q,scales,x,y,M,N);
  GFD(4,2) GFD(4,4) GFD(8,2) GFD(8,4) GFD(2,2) GFD(16,2)
  #undef GFD
  TORCH_CHECK(false, "int8_fdot2_mr_v2 unsupported");
}
__global__ void __launch_bounds__(256) df2_conv_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn,
    const float* __restrict__ base, const float* __restrict__ resid,
    float* __restrict__ out, int B, int H, int side, int has_res) {
  int h = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (h >= H || r >= B) return;
  int G = H >> 4;
  int g = h >> 4;
  float acc = 0.f;
  for (int tap = 0; tap < 4; tap++) {
    if (r < tap) break;
    float w = base[((size_t)side * 4 + tap) * H + h] +
              dyn[(((size_t)r * 2 + side) * 4 + tap) * G + g];
    float xv = x[(size_t)(r - tap) * H + h];
    acc = acc + w * xv;
  }
  if (has_res) acc = resid[(size_t)r * H + h] + acc;
  out[(size_t)r * H + h] = acc;
}
void launch_df2_conv(torch::Tensor x, torch::Tensor dyn, torch::Tensor base,
        torch::Tensor resid, torch::Tensor out, int64_t B_, int64_t H_,
        int64_t side_, int64_t has_res_) {
  dim3 grid((unsigned)((int(H_) + 255) / 256), (unsigned)B_);
  df2_conv_kernel<<<grid, 256, 0, cur_stream()>>>(
      x.data_ptr<float>(), dyn.data_ptr<float>(), base.data_ptr<float>(),
      resid.data_ptr<float>(), out.data_ptr<float>(),
      (int)B_, (int)H_, (int)side_, (int)has_res_);
}

__global__ void __launch_bounds__(32) df2_attn_kernel(
    const float* __restrict__ q, const float* __restrict__ kc,
    const float* __restrict__ vc, const float* __restrict__ kb,
    const float* __restrict__ vb, const int32_t* __restrict__ ctx_pos,
    const int32_t* __restrict__ pos_buf, float* __restrict__ out,
    int B, int layer4, int window) {
  int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= 24 || row >= B) return;
  int kv = head / 3;
  int anchor = pos_buf[0];
  int q_pos = anchor + row;
  int d0 = lane * 4;
  const float* qp = q + ((size_t)row * 24 + head) * 128 + d0;
  float4 qv = *reinterpret_cast<const float4*>(qp);
  float m = -1e30f, l = 0.f;
  float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
  int cnt = anchor < window ? anchor : window;
  int maxi = cnt;
  if (!layer4) {
    int lim = window - row - 1;
    if (lim < maxi) maxi = lim > 0 ? lim : 0;
  }
  int slot = (anchor - 1) % window;
  if (slot < 0) slot += window;
  for (int i = 0; i < maxi; i++) {
    int pos = anchor - 1 - i;
    if (ctx_pos[slot] == pos) {
      const float* kp = kc + ((size_t)kv * window + slot) * 128 + d0;
      float4 kvf = *reinterpret_cast<const float4*>(kp);
      float dot = qv.x * kvf.x + qv.y * kvf.y + qv.z * kvf.z + qv.w * kvf.w;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
      float sc = dot * 0.08838834764831845f;
      float mn = fmaxf(m, sc);
      float alpha = __expf(m - mn);
      float p = __expf(sc - mn);
      l = l * alpha + p;
      const float* vp = vc + ((size_t)kv * window + slot) * 128 + d0;
      float4 vf = *reinterpret_cast<const float4*>(vp);
      o0 = o0 * alpha + p * vf.x;
      o1 = o1 * alpha + p * vf.y;
      o2 = o2 * alpha + p * vf.z;
      o3 = o3 * alpha + p * vf.w;
      m = mn;
    }
    slot--; if (slot < 0) slot = window - 1;
  }
  for (int r2 = 0; r2 < B; r2++) {
    const float* kp = kb + ((size_t)r2 * 8 + kv) * 128 + d0;
    float4 kvf = *reinterpret_cast<const float4*>(kp);
    float dot = qv.x * kvf.x + qv.y * kvf.y + qv.z * kvf.z + qv.w * kvf.w;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
    float sc = dot * 0.08838834764831845f;
    float mn = fmaxf(m, sc);
    float alpha = __expf(m - mn);
    float p = __expf(sc - mn);
    l = l * alpha + p;
    const float* vp = vb + ((size_t)r2 * 8 + kv) * 128 + d0;
    float4 vf = *reinterpret_cast<const float4*>(vp);
    o0 = o0 * alpha + p * vf.x;
    o1 = o1 * alpha + p * vf.y;
    o2 = o2 * alpha + p * vf.z;
    o3 = o3 * alpha + p * vf.w;
    m = mn;
  }
  float inv = l > 0.f ? 1.f / l : 0.f;
  float* op = out + ((size_t)row * 24 + head) * 128 + d0;
  op[0] = o0 * inv; op[1] = o1 * inv; op[2] = o2 * inv; op[3] = o3 * inv;
}
void launch_df2_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc,
        torch::Tensor kb, torch::Tensor vb, torch::Tensor ctx_pos,
        torch::Tensor pos_buf, torch::Tensor out, int64_t B_, int64_t layer4_,
        int64_t window_) {
  dim3 grid(24, (unsigned)B_);
  df2_attn_kernel<<<grid, 32, 0, cur_stream()>>>(
      q.data_ptr<float>(), kc.data_ptr<float>(), vc.data_ptr<float>(),
      kb.data_ptr<float>(), vb.data_ptr<float>(),
      (const int32_t*)ctx_pos.data_ptr(), (const int32_t*)pos_buf.data_ptr(),
      out.data_ptr<float>(), (int)B_, (int)layer4_, (int)window_);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("int8_gemv_v2_mr_r2", &launch_int8_gemv_v2_mr_r2);
  m.def("int8_gemv_v2_mr_r2s", &launch_int8_gemv_v2_mr_r2s);
  m.def("int8_gemv_v2_mr_r2s512", &launch_int8_gemv_v2_mr_r2s512);
  m.def("int8_gemv_v2_mr_tiled", &launch_int8_gemv_v2_mr_tiled);
  m.def("int6_gemv_mr_tiled", &launch_int6_gemv_mr_tiled);
  m.def("int8_gemv_f32s_mr_tiled", &launch_int8_gemv_f32s_mr_tiled);
  m.def("ver_moe_make_groups", &launch_ver_moe_make_groups);
  m.def("ver_moe_group_row", &launch_ver_moe_group_row);
  m.def("ver_moe_group_row_low", &launch_ver_moe_group_row_low);
  m.def("ver_moe_group_row_high", &launch_ver_moe_group_row_high);
  m.def("raw_gemv_mr", &launch_raw_gemv_mr);
  m.def("router_topk10_m", &launch_router_topk10_m);
  m.def("ver_moe_t2_prefetch", &launch_ver_moe_t2_prefetch);
  m.def("ver_moe_gather_desc", &launch_ver_moe_gather_desc);
  m.def("prewht_sign", &launch_prewht_sign);
  m.def("gdp_step", &launch_gdp_step);
  m.def("gdp_scan", &launch_gdp_scan);
  m.def("dsa_scores", &launch_dsa_scores);
  m.def("dsa_topk_mask", &launch_dsa_topk_mask);
  m.def("sparse_mqa_attn", &launch_sparse_mqa_attn);
  m.def("int8_gemv", &launch_int8_gemv);
  m.def("int6_gemv", &launch_int6_gemv);
  m.def("nemo_lds64", &launch_nemo_lds64);
  m.def("nemo_lds64_mr", &launch_nemo_lds64_mr);
  m.def("nemo_lds64_mr_batch", &launch_nemo_lds64_mr_batch);
  m.def("nemo_lds64_mr_f32_high", &launch_nemo_lds64_mr_f32_high);
  m.def("rmsnorm_vec", &launch_rmsnorm_vec);
  m.def("clamped_relu2", &launch_clamped_relu2);
  m.def("wide_read", &launch_wide_read);
  m.def("wide_write", &launch_wide_write);
  m.def("nemo_lds64_w1_act", &launch_nemo_lds64_w1_act);
  m.def("nemo_lds64_w2_acc", &launch_nemo_lds64_w2_acc);
  m.def("nemo_lds64_row_batched", &launch_nemo_lds64_row_batched);
  m.def("nemo_lds64_w1_epi_batched", &launch_nemo_lds64_w1_epi_batched);
  m.def("nemo_lds64_w2_epi_batched", &launch_nemo_lds64_w2_epi_batched);
  m.def("prewht_batched_w2", &launch_prewht_batched_w2);
  m.def("moe_reduce_batched", &launch_moe_reduce_batched);
  m.def("wide_read_rmsnorm", &launch_wide_read_rmsnorm);
  m.def("moe_reduce_rmsnorm_batched", &launch_moe_reduce_rmsnorm_batched);
  m.def("wide_write_read_norm", &launch_wide_write_read_norm);
  m.def("router_topk10", &launch_router_topk10);
  m.def("wide_read_rmsnorm2", &launch_wide_read_rmsnorm2);
  m.def("broadcast3", &launch_broadcast3);
  m.def("layernorm_vec", &launch_layernorm_vec);
  m.def("kv_store_decode", &launch_kv_store_decode);
  m.def("dsa_scores_dyn", &launch_dsa_scores_dyn);
  m.def("dsa_scores_dyn_scaled", &launch_dsa_scores_dyn_scaled);
  m.def("dsa_topk_mask_dyn", &launch_dsa_topk_mask_dyn);
  m.def("dsa_topk_index_dyn", &launch_dsa_topk_index_dyn);
  m.def("sparse_mqa_attn_idx_dyn", &launch_sparse_mqa_attn_idx_dyn);
  m.def("sparse_mqa_attn_idx_split", &launch_sparse_mqa_attn_idx_split);
  m.def("sparse_mqa_attn_dyn", &launch_sparse_mqa_attn_dyn);
  m.def("sparse_mqa_attn_batch", &launch_sparse_mqa_attn_batch);
  m.def("wide_write2", &launch_wide_write2);
  m.def("nemo_lds64_row_batched_all", &launch_nemo_lds64_row_batched_all);
  m.def("nemo_lds64_row_batched_all_low", &launch_nemo_lds64_row_batched_all_low);
  m.def("nemo_lds64_row_batched_all_high", &launch_nemo_lds64_row_batched_all_high);
  m.def("nemo_lds64_w1_epi_batched_all", &launch_nemo_lds64_w1_epi_batched_all);
  m.def("nemo_lds64_w2_epi_batched_all", &launch_nemo_lds64_w2_epi_batched_all);
  m.def("int8_gemv_v2", &launch_int8_gemv_v2);
  m.def("raw_gemv", &launch_raw_gemv);
  m.def("router_topk10_fast", &launch_router_topk10_fast);
  m.def("gdp_step_fused", &launch_gdp_step_fused);
  m.def("moe_gather_desc", &launch_moe_gather_desc);
  m.def("moe_reduce_rmsnorm_batched_dev", &launch_moe_reduce_rmsnorm_batched_dev);
  m.def("wide_read_rmsnorm_pw", &launch_wide_read_rmsnorm_pw);
  m.def("wide_read_rmsnorm2_pw", &launch_wide_read_rmsnorm2_pw);
  m.def("wide_write_read_norm_pw", &launch_wide_write_read_norm_pw);
  m.def("clamped_relu2_pw", &launch_clamped_relu2_pw);
  m.def("int8_gemv_v2_wide", &launch_int8_gemv_v2_wide);
  m.def("int8_gemv_v2_mr", &launch_int8_gemv_v2_mr);
  m.def("int6_gemv_mr", &launch_int6_gemv_mr);
  m.def("int6_gemv_mr_v2", &launch_int6_gemv_mr_v2);
  m.def("int6_gemv_mr_var", &launch_int6_gemv_mr_var);
  m.def("int6_gemv_mr_short", &launch_int6_gemv_mr_short);
  m.def("half_fdot2_mr", &launch_half_fdot2_mr);
  m.def("df2_rmsnorm", &launch_df2_rmsnorm);
  m.def("df2_qknorm_rope", &launch_df2_qknorm_rope);
  m.def("df2_swiglu", &launch_df2_swiglu);
  m.def("int8_gemv_v2_mr_v2", &launch_int8_gemv_v2_mr_v2);
  m.def("quantize_rows_i8", &launch_quantize_rows_i8);
  m.def("int8_fdot2_mr", &launch_int8_fdot2_mr);
  m.def("int8_fdot2_mr_tiled", &launch_int8_fdot2_mr_tiled);
  m.def("int8_fdot2_mr_v2", &launch_int8_fdot2_mr_v2);
  m.def("df2_conv", &launch_df2_conv);
  m.def("df2_attn", &launch_df2_attn);
  m.def("int8_gemv_f32s_mr", &launch_int8_gemv_f32s_mr);
  m.def("moe_reduce_rmsnorm_multi", &launch_moe_reduce_rmsnorm_multi);
  m.def("ver_wide_read_rmsnorm", &launch_ver_wide_read_rmsnorm);
  m.def("ver_wide_read_rmsnorm_pw", &launch_ver_wide_read_rmsnorm_pw);
  m.def("ver_wide_read_rmsnorm2_pw", &launch_ver_wide_read_rmsnorm2_pw);
  m.def("ver_wide_write_read_norm_pw", &launch_ver_wide_write_read_norm_pw);
  m.def("prewht_sign_gather", &launch_prewht_sign_gather);
  m.def("gdp_step_fused_pw", &launch_gdp_step_fused_pw);
  m.def("gdp_step_fused_opt", &launch_gdp_step_fused_opt);
  m.def("gdp_step_fused_opt_pw", &launch_gdp_step_fused_opt_pw);
  m.def("gdp_step_fused_opt512", &launch_gdp_step_fused_opt512);
  m.def("gdp_step_fused_opt512_m", &launch_gdp_step_fused_opt512_m);
  m.def("gdp_step_fused_opt512_m_io", &launch_gdp_step_fused_opt512_m_io);
  m.def("gdp_step_fused_opt512_pw", &launch_gdp_step_fused_opt512_pw);
  m.def("prefill_dequant_int8_T_f16", &launch_prefill_dequant_int8_T_f16);
  m.def("prefill_dequant_int6_T_f16", &launch_prefill_dequant_int6_T_f16);
  m.def("prefill_wide_read_batch", &launch_prefill_wide_read_batch);
  m.def("prefill_wide_write_batch", &launch_prefill_wide_write_batch);
  m.def("prefill_rmsnorm_batch", &launch_prefill_rmsnorm_batch);
  m.def("prefill_clamp_relu2_batch", &launch_prefill_clamp_relu2_batch);
  m.def("prefill_moe_gather_prewht_f16", &launch_prefill_moe_gather_prewht_f16);
  m.def("prefill_act_prewht_f16", &launch_prefill_act_prewht_f16);
  m.def("prefill_moe_scatter_add", &launch_prefill_moe_scatter_add);
  m.def("prefill_gdp_conv_silu_inplace", &launch_prefill_gdp_conv_silu_inplace);
  m.def("prefill_gdp_prep_qk_inplace", &launch_prefill_gdp_prep_qk_inplace);
  m.def("prefill_gdp_decay_inplace", &launch_prefill_gdp_decay_inplace);
  m.def("prefill_gdp_beta_silu_inplace", &launch_prefill_gdp_beta_silu_inplace);
  m.def("prefill_gdp_scan_fast", &launch_prefill_gdp_scan_fast);
  m.def("prefill_gdp_out_norm_inplace", &launch_prefill_gdp_out_norm_inplace);
  m.def("prefill_split_f16_pair", &launch_prefill_split_f16_pair);
  m.def("prefill_moe_gather_prewht_f16_pair", &launch_prefill_moe_gather_prewht_f16_pair);
  m.def("prefill_act_prewht_f16_pair", &launch_prefill_act_prewht_f16_pair);
  m.def("prefill_dsa_topk", &launch_prefill_dsa_topk);
  m.def("prefill_dsa_attn_bf16", &launch_prefill_dsa_attn_bf16);
  m.def("prefill_moe_scatter_store", &launch_prefill_moe_scatter_store);
  m.def("prefill_moe_reduce10", &launch_prefill_moe_reduce10);
  m.def("prefill_gdp_conv_silu_out", &launch_prefill_gdp_conv_silu_out);
  m.def("prefill_moe_gather_prewht_sv_f16", &launch_prefill_moe_gather_prewht_sv_f16);
  m.def("prefill_moe_epi1_h128_clamp", &launch_prefill_moe_epi1_h128_clamp);
  m.def("prefill_moe_epi2_h128", &launch_prefill_moe_epi2_h128);
  m.def("prefill_moe_act_prewht_sv_had2048", &launch_prefill_moe_act_prewht_sv_had2048);
}
