// exp167 Qwen4 prefill fast paths:
//  * single-BF16-weight strided batched expert GEMM (modes 0/1) for MoE;
//  * FP16 single-term expert/dense helpers (dequant, gather, pre-WHT, strided GEMM);
//  * host-only rocBLAS launchers (no device kernels beyond the FP16 helpers).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <rocblas/rocblas.h>

#define QPF_DEV __device__ __forceinline__

QPF_DEV uint32_t qpf_thash(uint32_t W) {
  uint32_t h = W * 0x2C1B3C6Du;
  h ^= (h >> 16);
  return h;
}
QPF_DEV uint32_t qpf_ds_prev(uint32_t v, int lane) {
  return (uint32_t)__builtin_amdgcn_ds_bpermute((((lane - 1) & 31) << 2), v);
}
QPF_DEV uint16_t qpf_f16_from_f32(float f) {
  __half h = __float2half_rn(f);
  return *reinterpret_cast<uint16_t*>(&h);
}
template<int K>
QPF_DEV void qpf_load_lane_words(const uint32_t* __restrict__ p, uint32_t w[K]) {
  if constexpr (K == 4) {
    uint4 v = *reinterpret_cast<const uint4*>(p);
    w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
  } else if constexpr (K == 8) {
    uint4 v0 = *reinterpret_cast<const uint4*>(p);
    uint4 v1 = *reinterpret_cast<const uint4*>(p + 4);
    w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
    w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
  } else {
    #pragma unroll
    for (int j = 0; j < K; j++) w[j] = p[j];
  }
}
template<int K>
QPF_DEV uint32_t qpf_extract_col_seg(const uint32_t w[K], int c) {
  constexpr int BP = 4 * K;
  constexpr uint32_t MASKBP = (BP == 32) ? 0xFFFFFFFFu : ((1u << BP) - 1u);
  int bit = c * BP;
  int wi = bit >> 5;
  int off = bit & 31;
  uint32_t val = w[wi] >> off;
  if (off && wi + 1 < K) val |= w[wi + 1] << (32 - off);
  return val & MASKBP;
}
template<int LOGN>
QPF_DEV void qpf_emit_pair_fl(uint32_t W, const float* __restrict__ mag, float& e0, float& e1) {
  uint32_t h = W * 0x2C1B3C6Du;
  h ^= (h >> 16);
  uint32_t m0, m1;
  if constexpr (LOGN == 7) {
    m0 = (h >> 24) & 0x7Fu; m1 = (h >> 16) & 0x7Fu;
  } else {
    m0 = ((h >> 21) & 0x3F8u) | ((h >> 13) & 7u);
    m1 = ((h >> 13) & 0x3F8u) | ((h >> 10) & 7u);
  }
  uint32_t v0 = __float_as_uint(mag[m0]) ^ (h & 0x80000000u);
  uint32_t v1 = __float_as_uint(mag[m1]) ^ ((h << 8) & 0x80000000u);
  e0 = __uint_as_float(v0); e1 = __uint_as_float(v1);
}

template<int NW16>
QPF_DEV void qpf_load_frac_lane(const uint16_t* __restrict__ p, uint64_t b[3]) {
  uint64_t x0 = 0, x1 = 0, x2 = 0;
  #pragma unroll
  for (int i = 0; i < NW16; i++) {
    uint64_t v = (uint64_t)p[i];
    if (i < 4) x0 |= v << (16 * i);
    else if (i < 8) x1 |= v << (16 * (i - 4));
    else x2 |= v << (16 * (i - 8));
  }
  b[0] = x0; b[1] = x1; b[2] = x2;
}
QPF_DEV void qpf_frac_prev_tb(const uint64_t b[3], uint64_t pb[3], int lane) {
  uint32_t src = ((lane - 1) & 31) << 2;
  #pragma unroll
  for (int k = 0; k < 3; k++) {
    uint32_t lo = (uint32_t)b[k], hi = (uint32_t)(b[k] >> 32);
    uint32_t olo = (uint32_t)__builtin_amdgcn_ds_bpermute(src, lo);
    uint32_t ohi = (uint32_t)__builtin_amdgcn_ds_bpermute(src, hi);
    pb[k] = ((uint64_t)ohi << 32) | (uint64_t)olo;
  }
}
QPF_DEV uint32_t qpf_frac_get_seg(const uint64_t b[3], int bitpos, int BP) {
  int wi = bitpos >> 6; int off = bitpos & 63;
  uint64_t v = b[wi] >> off;
  if (off + BP > 64) v |= b[wi + 1] << (64 - off);
  return (uint32_t)(v & ((BP == 32) ? 0xFFFFFFFFull : ((1ull << BP) - 1ull)));
}

template<int K0, int K1, int L, int LOGN, int TBMODE>
__global__ void __launch_bounds__(256) dequant_col256_f16_frac_kernel(
        const uint16_t* __restrict__ packed, uint16_t* __restrict__ outT,
        const float* __restrict__ lut_mag, int M, int N,
        const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ packed_offs) {
  constexpr int BP = 2 * (K0 + K1);
  constexpr int NW16 = (8 * BP) / 16;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int tr = blockIdx.x;
  int ncg = N >> 3;
  int cg = blockIdx.y * 8 + warp;
  if (cg >= ncg) return;
  int bz = blockIdx.z;
  if (expert_ids) {
    packed += (size_t)2 * packed_offs[expert_ids[bz]];
    outT += (size_t)bz * N * M;
  }
  const uint16_t* p = packed + (((size_t)tr * ncg + cg) * 32 + lane) * NW16;
  uint64_t b[3], pb[3];
  qpf_load_frac_lane<NW16>(p, b);
  if constexpr (TBMODE == 2) {
    qpf_frac_prev_tb(b, pb, lane);
  } else {
    if (lane > 0) qpf_load_frac_lane<NW16>(p - NW16, pb);
    else { pb[0] = 0ull; pb[1] = 0ull; pb[2] = 0ull; }
  }
  int row0 = tr * 256 + lane * 8;
  int col0 = cg * 8;
  #pragma unroll
  for (int c = 0; c < 8; c++) {
    uint32_t seg = qpf_frac_get_seg(b, c * BP, BP);
    uint32_t pseg = qpf_frac_get_seg(pb, c * BP, BP);
    uint32_t bits = (uint32_t)(((uint64_t)seg << L) | (pseg >> (BP - L)));
    uint32_t Wd0 = (bits >> 0) & ((1u << (L + K0)) - 1u);
    uint32_t Wd1 = (bits >> K0) & ((1u << (L + K1)) - 1u);
    uint32_t Wd2 = (bits >> (K0 + K1)) & ((1u << (L + K0)) - 1u);
    uint32_t Wd3 = (bits >> (2 * K0 + K1)) & ((1u << (L + K1)) - 1u);
    uint16_t b8[8];
    float e0, e1;
    qpf_emit_pair_fl<LOGN>(Wd0, lut_mag, e0, e1);
    b8[0] = qpf_f16_from_f32(e0); b8[1] = qpf_f16_from_f32(e1);
    qpf_emit_pair_fl<LOGN>(Wd1, lut_mag, e0, e1);
    b8[2] = qpf_f16_from_f32(e0); b8[3] = qpf_f16_from_f32(e1);
    qpf_emit_pair_fl<LOGN>(Wd2, lut_mag, e0, e1);
    b8[4] = qpf_f16_from_f32(e0); b8[5] = qpf_f16_from_f32(e1);
    qpf_emit_pair_fl<LOGN>(Wd3, lut_mag, e0, e1);
    b8[6] = qpf_f16_from_f32(e0); b8[7] = qpf_f16_from_f32(e1);
    uint4 pack = make_uint4(
      (uint32_t)b8[0] | ((uint32_t)b8[1] << 16),
      (uint32_t)b8[2] | ((uint32_t)b8[3] << 16),
      (uint32_t)b8[4] | ((uint32_t)b8[5] << 16),
      (uint32_t)b8[6] | ((uint32_t)b8[7] << 16));
    *reinterpret_cast<uint4*>(outT + (size_t)(col0 + c) * M + row0) = pack;
  }
}

template<int K, int L, int LOGN, int TBMODE>
__global__ void __launch_bounds__(256) dequant_col256_f16_kernel(
        const uint32_t* __restrict__ packed, uint16_t* __restrict__ outT,
        const float* __restrict__ lut_mag, int M, int N,
        const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ packed_offs) {
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int tr = blockIdx.x;
  int ncg = N >> 3;
  int cg = blockIdx.y * 8 + warp;
  if (cg >= ncg) return;
  int bz = blockIdx.z;
  if (expert_ids) {
    packed += (size_t)packed_offs[expert_ids[bz]];
    outT += (size_t)bz * N * M;
  }
  const uint32_t* p = packed + ((size_t)tr * ncg + cg) * 32 * K + lane * K;
  uint32_t w[K]; qpf_load_lane_words<K>(p, w);
  uint32_t pw[K];
  if constexpr (TBMODE == 2) {
    #pragma unroll
    for (int j = 0; j < K; j++) pw[j] = qpf_ds_prev(w[j], lane);
  } else if (lane > 0) {
    qpf_load_lane_words<K>(p - K, pw);
  } else {
    #pragma unroll
    for (int j = 0; j < K; j++) pw[j] = 0;
  }
  int row0 = tr * 256 + lane * 8;
  int col0 = cg * 8;
  #pragma unroll
  for (int c = 0; c < 8; c++) {
    uint32_t segv = qpf_extract_col_seg<K>(w, c);
    uint32_t prev = qpf_extract_col_seg<K>(pw, c);
    uint64_t bits64 = 0; uint32_t bits32 = 0;
    if constexpr (BP + L <= 32) bits32 = ((uint32_t)segv << L) | (prev >> (BP - L));
    else bits64 = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
    uint16_t b[8];
    #pragma unroll
    for (int sl = 0; sl < 4; sl++) {
      uint32_t Wd;
      if constexpr (BP + L <= 32) Wd = (bits32 >> (sl * K)) & WMASK;
      else Wd = (uint32_t)((bits64 >> (sl * K)) & (uint64_t)WMASK);
      float e0, e1; qpf_emit_pair_fl<LOGN>(Wd, lut_mag, e0, e1);
      b[sl * 2 + 0] = qpf_f16_from_f32(e0);
      b[sl * 2 + 1] = qpf_f16_from_f32(e1);
    }
    uint4 pack = make_uint4(
      (uint32_t)b[0] | ((uint32_t)b[1] << 16),
      (uint32_t)b[2] | ((uint32_t)b[3] << 16),
      (uint32_t)b[4] | ((uint32_t)b[5] << 16),
      (uint32_t)b[6] | ((uint32_t)b[7] << 16));
    *reinterpret_cast<uint4*>(outT + (size_t)(col0 + c) * M + row0) = pack;
  }
}

void launch_dequant_col256_f16_batch(torch::Tensor packed, torch::Tensor outT,
        torch::Tensor expert_ids, torch::Tensor packed_offs,
        int64_t M_, int64_t N_, int64_t k_, int64_t L_, int64_t logn_,
        torch::Tensor lut_mag, int64_t tb_mode_, int64_t k_alt_) {
  int M = (int)M_, N = (int)N_, k = (int)k_, L = (int)L_, logn = (int)logn_, tb = (int)tb_mode_;
  int k_alt = (int)k_alt_;
  int B = (int)expert_ids.numel();
  TORCH_CHECK(expert_ids.scalar_type() == at::kInt && packed_offs.scalar_type() == at::kInt,
              "batch expert_ids/packed_offs must be int32");
  TORCH_CHECK((int64_t)B * (int64_t)N * (int64_t)M <= outT.numel(), "batch outT too small");
  if (B <= 0) return;
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* pk = (const uint32_t*)packed.data_ptr();
  uint16_t* out = (uint16_t*)outT.data_ptr();
  const float* lut = lut_mag.data_ptr<float>();
  const int32_t* eids = expert_ids.data_ptr<int32_t>();
  const int32_t* poffs = packed_offs.data_ptr<int32_t>();
  int ntr = M / 256; int gy = ((N / 8) + 7) / 8;
  dim3 grid(ntr, gy, B);
  if (k_alt > 0) {
    const uint16_t* pk16 = (const uint16_t*)packed.data_ptr();
    #define QPF_DQFB(K0_, K1_, L_, LOGN_, TB_) if (k == K0_ && k_alt == K1_ && L == L_ && logn == LOGN_ && tb == TB_) { \
      dequant_col256_f16_frac_kernel<K0_, K1_, L_, LOGN_, TB_><<<grid, 256, 0, st>>>(pk16, out, lut, M, N, eids, poffs); return; }
    QPF_DQFB(4, 5, 10, 10, 2) QPF_DQFB(5, 6, 10, 10, 2)
    QPF_DQFB(4, 5, 10, 10, 0) QPF_DQFB(5, 6, 10, 10, 0)
    #undef QPF_DQFB
    TORCH_CHECK(false, "unsupported dequant_col256_f16 fractional config");
  }
  #define QPF_DQF(K_, L_, LOGN_, TB_) if (k == K_ && L == L_ && logn == LOGN_ && tb == TB_) { \
    dequant_col256_f16_kernel<K_, L_, LOGN_, TB_><<<grid, 256, 0, st>>>(pk, out, lut, M, N, eids, poffs); return; }
  QPF_DQF(8, 8, 10, 0) QPF_DQF(8, 8, 10, 2)
  QPF_DQF(4, 10, 7, 0) QPF_DQF(4, 10, 7, 2)
  QPF_DQF(5, 9, 10, 0) QPF_DQF(5, 9, 10, 2)
  QPF_DQF(6, 8, 10, 0) QPF_DQF(6, 8, 10, 2)
  QPF_DQF(7, 8, 10, 0) QPF_DQF(7, 8, 10, 2)
  #undef QPF_DQF
  TORCH_CHECK(false, "unsupported dequant_col256_f16 config");
}

__global__ void __launch_bounds__(256) gather_f16_block_kernel(
        const float* __restrict__ B, const int32_t* __restrict__ sorted_tok,
        const int32_t* __restrict__ counts_slab, const int32_t* __restrict__ offs_slab,
        const int32_t* __restrict__ eids, const float* __restrict__ sv_all,
        uint16_t* __restrict__ out_block, int row_start, int mc, int N) {
  int j = blockIdx.x, b = blockIdx.y;
  int row = b * mc + j;
  uint16_t* o = out_block + (size_t)row * N;
  int cnt = counts_slab[b];
  if (j >= cnt) {
    for (int i = threadIdx.x; i < N; i += 256) o[i] = 0;
    return;
  }
  int start = (b == 0) ? 0 : offs_slab[b - 1];
  int srow = row_start + start + j;
  int tok = sorted_tok[srow], e = eids[b];
  const float* br = B + (size_t)tok * N;
  const float* sr = sv_all + (size_t)e * N;
  for (int i = threadIdx.x; i < N; i += 256) {
    float v = br[i] * sr[i];
    o[i] = qpf_f16_from_f32(v);
  }
}

__global__ void __launch_bounds__(256) prewht_f16_block_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv_all, const int32_t* __restrict__ counts_slab,
        const int32_t* __restrict__ eids, uint16_t* __restrict__ out_block, int mc) {
  __shared__ float s[512];
  int j = blockIdx.x, b = blockIdx.y;
  int row = b * mc + j;
  uint16_t* o = out_block + (size_t)row * 512;
  int cnt = counts_slab[b];
  if (j >= cnt) {
    for (int i = threadIdx.x; i < 512; i += 256) o[i] = 0;
    return;
  }
  int e = eids[b];
  const float* xr = x + (size_t)row * 512;
  for (int i = threadIdx.x; i < 512; i += 256) s[i] = xr[i] * din[i];
  __syncthreads();
  for (int step = 1; step < 512; step <<= 1) {
    for (int i = threadIdx.x; i < 512; i += 256) {
      if ((i & step) == 0) { float a = s[i], b2 = s[i | step]; s[i] = a + b2; s[i | step] = a - b2; }
    }
    __syncthreads();
  }
  float sc = rsqrtf(512.0f);
  const float* sv = sv_all + (size_t)e * 512;
  for (int i = threadIdx.x; i < 512; i += 256) o[i] = qpf_f16_from_f32(s[i] * sc * sv[i]);
}

template<int BLK, int TH>
__global__ void __launch_bounds__(TH) prewht_f16_dense_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv, uint16_t* __restrict__ out, int N) {
  __shared__ float s[BLK];
  int row = blockIdx.x, base = blockIdx.y * BLK, tid = threadIdx.x;
  for (int i = tid; i < BLK; i += TH) {
    float v = x[(size_t)row * N + base + i];
    if (din) v *= din[base + i];
    s[i] = v;
  }
  __syncthreads();
  for (int step = 1; step < BLK; step <<= 1) {
    for (int i = tid; i < BLK; i += TH) {
      if ((i & step) == 0) { float a = s[i], b2 = s[i | step]; s[i] = a + b2; s[i | step] = a - b2; }
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)BLK);
  for (int i = tid; i < BLK; i += TH) {
    float v = s[i] * sc;
    if (sv) v *= sv[base + i];
    out[(size_t)row * N + base + i] = qpf_f16_from_f32(v);
  }
}

static rocblas_handle qpf16_handle() {
  static rocblas_handle h = nullptr;
  if (!h) {
    rocblas_status st = rocblas_create_handle(&h);
    TORCH_CHECK(st == rocblas_status_success, "qpf16 rocblas_create_handle failed");
    rocblas_set_pointer_mode(h, rocblas_pointer_mode_host);
  }
  return h;
}

void launch_prefill_moe_gemm_bf16_single(torch::Tensor A_block, torch::Tensor W_single,
        torch::Tensor D, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_,
        int64_t mode_) {
  rocblas_handle h = qpf16_handle();
  rocblas_set_stream(h, at::cuda::getCurrentCUDAStream().stream());
  int B = (int)B_, mc = (int)mc_, K = (int)K_, Nout = (int)Nout_, mode = (int)mode_;
  TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 or 1");
  int N = (mode == 0) ? mc : 2 * mc;
  rocblas_stride sa = (rocblas_stride)2 * mc * K;
  rocblas_stride sw = (rocblas_stride)K * Nout;
  rocblas_stride sd = (rocblas_stride)N * Nout;
  float alpha = 1.0f, beta = 0.0f;
  rocblas_status st = rocblas_gemm_strided_batched_ex(h,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)Nout, (rocblas_int)N, (rocblas_int)K, &alpha,
      W_single.data_ptr(), rocblas_datatype_bf16_r, (rocblas_int)Nout, sw,
      A_block.data_ptr(), rocblas_datatype_bf16_r, (rocblas_int)K, sa,
      &beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(st == rocblas_status_success, "prefill_moe_gemm_bf16_single failed ", (int)st);
}

void launch_prefill_moe_gemm_f16_single(torch::Tensor A_block, torch::Tensor W_single,
        torch::Tensor D, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_) {
  rocblas_handle h = qpf16_handle();
  rocblas_set_stream(h, at::cuda::getCurrentCUDAStream().stream());
  int B = (int)B_, mc = (int)mc_, K = (int)K_, Nout = (int)Nout_;
  rocblas_stride sa = (rocblas_stride)mc * K;
  rocblas_stride sw = (rocblas_stride)K * Nout;
  rocblas_stride sd = (rocblas_stride)mc * Nout;
  float alpha = 1.0f, beta = 0.0f;
  rocblas_status st = rocblas_gemm_strided_batched_ex(h,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)Nout, (rocblas_int)mc, (rocblas_int)K, &alpha,
      W_single.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)Nout, sw,
      A_block.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)K, sa,
      &beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(st == rocblas_status_success, "prefill_moe_gemm_f16_single failed ", (int)st);
}

void launch_prefill_moe_gather_f16_block(torch::Tensor B, torch::Tensor sorted_tok,
        torch::Tensor counts_slab, torch::Tensor offs_slab, torch::Tensor eids,
        torch::Tensor sv_all, torch::Tensor out_block, int64_t row_start, int64_t mc,
        int64_t N_) {
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc, (unsigned)eids.numel());
  gather_f16_block_kernel<<<grid, 256, 0, st>>>(B.data_ptr<float>(),
      sorted_tok.data_ptr<int32_t>(), counts_slab.data_ptr<int32_t>(),
      offs_slab.data_ptr<int32_t>(), eids.data_ptr<int32_t>(), sv_all.data_ptr<float>(),
      (uint16_t*)out_block.data_ptr(), (int)row_start, (int)mc, (int)N_);
}

void launch_prefill_moe_prewht_f16_block(torch::Tensor x, torch::Tensor din,
        torch::Tensor sv_all, torch::Tensor counts_slab, torch::Tensor eids,
        torch::Tensor out_block, int64_t mc) {
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc, (unsigned)eids.numel());
  prewht_f16_block_kernel<<<grid, 256, 0, st>>>(x.data_ptr<float>(),
      din.data_ptr<float>(), sv_all.data_ptr<float>(), counts_slab.data_ptr<int32_t>(),
      eids.data_ptr<int32_t>(), (uint16_t*)out_block.data_ptr(), (int)mc);
}

void launch_prefill_prewht_f16_single(torch::Tensor x, torch::Tensor din,
        torch::Tensor sv, torch::Tensor out, int64_t blk_) {
  int T = (int)x.size(0), N = (int)x.size(1), blk = (int)blk_;
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  const float* dp = din.numel() ? din.data_ptr<float>() : nullptr;
  const float* sp = sv.numel() ? sv.data_ptr<float>() : nullptr;
  uint16_t* op = (uint16_t*)out.data_ptr();
  dim3 grid(T, N / blk);
  if (blk == 512) prewht_f16_dense_kernel<512, 128><<<grid, 128, 0, st>>>(x.data_ptr<float>(), dp, sp, op, N);
  else if (blk == 2048) prewht_f16_dense_kernel<2048, 256><<<grid, 256, 0, st>>>(x.data_ptr<float>(), dp, sp, op, N);
  else TORCH_CHECK(false, "unsupported prewht_f16_single blk");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dequant_col256_f16_batch", &launch_dequant_col256_f16_batch);
  m.def("prefill_moe_gather_f16_block", &launch_prefill_moe_gather_f16_block);
  m.def("prefill_moe_prewht_f16_block", &launch_prefill_moe_prewht_f16_block);
  m.def("prefill_prewht_f16_single", &launch_prefill_prewht_f16_single);
  m.def("prefill_moe_gemm_bf16_single", &launch_prefill_moe_gemm_bf16_single);
  m.def("prefill_moe_gemm_f16_single", &launch_prefill_moe_gemm_f16_single);
}
