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
  float acc = 0.0f;
  int ngrp = N >> 3;
  for (int g = lane; g < ngrp; g += 32) {
    const uint8_t* b = pr + g * 6;
    uint64_t v = (uint64_t)b[0] | ((uint64_t)b[1] << 8) | ((uint64_t)b[2] << 16) |
                 ((uint64_t)b[3] << 24) | ((uint64_t)b[4] << 32) | ((uint64_t)b[5] << 40);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      int q = (int)((v >> (i * 6)) & 63u);
      if (q >= 32) q -= 64;
      float w = bf16_round_f((float)q * sc);
      acc = fmaf(w, x[g * 8 + i], acc);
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
  #define NLDSB(KK, LL, RR) if (k_ == KK && L_ == LL && MR_ == RR) return nemo_lds64_mr_batch_t<KK, LL, RR>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn, ng);
  #define NLDSB2(KK, LL) NLDSB(KK, LL, 2) NLDSB(KK, LL, 4) NLDSB(KK, LL, 8)
  NLDSB2(4, 10) NLDSB2(5, 9) NLDSB2(6, 8)
  #undef NLDSB2
  #undef NLDSB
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
  #define NLDS1(KK, LL) if (k_ == KK && L_ == LL) return nemo_lds64_row_t<KK, LL>(packed, su, xrot, svec, dout, y, part, tab, M, N, sk, (int)gridn);
  NLDS1(4, 10) NLDS1(5, 9) NLDS1(6, 8)
  #undef NLDS1
  TORCH_CHECK(false, "nemo_lds64 unsupported k/L");
}

void launch_nemo_lds64_mr(torch::Tensor packed, torch::Tensor su, torch::Tensor xp,
    torch::Tensor dout, torch::Tensor y, torch::Tensor part, torch::Tensor tab,
    int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t MR_, int64_t sk_, int64_t gridn) {
  int M = (int)M_, N = (int)N_, sk = (int)sk_;
  #define NLDSM(KK, LL, RR) if (k_ == KK && L_ == LL && MR_ == RR) return nemo_lds64_mr_t<KK, LL, RR>(packed, su, xp, dout, y, part, tab, M, N, sk, (int)gridn);
  #define NLDSK(KK, LL) NLDSM(KK, LL, 2) NLDSM(KK, LL, 4) NLDSM(KK, LL, 8)
  NLDSK(4, 10) NLDSK(5, 9) NLDSK(6, 8)
  #undef NLDSK
  #undef NLDSM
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

template<int K, int L>
void nemo_lds64_w1_act_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn, float clamp_scale) {
  int total = (M / 256) * sk; hipStream_t st = cur_stream();
  nemo_lds64_row_kernel<K, L><<<gridn, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
      part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M + 127) / 128, 1);
  nemo_lds64_epi_relu2_kernel<<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk, clamp_scale);
}
void launch_nemo_lds64_w1_act(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
    torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_,
    int64_t gridn, double clamp_scale) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  #define NW1(KK,LL) if(k_==KK && L_==LL) return nemo_lds64_w1_act_t<KK,LL>(packed,su,xrot,svec,dout,y,part,tab,M,N,sk,(int)gridn,(float)clamp_scale);
  NW1(4,10) NW1(5,9) NW1(6,8)
  #undef NW1
  TORCH_CHECK(false, "nemo_lds64_w1_act unsupported k/L");
}
template<int K, int L>
void nemo_lds64_w2_acc_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor zacc, torch::Tensor part,
    torch::Tensor tab, int M, int N, int sk, int gridn, float alpha, int add_flag) {
  int total = (M / 256) * sk; hipStream_t st = cur_stream();
  nemo_lds64_row_kernel<K, L><<<gridn, 256, 0, st>>>(
      (const uint32_t*)packed.data_ptr(), xrot.data_ptr<float>(), svec.data_ptr<float>(),
      part.data_ptr<float>(), M, N, sk, total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M + 127) / 128, 1);
  nemo_lds64_epi_acc_kernel<<<eg, 128, 0, st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), zacc.data_ptr<float>(), M, sk, alpha, add_flag);
}
void launch_nemo_lds64_w2_acc(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor dout, torch::Tensor zacc, torch::Tensor part,
    torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_,
    int64_t gridn, double alpha, int64_t add_flag) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  #define NW2(KK,LL) if(k_==KK && L_==LL) return nemo_lds64_w2_acc_t<KK,LL>(packed,su,xrot,svec,dout,zacc,part,tab,M,N,sk,(int)gridn,(float)alpha,(int)add_flag);
  NW2(4,10) NW2(5,9) NW2(6,8)
  #undef NW2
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
  __shared__ float buf[2048];
  int t = blockIdx.z; int chunk = blockIdx.x;
  const int64_t* d = desc + t * NEMO_DESC_STRIDE;
  const float* x = desc_f(d, 6);
  float* out = desc_fw(d, 10);
  int base = chunk * blk; int tid = threadIdx.x;
  for (int i = tid; i < blk; i += 256) buf[i] = x[base + i] * signs[base + i];
  __syncthreads();
  for (int stage = 1; stage < blk; stage <<= 1) {
    for (int p = tid; p < (blk >> 1); p += 256) {
      int g = p / stage; int off = p - g * stage; int i0 = g * (stage << 1) + off; int i1 = i0 + stage;
      float a = buf[i0], b = buf[i1]; buf[i0] = a + b; buf[i1] = a - b;
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)blk);
  for (int i = tid; i < blk; i += 256) out[base + i] = buf[i] * sc;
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
void launch_nemo_lds64_row_batched(torch::Tensor desc, int64_t zoff, int64_t doff, int64_t ng,
    int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_, int64_t gridn, torch::Tensor tab) {
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  #define NRB(KK,LL) if(k_==KK && L_==LL) return nemo_lds64_row_batched_t<KK,LL>(desc,(int)zoff,(int)doff,(int)ng,M,N,sk,(int)gridn,tab);
  NRB(4,10) NRB(5,9) NRB(6,8)
  #undef NRB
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
__global__ void __launch_bounds__(256) wide_read_rmsnorm_kernel(
    const float* __restrict__ streams, const float* __restrict__ logit,
    const float* __restrict__ weight, float* __restrict__ out, int N, float eps) {
  __shared__ float buf[4096];
  __shared__ float red[256];
  float a0 = sigmoid_f(logit[0]), a1 = sigmoid_f(logit[1]), a2 = sigmoid_f(logit[2]);
  int tid = threadIdx.x;
  float ss = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float v = a0 * streams[i] + a1 * streams[N + i] + a2 * streams[2 * N + i];
    buf[i] = v; ss += v * v;
  }
  red[tid] = ss; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 256) out[i] = buf[i] * inv * weight[i];
}

__global__ void __launch_bounds__(256) moe_reduce_rmsnorm_batched_kernel(
    const int64_t* __restrict__ desc, int nexp, int M,
    const float* __restrict__ weight, float* __restrict__ out, float eps,
    float a0, float a1, float a2, float a3, float a4,
    float a5, float a6, float a7, float a8, float a9) {
  __shared__ float buf[1024];
  __shared__ float red[256];
  float aa[10] = {a0,a1,a2,a3,a4,a5,a6,a7,a8,a9};
  int tid = threadIdx.x;
  float ss = 0.0f;
  for (int row = tid; row < M; row += 256) {
    float acc = 0.f;
    for (int e = 0; e < nexp; e++) {
      const int64_t* d = desc + e * NEMO_DESC_STRIDE;
      const float* y = desc_f(d, 14);
      acc += aa[e] * y[row];
    }
    buf[row] = acc; ss += acc * acc;
  }
  red[tid] = ss; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)M + eps);
  for (int row = tid; row < M; row += 256) out[row] = buf[row] * inv * weight[row];
}
void launch_wide_read_rmsnorm(torch::Tensor streams, torch::Tensor logit,
    torch::Tensor weight, torch::Tensor out, int64_t N, double eps) {
  wide_read_rmsnorm_kernel<<<1, 256, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit.data_ptr<float>(), weight.data_ptr<float>(),
      out.data_ptr<float>(), (int)N, (float)eps);
}
void launch_moe_reduce_rmsnorm_batched(torch::Tensor desc, int64_t nexp, int64_t M,
    torch::Tensor weight, torch::Tensor out, double eps, std::vector<double> alphas) {
  float a[10] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
  int na = (int)alphas.size(); if (na > 10) na = 10;
  for (int i = 0; i < na; i++) a[i] = (float)alphas[i];
  moe_reduce_rmsnorm_batched_kernel<<<1, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)nexp, (int)M, weight.data_ptr<float>(),
      out.data_ptr<float>(), (float)eps,
      a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9]);
}


__global__ void __launch_bounds__(256) wide_write_read_norm_kernel(
    const float* __restrict__ streams, const float* __restrict__ update,
    const float* __restrict__ wlogit, const float* __restrict__ rlogit,
    const float* __restrict__ flogit, const float* __restrict__ weight,
    float* __restrict__ out_streams, float* __restrict__ out_norm,
    int N, float max_forget, float eps) {
  __shared__ float buf[4096];
  __shared__ float red[256];
  int tid = threadIdx.x;
  float w0 = 2.0f * sigmoid_f(wlogit[0]), w1 = 2.0f * sigmoid_f(wlogit[1]),
        w2 = 2.0f * sigmoid_f(wlogit[2]);
  float g0 = 1.0f - max_forget * sigmoid_f(-rlogit[0]);
  float g1 = 1.0f - max_forget * sigmoid_f(-rlogit[1]);
  float g2 = 1.0f - max_forget * sigmoid_f(-rlogit[2]);
  float a0 = sigmoid_f(flogit[0]), a1 = sigmoid_f(flogit[1]), a2 = sigmoid_f(flogit[2]);
  float ss = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float u = update[i];
    float s0 = g0 * streams[i] + w0 * u;
    float s1 = g1 * streams[N + i] + w1 * u;
    float s2 = g2 * streams[2 * N + i] + w2 * u;
    out_streams[i] = s0; out_streams[N + i] = s1; out_streams[2 * N + i] = s2;
    float v = a0 * s0 + a1 * s1 + a2 * s2;
    buf[i] = v; ss += v * v;
  }
  red[tid] = ss; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) red[tid] += red[tid + s];
    __syncthreads();
  }
  float inv = rsqrtf(red[0] / (float)N + eps);
  for (int i = tid; i < N; i += 256) out_norm[i] = buf[i] * inv * weight[i];
}
void launch_wide_write_read_norm(torch::Tensor streams, torch::Tensor update,
    torch::Tensor wlogit, torch::Tensor rlogit, torch::Tensor flogit,
    torch::Tensor weight, torch::Tensor out_streams, torch::Tensor out_norm,
    int64_t N, double max_forget, double eps) {
  wide_write_read_norm_kernel<<<1, 256, 0, cur_stream()>>>(
      streams.data_ptr<float>(), update.data_ptr<float>(), wlogit.data_ptr<float>(),
      rlogit.data_ptr<float>(), flogit.data_ptr<float>(), weight.data_ptr<float>(),
      out_streams.data_ptr<float>(), out_norm.data_ptr<float>(), (int)N,
      (float)max_forget, (float)eps);
}


// exp155d fused router: sigmoid + bias + deterministic top-10 + normalized routed weights
__global__ void __launch_bounds__(256) router_topk10_kernel(
    const float* __restrict__ logits, const float* __restrict__ biases,
    int64_t* __restrict__ idx_out, float* __restrict__ w_out, float scale) {
  __shared__ float raw[512];
  __shared__ float sel[512];
  __shared__ float rv[256];
  __shared__ int ri[256];
  __shared__ int top[10];
  int tid = threadIdx.x;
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
    rv[tid] = bv; ri[tid] = bi; __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
      if (tid < s) {
        float ov = rv[tid + s]; int oi = ri[tid + s];
        if (ov > rv[tid] || (ov == rv[tid] && oi < ri[tid])) { rv[tid] = ov; ri[tid] = oi; }
      }
      __syncthreads();
    }
    if (tid == 0) {
      int win = ri[0]; top[k] = win; sel[win] = -1e30f; idx_out[k] = (int64_t)win;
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


__global__ void __launch_bounds__(256) wide_read_rmsnorm2_kernel(
    const float* __restrict__ streams,
    const float* __restrict__ logit1, const float* __restrict__ weight1,
    const float* __restrict__ logit2, const float* __restrict__ weight2,
    float* __restrict__ out1, float* __restrict__ out2, int N, float eps) {
  __shared__ float buf1[3072];
  __shared__ float buf2[3072];
  __shared__ float red1[256];
  __shared__ float red2[256];
  int tid = threadIdx.x;
  float a0 = sigmoid_f(logit1[0]), a1 = sigmoid_f(logit1[1]), a2 = sigmoid_f(logit1[2]);
  float b0 = sigmoid_f(logit2[0]), b1 = sigmoid_f(logit2[1]), b2 = sigmoid_f(logit2[2]);
  float s1 = 0.0f, s2 = 0.0f;
  for (int i = tid; i < N; i += 256) {
    float x0 = streams[i], x1 = streams[N + i], x2 = streams[2 * N + i];
    float v1 = a0 * x0 + a1 * x1 + a2 * x2;
    float v2 = b0 * x0 + b1 * x1 + b2 * x2;
    buf1[i] = v1; buf2[i] = v2; s1 += v1 * v1; s2 += v2 * v2;
  }
  red1[tid] = s1; red2[tid] = s2; __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (tid < s) { red1[tid] += red1[tid + s]; red2[tid] += red2[tid + s]; }
    __syncthreads();
  }
  float inv1 = rsqrtf(red1[0] / (float)N + eps);
  float inv2 = rsqrtf(red2[0] / (float)N + eps);
  for (int i = tid; i < N; i += 256) {
    out1[i] = buf1[i] * inv1 * weight1[i];
    out2[i] = buf2[i] * inv2 * weight2[i];
  }
}
void launch_wide_read_rmsnorm2(torch::Tensor streams, torch::Tensor logit1,
    torch::Tensor weight1, torch::Tensor logit2, torch::Tensor weight2,
    torch::Tensor out1, torch::Tensor out2, int64_t N, double eps) {
  wide_read_rmsnorm2_kernel<<<1, 256, 0, cur_stream()>>>(
      streams.data_ptr<float>(), logit1.data_ptr<float>(), weight1.data_ptr<float>(),
      logit2.data_ptr<float>(), weight2.data_ptr<float>(), out1.data_ptr<float>(),
      out2.data_ptr<float>(), (int)N, (float)eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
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
}
