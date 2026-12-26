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

__global__ void __launch_bounds__(1024) prewht_batched_w2_kernel(
    const int64_t* __restrict__ desc, const float* __restrict__ signs,
    int N, int blk) {
  __shared__ float buf[2048];
  int t = blockIdx.z; int chunk = blockIdx.x;
  const int64_t* d = desc + t * NEMO_DESC_STRIDE;
  const float* x = desc_f(d, 6);
  float* out = desc_fw(d, 10);
  int base = chunk * blk; int tid = threadIdx.x;
  for (int i = tid; i < blk; i += 1024) buf[i] = x[base + i] * signs[base + i];
  __syncthreads();
  for (int stage = 1; stage < blk; stage <<= 1) {
    for (int p = tid; p < (blk >> 1); p += 1024) {
      int g = p / stage; int off = p - g * stage; int i0 = g * (stage << 1) + off; int i1 = i0 + stage;
      float a = buf[i0], b = buf[i1]; buf[i0] = a + b; buf[i1] = a - b;
    }
    __syncthreads();
  }
  float sc = rsqrtf((float)blk);
  for (int i = tid; i < blk; i += 1024) out[base + i] = buf[i] * sc;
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
  prewht_batched_w2_kernel<<<g, 1024, 0, cur_stream()>>>(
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
void launch_dsa_topk_mask_dyn(torch::Tensor scores, torch::Tensor keep,
                              torch::Tensor pos_buf, int64_t topk) {
  dsa_topk_mask_dyn_kernel<<<1, 1024, 0, cur_stream()>>>(
      scores.data_ptr<float>(), (uint8_t*)keep.data_ptr(),
      (const int*)pos_buf.data_ptr(), (int)topk);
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

void launch_nemo_lds64_row_batched_all(torch::Tensor desc, int64_t doff, int64_t ng,
    int64_t M_, int64_t N_, int64_t gridn, torch::Tensor tab7, torch::Tensor tab10) {
  dim3 g((unsigned)gridn, 1, (unsigned)ng);
  nemo_lds64_row_batched_all_kernel<<<g, 256, 0, cur_stream()>>>(
      (const int64_t*)desc.data_ptr(), (int)doff, (int)ng, (int)M_, (int)N_,
      (const uint32_t*)tab7.data_ptr(), (const uint32_t*)tab10.data_ptr());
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
  m.def("broadcast3", &launch_broadcast3);
  m.def("layernorm_vec", &launch_layernorm_vec);
  m.def("kv_store_decode", &launch_kv_store_decode);
  m.def("dsa_scores_dyn", &launch_dsa_scores_dyn);
  m.def("dsa_topk_mask_dyn", &launch_dsa_topk_mask_dyn);
  m.def("sparse_mqa_attn_dyn", &launch_sparse_mqa_attn_dyn);
  m.def("wide_write2", &launch_wide_write2);
  m.def("nemo_lds64_row_batched_all", &launch_nemo_lds64_row_batched_all);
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
  m.def("prewht_sign_gather", &launch_prewht_sign_gather);
  m.def("gdp_step_fused_pw", &launch_gdp_step_fused_pw);
  m.def("gdp_step_fused_opt", &launch_gdp_step_fused_opt);
  m.def("gdp_step_fused_opt_pw", &launch_gdp_step_fused_opt_pw);
  m.def("gdp_step_fused_opt512", &launch_gdp_step_fused_opt512);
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
