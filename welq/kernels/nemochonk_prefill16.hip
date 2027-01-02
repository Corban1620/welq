// RDNA4 long-context (16K+) DSA Lightning Indexer + sparse attention prefill kernels.
// Designed to lift the 8192-token LDS limit of prefill_dsa_topk while keeping LDS
// small (~3 KiB) for high occupancy and zero register/private spills.
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>

static inline hipStream_t cur_stream_pf16() {
  return at::hip::getCurrentHIPStream();
}

__device__ __forceinline__ uint32_t pf16_score_key(float s) {
  uint32_t u = __float_as_uint(s);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float pf16_bf2f(uint16_t b) {
  return __uint_as_float(((uint32_t)b) << 16);
}

__global__ void __launch_bounds__(512) prefill_dsa_topk_ranged_kernel(
    const float* __restrict__ q_idx, const float* __restrict__ w_idx,
    const float* __restrict__ k_idx, float* __restrict__ scores_ws,
    int32_t* __restrict__ topk_out, int Tq, int kv_len, int pos_offset, int topk) {
  __shared__ uint32_t hist[256];
  __shared__ float s_q[512];
  __shared__ float s_w[4];
  __shared__ uint32_t s_bin, s_above;
  __shared__ int s_pos;
  int t = blockIdx.x, tid = threadIdx.x;
  if (t >= Tq) return;
  float* row_sc = scores_ws + (size_t)t * (size_t)kv_len;
  for (int i = tid; i < 512; i += 512) s_q[i] = q_idx[(size_t)t * 512 + i];
  if (tid < 4) s_w[tid] = w_idx[(size_t)t * 4 + tid];
  __syncthreads();
  const int qpos = pos_offset + t;
  for (int i = tid; i < kv_len; i += 512) {
    float s;
    if (i > qpos) {
      s = -1e30f;
    } else {
      const float* kp = k_idx + (size_t)i * 128;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      #pragma unroll 4
      for (int d = 0; d < 128; ++d) {
        float kd = kp[d];
        a0 = fmaf(s_q[d], kd, a0);
        a1 = fmaf(s_q[128 + d], kd, a1);
        a2 = fmaf(s_q[256 + d], kd, a2);
        a3 = fmaf(s_q[384 + d], kd, a3);
      }
      s = fmaxf(a0, 0.0f) * s_w[0] + fmaxf(a1, 0.0f) * s_w[1]
        + fmaxf(a2, 0.0f) * s_w[2] + fmaxf(a3, 0.0f) * s_w[3];
    }
    row_sc[i] = s;
  }
  __syncthreads();
  uint32_t prefix = 0u, krem = (uint32_t)topk;
  for (int pass = 0; pass < 4; ++pass) {
    int shift = 24 - pass * 8;
    for (int i = tid; i < 256; i += 512) hist[i] = 0u;
    __syncthreads();
    uint32_t match_hi = (pass == 0) ? 0u : (0xFFFFFFFFu << (shift + 8));
    for (int i = tid; i < kv_len; i += 512) {
      uint32_t key = pf16_score_key(row_sc[i]);
      if (pass == 0 || (key & match_hi) == prefix)
        atomicAdd(&hist[(key >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      uint32_t cum = 0u;
      s_bin = 0u; s_above = 0u;
      for (int bin = 255; bin >= 0; --bin) {
        uint32_t c = hist[bin];
        if (cum + c >= krem) { s_bin = (uint32_t)bin; s_above = cum; break; }
        cum += c;
      }
    }
    __syncthreads();
    prefix |= (s_bin << shift);
    krem -= s_above;
    __syncthreads();
  }
  uint32_t cutoff = prefix;
  if (tid == 0) s_pos = 0;
  __syncthreads();
  int32_t* dst = topk_out + (size_t)t * topk;
  for (int i = tid; i < kv_len; i += 512) {
    uint32_t key = pf16_score_key(row_sc[i]);
    if (key > cutoff) {
      int p = atomicAdd(&s_pos, 1);
      if (p < topk) dst[p] = i;
    }
  }
  __syncthreads();
  int gt = s_pos;
  if (gt > topk) gt = topk;
  if (tid == 0) s_pos = gt;
  __syncthreads();
  for (int i = tid; i < kv_len; i += 512) {
    uint32_t key = pf16_score_key(row_sc[i]);
    if (key == cutoff) {
      int p = atomicAdd(&s_pos, 1);
      if (p < topk) dst[p] = i;
    }
  }
}

__global__ void __launch_bounds__(512) prefill_dsa_attn_bf16_ranged_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ kc,
    const uint16_t* __restrict__ vc, const int32_t* __restrict__ topk_idx,
    float* __restrict__ out, int Tq, int pos_offset, int topk) {
  __shared__ uint16_t sk[32][256];
  __shared__ uint16_t sv[32][256];
  __shared__ int32_t sidx[32];
  int t = blockIdx.x, tid = threadIdx.x;
  int gt = pos_offset + t;
  int warp = tid >> 5, lane = tid & 31;
  if (t >= Tq || warp >= 16) return;
  float qv[8], acc[8];
  {
    const float* qp = q + (size_t)t * 4096 + warp * 256 + lane * 8;
    float4 q0 = *reinterpret_cast<const float4*>(qp);
    float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
    qv[0]=q0.x; qv[1]=q0.y; qv[2]=q0.z; qv[3]=q0.w;
    qv[4]=q1.x; qv[5]=q1.y; qv[6]=q1.z; qv[7]=q1.w;
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
  float m = -1e30f, l = 0.0f;
  const int32_t* tidx = topk_idx + (size_t)t * topk;
  for (int c0 = 0; c0 < topk; c0 += 32) {
    int n = topk - c0; if (n > 32) n = 32;
    if (tid < n) sidx[tid] = tidx[c0 + tid];
    __syncthreads();
    for (int p = tid; p < n * 32; p += 512) {
      int k = p >> 5, g = p & 31;
      int kk = sidx[k];
      uint4 rk = make_uint4(0u, 0u, 0u, 0u), rv = rk;
      if (kk <= gt && kk >= 0) {
        rk = *reinterpret_cast<const uint4*>(kc + (size_t)kk * 256 + g * 8);
        rv = *reinterpret_cast<const uint4*>(vc + (size_t)kk * 256 + g * 8);
      }
      *reinterpret_cast<uint4*>(&sk[k][g * 8]) = rk;
      *reinterpret_cast<uint4*>(&sv[k][g * 8]) = rv;
    }
    __syncthreads();
    for (int k = 0; k < n; ++k) {
      int kk = sidx[k];
      if (kk > gt || kk < 0) continue;
      int d0 = lane * 8;
      uint4 rk = *reinterpret_cast<const uint4*>(&sk[k][d0]);
      float dot = 0.0f;
      dot = fmaf(qv[0], pf16_bf2f((uint16_t)(rk.x & 0xFFFFu)), dot);
      dot = fmaf(qv[1], pf16_bf2f((uint16_t)(rk.x >> 16)), dot);
      dot = fmaf(qv[2], pf16_bf2f((uint16_t)(rk.y & 0xFFFFu)), dot);
      dot = fmaf(qv[3], pf16_bf2f((uint16_t)(rk.y >> 16)), dot);
      dot = fmaf(qv[4], pf16_bf2f((uint16_t)(rk.z & 0xFFFFu)), dot);
      dot = fmaf(qv[5], pf16_bf2f((uint16_t)(rk.z >> 16)), dot);
      dot = fmaf(qv[6], pf16_bf2f((uint16_t)(rk.w & 0xFFFFu)), dot);
      dot = fmaf(qv[7], pf16_bf2f((uint16_t)(rk.w >> 16)), dot);
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off);
      float sc = dot * 0.0625f;
      float mn = fmaxf(m, sc);
      float alpha = __expf(m - mn);
      float pr = __expf(sc - mn);
      l = l * alpha + pr;
      uint4 rv = *reinterpret_cast<const uint4*>(&sv[k][d0]);
      acc[0] = fmaf(pr, pf16_bf2f((uint16_t)(rv.x & 0xFFFFu)), acc[0] * alpha);
      acc[1] = fmaf(pr, pf16_bf2f((uint16_t)(rv.x >> 16)), acc[1] * alpha);
      acc[2] = fmaf(pr, pf16_bf2f((uint16_t)(rv.y & 0xFFFFu)), acc[2] * alpha);
      acc[3] = fmaf(pr, pf16_bf2f((uint16_t)(rv.y >> 16)), acc[3] * alpha);
      acc[4] = fmaf(pr, pf16_bf2f((uint16_t)(rv.z & 0xFFFFu)), acc[4] * alpha);
      acc[5] = fmaf(pr, pf16_bf2f((uint16_t)(rv.z >> 16)), acc[5] * alpha);
      acc[6] = fmaf(pr, pf16_bf2f((uint16_t)(rv.w & 0xFFFFu)), acc[6] * alpha);
      acc[7] = fmaf(pr, pf16_bf2f((uint16_t)(rv.w >> 16)), acc[7] * alpha);
      m = mn;
    }
    __syncthreads();
  }
  float inv = 1.0f / fmaxf(l, 1e-20f);
  float* op = out + (size_t)t * 4096 + warp * 256 + lane * 8;
  #pragma unroll
  for (int i = 0; i < 8; ++i) op[i] = acc[i] * inv;
}

void launch_prefill_dsa_topk_ranged(torch::Tensor q_idx, torch::Tensor w_idx,
        torch::Tensor k_idx, torch::Tensor scores_ws, torch::Tensor topk_out,
        int64_t Tq_, int64_t kv_len_, int64_t pos_offset_, int64_t topk_) {
  prefill_dsa_topk_ranged_kernel<<<(int)Tq_, 512, 0, cur_stream_pf16()>>>(
      q_idx.data_ptr<float>(), w_idx.data_ptr<float>(), k_idx.data_ptr<float>(),
      scores_ws.data_ptr<float>(), topk_out.data_ptr<int32_t>(),
      (int)Tq_, (int)kv_len_, (int)pos_offset_, (int)topk_);
}

void launch_prefill_dsa_attn_bf16_ranged(torch::Tensor q, torch::Tensor kc,
        torch::Tensor vc, torch::Tensor topk_idx, torch::Tensor out,
        int64_t Tq_, int64_t pos_offset_, int64_t topk_) {
  prefill_dsa_attn_bf16_ranged_kernel<<<(int)Tq_, 512, 0, cur_stream_pf16()>>>(
      q.data_ptr<float>(), (const uint16_t*)kc.data_ptr(), (const uint16_t*)vc.data_ptr(),
      topk_idx.data_ptr<int32_t>(), out.data_ptr<float>(),
      (int)Tq_, (int)pos_offset_, (int)topk_);
}

__global__ void gather_embed_pin_pos_kernel(const uint16_t* __restrict__ emb_pin,
                                            const int64_t* __restrict__ tok,
                                            float* __restrict__ g_emb,
                                            int* __restrict__ pos_buf,
                                            int pos_val) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 3072) {
    long t = (long)(*tok);
    if (t < 0) t = 0;
    uint16_t u = emb_pin[(size_t)t * 3072 + i];
    union { unsigned int u32; float f; } cv;
    cv.u32 = ((unsigned int)u) << 16;
    g_emb[i] = cv.f;
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && pos_buf != nullptr) {
    *pos_buf = pos_val;
  }
}

void launch_gather_embed_pin_pos(int64_t emb_ptr, torch::Tensor tok_gpu,
                                 torch::Tensor g_emb, torch::Tensor pos_buf,
                                 int64_t pos_val) {
  gather_embed_pin_pos_kernel<<<12, 256, 0, cur_stream_pf16()>>>(
      (const uint16_t*)emb_ptr, tok_gpu.data_ptr<int64_t>(),
      g_emb.data_ptr<float>(), pos_buf.data_ptr<int32_t>(), (int)pos_val);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("prefill_dsa_topk_ranged", &launch_prefill_dsa_topk_ranged);
  m.def("prefill_dsa_attn_bf16_ranged", &launch_prefill_dsa_attn_bf16_ranged);
  m.def("gather_embed_pin_pos", &launch_gather_embed_pin_pos);
}
