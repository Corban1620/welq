// exp147 DSpine2 per-channel group128 INT8 linear with gfx1201 wave32 WMMA.
// Weights are streamed once per block tile, dequantized on the fly into a shared
// half tile and multiplied with M<=8 activation rows via 16x16x16 WMMA fragments.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>

typedef __attribute__((ext_vector_type(8))) _Float16 w_h8;
typedef __attribute__((ext_vector_type(8))) float w_f8;

__device__ __forceinline__ w_f8 i8_wmma(w_h8 a, w_h8 b, w_f8 c){
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ w_h8 i8_load_h8(const void* p){
  w_h8 h;
  *reinterpret_cast<uint4*>(&h) = *reinterpret_cast<const uint4*>(p);
  return h;
}
__device__ __forceinline__ uint16_t i8_f32_to_bf16(float f){
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

template<int MR, bool SPLIT>
__global__ void __launch_bounds__(128) int8_linear_kernel(
    const int8_t* __restrict__ q, const float* __restrict__ scale,
    const float* __restrict__ x, uint16_t* __restrict__ out,
    float* __restrict__ part, int Mout, int N){
  constexpr int NW = 4;
  __shared__ __align__(16) _Float16 xs[16][136];
  __shared__ __align__(16) _Float16 ws[NW][16][136];
  int tid = threadIdx.x;
  int warp = tid >> 5, lane = tid & 31;
  int row0 = (blockIdx.x * NW + warp) * 16;
  int NG = N >> 7;
  int sp = SPLIT ? (int)blockIdx.y : 0;
  int nsp = SPLIT ? (int)gridDim.y : 1;
  int k_start = SPLIT ? (((NG * sp) / nsp) * 128) : 0;
  int k_end = SPLIT ? (((NG * (sp + 1)) / nsp) * 128) : N;
  w_f8 C;
  #pragma unroll
  for(int r = 0; r < 8; r++) C[r] = 0.f;
  int lrow = lane & 15;
  int lhalf = lane >> 4;
  for(int k0 = k_start; k0 < k_end; k0 += 128){
    // stage activations [16][128], padding rows >= MR with zeros
    for(int idx = tid; idx < 16 * 128; idx += 128){
      int m = idx >> 7;
      int k = idx & 127;
      float v = (m < MR) ? x[(size_t)m * N + k0 + k] : 0.f;
      xs[m][k] = (_Float16)v;
    }
    // stage this warp's 16 weight rows x 128 int8 -> f16 scaled tile
    int kg = k0 >> 7;
    #pragma unroll
    for(int it = 0; it < 4; it++){
      int idx = it * 32 + lane;
      int r = idx >> 3;
      int c = (idx & 7) * 16;
      int row = row0 + r;
      _Float16* dst = &ws[warp][r][c];
      if(row < Mout){
        const int8_t* qp = q + (size_t)row * N + k0 + c;
        uint4 u = *reinterpret_cast<const uint4*>(qp);
        float sg = scale[(size_t)row * NG + kg];
        const uint8_t* bb = reinterpret_cast<const uint8_t*>(&u);
        #pragma unroll
        for(int j = 0; j < 16; j++){
          int v = (int)bb[j];
          if(v >= 128) v -= 256;
          dst[j] = (_Float16)((float)v * sg);
        }
      } else {
        #pragma unroll
        for(int j = 0; j < 16; j++) dst[j] = (_Float16)0.f;
      }
    }
    __syncthreads();
    #pragma unroll
    for(int sub = 0; sub < 8; sub++){
      int kk = sub * 16 + lhalf * 8;
      w_h8 a = i8_load_h8(&xs[lrow][kk]);
      w_h8 b = i8_load_h8(&ws[warp][lrow][kk]);
      C = i8_wmma(a, b, C);
    }
    __syncthreads();
  }
  int col = lane & 15;
  int tokb = (lane >> 4) * 8;
  int orow = row0 + col;
  if(orow < Mout && tokb < MR){
    #pragma unroll
    for(int r = 0; r < 8; r++){
      int m = tokb + r;
      if(m < MR){
        float v = C[r];
        if constexpr(SPLIT){
          part[((size_t)sp * MR + m) * Mout + orow] = v;
        } else {
          out[(size_t)m * Mout + orow] = i8_f32_to_bf16(v);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) int8_reduce_kernel(
    const float* __restrict__ part, uint16_t* __restrict__ out,
    int Mout, int MR, int nsplit){
  int idx = blockIdx.x * 256 + threadIdx.x;
  int total = MR * Mout;
  if(idx >= total) return;
  int m = idx / Mout;
  int row = idx - m * Mout;
  float s = 0.f;
  for(int sp = 0; sp < nsplit; sp++) s += part[((size_t)sp * MR + m) * Mout + row];
  out[idx] = i8_f32_to_bf16(s);
}

void int8_linear(torch::Tensor q, torch::Tensor scale, torch::Tensor x,
                 torch::Tensor out, torch::Tensor part, int64_t Mout, int64_t N, int64_t MR,
                 int64_t nsplit){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)((Mout + 63) / 64));
  int NG = (int)(N >> 7);
  int ns = (int)nsplit;
  if(ns < 1) ns = 1;
  if(ns > NG) ns = NG;
  #define IL_LAUNCH(MM) do { \
    if(ns == 1){ int8_linear_kernel<MM,false><<<grid,128,0,st>>>( \
        (const int8_t*)q.data_ptr(), scale.data_ptr<float>(), x.data_ptr<float>(), \
        (uint16_t*)out.data_ptr(), (float*)part.data_ptr(), (int)Mout, (int)N); } \
    else { dim3 gs(grid.x, (unsigned)ns); \
      int8_linear_kernel<MM,true><<<gs,128,0,st>>>( \
        (const int8_t*)q.data_ptr(), scale.data_ptr<float>(), x.data_ptr<float>(), \
        (uint16_t*)out.data_ptr(), (float*)part.data_ptr(), (int)Mout, (int)N); \
      int total = (int)(MR * Mout); \
      int rb = (total + 255) / 256; \
      int8_reduce_kernel<<<rb,256,0,st>>>( \
        (const float*)part.data_ptr(), (uint16_t*)out.data_ptr(), (int)Mout, (int)MR, ns); } \
  } while(0);
  #define IL_CASE(MM) if(MR == MM){ IL_LAUNCH(MM); return; }
  IL_CASE(1) IL_CASE(2) IL_CASE(3) IL_CASE(4) IL_CASE(5) IL_CASE(6) IL_CASE(7) IL_CASE(8)
  #undef IL_CASE
  #undef IL_LAUNCH
  TORCH_CHECK(false, "int8_linear unsupported MR");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("int8_linear", &int8_linear);
}
