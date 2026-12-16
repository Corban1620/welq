// exp119 Qwen4 engine kernels: blocked sign+Hadamard pre-rotation and coalesced INT6
// had2048 lm_head GEMV. Compiled with gfx1201 HIP, audited for 0 priv/spills.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cmath>

__global__ void prewht_kernel(const float* __restrict__ x, const float* __restrict__ din,
                              float* __restrict__ out, int N, int blk){
  extern __shared__ float s[];
  for(int i=threadIdx.x;i<N;i+=blockDim.x) s[i]=x[i]*din[i];
  __syncthreads();
  for(int step=1;step<blk;step<<=1){
    for(int i=threadIdx.x;i<N;i+=blockDim.x){
      if((i & step)==0){
        float a=s[i], b=s[i|step];
        s[i]=a+b; s[i|step]=a-b;
      }
    }
    __syncthreads();
  }
  float nrm=rsqrtf((float)blk);
  for(int i=threadIdx.x;i<N;i+=blockDim.x) out[i]=s[i]*nrm;
}

void launch_prewht(torch::Tensor x, torch::Tensor din, torch::Tensor out, int64_t blk_){
  int N=(int)x.numel(); int blk=(int)blk_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  prewht_kernel<<<1,256,(size_t)N*sizeof(float),stream>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), out.data_ptr<float>(), N, blk);
}

// INT6 per-row symmetric packed lm_head fused with pre-rotated x = x_had @ H_2048.
// payload: uint8 [V, N*6/8] (groups of 3 bytes -> 4 signed INT6 values, centered -32)
// scales: fp16 [V]; exact element rounding matches reference bf16(q*scale) before dot.
__device__ __forceinline__ float bf16_round_f(float v){
  __hip_bfloat16 b = __float2bfloat16(v);
  return __bfloat162float(b);
}

__global__ void __launch_bounds__(256) lmhead_int6_kernel(
    const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
    const float* __restrict__ xrot, float* __restrict__ logits, int V, int N){
  int tid=threadIdx.x;
  int r=tid>>6;            // 0..3 row within block
  int lane=tid&63;         // 64 threads per row
  int row=blockIdx.x*4+r;
  __shared__ float srow[4][2];
  float acc=0.f;
  if(row<V){
    const uint8_t* p=payload+(size_t)row*((size_t)N*6/8);
    const __half* sc=(const __half*)scales;
    float sf=__half2float(sc[row]);
    int ng=(N*6/8)/3;      // 3-byte groups
    for(int g=lane; g<ng; g+=64){
      const uint8_t* q=p+(size_t)g*3;
      uint32_t b0=q[0], b1=q[1], b2=q[2];
      uint32_t c0=b0&63u;
      uint32_t c1=((b0>>6)&3u)|((b1&15u)<<2);
      uint32_t c2=((b1>>4)&15u)|((b2&3u)<<4);
      uint32_t c3=(b2>>2)&63u;
      int base=g*4;
      acc += bf16_round_f(sf*(float)((int)c0-32)) * xrot[base+0];
      acc += bf16_round_f(sf*(float)((int)c1-32)) * xrot[base+1];
      acc += bf16_round_f(sf*(float)((int)c2-32)) * xrot[base+2];
      acc += bf16_round_f(sf*(float)((int)c3-32)) * xrot[base+3];
    }
  }
  // warp reduce (32 lanes); each row spans 2 consecutive warps
  #pragma unroll
  for(int off=16;off>0;off>>=1) acc += __shfl_down(acc,off);
  int wl=lane>>5;         // 0 or 1 within row
  if((lane&31)==0) srow[r][wl]=acc;
  __syncthreads();
  if(row<V && lane==0){ logits[row]=srow[r][0]+srow[r][1]; }
}

void launch_lmhead_int6(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot,
                        torch::Tensor logits, int64_t V_, int64_t N_){
  int V=(int)V_, N=(int)N_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((V+3)/4);
  lmhead_int6_kernel<<<grid,256,0,stream>>>(
      payload.data_ptr<uint8_t>(), (const uint16_t*)scales.data_ptr(),
      xrot.data_ptr<float>(), logits.data_ptr<float>(), V, N);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("prewht",&launch_prewht,"blocked sign+Hadamard pre-rotation");
  m.def("lmhead_int6",&launch_lmhead_int6,"coalesced INT6 had2048 lm_head");
}
