// exp145 tiered KV GPU staging gather kernels (QSA top-2048 sparse INT4 rows).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

__device__ __forceinline__ void copy_row_int4(
    const uint8_t* __restrict__ sk, const uint8_t* __restrict__ sv,
    const uint16_t* __restrict__ sks, const uint16_t* __restrict__ svs,
    uint8_t* __restrict__ dk, uint8_t* __restrict__ dv,
    uint16_t* __restrict__ dks, uint16_t* __restrict__ dvs,
    int64_t stok, int64_t dtok, int tid){
  // per token int4 cache: 2 heads * 128 bytes = 256 bytes K and V; scales 2*8*2=32 bytes.
  if(tid < 16){
    const uint4 a = *reinterpret_cast<const uint4*>(sk + stok * 256 + tid * 16);
    *reinterpret_cast<uint4*>(dk + dtok * 256 + tid * 16) = a;
  } else if(tid < 32){
    int j = tid - 16;
    const uint4 a = *reinterpret_cast<const uint4*>(sv + stok * 256 + j * 16);
    *reinterpret_cast<uint4*>(dv + dtok * 256 + j * 16) = a;
  } else if(tid < 34){
    int j = tid - 32;
    const uint4 a = *reinterpret_cast<const uint4*>(sks + stok * 16 + j * 8);
    *reinterpret_cast<uint4*>(dks + dtok * 16 + j * 8) = a;
  } else if(tid < 36){
    int j = tid - 34;
    const uint4 a = *reinterpret_cast<const uint4*>(svs + stok * 16 + j * 8);
    *reinterpret_cast<uint4*>(dvs + dtok * 16 + j * 8) = a;
  }
}

__global__ void __launch_bounds__(64) gather_single_kernel(
    const uint8_t* sk, const uint8_t* sv, const uint16_t* sks, const uint16_t* svs,
    uint8_t* dk, uint8_t* dv, uint16_t* dks, uint16_t* dvs,
    const int32_t* sel, const int32_t* pos_buf){
  int idx = blockIdx.x;
  int pos = pos_buf[0];
  int G = (pos + 1) >> 2;
  bool dense = (G <= 512);
  int nsel = dense ? (pos + 1) : (2048 + ((pos + 1) & 3));
  if(idx >= nsel) return;
  int64_t tok = dense ? (int64_t)idx : (int64_t)sel[idx];
  copy_row_int4(sk, sv, sks, svs, dk, dv, dks, dvs, tok, idx, threadIdx.x);
}

__global__ void __launch_bounds__(64) gather_multi_kernel(
    const uint8_t* sk, const uint8_t* sv, const uint16_t* sks, const uint16_t* svs,
    uint8_t* dk, uint8_t* dv, uint16_t* dks, uint16_t* dvs,
    const int32_t* sel_all, const int32_t* pos_all, int row_stride){
  int64_t row = blockIdx.x;
  int r = (int)(row / row_stride);
  int t = (int)(row - (int64_t)r * row_stride);
  int pos = pos_all[r];
  int G = (pos + 1) >> 2;
  bool dense = (G <= 512);
  int nsel = dense ? (pos + 1) : (2048 + ((pos + 1) & 3));
  if(t >= nsel) return;
  int64_t tok = dense ? (int64_t)t : (int64_t)sel_all[(int64_t)r * row_stride + t];
  // destination row = blockIdx.x (caller uses nested [M, row_stride] staging and sequential sel)
  copy_row_int4(sk, sv, sks, svs, dk, dv, dks, dvs, tok, row, threadIdx.x);
}

// DSpine2 target-KV gather/decode: pinned-host int4 K/V rows -> staged BF16 GPU pools.
__device__ __forceinline__ uint16_t f2bf16(float f){
  uint32_t u = __float_as_uint(f);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float h2f16(uint16_t b){
  __half h = *reinterpret_cast<__half*>(&b);
  return __half2float(h);
}
__global__ void __launch_bounds__(512) dspine_decode_int4_kernel(
    const uint8_t* __restrict__ sk, const uint8_t* __restrict__ sv,
    const uint16_t* __restrict__ sks, const uint16_t* __restrict__ svs,
    uint16_t* __restrict__ dk, uint16_t* __restrict__ dv,
    const int32_t* __restrict__ slots, int n){
  int row = blockIdx.x;
  if(row >= n) return;
  int64_t stok = (int64_t)slots[row];
  int tid = threadIdx.x;              // 0..511: half*256 + d
  int half = tid >> 8;                // 0..1
  int d = tid & 255;                  // 0..255
  int bi = half * 128 + (d >> 1);
  int ni = d & 1;
  const uint8_t* kp = sk + stok * 256 + bi;
  const uint8_t* vp = sv + stok * 256 + bi;
  int kb = (int)(*kp);
  int vb = (int)(*vp);
  int kq = (ni == 0) ? (kb & 0x0F) : ((kb >> 4) & 0x0F);
  int vq = (ni == 0) ? (vb & 0x0F) : ((vb >> 4) & 0x0F);
  if(kq >= 8) kq -= 16;
  if(vq >= 8) vq -= 16;
  int sci = half * 8 + (d >> 5);
  float ks = h2f16(sks[stok * 16 + sci]);
  float vs = h2f16(svs[stok * 16 + sci]);
  int64_t o = (int64_t)row * 512 + tid; // K and V both [n,2,256] bf16 => 512 elements/row
  dk[o] = f2bf16((float)kq * ks);
  dv[o] = f2bf16((float)vq * vs);
}

void dspine_decode_int4(torch::Tensor sk, torch::Tensor sv, torch::Tensor sks, torch::Tensor svs,
                        torch::Tensor dk, torch::Tensor dv, torch::Tensor slots, int64_t n){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  dspine_decode_int4_kernel<<<(unsigned)n, 512, 0, st>>>(
      (const uint8_t*)sk.data_ptr(), (const uint8_t*)sv.data_ptr(),
      (const uint16_t*)sks.data_ptr(), (const uint16_t*)svs.data_ptr(),
      (uint16_t*)dk.data_ptr(), (uint16_t*)dv.data_ptr(),
      slots.data_ptr<int32_t>(), (int)n);
}

void stage_single(torch::Tensor dk, torch::Tensor dv, torch::Tensor dks, torch::Tensor dvs,
                  torch::Tensor sk, torch::Tensor sv, torch::Tensor sks, torch::Tensor svs,
                  torch::Tensor sel, torch::Tensor pos){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  gather_single_kernel<<<2051, 64, 0, st>>>(
      (const uint8_t*)sk.data_ptr(), (const uint8_t*)sv.data_ptr(),
      (const uint16_t*)sks.data_ptr(), (const uint16_t*)svs.data_ptr(),
      (uint8_t*)dk.data_ptr(), (uint8_t*)dv.data_ptr(),
      (uint16_t*)dks.data_ptr(), (uint16_t*)dvs.data_ptr(),
      sel.data_ptr<int32_t>(), pos.data_ptr<int32_t>());
}

void stage_multi(torch::Tensor dk, torch::Tensor dv, torch::Tensor dks, torch::Tensor dvs,
                 torch::Tensor sk, torch::Tensor sv, torch::Tensor sks, torch::Tensor svs,
                 torch::Tensor sel_all, torch::Tensor pos_all, int64_t M, int64_t row_stride){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  int64_t rows = M * row_stride;
  if(rows > 65535*2){
    // still fine; grid x max is huge on HIP, 32-bit index
  }
  gather_multi_kernel<<<(unsigned)rows, 64, 0, st>>>(
      (const uint8_t*)sk.data_ptr(), (const uint8_t*)sv.data_ptr(),
      (const uint16_t*)sks.data_ptr(), (const uint16_t*)svs.data_ptr(),
      (uint8_t*)dk.data_ptr(), (uint8_t*)dv.data_ptr(),
      (uint16_t*)dks.data_ptr(), (uint16_t*)dvs.data_ptr(),
      sel_all.data_ptr<int32_t>(), pos_all.data_ptr<int32_t>(), (int)row_stride);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("stage_single", &stage_single);
  m.def("stage_multi", &stage_multi);
  m.def("dspine_decode_int4", &dspine_decode_int4);
}
