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


// ===================== exp147 real GPU sink+recent mirror (INT4) =====================
__device__ __forceinline__ int tk_mirror_slot(int tok, int newest, int sink, int ring){
  return (tok < sink) ? tok : (sink + ((tok - sink) % ring));
}
__device__ __forceinline__ bool tk_mirror_is_gpu(int tok, int newest, int sink, int ring){
  return (tok < sink) || (tok >= newest - ring + 1);
}
__device__ __forceinline__ void tk_copy_row_src(const uint8_t* gk, const uint8_t* gv,
    const uint16_t* gks, const uint16_t* gvs,
    const uint8_t* hk, const uint8_t* hv,
    const uint16_t* hks, const uint16_t* hvs,
    int tok, int newest, int sink, int ring,
    uint8_t* dk, uint8_t* dv, uint16_t* dks, uint16_t* dvs, int dtok, int tid){
  bool g = tk_mirror_is_gpu(tok, newest, sink, ring);
  int slot = g ? tk_mirror_slot(tok, newest, sink, ring) : (tok - sink);
  const uint8_t* sk = g ? gk : hk;
  const uint8_t* sv = g ? gv : hv;
  const uint16_t* sks = g ? gks : hks;
  const uint16_t* svs = g ? gvs : hvs;
  copy_row_int4(sk, sv, sks, svs, dk, dv, dks, dvs, slot, dtok, tid);
}

__global__ void __launch_bounds__(64) stage_single_mirror_kernel(
    const uint8_t* gk, const uint8_t* gv, const uint16_t* gks, const uint16_t* gvs,
    const uint8_t* hk, const uint8_t* hv, const uint16_t* hks, const uint16_t* hvs,
    uint8_t* dk, uint8_t* dv, uint16_t* dks, uint16_t* dvs,
    const int32_t* sel, const int32_t* pos_buf,
    int sink, int ring, int max_ctx, int64_t* stats){
  int idx = blockIdx.x;
  int pos = pos_buf[0];
  int G = (pos + 1) >> 2;
  bool dense = (G <= 512);
  int nsel = dense ? (pos + 1) : (2048 + ((pos + 1) & 3));
  if(idx >= nsel) return;
  int tok = dense ? idx : sel[idx];
  bool miss = !tk_mirror_is_gpu(tok, pos, sink, ring);
  tk_copy_row_src(gk,gv,gks,gvs,hk,hv,hks,hvs,tok,pos,sink,ring,dk,dv,dks,dvs,idx,threadIdx.x);
  if(stats && threadIdx.x == 0){
    atomicAdd((unsigned long long*)(stats + 0), 1ULL);
    if(miss) atomicAdd((unsigned long long*)(stats + 1), 1ULL);
  }
}

__global__ void __launch_bounds__(64) stage_multi_mirror_kernel(
    const uint8_t* gk, const uint8_t* gv, const uint16_t* gks, const uint16_t* gvs,
    const uint8_t* hk, const uint8_t* hv, const uint16_t* hks, const uint16_t* hvs,
    uint8_t* dk, uint8_t* dv, uint16_t* dks, uint16_t* dvs,
    const int32_t* sel_all, const int32_t* pos_all, int row_stride, int M,
    int sink, int ring, int max_ctx, int64_t* stats){
  int64_t row = blockIdx.x;
  int r = (int)(row / row_stride);
  int t = (int)(row - (int64_t)r * row_stride);
  if(r >= M) return;
  int pos = pos_all[r];
  int newest = pos_all[M - 1];
  int G = (pos + 1) >> 2;
  bool dense = (G <= 512);
  int nsel = dense ? (pos + 1) : (2048 + ((pos + 1) & 3));
  if(t >= nsel) return;
  int tok = dense ? t : sel_all[(int64_t)r * row_stride + t];
  bool miss = !tk_mirror_is_gpu(tok, newest, sink, ring);
  tk_copy_row_src(gk,gv,gks,gvs,hk,hv,hks,hvs,tok,newest,sink,ring,dk,dv,dks,dvs,(int)row,threadIdx.x);
  if(stats && threadIdx.x == 0){
    atomicAdd((unsigned long long*)(stats + 0), 1ULL);
    if(miss) atomicAdd((unsigned long long*)(stats + 1), 1ULL);
  }
}

void stage_single_mirror(torch::Tensor dk, torch::Tensor dv, torch::Tensor dks, torch::Tensor dvs,
    torch::Tensor gk, torch::Tensor gv, torch::Tensor gks, torch::Tensor gvs,
    torch::Tensor hk, torch::Tensor hv, torch::Tensor hks, torch::Tensor hvs,
    torch::Tensor sel, torch::Tensor pos, int64_t sink, int64_t ring, int64_t max_ctx,
    torch::Tensor stats){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  stage_single_mirror_kernel<<<2051, 64, 0, st>>>(
      (const uint8_t*)gk.data_ptr(), (const uint8_t*)gv.data_ptr(),
      (const uint16_t*)gks.data_ptr(), (const uint16_t*)gvs.data_ptr(),
      (const uint8_t*)hk.data_ptr(), (const uint8_t*)hv.data_ptr(),
      (const uint16_t*)hks.data_ptr(), (const uint16_t*)hvs.data_ptr(),
      (uint8_t*)dk.data_ptr(), (uint8_t*)dv.data_ptr(),
      (uint16_t*)dks.data_ptr(), (uint16_t*)dvs.data_ptr(),
      sel.data_ptr<int32_t>(), pos.data_ptr<int32_t>(),
      (int)sink, (int)ring, (int)max_ctx, (int64_t*)stats.data_ptr<int64_t>());
}

void stage_multi_mirror(torch::Tensor dk, torch::Tensor dv, torch::Tensor dks, torch::Tensor dvs,
    torch::Tensor gk, torch::Tensor gv, torch::Tensor gks, torch::Tensor gvs,
    torch::Tensor hk, torch::Tensor hv, torch::Tensor hks, torch::Tensor hvs,
    torch::Tensor sel_all, torch::Tensor pos_all, int64_t M, int64_t row_stride,
    int64_t sink, int64_t ring, int64_t max_ctx, torch::Tensor stats){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  stage_multi_mirror_kernel<<<(unsigned)(M * row_stride), 64, 0, st>>>(
      (const uint8_t*)gk.data_ptr(), (const uint8_t*)gv.data_ptr(),
      (const uint16_t*)gks.data_ptr(), (const uint16_t*)gvs.data_ptr(),
      (const uint8_t*)hk.data_ptr(), (const uint8_t*)hv.data_ptr(),
      (const uint16_t*)hks.data_ptr(), (const uint16_t*)hvs.data_ptr(),
      (uint8_t*)dk.data_ptr(), (uint8_t*)dv.data_ptr(),
      (uint16_t*)dks.data_ptr(), (uint16_t*)dvs.data_ptr(),
      sel_all.data_ptr<int32_t>(), pos_all.data_ptr<int32_t>(), (int)row_stride, (int)M,
      (int)sink, (int)ring, (int)max_ctx, (int64_t*)stats.data_ptr<int64_t>());
}

__device__ __forceinline__ float tk_h2f16(uint16_t b){
  __half h = *reinterpret_cast<__half*>(&b);
  return __half2float(h);
}
__global__ void __launch_bounds__(512) dspine_decode_int4_mirror_kernel(
    const uint8_t* gk, const uint8_t* gv, const uint16_t* gks, const uint16_t* gvs,
    const uint8_t* hk, const uint8_t* hv, const uint16_t* hks, const uint16_t* hvs,
    uint16_t* __restrict__ dk, uint16_t* __restrict__ dv,
    const int32_t* __restrict__ slots, int n, int newest,
    int sink, int ring, int64_t* stats){
  int row = blockIdx.x;
  if(row >= n) return;
  int tok = slots[row];
  bool g = tk_mirror_is_gpu(tok, newest, sink, ring);
  int64_t slot = g ? tk_mirror_slot(tok, newest, sink, ring) : (tok - sink);
  const uint8_t* sk = g ? gk : hk;
  const uint8_t* sv = g ? gv : hv;
  const uint16_t* sks = g ? gks : hks;
  const uint16_t* svs = g ? gvs : hvs;
  int tid = threadIdx.x;
  int half = tid >> 8;
  int d = tid & 255;
  int bi = half * 128 + (d >> 1);
  int ni = d & 1;
  const uint8_t* kp = sk + slot * 256 + bi;
  const uint8_t* vp = sv + slot * 256 + bi;
  int kb = (int)(*kp);
  int vb = (int)(*vp);
  int kq = (ni == 0) ? (kb & 0x0F) : ((kb >> 4) & 0x0F);
  int vq = (ni == 0) ? (vb & 0x0F) : ((vb >> 4) & 0x0F);
  if(kq >= 8) kq -= 16;
  if(vq >= 8) vq -= 16;
  int sci = half * 8 + (d >> 5);
  float ks = tk_h2f16(sks[slot * 16 + sci]);
  float vs = tk_h2f16(svs[slot * 16 + sci]);
  int64_t o = (int64_t)row * 512 + tid;
  dk[o] = f2bf16((float)kq * ks);
  dv[o] = f2bf16((float)vq * vs);
  if(stats && tid == 0){
    atomicAdd((unsigned long long*)(stats + 0), 1ULL);
    if(!g) atomicAdd((unsigned long long*)(stats + 1), 1ULL);
  }
}

void dspine_decode_int4_mirror(
    torch::Tensor gk, torch::Tensor gv, torch::Tensor gks, torch::Tensor gvs,
    torch::Tensor hk, torch::Tensor hv, torch::Tensor hks, torch::Tensor hvs,
    torch::Tensor dk, torch::Tensor dv, torch::Tensor slots, int64_t n,
    int64_t newest, int64_t sink, int64_t ring, torch::Tensor stats){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  dspine_decode_int4_mirror_kernel<<<(unsigned)n, 512, 0, st>>>(
      (const uint8_t*)gk.data_ptr(), (const uint8_t*)gv.data_ptr(),
      (const uint16_t*)gks.data_ptr(), (const uint16_t*)gvs.data_ptr(),
      (const uint8_t*)hk.data_ptr(), (const uint8_t*)hv.data_ptr(),
      (const uint16_t*)hks.data_ptr(), (const uint16_t*)hvs.data_ptr(),
      (uint16_t*)dk.data_ptr(), (uint16_t*)dv.data_ptr(),
      slots.data_ptr<int32_t>(), (int)n, (int)newest, (int)sink, (int)ring,
      (int64_t*)stats.data_ptr<int64_t>());
}

__device__ __forceinline__ float tk_q4_fp16(uint16_t b){
  __half h = *reinterpret_cast<__half*>(&b);
  return __half2float(h);
}
__device__ __forceinline__ float tk_dot16_int4(const uint8_t* cache, const uint16_t* scales,
        int slot, int kh, int base, const float* q){
  const uint8_t* cp = cache + ((size_t)slot * 2 + kh) * 128 + (base >> 1);
  uint2 raw = *reinterpret_cast<const uint2*>(cp);
  uint32_t w[2] = {raw.x, raw.y};
  uint16_t sb = scales[((size_t)slot * 2 + kh) * 8 + (base >> 5)];
  float sc = tk_q4_fp16(sb);
  float d = 0.f; int bi = 0;
  #pragma unroll
  for(int k = 0; k < 2; k++){
    uint32_t ww = w[k];
    #pragma unroll
    for(int j = 0; j < 8; j++){
      int qv = (int)((ww >> (j * 4)) & 15u);
      if(qv >= 8) qv -= 16;
      d += q[bi] * ((float)qv * sc);
      bi++;
    }
  }
  return d;
}
__device__ __forceinline__ void tk_pv16_int4(const uint8_t* cache, const uint16_t* scales,
        int slot, int kh, int base, float p, float* o){
  const uint8_t* cp = cache + ((size_t)slot * 2 + kh) * 128 + (base >> 1);
  uint2 raw = *reinterpret_cast<const uint2*>(cp);
  uint32_t w[2] = {raw.x, raw.y};
  uint16_t sb = scales[((size_t)slot * 2 + kh) * 8 + (base >> 5)];
  float sc = tk_q4_fp16(sb);
  int bi = 0;
  #pragma unroll
  for(int k = 0; k < 2; k++){
    uint32_t ww = w[k];
    #pragma unroll
    for(int j = 0; j < 8; j++){
      int qv = (int)((ww >> (j * 4)) & 15u);
      if(qv >= 8) qv -= 16;
      o[bi] += p * ((float)qv * sc);
      bi++;
    }
  }
}

__global__ void __launch_bounds__(256) tiered_qsa_sparse_attn_kernel(
        const float* __restrict__ qpos, const int32_t* __restrict__ topg,
        const uint8_t* __restrict__ gk, const uint8_t* __restrict__ gv,
        const uint16_t* __restrict__ gks, const uint16_t* __restrict__ gvs,
        const uint8_t* __restrict__ hk, const uint8_t* __restrict__ hv,
        const uint16_t* __restrict__ hks, const uint16_t* __restrict__ hvs,
        float* __restrict__ out, int c0, int T, int ng,
        int newest, int sink, int ring, int64_t* stats){
  int row = blockIdx.x;
  if(row >= T) return;
  int tid = threadIdx.x;
  int h = tid >> 4, lane = tid & 15, kh = h >> 3;
  int base = lane * 16;
  const float* qp = qpos + ((size_t)row * 16 + h) * 256 + base;
  float qreg[16], oreg[16];
  {
    float4 a0 = *reinterpret_cast<const float4*>(qp + 0);
    float4 a1 = *reinterpret_cast<const float4*>(qp + 4);
    float4 a2 = *reinterpret_cast<const float4*>(qp + 8);
    float4 a3 = *reinterpret_cast<const float4*>(qp + 12);
    qreg[0]=a0.x; qreg[1]=a0.y; qreg[2]=a0.z; qreg[3]=a0.w;
    qreg[4]=a1.x; qreg[5]=a1.y; qreg[6]=a1.z; qreg[7]=a1.w;
    qreg[8]=a2.x; qreg[9]=a2.y; qreg[10]=a2.z; qreg[11]=a2.w;
    qreg[12]=a3.x; qreg[13]=a3.y; qreg[14]=a3.z; qreg[15]=a3.w;
  }
  #pragma unroll
  for(int i = 0; i < 16; i++) oreg[i] = 0.f;
  float m = -1e30f, l = 0.f;
  #define TQ_PROC(TOK) { \
    int tok_ = (TOK); \
    bool gpu_ = tk_mirror_is_gpu(tok_, newest, sink, ring); \
    int slot_ = gpu_ ? tk_mirror_slot(tok_, newest, sink, ring) : (tok_ - sink); \
    const uint8_t* kc_ = gpu_ ? gk : hk; \
    const uint8_t* vc_ = gpu_ ? gv : hv; \
    const uint16_t* ksc_ = gpu_ ? gks : hks; \
    const uint16_t* vsc_ = gpu_ ? gvs : hvs; \
    float d_ = tk_dot16_int4(kc_, ksc_, slot_, kh, base, qreg); \
    _Pragma("unroll") \
    for(int off_=8;off_>=1;off_>>=1) d_ += __shfl_xor(d_, off_); \
    float sc_ = d_ * 0.0625f; \
    if(sc_ > m){ \
      float al_ = __expf(m - sc_); \
      l *= al_; \
      _Pragma("unroll") \
      for(int i_=0;i_<16;i_++) oreg[i_] *= al_; \
      m = sc_; \
    } \
    float p_ = __expf(sc_ - m); \
    l += p_; \
    tk_pv16_int4(vc_, vsc_, slot_, kh, base, p_, oreg); \
  }
  int pos = c0 + row;
  if(ng < 0){
    for(int tok = 0; tok <= pos; tok++) TQ_PROC(tok);
  } else {
    const int32_t* tg = topg + (size_t)row * ng;
    for(int g = 0; g < ng; g++){
      int grp = tg[g];
      int tb = grp * 4;
      TQ_PROC(tb+0); TQ_PROC(tb+1); TQ_PROC(tb+2); TQ_PROC(tb+3);
    }
    int rem = pos & 3;
    if(rem < 3){
      int ts = pos - rem;
      for(int d = 0; d <= rem; d++) TQ_PROC(ts+d);
    }
  }
  #undef TQ_PROC
  float inv = 1.0f / l;
  float* op = out + ((size_t)row * 16 + h) * 256 + base;
  float4 o0 = make_float4(oreg[0]*inv, oreg[1]*inv, oreg[2]*inv, oreg[3]*inv);
  float4 o1 = make_float4(oreg[4]*inv, oreg[5]*inv, oreg[6]*inv, oreg[7]*inv);
  float4 o2 = make_float4(oreg[8]*inv, oreg[9]*inv, oreg[10]*inv, oreg[11]*inv);
  float4 o3 = make_float4(oreg[12]*inv, oreg[13]*inv, oreg[14]*inv, oreg[15]*inv);
  *reinterpret_cast<float4*>(op+0) = o0;
  *reinterpret_cast<float4*>(op+4) = o1;
  *reinterpret_cast<float4*>(op+8) = o2;
  *reinterpret_cast<float4*>(op+12) = o3;
}

void tiered_qsa_sparse_attn(torch::Tensor qpos, torch::Tensor topg,
    torch::Tensor gk, torch::Tensor gv, torch::Tensor gks, torch::Tensor gvs,
    torch::Tensor hk, torch::Tensor hv, torch::Tensor hks, torch::Tensor hvs,
    torch::Tensor out, int64_t c0, int64_t T, int64_t newest,
    int64_t sink, int64_t ring, torch::Tensor stats){
  hipStream_t st = at::cuda::getCurrentCUDAStream();
  int ng = (int)topg.numel() == 0 ? -1 : (int)(topg.numel() / T);
  const int32_t* tgp = (ng >= 0) ? topg.data_ptr<int32_t>() : nullptr;
  tiered_qsa_sparse_attn_kernel<<<(unsigned)T, 256, 0, st>>>(
      qpos.data_ptr<float>(), tgp,
      (const uint8_t*)gk.data_ptr(), (const uint8_t*)gv.data_ptr(),
      (const uint16_t*)gks.data_ptr(), (const uint16_t*)gvs.data_ptr(),
      (const uint8_t*)hk.data_ptr(), (const uint8_t*)hv.data_ptr(),
      (const uint16_t*)hks.data_ptr(), (const uint16_t*)hvs.data_ptr(),
      out.data_ptr<float>(), (int)c0, (int)T, ng, (int)newest, (int)sink, (int)ring,
      (int64_t*)stats.data_ptr<int64_t>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("stage_single", &stage_single);
  m.def("stage_multi", &stage_multi);
  m.def("dspine_decode_int4", &dspine_decode_int4);
  m.def("stage_single_mirror", &stage_single_mirror);
  m.def("stage_multi_mirror", &stage_multi_mirror);
  m.def("dspine_decode_int4_mirror", &dspine_decode_int4_mirror);
  m.def("tiered_qsa_sparse_attn", &tiered_qsa_sparse_attn);
}
