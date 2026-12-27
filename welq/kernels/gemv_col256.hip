// WELQ multi-BPW Col256-Par dense GEMV + fused Top-8 MoE kernels (gfx1201).
// Lane-packed layout: [rowblock (M/256), colgroup (N/8), lane (32), K uint32]
// where K = 4..8 for b = 2.0..4.0 bpw; each lane holds 8 columns x BP=4*K bits
// (16/20/24/28/32 bits per lane/column). No integer divisions in decode loops.
#ifndef WELQ_LOGN
#define WELQ_LOGN 9
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <rocblas/rocblas.h>

#define DEV_INLINE __device__ __forceinline__
DEV_INLINE uint32_t wq_thash(uint32_t W){
  uint32_t h=W*0x2C1B3C6Du;
  h^=(h>>16);
  return h;
}
DEV_INLINE float wq_rsqrt128(){ return 0.08838834764831845f; }
DEV_INLINE uint32_t wq_ds_prev(uint32_t v, int lane){ return (uint32_t)__builtin_amdgcn_ds_bpermute((((lane-1)&31)<<2), v); }

// Nested scalar-symmetric Gaussian ICDF codebook matching col256.make_emit().
template<int LOGN>
DEV_INLINE void emit_pair(uint32_t W, const uint16_t* __restrict__ mag, float& e0, float& e1){
  uint32_t h=wq_thash(W);
  uint32_t b0=h>>24;
  uint32_t b1=(h>>16)&255u;
  uint32_t m0,m1;
  if constexpr(LOGN==7){
    m0=b0&127u; m1=b1&127u;
  } else {
    constexpr int EX=LOGN-7;
    constexpr uint32_t EXM=(1u<<EX)-1u;
    uint32_t ex0=(h>>(16-EX))&EXM;
    uint32_t ex1=(h>>(16-2*EX))&EXM;
    m0=((b0&127u)<<EX)|ex0;
    m1=((b1&127u)<<EX)|ex1;
  }
  uint32_t v0=(uint32_t)mag[m0] ^ ((b0>>7)?0x8000u:0u);
  uint32_t v1=(uint32_t)mag[m1] ^ ((b1>>7)?0x8000u:0u);
  uint32_t wb=v0|(v1<<16);
  __half2 hv=*reinterpret_cast<const __half2*>(&wb);
  float2 f=__half22float2(hv);
  e0=f.x; e1=f.y;
}

template<int K>
DEV_INLINE void load_lane_words(const uint32_t* __restrict__ p, uint32_t w[K]){
  if constexpr(K==4){
    uint4 v=*reinterpret_cast<const uint4*>(p);
    w[0]=v.x; w[1]=v.y; w[2]=v.z; w[3]=v.w;
  } else if constexpr(K==8){
    uint4 v0=*reinterpret_cast<const uint4*>(p);
    uint4 v1=*reinterpret_cast<const uint4*>(p+4);
    w[0]=v0.x; w[1]=v0.y; w[2]=v0.z; w[3]=v0.w;
    w[4]=v1.x; w[5]=v1.y; w[6]=v1.z; w[7]=v1.w;
  } else {
    #pragma unroll
    for(int j=0;j<K;j++) w[j]=p[j];
  }
}

template<int K>
DEV_INLINE uint32_t extract_col_seg(const uint32_t w[K], int c){
  constexpr int BP=4*K;
  constexpr uint32_t MASKBP=(BP==32)?0xFFFFFFFFu:((1u<<BP)-1u);
  int bit=c*BP;
  int wi=bit>>5;
  int off=bit&31;
  uint32_t val=w[wi]>>off;
  if(off && wi+1<K) val |= w[wi+1]<<(32-off);
  return val & MASKBP;
}

DEV_INLINE uint16_t q4_bf16_from_f32(float f){
  uint32_t u=__float_as_uint(f);
  u += 0x7FFFu + ((u>>16)&1u);
  return (uint16_t)(u>>16);
}
DEV_INLINE uint16_t q4_fp16_from_f32(float f){
  __half h=__float2half_rn(f);
  return *reinterpret_cast<uint16_t*>(&h);
}
DEV_INLINE float q4_fp16_to_f32(uint16_t b){
  __half h=*reinterpret_cast<__half*>(&b);
  return __half2float(h);
}
// Float-LUT hash pair emitter matching welq/engine qwen4_decode.hip emit_pair<LOGN>.
template<int LOGN>
DEV_INLINE void emit_pair_fl(uint32_t W, const float* __restrict__ mag, float& e0, float& e1){
  uint32_t h=W*0x2C1B3C6Du;
  h^=(h>>16);
  uint32_t m0,m1;
  if constexpr(LOGN==7){
    m0=(h>>24)&0x7Fu; m1=(h>>16)&0x7Fu;
  } else {
    m0=((h>>21)&0x3F8u)|((h>>13)&7u);
    m1=((h>>13)&0x3F8u)|((h>>10)&7u);
  }
  uint32_t v0=__float_as_uint(mag[m0]) ^ (h & 0x80000000u);
  uint32_t v1=__float_as_uint(mag[m1]) ^ ((h<<8) & 0x80000000u);
  e0=__uint_as_float(v0); e1=__uint_as_float(v1);
}

// exp126 Step2: dequantize packed WELQ Col256 tiles to raw U^T [N,M] BF16 (coalesced 8-row uint4 stores).
// Grid: (M/256, ceil((N/8)/8)); 256 threads (8 warps), each warp emits one 8-column group.
template<int K,int L,int LOGN,int TBMODE,bool OUT_FP16>
__global__ void __launch_bounds__(256) dequant_col256_dtype_kernel(
        const uint32_t* __restrict__ packed, uint16_t* __restrict__ outT,
        const float* __restrict__ lut_mag, int M, int N,
        const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ packed_offs){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  int bz=blockIdx.z;
  if(expert_ids){
    packed += (size_t)packed_offs[expert_ids[bz]];
    outT += (size_t)bz*N*M;
  }
  const uint32_t* p=packed+((size_t)tr*ncg+cg)*32*K+lane*K;
  uint32_t w[K]; load_lane_words<K>(p,w);
  uint32_t pw[K];
  if constexpr(TBMODE==2){
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
  } else if(lane>0){
    load_lane_words<K>(p-K,pw);
  } else {
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=0;
  }
  int row0=tr*256+lane*8;
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t segv=extract_col_seg<K>(w,c);
    uint32_t prev=extract_col_seg<K>(pw,c);
    uint64_t bits64=0; uint32_t bits32=0;
    if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|(prev>>(BP-L));
    else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
    uint16_t b[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd;
      if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
      else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
      float e0,e1; emit_pair_fl<LOGN>(Wd,lut_mag,e0,e1);
      if constexpr(OUT_FP16){ b[sl*2+0]=q4_fp16_from_f32(e0); b[sl*2+1]=q4_fp16_from_f32(e1); }
      else { b[sl*2+0]=q4_bf16_from_f32(e0); b[sl*2+1]=q4_bf16_from_f32(e1); }
    }
    uint4 pack=make_uint4(
      (uint32_t)b[0] | ((uint32_t)b[1]<<16),
      (uint32_t)b[2] | ((uint32_t)b[3]<<16),
      (uint32_t)b[4] | ((uint32_t)b[5]<<16),
      (uint32_t)b[6] | ((uint32_t)b[7]<<16));
    *reinterpret_cast<uint4*>(outT+(size_t)(col0+c)*M+row0)=pack;
  }
}

DEV_INLINE float q4_b2f(uint16_t b){ return __uint_as_float(((uint32_t)b)<<16); }
DEV_INLINE void q4_bf16_split(float v, uint16_t& hi, uint16_t& lo){
  hi=q4_bf16_from_f32(v);
  lo=q4_bf16_from_f32(v-q4_b2f(hi));
}

// exp136 high-precision BF16 pair dequant (hi+lo exact to ~16 mantissa bits, int configs).
template<int K,int L,int LOGN,int TBMODE>
__global__ void __launch_bounds__(256) dequant_col256_bf16_pair_kernel(
        const uint32_t* __restrict__ packed, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, const float* __restrict__ lut_mag,
        int M, int N, const int32_t* __restrict__ expert_ids,
        const int32_t* __restrict__ packed_offs, int64_t single_off,
        int64_t out_ld, int64_t out_batch_stride){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  int bz=blockIdx.z;
  if(expert_ids){
    packed += (size_t)packed_offs[expert_ids[bz]];
    out_hi += (size_t)bz*out_batch_stride;
    out_lo += (size_t)bz*out_batch_stride;
  } else if(single_off>0){
    packed += (size_t)single_off;
  }
  const uint32_t* p=packed+((size_t)tr*ncg+cg)*32*K+lane*K;
  uint32_t w[K]; load_lane_words<K>(p,w);
  uint32_t pw[K];
  if constexpr(TBMODE==2){
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
  } else if(lane>0){
    load_lane_words<K>(p-K,pw);
  } else {
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=0;
  }
  int row0=tr*256+lane*8;
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t segv=extract_col_seg<K>(w,c);
    uint32_t prev=extract_col_seg<K>(pw,c);
    uint64_t bits64=0; uint32_t bits32=0;
    if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|(prev>>(BP-L));
    else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
    uint16_t bh[8], bl[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd;
      if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
      else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
      float e0,e1; emit_pair_fl<LOGN>(Wd,lut_mag,e0,e1);
      q4_bf16_split(e0,bh[sl*2+0],bl[sl*2+0]);
      q4_bf16_split(e1,bh[sl*2+1],bl[sl*2+1]);
    }
    uint4 ph=make_uint4((uint32_t)bh[0]|((uint32_t)bh[1]<<16),
      (uint32_t)bh[2]|((uint32_t)bh[3]<<16),
      (uint32_t)bh[4]|((uint32_t)bh[5]<<16),
      (uint32_t)bh[6]|((uint32_t)bh[7]<<16));
    uint4 pl=make_uint4((uint32_t)bl[0]|((uint32_t)bl[1]<<16),
      (uint32_t)bl[2]|((uint32_t)bl[3]<<16),
      (uint32_t)bl[4]|((uint32_t)bl[5]<<16),
      (uint32_t)bl[6]|((uint32_t)bl[7]<<16));
    *reinterpret_cast<uint4*>(out_hi+(size_t)(col0+c)*out_ld+row0)=ph;
    *reinterpret_cast<uint4*>(out_lo+(size_t)(col0+c)*out_ld+row0)=pl;
  }
}

// exp136 BF16 hi+lo pre-WHT for dense activation GEMMs (thread-owned contiguous blocks:
// low butterfly stages in registers, high stages via shared).
template<int BLK,int THREADS>
__global__ void __launch_bounds__(THREADS) prefill_prewht_bf16_pair_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, int N){
  constexpr int E=BLK/THREADS;
  __shared__ float s[BLK];
  int row=blockIdx.x, baseN=blockIdx.y*BLK, tid=threadIdx.x;
  int base=tid*E;
  const float* xr=x+(size_t)row*N+baseN+base;
  float a[E];
  #pragma unroll
  for(int i=0;i<E;i+=4){
    float4 v=*reinterpret_cast<const float4*>(xr+i);
    a[i]=v.x; a[i+1]=v.y; a[i+2]=v.z; a[i+3]=v.w;
  }
  if(din){
    const float* dr=din+baseN+base;
    #pragma unroll
    for(int i=0;i<E;i+=4){
      float4 d=*reinterpret_cast<const float4*>(dr+i);
      a[i]*=d.x; a[i+1]*=d.y; a[i+2]*=d.z; a[i+3]*=d.w;
    }
  }
  #pragma unroll
  for(int step=1;step<E;step<<=1){
    #pragma unroll
    for(int i=0;i<E;i++){
      if((i&step)==0){ float u=a[i], v=a[i|step]; a[i]=u+v; a[i|step]=u-v; }
    }
  }
  #pragma unroll
  for(int i=0;i<E;i++) s[base+i]=a[i];
  __syncthreads();
  #pragma unroll
  for(int step=E;step<BLK;step<<=1){
    if((base&step)==0){
      #pragma unroll
      for(int i=0;i<E;i++){ float u=s[base+i], v=s[base+i+step]; s[base+i]=u+v; s[base+i+step]=u-v; }
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)BLK);
  uint16_t bh[E], bl[E];
  #pragma unroll
  for(int i=0;i<E;i++){
    float v=s[base+i]*sc;
    if(sv) v*=sv[baseN+base+i];
    q4_bf16_split(v,bh[i],bl[i]);
  }
  size_t o=(size_t)row*N+baseN+base;
  if constexpr(E==8){
    uint4 ph=make_uint4((uint32_t)bh[0]|((uint32_t)bh[1]<<16),
      (uint32_t)bh[2]|((uint32_t)bh[3]<<16),
      (uint32_t)bh[4]|((uint32_t)bh[5]<<16),
      (uint32_t)bh[6]|((uint32_t)bh[7]<<16));
    uint4 pl=make_uint4((uint32_t)bl[0]|((uint32_t)bl[1]<<16),
      (uint32_t)bl[2]|((uint32_t)bl[3]<<16),
      (uint32_t)bl[4]|((uint32_t)bl[5]<<16),
      (uint32_t)bl[6]|((uint32_t)bl[7]<<16));
    *reinterpret_cast<uint4*>(out_hi+o)=ph;
    *reinterpret_cast<uint4*>(out_lo+o)=pl;
  } else {
    uint2 ph, pl;
    ph.x=(uint32_t)bh[0]|((uint32_t)bh[1]<<16);
    ph.y=(uint32_t)bh[2]|((uint32_t)bh[3]<<16);
    pl.x=(uint32_t)bl[0]|((uint32_t)bl[1]<<16);
    pl.y=(uint32_t)bl[2]|((uint32_t)bl[3]<<16);
    *reinterpret_cast<uint2*>(out_hi+o)=ph;
    *reinterpret_cast<uint2*>(out_lo+o)=pl;
  }
}

// exp126 Step2 prefill transforms: batched block Hadamard kernels.
template<int BLK,int THREADS,int OUT_MODE>
__global__ void __launch_bounds__(THREADS) prefill_prewht_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv, void* __restrict__ out, int N){
  __shared__ float s[BLK];
  int row=blockIdx.x, base=blockIdx.y*BLK, tid=threadIdx.x;
  const float* xr=x+(size_t)row*N+base;
  for(int i=tid;i<BLK;i+=THREADS){
    float v=xr[i];
    if(din) v*=din[base+i];
    s[i]=v;
  }
  __syncthreads();
  for(int step=1;step<BLK;step<<=1){
    for(int i=tid;i<BLK;i+=THREADS){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)BLK);
  for(int i=tid;i<BLK;i+=THREADS){
    float v=s[i]*sc;
    if(sv) v*=sv[base+i];
    size_t o=(size_t)row*N+base+i;
    if constexpr(OUT_MODE==1) ((uint16_t*)out)[o]=q4_bf16_from_f32(v);
    else if constexpr(OUT_MODE==2) ((uint16_t*)out)[o]=q4_fp16_from_f32(v);
    else ((float*)out)[o]=v;
  }
}

// exp126 Step2 scaled-FP16 prewht: one 256-thread block per row (N<=4096), dynamic row scale.
__global__ void __launch_bounds__(256) prefill_prewht_scaled_fp16_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv, uint16_t* __restrict__ out,
        uint16_t* __restrict__ out_lo,
        float* __restrict__ row_scale, int T, int N, int blk){
  __shared__ float s[4096];
  __shared__ float red[8];
  __shared__ float smax;
  int row=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  if(row>=T) return;
  const float* xr=x+(size_t)row*N;
  for(int i=tid;i<N;i+=256){
    float v=xr[i];
    if(din) v*=din[i];
    s[i]=v;
  }
  __syncthreads();
  for(int step=1;step<blk;step<<=1){
    for(int i=tid;i<N;i+=256){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)blk);
  float lm=0.f;
  for(int i=tid;i<N;i+=256){
    float v=s[i]*sc;
    if(sv) v*=sv[i];
    s[i]=v;
    lm=fmaxf(lm,fabsf(v));
  }
  for(int off=16;off>0;off>>=1) lm=fmaxf(lm,__shfl_xor(lm,off));
  if(lane==0) red[warp]=lm;
  __syncthreads();
  if(tid==0){
    float m=0.f;
    for(int k=0;k<8;k++) m=fmaxf(m,red[k]);
    smax=(m>0.f)?m:1.0f;
    row_scale[row]=smax;
  }
  __syncthreads();
  float inv=1.0f/smax;
  for(int i=tid;i<N;i+=256){
    float v=s[i]*inv;
    uint16_t hb=q4_fp16_from_f32(v);
    out[(size_t)row*N+i]=hb;
    if(out_lo){
      float hv=q4_fp16_to_f32(hb);
      out_lo[(size_t)row*N+i]=q4_fp16_from_f32(v-hv);
    }
  }
}

// exp126 Step2 scaled-FP16 MoE gateup gather: one 256-thread block per row, N<=2048.
__global__ void __launch_bounds__(256) prefill_gather_scale_fp16_kernel(
        const float* __restrict__ B, const int32_t* __restrict__ tok_idx,
        const float* __restrict__ sv, uint16_t* __restrict__ out,
        uint16_t* __restrict__ out_lo,
        float* __restrict__ row_scale, int T, int N){
  __shared__ float s[2048];
  __shared__ float red[8];
  __shared__ float smax;
  int row=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  if(row>=T) return;
  int t=tok_idx[row];
  const float* br=B+(size_t)t*N;
  float lm=0.f;
  for(int i=tid;i<N;i+=256){
    float v=br[i]*sv[i];
    s[i]=v;
    lm=fmaxf(lm,fabsf(v));
  }
  for(int off=16;off>0;off>>=1) lm=fmaxf(lm,__shfl_xor(lm,off));
  if(lane==0) red[warp]=lm;
  __syncthreads();
  if(tid==0){
    float m=0.f;
    for(int k=0;k<8;k++) m=fmaxf(m,red[k]);
    smax=(m>0.f)?m:1.0f;
    row_scale[row]=smax;
  }
  __syncthreads();
  float inv=1.0f/smax;
  for(int i=tid;i<N;i+=256){
    float v=s[i]*inv;
    uint16_t hb=q4_fp16_from_f32(v);
    out[(size_t)row*N+i]=hb;
    if(out_lo){
      float hv=q4_fp16_to_f32(hb);
      out_lo[(size_t)row*N+i]=q4_fp16_from_f32(v-hv);
    }
  }
}

// exp126 Step2 stacked hi/lo pair loader: if pair_t>0, sums row and row+pair_t.
template<int IN_MODE>
DEV_INLINE void prefill_ld4pair(const void* __restrict__ xv, int row, int M, int base,
        int pair_t, float& a0, float& a1, float& a2, float& a3){
  if constexpr(IN_MODE==2){
    const float* xr=(const float*)xv+(size_t)row*M+base;
    float4 d=*reinterpret_cast<const float4*>(xr);
    a0=d.x; a1=d.y; a2=d.z; a3=d.w;
    if(pair_t>0){
      const float* xr2=(const float*)xv+(size_t)(row+pair_t)*M+base;
      float4 e=*reinterpret_cast<const float4*>(xr2);
      a0+=e.x; a1+=e.y; a2+=e.z; a3+=e.w;
    }
  } else {
    const uint16_t* xr=(const uint16_t*)xv+(size_t)row*M+base;
    uint2 raw=*reinterpret_cast<const uint2*>(xr);
    uint2 raw2=make_uint2(0u,0u);
    if(pair_t>0){
      const uint16_t* xr2=(const uint16_t*)xv+(size_t)(row+pair_t)*M+base;
      raw2=*reinterpret_cast<const uint2*>(xr2);
    }
    uint32_t u0=raw.x,u1=raw.y,u2=raw2.x,u3=raw2.y;
    if constexpr(IN_MODE==1){
      a0=q4_fp16_to_f32((uint16_t)(u0&0xFFFFu))+q4_fp16_to_f32((uint16_t)(u2&0xFFFFu));
      a1=q4_fp16_to_f32((uint16_t)(u0>>16))+q4_fp16_to_f32((uint16_t)(u2>>16));
      a2=q4_fp16_to_f32((uint16_t)(u1&0xFFFFu))+q4_fp16_to_f32((uint16_t)(u3&0xFFFFu));
      a3=q4_fp16_to_f32((uint16_t)(u1>>16))+q4_fp16_to_f32((uint16_t)(u3>>16));
    } else {
      a0=q4_b2f((uint16_t)(u0&0xFFFFu))+q4_b2f((uint16_t)(u2&0xFFFFu));
      a1=q4_b2f((uint16_t)(u0>>16))+q4_b2f((uint16_t)(u2>>16));
      a2=q4_b2f((uint16_t)(u1&0xFFFFu))+q4_b2f((uint16_t)(u3&0xFFFFu));
      a3=q4_b2f((uint16_t)(u1>>16))+q4_b2f((uint16_t)(u3>>16));
    }
  }
}

// exp126 Step2 output transform: E = bf16_in * su -> H128 blocks -> *dout*roww -> fp32 out.
template<int IN_MODE>
__global__ void __launch_bounds__(256) prefill_epi_h128_kernel(
        const void* __restrict__ xv, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ row_w,
        const float* __restrict__ row_scale,
        float* __restrict__ out, int M, int total_work, int pair_t){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb;
  int mb=work-row*nb;
  int base=mb*128+lane*4;
  float v0,v1,v2,v3;
  prefill_ld4pair<IN_MODE>(xv,row,M,base,pair_t,v0,v1,v2,v3);
  v0*=su[base+0]; v1*=su[base+1]; v2*=su[base+2]; v3*=su[base+3];
  { float a=v0+v1, b=v0-v1, c=v2+v3, d=v2-v3;
    v0=a+c; v1=b+d; v2=a-c; v3=b-d; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){
      v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3;
    } else {
      v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3;
    }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f)*(row_scale?row_scale[row]:1.0f);
  float* dst=out+(size_t)row*M+base;
  dst[0]=v0*sc*dout[base+0]*rw;
  dst[1]=v1*sc*dout[base+1]*rw;
  dst[2]=v2*sc*dout[base+2]*rw;
  dst[3]=v3*sc*dout[base+3]*rw;
}

// exp126 Step2: in-place HC injection h[t,4*H] += out[t,H] * inj[t,4].
__global__ void __launch_bounds__(256) prefill_inject_add_kernel(
        float* __restrict__ h, const float* __restrict__ out,
        const float* __restrict__ inj, int t){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  size_t total=(size_t)t*8192;
  if(i>=total) return;
  size_t row=i>>13;
  int d=(int)(i&8191);
  int stream=d>>11;
  int col=d&2047;
  h[i]+=out[row*2048+col]*inj[row*4+stream];
}

// exp126 Step2: fused MoE gate/up H128 epilogue (fp16 GEMM out) + SiLU*up -> hmid fp32 [T,512].
template<int IN_MODE>
__global__ void __launch_bounds__(256) prefill_moe_epi_act_h128_kernel(
        const void* __restrict__ xv, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ row_scale,
        float* __restrict__ hmid, int T, int pair_t){
  __shared__ float s[8][128];
  int row=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  if(row>=T) return;
  int base=warp*128+lane*4;
  float v0,v1,v2,v3;
  prefill_ld4pair<IN_MODE>(xv,row,1024,base,pair_t,v0,v1,v2,v3);
  v0*=su[base+0]; v1*=su[base+1]; v2*=su[base+2]; v3*=su[base+3];
  { float a=v0+v1, b=v0-v1, c=v2+v3, d=v2-v3;
    v0=a+c; v1=b+d; v2=a-c; v3=b-d; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f*row_scale[row];
  int lb=lane*4;
  s[warp][lb+0]=v0*sc*dout[base+0];
  s[warp][lb+1]=v1*sc*dout[base+1];
  s[warp][lb+2]=v2*sc*dout[base+2];
  s[warp][lb+3]=v3*sc*dout[base+3];
  __syncthreads();
  if(warp<4){
    int outb=warp*128+lb;
    #pragma unroll
    for(int i=0;i<4;i++){
      float g=s[warp][lb+i];
      float u=s[warp+4][lb+i];
      hmid[(size_t)row*512+outb+i]=(g/(1.0f+__expf(-g)))*u;
    }
  }
}

// exp126 Step2: H128 epilogue fp16 GEMM out with direct scatter-add into out[tok[row],M].
template<int IN_MODE>
__global__ void __launch_bounds__(256) prefill_epi_h128_scatter_kernel(
        const void* __restrict__ xv, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ row_w,
        const float* __restrict__ row_scale, const int32_t* __restrict__ tok,
        float* __restrict__ out, int M, int total_work, int pair_t){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb;
  int mb=work-row*nb;
  int base=mb*128+lane*4;
  float v0,v1,v2,v3;
  prefill_ld4pair<IN_MODE>(xv,row,M,base,pair_t,v0,v1,v2,v3);
  v0*=su[base+0]; v1*=su[base+1]; v2*=su[base+2]; v3*=su[base+3];
  { float a=v0+v1, b=v0-v1, c=v2+v3, d=v2-v3;
    v0=a+c; v1=b+d; v2=a-c; v3=b-d; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f)*(row_scale?row_scale[row]:1.0f);
  int t=tok[row];
  float* dst=out+(size_t)t*M+base;
  dst[0]+=v0*sc*dout[base+0]*rw;
  dst[1]+=v1*sc*dout[base+1]*rw;
  dst[2]+=v2*sc*dout[base+2]*rw;
  dst[3]+=v3*sc*dout[base+3]*rw;
}

// exp126 Step2 MoE gateup input: out[row,k] = bf16(B[tok[row],k] * sv[k]).
template<int OUT_MODE>
__global__ void __launch_bounds__(256) prefill_gather_scale_kernel(
        const float* __restrict__ B, const int32_t* __restrict__ tok_idx,
        const float* __restrict__ sv, void* __restrict__ outv, int N){
  int row=blockIdx.x;
  int col=blockIdx.y*256+threadIdx.x;
  if(col<N){
    int t=tok_idx[row];
    float v=B[(size_t)t*N+col]*sv[col];
    size_t o=(size_t)row*N+col;
    if constexpr(OUT_MODE==1) ((uint16_t*)outv)[o]=q4_bf16_from_f32(v);
    else if constexpr(OUT_MODE==2) ((uint16_t*)outv)[o]=q4_fp16_from_f32(v);
    else ((float*)outv)[o]=v;
  }
}

// exp136 pure-BF16 batched MoE prefill kernels (no FP16 activation downcasts).
// Gather Bpre[token,:] * gu_sv[expert,:] -> BF16 A rows for grouped BF16 GEMM.
__global__ void __launch_bounds__(256) prefill_moe_gather_bf16_kernel(
        const float* __restrict__ B, const int32_t* __restrict__ tok_idx,
        const int32_t* __restrict__ exp_idx, const float* __restrict__ sv_all,
        uint16_t* __restrict__ out, int T, int N){
  int row=blockIdx.x;
  if(row>=T) return;
  int tok=tok_idx[row], e=exp_idx[row];
  const float* br=B+(size_t)tok*N;
  const float* sr=sv_all+(size_t)e*N;
  uint16_t* orow=out+(size_t)row*N;
  for(int i=threadIdx.x;i<N;i+=256){
    float v=br[i]*sr[i];
    orow[i]=q4_bf16_from_f32(v);
  }
}

// Batched MoE down pre-WHT (N=512, one block per assignment row): x*din -> FWHT512 -> *sv[e] -> BF16.
__global__ void __launch_bounds__(256) prefill_moe_prewht_bf16_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv_all, const int32_t* __restrict__ exp_idx,
        uint16_t* __restrict__ out, int T){
  __shared__ float s[512];
  int row=blockIdx.x;
  if(row>=T) return;
  int e=exp_idx[row];
  const float* xr=x+(size_t)row*512;
  for(int i=threadIdx.x;i<512;i+=256) s[i]=xr[i]*din[i];
  __syncthreads();
  for(int step=1;step<512;step<<=1){
    for(int i=threadIdx.x;i<512;i+=256){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(512.0f);
  const float* sv=sv_all+(size_t)e*512;
  uint16_t* orow=out+(size_t)row*512;
  for(int i=threadIdx.x;i<512;i+=256){
    float v=s[i]*sc*sv[i];
    orow[i]=q4_bf16_from_f32(v);
  }
}

// Batched MoE gate/up H128 epilogue + SiLU*up on BF16 GEMM output [T,1024] -> hmid f32 [T,512].
__global__ void __launch_bounds__(256) prefill_moe_epi_act_bf16_batch_kernel(
        const uint16_t* __restrict__ xv, const float* __restrict__ su_all,
        const float* __restrict__ dout, const int32_t* __restrict__ exp_idx,
        float* __restrict__ hmid, int T){
  __shared__ float s[8][128];
  int row=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  if(row>=T) return;
  int e=exp_idx[row];
  int base=warp*128+lane*4;
  const uint16_t* xr=xv+(size_t)row*1024;
  uint2 raw=*reinterpret_cast<const uint2*>(xr+base);
  const float* su=su_all+(size_t)e*1024;
  float v0=q4_b2f((uint16_t)(raw.x&0xFFFFu))*su[base+0];
  float v1=q4_b2f((uint16_t)(raw.x>>16))*su[base+1];
  float v2=q4_b2f((uint16_t)(raw.y&0xFFFFu))*su[base+2];
  float v3=q4_b2f((uint16_t)(raw.y>>16))*su[base+3];
  { float a=v0+v1, b=v0-v1, c=v2+v3, d=v2-v3;
    v0=a+c; v1=b+d; v2=a-c; v3=b-d; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  int lb=lane*4;
  s[warp][lb+0]=v0*sc*dout[base+0];
  s[warp][lb+1]=v1*sc*dout[base+1];
  s[warp][lb+2]=v2*sc*dout[base+2];
  s[warp][lb+3]=v3*sc*dout[base+3];
  __syncthreads();
  if(warp<4){
    int outb=warp*128+lb;
    #pragma unroll
    for(int i=0;i<4;i++){
      float g=s[warp][lb+i];
      float u=s[warp+4][lb+i];
      hmid[(size_t)row*512+outb+i]=(g/(1.0f+__expf(-g)))*u;
    }
  }
}

// exp136 high-precision BF16 prefill kernels (padded-expert strided-batched GEMM path).
// Padded gate/up gather: grid(maxcnt,B); rows j>=cnt are zero-filled.
__global__ void __launch_bounds__(256) prefill_moe_gather_bf16_padded_pair_kernel(
        const float* __restrict__ B, const int32_t* __restrict__ sorted_tok,
        const int32_t* __restrict__ counts_slab, const int32_t* __restrict__ offs_slab,
        const int32_t* __restrict__ eids, const float* __restrict__ sv_all,
        uint16_t* __restrict__ out_hi, uint16_t* __restrict__ out_lo,
        int row_start, int maxcnt, int N){
  int j=blockIdx.x, b=blockIdx.y;
  int row=b*maxcnt+j;
  int cnt=counts_slab[b];
  uint16_t* oh=out_hi+(size_t)row*N;
  uint16_t* ol=out_lo+(size_t)row*N;
  if(j>=cnt){
    for(int i=threadIdx.x;i<N;i+=256){ oh[i]=0; ol[i]=0; }
    return;
  }
  int start=(b==0)?0:offs_slab[b-1];
  int srow=row_start+start+j;
  int tok=sorted_tok[srow], e=eids[b];
  const float* br=B+(size_t)tok*N;
  const float* sr=sv_all+(size_t)e*N;
  for(int i=threadIdx.x;i<N;i+=256){
    float v=br[i]*sr[i];
    uint16_t hi,lo; q4_bf16_split(v,hi,lo);
    oh[i]=hi; ol[i]=lo;
  }
}

// Padded down pre-WHT pair: grid(maxcnt,B), shared FWHT512, zero invalid rows.
__global__ void __launch_bounds__(256) prefill_moe_prewht_bf16_padded_pair_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv_all, const int32_t* __restrict__ counts_slab,
        const int32_t* __restrict__ eids, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, int maxcnt){
  __shared__ float s[512];
  int j=blockIdx.x, b=blockIdx.y;
  int row=b*maxcnt+j, cnt=counts_slab[b];
  uint16_t* oh=out_hi+(size_t)row*512;
  uint16_t* ol=out_lo+(size_t)row*512;
  if(j>=cnt){
    for(int i=threadIdx.x;i<512;i+=256){ oh[i]=0; ol[i]=0; }
    return;
  }
  int e=eids[b];
  const float* xr=x+(size_t)row*512;
  for(int i=threadIdx.x;i<512;i+=256) s[i]=xr[i]*din[i];
  __syncthreads();
  for(int step=1;step<512;step<<=1){
    for(int i=threadIdx.x;i<512;i+=256){
      if((i&step)==0){ float a=s[i], b2=s[i|step]; s[i]=a+b2; s[i|step]=a-b2; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(512.0f);
  const float* sv=sv_all+(size_t)e*512;
  for(int i=threadIdx.x;i<512;i+=256){
    float v=s[i]*sc*sv[i];
    uint16_t hi,lo; q4_bf16_split(v,hi,lo);
    oh[i]=hi; ol[i]=lo;
  }
}

// Triple GEMM gate/up epilogue + SiLU*up -> hmid f32; grid(maxcnt,B).
__global__ void __launch_bounds__(256) prefill_moe_epi_act_triple_kernel(
        const float* __restrict__ d1, const float* __restrict__ d2,
        const float* __restrict__ d3, const float* __restrict__ su_all,
        const float* __restrict__ dout, const int32_t* __restrict__ eids,
        float* __restrict__ hmid, int maxcnt){
  __shared__ float s[8][128];
  int j=blockIdx.x, b=blockIdx.y;
  int row=b*maxcnt+j, e=eids[b];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int base=warp*128+lane*4;
  size_t idx=(size_t)row*1024+base;
  float4 a=*reinterpret_cast<const float4*>(d1+idx);
  float4 c=*reinterpret_cast<const float4*>(d2+idx);
  float4 f=*reinterpret_cast<const float4*>(d3+idx);
  const float* su=su_all+(size_t)e*1024;
  float v0=(a.x+c.x+f.x)*su[base+0];
  float v1=(a.y+c.y+f.y)*su[base+1];
  float v2=(a.z+c.z+f.z)*su[base+2];
  float v3=(a.w+c.w+f.w)*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  int lb=lane*4;
  s[warp][lb+0]=v0*sc*dout[base+0];
  s[warp][lb+1]=v1*sc*dout[base+1];
  s[warp][lb+2]=v2*sc*dout[base+2];
  s[warp][lb+3]=v3*sc*dout[base+3];
  __syncthreads();
  if(warp<4){
    int outb=warp*128+lb;
    #pragma unroll
    for(int i=0;i<4;i++){
      float g=s[warp][lb+i];
      float u=s[warp+4][lb+i];
      hmid[(size_t)row*512+outb+i]=(g/(1.0f+__expf(-g)))*u;
    }
  }
}

// Dense triple GEMM H128 epilogue -> f32 output [T,M].
__global__ void __launch_bounds__(256) prefill_epi_h128_triple_kernel(
        const float* __restrict__ x1, const float* __restrict__ x2,
        const float* __restrict__ x3, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ row_w,
        float* __restrict__ out, int M, int total_work){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb, mb=work-row*nb;
  int base=mb*128+lane*4;
  size_t idx=(size_t)row*M+base;
  float4 a=*reinterpret_cast<const float4*>(x1+idx);
  float4 c=*reinterpret_cast<const float4*>(x2+idx);
  float4 f=*reinterpret_cast<const float4*>(x3+idx);
  float v0=(a.x+c.x+f.x)*su[base+0];
  float v1=(a.y+c.y+f.y)*su[base+1];
  float v2=(a.z+c.z+f.z)*su[base+2];
  float v3=(a.w+c.w+f.w)*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f);
  float* dst=out+idx;
  dst[0]=v0*sc*dout[base+0]*rw;
  dst[1]=v1*sc*dout[base+1]*rw;
  dst[2]=v2*sc*dout[base+2]*rw;
  dst[3]=v3*sc*dout[base+3]*rw;
}

// MoE down triple GEMM H128 epilogue + weighted scatter-add.
__global__ void __launch_bounds__(256) prefill_epi_h128_scatter_triple_kernel(
        const float* __restrict__ x1, const float* __restrict__ x2,
        const float* __restrict__ x3, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ row_w,
        const int32_t* __restrict__ tok, float* __restrict__ out,
        int M, int total_work){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb, mb=work-row*nb;
  int base=mb*128+lane*4;
  size_t idx=(size_t)row*M+base;
  float4 a=*reinterpret_cast<const float4*>(x1+idx);
  float4 c=*reinterpret_cast<const float4*>(x2+idx);
  float4 f=*reinterpret_cast<const float4*>(x3+idx);
  float v0=(a.x+c.x+f.x)*su[base+0];
  float v1=(a.y+c.y+f.y)*su[base+1];
  float v2=(a.z+c.z+f.z)*su[base+2];
  float v3=(a.w+c.w+f.w)*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f);
  int t=tok[row];
  float* dst=out+(size_t)t*M+base;
  dst[0]+=v0*sc*dout[base+0]*rw;
  dst[1]+=v1*sc*dout[base+1]*rw;
  dst[2]+=v2*sc*dout[base+2]*rw;
  dst[3]+=v3*sc*dout[base+3]*rw;
}

// HC RMSNorm + pair split for BF16 hi/lo activation GEMM.
__global__ void __launch_bounds__(256) prefill_hc_rmsnorm_pair_kernel(
        const float* __restrict__ h, const float* __restrict__ norm_w,
        float* __restrict__ out, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, int T, float eps){
  int t=blockIdx.x, g=blockIdx.y, tid=threadIdx.x;
  const float* hr=h+(size_t)t*8192+g*2048;
  float* orow=out+(size_t)t*8192+g*2048;
  uint16_t* oh=out_hi+(size_t)t*8192+g*2048;
  uint16_t* ol=out_lo+(size_t)t*8192+g*2048;
  float sum=0.f;
  #pragma unroll
  for(int k=0;k<8;k++){ float v=hr[tid+k*256]; sum+=v*v; }
  #pragma unroll
  for(int off=16;off>0;off>>=1) sum+=__shfl_xor(sum,off);
  __shared__ float sh[8];
  if((tid&31)==0) sh[tid>>5]=sum;
  __syncthreads();
  if(tid==0){
    float tot=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) tot+=sh[k];
    sh[0]=rsqrtf(tot*(1.0f/2048.0f)+eps);
  }
  __syncthreads();
  float rstd=sh[0];
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid+k*256;
    float v=(hr[i]*rstd)*(1.0f+norm_w[g*2048+i]);
    orow[i]=v;
    uint16_t hi,lo; q4_bf16_split(v,hi,lo);
    oh[i]=hi; ol[i]=lo;
  }
}

__global__ void __launch_bounds__(256) prefill_hc_rmsnorm_triple_kernel(
        const float* __restrict__ h, const float* __restrict__ norm_w,
        float* __restrict__ out, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, uint16_t* __restrict__ out_lo2,
        int T, float eps){
  int t=blockIdx.x, g=blockIdx.y, tid=threadIdx.x;
  const float* hr=h+(size_t)t*8192+g*2048;
  float* orow=out+(size_t)t*8192+g*2048;
  uint16_t* oh=out_hi+(size_t)t*8192+g*2048;
  uint16_t* ol=out_lo+(size_t)t*8192+g*2048;
  uint16_t* ol2=out_lo2+(size_t)t*8192+g*2048;
  float sum=0.f;
  #pragma unroll
  for(int k=0;k<8;k++){ float v=hr[tid+k*256]; sum+=v*v; }
  #pragma unroll
  for(int off=16;off>0;off>>=1) sum+=__shfl_xor(sum,off);
  __shared__ float sh[8];
  if((tid&31)==0) sh[tid>>5]=sum;
  __syncthreads();
  if(tid==0){
    float tot=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) tot+=sh[k];
    sh[0]=rsqrtf(tot*(1.0f/2048.0f)+eps);
  }
  __syncthreads();
  float rstd=sh[0];
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid+k*256;
    float v=(hr[i]*rstd)*(1.0f+norm_w[g*2048+i]);
    orow[i]=v;
    uint16_t hi,lo,lo2;
    q4_bf16_split(v,hi,lo);
    lo2=q4_bf16_from_f32(v-q4_b2f(hi)-q4_b2f(lo));
    oh[i]=hi; ol[i]=lo; ol2[i]=lo2;
  }
}
__global__ void __launch_bounds__(256) prefill_split_bf16_triple_kernel(
        const float* __restrict__ x, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, uint16_t* __restrict__ out_lo2, size_t n){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  if(i>=n) return;
  float v=x[i];
  uint16_t hi,lo,lo2;
  q4_bf16_split(v,hi,lo);
  lo2=q4_bf16_from_f32(v-q4_b2f(hi)-q4_b2f(lo));
  out_hi[i]=hi; out_lo[i]=lo; out_lo2[i]=lo2;
}

__global__ void __launch_bounds__(256) prefill_hc_wm_pair_kernel(
        const float* __restrict__ down2, float* __restrict__ wm, int T){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  if(i>=(size_t)T*256) return;
  int row=(int)(i>>8), j=(int)(i&255);
  float v=(down2[(size_t)row*260+j]+down2[(size_t)(row+T)*260+j])*0.25f;
  wm[i]=v*(1.0f/(1.0f+expf(-v)));
}

__global__ void __launch_bounds__(256) prefill_split_bf16_pair_kernel(
        const float* __restrict__ x, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, size_t n){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  if(i>=n) return;
  uint16_t hi,lo; q4_bf16_split(x[i],hi,lo);
  out_hi[i]=hi; out_lo[i]=lo;
}

__global__ void __launch_bounds__(256) prefill_hc_mix_pair_kernel(
        const float* __restrict__ up2, const float* __restrict__ normed,
        const float* __restrict__ down, float* __restrict__ mixed,
        float* __restrict__ inj, int T){
  int t=blockIdx.x, j=blockIdx.y*256+threadIdx.x;
  if(j>=2048) return;
  size_t u0=(size_t)t*8192+j, u1=u0+2048, u2=u0+4096, u3=u0+6144;
  size_t u0b=(size_t)(t+T)*8192+j, u1b=u0b+2048, u2b=u0b+4096, u3b=u0b+6144;
  float a=(1.0f/(1.0f+expf(-(up2[u0]+up2[u0b]))))*normed[u0];
  float b=(1.0f/(1.0f+expf(-(up2[u1]+up2[u1b]))))*normed[u1];
  float c=(1.0f/(1.0f+expf(-(up2[u2]+up2[u2b]))))*normed[u2];
  float d=(1.0f/(1.0f+expf(-(up2[u3]+up2[u3b]))))*normed[u3];
  mixed[(size_t)t*2048+j]=((a+b)+(c+d))*0.25f;
  if(inj && blockIdx.y==0 && threadIdx.x<4){
    int q=threadIdx.x;
    float v=(down[(size_t)t*260+256+q]+down[(size_t)(t+T)*260+256+q])*0.25f;
    inj[(size_t)t*4+q]=2.0f*(1.0f/(1.0f+expf(-v)));
  }
}

// exp136 block-decomposed MoE kernels: A_block [B,2mc,K] (hi rows then lo rows per expert),
// W_pair [B,K,2N] ([W_hi | W_lo] columns), D_block [B,2mc,2N] f32 (one strided-batched GEMM).
__global__ void __launch_bounds__(256) prefill_moe_gather_bf16_block_kernel(
        const float* __restrict__ B, const int32_t* __restrict__ sorted_tok,
        const int32_t* __restrict__ counts_slab, const int32_t* __restrict__ offs_slab,
        const int32_t* __restrict__ eids, const float* __restrict__ sv_all,
        uint16_t* __restrict__ out_block, int row_start, int mc, int N){
  int j=blockIdx.x, b=blockIdx.y;
  int row_hi=b*(2*mc)+j, row_lo=row_hi+mc;
  uint16_t* oh=out_block+(size_t)row_hi*N;
  uint16_t* ol=out_block+(size_t)row_lo*N;
  int cnt=counts_slab[b];
  if(j>=cnt){
    for(int i=threadIdx.x;i<N;i+=256){ oh[i]=0; ol[i]=0; }
    return;
  }
  int start=(b==0)?0:offs_slab[b-1];
  int srow=row_start+start+j;
  int tok=sorted_tok[srow], e=eids[b];
  const float* br=B+(size_t)tok*N;
  const float* sr=sv_all+(size_t)e*N;
  for(int i=threadIdx.x;i<N;i+=256){
    float v=br[i]*sr[i];
    uint16_t hi,lo; q4_bf16_split(v,hi,lo);
    oh[i]=hi; ol[i]=lo;
  }
}

__global__ void __launch_bounds__(256) prefill_moe_prewht_bf16_block_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        const float* __restrict__ sv_all, const int32_t* __restrict__ counts_slab,
        const int32_t* __restrict__ eids, uint16_t* __restrict__ out_block, int mc){
  __shared__ float s[512];
  int j=blockIdx.x, b=blockIdx.y;
  int prow=b*mc+j;
  int row_hi=b*(2*mc)+j, row_lo=row_hi+mc;
  uint16_t* oh=out_block+(size_t)row_hi*512;
  uint16_t* ol=out_block+(size_t)row_lo*512;
  int cnt=counts_slab[b];
  if(j>=cnt){
    for(int i=threadIdx.x;i<512;i+=256){ oh[i]=0; ol[i]=0; }
    return;
  }
  int e=eids[b];
  const float* xr=x+(size_t)prow*512;
  for(int i=threadIdx.x;i<512;i+=256) s[i]=xr[i]*din[i];
  __syncthreads();
  for(int step=1;step<512;step<<=1){
    for(int i=threadIdx.x;i<512;i+=256){
      if((i&step)==0){ float a=s[i], b2=s[i|step]; s[i]=a+b2; s[i|step]=a-b2; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(512.0f);
  const float* sv=sv_all+(size_t)e*512;
  for(int i=threadIdx.x;i<512;i+=256){
    float v=s[i]*sc*sv[i];
    uint16_t hi,lo; q4_bf16_split(v,hi,lo);
    oh[i]=hi; ol[i]=lo;
  }
}

__global__ void __launch_bounds__(256) prefill_moe_epi_act_block_kernel(
        const float* __restrict__ D, const float* __restrict__ su_all,
        const float* __restrict__ dout, const int32_t* __restrict__ eids,
        float* __restrict__ hmid, int mc){
  __shared__ float s[8][128];
  int j=blockIdx.x, b=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int base=warp*128+lane*4;
  int row_hi=b*(2*mc)+j, row_lo=row_hi+mc;
  constexpr int N=1024, LD=2048;
  size_t ihi=(size_t)row_hi*LD+base;
  size_t ilo=(size_t)row_lo*LD+base;
  float4 a=*reinterpret_cast<const float4*>(D+ihi);
  float4 c=*reinterpret_cast<const float4*>(D+ilo);
  float4 f=*reinterpret_cast<const float4*>(D+ihi+N);
  int e=eids[b];
  const float* su=su_all+(size_t)e*N;
  float v0=(a.x+c.x+f.x)*su[base+0];
  float v1=(a.y+c.y+f.y)*su[base+1];
  float v2=(a.z+c.z+f.z)*su[base+2];
  float v3=(a.w+c.w+f.w)*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  int lb=lane*4;
  s[warp][lb+0]=v0*sc*dout[base+0];
  s[warp][lb+1]=v1*sc*dout[base+1];
  s[warp][lb+2]=v2*sc*dout[base+2];
  s[warp][lb+3]=v3*sc*dout[base+3];
  __syncthreads();
  int prow=b*mc+j;
  if(warp<4){
    int outb=warp*128+lb;
    #pragma unroll
    for(int i=0;i<4;i++){
      float g=s[warp][lb+i];
      float u=s[warp+4][lb+i];
      hmid[(size_t)prow*512+outb+i]=(g/(1.0f+__expf(-g)))*u;
    }
  }
}

__global__ void __launch_bounds__(256) prefill_epi_scatter_block_kernel(
        const float* __restrict__ D, int b, int mc, int cnt,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ row_w, const int32_t* __restrict__ tok,
        float* __restrict__ out, int M, int total_work){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb, mb=work-row*nb;
  int base=mb*128+lane*4;
  int row_hi=b*(2*mc)+row, row_lo=row_hi+mc;
  int LD=2*M;
  size_t ihi=(size_t)row_hi*LD+base;
  size_t ilo=(size_t)row_lo*LD+base;
  float4 a=*reinterpret_cast<const float4*>(D+ihi);
  float4 c=*reinterpret_cast<const float4*>(D+ilo);
  float4 f=*reinterpret_cast<const float4*>(D+ihi+M);
  float v0=(a.x+c.x+f.x)*su[base+0];
  float v1=(a.y+c.y+f.y)*su[base+1];
  float v2=(a.z+c.z+f.z)*su[base+2];
  float v3=(a.w+c.w+f.w)*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f);
  int t=tok[row];
  float* dst=out+(size_t)t*M+base;
  dst[0]+=v0*sc*dout[base+0]*rw;
  dst[1]+=v1*sc*dout[base+1]*rw;
  dst[2]+=v2*sc*dout[base+2]*rw;
  dst[3]+=v3*sc*dout[base+3]*rw;
}

// exp136 fused batched unit-lower-triangular forward substitution (two RHS matrices).
// One 256-thread block per (batch*head*chunk) matrix; first V threads solve B1, next V solve B2.
__global__ void __launch_bounds__(256) gdn_solve_tri_pair_kernel(
        const float* __restrict__ L, const float* __restrict__ B1,
        const float* __restrict__ B2, float* __restrict__ X1, float* __restrict__ X2,
        int C, int V){
  int m=blockIdx.x, tid=threadIdx.x;
  int which=(tid>=V)?1:0;
  int col=tid-which*V;
  if(col>=V) return;
  const float* Lm=L+(size_t)m*C*C;
  const float* Bm=(which==0?B1:B2)+(size_t)m*C*V;
  float* Xm=(which==0?X1:X2)+(size_t)m*C*V;
  for(int t=0;t<C;t++){
    float acc=Bm[(size_t)t*V+col];
    const float* Lt=Lm+(size_t)t*C;
    for(int j=0;j<t;j++) acc-=Lt[j]*Xm[(size_t)j*V+col];
    Xm[(size_t)t*V+col]=acc;
  }
}

// exp136 persistent GDN chunk state loop: one block per (head, 32-col V tile), state in LDS.
// Inputs contiguous [H=32,nc,cs,K=128]/[...,V=128]; out token-major [L,H=32,V=128] f32.
template<int CS>
__global__ void __launch_bounds__(256) gdn_state_loop_kernel(
        const float* __restrict__ qs, const float* __restrict__ kcum,
        const float* __restrict__ intra, const float* __restrict__ ksv,
        const float* __restrict__ newv, const float* __restrict__ chunk_decay,
        float* __restrict__ state, float* __restrict__ out,
        int H, int nc, int K, int V, int Lorig){
  __shared__ float S[128][32];
  __shared__ float VN[CS][32];
  __shared__ float OP[CS][32];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int h=blockIdx.y;
  int vt=blockIdx.x;
  int vcol=vt*32+lane;
  for(int k=warp;k<128;k+=8) S[k][lane]=state[((size_t)h*K+k)*V+vcol];
  __syncthreads();
  for(int ci=0;ci<nc;ci++){
    size_t hc=((size_t)h*nc+ci);
    const float* qb=qs+hc*CS*K;
    const float* kb=kcum+hc*CS*K;
    const float* nb=newv+hc*CS*V;
    for(int row=warp;row<CS;row+=8){
      const float* qr=qb+(size_t)row*K;
      const float* kr=kb+(size_t)row*K;
      float aq=0.f, ak=0.f;
      for(int k=0;k<128;k++){
        float sv=S[k][lane];
        aq+=qr[k]*sv;
        ak+=kr[k]*sv;
      }
      VN[row][lane]=nb[(size_t)row*V+vcol]-ak;
      OP[row][lane]=aq;
    }
    __syncthreads();
    const float* ib=intra+hc*CS*CS;
    int base_tok=ci*CS;
    for(int row=warp;row<CS;row+=8){
      float acc=OP[row][lane];
      const float* ir=ib+(size_t)row*CS;
      for(int j=0;j<=row;j++) acc+=ir[j]*VN[j][lane];
      int gt=base_tok+row;
      if(gt<Lorig) out[((size_t)gt*H+h)*V+vcol]=acc;
    }
    const float* kb2=ksv+hc*CS*K;
    float dec=chunk_decay[hc];
    for(int k=warp;k<128;k+=8){
      float acc=0.f;
      for(int row=0;row<CS;row++) acc+=kb2[(size_t)row*K+k]*VN[row][lane];
      S[k][lane]=S[k][lane]*dec+acc;
    }
    __syncthreads();
  }
  for(int k=warp;k<128;k+=8) state[((size_t)h*K+k)*V+vcol]=S[k][lane];
}
template<int CS>
__global__ void __launch_bounds__(256) gdn_state_loop16_kernel(
        const float* __restrict__ qs, const float* __restrict__ kcum,
        const float* __restrict__ intra, const float* __restrict__ ksv,
        const float* __restrict__ newv, const float* __restrict__ chunk_decay,
        float* __restrict__ state, float* __restrict__ out,
        int H, int nc, int K, int V, int Lorig){
  __shared__ float S[128][16];
  __shared__ float VN[CS][16];
  __shared__ float OP[CS][16];
  int grp=threadIdx.x>>4; // 0..15 groups of 16 lanes
  int lane=threadIdx.x&15;
  int h=blockIdx.y;
  int vt=blockIdx.x;
  int vcol=vt*16+lane;
  for(int k=grp;k<128;k+=16) S[k][lane]=state[((size_t)h*K+k)*V+vcol];
  __syncthreads();
  for(int ci=0;ci<nc;ci++){
    size_t hc=((size_t)h*nc+ci);
    const float* qb=qs+hc*CS*K;
    const float* kb=kcum+hc*CS*K;
    const float* nb=newv+hc*CS*V;
    for(int row=grp;row<CS;row+=16){
      const float* qr=qb+(size_t)row*K;
      const float* kr=kb+(size_t)row*K;
      float aq=0.f, ak=0.f;
      for(int k=0;k<128;k++){
        float sv=S[k][lane];
        aq+=qr[k]*sv;
        ak+=kr[k]*sv;
      }
      VN[row][lane]=nb[(size_t)row*V+vcol]-ak;
      OP[row][lane]=aq;
    }
    __syncthreads();
    const float* ib=intra+hc*CS*CS;
    int base_tok=ci*CS;
    for(int row=grp;row<CS;row+=16){
      float acc=OP[row][lane];
      const float* ir=ib+(size_t)row*CS;
      for(int j=0;j<=row;j++) acc+=ir[j]*VN[j][lane];
      int gt=base_tok+row;
      if(gt<Lorig) out[((size_t)gt*H+h)*V+vcol]=acc;
    }
    const float* kb2=ksv+hc*CS*K;
    float dec=chunk_decay[hc];
    for(int k=grp;k<128;k+=16){
      float acc=0.f;
      for(int row=0;row<CS;row++) acc+=kb2[(size_t)row*K+k]*VN[row][lane];
      S[k][lane]=S[k][lane]*dec+acc;
    }
    __syncthreads();
  }
  for(int k=grp;k<128;k+=16) state[((size_t)h*K+k)*V+vcol]=S[k][lane];
}
template __global__ void gdn_state_loop16_kernel<128>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);
template __global__ void gdn_state_loop16_kernel<64>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);

template<int CS>
__global__ void __launch_bounds__(256) gdn_state_loop16v_kernel(
        const float* __restrict__ qs, const float* __restrict__ kcum,
        const float* __restrict__ intra, const float* __restrict__ ksv,
        const float* __restrict__ newv, const float* __restrict__ chunk_decay,
        float* __restrict__ state, float* __restrict__ out,
        int H, int nc, int K, int V, int Lorig){
  __shared__ float S[128][16];
  __shared__ float VN[CS][16];
  __shared__ float OP[CS][16];
  int grp=threadIdx.x>>4;
  int lane=threadIdx.x&15;
  int h=blockIdx.y;
  int vt=blockIdx.x;
  int vcol=vt*16+lane;
  int k0=grp*8;
  #pragma unroll
  for(int j=0;j<8;j++) S[k0+j][lane]=state[((size_t)h*K+k0+j)*V+vcol];
  __syncthreads();
  for(int ci=0;ci<nc;ci++){
    size_t hc=((size_t)h*nc+ci);
    const float* qb=qs+hc*CS*K;
    const float* kb=kcum+hc*CS*K;
    const float* nb=newv+hc*CS*V;
    for(int row=grp;row<CS;row+=16){
      const float* qr=qb+(size_t)row*K;
      const float* kr=kb+(size_t)row*K;
      float aq0=0.f, aq1=0.f, aq2=0.f, aq3=0.f;
      float ak0=0.f, ak1=0.f, ak2=0.f, ak3=0.f;
      #pragma unroll 4
      for(int k=0;k<128;k+=4){
        float4 q4=*reinterpret_cast<const float4*>(qr+k);
        float4 k4=*reinterpret_cast<const float4*>(kr+k);
        aq0+=q4.x*S[k+0][lane]; aq1+=q4.y*S[k+1][lane];
        aq2+=q4.z*S[k+2][lane]; aq3+=q4.w*S[k+3][lane];
        ak0+=k4.x*S[k+0][lane]; ak1+=k4.y*S[k+1][lane];
        ak2+=k4.z*S[k+2][lane]; ak3+=k4.w*S[k+3][lane];
      }
      float aq=(aq0+aq1)+(aq2+aq3);
      float ak=(ak0+ak1)+(ak2+ak3);
      VN[row][lane]=nb[(size_t)row*V+vcol]-ak;
      OP[row][lane]=aq;
    }
    __syncthreads();
    const float* ib=intra+hc*CS*CS;
    int base_tok=ci*CS;
    for(int row=grp;row<CS;row+=16){
      float acc=OP[row][lane];
      const float* ir=ib+(size_t)row*CS;
      int j=0;
      for(;j+3<=row;j+=4){
        float4 r4=*reinterpret_cast<const float4*>(ir+j);
        float o0=r4.x*VN[j+0][lane], o1=r4.y*VN[j+1][lane];
        float o2=r4.z*VN[j+2][lane], o3=r4.w*VN[j+3][lane];
        acc+=((o0+o1)+(o2+o3));
      }
      for(;j<=row;j++) acc+=ir[j]*VN[j][lane];
      int gt=base_tok+row;
      if(gt<Lorig) out[((size_t)gt*H+h)*V+vcol]=acc;
    }
    const float* kb2=ksv+hc*CS*K;
    float dec=chunk_decay[hc];
    float accv[8];
    #pragma unroll
    for(int j=0;j<8;j++) accv[j]=0.f;
    for(int row=0;row<CS;row++){
      float vn=VN[row][lane];
      const float* kr2=kb2+(size_t)row*K+k0;
      float4 a=*reinterpret_cast<const float4*>(kr2);
      float4 b=*reinterpret_cast<const float4*>(kr2+4);
      accv[0]+=a.x*vn; accv[1]+=a.y*vn; accv[2]+=a.z*vn; accv[3]+=a.w*vn;
      accv[4]+=b.x*vn; accv[5]+=b.y*vn; accv[6]+=b.z*vn; accv[7]+=b.w*vn;
    }
    #pragma unroll
    for(int j=0;j<8;j++) S[k0+j][lane]=S[k0+j][lane]*dec+accv[j];
    __syncthreads();
  }
  #pragma unroll
  for(int j=0;j<8;j++) state[((size_t)h*K+k0+j)*V+vcol]=S[k0+j][lane];
}
template __global__ void gdn_state_loop16v_kernel<64>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);
template __global__ void gdn_state_loop16v_kernel<128>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);template<int CS>
__global__ void __launch_bounds__(256) gdn_state_loop16vc_kernel(
        const float* __restrict__ qn, const float* __restrict__ kcum,
        const float* __restrict__ intra, const float* __restrict__ kn,
        const float* __restrict__ newv, const float* __restrict__ cum,
        float* __restrict__ state, float* __restrict__ out,
        int H, int nc, int K, int V, int Lorig){
  __shared__ float S[128][16];
  __shared__ float VN[CS][16];
  __shared__ float OP[CS][16];
  int grp=threadIdx.x>>4;
  int lane=threadIdx.x&15;
  int h=blockIdx.y;
  int vt=blockIdx.x;
  int vcol=vt*16+lane;
  int k0=grp*8;
  #pragma unroll
  for(int j=0;j<8;j++) S[k0+j][lane]=state[((size_t)h*K+k0+j)*V+vcol];
  __syncthreads();
  for(int ci=0;ci<nc;ci++){
    size_t hc=((size_t)h*nc+ci);
    const float* qb=qn+hc*CS*K;
    const float* kb=kcum+hc*CS*K;
    const float* nb=newv+hc*CS*V;
    const float* cb=cum+hc*CS;
    for(int row=grp;row<CS;row+=16){
      const float* qr=qb+(size_t)row*K;
      const float* kr=kb+(size_t)row*K;
      float eq=expf(cb[row]);
      float aq0=0.f, aq1=0.f, aq2=0.f, aq3=0.f;
      float ak0=0.f, ak1=0.f, ak2=0.f, ak3=0.f;
      #pragma unroll 4
      for(int k=0;k<128;k+=4){
        float4 q4=*reinterpret_cast<const float4*>(qr+k);
        float4 k4=*reinterpret_cast<const float4*>(kr+k);
        aq0+=(q4.x*eq)*S[k+0][lane]; aq1+=(q4.y*eq)*S[k+1][lane];
        aq2+=(q4.z*eq)*S[k+2][lane]; aq3+=(q4.w*eq)*S[k+3][lane];
        ak0+=k4.x*S[k+0][lane]; ak1+=k4.y*S[k+1][lane];
        ak2+=k4.z*S[k+2][lane]; ak3+=k4.w*S[k+3][lane];
      }
      float aq=(aq0+aq1)+(aq2+aq3);
      float ak=(ak0+ak1)+(ak2+ak3);
      VN[row][lane]=nb[(size_t)row*V+vcol]-ak;
      OP[row][lane]=aq;
    }
    __syncthreads();
    const float* ib=intra+hc*CS*CS;
    int base_tok=ci*CS;
    for(int row=grp;row<CS;row+=16){
      float acc=OP[row][lane];
      const float* ir=ib+(size_t)row*CS;
      int j=0;
      for(;j+3<=row;j+=4){
        float4 r4=*reinterpret_cast<const float4*>(ir+j);
        float o0=r4.x*VN[j+0][lane], o1=r4.y*VN[j+1][lane];
        float o2=r4.z*VN[j+2][lane], o3=r4.w*VN[j+3][lane];
        acc+=((o0+o1)+(o2+o3));
      }
      for(;j<=row;j++) acc+=ir[j]*VN[j][lane];
      int gt=base_tok+row;
      if(gt<Lorig) out[((size_t)gt*H+h)*V+vcol]=acc;
    }
    const float* kb2=kn+hc*CS*K;
    float dec=expf(cb[CS-1]);
    float lastc=cb[CS-1];
    float accv[8];
    #pragma unroll
    for(int j=0;j<8;j++) accv[j]=0.f;
    for(int row=0;row<CS;row++){
      float vn=VN[row][lane];
      float ek=expf(lastc-cb[row]);
      const float* kr2=kb2+(size_t)row*K+k0;
      float4 a=*reinterpret_cast<const float4*>(kr2);
      float4 b=*reinterpret_cast<const float4*>(kr2+4);
      accv[0]+=(a.x*ek)*vn; accv[1]+=(a.y*ek)*vn; accv[2]+=(a.z*ek)*vn; accv[3]+=(a.w*ek)*vn;
      accv[4]+=(b.x*ek)*vn; accv[5]+=(b.y*ek)*vn; accv[6]+=(b.z*ek)*vn; accv[7]+=(b.w*ek)*vn;
    }
    #pragma unroll
    for(int j=0;j<8;j++) S[k0+j][lane]=S[k0+j][lane]*dec+accv[j];
    __syncthreads();
  }
  #pragma unroll
  for(int j=0;j<8;j++) state[((size_t)h*K+k0+j)*V+vcol]=S[k0+j][lane];
}
template __global__ void gdn_state_loop16vc_kernel<64>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);

template __global__ void gdn_state_loop_kernel<128>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);
template __global__ void gdn_state_loop_kernel<64>(const float*,const float*,const float*,const float*,const float*,const float*,float*,float*,int,int,int,int,int);

// exp136 single-output MoE epilogues for 3-term accumulator GEMM D [B,mc,N].
__global__ void __launch_bounds__(256) prefill_moe_epi_act_single_kernel(
        const float* __restrict__ D, const float* __restrict__ su_all,
        const float* __restrict__ dout, const int32_t* __restrict__ eids,
        float* __restrict__ hmid, int mc){
  __shared__ float s[8][128];
  int j=blockIdx.x, b=blockIdx.y;
  int row=b*mc+j;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int base=warp*128+lane*4;
  float4 a=*reinterpret_cast<const float4*>(D+(size_t)row*1024+base);
  int e=eids[b];
  const float* su=su_all+(size_t)e*1024;
  float v0=a.x*su[base+0], v1=a.y*su[base+1], v2=a.z*su[base+2], v3=a.w*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  int lb=lane*4;
  s[warp][lb+0]=v0*sc*dout[base+0];
  s[warp][lb+1]=v1*sc*dout[base+1];
  s[warp][lb+2]=v2*sc*dout[base+2];
  s[warp][lb+3]=v3*sc*dout[base+3];
  __syncthreads();
  if(warp<4){
    int outb=warp*128+lb;
    #pragma unroll
    for(int i=0;i<4;i++){
      float g=s[warp][lb+i];
      float u=s[warp+4][lb+i];
      hmid[(size_t)row*512+outb+i]=(g/(1.0f+__expf(-g)))*u;
    }
  }
}

__global__ void __launch_bounds__(256) prefill_epi_scatter_single_kernel(
        const float* __restrict__ D, int b, int mc, int cnt,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ row_w, const int32_t* __restrict__ tok,
        float* __restrict__ out, int M, int total_work){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb, mb=work-row*nb;
  int base=mb*128+lane*4;
  int prow=b*mc+row;
  float4 a=*reinterpret_cast<const float4*>(D+(size_t)prow*M+base);
  float v0=a.x*su[base+0], v1=a.y*su[base+1], v2=a.z*su[base+2], v3=a.w*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f);
  int t=tok[row];
  float* dst=out+(size_t)t*M+base;
  dst[0]+=v0*sc*dout[base+0]*rw;
  dst[1]+=v1*sc*dout[base+1]*rw;
  dst[2]+=v2*sc*dout[base+2]*rw;
  dst[3]+=v3*sc*dout[base+3]*rw;
}

// exp136 stacked-pair epilogues: D layout [B,2mc,N] (top=mc rows, bottom=mc rows),
// epilogue sums top+bottom (hi*Whi+hi*Wlo + lo*Whi) before su/dout.
__global__ void __launch_bounds__(256) prefill_moe_epi_act_single_stack_kernel(
        const float* __restrict__ D, const float* __restrict__ su_all,
        const float* __restrict__ dout, const int32_t* __restrict__ eids,
        float* __restrict__ hmid, int mc){
  __shared__ float s[8][128];
  int j=blockIdx.x, b=blockIdx.y;
  int row=b*mc+j;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int base=warp*128+lane*4;
  size_t r0=(size_t)(b*2*mc+j), r1=r0+mc;
  float4 a=*reinterpret_cast<const float4*>(D+r0*1024+base);
  float4 c=*reinterpret_cast<const float4*>(D+r1*1024+base);
  a.x+=c.x; a.y+=c.y; a.z+=c.z; a.w+=c.w;
  int e=eids[b];
  const float* su=su_all+(size_t)e*1024;
  float v0=a.x*su[base+0], v1=a.y*su[base+1], v2=a.z*su[base+2], v3=a.w*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  int lb=lane*4;
  s[warp][lb+0]=v0*sc*dout[base+0];
  s[warp][lb+1]=v1*sc*dout[base+1];
  s[warp][lb+2]=v2*sc*dout[base+2];
  s[warp][lb+3]=v3*sc*dout[base+3];
  __syncthreads();
  if(warp<4){
    int outb=warp*128+lb;
    #pragma unroll
    for(int i=0;i<4;i++){
      float g=s[warp][lb+i];
      float u=s[warp+4][lb+i];
      hmid[(size_t)row*512+outb+i]=(g/(1.0f+__expf(-g)))*u;
    }
  }
}
__global__ void __launch_bounds__(256) prefill_epi_scatter_single_stack_kernel(
        const float* __restrict__ D, int b, int mc, int cnt,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ row_w, const int32_t* __restrict__ tok,
        float* __restrict__ out, int M, int total_work){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int work=blockIdx.x*8+warp;
  if(work>=total_work) return;
  int nb=M>>7;
  int row=work/nb, mb=work-row*nb;
  int base=mb*128+lane*4;
  size_t prow=(size_t)(b*2*mc+row);
  float4 a=*reinterpret_cast<const float4*>(D+prow*M+base);
  float4 c=*reinterpret_cast<const float4*>(D+(prow+mc)*M+base);
  a.x+=c.x; a.y+=c.y; a.z+=c.z; a.w+=c.w;
  float v0=a.x*su[base+0], v1=a.y*su[base+1], v2=a.z*su[base+2], v3=a.w*su[base+3];
  { float x=v0+v1, y=v0-v1, z=v2+v3, w=v2-v3;
    v0=x+z; v1=y+w; v2=x-z; v3=y-w; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float o0=__shfl_xor(v0,m), o1=__shfl_xor(v1,m), o2=__shfl_xor(v2,m), o3=__shfl_xor(v3,m);
    if(lane&m){ v0=o0-v0; v1=o1-v1; v2=o2-v2; v3=o3-v3; }
    else { v0=v0+o0; v1=v1+o1; v2=v2+o2; v3=v3+o3; }
  }
  float sc=0.08838834764831845f;
  float rw=(row_w?row_w[row]:1.0f);
  int t=tok[row];
  float* dst=out+(size_t)t*M+base;
  dst[0]+=v0*sc*dout[base+0]*rw;
  dst[1]+=v1*sc*dout[base+1]*rw;
  dst[2]+=v2*sc*dout[base+2]*rw;
  dst[3]+=v3*sc*dout[base+3]*rw;
}

// exp136 fused GDN chunk prep: conv[L,8192] + ba[L,64] -> normalized repeated q/k,
// v_beta, k_beta, decay in [H=32,nc,cs,K=128] contiguous flattened layouts.
__global__ void __launch_bounds__(256) gdn_prep_chunk_kernel(
        const float* __restrict__ conv, const float* __restrict__ ba,
        const float* __restrict__ Alog, const float* __restrict__ dtb,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vb,
        float* __restrict__ kb, float* __restrict__ decay,
        int L, int TL){
  int tok=blockIdx.x, kh=blockIdx.y;
  int tid=threadIdx.x, d=tid&127, which=tid>>7;
  int h=kh*2+which;
  __shared__ float qsh[128], ksh[128], redq[4], redk[4], sn[2];
  bool valid=tok<L;
  if(tid<128){
    float q=valid?conv[(size_t)tok*8192+kh*128+tid]:0.f;
    float k=valid?conv[(size_t)tok*8192+2048+kh*128+tid]:0.f;
    qsh[tid]=q; ksh[tid]=k;
    float sq=q*q, sk=k*k;
    #pragma unroll
    for(int off=16;off>0;off>>=1){
      sq+=__shfl_xor(sq,off); sk+=__shfl_xor(sk,off);
    }
    if((tid&31)==0){ redq[tid>>5]=sq; redk[tid>>5]=sk; }
  }
  __syncthreads();
  if(tid==0){
    float sq=redq[0]+redq[1]+redq[2]+redq[3];
    float sk=redk[0]+redk[1]+redk[2]+redk[3];
    sn[0]=rsqrtf(sq+1e-6f)*rsqrtf(128.0f);
    sn[1]=rsqrtf(sk+1e-6f);
  }
  __syncthreads();
  float qv=qsh[d]*sn[0];
  float kv=ksh[d]*sn[1];
  float beta=0.f, g=0.f;
  if(valid){
    float braw=ba[(size_t)tok*64+h];
    beta=1.0f/(1.0f+expf(-braw));
    float x=ba[(size_t)tok*64+32+h]+dtb[h];
    float sp=(x>20.f)?x:log1pf(expf(x));
    g=-expf(Alog[h])*sp;
  }
  float vv=valid?conv[(size_t)tok*8192+4096+h*128+d]:0.f;
  size_t o=(size_t)h*TL*128+(size_t)tok*128+d;
  qn[o]=qv; kn[o]=kv; vb[o]=vv*beta; kb[o]=kv*beta;
  if(d==0) decay[(size_t)h*TL+tok]=g;
}

// exp136 fused GDN conv1d+SiLU + chunk prep (no intermediate conv tensor).
__global__ void __launch_bounds__(256) gdn_conv_prep_chunk_kernel(
        const float* __restrict__ qkv, const float* __restrict__ ba,
        const float* __restrict__ conv_w, const float* __restrict__ conv_state,
        const float* __restrict__ Alog, const float* __restrict__ dtb,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vb,
        float* __restrict__ kb, float* __restrict__ decay,
        int L, int TL){
  int tok=blockIdx.x, kh=blockIdx.y;
  int tid=threadIdx.x, d=tid&127, which=tid>>7;
  int h=kh*2+which;
  __shared__ float qsh[128], ksh[128], redq[4], redk[4], sn[2];
  bool valid=tok<L;
  auto conv_ch=[&](int ch)->float{
    if(!valid) return 0.f;
    const float* w=conv_w+(size_t)ch*4;
    const float* st=conv_state+(size_t)ch;
    auto ld=[&](int idx)->float{
      return (idx<0)?st[(size_t)(idx+3)*8192]:qkv[(size_t)idx*8192+ch];
    };
    float x0=ld(tok-3), x1=ld(tok-2), x2=ld(tok-1), x3=ld(tok);
    float acc=__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(x0,w[0]),__fmul_rn(x1,w[1])),
                                  __fmul_rn(x2,w[2])),__fmul_rn(x3,w[3]));
    float sig=1.0f/(1.0f+expf(-acc));
    return __fmul_rn(acc,sig);
  };
  if(tid<128){
    float q=conv_ch(kh*128+tid);
    float k=conv_ch(2048+kh*128+tid);
    qsh[tid]=q; ksh[tid]=k;
    float sq=q*q, sk=k*k;
    #pragma unroll
    for(int off=16;off>0;off>>=1){
      sq+=__shfl_xor(sq,off); sk+=__shfl_xor(sk,off);
    }
    if((tid&31)==0){ redq[tid>>5]=sq; redk[tid>>5]=sk; }
  }
  float vconv=conv_ch(4096+h*128+d);
  __syncthreads();
  if(tid==0){
    float sq=redq[0]+redq[1]+redq[2]+redq[3];
    float sk=redk[0]+redk[1]+redk[2]+redk[3];
    sn[0]=rsqrtf(sq+1e-6f)*rsqrtf(128.0f);
    sn[1]=rsqrtf(sk+1e-6f);
  }
  __syncthreads();
  float qv=qsh[d]*sn[0];
  float kv=ksh[d]*sn[1];
  float beta=0.f, g=0.f;
  if(valid){
    float braw=ba[(size_t)tok*64+h];
    beta=1.0f/(1.0f+expf(-braw));
    float x=ba[(size_t)tok*64+32+h]+dtb[h];
    float sp=(x>20.f)?x:log1pf(expf(x));
    g=-expf(Alog[h])*sp;
  }
  float vv=valid?vconv*beta:0.f;
  size_t o=(size_t)h*TL*128+(size_t)tok*128+d;
  qn[o]=qv; kn[o]=kv; vb[o]=vv; kb[o]=kv*beta;
  if(d==0) decay[(size_t)h*TL+tok]=g;
}

// exp136 GDN post-prep scaling: per (head, chunk) produce q_scaled, key_scaled, decayed_k, chunk_decay.
template<int CS>
__global__ void __launch_bounds__(128) gdn_scale_chunk_kernel(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ kb, const float* __restrict__ cum,
        float* __restrict__ qs, float* __restrict__ ks,
        float* __restrict__ dk, float* __restrict__ chunk_decay,
        int nc){
  __shared__ float esh[CS], fsh[CS];
  int h=blockIdx.x, ci=blockIdx.y, tid=threadIdx.x;
  const float* cb=cum+((size_t)h*nc+ci)*CS;
  float last=cb[CS-1];
  if(tid<CS){
    float cv=cb[tid];
    esh[tid]=expf(cv);
    fsh[tid]=expf(last-cv);
  }
  __syncthreads();
  size_t base=((size_t)h*nc+ci)*CS*128;
  for(int t=0;t<CS;t++){
    size_t idx=base+(size_t)t*128+tid;
    float qv=qn[idx], kv=kn[idx], kbv=kb[idx];
    qs[idx]=qv*esh[t];
    ks[idx]=kv*fsh[t];
    dk[idx]=kbv*esh[t];
  }
  if(tid==0) chunk_decay[(size_t)h*nc+ci]=expf(last);
}
template __global__ void gdn_scale_chunk_kernel<64>(const float*,const float*,const float*,const float*,float*,float*,float*,float*,int);
template __global__ void gdn_scale_chunk_kernel<128>(const float*,const float*,const float*,const float*,float*,float*,float*,float*,int);

// exp136 sparse QSA attention kernel: one 256-thread block per query; 16 q heads x 16 lanes,
// each lane owns 16 contiguous dims (vectorized 16-value K/V loads, coalesced across lanes).
// Support = top `ng` 4-token groups + current partial-group tail (ng<=512). Modes 0/1/3.
template<int MODE>
DEV_INLINE float qsa_dot16(const void* cache, const uint16_t* scales,
        int tok, int kh, int base, const float* q){
  float d=0.f;
  if constexpr(MODE==0){
    const float* p=((const float*)cache)+((size_t)tok*2+kh)*256+base;
    float4 a0=*reinterpret_cast<const float4*>(p+0);
    float4 a1=*reinterpret_cast<const float4*>(p+4);
    float4 a2=*reinterpret_cast<const float4*>(p+8);
    float4 a3=*reinterpret_cast<const float4*>(p+12);
    d=q[0]*a0.x+q[1]*a0.y+q[2]*a0.z+q[3]*a0.w
     +q[4]*a1.x+q[5]*a1.y+q[6]*a1.z+q[7]*a1.w
     +q[8]*a2.x+q[9]*a2.y+q[10]*a2.z+q[11]*a2.w
     +q[12]*a3.x+q[13]*a3.y+q[14]*a3.z+q[15]*a3.w;
  } else if constexpr(MODE==1){
    const uint16_t* p=((const uint16_t*)cache)+((size_t)tok*2+kh)*256+base;
    uint4 a=*reinterpret_cast<const uint4*>(p);
    uint4 b=*reinterpret_cast<const uint4*>(p+8);
    uint32_t w[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    #pragma unroll
    for(int i=0;i<8;i++){
      float v0=__uint_as_float((w[i]&0xFFFFu)<<16);
      float v1=__uint_as_float((w[i]&0xFFFF0000u));
      d+=q[2*i]*v0+q[2*i+1]*v1;
    }
  } else {
    const uint8_t* cp=((const uint8_t*)cache)+((size_t)tok*2+kh)*128+(base>>1);
    uint2 raw=*reinterpret_cast<const uint2*>(cp);
    uint32_t w[2]={raw.x,raw.y};
    uint16_t sb=scales[((size_t)tok*2+kh)*8+(base>>5)];
    float sc=q4_fp16_to_f32(sb);
    int bi=0;
    #pragma unroll
    for(int k=0;k<2;k++){
      uint32_t ww=w[k];
      #pragma unroll
      for(int j=0;j<8;j++){
        int qv=(int)((ww>>(j*4))&15u);
        if(qv>=8) qv-=16;
        d+=q[bi]*((float)qv*sc);
        bi++;
      }
    }
  }
  return d;
}
template<int MODE>
DEV_INLINE void qsa_pv16(const void* cache, const uint16_t* scales,
        int tok, int kh, int base, float p, float* o){
  if constexpr(MODE==0){
    const float* pp=((const float*)cache)+((size_t)tok*2+kh)*256+base;
    float4 a0=*reinterpret_cast<const float4*>(pp+0);
    float4 a1=*reinterpret_cast<const float4*>(pp+4);
    float4 a2=*reinterpret_cast<const float4*>(pp+8);
    float4 a3=*reinterpret_cast<const float4*>(pp+12);
    o[0]+=p*a0.x; o[1]+=p*a0.y; o[2]+=p*a0.z; o[3]+=p*a0.w;
    o[4]+=p*a1.x; o[5]+=p*a1.y; o[6]+=p*a1.z; o[7]+=p*a1.w;
    o[8]+=p*a2.x; o[9]+=p*a2.y; o[10]+=p*a2.z; o[11]+=p*a2.w;
    o[12]+=p*a3.x; o[13]+=p*a3.y; o[14]+=p*a3.z; o[15]+=p*a3.w;
  } else if constexpr(MODE==1){
    const uint16_t* pp=((const uint16_t*)cache)+((size_t)tok*2+kh)*256+base;
    uint4 a=*reinterpret_cast<const uint4*>(pp);
    uint4 b=*reinterpret_cast<const uint4*>(pp+8);
    uint32_t w[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
    #pragma unroll
    for(int i=0;i<8;i++){
      float v0=__uint_as_float((w[i]&0xFFFFu)<<16);
      float v1=__uint_as_float((w[i]&0xFFFF0000u));
      o[2*i]+=p*v0; o[2*i+1]+=p*v1;
    }
  } else {
    const uint8_t* cp=((const uint8_t*)cache)+((size_t)tok*2+kh)*128+(base>>1);
    uint2 raw=*reinterpret_cast<const uint2*>(cp);
    uint32_t w[2]={raw.x,raw.y};
    uint16_t sb=scales[((size_t)tok*2+kh)*8+(base>>5)];
    float sc=q4_fp16_to_f32(sb);
    int bi=0;
    #pragma unroll
    for(int k=0;k<2;k++){
      uint32_t ww=w[k];
      #pragma unroll
      for(int j=0;j<8;j++){
        int qv=(int)((ww>>(j*4))&15u);
        if(qv>=8) qv-=16;
        o[bi]+=p*((float)qv*sc);
        bi++;
      }
    }
  }
}
// exp136 paired-head BF16 QSA kernel: 128 threads/block, each thread owns 2 q heads that
// share the same KV head, halving global KV loads with arithmetic identical to mode-1.
__global__ void __launch_bounds__(128) qsa_sparse_attn_pair1_kernel(
        const float* __restrict__ qpos, const int32_t* __restrict__ topg,
        const void* __restrict__ kc, const void* __restrict__ vc,
        float* __restrict__ out, int c0, int T, int ng){
  int row=blockIdx.x;
  if(row>=T) return;
  int tid=threadIdx.x;
  int p=tid>>4, lane=tid&15;
  int h0=p*2, h1=h0+1, kh=p>>2;
  int base=lane*16;
  const float* qp0=qpos+((size_t)row*16+h0)*256+base;
  const float* qp1=qpos+((size_t)row*16+h1)*256+base;
  float q0[16], q1[16], o0[16], o1[16];
  {
    float4 a0=*reinterpret_cast<const float4*>(qp0+0);
    float4 a1=*reinterpret_cast<const float4*>(qp0+4);
    float4 a2=*reinterpret_cast<const float4*>(qp0+8);
    float4 a3=*reinterpret_cast<const float4*>(qp0+12);
    q0[0]=a0.x; q0[1]=a0.y; q0[2]=a0.z; q0[3]=a0.w;
    q0[4]=a1.x; q0[5]=a1.y; q0[6]=a1.z; q0[7]=a1.w;
    q0[8]=a2.x; q0[9]=a2.y; q0[10]=a2.z; q0[11]=a2.w;
    q0[12]=a3.x; q0[13]=a3.y; q0[14]=a3.z; q0[15]=a3.w;
    float4 b0=*reinterpret_cast<const float4*>(qp1+0);
    float4 b1=*reinterpret_cast<const float4*>(qp1+4);
    float4 b2=*reinterpret_cast<const float4*>(qp1+8);
    float4 b3=*reinterpret_cast<const float4*>(qp1+12);
    q1[0]=b0.x; q1[1]=b0.y; q1[2]=b0.z; q1[3]=b0.w;
    q1[4]=b1.x; q1[5]=b1.y; q1[6]=b1.z; q1[7]=b1.w;
    q1[8]=b2.x; q1[9]=b2.y; q1[10]=b2.z; q1[11]=b2.w;
    q1[12]=b3.x; q1[13]=b3.y; q1[14]=b3.z; q1[15]=b3.w;
  }
  #pragma unroll
  for(int i=0;i<16;i++){ o0[i]=0.f; o1[i]=0.f; }
  float m0=-1e30f, l0=0.f, m1=-1e30f, l1=0.f;
  const uint16_t* kc16=(const uint16_t*)kc;
  const uint16_t* vc16=(const uint16_t*)vc;
  #define QSA_PAIR_PROC(TOK) { \
    size_t off_=((size_t)(TOK)*2+kh)*256+base; \
    const uint4 a=*reinterpret_cast<const uint4*>(kc16+off_); \
    const uint4 b=*reinterpret_cast<const uint4*>(kc16+off_+8); \
    uint32_t wk[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w}; \
    float kf[16]; \
    _Pragma("unroll") \
    for(int i_=0;i_<8;i_++){ \
      kf[2*i_]=__uint_as_float((wk[i_]&0xFFFFu)<<16); \
      kf[2*i_+1]=__uint_as_float(wk[i_]&0xFFFF0000u); \
    } \
    float d0=0.f, d1=0.f; \
    _Pragma("unroll") \
    for(int i_=0;i_<8;i_++){ \
      d0+=q0[2*i_]*kf[2*i_]+q0[2*i_+1]*kf[2*i_+1]; \
      d1+=q1[2*i_]*kf[2*i_]+q1[2*i_+1]*kf[2*i_+1]; \
    } \
    _Pragma("unroll") \
    for(int off_=8;off_>=1;off_>>=1){ d0+=__shfl_xor(d0,off_); d1+=__shfl_xor(d1,off_); } \
    float sc0=d0*0.0625f, sc1=d1*0.0625f; \
    if(sc0>m0){ float al_=__expf(m0-sc0); l0*=al_; _Pragma("unroll") for(int i_=0;i_<16;i_++) o0[i_]*=al_; m0=sc0; } \
    float pp0=__expf(sc0-m0); l0+=pp0; \
    if(sc1>m1){ float al_=__expf(m1-sc1); l1*=al_; _Pragma("unroll") for(int i_=0;i_<16;i_++) o1[i_]*=al_; m1=sc1; } \
    float pp1=__expf(sc1-m1); l1+=pp1; \
    const uint4 av=*reinterpret_cast<const uint4*>(vc16+off_); \
    const uint4 bv=*reinterpret_cast<const uint4*>(vc16+off_+8); \
    uint32_t wv[8]={av.x,av.y,av.z,av.w,bv.x,bv.y,bv.z,bv.w}; \
    _Pragma("unroll") \
    for(int i_=0;i_<8;i_++){ \
      float v0_=__uint_as_float((wv[i_]&0xFFFFu)<<16); \
      float v1_=__uint_as_float(wv[i_]&0xFFFF0000u); \
      o0[2*i_]+=pp0*v0_; o0[2*i_+1]+=pp0*v1_; \
      o1[2*i_]+=pp1*v0_; o1[2*i_+1]+=pp1*v1_; \
    } \
  }
  int pos=c0+row;
  if(ng<0){
    for(int tok=0;tok<=pos;tok++) QSA_PAIR_PROC(tok);
  } else {
    const int32_t* tg=topg+(size_t)row*ng;
    for(int g=0;g<ng;g++){
      int tb=tg[g]*4;
      QSA_PAIR_PROC(tb+0);
      QSA_PAIR_PROC(tb+1);
      QSA_PAIR_PROC(tb+2);
      QSA_PAIR_PROC(tb+3);
    }
    int rem=pos&3;
    if(rem<3){
      int ts=pos-rem;
      for(int d=0;d<=rem;d++) QSA_PAIR_PROC(ts+d);
    }
  }
  #undef QSA_PAIR_PROC
  float inv0=1.0f/l0, inv1=1.0f/l1;
  float* op0=out+((size_t)row*16+h0)*256+base;
  float* op1=out+((size_t)row*16+h1)*256+base;
  float4 a0=make_float4(o0[0]*inv0,o0[1]*inv0,o0[2]*inv0,o0[3]*inv0);
  float4 a1=make_float4(o0[4]*inv0,o0[5]*inv0,o0[6]*inv0,o0[7]*inv0);
  float4 a2=make_float4(o0[8]*inv0,o0[9]*inv0,o0[10]*inv0,o0[11]*inv0);
  float4 a3=make_float4(o0[12]*inv0,o0[13]*inv0,o0[14]*inv0,o0[15]*inv0);
  *reinterpret_cast<float4*>(op0+0)=a0; *reinterpret_cast<float4*>(op0+4)=a1;
  *reinterpret_cast<float4*>(op0+8)=a2; *reinterpret_cast<float4*>(op0+12)=a3;
  float4 b0=make_float4(o1[0]*inv1,o1[1]*inv1,o1[2]*inv1,o1[3]*inv1);
  float4 b1=make_float4(o1[4]*inv1,o1[5]*inv1,o1[6]*inv1,o1[7]*inv1);
  float4 b2=make_float4(o1[8]*inv1,o1[9]*inv1,o1[10]*inv1,o1[11]*inv1);
  float4 b3=make_float4(o1[12]*inv1,o1[13]*inv1,o1[14]*inv1,o1[15]*inv1);
  *reinterpret_cast<float4*>(op1+0)=b0; *reinterpret_cast<float4*>(op1+4)=b1;
  *reinterpret_cast<float4*>(op1+8)=b2; *reinterpret_cast<float4*>(op1+12)=b3;
}

template<int MODE>
__global__ void __launch_bounds__(256) qsa_sparse_attn_kernel(
        const float* __restrict__ qpos, const int32_t* __restrict__ topg,
        const void* __restrict__ kc, const void* __restrict__ vc,
        const uint16_t* __restrict__ ks, const uint16_t* __restrict__ vs,
        float* __restrict__ out, int c0, int T, int ng){
  int row=blockIdx.x;
  if(row>=T) return;
  int tid=threadIdx.x;
  int h=tid>>4, lane=tid&15, kh=h>>3;
  int base=lane*16;
  const float* qp=qpos+((size_t)row*16+h)*256+base;
  float qreg[16], oreg[16];
  {
    float4 a0=*reinterpret_cast<const float4*>(qp+0);
    float4 a1=*reinterpret_cast<const float4*>(qp+4);
    float4 a2=*reinterpret_cast<const float4*>(qp+8);
    float4 a3=*reinterpret_cast<const float4*>(qp+12);
    qreg[0]=a0.x; qreg[1]=a0.y; qreg[2]=a0.z; qreg[3]=a0.w;
    qreg[4]=a1.x; qreg[5]=a1.y; qreg[6]=a1.z; qreg[7]=a1.w;
    qreg[8]=a2.x; qreg[9]=a2.y; qreg[10]=a2.z; qreg[11]=a2.w;
    qreg[12]=a3.x; qreg[13]=a3.y; qreg[14]=a3.z; qreg[15]=a3.w;
  }
  #pragma unroll
  for(int i=0;i<16;i++) oreg[i]=0.f;
  float m=-1e30f, l=0.f;
  #define QSA_PROC_TOK(TOK) { \
    int tok_=(TOK); \
    float d_=qsa_dot16<MODE>(kc,ks,tok_,kh,base,qreg); \
    _Pragma("unroll") \
    for(int off_=8;off_>=1;off_>>=1) d_+=__shfl_xor(d_,off_); \
    float sc_=d_*0.0625f; \
    if(sc_>m){ \
      float al_=__expf(m-sc_); \
      l*=al_; \
      _Pragma("unroll") \
      for(int i_=0;i_<16;i_++) oreg[i_]*=al_; \
      m=sc_; \
    } \
    float p_=__expf(sc_-m); \
    l+=p_; \
    qsa_pv16<MODE>(vc,vs,tok_,kh,base,p_,oreg); \
  }
  int pos=c0+row;
  if(ng<0){
    for(int tok=0;tok<=pos;tok++) QSA_PROC_TOK(tok);
  } else {
    const int32_t* tg=topg+(size_t)row*ng;
    for(int g=0;g<ng;g++){
      int grp=tg[g];
      int tb=grp*4;
      QSA_PROC_TOK(tb+0);
      QSA_PROC_TOK(tb+1);
      QSA_PROC_TOK(tb+2);
      QSA_PROC_TOK(tb+3);
    }
    int rem=pos&3;
    if(rem<3){
      int ts=pos-rem;
      for(int d=0;d<=rem;d++) QSA_PROC_TOK(ts+d);
    }
  }
  #undef QSA_PROC_TOK
  float inv=1.0f/l;
  float* op=out+((size_t)row*16+h)*256+base;
  float4 o0=make_float4(oreg[0]*inv,oreg[1]*inv,oreg[2]*inv,oreg[3]*inv);
  float4 o1=make_float4(oreg[4]*inv,oreg[5]*inv,oreg[6]*inv,oreg[7]*inv);
  float4 o2=make_float4(oreg[8]*inv,oreg[9]*inv,oreg[10]*inv,oreg[11]*inv);
  float4 o3=make_float4(oreg[12]*inv,oreg[13]*inv,oreg[14]*inv,oreg[15]*inv);
  *reinterpret_cast<float4*>(op+0)=o0;
  *reinterpret_cast<float4*>(op+4)=o1;
  *reinterpret_cast<float4*>(op+8)=o2;
  *reinterpret_cast<float4*>(op+12)=o3;
}

// exp136 shared-memory blocked forward substitution for C=64, V=128 (one block per RHS).
template<int C>
__global__ void __launch_bounds__(128) gdn_solve_tri_shared_kernel(
        const float* __restrict__ L, const float* __restrict__ B1,
        const float* __restrict__ B2, float* __restrict__ X1, float* __restrict__ X2,
        int V){
  __shared__ float xs[C][128];
  int m=blockIdx.x>>1;
  int which=blockIdx.x&1;
  int col=threadIdx.x;
  const float* Lm=L+(size_t)m*C*C;
  const float* Bm=(which==0?B1:B2)+(size_t)m*C*V;
  float* Xm=(which==0?X1:X2)+(size_t)m*C*V;
  for(int t=0;t<C;t++){
    float acc=Bm[(size_t)t*V+col];
    const float* Lt=Lm+(size_t)t*C;
    for(int j=0;j<t;j++) acc-=Lt[j]*xs[j][col];
    xs[t][col]=acc;
    Xm[(size_t)t*V+col]=acc;
  }
}
template __global__ void gdn_solve_tri_shared_kernel<64>(const float*,const float*,const float*,float*,float*,int);__global__ void __launch_bounds__(256) gdn_solve_tri_reg64_cum_kernel(
        const float* __restrict__ L, const float* __restrict__ B1,
        const float* __restrict__ kb, const float* __restrict__ cum,
        float* __restrict__ X1, float* __restrict__ X2, int V){
  int m=blockIdx.x;
  int tid=threadIdx.x;
  int which=tid>>7;
  int col=tid&127;
  __shared__ float ec[64];
  if(tid<64) ec[tid]=expf(cum[(size_t)m*64+tid]);
  __syncthreads();
  const float* Lm=L+(size_t)m*4096;
  const float* Bm=(which==0?B1:kb)+(size_t)m*64*V;
  float* Xm=(which==0?X1:X2)+(size_t)m*64*V;
  float x[64];
  #pragma unroll
  for(int t=0;t<64;t++){
    float acc=Bm[(size_t)t*V+col];
    if(which==1) acc*=ec[t];
    const float* Lt=Lm+t*64;
    #pragma unroll
    for(int j=0;j<t;j++) acc-=Lt[j]*x[j];
    x[t]=acc;
    Xm[(size_t)t*V+col]=acc;
  }
}

__global__ void __launch_bounds__(256) gdn_solve_tri_reg64_kernel(
        const float* __restrict__ L, const float* __restrict__ B1,
        const float* __restrict__ B2, float* __restrict__ X1, float* __restrict__ X2,
        int V){
  int m=blockIdx.x;
  int tid=threadIdx.x;
  int which=tid>>7;
  int col=tid&127;
  const float* Lm=L+(size_t)m*4096;
  const float* Bm=(which==0?B1:B2)+(size_t)m*64*V;
  float* Xm=(which==0?X1:X2)+(size_t)m*64*V;
  float x[64];
  #pragma unroll
  for(int t=0;t<64;t++){
    float acc=Bm[(size_t)t*V+col];
    const float* Lt=Lm+t*64;
    #pragma unroll
    for(int j=0;j<t;j++) acc-=Lt[j]*x[j];
    x[t]=acc;
    Xm[(size_t)t*V+col]=acc;
  }
}

// Fused Had128 + su + dout on 8 values per lane (warp0, W warps reduced).
template<int W>
DEV_INLINE void fused_had128_epilogue(const float s_acc[W][32][8], const float* __restrict__ su,
        const float* __restrict__ dout, int lane, int tr, float* __restrict__ y){
  int row0=tr*256+lane*8;
  float a[8];
  #pragma unroll
  for(int i=0;i<8;i++){
    float ss=0.f;
    #pragma unroll
    for(int w=0;w<W;w++) ss+=s_acc[w][lane][i];
    a[i]=ss*su[row0+i];
  }
  // Hadamard8 within lane
  #pragma unroll
  for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
  #pragma unroll
  for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                         float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
  { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
    float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
    float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
    float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
  // Cross-lane Hadamard16 (masks 1,2,4,8 stay inside each 16-lane half -> both Had128 blocks)
  #pragma unroll
  for(int stage=0;stage<4;stage++){
    int xm=1<<stage;
    #pragma unroll
    for(int i=0;i<8;i++){
      float other=__shfl_xor(a[i],xm);
      float u=a[i];
      a[i]=((lane>>stage)&1)? (other-u) : (u+other);
    }
  }
  float sc=wq_rsqrt128();
  #pragma unroll
  for(int i=0;i<8;i++) y[row0+i]=a[i]*sc*dout[row0+i];
}

// ---------------- dense multi-BPW Col256-Par GEMV ----------------
template<int K,int L,int LOGN,int W,int SPLITK,int TBMODE>
__global__ void __launch_bounds__(W*32) dense_col256_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot, const float* __restrict__ svec,
        const float* __restrict__ dout, float* __restrict__ y, int M, int N,
        const uint16_t* __restrict__ lut_mag){
  constexpr int BP=4*K;
  constexpr int WMASK=(1<<(L+K))-1;
  __shared__ float s_acc[W][32][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    if constexpr(K==4 && LOGN==7){
      // exp110-compatible nibble-aligned 2.0-bpw fast path (16-bit lane segments, 256B LUT)
      uint4 wv=*reinterpret_cast<const uint4*>(p);
      uint4 pv4=make_uint4(0u,0u,0u,0u);
      if constexpr(TBMODE==2){
        pv4.x=wq_ds_prev(wv.x,lane); pv4.y=wq_ds_prev(wv.y,lane);
        pv4.z=wq_ds_prev(wv.z,lane); pv4.w=wq_ds_prev(wv.w,lane);
      } else {
        if(lane>0) pv4=*reinterpret_cast<const uint4*>(p-4);
      }
      uint32_t words4[4]={wv.x,wv.y,wv.z,wv.w};
      uint32_t pwords4[4]={pv4.x,pv4.y,pv4.z,pv4.w};
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t segA=(words4[c>>1]>>((c&1)*16))&0xFFFFu;
        uint32_t prevA=(TBMODE==2)?((pwords4[c>>1]>>((c&1)*16))&0xFFFFu):((lane==0)?0u:((pwords4[c>>1]>>((c&1)*16))&0xFFFFu));
        uint32_t bits26=(segA<<L)|(prevA>>(16-L));
        float xe=xrot[cg*8+c]*svec[cg*8+c];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd=(bits26>>(sl*K))&(uint32_t)WMASK;
          float e0,e1; emit_pair<LOGN>(Wd,lut_mag,e0,e1);
          acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
        }
      }
    } else {
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(TBMODE==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
    } else {
      if(lane>0) load_lane_words<K>(p-K,pw);
      else {
        #pragma unroll
        for(int j=0;j<K;j++) pw[j]=0; }
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev=extract_col_seg<K>(pw,c);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=xrot[cg*8+c]*svec[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&(uint32_t)WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut_mag,e0,e1);
        acc[sl*2+0]+=e0*xe;
        acc[sl*2+1]+=e1*xe;
      }
    }
    }
  }

  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if constexpr(SPLITK==1){
    if(warp==0) fused_had128_epilogue<W>(s_acc,su,dout,lane,tr,y);
  } else {
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int w=0;w<W;w++) ss+=s_acc[w][lane][i];
      y[(size_t)seg*M+row0+i]=ss;
    }
  }
}


__global__ void __launch_bounds__(128) dense_epilogue_kernel(const float* __restrict__ partials,
        const float* __restrict__ su, const float* __restrict__ dout, float* __restrict__ y, int M, int splitk){
  __shared__ float s[4][32];
  int row0=blockIdx.x*128;
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int row=row0+tid;
  float v=0.f;
  if(row<M){
    #pragma unroll 4
    for(int sp=0;sp<splitk;sp++) v+=partials[(size_t)sp*M+row];
    v*=su[row];
  }
  for(int st=0;st<5;st++){
    int m=1<<st;
    float other=__shfl_xor(v,m);
    v=((tid&m)?(other-v):(v+other));
  }
  s[warp][lane]=v;
  __syncthreads();
  float oth=s[warp^1][lane];
  float u=v;
  v=((warp&1)?(oth-u):(u+oth));
  __syncthreads();
  s[warp][lane]=v;
  __syncthreads();
  float oth2=s[warp^2][lane];
  v=((warp&2)?(oth2-v):(v+oth2));
  if(row<M) y[row]=v*wq_rsqrt128()*dout[row];
}


// exp156: fused split-K reduction + Had128 epilogue (last split block) for dense decode.
// Matches dense_col256_kernel<8,8,10,W,SPLITK,0> + dense_epilogue_kernel bit-for-bit.
template<int W, int SPLITK>
__global__ void __launch_bounds__(W*32) dense_col256_fused_kernel(
        const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot,
        const float* __restrict__ svec, const float* __restrict__ dout,
        float* __restrict__ y, float* __restrict__ partials,
        int M, int N, const uint16_t* __restrict__ mag_signed,
        int* __restrict__ counters){
  constexpr int K=8, L=8;
  __shared__ float s_acc[24][32][8];
  __shared__ int s_last;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[8]={0,0,0,0,0,0,0,0};
  int stride=W*SPLITK;
  for(int cg=seg*W+warp; cg<ncg; cg+=stride){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint4 v0=*reinterpret_cast<const uint4*>(p);
    uint4 v1=*reinterpret_cast<const uint4*>(p+4);
    uint32_t w[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
    uint32_t pw[8];
    if(lane>0){
      uint4 q0=*reinterpret_cast<const uint4*>(p-K);
      uint4 q1=*reinterpret_cast<const uint4*>(p-K+4);
      pw[0]=q0.x; pw[1]=q0.y; pw[2]=q0.z; pw[3]=q0.w;
      pw[4]=q1.x; pw[5]=q1.y; pw[6]=q1.z; pw[7]=q1.w;
    } else {
      #pragma unroll
      for(int j=0;j<8;j++) pw[j]=0;
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t wc=w[c], pc=pw[c];
      uint32_t wds[4];
      wds[0]=((wc&0xffu)<<8)|(pc>>24);
      wds[1]=wc&0xffffu;
      wds[2]=(wc>>8)&0xffffu;
      wds[3]=wc>>16;
      float xe=xrot[cg*8+c]*svec[cg*8+c];
      uint32_t idx[8];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t h=wds[sl]*0x2C1B3C6Du;
        h^=(h>>16);
        idx[sl*2+0]=((h>>21)&0x7F8u)|((h>>13)&7u);
        idx[sl*2+1]=((h>>13)&0x7F8u)|((h>>10)&7u);
      }
      uint16_t vals[8];
      #pragma unroll
      for(int k=0;k<8;k++) vals[k]=__ldg(&mag_signed[idx[k]]);
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t wb=(uint32_t)vals[sl*2]|((uint32_t)vals[sl*2+1]<<16);
        __half2 hv=*reinterpret_cast<const __half2*>(&wb);
        float2 f=__half22float2(hv);
        acc[sl*2+0]+=f.x*xe;
        acc[sl*2+1]+=f.y*xe;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row = tr*256 + tid;
  int rlane = tid>>3, ri = tid&7;
  float pv=0.f;
  #pragma unroll
  for(int ww=0;ww<W;ww++) pv+=s_acc[ww][rlane][ri];
  partials[(size_t)seg*M + row] = pv;
  __threadfence();
  __syncthreads();
  if(tid==0){
    int old=atomicAdd(&counters[tr],1);
    s_last = (old == SPLITK-1) ? 1 : 0;
  }
  __syncthreads();
  if(s_last){
    float v=0.f;
    #pragma unroll 4
    for(int sp=0;sp<SPLITK;sp++) v+=partials[(size_t)sp*M+row];
    v*=su[row];
    #pragma unroll
    for(int st=0;st<5;st++){
      int m=1<<st; float oth=__shfl_xor(v,m);
      v=((tid&m)?(oth-v):(v+oth));
    }
    s_acc[warp][lane][0]=v;
    __syncthreads();
    float oth=s_acc[warp^1][lane][0]; float u=v;
    v=((warp&1)?(oth-u):(u+oth));
    __syncthreads();
    s_acc[warp][lane][0]=v;
    __syncthreads();
    float oth2=s_acc[warp^2][lane][0];
    v=((warp&2)?(oth2-v):(v+oth2));
    y[row]=v*wq_rsqrt128()*dout[row];
    if(tid==0) counters[tr]=0;
  }
}

// ---------------- MoE fused pipeline: shared Had2048, 8xGateUp, SiLU*up + Had512, 8xDown weighted sum ----------------
template<int B>
__global__ void __launch_bounds__(256) fwht_pre_batched_kernel(const float* __restrict__ x,
        const float* __restrict__ din, const float* __restrict__ sv, float* __restrict__ out, int nvec){
  __shared__ float s[B];
  int v=blockIdx.x;
  if(v>=nvec) return;
  int tid=threadIdx.x;
  const float* xv=x+(size_t)v*B;
  const float* svv=sv ? sv+(size_t)v*B : nullptr;
  for(int i=tid;i<B;i+=blockDim.x) s[i]=xv[i]*din[i];
  __syncthreads();
  constexpr int LOG=(B==2048)?11:((B==512)?9:0);
  #pragma unroll
  for(int st=0;st<LOG;st++){
    int len=1<<st;
    for(int i=tid;i<B/2;i+=blockDim.x){
      int blk=i>>st;
      int j=i & (len-1);
      int idx=(blk<<(st+1))|j;
      float u=s[idx], w=s[idx+len];
      s[idx]=u+w; s[idx+len]=u-w;
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)B);
  for(int i=tid;i<B;i+=blockDim.x) out[(size_t)v*B+i]=s[i]*sc*(svv?svv[i]:1.f);
}

__global__ void __launch_bounds__(256) moe_scale_x_kernel(const float* __restrict__ xrot_shared,
        const float* __restrict__ gu_sv, const int32_t* __restrict__ top8_ids,
        float* __restrict__ xrot_gu, int N){
  int ae=blockIdx.x;
  int e=top8_ids[ae];
  const float* sv=gu_sv+(size_t)e*N;
  for(int i=threadIdx.x;i<N;i+=blockDim.x) xrot_gu[(size_t)ae*N+i]=xrot_shared[i]*sv[i];
}

template<int K,int L,int LOGN,int W,int TBMODE>
__global__ void __launch_bounds__(W*32) moe_gateup_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ xrot_shared, const int32_t* __restrict__ top8_ids,
        float* __restrict__ y_gu, const uint16_t* __restrict__ lut_mag){
  constexpr int BP=4*K, WMASK=(1<<(L+K))-1;
  constexpr int NCG=256, NTR=4;
  constexpr size_t ESTR=(size_t)NTR*NCG*32*K;
  __shared__ float s_acc[W][32][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  const uint32_t* prow=packed+(size_t)e*ESTR+(size_t)tr*NCG*32*K;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp; cg<NCG; cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(TBMODE==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
    } else {
      if(lane>0) load_lane_words<K>(p-K,pw);
      else {
        #pragma unroll
        for(int j=0;j<K;j++) pw[j]=0; }
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev=extract_col_seg<K>(pw,c);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=xrot_shared[cg*8+c]*svb[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&(uint32_t)WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut_mag,e0,e1);
        acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if(warp==0){
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      a[i]=ss*sub[row0+i];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                           float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
    { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
      float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
      float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
      float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
    #pragma unroll
    for(int stage=0;stage<4;stage++){
      int xm=1<<stage;
      #pragma unroll
      for(int i=0;i<8;i++){
        float other=__shfl_xor(a[i],xm);
        float u=a[i];
        a[i]=((lane>>stage)&1)?(other-u):(u+other);
      }
    }
    float sc=wq_rsqrt128();
    float* out=y_gu+(size_t)ae*1024;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
  }
}

template<int B>
__global__ void __launch_bounds__(256) moe_act_pre_kernel(const float* __restrict__ y_gu,
        const float* __restrict__ din, const float* __restrict__ down_sv,
        const int32_t* __restrict__ top8_ids, float* __restrict__ xr_down, int nact){
  __shared__ float s[B];
  int ae=blockIdx.x;
  if(ae>=nact) return;
  int tid=threadIdx.x;
  int e=top8_ids[ae];
  const float* gate=y_gu+(size_t)ae*1024;
  const float* up=gate+B;
  for(int i=tid;i<B;i+=blockDim.x){
    float g=gate[i];
    float silu=g/(1.f+expf(-g));
    s[i]=(silu*up[i])*din[i];
  }
  __syncthreads();
  constexpr int LOG=(B==512)?9:((B==2048)?11:0);
  #pragma unroll
  for(int st=0;st<LOG;st++){
    int len=1<<st;
    for(int i=tid;i<B/2;i+=blockDim.x){
      int blk=i>>st;
      int j=i & (len-1);
      int idx=(blk<<(st+1))|j;
      float u=s[idx], w=s[idx+len];
      s[idx]=u+w; s[idx+len]=u-w;
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)B);
  const float* sv=down_sv+(size_t)e*B;
  float* out=xr_down+(size_t)ae*B;
  for(int i=tid;i<B;i+=blockDim.x) out[i]=s[i]*sc*sv[i];
}

template<int K,int L,int LOGN,int W,int TBMODE>
__global__ void __launch_bounds__(W*32) moe_down_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ down_sv, const float* __restrict__ dout,
        const float* __restrict__ y_gu, const float* __restrict__ din512,
        const int32_t* __restrict__ top8_ids, const float* __restrict__ top8_weights,
        float* __restrict__ y_part, const uint16_t* __restrict__ lut_mag){
  constexpr int BP=4*K, WMASK=(1<<(L+K))-1;
  constexpr int NCG=64, NTR=8;
  constexpr size_t ESTR=(size_t)NTR*NCG*32*K;
  __shared__ float s_acc[W][32][8];
  __shared__ float s_xr[512];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  int tid=threadIdx.x;
  // Fused SiLU(gate)*up + normalized Had512 + sv_down: computed once per (expert,rowblock) block.
  const float* gate=y_gu+(size_t)ae*1024;
  const float* up=gate+512;
  for(int i=tid;i<512;i+=W*32){
    float g=gate[i];
    s_xr[i]=(g/(1.f+expf(-g)))*up[i]*din512[i];
  }
  __syncthreads();
  #pragma unroll
  for(int st=0;st<9;st++){
    int len=1<<st;
    for(int i=tid;i<256;i+=W*32){
      int blk=i>>st;
      int j=i & (len-1);
      int idx=(blk<<(st+1))|j;
      float u=s_xr[idx], w=s_xr[idx+len];
      s_xr[idx]=u+w; s_xr[idx+len]=u-w;
    }
    __syncthreads();
  }
  float sc512=rsqrtf(512.f);
  const float* sv=down_sv+(size_t)e*512;
  for(int i=tid;i<512;i+=W*32) s_xr[i]=s_xr[i]*sc512*sv[i];
  __syncthreads();
  const uint32_t* prow=packed+(size_t)e*ESTR+(size_t)tr*NCG*32*K;
  const float* sub=su+(size_t)e*2048;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp; cg<NCG; cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(TBMODE==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
    } else {
      if(lane>0) load_lane_words<K>(p-K,pw);
      else {
        #pragma unroll
        for(int j=0;j<K;j++) pw[j]=0; }
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev=extract_col_seg<K>(pw,c);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=s_xr[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&(uint32_t)WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut_mag,e0,e1);
        acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if(warp==0){
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      a[i]=ss*sub[row0+i];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                           float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
    { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
      float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
      float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
      float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
    #pragma unroll
    for(int stage=0;stage<4;stage++){
      int xm=1<<stage;
      #pragma unroll
      for(int i=0;i<8;i++){
        float other=__shfl_xor(a[i],xm);
        float u=a[i];
        a[i]=((lane>>stage)&1)?(other-u):(u+other);
      }
    }
    float sc=wq_rsqrt128();
    float we=top8_weights[ae];
    float* out=y_part+(size_t)ae*2048;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
  }
}

__global__ void __launch_bounds__(256) moe_reduce8_kernel(const float* __restrict__ y_part,
        float* __restrict__ y_out, int M){
  int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r>=M) return;
  float s=0.f;
  #pragma unroll
  for(int ae=0;ae<8;ae++) s+=y_part[(size_t)ae*M+r];
  y_out[r]=s;
}

// ---------------- exp124 fractional alternating-k Col256 kernels ----------------
template<int NW16>
DEV_INLINE void load_frac_lane(const uint16_t* __restrict__ p, uint64_t b[3]){
  uint64_t x0=0,x1=0,x2=0;
  #pragma unroll
  for(int i=0;i<NW16;i++){
    uint64_t v=(uint64_t)p[i];
    if(i<4) x0 |= v << (16*i);
    else if(i<8) x1 |= v << (16*(i-4));
    else x2 |= v << (16*(i-8));
  }
  b[0]=x0; b[1]=x1; b[2]=x2;
}
DEV_INLINE void frac_prev_tb(const uint64_t b[3], uint64_t pb[3], int lane){
  uint32_t src=((lane-1)&31)<<2;
  #pragma unroll
  for(int k=0;k<3;k++){
    uint32_t lo=(uint32_t)b[k], hi=(uint32_t)(b[k]>>32);
    uint32_t olo=(uint32_t)__builtin_amdgcn_ds_bpermute(src,lo);
    uint32_t ohi=(uint32_t)__builtin_amdgcn_ds_bpermute(src,hi);
    pb[k]=((uint64_t)ohi<<32)|(uint64_t)olo;
  }
}
DEV_INLINE uint32_t frac_get_seg(const uint64_t b[3], int bitpos, int BP){
  int wi=bitpos>>6; int off=bitpos&63;
  uint64_t v=b[wi]>>off;
  if(off+BP>64) v |= b[wi+1] << (64-off);
  return (uint32_t)(v & ((BP==32)?0xFFFFFFFFull:((1ull<<BP)-1ull)));
}
template<int K0,int K1,int L,int LOGN>
DEV_INLINE void frac_accum_col(const uint32_t* __restrict__ wcur, const uint32_t* __restrict__ wprev,
        int c, float xe, float acc[8], const uint16_t* __restrict__ lut){
  constexpr int BP=2*(K0+K1);
  int bit=c*BP;
  // caller passes uint64 bit arrays via pointer reinterpret
  const uint64_t* bc=(const uint64_t*)wcur;
  const uint64_t* bp=(const uint64_t*)wprev;
  uint32_t seg=frac_get_seg(bc,bit,BP);
  uint32_t pseg=frac_get_seg(bp,bit,BP);
  uint32_t prev=(pseg >> (BP-L));
  uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|prev);
  constexpr int cum[4]={0,K0,K0+K1,2*K0+K1};
  constexpr int KW[4]={K0,K1,K0,K1};
  #pragma unroll
  for(int sl=0;sl<4;sl++){
    constexpr int kk=KW[sl];
    uint32_t Wd=(bits >> cum[sl]) & ((1u<<(L+kk))-1u);
    float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
    acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
  }
}

// exp129 Step0: exact fractional (alternating-k) Col256 dequant to U^T [N,M] BF16/FP16.
// Packed layout matches words_to_packed_frac: uint16 [ntr, N/8, 32, K0+K1] words/lane.
template<int K0,int K1,int L,int LOGN,int TBMODE,bool OUT_FP16>
__global__ void __launch_bounds__(256) dequant_col256_frac_dtype_kernel(
        const uint16_t* __restrict__ packed, uint16_t* __restrict__ outT,
        const float* __restrict__ lut_mag, int M, int N,
        const int32_t* __restrict__ expert_ids, const int32_t* __restrict__ packed_offs){
  constexpr int BP=2*(K0+K1);
  constexpr int NW16=(8*BP)/16;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  int bz=blockIdx.z;
  if(expert_ids){
    packed += (size_t)2*packed_offs[expert_ids[bz]];
    outT += (size_t)bz*N*M;
  }
  const uint16_t* p=packed+(((size_t)tr*ncg+cg)*32+lane)*NW16;
  uint64_t b[3], pb[3];
  load_frac_lane<NW16>(p,b);
  if constexpr(TBMODE==2){
    frac_prev_tb(b,pb,lane);
  } else {
    if(lane>0){ load_frac_lane<NW16>(p-NW16,pb); }
    else { pb[0]=0ull; pb[1]=0ull; pb[2]=0ull; }
  }
  int row0=tr*256+lane*8;
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t seg=frac_get_seg(b,c*BP,BP);
    uint32_t pseg=frac_get_seg(pb,c*BP,BP);
    uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
    uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
    uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
    uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
    uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
    uint16_t b8[8];
    float e0,e1;
    emit_pair_fl<LOGN>(Wd0,lut_mag,e0,e1);
    if constexpr(OUT_FP16){ b8[0]=q4_fp16_from_f32(e0); b8[1]=q4_fp16_from_f32(e1); }
    else { b8[0]=q4_bf16_from_f32(e0); b8[1]=q4_bf16_from_f32(e1); }
    emit_pair_fl<LOGN>(Wd1,lut_mag,e0,e1);
    if constexpr(OUT_FP16){ b8[2]=q4_fp16_from_f32(e0); b8[3]=q4_fp16_from_f32(e1); }
    else { b8[2]=q4_bf16_from_f32(e0); b8[3]=q4_bf16_from_f32(e1); }
    emit_pair_fl<LOGN>(Wd2,lut_mag,e0,e1);
    if constexpr(OUT_FP16){ b8[4]=q4_fp16_from_f32(e0); b8[5]=q4_fp16_from_f32(e1); }
    else { b8[4]=q4_bf16_from_f32(e0); b8[5]=q4_bf16_from_f32(e1); }
    emit_pair_fl<LOGN>(Wd3,lut_mag,e0,e1);
    if constexpr(OUT_FP16){ b8[6]=q4_fp16_from_f32(e0); b8[7]=q4_fp16_from_f32(e1); }
    else { b8[6]=q4_bf16_from_f32(e0); b8[7]=q4_bf16_from_f32(e1); }
    uint4 pack=make_uint4(
      (uint32_t)b8[0] | ((uint32_t)b8[1]<<16),
      (uint32_t)b8[2] | ((uint32_t)b8[3]<<16),
      (uint32_t)b8[4] | ((uint32_t)b8[5]<<16),
      (uint32_t)b8[6] | ((uint32_t)b8[7]<<16));
    *reinterpret_cast<uint4*>(outT+(size_t)(col0+c)*M+row0)=pack;
  }
}

// exp136 transposed BF16 pair dequant: outputs row-major [M,N] hi and lo arrays
// (or block pair layout [B, 2*M, N] with expert stride 2*M*N) via a 256x32 shared tile.
template<int K,int L,int LOGN,int TBMODE>
__global__ void __launch_bounds__(128) dequant_col256_bf16_pair_t_kernel(
        const uint32_t* __restrict__ packed, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, const float* __restrict__ lut_mag,
        int M, int N, const int32_t* __restrict__ expert_ids,
        const int32_t* __restrict__ packed_offs, int64_t single_off,
        int64_t out_batch_stride){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int STR=258;
  __shared__ uint16_t sh_hi[32*STR];
  __shared__ uint16_t sh_lo[32*STR];
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*4+warp;
  int bz=blockIdx.z;
  if(expert_ids){
    packed += (size_t)packed_offs[expert_ids[bz]];
    out_hi += (size_t)bz*out_batch_stride;
    out_lo += (size_t)bz*out_batch_stride;
  } else if(single_off>0){
    packed += (size_t)single_off;
  }
  const uint32_t* p=packed+((size_t)tr*ncg+cg)*32*K+lane*K;
  uint32_t w[K]; load_lane_words<K>(p,w);
  uint32_t pw[K];
  if constexpr(TBMODE==2){
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
  } else if(lane>0){
    load_lane_words<K>(p-K,pw);
  } else {
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=0;
  }
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t segv=extract_col_seg<K>(w,c);
    uint32_t prev=extract_col_seg<K>(pw,c);
    uint64_t bits64=0; uint32_t bits32=0;
    if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|(prev>>(BP-L));
    else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
    uint16_t bh[8], bl[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd;
      if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
      else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
      float e0,e1; emit_pair_fl<LOGN>(Wd,lut_mag,e0,e1);
      q4_bf16_split(e0,bh[sl*2+0],bl[sl*2+0]);
      q4_bf16_split(e1,bh[sl*2+1],bl[sl*2+1]);
    }
    uint4 ph=make_uint4((uint32_t)bh[0]|((uint32_t)bh[1]<<16),
      (uint32_t)bh[2]|((uint32_t)bh[3]<<16),
      (uint32_t)bh[4]|((uint32_t)bh[5]<<16),
      (uint32_t)bh[6]|((uint32_t)bh[7]<<16));
    uint4 pl=make_uint4((uint32_t)bl[0]|((uint32_t)bl[1]<<16),
      (uint32_t)bl[2]|((uint32_t)bl[3]<<16),
      (uint32_t)bl[4]|((uint32_t)bl[5]<<16),
      (uint32_t)bl[6]|((uint32_t)bl[7]<<16));
    int lc=warp*8+c;
    int woff=lc*129+lane*4;
    uint32_t* shp=(uint32_t*)sh_hi;
    uint32_t* slp=(uint32_t*)sh_lo;
    shp[woff+0]=ph.x; shp[woff+1]=ph.y; shp[woff+2]=ph.z; shp[woff+3]=ph.w;
    slp[woff+0]=pl.x; slp[woff+1]=pl.y; slp[woff+2]=pl.z; slp[woff+3]=pl.w;
  }
  __syncthreads();
  int gcol0=blockIdx.y*32;
  int cgrp=tid&3;
  int row_lane=tid>>2;
  size_t row_base=(size_t)(tr*256);
  uint16_t* oh=out_hi+row_base*(size_t)N+gcol0;
  uint16_t* ol=out_lo+row_base*(size_t)N+gcol0;
  #pragma unroll
  for(int it=0;it<8;it++){
    int r=it*32+row_lane;
    int col0=cgrp*8;
    uint16_t vh[8], vl[8];
    #pragma unroll
    for(int k=0;k<8;k++){
      int idx=(col0+k)*STR+r;
      vh[k]=sh_hi[idx]; vl[k]=sh_lo[idx];
    }
    uint4 ph=make_uint4((uint32_t)vh[0]|((uint32_t)vh[1]<<16),
      (uint32_t)vh[2]|((uint32_t)vh[3]<<16),
      (uint32_t)vh[4]|((uint32_t)vh[5]<<16),
      (uint32_t)vh[6]|((uint32_t)vh[7]<<16));
    uint4 pl=make_uint4((uint32_t)vl[0]|((uint32_t)vl[1]<<16),
      (uint32_t)vl[2]|((uint32_t)vl[3]<<16),
      (uint32_t)vl[4]|((uint32_t)vl[5]<<16),
      (uint32_t)vl[6]|((uint32_t)vl[7]<<16));
    *reinterpret_cast<uint4*>(oh+(size_t)r*N+col0)=ph;
    *reinterpret_cast<uint4*>(ol+(size_t)r*N+col0)=pl;
  }
}

// exp136 fractional BF16 pair dequant.
template<int K0,int K1,int L,int LOGN,int TBMODE>
__global__ void __launch_bounds__(256) dequant_col256_frac_bf16_pair_kernel(
        const uint16_t* __restrict__ packed, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, const float* __restrict__ lut_mag,
        int M, int N, const int32_t* __restrict__ expert_ids,
        const int32_t* __restrict__ packed_offs, int64_t single_off,
        int64_t out_ld, int64_t out_batch_stride){
  constexpr int BP=2*(K0+K1);
  constexpr int NW16=(8*BP)/16;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  int bz=blockIdx.z;
  if(expert_ids){
    packed += (size_t)2*packed_offs[expert_ids[bz]];
    out_hi += (size_t)bz*out_batch_stride;
    out_lo += (size_t)bz*out_batch_stride;
  } else if(single_off>0){
    packed += (size_t)2*single_off;
  }
  const uint16_t* p=packed+(((size_t)tr*ncg+cg)*32+lane)*NW16;
  uint64_t b[3], pb[3];
  load_frac_lane<NW16>(p,b);
  if constexpr(TBMODE==2){
    frac_prev_tb(b,pb,lane);
  } else {
    if(lane>0){ load_frac_lane<NW16>(p-NW16,pb); }
    else { pb[0]=0ull; pb[1]=0ull; pb[2]=0ull; }
  }
  int row0=tr*256+lane*8;
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t seg=frac_get_seg(b,c*BP,BP);
    uint32_t pseg=frac_get_seg(pb,c*BP,BP);
    uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
    uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
    uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
    uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
    uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
    uint16_t bh[8], bl[8];
    float e0,e1;
    emit_pair_fl<LOGN>(Wd0,lut_mag,e0,e1); q4_bf16_split(e0,bh[0],bl[0]); q4_bf16_split(e1,bh[1],bl[1]);
    emit_pair_fl<LOGN>(Wd1,lut_mag,e0,e1); q4_bf16_split(e0,bh[2],bl[2]); q4_bf16_split(e1,bh[3],bl[3]);
    emit_pair_fl<LOGN>(Wd2,lut_mag,e0,e1); q4_bf16_split(e0,bh[4],bl[4]); q4_bf16_split(e1,bh[5],bl[5]);
    emit_pair_fl<LOGN>(Wd3,lut_mag,e0,e1); q4_bf16_split(e0,bh[6],bl[6]); q4_bf16_split(e1,bh[7],bl[7]);
    uint4 ph=make_uint4((uint32_t)bh[0]|((uint32_t)bh[1]<<16),
      (uint32_t)bh[2]|((uint32_t)bh[3]<<16),
      (uint32_t)bh[4]|((uint32_t)bh[5]<<16),
      (uint32_t)bh[6]|((uint32_t)bh[7]<<16));
    uint4 pl=make_uint4((uint32_t)bl[0]|((uint32_t)bl[1]<<16),
      (uint32_t)bl[2]|((uint32_t)bl[3]<<16),
      (uint32_t)bl[4]|((uint32_t)bl[5]<<16),
      (uint32_t)bl[6]|((uint32_t)bl[7]<<16));
    *reinterpret_cast<uint4*>(out_hi+(size_t)(col0+c)*out_ld+row0)=ph;
    *reinterpret_cast<uint4*>(out_lo+(size_t)(col0+c)*out_ld+row0)=pl;
  }
}

// exp136 fractional transposed BF16 pair dequant (row-major [M,N] hi/lo).
template<int K0,int K1,int L,int LOGN,int TBMODE>
__global__ void __launch_bounds__(128) dequant_col256_frac_bf16_pair_t_kernel(
        const uint16_t* __restrict__ packed, uint16_t* __restrict__ out_hi,
        uint16_t* __restrict__ out_lo, const float* __restrict__ lut_mag,
        int M, int N, const int32_t* __restrict__ expert_ids,
        const int32_t* __restrict__ packed_offs, int64_t single_off,
        int64_t out_batch_stride){
  constexpr int BP=2*(K0+K1);
  constexpr int NW16=(8*BP)/16;
  constexpr int STR=258;
  __shared__ uint16_t sh_hi[32*STR];
  __shared__ uint16_t sh_lo[32*STR];
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*4+warp;
  int bz=blockIdx.z;
  if(expert_ids){
    packed += (size_t)2*packed_offs[expert_ids[bz]];
    out_hi += (size_t)bz*out_batch_stride;
    out_lo += (size_t)bz*out_batch_stride;
  } else if(single_off>0){
    packed += (size_t)2*single_off;
  }
  const uint16_t* p=packed+(((size_t)tr*ncg+cg)*32+lane)*NW16;
  uint64_t b[3], pb[3];
  load_frac_lane<NW16>(p,b);
  if constexpr(TBMODE==2){
    frac_prev_tb(b,pb,lane);
  } else {
    if(lane>0){ load_frac_lane<NW16>(p-NW16,pb); }
    else { pb[0]=0ull; pb[1]=0ull; pb[2]=0ull; }
  }
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t seg=frac_get_seg(b,c*BP,BP);
    uint32_t pseg=frac_get_seg(pb,c*BP,BP);
    uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
    uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
    uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
    uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
    uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
    uint16_t bh[8], bl[8];
    float e0,e1;
    emit_pair_fl<LOGN>(Wd0,lut_mag,e0,e1); q4_bf16_split(e0,bh[0],bl[0]); q4_bf16_split(e1,bh[1],bl[1]);
    emit_pair_fl<LOGN>(Wd1,lut_mag,e0,e1); q4_bf16_split(e0,bh[2],bl[2]); q4_bf16_split(e1,bh[3],bl[3]);
    emit_pair_fl<LOGN>(Wd2,lut_mag,e0,e1); q4_bf16_split(e0,bh[4],bl[4]); q4_bf16_split(e1,bh[5],bl[5]);
    emit_pair_fl<LOGN>(Wd3,lut_mag,e0,e1); q4_bf16_split(e0,bh[6],bl[6]); q4_bf16_split(e1,bh[7],bl[7]);
    uint4 ph=make_uint4((uint32_t)bh[0]|((uint32_t)bh[1]<<16),
      (uint32_t)bh[2]|((uint32_t)bh[3]<<16),
      (uint32_t)bh[4]|((uint32_t)bh[5]<<16),
      (uint32_t)bh[6]|((uint32_t)bh[7]<<16));
    uint4 pl=make_uint4((uint32_t)bl[0]|((uint32_t)bl[1]<<16),
      (uint32_t)bl[2]|((uint32_t)bl[3]<<16),
      (uint32_t)bl[4]|((uint32_t)bl[5]<<16),
      (uint32_t)bl[6]|((uint32_t)bl[7]<<16));
    int lc=warp*8+c;
    int woff=lc*129+lane*4;
    uint32_t* shp=(uint32_t*)sh_hi;
    uint32_t* slp=(uint32_t*)sh_lo;
    shp[woff+0]=ph.x; shp[woff+1]=ph.y; shp[woff+2]=ph.z; shp[woff+3]=ph.w;
    slp[woff+0]=pl.x; slp[woff+1]=pl.y; slp[woff+2]=pl.z; slp[woff+3]=pl.w;
  }
  __syncthreads();
  int gcol0=blockIdx.y*32;
  int cgrp=tid&3;
  int row_lane=tid>>2;
  size_t row_base=(size_t)(tr*256);
  uint16_t* oh=out_hi+row_base*(size_t)N+gcol0;
  uint16_t* ol=out_lo+row_base*(size_t)N+gcol0;
  #pragma unroll
  for(int it=0;it<8;it++){
    int r=it*32+row_lane;
    int col0=cgrp*8;
    uint16_t vh[8], vl[8];
    #pragma unroll
    for(int k=0;k<8;k++){
      int idx=(col0+k)*STR+r;
      vh[k]=sh_hi[idx]; vl[k]=sh_lo[idx];
    }
    uint4 ph=make_uint4((uint32_t)vh[0]|((uint32_t)vh[1]<<16),
      (uint32_t)vh[2]|((uint32_t)vh[3]<<16),
      (uint32_t)vh[4]|((uint32_t)vh[5]<<16),
      (uint32_t)vh[6]|((uint32_t)vh[7]<<16));
    uint4 pl=make_uint4((uint32_t)vl[0]|((uint32_t)vl[1]<<16),
      (uint32_t)vl[2]|((uint32_t)vl[3]<<16),
      (uint32_t)vl[4]|((uint32_t)vl[5]<<16),
      (uint32_t)vl[6]|((uint32_t)vl[7]<<16));
    *reinterpret_cast<uint4*>(oh+(size_t)r*N+col0)=ph;
    *reinterpret_cast<uint4*>(ol+(size_t)r*N+col0)=pl;
  }
}

template<int K0,int K1,int L,int LOGN,int W,int SPLITK>
__global__ void __launch_bounds__(W*32) dense_col256_frac_kernel(const uint16_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot, const float* __restrict__ svec,
        const float* __restrict__ dout, float* __restrict__ y, int M, int N,
        const uint16_t* __restrict__ lut_mag){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  __shared__ float s_acc[W][32][8];
  __shared__ uint16_t s_mag[1024];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  for(int i=threadIdx.x;i<1024;i+=W*32) s_mag[i]=lut_mag[i];
  __syncthreads();
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint16_t* prow=packed+(size_t)tr*ncg*32*NW16;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3];
    load_frac_lane<NW16>(p,b);
    frac_prev_tb(b,pb,lane);
    uint32_t wc_u32[6]; uint32_t wp_u32[6];
    // reinterpret b arrays (6 words)
    const uint32_t* bc=(const uint32_t*)b; const uint32_t* bp=(const uint32_t*)pb;
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=frac_get_seg(b,c*BP,BP);
      uint32_t pseg=frac_get_seg(pb,c*BP,BP);
      uint32_t prev=pseg>>(BP-L);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|prev);
      float xe=xrot[cg*8+c]*svec[cg*8+c];
      constexpr int KW0=K0, KW1=K1;
      {
        uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
        uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
        uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
        uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
        float e0,e1;
        emit_pair<LOGN>(Wd0,s_mag,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
        emit_pair<LOGN>(Wd1,s_mag,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
        emit_pair<LOGN>(Wd2,s_mag,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
        emit_pair<LOGN>(Wd3,s_mag,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if constexpr(SPLITK==1){
    if(warp==0) fused_had128_epilogue<W>(s_acc,su,dout,lane,tr,y);
  } else {
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int w=0;w<W;w++) ss+=s_acc[w][lane][i];
      y[(size_t)seg*M+row0+i]=ss;
    }
  }
}

template<int K0,int K1,int L,int LOGN,int W>
__global__ void __launch_bounds__(W*32) moe_gateup_frac_kernel(const uint16_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ xrot_shared, const int32_t* __restrict__ top8_ids,
        float* __restrict__ y_gu, const uint16_t* __restrict__ lut_mag){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=256, NTR=4;
  constexpr size_t ESTR=(size_t)NTR*NCG*32*NW16;
  __shared__ float s_acc[W][32][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  const uint16_t* prow=packed+(size_t)e*ESTR+(size_t)tr*NCG*32*NW16;
  const float* svb=sv+(size_t)e*2048; const float* sub=su+(size_t)e*1024;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp; cg<NCG; cg+=W){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3]; load_frac_lane<NW16>(p,b); frac_prev_tb(b,pb,lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=frac_get_seg(b,c*BP,BP); uint32_t pseg=frac_get_seg(pb,c*BP,BP);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      float xe=xrot_shared[cg*8+c]*svb[cg*8+c];
      uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
      uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
      uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
      uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut_mag,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
      emit_pair<LOGN>(Wd1,lut_mag,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
      emit_pair<LOGN>(Wd2,lut_mag,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
      emit_pair<LOGN>(Wd3,lut_mag,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if(warp==0){
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      a[i]=ss*sub[row0+i];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                           float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
    { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
      float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
      float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
      float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
    #pragma unroll
    for(int stage=0;stage<4;stage++){
      int xm=1<<stage;
      #pragma unroll
      for(int i=0;i<8;i++){ float other=__shfl_xor(a[i],xm); float u=a[i]; a[i]=((lane>>stage)&1)?(other-u):(u+other); }
    }
    float sc=wq_rsqrt128(); float* out=y_gu+(size_t)ae*1024;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
  }
}

template<int K0,int K1,int L,int LOGN,int W>
__global__ void __launch_bounds__(W*32) moe_down_frac_kernel(const uint16_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ down_sv, const float* __restrict__ dout,
        const float* __restrict__ y_gu, const float* __restrict__ din512,
        const int32_t* __restrict__ top8_ids, const float* __restrict__ top8_weights,
        float* __restrict__ y_part, const uint16_t* __restrict__ lut_mag){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=64, NTR=8;
  constexpr size_t ESTR=(size_t)NTR*NCG*32*NW16;
  __shared__ float s_acc[W][32][8];
  __shared__ float s_xr[512];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y; int e=top8_ids[ae]; int tid=threadIdx.x;
  const float* gate=y_gu+(size_t)ae*1024; const float* up=gate+512;
  for(int i=tid;i<512;i+=W*32){ float g=gate[i]; s_xr[i]=(g/(1.f+expf(-g)))*up[i]*din512[i]; }
  __syncthreads();
  #pragma unroll
  for(int st=0;st<9;st++){
    int len=1<<st;
    for(int i=tid;i<256;i+=W*32){ int blk=i>>st; int j=i & (len-1); int idx=(blk<<(st+1))|j;
      float u=s_xr[idx], w=s_xr[idx+len]; s_xr[idx]=u+w; s_xr[idx+len]=u-w; }
    __syncthreads();
  }
  float sc512=rsqrtf(512.f); const float* sv=down_sv+(size_t)e*512;
  for(int i=tid;i<512;i+=W*32) s_xr[i]=s_xr[i]*sc512*sv[i];
  __syncthreads();
  const uint16_t* prow=packed+(size_t)e*ESTR+(size_t)tr*NCG*32*NW16;
  const float* sub=su+(size_t)e*2048;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp; cg<NCG; cg+=W){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3]; load_frac_lane<NW16>(p,b); frac_prev_tb(b,pb,lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=frac_get_seg(b,c*BP,BP); uint32_t pseg=frac_get_seg(pb,c*BP,BP);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      float xe=s_xr[cg*8+c];
      uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
      uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
      uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
      uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut_mag,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
      emit_pair<LOGN>(Wd1,lut_mag,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
      emit_pair<LOGN>(Wd2,lut_mag,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
      emit_pair<LOGN>(Wd3,lut_mag,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if(warp==0){
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      a[i]=ss*sub[row0+i];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                           float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
    { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
      float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
      float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
      float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
    #pragma unroll
    for(int stage=0;stage<4;stage++){
      int xm=1<<stage;
      #pragma unroll
      for(int i=0;i<8;i++){ float other=__shfl_xor(a[i],xm); float u=a[i]; a[i]=((lane>>stage)&1)?(other-u):(u+other); }
    }
    float sc=wq_rsqrt128(); float we=top8_weights[ae]; float* out=y_part+(size_t)ae*2048;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
  }
}

// ---------------- host launchers ----------------

// exp142: dual-matrix LDS64 direct row kernel (same M,N,K,L; one table load per block)
template<int K,int L>
__global__ void __launch_bounds__(256) dense_lds64_dual_kernel(
        const uint32_t* __restrict__ packA, const uint32_t* __restrict__ packB,
        const float* __restrict__ xrot, const float* __restrict__ svecA,
        const float* __restrict__ svecB,
        float* __restrict__ partA, float* __restrict__ partB,
        int M, int N, int sk, int total_per, const uint32_t* __restrict__ tab){
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  {
    const uint4* src=(const uint4*)tab; uint4* dst=(uint4*)s_tab;
    for(int i=tid;i<4096;i+=256) dst[i]=src[i];
  }
  __syncthreads();
  constexpr int BP=4*K; constexpr uint32_t WMASK=(1u<<(L+K))-1u; constexpr uint32_t MASKBP=(1u<<BP)-1u;
  int ncg=N>>3;
  int total=total_per*2;
  for(int work=blockIdx.x*8+warp; work<total; work+=gridDim.x*8){
    int which=(work>=total_per)?1:0;
    int w=which?work-total_per:work;
    const uint32_t* packed=which?packB:packA;
    const float* svec=which?svecB:svecA;
    float* part=which?partB:partA;
    int tr=w/sk, seg=w-tr*sk;
    const uint32_t* prow=packed+(size_t)tr*ncg*K*32;
    float acc[8];
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]=0.f;
    int base=ncg/sk, rem=ncg-base*sk;
    int cg0=seg*base+(seg<rem?seg:rem);
    int cg1=cg0+base+(seg<rem?1:0);
    for(int cg=cg0; cg<cg1; cg++){
      const uint32_t* p=prow+(size_t)cg*K*32+lane;
      uint32_t wv[K],pw[K];
      #pragma unroll
      for(int j=0;j<K;j++) wv[j]=p[j*32];
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(wv[j],lane);
      #pragma unroll
      for(int c=0;c<8;c++){
        int bit=c*BP, wi=bit>>5, off=bit&31;
        uint32_t segv=wv[wi]>>off;
        if(off && wi+1<K) segv|=wv[wi+1]<<(32-off);
        segv&=MASKBP;
        uint32_t prev=pw[wi]>>off;
        if(off && wi+1<K) prev|=pw[wi+1]<<(32-off);
        prev&=MASKBP;
        uint32_t bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
        float xe=xrot[cg*8+c]*svec[cg*8+c];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd=(bits32>>(sl*K))&WMASK;
          uint32_t wb=s_tab[Wd];
          __half2 hv=*reinterpret_cast<const __half2*>(&wb);
          float2 f=__half22float2(hv);
          acc[sl*2+0]=fmaf(f.x,xe,acc[sl*2+0]);
          acc[sl*2+1]=fmaf(f.y,xe,acc[sl*2+1]);
        }
      }
    }
    int row0=tr*256+lane*8;
    float* po=part+(size_t)seg*M+row0;
    #pragma unroll
    for(int i=0;i<8;i++) po[i]=acc[i];
  }
}
__global__ void __launch_bounds__(128) dense_lds64_epi_dual_kernel(
        const float* __restrict__ partA, const float* __restrict__ suA,
        const float* __restrict__ doutA, float* __restrict__ yA,
        const float* __restrict__ partB, const float* __restrict__ suB,
        const float* __restrict__ doutB, float* __restrict__ yB,
        int M, int sk, int ng){
  __shared__ float s[4][32];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int which=(blockIdx.x>=ng)?1:0;
  int bx=which?blockIdx.x-ng:blockIdx.x;
  int row0=bx*128, row=row0+tid;
  const float* part=which?partB:partA;
  const float* su=which?suB:suA;
  const float* dout=which?doutB:doutA;
  float* y=which?yB:yA;
  float v=0.f;
  if(row<M){ const float* pt=part; for(int sp=0;sp<sk;sp++) v+=pt[(size_t)sp*M+row]; v*=su[row]; }
  #pragma unroll
  for(int st=0;st<5;st++){ int m=1<<st; float oth=__shfl_xor(v,m); v=((tid&m)?(oth-v):(v+oth)); }
  s[warp][lane]=v; __syncthreads();
  float oth=s[warp^1][lane]; float u=v; v=((warp&1)?(oth-u):(u+oth)); __syncthreads();
  s[warp][lane]=v; __syncthreads();
  float oth2=s[warp^2][lane]; v=((warp&2)?(oth2-v):(v+oth2));
  if(row<M) y[row]=v*wq_rsqrt128()*dout[row];
}
void launch_dense_lds64_dual(torch::Tensor packA, torch::Tensor packB, torch::Tensor xrot,
        torch::Tensor svecA, torch::Tensor svecB, torch::Tensor partA, torch::Tensor partB, torch::Tensor tab,
        int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t sk_, int64_t gridn){
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  int total=(M/256)*sk;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  #define LD_DUAL(KK,LL) if(k_==KK && L_==LL){ \
    dense_lds64_dual_kernel<KK,LL><<<(int)gridn,256,0,st>>>((const uint32_t*)packA.data_ptr(), \
      (const uint32_t*)packB.data_ptr(),xrot.data_ptr<float>(),svecA.data_ptr<float>(), \
      svecB.data_ptr<float>(),partA.data_ptr<float>(),partB.data_ptr<float>(),M,N,sk,total, \
      (const uint32_t*)tab.data_ptr()); return; }
  LD_DUAL(4,10) LD_DUAL(5,9) LD_DUAL(6,8)
  #undef LD_DUAL
  TORCH_CHECK(false,"bad dual lds64 config");
}
void launch_dense_lds64_epi_dual(torch::Tensor partA, torch::Tensor suA, torch::Tensor doutA,
        torch::Tensor yA, torch::Tensor partB, torch::Tensor suB, torch::Tensor doutB,
        torch::Tensor yB, int64_t M_, int64_t sk_){
  int M=(int)M_, sk=(int)sk_; int ng=(M+127)/128;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  dense_lds64_epi_dual_kernel<<<2*ng,128,0,st>>>(partA.data_ptr<float>(),suA.data_ptr<float>(),
      doutA.data_ptr<float>(),yA.data_ptr<float>(),partB.data_ptr<float>(),suB.data_ptr<float>(),
      doutB.data_ptr<float>(),yB.data_ptr<float>(),M,sk,ng);
}
void launch_dense_multi_tb(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec,
        torch::Tensor dout, torch::Tensor y, int64_t k_, int64_t k2_, int64_t L_, int64_t logn, torch::Tensor lut_mag,
        int64_t M_, int64_t N_, int64_t W_, int64_t splitk_, int64_t tb_mode_){
  int M=(int)M_, N=(int)N_, W=(int)W_, splitk=(int)splitk_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M/256,(unsigned)splitk);
  const uint32_t* pk=(const uint32_t*)packed.data_ptr();
  const uint16_t* lut=(const uint16_t*)lut_mag.data_ptr();
  #define DINST7(MKK,MLL,MWW,MSS) if(k_==MKK && L_==MLL && k2_==0 && W_==MWW && splitk_==MSS){ \
    dense_col256_kernel<MKK,MLL,7,MWW,MSS,0><<<grid,MWW*32,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return; }
  #define DROW7(MKK,MLL) DINST7(MKK,MLL,4,1) DINST7(MKK,MLL,4,8) DINST7(MKK,MLL,4,16) DINST7(MKK,MLL,4,32) \
                        DINST7(MKK,MLL,8,1) DINST7(MKK,MLL,8,8) DINST7(MKK,MLL,8,16) DINST7(MKK,MLL,8,32)
  if (k_==4 && L_==10 && logn==7 && k2_==0 && tb_mode_==0){ DROW7(4,10) }
  #undef DROW7
  #undef DINST7
  TORCH_CHECK(logn==WELQ_LOGN,"logn mismatch");
  #define DINST0(MKK,MLL,MWW,MSS) if(k_==MKK && L_==MLL && k2_==0 && W_==MWW && splitk_==MSS && tb_mode_==0){ \
    dense_col256_kernel<MKK,MLL,WELQ_LOGN,MWW,MSS,0><<<grid,MWW*32,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return; }
  #define DROW0(MKK,MLL) DINST0(MKK,MLL,4,1) DINST0(MKK,MLL,4,8) DINST0(MKK,MLL,4,16) DINST0(MKK,MLL,4,32) \
                        DINST0(MKK,MLL,8,1) DINST0(MKK,MLL,8,8) DINST0(MKK,MLL,8,16) DINST0(MKK,MLL,8,32) \
                        DINST0(MKK,MLL,16,1) DINST0(MKK,MLL,16,8) DINST0(MKK,MLL,16,16)
  if(tb_mode_==0 && k2_==0){
    if (k_!=4) { DROW0(5,9) DROW0(5,10) DROW0(6,8) DROW0(6,9) DROW0(7,8) DROW0(8,8) }
    else { DROW0(4,10) }
  }
  #undef DROW0
  #undef DINST0
  #define DINST2(MKK,MLL,MWW,MSS) if(k_==MKK && L_==MLL && k2_==0 && W_==MWW && splitk_==MSS && tb_mode_==2){ \
    dense_col256_kernel<MKK,MLL,WELQ_LOGN,MWW,MSS,2><<<grid,MWW*32,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return; }
  #define DROW2(MKK,MLL) DINST2(MKK,MLL,8,1) DINST2(MKK,MLL,8,8) DINST2(MKK,MLL,8,16) \
                        DINST2(MKK,MLL,16,1) DINST2(MKK,MLL,16,8) DINST2(MKK,MLL,16,16)
  if(tb_mode_==2 && k2_==0){
    if(k_==8 && L_==8 && W_==8 && splitk_==64){
      dense_col256_kernel<8,8,WELQ_LOGN,8,64,2><<<grid,256,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return;
    }
    if(k_==8 && L_==8 && W_==8 && splitk_==104){
      dense_col256_kernel<8,8,WELQ_LOGN,8,104,2><<<grid,256,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return;
    }
    if(k_==8 && L_==8 && W_==8 && splitk_==128){
      dense_col256_kernel<8,8,WELQ_LOGN,8,128,2><<<grid,256,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return;
    }
    DROW2(3,11)
    DROW2(4,10) DROW2(4,11) DROW2(4,12)
    DROW2(5,9) DROW2(5,10)
    DROW2(6,8) DROW2(6,9) DROW2(6,10)
    DROW2(7,8)
    DROW2(8,8) DROW2(8,9)
  }
  #undef DROW2
  #undef DINST2
  #define DINSTF(MK0,MK1,MLL,MWW,MSS) if(k_==MK0 && k2_==MK1 && L_==MLL && W_==MWW && splitk_==MSS && tb_mode_==2){ \
    dense_col256_frac_kernel<MK0,MK1,MLL,WELQ_LOGN,MWW,MSS><<<grid,MWW*32,0,stream>>>((const uint16_t*)packed.data_ptr(),su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,N,lut); return; }
  #define DROWF(MK0,MK1,MLL) DINSTF(MK0,MK1,MLL,8,1) DINSTF(MK0,MK1,MLL,8,8) DINSTF(MK0,MK1,MLL,8,16) \
                             DINSTF(MK0,MK1,MLL,16,1) DINSTF(MK0,MK1,MLL,16,8) DINSTF(MK0,MK1,MLL,16,16)
  if(tb_mode_==2 && k2_>0){
    DROWF(4,5,10)
    DROWF(5,6,10)
  }
  #undef DROWF
  #undef DINSTF
  TORCH_CHECK(false,"unsupported dense config");
}

void launch_dense_multi(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec,
        torch::Tensor dout, torch::Tensor y, int64_t k_, int64_t L_, int64_t logn, torch::Tensor lut_mag,
        int64_t M_, int64_t N_, int64_t W_, int64_t splitk_){
  launch_dense_multi_tb(packed,su,xrot,svec,dout,y,k_,0,L_,logn,lut_mag,M_,N_,W_,splitk_,0);
}

void launch_dense_epilogue(torch::Tensor partials, torch::Tensor su, torch::Tensor dout,
        torch::Tensor y, int64_t M_, int64_t splitk){
  int M=(int)M_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  dense_epilogue_kernel<<<(M+127)/128,128,0,stream>>>(partials.data_ptr<float>(),su.data_ptr<float>(),
      dout.data_ptr<float>(),y.data_ptr<float>(),M,(int)splitk);
}
void launch_dense_fused(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
        torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor partials,
        torch::Tensor lut_mag, torch::Tensor counters, int64_t k_, int64_t L_, int64_t logn,
        int64_t M_, int64_t N_, int64_t W_, int64_t splitk_){
  int M=(int)M_, N=(int)N_, W=(int)W_, sk=(int)splitk_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M/256,(unsigned)sk);
  const uint32_t* pk=(const uint32_t*)packed.data_ptr();
  const uint16_t* lut=(const uint16_t*)lut_mag.data_ptr();
  int* ctr=(int*)counters.data_ptr();
  if(!(k_==8 && L_==8 && logn==10)) TORCH_CHECK(false,"dense fused supports k=8,L=8,logn=10");
  #define DF(WW,SS) if(W_==WW && sk==SS){ dense_col256_fused_kernel<WW,SS><<<grid,WW*32,0,stream>>>(pk,su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),partials.data_ptr<float>(),M,N,lut,ctr); return; }
  DF(8,8) DF(8,16) DF(8,32) DF(8,64)
  #undef DF
  TORCH_CHECK(false,"dense fused unsupported W/splitk");
}

void launch_moe_layer_tb(torch::Tensor gu_packed, torch::Tensor gu_su, torch::Tensor gu_sv,
        torch::Tensor down_packed, torch::Tensor down_su, torch::Tensor down_sv,
        torch::Tensor din2048, torch::Tensor din512, torch::Tensor dout1024, torch::Tensor dout2048,
        torch::Tensor lut_mag, torch::Tensor top8_ids, torch::Tensor top8_weights,
        torch::Tensor x, torch::Tensor xrot_shared, torch::Tensor xrot_gu,
        torch::Tensor y_gu, torch::Tensor xr_down, torch::Tensor y_part, torch::Tensor y_out,
        int64_t k_, int64_t k2_, int64_t L_, int64_t logn, int64_t W_gu_, int64_t W_down_, int64_t tb_mode_){
  int k=(int)k_, k2=(int)k2_, L=(int)L_, Wgu=(int)W_gu_, Wdown=(int)W_down_;
  TORCH_CHECK(logn==WELQ_LOGN,"logn mismatch");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  const uint16_t* lut=(const uint16_t*)lut_mag.data_ptr();
  const int32_t* ids=(const int32_t*)top8_ids.data_ptr<int32_t>();
  const float* wts=top8_weights.data_ptr<float>();
  fwht_pre_batched_kernel<2048><<<1,256,0,stream>>>(x.data_ptr<float>(),din2048.data_ptr<float>(),nullptr,
      xrot_shared.data_ptr<float>(),1);
  #define MINST_G0(K_,L_,W_) if(k==K_&&L==L_&&k2==0&&Wgu==W_&&tb_mode_==0){ \
    dim3 grid(4,8); moe_gateup_kernel<K_,L_,WELQ_LOGN,W_,0><<<grid,W_*32,0,stream>>>((const uint32_t*)gu_packed.data_ptr(), \
      gu_su.data_ptr<float>(),gu_sv.data_ptr<float>(),dout1024.data_ptr<float>(),xrot_shared.data_ptr<float>(),ids,y_gu.data_ptr<float>(),lut); goto gu_done; }
  if(tb_mode_==0 && k2==0){
    MINST_G0(4,10,8) MINST_G0(4,10,16)
    MINST_G0(5,9,8) MINST_G0(5,9,16) MINST_G0(5,10,8) MINST_G0(5,10,16)
    MINST_G0(6,8,8) MINST_G0(6,8,16) MINST_G0(6,9,8) MINST_G0(6,9,16)
    MINST_G0(7,8,8) MINST_G0(7,8,16)
    MINST_G0(8,8,8) MINST_G0(8,8,16)
  }
  #undef MINST_G0
  #define MINST_G2(K_,L_,W_) if(k==K_&&L==L_&&k2==0&&Wgu==W_&&tb_mode_==2){ \
    dim3 grid(4,8); moe_gateup_kernel<K_,L_,WELQ_LOGN,W_,2><<<grid,W_*32,0,stream>>>((const uint32_t*)gu_packed.data_ptr(), \
      gu_su.data_ptr<float>(),gu_sv.data_ptr<float>(),dout1024.data_ptr<float>(),xrot_shared.data_ptr<float>(),ids,y_gu.data_ptr<float>(),lut); goto gu_done; }
  if(tb_mode_==2 && k2==0){
    MINST_G2(3,11,8) MINST_G2(3,11,16)
    MINST_G2(4,10,8) MINST_G2(4,10,16) MINST_G2(4,11,8) MINST_G2(4,11,16) MINST_G2(4,12,8) MINST_G2(4,12,16)
    MINST_G2(5,9,8) MINST_G2(5,9,16) MINST_G2(5,10,8) MINST_G2(5,10,16)
    MINST_G2(6,8,8) MINST_G2(6,8,16) MINST_G2(6,9,8) MINST_G2(6,9,16) MINST_G2(6,10,8) MINST_G2(6,10,16)
    MINST_G2(7,8,8) MINST_G2(7,8,16)
    MINST_G2(8,8,8) MINST_G2(8,8,16) MINST_G2(8,9,8) MINST_G2(8,9,16)
  }
  #undef MINST_G2
  #define MINST_GF(K0_,K1_,L_,W_) if(k==K0_&&k2==K1_&&L==L_&&Wgu==W_&&tb_mode_==2){ \
    dim3 grid(4,8); moe_gateup_frac_kernel<K0_,K1_,L_,WELQ_LOGN,W_><<<grid,W_*32,0,stream>>>((const uint16_t*)gu_packed.data_ptr(), \
      gu_su.data_ptr<float>(),gu_sv.data_ptr<float>(),dout1024.data_ptr<float>(),xrot_shared.data_ptr<float>(),ids,y_gu.data_ptr<float>(),lut); goto gu_done; }
  MINST_GF(4,5,10,8) MINST_GF(4,5,10,16) MINST_GF(5,6,10,8) MINST_GF(5,6,10,16)
  #undef MINST_GF
  TORCH_CHECK(false,"unsupported MoE gateup config");
gu_done:
  #define MINST_D0(K_,L_,W_) if(k==K_&&L==L_&&k2==0&&Wdown==W_&&tb_mode_==0){ \
    dim3 grid(8,8); moe_down_kernel<K_,L_,WELQ_LOGN,W_,0><<<grid,W_*32,0,stream>>>((const uint32_t*)down_packed.data_ptr(), \
      down_su.data_ptr<float>(),down_sv.data_ptr<float>(),dout2048.data_ptr<float>(),y_gu.data_ptr<float>(),din512.data_ptr<float>(),ids,wts,y_part.data_ptr<float>(),lut); goto dn_done; }
  if(tb_mode_==0 && k2==0){
    MINST_D0(4,10,8) MINST_D0(4,10,16)
    MINST_D0(5,9,8) MINST_D0(5,9,16) MINST_D0(5,10,8) MINST_D0(5,10,16)
    MINST_D0(6,8,8) MINST_D0(6,8,16) MINST_D0(6,9,8) MINST_D0(6,9,16)
    MINST_D0(7,8,8) MINST_D0(7,8,16)
    MINST_D0(8,8,8) MINST_D0(8,8,16)
  }
  #undef MINST_D0
  #define MINST_D2(K_,L_,W_) if(k==K_&&L==L_&&k2==0&&Wdown==W_&&tb_mode_==2){ \
    dim3 grid(8,8); moe_down_kernel<K_,L_,WELQ_LOGN,W_,2><<<grid,W_*32,0,stream>>>((const uint32_t*)down_packed.data_ptr(), \
      down_su.data_ptr<float>(),down_sv.data_ptr<float>(),dout2048.data_ptr<float>(),y_gu.data_ptr<float>(),din512.data_ptr<float>(),ids,wts,y_part.data_ptr<float>(),lut); goto dn_done; }
  if(tb_mode_==2 && k2==0){
    MINST_D2(3,11,8) MINST_D2(3,11,16)
    MINST_D2(4,10,8) MINST_D2(4,10,16) MINST_D2(4,11,8) MINST_D2(4,11,16) MINST_D2(4,12,8) MINST_D2(4,12,16)
    MINST_D2(5,9,8) MINST_D2(5,9,16) MINST_D2(5,10,8) MINST_D2(5,10,16)
    MINST_D2(6,8,8) MINST_D2(6,8,16) MINST_D2(6,9,8) MINST_D2(6,9,16) MINST_D2(6,10,8) MINST_D2(6,10,16)
    MINST_D2(7,8,8) MINST_D2(7,8,16)
    MINST_D2(8,8,8) MINST_D2(8,8,16) MINST_D2(8,9,8) MINST_D2(8,9,16)
  }
  #undef MINST_D2
  #define MINST_DF(K0_,K1_,L_,W_) if(k==K0_&&k2==K1_&&L==L_&&Wdown==W_&&tb_mode_==2){ \
    dim3 grid(8,8); moe_down_frac_kernel<K0_,K1_,L_,WELQ_LOGN,W_><<<grid,W_*32,0,stream>>>((const uint16_t*)down_packed.data_ptr(), \
      down_su.data_ptr<float>(),down_sv.data_ptr<float>(),dout2048.data_ptr<float>(),y_gu.data_ptr<float>(),din512.data_ptr<float>(),ids,wts,y_part.data_ptr<float>(),lut); goto dn_done; }
  MINST_DF(4,5,10,8) MINST_DF(4,5,10,16) MINST_DF(5,6,10,8) MINST_DF(5,6,10,16)
  #undef MINST_DF
  TORCH_CHECK(false,"unsupported MoE down config");
dn_done:
  moe_reduce8_kernel<<<8,256,0,stream>>>(y_part.data_ptr<float>(),y_out.data_ptr<float>(),2048);
  (void)Wgu; (void)Wdown; (void)k; (void)L;
}

void launch_moe_layer(torch::Tensor gu_packed, torch::Tensor gu_su, torch::Tensor gu_sv,
        torch::Tensor down_packed, torch::Tensor down_su, torch::Tensor down_sv,
        torch::Tensor din2048, torch::Tensor din512, torch::Tensor dout1024, torch::Tensor dout2048,
        torch::Tensor lut_mag, torch::Tensor top8_ids, torch::Tensor top8_weights,
        torch::Tensor x, torch::Tensor xrot_shared, torch::Tensor xrot_gu,
        torch::Tensor y_gu, torch::Tensor xr_down, torch::Tensor y_part, torch::Tensor y_out,
        int64_t k_, int64_t L_, int64_t logn, int64_t W_gu_, int64_t W_down_){
  launch_moe_layer_tb(gu_packed,gu_su,gu_sv,down_packed,down_su,down_sv,din2048,din512,dout1024,dout2048,
    lut_mag,top8_ids,top8_weights,x,xrot_shared,xrot_gu,y_gu,xr_down,y_part,y_out,
    k_,0,L_,logn,W_gu_,W_down_,0);
}

void launch_dequant_col256_common(torch::Tensor packed, torch::Tensor outT,
        int64_t M_, int64_t N_, int64_t k_, int64_t L_, int64_t logn_, torch::Tensor lut_mag,
        int64_t packed_off_, int64_t tb_mode_, int64_t fp16, int64_t k_alt_){
  int M=(int)M_, N=(int)N_, k=(int)k_, L=(int)L_, logn=(int)logn_, tb=(int)tb_mode_;
  int k_alt=(int)k_alt_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* pk=(const uint32_t*)packed.data_ptr()+packed_off_;
  const uint16_t* pk16=(const uint16_t*)packed.data_ptr()+2*packed_off_;
  uint16_t* out=(uint16_t*)outT.data_ptr();
  const float* lut=lut_mag.data_ptr<float>();
  int ntr=M/256; int gy=((N/8)+7)/8;
  dim3 grid(ntr,gy,1);
  const int32_t* eids=nullptr; const int32_t* poffs=nullptr;
  if(k_alt>0){
    #define DQFRAC(K0_,K1_,L_,LOGN_,TB_) if(k==K0_ && k_alt==K1_ && L==L_ && logn==LOGN_ && tb==TB_){ \
      if(fp16) { dequant_col256_frac_dtype_kernel<K0_,K1_,L_,LOGN_,TB_,true><<<grid,256,0,st>>>(pk16,out,lut,M,N,eids,poffs); } \
      else { dequant_col256_frac_dtype_kernel<K0_,K1_,L_,LOGN_,TB_,false><<<grid,256,0,st>>>(pk16,out,lut,M,N,eids,poffs); } return; }
    DQFRAC(4,5,10,10,2) DQFRAC(5,6,10,10,2)
    DQFRAC(4,5,10,10,0) DQFRAC(5,6,10,10,0)
    #undef DQFRAC
    TORCH_CHECK(false,"unsupported dequant_col256 fractional config");
  }
  #define DQ(K_,L_,LOGN_,TB_) if(k==K_ && L==L_ && logn==LOGN_ && tb==TB_){ \
    if(fp16) { dequant_col256_dtype_kernel<K_,L_,LOGN_,TB_,true><<<grid,256,0,st>>>(pk,out,lut,M,N,eids,poffs); } \
    else { dequant_col256_dtype_kernel<K_,L_,LOGN_,TB_,false><<<grid,256,0,st>>>(pk,out,lut,M,N,eids,poffs); } return; }
  DQ(8,8,10,0) DQ(8,8,10,2) DQ(8,9,10,0) DQ(8,9,10,2)
  DQ(8,8,7,0) DQ(8,8,7,2) DQ(8,9,7,0) DQ(8,9,7,2)
  DQ(7,8,10,0) DQ(7,8,10,2) DQ(7,8,7,0) DQ(7,8,7,2)
  DQ(4,10,7,0) DQ(4,10,7,2) DQ(4,10,10,0) DQ(4,10,10,2)
  DQ(5,9,10,0) DQ(5,9,10,2) DQ(5,9,7,0) DQ(5,9,7,2)
  DQ(6,8,10,0) DQ(6,8,10,2) DQ(6,8,7,0) DQ(6,8,7,2)
  #undef DQ
  TORCH_CHECK(false,"unsupported dequant_col256 config");
}
void launch_dequant_col256_bf16_batch(torch::Tensor packed, torch::Tensor outT,
        torch::Tensor expert_ids, torch::Tensor packed_offs,
        int64_t M_, int64_t N_, int64_t k_, int64_t L_, int64_t logn_, torch::Tensor lut_mag,
        int64_t tb_mode_, int64_t k_alt_){
  int M=(int)M_, N=(int)N_, k=(int)k_, L=(int)L_, logn=(int)logn_, tb=(int)tb_mode_;
  int k_alt=(int)k_alt_;
  int B=(int)expert_ids.numel();
  TORCH_CHECK(expert_ids.scalar_type()==at::kInt && packed_offs.scalar_type()==at::kInt,
              "batch expert_ids/packed_offs must be int32");
  TORCH_CHECK((int64_t)B*(int64_t)N*(int64_t)M <= outT.numel(), "batch outT too small");
  if(B<=0) return;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* pk=(const uint32_t*)packed.data_ptr();
  const uint16_t* pk16=(const uint16_t*)packed.data_ptr();
  uint16_t* out=(uint16_t*)outT.data_ptr();
  const float* lut=lut_mag.data_ptr<float>();
  const int32_t* eids=expert_ids.data_ptr<int32_t>();
  const int32_t* poffs=packed_offs.data_ptr<int32_t>();
  int ntr=M/256; int gy=((N/8)+7)/8;
  dim3 grid(ntr,gy,B);
  if(k_alt>0){
    #define DQFRACB(K0_,K1_,L_,LOGN_,TB_) if(k==K0_ && k_alt==K1_ && L==L_ && logn==LOGN_ && tb==TB_){ \
      dequant_col256_frac_dtype_kernel<K0_,K1_,L_,LOGN_,TB_,false><<<grid,256,0,st>>>(pk16,out,lut,M,N,eids,poffs); return; }
    DQFRACB(4,5,10,10,2) DQFRACB(5,6,10,10,2)
    DQFRACB(4,5,10,10,0) DQFRACB(5,6,10,10,0)
    #undef DQFRACB
    TORCH_CHECK(false,"unsupported batch dequant_col256 fractional config");
  }
  #define DQB(K_,L_,LOGN_,TB_) if(k==K_ && L==L_ && logn==LOGN_ && tb==TB_){ \
    dequant_col256_dtype_kernel<K_,L_,LOGN_,TB_,false><<<grid,256,0,st>>>(pk,out,lut,M,N,eids,poffs); return; }
  DQB(8,8,10,0) DQB(8,8,10,2)
  DQB(4,10,7,0) DQB(4,10,7,2)
  DQB(5,9,10,0) DQB(5,9,10,2)
  DQB(6,8,10,0) DQB(6,8,10,2)
  DQB(7,8,10,0) DQB(7,8,10,2)
  #undef DQB
  TORCH_CHECK(false,"unsupported batch dequant_col256 config");
}
void launch_dequant_col256_bf16(torch::Tensor packed, torch::Tensor outT,
        int64_t M, int64_t N, int64_t k, int64_t L, int64_t logn, torch::Tensor lut_mag,
        int64_t packed_off, int64_t tb_mode, int64_t k_alt){
  launch_dequant_col256_common(packed,outT,M,N,k,L,logn,lut_mag,packed_off,tb_mode,0,k_alt);
}
void launch_dequant_col256_fp16(torch::Tensor packed, torch::Tensor outT,
        int64_t M, int64_t N, int64_t k, int64_t L, int64_t logn, torch::Tensor lut_mag,
        int64_t packed_off, int64_t tb_mode, int64_t k_alt){
  launch_dequant_col256_common(packed,outT,M,N,k,L,logn,lut_mag,packed_off,tb_mode,1,k_alt);
}
void launch_dequant_col256_bf16_pair_common(torch::Tensor packed, torch::Tensor out_hi,
        torch::Tensor out_lo, torch::Tensor expert_ids, torch::Tensor packed_offs,
        int64_t single_off_, int64_t M_, int64_t N_, int64_t k_, int64_t L_,
        int64_t logn_, torch::Tensor lut_mag, int64_t tb_mode_, int64_t k_alt_, bool batch,
        bool block_layout){
  int M=(int)M_, N=(int)N_, k=(int)k_, L=(int)L_, logn=(int)logn_, tb=(int)tb_mode_;
  int k_alt=(int)k_alt_;
  int B=batch?(int)expert_ids.numel():1;
  int64_t out_ld=block_layout?(int64_t)2*M:(int64_t)M;
  int64_t batch_stride=(int64_t)N*out_ld;
  TORCH_CHECK((int64_t)B*batch_stride <= out_hi.numel()+((block_layout && !batch)?out_ld:0),
              "pair dequant outputs too small");
  if(B<=0) return;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* pk=(const uint32_t*)packed.data_ptr();
  const uint16_t* pk16=(const uint16_t*)packed.data_ptr();
  uint16_t* oh=(uint16_t*)out_hi.data_ptr();
  uint16_t* ol=block_layout?((uint16_t*)out_hi.data_ptr()+M):(uint16_t*)out_lo.data_ptr();
  const float* lut=lut_mag.data_ptr<float>();
  const int32_t* eids=batch?expert_ids.data_ptr<int32_t>():nullptr;
  const int32_t* poffs=batch?packed_offs.data_ptr<int32_t>():nullptr;
  int64_t single_off=batch?0:single_off_;
  int ntr=M/256; int gy=((N/8)+7)/8;
  dim3 grid(ntr,gy,B);
  if(k_alt>0){
    #define DQPFRAC(K0_,K1_,L_,LOGN_,TB_) if(k==K0_ && k_alt==K1_ && L==L_ && logn==LOGN_ && tb==TB_){ \
      dequant_col256_frac_bf16_pair_kernel<K0_,K1_,L_,LOGN_,TB_><<<grid,256,0,st>>>(pk16,oh,ol,lut,M,N,eids,poffs,single_off,out_ld,batch_stride); return; }
    DQPFRAC(4,5,10,10,2) DQPFRAC(5,6,10,10,2)
    DQPFRAC(4,5,10,10,0) DQPFRAC(5,6,10,10,0)
    #undef DQPFRAC
    TORCH_CHECK(false,"unsupported pair dequant_col256 fractional config");
  }
  #define DQP(K_,L_,LOGN_,TB_) if(k==K_ && L==L_ && logn==LOGN_ && tb==TB_){ \
    dequant_col256_bf16_pair_kernel<K_,L_,LOGN_,TB_><<<grid,256,0,st>>>(pk,oh,ol,lut,M,N,eids,poffs,single_off,out_ld,batch_stride); return; }
  DQP(8,8,10,0) DQP(8,8,10,2)
  DQP(4,10,7,0) DQP(4,10,7,2)
  DQP(5,9,10,0) DQP(5,9,10,2)
  DQP(6,8,10,0) DQP(6,8,10,2)
  DQP(7,8,10,0) DQP(7,8,10,2)
  #undef DQP
  TORCH_CHECK(false,"unsupported pair dequant_col256 config");
}
void launch_dequant_col256_bf16_pair(torch::Tensor packed, torch::Tensor out_hi,
        torch::Tensor out_lo, int64_t M, int64_t N, int64_t k, int64_t L, int64_t logn,
        torch::Tensor lut_mag, int64_t packed_off, int64_t tb_mode, int64_t k_alt){
  torch::Tensor empty_ids;
  launch_dequant_col256_bf16_pair_common(packed,out_hi,out_lo,empty_ids,empty_ids,packed_off,
    M,N,k,L,logn,lut_mag,tb_mode,k_alt,false,false);
}
void launch_dequant_col256_bf16_pair_batch(torch::Tensor packed, torch::Tensor out_hi,
        torch::Tensor out_lo, torch::Tensor expert_ids, torch::Tensor packed_offs,
        int64_t M, int64_t N, int64_t k, int64_t L, int64_t logn, torch::Tensor lut_mag,
        int64_t tb_mode, int64_t k_alt){
  TORCH_CHECK(expert_ids.scalar_type()==at::kInt && packed_offs.scalar_type()==at::kInt,
              "pair batch expert_ids/packed_offs must be int32");
  launch_dequant_col256_bf16_pair_common(packed,out_hi,out_lo,expert_ids,packed_offs,0,
    M,N,k,L,logn,lut_mag,tb_mode,k_alt,true,false);
}
void launch_dequant_col256_bf16_block_pair_batch(torch::Tensor packed, torch::Tensor out_pair,
        torch::Tensor expert_ids, torch::Tensor packed_offs, int64_t M, int64_t N,
        int64_t k, int64_t L, int64_t logn, torch::Tensor lut_mag, int64_t tb_mode,
        int64_t k_alt){
  TORCH_CHECK(expert_ids.scalar_type()==at::kInt && packed_offs.scalar_type()==at::kInt,
              "block pair expert_ids/packed_offs must be int32");
  launch_dequant_col256_bf16_pair_common(packed,out_pair,out_pair,expert_ids,packed_offs,0,
    M,N,k,L,logn,lut_mag,tb_mode,k_alt,true,true);
}
void launch_dequant_col256_bf16_pair_t_common(torch::Tensor packed, torch::Tensor out_hi,
        torch::Tensor out_lo, torch::Tensor expert_ids, torch::Tensor packed_offs,
        int64_t single_off_, int64_t M_, int64_t N_, int64_t k_, int64_t L_,
        int64_t logn_, torch::Tensor lut_mag, int64_t tb_mode_, int64_t k_alt_, bool batch,
        bool block_layout){
  int M=(int)M_, N=(int)N_, k=(int)k_, L=(int)L_, logn=(int)logn_, tb=(int)tb_mode_;
  int k_alt=(int)k_alt_;
  int B=batch?(int)expert_ids.numel():1;
  int64_t expert_stride=(int64_t)2*M*N;
  TORCH_CHECK(M%256==0 && N%32==0,"pair_t dequant requires M%256==0,N%32==0");
  if(B<=0) return;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* pk=(const uint32_t*)packed.data_ptr();
  const uint16_t* pk16=(const uint16_t*)packed.data_ptr();
  uint16_t* oh;
  uint16_t* ol;
  if(block_layout){
    oh=(uint16_t*)out_hi.data_ptr();
    ol=oh+(int64_t)M*N;
    TORCH_CHECK((int64_t)B*expert_stride <= out_hi.numel(),"pair_t block out too small");
  } else {
    oh=(uint16_t*)out_hi.data_ptr();
    ol=(uint16_t*)out_lo.data_ptr();
    expert_stride=0;
  }
  const float* lut=lut_mag.data_ptr<float>();
  const int32_t* eids=batch?expert_ids.data_ptr<int32_t>():nullptr;
  const int32_t* poffs=batch?packed_offs.data_ptr<int32_t>():nullptr;
  int64_t single_off=batch?0:single_off_;
  int ntr=M/256; int gy=(N/32);
  dim3 grid(ntr,gy,B);
  if(k_alt>0){
    #define DQPFRAC(K0_,K1_,L_,LOGN_,TB_) if(k==K0_ && k_alt==K1_ && L==L_ && logn==LOGN_ && tb==TB_){ \
      dequant_col256_frac_bf16_pair_t_kernel<K0_,K1_,L_,LOGN_,TB_><<<grid,128,0,st>>>(pk16,oh,ol,lut,M,N,eids,poffs,single_off,expert_stride); return; }
    DQPFRAC(4,5,10,10,2) DQPFRAC(5,6,10,10,2)
    DQPFRAC(4,5,10,10,0) DQPFRAC(5,6,10,10,0)
    #undef DQPFRAC
    TORCH_CHECK(false,"unsupported pair_t dequant_col256 fractional config");
  }
  #define DQP(K_,L_,LOGN_,TB_) if(k==K_ && L==L_ && logn==LOGN_ && tb==TB_){ \
    dequant_col256_bf16_pair_t_kernel<K_,L_,LOGN_,TB_><<<grid,128,0,st>>>(pk,oh,ol,lut,M,N,eids,poffs,single_off,expert_stride); return; }
  DQP(8,8,10,0) DQP(8,8,10,2)
  DQP(4,10,7,0) DQP(4,10,7,2)
  DQP(5,9,10,0) DQP(5,9,10,2)
  DQP(6,8,10,0) DQP(6,8,10,2)
  DQP(7,8,10,0) DQP(7,8,10,2)
  #undef DQP
  TORCH_CHECK(false,"unsupported pair_t dequant_col256 config");
}
void launch_dequant_col256_bf16_pair_t(torch::Tensor packed, torch::Tensor out_hi,
        torch::Tensor out_lo, int64_t M, int64_t N, int64_t k, int64_t L, int64_t logn,
        torch::Tensor lut_mag, int64_t packed_off, int64_t tb_mode, int64_t k_alt){
  torch::Tensor empty_ids;
  launch_dequant_col256_bf16_pair_t_common(packed,out_hi,out_lo,empty_ids,empty_ids,packed_off,
    M,N,k,L,logn,lut_mag,tb_mode,k_alt,false,false);
}
void launch_dequant_col256_bf16_block_pair_batch_t(torch::Tensor packed, torch::Tensor out_pair,
        torch::Tensor expert_ids, torch::Tensor packed_offs, int64_t M, int64_t N,
        int64_t k, int64_t L, int64_t logn, torch::Tensor lut_mag, int64_t tb_mode,
        int64_t k_alt){
  TORCH_CHECK(expert_ids.scalar_type()==at::kInt && packed_offs.scalar_type()==at::kInt,
              "block pair_t expert_ids/packed_offs must be int32");
  torch::Tensor empty;
  launch_dequant_col256_bf16_pair_t_common(packed,out_pair,empty,expert_ids,packed_offs,0,
    M,N,k,L,logn,lut_mag,tb_mode,k_alt,true,true);
}
void launch_prefill_prewht_bf16_pair(torch::Tensor x, torch::Tensor din, torch::Tensor sv,
        torch::Tensor out_hi, torch::Tensor out_lo, int64_t blk_){
  int T=(int)x.size(0), N=(int)x.size(1), blk=(int)blk_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* dp=din.numel()?din.data_ptr<float>():nullptr;
  const float* sp=sv.numel()?sv.data_ptr<float>():nullptr;
  dim3 grid(T,N/blk);
  uint16_t* oh=(uint16_t*)out_hi.data_ptr(); uint16_t* ol=(uint16_t*)out_lo.data_ptr();
  if(blk==512) prefill_prewht_bf16_pair_kernel<512,128><<<grid,128,0,st>>>(x.data_ptr<float>(),dp,sp,oh,ol,N);
  else if(blk==2048) prefill_prewht_bf16_pair_kernel<2048,256><<<grid,256,0,st>>>(x.data_ptr<float>(),dp,sp,oh,ol,N);
  else TORCH_CHECK(false,"unsupported prewht pair blk");
}
void launch_prefill_prewht(torch::Tensor x, torch::Tensor din, torch::Tensor sv,
        torch::Tensor out, int64_t blk_, int64_t out_mode_){
  int T=(int)x.size(0), N=(int)x.size(1), blk=(int)blk_, om=(int)out_mode_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* xp=x.data_ptr<float>();
  const float* dp=din.numel()?din.data_ptr<float>():nullptr;
  const float* sp=sv.numel()?sv.data_ptr<float>():nullptr;
  void* op=out.data_ptr();
  dim3 grid(T,N/blk);
  #define PW(BLK_,TH_) if(blk==BLK_){ \
    if(om==1) { prefill_prewht_kernel<BLK_,TH_,1><<<grid,TH_,0,st>>>(xp,dp,sp,op,N); } \
    else if(om==2) { prefill_prewht_kernel<BLK_,TH_,2><<<grid,TH_,0,st>>>(xp,dp,sp,op,N); } \
    else { prefill_prewht_kernel<BLK_,TH_,0><<<grid,TH_,0,st>>>(xp,dp,sp,op,N); } return; }
  PW(256,128) PW(512,128) PW(2048,256)
  #undef PW
  TORCH_CHECK(false,"unsupported prefill blk");
}
void launch_prefill_epi_h128(torch::Tensor x, torch::Tensor su, torch::Tensor dout,
        torch::Tensor row_w, torch::Tensor row_scale, torch::Tensor out, int64_t M_, int64_t pair_t_){
  int M=(int)M_; int pt=(int)pair_t_; int T=(int)x.size(0)/(pt>0?2:1);
  int total=T*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  const float* rsp=row_scale.numel()?row_scale.data_ptr<float>():nullptr;
  int mode = (x.scalar_type()==at::kFloat)?2:((x.scalar_type()==at::kHalf)?1:0);
  if(mode==2) { prefill_epi_h128_kernel<2><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
    su.data_ptr<float>(),dout.data_ptr<float>(),rp,rsp,out.data_ptr<float>(),M,total,pt); }
  else if(mode==1) { prefill_epi_h128_kernel<1><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
    su.data_ptr<float>(),dout.data_ptr<float>(),rp,rsp,out.data_ptr<float>(),M,total,pt); }
  else { prefill_epi_h128_kernel<0><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
    su.data_ptr<float>(),dout.data_ptr<float>(),rp,rsp,out.data_ptr<float>(),M,total,pt); }
}
void launch_prefill_prewht_fp16_scaled(torch::Tensor x, torch::Tensor din, torch::Tensor sv,
        torch::Tensor out, torch::Tensor out_lo, torch::Tensor row_scale, int64_t blk_){
  int T=(int)x.size(0), N=(int)x.size(1), blk=(int)blk_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* dp=din.numel()?din.data_ptr<float>():nullptr;
  const float* sp=sv.numel()?sv.data_ptr<float>():nullptr;
  uint16_t* lop=out_lo.numel()?(uint16_t*)out_lo.data_ptr():nullptr;
  prefill_prewht_scaled_fp16_kernel<<<T,256,0,st>>>(x.data_ptr<float>(),dp,sp,
    (uint16_t*)out.data_ptr(),lop,row_scale.data_ptr<float>(),T,N,blk);
}
void launch_prefill_gather_scale_fp16_scaled(torch::Tensor B, torch::Tensor tok,
        torch::Tensor sv, torch::Tensor out, torch::Tensor out_lo, torch::Tensor row_scale){
  int T=(int)tok.numel(), N=(int)B.size(1);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  uint16_t* lop=out_lo.numel()?(uint16_t*)out_lo.data_ptr():nullptr;
  prefill_gather_scale_fp16_kernel<<<T,256,0,st>>>(B.data_ptr<float>(),
    tok.data_ptr<int32_t>(),sv.data_ptr<float>(),(uint16_t*)out.data_ptr(),
    lop,row_scale.data_ptr<float>(),T,N);
}
void launch_prefill_gather_scale(torch::Tensor B, torch::Tensor tok, torch::Tensor sv,
        torch::Tensor out){
  int T=(int)tok.numel(); int N=(int)B.size(1);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,(N+255)/256);
  int mode=(out.scalar_type()==at::kFloat)?0:((out.scalar_type()==at::kHalf)?2:1);
  if(mode==2) { prefill_gather_scale_kernel<2><<<grid,256,0,st>>>(B.data_ptr<float>(),
    tok.data_ptr<int32_t>(),sv.data_ptr<float>(),out.data_ptr(),N); }
  else if(mode==1) { prefill_gather_scale_kernel<1><<<grid,256,0,st>>>(B.data_ptr<float>(),
    tok.data_ptr<int32_t>(),sv.data_ptr<float>(),out.data_ptr(),N); }
  else { prefill_gather_scale_kernel<0><<<grid,256,0,st>>>(B.data_ptr<float>(),
    tok.data_ptr<int32_t>(),sv.data_ptr<float>(),out.data_ptr(),N); }
}
void launch_prefill_inject_add(torch::Tensor h, torch::Tensor out, torch::Tensor inj, int64_t t){
  size_t total=(size_t)t*8192;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_inject_add_kernel<<<(unsigned)((total+255)/256),256,0,st>>>(h.data_ptr<float>(),
    out.data_ptr<float>(),inj.data_ptr<float>(),(int)t);
}
void launch_prefill_moe_epi_act(torch::Tensor x, torch::Tensor su, torch::Tensor dout,
        torch::Tensor row_scale, torch::Tensor hmid, int64_t T_, int64_t pair_t_){
  int pt=(int)pair_t_; int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  if(x.scalar_type()==at::kFloat){
    prefill_moe_epi_act_h128_kernel<2><<<T,256,0,st>>>((const void*)x.data_ptr(),
      su.data_ptr<float>(),dout.data_ptr<float>(),row_scale.data_ptr<float>(),
      hmid.data_ptr<float>(),T,pt);
  } else if(x.scalar_type()==at::kHalf){
    prefill_moe_epi_act_h128_kernel<1><<<T,256,0,st>>>((const void*)x.data_ptr(),
      su.data_ptr<float>(),dout.data_ptr<float>(),row_scale.data_ptr<float>(),
      hmid.data_ptr<float>(),T,pt);
  } else {
    prefill_moe_epi_act_h128_kernel<0><<<T,256,0,st>>>((const void*)x.data_ptr(),
      su.data_ptr<float>(),dout.data_ptr<float>(),row_scale.data_ptr<float>(),
      hmid.data_ptr<float>(),T,pt);
  }
}
void launch_prefill_epi_scatter(torch::Tensor x, torch::Tensor su, torch::Tensor dout,
        torch::Tensor row_w, torch::Tensor row_scale, torch::Tensor tok,
        torch::Tensor out, int64_t M_, int64_t pair_t_){
  int M=(int)M_; int pt=(int)pair_t_; int T=(int)x.size(0)/(pt>0?2:1); int total=T*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  const float* rsp=row_scale.numel()?row_scale.data_ptr<float>():nullptr;
  if(x.scalar_type()==at::kFloat){
    prefill_epi_h128_scatter_kernel<2><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
      su.data_ptr<float>(),dout.data_ptr<float>(),rp,rsp,tok.data_ptr<int32_t>(),
      out.data_ptr<float>(),M,total,pt);
  } else if(x.scalar_type()==at::kHalf){
    prefill_epi_h128_scatter_kernel<1><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
      su.data_ptr<float>(),dout.data_ptr<float>(),rp,rsp,tok.data_ptr<int32_t>(),
      out.data_ptr<float>(),M,total,pt);
  } else {
    prefill_epi_h128_scatter_kernel<0><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
      su.data_ptr<float>(),dout.data_ptr<float>(),rp,rsp,tok.data_ptr<int32_t>(),
      out.data_ptr<float>(),M,total,pt);
  }
}
void launch_prefill_gemm_f16_f32(torch::Tensor A, torch::Tensor B, torch::Tensor D,
        int64_t M_, int64_t N_, int64_t T_, int64_t accumulate){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  float alpha=1.0f, beta=accumulate?1.0f:0.0f;
  rocblas_status stat=rocblas_gemm_ex(handle,
    rocblas_operation_none, rocblas_operation_none,
    (rocblas_int)M_, (rocblas_int)T_, (rocblas_int)N_, &alpha,
    A.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)M_,
    B.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)N_,
    &beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M_,
    D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M_,
    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_ex failed ",(int)stat);
}
void launch_prefill_moe_gemm_bf16_triple(torch::Tensor Ahi, torch::Tensor Alo,
        torch::Tensor Whi, torch::Tensor Wlo, torch::Tensor D1, torch::Tensor D2,
        torch::Tensor D3, int64_t B_, int64_t maxcnt_, int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  float alpha=1.0f, beta=0.0f;
  int B=(int)B_, mc=(int)maxcnt_, K=(int)K_, Nout=(int)Nout_;
  rocblas_stride sa=(rocblas_stride)K*Nout;
  rocblas_stride sb=(rocblas_stride)mc*K;
  rocblas_stride sd=(rocblas_stride)mc*Nout;
  auto run=[&](void* a_ptr, const void* w_ptr, void* d_ptr){
    rocblas_status stat=rocblas_gemm_strided_batched_ex(handle,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)Nout, (rocblas_int)mc, (rocblas_int)K, &alpha,
      w_ptr, rocblas_datatype_bf16_r, (rocblas_int)Nout, sa,
      a_ptr, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
      &beta, d_ptr, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      d_ptr, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_strided_batched_ex failed ",(int)stat);
  };
  run(Ahi.data_ptr(), Whi.data_ptr(), D1.data_ptr());
  run(Alo.data_ptr(), Whi.data_ptr(), D2.data_ptr());
  run(Ahi.data_ptr(), Wlo.data_ptr(), D3.data_ptr());
}
void launch_prefill_moe_gather_bf16(torch::Tensor B, torch::Tensor tok,
        torch::Tensor exp_idx, torch::Tensor sv_all, torch::Tensor out){
  int T=(int)tok.numel(), N=(int)B.size(1);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_moe_gather_bf16_kernel<<<T,256,0,st>>>(B.data_ptr<float>(),
    tok.data_ptr<int32_t>(),exp_idx.data_ptr<int32_t>(),sv_all.data_ptr<float>(),
    (uint16_t*)out.data_ptr(),T,N);
}
void launch_prefill_moe_prewht_bf16_batch(torch::Tensor x, torch::Tensor din,
        torch::Tensor sv_all, torch::Tensor exp_idx, torch::Tensor out){
  TORCH_CHECK(x.size(1)==512,"prefill_moe_prewht_bf16_batch expects N=512");
  int T=(int)x.size(0);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_moe_prewht_bf16_kernel<<<T,256,0,st>>>(x.data_ptr<float>(),
    din.data_ptr<float>(),sv_all.data_ptr<float>(),exp_idx.data_ptr<int32_t>(),
    (uint16_t*)out.data_ptr(),T);
}
void launch_prefill_moe_epi_act_bf16_batch(torch::Tensor x, torch::Tensor su_all,
        torch::Tensor dout, torch::Tensor exp_idx, torch::Tensor hmid){
  int T=(int)hmid.size(0);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_moe_epi_act_bf16_batch_kernel<<<T,256,0,st>>>(
    (const uint16_t*)x.data_ptr(),su_all.data_ptr<float>(),dout.data_ptr<float>(),
    exp_idx.data_ptr<int32_t>(),hmid.data_ptr<float>(),T);
}
void launch_prefill_moe_gather_bf16_padded_pair(torch::Tensor B, torch::Tensor sorted_tok,
        torch::Tensor counts_slab, torch::Tensor offs_slab, torch::Tensor eids,
        torch::Tensor sv_all, torch::Tensor out_hi, torch::Tensor out_lo,
        int64_t row_start, int64_t maxcnt, int64_t N){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)maxcnt,(unsigned)eids.numel());
  prefill_moe_gather_bf16_padded_pair_kernel<<<grid,256,0,st>>>(B.data_ptr<float>(),
    sorted_tok.data_ptr<int32_t>(),counts_slab.data_ptr<int32_t>(),offs_slab.data_ptr<int32_t>(),
    eids.data_ptr<int32_t>(),sv_all.data_ptr<float>(),(uint16_t*)out_hi.data_ptr(),
    (uint16_t*)out_lo.data_ptr(),(int)row_start,(int)maxcnt,(int)N);
}
void launch_prefill_moe_prewht_bf16_padded_pair(torch::Tensor x, torch::Tensor din,
        torch::Tensor sv_all, torch::Tensor counts_slab, torch::Tensor eids,
        torch::Tensor out_hi, torch::Tensor out_lo, int64_t maxcnt){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)maxcnt,(unsigned)eids.numel());
  prefill_moe_prewht_bf16_padded_pair_kernel<<<grid,256,0,st>>>(x.data_ptr<float>(),
    din.data_ptr<float>(),sv_all.data_ptr<float>(),counts_slab.data_ptr<int32_t>(),
    eids.data_ptr<int32_t>(),(uint16_t*)out_hi.data_ptr(),(uint16_t*)out_lo.data_ptr(),
    (int)maxcnt);
}
void launch_prefill_moe_epi_act_triple(torch::Tensor d1, torch::Tensor d2, torch::Tensor d3,
        torch::Tensor su_all, torch::Tensor dout, torch::Tensor eids,
        torch::Tensor hmid, int64_t maxcnt){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)maxcnt,(unsigned)eids.numel());
  prefill_moe_epi_act_triple_kernel<<<grid,256,0,st>>>(d1.data_ptr<float>(),d2.data_ptr<float>(),
    d3.data_ptr<float>(),su_all.data_ptr<float>(),dout.data_ptr<float>(),eids.data_ptr<int32_t>(),
    hmid.data_ptr<float>(),(int)maxcnt);
}
void launch_prefill_epi_h128_triple(torch::Tensor x1, torch::Tensor x2, torch::Tensor x3,
        torch::Tensor su, torch::Tensor dout, torch::Tensor row_w, torch::Tensor out,
        int64_t M_, int64_t T_){
  int M=(int)M_, T=(int)T_, total=T*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  prefill_epi_h128_triple_kernel<<<(total+7)/8,256,0,st>>>(x1.data_ptr<float>(),
    x2.data_ptr<float>(),x3.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),
    rp,out.data_ptr<float>(),M,total);
}
void launch_prefill_epi_scatter_triple(torch::Tensor x1, torch::Tensor x2, torch::Tensor x3,
        torch::Tensor su, torch::Tensor dout, torch::Tensor row_w, torch::Tensor tok,
        torch::Tensor out, int64_t M_){
  int M=(int)M_, T=(int)x1.size(0), total=T*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  prefill_epi_h128_scatter_triple_kernel<<<(total+7)/8,256,0,st>>>(x1.data_ptr<float>(),
    x2.data_ptr<float>(),x3.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),
    rp,tok.data_ptr<int32_t>(),out.data_ptr<float>(),M,total);
}
void launch_prefill_hc_rmsnorm_pair(torch::Tensor h, torch::Tensor norm_w, torch::Tensor out,
        torch::Tensor out_hi, torch::Tensor out_lo, int64_t T_, double eps_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,4);
  prefill_hc_rmsnorm_pair_kernel<<<grid,256,0,st>>>(h.data_ptr<float>(),
    norm_w.data_ptr<float>(),out.data_ptr<float>(),(uint16_t*)out_hi.data_ptr(),
    (uint16_t*)out_lo.data_ptr(),T,(float)eps_);
}
void launch_prefill_hc_wm_pair(torch::Tensor down2, torch::Tensor wm, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_hc_wm_pair_kernel<<<(unsigned)(((size_t)T*256+255)/256),256,0,st>>>(
    down2.data_ptr<float>(),wm.data_ptr<float>(),T);
}
void launch_prefill_split_bf16_pair(torch::Tensor x, torch::Tensor out_hi, torch::Tensor out_lo){
  size_t n=(size_t)x.numel();
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_split_bf16_pair_kernel<<<(unsigned)((n+255)/256),256,0,st>>>(
    x.data_ptr<float>(),(uint16_t*)out_hi.data_ptr(),(uint16_t*)out_lo.data_ptr(),n);
}
void launch_prefill_hc_mix_pair(torch::Tensor up2, torch::Tensor normed, torch::Tensor down2,
        torch::Tensor mixed, torch::Tensor inj, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  float* ip=inj.numel()?inj.data_ptr<float>():nullptr;
  dim3 grid(T,8);
  prefill_hc_mix_pair_kernel<<<grid,256,0,st>>>(up2.data_ptr<float>(),normed.data_ptr<float>(),
    down2.data_ptr<float>(),mixed.data_ptr<float>(),ip,T);
}
void launch_prefill_hc_rmsnorm_triple(torch::Tensor h, torch::Tensor norm_w,
        torch::Tensor out, torch::Tensor out_hi, torch::Tensor out_lo,
        torch::Tensor out_lo2, int64_t T_, double eps_){
  int T=(int)T_; float eps=(float)eps_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,4);
  prefill_hc_rmsnorm_triple_kernel<<<grid,256,0,st>>>(h.data_ptr<float>(),
    norm_w.data_ptr<float>(),out.data_ptr<float>(),(uint16_t*)out_hi.data_ptr(),
    (uint16_t*)out_lo.data_ptr(),(uint16_t*)out_lo2.data_ptr(),T,eps);
}
void launch_prefill_split_bf16_triple(torch::Tensor x, torch::Tensor out_hi,
        torch::Tensor out_lo, torch::Tensor out_lo2){
  size_t n=(size_t)x.numel();
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_split_bf16_triple_kernel<<<(unsigned)((n+255)/256),256,0,st>>>(
    x.data_ptr<float>(),(uint16_t*)out_hi.data_ptr(),(uint16_t*)out_lo.data_ptr(),
    (uint16_t*)out_lo2.data_ptr(),n);
}
void launch_prefill_gemm_bf16_acc_t_triple(torch::Tensor A0, torch::Tensor A1,
        torch::Tensor A2, torch::Tensor W_t, torch::Tensor D,
        int64_t T_, int64_t N_, int64_t M_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  auto run=[&](const void* a, float* beta){
    rocblas_status stat=rocblas_gemm_ex(handle,
      rocblas_operation_transpose, rocblas_operation_none,
      (rocblas_int)M_, (rocblas_int)T_, (rocblas_int)N_, &alpha,
      W_t.data_ptr(), rocblas_datatype_bf16_r, (rocblas_int)N_,
      a, rocblas_datatype_bf16_r, (rocblas_int)N_,
      beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M_,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M_,
      rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_ex acc_t_triple failed ",(int)stat);
  };
  run(A0.data_ptr(), &beta0);
  run(A1.data_ptr(), &beta1);
  run(A2.data_ptr(), &beta1);
}
void launch_prefill_moe_gather_bf16_block(torch::Tensor B, torch::Tensor sorted_tok,
        torch::Tensor counts_slab, torch::Tensor offs_slab, torch::Tensor eids,
        torch::Tensor sv_all, torch::Tensor out_block, int64_t row_start,
        int64_t mc, int64_t N){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc,(unsigned)eids.numel());
  prefill_moe_gather_bf16_block_kernel<<<grid,256,0,st>>>(B.data_ptr<float>(),
    sorted_tok.data_ptr<int32_t>(),counts_slab.data_ptr<int32_t>(),offs_slab.data_ptr<int32_t>(),
    eids.data_ptr<int32_t>(),sv_all.data_ptr<float>(),(uint16_t*)out_block.data_ptr(),
    (int)row_start,(int)mc,(int)N);
}
void launch_prefill_moe_prewht_bf16_block(torch::Tensor x, torch::Tensor din,
        torch::Tensor sv_all, torch::Tensor counts_slab, torch::Tensor eids,
        torch::Tensor out_block, int64_t mc){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc,(unsigned)eids.numel());
  prefill_moe_prewht_bf16_block_kernel<<<grid,256,0,st>>>(x.data_ptr<float>(),
    din.data_ptr<float>(),sv_all.data_ptr<float>(),counts_slab.data_ptr<int32_t>(),
    eids.data_ptr<int32_t>(),(uint16_t*)out_block.data_ptr(),(int)mc);
}
void launch_prefill_moe_gemm_bf16_block(torch::Tensor A_block, torch::Tensor W_pair,
        torch::Tensor D, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  float alpha=1.0f, beta=0.0f;
  int B=(int)B_, mc=(int)mc_, K=(int)K_, Nout=(int)Nout_;
  int N2=2*Nout, M2=2*mc;
  rocblas_stride sa=(rocblas_stride)K*N2;
  rocblas_stride sb=(rocblas_stride)M2*K;
  rocblas_stride sd=(rocblas_stride)M2*N2;
  rocblas_status stat=rocblas_gemm_strided_batched_ex(handle,
    rocblas_operation_none, rocblas_operation_none,
    (rocblas_int)N2, (rocblas_int)M2, (rocblas_int)K, &alpha,
    W_pair.data_ptr(), rocblas_datatype_bf16_r, (rocblas_int)N2, sa,
    A_block.data_ptr(), rocblas_datatype_bf16_r, (rocblas_int)K, sb,
    &beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)N2, sd,
    D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)N2, sd,
    (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_strided_batched_ex block failed ",(int)stat);
}
void launch_prefill_moe_epi_act_block(torch::Tensor D, torch::Tensor su_all,
        torch::Tensor dout, torch::Tensor eids, torch::Tensor hmid, int64_t mc){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc,(unsigned)eids.numel());
  prefill_moe_epi_act_block_kernel<<<grid,256,0,st>>>(D.data_ptr<float>(),
    su_all.data_ptr<float>(),dout.data_ptr<float>(),eids.data_ptr<int32_t>(),
    hmid.data_ptr<float>(),(int)mc);
}
void launch_prefill_epi_scatter_block(torch::Tensor D, int64_t b_, int64_t mc,
        int64_t cnt, torch::Tensor su, torch::Tensor dout, torch::Tensor row_w,
        torch::Tensor tok, torch::Tensor out, int64_t M_){
  int M=(int)M_, cnt_i=(int)cnt, total=cnt_i*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  prefill_epi_scatter_block_kernel<<<(total+7)/8,256,0,st>>>(D.data_ptr<float>(),
    (int)b_,(int)mc,cnt_i,su.data_ptr<float>(),dout.data_ptr<float>(),rp,
    tok.data_ptr<int32_t>(),out.data_ptr<float>(),M,total);
}
// exp136 low-count expert pair GEMV path: decode-style packed-weight compute for sparse
// (token, expert) assignments excluded from slab dequantization.
template<int K,int L,int LOGN>
DEV_INLINE void pair_gateup_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ xrot_rows, const int32_t* __restrict__ pair_toks,
        const int32_t* __restrict__ pair_eids, float* __restrict__ y_gu,
        const float* __restrict__ lut, float (*s_acc)[32][8], uint32_t* s_pack, int tb){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int NCG=256;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=pair_eids[ae];
  int tok=pair_toks[ae];
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* xrot=xrot_rows+(size_t)tok*2048;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp;cg<NCG;cg+=16){
    const uint32_t* pbase=prow+(size_t)cg*32*K;
    const uint32_t* p=pbase+lane*K;
    uint32_t w[K];
    if constexpr(K==5 || K==6){
      if(tb==2){
        uint32_t* sb=s_pack+(size_t)warp*192;
        #pragma unroll
        for(int m=0;m<K;m++) sb[lane+m*32]=pbase[lane+m*32];
        __syncwarp();
        #pragma unroll
        for(int j=0;j<K;j++) w[j]=sb[lane*K+j];
      } else load_lane_words<K>(p,w);
    } else load_lane_words<K>(p,w);
    uint32_t pw[K];
    if(tb==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
    } else if(lane>0) load_lane_words<K>(p-K,pw);
    else {
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=0;
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev=extract_col_seg<K>(pw,c);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|(prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=xrot[cg*8+c]*svb[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair_fl<LOGN>(Wd,lut,e0,e1);
        acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if(warp==0){
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<16;ww++) ss+=s_acc[ww][lane][i];
      a[i]=ss*sub[row0+i];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                           float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
    { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
      float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
      float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
      float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
    #pragma unroll
    for(int stage=0;stage<4;stage++){
      int xm=1<<stage;
      #pragma unroll
      for(int i=0;i<8;i++){
        float other=__shfl_xor(a[i],xm);
        float u=a[i];
        a[i]=((lane>>stage)&1)?(other-u):(u+other);
      }
    }
    float sc=0.08838834764831845f;
    float* out=y_gu+(size_t)ae*1024;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
  }
}
__global__ void __launch_bounds__(512) prefill_pair_gateup_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot_rows,
        const int32_t* __restrict__ pair_toks, const int32_t* __restrict__ pair_eids,
        const int8_t* __restrict__ rate_of, float* __restrict__ y_gu,
        const float* __restrict__ lut7, const float* __restrict__ lut10, int tb){
  __shared__ float s_acc[16][32][8];
  __shared__ uint32_t s_pack[16][192];
  int ae=blockIdx.y;
  int e=pair_eids[ae];
  int r=rate_of[e];
  if(r==0) pair_gateup_body<4,10,7>(packed,off,su,sv,dout,xrot_rows,pair_toks,pair_eids,y_gu,lut7,s_acc,&s_pack[0][0],tb);
  else if(r==1) pair_gateup_body<5,9,10>(packed,off,su,sv,dout,xrot_rows,pair_toks,pair_eids,y_gu,lut10,s_acc,&s_pack[0][0],tb);
  else pair_gateup_body<6,8,10>(packed,off,su,sv,dout,xrot_rows,pair_toks,pair_eids,y_gu,lut10,s_acc,&s_pack[0][0],tb);
}
__global__ void __launch_bounds__(512) prefill_pair_act_prep_kernel(
        const float* __restrict__ y_gu, const float* __restrict__ din512,
        const float* __restrict__ dn_sv, const int32_t* __restrict__ pair_eids,
        float* __restrict__ xr_down){
  __shared__ float s[512];
  int ae=blockIdx.x, tid=threadIdx.x;
  int e=pair_eids[ae];
  float g=y_gu[(size_t)ae*1024+tid];
  float u=y_gu[(size_t)ae*1024+512+tid];
  s[tid]=(g/(1.0f+expf(-g)))*u*din512[tid];
  __syncthreads();
  for(int step=1;step<512;step<<=1){
    if((tid&step)==0){
      float a=s[tid], b=s[tid|step];
      s[tid]=a+b; s[tid|step]=a-b;
    }
    __syncthreads();
  }
  float sc=rsqrtf(512.0f);
  xr_down[(size_t)ae*512+tid]=s[tid]*sc*dn_sv[(size_t)e*512+tid];
}
template<int K,int L,int LOGN>
DEV_INLINE void pair_down_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_down, const int32_t* __restrict__ pair_eids,
        const float* __restrict__ pair_w, float* __restrict__ y_pair,
        const float* __restrict__ lut, float (*s_acc)[32][8], uint32_t* s_pack, int tb){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int NCG=64;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=pair_eids[ae];
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* sub=su+(size_t)e*2048;
  const float* xrb=xr_down+(size_t)ae*512;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp;cg<NCG;cg+=16){
    const uint32_t* pbase=prow+(size_t)cg*32*K;
    const uint32_t* p=pbase+lane*K;
    uint32_t w[K];
    if constexpr(K==5 || K==6){
      if(tb==2){
        uint32_t* sb=s_pack+(size_t)warp*192;
        #pragma unroll
        for(int m=0;m<K;m++) sb[lane+m*32]=pbase[lane+m*32];
        __syncwarp();
        #pragma unroll
        for(int j=0;j<K;j++) w[j]=sb[lane*K+j];
      } else load_lane_words<K>(p,w);
    } else load_lane_words<K>(p,w);
    uint32_t pw[K];
    if(tb==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
    } else if(lane>0) load_lane_words<K>(p-K,pw);
    else {
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=0;
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev=extract_col_seg<K>(pw,c);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|(prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=xrb[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair_fl<LOGN>(Wd,lut,e0,e1);
        acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if(warp==0){
    float a[8];
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<16;ww++) ss+=s_acc[ww][lane][i];
      a[i]=ss*sub[row0+i];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=a[i], v=a[i+1]; a[i]=u+v; a[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=a[i], v=a[i+2]; a[i]=u+v; a[i+2]=u-v;
                           float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
    { float u=a[0],v=a[4]; a[0]=u+v; a[4]=u-v;
      float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
      float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
      float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
    #pragma unroll
    for(int stage=0;stage<4;stage++){
      int xm=1<<stage;
      #pragma unroll
      for(int i=0;i<8;i++){
        float other=__shfl_xor(a[i],xm);
        float u=a[i];
        a[i]=((lane>>stage)&1)?(other-u):(u+other);
      }
    }
    float sc=0.08838834764831845f;
    float we=pair_w[ae];
    float* out=y_pair+(size_t)ae*2048;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
  }
}
__global__ void __launch_bounds__(512) prefill_pair_down_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_down, const int32_t* __restrict__ pair_eids,
        const float* __restrict__ pair_w, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_pair, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb){
  __shared__ float s_acc[16][32][8];
  __shared__ uint32_t s_pack[16][192];
  int ae=blockIdx.y;
  int e=pair_eids[ae];
  int r=rate_of[e];
  if(r==0) pair_down_body<4,10,7>(packed,off,su,dout,xr_down,pair_eids,pair_w,y_pair,lut7,s_acc,&s_pack[0][0],tb);
  else if(r==1) pair_down_body<5,9,10>(packed,off,su,dout,xr_down,pair_eids,pair_w,y_pair,lut10,s_acc,&s_pack[0][0],tb);
  else pair_down_body<6,8,10>(packed,off,su,dout,xr_down,pair_eids,pair_w,y_pair,lut10,s_acc,&s_pack[0][0],tb);
}
__global__ void __launch_bounds__(256) prefill_pair_scatter_kernel(
        const float* __restrict__ y_pair, const int32_t* __restrict__ pair_starts,
        float* __restrict__ out_mlp, int L){
  int tok=blockIdx.x, tid=threadIdx.x;
  int p0=pair_starts[tok], p1=pair_starts[tok+1];
  if(p0>=p1) return;
  for(int i=tid;i<2048;i+=256){
    float s=out_mlp[(size_t)tok*2048+i];
    for(int p=p0;p<p1;p++) s+=y_pair[(size_t)p*2048+i];
    out_mlp[(size_t)tok*2048+i]=s;
  }
}
void launch_prefill_pair_gateup(torch::Tensor packed, torch::Tensor off,
        torch::Tensor su, torch::Tensor sv, torch::Tensor dout,
        torch::Tensor xrot_rows, torch::Tensor pair_toks, torch::Tensor pair_eids,
        torch::Tensor rate_of, torch::Tensor y_gu, torch::Tensor lut7,
        torch::Tensor lut10, int64_t tb_mode_){
  int P=(int)pair_eids.numel();
  if(P<=0) return;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(4,(unsigned)P);
  prefill_pair_gateup_kernel<<<grid,512,0,st>>>((const uint32_t*)packed.data_ptr(),
    (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),sv.data_ptr<float>(),
    dout.data_ptr<float>(),xrot_rows.data_ptr<float>(),pair_toks.data_ptr<int32_t>(),
    pair_eids.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),y_gu.data_ptr<float>(),
    lut7.data_ptr<float>(),lut10.data_ptr<float>(),(int)tb_mode_);
}
void launch_prefill_pair_act_prep(torch::Tensor y_gu, torch::Tensor din512,
        torch::Tensor dn_sv, torch::Tensor pair_eids, torch::Tensor xr_down){
  int P=(int)pair_eids.numel();
  if(P<=0) return;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_pair_act_prep_kernel<<<P,512,0,st>>>(y_gu.data_ptr<float>(),din512.data_ptr<float>(),
    dn_sv.data_ptr<float>(),pair_eids.data_ptr<int32_t>(),xr_down.data_ptr<float>());
}
void launch_prefill_pair_down(torch::Tensor packed, torch::Tensor off,
        torch::Tensor su, torch::Tensor dout, torch::Tensor xr_down,
        torch::Tensor pair_eids, torch::Tensor pair_w, torch::Tensor rate_of,
        torch::Tensor y_pair, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode_){
  int P=(int)pair_eids.numel();
  if(P<=0) return;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(8,(unsigned)P);
  prefill_pair_down_kernel<<<grid,512,0,st>>>((const uint32_t*)packed.data_ptr(),
    (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
    xr_down.data_ptr<float>(),pair_eids.data_ptr<int32_t>(),pair_w.data_ptr<float>(),
    rate_of.data_ptr<int8_t>(),y_pair.data_ptr<float>(),lut7.data_ptr<float>(),
    lut10.data_ptr<float>(),(int)tb_mode_);
}
void launch_prefill_pair_scatter(torch::Tensor y_pair, torch::Tensor pair_starts,
        torch::Tensor out_mlp, int64_t L_){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_pair_scatter_kernel<<<(unsigned)L_,256,0,st>>>(y_pair.data_ptr<float>(),
    pair_starts.data_ptr<int32_t>(),out_mlp.data_ptr<float>(),(int)L_);
}
void launch_gdn_solve_tri_pair(torch::Tensor L, torch::Tensor B1, torch::Tensor B2,
        torch::Tensor X1, torch::Tensor X2, int64_t C_, int64_t V_, int64_t nM_){
  int C=(int)C_, V=(int)V_, nM=(int)nM_;
  TORCH_CHECK(V<=128,"gdn_solve_tri_pair V<=128");
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  if(C==64 && V==128){
    gdn_solve_tri_reg64_kernel<<<nM,256,0,st>>>(L.data_ptr<float>(),
      B1.data_ptr<float>(),B2.data_ptr<float>(),X1.data_ptr<float>(),X2.data_ptr<float>(),V);
  } else {
    gdn_solve_tri_pair_kernel<<<nM,256,0,st>>>(L.data_ptr<float>(),B1.data_ptr<float>(),
      B2.data_ptr<float>(),X1.data_ptr<float>(),X2.data_ptr<float>(),C,V);
  }
}
void launch_gdn_solve_tri_pair_cum(torch::Tensor L, torch::Tensor B1, torch::Tensor kb,
        torch::Tensor cum, torch::Tensor X1, torch::Tensor X2, int64_t C_, int64_t V_,
        int64_t nM_){
  int C=(int)C_, V=(int)V_, nM=(int)nM_;
  TORCH_CHECK(C==64 && V==128,"solve_tri_pair_cum supports C64 V128");
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  gdn_solve_tri_reg64_cum_kernel<<<nM,256,0,st>>>(L.data_ptr<float>(),
    B1.data_ptr<float>(),kb.data_ptr<float>(),cum.data_ptr<float>(),
    X1.data_ptr<float>(),X2.data_ptr<float>(),V);
}
void launch_gdn_state_loop(torch::Tensor qs, torch::Tensor kcum, torch::Tensor intra,
        torch::Tensor ksv, torch::Tensor newv, torch::Tensor chunk_decay,
        torch::Tensor state, torch::Tensor out, int64_t H_, int64_t nc_, int64_t cs_,
        int64_t K_, int64_t V_, int64_t Lorig_){
  int H=(int)H_, nc=(int)nc_, cs=(int)cs_, K=(int)K_, V=(int)V_, Lorig=(int)Lorig_;
  TORCH_CHECK(H==32 && K==128 && V==128 && (cs==64 || cs==128),"gdn_state_loop unsupported shape");
  TORCH_CHECK(qs.is_contiguous() && kcum.is_contiguous() && intra.is_contiguous() &&
              ksv.is_contiguous() && newv.is_contiguous() && chunk_decay.is_contiguous(),
              "gdn_state_loop inputs must be contiguous");
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)(V/16),(unsigned)H);
  if(cs==128) { gdn_state_loop16v_kernel<128><<<grid,256,0,st>>>(qs.data_ptr<float>(),kcum.data_ptr<float>(),
    intra.data_ptr<float>(),ksv.data_ptr<float>(),newv.data_ptr<float>(),chunk_decay.data_ptr<float>(),
    state.data_ptr<float>(),out.data_ptr<float>(),H,nc,K,V,Lorig); }
  else { gdn_state_loop16v_kernel<64><<<grid,256,0,st>>>(qs.data_ptr<float>(),kcum.data_ptr<float>(),
    intra.data_ptr<float>(),ksv.data_ptr<float>(),newv.data_ptr<float>(),chunk_decay.data_ptr<float>(),
    state.data_ptr<float>(),out.data_ptr<float>(),H,nc,K,V,Lorig); }
}
void launch_prefill_moe_gemm_bf16_3term(torch::Tensor A_block, torch::Tensor W_pair,
        torch::Tensor D, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int B=(int)B_, mc=(int)mc_, K=(int)K_, Nout=(int)Nout_;
  int N2=2*Nout;
  rocblas_stride sa=(rocblas_stride)K*N2;
  rocblas_stride sb=(rocblas_stride)2*mc*K;
  rocblas_stride sd=(rocblas_stride)mc*Nout;
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  uint16_t* Ab=(uint16_t*)A_block.data_ptr();
  uint16_t* Wb=(uint16_t*)W_pair.data_ptr();
  float* Db=D.data_ptr<float>();
  auto run=[&](uint16_t* a_ptr, uint16_t* w_ptr, float* beta){
    rocblas_status stat=rocblas_gemm_strided_batched_ex(handle,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)Nout, (rocblas_int)mc, (rocblas_int)K, &alpha,
      w_ptr, rocblas_datatype_bf16_r, (rocblas_int)N2, sa,
      a_ptr, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
      beta, Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_strided_batched_ex 3term failed ",(int)stat);
  };
  run(Ab, Wb, &beta0);          // A_hi @ W_hi
  run(Ab + (size_t)mc*K, Wb, &beta1); // + A_lo @ W_hi
  run(Ab, Wb + Nout, &beta1);   // + A_hi @ W_lo
}
void launch_prefill_moe_epi_act_single(torch::Tensor D, torch::Tensor su_all,
        torch::Tensor dout, torch::Tensor eids, torch::Tensor hmid, int64_t mc){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc,(unsigned)eids.numel());
  prefill_moe_epi_act_single_kernel<<<grid,256,0,st>>>(D.data_ptr<float>(),
    su_all.data_ptr<float>(),dout.data_ptr<float>(),eids.data_ptr<int32_t>(),
    hmid.data_ptr<float>(),(int)mc);
}
void launch_prefill_epi_scatter_single(torch::Tensor D, int64_t b_, int64_t mc,
        int64_t cnt, torch::Tensor su, torch::Tensor dout, torch::Tensor row_w,
        torch::Tensor tok, torch::Tensor out, int64_t M_){
  int M=(int)M_, cnt_i=(int)cnt, total=cnt_i*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  prefill_epi_scatter_single_kernel<<<(total+7)/8,256,0,st>>>(D.data_ptr<float>(),
    (int)b_,(int)mc,cnt_i,su.data_ptr<float>(),dout.data_ptr<float>(),rp,
    tok.data_ptr<int32_t>(),out.data_ptr<float>(),M,total);
}
void launch_prefill_gemm_bf16_acc(torch::Tensor Ahi, torch::Tensor Alo,
        torch::Tensor Whi, torch::Tensor Wlo, torch::Tensor D,
        int64_t T_, int64_t N_, int64_t M_, int64_t terms_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int T=(int)T_, N=(int)N_, M=(int)M_, terms=(int)terms_;
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  auto run=[&](const void* w, const void* a, float* beta){
    rocblas_status stat=rocblas_gemm_ex(handle,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)M, (rocblas_int)T, (rocblas_int)N, &alpha,
      w, rocblas_datatype_bf16_r, (rocblas_int)M,
      a, rocblas_datatype_bf16_r, (rocblas_int)N,
      beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M,
      rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_ex acc failed ",(int)stat);
  };
  run(Whi.data_ptr(), Ahi.data_ptr(), &beta0);
  if(terms>=2) run(Whi.data_ptr(), Alo.data_ptr(), &beta1);
  if(terms>=3) run(Wlo.data_ptr(), Ahi.data_ptr(), &beta1);
  if(terms>=4) run(Wlo.data_ptr(), Alo.data_ptr(), &beta1);
}
void launch_prefill_gemm_bf16_acc_t(torch::Tensor Ahi, torch::Tensor Alo,
        torch::Tensor Whi_t, torch::Tensor Wlo_t, torch::Tensor D,
        int64_t T_, int64_t N_, int64_t M_, int64_t terms_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int T=(int)T_, N=(int)N_, M=(int)M_, terms=(int)terms_;
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  auto run=[&](const void* w, const void* a, float* beta){
    rocblas_status stat=rocblas_gemm_ex(handle,
      rocblas_operation_transpose, rocblas_operation_none,
      (rocblas_int)M, (rocblas_int)T, (rocblas_int)N, &alpha,
      w, rocblas_datatype_bf16_r, (rocblas_int)N,
      a, rocblas_datatype_bf16_r, (rocblas_int)N,
      beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M,
      rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_ex acc_t failed ",(int)stat);
  };
  run(Whi_t.data_ptr(), Ahi.data_ptr(), &beta0);
  if(terms>=2) run(Whi_t.data_ptr(), Alo.data_ptr(), &beta1);
  if(terms>=3) run(Wlo_t.data_ptr(), Ahi.data_ptr(), &beta1);
  if(terms>=4) run(Wlo_t.data_ptr(), Alo.data_ptr(), &beta1);
}
void launch_prefill_moe_gemm_bf16_strided_t(torch::Tensor A_block, torch::Tensor W_pair_t,
        torch::Tensor D, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int B=(int)B_, mc=(int)mc_, K=(int)K_, Nout=(int)Nout_;
  rocblas_stride sa=(rocblas_stride)2*Nout*K; // expert stride in [B,2,Nout,K] transposed pair
  rocblas_stride sb=(rocblas_stride)2*mc*K;  // expert stride in [B,2mc,K] block A
  rocblas_stride sd=(rocblas_stride)mc*Nout;
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  uint16_t* Ab=(uint16_t*)A_block.data_ptr();
  uint16_t* Wb=(uint16_t*)W_pair_t.data_ptr();
  float* Db=D.data_ptr<float>();
  auto run=[&](uint16_t* a_ptr, uint16_t* w_ptr, float* beta){
    rocblas_status stat=rocblas_gemm_strided_batched_ex(handle,
      rocblas_operation_transpose, rocblas_operation_none,
      (rocblas_int)Nout, (rocblas_int)mc, (rocblas_int)K, &alpha,
      w_ptr, rocblas_datatype_bf16_r, (rocblas_int)K, sa,
      a_ptr, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
      beta, Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_strided_batched_ex 3term_t failed ",(int)stat);
  };
  run(Ab, Wb, &beta0);                       // A_hi @ W_hi^T
  run(Ab + (size_t)mc*K, Wb, &beta1);       // + A_lo @ W_hi^T
  run(Ab, Wb + (size_t)Nout*K, &beta1);     // + A_hi @ W_lo^T
}
void launch_prefill_moe_gemm_bf16_grouped_t(torch::Tensor Ahi, torch::Tensor Alo,
        torch::Tensor Whi_t, torch::Tensor Wlo_t, torch::Tensor D, torch::Tensor counts_cpu,
        int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int B=(int)counts_cpu.numel();
  int K=(int)K_, Nout=(int)Nout_;
  TORCH_CHECK(B>0 && counts_cpu.device().is_cpu() && counts_cpu.scalar_type()==at::kInt,
              "counts_cpu must be nonempty CPU int32");
  const int32_t* cnt=counts_cpu.data_ptr<int32_t>();
  std::vector<int32_t> offs(B+1,0);
  for(int i=0;i<B;i++){ TORCH_CHECK(cnt[i]>0,"counts must be >0"); offs[i+1]=offs[i]+cnt[i]; }
  int R=offs[B];
  TORCH_CHECK(Ahi.numel()>=(int64_t)R*K && Alo.numel()>=(int64_t)R*K && D.numel()>=(int64_t)R*Nout,
              "grouped buffers too small for R");
  TORCH_CHECK(Whi_t.numel()>=(int64_t)B*Nout*K && Wlo_t.numel()>=(int64_t)B*Nout*K,
              "grouped transposed weights too small");
  std::vector<rocblas_operation> transa(B, rocblas_operation_transpose);
  std::vector<rocblas_operation> transb(B, rocblas_operation_none);
  std::vector<rocblas_int> marr(B), narr(B), karr(B,K), lda(B,K), ldb(B,K), ldc(B,Nout), ldd(B,Nout);
  std::vector<rocblas_int> gsize(B,1);
  for(int i=0;i<B;i++){ marr[i]=Nout; narr[i]=cnt[i]; }
  std::vector<float> alpha(B,1.0f), beta0(B,0.0f), beta1(B,1.0f);
  std::vector<uint64_t> pWhi(B), pWlo(B), pAhi(B), pAlo(B), pD(B);
  uint16_t* ap=(uint16_t*)Ahi.data_ptr();
  uint16_t* lp=(uint16_t*)Alo.data_ptr();
  uint16_t* wp=(uint16_t*)Whi_t.data_ptr();
  uint16_t* wl=(uint16_t*)Wlo_t.data_ptr();
  float* dp=D.data_ptr<float>();
  for(int i=0;i<B;i++){
    pWhi[i]=(uint64_t)(wp + (size_t)i*Nout*K);
    pWlo[i]=(uint64_t)(wl + (size_t)i*Nout*K);
    pAhi[i]=(uint64_t)(ap + (size_t)offs[i]*K);
    pAlo[i]=(uint64_t)(lp + (size_t)offs[i]*K);
    pD[i]=(uint64_t)(dp + (size_t)offs[i]*Nout);
  }
  std::vector<uint64_t> hostptrs; hostptrs.reserve((size_t)5*B);
  hostptrs.insert(hostptrs.end(),pWhi.begin(),pWhi.end());
  hostptrs.insert(hostptrs.end(),pWlo.begin(),pWlo.end());
  hostptrs.insert(hostptrs.end(),pAhi.begin(),pAhi.end());
  hostptrs.insert(hostptrs.end(),pAlo.begin(),pAlo.end());
  hostptrs.insert(hostptrs.end(),pD.begin(),pD.end());
  auto opts=torch::TensorOptions().dtype(torch::kInt64).device(Ahi.device());
  torch::Tensor devptr=torch::empty({(int64_t)5*B},opts);
  hipMemcpyAsync(devptr.data_ptr(),hostptrs.data(),hostptrs.size()*sizeof(uint64_t),
                 hipMemcpyHostToDevice,st);
  uint64_t* hp=reinterpret_cast<uint64_t*>(devptr.data_ptr<int64_t>());
  uint64_t* pWhi_d=hp; uint64_t* pWlo_d=hp+B; uint64_t* pAhi_d=hp+2*B;
  uint64_t* pAlo_d=hp+3*B; uint64_t* pD_d=hp+4*B;
  auto call=[&](uint64_t* Wd, uint64_t* Ad, std::vector<float>& beta){
    rocblas_status stat=rocblas_gemm_grouped_batched_ex(handle,
      transa.data(), transb.data(), marr.data(), narr.data(), karr.data(),
      alpha.data(), (const void* const*)Wd, rocblas_datatype_bf16_r, lda.data(),
      (const void* const*)Ad, rocblas_datatype_bf16_r, ldb.data(),
      beta.data(), (const void* const*)pD_d, rocblas_datatype_f32_r, ldc.data(),
      (void* const*)pD_d, rocblas_datatype_f32_r, ldd.data(),
      B, gsize.data(), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_grouped_batched_ex t failed ",(int)stat);
  };
  call(pWhi_d, pAhi_d, beta0);
  call(pWhi_d, pAlo_d, beta1);
  call(pWlo_d, pAhi_d, beta1);
}
void launch_gdn_conv_prep_chunk(torch::Tensor qkv, torch::Tensor ba, torch::Tensor conv_w,
        torch::Tensor conv_state, torch::Tensor Alog, torch::Tensor dtb,
        torch::Tensor qn, torch::Tensor kn, torch::Tensor vb, torch::Tensor kb,
        torch::Tensor decay, int64_t L_, int64_t TL_){
  int L=(int)L_, TL=(int)TL_;
  TORCH_CHECK(TL%64==0,"TL must be multiple of cs");
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)TL,16);
  gdn_conv_prep_chunk_kernel<<<grid,256,0,st>>>(qkv.data_ptr<float>(),ba.data_ptr<float>(),
    conv_w.data_ptr<float>(),conv_state.data_ptr<float>(),Alog.data_ptr<float>(),
    dtb.data_ptr<float>(),qn.data_ptr<float>(),kn.data_ptr<float>(),vb.data_ptr<float>(),
    kb.data_ptr<float>(),decay.data_ptr<float>(),L,TL);
}
void launch_gdn_prep_chunk(torch::Tensor conv, torch::Tensor ba, torch::Tensor Alog,
        torch::Tensor dtb, torch::Tensor qn, torch::Tensor kn, torch::Tensor vb,
        torch::Tensor kb, torch::Tensor decay, int64_t L_, int64_t TL_, int64_t cs_){
  int L=(int)L_, TL=(int)TL_, cs=(int)cs_;
  TORCH_CHECK(cs==64 || cs==128,"gdn_prep_chunk unsupported cs");
  TORCH_CHECK(TL%cs==0,"TL must be multiple of cs");
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)TL,16);
  gdn_prep_chunk_kernel<<<grid,256,0,st>>>(conv.data_ptr<float>(),ba.data_ptr<float>(),
    Alog.data_ptr<float>(),dtb.data_ptr<float>(),qn.data_ptr<float>(),kn.data_ptr<float>(),
    vb.data_ptr<float>(),kb.data_ptr<float>(),decay.data_ptr<float>(),L,TL);
}
void launch_gdn_scale_chunk(torch::Tensor qn, torch::Tensor kn, torch::Tensor kb,
        torch::Tensor cum, torch::Tensor qs, torch::Tensor ks, torch::Tensor dk,
        torch::Tensor chunk_decay, int64_t H_, int64_t nc_, int64_t cs_){
  int H=(int)H_, nc=(int)nc_, cs=(int)cs_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)H,(unsigned)nc);
  if(cs==64) { gdn_scale_chunk_kernel<64><<<grid,128,0,st>>>(qn.data_ptr<float>(),
    kn.data_ptr<float>(),kb.data_ptr<float>(),cum.data_ptr<float>(),qs.data_ptr<float>(),
    ks.data_ptr<float>(),dk.data_ptr<float>(),chunk_decay.data_ptr<float>(),nc); }
  else if(cs==128) { gdn_scale_chunk_kernel<128><<<grid,128,0,st>>>(qn.data_ptr<float>(),
    kn.data_ptr<float>(),kb.data_ptr<float>(),cum.data_ptr<float>(),qs.data_ptr<float>(),
    ks.data_ptr<float>(),dk.data_ptr<float>(),chunk_decay.data_ptr<float>(),nc); }
  else TORCH_CHECK(false,"gdn_scale_chunk unsupported cs");
}
void launch_qsa_sparse_attn(torch::Tensor qpos, torch::Tensor topg,
        torch::Tensor kcache, torch::Tensor vcache, torch::Tensor kscale,
        torch::Tensor vscale, torch::Tensor out, int64_t c0_, int64_t T_, int64_t ng_,
        int64_t kv_mode_){
  int c0=(int)c0_, T=(int)T_, ng=(int)ng_, mode=(int)kv_mode_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const void* kc=kcache.data_ptr(); const void* vc=vcache.data_ptr();
  const uint16_t* ks=(const uint16_t*)kscale.data_ptr();
  const uint16_t* vs=(const uint16_t*)vscale.data_ptr();
  const int32_t* tgp=(ng>=0)?topg.data_ptr<int32_t>():nullptr;
  if(mode==0){
    qsa_sparse_attn_kernel<0><<<T,256,0,st>>>(qpos.data_ptr<float>(),tgp,
      kc,vc,ks,vs,out.data_ptr<float>(),c0,T,ng);
  } else if(mode==1){
    qsa_sparse_attn_pair1_kernel<<<T,128,0,st>>>(qpos.data_ptr<float>(),tgp,
      kc,vc,out.data_ptr<float>(),c0,T,ng);
  } else if(mode==3){
    qsa_sparse_attn_kernel<3><<<T,256,0,st>>>(qpos.data_ptr<float>(),tgp,
      kc,vc,ks,vs,out.data_ptr<float>(),c0,T,ng);
  } else {
    TORCH_CHECK(false,"qsa_sparse_attn unsupported kv mode ",mode);
  }
}
void launch_prefill_moe_gemm_bf16_3term2s(torch::Tensor A_block, torch::Tensor W_pair,
        torch::Tensor D_stack, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int B=(int)B_, mc=(int)mc_, K=(int)K_, Nout=(int)Nout_;
  int N2=2*Nout;
  rocblas_stride sa=(rocblas_stride)K*N2;
  rocblas_stride sb=(rocblas_stride)2*mc*K;
  rocblas_stride sd=(rocblas_stride)2*mc*Nout;
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  uint16_t* Ab=(uint16_t*)A_block.data_ptr();
  uint16_t* Wb=(uint16_t*)W_pair.data_ptr();
  float* Db=D_stack.data_ptr<float>();
  // GEMM1: [A_hi; A_lo] (2mc rows) @ W_hi^T
  rocblas_status stat=rocblas_gemm_strided_batched_ex(handle,
    rocblas_operation_none, rocblas_operation_none,
    (rocblas_int)Nout, (rocblas_int)(2*mc), (rocblas_int)K, &alpha,
    Wb, rocblas_datatype_bf16_r, (rocblas_int)N2, sa,
    Ab, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
    &beta0, Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat==rocblas_status_success,"3term2s gemm1 failed ",(int)stat);
  // GEMM2: A_hi (mc rows) @ W_lo^T accumulated into top half
  stat=rocblas_gemm_strided_batched_ex(handle,
    rocblas_operation_none, rocblas_operation_none,
    (rocblas_int)Nout, (rocblas_int)mc, (rocblas_int)K, &alpha,
    Wb+(size_t)Nout, rocblas_datatype_bf16_r, (rocblas_int)N2, sa,
    Ab, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
    &beta1, Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat==rocblas_status_success,"3term2s gemm2 failed ",(int)stat);
}
void launch_prefill_moe_gemm_bf16_strided_t2s(torch::Tensor A_block, torch::Tensor W_pair_t,
        torch::Tensor D_stack, int64_t B_, int64_t mc_, int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int B=(int)B_, mc=(int)mc_, K=(int)K_, Nout=(int)Nout_;
  rocblas_stride sa=(rocblas_stride)2*Nout*K;
  rocblas_stride sb=(rocblas_stride)2*mc*K;
  rocblas_stride sd=(rocblas_stride)2*mc*Nout;
  float alpha=1.0f, beta0=0.0f, beta1=1.0f;
  uint16_t* Ab=(uint16_t*)A_block.data_ptr();
  uint16_t* Wb=(uint16_t*)W_pair_t.data_ptr();
  float* Db=D_stack.data_ptr<float>();
  rocblas_status stat=rocblas_gemm_strided_batched_ex(handle,
    rocblas_operation_transpose, rocblas_operation_none,
    (rocblas_int)Nout, (rocblas_int)(2*mc), (rocblas_int)K, &alpha,
    Wb, rocblas_datatype_bf16_r, (rocblas_int)K, sa,
    Ab, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
    &beta0, Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat==rocblas_status_success,"strided_t2s gemm1 failed ",(int)stat);
  stat=rocblas_gemm_strided_batched_ex(handle,
    rocblas_operation_transpose, rocblas_operation_none,
    (rocblas_int)Nout, (rocblas_int)mc, (rocblas_int)K, &alpha,
    Wb+(size_t)Nout*K, rocblas_datatype_bf16_r, (rocblas_int)K, sa,
    Ab, rocblas_datatype_bf16_r, (rocblas_int)K, sb,
    &beta1, Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    Db, rocblas_datatype_f32_r, (rocblas_int)Nout, sd,
    (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat==rocblas_status_success,"strided_t2s gemm2 failed ",(int)stat);
}
void launch_prefill_moe_epi_act_single_stack(torch::Tensor D, torch::Tensor su_all,
        torch::Tensor dout, torch::Tensor eids, torch::Tensor hmid, int64_t mc){
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)mc,(unsigned)eids.numel());
  prefill_moe_epi_act_single_stack_kernel<<<grid,256,0,st>>>(D.data_ptr<float>(),
    su_all.data_ptr<float>(),dout.data_ptr<float>(),eids.data_ptr<int32_t>(),
    hmid.data_ptr<float>(),(int)mc);
}
void launch_prefill_epi_scatter_single_stack(torch::Tensor D, int64_t b_, int64_t mc,
        int64_t cnt, torch::Tensor su, torch::Tensor dout, torch::Tensor row_w,
        torch::Tensor tok, torch::Tensor out, int64_t M_){
  int M=(int)M_, cnt_i=(int)cnt, total=cnt_i*(M/128);
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  const float* rp=row_w.numel()?row_w.data_ptr<float>():nullptr;
  prefill_epi_scatter_single_stack_kernel<<<(total+7)/8,256,0,st>>>(D.data_ptr<float>(),
    (int)b_,(int)mc,cnt_i,su.data_ptr<float>(),dout.data_ptr<float>(),rp,
    tok.data_ptr<int32_t>(),out.data_ptr<float>(),M,total);
}
void launch_prefill_moe_gemm_bf16_grouped(torch::Tensor Ahi, torch::Tensor Alo,
        torch::Tensor Wpair, torch::Tensor D, torch::Tensor counts_cpu,
        int64_t K_, int64_t Nout_){
  static rocblas_handle handle=nullptr;
  if(!handle){
    rocblas_status st0=rocblas_create_handle(&handle);
    TORCH_CHECK(st0==rocblas_status_success,"rocblas_create_handle failed ",(int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int B=(int)counts_cpu.numel();
  int K=(int)K_, Nout=(int)Nout_, N2=2*Nout;
  TORCH_CHECK(B>0 && counts_cpu.device().is_cpu() && counts_cpu.scalar_type()==at::kInt,
              "counts_cpu must be nonempty CPU int32");
  TORCH_CHECK(Ahi.is_contiguous() && Alo.is_contiguous() && Wpair.is_contiguous() && D.is_contiguous(),
              "grouped inputs must be contiguous");
  const int32_t* cnt=counts_cpu.data_ptr<int32_t>();
  std::vector<int32_t> offs(B+1,0);
  for(int i=0;i<B;i++){ TORCH_CHECK(cnt[i]>=0,"negative count"); offs[i+1]=offs[i]+cnt[i]; }
  int R=offs[B];
  TORCH_CHECK(Ahi.numel()>=(int64_t)R*K && Alo.numel()>=(int64_t)R*K && D.numel()>=(int64_t)R*Nout,
              "grouped buffers too small for R");
  TORCH_CHECK(Wpair.numel()>=(int64_t)B*K*N2,"grouped Wpair too small");
  // host arrays
  std::vector<rocblas_operation> trans(B, rocblas_operation_none);
  std::vector<rocblas_int> marr(B), narr(B), karr(B,K), lda(B,N2), ldb(B,K), ldc(B,Nout), ldd(B,Nout);
  std::vector<rocblas_int> gsize(B,1);
  for(int i=0;i<B;i++){ marr[i]=Nout; narr[i]=cnt[i]; }
  std::vector<float> alpha(B,1.0f), beta0(B,0.0f), beta1(B,1.0f);
  std::vector<uint64_t> pA(B), pBhi(B), pBlo(B), pBwlo(B), pD(B);
  uint16_t* ap=(uint16_t*)Ahi.data_ptr();
  uint16_t* lp=(uint16_t*)Alo.data_ptr();
  uint16_t* wp=(uint16_t*)Wpair.data_ptr();
  float* dp=D.data_ptr<float>();
  for(int i=0;i<B;i++){
    pA[i]=(uint64_t)(wp + (size_t)i*K*N2);
    pBhi[i]=(uint64_t)(ap + (size_t)offs[i]*K);
    pBlo[i]=(uint64_t)(lp + (size_t)offs[i]*K);
    pBwlo[i]=(uint64_t)(wp + (size_t)i*K*N2 + Nout);
    pD[i]=(uint64_t)(dp + (size_t)offs[i]*Nout);
  }
  std::vector<uint64_t> hostptrs;
  hostptrs.reserve((size_t)5*B);
  hostptrs.insert(hostptrs.end(),pA.begin(),pA.end());
  hostptrs.insert(hostptrs.end(),pBhi.begin(),pBhi.end());
  hostptrs.insert(hostptrs.end(),pBlo.begin(),pBlo.end());
  hostptrs.insert(hostptrs.end(),pBwlo.begin(),pBwlo.end());
  hostptrs.insert(hostptrs.end(),pD.begin(),pD.end());
  auto opts=torch::TensorOptions().dtype(torch::kInt64).device(Ahi.device());
  torch::Tensor devptr=torch::empty({(int64_t)5*B},opts);
  hipMemcpyAsync(devptr.data_ptr(),hostptrs.data(),hostptrs.size()*sizeof(uint64_t),
                 hipMemcpyHostToDevice,st);
  uint64_t* hp=reinterpret_cast<uint64_t*>(devptr.data_ptr<int64_t>());
  uint64_t* pA_d=hp; uint64_t* pBhi_d=hp+B; uint64_t* pBlo_d=hp+2*B;
  uint64_t* pBwlo_d=hp+3*B; uint64_t* pD_d=hp+4*B;
  // rocBLAS C-API pointer arrays expect void* const arrays on device (stored as 8-byte ptrs)
  auto call=[&](uint64_t* Ad, uint64_t* Bd, std::vector<float>& beta){
    rocblas_status stat=rocblas_gemm_grouped_batched_ex(handle,
      trans.data(), trans.data(), marr.data(), narr.data(), karr.data(),
      alpha.data(), (const void* const*)Ad, rocblas_datatype_bf16_r, lda.data(),
      (const void* const*)Bd, rocblas_datatype_bf16_r, ldb.data(),
      beta.data(), (const void* const*)pD_d, rocblas_datatype_f32_r, ldc.data(),
      (void* const*)pD_d, rocblas_datatype_f32_r, ldd.data(),
      B, gsize.data(), rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0);
    TORCH_CHECK(stat==rocblas_status_success,"rocblas_gemm_grouped_batched_ex failed ",(int)stat);
  };
  call(pA_d, pBhi_d, beta0);
  call(pA_d, pBlo_d, beta1);
  call(pBwlo_d, pBhi_d, beta1);
}
// exp126 Step2 fused GDN conv1d(+SiLU) and state update; gdn post norm/gate; HC kernels.
__global__ void __launch_bounds__(256) prefill_gdn_conv_kernel(
        const float* __restrict__ qkv, float* __restrict__ conv,
        const float* __restrict__ conv_w, const float* __restrict__ state,
        int T, int C){
  int ch=blockIdx.y*256+threadIdx.x;
  if(ch>=C) return;
  int r=blockIdx.x;
  const float* w=conv_w+(size_t)ch*4;
  auto ld=[&](int idx)->float{
    return (idx<0) ? state[(size_t)(idx+3)*C+ch] : qkv[(size_t)idx*C+ch];
  };
  float x0=ld(r-3), x1=ld(r-2), x2=ld(r-1), x3=ld(r);
  float acc=__fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(x0,w[0]),__fmul_rn(x1,w[1])),
                                __fmul_rn(x2,w[2])),__fmul_rn(x3,w[3]));
  float sig=1.0f/(1.0f+expf(-acc));
  conv[(size_t)r*C+ch]=__fmul_rn(acc,sig);
}
__global__ void __launch_bounds__(256) prefill_gdn_conv_state_kernel(
        const float* __restrict__ qkv, float* __restrict__ state, int T, int C){
  size_t idx=(size_t)blockIdx.x*256+threadIdx.x;
  size_t total=(size_t)3*C;
  if(idx>=total) return;
  int s=(int)(idx/C);
  int ch=(int)(idx%C);
  state[idx]=qkv[(size_t)(T-3+s)*C+ch];
}
__global__ void __launch_bounds__(128) prefill_gdn_post_kernel(
        const float* __restrict__ core, const float* __restrict__ z,
        const float* __restrict__ norm_w, float* __restrict__ out,
        int T, float eps){
  int t=blockIdx.x, h=blockIdx.y, d=threadIdx.x;
  float x=core[((size_t)t*32+h)*128+d];
  float s=x*x;
  #pragma unroll
  for(int off=16;off>0;off>>=1) s+=__shfl_xor(s,off);
  __shared__ float sh[4];
  if((d&31)==0) sh[d>>5]=s;
  __syncthreads();
  if(d==0){
    float tot=sh[0]+sh[1]+sh[2]+sh[3];
    sh[0]=rsqrtf(tot*(1.0f/128.0f)+eps);
  }
  __syncthreads();
  float rstd=sh[0];
  float gv=1.0f/(1.0f+expf(-z[(size_t)t*4096+h*128+d]));
  out[(size_t)t*4096+h*128+d]=((x*rstd)*norm_w[d])*gv;
}
__global__ void __launch_bounds__(256) prefill_gdn_post_warp_kernel(
        const float* __restrict__ core, const float* __restrict__ z,
        const float* __restrict__ norm_w, float* __restrict__ out,
        int T, float eps){
  int t=blockIdx.x;
  int h=blockIdx.y*8+(threadIdx.x>>5);
  if(h>=32) return;
  int lane=threadIdx.x&31;
  size_t base=((size_t)t*32+h)*128+lane*4;
  float4 x=*reinterpret_cast<const float4*>(core+base);
  float s=x.x*x.x+x.y*x.y+x.z*x.z+x.w*x.w;
  #pragma unroll
  for(int off=16;off>0;off>>=1) s+=__shfl_xor(s,off);
  float rstd=rsqrtf(s*(1.0f/128.0f)+eps);
  float4 zv=*reinterpret_cast<const float4*>(z+(size_t)t*4096+h*128+lane*4);
  float4 w4=*reinterpret_cast<const float4*>(norm_w+lane*4);
  float4 o;
  o.x=((x.x*rstd)*w4.x)*(1.0f/(1.0f+expf(-zv.x)));
  o.y=((x.y*rstd)*w4.y)*(1.0f/(1.0f+expf(-zv.y)));
  o.z=((x.z*rstd)*w4.z)*(1.0f/(1.0f+expf(-zv.z)));
  o.w=((x.w*rstd)*w4.w)*(1.0f/(1.0f+expf(-zv.w)));
  *reinterpret_cast<float4*>(out+base)=o;
}

__global__ void __launch_bounds__(256) prefill_hc_rmsnorm_kernel(
        const float* __restrict__ h, const float* __restrict__ norm_w,
        float* __restrict__ out, int T, float eps){
  int t=blockIdx.x, g=blockIdx.y, tid=threadIdx.x;
  const float* hr=h+(size_t)t*8192+g*2048;
  float* orow=out+(size_t)t*8192+g*2048;
  float sum=0.f;
  #pragma unroll
  for(int k=0;k<8;k++){ float v=hr[tid+k*256]; sum+=v*v; }
  #pragma unroll
  for(int off=16;off>0;off>>=1) sum+=__shfl_xor(sum,off);
  __shared__ float sh[8];
  if((tid&31)==0) sh[tid>>5]=sum;
  __syncthreads();
  if(tid==0){
    float tot=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) tot+=sh[k];
    sh[0]=rsqrtf(tot*(1.0f/2048.0f)+eps);
  }
  __syncthreads();
  float rstd=sh[0];
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid+k*256;
    orow[i]=(hr[i]*rstd)*(1.0f+norm_w[g*2048+i]);
  }
}
__global__ void __launch_bounds__(256) prefill_hc_rmsnorm_add_kernel(
        float* __restrict__ h, const float* __restrict__ norm_w,
        const float* __restrict__ add_out, const float* __restrict__ add_inj,
        float* __restrict__ out, int T, float eps){
  int t=blockIdx.x, g=blockIdx.y, tid=threadIdx.x;
  float* hr=h+(size_t)t*8192+g*2048;
  const float* ar=add_out+(size_t)t*2048;
  float ai=add_inj[(size_t)t*4+g];
  float* orow=out+(size_t)t*8192+g*2048;
  float vals[8];
  float sum=0.f;
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid+k*256;
    float v=hr[i];
    v += ar[i]*ai;
    hr[i]=v;
    vals[k]=v;
    sum+=v*v;
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1) sum+=__shfl_xor(sum,off);
  __shared__ float sh[8];
  if((tid&31)==0) sh[tid>>5]=sum;
  __syncthreads();
  if(tid==0){
    float tot=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) tot+=sh[k];
    sh[0]=rsqrtf(tot*(1.0f/2048.0f)+eps);
  }
  __syncthreads();
  float rstd=sh[0];
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid+k*256;
    orow[i]=(vals[k]*rstd)*(1.0f+norm_w[g*2048+i]);
  }
}
__global__ void __launch_bounds__(256) prefill_hc_wm_kernel(
        const float* __restrict__ down, float* __restrict__ wm, int T){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  if(i>=(size_t)T*256) return;
  int row=(int)(i>>8), j=(int)(i&255);
  float v=down[(size_t)row*260+j]*0.25f;
  wm[i]=v*(1.0f/(1.0f+expf(-v)));
}
__global__ void __launch_bounds__(256) prefill_hc_wm256_kernel(
        const float* __restrict__ down, float* __restrict__ wm, int T){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  if(i>=(size_t)T*256) return;
  float v=down[i]*0.25f;
  wm[i]=v*(1.0f/(1.0f+expf(-v)));
}
__global__ void __launch_bounds__(256) prefill_hc_mix_inj_kernel(
        const float* __restrict__ up, const float* __restrict__ normed,
        const float* __restrict__ inj4, float* __restrict__ mixed,
        float* __restrict__ inj, int T){
  int t=blockIdx.x, j=blockIdx.y*256+threadIdx.x;
  if(j>=2048) return;
  size_t u0=(size_t)t*8192+j, u1=u0+2048, u2=u0+4096, u3=u0+6144;
  float a=(1.0f/(1.0f+expf(-up[u0])))*normed[u0];
  float b=(1.0f/(1.0f+expf(-up[u1])))*normed[u1];
  float c=(1.0f/(1.0f+expf(-up[u2])))*normed[u2];
  float d=(1.0f/(1.0f+expf(-up[u3])))*normed[u3];
  mixed[(size_t)t*2048+j]=((a+b)+(c+d))*0.25f;
  if(inj && blockIdx.y==0 && threadIdx.x<4){
    int q=threadIdx.x;
    float v=inj4[(size_t)t*4+q]*0.25f;
    inj[(size_t)t*4+q]=2.0f*(1.0f/(1.0f+expf(-v)));
  }
}
__global__ void __launch_bounds__(256) prefill_hc_mix_kernel(
        const float* __restrict__ up, const float* __restrict__ normed,
        const float* __restrict__ down, float* __restrict__ mixed,
        float* __restrict__ inj, int T){
  int t=blockIdx.x, j=blockIdx.y*256+threadIdx.x;
  if(j>=2048) return;
  size_t u0=(size_t)t*8192+j, u1=u0+2048, u2=u0+4096, u3=u0+6144;
  float a=(1.0f/(1.0f+expf(-up[u0])))*normed[u0];
  float b=(1.0f/(1.0f+expf(-up[u1])))*normed[u1];
  float c=(1.0f/(1.0f+expf(-up[u2])))*normed[u2];
  float d=(1.0f/(1.0f+expf(-up[u3])))*normed[u3];
  mixed[(size_t)t*2048+j]=((a+b)+(c+d))*0.25f;
  if(inj && blockIdx.y==0 && threadIdx.x<4){
    int q=threadIdx.x;
    float v=down[(size_t)t*260+256+q]*0.25f;
    inj[(size_t)t*4+q]=2.0f*(1.0f/(1.0f+expf(-v)));
  }
}
void launch_gdn_state_loop_cum(torch::Tensor qn, torch::Tensor kcum, torch::Tensor intra,
        torch::Tensor kn, torch::Tensor newv, torch::Tensor cum,
        torch::Tensor state, torch::Tensor out, int64_t H_, int64_t nc_, int64_t cs_,
        int64_t K_, int64_t V_, int64_t Lorig_){
  int H=(int)H_, nc=(int)nc_, cs=(int)cs_, K=(int)K_, V=(int)V_, Lorig=(int)Lorig_;
  TORCH_CHECK(H==32 && K==128 && V==128 && cs==64,"state_loop_cum unsupported shape");
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid((unsigned)(V/16),(unsigned)H);
  gdn_state_loop16vc_kernel<64><<<grid,256,0,st>>>(qn.data_ptr<float>(),kcum.data_ptr<float>(),
    intra.data_ptr<float>(),kn.data_ptr<float>(),newv.data_ptr<float>(),cum.data_ptr<float>(),
    state.data_ptr<float>(),out.data_ptr<float>(),H,nc,K,V,Lorig);
}
void launch_prefill_gdn_conv(torch::Tensor qkv, torch::Tensor conv, torch::Tensor conv_w,
        torch::Tensor state, int64_t T_){
  int T=(int)T_; int C=8192;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,(C+255)/256);
  prefill_gdn_conv_kernel<<<grid,256,0,st>>>(qkv.data_ptr<float>(),conv.data_ptr<float>(),
    conv_w.data_ptr<float>(),state.data_ptr<float>(),T,C);
}
void launch_prefill_gdn_conv_state(torch::Tensor qkv, torch::Tensor state, int64_t T_){
  int T=(int)T_; int C=8192;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  size_t total=(size_t)3*C;
  prefill_gdn_conv_state_kernel<<<(unsigned)((total+255)/256),256,0,st>>>(
    qkv.data_ptr<float>(),state.data_ptr<float>(),T,C);
}
void launch_prefill_gdn_post(torch::Tensor core, torch::Tensor z, torch::Tensor norm_w,
        torch::Tensor out, int64_t T_, double eps_){
  int T=(int)T_; float eps=(float)eps_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,4);
  prefill_gdn_post_warp_kernel<<<grid,256,0,st>>>(core.data_ptr<float>(),z.data_ptr<float>(),
    norm_w.data_ptr<float>(),out.data_ptr<float>(),T,eps);
}
void launch_prefill_hc_rmsnorm(torch::Tensor h, torch::Tensor norm_w, torch::Tensor out,
        int64_t T_, double eps_){
  int T=(int)T_; float eps=(float)eps_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,4);
  prefill_hc_rmsnorm_kernel<<<grid,256,0,st>>>(h.data_ptr<float>(),norm_w.data_ptr<float>(),
    out.data_ptr<float>(),T,eps);
}
void launch_prefill_hc_rmsnorm_add(torch::Tensor h, torch::Tensor norm_w,
        torch::Tensor add_out, torch::Tensor add_inj, torch::Tensor out,
        int64_t T_, double eps_){
  int T=(int)T_; float eps=(float)eps_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T,4);
  prefill_hc_rmsnorm_add_kernel<<<grid,256,0,st>>>(h.data_ptr<float>(),
    norm_w.data_ptr<float>(),add_out.data_ptr<float>(),add_inj.data_ptr<float>(),
    out.data_ptr<float>(),T,eps);
}
void launch_prefill_hc_wm(torch::Tensor down, torch::Tensor wm, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_hc_wm_kernel<<<(unsigned)(((size_t)T*256+255)/256),256,0,st>>>(
    down.data_ptr<float>(),wm.data_ptr<float>(),T);
}
void launch_prefill_hc_wm256(torch::Tensor down, torch::Tensor wm, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_hc_wm256_kernel<<<(unsigned)((T*256+255)/256),256,0,st>>>(down.data_ptr<float>(),
    wm.data_ptr<float>(),T);
}
void launch_prefill_hc_mix_inj(torch::Tensor up, torch::Tensor normed, torch::Tensor inj4,
        torch::Tensor mixed, torch::Tensor inj, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  float* ip=inj.numel()?inj.data_ptr<float>():nullptr;
  dim3 grid(T,8);
  prefill_hc_mix_inj_kernel<<<grid,256,0,st>>>(up.data_ptr<float>(),normed.data_ptr<float>(),
    inj4.data_ptr<float>(),mixed.data_ptr<float>(),ip,T);
}
void launch_prefill_hc_mix(torch::Tensor up, torch::Tensor normed, torch::Tensor down,
        torch::Tensor mixed, torch::Tensor inj, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  float* ip=inj.numel()?inj.data_ptr<float>():nullptr;
  dim3 grid(T,8);
  prefill_hc_mix_kernel<<<grid,256,0,st>>>(up.data_ptr<float>(),normed.data_ptr<float>(),
    down.data_ptr<float>(),mixed.data_ptr<float>(),ip,T);
}


// ---------------- exp138b: persistent LDS64 direct-pair-table dense GEMV (Muse 2.0/2.5/3.0) ----------------
// 14-bit Wd codebook pair table (16384 x uint32 half2) staged once per block in 64 KiB LDS.
// Warp-per-(tile,seg) persistent schedule with contiguous segment ranges.
template<int K,int L,int MR>
__global__ void __launch_bounds__(256) dense_lds64_row_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ xrot, const float* __restrict__ svec, float* __restrict__ part,
        int M, int N, int sk, int total_work, const uint32_t* __restrict__ tab){
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  {
    const uint4* src=(const uint4*)tab;
    uint4* dst=(uint4*)s_tab;
    for(int i=tid;i<4096;i+=256) dst[i]=src[i];
  }
  __syncthreads();
  constexpr int BP=4*K; constexpr uint32_t WMASK=(1u<<(L+K))-1u; constexpr uint32_t MASKBP=(1u<<BP)-1u;
  int ncg=N>>3;
  for(int work=blockIdx.x*8+warp; work<total_work; work+=gridDim.x*8){
    int tr=work/sk, seg=work-tr*sk;
    const uint32_t* prow=packed+(size_t)tr*ncg*K*32;
    float acc[8];
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]=0.f;
    int base=ncg/sk, rem=ncg-base*sk;
    int cg0=seg*base+(seg<rem?seg:rem);
    int cg1=cg0+base+(seg<rem?1:0);
    for(int cg=cg0; cg<cg1; cg++){
      const uint32_t* p=prow+(size_t)cg*K*32+lane;
      uint32_t w[K],pw[K];
      #pragma unroll
      for(int j=0;j<K;j++) w[j]=p[j*32];
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
      #pragma unroll
      for(int c=0;c<8;c++){
        int bit=c*BP, wi=bit>>5, off=bit&31;
        uint32_t segv=w[wi]>>off;
        if(off && wi+1<K) segv|=w[wi+1]<<(32-off);
        segv&=MASKBP;
        uint32_t prev=pw[wi]>>off;
        if(off && wi+1<K) prev|=pw[wi+1]<<(32-off);
        prev&=MASKBP;
        uint32_t bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
        float xe=xrot[cg*8+c]*svec[cg*8+c];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd=(bits32>>(sl*K))&WMASK;
          uint32_t wb=s_tab[Wd];
          __half2 hv=*reinterpret_cast<const __half2*>(&wb);
          float2 f=__half22float2(hv);
          acc[sl*2+0]=fmaf(f.x,xe,acc[sl*2+0]);
          acc[sl*2+1]=fmaf(f.y,xe,acc[sl*2+1]);
        }
      }
    }
    int row0=tr*256+lane*8;
    float* po=part+(size_t)seg*M+row0;
    #pragma unroll
    for(int i=0;i<8;i++) po[i]=acc[i];
  }
}
// MR dot2 variant: xp[pair_idx*MR+t] holds half2(xrot[t,2p]*sv[2p], xrot[t,2p+1]*sv[2p+1]).
template<int K,int L,int MR>
__global__ void __launch_bounds__(256) dense_lds64_mr_kernel(const uint32_t* __restrict__ packed,
        const uint32_t* __restrict__ xp, float* __restrict__ part,
        int M, int N, int sk, int total_work, const uint32_t* __restrict__ tab){
  __shared__ __align__(16) uint32_t s_tab[16384];
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  {
    const uint4* src=(const uint4*)tab;
    uint4* dst=(uint4*)s_tab;
    for(int i=tid;i<4096;i+=256) dst[i]=src[i];
  }
  __syncthreads();
  constexpr int BP=4*K; constexpr uint32_t WMASK=(1u<<(L+K))-1u; constexpr uint32_t MASKBP=(1u<<BP)-1u;
  int ncg=N>>3;
  for(int work=blockIdx.x*8+warp; work<total_work; work+=gridDim.x*8){
    int tr=work/sk, seg=work-tr*sk;
    const uint32_t* prow=packed+(size_t)tr*ncg*K*32;
    float acc[MR][8];
    #pragma unroll
    for(int t=0;t<MR;t++) for(int i=0;i<8;i++) acc[t][i]=0.f;
    int base=ncg/sk, rem=ncg-base*sk;
    int cg0=seg*base+(seg<rem?seg:rem);
    int cg1=cg0+base+(seg<rem?1:0);
    for(int cg=cg0; cg<cg1; cg++){
      const uint32_t* p=prow+(size_t)cg*K*32+lane;
      uint32_t w[K],pw[K];
      #pragma unroll
      for(int j=0;j<K;j++) w[j]=p[j*32];
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
      uint32_t segv[8], prev[8];
      #pragma unroll
      for(int c=0;c<8;c++){
        int bit=c*BP, wi=bit>>5, off=bit&31;
        uint32_t a=w[wi]>>off;
        if(off && wi+1<K) a|=w[wi+1]<<(32-off);
        a&=MASKBP;
        uint32_t b=pw[wi]>>off;
        if(off && wi+1<K) b|=pw[wi+1]<<(32-off);
        b&=MASKBP;
        segv[c]=((uint32_t)a<<L)|((uint32_t)b>>(BP-L));
      }
      #pragma unroll
      for(int cp=0;cp<4;cp++){
        int c0=cp*2, c1=c0+1;
        uint32_t bits0=segv[c0], bits1=segv[c1];
        uint32_t xr[MR];
        const uint32_t* xpp=xp+(size_t)(cg*4+cp)*MR;
        if constexpr(MR==8){
          uint4 v0=*reinterpret_cast<const uint4*>(xpp);
          uint4 v1=*reinterpret_cast<const uint4*>(xpp+4);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
          xr[4]=v1.x; xr[5]=v1.y; xr[6]=v1.z; xr[7]=v1.w;
        } else if constexpr(MR==4){
          uint4 v0=*reinterpret_cast<const uint4*>(xpp);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
        } else {
          #pragma unroll
          for(int t=0;t<MR;t++) xr[t]=xpp[t];
        }
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd0=(bits0>>(sl*K))&WMASK;
          uint32_t Wd1=(bits1>>(sl*K))&WMASK;
          uint32_t b0=s_tab[Wd0], b1=s_tab[Wd1];
          uint32_t e_raw=(b0&0xFFFFu)|(b1<<16);
          uint32_t o_raw=(b0>>16)|(b1&0xFFFF0000u);
          __half2 eh=*reinterpret_cast<const __half2*>(&e_raw);
          __half2 oh=*reinterpret_cast<const __half2*>(&o_raw);
          #pragma unroll
          for(int t=0;t<MR;t++){
            __half2 xh=*reinterpret_cast<const __half2*>(&xr[t]);
            acc[t][sl*2+0]=amd_mixed_dot(eh,xh,acc[t][sl*2+0],false);
            acc[t][sl*2+1]=amd_mixed_dot(oh,xh,acc[t][sl*2+1],false);
          }
        }
      }
    }
    int row0=tr*256+lane*8;
    #pragma unroll
    for(int t=0;t<MR;t++){
      float* po=part+((size_t)t*sk+seg)*M+row0;
      #pragma unroll
      for(int i=0;i<8;i++) po[i]=acc[t][i];
    }
  }
}
__global__ void __launch_bounds__(256) dense_prep_xp_kernel(const float* __restrict__ xrot,
        const float* __restrict__ svec, uint32_t* __restrict__ xp, int MR, int N){
  int p=blockIdx.x*256+threadIdx.x;
  int nhalves=N>>1;
  int t=blockIdx.y;
  if(t>=MR || p>=nhalves) return;
  int c=2*p;
  float x0=xrot[(size_t)t*N+c]*svec[c];
  float x1=xrot[(size_t)t*N+c+1]*svec[c+1];
  __half2 h=__floats2half2_rn(x0,x1);
  xp[(size_t)p*MR+t]=*reinterpret_cast<uint32_t*>(&h);
}
template<int MR>
__global__ void __launch_bounds__(128) dense_lds64_epi_kernel(const float* __restrict__ part,
        const float* __restrict__ su, const float* __restrict__ dout,
        float* __restrict__ y, int M, int sk){
  __shared__ float s[4][32];
  int row0=blockIdx.x*128, tid=threadIdx.x, warp=tid>>5, lane=tid&31, row=row0+tid;
  int t=blockIdx.y;
  float v=0.f;
  if(row<M){
    const float* pt=part+(size_t)t*sk*M;
    #pragma unroll 4
    for(int sp=0;sp<sk;sp++) v+=pt[(size_t)sp*M+row];
    v*=su[row];
  }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st; float oth=__shfl_xor(v,m);
    v=((tid&m)?(oth-v):(v+oth));
  }
  s[warp][lane]=v; __syncthreads();
  float oth=s[warp^1][lane]; float u=v; v=((warp&1)?(oth-u):(u+oth)); __syncthreads();
  s[warp][lane]=v; __syncthreads();
  float oth2=s[warp^2][lane]; v=((warp&2)?(oth2-v):(v+oth2));
  if(row<M) y[(size_t)t*M+row]=v*wq_rsqrt128()*dout[row];
}
template<int K,int L,int MR>
void launch_dense_lds64_t(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
        torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
        torch::Tensor tab, int M, int N, int sk, int gridn){
  int total=(M/256)*sk;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dense_lds64_row_kernel<K,L,MR><<<gridn,256,0,st>>>((const uint32_t*)packed.data_ptr(),
      xrot.data_ptr<float>(), svec.data_ptr<float>(), part.data_ptr<float>(), M, N, sk,
      total, (const uint32_t*)tab.data_ptr());
  dim3 eg((M+127)/128, MR);
  dense_lds64_epi_kernel<MR><<<eg,128,0,st>>>(part.data_ptr<float>(), su.data_ptr<float>(),
      dout.data_ptr<float>(), y.data_ptr<float>(), M, sk);
}
void launch_dense_lds64(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
        torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor part,
        torch::Tensor tab, int64_t k_, int64_t L_, int64_t M_, int64_t N_, int64_t MR_,
        int64_t sk_, int64_t gridn){
  int M=(int)M_, N=(int)N_, sk=(int)sk_;
  TORCH_CHECK(MR_==1,"launch_dense_lds64 is MR=1; use launch_dense_lds64_mr");
  #define LDSD(KK,LL) if(k_==KK && L_==LL) return launch_dense_lds64_t<KK,LL,1>(packed,su,xrot,svec,dout,y,part,tab,M,N,sk,(int)gridn);
  LDSD(4,10) LDSD(5,9) LDSD(6,8)
  #undef LDSD
  TORCH_CHECK(false,"unsupported dense_lds64 config");
}
void launch_dense_prep_xp(torch::Tensor xrot, torch::Tensor svec, torch::Tensor xp, int64_t MR_, int64_t N_){
  int MR=(int)MR_, N=(int)N_;
  dim3 grid((N/2+255)/256, MR);
  dense_prep_xp_kernel<<<grid,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      xrot.data_ptr<float>(),svec.data_ptr<float>(),(uint32_t*)xp.data_ptr(),MR,N);
}
template<int K,int L,int MR>
void launch_dense_lds64_mr_t(torch::Tensor packed,torch::Tensor su,torch::Tensor xp,
        torch::Tensor dout,torch::Tensor y,torch::Tensor part,torch::Tensor tab,
        int M,int N,int sk,int gridn){
  int total=(M/256)*sk;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dense_lds64_mr_kernel<K,L,MR><<<gridn,256,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)xp.data_ptr(),part.data_ptr<float>(),M,N,sk,total,(const uint32_t*)tab.data_ptr());
  dim3 eg((M+127)/128, MR);
  dense_lds64_epi_kernel<MR><<<eg,128,0,st>>>(part.data_ptr<float>(),su.data_ptr<float>(),
      dout.data_ptr<float>(),y.data_ptr<float>(),M,sk);
}
void launch_dense_lds64_mr(torch::Tensor packed,torch::Tensor su,torch::Tensor xp,
        torch::Tensor dout,torch::Tensor y,torch::Tensor part,torch::Tensor tab,
        int64_t k_,int64_t L_,int64_t M_,int64_t N_,int64_t MR_,int64_t sk_,int64_t gridn){
  int M=(int)M_,N=(int)N_,sk=(int)sk_;
  #define LDSD(KK,LL,RR) if(k_==KK && L_==LL && MR_==RR) return launch_dense_lds64_mr_t<KK,LL,RR>(packed,su,xp,dout,y,part,tab,M,N,sk,(int)gridn);
  #define LDSK(KK,LL) LDSD(KK,LL,2) LDSD(KK,LL,4) LDSD(KK,LL,8)
  LDSK(4,10) LDSK(5,9) LDSK(6,8)
  #undef LDSK
  #undef LDSD
  TORCH_CHECK(false,"unsupported dense_lds64_mr config");
}


// ---------------- exp138b: original-layout hash-LUT kernels for fractional 2.25/2.75 and 4.0 bpw ----------------
template<int LOGN>
DEV_INLINE uint32_t emit_pair_raw(uint32_t W, const uint16_t* __restrict__ mag){
  uint32_t h=wq_thash(W);
  uint32_t b0=h>>24, b1=(h>>16)&255u;
  uint32_t m0,m1;
  if constexpr(LOGN==7){ m0=b0&127u; m1=b1&127u; }
  else {
    constexpr int EX=LOGN-7; constexpr uint32_t EXM=(1u<<EX)-1u;
    m0=((b0&127u)<<EX)|((h>>(16-EX))&EXM);
    m1=((b1&127u)<<EX)|((h>>(16-2*EX))&EXM);
  }
  uint32_t v0=(uint32_t)mag[m0]^((b0>>7)?0x8000u:0u);
  uint32_t v1=(uint32_t)mag[m1]^((b1>>7)?0x8000u:0u);
  return v0|(v1<<16);
}
template<int K,int L,int LOGN>
__global__ void __launch_bounds__(256) dense_lut4k_row_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ xrot, const float* __restrict__ svec, float* __restrict__ part,
        int M, int N, int sk, int total_work, const uint16_t* __restrict__ mag){
  constexpr int BP=4*K; constexpr uint64_t WMASK=(1ull<<(L+K))-1ull; constexpr uint32_t MASKBP=(BP==32)?0xFFFFFFFFu:((1u<<BP)-1u);
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int ncg=N>>3;
  for(int work=blockIdx.x*8+warp; work<total_work; work+=gridDim.x*8){
    int tr=work/sk, seg=work-tr*sk;
    const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
    float acc[8]={0,0,0,0,0,0,0,0};
    int base=ncg/sk, rem=ncg-base*sk;
    int cg0=seg*base+(seg<rem?seg:rem);
    int cg1=cg0+base+(seg<rem?1:0);
    for(int cg=cg0; cg<cg1; cg++){
      const uint32_t* p=prow+((size_t)cg*32+lane)*K;
      uint32_t w[K]; load_lane_words<K>(p,w);
      uint32_t pw[K];
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t segv=extract_col_seg<K>(w,c);
        uint32_t prev=extract_col_seg<K>(pw,c);
        uint64_t bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
        float xe=xrot[cg*8+c]*svec[cg*8+c];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd=(uint32_t)((bits64>>(sl*K))&WMASK);
          uint32_t wb=emit_pair_raw<LOGN>(Wd,mag);
          __half2 hv=*reinterpret_cast<const __half2*>(&wb);
          float2 f=__half22float2(hv);
          acc[sl*2+0]=fmaf(f.x,xe,acc[sl*2+0]);
          acc[sl*2+1]=fmaf(f.y,xe,acc[sl*2+1]);
        }
      }
    }
    int row0=tr*256+lane*8;
    float* po=part+(size_t)seg*M+row0;
    #pragma unroll
    for(int i=0;i<8;i++) po[i]=acc[i];
  }
}
template<int K,int L,int LOGN,int MR>
__global__ void __launch_bounds__(256) dense_lut4k_mr_kernel(const uint32_t* __restrict__ packed,
        const uint32_t* __restrict__ xp, float* __restrict__ part,
        int M, int N, int sk, int total_work, const uint16_t* __restrict__ mag){
  constexpr int BP=4*K; constexpr uint64_t WMASK=(1ull<<(L+K))-1ull;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int ncg=N>>3;
  for(int work=blockIdx.x*8+warp; work<total_work; work+=gridDim.x*8){
    int tr=work/sk, seg=work-tr*sk;
    const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
    float acc[MR][8];
    #pragma unroll
    for(int t=0;t<MR;t++) for(int i=0;i<8;i++) acc[t][i]=0.f;
    int base=ncg/sk, rem=ncg-base*sk;
    int cg0=seg*base+(seg<rem?seg:rem);
    int cg1=cg0+base+(seg<rem?1:0);
    for(int cg=cg0; cg<cg1; cg++){
      const uint32_t* p=prow+((size_t)cg*32+lane)*K;
      uint32_t w[K]; load_lane_words<K>(p,w);
      uint32_t pw[K];
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
      uint64_t bits[8];
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t segv=extract_col_seg<K>(w,c);
        uint32_t prev=extract_col_seg<K>(pw,c);
        bits[c]=(((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L)));
      }
      #pragma unroll
      for(int cp=0;cp<4;cp++){
        int c0=cp*2, c1=c0+1;
        uint32_t xr[MR];
        const uint32_t* xpp=xp+(size_t)(cg*4+cp)*MR;
        if constexpr(MR==16){
          #pragma unroll
          for(int q=0;q<4;q++){
            uint4 vq=*reinterpret_cast<const uint4*>(xpp+q*4);
            xr[q*4+0]=vq.x; xr[q*4+1]=vq.y; xr[q*4+2]=vq.z; xr[q*4+3]=vq.w;
          }
        } else if constexpr(MR==8){
          uint4 v0=*reinterpret_cast<const uint4*>(xpp);
          uint4 v1=*reinterpret_cast<const uint4*>(xpp+4);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
          xr[4]=v1.x; xr[5]=v1.y; xr[6]=v1.z; xr[7]=v1.w;
        } else if constexpr(MR==4){
          uint4 v0=*reinterpret_cast<const uint4*>(xpp);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
        } else {
          #pragma unroll
          for(int t=0;t<MR;t++) xr[t]=xpp[t];
        }
        uint64_t bits64_0=bits[c0], bits64_1=bits[c1];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd0=(uint32_t)(((bits64_0>>(sl*K))&WMASK));
          uint32_t Wd1=(uint32_t)(((bits64_1>>(sl*K))&WMASK));
          uint32_t r0=emit_pair_raw<LOGN>(Wd0,mag);
          uint32_t r1=emit_pair_raw<LOGN>(Wd1,mag);
          uint32_t e_raw=(r0&0xFFFFu)|(r1<<16);
          uint32_t o_raw=(r0>>16)|(r1&0xFFFF0000u);
          __half2 eh=*reinterpret_cast<const __half2*>(&e_raw);
          __half2 oh=*reinterpret_cast<const __half2*>(&o_raw);
          #pragma unroll
          for(int t=0;t<MR;t++){
            __half2 xh=*reinterpret_cast<const __half2*>(&xr[t]);
            acc[t][sl*2+0]=amd_mixed_dot(eh,xh,acc[t][sl*2+0],false);
            acc[t][sl*2+1]=amd_mixed_dot(oh,xh,acc[t][sl*2+1],false);
          }
        }
      }
    }
    int row0=tr*256+lane*8;
    #pragma unroll
    for(int t=0;t<MR;t++){
      float* po=part+((size_t)t*sk+seg)*M+row0;
      #pragma unroll
      for(int i=0;i<8;i++) po[i]=acc[t][i];
    }
  }
}
template<int K0,int K1,int L,int LOGN,int MR>
__global__ void __launch_bounds__(256) dense_frac_mr_kernel(const uint16_t* __restrict__ packed,
        const uint32_t* __restrict__ xp, float* __restrict__ part,
        int M, int N, int sk, int total_work, const uint16_t* __restrict__ mag){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int ncg=N>>3;
  for(int work=blockIdx.x*8+warp; work<total_work; work+=gridDim.x*8){
    int tr=work/sk, seg=work-tr*sk;
    const uint16_t* prow=packed+(size_t)tr*ncg*32*NW16;
    float acc[MR][8];
    #pragma unroll
    for(int t=0;t<MR;t++) for(int i=0;i<8;i++) acc[t][i]=0.f;
    int base=ncg/sk, rem=ncg-base*sk;
    int cg0=seg*base+(seg<rem?seg:rem);
    int cg1=cg0+base+(seg<rem?1:0);
    for(int cg=cg0; cg<cg1; cg++){
      const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
      uint64_t b[3], pb[3];
      load_frac_lane<NW16>(p,b);
      frac_prev_tb(b,pb,lane);
      uint32_t wbits[8];
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t seg=frac_get_seg(b,c*BP,BP);
        uint32_t pseg=frac_get_seg(pb,c*BP,BP);
        wbits[c]=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      }
      #pragma unroll
      for(int cp=0;cp<4;cp++){
        int c0=cp*2, c1=c0+1;
        uint32_t xr[MR];
        const uint32_t* xpp=xp+(size_t)(cg*4+cp)*MR;
        if constexpr(MR==8){
          uint4 v0=*reinterpret_cast<const uint4*>(xpp);
          uint4 v1=*reinterpret_cast<const uint4*>(xpp+4);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
          xr[4]=v1.x; xr[5]=v1.y; xr[6]=v1.z; xr[7]=v1.w;
        } else if constexpr(MR==4){
          uint4 v0=*reinterpret_cast<const uint4*>(xpp);
          xr[0]=v0.x; xr[1]=v0.y; xr[2]=v0.z; xr[3]=v0.w;
        } else {
          #pragma unroll
          for(int t=0;t<MR;t++) xr[t]=xpp[t];
        }
        uint32_t bits0=wbits[c0], bits1=wbits[c1];
        uint32_t wd0[4]={ (bits0>>0)&((1u<<(L+K0))-1u), (bits0>>K0)&((1u<<(L+K1))-1u),
                          (bits0>>(K0+K1))&((1u<<(L+K0))-1u), (bits0>>(2*K0+K1))&((1u<<(L+K1))-1u)};
        uint32_t wd1[4]={ (bits1>>0)&((1u<<(L+K0))-1u), (bits1>>K0)&((1u<<(L+K1))-1u),
                          (bits1>>(K0+K1))&((1u<<(L+K0))-1u), (bits1>>(2*K0+K1))&((1u<<(L+K1))-1u)};
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t r0=emit_pair_raw<LOGN>(wd0[sl],mag);
          uint32_t r1=emit_pair_raw<LOGN>(wd1[sl],mag);
          uint32_t e_raw=(r0&0xFFFFu)|(r1<<16);
          uint32_t o_raw=(r0>>16)|(r1&0xFFFF0000u);
          __half2 eh=*reinterpret_cast<const __half2*>(&e_raw);
          __half2 oh=*reinterpret_cast<const __half2*>(&o_raw);
          #pragma unroll
          for(int t=0;t<MR;t++){
            __half2 xh=*reinterpret_cast<const __half2*>(&xr[t]);
            acc[t][sl*2+0]=amd_mixed_dot(eh,xh,acc[t][sl*2+0],false);
            acc[t][sl*2+1]=amd_mixed_dot(oh,xh,acc[t][sl*2+1],false);
          }
        }
      }
    }
    int row0=tr*256+lane*8;
    #pragma unroll
    for(int t=0;t<MR;t++){
      float* po=part+((size_t)t*sk+seg)*M+row0;
      #pragma unroll
      for(int i=0;i<8;i++) po[i]=acc[t][i];
    }
  }
}
void launch_dense_lut4k(torch::Tensor packed,torch::Tensor su,torch::Tensor xrot,torch::Tensor svec,
        torch::Tensor dout,torch::Tensor y,torch::Tensor part,torch::Tensor mag,int64_t k_,int64_t L_,
        int64_t M_,int64_t N_,int64_t sk_,int64_t gridn){
  int M=(int)M_,N=(int)N_,sk=(int)sk_;
  int total=(M/256)*sk;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(k_==8 && L_==8,"lut4k int supports 4.0bpw K=8 L=8 only");
  dense_lut4k_row_kernel<8,8,10><<<gridn,256,0,st>>>((const uint32_t*)packed.data_ptr(),
      xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,sk,total,(const uint16_t*)mag.data_ptr());
  dim3 eg((M+127)/128,1);
  dense_lds64_epi_kernel<1><<<eg,128,0,st>>>(part.data_ptr<float>(),su.data_ptr<float>(),
      dout.data_ptr<float>(),y.data_ptr<float>(),M,sk);
}
template<int MR>
void launch_lut4k_mr_t(torch::Tensor packed,torch::Tensor su,torch::Tensor xp,torch::Tensor dout,
        torch::Tensor y,torch::Tensor part,torch::Tensor mag,int M,int N,int sk,int gridn){
  int total=(M/256)*sk; hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dense_lut4k_mr_kernel<8,8,10,MR><<<gridn,256,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)xp.data_ptr(),part.data_ptr<float>(),M,N,sk,total,(const uint16_t*)mag.data_ptr());
  dim3 eg((M+127)/128,MR);
  dense_lds64_epi_kernel<MR><<<eg,128,0,st>>>(part.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,sk);
}
void launch_dense_lut4k_mr(torch::Tensor packed,torch::Tensor su,torch::Tensor xp,torch::Tensor dout,
        torch::Tensor y,torch::Tensor part,torch::Tensor mag,int64_t M_,int64_t N_,int64_t MR_,
        int64_t sk_,int64_t gridn){
  int M=(int)M_,N=(int)N_,sk=(int)sk_;
  #define LW(RR) if(MR_==RR) return launch_lut4k_mr_t<RR>(packed,su,xp,dout,y,part,mag,M,N,sk,(int)gridn);
  LW(2) LW(4) LW(8) LW(16)
  #undef LW
  TORCH_CHECK(false,"unsupported lut4k_mr");
}
template<int K0,int K1,int MR>
void launch_frac_mr_t(torch::Tensor packed,torch::Tensor su,torch::Tensor xp,torch::Tensor dout,
        torch::Tensor y,torch::Tensor part,torch::Tensor mag,int M,int N,int sk,int gridn){
  int total=(M/256)*sk; hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dense_frac_mr_kernel<K0,K1,10,10,MR><<<gridn,256,0,st>>>((const uint16_t*)packed.data_ptr(),
      (const uint32_t*)xp.data_ptr(),part.data_ptr<float>(),M,N,sk,total,(const uint16_t*)mag.data_ptr());
  dim3 eg((M+127)/128,MR);
  dense_lds64_epi_kernel<MR><<<eg,128,0,st>>>(part.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,sk);
}
void launch_dense_frac_mr(torch::Tensor packed,torch::Tensor su,torch::Tensor xp,torch::Tensor dout,
        torch::Tensor y,torch::Tensor part,torch::Tensor mag,int64_t k0_,int64_t k1_,int64_t L_,
        int64_t M_,int64_t N_,int64_t MR_,int64_t sk_,int64_t gridn){
  int M=(int)M_,N=(int)N_,sk=(int)sk_;
  #define FW(A,B,RR) if(k0_==A && k1_==B && L_==10 && MR_==RR) return launch_frac_mr_t<A,B,RR>(packed,su,xp,dout,y,part,mag,M,N,sk,(int)gridn);
  FW(4,5,2) FW(4,5,4) FW(4,5,8)
  FW(5,6,2) FW(5,6,4) FW(5,6,8)
  #undef FW
  TORCH_CHECK(false,"unsupported frac_mr");
}

// ---------------- exp138b: fused prefill dequant + su/Had128/dout/sv -> FP16 W^T [N,M] ----------------
template<int K,int L,int LOGN>
__global__ void __launch_bounds__(256) dequant_prefill_direct_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ dout, const float* __restrict__ svec,
        uint16_t* __restrict__ outT, int M, int N, const uint32_t* __restrict__ tab){
  __shared__ uint32_t s_tab[16384];
  constexpr int BP=4*K; constexpr uint32_t WMASK=(1u<<(L+K))-1u; constexpr uint32_t MASKBP=(1u<<BP)-1u;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  for(int i=tid;i<16384;i+=256) s_tab[i]=tab[i];
  __syncthreads();
  int tr=blockIdx.x, ncg=N>>3, cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  const uint32_t* prow=packed+(size_t)tr*ncg*K*32;
  const uint32_t* p=prow+(size_t)cg*K*32+lane;
  uint32_t w[K],pw[K];
  #pragma unroll
  for(int j=0;j<K;j++) w[j]=p[j*32];
  #pragma unroll
  for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
  int row0=tr*256+lane*8;
  float suv[8],dov[8];
  #pragma unroll
  for(int i=0;i<8;i++){ suv[i]=su[row0+i]; dov[i]=dout[row0+i]; }
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t segv=extract_col_seg<K>(w,c);
    uint32_t prev=extract_col_seg<K>(pw,c);
    uint32_t bits=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
    float b[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd=(bits>>(sl*K))&WMASK;
      uint32_t wb=s_tab[Wd];
      __half2 hv=*reinterpret_cast<const __half2*>(&wb);
      float2 f=__half22float2(hv);
      b[sl*2+0]=f.x*suv[sl*2+0];
      b[sl*2+1]=f.y*suv[sl*2+1];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=b[i],v=b[i+1]; b[i]=u+v; b[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=b[i],v=b[i+2]; b[i]=u+v; b[i+2]=u-v;
                           float u2=b[i+1],v2=b[i+3]; b[i+1]=u2+v2; b[i+3]=u2-v2; }
    { float u=b[0],v=b[4]; b[0]=u+v; b[4]=u-v;
      float u2=b[1],v2=b[5]; b[1]=u2+v2; b[5]=u2-v2;
      float u3=b[2],v3=b[6]; b[2]=u3+v3; b[6]=u3-v3;
      float u4=b[3],v4=b[7]; b[3]=u4+v4; b[7]=u4-v4; }
    #pragma unroll
    for(int st=0;st<4;st++){
      int xm=1<<st;
      #pragma unroll
      for(int i=0;i<8;i++){
        float oth=__shfl_xor(b[i],xm);
        float u=b[i];
        b[i]=((lane>>st)&1)?(oth-u):(u+oth);
      }
    }
    float sv=svec[col0+c]*wq_rsqrt128();
    #pragma unroll
    for(int i=0;i<8;i++){
      __half h=__float2half_rn(b[i]*dov[i]*sv);
      outT[(size_t)(col0+c)*M+row0+i]=*reinterpret_cast<uint16_t*>(&h);
    }
  }
}
template<int K,int L,int LOGN>
__global__ void __launch_bounds__(256) dequant_prefill_int_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ dout, const float* __restrict__ svec,
        uint16_t* __restrict__ outT, int M, int N, const uint16_t* __restrict__ mag){
  constexpr int BP=4*K; constexpr uint64_t WMASK=(1ull<<(L+K))-1ull;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int tr=blockIdx.x, ncg=N>>3, cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  const uint32_t* p=prow+((size_t)cg*32+lane)*K;
  uint32_t w[K]; load_lane_words<K>(p,w);
  uint32_t pw[K];
  #pragma unroll
  for(int j=0;j<K;j++) pw[j]=wq_ds_prev(w[j],lane);
  int row0=tr*256+lane*8;
  float suv[8],dov[8];
  #pragma unroll
  for(int i=0;i<8;i++){ suv[i]=su[row0+i]; dov[i]=dout[row0+i]; }
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t segv=extract_col_seg<K>(w,c);
    uint32_t prev=extract_col_seg<K>(pw,c);
    uint64_t bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
    float b[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd=(uint32_t)((bits64>>(sl*K))&WMASK);
      uint32_t wb=emit_pair_raw<LOGN>(Wd,mag);
      __half2 hv=*reinterpret_cast<const __half2*>(&wb);
      float2 f=__half22float2(hv);
      b[sl*2+0]=f.x*suv[sl*2+0];
      b[sl*2+1]=f.y*suv[sl*2+1];
    }
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=b[i],v=b[i+1]; b[i]=u+v; b[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=b[i],v=b[i+2]; b[i]=u+v; b[i+2]=u-v;
                           float u2=b[i+1],v2=b[i+3]; b[i+1]=u2+v2; b[i+3]=u2-v2; }
    { float u=b[0],v=b[4]; b[0]=u+v; b[4]=u-v;
      float u2=b[1],v2=b[5]; b[1]=u2+v2; b[5]=u2-v2;
      float u3=b[2],v3=b[6]; b[2]=u3+v3; b[6]=u3-v3;
      float u4=b[3],v4=b[7]; b[3]=u4+v4; b[7]=u4-v4; }
    #pragma unroll
    for(int st=0;st<4;st++){
      int xm=1<<st;
      #pragma unroll
      for(int i=0;i<8;i++){
        float oth=__shfl_xor(b[i],xm);
        float u=b[i];
        b[i]=((lane>>st)&1)?(oth-u):(u+oth);
      }
    }
    float sv=svec[col0+c]*wq_rsqrt128();
    #pragma unroll
    for(int i=0;i<8;i++){
      __half h=__float2half_rn(b[i]*dov[i]*sv);
      outT[(size_t)(col0+c)*M+row0+i]=*reinterpret_cast<uint16_t*>(&h);
    }
  }
}
template<int K0,int K1,int L,int LOGN>
__global__ void __launch_bounds__(256) dequant_prefill_frac_kernel(const uint16_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ dout, const float* __restrict__ svec,
        uint16_t* __restrict__ outT, int M, int N, const uint16_t* __restrict__ mag){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  int tr=blockIdx.x, ncg=N>>3, cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
  const uint16_t* prow=packed+(size_t)tr*ncg*32*NW16;
  const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
  uint64_t bb[3], pb[3];
  load_frac_lane<NW16>(p,bb);
  frac_prev_tb(bb,pb,lane);
  int row0=tr*256+lane*8;
  float suv[8],dov[8];
  #pragma unroll
  for(int i=0;i<8;i++){ suv[i]=su[row0+i]; dov[i]=dout[row0+i]; }
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t seg=frac_get_seg(bb,c*BP,BP);
    uint32_t pseg=frac_get_seg(pb,c*BP,BP);
    uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
    uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
    uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
    uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
    uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
    float b[8],e0,e1;
    uint32_t wb=emit_pair_raw<LOGN>(Wd0,mag); __half2 hv=*reinterpret_cast<const __half2*>(&wb); float2 f=__half22float2(hv); b[0]=f.x*suv[0]; b[1]=f.y*suv[1];
    wb=emit_pair_raw<LOGN>(Wd1,mag); hv=*reinterpret_cast<const __half2*>(&wb); f=__half22float2(hv); b[2]=f.x*suv[2]; b[3]=f.y*suv[3];
    wb=emit_pair_raw<LOGN>(Wd2,mag); hv=*reinterpret_cast<const __half2*>(&wb); f=__half22float2(hv); b[4]=f.x*suv[4]; b[5]=f.y*suv[5];
    wb=emit_pair_raw<LOGN>(Wd3,mag); hv=*reinterpret_cast<const __half2*>(&wb); f=__half22float2(hv); b[6]=f.x*suv[6]; b[7]=f.y*suv[7];
    #pragma unroll
    for(int i=0;i<8;i+=2){ float u=b[i],v=b[i+1]; b[i]=u+v; b[i+1]=u-v; }
    #pragma unroll
    for(int i=0;i<8;i+=4){ float u=b[i],v=b[i+2]; b[i]=u+v; b[i+2]=u-v;
                           float u2=b[i+1],v2=b[i+3]; b[i+1]=u2+v2; b[i+3]=u2-v2; }
    { float u=b[0],v=b[4]; b[0]=u+v; b[4]=u-v;
      float u2=b[1],v2=b[5]; b[1]=u2+v2; b[5]=u2-v2;
      float u3=b[2],v3=b[6]; b[2]=u3+v3; b[6]=u3-v3;
      float u4=b[3],v4=b[7]; b[3]=u4+v4; b[7]=u4-v4; }
    #pragma unroll
    for(int st=0;st<4;st++){
      int xm=1<<st;
      #pragma unroll
      for(int i=0;i<8;i++){
        float oth=__shfl_xor(b[i],xm);
        float u=b[i];
        b[i]=((lane>>st)&1)?(oth-u):(u+oth);
      }
    }
    float sv=svec[col0+c]*wq_rsqrt128();
    #pragma unroll
    for(int i=0;i<8;i++){
      __half h=__float2half_rn(b[i]*dov[i]*sv);
      outT[(size_t)(col0+c)*M+row0+i]=*reinterpret_cast<uint16_t*>(&h);
    }
  }
}
void launch_dequant_prefill(torch::Tensor packed, torch::Tensor su, torch::Tensor dout,
        torch::Tensor svec, torch::Tensor outT, int64_t k_, int64_t k2_, int64_t L_, int64_t logn_,
        int64_t M_, int64_t N_, torch::Tensor mag, torch::Tensor tab){
  int M=(int)M_, N=(int)N_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M/256, ((N/8)+7)/8);
  const uint16_t* lut=(const uint16_t*)mag.data_ptr();
  if(k2_>0){
    #define DF(A,B,LL,LG) if(k_==A && k2_==B && L_==LL && logn_==LG){ dequant_prefill_frac_kernel<A,B,LL,LG><<<grid,256,0,st>>>((const uint16_t*)packed.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),svec.data_ptr<float>(),(uint16_t*)outT.data_ptr(),M,N,lut); return; }
    DF(4,5,10,10) DF(5,6,10,10)
    #undef DF
  } else if(k_==8){
    dequant_prefill_int_kernel<8,8,10><<<grid,256,0,st>>>((const uint32_t*)packed.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),svec.data_ptr<float>(),(uint16_t*)outT.data_ptr(),M,N,lut);
    return;
  } else {
    const uint32_t* tb=(const uint32_t*)tab.data_ptr();
    #define DD(KK,LL,LG) if(k_==KK && L_==LL && logn_==LG){ dequant_prefill_direct_kernel<KK,LL,LG><<<grid,256,0,st>>>((const uint32_t*)packed.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),svec.data_ptr<float>(),(uint16_t*)outT.data_ptr(),M,N,tb); return; }
    DD(4,10,7) DD(5,9,10) DD(6,8,10) DD(7,8,10)
    #undef DD
  }
  TORCH_CHECK(false,"unsupported dequant_prefill config");
}

// ---------------- exp156 layer-major prefill dequant-to-FP16 (W^T) ----------------
template<int K,int L,int LOGN,int LAYOUT,bool PAIR>
DEV_INLINE void prefill_dq_tile(const uint32_t* __restrict__ packed_e,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, uint16_t* __restrict__ outT,
        uint16_t* __restrict__ outT_lo,
        int M, int N, int tr, int cg, int lane, const uint16_t* __restrict__ mag) {
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  int ncg = N >> 3;
  uint32_t w[K];
  if constexpr(LAYOUT == 0) {
    const uint32_t* p = packed_e + ((size_t)tr * ncg + cg) * 32 * K + (size_t)lane * K;
    load_lane_words<K>(p, w);
  } else {
    const uint32_t* p = packed_e + ((size_t)tr * ncg + cg) * K * 32 + lane;
    #pragma unroll
    for(int j = 0; j < K; j++) w[j] = p[j * 32];
  }
  uint32_t pw[K];
  #pragma unroll
  for(int j = 0; j < K; j++) {
    uint32_t r = wq_ds_prev(w[j], lane);
    pw[j] = (lane == 0) ? 0u : r;
  }
  int row0 = tr * 256 + lane * 8;
  float suv[8], dov[8];
  #pragma unroll
  for(int i = 0; i < 8; i++) { suv[i] = su[row0 + i]; dov[i] = dout[row0 + i]; }
  int col0 = cg * 8;
  #pragma unroll
  for(int c = 0; c < 8; c++) {
    uint32_t segv = extract_col_seg<K>(w, c);
    uint32_t prev = extract_col_seg<K>(pw, c);
    uint64_t bits64 = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
    float b[8];
    #pragma unroll
    for(int sl = 0; sl < 4; sl++) {
      uint32_t Wd = (uint32_t)((bits64 >> (sl * K)) & (uint64_t)WMASK);
      uint32_t wb = emit_pair_raw<LOGN>(Wd, mag);
      __half2 hv = *reinterpret_cast<const __half2*>(&wb);
      float2 f = __half22float2(hv);
      b[sl * 2 + 0] = f.x * suv[sl * 2 + 0];
      b[sl * 2 + 1] = f.y * suv[sl * 2 + 1];
    }
    #pragma unroll
    for(int i = 0; i < 8; i += 2) { float u = b[i], v = b[i + 1]; b[i] = u + v; b[i + 1] = u - v; }
    #pragma unroll
    for(int i = 0; i < 8; i += 4) {
      float u = b[i], v = b[i + 2]; b[i] = u + v; b[i + 2] = u - v;
      float u2 = b[i + 1], v2 = b[i + 3]; b[i + 1] = u2 + v2; b[i + 3] = u2 - v2;
    }
    { float u = b[0], v = b[4]; b[0] = u + v; b[4] = u - v;
      float u2 = b[1], v2 = b[5]; b[1] = u2 + v2; b[5] = u2 - v2;
      float u3 = b[2], v3 = b[6]; b[2] = u3 + v3; b[6] = u3 - v3;
      float u4 = b[3], v4 = b[7]; b[3] = u4 + v4; b[7] = u4 - v4; }
    #pragma unroll
    for(int st = 0; st < 4; st++) {
      int xm = 1 << st;
      #pragma unroll
      for(int i = 0; i < 8; i++) {
        float oth = __shfl_xor(b[i], xm);
        float u = b[i];
        b[i] = ((lane >> st) & 1) ? (oth - u) : (u + oth);
      }
    }
    float svc = sv[col0 + c] * wq_rsqrt128();
    uint32_t hp[4], lp[4];
    #pragma unroll
    for(int pp = 0; pp < 4; pp++) {
      float v0 = b[pp * 2] * dov[pp * 2] * svc;
      float v1 = b[pp * 2 + 1] * dov[pp * 2 + 1] * svc;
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
    *reinterpret_cast<uint4*>(outT + (size_t)(col0 + c) * M + row0) =
        make_uint4(hp[0], hp[1], hp[2], hp[3]);
    if constexpr(PAIR) {
      *reinterpret_cast<uint4*>(outT_lo + (size_t)(col0 + c) * M + row0) =
          make_uint4(lp[0], lp[1], lp[2], lp[3]);
    }
  }
}
template<int K,int L,int LOGN,bool PAIR>
__global__ void __launch_bounds__(256) prefill_dq_dense_kernel(
        const uint32_t* __restrict__ packed, const float* __restrict__ su,
        const float* __restrict__ sv, const float* __restrict__ dout,
        uint16_t* __restrict__ outT, uint16_t* __restrict__ outT_lo,
        int M, int N, const uint16_t* __restrict__ mag) {
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tr = blockIdx.x, ncg = N >> 3, cg = blockIdx.y * 8 + warp;
  if(cg >= ncg) return;
  prefill_dq_tile<K, L, LOGN, 0, PAIR>(packed, su, sv, dout, outT, outT_lo, M, N, tr, cg, lane, mag);
}
template<int LAYOUT,bool PAIR>
__global__ void __launch_bounds__(256) prefill_dq_expert_kernel(
        const uint32_t* __restrict__ packed_base, const int64_t* __restrict__ word_offs,
        const float* __restrict__ su_all, const float* __restrict__ sv_all,
        const int64_t* __restrict__ eids, const int* __restrict__ cls,
        const float* __restrict__ dout, uint16_t* __restrict__ outT,
        uint16_t* __restrict__ outT_lo,
        int M, int N, const uint16_t* __restrict__ mag7,
        const uint16_t* __restrict__ mag10) {
  int bz = blockIdx.z;
  int e = (int)eids[bz];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tr = blockIdx.x, ncg = N >> 3, cg = blockIdx.y * 8 + warp;
  if(cg >= ncg) return;
  const uint32_t* packed_e = packed_base + (size_t)word_offs[bz];
  const float* su = su_all + (size_t)e * M;
  const float* sv = sv_all + (size_t)e * N;
  uint16_t* out = outT + (size_t)bz * N * M;
  uint16_t* out_lo = PAIR ? (outT_lo + (size_t)bz * N * M) : nullptr;
  int cl = cls[e];
  if(cl >= 4) return;
  if(cl == 0) prefill_dq_tile<4, 10, 7, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag7);
  else if(cl == 1) prefill_dq_tile<5, 9, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
  else if(cl == 2) prefill_dq_tile<6, 8, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
  else prefill_dq_tile<8, 8, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
}
template<int LAYOUT,bool PAIR>
__global__ void __launch_bounds__(256) prefill_dq_expert_high_kernel(
        const uint32_t* __restrict__ packed_base, const int64_t* __restrict__ word_offs,
        const float* __restrict__ su_all, const float* __restrict__ sv_all,
        const int64_t* __restrict__ eids, const int* __restrict__ cls,
        const float* __restrict__ dout, uint16_t* __restrict__ outT,
        uint16_t* __restrict__ outT_lo, int M, int N,
        const uint16_t* __restrict__ mag7, const uint16_t* __restrict__ mag10) {
  int bz = blockIdx.z;
  int e = (int)eids[bz];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tr = blockIdx.x, ncg = N >> 3, cg = blockIdx.y * 8 + warp;
  if(cg >= ncg) return;
  int cl = cls[e];
  if(cl < 4) return;
  const uint32_t* packed_e = packed_base + (size_t)word_offs[bz];
  const float* su = su_all + (size_t)e * M;
  const float* sv = sv_all + (size_t)e * N;
  uint16_t* out = outT + (size_t)bz * N * M;
  uint16_t* out_lo = PAIR ? (outT_lo + (size_t)bz * N * M) : nullptr;
  if(cl == 3 || cl == 11) prefill_dq_tile<8, 8, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
  else if(cl == 4) prefill_dq_tile<7, 8, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
  else if(cl == 5) prefill_dq_tile<8, 9, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
  else if(cl == 6) prefill_dq_tile<7, 8, 7, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag7);
  else if(cl == 7) prefill_dq_tile<4, 10, 10, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag10);
  else if(cl == 8) prefill_dq_tile<5, 9, 7, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag7);
  else if(cl == 9) prefill_dq_tile<6, 8, 7, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag7);
  else if(cl == 10) prefill_dq_tile<8, 9, 7, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag7);
  else if(cl == 12) prefill_dq_tile<8, 8, 7, LAYOUT, PAIR>(packed_e, su, sv, dout, out, out_lo, M, N, tr, cg, lane, mag7);
}
template<int K,int L,int LOGN>
DEV_INLINE void prefill_dq_raw_tile(const uint32_t* __restrict__ packed_e,
        uint16_t* __restrict__ outT, int M, int N, int tr, int cg, int lane,
        const uint16_t* __restrict__ mag) {
  constexpr int BP = 4 * K;
  constexpr uint32_t WMASK = (1u << (L + K)) - 1u;
  int ncg = N >> 3;
  const uint32_t* p = packed_e + ((size_t)tr * ncg + cg) * K * 32 + lane;
  uint32_t w[K], pw[K];
  #pragma unroll
  for(int j = 0; j < K; j++) w[j] = p[j * 32];
  #pragma unroll
  for(int j = 0; j < K; j++) {
    uint32_t r = wq_ds_prev(w[j], lane);
    pw[j] = (lane == 0) ? 0u : r;
  }
  int row0 = tr * 256 + lane * 8;
  int col0 = cg * 8;
  #pragma unroll
  for(int c = 0; c < 8; c++) {
    uint32_t segv = extract_col_seg<K>(w, c);
    uint32_t prev = extract_col_seg<K>(pw, c);
    uint64_t bits64 = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
    uint32_t hw[4];
    #pragma unroll
    for(int sl = 0; sl < 4; sl++) {
      uint32_t Wd = (uint32_t)((bits64 >> (sl * K)) & (uint64_t)WMASK);
      hw[sl] = emit_pair_raw<LOGN>(Wd, mag);
    }
    *reinterpret_cast<uint4*>(outT + (size_t)(col0 + c) * M + row0) =
        make_uint4(hw[0], hw[1], hw[2], hw[3]);
  }
}
template<int LAYOUT>
__global__ void __launch_bounds__(256) prefill_dq_raw_expert_kernel(
        const uint32_t* __restrict__ packed_base, const int64_t* __restrict__ word_offs,
        const int64_t* __restrict__ eids, const int* __restrict__ cls,
        uint16_t* __restrict__ outT, int M, int N,
        const uint16_t* __restrict__ mag7, const uint16_t* __restrict__ mag10) {
  int bz = blockIdx.z;
  int e = (int)eids[bz];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tr = blockIdx.x, ncg = N >> 3, cg = blockIdx.y * 8 + warp;
  if(cg >= ncg) return;
  const uint32_t* packed_e = packed_base + (size_t)word_offs[bz];
  uint16_t* out = outT + (size_t)bz * N * M;
  int cl = cls[e];
  if(cl >= 4 && cl != 3) return;
  if(cl == 0) prefill_dq_raw_tile<4, 10, 7>(packed_e, out, M, N, tr, cg, lane, mag7);
  else if(cl == 1) prefill_dq_raw_tile<5, 9, 10>(packed_e, out, M, N, tr, cg, lane, mag10);
  else if(cl == 2) prefill_dq_raw_tile<6, 8, 10>(packed_e, out, M, N, tr, cg, lane, mag10);
  else prefill_dq_raw_tile<8, 8, 10>(packed_e, out, M, N, tr, cg, lane, mag10);
}
template<int LAYOUT>
__global__ void __launch_bounds__(256) prefill_dq_raw_expert_high_kernel(
        const uint32_t* __restrict__ packed_base, const int64_t* __restrict__ word_offs,
        const int64_t* __restrict__ eids, const int* __restrict__ cls,
        uint16_t* __restrict__ outT, int M, int N,
        const uint16_t* __restrict__ mag7, const uint16_t* __restrict__ mag10) {
  int bz = blockIdx.z;
  int e = (int)eids[bz];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int tr = blockIdx.x, ncg = N >> 3, cg = blockIdx.y * 8 + warp;
  if(cg >= ncg) return;
  int cl = cls[e];
  if(cl < 4) return;
  const uint32_t* packed_e = packed_base + (size_t)word_offs[bz];
  uint16_t* out = outT + (size_t)bz * N * M;
  if(cl == 4) prefill_dq_raw_tile<7, 8, 10>(packed_e, out, M, N, tr, cg, lane, mag10);
  else if(cl == 5) prefill_dq_raw_tile<8, 9, 10>(packed_e, out, M, N, tr, cg, lane, mag10);
  else if(cl == 6) prefill_dq_raw_tile<7, 8, 7>(packed_e, out, M, N, tr, cg, lane, mag7);
  else if(cl == 7) prefill_dq_raw_tile<4, 10, 10>(packed_e, out, M, N, tr, cg, lane, mag10);
  else if(cl == 8) prefill_dq_raw_tile<5, 9, 7>(packed_e, out, M, N, tr, cg, lane, mag7);
  else if(cl == 9) prefill_dq_raw_tile<6, 8, 7>(packed_e, out, M, N, tr, cg, lane, mag7);
  else if(cl == 10) prefill_dq_raw_tile<8, 9, 7>(packed_e, out, M, N, tr, cg, lane, mag7);
  else if(cl == 12) prefill_dq_raw_tile<8, 8, 7>(packed_e, out, M, N, tr, cg, lane, mag7);
}
void launch_prefill_dequant_experts_raw(torch::Tensor packed_base, torch::Tensor word_offs,
        torch::Tensor eids, torch::Tensor cls, torch::Tensor outT,
        torch::Tensor mag7, torch::Tensor mag10, int64_t M_, int64_t N_, int64_t B_) {
  int M = (int)M_, N = (int)N_, B = (int)B_;
  dim3 grid(M / 256, ((N / 8) + 7) / 8, B);
  prefill_dq_raw_expert_kernel<1><<<grid, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      (const uint32_t*)packed_base.data_ptr(), word_offs.data_ptr<int64_t>(),
      eids.data_ptr<int64_t>(), cls.data_ptr<int>(), (uint16_t*)outT.data_ptr(),
      M, N, (const uint16_t*)mag7.data_ptr(), (const uint16_t*)mag10.data_ptr());
  prefill_dq_raw_expert_high_kernel<1><<<grid, 256, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      (const uint32_t*)packed_base.data_ptr(), word_offs.data_ptr<int64_t>(),
      eids.data_ptr<int64_t>(), cls.data_ptr<int>(), (uint16_t*)outT.data_ptr(),
      M, N, (const uint16_t*)mag7.data_ptr(), (const uint16_t*)mag10.data_ptr());
}
void launch_prefill_dequant_dense_impl(torch::Tensor packed, torch::Tensor su, torch::Tensor sv,
        torch::Tensor dout, torch::Tensor outT, torch::Tensor outT_lo, int64_t k_, int64_t L_,
        int64_t logn, int64_t M_, int64_t N_, torch::Tensor mag, bool pair) {
  int M = (int)M_, N = (int)N_;
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M / 256, ((N / 8) + 7) / 8);
  const uint16_t* mp = (const uint16_t*)mag.data_ptr();
  const uint32_t* pk = (const uint32_t*)packed.data_ptr();
  uint16_t* oh = (uint16_t*)outT.data_ptr();
  uint16_t* ol = pair ? (uint16_t*)outT_lo.data_ptr() : nullptr;
  #define PDM(KK, LL, LG) if(k_ == KK && L_ == LL && logn == LG) { \
    if(pair) { prefill_dq_dense_kernel<KK, LL, LG, true><<<grid, 256, 0, st>>>(pk, su.data_ptr<float>(), \
      sv.data_ptr<float>(), dout.data_ptr<float>(), oh, ol, M, N, mp); } \
    else { prefill_dq_dense_kernel<KK, LL, LG, false><<<grid, 256, 0, st>>>(pk, su.data_ptr<float>(), \
      sv.data_ptr<float>(), dout.data_ptr<float>(), oh, oh, M, N, mp); } return; }
  PDM(8, 8, 10) PDM(8, 8, 7) PDM(8, 9, 10) PDM(8, 9, 7) PDM(7, 8, 10) PDM(7, 8, 7)
  PDM(4, 10, 7) PDM(4, 10, 10) PDM(5, 9, 10) PDM(5, 9, 7) PDM(6, 8, 10) PDM(6, 8, 7)
  #undef PDM
  TORCH_CHECK(false, "unsupported prefill dequant dense config");
}
void launch_prefill_dequant_dense(torch::Tensor packed, torch::Tensor su, torch::Tensor sv,
        torch::Tensor dout, torch::Tensor outT, int64_t k_, int64_t L_, int64_t logn,
        int64_t M_, int64_t N_, torch::Tensor mag) {
  launch_prefill_dequant_dense_impl(packed, su, sv, dout, outT, outT, k_, L_, logn, M_, N_, mag, false);
}
void launch_prefill_dequant_dense_pair(torch::Tensor packed, torch::Tensor su, torch::Tensor sv,
        torch::Tensor dout, torch::Tensor outT, torch::Tensor outT_lo, int64_t k_, int64_t L_,
        int64_t logn, int64_t M_, int64_t N_, torch::Tensor mag) {
  launch_prefill_dequant_dense_impl(packed, su, sv, dout, outT, outT_lo, k_, L_, logn, M_, N_, mag, true);
}
void launch_prefill_dequant_experts(torch::Tensor packed_base, torch::Tensor word_offs,
        torch::Tensor su_all, torch::Tensor sv_all, torch::Tensor eids, torch::Tensor cls,
        torch::Tensor dout, torch::Tensor outT, torch::Tensor outT_lo, torch::Tensor mag7,
        torch::Tensor mag10, int64_t M_, int64_t N_, int64_t B_, bool pair) {
  int M = (int)M_, N = (int)N_, B = (int)B_;
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M / 256, ((N / 8) + 7) / 8, B);
  if(pair) { prefill_dq_expert_kernel<1, true><<<grid, 256, 0, st>>>(
      (const uint32_t*)packed_base.data_ptr(), word_offs.data_ptr<int64_t>(),
      su_all.data_ptr<float>(), sv_all.data_ptr<float>(), eids.data_ptr<int64_t>(),
      cls.data_ptr<int>(), dout.data_ptr<float>(), (uint16_t*)outT.data_ptr(),
      (uint16_t*)outT_lo.data_ptr(), M, N, (const uint16_t*)mag7.data_ptr(),
      (const uint16_t*)mag10.data_ptr());
    prefill_dq_expert_high_kernel<1, true><<<grid, 256, 0, st>>>(
      (const uint32_t*)packed_base.data_ptr(), word_offs.data_ptr<int64_t>(),
      su_all.data_ptr<float>(), sv_all.data_ptr<float>(), eids.data_ptr<int64_t>(),
      cls.data_ptr<int>(), dout.data_ptr<float>(), (uint16_t*)outT.data_ptr(),
      (uint16_t*)outT_lo.data_ptr(), M, N, (const uint16_t*)mag7.data_ptr(),
      (const uint16_t*)mag10.data_ptr()); }
  else { prefill_dq_expert_kernel<1, false><<<grid, 256, 0, st>>>(
      (const uint32_t*)packed_base.data_ptr(), word_offs.data_ptr<int64_t>(),
      su_all.data_ptr<float>(), sv_all.data_ptr<float>(), eids.data_ptr<int64_t>(),
      cls.data_ptr<int>(), dout.data_ptr<float>(), (uint16_t*)outT.data_ptr(),
      (uint16_t*)outT.data_ptr(), M, N, (const uint16_t*)mag7.data_ptr(),
      (const uint16_t*)mag10.data_ptr());
    prefill_dq_expert_high_kernel<1, false><<<grid, 256, 0, st>>>(
      (const uint32_t*)packed_base.data_ptr(), word_offs.data_ptr<int64_t>(),
      su_all.data_ptr<float>(), sv_all.data_ptr<float>(), eids.data_ptr<int64_t>(),
      cls.data_ptr<int>(), dout.data_ptr<float>(), (uint16_t*)outT.data_ptr(),
      (uint16_t*)outT.data_ptr(), M, N, (const uint16_t*)mag7.data_ptr(),
      (const uint16_t*)mag10.data_ptr()); }
}
template<int BLK, int TH>
__global__ void __launch_bounds__(TH) prefill_prewht_f16_pair_kernel(
        const float* __restrict__ x, const float* __restrict__ din,
        uint16_t* __restrict__ out_hi, uint16_t* __restrict__ out_lo, int N) {
  __shared__ float s[BLK];
  int row = blockIdx.x, base = blockIdx.y * BLK;
  int tid = threadIdx.x;
  const float* xr = x + (size_t)row * N + base;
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
  size_t o = (size_t)row * N + base;
  for(int i = tid; i < BLK; i += TH) {
    float v = s[i] * sc;
    __half h = __float2half_rn(v);
    uint16_t hb = *reinterpret_cast<uint16_t*>(&h);
    __half hl = __float2half_rn(v - __half2float(h));
    out_hi[o + i] = hb;
    out_lo[o + i] = *reinterpret_cast<uint16_t*>(&hl);
  }
}
void launch_prefill_prewht_f16_pair(torch::Tensor x, torch::Tensor din,
        torch::Tensor out_hi, torch::Tensor out_lo, int64_t blk_) {
  int T = (int)x.size(0), N = (int)x.size(1), blk = (int)blk_;
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(T, N / blk);
  if(blk == 512) prefill_prewht_f16_pair_kernel<512, 128><<<grid, 128, 0, st>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), (uint16_t*)out_hi.data_ptr(),
      (uint16_t*)out_lo.data_ptr(), N);
  else if(blk == 2048) prefill_prewht_f16_pair_kernel<2048, 256><<<grid, 256, 0, st>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), (uint16_t*)out_hi.data_ptr(),
      (uint16_t*)out_lo.data_ptr(), N);
  else if(blk == 256) prefill_prewht_f16_pair_kernel<256, 128><<<grid, 128, 0, st>>>(
      x.data_ptr<float>(), din.data_ptr<float>(), (uint16_t*)out_hi.data_ptr(),
      (uint16_t*)out_lo.data_ptr(), N);
  else TORCH_CHECK(false, "prefill_prewht_f16_pair unsupported blk");
}
void launch_prefill_gemm_f16_f32_sb2(torch::Tensor Whi, torch::Tensor Xhi, torch::Tensor Xlo,
        torch::Tensor D, int64_t M_, int64_t N_, int64_t R_, int64_t B_) {
  static rocblas_handle handle = nullptr;
  if(!handle) { rocblas_create_handle(&handle); rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host); }
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int M = (int)M_, N = (int)N_, R = (int)R_, B = (int)B_;
  float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  rocblas_stride sa = (rocblas_stride)M * N;
  rocblas_stride sb = (rocblas_stride)R * N;
  rocblas_stride sc = (rocblas_stride)R * M;
  auto run = [&](const void* a, float* beta) {
    rocblas_status stat = rocblas_gemm_strided_batched_ex(handle,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)M, (rocblas_int)R, (rocblas_int)N, &alpha,
      Whi.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)M, sa,
      a, rocblas_datatype_f16_r, (rocblas_int)N, sb,
      beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M, sc,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M, sc,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat == rocblas_status_success, "prefill sb2 failed ", (int)stat);
  };
  run(Xhi.data_ptr(), &beta0);
  run(Xlo.data_ptr(), &beta1);
}
void launch_prefill_gemm_f16_f32_sb3(torch::Tensor Whi, torch::Tensor Wlo,
        torch::Tensor Xhi, torch::Tensor Xlo, torch::Tensor D,
        int64_t M_, int64_t N_, int64_t R_, int64_t B_) {
  static rocblas_handle handle = nullptr;
  if(!handle) { rocblas_create_handle(&handle); rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host); }
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int M = (int)M_, N = (int)N_, R = (int)R_, B = (int)B_;
  float alpha = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
  rocblas_stride sa = (rocblas_stride)M * N;
  rocblas_stride sb = (rocblas_stride)R * N;
  rocblas_stride sc = (rocblas_stride)R * M;
  auto run = [&](const void* w, const void* a, float* beta) {
    rocblas_status stat = rocblas_gemm_strided_batched_ex(handle,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)M, (rocblas_int)R, (rocblas_int)N, &alpha,
      w, rocblas_datatype_f16_r, (rocblas_int)M, sa,
      a, rocblas_datatype_f16_r, (rocblas_int)N, sb,
      beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M, sc,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M, sc,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    TORCH_CHECK(stat == rocblas_status_success, "prefill sb3 failed ", (int)stat);
  };
  run(Whi.data_ptr(), Xhi.data_ptr(), &beta0);
  run(Whi.data_ptr(), Xlo.data_ptr(), &beta1);
  run(Wlo.data_ptr(), Xhi.data_ptr(), &beta1);
}
void launch_prefill_gemm_f16_f32_sb(torch::Tensor Wt, torch::Tensor X, torch::Tensor D,
        int64_t M_, int64_t N_, int64_t R_, int64_t B_) {
  static rocblas_handle handle = nullptr;
  if(!handle) {
    rocblas_status st0 = rocblas_create_handle(&handle);
    TORCH_CHECK(st0 == rocblas_status_success, "rocblas_create_handle failed ", (int)st0);
    rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host);
  }
  hipStream_t st = at::cuda::getCurrentCUDAStream().stream();
  rocblas_set_stream(handle, st);
  int M = (int)M_, N = (int)N_, R = (int)R_, B = (int)B_;
  float alpha = 1.0f, beta = 0.0f;
  rocblas_stride sa = (rocblas_stride)M * N;
  rocblas_stride sb = (rocblas_stride)R * N;
  rocblas_stride sc = (rocblas_stride)R * M;
  rocblas_status stat = rocblas_gemm_strided_batched_ex(handle,
      rocblas_operation_none, rocblas_operation_none,
      (rocblas_int)M, (rocblas_int)R, (rocblas_int)N, &alpha,
      Wt.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)M, sa,
      X.data_ptr(), rocblas_datatype_f16_r, (rocblas_int)N, sb,
      &beta, D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M, sc,
      D.data_ptr(), rocblas_datatype_f32_r, (rocblas_int)M, sc,
      (rocblas_int)B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
  TORCH_CHECK(stat == rocblas_status_success, "rocblas_gemm_strided_batched_ex f16 sb failed ", (int)stat);
}

// exp157: multi-row (MR=2/4/8) dense Col256 K=8,L=8 fused verify kernel.
// Per input row arithmetic matches dense_col256_fused_kernel bit-for-bit.
template<int SPLITK, int MR>
__global__ void __launch_bounds__(256) dense_col256_fused_mr_kernel(
        const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot,
        const float* __restrict__ svec, const float* __restrict__ dout,
        float* __restrict__ y, float* __restrict__ partials,
        int M, int N, const uint16_t* __restrict__ mag_signed,
        int* __restrict__ counters) {
  constexpr int K = 8, L = 8, W = 8;
  constexpr int CH = (MR < 4) ? MR : 4;
  __shared__ float s_acc[W][32][CH][8];
  __shared__ float s_epi[W][32];
  __shared__ int s_last;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int tr = blockIdx.x, seg = blockIdx.y;
  int ncg = N >> 3;
  const uint32_t* prow = packed + (size_t)tr * ncg * 32 * K;
  float acc[MR][8];
  #pragma unroll
  for (int m = 0; m < MR; m++)
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[m][i] = 0.f;
  for (int cg = seg * W + warp; cg < ncg; cg += W * SPLITK) {
    const uint32_t* p = prow + ((size_t)cg * 32 + lane) * K;
    uint4 v0 = *reinterpret_cast<const uint4*>(p);
    uint4 v1 = *reinterpret_cast<const uint4*>(p + 4);
    uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    uint32_t pw[8];
    if (lane > 0) {
      uint4 q0 = *reinterpret_cast<const uint4*>(p - K);
      uint4 q1 = *reinterpret_cast<const uint4*>(p - K + 4);
      pw[0]=q0.x; pw[1]=q0.y; pw[2]=q0.z; pw[3]=q0.w;
      pw[4]=q1.x; pw[5]=q1.y; pw[6]=q1.z; pw[7]=q1.w;
    } else {
      #pragma unroll
      for (int j = 0; j < 8; j++) pw[j] = 0;
    }
    #pragma unroll 4
    for (int c = 0; c < 8; c++) {
      uint32_t wc = w[c], pc = pw[c];
      uint32_t wds[4];
      wds[0] = ((wc & 0xffu) << 8) | (pc >> 24);
      wds[1] = wc & 0xffffu;
      wds[2] = (wc >> 8) & 0xffffu;
      wds[3] = wc >> 16;
      float xem[MR];
      float svc = svec[cg * 8 + c];
      #pragma unroll
      for (int m = 0; m < MR; m++) xem[m] = xrot[(size_t)m * N + cg * 8 + c] * svc;
      uint32_t idx[8];
      #pragma unroll
      for (int sl = 0; sl < 4; sl++) {
        uint32_t h = wds[sl] * 0x2C1B3C6Du;
        h ^= (h >> 16);
        idx[sl * 2 + 0] = ((h >> 21) & 0x7F8u) | ((h >> 13) & 7u);
        idx[sl * 2 + 1] = ((h >> 13) & 0x7F8u) | ((h >> 10) & 7u);
      }
      uint16_t vals[8];
      #pragma unroll
      for (int k = 0; k < 8; k++) vals[k] = __ldg(&mag_signed[idx[k]]);
      #pragma unroll
      for (int sl = 0; sl < 4; sl++) {
        uint32_t wb = (uint32_t)vals[sl * 2] | ((uint32_t)vals[sl * 2 + 1] << 16);
        __half2 hv = *reinterpret_cast<const __half2*>(&wb);
        float2 f = __half22float2(hv);
        #pragma unroll
        for (int m = 0; m < MR; m++) {
          acc[m][sl * 2 + 0] += f.x * xem[m];
          acc[m][sl * 2 + 1] += f.y * xem[m];
        }
      }
    }
  }
  int row = tr * 256 + tid;
  int rlane = tid >> 3, ri = tid & 7;
  #pragma unroll
  for (int cb = 0; cb < MR; cb += CH) {
    #pragma unroll
    for (int k = 0; k < CH; k++)
      #pragma unroll
      for (int i = 0; i < 8; i++) s_acc[warp][lane][k][i] = acc[cb + k][i];
    __syncthreads();
    int nk = (MR - cb < CH) ? (MR - cb) : CH;
    for (int k = 0; k < nk; k++) {
      float pv = 0.f;
      #pragma unroll
      for (int ww = 0; ww < W; ww++) pv += s_acc[ww][rlane][k][ri];
      partials[((size_t)(cb + k) * SPLITK + seg) * M + row] = pv;
    }
    __syncthreads();
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    int old = atomicAdd(&counters[tr], 1);
    s_last = (old == SPLITK - 1) ? 1 : 0;
  }
  __syncthreads();
  if (s_last) {
    #pragma unroll
    for (int m = 0; m < MR; m++) {
      float v = 0.f;
      #pragma unroll 4
      for (int sp = 0; sp < SPLITK; sp++) v += partials[((size_t)m * SPLITK + sp) * M + row];
      v *= su[row];
      #pragma unroll
      for (int st = 0; st < 5; st++) {
        int mm = 1 << st; float oth = __shfl_xor(v, mm);
        v = ((tid & mm) ? (oth - v) : (v + oth));
      }
      s_epi[warp][lane] = v;
      __syncthreads();
      float oth = s_epi[warp ^ 1][lane]; float u = v;
      v = ((warp & 1) ? (oth - u) : (u + oth));
      __syncthreads();
      s_epi[warp][lane] = v;
      __syncthreads();
      float oth2 = s_epi[warp ^ 2][lane];
      v = ((warp & 2) ? (oth2 - v) : (v + oth2));
      y[(size_t)m * M + row] = v * wq_rsqrt128() * dout[row];
      __syncthreads();
    }
    if (tid == 0) counters[tr] = 0;
  }
}

void launch_dense_fused_mr(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
        torch::Tensor svec, torch::Tensor dout, torch::Tensor y, torch::Tensor partials,
        torch::Tensor lut_mag, torch::Tensor counters, int64_t k_, int64_t L_, int64_t logn,
        int64_t M_, int64_t N_, int64_t splitk_, int64_t mr_) {
  int M=(int)M_, N=(int)N_, sk=(int)splitk_, mr=(int)mr_;
  TORCH_CHECK(k_ == 8 && L_ == 8 && logn == 10, "dense_fused_mr supports k8 L8 logn10 only");
  dim3 grid(M / 256, (unsigned)sk);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const uint32_t* pk = (const uint32_t*)packed.data_ptr();
  const uint16_t* lut = (const uint16_t*)lut_mag.data_ptr();
  int* ctr = (int*)counters.data_ptr();
  #define DFMR(SK_, MR_) if (sk == SK_ && mr == MR_) { \
    dense_col256_fused_mr_kernel<SK_, MR_><<<grid, 256, 0, stream>>>(pk, su.data_ptr<float>(), \
      xrot.data_ptr<float>(), svec.data_ptr<float>(), dout.data_ptr<float>(), y.data_ptr<float>(), \
      partials.data_ptr<float>(), M, N, lut, ctr); return; }
  DFMR(8,2) DFMR(8,4) DFMR(8,8) DFMR(16,2) DFMR(16,4) DFMR(16,8)
  DFMR(32,2) DFMR(32,4) DFMR(32,8) DFMR(64,2) DFMR(64,4) DFMR(64,8)
  #undef DFMR
  TORCH_CHECK(false, "dense_fused_mr unsupported splitk/MR");
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_dense_multi",&launch_dense_multi,"multi-BPW Col256-Par dense GEMV");
  m.def("launch_dense_lds64",&launch_dense_lds64,"exp138b LDS64 direct-pair dense GEMV MR=1");
  m.def("launch_dense_prep_xp",&launch_dense_prep_xp,"exp138b prep half2 xrot*sv for MR dot2");
  m.def("launch_dense_lds64_mr",&launch_dense_lds64_mr,"exp138b LDS64 direct-pair dense GEMV MR dot2");
  m.def("launch_dense_lut4k",&launch_dense_lut4k,"exp138b hash-LUT 4.0bpw dense GEMV MR=1");
  m.def("launch_dense_lut4k_mr",&launch_dense_lut4k_mr,"exp138b hash-LUT 4.0bpw dense GEMV MR dot2");
  m.def("launch_dense_frac_mr",&launch_dense_frac_mr,"exp138b hash-LUT fractional dense GEMV MR dot2");
  m.def("launch_dequant_prefill",&launch_dequant_prefill,"exp138b fused prefill dequant/WHT to FP16 W^T");
  m.def("launch_dense_multi_tb",&launch_dense_multi_tb,"exp124 dense GEMV with TB/frac");
  m.def("launch_dense_lds64_dual",&launch_dense_lds64_dual,"exp142 dual LDS64 direct GEMV");
  m.def("launch_dense_lds64_epi_dual",&launch_dense_lds64_epi_dual,"exp142 dual LDS64 epilogue");
  m.def("launch_moe_layer_tb",&launch_moe_layer_tb,"exp124 fused MoE with TB/frac");
  m.def("launch_dense_epilogue",&launch_dense_epilogue,"dense Col256 epilogue");
  m.def("launch_dense_fused",&launch_dense_fused,"dense Col256 fused epilogue");
  m.def("launch_dense_fused_mr",&launch_dense_fused_mr,"exp157 batched MR dense Col256 fused verify");
  m.def("launch_moe_layer",&launch_moe_layer,"fused Top-8 MoE Col256 layer");
  m.def("dequant_col256_bf16",&launch_dequant_col256_bf16,"exp129 exact Col256 dequant to U^T BF16 (int/frac)",
        py::arg("packed"),py::arg("outT"),py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),
        py::arg("logn"),py::arg("lut_mag"),py::arg("packed_off"),py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("dequant_col256_fp16",&launch_dequant_col256_fp16,"exp129 exact Col256 dequant to U^T FP16 (int/frac)",
        py::arg("packed"),py::arg("outT"),py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),
        py::arg("logn"),py::arg("lut_mag"),py::arg("packed_off"),py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("dequant_col256_bf16_batch",&launch_dequant_col256_bf16_batch,"exp136 device-list batched Col256 dequant to BF16 (int/frac)",
        py::arg("packed"),py::arg("outT"),py::arg("expert_ids"),py::arg("packed_offs"),
        py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),py::arg("logn"),py::arg("lut_mag"),
        py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("dequant_col256_bf16_pair",&launch_dequant_col256_bf16_pair,"exp136 high-precision BF16 hi+lo pair dequant (single)",
        py::arg("packed"),py::arg("out_hi"),py::arg("out_lo"),py::arg("M"),py::arg("N"),
        py::arg("k"),py::arg("L"),py::arg("logn"),py::arg("lut_mag"),py::arg("packed_off"),
        py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("dequant_col256_bf16_pair_batch",&launch_dequant_col256_bf16_pair_batch,"exp136 high-precision BF16 hi+lo pair batch dequant",
        py::arg("packed"),py::arg("out_hi"),py::arg("out_lo"),py::arg("expert_ids"),py::arg("packed_offs"),
        py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),py::arg("logn"),py::arg("lut_mag"),
        py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("prefill_prewht",&launch_prefill_prewht,"exp126 batched block pre-WHT");
  m.def("prefill_prewht_f16_pair",&launch_prefill_prewht_f16_pair,"prefill block prewht to fp16 hi/lo pair");
  m.def("prefill_dequant_dense",&launch_prefill_dequant_dense,"prefill fused Col256 dequant to FP16 W^T (single dense)");
  m.def("prefill_dequant_dense_pair",&launch_prefill_dequant_dense_pair,"prefill fused Col256 dequant to FP16 hi/lo pair W^T");
  m.def("prefill_dequant_experts",&launch_prefill_dequant_experts,"prefill batched expert Col256 dequant to FP16 hi/lo W^T",py::arg("packed_base"),py::arg("word_offs"),py::arg("su_all"),py::arg("sv_all"),py::arg("eids"),py::arg("cls"),py::arg("dout"),py::arg("outT"),py::arg("outT_lo"),py::arg("mag7"),py::arg("mag10"),py::arg("M"),py::arg("N"),py::arg("B"),py::arg("pair"));
  m.def("prefill_dequant_experts_raw",&launch_prefill_dequant_experts_raw,"prefill batched expert raw codebook FP16 W^T");
  m.def("prefill_gemm_f16_f32_sb",&launch_prefill_gemm_f16_f32_sb,"prefill strided-batched f16 GEMM with f32 out");
  m.def("prefill_gemm_f16_f32_sb2",&launch_prefill_gemm_f16_f32_sb2,"prefill 2-term strided-batched f16 GEMM f32 out");
  m.def("prefill_gemm_f16_f32_sb3",&launch_prefill_gemm_f16_f32_sb3,"prefill 3-term strided-batched f16 GEMM f32 out");
  m.def("prefill_epi_h128",&launch_prefill_epi_h128,"exp126 batched H128 epilogue");
  m.def("prefill_prewht_fp16_scaled",&launch_prefill_prewht_fp16_scaled,"exp126 scaled fp16 prewht");
  m.def("prefill_gather_scale_fp16_scaled",&launch_prefill_gather_scale_fp16_scaled,"exp126 scaled fp16 gather");
  m.def("prefill_gather_scale",&launch_prefill_gather_scale,"exp126 MoE gather+scale bf16");
  m.def("prefill_inject_add",&launch_prefill_inject_add,"exp126 HC in-place injection add");
  m.def("prefill_moe_epi_act",&launch_prefill_moe_epi_act,"exp126 fused MoE gate/up epi + SiLU*up");
  m.def("prefill_epi_scatter",&launch_prefill_epi_scatter,"exp126 H128 epilogue scatter-add");
  m.def("prefill_gemm_f16_f32",&launch_prefill_gemm_f16_f32,"rocBLAS f16 GEMM with f32 accumulation/output");
  m.def("prefill_gdn_conv",&launch_prefill_gdn_conv,"exp126 fused GDN conv1d+SiLU");
  m.def("prefill_gdn_conv_state",&launch_prefill_gdn_conv_state,"exp126 GDN conv state update T>=3");
  m.def("prefill_gdn_post",&launch_prefill_gdn_post,"exp126 fused GDN RMSNorm+gate");
  m.def("prefill_hc_rmsnorm",&launch_prefill_hc_rmsnorm,"exp126 grouped HC RMSNorm");
  m.def("prefill_hc_rmsnorm_add",&launch_prefill_hc_rmsnorm_add,"exp136 fused HC inject-add + RMSNorm");
  m.def("prefill_hc_wm",&launch_prefill_hc_wm,"exp126 HC silu(down[:,:256]*0.25)");
  m.def("prefill_hc_mix",&launch_prefill_hc_mix,"exp126 HC mixed mean + inj");
  m.def("prefill_hc_wm256",&launch_prefill_hc_wm256,"exp136 HC wm for 256-col down");
  m.def("prefill_hc_mix_inj",&launch_prefill_hc_mix_inj,"exp136 HC mix with separate inject logits");
  m.def("prefill_moe_gather_bf16",&launch_prefill_moe_gather_bf16,"exp136 batched MoE BF16 gather+sv");
  m.def("prefill_moe_prewht_bf16_batch",&launch_prefill_moe_prewht_bf16_batch,"exp136 batched MoE BF16 down prewht");
  m.def("prefill_moe_epi_act_bf16_batch",&launch_prefill_moe_epi_act_bf16_batch,"exp136 batched MoE BF16 gate/up epilogue");
  m.def("prefill_prewht_bf16_pair",&launch_prefill_prewht_bf16_pair,"exp136 BF16 hi+lo pair pre-WHT");
  m.def("prefill_moe_gather_bf16_padded_pair",&launch_prefill_moe_gather_bf16_padded_pair,"exp136 padded MoE BF16 pair gather");
  m.def("prefill_moe_prewht_bf16_padded_pair",&launch_prefill_moe_prewht_bf16_padded_pair,"exp136 padded MoE BF16 pair down prewht");
  m.def("prefill_moe_epi_act_triple",&launch_prefill_moe_epi_act_triple,"exp136 triple GEMM MoE gate/up epilogue");
  m.def("prefill_moe_gemm_bf16_triple",&launch_prefill_moe_gemm_bf16_triple,"exp136 strided-batched triple BF16 GEMM (f32 output)");
  m.def("prefill_epi_h128_triple",&launch_prefill_epi_h128_triple,"exp136 dense triple GEMM H128 epilogue");
  m.def("prefill_epi_scatter_triple",&launch_prefill_epi_scatter_triple,"exp136 MoE down triple scatter epilogue");
  m.def("prefill_hc_rmsnorm_triple",&launch_prefill_hc_rmsnorm_triple,"exp136 HC RMSNorm + BF16 triple split");
  m.def("prefill_split_bf16_triple",&launch_prefill_split_bf16_triple,"exp136 fp32 -> BF16 triple split");
  m.def("prefill_gemm_bf16_acc_t_triple",&launch_prefill_gemm_bf16_acc_t_triple,"exp136 accumulated BF16 GEMM exact-weight 3 activation terms");
  m.def("prefill_hc_rmsnorm_pair",&launch_prefill_hc_rmsnorm_pair,"exp136 HC RMSNorm + BF16 pair split");
  m.def("prefill_hc_wm_pair",&launch_prefill_hc_wm_pair,"exp136 HC wm sum pair rows");
  m.def("prefill_split_bf16_pair",&launch_prefill_split_bf16_pair,"exp136 fp32 -> BF16 hi+lo split");
  m.def("prefill_hc_mix_pair",&launch_prefill_hc_mix_pair,"exp136 HC mixed mean/inj with summed pair rows");
  m.def("dequant_col256_bf16_block_pair_batch",&launch_dequant_col256_bf16_block_pair_batch,"exp136 block-layout BF16 pair batch dequant [B,K,2Nout]",py::arg("packed"),py::arg("out_pair"),py::arg("expert_ids"),py::arg("packed_offs"),py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),py::arg("logn"),py::arg("lut_mag"),py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("prefill_moe_gather_bf16_block",&launch_prefill_moe_gather_bf16_block,"exp136 block-layout MoE gather pair");
  m.def("prefill_moe_prewht_bf16_block",&launch_prefill_moe_prewht_bf16_block,"exp136 block-layout MoE down prewht pair");
  m.def("prefill_moe_gemm_bf16_block",&launch_prefill_moe_gemm_bf16_block,"exp136 single strided-batched block BF16 GEMM");
  m.def("prefill_moe_epi_act_block",&launch_prefill_moe_epi_act_block,"exp136 block-layout MoE gate/up epilogue");
  m.def("prefill_epi_scatter_block",&launch_prefill_epi_scatter_block,"exp136 block-layout MoE down scatter epilogue");
  m.def("gdn_solve_tri_pair",&launch_gdn_solve_tri_pair,"exp136 fused batched triangular forward substitution");
  m.def("gdn_state_loop",&launch_gdn_state_loop,"exp136 persistent GDN chunk state loop");
  m.def("gdn_solve_tri_pair_cum",&launch_gdn_solve_tri_pair_cum,"exp136 GDN triangular solve pair with fused decay scaling");
  m.def("prefill_pair_gateup",&launch_prefill_pair_gateup,"exp136 low-count pair gateup GEMV");
  m.def("prefill_pair_act_prep",&launch_prefill_pair_act_prep,"exp136 low-count pair act+down prewht");
  m.def("prefill_pair_down",&launch_prefill_pair_down,"exp136 low-count pair down GEMV");
  m.def("prefill_pair_scatter",&launch_prefill_pair_scatter,"exp136 low-count pair scatter");
  m.def("gdn_state_loop_cum",&launch_gdn_state_loop_cum,"exp136 GDN chunk state loop with fused decay scaling");
  m.def("gdn_prep_chunk",&launch_gdn_prep_chunk,"exp136 fused GDN chunk prep");
  m.def("gdn_conv_prep_chunk",&launch_gdn_conv_prep_chunk,"exp136 fused GDN conv+SiLU+chunk prep");
  m.def("qsa_sparse_attn",&launch_qsa_sparse_attn,"exp136 sparse QSA attention kernel");
  m.def("gdn_scale_chunk",&launch_gdn_scale_chunk,"exp136 fused GDN decay scaling");
  m.def("prefill_gemm_bf16_acc",&launch_prefill_gemm_bf16_acc,"exp136 accumulated BF16 GEMM (f32 output)");
  m.def("dequant_col256_bf16_pair_t",&launch_dequant_col256_bf16_pair_t,"exp136 transposed BF16 pair dequant [M,N]");
  m.def("dequant_col256_bf16_block_pair_batch_t",&launch_dequant_col256_bf16_block_pair_batch_t,"exp136 transposed block-layout BF16 pair batch dequant [B,2Nout,K]");
  m.def("prefill_gemm_bf16_acc_t",&launch_prefill_gemm_bf16_acc_t,"exp136 accumulated BF16 GEMM with transposed weights [M,N] (f32 output)");
  m.def("prefill_moe_gemm_bf16_strided_t",&launch_prefill_moe_gemm_bf16_strided_t,"exp136 MoE strided-batched 3-term GEMM with transposed pair weights");
  m.def("prefill_moe_gemm_bf16_grouped_t",&launch_prefill_moe_gemm_bf16_grouped_t,"exp136 MoE grouped-batched exact-m 3-term GEMM with transposed weights");
  m.def("prefill_moe_gemm_bf16_3term2s",&launch_prefill_moe_gemm_bf16_3term2s,"exp136 MoE stacked-row 2-GEMM (old weight layout)");
  m.def("prefill_moe_gemm_bf16_strided_t2s",&launch_prefill_moe_gemm_bf16_strided_t2s,"exp136 MoE stacked-row 2-GEMM (transposed weights)");
  m.def("prefill_moe_epi_act_single_stack",&launch_prefill_moe_epi_act_single_stack,"exp136 MoE stacked gate/up epilogue");
  m.def("prefill_epi_scatter_single_stack",&launch_prefill_epi_scatter_single_stack,"exp136 MoE stacked down scatter epilogue");
  m.def("prefill_moe_gemm_bf16_3term",&launch_prefill_moe_gemm_bf16_3term,"exp136 fused 3-term accumulated strided-batched BF16 GEMM");
  m.def("prefill_moe_gemm_bf16_grouped",&launch_prefill_moe_gemm_bf16_grouped,"exp136 3-term grouped batched BF16 GEMM (variable m)");
  m.def("prefill_moe_epi_act_single",&launch_prefill_moe_epi_act_single,"exp136 single-output MoE gate/up epilogue");
  m.def("prefill_epi_scatter_single",&launch_prefill_epi_scatter_single,"exp136 single-output MoE down scatter epilogue");
}
