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
        const float* __restrict__ lut_mag, int M, int N){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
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
        const float* __restrict__ lut_mag, int M, int N){
  constexpr int BP=2*(K0+K1);
  constexpr int NW16=(8*BP)/16;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int ncg=N>>3;
  int cg=blockIdx.y*8+warp;
  if(cg>=ncg) return;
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

template<int K0,int K1,int L,int LOGN,int W,int SPLITK>
__global__ void __launch_bounds__(W*32) dense_col256_frac_kernel(const uint16_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot, const float* __restrict__ svec,
        const float* __restrict__ dout, float* __restrict__ y, int M, int N,
        const uint16_t* __restrict__ lut_mag){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  __shared__ float s_acc[W][32][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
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
        emit_pair<LOGN>(Wd0,lut_mag,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
        emit_pair<LOGN>(Wd1,lut_mag,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
        emit_pair<LOGN>(Wd2,lut_mag,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
        emit_pair<LOGN>(Wd3,lut_mag,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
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
  dim3 grid(ntr,gy);
  if(k_alt>0){
    #define DQFRAC(K0_,K1_,L_,LOGN_,TB_) if(k==K0_ && k_alt==K1_ && L==L_ && logn==LOGN_ && tb==TB_){ \
      if(fp16) { dequant_col256_frac_dtype_kernel<K0_,K1_,L_,LOGN_,TB_,true><<<grid,256,0,st>>>(pk16,out,lut,M,N); } \
      else { dequant_col256_frac_dtype_kernel<K0_,K1_,L_,LOGN_,TB_,false><<<grid,256,0,st>>>(pk16,out,lut,M,N); } return; }
    DQFRAC(4,5,10,10,2) DQFRAC(5,6,10,10,2)
    DQFRAC(4,5,10,10,0) DQFRAC(5,6,10,10,0)
    #undef DQFRAC
    TORCH_CHECK(false,"unsupported dequant_col256 fractional config");
  }
  #define DQ(K_,L_,LOGN_,TB_) if(k==K_ && L==L_ && logn==LOGN_ && tb==TB_){ \
    if(fp16) { dequant_col256_dtype_kernel<K_,L_,LOGN_,TB_,true><<<grid,256,0,st>>>(pk,out,lut,M,N); } \
    else { dequant_col256_dtype_kernel<K_,L_,LOGN_,TB_,false><<<grid,256,0,st>>>(pk,out,lut,M,N); } return; }
  DQ(8,8,10,0) DQ(8,8,10,2)
  DQ(4,10,7,0) DQ(4,10,7,2)
  DQ(5,9,10,0) DQ(5,9,10,2)
  DQ(6,8,10,0) DQ(6,8,10,2)
  #undef DQ
  TORCH_CHECK(false,"unsupported dequant_col256 config");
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
  PW(512,128) PW(2048,256)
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
  } else {
    prefill_moe_epi_act_h128_kernel<1><<<T,256,0,st>>>((const void*)x.data_ptr(),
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
  } else {
    prefill_epi_h128_scatter_kernel<1><<<(total+7)/8,256,0,st>>>((const void*)x.data_ptr(),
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
__global__ void __launch_bounds__(256) prefill_hc_wm_kernel(
        const float* __restrict__ down, float* __restrict__ wm, int T){
  size_t i=(size_t)blockIdx.x*256+threadIdx.x;
  if(i>=(size_t)T*256) return;
  int row=(int)(i>>8), j=(int)(i&255);
  float v=down[(size_t)row*260+j]*0.25f;
  wm[i]=v*(1.0f/(1.0f+expf(-v)));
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
  dim3 grid(T,32);
  prefill_gdn_post_kernel<<<grid,128,0,st>>>(core.data_ptr<float>(),z.data_ptr<float>(),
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
void launch_prefill_hc_wm(torch::Tensor down, torch::Tensor wm, int64_t T_){
  int T=(int)T_;
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  prefill_hc_wm_kernel<<<(unsigned)(((size_t)T*256+255)/256),256,0,st>>>(
    down.data_ptr<float>(),wm.data_ptr<float>(),T);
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_dense_multi",&launch_dense_multi,"multi-BPW Col256-Par dense GEMV");
  m.def("launch_dense_multi_tb",&launch_dense_multi_tb,"exp124 dense GEMV with TB/frac");
  m.def("launch_moe_layer_tb",&launch_moe_layer_tb,"exp124 fused MoE with TB/frac");
  m.def("launch_dense_epilogue",&launch_dense_epilogue,"dense Col256 epilogue");
  m.def("launch_moe_layer",&launch_moe_layer,"fused Top-8 MoE Col256 layer");
  m.def("dequant_col256_bf16",&launch_dequant_col256_bf16,"exp129 exact Col256 dequant to U^T BF16 (int/frac)",
        py::arg("packed"),py::arg("outT"),py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),
        py::arg("logn"),py::arg("lut_mag"),py::arg("packed_off"),py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("dequant_col256_fp16",&launch_dequant_col256_fp16,"exp129 exact Col256 dequant to U^T FP16 (int/frac)",
        py::arg("packed"),py::arg("outT"),py::arg("M"),py::arg("N"),py::arg("k"),py::arg("L"),
        py::arg("logn"),py::arg("lut_mag"),py::arg("packed_off"),py::arg("tb_mode"),py::arg("k_alt")=0);
  m.def("prefill_prewht",&launch_prefill_prewht,"exp126 batched block pre-WHT");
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
  m.def("prefill_hc_wm",&launch_prefill_hc_wm,"exp126 HC silu(down[:,:256]*0.25)");
  m.def("prefill_hc_mix",&launch_prefill_hc_mix,"exp126 HC mixed mean + inj");
}
