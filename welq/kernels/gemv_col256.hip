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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_dense_multi",&launch_dense_multi,"multi-BPW Col256-Par dense GEMV");
  m.def("launch_dense_multi_tb",&launch_dense_multi_tb,"exp124 dense GEMV with TB/frac");
  m.def("launch_moe_layer_tb",&launch_moe_layer_tb,"exp124 fused MoE with TB/frac");
  m.def("launch_dense_epilogue",&launch_dense_epilogue,"dense Col256 epilogue");
  m.def("launch_moe_layer",&launch_moe_layer,"fused Top-8 MoE Col256 layer");
}
