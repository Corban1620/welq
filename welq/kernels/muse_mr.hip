// Native gfx1201 multi-row (M=2/4/8) verify/prefill kernels for Muse-Glimmer WELQ (exp138).
// Mirrors welq/kernels/gemv_col256.hip (tb_mode=2) and muse_decode.hip with MR rows sharing
// each WELQ weight stream. Supports rates used by the locked exp138 allocation:
//   2.0 (K=4,L=10,LOGN=7), 2.25 (4+5,10,10), 2.5 (5,9,10), 2.75 (5+6,10,10),
//   3.0 (6,8,10), 4.0 (8,8,10). BF16 KV caches only (local ring + global append).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define DEV_INLINE __device__ __forceinline__
DEV_INLINE float mb2f(uint16_t b){ return __uint_as_float(((uint32_t)b)<<16); }
DEV_INLINE uint16_t mf2b(float f){
  uint32_t u=__float_as_uint(f);
  u += 0x7FFFu + ((u>>16)&1u);
  return (uint16_t)(u>>16);
}
DEV_INLINE uint32_t m_thash(uint32_t W){ uint32_t h=W*0x2C1B3C6Du; h^=(h>>16); return h; }
DEV_INLINE float m_rsqrt128(){ return 0.08838834764831845f; }
DEV_INLINE uint32_t m_ds_prev(uint32_t v, int lane){
  return (uint32_t)__builtin_amdgcn_ds_bpermute((((lane-1)&31)<<2), v);
}
DEV_INLINE float m_warp_all_sum(float v){
  #pragma unroll
  for(int o=16;o>0;o>>=1) v += __shfl_xor(v,o);
  return v;
}
template<int LOGN>
DEV_INLINE void m_emit_pair(uint32_t W, const uint16_t* __restrict__ mag, float& e0, float& e1){
  uint32_t h=m_thash(W);
  uint32_t b0=h>>24, b1=(h>>16)&255u;
  uint32_t m0,m1;
  if constexpr(LOGN==7){ m0=b0&127u; m1=b1&127u; }
  else {
    constexpr int EX=LOGN-7; constexpr uint32_t EXM=(1u<<EX)-1u;
    uint32_t ex0=(h>>(16-EX))&EXM, ex1=(h>>(16-2*EX))&EXM;
    m0=((b0&127u)<<EX)|ex0; m1=((b1&127u)<<EX)|ex1;
  }
  uint32_t v0=(uint32_t)mag[m0]^((b0>>7)?0x8000u:0u);
  uint32_t v1=(uint32_t)mag[m1]^((b1>>7)?0x8000u:0u);
  uint32_t wb=v0|(v1<<16);
  __half2 hv=*reinterpret_cast<const __half2*>(&wb);
  float2 f=__half22float2(hv);
  e0=f.x; e1=f.y;
}
template<int K>
DEV_INLINE void m_load_words(const uint32_t* __restrict__ p, uint32_t w[K]){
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
DEV_INLINE uint32_t m_extract_seg(const uint32_t w[K], int c){
  constexpr int BP=4*K;
  constexpr uint32_t MASKBP=(BP==32)?0xFFFFFFFFu:((1u<<BP)-1u);
  int bit=c*BP, wi=bit>>5, off=bit&31;
  uint32_t val=w[wi]>>off;
  if(off && wi+1<K) val |= w[wi+1]<<(32-off);
  return val & MASKBP;
}
template<int NW16>
DEV_INLINE void m_load_frac(const uint16_t* __restrict__ p, uint64_t b[3]){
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
DEV_INLINE void m_frac_prev(const uint64_t b[3], uint64_t pb[3], int lane){
  uint32_t src=((lane-1)&31)<<2;
  #pragma unroll
  for(int k=0;k<3;k++){
    uint32_t lo=(uint32_t)b[k], hi=(uint32_t)(b[k]>>32);
    uint32_t olo=(uint32_t)__builtin_amdgcn_ds_bpermute(src,lo);
    uint32_t ohi=(uint32_t)__builtin_amdgcn_ds_bpermute(src,hi);
    pb[k]=((uint64_t)ohi<<32)|(uint64_t)olo;
  }
}
DEV_INLINE uint32_t m_frac_seg(const uint64_t b[3], int bitpos, int BP){
  int wi=bitpos>>6, off=bitpos&63;
  uint64_t v=b[wi]>>off;
  if(off+BP>64) v |= b[wi+1] << (64-off);
  return (uint32_t)(v & ((BP==32)?0xFFFFFFFFull:((1ull<<BP)-1ull)));
}

// ---------------- MR dense WELQ GEMV (partials [MR, splitk, M]) ----------------
template<int K,int L,int LOGN,int MR,int SPLITK>
__global__ void __launch_bounds__(256) muse_dense_mr_kernel(
        const uint32_t* __restrict__ packed, const float* __restrict__ xrot,
        const float* __restrict__ svec, float* __restrict__ part,
        int M, int N, const uint16_t* __restrict__ lut_mag){
  constexpr int BP=4*K;
  constexpr int WMASK=(1<<(L+K))-1;
  __shared__ float s_acc[8][32][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[MR][8];
  #pragma unroll
  for(int t=0;t<MR;t++){ for(int i=0;i<8;i++) acc[t][i]=0.f; }
  for(int cg=seg*8+warp; cg<ncg; cg+=8*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; m_load_words<K>(p,w);
    uint32_t pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=m_ds_prev(w[j],lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      float xe[MR];
      #pragma unroll
      for(int t=0;t<MR;t++) xe[t]=xrot[(size_t)t*N+cg*8+c]*svec[cg*8+c];
      uint32_t segv=m_extract_seg<K>(w,c);
      uint32_t prev=m_extract_seg<K>(pw,c);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&(uint32_t)WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; m_emit_pair<LOGN>(Wd,lut_mag,e0,e1);
        #pragma unroll
        for(int t=0;t<MR;t++){
          acc[t][sl*2+0]+=e0*xe[t];
          acc[t][sl*2+1]+=e1*xe[t];
        }
      }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int t=0;t<MR;t++){
    #pragma unroll
    for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[t][i];
    __syncthreads();
    if(warp==0){
      #pragma unroll
      for(int i=0;i<8;i++){
        float ss=0.f;
        #pragma unroll
        for(int ww=0;ww<8;ww++) ss+=s_acc[ww][lane][i];
        part[((size_t)t*SPLITK+seg)*M+row0+i]=ss;
      }
    }
    __syncthreads();
  }
}

template<int K0,int K1,int L,int LOGN,int MR,int SPLITK>
__global__ void __launch_bounds__(256) muse_dense_frac_mr_kernel(
        const uint16_t* __restrict__ packed, const float* __restrict__ xrot,
        const float* __restrict__ svec, float* __restrict__ part,
        int M, int N, const uint16_t* __restrict__ lut_mag){
  constexpr int BP=2*(K0+K1);
  constexpr int NW16=(8*BP)/16;
  __shared__ float s_acc[8][32][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint16_t* prow=packed+(size_t)tr*ncg*32*NW16;
  float acc[MR][8];
  #pragma unroll
  for(int t=0;t<MR;t++){ for(int i=0;i<8;i++) acc[t][i]=0.f; }
  for(int cg=seg*8+warp; cg<ncg; cg+=8*SPLITK){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3];
    m_load_frac<NW16>(p,b);
    m_frac_prev(b,pb,lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=m_frac_seg(b,c*BP,BP);
      uint32_t pseg=m_frac_seg(pb,c*BP,BP);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      float xe[MR];
      #pragma unroll
      for(int t=0;t<MR;t++) xe[t]=xrot[(size_t)t*N+cg*8+c]*svec[cg*8+c];
      uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
      uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
      uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
      uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
      float e0,e1;
      m_emit_pair<LOGN>(Wd0,lut_mag,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][0]+=e0*xe[t]; acc[t][1]+=e1*xe[t]; }
      m_emit_pair<LOGN>(Wd1,lut_mag,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][2]+=e0*xe[t]; acc[t][3]+=e1*xe[t]; }
      m_emit_pair<LOGN>(Wd2,lut_mag,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][4]+=e0*xe[t]; acc[t][5]+=e1*xe[t]; }
      m_emit_pair<LOGN>(Wd3,lut_mag,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][6]+=e0*xe[t]; acc[t][7]+=e1*xe[t]; }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int t=0;t<MR;t++){
    #pragma unroll
    for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[t][i];
    __syncthreads();
    if(warp==0){
      #pragma unroll
      for(int i=0;i<8;i++){
        float ss=0.f;
        #pragma unroll
        for(int ww=0;ww<8;ww++) ss+=s_acc[ww][lane][i];
        part[((size_t)t*SPLITK+seg)*M+row0+i]=ss;
      }
    }
    __syncthreads();
  }
}

// Single launch epilogue: su -> Had128 -> *rsqrt128*dout per row t=blockIdx.y
__global__ void __launch_bounds__(128) muse_epi_mr_kernel(
        const float* __restrict__ part, const float* __restrict__ su,
        const float* __restrict__ dout, float* __restrict__ y, int M, int sk){
  __shared__ float s[4][32];
  int tid=threadIdx.x, row=blockIdx.x*128+tid, t=blockIdx.y;
  float v=0.f;
  if(row<M){
    const float* p=part+(size_t)t*sk*M;
    #pragma unroll 4
    for(int sp=0;sp<sk;sp++) v+=p[(size_t)sp*M+row];
    v*=su[row];
  }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float other=__shfl_xor(v,m);
    v=((tid&m)?(other-v):(v+other));
  }
  int warp=tid>>5, lane=tid&31;
  s[warp][lane]=v;
  __syncthreads();
  float oth=s[warp^1][lane];
  float u=v; v=((warp&1)?(oth-u):(u+oth));
  __syncthreads();
  s[warp][lane]=v;
  __syncthreads();
  float oth2=s[warp^2][lane];
  v=((warp&2)?(oth2-v):(v+oth2));
  if(row<M) y[(size_t)t*M+row]=v*m_rsqrt128()*dout[row];
}

void muse_dense_mr(torch::Tensor packed, torch::Tensor xrot, torch::Tensor svec,
        torch::Tensor su, torch::Tensor dout, torch::Tensor out, torch::Tensor part,
        int64_t k_, int64_t k2_, int64_t L_, int64_t logn, torch::Tensor lut_mag,
        int64_t M_, int64_t N_, int64_t MR_, int64_t splitk_){
  int M=(int)M_, N=(int)N_, MR=(int)MR_, splitk=(int)splitk_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M/256,(unsigned)splitk);
  const uint16_t* lut=(const uint16_t*)lut_mag.data_ptr();
  #define MR_DENSE_INT(K_,L_,LOGN_,MR_) \
    if(k_==K_ && k2_==0 && L_==L_ && logn==LOGN_ && MR==MR_){ \
      if(splitk==1) muse_dense_mr_kernel<K_,L_,LOGN_,MR_,1><<<grid,256,0,stream>>>((const uint32_t*)packed.data_ptr(),xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,lut); \
      else if(splitk==8) muse_dense_mr_kernel<K_,L_,LOGN_,MR_,8><<<grid,256,0,stream>>>((const uint32_t*)packed.data_ptr(),xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,lut); \
      else if(splitk==16) muse_dense_mr_kernel<K_,L_,LOGN_,MR_,16><<<grid,256,0,stream>>>((const uint32_t*)packed.data_ptr(),xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,lut); \
      else { TORCH_CHECK(false,"bad mr splitk"); } \
      muse_epi_mr_kernel<<<dim3((M+127)/128,MR),128,0,stream>>>(part.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),out.data_ptr<float>(),M,splitk); \
      return; }
  #define MR_DENSE_FRAC(K0_,K1_,L_,LOGN_,MR_) \
    if(k_==K0_ && k2_==K1_ && L_==L_ && logn==LOGN_ && MR==MR_){ \
      if(splitk==1) muse_dense_frac_mr_kernel<K0_,K1_,L_,LOGN_,MR_,1><<<grid,256,0,stream>>>((const uint16_t*)packed.data_ptr(),xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,lut); \
      else if(splitk==8) muse_dense_frac_mr_kernel<K0_,K1_,L_,LOGN_,MR_,8><<<grid,256,0,stream>>>((const uint16_t*)packed.data_ptr(),xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,lut); \
      else if(splitk==16) muse_dense_frac_mr_kernel<K0_,K1_,L_,LOGN_,MR_,16><<<grid,256,0,stream>>>((const uint16_t*)packed.data_ptr(),xrot.data_ptr<float>(),svec.data_ptr<float>(),part.data_ptr<float>(),M,N,lut); \
      else { TORCH_CHECK(false,"bad mr splitk"); } \
      muse_epi_mr_kernel<<<dim3((M+127)/128,MR),128,0,stream>>>(part.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),out.data_ptr<float>(),M,splitk); \
      return; }
  #define MR_FOR3(K_,L_,LOGN_) MR_DENSE_INT(K_,L_,LOGN_,2) MR_DENSE_INT(K_,L_,LOGN_,4) MR_DENSE_INT(K_,L_,LOGN_,8)
  #define MR_FRAC3(K0_,K1_,L_,LOGN_) MR_DENSE_FRAC(K0_,K1_,L_,LOGN_,2) MR_DENSE_FRAC(K0_,K1_,L_,LOGN_,4) MR_DENSE_FRAC(K0_,K1_,L_,LOGN_,8)
  MR_FOR3(4,10,7)
  MR_FOR3(5,9,10)
  MR_FOR3(6,8,10)
  MR_FOR3(8,8,10)
  MR_FRAC3(4,5,10,10)
  MR_FRAC3(5,6,10,10)
  #undef MR_FOR3
  #undef MR_FRAC3
  #undef MR_DENSE_INT
  #undef MR_DENSE_FRAC
  TORCH_CHECK(false,"unsupported muse_dense_mr config");
}

// ---------------- elementwise MR kernels ----------------
__global__ void __launch_bounds__(1024) muse_rmsnorm_r_kernel(
        const float* __restrict__ x, const float* __restrict__ w,
        float* __restrict__ out, int R, int N, float eps, int centered){
  __shared__ float red[32];
  int tid=threadIdx.x, row=blockIdx.x;
  const float* xr=x+(size_t)row*N; float* orow=out+(size_t)row*N;
  float ss=0.f;
  for(int i=tid;i<N;i+=1024){ float v=xr[i]; ss=fmaf(v,v,ss); }
  ss=m_warp_all_sum(ss);
  if((tid&31)==0) red[tid>>5]=ss;
  __syncthreads();
  if(tid<32){ float v=red[tid]; v=m_warp_all_sum(v); if(tid==0) red[0]=v; }
  __syncthreads();
  float inv=rsqrtf(red[0]/(float)N + eps);
  for(int i=tid;i<N;i+=1024){
    float sc=(centered==1)?(1.0f+w[i]):((centered==0)?w[i]:1.0f);
    orow[i]=xr[i]*inv*sc;
  }
}
__global__ void __launch_bounds__(512) muse_had512_r_kernel(
        const float* __restrict__ x, const float* __restrict__ signs,
        float* __restrict__ out, int N, int nb, int nblocks){
  __shared__ float buf[512];
  int blk=blockIdx.x % nb, row=blockIdx.x / nb;
  int base=blk*512;
  int tid=threadIdx.x;
  size_t off=(size_t)row*N+base;
  buf[tid]=x[off+tid]*signs[base+tid];
  __syncthreads();
  #pragma unroll
  for(int stage=1; stage<512; stage<<=1){
    if((tid & stage)==0){
      int j=tid|stage; float a=buf[tid], b=buf[j];
      buf[tid]=a+b; buf[j]=a-b;
    }
    __syncthreads();
  }
  float sc=0.04419417382415922f;
  out[off+tid]=buf[tid]*sc;
}
__global__ void __launch_bounds__(512) muse_had2048_r_kernel(
        const float* __restrict__ x, const float* __restrict__ signs,
        float* __restrict__ out, int N, int nb, int nblocks){
  __shared__ float buf[2048];
  int blk=blockIdx.x % nb, row=blockIdx.x / nb;
  int base=blk*2048;
  int tid=threadIdx.x;
  size_t off=(size_t)row*N+base;
  for(int i=tid;i<2048;i+=512) buf[i]=x[off+i]*signs[base+i];
  __syncthreads();
  #pragma unroll
  for(int stage=1; stage<2048; stage<<=1){
    for(int p=tid; p<1024; p+=512){
      int g=p/stage, o=p-g*stage;
      int i0=g*(stage<<1)+o, i1=i0+stage;
      float a=buf[i0], b=buf[i1];
      buf[i0]=a+b; buf[i1]=a-b;
    }
    __syncthreads();
  }
  float sc=0.02209708691207961f;
  for(int i=tid;i<2048;i+=512) out[off+i]=buf[i]*sc;
}
__global__ void __launch_bounds__(256) muse_cast_bf16_kernel(
        const float* __restrict__ x, uint16_t* __restrict__ out, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n) out[i]=mf2b(x[i]);
}
__global__ void __launch_bounds__(256) muse_logits_post_kernel(
        float* __restrict__ logits, int n, float mul, float cap){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n){
    float v=logits[i]*mul;
    logits[i]=tanhf(v/cap)*cap;
  }
}

// ---------------- KV prep / commit / MR attention (BF16 caches) ----------------
__global__ void __launch_bounds__(256) muse_kv_prep_mr_kernel(
        const float* __restrict__ kraw, const float* __restrict__ vraw,
        const float* __restrict__ inv_freq,
        uint16_t* __restrict__ new_k, uint16_t* __restrict__ new_v,
        const int32_t* __restrict__ pos_ptr, int local, float eps){
  int j=blockIdx.x, tid=threadIdx.x;
  int pos=(*pos_ptr)+j;
  int kh=tid>>7, d=tid&127, warp=tid>>5, lane=tid&31;
  __shared__ float sk[2][4];
  __shared__ float kn[256];
  float kk=kraw[(size_t)j*256+tid];
  float vv=vraw[(size_t)j*256+tid];
  float ss=kk*kk;
  #pragma unroll
  for(int o=16;o>0;o>>=1) ss+=__shfl_xor(ss,o);
  if(lane==0) sk[kh][warp&3]=ss;
  __syncthreads();
  float tot=sk[kh][0]+sk[kh][1]+sk[kh][2]+sk[kh][3];
  kn[tid]=kk*rsqrtf(tot/128.0f + eps);
  __syncthreads();
  if(local && d<64){
    int d2=d+64;
    float x0=kn[kh*128+d], x1=kn[kh*128+d2];
    float freq=(float)pos*inv_freq[d];
    float c=cosf(freq), s=sinf(freq);
    kn[kh*128+d]=x0*c-x1*s;
    kn[kh*128+d2]=x1*c+x0*s;
  }
  __syncthreads();
  size_t eoff=((size_t)j*2+kh)*128+d;
  new_k[eoff]=mf2b(kn[tid]);
  new_v[eoff]=mf2b(vv);
}

__global__ void __launch_bounds__(256) muse_kv_commit_mr_kernel(
        const uint16_t* __restrict__ new_k, const uint16_t* __restrict__ new_v,
        void* __restrict__ kcache, void* __restrict__ vcache,
        const int32_t* __restrict__ pos_ptr, int local, int P){
  int j=blockIdx.x;
  if(j>=P) return;
  int tid=threadIdx.x;
  int kh=tid>>7, d=tid&127;
  int pos=(*pos_ptr)+j;
  int slot=local ? (pos & 2047) : pos;
  size_t eoff=((size_t)slot*2+kh)*128+d;
  size_t soff=((size_t)j*2+kh)*128+d;
  ((uint16_t*)kcache)[eoff]=new_k[soff];
  ((uint16_t*)vcache)[eoff]=new_v[soff];
}

template<int R>
__global__ void __launch_bounds__(256) muse_attn_mr_kernel(
        const float* __restrict__ qraw, const float* __restrict__ gate,
        const uint16_t* __restrict__ hist_k, const uint16_t* __restrict__ hist_v,
        const uint16_t* __restrict__ new_k, const uint16_t* __restrict__ new_v,
        const float* __restrict__ inv_freq, float* __restrict__ out,
        const int32_t* __restrict__ pos_ptr, int local, float eps, float qk_scale){
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int qh=blockIdx.x, kh=qh>>4;
  int pos_base=*pos_ptr;
  __shared__ float sq[R*128];
  __shared__ float red[8];
  __shared__ float sm[8][R], sl[8][R];
  __shared__ float sacc[8][R][128];
  const float* qrowbase=qraw+(size_t)qh*128;
  #pragma unroll
  for(int r=0;r<R;r++){
    if(tid<128){
      float q=qraw[(size_t)r*4096+qh*128+tid];
      float ss=q*q;
      #pragma unroll
      for(int o=16;o>0;o>>=1) ss+=__shfl_xor(ss,o);
      if(lane==0) red[warp]=ss;
    }
    __syncthreads();
    if(tid<128){
      float tot=red[0]+red[1]+red[2]+red[3];
      sq[r*128+tid]=qrowbase[(size_t)r*4096+tid]*rsqrtf(tot/128.0f+eps)*qk_scale;
    }
    __syncthreads();
    if(local && tid<64){
      int d=tid;
      float x0=sq[r*128+d], x1=sq[r*128+d+64];
      float freq=(float)(pos_base+r)*inv_freq[d];
      float c=cosf(freq), s=sinf(freq);
      sq[r*128+d]=x0*c-x1*s;
      sq[r*128+d+64]=x1*c+x0*s;
    }
    __syncthreads();
  }
  float qreg[R][4];
  float acc[R][4];
  float m[R], l[R];
  #pragma unroll
  for(int r=0;r<R;r++){
    qreg[r][0]=sq[r*128+lane*4+0]; qreg[r][1]=sq[r*128+lane*4+1];
    qreg[r][2]=sq[r*128+lane*4+2]; qreg[r][3]=sq[r*128+lane*4+3];
    acc[r][0]=0.f; acc[r][1]=0.f; acc[r][2]=0.f; acc[r][3]=0.f;
    m[r]=-1e30f; l[r]=0.f;
  }
  int lo0, hist_count;
  if(local){
    lo0=pos_base-2047; if(lo0<0) lo0=0;
    hist_count=pos_base-lo0;
    if(hist_count<0) hist_count=0;
    if(hist_count>2048) hist_count=2048;
  } else { lo0=0; hist_count=pos_base; }
  int total_keys=hist_count+R;
  for(int ii=warp; ii<total_keys; ii+=8){
    int is_hist=(ii<hist_count)?1:0;
    int hist_tok=lo0+ii;
    int new_idx=ii-hist_count;
    float k0,k1,k2,k3,v0,v1,v2,v3;
    int d0=lane*4;
    if(is_hist){
      int slot=local?(hist_tok & 2047):hist_tok;
      size_t off=((size_t)slot*2+kh)*128+d0;
      k0=mb2f(hist_k[off+0]); k1=mb2f(hist_k[off+1]); k2=mb2f(hist_k[off+2]); k3=mb2f(hist_k[off+3]);
      v0=mb2f(hist_v[off+0]); v1=mb2f(hist_v[off+1]); v2=mb2f(hist_v[off+2]); v3=mb2f(hist_v[off+3]);
    } else {
      size_t off=((size_t)new_idx*2+kh)*128+d0;
      k0=mb2f(new_k[off+0]); k1=mb2f(new_k[off+1]); k2=mb2f(new_k[off+2]); k3=mb2f(new_k[off+3]);
      v0=mb2f(new_v[off+0]); v1=mb2f(new_v[off+1]); v2=mb2f(new_v[off+2]); v3=mb2f(new_v[off+3]);
    }
    #pragma unroll
    for(int r=0;r<R;r++){
      bool vis;
      if(is_hist){
        if(local){
          int lr=pos_base+r-2047; if(lr<0) lr=0;
          vis=(hist_tok>=lr);
        } else vis=true;
      } else vis=(new_idx<=r);
      if(vis){
        float dot=qreg[r][0]*k0+qreg[r][1]*k1+qreg[r][2]*k2+qreg[r][3]*k3;
        #pragma unroll
        for(int o=16;o>0;o>>=1) dot+=__shfl_xor(dot,o);
        dot*=0.08838834764831845f;
        if(dot>m[r]){
          float corr=(l[r]==0.f)?0.f:expf(m[r]-dot);
          l[r]*=corr;
          acc[r][0]*=corr; acc[r][1]*=corr; acc[r][2]*=corr; acc[r][3]*=corr;
          m[r]=dot;
        }
        float p=expf(dot-m[r]);
        l[r]+=p;
        acc[r][0]+=p*v0; acc[r][1]+=p*v1; acc[r][2]+=p*v2; acc[r][3]+=p*v3;
      }
    }
  }
  if(lane==0){
    #pragma unroll
    for(int r=0;r<R;r++){ sm[warp][r]=m[r]; sl[warp][r]=l[r]; }
  }
  #pragma unroll
  for(int r=0;r<R;r++){
    sacc[warp][r][lane*4+0]=acc[r][0]; sacc[warp][r][lane*4+1]=acc[r][1];
    sacc[warp][r][lane*4+2]=acc[r][2]; sacc[warp][r][lane*4+3]=acc[r][3];
  }
  __syncthreads();
  if(warp==0){
    #pragma unroll
    for(int r=0;r<R;r++){
      float M=sm[0][r];
      #pragma unroll
      for(int w=1;w<8;w++) M=fmaxf(M,sm[w][r]);
      float L=0.f;
      #pragma unroll
      for(int w=0;w<8;w++) L += sl[w][r]*expf(sm[w][r]-M);
      float invL=(L>0.f)?1.0f/L:0.f;
      #pragma unroll
      for(int tt=0;tt<4;tt++){
        int d=lane*4+tt;
        float aa=0.f;
        #pragma unroll
        for(int w=0;w<8;w++) aa += sacc[w][r][d]*expf(sm[w][r]-M);
        float gv=gate[(size_t)r*4096+qh*128+d];
        out[(size_t)r*4096+qh*128+d]=aa*invL/(1.0f+expf(-gv));
      }
    }
  }
}

// DFlash-2 greedy selector walk (15 rows, top-16 candidates, rank 256), single warp.
// score = unary + <pred(prev) * gate, succ(cand)>; outputs best ids and
// confidence = softmax(score over top-k)[best] * mass (exp137 DSpark convention).
__global__ void __launch_bounds__(32) muse_selector_walk_kernel(
        const float* __restrict__ gate, const float* __restrict__ unary,
        const int64_t* __restrict__ cands, const float* __restrict__ mass,
        const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
        const int32_t* __restrict__ anchor_ptr, int32_t* __restrict__ out_ids,
        float* __restrict__ out_conf, int K, int topk, int rank){
  int tid=threadIdx.x;
  int prev=*anchor_ptr;
  for(int j=0;j<K;j++){
    float score=-1e30f;
    if(tid<topk){
      int tok=(int)cands[(size_t)j*topk+tid];
      const uint16_t* sr=succ_cb+(size_t)tok*rank;
      const float* gj=gate+(size_t)j*rank;
      float acc=0.f;
      for(int r=0;r<rank;r++){
        float p=mb2f(pred_cb[(size_t)prev*rank+r])*gj[r];
        acc=fmaf(mb2f(sr[r]),p,acc);
      }
      score=unary[(size_t)j*topk+tid]+acc;
    }
    float mx=score;
    #pragma unroll
    for(int o=8;o>0;o>>=1){ float other=__shfl_xor(mx,o); mx=fmaxf(mx,other); }
    float p=(tid<topk)?expf(score-mx):0.f;
    float sum=p;
    #pragma unroll
    for(int o=8;o>0;o>>=1) sum+=__shfl_xor(sum,o);
    unsigned mask=(unsigned)__ballot(score==mx) & 0xFFFFu;
    int best=__builtin_ctz(mask);
    int tok=0;
    if(tid==0){
      tok=(int)cands[(size_t)j*topk+best];
      out_ids[j]=tok;
      out_conf[j]=mass[j]/sum;
    }
    prev=(int)__shfl(tok,0);
  }
}

// ---------------- host launchers ----------------
void launch_muse_rmsnorm_r(torch::Tensor x, torch::Tensor w, torch::Tensor out,
        int64_t R, int64_t N, double eps, int64_t centered){
  muse_rmsnorm_r_kernel<<<(int)R,1024,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), (int)R, (int)N, (float)eps, (int)centered);
}
void launch_muse_had512_r(torch::Tensor x, torch::Tensor signs, torch::Tensor out, int64_t R, int64_t N){
  int nb=(int)N/512;
  muse_had512_r_kernel<<<(int)R*nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      x.data_ptr<float>(), signs.data_ptr<float>(), out.data_ptr<float>(), (int)N, nb, (int)R);
}
void launch_muse_had2048_r(torch::Tensor x, torch::Tensor signs, torch::Tensor out, int64_t R, int64_t N){
  int nb=(int)N/2048;
  muse_had2048_r_kernel<<<(int)R*nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      x.data_ptr<float>(), signs.data_ptr<float>(), out.data_ptr<float>(), (int)N, nb, (int)R);
}
void launch_muse_cast_bf16(torch::Tensor x, torch::Tensor out, int64_t n){
  int nb=((int)n+255)/256;
  muse_cast_bf16_kernel<<<nb,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      x.data_ptr<float>(), (uint16_t*)out.data_ptr(), (int)n);
}
void launch_muse_logits_post(torch::Tensor logits, int64_t n, double mul, double cap){
  int nb=((int)n+255)/256;
  muse_logits_post_kernel<<<nb,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      logits.data_ptr<float>(), (int)n, (float)mul, (float)cap);
}
void launch_muse_kv_prep_mr(torch::Tensor kraw, torch::Tensor vraw, torch::Tensor inv_freq,
        torch::Tensor new_k, torch::Tensor new_v, torch::Tensor pos_dev,
        int64_t local, int64_t R, double eps){
  muse_kv_prep_mr_kernel<<<(int)R,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      kraw.data_ptr<float>(), vraw.data_ptr<float>(), inv_freq.data_ptr<float>(),
      (uint16_t*)new_k.data_ptr(), (uint16_t*)new_v.data_ptr(), pos_dev.data_ptr<int32_t>(),
      (int)local, (float)eps);
}
void launch_muse_kv_commit_mr(torch::Tensor new_k, torch::Tensor new_v,
        torch::Tensor kcache, torch::Tensor vcache, torch::Tensor pos_dev,
        int64_t local, int64_t P){
  if(P<=0) return;
  muse_kv_commit_mr_kernel<<<(int)P,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      (const uint16_t*)new_k.data_ptr(), (const uint16_t*)new_v.data_ptr(),
      (void*)kcache.data_ptr(), (void*)vcache.data_ptr(), pos_dev.data_ptr<int32_t>(),
      (int)local, (int)P);
}
void launch_muse_attn_mr(torch::Tensor qraw, torch::Tensor gate, torch::Tensor hist_k,
        torch::Tensor hist_v, torch::Tensor new_k, torch::Tensor new_v,
        torch::Tensor inv_freq, torch::Tensor out, torch::Tensor pos_dev,
        int64_t local, int64_t R, double eps, double qk_scale){
  auto stream=at::cuda::getCurrentCUDAStream().stream();
  #define MR_ATTN(R_) muse_attn_mr_kernel<R_><<<32,256,0,stream>>>( \
      qraw.data_ptr<float>(), gate.data_ptr<float>(), \
      (const uint16_t*)hist_k.data_ptr(), (const uint16_t*)hist_v.data_ptr(), \
      (const uint16_t*)new_k.data_ptr(), (const uint16_t*)new_v.data_ptr(), \
      inv_freq.data_ptr<float>(), out.data_ptr<float>(), pos_dev.data_ptr<int32_t>(), \
      (int)local, (float)eps, (float)qk_scale); return;
  if(R==2){ MR_ATTN(2) }
  if(R==4){ MR_ATTN(4) }
  if(R==8){ MR_ATTN(8) }
  #undef MR_ATTN
  TORCH_CHECK(false,"muse_attn_mr: bad R (need 2/4/8)");
}

void launch_muse_selector_walk(torch::Tensor gate, torch::Tensor unary,
        torch::Tensor cands, torch::Tensor mass, torch::Tensor pred_cb,
        torch::Tensor succ_cb, torch::Tensor anchor, torch::Tensor out_ids,
        torch::Tensor out_conf, int64_t K, int64_t topk, int64_t rank){
  muse_selector_walk_kernel<<<1,32,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      gate.data_ptr<float>(), unary.data_ptr<float>(), cands.data_ptr<int64_t>(),
      mass.data_ptr<float>(), (const uint16_t*)pred_cb.data_ptr(),
      (const uint16_t*)succ_cb.data_ptr(), anchor.data_ptr<int32_t>(),
      out_ids.data_ptr<int32_t>(), out_conf.data_ptr<float>(), (int)K, (int)topk, (int)rank);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("muse_dense_mr", &muse_dense_mr);
  m.def("muse_rmsnorm_r", &launch_muse_rmsnorm_r);
  m.def("muse_had512_r", &launch_muse_had512_r);
  m.def("muse_had2048_r", &launch_muse_had2048_r);
  m.def("muse_cast_bf16", &launch_muse_cast_bf16);
  m.def("muse_logits_post", &launch_muse_logits_post);
  m.def("muse_kv_prep_mr", &launch_muse_kv_prep_mr);
  m.def("muse_kv_commit_mr", &launch_muse_kv_commit_mr);
  m.def("muse_attn_mr", &launch_muse_attn_mr);
  m.def("muse_selector_walk", &launch_muse_selector_walk);
}
