// exp139 Nemotron-Cascade-3 native gfx1201 decode kernels:
// INT8 dense GEMV, BF16 exact GEMV, Mamba-2 conv/SSM/gated norm, GQA Split-KV-free
// warp attention (FP32 KV), router top-6, Col128 T=64 LDS64 expert GEMV (2.5/3.0 bpw),
// INT5 row-symmetric lm_head GEMV, embedding lookup, RMSNorm/ReLU^2 glue.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define DEV_INLINE __device__ __forceinline__
DEV_INLINE float bf2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; return __uint_as_float(u); }
DEV_INLINE float h2f(uint16_t b){ __half h=*reinterpret_cast<__half*>(&b); return __half2float(h); }
DEV_INLINE uint16_t f2bf(float x){ uint32_t u=__float_as_uint(x); u=(u+0x7FFFu+((u>>16)&1u))>>16; return (uint16_t)u; }

__global__ void __launch_bounds__(256) embed_lookup_kernel(const int64_t* __restrict__ tok,
        const uint16_t* __restrict__ emb, float* __restrict__ out, int H){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=H) return;
  int64_t r=tok[0];
  out[i]=bf2f(emb[r*(int64_t)H+i]);
}

__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x,
        const float* __restrict__ w, float* __restrict__ y, int N, float eps){
  __shared__ float s[256];
  int tid=threadIdx.x; float ss=0.f;
  for(int i=tid;i<N;i+=256) ss+=x[i]*x[i];
  s[tid]=ss; __syncthreads();
  for(int off=128;off>0;off>>=1){ if(tid<off) s[tid]+=s[tid+off]; __syncthreads(); }
  float rstd=rsqrtf(s[0]/N+eps);
  for(int i=tid;i<N;i+=256) y[i]=x[i]*rstd*w[i];
}

__global__ void __launch_bounds__(256) int8_gemv_kernel(const int8_t* __restrict__ q,
        const uint16_t* __restrict__ scale, const float* __restrict__ x,
        float* __restrict__ y, int M, int N, int yoff){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp; if(row>=M) return;
  const uint2* q8=reinterpret_cast<const uint2*>(q+(int64_t)row*N);
  const float4* x4=reinterpret_cast<const float4*>(x);
  int ng=N>>3;
  float acc=0.f;
  for(int g=lane;g<ng;g+=32){
    uint2 c=q8[g];
    float4 xa=x4[g*2], xb=x4[g*2+1];
    uint32_t a0=c.x, a1=c.y;
    acc=fmaf((float)(int8_t)(a0&0xFFu), xa.x, acc);
    acc=fmaf((float)(int8_t)((a0>>8)&0xFFu), xa.y, acc);
    acc=fmaf((float)(int8_t)((a0>>16)&0xFFu), xa.z, acc);
    acc=fmaf((float)(int8_t)((a0>>24)&0xFFu), xa.w, acc);
    acc=fmaf((float)(int8_t)(a1&0xFFu), xb.x, acc);
    acc=fmaf((float)(int8_t)((a1>>8)&0xFFu), xb.y, acc);
    acc=fmaf((float)(int8_t)((a1>>16)&0xFFu), xb.z, acc);
    acc=fmaf((float)(int8_t)((a1>>24)&0xFFu), xb.w, acc);
  }
  for(int off=16;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if(lane==0) y[yoff+row]=acc*h2f(scale[row]);
}

__global__ void __launch_bounds__(256) bf16_gemv_kernel(const uint16_t* __restrict__ w,
        const float* __restrict__ x, float* __restrict__ y, int M, int N, int yoff){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp; if(row>=M) return;
  const uint2* w4=reinterpret_cast<const uint2*>(w+(int64_t)row*N);
  const float4* x4=reinterpret_cast<const float4*>(x);
  int ng=N>>2;
  float acc=0.f;
  for(int g=lane;g<ng;g+=32){
    uint2 c=w4[g];
    float4 xv=x4[g];
    acc=fmaf(bf2f((uint16_t)(c.x&0xFFFFu)), xv.x, acc);
    acc=fmaf(bf2f((uint16_t)(c.x>>16)), xv.y, acc);
    acc=fmaf(bf2f((uint16_t)(c.y&0xFFFFu)), xv.z, acc);
    acc=fmaf(bf2f((uint16_t)(c.y>>16)), xv.w, acc);
  }
  for(int off=16;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if(lane==0) y[yoff+row]=acc;
}

__global__ void __launch_bounds__(256) relu2_inplace_kernel(float* __restrict__ x, int N){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N) return;
  float v=x[i]; v=v>0.f?v:0.f; x[i]=v*v;
}

__global__ void __launch_bounds__(256) add_inplace_kernel(float* __restrict__ a,
        const float* __restrict__ b, int N){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N) return;
  a[i]+=b[i];
}

// ---------------- Mamba-2 decode ----------------
__global__ void __launch_bounds__(256) mamba_conv_kernel(const float* __restrict__ bc,
        float* __restrict__ state, const float* __restrict__ w, const float* __restrict__ bias,
        float* __restrict__ out, int C){
  int c=blockIdx.x*blockDim.x+threadIdx.x; if(c>=C) return;
  float* st=state+(int64_t)c*4;
  float s1=st[1],s2=st[2],s3=st[3]; float nv=bc[c];
  st[0]=s1; st[1]=s2; st[2]=s3; st[3]=nv;
  const float* wc=w+(int64_t)c*4;
  float v=bias[c]+s1*wc[0]+s2*wc[1]+s3*wc[2]+nv*wc[3];
  out[c]=v/(1.f+expf(-v));
}

__global__ void __launch_bounds__(64) mamba_ssm_kernel(const float* __restrict__ conv_out,
        const float* __restrict__ dt_raw, const float* __restrict__ dt_bias,
        const float* __restrict__ A_log, const float* __restrict__ D,
        float* __restrict__ state, float* __restrict__ y){
  int h=blockIdx.x; int d=threadIdx.x;
  float xdt=dt_raw[h]+dt_bias[h];
  float sp=xdt>20.f?xdt:(xdt<-20.f?expf(xdt):log1pf(expf(xdt)));
  if(sp<0.f) sp=0.f;
  float A=-expf(A_log[h]);
  float dA=expf(A*sp);
  int g=h>>3;
  float u=conv_out[h*64+d];
  float acc=0.f;
  float* st=state+((int64_t)h*64+d)*128;
  const float* B=conv_out+4096+g*128;
  const float* C=conv_out+5120+g*128;
  float udt=u*sp;
  for(int n=0;n<128;n++){
    float v=st[n]*dA + udt*B[n];
    st[n]=v;
    acc+=v*C[n];
  }
  y[h*64+d]=acc+D[h]*u;
}

__global__ void __launch_bounds__(256) rmsnorm_gated_kernel(const float* __restrict__ y,
        const float* __restrict__ gate, const float* __restrict__ w,
        float* __restrict__ out, int D, int group, float eps){
  int g=blockIdx.x; int tid=threadIdx.x;
  int base=g*group;
  __shared__ float s[256];
  float ss=0.f;
  for(int j=tid;j<group;j+=256){
    int i=base+j; float gv=gate[i]; float sil=gv/(1.f+expf(-gv));
    float v=y[i]*sil; ss+=v*v;
  }
  s[tid]=ss; __syncthreads();
  for(int off=128;off>0;off>>=1){ if(tid<off) s[tid]+=s[tid+off]; __syncthreads(); }
  float rstd=rsqrtf(s[0]/group+eps);
  for(int j=tid;j<group;j+=256){
    int i=base+j; float gv=gate[i]; float sil=gv/(1.f+expf(-gv));
    out[i]=y[i]*sil*rstd*w[i];
  }
}

// ---------------- Attention decode (FP32 KV) ----------------
__global__ void __launch_bounds__(256) kv_append_kernel(const float* __restrict__ k,
        const float* __restrict__ v, float* __restrict__ kc, float* __restrict__ vc,
        const int32_t* __restrict__ pos_ptr, int max_seq){
  int i=threadIdx.x; if(i>=256) return;
  int pos=pos_ptr[0];
  int head=i>>7, d=i&127;
  int64_t off=((int64_t)head*max_seq+pos)*128+d;
  kc[off]=k[i]; vc[off]=v[i];
}

#define ATTN_NS 32
#define ATTN_TILE 32

__global__ void __launch_bounds__(512) attention_decode_kernel(const float* __restrict__ q,
        const float* __restrict__ kc, const float* __restrict__ vc,
        float* __restrict__ out, float* __restrict__ part, float* __restrict__ pm,
        float* __restrict__ pl, const int32_t* __restrict__ pos_ptr, int max_seq){
  int bid=blockIdx.x;
  int kvh=bid/ATTN_NS;
  int split=bid%ATTN_NS;
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int h=kvh*16+warp;
  int pos=pos_ptr[0];
  int total=pos+1;
  int chunk=(total+ATTN_NS-1)/ATTN_NS;
  int t0=split*chunk;
  int t1=total<t0+chunk?total:t0+chunk;
  int d0=lane, d1=lane+32, d2=lane+64, d3=lane+96;
  float q0=q[h*128+d0], q1=q[h*128+d1], q2=q[h*128+d2], q3=q[h*128+d3];
  float m=-1e30f, l=0.f, a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  __shared__ float sk[ATTN_TILE][128];
  __shared__ float sv[ATTN_TILE][128];
  const float inv=0.08838834764831845f;
  for(int base=t0; base<t1; base+=ATTN_TILE){
    int n=ATTN_TILE<t1-base?ATTN_TILE:t1-base;
    int ne=n*128;
    for(int i=tid;i<ne;i+=512){
      int tt=i>>7, dd=i&127;
      int64_t off=((int64_t)kvh*max_seq+(base+tt))*128+dd;
      sk[tt][dd]=kc[off];
      sv[tt][dd]=vc[off];
    }
    __syncthreads();
    for(int tt=0; tt<n; tt++){
      float dot=q0*sk[tt][d0]+q1*sk[tt][d1]+q2*sk[tt][d2]+q3*sk[tt][d3];
      for(int off=16;off>0;off>>=1) dot+=__shfl_xor(dot,off);
      float sc=dot*inv;
      float mn=fmaxf(m,sc);
      float alpha=expf(m-mn);
      float p=expf(sc-mn);
      l=l*alpha+p;
      a0=a0*alpha+p*sv[tt][d0]; a1=a1*alpha+p*sv[tt][d1];
      a2=a2*alpha+p*sv[tt][d2]; a3=a3*alpha+p*sv[tt][d3];
      m=mn;
    }
    __syncthreads();
  }
  float* pp=part+((int64_t)h*ATTN_NS+split)*128;
  pp[d0]=a0; pp[d1]=a1; pp[d2]=a2; pp[d3]=a3;
  if(lane==0){ pm[h*ATTN_NS+split]=m; pl[h*ATTN_NS+split]=l; }
}

__global__ void __launch_bounds__(128) attention_combine_kernel(const float* __restrict__ part,
        const float* __restrict__ pm, const float* __restrict__ pl, float* __restrict__ out){
  int h=blockIdx.x; int d=threadIdx.x;
  float mg=-1e30f;
  for(int sp=0;sp<ATTN_NS;sp++){ float mm=pm[h*ATTN_NS+sp]; if(mm>mg) mg=mm; }
  float lsum=0.f, asum=0.f;
  for(int sp=0;sp<ATTN_NS;sp++){
    float mm=pm[h*ATTN_NS+sp];
    float w=mm<=-1e29f?0.f:expf(mm-mg);
    lsum+=pl[h*ATTN_NS+sp]*w;
    asum+=part[((int64_t)h*ATTN_NS+sp)*128+d]*w;
  }
  out[h*128+d]=asum/(lsum+1e-20f);
}

// ---------------- INT4 KV cache (128K context) ----------------
__global__ void __launch_bounds__(64) kv_append_int4_kernel(const float* __restrict__ k,
        const float* __restrict__ v, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
        float* __restrict__ ks, float* __restrict__ vs,
        const int32_t* __restrict__ pos_ptr, int max_seq){
  int head=blockIdx.x; int d=threadIdx.x; int pos=pos_ptr[0];
  __shared__ float sk[64], sv[64];
  int d0=d*2, d1=d*2+1;
  float k0=k[head*128+d0], k1=k[head*128+d1];
  float v0=v[head*128+d0], v1=v[head*128+d1];
  sk[d]=fmaxf(fabsf(k0),fabsf(k1)); sv[d]=fmaxf(fabsf(v0),fabsf(v1));
  __syncthreads();
  for(int off=32;off>0;off>>=1){
    if(d<off){ sk[d]=fmaxf(sk[d],sk[d+off]); sv[d]=fmaxf(sv[d],sv[d+off]); }
    __syncthreads();
  }
  float scale_k=fmaxf(sk[0]/7.0f,1e-12f), scale_v=fmaxf(sv[0]/7.0f,1e-12f);
  auto qz=[&](float x,float s)->int{ int q=(int)lrintf(x/s); return max(-7,min(7,q)); };
  int qk0=qz(k0,scale_k), qk1=qz(k1,scale_k);
  int qv0=qz(v0,scale_v), qv1=qz(v1,scale_v);
  int64_t base=((int64_t)head*max_seq+pos)*64;
  kc[base+d]=(uint8_t)((qk0 & 0xF) | ((qk1 & 0xF)<<4));
  vc[base+d]=(uint8_t)((qv0 & 0xF) | ((qv1 & 0xF)<<4));
  if(d==0){ ks[(int64_t)head*max_seq+pos]=scale_k; vs[(int64_t)head*max_seq+pos]=scale_v; }
}

__global__ void __launch_bounds__(32) attention_int4_kernel(const float* __restrict__ q,
        const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
        const float* __restrict__ ks, const float* __restrict__ vs,
        float* __restrict__ out, const int32_t* __restrict__ pos_ptr, int max_seq){
  int h=blockIdx.x; int lane=threadIdx.x; int pos=pos_ptr[0];
  int kvh=h>>4;
  int d0=lane, d1=lane+32, d2=lane+64, d3=lane+96;
  float q0=q[h*128+d0], q1=q[h*128+d1], q2=q[h*128+d2], q3=q[h*128+d3];
  float m=-1e30f, l=0.f, a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  const float inv=0.08838834764831845f;
  for(int t=0;t<=pos;t++){
    int64_t base=((int64_t)kvh*max_seq+t)*64;
    float sk=ks[(int64_t)kvh*max_seq+t], sv=vs[(int64_t)kvh*max_seq+t];
    auto uq=[&](const uint8_t* c,int d)->float{
      uint8_t b=c[d>>1]; int nib=(d&1)?((b>>4)&0xF):(b&0xF);
      if(nib>=8) nib-=16; return (float)nib;
    };
    float dot=q0*uq(kc+base,d0)+q1*uq(kc+base,d1)+q2*uq(kc+base,d2)+q3*uq(kc+base,d3);
    dot*=sk;
    for(int off=16;off>0;off>>=1) dot+=__shfl_xor(dot,off);
    float sc=dot*inv;
    float mn=fmaxf(m,sc); float alpha=expf(m-mn); float p=expf(sc-mn);
    l=l*alpha+p;
    a0=a0*alpha+p*uq(vc+base,d0)*sv; a1=a1*alpha+p*uq(vc+base,d1)*sv;
    a2=a2*alpha+p*uq(vc+base,d2)*sv; a3=a3*alpha+p*uq(vc+base,d3)*sv;
    m=mn;
  }
  float invl=1.f/l;
  out[h*128+d0]=a0*invl; out[h*128+d1]=a1*invl;
  out[h*128+d2]=a2*invl; out[h*128+d3]=a3*invl;
}

// ---------------- router ----------------
__global__ void __launch_bounds__(256) router_logits_kernel(const float* __restrict__ gw,
        const float* __restrict__ x, float* __restrict__ logits, int H){
  int e=blockIdx.x; int tid=threadIdx.x;
  const float* wr=gw+(int64_t)e*H;
  float acc=0.f;
  for(int k=tid;k<H;k+=256) acc+=wr[k]*x[k];
  __shared__ float s[256];
  s[tid]=acc; __syncthreads();
  for(int off=128;off>0;off>>=1){ if(tid<off) s[tid]+=s[tid+off]; __syncthreads(); }
  if(tid==0) logits[e]=s[0];
}

__global__ void __launch_bounds__(128) router_topk_kernel(const float* __restrict__ logits,
        const float* __restrict__ bias, int32_t* __restrict__ idx, float* __restrict__ weights){
  __shared__ float sv[128];
  __shared__ int32_t si[128];
  __shared__ int32_t sel[6];
  __shared__ float sw[6];
  int tid=threadIdx.x;
  float l=logits[tid];
  float sc=1.f/(1.f+expf(-l));
  float ch=sc+bias[tid];
  int used=0;
  for(int k=0;k<6;k++){
    float v=used?-1e30f:ch;
    int ii=tid;
    #pragma unroll
    for(int off=16;off>0;off>>=1){
      float ov=__shfl_xor(v,off); int oi=__shfl_xor(ii,off);
      if(ov>v || (ov==v && oi<ii)){ v=ov; ii=oi; }
    }
    if((tid&31)==0){ sv[tid>>5]=v; si[tid>>5]=ii; }
    __syncthreads();
    if(tid<32){
      float v2=(tid<4)?sv[tid]:-1e30f;
      int i2=(tid<4)?si[tid]:0x7fffffff;
      #pragma unroll
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_xor(v2,off); int oi=__shfl_xor(i2,off);
        if(ov>v2 || (ov==v2 && oi<i2)){ v2=ov; i2=oi; }
      }
      if(tid==0) sel[k]=i2;
    }
    __syncthreads();
    if(tid==sel[k]){ used=1; sw[k]=sc; }
  }
  __syncthreads();
  if(tid==0){
    float wsum=0.f;
    for(int k=0;k<6;k++) wsum+=sw[k];
    float inv=2.5f/(wsum+1e-20f);
    for(int k=0;k<6;k++){ idx[k]=sel[k]; weights[k]=sw[k]*inv; }
  }
}

// ---------------- Col128 T=64 expert GEMV (LDS64 direct pair table) ----------------
DEV_INLINE uint32_t ds_prev(uint32_t v, int prev_lane){
  return (uint32_t)__builtin_amdgcn_ds_bpermute((prev_lane<<2), v);
}

template<int K,int L>
DEV_INLINE void col128_dot_body(const uint32_t* __restrict__ prow, const float* __restrict__ xrot,
        const uint32_t* __restrict__ s_tab, float* __restrict__ part,
        int tr, int seg, int sk, int ncg, int M, int lane16, int prev_lane, int slot, int N){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr uint32_t MASKBP=(1u<<BP)-1u;
  float acc[8];
  #pragma unroll
  for(int i=0;i<8;i++) acc[i]=0.f;
  int base=ncg/sk, rem=ncg-base*sk;
  int cg0=seg*base+(seg<rem?seg:rem);
  int cg1=cg0+base+(seg<rem?1:0);
  for(int cg=cg0; cg<cg1; cg++){
    const uint32_t* p=prow+((size_t)cg*16+lane16)*K;
    uint32_t w[K], pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) w[j]=p[j];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=ds_prev(w[j],prev_lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      int bit=c*BP, wi=bit>>5, off=bit&31;
      uint32_t segv=w[wi]>>off;
      if(off && wi+1<K) segv|=w[wi+1]<<(32-off);
      segv&=MASKBP;
      uint32_t prev=pw[wi]>>off;
      if(off && wi+1<K) prev|=pw[wi+1]<<(32-off);
      prev&=MASKBP;
      uint32_t bits32=(segv<<L)|(prev>>(BP-L));
      float xe=xrot[slot*N+cg*8+c];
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
  int row0=tr*128+lane16*8;
  float* po=part+((size_t)(slot*sk+seg)*M)+row0;
  #pragma unroll
  for(int i=0;i<8;i++) po[i]=acc[i];
}

DEV_INLINE uint64_t extract_bits_w(const uint32_t* w, int nwords, int bit, int width){
  int wi=bit>>5, off=bit&31;
  uint64_t v=(wi<nwords)?((uint64_t)w[wi]>>off):0ULL;
  if(wi+1<nwords) v|=((uint64_t)w[wi+1])<<(32-off);
  return v&((1ULL<<width)-1ULL);
}

DEV_INLINE uint32_t emit_hash_u32(uint32_t W, const uint16_t* __restrict__ lut){
  uint32_t h = W * 0x2C1B3C6Du;
  h ^= h >> 16;
  uint32_t b0 = (h >> 24) & 0xFFu;
  uint32_t b1 = (h >> 16) & 0xFFu;
  uint32_t m0 = ((b0 & 127u) << 3) | ((h >> 13) & 7u);
  uint32_t m1 = ((b1 & 127u) << 3) | ((h >> 10) & 7u);
  uint32_t v0 = (uint32_t)lut[m0] ^ ((b0 & 0x80u) ? 0x8000u : 0u);
  uint32_t v1 = (uint32_t)lut[m1] ^ ((b1 & 0x80u) ? 0x8000u : 0u);
  return v0 | (v1 << 16);
}

DEV_INLINE uint64_t extract_bits_u16(const uint16_t* __restrict__ p, int nwords, int bit, int width){
  int wi=bit>>4, off=bit&15;
  uint64_t v=(wi<nwords)?((uint64_t)p[wi]>>off):0ULL;
  if(wi+1<nwords) v|=((uint64_t)p[wi+1])<<(16-off);
  if(wi+2<nwords) v|=((uint64_t)p[wi+2])<<(32-off);
  return v&((1ULL<<width)-1ULL);
}

template<int K0,int K1,int L>
DEV_INLINE void col128_dot_body_frac(const uint16_t* __restrict__ prow, const float* __restrict__ xrot,
        const uint16_t* __restrict__ lut, float* __restrict__ part,
        int tr, int seg, int sk, int ncg, int M, int lane16, int prev_lane, int slot, int N){
  constexpr int LW=K0+K1;
  constexpr int SB=2*LW;
  float acc[8];
  #pragma unroll
  for(int i=0;i<8;i++) acc[i]=0.f;
  int base=ncg/sk, rem=ncg-base*sk;
  int cg0=seg*base+(seg<rem?seg:rem);
  int cg1=cg0+base+(seg<rem?1:0);
  for(int cg=cg0; cg<cg1; cg++){
    const uint16_t* p=prow+((size_t)cg*16+lane16)*LW;
    uint16_t w[LW];
    #pragma unroll
    for(int j=0;j<LW;j++) w[j]=p[j];
    #pragma unroll
    for(int c=0;c<8;c++){
      uint64_t segv=extract_bits_u16(w,LW,c*SB,SB);
      uint32_t top=(uint32_t)extract_bits_u16(w,LW,c*SB+SB-L,L);
      uint32_t prev=ds_prev(top,prev_lane);
      uint64_t bits=(segv<<L)|prev;
      float xe=xrot[slot*N+cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        int kt=(sl&1)?K1:K0;
        uint32_t mask=(1u<<(L+kt))-1u;
        uint32_t Wd=(uint32_t)(bits&mask);
        bits>>=kt;
        uint32_t wb=emit_hash_u32(Wd,lut);
        __half2 hv=*reinterpret_cast<const __half2*>(&wb);
        float2 f=__half22float2(hv);
        acc[sl*2+0]=fmaf(f.x,xe,acc[sl*2+0]);
        acc[sl*2+1]=fmaf(f.y,xe,acc[sl*2+1]);
      }
    }
  }
  int row0=tr*128+lane16*8;
  float* po=part+((size_t)(slot*sk+seg)*M)+row0;
  #pragma unroll
  for(int i=0;i<8;i++) po[i]=acc[i];
}

template<int K,int L>
DEV_INLINE void col128_dot_body_g(const uint32_t* __restrict__ prow, const float* __restrict__ xrot,
        const uint16_t* __restrict__ lut, float* __restrict__ part,
        int tr, int seg, int sk, int ncg, int M, int lane16, int prev_lane, int slot, int N){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  float acc[8];
  #pragma unroll
  for(int i=0;i<8;i++) acc[i]=0.f;
  int base=ncg/sk, rem=ncg-base*sk;
  int cg0=seg*base+(seg<rem?seg:rem);
  int cg1=cg0+base+(seg<rem?1:0);
  for(int cg=cg0; cg<cg1; cg++){
    const uint32_t* p=prow+((size_t)cg*16+lane16)*K;
    uint32_t w[K], pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) w[j]=p[j];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=ds_prev(w[j],prev_lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint64_t segv=extract_bits_w(w,K,c*BP,BP);
      uint64_t prev=extract_bits_w(pw,K,c*BP,BP);
      uint64_t bits=(segv<<L)|(prev>>(BP-L));
      float xe=xrot[slot*N+cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd=(uint32_t)((bits>>(sl*K))&(uint64_t)WMASK);
        uint32_t wb=emit_hash_u32(Wd,lut);
        __half2 hv=*reinterpret_cast<const __half2*>(&wb);
        float2 f=__half22float2(hv);
        acc[sl*2+0]=fmaf(f.x,xe,acc[sl*2+0]);
        acc[sl*2+1]=fmaf(f.y,xe,acc[sl*2+1]);
      }
    }
  }
  int row0=tr*128+lane16*8;
  float* po=part+((size_t)(slot*sk+seg)*M)+row0;
  #pragma unroll
  for(int i=0;i<8;i++) po[i]=acc[i];
}

__global__ void __launch_bounds__(128) col128_dot_kernel(const uint16_t* __restrict__ packed_all,
        const int64_t* __restrict__ offs, const int32_t* __restrict__ idx,
        const int32_t* __restrict__ karr, const int32_t* __restrict__ k2arr,
        const int32_t* __restrict__ larr,
        const float* __restrict__ xrot, float* __restrict__ part,
        int ntr, int ncg, int M, int sk, int N, const uint32_t* __restrict__ tab,
        const uint16_t* __restrict__ lut){
  __shared__ uint32_t s_tab[16384];
  int tid=threadIdx.x;
  for(int i=tid;i<16384;i+=128) s_tab[i]=tab[i];
  __syncthreads();
  int lane=tid&31, group=tid>>4; // 8 half-warp groups
  int lane16=tid&15;
  int half=lane&16;
  int prev_lane=half | ((lane16-1)&15);
  int total=6*ntr*sk;
  for(int work=blockIdx.x*8+group; work<total; work+=gridDim.x*8){
    int slot=work/(ntr*sk);
    int rem=work-slot*ntr*sk;
    int tr=rem/sk, seg=rem-tr*sk;
    int e=idx[slot];
    int k=karr[e]; int k2=k2arr[e];
    if(k2!=0){
      const uint16_t* prow=(const uint16_t*)(packed_all + offs[e]) + (size_t)tr*ncg*16*(k+k2);
      if(k==4 && k2==5) col128_dot_body_frac<4,5,10>(prow,xrot,lut,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
      else              col128_dot_body_frac<5,6,10>(prow,xrot,lut,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
    } else {
      const uint32_t* prow=(const uint32_t*)(packed_all + offs[e]) + (size_t)tr*ncg*16*k;
      if(k==4)      col128_dot_body<4,10>(prow,xrot,s_tab,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
      else if(k==5) col128_dot_body<5,9>(prow,xrot,s_tab,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
      else if(k==6) col128_dot_body<6,8>(prow,xrot,s_tab,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
      else if(k==7) col128_dot_body_g<7,8>(prow,xrot,lut,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
      else          col128_dot_body_g<8,8>(prow,xrot,lut,part,tr,seg,sk,ncg,M,lane16,prev_lane,slot,N);
    }
  }
}

__global__ void __launch_bounds__(128) col128_prep_x_kernel(const float* __restrict__ x,
        const float* __restrict__ din, const uint16_t* __restrict__ sv_all,
        const int32_t* __restrict__ idx, float* __restrict__ xrot, int N, int per_slot){
  int nblk=N/128;
  int slot=blockIdx.x/nblk;
  int blk=blockIdx.x-slot*nblk;
  int tid=threadIdx.x;
  int e=idx[slot];
  int i=blk*128+tid;
  __shared__ float s[128];
  s[tid]=x[(per_slot?slot*N:0)+i]*din[i];
  __syncthreads();
  for(int h=1;h<128;h<<=1){
    float a=s[tid]; float b=s[tid^h];
    __syncthreads();
    s[tid]=(tid&h)?(b-a):(a+b);
    __syncthreads();
  }
  float sv=h2f(sv_all[(int64_t)e*N+i]);
  xrot[slot*N+i]=s[tid]*0.08838834764831845f*sv;
}

__global__ void __launch_bounds__(128) col128_row_transform_kernel(const float* __restrict__ part,
        const uint16_t* __restrict__ su_all, const float* __restrict__ delta_all,
        const int32_t* __restrict__ idx, const float* __restrict__ dout,
        const float* __restrict__ weights, float* __restrict__ out,
        int M, int sk, int mode, int active_M, int out_stride, int ntr){
  int slot=blockIdx.x/ntr;
  int tr=blockIdx.x-slot*ntr;
  int tid=threadIdx.x;
  int e=idx[slot];
  int m=tr*128+tid;
  float z=0.f;
  for(int seg=0;seg<sk;seg++) z+=part[((size_t)(slot*sk+seg)*M)+m];
  z*=delta_all[e]*h2f(su_all[(int64_t)e*M+m]);
  __shared__ float s[128];
  s[tid]=z;
  __syncthreads();
  for(int h=1;h<128;h<<=1){
    float a=s[tid]; float b=s[tid^h];
    __syncthreads();
    s[tid]=(tid&h)?(b-a):(a+b);
    __syncthreads();
  }
  float y=s[tid]*0.08838834764831845f*dout[m];
  if(mode==0){
    if(m<active_M){ float v=y>0.f?y:0.f; out[slot*out_stride+m]=v*v; }
    else out[slot*out_stride+m]=0.f;
  } else {
    out[slot*out_stride+m]=y;
  }
}

__global__ void __launch_bounds__(256) moe_reduce_kernel(const float* __restrict__ shared_out,
        const float* __restrict__ ye, const float* __restrict__ weights,
        float* __restrict__ out, int M){
  int m=blockIdx.x*blockDim.x+threadIdx.x; if(m>=M) return;
  float v=shared_out[m];
  #pragma unroll
  for(int s=0;s<6;s++) v+=weights[s]*ye[(size_t)s*M+m];
  out[m]=v;
}

// ---------------- Col128 dequant to W' [N,M] BF16 for pure-BF16 prefill ----------------
DEV_INLINE uint16_t f32_to_bf16_bits(float f){
  uint32_t u=__float_as_uint(f); u+=0x7FFFu+((u>>16)&1u); return (uint16_t)(u>>16);
}

template<int K,int L>
DEV_INLINE void col128_dequant_body(const uint16_t* __restrict__ packed,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        const uint16_t* __restrict__ sv, uint16_t* __restrict__ outT,
        const uint32_t* __restrict__ s_tab, int tr, int cg, int ncg, int M, int N,
        int lane16, int prev_lane, float delta){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr uint32_t MASKBP=(1u<<BP)-1u;
  const uint32_t* p=(const uint32_t*)(packed + ((size_t)tr*ncg+cg)*16*2*K + (size_t)lane16*2*K);
  uint32_t w[K], pw[K];
  #pragma unroll
  for(int j=0;j<K;j++) w[j]=p[j];
  #pragma unroll
  for(int j=0;j<K;j++) pw[j]=ds_prev(w[j],prev_lane);
  int row0=tr*128+lane16*8;
  float suv[8], dov[8];
  #pragma unroll
  for(int i=0;i<8;i++){ suv[i]=h2f(su[row0+i]); dov[i]=dout[row0+i]; }
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    int bit=c*BP, wi=bit>>5, off=bit&31;
    uint32_t segv=w[wi]>>off;
    if(off && wi+1<K) segv|=w[wi+1]<<(32-off);
    segv&=MASKBP;
    uint32_t prev=pw[wi]>>off;
    if(off && wi+1<K) prev|=pw[wi+1]<<(32-off);
    prev&=MASKBP;
    uint32_t bits32=(segv<<L)|(prev>>(BP-L));
    float b[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd=(bits32>>(sl*K))&WMASK;
      uint32_t wb=s_tab[Wd];
      __half2 hv=*reinterpret_cast<const __half2*>(&wb);
      float2 f=__half22float2(hv);
      b[sl*2+0]=f.x*suv[sl*2+0];
      b[sl*2+1]=f.y*suv[sl*2+1];
    }
    #pragma unroll
    for(int h=1;h<8;h<<=1){
      #pragma unroll
      for(int i=0;i<8;i++){
        if((i&h)==0){
          float u=b[i], v=b[i|h];
          b[i]=u+v; b[i|h]=u-v;
        }
      }
    }
    #pragma unroll
    for(int st=0;st<4;st++){
      int xm=1<<st;
      #pragma unroll
      for(int i=0;i<8;i++){
        float oth=__shfl_xor(b[i],xm);
        float u=b[i];
        b[i]=(lane16 & xm)?(oth-u):(u+oth);
      }
    }
    float svf=h2f(sv[col0+c]);
    #pragma unroll
    for(int i=0;i<8;i++){
      outT[(size_t)(col0+c)*M+row0+i]=f32_to_bf16_bits(b[i]*0.08838834764831845f*dov[i]*svf*delta);
    }
  }
}

template<int K,int L>
DEV_INLINE void col128_dequant_body_g(const uint16_t* __restrict__ packed,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        const uint16_t* __restrict__ sv, uint16_t* __restrict__ outT,
        const uint32_t* __restrict__ gtab, int tr, int cg, int ncg, int M, int N,
        int lane16, int prev_lane, float delta){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  const uint32_t* p=(const uint32_t*)(packed + ((size_t)tr*ncg+cg)*16*2*K + (size_t)lane16*2*K);
  uint32_t w[K], pw[K];
  #pragma unroll
  for(int j=0;j<K;j++) w[j]=p[j];
  #pragma unroll
  for(int j=0;j<K;j++) pw[j]=ds_prev(w[j],prev_lane);
  int row0=tr*128+lane16*8;
  float suv[8], dov[8];
  #pragma unroll
  for(int i=0;i<8;i++){ suv[i]=h2f(su[row0+i]); dov[i]=dout[row0+i]; }
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint64_t segv=extract_bits_w(w,K,c*BP,BP);
    uint64_t prev=extract_bits_w(pw,K,c*BP,BP);
    uint64_t bits=(segv<<L)|(prev>>(BP-L));
    float b[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd=(uint32_t)((bits>>(sl*K))&(uint64_t)WMASK);
      uint32_t wb=gtab[Wd];
      __half2 hv=*reinterpret_cast<const __half2*>(&wb);
      float2 f=__half22float2(hv);
      b[sl*2+0]=f.x*suv[sl*2+0];
      b[sl*2+1]=f.y*suv[sl*2+1];
    }
    #pragma unroll
    for(int h=1;h<8;h<<=1){
      #pragma unroll
      for(int i=0;i<8;i++){
        if((i&h)==0){ float u=b[i], v=b[i|h]; b[i]=u+v; b[i|h]=u-v; }
      }
    }
    #pragma unroll
    for(int st=0;st<4;st++){
      int xm=1<<st;
      #pragma unroll
      for(int i=0;i<8;i++){
        float oth=__shfl_xor(b[i],xm);
        float u=b[i];
        b[i]=(lane16 & xm)?(oth-u):(u+oth);
      }
    }
    float svf=h2f(sv[col0+c]);
    #pragma unroll
    for(int i=0;i<8;i++){
      outT[(size_t)(col0+c)*M+row0+i]=f32_to_bf16_bits(b[i]*0.08838834764831845f*dov[i]*svf*delta);
    }
  }
}

template<int K0,int K1,int L>
DEV_INLINE void col128_dequant_body_frac(const uint16_t* __restrict__ packed,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        const uint16_t* __restrict__ sv, uint16_t* __restrict__ outT,
        const uint32_t* __restrict__ gtab, int tr, int cg, int ncg, int M, int N,
        int lane16, int prev_lane, float delta){
  constexpr int LW=K0+K1; constexpr int SB=2*LW;
  const uint16_t* p=packed+((size_t)tr*ncg+cg)*16*LW+(size_t)lane16*LW;
  uint16_t w[LW];
  #pragma unroll
  for(int j=0;j<LW;j++) w[j]=p[j];
  int row0=tr*128+lane16*8;
  float suv[8], dov[8];
  #pragma unroll
  for(int i=0;i<8;i++){ suv[i]=h2f(su[row0+i]); dov[i]=dout[row0+i]; }
  int col0=cg*8;
  #pragma unroll
  for(int c=0;c<8;c++){
    uint64_t segv=extract_bits_u16(w,LW,c*SB,SB);
    uint32_t top=(uint32_t)extract_bits_u16(w,LW,c*SB+SB-L,L);
    uint32_t prev=ds_prev(top,prev_lane);
    uint64_t bits=(segv<<L)|prev;
    float b[8];
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      int kt=(sl&1)?K1:K0;
      uint32_t mask=(1u<<(L+kt))-1u;
      uint32_t Wd=(uint32_t)(bits&mask); bits>>=kt;
      uint32_t wb=gtab[Wd];
      __half2 hv=*reinterpret_cast<const __half2*>(&wb);
      float2 f=__half22float2(hv);
      b[sl*2+0]=f.x*suv[sl*2+0]; b[sl*2+1]=f.y*suv[sl*2+1];
    }
    #pragma unroll
    for(int h=1;h<8;h<<=1){
      #pragma unroll
      for(int i=0;i<8;i++){ if((i&h)==0){ float u=b[i],v=b[i|h]; b[i]=u+v; b[i|h]=u-v; } }
    }
    #pragma unroll
    for(int st=0;st<4;st++){
      int xm=1<<st;
      #pragma unroll
      for(int i=0;i<8;i++){
        float oth=__shfl_xor(b[i],xm); float u=b[i];
        b[i]=(lane16 & xm)?(oth-u):(u+oth);
      }
    }
    float svf=h2f(sv[col0+c]);
    #pragma unroll
    for(int i=0;i<8;i++) outT[(size_t)(col0+c)*M+row0+i]=f32_to_bf16_bits(b[i]*0.08838834764831845f*dov[i]*svf*delta);
  }
}

template<int K0,int K1,int L>
__global__ void __launch_bounds__(256) dequant_col128_wprime_frac_kernel(const uint16_t* __restrict__ packed,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        const uint16_t* __restrict__ sv, uint16_t* __restrict__ outT,
        int M, int N, float delta, const uint32_t* __restrict__ gtab){
  int tid=threadIdx.x;
  int lane16=tid&15; int half=tid&16;
  int prev_lane=half | ((lane16-1)&15);
  int group=tid>>4; int ncg=N>>3;
  int cg=blockIdx.y*16+group;
  if(cg>=ncg) return;
  col128_dequant_body_frac<K0,K1,L>(packed,su,dout,sv,outT,gtab,blockIdx.x,cg,ncg,M,N,lane16,prev_lane,delta);
}

template<int K,int L>
__global__ void __launch_bounds__(256) dequant_col128_wprime_global_kernel(const uint16_t* __restrict__ packed,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        const uint16_t* __restrict__ sv, uint16_t* __restrict__ outT,
        int M, int N, float delta, const uint32_t* __restrict__ gtab){
  int tid=threadIdx.x;
  int lane16=tid&15;
  int half=tid&16;
  int prev_lane=half | ((lane16-1)&15);
  int group=tid>>4;
  int ncg=N>>3;
  int cg=blockIdx.y*16+group;
  if(cg>=ncg) return;
  col128_dequant_body_g<K,L>(packed,su,dout,sv,outT,gtab,blockIdx.x,cg,ncg,M,N,lane16,prev_lane,delta);
}

template<int K,int L>
__global__ void __launch_bounds__(256) dequant_col128_wprime_kernel(const uint16_t* __restrict__ packed,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        const uint16_t* __restrict__ sv, uint16_t* __restrict__ outT,
        int M, int N, float delta, const uint32_t* __restrict__ tab){
  __shared__ uint32_t s_tab[16384];
  int tid=threadIdx.x;
  for(int i=tid;i<16384;i+=256) s_tab[i]=tab[i];
  __syncthreads();
  int lane16=tid&15;
  int half=tid&16;
  int prev_lane=half | ((lane16-1)&15);
  int group=tid>>4; // 16 half-warps per block
  int ncg=N>>3;
  int cg=blockIdx.y*16+group;
  if(cg>=ncg) return;
  col128_dequant_body<K,L>(packed,su,dout,sv,outT,s_tab,blockIdx.x,cg,ncg,M,N,lane16,prev_lane,delta);
}

// ---------------- INT5 row-symmetric lm_head ----------------
__global__ void __launch_bounds__(256) int5_gemv_kernel(const uint8_t* __restrict__ payload,
        const uint16_t* __restrict__ scales, const float* __restrict__ x,
        float* __restrict__ logits, int V, int H){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp; if(row>=V) return;
  int rb=H*5/8;
  int ngrp=H/8;
  const uint8_t* pr=payload+(int64_t)row*rb;
  float acc=0.f;
  for(int g=lane;g<ngrp;g+=32){
    const uint8_t* b=pr+g*5;
    uint64_t v=(uint64_t)b[0] | ((uint64_t)b[1]<<8) | ((uint64_t)b[2]<<16) |
               ((uint64_t)b[3]<<24) | ((uint64_t)b[4]<<32);
    #pragma unroll
    for(int i=0;i<8;i++){
      int q=(int)((v>>(i*5))&31u);
      if(q>=16) q-=32;
      acc+=(float)q*x[g*8+i];
    }
  }
  for(int off=16;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if(lane==0) logits[row]=acc*h2f(scales[row]);
}

__global__ void __launch_bounds__(256) int6_gemv_kernel(const uint8_t* __restrict__ payload,
        const uint16_t* __restrict__ scales, const float* __restrict__ x,
        float* __restrict__ logits, int V, int H){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp; if(row>=V) return;
  int rb=H*6/8;
  int ngrp=H/8;
  const uint8_t* pr=payload+(int64_t)row*rb;
  float acc=0.f;
  for(int g=lane;g<ngrp;g+=32){
    const uint8_t* b=pr+g*6;
    uint64_t v=(uint64_t)b[0] | ((uint64_t)b[1]<<8) | ((uint64_t)b[2]<<16) |
               ((uint64_t)b[3]<<24) | ((uint64_t)b[4]<<32) | ((uint64_t)b[5]<<40);
    #pragma unroll
    for(int i=0;i<8;i++){
      int q=(int)((v>>(i*6))&63u);
      if(q>=32) q-=64;
      acc+=(float)q*x[g*8+i];
    }
  }
  for(int off=16;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if(lane==0) logits[row]=acc*h2f(scales[row]);
}

// ---------------- exp141 INT6 row-symmetric spine dequant ----------------
__global__ void __launch_bounds__(256) dequant_int6_rows_kernel(const uint8_t* __restrict__ payload,
        const uint16_t* __restrict__ scales, uint16_t* __restrict__ out, int V, int H){
  int row=blockIdx.x;
  if(row>=V) return;
  int rb=H*6/8; int ngrp=H/8;
  const uint8_t* pr=payload+(int64_t)row*rb;
  float sc=h2f(scales[row]);
  for(int g=threadIdx.x; g<ngrp; g+=blockDim.x){
    const uint8_t* b=pr+g*6;
    uint64_t v=(uint64_t)b[0] | ((uint64_t)b[1]<<8) | ((uint64_t)b[2]<<16) |
               ((uint64_t)b[3]<<24) | ((uint64_t)b[4]<<32) | ((uint64_t)b[5]<<40);
    #pragma unroll
    for(int i=0;i<8;i++){
      int q=(int)((v>>(i*6))&63u);
      if(q>=32) q-=64;
      out[(int64_t)row*H+g*8+i]=f2bf((float)q*sc);
    }
  }
}

// ---------------- exp140 prefill fused Hadamard kernels ----------------
// Normalized Sylvester Hadamard on 128-element blocks in shared memory.
DEV_INLINE void had128_block(float* s, int d){
  float v=s[d];
  for(int h=1; h<128; h<<=1){
    __syncthreads();
    float o=s[d^h];
    __syncthreads();
    v=(d&h)?(o-v):(v+o);
    s[d]=v;
  }
}

// xrot_up = had_lastdim(x * din) -> BF16 [T, N], N multiple of 128.
__global__ void __launch_bounds__(128) prefill_had_in_kernel(const uint16_t* __restrict__ x,
        const float* __restrict__ din, uint16_t* __restrict__ out, int T, int N){
  int b=blockIdx.x; int t=blockIdx.y; int d=threadIdx.x;
  if(t>=T) return;
  __shared__ float s[128];
  int col=b*128+d;
  s[d]=bf2f(x[(int64_t)t*N+col])*din[col];
  had128_block(s,d);
  out[(int64_t)t*N+col]=f2bf(s[d]*0.08838834764831845f);
}

// MoE down input: v = relu2(y[:, :active]) padded to M, * din, Hadamard128 -> BF16 [n, M].
__global__ void __launch_bounds__(128) prefill_moe_down_had_kernel(const uint16_t* __restrict__ y,
        const float* __restrict__ din, uint16_t* __restrict__ out, int n, int M, int active){
  int b=blockIdx.x; int t=blockIdx.y; int d=threadIdx.x;
  if(t>=n) return;
  __shared__ float s[128];
  int col=b*128+d;
  float v=0.f;
  if(col<active){
    float yv=bf2f(y[(int64_t)t*M+col]);
    yv=yv>0.f?yv:0.f;
    v=yv*yv*din[col];
  }
  s[d]=v;
  had128_block(s,d);
  out[(int64_t)t*M+col]=f2bf(s[d]*0.08838834764831845f);
}

// ---------------- exp140 Col128 4.0 bpw dense lm_head GEMV ----------------
__global__ void __launch_bounds__(128) col128_dense_dot_k8_kernel(const uint16_t* __restrict__ packed,
        const float* __restrict__ xrot, float* __restrict__ part, int ntr, int ncg, int N,
        const uint16_t* __restrict__ lut){
  __shared__ uint16_t s_lut[1024];
  int tid=threadIdx.x;
  for(int i=tid;i<1024;i+=128) s_lut[i]=lut[i];
  __syncthreads();
  int lane=tid&31, group=tid>>4;
  int lane16=tid&15, half=lane&16;
  int prev_lane=half | ((lane16-1)&15);
  int tr=blockIdx.x*8+group;
  if(tr>=ntr) return;
  int M=ntr*128;
  const uint32_t* prow=(const uint32_t*)packed + (size_t)tr*ncg*16*8;
  col128_dot_body_g<8,8>(prow,xrot,s_lut,part,tr,0,1,ncg,M,lane16,prev_lane,0,N);
}

__global__ void __launch_bounds__(128) col128_dense_row_transform_kernel(const float* __restrict__ part,
        const uint16_t* __restrict__ su, const float* __restrict__ dout,
        float* __restrict__ out, int ntr, float delta){
  int tr=blockIdx.x; int tid=threadIdx.x;
  int m=tr*128+tid;
  float z=part[m]*delta*h2f(su[m]);
  __shared__ float s[128];
  s[tid]=z; __syncthreads();
  for(int h=1;h<128;h<<=1){
    float a=s[tid]; float b=s[tid^h];
    __syncthreads();
    s[tid]=(tid&h)?(b-a):(a+b);
    __syncthreads();
  }
  out[m]=s[tid]*0.08838834764831845f*dout[m];
}

__global__ void __launch_bounds__(256) col128_residual_sign_gemv_kernel(const uint8_t* __restrict__ signs,
        const uint16_t* __restrict__ rscale, const float* __restrict__ x, float* __restrict__ logits,
        int V, int Nres){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp; if(row>=V) return;
  int nb=Nres>>3;
  const uint8_t* pr=signs+(int64_t)row*nb;
  float acc=0.f;
  for(int b=lane;b<nb;b+=32){
    uint32_t v=pr[b]; int col=b*8;
    #pragma unroll
    for(int i=0;i<8;i++){
      float xi=x[col+i];
      acc += ((v>>i)&1u)?xi:-xi;
    }
  }
  for(int off=16;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if(lane==0) logits[row]+=acc*h2f(rscale[row]);
}

// ---------------- host launchers ----------------
static inline hipStream_t cur_stream(){ return at::cuda::getCurrentCUDAStream().stream(); }

void launch_embed(torch::Tensor tok, torch::Tensor emb, torch::Tensor out, int64_t H){
  embed_lookup_kernel<<<(H+255)/256,256,0,cur_stream()>>>((const int64_t*)tok.data_ptr(),
      (const uint16_t*)emb.data_ptr(), out.data_ptr<float>(), (int)H);
}
void launch_rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t N, double eps){
  rmsnorm_kernel<<<1,256,0,cur_stream()>>>(x.data_ptr<float>(), w.data_ptr<float>(),
      y.data_ptr<float>(), (int)N, (float)eps);
}
void launch_int8_gemv(torch::Tensor q, torch::Tensor scale, torch::Tensor x, torch::Tensor y, int64_t M, int64_t N, int64_t yoff){
  int64_t grid=(M+7)/8;
  int8_gemv_kernel<<<(int)grid,256,0,cur_stream()>>>((const int8_t*)q.data_ptr(),
      (const uint16_t*)scale.data_ptr(), x.data_ptr<float>(), y.data_ptr<float>(), (int)M,(int)N,(int)yoff);
}
void launch_bf16_gemv(torch::Tensor w, torch::Tensor x, torch::Tensor y, int64_t M, int64_t N, int64_t yoff){
  int64_t grid=(M+7)/8;
  bf16_gemv_kernel<<<(int)grid,256,0,cur_stream()>>>((const uint16_t*)w.data_ptr(),
      x.data_ptr<float>(), y.data_ptr<float>(), (int)M,(int)N,(int)yoff);
}
void launch_relu2(torch::Tensor x, int64_t N){
  relu2_inplace_kernel<<<(N+255)/256,256,0,cur_stream()>>>(x.data_ptr<float>(),(int)N);
}
void launch_add_inplace(torch::Tensor a, torch::Tensor b, int64_t N){
  add_inplace_kernel<<<(N+255)/256,256,0,cur_stream()>>>(a.data_ptr<float>(), b.data_ptr<float>(), (int)N);
}
void launch_mamba_conv(torch::Tensor bc, torch::Tensor st, torch::Tensor w, torch::Tensor bias, torch::Tensor out, int64_t C){
  mamba_conv_kernel<<<(C+255)/256,256,0,cur_stream()>>>(bc.data_ptr<float>(), st.data_ptr<float>(),
      w.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), (int)C);
}
void launch_mamba_ssm(torch::Tensor conv, torch::Tensor dt_raw, torch::Tensor dt_bias, torch::Tensor A_log,
                      torch::Tensor D, torch::Tensor st, torch::Tensor y){
  mamba_ssm_kernel<<<64,64,0,cur_stream()>>>(conv.data_ptr<float>(), dt_raw.data_ptr<float>(),
      dt_bias.data_ptr<float>(), A_log.data_ptr<float>(), D.data_ptr<float>(),
      st.data_ptr<float>(), y.data_ptr<float>());
}
void launch_rmsnorm_gated(torch::Tensor y, torch::Tensor gate, torch::Tensor w, torch::Tensor out,
                          int64_t D, int64_t group, double eps){
  rmsnorm_gated_kernel<<<D/group,256,0,cur_stream()>>>(y.data_ptr<float>(), gate.data_ptr<float>(),
      w.data_ptr<float>(), out.data_ptr<float>(), (int)D,(int)group,(float)eps);
}
void launch_kv_append(torch::Tensor k, torch::Tensor v, torch::Tensor kc, torch::Tensor vc, torch::Tensor pos, int64_t max_seq){
  kv_append_kernel<<<1,256,0,cur_stream()>>>(k.data_ptr<float>(), v.data_ptr<float>(),
      kc.data_ptr<float>(), vc.data_ptr<float>(), (const int32_t*)pos.data_ptr(), (int)max_seq);
}
void launch_attention(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor out,
        torch::Tensor part, torch::Tensor pm, torch::Tensor pl, torch::Tensor pos, int64_t max_seq){
  attention_decode_kernel<<<2*ATTN_NS,512,0,cur_stream()>>>(q.data_ptr<float>(), kc.data_ptr<float>(),
      vc.data_ptr<float>(), out.data_ptr<float>(), part.data_ptr<float>(), pm.data_ptr<float>(),
      pl.data_ptr<float>(), (const int32_t*)pos.data_ptr(), (int)max_seq);
  attention_combine_kernel<<<32,128,0,cur_stream()>>>(part.data_ptr<float>(), pm.data_ptr<float>(),
      pl.data_ptr<float>(), out.data_ptr<float>());
}
void launch_kv_append_int4(torch::Tensor k, torch::Tensor v, torch::Tensor kc, torch::Tensor vc,
        torch::Tensor ks, torch::Tensor vs, torch::Tensor pos, int64_t max_seq){
  kv_append_int4_kernel<<<2,64,0,cur_stream()>>>(k.data_ptr<float>(), v.data_ptr<float>(),
      (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>(),
      (const int32_t*)pos.data_ptr(), (int)max_seq);
}
void launch_attention_int4(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
        torch::Tensor vs, torch::Tensor out, torch::Tensor pos, int64_t max_seq){
  attention_int4_kernel<<<32,32,0,cur_stream()>>>(q.data_ptr<float>(), (const uint8_t*)kc.data_ptr(),
      (const uint8_t*)vc.data_ptr(), ks.data_ptr<float>(), vs.data_ptr<float>(),
      out.data_ptr<float>(), (const int32_t*)pos.data_ptr(), (int)max_seq);
}
void launch_router_logits(torch::Tensor gw, torch::Tensor x, torch::Tensor logits, int64_t H){
  router_logits_kernel<<<128,256,0,cur_stream()>>>(gw.data_ptr<float>(), x.data_ptr<float>(),
      logits.data_ptr<float>(), (int)H);
}
void launch_router_topk(torch::Tensor logits, torch::Tensor bias, torch::Tensor idx, torch::Tensor w){
  router_topk_kernel<<<1,128,0,cur_stream()>>>(logits.data_ptr<float>(), bias.data_ptr<float>(),
      (int32_t*)idx.data_ptr(), w.data_ptr<float>());
}
void launch_col128_prep_x(torch::Tensor x, torch::Tensor din, torch::Tensor sv_all, torch::Tensor idx,
                          torch::Tensor xrot, int64_t N, int64_t per_slot){
  int nblk=N/128;
  col128_prep_x_kernel<<<6*nblk,128,0,cur_stream()>>>(x.data_ptr<float>(), din.data_ptr<float>(),
      (const uint16_t*)sv_all.data_ptr(), (const int32_t*)idx.data_ptr(), xrot.data_ptr<float>(), (int)N, (int)per_slot);
}
void launch_col128_dot(torch::Tensor packed_all, torch::Tensor offs, torch::Tensor idx,
                       torch::Tensor karr, torch::Tensor k2arr, torch::Tensor larr, torch::Tensor xrot, torch::Tensor part,
                       int64_t ntr, int64_t ncg, int64_t M, int64_t sk, int64_t N, torch::Tensor tab,
                       torch::Tensor lut){
  int64_t groups=6*ntr*sk;
  int64_t blocks=(groups+7)/8;
  col128_dot_kernel<<<(int)blocks,128,0,cur_stream()>>>((const uint16_t*)packed_all.data_ptr(),
      (const int64_t*)offs.data_ptr(), (const int32_t*)idx.data_ptr(), (const int32_t*)karr.data_ptr(),
      (const int32_t*)k2arr.data_ptr(), (const int32_t*)larr.data_ptr(), xrot.data_ptr<float>(), part.data_ptr<float>(),
      (int)ntr,(int)ncg,(int)M,(int)sk,(int)N,(const uint32_t*)tab.data_ptr(),
      (const uint16_t*)lut.data_ptr());
}
void launch_col128_row_transform(torch::Tensor part, torch::Tensor su_all, torch::Tensor delta_all,
                                 torch::Tensor idx, torch::Tensor dout, torch::Tensor weights,
                                 torch::Tensor out, int64_t M, int64_t sk, int64_t mode,
                                 int64_t active_M, int64_t out_stride){
  int ntr=M/128;
  col128_row_transform_kernel<<<6*ntr,128,0,cur_stream()>>>(part.data_ptr<float>(),
      (const uint16_t*)su_all.data_ptr(), delta_all.data_ptr<float>(), (const int32_t*)idx.data_ptr(),
      dout.data_ptr<float>(), weights.data_ptr<float>(), out.data_ptr<float>(),
      (int)M,(int)sk,(int)mode,(int)active_M,(int)out_stride,(int)ntr);
}
void launch_moe_reduce(torch::Tensor shared_out, torch::Tensor ye, torch::Tensor weights, torch::Tensor out, int64_t M){
  moe_reduce_kernel<<<(M+255)/256,256,0,cur_stream()>>>(shared_out.data_ptr<float>(), ye.data_ptr<float>(),
      weights.data_ptr<float>(), out.data_ptr<float>(), (int)M);
}
void launch_dequant_col128_wprime(torch::Tensor packed, torch::Tensor su, torch::Tensor dout,
        torch::Tensor sv, torch::Tensor outT, int64_t M, int64_t N, int64_t k, int64_t k2, int64_t L, double delta, torch::Tensor tab){
  int ntr=M/128; int ncg=N/8; dim3 grid(ntr,(ncg+15)/16);
  const uint32_t* tp=(const uint32_t*)tab.data_ptr();
  if(k2!=0){
    if(k==4 && k2==5) {
      dequant_col128_wprime_frac_kernel<4,5,10><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp+16384);
    } else {
      dequant_col128_wprime_frac_kernel<5,6,10><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp+49152);
    }
    return;
  }
  if(k==4){
    dequant_col128_wprime_kernel<4,10><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp);
  } else if(k==5){
    dequant_col128_wprime_kernel<5,9><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp);
  } else if(k==6){
    dequant_col128_wprime_kernel<6,8><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp);
  } else if(k==7){
    dequant_col128_wprime_global_kernel<7,8><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp+16384);
  } else {
    dequant_col128_wprime_global_kernel<8,8><<<grid,256,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
        (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), (const uint16_t*)sv.data_ptr(),
        (uint16_t*)outT.data_ptr(), (int)M,(int)N,(float)delta,tp+49152);
  }
}
void launch_prefill_had_in(torch::Tensor x, torch::Tensor din, torch::Tensor out, int64_t T, int64_t N){
  dim3 grid((int)(N/128),(int)T);
  prefill_had_in_kernel<<<grid,128,0,cur_stream()>>>((const uint16_t*)x.data_ptr(), din.data_ptr<float>(),
      (uint16_t*)out.data_ptr(), (int)T,(int)N);
}
void launch_prefill_moe_down_had(torch::Tensor y, torch::Tensor din, torch::Tensor out,
        int64_t n, int64_t M, int64_t active){
  dim3 grid((int)(M/128),(int)n);
  prefill_moe_down_had_kernel<<<grid,128,0,cur_stream()>>>((const uint16_t*)y.data_ptr(),
      din.data_ptr<float>(), (uint16_t*)out.data_ptr(), (int)n,(int)M,(int)active);
}
void launch_int5_gemv(torch::Tensor payload, torch::Tensor scales, torch::Tensor x, torch::Tensor logits,
                      int64_t V, int64_t H){
  int64_t blocks=(V+7)/8;
  int5_gemv_kernel<<<(int)blocks,256,0,cur_stream()>>>((const uint8_t*)payload.data_ptr(),
      (const uint16_t*)scales.data_ptr(), x.data_ptr<float>(), logits.data_ptr<float>(), (int)V,(int)H);
}
void launch_col128_dense_dot_k8(torch::Tensor packed, torch::Tensor xrot, torch::Tensor part,
        int64_t ntr, int64_t ncg, int64_t N, torch::Tensor lut){
  int blocks=(int)((ntr+7)/8);
  col128_dense_dot_k8_kernel<<<blocks,128,0,cur_stream()>>>((const uint16_t*)packed.data_ptr(),
      xrot.data_ptr<float>(), part.data_ptr<float>(), (int)ntr,(int)ncg,(int)N,
      (const uint16_t*)lut.data_ptr());
}
void launch_col128_dense_row_transform(torch::Tensor part, torch::Tensor su, torch::Tensor dout,
        torch::Tensor out, int64_t ntr, double delta){
  col128_dense_row_transform_kernel<<<(int)ntr,128,0,cur_stream()>>>(part.data_ptr<float>(),
      (const uint16_t*)su.data_ptr(), dout.data_ptr<float>(), out.data_ptr<float>(), (int)ntr, (float)delta);
}
void launch_col128_residual_sign(torch::Tensor signs, torch::Tensor rscale, torch::Tensor x,
                                 torch::Tensor logits, int64_t V, int64_t Nres){
  int blocks=(int)((V+7)/8);
  col128_residual_sign_gemv_kernel<<<blocks,256,0,cur_stream()>>>((const uint8_t*)signs.data_ptr(),
      (const uint16_t*)rscale.data_ptr(), x.data_ptr<float>(), logits.data_ptr<float>(), (int)V,(int)Nres);
}
void launch_int6_gemv(torch::Tensor payload, torch::Tensor scales, torch::Tensor x, torch::Tensor logits,
                      int64_t V, int64_t H){
  int64_t blocks=(V+7)/8;
  int6_gemv_kernel<<<(int)blocks,256,0,cur_stream()>>>((const uint8_t*)payload.data_ptr(),
      (const uint16_t*)scales.data_ptr(), x.data_ptr<float>(), logits.data_ptr<float>(), (int)V,(int)H);
}

void launch_dequant_int6_rows(torch::Tensor payload, torch::Tensor scales, torch::Tensor out, int64_t V, int64_t H){
  dequant_int6_rows_kernel<<<(int)V,256,0,cur_stream()>>>((const uint8_t*)payload.data_ptr(),
      (const uint16_t*)scales.data_ptr(), (uint16_t*)out.data_ptr(), (int)V,(int)H);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("embed_lookup",&launch_embed);
  m.def("rmsnorm",&launch_rmsnorm);
  m.def("int8_gemv",&launch_int8_gemv);
  m.def("bf16_gemv",&launch_bf16_gemv);
  m.def("relu2",&launch_relu2);
  m.def("add_inplace",&launch_add_inplace);
  m.def("mamba_conv",&launch_mamba_conv);
  m.def("mamba_ssm",&launch_mamba_ssm);
  m.def("rmsnorm_gated",&launch_rmsnorm_gated);
  m.def("kv_append",&launch_kv_append);
  m.def("attention",&launch_attention);
  m.def("kv_append_int4",&launch_kv_append_int4);
  m.def("attention_int4",&launch_attention_int4);
  m.def("router_logits",&launch_router_logits);
  m.def("router_topk",&launch_router_topk);
  m.def("col128_prep_x",&launch_col128_prep_x);
  m.def("col128_dot",&launch_col128_dot);
  m.def("col128_row_transform",&launch_col128_row_transform);
  m.def("moe_reduce",&launch_moe_reduce);
  m.def("dequant_col128_wprime",&launch_dequant_col128_wprime);
  m.def("prefill_had_in",&launch_prefill_had_in);
  m.def("prefill_moe_down_had",&launch_prefill_moe_down_had);
  m.def("int5_gemv",&launch_int5_gemv);
  m.def("int6_gemv",&launch_int6_gemv);
  m.def("dequant_int6_rows",&launch_dequant_int6_rows);
  m.def("col128_dense_dot_k8",&launch_col128_dense_dot_k8);
  m.def("col128_dense_row_transform",&launch_col128_dense_row_transform);
  m.def("col128_residual_sign",&launch_col128_residual_sign);
}
