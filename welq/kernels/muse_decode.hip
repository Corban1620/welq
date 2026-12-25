// Native gfx1201 kernels for Muse-Glimmer-1.5-30B dense decode (exp138).
// No private memory / no spills target; compiled with -Rpass-analysis=kernel-resource-usage.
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
DEV_INLINE float mh2f(uint16_t b){
  __half h=*reinterpret_cast<__half*>(&b);
  return __half2float(h);
}
DEV_INLINE uint16_t mf2h(float f){
  __half h=__float2half_rn(f);
  return *reinterpret_cast<uint16_t*>(&h);
}
DEV_INLINE uint8_t m_f32_to_e4m3(float x){
  uint32_t u=(uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(x,x,0u,false);
  return (uint8_t)(u & 0xFFu);
}
DEV_INLINE float m_e4m3_to_f32(uint8_t b){
  return __builtin_amdgcn_cvt_f32_fp8((uint32_t)b,0);
}
DEV_INLINE float mwarp_sum(float v){
  #pragma unroll
  for(int off=16; off>0; off>>=1) v += __shfl_down(v, off);
  return v;
}
DEV_INLINE float mwarp_max(float v){
  #pragma unroll
  for(int off=16; off>0; off>>=1) v = fmaxf(v, __shfl_down(v, off));
  return v;
}
DEV_INLINE float mwarp_all_sum(float v){
  #pragma unroll
  for(int off=16; off>0; off>>=1) v += __shfl_xor(v, off);
  return v;
}

// ---- RMSNorm (one token, one block=1024 threads): centered or standard ----
__global__ void __launch_bounds__(1024) muse_rmsnorm_kernel(
        const float* __restrict__ x, const float* __restrict__ w,
        float* __restrict__ out, int N, float eps, int centered){
  __shared__ float red[32];
  int tid=threadIdx.x;
  float ss=0.f;
  for(int i=tid;i<N;i+=1024){ float v=x[i]; ss=fmaf(v,v,ss); }
  ss=mwarp_all_sum(ss);
  if((tid&31)==0) red[tid>>5]=ss;
  __syncthreads();
  if(tid<32){
    float v=(tid<32)?red[tid]:0.f;
    v=mwarp_all_sum(v);
    if(tid==0) red[0]=v;
  }
  __syncthreads();
  float inv=rsqrtf(red[0]/(float)N + eps);
  for(int i=tid;i<N;i+=1024){
    float sc=(centered==1) ? (1.0f + w[i]) : ((centered==0) ? w[i] : 1.0f);
    out[i]=x[i]*inv*sc;
  }
}

__global__ void __launch_bounds__(256) muse_embed_kernel(
        const uint16_t* __restrict__ embed, const int32_t* __restrict__ tok_ptr,
        float* __restrict__ out, int H){
  int tok=*tok_ptr;
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=H) return;
  out[i]=mb2f(embed[(size_t)tok*H+i]);
}

// ---- sign multiply + block-512 normalized Hadamard (13 blocks for 6656, 39 for 19968) ----
__global__ void __launch_bounds__(512) muse_had512_kernel(
        const float* __restrict__ x, const float* __restrict__ signs,
        float* __restrict__ out, int N){
  __shared__ float buf[512];
  int base=blockIdx.x*512;
  if(base>=N) return;
  int tid=threadIdx.x;
  buf[tid]=x[base+tid]*signs[base+tid];
  __syncthreads();
  #pragma unroll
  for(int stage=1; stage<512; stage<<=1){
    if((tid & stage)==0){
      int j=tid | stage;
      float a=buf[tid], b=buf[j];
      buf[tid]=a+b; buf[j]=a-b;
    }
    __syncthreads();
  }
  float sc=0.04419417382415922f; // 1/sqrt(512)
  out[base+tid]=buf[tid]*sc;
}

__global__ void __launch_bounds__(512) muse_had2048_kernel(
        const float* __restrict__ x, const float* __restrict__ signs,
        float* __restrict__ out, int N){
  __shared__ float buf[2048];
  int base=blockIdx.x*2048;
  if(base>=N) return;
  int tid=threadIdx.x;
  for(int i=tid;i<2048;i+=512) buf[i]=x[base+i]*signs[base+i];
  __syncthreads();
  #pragma unroll
  for(int stage=1; stage<2048; stage<<=1){
    for(int p=tid; p<1024; p+=512){
      int g=p/stage, off=p-g*stage;
      int i0=g*(stage<<1)+off, i1=i0+stage;
      float a=buf[i0], b=buf[i1];
      buf[i0]=a+b; buf[i1]=a-b;
    }
    __syncthreads();
  }
  float sc=0.02209708691207961f; // 1/sqrt(2048)
  for(int i=tid;i<2048;i+=512) out[base+i]=buf[i]*sc;
}

__global__ void __launch_bounds__(256) muse_silu_mul_kernel(
        const float* __restrict__ g, const float* __restrict__ u,
        float* __restrict__ out, int N){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=N) return;
  float gv=g[i];
  float s=gv/(1.0f+expf(-gv));
  out[i]=s*u[i];
}

__global__ void __launch_bounds__(256) muse_vec_add_kernel(
        const float* __restrict__ a, const float* __restrict__ b,
        float* __restrict__ out, int N){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=N) return;
  out[i]=a[i]+b[i];
}

// ---- KV preparation: qk weightless norm on k[2,128], optional RoPE, write cache ----
// KVMODE: 0=bf16, 1=fp8 e4m3 per-(token,head) scale, 2=int4 symmetric per-(token,head)
// Real KV kernel (separate name compiled below)
__global__ void __launch_bounds__(256) muse_kv_write_kernel(
        const float* __restrict__ kraw, const float* __restrict__ vraw,
        const float* __restrict__ inv_freq,
        void* __restrict__ kcache, void* __restrict__ vcache,
        uint16_t* __restrict__ kscale, uint16_t* __restrict__ vscale,
        const int32_t* __restrict__ pos_ptr, int local, int kv_mode, int max_len, float eps){
  int pos=*pos_ptr;
  int slot = local ? (pos & 2047) : pos;
  int tid=threadIdx.x;
  int kh=tid>>7, d=tid&127, warp=tid>>5, lane=tid&31;
  __shared__ float sk[2][4];
  __shared__ float sv[2][4];
  __shared__ float kn[256];
  __shared__ float vn[256];
  __shared__ float mxk[2], mxv[2];
  float kk=kraw[tid];
  float vvv=vraw[tid];
  float ss=kk*kk;
  ss=mwarp_all_sum(ss);
  if(lane==0) sk[kh][warp&3]=ss;
  __syncthreads();
  float tot=sk[kh][0]+sk[kh][1]+sk[kh][2]+sk[kh][3];
  float inv=rsqrtf(tot/128.0f + eps);
  kn[tid]=kk*inv;
  vn[tid]=vvv;
  __syncthreads();
  if(local){
    if(d<64){
      int d2=d+64;
      float x0=kn[kh*128+d], x1=kn[kh*128+d2];
      int dk=tid&127; (void)dk;
      float freq=(float)pos*inv_freq[d];
      float c=cosf(freq), s=sinf(freq);
      kn[kh*128+d]=x0*c - x1*s;
      kn[kh*128+d2]=x1*c + x0*s;
    }
  }
  __syncthreads();
  // write cache (kv_mode: 0=bf16, 3=fp32, 1=fp8, 2=int4; local ring uses mode 0 or 3)
  int dmode = local ? ((kv_mode==3)?3:0) : kv_mode;
  size_t eoff=((size_t)slot*2 + kh)*128 + d;
  if(dmode==0){
    ((uint16_t*)kcache)[eoff]=mf2b(kn[tid]);
    ((uint16_t*)vcache)[eoff]=mf2b(vn[tid]);
  } else if(dmode==3){
    ((float*)kcache)[eoff]=kn[tid];
    ((float*)vcache)[eoff]=vvv;
  } else if(dmode==1){
    float ak=fabsf(kn[tid]); ak=mwarp_max(ak);
    float av=fabsf(vn[tid]); av=mwarp_max(av);
    if(lane==0){ sk[kh][warp&3]=ak; sv[kh][warp&3]=av; }
    __syncthreads();
    if(tid==0){
      float mk=fmaxf(fmaxf(sk[0][0],sk[0][1]),fmaxf(sk[0][2],sk[0][3]));
      float mv=fmaxf(fmaxf(sv[0][0],sv[0][1]),fmaxf(sv[0][2],sv[0][3]));
      // kh1
      float mk1=fmaxf(fmaxf(0.f,0.f),0.f); (void)mk1;
      mxk[0]=(mk>0.f)?mk/448.0f:1.0f; mxv[0]=(mv>0.f)?mv/448.0f:1.0f;
    }
    // compute head 1 max separately using tid 128..255 (warps 4..7 wrote sk[1])
    if(tid==128){
      float mk=fmaxf(fmaxf(sk[1][0],sk[1][1]),fmaxf(sk[1][2],sk[1][3]));
      float mv=fmaxf(fmaxf(sv[1][0],sv[1][1]),fmaxf(sv[1][2],sv[1][3]));
      mxk[1]=(mk>0.f)?mk/448.0f:1.0f; mxv[1]=(mv>0.f)?mv/448.0f:1.0f;
    }
    __syncthreads();
    if(d==0){
      kscale[(size_t)pos*2+kh]=mf2h(mxk[kh]);
      vscale[(size_t)pos*2+kh]=mf2h(mxv[kh]);
    }
    ((uint8_t*)kcache)[eoff]=m_f32_to_e4m3(kn[tid]/mxk[kh]);
    ((uint8_t*)vcache)[eoff]=m_f32_to_e4m3(vn[tid]/mxv[kh]);
  } else {
    // int4 symmetric per (token, head)
    float ak=fabsf(kn[tid]); ak=mwarp_max(ak);
    float av=fabsf(vn[tid]); av=mwarp_max(av);
    if(lane==0){ sk[kh][warp&3]=ak; sv[kh][warp&3]=av; }
    __syncthreads();
    if(tid==0){
      float mk=fmaxf(fmaxf(sk[0][0],sk[0][1]),fmaxf(sk[0][2],sk[0][3]));
      float mv=fmaxf(fmaxf(sv[0][0],sv[0][1]),fmaxf(sv[0][2],sv[0][3]));
      mxk[0]=(mk>0.f)?mk/7.0f:1.0f; mxv[0]=(mv>0.f)?mv/7.0f:1.0f;
    }
    if(tid==128){
      float mk=fmaxf(fmaxf(sk[1][0],sk[1][1]),fmaxf(sk[1][2],sk[1][3]));
      float mv=fmaxf(fmaxf(sv[1][0],sv[1][1]),fmaxf(sv[1][2],sv[1][3]));
      mxk[1]=(mk>0.f)?mk/7.0f:1.0f; mxv[1]=(mv>0.f)?mv/7.0f:1.0f;
    }
    __syncthreads();
    if(d==0){
      kscale[(size_t)pos*2+kh]=mf2h(mxk[kh]);
      vscale[(size_t)pos*2+kh]=mf2h(mxv[kh]);
    }
    int qk=(int)lrintf(kn[tid]/mxk[kh]); qk=max(-7,min(7,qk));
    int qv=(int)lrintf(vn[tid]/mxv[kh]); qv=max(-7,min(7,qv));
    int pk=__shfl_xor(qk,1), pv=__shfl_xor(qv,1);
    if((d&1)==0){
      size_t boff=(((size_t)slot*2 + kh)*64) + (d>>1);
      ((uint8_t*)kcache)[boff]=(uint8_t)((qk&15) | ((pk&15)<<4));
      ((uint8_t*)vcache)[boff]=(uint8_t)((qv&15) | ((pv&15)<<4));
    }
  }
}

// ---- Attention decode (grid 32 = one block per q head; block 256 threads = 8 warps) ----
// Local layers read bf16 ring; global layers read kv_mode cache.
__global__ void __launch_bounds__(256) muse_attn_decode_kernel(
        const float* __restrict__ qraw, const float* __restrict__ gate,
        const void* __restrict__ kcache, const void* __restrict__ vcache,
        const uint16_t* __restrict__ kscale, const uint16_t* __restrict__ vscale,
        const float* __restrict__ inv_freq, float* __restrict__ out,
        const int32_t* __restrict__ pos_ptr, int local, int kv_mode, float eps, float qk_scale){
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int qh=blockIdx.x, kh=qh>>4;
  int pos=*pos_ptr;
  __shared__ float sq[128];
  __shared__ float sq0[128];
  __shared__ float red[8];
  __shared__ float sm[8], sl[8];
  __shared__ float sacc[8][128];
  if(tid<128){
    float q=qraw[qh*128+tid];
    sq0[tid]=q;
    float ss=mwarp_all_sum(q*q);
    if(lane==0) red[warp]=ss;
  }
  __syncthreads();
  if(tid<128){
    float tot=red[0]+red[1]+red[2]+red[3];
    float q=sq0[tid]*rsqrtf(tot/128.0f+eps)*qk_scale;
    sq[tid]=q;
  }
  __syncthreads();
  if(local && tid<64){
    int d=tid;
    float x0=sq[d], x1=sq[d+64];
    float freq=(float)pos*inv_freq[d];
    float c=cosf(freq), s=sinf(freq);
    sq[d]=x0*c - x1*s;
    sq[d+64]=x1*c + x0*s;
  }
  __syncthreads();
  float q0=sq[lane*4+0], q1=sq[lane*4+1], q2=sq[lane*4+2], q3=sq[lane*4+3];
  int nsel = local ? ((pos+1<2048)?(pos+1):2048) : (pos+1);
  int dm = local ? ((kv_mode==3)?3:0) : kv_mode;
  float m=-1e30f, l=0.f;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  int d0=lane*4;
  for(int ii=warp; ii<nsel; ii+=8){
    int tok = local ? (pos - ii) : ii;
    int slot = local ? (tok & 2047) : tok;
    float k0,k1,k2,k3,v0,v1,v2,v3;
    if(dm==0){
      size_t off=((size_t)slot*2+kh)*128 + d0;
      const uint16_t* kc=(const uint16_t*)kcache;
      const uint16_t* vc=(const uint16_t*)vcache;
      k0=mb2f(kc[off+0]); k1=mb2f(kc[off+1]); k2=mb2f(kc[off+2]); k3=mb2f(kc[off+3]);
      v0=mb2f(vc[off+0]); v1=mb2f(vc[off+1]); v2=mb2f(vc[off+2]); v3=mb2f(vc[off+3]);
    } else if(dm==3){
      size_t off=((size_t)slot*2+kh)*128 + d0;
      const float* kc=(const float*)kcache;
      const float* vc=(const float*)vcache;
      k0=kc[off+0]; k1=kc[off+1]; k2=kc[off+2]; k3=kc[off+3];
      v0=vc[off+0]; v1=vc[off+1]; v2=vc[off+2]; v3=vc[off+3];
    } else if(dm==1){
      size_t off=((size_t)slot*2+kh)*128 + d0;
      float ks=mh2f(kscale[(size_t)slot*2+kh]);
      float vs=mh2f(vscale[(size_t)slot*2+kh]);
      const uint8_t* kc=(const uint8_t*)kcache;
      const uint8_t* vc=(const uint8_t*)vcache;
      k0=ks*m_e4m3_to_f32(kc[off+0]); k1=ks*m_e4m3_to_f32(kc[off+1]);
      k2=ks*m_e4m3_to_f32(kc[off+2]); k3=ks*m_e4m3_to_f32(kc[off+3]);
      v0=vs*m_e4m3_to_f32(vc[off+0]); v1=vs*m_e4m3_to_f32(vc[off+1]);
      v2=vs*m_e4m3_to_f32(vc[off+2]); v3=vs*m_e4m3_to_f32(vc[off+3]);
    } else {
      float ks=mh2f(kscale[(size_t)slot*2+kh]);
      float vs=mh2f(vscale[(size_t)slot*2+kh]);
      const uint8_t* kc=(const uint8_t*)kcache;
      const uint8_t* vc=(const uint8_t*)vcache;
      size_t bo=((size_t)slot*2+kh)*64 + (d0>>1);
      auto un4=[&](const uint8_t* c, int ni, int which)->float{
        uint8_t b=c[bo+ni]; int n=which?((b>>4)&15):(b&15); if(n>=8) n-=16; return (float)n;
      };
      k0=ks*un4(kc,0,0); k1=ks*un4(kc,0,1); k2=ks*un4(kc,1,0); k3=ks*un4(kc,1,1);
      v0=vs*un4(vc,0,0); v1=vs*un4(vc,0,1); v2=vs*un4(vc,1,0); v3=vs*un4(vc,1,1);
    }
    float dot=q0*k0+q1*k1+q2*k2+q3*k3;
    dot=mwarp_all_sum(dot)*0.08838834764831845f;
    if(dot>m){
      float corr=(l==0.f)?0.f:expf(m-dot);
      l*=corr; a0*=corr; a1*=corr; a2*=corr; a3*=corr;
      m=dot;
    }
    float p=expf(dot-m);
    l+=p;
    a0+=p*v0; a1+=p*v1; a2+=p*v2; a3+=p*v3;
  }
  if(lane==0){ sm[warp]=m; sl[warp]=l; }
  sacc[warp][lane*4+0]=a0; sacc[warp][lane*4+1]=a1;
  sacc[warp][lane*4+2]=a2; sacc[warp][lane*4+3]=a3;
  __syncthreads();
  if(warp==0){
    float M=sm[0];
    #pragma unroll
    for(int w=1;w<8;w++) M=fmaxf(M,sm[w]);
    float L=0.f;
    #pragma unroll
    for(int w=0;w<8;w++) L += sl[w]*expf(sm[w]-M);
    float invL = (L>0.f)?1.0f/L:0.f;
    #pragma unroll
    for(int t=0;t<4;t++){
      int d=lane*4+t;
      float acc=0.f;
      #pragma unroll
      for(int w=0;w<8;w++) acc += sacc[w][d]*expf(sm[w]-M);
      float gv=gate[qh*128+d];
      out[qh*128+d]=acc*invL/(1.0f+expf(-gv));
    }
  }
}

DEV_INLINE uint32_t mextract6(uint32_t w0, uint32_t w1, uint32_t w2, int bit){
  int wi=bit>>5, off=bit&31;
  uint32_t val=(wi==0?w0:(wi==1?w1:w2))>>off;
  if(off>26u){
    uint32_t nxt=(wi==0?w1:w2);
    val |= nxt << (32-off);
  }
  return val & 63u;
}

// fix 6-bit extraction cleanly: use 128-bit shift helper instead of the awkward branch above
template<int MR, int H>
__global__ void __launch_bounds__(512) muse_lmhead_int6_mr_clean_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const float* __restrict__ x, float* __restrict__ logits, int V){
  constexpr int ROWBYTES=H*6/8;
  constexpr int LBYTES=ROWBYTES/32;
  constexpr int NCHUNK=LBYTES/12;
  constexpr int LANE_W=H/32;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int wid=blockIdx.x*16+warp;
  int totw=gridDim.x*16;
  for(int row=wid; row<V; row+=totw){
    const uint8_t* prow=payload+(size_t)row*ROWBYTES;
    float sc=mh2f(scales[row]);
    float acc[MR];
    #pragma unroll
    for(int t=0;t<MR;t++) acc[t]=0.f;
    #pragma unroll 1
    for(int ch=0;ch<NCHUNK;ch++){
      const uint8_t* p=prow+lane*LBYTES+ch*12;
      uint32_t w0=*reinterpret_cast<const uint32_t*>(p);
      uint32_t w1=*reinterpret_cast<const uint32_t*>(p+4);
      uint32_t w2=*reinterpret_cast<const uint32_t*>(p+8);
      #pragma unroll
      for(int j=0;j<16;j++){
        int bit=6*j;
        uint32_t v=mextract6(w0,w1,w2,bit);
        float wf=sc*(float)((int)v-32);
        int idx=lane*LANE_W + ch*16 + j;
        #pragma unroll
        for(int t=0;t<MR;t++) acc[t]=fmaf(wf, x[(size_t)t*H+idx], acc[t]);
      }
    }
    #pragma unroll
    for(int t=0;t<MR;t++){
      float a=mwarp_sum(acc[t]);
      if(lane==0) logits[(size_t)t*V+row]=a;
    }
  }
}

// ================= exp138b: lmhead v2 (coalesced 4-weight chunks, NR rows/warp, MR tokens) =================
template<int MR,int NR>
__global__ void __launch_bounds__(512) muse_lmhead_v2_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const float* __restrict__ x, float* __restrict__ logits, int V){
  constexpr int H=6656, ROWB=H*6/8, NG=52;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int wid=blockIdx.x*16+warp, totw=gridDim.x*16;
  for(int base=wid*NR; base<V; base+=totw*NR){
    float acc[NR][MR];
    #pragma unroll
    for(int j=0;j<NR;j++) for(int t=0;t<MR;t++) acc[j][t]=0.f;
    for(int g=0;g<NG;g++){
      int idx=(g*32+lane)*4;
      float w[NR][4];
      #pragma unroll
      for(int j=0;j<NR;j++){
        const uint8_t* pp=payload+(size_t)(base+j)*ROWB+g*96+lane*3;
        uint32_t b=(uint32_t)pp[0]|((uint32_t)pp[1]<<8)|((uint32_t)pp[2]<<16);
        w[j][0]=(float)((int)(b&63u)-32);
        w[j][1]=(float)((int)((b>>6)&63u)-32);
        w[j][2]=(float)((int)((b>>12)&63u)-32);
        w[j][3]=(float)((int)((b>>18)&63u)-32);
      }
      #pragma unroll
      for(int t=0;t<MR;t++){
        float4 xv=*reinterpret_cast<const float4*>(x+(size_t)t*H+idx);
        #pragma unroll
        for(int j=0;j<NR;j++){
          acc[j][t]=fmaf(w[j][0],xv.x,acc[j][t]);
          acc[j][t]=fmaf(w[j][1],xv.y,acc[j][t]);
          acc[j][t]=fmaf(w[j][2],xv.z,acc[j][t]);
          acc[j][t]=fmaf(w[j][3],xv.w,acc[j][t]);
        }
      }
    }
    #pragma unroll
    for(int j=0;j<NR;j++){
      int row=base+j;
      if(row<V){
        float sc=mh2f(scales[row]);
        #pragma unroll
        for(int t=0;t<MR;t++){
          float a=mwarp_sum(acc[j][t])*sc;
          if(lane==0) logits[(size_t)t*V+row]=a;
        }
      }
    }
  }
}

// ================= exp138b: GQA Split-KV decode attention =================
#define MUSE_ATTN_SPLITS 64
// 4 warps/block; each warp handles 4 q heads (8 lanes/head, 16 dims/lane).
__global__ void __launch_bounds__(128) muse_attn_split_kernel(
        const float* __restrict__ qraw, const void* __restrict__ kcache, const void* __restrict__ vcache,
        const uint16_t* __restrict__ kscale, const uint16_t* __restrict__ vscale,
        const float* __restrict__ inv_freq, float* __restrict__ pacc, float* __restrict__ pml,
        const int32_t* __restrict__ pos_ptr, int local, int kv_mode, float eps, float qk_scale){
  int split=blockIdx.x, kh=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int head_in_warp=lane>>3, g8=lane&7;
  int qloc=warp*4+head_in_warp;
  int qh=kh*16+qloc;
  int pos=*pos_ptr;
  __shared__ float s_kv[32][320];
  __shared__ float scs[128];
  int nsel = local ? ((pos+1<2048)?(pos+1):2048) : (pos+1);
  if(nsel<0) nsel=0;
  int start=split*nsel/MUSE_ATTN_SPLITS;
  int end=(split+1)*nsel/MUSE_ATTN_SPLITS;
  if(local && tid<64){
    float freq=(float)pos*inv_freq[tid];
    scs[tid]=cosf(freq); scs[64+tid]=sinf(freq);
  }
  __syncthreads();
  int dbase=g8*16;
  const float* qhbase=qraw+qh*128+dbase;
  float4 qv[4];
  #pragma unroll
  for(int q=0;q<4;q++) qv[q]=*reinterpret_cast<const float4*>(qhbase+q*4);
  float ss=0.f;
  #pragma unroll
  for(int q=0;q<4;q++) ss+=qv[q].x*qv[q].x+qv[q].y*qv[q].y+qv[q].z*qv[q].z+qv[q].w*qv[q].w;
  #pragma unroll
  for(int o=4;o>0;o>>=1) ss+=__shfl_xor(ss,o);
  float inv=rsqrtf(ss/128.0f+eps)*qk_scale;
  #pragma unroll
  for(int q=0;q<4;q++){ qv[q].x*=inv; qv[q].y*=inv; qv[q].z*=inv; qv[q].w*=inv; }
  if(local){
    int fb=(g8&3)*16;
    float sgn=(g8<4)?-1.0f:1.0f;
    #pragma unroll
    for(int q=0;q<4;q++){
      float4 ow=qv[q];
      float px=__shfl_xor(ow.x,4), py=__shfl_xor(ow.y,4), pz=__shfl_xor(ow.z,4), pw=__shfl_xor(ow.w,4);
      int b=fb+q*4;
      qv[q].x=ow.x*scs[b+0]+sgn*px*scs[64+b+0];
      qv[q].y=ow.y*scs[b+1]+sgn*py*scs[64+b+1];
      qv[q].z=ow.z*scs[b+2]+sgn*pz*scs[64+b+2];
      qv[q].w=ow.w*scs[b+3]+sgn*pw*scs[64+b+3];
    }
  }
  float m=-1e30f, l=0.f;
  float4 acc[4];
  #pragma unroll
  for(int q=0;q<4;q++) acc[q]=make_float4(0.f,0.f,0.f,0.f);
  int dm = local ? ((kv_mode==3)?3:0) : kv_mode;
  for(int base=start; base<end; base+=32){
    int clen=end-base; if(clen>32) clen=32;
    int dv=tid;
    int gg=dv>>4, jj=dv&15;
    int soff=gg*20+jj;
    if(dm==0){
      const uint16_t* kc=(const uint16_t*)kcache;
      const uint16_t* vc=(const uint16_t*)vcache;
      for(int tt=0; tt<clen; tt+=4){
        uint16_t kk[4], vv[4];
        #pragma unroll
        for(int u=0;u<4;u++){
          int t=tt+u;
          if(t<clen){
            int ii=base+t;
            int slot=local ? ((pos-ii)&2047) : ii;
            size_t off=((size_t)slot*2+kh)*128+dv;
            kk[u]=kc[off]; vv[u]=vc[off];
          }
        }
        #pragma unroll
        for(int u=0;u<4;u++){
          int t=tt+u;
          if(t<clen){ s_kv[t][soff]=mb2f(kk[u]); s_kv[t][160+soff]=mb2f(vv[u]); }
        }
      }
    } else {
      int total=clen*256;
      for(int e=tid; e<total; e+=128){
        int t=e>>8, d=e&255;
        int ii=base+t;
        int slot;
        if(local) slot=(pos-ii) & 2047;
        else slot=ii;
        int dd=(d<128)?d:(d-128);
        int isv=(d>=128);
        size_t off=((size_t)slot*2+kh)*128+dd;
        float val;
        if(!isv){
          if(dm==3) val=((const float*)kcache)[off];
          else if(dm==1){ float ks=mh2f(kscale[(size_t)slot*2+kh]); val=ks*m_e4m3_to_f32(((const uint8_t*)kcache)[off]); }
          else {
            float ks=mh2f(kscale[(size_t)slot*2+kh]);
            uint8_t byte=((const uint8_t*)kcache)[((size_t)slot*2+kh)*64+(dd>>1)];
            int n=(dd&1)?((byte>>4)&15):(byte&15); if(n>=8)n-=16;
            val=ks*(float)n;
          }
        } else {
          if(dm==3) val=((const float*)vcache)[off];
          else if(dm==1){ float vs=mh2f(vscale[(size_t)slot*2+kh]); val=vs*m_e4m3_to_f32(((const uint8_t*)vcache)[off]); }
          else {
            float vs=mh2f(vscale[(size_t)slot*2+kh]);
            uint8_t byte=((const uint8_t*)vcache)[((size_t)slot*2+kh)*64+(dd>>1)];
            int n=(dd&1)?((byte>>4)&15):(byte&15); if(n>=8)n-=16;
            val=vs*(float)n;
          }
        }
        int g2=dd>>4, j2=dd&15;
        s_kv[t][(isv?160:0)+g2*20+j2]=val;
      }
    }
    __syncthreads();
    #pragma unroll 1
    for(int t=0;t<clen;t++){
      const float* kb=&s_kv[t][g8*20];
      float4 k0=*reinterpret_cast<const float4*>(kb);
      float4 k1=*reinterpret_cast<const float4*>(kb+4);
      float4 k2=*reinterpret_cast<const float4*>(kb+8);
      float4 k3=*reinterpret_cast<const float4*>(kb+12);
      float dot=qv[0].x*k0.x+qv[0].y*k0.y+qv[0].z*k0.z+qv[0].w*k0.w
               +qv[1].x*k1.x+qv[1].y*k1.y+qv[1].z*k1.z+qv[1].w*k1.w
               +qv[2].x*k2.x+qv[2].y*k2.y+qv[2].z*k2.z+qv[2].w*k2.w
               +qv[3].x*k3.x+qv[3].y*k3.y+qv[3].z*k3.z+qv[3].w*k3.w;
      dot+=__shfl_xor(dot,1); dot+=__shfl_xor(dot,2); dot+=__shfl_xor(dot,4);
      dot*=0.08838834764831845f;
      if(dot>m){
        float corr=(l==0.f)?0.f:__expf(m-dot);
        l*=corr;
        #pragma unroll
        for(int q=0;q<4;q++){ acc[q].x*=corr; acc[q].y*=corr; acc[q].z*=corr; acc[q].w*=corr; }
        m=dot;
      }
      float p=__expf(dot-m);
      l+=p;
      const float* vb=&s_kv[t][160+g8*20];
      float4 v0=*reinterpret_cast<const float4*>(vb);
      float4 v1=*reinterpret_cast<const float4*>(vb+4);
      float4 v2=*reinterpret_cast<const float4*>(vb+8);
      float4 v3=*reinterpret_cast<const float4*>(vb+12);
      acc[0].x=fmaf(p,v0.x,acc[0].x); acc[0].y=fmaf(p,v0.y,acc[0].y); acc[0].z=fmaf(p,v0.z,acc[0].z); acc[0].w=fmaf(p,v0.w,acc[0].w);
      acc[1].x=fmaf(p,v1.x,acc[1].x); acc[1].y=fmaf(p,v1.y,acc[1].y); acc[1].z=fmaf(p,v1.z,acc[1].z); acc[1].w=fmaf(p,v1.w,acc[1].w);
      acc[2].x=fmaf(p,v2.x,acc[2].x); acc[2].y=fmaf(p,v2.y,acc[2].y); acc[2].z=fmaf(p,v2.z,acc[2].z); acc[2].w=fmaf(p,v2.w,acc[2].w);
      acc[3].x=fmaf(p,v3.x,acc[3].x); acc[3].y=fmaf(p,v3.y,acc[3].y); acc[3].z=fmaf(p,v3.z,acc[3].z); acc[3].w=fmaf(p,v3.w,acc[3].w);
    }
    __syncthreads();
  }
  int pidx=(kh*16+qloc)*MUSE_ATTN_SPLITS+split;
  if(end>start){
    #pragma unroll
    for(int q=0;q<4;q++){
      float* po=pacc+(size_t)pidx*128+dbase+q*4;
      po[0]=acc[q].x; po[1]=acc[q].y; po[2]=acc[q].z; po[3]=acc[q].w;
    }
    if(g8==0){ pml[(size_t)pidx*2]=m; pml[(size_t)pidx*2+1]=l; }
  } else {
    #pragma unroll
    for(int q=0;q<4;q++){
      float* po=pacc+(size_t)pidx*128+dbase+q*4;
      po[0]=0.f; po[1]=0.f; po[2]=0.f; po[3]=0.f;
    }
    if(g8==0){ pml[(size_t)pidx*2]=-1e30f; pml[(size_t)pidx*2+1]=0.f; }
  }
}
__global__ void __launch_bounds__(128) muse_attn_combine_kernel(
        const float* __restrict__ pacc, const float* __restrict__ pml,
        const float* __restrict__ gate, float* __restrict__ out){
  __shared__ float sm[MUSE_ATTN_SPLITS];
  __shared__ float sl[MUSE_ATTN_SPLITS];
  __shared__ float sw[MUSE_ATTN_SPLITS];
  __shared__ float red[4];
  int qh=blockIdx.x, tid=threadIdx.x;
  int kh=qh>>4, qloc=qh&15;
  int base=((kh*16+qloc)*MUSE_ATTN_SPLITS)*2;
  if(tid<MUSE_ATTN_SPLITS){
    int s=tid;
    sm[s]=pml[base+s*2]; sl[s]=pml[base+s*2+1];
  }
  __syncthreads();
  if(tid==0){
    float M=-1e30f;
    #pragma unroll
    for(int s=0;s<MUSE_ATTN_SPLITS;s++) if(sl[s]>0.f) M=fmaxf(M,sm[s]);
    red[0]=M;
  }
  __syncthreads();
  float M=red[0];
  if(tid<MUSE_ATTN_SPLITS){
    int s=tid;
    float e=(sl[s]>0.f)?__expf(sm[s]-M):0.f;
    sm[s]=e;
    float w=sl[s]*e;
    #pragma unroll
    for(int o=16;o>0;o>>=1) w+=__shfl_xor(w,o);
    if(tid==0 || tid==32) red[1+(tid>>5)]=w;
  }
  __syncthreads();
  float L=red[1]+red[2];
  if(tid<MUSE_ATTN_SPLITS){ sw[tid]=(L>0.f)?(sm[tid]/L):0.f; }
  __syncthreads();
  int abase=((kh*16+qloc)*MUSE_ATTN_SPLITS)*128;
  float aa=0.f;
  #pragma unroll
  for(int s=0;s<MUSE_ATTN_SPLITS;s++) aa=fmaf(pacc[abase+s*128+tid],sw[s],aa);
  float gv=gate[qh*128+tid];
  out[qh*128+tid]=aa/(1.0f+__expf(-gv));
}

// ================= exp138b: fused Muse norms/Hadamard/silu kernels =================
DEV_INLINE void m_had512_inplace(float* buf, int tid){
  #pragma unroll
  for(int stage=1;stage<512;stage<<=1){
    if((tid&stage)==0){
      int j=tid|stage;
      float a=buf[tid], b=buf[j];
      buf[tid]=a+b; buf[j]=a-b;
    }
    __syncthreads();
  }
}
__global__ void __launch_bounds__(512) muse_norm_had512_kernel(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ signs, float* __restrict__ out, int N, float eps){
  __shared__ float buf[512];
  __shared__ float red[16];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  float ss=0.f;
  for(int i=tid;i<N;i+=512){ float v=x[i]; ss=fmaf(v,v,ss); }
  ss=mwarp_all_sum(ss);
  if(lane==0) red[warp]=ss;
  __syncthreads();
  if(warp==0){
    float v=(lane<16)?red[lane]:0.f;
    v=mwarp_all_sum(v);
    if(lane==0) red[0]=v;
  }
  __syncthreads();
  float inv=rsqrtf(red[0]/(float)N+eps);
  int idx=blockIdx.x*512+tid;
  buf[tid]=x[idx]*inv*(1.0f+w[idx])*signs[idx];
  __syncthreads();
  m_had512_inplace(buf,tid);
  float sc=0.04419417382415922f;
  out[idx]=buf[tid]*sc;
}
__global__ void __launch_bounds__(512) muse_silu_had512_kernel(
        const float* __restrict__ g, const float* __restrict__ u,
        const float* __restrict__ signs, float* __restrict__ out, int N){
  __shared__ float buf[512];
  int tid=threadIdx.x;
  int idx=blockIdx.x*512+tid;
  float gv=g[idx];
  float s=gv/(1.0f+__expf(-gv));
  buf[tid]=s*u[idx]*signs[idx];
  __syncthreads();
  m_had512_inplace(buf,tid);
  out[idx]=buf[tid]*0.04419417382415922f;
}
__global__ void __launch_bounds__(512) muse_postnorm_add_prenorm_had512_kernel(
        const float* __restrict__ o, const float* __restrict__ post_w,
        const float* __restrict__ x, const float* __restrict__ pre_w,
        const float* __restrict__ signs, float* __restrict__ xout, float* __restrict__ xrot,
        int N, float eps_post, float eps_pre){
  __shared__ float buf[512];
  __shared__ float red[16];
  __shared__ float red2[16];
  __shared__ float snew[13][512];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  float s1=0.f;
  for(int i=tid;i<N;i+=512){ float v=o[i]; s1=fmaf(v,v,s1); }
  s1=mwarp_all_sum(s1);
  if(lane==0) red[warp]=s1;
  __syncthreads();
  if(warp==0){
    float v=(lane<16)?red[lane]:0.f; v=mwarp_all_sum(v);
    if(lane==0) red[0]=v;
  }
  __syncthreads();
  float inv1=rsqrtf(red[0]/(float)N+eps_post);
  float s2=0.f;
  int n_iter=(N+511)/512;
  for(int j=0;j<n_iter;j++){
    int i=j*512+tid;
    if(i<N){
      float xo=x[i];
      float tmp=o[i]*inv1*(1.0f+post_w[i]);
      float xn=xo+tmp;
      snew[j][tid]=xn;
      s2=fmaf(xn,xn,s2);
    }
  }
  s2=mwarp_all_sum(s2);
  if(lane==0) red2[warp]=s2;
  __syncthreads();
  if(warp==0){
    float v=(lane<16)?red2[lane]:0.f; v=mwarp_all_sum(v);
    if(lane==0) red2[0]=v;
  }
  __syncthreads();
  float inv2=rsqrtf(red2[0]/(float)N+eps_pre);
  // write x for this block's chunk? x was not modified yet! Need write xnew for all elements.
  // Each block b only needs to write chunk b, but xnew for all chunks written by corresponding blocks.
  int b=blockIdx.x;
  int pos=b*512+tid;
  float vnew=snew[b][tid];
  xout[pos]=vnew;
  buf[tid]=vnew*inv2*(1.0f+pre_w[pos])*signs[pos];
  __syncthreads();
  m_had512_inplace(buf,tid);
  xrot[pos]=buf[tid]*0.04419417382415922f;
}
__global__ void __launch_bounds__(512) muse_postnorm_add_kernel(
        const float* __restrict__ md, const float* __restrict__ post_w,
        float* __restrict__ x, int N, float eps_post){
  __shared__ float red[16];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  float s1=0.f;
  for(int i=tid;i<N;i+=512){ float v=md[i]; s1=fmaf(v,v,s1); }
  s1=mwarp_all_sum(s1);
  if(lane==0) red[warp]=s1;
  __syncthreads();
  if(warp==0){
    float v=(lane<16)?red[lane]:0.f; v=mwarp_all_sum(v);
    if(lane==0) red[0]=v;
  }
  __syncthreads();
  float inv=rsqrtf(red[0]/(float)N+eps_post);
  int b=blockIdx.x;
  int pos=b*512+tid;
  if(pos<N) x[pos]+=md[pos]*inv*(1.0f+post_w[pos]);
}

template<int B>
__global__ void __launch_bounds__(512) muse_prewht_f16_512threads_kernel(
        const uint16_t* __restrict__ x, const float* __restrict__ signs,
        uint16_t* __restrict__ out, int T, int N){
  __shared__ float buf[B];
  int tid=threadIdx.x;
  int row=blockIdx.x, blk=blockIdx.y;
  int base=blk*B;
  if(row>=T || base>=N) return;
  const uint16_t* xr=x+(size_t)row*N+base;
  uint16_t* orow=out+(size_t)row*N+base;
  for(int i=tid;i<B;i+=512){
    __half h=*reinterpret_cast<const __half*>(xr+i);
    buf[i]=__half2float(h)*signs[base+i];
  }
  __syncthreads();
  #pragma unroll
  for(int stage=1; stage<B; stage<<=1){
    for(int p=tid; p<B/2; p+=512){
      int g=p/stage, off=p-g*stage;
      int i0=g*(stage<<1)+off, i1=i0+stage;
      float a=buf[i0], b=buf[i1];
      buf[i0]=a+b; buf[i1]=a-b;
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)B);
  for(int i=tid;i<B;i+=512){
    __half h=__float2half_rn(buf[i]*sc);
    orow[i]=*reinterpret_cast<uint16_t*>(&h);
  }
}

// ================= exp138b: lmhead dot2 MR16 (draft only) =================
__global__ void __launch_bounds__(256) muse_lmhead_prep_xh2_kernel(
        const float* __restrict__ x, uint32_t* __restrict__ xh2, int MR, int H){
  int p=blockIdx.x*256+threadIdx.x;
  int t=blockIdx.y;
  int np=H/2;
  if(p>=np || t>=MR) return;
  float2 v=*reinterpret_cast<const float2*>(x+(size_t)t*H+2*p);
  __half2 h=__floats2half2_rn(v.x,v.y);
  xh2[(size_t)t*np+p]=*reinterpret_cast<uint32_t*>(&h);
}
__global__ void __launch_bounds__(512) muse_lmhead_dot2_mr16_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const uint32_t* __restrict__ xh2, float* __restrict__ logits, int V){
  constexpr int MR=16, NR=4, H=6656, ROWB=4992, NG=52, NP=3328;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int wid=blockIdx.x*16+warp, totw=gridDim.x*16;
  for(int base=wid*NR; base<V; base+=totw*NR){
    float acc[NR][MR];
    #pragma unroll
    for(int j=0;j<NR;j++) for(int t=0;t<MR;t++) acc[j][t]=0.f;
    for(int g=0;g<NG;g++){
      __half2 w0[NR], w1[NR];
      #pragma unroll
      for(int j=0;j<NR;j++){
        const uint8_t* pp=payload+(size_t)(base+j)*ROWB+g*96+lane*3;
        uint32_t b=(uint32_t)pp[0]|((uint32_t)pp[1]<<8)|((uint32_t)pp[2]<<16);
        float f0=(float)((int)(b&63u)-32), f1=(float)((int)((b>>6)&63u)-32);
        float f2=(float)((int)((b>>12)&63u)-32), f3=(float)((int)((b>>18)&63u)-32);
        w0[j]=__floats2half2_rn(f0,f1);
        w1[j]=__floats2half2_rn(f2,f3);
      }
      int pbase=g*64+lane*2;
      #pragma unroll
      for(int t=0;t<MR;t++){
        uint2 xp=*reinterpret_cast<const uint2*>(xh2+(size_t)t*NP+pbase);
        __half2 x0=*reinterpret_cast<const __half2*>(&xp.x);
        __half2 x1=*reinterpret_cast<const __half2*>(&xp.y);
        #pragma unroll
        for(int j=0;j<NR;j++){
          acc[j][t]=amd_mixed_dot(w0[j],x0,acc[j][t],false);
          acc[j][t]=amd_mixed_dot(w1[j],x1,acc[j][t],false);
        }
      }
    }
    #pragma unroll
    for(int j=0;j<NR;j++){
      int row=base+j;
      if(row<V){
        float sc=mh2f(scales[row]);
        #pragma unroll
        for(int t=0;t<MR;t++){
          float a=mwarp_sum(acc[j][t])*sc;
          if(lane==0) logits[(size_t)t*V+row]=a;
        }
      }
    }
  }
}

// ================= exp138b: GQA Split-KV MR attention =================
#define MUSE_MR_ATTN_SPLITS 16
__global__ void __launch_bounds__(256) muse_attn_mr_split_kernel(
        const float* __restrict__ qraw, const uint16_t* __restrict__ hist_k,
        const uint16_t* __restrict__ hist_v, const uint16_t* __restrict__ new_k,
        const uint16_t* __restrict__ new_v, const float* __restrict__ inv_freq,
        float* __restrict__ pacc, float* __restrict__ pml,
        const int32_t* __restrict__ pos_ptr, int local, int MR, float eps, float qk_scale){
  int split=blockIdx.x, kh=blockIdx.y, qhalf=blockIdx.z;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int qloc=qhalf*8+warp;
  int qh=kh*16+qloc;
  int pos_base=*pos_ptr;
  __shared__ float s_kv[32][256];
  __shared__ float scs[8][128];
  if(local){
    for(int e=tid; e<MR*64; e+=256){
      int r=e>>6, d=e&63;
      float freq=(float)(pos_base+r)*inv_freq[d];
      scs[r][d]=cosf(freq); scs[r][64+d]=sinf(freq);
    }
  }
  __syncthreads();
  int d0=lane*4;
  float4 q[8];
  float m[8], l[8];
  float4 acc[8];
  #pragma unroll
  for(int r=0;r<8;r++){
    if(r<MR){
      float4 qr=*reinterpret_cast<const float4*>(qraw+(size_t)r*4096+qh*128+d0);
      float ss=qr.x*qr.x+qr.y*qr.y+qr.z*qr.z+qr.w*qr.w;
      ss=mwarp_all_sum(ss);
      float inv=rsqrtf(ss/128.0f+eps)*qk_scale;
      qr.x*=inv; qr.y*=inv; qr.z*=inv; qr.w*=inv;
      if(local){
        int bb=4*(lane&15);
        float sgn=(lane<16)?-1.0f:1.0f;
        float p0=__shfl_xor(qr.x,16), p1=__shfl_xor(qr.y,16), p2=__shfl_xor(qr.z,16), p3=__shfl_xor(qr.w,16);
        float c0=scs[r][bb], s0=scs[r][64+bb], c1=scs[r][bb+1], s1=scs[r][64+bb+1];
        float c2=scs[r][bb+2], s2=scs[r][64+bb+2], c3=scs[r][bb+3], s3=scs[r][64+bb+3];
        qr.x=qr.x*c0+sgn*p0*s0; qr.y=qr.y*c1+sgn*p1*s1;
        qr.z=qr.z*c2+sgn*p2*s2; qr.w=qr.w*c3+sgn*p3*s3;
      }
      q[r]=qr;
    }
    m[r]=-1e30f; l[r]=0.f; acc[r]=make_float4(0.f,0.f,0.f,0.f);
  }
  int lo0, hist_count;
  if(local){
    lo0=pos_base-2047; if(lo0<0) lo0=0;
    hist_count=pos_base-lo0; if(hist_count<0) hist_count=0; if(hist_count>2048) hist_count=2048;
  } else { lo0=0; hist_count=pos_base; }
  int total_keys=hist_count+MR;
  int start=split*total_keys/MUSE_MR_ATTN_SPLITS;
  int end=(split+1)*total_keys/MUSE_MR_ATTN_SPLITS;
  int isv=tid>>7;
  int dloc=tid&127;
  for(int base=start; base<end; base+=32){
    int clen=end-base; if(clen>32) clen=32;
    for(int tt=0; tt<clen; tt+=4){
      uint16_t vals[4];
      #pragma unroll
      for(int u=0;u<4;u++){
        int t=tt+u;
        if(t<clen){
          int keyidx=base+t;
          if(keyidx<hist_count){
            int hist_tok=lo0+keyidx;
            int slot=local?(hist_tok&2047):hist_tok;
            size_t off=((size_t)slot*2+kh)*128+dloc;
            vals[u]=isv?hist_v[off]:hist_k[off];
          } else {
            int ni=keyidx-hist_count;
            size_t off=((size_t)ni*2+kh)*128+dloc;
            vals[u]=isv?new_v[off]:new_k[off];
          }
        }
      }
      #pragma unroll
      for(int u=0;u<4;u++){
        int t=tt+u;
        if(t<clen) s_kv[t][tid]=mb2f(vals[u]);
      }
    }
    __syncthreads();
    #pragma unroll 1
    for(int t=0;t<clen;t++){
      int keyidx=base+t;
      bool ishist=keyidx<hist_count;
      int hist_tok=ishist?(lo0+keyidx):0;
      int ni=ishist?0:(keyidx-hist_count);
      float4 kv=*reinterpret_cast<const float4*>(&s_kv[t][d0]);
      float4 vv=*reinterpret_cast<const float4*>(&s_kv[t][128+d0]);
      #pragma unroll
      for(int r=0;r<8;r++){
        if(r<MR){
          bool vis;
          if(ishist){
            if(local){
              int lo_r=pos_base+r-2047; if(lo_r<0) lo_r=0;
              vis=(hist_tok>=lo_r) && (hist_tok<=pos_base+r);
            } else vis=(hist_tok<=pos_base+r);
          } else vis=(ni<=r);
          if(vis){
            float dot=q[r].x*kv.x+q[r].y*kv.y+q[r].z*kv.z+q[r].w*kv.w;
            dot=mwarp_all_sum(dot)*0.08838834764831845f;
            if(dot>m[r]){
              float corr=(l[r]==0.f)?0.f:__expf(m[r]-dot);
              l[r]*=corr;
              acc[r].x*=corr; acc[r].y*=corr; acc[r].z*=corr; acc[r].w*=corr;
              m[r]=dot;
            }
            float p=__expf(dot-m[r]);
            l[r]+=p;
            acc[r].x=fmaf(p,vv.x,acc[r].x); acc[r].y=fmaf(p,vv.y,acc[r].y);
            acc[r].z=fmaf(p,vv.z,acc[r].z); acc[r].w=fmaf(p,vv.w,acc[r].w);
          }
        }
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for(int r=0;r<8;r++){
    if(r<MR){
      int pidx=((r*32+qh)*MUSE_MR_ATTN_SPLITS)+split;
      if(end>start){
        float* po=pacc+(size_t)pidx*128+d0;
        po[0]=acc[r].x; po[1]=acc[r].y; po[2]=acc[r].z; po[3]=acc[r].w;
        if(lane==0){ pml[(size_t)pidx*2]=m[r]; pml[(size_t)pidx*2+1]=l[r]; }
      } else {
        float* po=pacc+(size_t)pidx*128+d0;
        po[0]=0.f; po[1]=0.f; po[2]=0.f; po[3]=0.f;
        if(lane==0){ pml[(size_t)pidx*2]=-1e30f; pml[(size_t)pidx*2+1]=0.f; }
      }
    }
  }
}
__global__ void __launch_bounds__(128) muse_attn_mr_combine_kernel(
        const float* __restrict__ pacc, const float* __restrict__ pml,
        const float* __restrict__ gate, float* __restrict__ out, int MR){
  __shared__ float sm[MUSE_MR_ATTN_SPLITS];
  __shared__ float sl[MUSE_MR_ATTN_SPLITS];
  __shared__ float sw[MUSE_MR_ATTN_SPLITS];
  __shared__ float red[4];
  int qh=blockIdx.x, r=blockIdx.y, tid=threadIdx.x;
  int pidx0=(r*32+qh)*MUSE_MR_ATTN_SPLITS;
  if(tid<MUSE_MR_ATTN_SPLITS){
    sm[tid]=pml[(size_t)(pidx0+tid)*2];
    sl[tid]=pml[(size_t)(pidx0+tid)*2+1];
  }
  __syncthreads();
  if(tid==0){
    float M=-1e30f;
    #pragma unroll
    for(int s=0;s<MUSE_MR_ATTN_SPLITS;s++) if(sl[s]>0.f) M=fmaxf(M,sm[s]);
    red[0]=M;
  }
  __syncthreads();
  float M=red[0];
  if(tid<MUSE_MR_ATTN_SPLITS){
    float e=(sl[tid]>0.f)?__expf(sm[tid]-M):0.f;
    sm[tid]=e;
    float w=sl[tid]*e;
    #pragma unroll
    for(int o=8;o>0;o>>=1) w+=__shfl_xor(w,o);
    if(tid==0) red[1]=w;
  }
  __syncthreads();
  float L=red[1];
  if(tid<MUSE_MR_ATTN_SPLITS){ sw[tid]=(L>0.f)?(sm[tid]/L):0.f; }
  __syncthreads();
  int abase=pidx0*128;
  float aa=0.f;
  #pragma unroll
  for(int s=0;s<MUSE_MR_ATTN_SPLITS;s++) aa=fmaf(pacc[abase+s*128+tid],sw[s],aa);
  int outidx=r*4096+qh*128+tid;
  float gv=gate[outidx];
  out[outidx]=aa/(1.0f+__expf(-gv));
}

// ---------------- host launchers ----------------
void muse_embed(torch::Tensor embed, torch::Tensor tok_dev, torch::Tensor out, int64_t H){
  int nb=((int)H+255)/256;
  muse_embed_kernel<<<nb,256,0,at::cuda::getCurrentCUDAStream().stream()>>>((const uint16_t*)embed.data_ptr(), tok_dev.data_ptr<int32_t>(), out.data_ptr<float>(), (int)H);
}
void muse_rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t N, double eps, int64_t centered){
  muse_rmsnorm_kernel<<<1,1024,0,at::cuda::getCurrentCUDAStream().stream()>>>(
    x.data_ptr<float>(), w.data_ptr<float>(), out.data_ptr<float>(), (int)N, (float)eps, (int)centered);
}
void muse_had512(torch::Tensor x, torch::Tensor signs, torch::Tensor out, int64_t N){
  int nb=(int)N/512;
  muse_had512_kernel<<<nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
    x.data_ptr<float>(), signs.data_ptr<float>(), out.data_ptr<float>(), (int)N);
}
void muse_had2048(torch::Tensor x, torch::Tensor signs, torch::Tensor out, int64_t N){
  int nb=(int)N/2048;
  muse_had2048_kernel<<<nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(x.data_ptr<float>(), signs.data_ptr<float>(), out.data_ptr<float>(), (int)N);
}
void muse_silu_mul(torch::Tensor g, torch::Tensor u, torch::Tensor out, int64_t N){
  int nb=((int)N+255)/256;
  muse_silu_mul_kernel<<<nb,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
    g.data_ptr<float>(), u.data_ptr<float>(), out.data_ptr<float>(), (int)N);
}
void muse_vec_add(torch::Tensor a, torch::Tensor b, torch::Tensor out, int64_t N){
  int nb=((int)N+255)/256;
  muse_vec_add_kernel<<<nb,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
    a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), (int)N);
}
void muse_kv_write(torch::Tensor kraw, torch::Tensor vraw, torch::Tensor inv_freq,
    torch::Tensor kcache, torch::Tensor vcache, torch::Tensor kscale, torch::Tensor vscale,
    torch::Tensor pos_dev, int64_t local, int64_t kv_mode, int64_t max_len, double eps){
  muse_kv_write_kernel<<<1,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
    kraw.data_ptr<float>(), vraw.data_ptr<float>(), inv_freq.data_ptr<float>(),
    (void*)kcache.data_ptr(), (void*)vcache.data_ptr(),
    (uint16_t*)kscale.data_ptr(), (uint16_t*)vscale.data_ptr(),
    pos_dev.data_ptr<int32_t>(), (int)local, (int)kv_mode, (int)max_len, (float)eps);
}
void muse_attn_decode(torch::Tensor qraw, torch::Tensor gate, torch::Tensor kcache, torch::Tensor vcache,
    torch::Tensor kscale, torch::Tensor vscale, torch::Tensor inv_freq, torch::Tensor out,
    torch::Tensor pos_dev, int64_t local, int64_t kv_mode, double eps, double qk_scale){
  muse_attn_decode_kernel<<<32,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
    qraw.data_ptr<float>(), gate.data_ptr<float>(), (const void*)kcache.data_ptr(), (const void*)vcache.data_ptr(),
    (const uint16_t*)kscale.data_ptr(), (const uint16_t*)vscale.data_ptr(), inv_freq.data_ptr<float>(),
    out.data_ptr<float>(), pos_dev.data_ptr<int32_t>(), (int)local, (int)kv_mode, (float)eps, (float)qk_scale);
}
void muse_lmhead_int6(torch::Tensor payload, torch::Tensor scales, torch::Tensor x, torch::Tensor logits,
    int64_t V_, int64_t MR_){
  int V=(int)V_, MR=(int)MR_;
  int grid=512;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  #define ML_MR(MR_) muse_lmhead_int6_mr_clean_kernel<MR_,6656><<<grid,512,0,st>>>( \
      payload.data_ptr<uint8_t>(), (const uint16_t*)scales.data_ptr(), x.data_ptr<float>(), \
      logits.data_ptr<float>(), V);
  if(MR==1){ ML_MR(1) } else if(MR==2){ ML_MR(2) } else if(MR==3){ ML_MR(3) } else if(MR==4){ ML_MR(4) }
  else if(MR==5){ ML_MR(5) } else if(MR==6){ ML_MR(6) } else if(MR==7){ ML_MR(7) } else if(MR==8){ ML_MR(8) }
  else if(MR==12){ ML_MR(12) } else if(MR==16){ ML_MR(16) } else TORCH_CHECK(false,"bad MR");
  #undef ML_MR
}

void muse_lmhead_int6_v2(torch::Tensor payload, torch::Tensor scales, torch::Tensor x,
        torch::Tensor logits, int64_t V_, int64_t MR_){
  int V=(int)V_, MR=(int)MR_;
  int grid=512;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  #define ML2(MR_,NR_) muse_lmhead_v2_kernel<MR_,NR_><<<grid,512,0,st>>>( \
      payload.data_ptr<uint8_t>(), (const uint16_t*)scales.data_ptr(), x.data_ptr<float>(), \
      logits.data_ptr<float>(), V);
  if(MR==1){ ML2(1,4) } else if(MR==2){ ML2(2,4) } else if(MR==4){ ML2(4,4) } else if(MR==8){ ML2(8,4) }
  else if(MR==16){ ML2(16,4) } else TORCH_CHECK(false,"bad MR v2");
  #undef ML2
}
void muse_attn_split(torch::Tensor qraw, torch::Tensor gate, torch::Tensor kcache, torch::Tensor vcache,
        torch::Tensor kscale, torch::Tensor vscale, torch::Tensor inv_freq, torch::Tensor out,
        torch::Tensor pacc, torch::Tensor pml, torch::Tensor pos_dev, int64_t local,
        int64_t kv_mode, double eps, double qk_scale){
  auto st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(MUSE_ATTN_SPLITS,2);
  muse_attn_split_kernel<<<grid,128,0,st>>>(qraw.data_ptr<float>(),(const void*)kcache.data_ptr(),
      (const void*)vcache.data_ptr(),(const uint16_t*)kscale.data_ptr(),(const uint16_t*)vscale.data_ptr(),
      inv_freq.data_ptr<float>(),pacc.data_ptr<float>(),pml.data_ptr<float>(),
      pos_dev.data_ptr<int32_t>(),(int)local,(int)kv_mode,(float)eps,(float)qk_scale);
  muse_attn_combine_kernel<<<32,128,0,st>>>(pacc.data_ptr<float>(),pml.data_ptr<float>(),
      gate.data_ptr<float>(),out.data_ptr<float>());
}
void muse_norm_had512(torch::Tensor x, torch::Tensor w, torch::Tensor signs,
        torch::Tensor out, int64_t N, double eps){
  int nb=(int)N/512;
  muse_norm_had512_kernel<<<nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      x.data_ptr<float>(),w.data_ptr<float>(),signs.data_ptr<float>(),out.data_ptr<float>(),(int)N,(float)eps);
}
void muse_silu_had512(torch::Tensor g, torch::Tensor u, torch::Tensor signs, torch::Tensor out, int64_t N){
  int nb=(int)N/512;
  muse_silu_had512_kernel<<<nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      g.data_ptr<float>(),u.data_ptr<float>(),signs.data_ptr<float>(),out.data_ptr<float>(),(int)N);
}
void muse_postnorm_add_prenorm_had512(torch::Tensor o, torch::Tensor post_w, torch::Tensor x,
        torch::Tensor pre_w, torch::Tensor signs, torch::Tensor xout, torch::Tensor xrot,
        int64_t N, double eps_post, double eps_pre){
  int nb=(int)N/512;
  muse_postnorm_add_prenorm_had512_kernel<<<nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      o.data_ptr<float>(),post_w.data_ptr<float>(),x.data_ptr<float>(),pre_w.data_ptr<float>(),
      signs.data_ptr<float>(),xout.data_ptr<float>(),xrot.data_ptr<float>(),(int)N,(float)eps_post,(float)eps_pre);
}
void muse_postnorm_add(torch::Tensor md, torch::Tensor post_w, torch::Tensor x, int64_t N, double eps_post){
  int nb=(int)N/512;
  muse_postnorm_add_kernel<<<nb,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      md.data_ptr<float>(),post_w.data_ptr<float>(),x.data_ptr<float>(),(int)N,(float)eps_post);
}
void muse_prewht_f16(torch::Tensor x, torch::Tensor signs, torch::Tensor out,
        int64_t T_, int64_t N_, int64_t B_){
  int T=(int)T_, N=(int)N_, B=(int)B_;
  dim3 grid(T, N/B);
  auto st=at::cuda::getCurrentCUDAStream().stream();
  if(B==512) muse_prewht_f16_512threads_kernel<512><<<grid,512,0,st>>>(
      (const uint16_t*)x.data_ptr(), signs.data_ptr<float>(), (uint16_t*)out.data_ptr(), T, N);
  else if(B==2048) muse_prewht_f16_512threads_kernel<2048><<<grid,512,0,st>>>(
      (const uint16_t*)x.data_ptr(), signs.data_ptr<float>(), (uint16_t*)out.data_ptr(), T, N);
  else TORCH_CHECK(false,"bad B prewht");
}
void muse_lmhead_prep_xh2(torch::Tensor x, torch::Tensor xh2, int64_t MR_, int64_t H_){
  int MR=(int)MR_, H=(int)H_;
  dim3 grid((H/2+255)/256, MR);
  muse_lmhead_prep_xh2_kernel<<<grid,256,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      x.data_ptr<float>(),(uint32_t*)xh2.data_ptr(),MR,H);
}
void muse_lmhead_dot2_mr16(torch::Tensor payload, torch::Tensor scales, torch::Tensor xh2,
        torch::Tensor logits, int64_t V_){
  muse_lmhead_dot2_mr16_kernel<<<512,512,0,at::cuda::getCurrentCUDAStream().stream()>>>(
      payload.data_ptr<uint8_t>(),(const uint16_t*)scales.data_ptr(),(const uint32_t*)xh2.data_ptr(),
      logits.data_ptr<float>(),(int)V_);
}
void muse_attn_mr_split(torch::Tensor qraw, torch::Tensor gate, torch::Tensor hist_k,
        torch::Tensor hist_v, torch::Tensor new_k, torch::Tensor new_v, torch::Tensor inv_freq,
        torch::Tensor out, torch::Tensor pacc, torch::Tensor pml, torch::Tensor pos_dev,
        int64_t local, int64_t MR_, double eps, double qk_scale){
  int MR=(int)MR_;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(MUSE_MR_ATTN_SPLITS,2,2);
  muse_attn_mr_split_kernel<<<grid,256,0,st>>>(qraw.data_ptr<float>(),
      (const uint16_t*)hist_k.data_ptr(),(const uint16_t*)hist_v.data_ptr(),
      (const uint16_t*)new_k.data_ptr(),(const uint16_t*)new_v.data_ptr(),
      inv_freq.data_ptr<float>(),pacc.data_ptr<float>(),pml.data_ptr<float>(),
      pos_dev.data_ptr<int32_t>(),(int)local,MR,(float)eps,(float)qk_scale);
  dim3 g2(32,MR);
  muse_attn_mr_combine_kernel<<<g2,128,0,st>>>(pacc.data_ptr<float>(),pml.data_ptr<float>(),
      gate.data_ptr<float>(),out.data_ptr<float>(),MR);
}

// ================= exp150: H-weighted residual INT4 lm_head add-on =================
__global__ void __launch_bounds__(256) muse_lmhead_hwres_gather_kernel(
        const float* __restrict__ x, const int32_t* __restrict__ cols,
        float* __restrict__ xres, int MR, int H, int Nres){
  int idx=blockIdx.x*256+threadIdx.x;
  int total=MR*Nres;
  if(idx>=total) return;
  int t=idx/Nres, j=idx-t*Nres;
  int c=cols[j];
  xres[idx]=x[(size_t)t*H+c];
}
__global__ void __launch_bounds__(256) muse_lmhead_hwres_add_kernel(
        const uint8_t* __restrict__ signs, const uint16_t* __restrict__ rscale,
        const float* __restrict__ xres, float* __restrict__ logits,
        int V, int Nres, int MR){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp;
  if(row>=V) return;
  int nb=Nres>>3;
  const uint8_t* ps=signs+(size_t)row*nb;
  float rs=mh2f(rscale[row]);
  for(int t=0;t<MR;t++){
    const float* xr=xres+(size_t)t*Nres;
    float acc=0.f;
    for(int b=lane;b<nb;b+=32){
      uint32_t v=(uint32_t)ps[b];
      const float* xp=xr+b*8;
      #pragma unroll
      for(int i=0;i<8;i++){
        float xi=xp[i];
        acc += ((v>>i)&1u) ? xi : -xi;
      }
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1) acc += __shfl_down(acc,off);
    if(lane==0) logits[(size_t)t*V+row] += acc*rs;
  }
}
void muse_lmhead_hwres_add(torch::Tensor x, torch::Tensor cols, torch::Tensor signs,
        torch::Tensor rscale, torch::Tensor xres, torch::Tensor logits,
        int64_t V_, int64_t MR_, int64_t H_){
  int V=(int)V_, MR=(int)MR_, H=(int)H_;
  int Nres=(int)cols.numel();
  hipStream_t st=at::cuda::getCurrentCUDAStream().stream();
  int total=MR*Nres;
  muse_lmhead_hwres_gather_kernel<<<(total+255)/256,256,0,st>>>(
      x.data_ptr<float>(), cols.data_ptr<int32_t>(), xres.data_ptr<float>(), MR, H, Nres);
  muse_lmhead_hwres_add_kernel<<<(V+7)/8,256,0,st>>>(
      (const uint8_t*)signs.data_ptr(), (const uint16_t*)rscale.data_ptr(),
      xres.data_ptr<float>(), logits.data_ptr<float>(), V, Nres, MR);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("muse_embed",&muse_embed);
  m.def("muse_rmsnorm",&muse_rmsnorm);
  m.def("muse_had512",&muse_had512);
  m.def("muse_had2048",&muse_had2048);
  m.def("muse_silu_mul",&muse_silu_mul);
  m.def("muse_vec_add",&muse_vec_add);
  m.def("muse_kv_write",&muse_kv_write);
  m.def("muse_attn_decode",&muse_attn_decode);
  m.def("muse_lmhead_int6",&muse_lmhead_int6);
  m.def("muse_lmhead_int6_v2",&muse_lmhead_int6_v2);
  m.def("muse_lmhead_prep_xh2",&muse_lmhead_prep_xh2);
  m.def("muse_lmhead_dot2_mr16",&muse_lmhead_dot2_mr16);
  m.def("muse_attn_mr_split",&muse_attn_mr_split);
  m.def("muse_prewht_f16",&muse_prewht_f16);
  m.def("muse_attn_split",&muse_attn_split);
  m.def("muse_norm_had512",&muse_norm_had512);
  m.def("muse_silu_had512",&muse_silu_had512);
  m.def("muse_postnorm_add_prenorm_had512",&muse_postnorm_add_prenorm_had512);
  m.def("muse_postnorm_add",&muse_postnorm_add);
  m.def("muse_lmhead_hwres_add",&muse_lmhead_hwres_add);
}
