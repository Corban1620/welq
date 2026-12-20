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
}
