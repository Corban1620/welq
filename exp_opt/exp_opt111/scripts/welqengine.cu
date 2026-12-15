// exp111: self-contained gfx1201 engine kernels for WELQ-Trellis-Col256 V2-L14-ICDF packed checkpoint.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define DEV_INLINE __device__ __forceinline__
DEV_INLINE uint32_t thash(uint32_t W){ uint32_t h=W*0x2C1B3C6Du; h^=(h>>16); return h; }
DEV_INLINE float bf16_to_f32(uint16_t b){ uint32_t u=((uint32_t)b)<<16; return *reinterpret_cast<float*>(&u); }

// ---------------- fused multi-matrix bucket ICDF Col256-Par-v5 GEMV (VAR23, MODE0, LDS0) ----------------
// W waves, SPLITK split-k, SF 0 direct-prev / 2 fixed ds_bpermute (unconditional compute then select)
// nsplit1/nsplit2: row-tile boundaries for mat index 0/1/2 (svec_all[mat*N + col]); su/dout/y indexed by global row.
template<int W,int SPLITK,int SF>
__global__ void __launch_bounds__(W*32) colmat_icdf_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
    const float* __restrict__ xrot, const float* __restrict__ svec_all, float* __restrict__ yrot_or_partials,
    int M, int N, int nsplit1, int nsplit2, const uint32_t* __restrict__ lut_u32, const float* __restrict__ dout){
  const uint16_t* licdf=(const uint16_t*)lut_u32;
  __shared__ float s_acc[8][32][8];
  int warp=threadIdx.x>>5;
  int lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int seg=blockIdx.y;
  int mat=(tr<nsplit1)?0:((tr<nsplit2)?1:2);
  const float* svec=svec_all+(size_t)mat*N;
  int ncg=N>>3;
  float acc[8]={0,0,0,0,0,0,0,0};
  const uint4* prow=packed+(size_t)tr*(N>>3)*32;
  constexpr int L=10, kk=4;
  for(int cg0=seg*W+warp; cg0<ncg; cg0+=W*SPLITK){
    uint4 wv=prow[(size_t)cg0*32+lane];
    uint32_t words4[4]={wv.x,wv.y,wv.z,wv.w};
    uint32_t pwords4[4]={0,0,0,0};
    if (SF==0 && lane>0){ uint4 pv4=prow[(size_t)cg0*32+(lane-1)]; pwords4[0]=pv4.x; pwords4[1]=pv4.y; pwords4[2]=pv4.z; pwords4[3]=pv4.w; }
    #pragma unroll 1
    for(int p=0;p<4;p++){
      int ca=2*p, cb=2*p+1;
      uint32_t segA=(words4[ca>>1]>>((ca&1)*16))&0xFFFFu;
      uint32_t segB=(words4[cb>>1]>>((cb&1)*16))&0xFFFFu;
      uint32_t prevA, prevB;
      if (SF==0){
        prevA=(lane==0)?0u:((pwords4[ca>>1]>>((ca&1)*16))&0xFFFFu);
        prevB=(lane==0)?0u:((pwords4[cb>>1]>>((cb&1)*16))&0xFFFFu);
      } else {
        uint32_t addr=((lane-1)&31)<<2;
        uint32_t rA=__builtin_amdgcn_ds_bpermute(addr, segA);
        uint32_t rB=__builtin_amdgcn_ds_bpermute(addr, segB);
        prevA=(lane==0)?0u:rA;
        prevB=(lane==0)?0u:rB;
      }
      float xa=xrot[cg0*8+ca]*svec[cg0*8+ca];
      float xb=xrot[cg0*8+cb]*svec[cg0*8+cb];
      uint32_t bitsA=(segA<<L)|(prevA>>(16-L));
      uint32_t bitsB=(segB<<L)|(prevB>>(16-L));
      constexpr int WMASK=(1<<(L+kk))-1;
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wa=(bitsA>>(sl*kk))&WMASK;
        uint32_t Wb=(bitsB>>(sl*kk))&WMASK;
        uint32_t ha=thash(Wa);
        uint32_t b0a=ha>>24, b1a=(ha>>16)&255u;
        uint32_t w0a=(uint32_t)licdf[b0a&127u]^((b0a>>7)?0x8000u:0u);
        uint32_t w1a=(uint32_t)licdf[b1a&127u]^((b1a>>7)?0x8000u:0u);
        uint32_t wa_bits=w0a|(w1a<<16);
        uint32_t hb=thash(Wb);
        uint32_t b0b=hb>>24, b1b=(hb>>16)&255u;
        uint32_t w0b=(uint32_t)licdf[b0b&127u]^((b0b>>7)?0x8000u:0u);
        uint32_t w1b=(uint32_t)licdf[b1b&127u]^((b1b>>7)?0x8000u:0u);
        uint32_t wb_bits=w0b|(w1b<<16);
        int base=sl*2;
        __half2 hva=*reinterpret_cast<__half2*>(&wa_bits);
        __half2 hvb=*reinterpret_cast<__half2*>(&wb_bits);
        float2 fa=__half22float2(hva), fb=__half22float2(hvb);
        acc[base+0]+=fa.x*xa; acc[base+1]+=fa.y*xa;
        acc[base+0]+=fb.x*xb; acc[base+1]+=fb.y*xb;
      }
    }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if (SPLITK==1){
    if (warp==0){
      float aacc[8];
      #pragma unroll
      for(int i=0;i<8;i++){ float ss=0.f; for(int w=0;w<W;w++) ss+=s_acc[w][lane][i]; aacc[i]=ss; }
      #pragma unroll
      for(int i=0;i<8;i++) aacc[i]*=su[row0+i];
      #pragma unroll
      for(int i=0;i<8;i+=2){ float u=aacc[i], v=aacc[i+1]; aacc[i]=u+v; aacc[i+1]=u-v; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u=aacc[i], v=aacc[i+2]; aacc[i]=u+v; aacc[i+2]=u-v; float u2=aacc[i+1], v2=aacc[i+3]; aacc[i+1]=u2+v2; aacc[i+3]=u2-v2; }
      { float u=aacc[0],v=aacc[4]; aacc[0]=u+v; aacc[4]=u-v;
        float u2=aacc[1],v2=aacc[5]; aacc[1]=u2+v2; aacc[5]=u2-v2;
        float u3=aacc[2],v3=aacc[6]; aacc[2]=u3+v3; aacc[6]=u3-v3;
        float u4=aacc[3],v4=aacc[7]; aacc[3]=u4+v4; aacc[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(aacc[i],xm);
          float u=aacc[i];
          aacc[i]=((lane>>stage)&1)? (other-u) : (u+other);
        }
      }
      const float sc=1.0f/sqrtf(128.0f);
      #pragma unroll
      for(int i=0;i<8;i++) yrot_or_partials[row0+i]=aacc[i]*sc*dout[row0+i];
    }
  } else {
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int w=0;w<W;w++) ss+=s_acc[w][lane][i];
      yrot_or_partials[((size_t)seg*M)+row0+i]=ss;
    }
  }
}
void launch_engine_colmat(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec_all, torch::Tensor dout,
                          torch::Tensor y, int64_t M_, int64_t N_, int64_t W_, int64_t SK_, int64_t SF_, int64_t nsplit1_, int64_t nsplit2_, torch::Tensor lut_u32){
  int M=(int)M_, N=(int)N_, nsplit1=(int)nsplit1_, nsplit2=(int)nsplit2_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(M/256,(unsigned)SK_);
  const uint32_t* lut=(const uint32_t*)lut_u32.data_ptr();
  #define DE(W,SK,SF) if(W_==W&&SK_==SK&&SF_==SF){ colmat_icdf_kernel<W,SK,SF><<<grid,W*32,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), svec_all.data_ptr<float>(), y.data_ptr<float>(), M, N, nsplit1, nsplit2, lut, dout.data_ptr<float>()); }
  DE(4,16,2) DE(8,16,0) DE(4,16,0) DE(8,32,0) DE(8,16,2) DE(4,32,0) DE(8,32,2) DE(4,8,0) DE(8,8,0) DE(4,4,0) DE(8,4,0)
  #undef DE
}
// ---------------- epilogue (Had128 block + su + dout), same as exp110 col256_epilogue2 ----------------
__global__ void __launch_bounds__(128) engine_epilogue_kernel(const float* __restrict__ partials, const float* __restrict__ su, const float* __restrict__ dout, float* __restrict__ y, int M, int splitk){
  __shared__ float s[4][32];
  int row0=blockIdx.x*128;
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int row=row0+tid;
  float v=0.f;
  if (row<M){
    #pragma unroll 4
    for(int sp=0;sp<splitk;sp++) v+=partials[(size_t)sp*M+row];
    v*=su[row];
  }
  for(int st=0;st<5;st++){
    int m=1<<st;
    float other=__shfl_xor(v,m);
    v=((tid&m)? (other-v):(v+other));
  }
  s[warp][lane]=v;
  __syncthreads();
  float oth=s[warp^1][lane];
  float u=v;
  v=((warp&1)? (oth-u):(u+oth));
  __syncthreads();
  s[warp][lane]=v;
  __syncthreads();
  float oth2=s[warp^2][lane];
  v=((warp&2)? (oth2-v):(v+oth2));
  if (row<M) y[row]=v*(1.0f/sqrtf(128.0f))*dout[row];
}
void launch_engine_epilogue(torch::Tensor partials, torch::Tensor su, torch::Tensor dout, torch::Tensor y, int64_t M_, int64_t splitk){
  int M=(int)M_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  engine_epilogue_kernel<<<(M+127)/128,128,0,stream>>>(partials.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,(int)splitk);
}
// ---------------- pre-WHT engine: out = normalized Had4096 blocks(x * din) ----------------
__global__ void __launch_bounds__(1024) wht_pre_engine_kernel(const float* __restrict__ x, const float* __restrict__ din, float* __restrict__ out){
  __shared__ float4 sbuf[2][1024];
  int base=blockIdx.x*4096;
  int tid=threadIdx.x;
  float4 xv=((const float4*)(x+base))[tid];
  float4 dv=((const float4*)(din+base))[tid];
  float a=xv.x*dv.x, b=xv.y*dv.y, c=xv.z*dv.z, d=xv.w*dv.w;
  { float u=a,v=b; a=u+v; b=u-v; u=c; v=d; c=u+v; d=u-v; }
  { float u=a,v=c; a=u+v; c=u-v; u=b; v=d; b=u+v; d=u-v; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float oa=__shfl_xor(a,m), ob=__shfl_xor(b,m), oc=__shfl_xor(c,m), od=__shfl_xor(d,m);
    bool hi=((tid&m)!=0);
    a=hi? (oa-a):(a+oa); b=hi? (ob-b):(b+ob); c=hi? (oc-c):(c+oc); d=hi? (od-d):(d+od);
  }
  int cur=0;
  sbuf[0][tid]=make_float4(a,b,c,d);
  __syncthreads();
  #pragma unroll
  for(int b5=0;b5<5;b5++){
    int bit=1<<(b5+5);
    int partner=tid^bit;
    float4 mine=sbuf[cur][tid];
    float4 oth=sbuf[cur][partner];
    bool hi=((tid&bit)!=0);
    float4 res=hi? make_float4(oth.x-mine.x,oth.y-mine.y,oth.z-mine.z,oth.w-mine.w)
                  : make_float4(mine.x+oth.x,mine.y+oth.y,mine.z+oth.z,mine.w+oth.w);
    sbuf[cur^1][tid]=res;
    cur^=1;
    __syncthreads();
  }
  float4 vv=sbuf[cur][tid];
  float sc=1.0f/64.0f;
  ((float4*)(out+base))[tid]=make_float4(vv.x*sc,vv.y*sc,vv.z*sc,vv.w*sc);
}
void launch_engine_prewht(torch::Tensor x, torch::Tensor din, torch::Tensor out){
  int N=x.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  wht_pre_engine_kernel<<<N/4096,1024,0,stream>>>(x.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>());
}
// ---------------- RMSNorm fp32 ----------------
__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n, float eps){
  __shared__ float s[256];
  int tid=threadIdx.x;
  float ss=0.f;
  for(int i=tid;i<n;i+=256){ float v=x[i]; ss+=v*v; }
  s[tid]=ss;
  __syncthreads();
  for(int st=128;st>0;st>>=1){ if(tid<st) s[tid]+=s[tid+st]; __syncthreads(); }
  float rstd=rsqrtf(s[0]/(float)n+eps);
  for(int i=tid;i<n;i+=256) y[i]=x[i]*rstd*w[i];
}
void launch_engine_rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t n, double eps){
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  rmsnorm_kernel<<<1,256,0,stream>>>(x.data_ptr<float>(),w.data_ptr<float>(),y.data_ptr<float>(),(int)n,(float)eps);
}
// ---------------- add in place ----------------
__global__ void add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n) a[i]+=b[i];
}
void launch_engine_add(torch::Tensor a, torch::Tensor b){
  int n=a.numel(); hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  add_inplace_kernel<<<(n+255)/256,256,0,stream>>>(a.data_ptr<float>(),b.data_ptr<float>(),n);
}
// ---------------- embed bf16 gather ----------------
__global__ void embed_kernel(const uint16_t* __restrict__ w, const int64_t* __restrict__ ids, float* __restrict__ out, int hidden){
  int d=blockIdx.x*256+threadIdx.x;
  if(d<hidden){ int64_t id=ids[0]; out[d]=bf16_to_f32(w[(size_t)id*hidden+d]); }
}
void launch_engine_embed(torch::Tensor w_bf16, torch::Tensor ids, torch::Tensor out, int64_t hidden){
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  embed_kernel<<<(int)((hidden+255)/256),256,0,stream>>>((const uint16_t*)w_bf16.data_ptr(), (const int64_t*)ids.data_ptr(), out.data_ptr<float>(), (int)hidden);
}
// ---------------- silu(gate)*up ----------------
__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n){
  int i=blockIdx.x*256+threadIdx.x;
  if(i<n){ float x=g[i]; out[i]=(x/(1.0f+__expf(-x)))*u[i]; }
}
void launch_engine_silu_mul(torch::Tensor g, torch::Tensor u, torch::Tensor out, int64_t n){
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  silu_mul_kernel<<<(int)((n+255)/256),256,0,stream>>>(g.data_ptr<float>(),u.data_ptr<float>(),out.data_ptr<float>(),(int)n);
}
// ---------------- QK RMSNorm + RoPE + KV cache write (grid 40 blocks: 0..31 q heads, 32..39 k heads) ----------------
__global__ void __launch_bounds__(128) qk_rope_kv_kernel(float* __restrict__ qkv, const float* __restrict__ qnorm, const float* __restrict__ knorm,
    const float* __restrict__ invfreq, float* __restrict__ kcache, float* __restrict__ vcache, const int32_t* __restrict__ pos_buf, float eps){
  int bh=blockIdx.x; int tid=threadIdx.x;
  int pos=pos_buf[0];
  bool isq=bh<32;
  int head=isq? bh : (bh-32);
  float* base=isq? (qkv + head*128) : (qkv + 4096 + head*128);
  float x=base[tid];
  __shared__ float s[4];
  float v=x*x;
  for(int off=16;off>0;off>>=1) v+=__shfl_down(v,off);
  if((tid&31)==0) s[tid>>5]=v;
  __syncthreads();
  if(tid==0){ float tot=s[0]+s[1]+s[2]+s[3]; s[0]=rsqrtf(tot/128.0f+eps); }
  __syncthreads();
  float rstd=s[0];
  const float* nw=isq? qnorm : knorm;
  float val=x*rstd*nw[tid];
  __shared__ float svals[128];
  svals[tid]=val;
  __syncthreads();
  int i=tid&63;
  float ang=(float)pos*invfreq[i];
  float cs=cosf(ang), sn=sinf(ang);
  float partner=(tid<64)? svals[tid+64] : svals[tid-64];
  float outv;
  if(tid<64) outv=val*cs - partner*sn;
  else outv=val*cs + partner*sn;
  if(isq){ base[tid]=outv; }
  else {
    size_t off=((size_t)pos*8 + head)*128 + tid;
    kcache[off]=outv;
    vcache[off]=qkv[5120 + head*128 + tid];
  }
}
void launch_engine_qk_rope_kv(torch::Tensor qkv, torch::Tensor qnorm, torch::Tensor knorm, torch::Tensor invfreq,
                              torch::Tensor kcache, torch::Tensor vcache, torch::Tensor pos_buf, double eps){
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  qk_rope_kv_kernel<<<40,128,0,stream>>>(qkv.data_ptr<float>(),qnorm.data_ptr<float>(),knorm.data_ptr<float>(),invfreq.data_ptr<float>(),
      kcache.data_ptr<float>(),vcache.data_ptr<float>(),pos_buf.data_ptr<int32_t>(),(float)eps);
}
// ---------------- B=1 GQA decode attention (32 q heads / 8 kv heads, hd=128, static Tmax<=4096) ----------------
__global__ void __launch_bounds__(128) attn_decode_kernel(const float* __restrict__ q, const float* __restrict__ kcache, const float* __restrict__ vcache,
    float* __restrict__ out, const int32_t* __restrict__ pos_buf, float scale){
  __shared__ float sq[128];
  __shared__ float s_scores[4096];
  __shared__ float sm[4];
  int h=blockIdx.x; int tid=threadIdx.x; int warp=tid>>5, lane=tid&31;
  int pos=pos_buf[0];
  int kvh=h>>2;
  sq[tid]=q[h*128+tid];
  __syncthreads();
  // warp-parallel t: each warp handles t = warp, warp+4, ...; coalesced 32-dim chunks
  for(int t=warp;t<=pos;t+=4){
    const float* kp=kcache+((size_t)t*8+kvh)*128;
    float s=0.f;
    #pragma unroll
    for(int c=0;c<4;c++){ int d=lane+c*32; s+=sq[d]*kp[d]; }
    for(int off=16;off>0;off>>=1) s+=__shfl_down(s,off);
    if(lane==0) s_scores[t]=s*scale;
  }
  __syncthreads();
  float lm=-1e30f;
  for(int t=tid;t<=pos;t+=128) lm=fmaxf(lm,s_scores[t]);
  for(int off=16;off>0;off>>=1) lm=fmaxf(lm,__shfl_xor(lm,off));
  if(lane==0) sm[warp]=lm;
  __syncthreads();
  float mx=fmaxf(fmaxf(sm[0],sm[1]),fmaxf(sm[2],sm[3]));
  __syncthreads();
  float ss=0.f;
  for(int t=tid;t<=pos;t+=128){ float e=__expf(s_scores[t]-mx); s_scores[t]=e; ss+=e; }
  for(int off=16;off>0;off>>=1) ss+=__shfl_xor(ss,off);
  if(lane==0) sm[warp]=ss;
  __syncthreads();
  float inv=1.f/(sm[0]+sm[1]+sm[2]+sm[3]);
  float acc=0.f;
  for(int t=0;t<=pos;t++) acc+=s_scores[t]*vcache[((size_t)t*8+kvh)*128+tid];
  out[h*128+tid]=acc*inv;
}
void launch_engine_attn(torch::Tensor q, torch::Tensor kcache, torch::Tensor vcache, torch::Tensor out, torch::Tensor pos_buf, double scale){
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  attn_decode_kernel<<<32,128,0,stream>>>(q.data_ptr<float>(),kcache.data_ptr<float>(),vcache.data_ptr<float>(),out.data_ptr<float>(),pos_buf.data_ptr<int32_t>(),(float)scale);
}

__global__ void __launch_bounds__(128) engine_epilogue_add_kernel(const float* __restrict__ partials, const float* __restrict__ su, const float* __restrict__ dout, float* __restrict__ h, int M, int splitk){
  __shared__ float s[4][32];
  int row0=blockIdx.x*128;
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int row=row0+tid;
  float v=0.f;
  if (row<M){
    #pragma unroll 4
    for(int sp=0;sp<splitk;sp++) v+=partials[(size_t)sp*M+row];
    v*=su[row];
  }
  for(int st=0;st<5;st++){
    int m=1<<st;
    float other=__shfl_xor(v,m);
    v=((tid&m)? (other-v):(v+other));
  }
  s[warp][lane]=v;
  __syncthreads();
  float oth=s[warp^1][lane];
  float u=v;
  v=((warp&1)? (oth-u):(u+oth));
  __syncthreads();
  s[warp][lane]=v;
  __syncthreads();
  float oth2=s[warp^2][lane];
  v=((warp&2)? (oth2-v):(v+oth2));
  if (row<M) h[row]+=v*(1.0f/sqrtf(128.0f))*dout[row];
}
void launch_engine_epilogue_add(torch::Tensor partials, torch::Tensor su, torch::Tensor dout, torch::Tensor h, int64_t M_, int64_t splitk){
  int M=(int)M_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  engine_epilogue_add_kernel<<<(M+127)/128,128,0,stream>>>(partials.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),h.data_ptr<float>(),M,(int)splitk);
}
// fused RMSNorm(x)*w then pre-WHT(din) for N=4096: out = normH4096((x*w*rstd)*din)
__global__ void __launch_bounds__(1024) norm_prewht_kernel(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ din, float* __restrict__ out, float eps){
  __shared__ float4 sbuf[2][1024];
  __shared__ float sred[32];
  int tid=threadIdx.x;
  float4 xv=((const float4*)x)[tid];
  float ss=xv.x*xv.x+xv.y*xv.y+xv.z*xv.z+xv.w*xv.w;
  for(int off=16;off>0;off>>=1) ss+=__shfl_down(ss,off);
  if((tid&31)==0) sred[tid>>5]=ss;
  __syncthreads();
  if(tid==0){ float tot=0.f; for(int i=0;i<32;i++) tot+=sred[i]; sred[0]=rsqrtf(tot/4096.0f+eps); }
  __syncthreads();
  float rstd=sred[0];
  float4 wv=((const float4*)w)[tid]; float4 dv=((const float4*)din)[tid];
  float a=xv.x*rstd*wv.x*dv.x, b=xv.y*rstd*wv.y*dv.y, c=xv.z*rstd*wv.z*dv.z, d=xv.w*rstd*wv.w*dv.w;
  { float u=a,v=b; a=u+v; b=u-v; u=c; v=d; c=u+v; d=u-v; }
  { float u=a,v=c; a=u+v; c=u-v; u=b; v=d; b=u+v; d=u-v; }
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float oa=__shfl_xor(a,m), ob=__shfl_xor(b,m), oc=__shfl_xor(c,m), od=__shfl_xor(d,m);
    bool hi=((tid&m)!=0);
    a=hi? (oa-a):(a+oa); b=hi? (ob-b):(b+ob); c=hi? (oc-c):(c+oc); d=hi? (od-d):(d+od);
  }
  int cur=0;
  sbuf[0][tid]=make_float4(a,b,c,d);
  __syncthreads();
  #pragma unroll
  for(int b5=0;b5<5;b5++){
    int bit=1<<(b5+5);
    int partner=tid^bit;
    float4 mine=sbuf[cur][tid];
    float4 oth=sbuf[cur][partner];
    bool hi=((tid&bit)!=0);
    float4 res=hi? make_float4(oth.x-mine.x,oth.y-mine.y,oth.z-mine.z,oth.w-mine.w)
                  : make_float4(mine.x+oth.x,mine.y+oth.y,mine.z+oth.z,mine.w+oth.w);
    sbuf[cur^1][tid]=res; cur^=1;
    __syncthreads();
  }
  float4 vv=sbuf[cur][tid]; float sc=1.0f/64.0f;
  ((float4*)out)[tid]=make_float4(vv.x*sc,vv.y*sc,vv.z*sc,vv.w*sc);
}
void launch_engine_norm_prewht(torch::Tensor x, torch::Tensor w, torch::Tensor din, torch::Tensor out, double eps){
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  norm_prewht_kernel<<<1,1024,0,stream>>>(x.data_ptr<float>(),w.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>(),(float)eps);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("colmat",&launch_engine_colmat);
  m.def("epilogue",&launch_engine_epilogue);
  m.def("epilogue_add",&launch_engine_epilogue_add);
  m.def("norm_prewht",&launch_engine_norm_prewht);
  m.def("prewht",&launch_engine_prewht);
  m.def("rmsnorm",&launch_engine_rmsnorm);
  m.def("add_",&launch_engine_add);
  m.def("embed",&launch_engine_embed);
  m.def("silu_mul",&launch_engine_silu_mul);
  m.def("qk_rope_kv",&launch_engine_qk_rope_kv);
  m.def("attn",&launch_engine_attn);
}
