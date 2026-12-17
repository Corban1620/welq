// exp122 Phase 4I: native gfx1201 HIP kernels for Qwen4-35B-A3B B=1 decode.
// FP32 activation path with exact float WELQ / INT8 / INT6 / Engram dequantization.
// Every kernel is compiled/audited with -Rpass-analysis=kernel-resource-usage
// (0 private bytes, 0 VGPR spills, 0 SGPR spills).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define DEV __device__ __forceinline__
DEV uint32_t q4_ds_prev(uint32_t v,int lane){ return (uint32_t)__builtin_amdgcn_ds_bpermute((((lane-1)&31)<<2), v); }

DEV float b2f(uint16_t b){ uint32_t u=((uint32_t)b)<<16; return __uint_as_float(u); }
DEV uint16_t f2b(float f){ uint32_t u=__float_as_uint(f); u += 0x7FFFu + ((u>>16)&1u); return (uint16_t)(u>>16); }
DEV float rbf(float f){ return b2f(f2b(f)); }
DEV float sigmoidf(float x){ return 1.0f/(1.0f+__expf(-x)); }
DEV float sigmoid_acc(float x){ return 1.0f/(1.0f+expf(-x)); }
DEV float siluf(float x){ return x/(1.0f+__expf(-x)); }
DEV float softplusf(float x){ return x>20.0f?x:log1pf(expf(x)); }

DEV float warp_sum_down(float v){ for(int o=16;o>0;o>>=1) v+=__shfl_down(v,o); return v; }
DEV float warp_all_sum(float v){ for(int o=16;o>0;o>>=1) v+=__shfl_xor(v,o); return v; }
DEV float warp_all_max(float v){ for(int o=16;o>0;o>>=1) v=fmaxf(v,__shfl_xor(v,o)); return v; }

template<int EPI>
DEV float apply_epi(float v){
  if constexpr(EPI==1) return siluf(v*0.25f);
  else if constexpr(EPI==2) return 2.0f*sigmoidf(v*0.25f);
  else return v;
}

// ---------------- embed ----------------
__global__ void __launch_bounds__(256) embed_repeat_kernel(const uint16_t* __restrict__ emb,
        const int32_t* __restrict__ tok, float* __restrict__ h, int Hdim){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=4*Hdim) return;
  int d=i%Hdim; int t=tok[0];
  float v=b2f(emb[(size_t)t*Hdim+d]);
  h[i]=v;
}

// ---------------- group RMSNorm with (1+w) (Qwen4MoeTextRMSNorm) ----------------
__global__ void __launch_bounds__(256) rmsnorm_groups_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ w, float* __restrict__ out, int G, int n_groups, int w_repeat, float eps){
  int g=blockIdx.x, tid=threadIdx.x;
  if(g>=n_groups) return;
  const float* xr=x+(size_t)g*G;
  float* orow=out+(size_t)g*G;
  float ss=0.f;
  for(int i=tid;i<G;i+=blockDim.x){ float v=xr[i]; ss+=v*v; }
  ss=warp_sum_down(ss);
  __shared__ float red[8];
  if((tid&31)==0) red[tid>>5]=ss;
  __syncthreads();
  if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; red[0]=rsqrtf(s/(float)G + eps); }
  __syncthreads();
  float rstd=red[0];
  for(int i=tid;i<G;i+=blockDim.x){
    float wv=b2f(w[w_repeat? i : (size_t)g*G+i]);
    orow[i]=xr[i]*rstd*(1.0f+wv);
  }
}

// ---------------- raw BF16 GEMV ----------------
template<int EPI>
__global__ void __launch_bounds__(256) gemv_bf16_blockrow_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, int M, int N){
  int row=blockIdx.x; if(row>=M) return;
  int tid=threadIdx.x;
  const uint16_t* wr=W+(size_t)row*N;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  for(int j=tid*8;j<N;j+=blockDim.x*8){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
  }
  float acc=(a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
  acc=warp_sum_down(acc);
  __shared__ float red[8];
  if((tid&31)==0) red[tid>>5]=acc;
  __syncthreads();
  if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; y[row]=apply_epi<EPI>(s); }
}

template<int EPI>
__global__ void __launch_bounds__(1024) gemv_bf16_blockrow1024_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, int M, int N){
  int row=blockIdx.x; if(row>=M) return;
  int tid=threadIdx.x;
  const uint16_t* wr=W+(size_t)row*N;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  for(int j=tid*8;j<N;j+=1024*8){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
  }
  float acc=(a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
  acc=warp_sum_down(acc);
  __shared__ float red[32];
  int warp=tid>>5, lane=tid&31;
  if(lane==0) red[warp]=acc;
  __syncthreads();
  if(tid==0){ float s=0.f; for(int k=0;k<32;k++) s+=red[k]; y[row]=apply_epi<EPI>(s); }
}

template<int EPI>
__global__ void __launch_bounds__(256) gemv_bf16_warprow_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp;
  if(row>=M) return;
  const uint16_t* wr=W+(size_t)row*N;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
  }
  float acc=(a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
  acc=warp_sum_down(acc);
  if(lane==0) y[row]=apply_epi<EPI>(acc);
}

template<int EPI>
__global__ void __launch_bounds__(256) gemv_bf16_split2_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int pair=warp>>1, sub=warp&1;
  int row=blockIdx.x*4+pair;
  __shared__ float red[4][2];
  if(row<M){
    int half=N>>1;
    const uint16_t* wr=W+(size_t)row*N;
    int j0=sub*half+lane*8;
    int jend=(sub+1)*half;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
    for(int j=j0;j<jend;j+=256){
      uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
      uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
      a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
      a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
      a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
      a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
      a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
      a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
      a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
      a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
    }
    float acc=(a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
    acc=warp_sum_down(acc);
    if(lane==0) red[pair][sub]=acc;
  }
  __syncthreads();
  if(row<M && sub==0 && lane==0) y[row]=apply_epi<EPI>(red[pair][0]+red[pair][1]);
}

template<int EPI>
__global__ void __launch_bounds__(256) gemv_bf16_warprow4_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row0=blockIdx.x*32+warp*4;
  if(row0>=M) return;
  int rows=M-row0; if(rows>4) rows=4;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint4 w0=*reinterpret_cast<const uint4*>(W+(size_t)(row0+0)*N+j);
    uint4 w1=*reinterpret_cast<const uint4*>(W+(size_t)(row0+1)*N+j);
    uint4 w2=*reinterpret_cast<const uint4*>(W+(size_t)(row0+2)*N+j);
    uint4 w3=*reinterpret_cast<const uint4*>(W+(size_t)(row0+3)*N+j);
    uint32_t u[4][4]={{w0.x,w0.y,w0.z,w0.w},{w1.x,w1.y,w1.z,w1.w},{w2.x,w2.y,w2.z,w2.w},{w3.x,w3.y,w3.z,w3.w}};
    #pragma unroll
    for(int r=0;r<4;r++){
      float s=0.f;
      uint32_t q0=u[r][0],q1=u[r][1],q2=u[r][2],q3=u[r][3];
      s=fmaf(x[j+0],b2f((uint16_t)(q0&0xFFFFu)),s);
      s=fmaf(x[j+1],b2f((uint16_t)(q0>>16)),s);
      s=fmaf(x[j+2],b2f((uint16_t)(q1&0xFFFFu)),s);
      s=fmaf(x[j+3],b2f((uint16_t)(q1>>16)),s);
      s=fmaf(x[j+4],b2f((uint16_t)(q2&0xFFFFu)),s);
      s=fmaf(x[j+5],b2f((uint16_t)(q2>>16)),s);
      s=fmaf(x[j+6],b2f((uint16_t)(q3&0xFFFFu)),s);
      s=fmaf(x[j+7],b2f((uint16_t)(q3>>16)),s);
      if(r==0) a0+=s; else if(r==1) a1+=s; else if(r==2) a2+=s; else a3+=s;
    }
  }
  a0=warp_sum_down(a0); a1=warp_sum_down(a1); a2=warp_sum_down(a2); a3=warp_sum_down(a3);
  if(lane==0){
    y[row0+0]=apply_epi<EPI>(a0);
    if(rows>1) y[row0+1]=apply_epi<EPI>(a1);
    if(rows>2) y[row0+2]=apply_epi<EPI>(a2);
    if(rows>3) y[row0+3]=apply_epi<EPI>(a3);
  }
}

__global__ void __launch_bounds__(256) hc_down_split_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, float* __restrict__ inj,
        int M0, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int pair=warp>>1, sub=warp&1;
  int row=blockIdx.x*4+pair;
  __shared__ float red[4][2];
  int half=N>>1;
  const uint16_t* wr=W+(size_t)row*N;
  int j0=sub*half+lane*8; int jend=(sub+1)*half;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  for(int j=j0;j<jend;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
  }
  float acc=(a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
  acc=warp_sum_down(acc);
  if(lane==0) red[pair][sub]=acc;
  __syncthreads();
  if(sub==0 && lane==0){
    float v=red[pair][0]+red[pair][1];
    if(row<M0) y[row]=siluf(v*0.25f);
    else inj[row-M0]=2.0f*sigmoidf(v*0.25f);
  }
}

// ---------------- blocked sign + Hadamard pre-rotation ----------------
__global__ void __launch_bounds__(1024) prewht_kernel(const float* __restrict__ x,
        const float* __restrict__ din, float* __restrict__ out, int N, int blk){
  extern __shared__ float s[];
  int tid=threadIdx.x;
  for(int i=tid;i<N;i+=blockDim.x) s[i]=din? (x[i]*din[i]) : x[i];
  __syncthreads();
  for(int step=1;step<blk;step<<=1){
    for(int i=tid;i<N;i+=blockDim.x){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf((float)blk);
  for(int i=tid;i<N;i+=blockDim.x) out[i]=s[i]*sc;
}

__global__ void __launch_bounds__(512) act_prewht512_kernel(const float* __restrict__ gate,
        const float* __restrict__ up, const float* __restrict__ din512, float* __restrict__ out){
  __shared__ float s[512];
  int tid=threadIdx.x;
  for(int i=tid;i<512;i+=blockDim.x) s[i]=siluf(gate[i])*up[i]*din512[i];
  __syncthreads();
  for(int step=1;step<512;step<<=1){
    for(int i=tid;i<512;i+=blockDim.x){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(512.0f);
  for(int i=tid;i<512;i+=blockDim.x) out[i]=s[i]*sc;
}

__global__ void __launch_bounds__(1024) gate_prewht4096_kernel(const float* __restrict__ attn,
        const float* __restrict__ gate, const float* __restrict__ din4096, float* __restrict__ out){
  __shared__ float s[4096];
  int tid=threadIdx.x;
  for(int i=tid;i<4096;i+=blockDim.x) s[i]=attn[i]*sigmoidf(gate[i])*din4096[i];
  __syncthreads();
  for(int step=1;step<2048;step<<=1){
    for(int i=tid;i<4096;i+=blockDim.x){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(2048.0f);
  for(int i=tid;i<4096;i+=blockDim.x) out[i]=s[i]*sc;
}

// ---------------- HyperConnections ----------------
__global__ void __launch_bounds__(256) hc_mix_kernel(const float* __restrict__ normed,
        const float* __restrict__ up, float* __restrict__ mixed){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=2048) return;
  float a0=sigmoidf(up[i])*normed[i];
  float a1=sigmoidf(up[2048+i])*normed[2048+i];
  float a2=sigmoidf(up[4096+i])*normed[4096+i];
  float a3=sigmoidf(up[6144+i])*normed[6144+i];
  mixed[i]=(a0+a1+a2+a3)*0.25f;
}

__global__ void __launch_bounds__(256) hc_add_inj_kernel(float* __restrict__ h,
        const float* __restrict__ sub, const float* __restrict__ inj){
  int idx=blockIdx.x*256+threadIdx.x;
  if(idx>=8192) return;
  int s=idx>>11; int i=idx&2047;
  h[idx]+=sub[i]*inj[s];
}

DEV void grid_barrier_impl(int* count, int* gen, int nblocks){
  __syncthreads();
  if(threadIdx.x==0){
    __threadfence();
    int g=*(volatile int*)gen;
    int old=atomicAdd(count,1);
    if(old==nblocks-1){
      atomicExch(count,0);
      __threadfence();
      atomicExch(gen,g+1);
    } else {
      while(*(volatile int*)gen==g){}
    }
  }
  __syncthreads();
  __threadfence();
}

__global__ void __launch_bounds__(512) hc_forward_fused_kernel(
        const float* __restrict__ h, const uint16_t* __restrict__ norm_w,
        const uint16_t* __restrict__ down_comb, const uint16_t* __restrict__ up_w,
        const float* __restrict__ din2048, float* __restrict__ hc_normed,
        float* __restrict__ hc_w, float* __restrict__ hc_up, float* __restrict__ mixed,
        float* __restrict__ xrot, float* __restrict__ inj,
        float* __restrict__ npart, float* __restrict__ injpart,
        int* __restrict__ bar_count, int* __restrict__ bar_gen, float eps){
  __shared__ float sh[2048];
  __shared__ float sred[4][16];
  __shared__ float p_red[8][2];
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int b=blockIdx.x;
  // ---- phase 0: RMSNorm groups(4 x 2048) + inject weight partial dots ----
  int idx=b*256+tid;
  float ss=0.f;
  if(tid<256){ float v=h[idx]; ss=v*v; }
  ss=warp_sum_down(ss);
  if(lane==0) sred[0][warp]=ss;
  __syncthreads();
  if(tid==0){
    float s=0.f; for(int w=0;w<16;w++) s+=sred[0][w];
    npart[b]=s;
  }
  grid_barrier_impl(bar_count,bar_gen,32);
  int grp=b>>3;
  float tot=0.f;
  #pragma unroll
  for(int k=0;k<8;k++) tot+=npart[grp*8+k];
  float rstd=rsqrtf(tot*0.00048828125f + eps);
  float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
  if(tid<256){
    float v=h[idx]*rstd*(1.0f+b2f(norm_w[idx]));
    hc_normed[idx]=v;
    d0=v*b2f(down_comb[(size_t)256*8192+idx]);
    d1=v*b2f(down_comb[(size_t)257*8192+idx]);
    d2=v*b2f(down_comb[(size_t)258*8192+idx]);
    d3=v*b2f(down_comb[(size_t)259*8192+idx]);
  }
  d0=warp_sum_down(d0); d1=warp_sum_down(d1); d2=warp_sum_down(d2); d3=warp_sum_down(d3);
  if(lane==0){ sred[0][warp]=d0; sred[1][warp]=d1; sred[2][warp]=d2; sred[3][warp]=d3; }
  __syncthreads();
  if(tid<4){
    float s=0.f; for(int w=0;w<16;w++) s+=sred[tid][w];
    injpart[b*4+tid]=s;
  }
  grid_barrier_impl(bar_count,bar_gen,32);
  if(b==0 && tid<4){
    float s=0.f;
    #pragma unroll
    for(int bb=0;bb<32;bb++) s+=injpart[bb*4+tid];
    inj[tid]=2.0f*sigmoidf(s*0.25f);
  }
  // ---- phase 1: down rows 0..255 (8 rows/block, 2 warps/row, N=8192) ----
  int pair=warp>>1, sub=warp&1;
  int row=b*8+pair;
  const uint16_t* wr=down_comb+(size_t)row*8192;
  int j0=sub*4096+lane*8;
  int jend=(sub+1)*4096;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  for(int j=j0;j<jend;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    a0=fmaf(hc_normed[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(hc_normed[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(hc_normed[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(hc_normed[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(hc_normed[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(hc_normed[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(hc_normed[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(hc_normed[j+7],b2f((uint16_t)(u3>>16)),a7);
  }
  float acc=(a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
  acc=warp_sum_down(acc);
  if(lane==0) p_red[pair][sub]=acc;
  __syncthreads();
  if(sub==0 && lane==0) hc_w[row]=siluf((p_red[pair][0]+p_red[pair][1])*0.25f);
  grid_barrier_impl(bar_count,bar_gen,32);
  // ---- phase 2: up rows 8192 (N=256): 16 warps/block x 16 rows/warp ----
  int base_row=b*256+warp*16;
  for(int rr=0;rr<16;rr+=2){
    int r0=base_row+rr, r1=r0+1;
    uint4 w0=*reinterpret_cast<const uint4*>(up_w+(size_t)r0*256+lane*8);
    uint4 w1=*reinterpret_cast<const uint4*>(up_w+(size_t)r1*256+lane*8);
    float s0=0.f, s1=0.f;
    uint32_t q0=w0.x,q1=w0.y,q2=w0.z,q3=w0.w;
    s0=fmaf(hc_w[lane*8+0],b2f((uint16_t)(q0&0xFFFFu)),s0);
    s0=fmaf(hc_w[lane*8+1],b2f((uint16_t)(q0>>16)),s0);
    s0=fmaf(hc_w[lane*8+2],b2f((uint16_t)(q1&0xFFFFu)),s0);
    s0=fmaf(hc_w[lane*8+3],b2f((uint16_t)(q1>>16)),s0);
    s0=fmaf(hc_w[lane*8+4],b2f((uint16_t)(q2&0xFFFFu)),s0);
    s0=fmaf(hc_w[lane*8+5],b2f((uint16_t)(q2>>16)),s0);
    s0=fmaf(hc_w[lane*8+6],b2f((uint16_t)(q3&0xFFFFu)),s0);
    s0=fmaf(hc_w[lane*8+7],b2f((uint16_t)(q3>>16)),s0);
    uint32_t t0=w1.x,t1=w1.y,t2=w1.z,t3=w1.w;
    s1=fmaf(hc_w[lane*8+0],b2f((uint16_t)(t0&0xFFFFu)),s1);
    s1=fmaf(hc_w[lane*8+1],b2f((uint16_t)(t0>>16)),s1);
    s1=fmaf(hc_w[lane*8+2],b2f((uint16_t)(t1&0xFFFFu)),s1);
    s1=fmaf(hc_w[lane*8+3],b2f((uint16_t)(t1>>16)),s1);
    s1=fmaf(hc_w[lane*8+4],b2f((uint16_t)(t2&0xFFFFu)),s1);
    s1=fmaf(hc_w[lane*8+5],b2f((uint16_t)(t2>>16)),s1);
    s1=fmaf(hc_w[lane*8+6],b2f((uint16_t)(t3&0xFFFFu)),s1);
    s1=fmaf(hc_w[lane*8+7],b2f((uint16_t)(t3>>16)),s1);
    s0=warp_sum_down(s0); s1=warp_sum_down(s1);
    if(lane==0){ hc_up[r0]=s0; hc_up[r1]=s1; }
  }
  grid_barrier_impl(bar_count,bar_gen,32);
  // ---- phase 3: mix + Hadamard pre-rotation (block 0, 512 threads) ----
  if(b==0){
    for(int i=tid;i<2048;i+=512){
      float v0=sigmoidf(hc_up[i])*hc_normed[i];
      float v1=sigmoidf(hc_up[2048+i])*hc_normed[2048+i];
      float v2=sigmoidf(hc_up[4096+i])*hc_normed[4096+i];
      float v3=sigmoidf(hc_up[6144+i])*hc_normed[6144+i];
      float mv=(v0+v1+v2+v3)*0.25f;
      mixed[i]=mv;
      sh[i]=din2048? mv*din2048[i] : mv;
    }
    __syncthreads();
    for(int step=1;step<2048;step<<=1){
      for(int i=tid;i<2048;i+=512){
        if((i&step)==0){ float x=sh[i], y=sh[i|step]; sh[i]=x+y; sh[i|step]=x-y; }
      }
      __syncthreads();
    }
    float sc=rsqrtf(2048.0f);
    for(int i=tid;i<2048;i+=512) xrot[i]=sh[i]*sc;
  }
}

__global__ void __launch_bounds__(1024) hc_norm_inj_kernel(const float* __restrict__ h,
        const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ inject_w,
        float* __restrict__ hc_normed, float* __restrict__ inj, float eps,
        float* __restrict__ zero_buf, int zero_n){
  int tid=threadIdx.x;
  int g=tid>>8, lt=tid&255;
  __shared__ float red[4][8];
  __shared__ float rstd[4];
  __shared__ float red2[4][32];
  int warp=tid>>5, lane=tid&31;
  int gwarp=(lt>>5);
  float ss=0.f;
  for(int i=lt;i<2048;i+=256){ float v=h[g*2048+i]; ss+=v*v; }
  ss=warp_sum_down(ss);
  if(lane==0) red[g][gwarp]=ss;
  __syncthreads();
  if(tid<4){ float s=0.f; for(int k=0;k<8;k++) s+=red[tid][k]; rstd[tid]=rsqrtf(s/2048.0f+eps); }
  __syncthreads();
  float r=rstd[g];
  for(int i=lt;i<2048;i+=256){
    int idx=g*2048+i;
    float v=h[idx]*r*(1.0f+b2f(norm_w[idx]));
    hc_normed[idx]=v;
  }
  if(inject_w!=nullptr && inj!=nullptr){
    __syncthreads();
    float d0=0.f,d1=0.f,d2=0.f,d3=0.f;
    for(int idx=tid;idx<8192;idx+=1024){
      float v=hc_normed[idx];
      d0=fmaf(v,b2f(inject_w[(size_t)0*8192+idx]),d0);
      d1=fmaf(v,b2f(inject_w[(size_t)1*8192+idx]),d1);
      d2=fmaf(v,b2f(inject_w[(size_t)2*8192+idx]),d2);
      d3=fmaf(v,b2f(inject_w[(size_t)3*8192+idx]),d3);
    }
    d0=warp_sum_down(d0); d1=warp_sum_down(d1); d2=warp_sum_down(d2); d3=warp_sum_down(d3);
    if(lane==0){ red2[0][warp]=d0; red2[1][warp]=d1; red2[2][warp]=d2; red2[3][warp]=d3; }
    __syncthreads();
    if(tid<4){
      float s=0.f; for(int w=0;w<32;w++) s+=red2[tid][w];
      inj[tid]=2.0f*sigmoidf(s*0.25f);
    }
  }
  if(zero_buf!=nullptr){ for(int i=tid;i<zero_n;i+=1024) zero_buf[i]=0.f; }
}

__global__ void __launch_bounds__(1024) hc_mix_prewht_kernel(const float* __restrict__ normed,
        const float* __restrict__ up, const float* __restrict__ din, float* __restrict__ mixed,
        float* __restrict__ xrot){
  __shared__ float s[2048];
  int tid=threadIdx.x;
  for(int i=tid;i<2048;i+=1024){
    float a0=sigmoidf(up[i])*normed[i];
    float a1=sigmoidf(up[2048+i])*normed[2048+i];
    float a2=sigmoidf(up[4096+i])*normed[4096+i];
    float a3=sigmoidf(up[6144+i])*normed[6144+i];
    float mv=(a0+a1+a2+a3)*0.25f;
    mixed[i]=mv;
    s[i]=din? mv*din[i] : mv;
  }
  __syncthreads();
  for(int step=1;step<2048;step<<=1){
    for(int i=tid;i<2048;i+=1024){
      if((i&step)==0){ float a=s[i], b=s[i|step]; s[i]=a+b; s[i|step]=a-b; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(2048.0f);
  for(int i=tid;i<2048;i+=1024) xrot[i]=s[i]*sc;
}

// ---------------- PLE ----------------
__global__ void __launch_bounds__(256) ple_gate_kernel(const float* __restrict__ keyn,
        const float* __restrict__ queryn, const float* __restrict__ value, float* __restrict__ gated){
  int tid=threadIdx.x;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  for(int i=tid;i<2048;i+=256){
    a0 += keyn[i]*queryn[i];
    a1 += keyn[2048+i]*queryn[2048+i];
    a2 += keyn[4096+i]*queryn[4096+i];
    a3 += keyn[6144+i]*queryn[6144+i];
  }
  a0=warp_sum_down(a0); a1=warp_sum_down(a1); a2=warp_sum_down(a2); a3=warp_sum_down(a3);
  __shared__ float red[4][8];
  int warp=tid>>5, lane=tid&31;
  if(lane==0){ red[0][warp]=a0; red[1][warp]=a1; red[2][warp]=a2; red[3][warp]=a3; }
  __syncthreads();
  __shared__ float sg[4];
  if(tid<4){
    float s=0.f; for(int w=0;w<8;w++) s+=red[tid][w];
    float g=s/45.254833995939045f;
    if(g==0.f) sg[tid]=0.f;
    else { float mag=sqrtf(fmaxf(fabsf(g),1e-6f)); sg[tid]=copysignf(mag,g); }
    sg[tid]=sigmoidf(sg[tid]);
  }
  __syncthreads();
  for(int idx=tid;idx<8192;idx+=256){
    int s=idx>>11; int i=idx&2047;
    gated[idx]=sg[s]*value[i];
  }
}

__global__ void __launch_bounds__(256) ple_short_conv_kernel(const float* __restrict__ gated,
        const float* __restrict__ normed, const uint16_t* __restrict__ w,
        float* __restrict__ state, float* __restrict__ h, int C){
  int c=blockIdx.x*256+threadIdx.x;
  if(c>=C) return;
  const uint16_t* wc=w+(size_t)c*4;
  float acc = b2f(wc[0])*state[0*C+c] + b2f(wc[1])*state[3*C+c]
            + b2f(wc[2])*state[6*C+c] + b2f(wc[3])*normed[c];
  float cv=siluf(acc);
  h[c] += gated[c] + cv;
  #pragma unroll
  for(int j=0;j<8;j++) state[j*C+c]=state[(j+1)*C+c];
  state[8*C+c]=normed[c];
}

// ---------------- Engram NF4+Had128 decoder ----------------
__global__ void __launch_bounds__(128) engram_decode_kernel(const uint8_t* __restrict__ rows,
        const float* __restrict__ levels, const float* __restrict__ H128, float* __restrict__ out){
  int r=blockIdx.x; if(r>=16) return;
  int tid=threadIdx.x;
  __shared__ float y[128];
  const uint8_t* row=rows+(size_t)r*66;
  uint16_t sb=(uint16_t)row[64] | ((uint16_t)row[65]<<8);
  __half sh=*reinterpret_cast<__half*>(&sb);
  float scale=__half2float(sh);
  if(tid<64){
    uint8_t b=row[tid];
    y[2*tid]=levels[b&15]*scale;
    y[2*tid+1]=levels[(b>>4)&15]*scale;
  }
  __syncthreads();
  float acc=0.f;
  for(int d=0;d<128;d++) acc += y[d]*H128[(size_t)d*128+tid];
  out[r*128+tid]=acc;
}

// ---------------- INT8 GEMV (indexer 640x2048) ----------------
__global__ void __launch_bounds__(256) gemv_int8_kernel(const float* __restrict__ x,
        const int8_t* __restrict__ q, const uint16_t* __restrict__ scales, float* __restrict__ y,
        int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp;
  if(row>=M) return;
  const __half* sh=reinterpret_cast<const __half*>(scales);
  float sf=__half2float(sh[row]);
  const int8_t* wr=q+(size_t)row*N;
  float acc=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint2 qv=*reinterpret_cast<const uint2*>(wr+j);
    uint32_t u[2]={qv.x,qv.y};
    #pragma unroll
    for(int t=0;t<2;t++){
      uint32_t p=u[t];
      acc += x[j+4*t+0]*(float)(int8_t)(p&0xFFu)*sf;
      acc += x[j+4*t+1]*(float)(int8_t)((p>>8)&0xFFu)*sf;
      acc += x[j+4*t+2]*(float)(int8_t)((p>>16)&0xFFu)*sf;
      acc += x[j+4*t+3]*(float)(int8_t)((p>>24)&0xFFu)*sf;
    }
  }
  acc=warp_sum_down(acc);
  if(lane==0) y[row]=acc;
}

// ---------------- Router top-8 softmax ----------------
__global__ void __launch_bounds__(32) router_topk_kernel(const float* __restrict__ logits,
        int32_t* __restrict__ ids, float* __restrict__ wts){
  int lane=threadIdx.x;
  float v0=logits[lane+0], v1=logits[lane+32], v2=logits[lane+64], v3=logits[lane+96];
  float v4=logits[lane+128], v5=logits[lane+160], v6=logits[lane+192], v7=logits[lane+224];
  float lm=fmaxf(fmaxf(fmaxf(v0,v1),fmaxf(v2,v3)),fmaxf(fmaxf(v4,v5),fmaxf(v6,v7)));
  float m=warp_all_max(lm);
  float e0=__expf(v0-m), e1=__expf(v1-m), e2=__expf(v2-m), e3=__expf(v3-m);
  float e4=__expf(v4-m), e5=__expf(v5-m), e6=__expf(v6-m), e7=__expf(v7-m);
  float s=warp_all_sum((e0+e1)+(e2+e3)+(e4+e5)+(e6+e7));
  float inv=1.0f/s;
  float p0=e0*inv,p1=e1*inv,p2=e2*inv,p3=e3*inv,p4=e4*inv,p5=e5*inv,p6=e6*inv,p7=e7*inv;
  __shared__ float topv[8]; __shared__ int topi[8];
  float sumtop=0.f;
  for(int k=0;k<8;k++){
    float bv=p0; int bi=lane;
    if(p1>bv){ bv=p1; bi=lane+32; }
    if(p2>bv){ bv=p2; bi=lane+64; }
    if(p3>bv){ bv=p3; bi=lane+96; }
    if(p4>bv){ bv=p4; bi=lane+128; }
    if(p5>bv){ bv=p5; bi=lane+160; }
    if(p6>bv){ bv=p6; bi=lane+192; }
    if(p7>bv){ bv=p7; bi=lane+224; }
    for(int off=16;off>0;off>>=1){
      float ov=__shfl_xor(bv,off); int oi=__shfl_xor(bi,off);
      if(ov>bv || (ov==bv && oi<bi)){ bv=ov; bi=oi; }
    }
    if(lane==(bi&31)){
      int slot=bi>>5;
      if(slot==0) p0=-1.f; else if(slot==1) p1=-1.f; else if(slot==2) p2=-1.f;
      else if(slot==3) p3=-1.f; else if(slot==4) p4=-1.f; else if(slot==5) p5=-1.f;
      else if(slot==6) p6=-1.f; else p7=-1.f;
    }
    if(lane==0){ topv[k]=bv; topi[k]=bi; }
    sumtop+=bv;
  }
  if(lane==0){
    for(int k=0;k<8;k++){ ids[k]=topi[k]; wts[k]=topv[k]/sumtop; }
  }
}

// ---------------- GDN ----------------
__global__ void __launch_bounds__(256) gdn_conv_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ w, float* __restrict__ state, float* __restrict__ out, int C){
  int c=blockIdx.x*256+threadIdx.x;
  if(c>=C) return;
  const uint16_t* wc=w+(size_t)c*4;
  float s0=state[0*C+c], s1=state[1*C+c], s2=state[2*C+c];
  float acc = b2f(wc[0])*s0 + b2f(wc[1])*s1 + b2f(wc[2])*s2 + b2f(wc[3])*x[c];
  out[c]=siluf(acc);
  state[0*C+c]=s1; state[1*C+c]=s2; state[2*C+c]=x[c];
}

__global__ void __launch_bounds__(128) gdn_recurrent_kernel(const float* __restrict__ qkv_conv,
        const float* __restrict__ z, const float* __restrict__ b, const float* __restrict__ a,
        const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
        const uint16_t* __restrict__ norm_w, float* __restrict__ state, float* __restrict__ out,
        float eps){
  int h=blockIdx.x, tid=threadIdx.x; // h 0..31, tid = v dim 0..127
  int warp=tid>>5, lane=tid&31;
  int kh=h>>1;
  float qraw=qkv_conv[kh*128+tid];
  float kraw=qkv_conv[2048+kh*128+tid];
  float vval=qkv_conv[4096+h*128+tid];
  __shared__ float red[4][4];
  __shared__ float qs[128], ks[128];
  float sq=warp_sum_down(qraw*qraw);
  float sk=warp_sum_down(kraw*kraw);
  if(lane==0){ red[0][warp]=sq; red[1][warp]=sk; }
  __syncthreads();
  float sumq=red[0][0]+red[0][1]+red[0][2]+red[0][3];
  float sumk=red[1][0]+red[1][1]+red[1][2]+red[1][3];
  float qscale=rsqrtf(sumq+eps)*rsqrtf(128.0f);
  float kscale=rsqrtf(sumk+eps);
  qs[tid]=qraw*qscale;
  ks[tid]=kraw*kscale;
  __syncthreads();
  float beta=sigmoidf(b[h]);
  float Alog=b2f(A_log[h]);
  float dtb=b2f(dt_bias[h]);
  float g=-expf(Alog)*softplusf(a[h]+dtb);
  float decay=expf(g);
  float* S=state+(size_t)h*128*128;
  float kv=0.f;
  for(int kk=0;kk<128;kk++) kv += S[(size_t)kk*128+tid]*ks[kk];
  float delta=(vval - kv*decay)*beta;
  float o=0.f;
  for(int kk=0;kk<128;kk++){
    float ns=S[(size_t)kk*128+tid]*decay + ks[kk]*delta;
    S[(size_t)kk*128+tid]=ns;
    o += ns*qs[kk];
  }
  float so=warp_sum_down(o*o);
  if(lane==0) red[2][warp]=so;
  __syncthreads();
  float sumo=red[2][0]+red[2][1]+red[2][2]+red[2][3];
  float rstd=rsqrtf(sumo/128.0f+eps);
  float wv=b2f(norm_w[tid]);
  out[h*128+tid]=(o*rstd)*wv*sigmoidf(z[h*128+tid]);
}

// ---------------- MoE combine / reduce ----------------
__global__ void __launch_bounds__(256) moe_reduce8_kernel(const float* __restrict__ y_part,
        float* __restrict__ y_out, int M){
  int r=blockIdx.x*blockDim.x+threadIdx.x;
  if(r>=M) return;
  float s=0.f;
  #pragma unroll
  for(int ae=0;ae<8;ae++) s+=y_part[(size_t)ae*M+r];
  y_out[r]=s;
}
__global__ void __launch_bounds__(256) moe_combine_shared_kernel(const float* __restrict__ routed,
        const float* __restrict__ shared_down, const float* __restrict__ shared_gate_logit,
        float* __restrict__ out){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=2048) return;
  float g=sigmoidf(shared_gate_logit[0]);
  out[i]=routed[i]+g*shared_down[i];
}

__global__ void __launch_bounds__(256) moe_reduce_combine_kernel(const float* __restrict__ y_part,
        const float* __restrict__ shared_down, const float* __restrict__ gate_logit, float* __restrict__ out){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=2048) return;
  float s=0.f;
  #pragma unroll
  for(int ae=0;ae<8;ae++) s+=y_part[(size_t)ae*2048+i];
  float g=sigmoidf(gate_logit[0]);
  out[i]=s+g*shared_down[i];
}

// ---------------- WELQ Col256 dense + MoE kernels ----------------
template<int LOGN>
DEV void emit_pair(uint32_t W, const float* __restrict__ mag, float& e0, float& e1){
  uint32_t h=W*0x2C1B3C6Du;
  h^=(h>>16);
  uint32_t b0=h>>24, b1=(h>>16)&255u;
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
  uint32_t v0=__float_as_uint(mag[m0]) ^ ((b0>>7)?0x80000000u:0u);
  uint32_t v1=__float_as_uint(mag[m1]) ^ ((b1>>7)?0x80000000u:0u);
  e0=__uint_as_float(v0); e1=__uint_as_float(v1);
}

// ---- fractional alternating-k (2.25/2.75) helpers for MoE ----
template<int NW16>
DEV void q4_frac_load(const uint16_t* __restrict__ p, uint64_t b[3]){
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
DEV void q4_frac_prev(const uint64_t b[3], uint64_t pb[3], int lane){
  #pragma unroll
  for(int k=0;k<3;k++){
    uint32_t lo=(uint32_t)b[k], hi=(uint32_t)(b[k]>>32);
    pb[k]=((uint64_t)q4_ds_prev(hi,lane)<<32)|(uint64_t)q4_ds_prev(lo,lane);
  }
}
DEV uint32_t q4_frac_seg(const uint64_t b[3], int bitpos, int BP){
  int wi=bitpos>>6; int off=bitpos&63;
  uint64_t v=b[wi]>>off;
  if(off+BP>64) v |= b[wi+1] << (64-off);
  return (uint32_t)(v & ((BP==32)?0xFFFFFFFFull:((1ull<<BP)-1ull)));
}

template<int K>
DEV void load_lane_words(const uint32_t* __restrict__ p, uint32_t w[K]){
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
DEV uint32_t extract_col_seg(const uint32_t w[K], int c){
  constexpr int BP=4*K;
  constexpr uint32_t MASKBP=(BP==32)?0xFFFFFFFFu:((1u<<BP)-1u);
  int bit=c*BP; int wi=bit>>5; int off=bit&31;
  uint32_t val=w[wi]>>off;
  if(off && wi+1<K) val |= w[wi+1]<<(32-off);
  return val & MASKBP;
}

template<int L,int K>
DEV void emit_tile_fragment(const uint32_t* __restrict__ p, int lane, float xe,
        const float* __restrict__ lut, float acc[8]){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1<<(L+K))-1u;
  uint32_t w[K]; load_lane_words<K>(p,w);
  uint32_t pw[K];
  if(lane>0) load_lane_words<K>(p-K,pw);
  else {
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=0;
  }
  #pragma unroll
  for(int c=0;c<8;c++){
    uint32_t segv=extract_col_seg<K>(w,c);
    uint32_t prev=extract_col_seg<K>(pw,c);
    uint64_t bits64=0; uint32_t bits32=0;
    if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
    else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
    (void)xe;
    #pragma unroll
    for(int sl=0;sl<4;sl++){
      uint32_t Wd;
      if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
      else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
      float e0,e1; emit_pair<10>(Wd,lut,e0,e1);
      acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
    }
  }
}

// ---------------- dense 4.0-bpw Col256 GEMV ----------------
template<int K,int L,int LOGN,int W,int SPLITK>
DEV void dense_col256_body(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot, const float* __restrict__ svec,
        const float* __restrict__ dout, float* __restrict__ y, int M, int N, int tr, int seg,
        const float* __restrict__ lut_mag, float (*s_acc)[32][8], int tb_mode){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1<<(L+K))-1u;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if(tb_mode==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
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
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=xrot[cg*8+c]*svec[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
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
  if constexpr(SPLITK==1){
    if(warp==0){
      float a[8];
      #pragma unroll
      for(int i=0;i<8;i++){
        float ss=0.f;
        #pragma unroll
        for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
        a[i]=ss*su[row0+i];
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
      #pragma unroll
      for(int i=0;i<8;i++) y[row0+i]=a[i]*sc*dout[row0+i];
    }
  } else {
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      y[(size_t)seg*M+row0+i]=ss;
    }
  }
}

template<int K,int L,int LOGN,int W,int SPLITK>
__global__ void __launch_bounds__(W*32) dense_col256_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot, const float* __restrict__ svec,
        const float* __restrict__ dout, float* __restrict__ y, int M, int N,
        const float* __restrict__ lut_mag, int tb_mode){
  __shared__ float s_acc[W][32][8];
  dense_col256_body<K,L,LOGN,W,SPLITK>(packed,su,xrot,svec,dout,y,M,N,blockIdx.x,blockIdx.y,lut_mag,s_acc,tb_mode);
}

template<int K,int L,int LOGN,int W,int SPLITK>
__global__ void __launch_bounds__(W*32) dense_col256_multi2_kernel(
        const uint32_t* __restrict__ pk0, const float* __restrict__ su0, const float* __restrict__ sv0,
        const float* __restrict__ d0, float* __restrict__ y0, int M0,
        const uint32_t* __restrict__ pk1, const float* __restrict__ su1, const float* __restrict__ sv1,
        const float* __restrict__ d1, float* __restrict__ y1, int M1,
        const float* __restrict__ xrot, int N, const float* __restrict__ lut_mag, int tb_mode){
  __shared__ float s_acc[W][32][8];
  int nt0=M0/256;
  if(blockIdx.x<nt0) dense_col256_body<K,L,LOGN,W,SPLITK>(pk0,su0,xrot,sv0,d0,y0,M0,N,blockIdx.x,blockIdx.y,lut_mag,s_acc,tb_mode);
  else dense_col256_body<K,L,LOGN,W,SPLITK>(pk1,su1,xrot,sv1,d1,y1,M1,N,blockIdx.x-nt0,blockIdx.y,lut_mag,s_acc,tb_mode);
}
template<int K,int L,int LOGN,int W,int SPLITK>
__global__ void __launch_bounds__(W*32) dense_col256_multi3_kernel(
        const uint32_t* __restrict__ pk0, const float* __restrict__ su0, const float* __restrict__ sv0,
        const float* __restrict__ d0, float* __restrict__ y0, int M0,
        const uint32_t* __restrict__ pk1, const float* __restrict__ su1, const float* __restrict__ sv1,
        const float* __restrict__ d1, float* __restrict__ y1, int M1,
        const uint32_t* __restrict__ pk2, const float* __restrict__ su2, const float* __restrict__ sv2,
        const float* __restrict__ d2, float* __restrict__ y2, int M2,
        const float* __restrict__ xrot, int N, const float* __restrict__ lut_mag, int tb_mode){
  __shared__ float s_acc[W][32][8];
  int nt0=M0/256, nt1=M1/256;
  if(blockIdx.x<nt0) dense_col256_body<K,L,LOGN,W,SPLITK>(pk0,su0,xrot,sv0,d0,y0,M0,N,blockIdx.x,blockIdx.y,lut_mag,s_acc,tb_mode);
  else if(blockIdx.x<nt0+nt1) dense_col256_body<K,L,LOGN,W,SPLITK>(pk1,su1,xrot,sv1,d1,y1,M1,N,blockIdx.x-nt0,blockIdx.y,lut_mag,s_acc,tb_mode);
  else dense_col256_body<K,L,LOGN,W,SPLITK>(pk2,su2,xrot,sv2,d2,y2,M2,N,blockIdx.x-nt0-nt1,blockIdx.y,lut_mag,s_acc,tb_mode);
}

__global__ void __launch_bounds__(128) dense_epilogue_kernel(const float* __restrict__ partials,
        const float* __restrict__ su, const float* __restrict__ dout, float* __restrict__ y,
        int M, int splitk){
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
  #pragma unroll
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
  if(row<M) y[row]=v*0.08838834764831845f*dout[row];
}

// ---------------- fused dense epilogues (single launch across matrices) ----------------
DEV void epi_had128(float& v, int tid, float s[4][32]){
  int warp=tid>>5, lane=tid&31;
  #pragma unroll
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
}
DEV float epi_partial(const float* __restrict__ partials, const float* __restrict__ su,
                      int row, int M, int splitk){
  float v=0.f;
  if(row<M){
    #pragma unroll 4
    for(int sp=0;sp<splitk;sp++) v+=partials[(size_t)sp*M+row];
    v*=su[row];
  }
  return v;
}

__global__ void __launch_bounds__(128) dense_epilogue2_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0, const float* __restrict__ d0,
        float* __restrict__ y0, int M0, int sk0,
        const float* __restrict__ p1, const float* __restrict__ s1, const float* __restrict__ d1,
        float* __restrict__ y1, int M1, int sk1){
  __shared__ float s[4][32];
  int tid=threadIdx.x;
  int b0=M0/128;
  const float *part,*su,*dout; float *y; int M,sk,row;
  if(blockIdx.x<b0){
    part=p0; su=s0; dout=d0; y=y0; M=M0; sk=sk0; row=blockIdx.x*128+tid;
  } else {
    part=p1; su=s1; dout=d1; y=y1; M=M1; sk=sk1; row=(blockIdx.x-b0)*128+tid;
  }
  float v=epi_partial(part,su,row,M,sk);
  epi_had128(v,tid,s);
  if(row<M) y[row]=v*0.08838834764831845f*dout[row];
}
__global__ void __launch_bounds__(128) dense_epilogue3_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0, const float* __restrict__ d0,
        float* __restrict__ y0, int M0, int sk0,
        const float* __restrict__ p1, const float* __restrict__ s1, const float* __restrict__ d1,
        float* __restrict__ y1, int M1, int sk1,
        const float* __restrict__ p2, const float* __restrict__ s2, const float* __restrict__ d2,
        float* __restrict__ y2, int M2, int sk2){
  __shared__ float s[4][32];
  int tid=threadIdx.x;
  int b0=M0/128, b1=M1/128;
  const float *part,*su,*dout; float *y; int M,sk,row;
  if(blockIdx.x<b0){
    part=p0; su=s0; dout=d0; y=y0; M=M0; sk=sk0; row=blockIdx.x*128+tid;
  } else if(blockIdx.x<b0+b1){
    part=p1; su=s1; dout=d1; y=y1; M=M1; sk=sk1; row=(blockIdx.x-b0)*128+tid;
  } else {
    part=p2; su=s2; dout=d2; y=y2; M=M2; sk=sk2; row=(blockIdx.x-b0-b1)*128+tid;
  }
  float v=epi_partial(part,su,row,M,sk);
  epi_had128(v,tid,s);
  if(row<M) y[row]=v*0.08838834764831845f*dout[row];
}
__global__ void __launch_bounds__(128) dense_epilogue_addinj_kernel(
        const float* __restrict__ partials, const float* __restrict__ su,
        const float* __restrict__ dout, float* __restrict__ h, const float* __restrict__ inj,
        int M, int splitk){
  __shared__ float s[4][32];
  int tid=threadIdx.x, row=blockIdx.x*128+tid;
  float v=epi_partial(partials,su,row,M,splitk);
  epi_had128(v,tid,s);
  if(row<M){
    float val=v*0.08838834764831845f*dout[row];
    h[row] += val*inj[0];
    h[2048+row] += val*inj[1];
    h[4096+row] += val*inj[2];
    h[6144+row] += val*inj[3];
  }
}
__global__ void __launch_bounds__(128) moe_shared_epi_combine_kernel(
        const float* __restrict__ partials, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ y_part,
        const float* __restrict__ gate_logit, float* __restrict__ h,
        const float* __restrict__ inj, int M, int splitk){
  __shared__ float s[4][32];
  int tid=threadIdx.x, row=blockIdx.x*128+tid;
  float v=epi_partial(partials,su,row,M,splitk);
  epi_had128(v,tid,s);
  if(row<M){
    float sd=v*0.08838834764831845f*dout[row];
    float routed=0.f;
    #pragma unroll
    for(int ae=0;ae<8;ae++) routed+=y_part[(size_t)ae*M+row];
    float out=routed+sigmoidf(gate_logit[0])*sd;
    h[row] += out*inj[0];
    h[2048+row] += out*inj[1];
    h[4096+row] += out*inj[2];
    h[6144+row] += out*inj[3];
  }
}

// ---------------- MoE mixed-BPW kernel bodies ----------------
template<int K,int L,int LOGN,int W>
DEV void moe_gateup_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ xrot, const int32_t* __restrict__ top8_ids,
        float* __restrict__ y_gu, const float* __restrict__ lut,
        float (*s_acc)[32][8], int tb_mode){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1<<(L+K))-1u;
  constexpr int NCG=256, NTR=4;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    if constexpr(K==4 && LOGN==7){
      uint4 wv=*reinterpret_cast<const uint4*>(p);
      uint4 pv4=make_uint4(0u,0u,0u,0u);
      if(tb_mode==2){
        pv4.x=q4_ds_prev(wv.x,lane); pv4.y=q4_ds_prev(wv.y,lane);
        pv4.z=q4_ds_prev(wv.z,lane); pv4.w=q4_ds_prev(wv.w,lane);
      } else if(lane>0) pv4=*reinterpret_cast<const uint4*>(p-K);
      uint32_t words4[4]={wv.x,wv.y,wv.z,wv.w};
      uint32_t pwords4[4]={pv4.x,pv4.y,pv4.z,pv4.w};
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t segA=(words4[c>>1]>>((c&1)*16))&0xFFFFu;
        uint32_t prevA=(pwords4[c>>1]>>((c&1)*16))&0xFFFFu;
        uint32_t bits26=(segA<<L)|(prevA>>(16-L));
        float xe=xrot[cg*8+c]*svb[cg*8+c];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd=(bits26>>(sl*K))&WMASK;
          float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
          acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
        }
      }
    } else {
      uint32_t w[K]; load_lane_words<K>(p,w);
      uint32_t pw[K];
      if(tb_mode==2){
        #pragma unroll
        for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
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
        if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
        else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
        float xe=xrot[cg*8+c]*svb[cg*8+c];
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd;
          if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
          else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
          float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
          acc[sl*2+0]+=e0*xe; acc[sl*2+1]+=e1*xe;
        }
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
    float sc=0.08838834764831845f;
    float* out=y_gu+(size_t)ae*1024;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
  }
}

template<int K,int L,int LOGN,int W>
DEV void moe_down_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ y_gu, const float* __restrict__ din512,
        const int32_t* __restrict__ top8_ids, const float* __restrict__ top8_weights,
        float* __restrict__ y_part, const float* __restrict__ lut,
        float (*s_acc)[32][8], float* s_xr, int tb_mode){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1<<(L+K))-1u;
  constexpr int NCG=64, NTR=8;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  int tid=threadIdx.x;
  const float* gate=y_gu+(size_t)ae*1024;
  const float* up=gate+512;
  for(int i=tid;i<512;i+=W*32) s_xr[i]=siluf(gate[i])*up[i]*din512[i];
  __syncthreads();
  #pragma unroll
  for(int st=0;st<9;st++){
    int len=1<<st;
    for(int i=tid;i<256;i+=W*32){
      int blk=i>>st; int j=i&(len-1); int idx=(blk<<(st+1))|j;
      float u=s_xr[idx], w=s_xr[idx+len];
      s_xr[idx]=u+w; s_xr[idx+len]=u-w;
    }
    __syncthreads();
  }
  float sc512=rsqrtf(512.0f);
  const float* svb=sv+(size_t)e*512;
  for(int i=tid;i<512;i+=W*32) s_xr[i]=s_xr[i]*sc512*svb[i];
  __syncthreads();
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* sub=su+(size_t)e*2048;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if(tb_mode==2){
      #pragma unroll
      for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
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
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe=s_xr[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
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
    float sc=0.08838834764831845f;
    float we=top8_weights[ae];
    float* out=y_part+(size_t)ae*2048;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
  }
}

template<int K0,int K1,int L,int LOGN,int W>
DEV void moe_gateup_frac_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ xrot, const int32_t* __restrict__ top8_ids,
        float* __restrict__ y_gu, const float* __restrict__ lut,
        float (*s_acc)[32][8]){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=256, NTR=4;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  const uint16_t* base=(const uint16_t*)(packed+(size_t)off[e]);
  const uint16_t* prow=base+(size_t)tr*NCG*32*NW16;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp; cg<NCG; cg+=W){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3];
    q4_frac_load<NW16>(p,b); q4_frac_prev(b,pb,lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=q4_frac_seg(b,c*BP,BP);
      uint32_t pseg=q4_frac_seg(pb,c*BP,BP);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      float xe=xrot[cg*8+c]*svb[cg*8+c];
      uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
      uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
      uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
      uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
      emit_pair<LOGN>(Wd1,lut,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
      emit_pair<LOGN>(Wd2,lut,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
      emit_pair<LOGN>(Wd3,lut,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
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
    float sc=0.08838834764831845f;
    float* out=y_gu+(size_t)ae*1024;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
  }
}

template<int K0,int K1,int L,int LOGN,int W>
DEV void moe_down_frac_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv, const float* __restrict__ dout,
        const float* __restrict__ y_gu, const float* __restrict__ din512,
        const int32_t* __restrict__ top8_ids, const float* __restrict__ top8_weights,
        float* __restrict__ y_part, const float* __restrict__ lut,
        float (*s_acc)[32][8], float* s_xr){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=64, NTR=8;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae]; int tid=threadIdx.x;
  const float* gate=y_gu+(size_t)ae*1024;
  const float* up=gate+512;
  for(int i=tid;i<512;i+=W*32) s_xr[i]=siluf(gate[i])*up[i]*din512[i];
  __syncthreads();
  #pragma unroll
  for(int st=0;st<9;st++){
    int len=1<<st;
    for(int i=tid;i<256;i+=W*32){
      int blk=i>>st; int j=i&(len-1); int idx=(blk<<(st+1))|j;
      float u=s_xr[idx], w=s_xr[idx+len];
      s_xr[idx]=u+w; s_xr[idx+len]=u-w;
    }
    __syncthreads();
  }
  float sc512=rsqrtf(512.0f);
  const float* svb=sv+(size_t)e*512;
  for(int i=tid;i<512;i+=W*32) s_xr[i]=s_xr[i]*sc512*svb[i];
  __syncthreads();
  const uint16_t* base=(const uint16_t*)(packed+(size_t)off[e]);
  const uint16_t* prow=base+(size_t)tr*NCG*32*NW16;
  const float* sub=su+(size_t)e*2048;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp; cg<NCG; cg+=W){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3];
    q4_frac_load<NW16>(p,b); q4_frac_prev(b,pb,lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=q4_frac_seg(b,c*BP,BP);
      uint32_t pseg=q4_frac_seg(pb,c*BP,BP);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      float xe=s_xr[cg*8+c];
      uint32_t Wd0=(bits>>0)&((1u<<(L+K0))-1u);
      uint32_t Wd1=(bits>>K0)&((1u<<(L+K1))-1u);
      uint32_t Wd2=(bits>>(K0+K1))&((1u<<(L+K0))-1u);
      uint32_t Wd3=(bits>>(2*K0+K1))&((1u<<(L+K1))-1u);
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
      emit_pair<LOGN>(Wd1,lut,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
      emit_pair<LOGN>(Wd2,lut,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
      emit_pair<LOGN>(Wd3,lut,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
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
    float sc=0.08838834764831845f;
    float we=top8_weights[ae];
    float* out=y_part+(size_t)ae*2048;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
  }
}

__global__ void __launch_bounds__(512) moe_gateup_mixed_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot,
        const int32_t* __restrict__ top8_ids, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_gu, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  int ae=blockIdx.y;
  int e=top8_ids[ae];
  int r=rate_of[e];
  if(r==0) moe_gateup_body<4,10,7,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut7,s_acc,tb_mode);
  else if(r==1) moe_gateup_body<5,9,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc,tb_mode);
  else if(r==2) moe_gateup_body<6,8,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc,tb_mode);
  else moe_gateup_frac_body<5,6,10,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc);
}

__global__ void __launch_bounds__(512) moe_down_mixed_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ y_gu,
        const float* __restrict__ din512, const int32_t* __restrict__ top8_ids,
        const float* __restrict__ top8_weights, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_part, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  __shared__ float s_xr[512];
  int ae=blockIdx.y;
  int e=top8_ids[ae];
  int r=rate_of[e];
  if(r==0) moe_down_body<4,10,7,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut7,s_acc,s_xr,tb_mode);
  else if(r==1) moe_down_body<5,9,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr,tb_mode);
  else if(r==2) moe_down_body<6,8,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr,tb_mode);
  else moe_down_frac_body<5,6,10,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr);
}

// ---------------- QSA kernels ----------------
__global__ void __launch_bounds__(256) qsa_q_norm_rope_kernel(const float* __restrict__ qproj,
        const uint16_t* __restrict__ qnorm_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_buf,
        float* __restrict__ qbuf, float* __restrict__ gatebuf, float eps){
  int h=blockIdx.x, tid=threadIdx.x;
  if(h>=16) return;
  int pos=pos_buf[0];
  float qv=qproj[h*512+tid];
  gatebuf[h*256+tid]=qproj[h*512+256+tid];
  float sq=warp_sum_down(qv*qv);
  __shared__ float red[8]; __shared__ float qs[256];
  if((tid&31)==0) red[tid>>5]=sq;
  __syncthreads();
  if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; red[0]=rsqrtf(s/256.0f+eps); }
  __syncthreads();
  float qn=qv*red[0]*(1.0f+b2f(qnorm_w[tid]));
  qs[tid]=qn;
  __syncthreads();
  float out=qn;
  if(tid<64){
    float c=cos_tab[(size_t)pos*64+tid];
    float s=sin_tab[(size_t)pos*64+tid];
    if(tid<32) out=qn*c - qs[tid+32]*s;
    else out=qn*c + qs[tid-32]*s;
  }
  qbuf[h*256+tid]=out;
}

__global__ void __launch_bounds__(256) qsa_kv_norm_rope_cache_kernel(const float* __restrict__ kproj,
        const float* __restrict__ vproj, const uint16_t* __restrict__ knorm_w,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
        const int32_t* __restrict__ pos_buf, float* __restrict__ kcache, float* __restrict__ vcache,
        int max_len, float eps){
  int kh=blockIdx.x, tid=threadIdx.x;
  if(kh>=2) return;
  int pos=pos_buf[0];
  float kv=kproj[kh*256+tid];
  float vv=vproj[kh*256+tid];
  float sq=warp_sum_down(kv*kv);
  __shared__ float red[8]; __shared__ float ks[256];
  if((tid&31)==0) red[tid>>5]=sq;
  __syncthreads();
  if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; red[0]=rsqrtf(s/256.0f+eps); }
  __syncthreads();
  float kn=kv*red[0]*(1.0f+b2f(knorm_w[tid]));
  ks[tid]=kn;
  __syncthreads();
  float out=kn;
  if(tid<64){
    float c=cos_tab[(size_t)pos*64+tid];
    float s=sin_tab[(size_t)pos*64+tid];
    if(tid<32) out=kn*c - ks[tid+32]*s;
    else out=kn*c + ks[tid-32]*s;
  }
  size_t off=((size_t)pos*2+kh)*256+tid;
  kcache[off]=out;
  vcache[off]=vv;
}

__global__ void __launch_bounds__(128) qsa_indexer_q_norm_rope_kernel(const float* __restrict__ qk_out,
        const uint16_t* __restrict__ qln_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_buf,
        float* __restrict__ qidx, float eps){
  int h=blockIdx.x, tid=threadIdx.x;
  if(h>=4) return;
  int pos=pos_buf[0];
  float qv=qk_out[h*128+tid];
  float sq=warp_sum_down(qv*qv);
  __shared__ float red[4]; __shared__ float qs[128];
  if((tid&31)==0) red[tid>>5]=sq;
  __syncthreads();
  float tot=red[0]+red[1]+red[2]+red[3];
  float qn=qv*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(qln_w[tid]));
  qs[tid]=qn;
  __syncthreads();
  float out=qn;
  if(tid<64){
    float c=cos_tab[(size_t)pos*64+tid];
    float s=sin_tab[(size_t)pos*64+tid];
    if(tid<32) out=qn*c - qs[tid+32]*s;
    else out=qn*c + qs[tid-32]*s;
  }
  qidx[h*128+tid]=out;
}

__global__ void __launch_bounds__(128) qsa_indexer_k_update_kernel(const float* __restrict__ qk_out,
        const uint16_t* __restrict__ kln_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_buf,
        float* __restrict__ tail, float* __restrict__ group_keys, float eps){
  int tid=threadIdx.x;
  int pos=pos_buf[0];
  int slot=pos&3;
  float raw=qk_out[512+tid];
  if(slot<3){
    tail[slot*128+tid]=raw;
    return;
  }
  float m0=tail[0*128+tid], m1=tail[1*128+tid], m2=tail[2*128+tid];
  tail[3*128+tid]=raw;
  float mean=(m0+m1+m2+raw)*0.25f;
  __shared__ float red[4]; __shared__ float ks[128];
  float sq=warp_sum_down(mean*mean);
  if((tid&31)==0) red[tid>>5]=sq;
  __syncthreads();
  float tot=red[0]+red[1]+red[2]+red[3];
  float kn=mean*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(kln_w[tid]));
  ks[tid]=kn;
  __syncthreads();
  int gp=pos-3;
  float out=kn;
  if(tid<64){
    float c=cos_tab[(size_t)gp*64+tid];
    float s=sin_tab[(size_t)gp*64+tid];
    if(tid<32) out=kn*c - ks[tid+32]*s;
    else out=kn*c + ks[tid-32]*s;
  }
  int g=pos>>2;
  group_keys[(size_t)g*128+tid]=out;
}

__global__ void __launch_bounds__(256) qsa_scores_kernel(const float* __restrict__ qidx,
        const float* __restrict__ group_keys, const int32_t* __restrict__ pos_buf,
        float* __restrict__ scores, int max_groups){
  int g=blockIdx.x*256+threadIdx.x;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  if(G<=512) return;
  if(G>max_groups) G=max_groups;
  if(g>=G) return;
  const float* kg=group_keys+(size_t)g*128;
  float s=0.f;
  for(int h=0;h<4;h++){
    const float* qh=qidx+h*128;
    float d=0.f;
    for(int i=0;i<128;i++) d += qh[i]*kg[i];
    if(d>0.f) s+=d;
  }
  scores[g]=s*0.08838834764831845f;
}

__global__ void __launch_bounds__(256) qsa_select_sort_kernel(const float* __restrict__ scores,
        const int32_t* __restrict__ pos_buf, int32_t* __restrict__ sel_idx, int max_groups){
  int tid=threadIdx.x;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  if(G<=512) return;
  if(G>max_groups) G=max_groups;
  // Radix-select top-512 groups without a full sort.  Ties at the cutoff are broken by
  // ascending group index (matching the prior bitonic/torch-topk selected set for relu zeros).
  __shared__ uint32_t keys[4096];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_tot[8];
  __shared__ uint32_t s_total_gt;
  __shared__ int s_bin;
  __shared__ uint32_t s_above;
  for(int i=tid;i<G;i+=256){
    uint32_t u=__float_as_uint(scores[i]);
    keys[i]=(u & 0x80000000u) ? ~u : (u | 0x80000000u);
  }
  __syncthreads();
  uint32_t prefix=0u, krem=512u;
  for(int pass=0;pass<4;pass++){
    int shift=24-pass*8;
    for(int i=tid;i<256;i+=256){ hist[i]=0u; }
    __syncthreads();
    uint32_t match_hi=(pass==0)?0u:(0xFFFFFFFFu << (shift+8));
    for(int i=tid;i<G;i+=256){
      uint32_t key=keys[i];
      if(pass==0 || (key & match_hi)==prefix){
        atomicAdd(&hist[(key>>shift)&255u],1u);
      }
    }
    __syncthreads();
    if(tid<32){
      int lane=tid;
      uint32_t loc=0u;
      #pragma unroll
      for(int j=0;j<8;j++){ loc += hist[255-(lane*8+j)]; }
      uint32_t scan=loc;
      #pragma unroll
      for(int off=1;off<32;off<<=1){
        uint32_t v=__shfl_up(scan,off);
        if(lane>=off) scan+=v;
      }
      uint32_t prev=scan-loc;
      if(prev<krem && prev+loc>=krem){
        uint32_t cum=prev;
        for(int j=0;j<8;j++){
          int bin=255-(lane*8+j);
          uint32_t c=hist[bin];
          if(cum+c>=krem){ s_bin=bin; s_above=cum; break; }
          cum+=c;
        }
      }
    }
    __syncthreads();
    prefix |= ((uint32_t)s_bin) << shift;
    krem -= s_above;
  }
  uint32_t cutoff=prefix;
  // Count >cutoff (all selected) and ==cutoff (lowest indices fill remaining) per contiguous chunk.
  int chunk=(G+255)/256;
  int lo=tid*chunk;
  int hi=lo+chunk; if(hi>G) hi=G;
  uint32_t ngt=0u, neq=0u;
  for(int i=lo;i<hi;i++){
    uint32_t key=keys[i];
    if(key>cutoff) ngt++;
    else if(key==cutoff) neq++;
  }
  uint32_t packed=ngt + (neq<<16);
  uint32_t wscan=packed;
  #pragma unroll
  for(int off=1;off<32;off<<=1){
    uint32_t v=__shfl_up(wscan,off);
    if((tid&31)>=off) wscan+=v;
  }
  if((tid&31)==31) warp_tot[tid>>5]=wscan;
  __syncthreads();
  if(tid<32){
    uint32_t v=(tid<8)?warp_tot[tid]:0u;
    uint32_t sc=v;
    #pragma unroll
    for(int off=1;off<32;off<<=1){
      uint32_t vv=__shfl_up(sc,off);
      if(tid>=off) sc+=vv;
    }
    if(tid<8) warp_tot[tid]=sc;
  }
  __syncthreads();
  uint32_t base_w=(tid>=32)?warp_tot[(tid>>5)-1]:0u;
  uint32_t excl=base_w + wscan - packed;
  uint32_t gt_before=excl & 0xFFFFu;
  uint32_t eq_before=excl>>16;
  if(tid==255) s_total_gt=gt_before+ngt;
  __syncthreads();
  uint32_t need=512u-s_total_gt;
  uint32_t out_pos=gt_before + (eq_before<need?eq_before:need);
  uint32_t eq_local=0u;
  for(int i=lo;i<hi;i++){
    uint32_t key=keys[i];
    bool take=false;
    if(key>cutoff) take=true;
    else if(key==cutoff && eq_before+eq_local<need){ take=true; eq_local++; }
    if(take){
      int gid=i;
      sel_idx[out_pos*4+0]=gid*4; sel_idx[out_pos*4+1]=gid*4+1;
      sel_idx[out_pos*4+2]=gid*4+2; sel_idx[out_pos*4+3]=gid*4+3;
      out_pos++;
    }
  }
  int tail=(pos+1)&3;
  if(tid<tail) sel_idx[2048+tid]=G*4+tid;
}

__global__ void __launch_bounds__(256) qsa_attn_pass1_kernel(const float* __restrict__ qbuf,
        const float* __restrict__ kcache, const float* __restrict__ vcache,
        const int32_t* __restrict__ sel_idx, const int32_t* __restrict__ pos_buf,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int gw=blockIdx.x*8+warp;
  int qh=gw>>5, split=gw&31;
  if(qh>=16) return;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  bool dense=(G<=512);
  int nsel;
  if(dense) nsel=pos+1;
  else nsel=2048+((pos+1)&3);
  int start=(split*nsel)/32;
  int end=((split+1)*nsel)/32;
  int kh=qh>>3;
  float q[8];
  #pragma unroll
  for(int i=0;i<8;i++) q[i]=qbuf[qh*256+lane*8+i];
  float m=-1e30f, l=0.f;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int t=start;t<end;t++){
    int tok=dense? t : sel_idx[t];
    const float* kp=kcache+((size_t)tok*2+kh)*256+lane*8;
    float dot=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) dot += q[i]*kp[i];
    dot=warp_all_sum(dot);
    float sc=dot*0.0625f;
    if(sc>m){
      float corr = (l==0.f) ? 0.f : expf(m-sc);
      l*=corr;
      #pragma unroll
      for(int i=0;i<8;i++) acc[i]*=corr;
      m=sc;
    }
    float p=expf(sc-m);
    l+=p;
    const float* vp=vcache+((size_t)tok*2+kh)*256+lane*8;
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]+=p*vp[i];
  }
  size_t gwp=(size_t)qh*32+split;
  float* dst=part_acc+gwp*256+lane*8;
  #pragma unroll
  for(int i=0;i<8;i++) dst[i]=acc[i];
  if(lane==0){ part_m[gwp]=m; part_l[gwp]=l; }
}

__global__ void __launch_bounds__(256) qsa_attn_pass2_kernel(const float* __restrict__ part_acc,
        const float* __restrict__ part_m, const float* __restrict__ part_l,
        float* __restrict__ attn_out){
  int qh=blockIdx.x;
  if(qh>=16) return;
  int tid=threadIdx.x;
  __shared__ float sw[32];
  if(tid<32){
    int s=tid;
    size_t g=(size_t)qh*32+s;
    float m=part_m[g];
    float l=part_l[g];
    float vmax=(l>0.f)?m:-1e30f;
    #pragma unroll
    for(int off=16;off>0;off>>=1) vmax=fmaxf(vmax,__shfl_xor(vmax,off));
    float w=(l>0.f)?expf(m-vmax):0.f;
    float wsum=w*l;
    for(int off=16;off>0;off>>=1) wsum+=__shfl_xor(wsum,off);
    sw[s]=w*((wsum>0.f)?(1.0f/wsum):0.f);
  }
  __syncthreads();
  float num=0.f;
  #pragma unroll
  for(int s=0;s<32;s++){
    size_t g=(size_t)qh*32+s;
    num += sw[s]*part_acc[g*256+tid];
  }
  attn_out[qh*256+tid]=num;
}

// ---------------- INT6 had2048 lm_head + argmax + pos ----------------
__global__ void __launch_bounds__(256) lmhead_int6_fast_kernel(const uint8_t* __restrict__ payload,
        const uint16_t* __restrict__ scales, const float* __restrict__ xrot,
        float* __restrict__ logits, int V){
  __shared__ float s_sw[2048];
  int tid=threadIdx.x;
  for(int i=tid;i<2048;i+=256){
    int ln=i>>6, q=i&63;
    s_sw[q*32+ln]=xrot[i];
  }
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  const size_t rowbytes=1536;
  for(int row=blockIdx.x*8+warp; row<V; row+=gridDim.x*8){
    const uint8_t* p=payload+(size_t)row*rowbytes+(size_t)lane*48;
    float sf=__half2float(*reinterpret_cast<const __half*>(scales+row));
    float acc=0.f;
    #pragma unroll
    for(int chunk=0;chunk<4;chunk++){
      const uint8_t* pc=p+chunk*12;
      uint32_t w0=(uint32_t)pc[0]|((uint32_t)pc[1]<<8)|((uint32_t)pc[2]<<16)|((uint32_t)pc[3]<<24);
      uint32_t w1=(uint32_t)pc[4]|((uint32_t)pc[5]<<8)|((uint32_t)pc[6]<<16)|((uint32_t)pc[7]<<24);
      uint32_t w2=(uint32_t)pc[8]|((uint32_t)pc[9]<<8)|((uint32_t)pc[10]<<16)|((uint32_t)pc[11]<<24);
      uint64_t lo64=(uint64_t)w0 | ((uint64_t)w1<<32);
      #pragma unroll
      for(int j=0;j<16;j++){
        int bit=6*j;
        uint32_t v;
        if(bit<64){
          uint64_t val=(lo64>>bit);
          if(bit>58) val |= ((uint64_t)w2<<(64-bit));
          v=(uint32_t)val;
        } else {
          v=w2>>(bit-64);
        }
        v&=63u;
        int qi=chunk*16+j;
        float wv=rbf(sf*(float)((int)v-32));
        acc += wv*s_sw[qi*32+lane];
      }
    }
    acc=warp_sum_down(acc);
    if(lane==0) logits[row]=acc;
  }
}

__global__ void __launch_bounds__(256) argmax_part_kernel(const float* __restrict__ x, int n,
        float* __restrict__ pval, int32_t* __restrict__ pidx, int chunk){
  int b=blockIdx.x, tid=threadIdx.x;
  int lo=b*chunk, hi=lo+chunk; if(hi>n) hi=n;
  float best=-1e30f; int bi=0;
  for(int i=lo+tid;i<hi;i+=256){
    float v=x[i];
    if(v>best || (v==best && i<bi)){ best=v; bi=i; }
  }
  for(int off=16;off>0;off>>=1){
    float ov=__shfl_down(best,off); int oi=__shfl_down(bi,off);
    if(ov>best || (ov==best && oi<bi)){ best=ov; bi=oi; }
  }
  __shared__ float sv[8]; __shared__ int si[8];
  int warp=tid>>5, lane=tid&31;
  if(lane==0){ sv[warp]=best; si[warp]=bi; }
  __syncthreads();
  if(tid==0){
    float mb=-1e30f; int mbi=0;
    for(int w=0;w<8;w++){ float v=sv[w]; int i=si[w]; if(v>mb || (v==mb && i<mbi)){ mb=v; mbi=i; } }
    pval[b]=mb; pidx[b]=mbi;
  }
}
__global__ void __launch_bounds__(64) argmax_fin_kernel(const float* __restrict__ pv, const int32_t* __restrict__ pi,
        int nblocks, int32_t* __restrict__ out){
  int tid=threadIdx.x;
  float best=-1e30f; int bi=0;
  for(int i=tid;i<nblocks;i+=64){
    float v=pv[i]; int ii=pi[i];
    if(v>best || (v==best && ii<bi)){ best=v; bi=ii; }
  }
  for(int off=32;off>0;off>>=1){
    float ov=__shfl_down(best,off); int oi=__shfl_down(bi,off);
    if(ov>best || (ov==best && oi<bi)){ best=ov; bi=oi; }
  }
  __shared__ float sv[2]; __shared__ int si[2];
  int warp=tid>>5, lane=tid&31;
  if(lane==0){ sv[warp]=best; si[warp]=bi; }
  __syncthreads();
  if(tid==0){
    float mb=sv[0]; int mbi=si[0];
    if(sv[1]>mb || (sv[1]==mb && si[1]<mbi)){ mb=sv[1]; mbi=si[1]; }
    out[0]=mbi;
  }
}
__global__ void step_end_kernel(int32_t* pos, int32_t* kv_len){
  int p=pos[0]+1; pos[0]=p; kv_len[0]=p;
}

// ================= host launchers =================
static inline hipStream_t cur_stream(){ return at::cuda::getCurrentCUDAStream().stream(); }

void launch_embed(torch::Tensor emb, torch::Tensor tok, torch::Tensor h, int64_t Hdim){
  int n=(int)(4*Hdim); embed_repeat_kernel<<<(n+255)/256,256,0,cur_stream()>>>(
    (const uint16_t*)emb.data_ptr(), (const int32_t*)tok.data_ptr(), h.data_ptr<float>(), (int)Hdim);
}
void launch_rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t G, int64_t ng, int64_t wr, double eps){
  rmsnorm_groups_kernel<<<(int)ng,256,0,cur_stream()>>>(x.data_ptr<float>(),(const uint16_t*)w.data_ptr(),
    out.data_ptr<float>(),(int)G,(int)ng,(int)wr,(float)eps);
}
void launch_gemv_bf16(torch::Tensor x, torch::Tensor W, torch::Tensor y, int64_t M, int64_t N, int64_t use_block, int64_t epi){
  hipStream_t st=cur_stream();
  if(use_block==4){
    dim3 g((int)((M+31)/32));
    if(epi==1){
      gemv_bf16_warprow4_kernel<1><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else if(epi==2){
      gemv_bf16_warprow4_kernel<2><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else {
      gemv_bf16_warprow4_kernel<0><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    }
  } else if(use_block==3){
    dim3 g((int)((M+3)/4));
    if(epi==1){
      gemv_bf16_split2_kernel<1><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else if(epi==2){
      gemv_bf16_split2_kernel<2><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else {
      gemv_bf16_split2_kernel<0><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    }
  } else if(use_block==2){
    dim3 g((int)M);
    if(epi==1){
      gemv_bf16_blockrow1024_kernel<1><<<g,1024,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else if(epi==2){
      gemv_bf16_blockrow1024_kernel<2><<<g,1024,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else {
      gemv_bf16_blockrow1024_kernel<0><<<g,1024,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    }
  } else if(use_block){
    dim3 g((int)M);
    if(epi==1){
      gemv_bf16_blockrow_kernel<1><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else if(epi==2){
      gemv_bf16_blockrow_kernel<2><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else {
      gemv_bf16_blockrow_kernel<0><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    }
  } else {
    dim3 g((int)((M+7)/8));
    if(epi==1){
      gemv_bf16_warprow_kernel<1><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else if(epi==2){
      gemv_bf16_warprow_kernel<2><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    } else {
      gemv_bf16_warprow_kernel<0><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
    }
  }
}
void launch_hc_down_split(torch::Tensor x, torch::Tensor W, torch::Tensor y, torch::Tensor inj, int64_t M0, int64_t N){
  int total=(int)(M0+4);
  int grid=(total+3)/4;
  hc_down_split_kernel<<<grid,256,0,cur_stream()>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),
    y.data_ptr<float>(),inj.data_ptr<float>(),(int)M0,(int)N);
}
void launch_prewht(torch::Tensor x, torch::Tensor din, torch::Tensor out, int64_t N, int64_t blk){
  const float* dp = din.numel()? (const float*)din.data_ptr<float>() : nullptr;
  prewht_kernel<<<1,1024,(size_t)N*sizeof(float),cur_stream()>>>(x.data_ptr<float>(),dp,out.data_ptr<float>(),(int)N,(int)blk);
}
void launch_act_prewht512(torch::Tensor gate, torch::Tensor up, torch::Tensor din, torch::Tensor out){
  act_prewht512_kernel<<<1,512,0,cur_stream()>>>(gate.data_ptr<float>(),up.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>());
}
void launch_gate_prewht4096(torch::Tensor attn, torch::Tensor gate, torch::Tensor din, torch::Tensor out){
  gate_prewht4096_kernel<<<1,1024,0,cur_stream()>>>(attn.data_ptr<float>(),gate.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>());
}
void launch_hc_mix(torch::Tensor normed, torch::Tensor up, torch::Tensor mixed){
  hc_mix_kernel<<<8,256,0,cur_stream()>>>(normed.data_ptr<float>(),up.data_ptr<float>(),mixed.data_ptr<float>());
}
void launch_hc_forward_fused(torch::Tensor h, torch::Tensor nw, torch::Tensor down_comb, torch::Tensor up_w,
    torch::Tensor din, torch::Tensor hc_normed, torch::Tensor hc_w, torch::Tensor hc_up,
    torch::Tensor mixed, torch::Tensor xrot, torch::Tensor inj,
    torch::Tensor npart, torch::Tensor injpart, torch::Tensor bc, torch::Tensor bg, double eps){
  hc_forward_fused_kernel<<<32,512,0,cur_stream()>>>(h.data_ptr<float>(),(const uint16_t*)nw.data_ptr(),
    (const uint16_t*)down_comb.data_ptr(),(const uint16_t*)up_w.data_ptr(),din.data_ptr<float>(),
    hc_normed.data_ptr<float>(),hc_w.data_ptr<float>(),hc_up.data_ptr<float>(),mixed.data_ptr<float>(),
    xrot.data_ptr<float>(),inj.data_ptr<float>(),npart.data_ptr<float>(),injpart.data_ptr<float>(),
    bc.data_ptr<int>(),bg.data_ptr<int>(),(float)eps);
}
void launch_hc_norm_inj(torch::Tensor h, torch::Tensor nw, torch::Tensor iw, torch::Tensor hc_normed, torch::Tensor inj, double eps, torch::Tensor zbuf){
  const uint16_t* iwp = iw.numel()? (const uint16_t*)iw.data_ptr() : nullptr;
  float* ip = inj.numel()? inj.data_ptr<float>() : nullptr;
  float* zp = zbuf.numel()? zbuf.data_ptr<float>() : nullptr;
  hc_norm_inj_kernel<<<1,1024,0,cur_stream()>>>(h.data_ptr<float>(),(const uint16_t*)nw.data_ptr(),iwp,
    hc_normed.data_ptr<float>(),ip,(float)eps,zp,(int)zbuf.numel());
}
void launch_hc_mix_prewht(torch::Tensor normed, torch::Tensor up, torch::Tensor din, torch::Tensor mixed, torch::Tensor xrot){
  const float* dp = din.numel()? din.data_ptr<float>() : nullptr;
  hc_mix_prewht_kernel<<<1,1024,0,cur_stream()>>>(normed.data_ptr<float>(),up.data_ptr<float>(),dp,
    mixed.data_ptr<float>(),xrot.data_ptr<float>());
}
void launch_hc_add_inj(torch::Tensor h, torch::Tensor sub, torch::Tensor inj){
  hc_add_inj_kernel<<<32,256,0,cur_stream()>>>(h.data_ptr<float>(),sub.data_ptr<float>(),inj.data_ptr<float>());
}
void launch_ple_gate(torch::Tensor keyn, torch::Tensor qn, torch::Tensor value, torch::Tensor gated){
  ple_gate_kernel<<<1,256,0,cur_stream()>>>(keyn.data_ptr<float>(),qn.data_ptr<float>(),value.data_ptr<float>(),gated.data_ptr<float>());
}
void launch_ple_short_conv(torch::Tensor gated, torch::Tensor normed, torch::Tensor w, torch::Tensor state, torch::Tensor h, int64_t C){
  ple_short_conv_kernel<<<(int)((C+255)/256),256,0,cur_stream()>>>(gated.data_ptr<float>(),normed.data_ptr<float>(),
    (const uint16_t*)w.data_ptr(),state.data_ptr<float>(),h.data_ptr<float>(),(int)C);
}
void launch_engram_decode(torch::Tensor rows, torch::Tensor levels, torch::Tensor H, torch::Tensor out){
  engram_decode_kernel<<<16,128,0,cur_stream()>>>(rows.data_ptr<uint8_t>(),levels.data_ptr<float>(),H.data_ptr<float>(),out.data_ptr<float>());
}
void launch_gemv_int8(torch::Tensor x, torch::Tensor q, torch::Tensor scales, torch::Tensor y, int64_t M, int64_t N){
  gemv_int8_kernel<<<(int)((M+7)/8),256,0,cur_stream()>>>(x.data_ptr<float>(),q.data_ptr<int8_t>(),
    (const uint16_t*)scales.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
}
void launch_router_topk(torch::Tensor logits, torch::Tensor ids, torch::Tensor wts){
  router_topk_kernel<<<1,32,0,cur_stream()>>>(logits.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>());
}
void launch_gdn_conv(torch::Tensor x, torch::Tensor w, torch::Tensor state, torch::Tensor out, int64_t C){
  gdn_conv_kernel<<<(int)((C+255)/256),256,0,cur_stream()>>>(x.data_ptr<float>(),(const uint16_t*)w.data_ptr(),
    state.data_ptr<float>(),out.data_ptr<float>(),(int)C);
}
void launch_gdn_recurrent(torch::Tensor qkv, torch::Tensor z, torch::Tensor b, torch::Tensor a,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw, torch::Tensor state, torch::Tensor out, double eps){
  gdn_recurrent_kernel<<<32,128,0,cur_stream()>>>(qkv.data_ptr<float>(),z.data_ptr<float>(),b.data_ptr<float>(),a.data_ptr<float>(),
    (const uint16_t*)A_log.data_ptr(),(const uint16_t*)dt_bias.data_ptr(),(const uint16_t*)nw.data_ptr(),
    state.data_ptr<float>(),out.data_ptr<float>(),(float)eps);
}
void launch_moe_reduce8(torch::Tensor yp, torch::Tensor yo, int64_t M){
  moe_reduce8_kernel<<<8,256,0,cur_stream()>>>(yp.data_ptr<float>(),yo.data_ptr<float>(),(int)M);
}
void launch_moe_combine(torch::Tensor routed, torch::Tensor shared, torch::Tensor gl, torch::Tensor out){
  moe_combine_shared_kernel<<<8,256,0,cur_stream()>>>(routed.data_ptr<float>(),shared.data_ptr<float>(),gl.data_ptr<float>(),out.data_ptr<float>());
}
void launch_moe_reduce_combine(torch::Tensor yp, torch::Tensor shared, torch::Tensor gl, torch::Tensor out){
  moe_reduce_combine_kernel<<<8,256,0,cur_stream()>>>(yp.data_ptr<float>(),shared.data_ptr<float>(),gl.data_ptr<float>(),out.data_ptr<float>());
}
void launch_dense_linear(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec,
    torch::Tensor dout, torch::Tensor y, torch::Tensor partials, int64_t M, int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* sup=su.data_ptr<float>(); const float* xp=xrot.data_ptr<float>(); const float* svp=svec.data_ptr<float>();
  const float* dp=dout.data_ptr<float>(); const float* lp=(const float*)lut.data_ptr();
  float* yp=y.data_ptr<float>(); float* pp=partials.data_ptr<float>();
  #define DINST(SK) if(splitk==SK){ \
     dim3 g((int)(M/256),(int)SK); \
     dense_col256_kernel<8,8,10,8,SK><<<g,256,0,st>>>((const uint32_t*)packed.data_ptr(),sup,xp,svp,dp,(SK==1?yp:pp),(int)M,(int)N,lp,(int)tb_mode); \
     if(SK>1){ dense_epilogue_kernel<<<(int)((M+127)/128),128,0,st>>>(pp,sup,dp,yp,(int)M,(int)SK); } return; }
  DINST(1); DINST(4); DINST(8); DINST(16);
  #undef DINST
  TORCH_CHECK(false,"unsupported splitk");
}
void launch_moe_gateup_mixed(torch::Tensor packed, torch::Tensor off, torch::Tensor su, torch::Tensor sv,
    torch::Tensor dout, torch::Tensor xrot, torch::Tensor ids, torch::Tensor rate_of, torch::Tensor ygu,
    torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  dim3 g(4,8);
  moe_gateup_mixed_kernel<<<g,512,0,cur_stream()>>>((const uint32_t*)packed.data_ptr(),(const uint32_t*)off.data_ptr(),
    su.data_ptr<float>(),sv.data_ptr<float>(),dout.data_ptr<float>(),xrot.data_ptr<float>(),
    ids.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),ygu.data_ptr<float>(),
    (const float*)lut7.data_ptr(),(const float*)lut10.data_ptr(),(int)tb_mode);
}
void launch_moe_down_mixed(torch::Tensor packed, torch::Tensor off, torch::Tensor su, torch::Tensor sv,
    torch::Tensor dout, torch::Tensor ygu, torch::Tensor din512, torch::Tensor ids, torch::Tensor wts,
    torch::Tensor rate_of, torch::Tensor ypart, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  dim3 g(8,8);
  moe_down_mixed_kernel<<<g,512,0,cur_stream()>>>((const uint32_t*)packed.data_ptr(),(const uint32_t*)off.data_ptr(),
    su.data_ptr<float>(),sv.data_ptr<float>(),dout.data_ptr<float>(),ygu.data_ptr<float>(),
    din512.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),rate_of.data_ptr<int8_t>(),
    ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),(const float*)lut10.data_ptr(),(int)tb_mode);
}
void launch_qsa_q_norm_rope(torch::Tensor qproj, torch::Tensor qw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor qbuf, torch::Tensor gatebuf, double eps){
  qsa_q_norm_rope_kernel<<<16,256,0,cur_stream()>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
    cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),(float)eps);
}
void launch_qsa_kv_norm_rope_cache(torch::Tensor kproj, torch::Tensor vproj, torch::Tensor kw, torch::Tensor cos,
    torch::Tensor sin, torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, int64_t maxlen, double eps){
  qsa_kv_norm_rope_cache_kernel<<<2,256,0,cur_stream()>>>(kproj.data_ptr<float>(),vproj.data_ptr<float>(),
    (const uint16_t*)kw.data_ptr(),cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
    kc.data_ptr<float>(),vc.data_ptr<float>(),(int)maxlen,(float)eps);
}
void launch_qsa_indexer_q(torch::Tensor qk, torch::Tensor qw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor qidx, double eps){
  qsa_indexer_q_norm_rope_kernel<<<4,128,0,cur_stream()>>>(qk.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
    cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),qidx.data_ptr<float>(),(float)eps);
}
void launch_qsa_indexer_k_update(torch::Tensor qk, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor tail, torch::Tensor gk, double eps){
  qsa_indexer_k_update_kernel<<<1,128,0,cur_stream()>>>(qk.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
    cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps);
}
void launch_qsa_select(torch::Tensor qidx, torch::Tensor gk, torch::Tensor scores, torch::Tensor pos, torch::Tensor sel, int64_t maxg){
  hipStream_t st=cur_stream();
  qsa_scores_kernel<<<16,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  qsa_select_sort_kernel<<<1,256,0,st>>>(scores.data_ptr<float>(),pos.data_ptr<int32_t>(),sel.data_ptr<int32_t>(),(int)maxg);
}
void launch_qsa_attn_pass1(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc, torch::Tensor sel, torch::Tensor pos,
    torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl){
  qsa_attn_pass1_kernel<<<64,256,0,cur_stream()>>>(qbuf.data_ptr<float>(),kc.data_ptr<float>(),vc.data_ptr<float>(),
    sel.data_ptr<int32_t>(),pos.data_ptr<int32_t>(),pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>());
}
void launch_qsa_attn_pass2(torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor out){
  qsa_attn_pass2_kernel<<<16,256,0,cur_stream()>>>(pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),out.data_ptr<float>());
}
void launch_lmhead_int6_fast(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot, torch::Tensor logits, int64_t V, int64_t grid){
  lmhead_int6_fast_kernel<<<(int)grid,256,0,cur_stream()>>>(payload.data_ptr<uint8_t>(),(const uint16_t*)scales.data_ptr(),
    xrot.data_ptr<float>(),logits.data_ptr<float>(),(int)V);
}
void launch_argmax_native(torch::Tensor x, int64_t n, torch::Tensor out, torch::Tensor pv, torch::Tensor pi){
  int nb=64; int chunk=(int)((n+63)/64);
  argmax_part_kernel<<<nb,256,0,cur_stream()>>>(x.data_ptr<float>(),(int)n,pv.data_ptr<float>(),pi.data_ptr<int32_t>(),chunk);
  argmax_fin_kernel<<<1,64,0,cur_stream()>>>(pv.data_ptr<float>(),pi.data_ptr<int32_t>(),nb,out.data_ptr<int32_t>());
}
void launch_step_end(torch::Tensor pos, torch::Tensor kv){
  step_end_kernel<<<1,1,0,cur_stream()>>>(pos.data_ptr<int32_t>(),kv.data_ptr<int32_t>());
}

void launch_dense_multi2(torch::Tensor pk0, torch::Tensor su0, torch::Tensor xrot, torch::Tensor sv0,
    torch::Tensor d0, torch::Tensor y0, torch::Tensor p0, int64_t M0,
    torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1, torch::Tensor d1, torch::Tensor y1, torch::Tensor p1, int64_t M1,
    int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* lp=(const float*)lut.data_ptr();
  #define DM2(SK) if(splitk==SK){ dim3 g((int)((M0+M1)/256),(int)SK); \
    dense_col256_multi2_kernel<8,8,10,8,SK><<<g,256,0,st>>>((const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(),(int)M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),d1.data_ptr<float>(),p1.data_ptr<float>(),(int)M1, \
      xrot.data_ptr<float>(),(int)N,lp,(int)tb_mode); return; }
  DM2(1); DM2(4); DM2(8); DM2(16);
  #undef DM2
  TORCH_CHECK(false,"bad sk");
}
void launch_dense_multi3(torch::Tensor pk0, torch::Tensor su0, torch::Tensor xrot, torch::Tensor sv0,
    torch::Tensor d0, torch::Tensor y0, torch::Tensor p0, int64_t M0,
    torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1, torch::Tensor d1, torch::Tensor y1, torch::Tensor p1, int64_t M1,
    torch::Tensor pk2, torch::Tensor su2, torch::Tensor sv2, torch::Tensor d2, torch::Tensor y2, torch::Tensor p2, int64_t M2,
    int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* lp=(const float*)lut.data_ptr();
  #define DM3(SK) if(splitk==SK){ dim3 g((int)((M0+M1+M2)/256),(int)SK); \
    dense_col256_multi3_kernel<8,8,10,8,SK><<<g,256,0,st>>>((const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(),(int)M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),d1.data_ptr<float>(),p1.data_ptr<float>(),(int)M1, \
      (const uint32_t*)pk2.data_ptr(),su2.data_ptr<float>(),sv2.data_ptr<float>(),d2.data_ptr<float>(),p2.data_ptr<float>(),(int)M2, \
      xrot.data_ptr<float>(),(int)N,lp,(int)tb_mode); return; }
  DM3(1); DM3(4); DM3(8); DM3(16);
  #undef DM3
  TORCH_CHECK(false,"bad sk");
}
void launch_dense_kernel(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec,
    torch::Tensor dout, torch::Tensor y, torch::Tensor partials, int64_t M, int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* sup=su.data_ptr<float>(); const float* xp=xrot.data_ptr<float>(); const float* svp=svec.data_ptr<float>();
  const float* dp=dout.data_ptr<float>(); const float* lp=(const float*)lut.data_ptr();
  float* yp=y.data_ptr<float>(); float* pp=partials.data_ptr<float>();
  #define DKINST(SK) if(splitk==SK){ dim3 g((int)(M/256),(int)SK); \
    dense_col256_kernel<8,8,10,8,SK><<<g,256,0,st>>>((const uint32_t*)packed.data_ptr(),sup,xp,svp,dp,(SK==1?yp:pp),(int)M,(int)N,lp,(int)tb_mode); return; }
  DKINST(1); DKINST(4); DKINST(8); DKINST(16);
  #undef DKINST
  TORCH_CHECK(false,"unsupported splitk");
}
void launch_dense_epi2(torch::Tensor p0, torch::Tensor s0, torch::Tensor d0, torch::Tensor y0, int64_t M0, int64_t sk0,
    torch::Tensor p1, torch::Tensor s1, torch::Tensor d1, torch::Tensor y1, int64_t M1, int64_t sk1){
  int nb=(int)((M0+M1)/128);
  dense_epilogue2_kernel<<<nb,128,0,cur_stream()>>>(p0.data_ptr<float>(),s0.data_ptr<float>(),d0.data_ptr<float>(),y0.data_ptr<float>(),(int)M0,(int)sk0,
    p1.data_ptr<float>(),s1.data_ptr<float>(),d1.data_ptr<float>(),y1.data_ptr<float>(),(int)M1,(int)sk1);
}
void launch_dense_epi3(torch::Tensor p0, torch::Tensor s0, torch::Tensor d0, torch::Tensor y0, int64_t M0, int64_t sk0,
    torch::Tensor p1, torch::Tensor s1, torch::Tensor d1, torch::Tensor y1, int64_t M1, int64_t sk1,
    torch::Tensor p2, torch::Tensor s2, torch::Tensor d2, torch::Tensor y2, int64_t M2, int64_t sk2){
  int nb=(int)((M0+M1+M2)/128);
  dense_epilogue3_kernel<<<nb,128,0,cur_stream()>>>(p0.data_ptr<float>(),s0.data_ptr<float>(),d0.data_ptr<float>(),y0.data_ptr<float>(),(int)M0,(int)sk0,
    p1.data_ptr<float>(),s1.data_ptr<float>(),d1.data_ptr<float>(),y1.data_ptr<float>(),(int)M1,(int)sk1,
    p2.data_ptr<float>(),s2.data_ptr<float>(),d2.data_ptr<float>(),y2.data_ptr<float>(),(int)M2,(int)sk2);
}
void launch_dense_epi_addinj(torch::Tensor p, torch::Tensor su, torch::Tensor dout, torch::Tensor h, torch::Tensor inj, int64_t M, int64_t sk){
  dense_epilogue_addinj_kernel<<<(int)(M/128),128,0,cur_stream()>>>(p.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),
    h.data_ptr<float>(),inj.data_ptr<float>(),(int)M,(int)sk);
}
void launch_moe_shared_epi_combine(torch::Tensor p, torch::Tensor su, torch::Tensor dout, torch::Tensor ypart,
    torch::Tensor glog, torch::Tensor h, torch::Tensor inj, int64_t M, int64_t sk){
  moe_shared_epi_combine_kernel<<<(int)(M/128),128,0,cur_stream()>>>(p.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),
    ypart.data_ptr<float>(),glog.data_ptr<float>(),h.data_ptr<float>(),inj.data_ptr<float>(),(int)M,(int)sk);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("embed",&launch_embed);
  m.def("rmsnorm",&launch_rmsnorm);
  m.def("gemv_bf16",&launch_gemv_bf16);
  m.def("hc_down_split",&launch_hc_down_split);
  m.def("prewht",&launch_prewht);
  m.def("act_prewht512",&launch_act_prewht512);
  m.def("gate_prewht4096",&launch_gate_prewht4096);
  m.def("hc_mix",&launch_hc_mix);
  m.def("hc_norm_inj",&launch_hc_norm_inj);
  m.def("hc_forward_fused",&launch_hc_forward_fused);
  m.def("hc_mix_prewht",&launch_hc_mix_prewht);
  m.def("hc_add_inj",&launch_hc_add_inj);
  m.def("ple_gate",&launch_ple_gate);
  m.def("ple_short_conv",&launch_ple_short_conv);
  m.def("engram_decode",&launch_engram_decode);
  m.def("gemv_int8",&launch_gemv_int8);
  m.def("router_topk",&launch_router_topk);
  m.def("gdn_conv",&launch_gdn_conv);
  m.def("gdn_recurrent",&launch_gdn_recurrent);
  m.def("moe_reduce8",&launch_moe_reduce8);
  m.def("moe_combine",&launch_moe_combine);
  m.def("moe_reduce_combine",&launch_moe_reduce_combine);
  m.def("dense_linear",&launch_dense_linear);
  m.def("dense_kernel",&launch_dense_kernel);
  m.def("dense_multi2",&launch_dense_multi2);
  m.def("dense_multi3",&launch_dense_multi3);
  m.def("dense_epi2",&launch_dense_epi2);
  m.def("dense_epi3",&launch_dense_epi3);
  m.def("dense_epi_addinj",&launch_dense_epi_addinj);
  m.def("moe_shared_epi_combine",&launch_moe_shared_epi_combine);
  m.def("moe_gateup_mixed",&launch_moe_gateup_mixed);
  m.def("moe_down_mixed",&launch_moe_down_mixed);
  m.def("qsa_q_norm_rope",&launch_qsa_q_norm_rope);
  m.def("qsa_kv_norm_rope_cache",&launch_qsa_kv_norm_rope_cache);
  m.def("qsa_indexer_q",&launch_qsa_indexer_q);
  m.def("qsa_indexer_k_update",&launch_qsa_indexer_k_update);
  m.def("qsa_select",&launch_qsa_select);
  m.def("qsa_attn_pass1",&launch_qsa_attn_pass1);
  m.def("qsa_attn_pass2",&launch_qsa_attn_pass2);
  m.def("lmhead_int6_fast",&launch_lmhead_int6_fast);
  m.def("argmax",&launch_argmax_native);
  m.def("step_end",&launch_step_end);
}
