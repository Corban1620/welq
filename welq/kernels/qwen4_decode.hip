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
#include <cstring>

#define DEV __device__ __forceinline__
DEV uint32_t q4_ds_prev(uint32_t v,int lane){ return (uint32_t)__builtin_amdgcn_ds_bpermute((((lane-1)&31)<<2), v); }

DEV float b2f(uint16_t b){ uint32_t u=((uint32_t)b)<<16; return __uint_as_float(u); }
DEV uint16_t f2b(float f){ uint32_t u=__float_as_uint(f); u += 0x7FFFu + ((u>>16)&1u); return (uint16_t)(u>>16); }
DEV uint16_t f2h(float f){ __half h=__float2half_rn(f); return *reinterpret_cast<uint16_t*>(&h); }
DEV float h2f(uint16_t b){ __half h=*reinterpret_cast<__half*>(&b); return __half2float(h); }
DEV float rbf(float f){ return b2f(f2b(f)); }
DEV float sigmoidf(float x){ return 1.0f/(1.0f+__expf(-x)); }
DEV float sigmoid_acc(float x){ return 1.0f/(1.0f+expf(-x)); }
DEV float siluf(float x){ return x/(1.0f+__expf(-x)); }
DEV float softplusf(float x){ return x>20.0f?x:log1pf(expf(x)); }

DEV float warp_sum_down(float v){ for(int o=16;o>0;o>>=1) v+=__shfl_down(v,o); return v; }
DEV float warp_all_sum(float v){ for(int o=16;o>0;o>>=1) v+=__shfl_xor(v,o); return v; }
DEV float warp_all_max(float v){ for(int o=16;o>0;o>>=1) v=fmaxf(v,__shfl_xor(v,o)); return v; }

// exp126 fast double-buffered FWHTs: first 5 stages in-warp (shfl_xor), remaining
// cross-warp stages alternate two shared buffers so each stage needs one barrier.
DEV void fwht2048_2x1024(float& x0,float& x1,float* bufA,float* bufB,int tid){
  #pragma unroll
  for(int st=0;st<5;st++){
    int step=1<<st;
    float o0=__shfl_xor(x0,step);
    float o1=__shfl_xor(x1,step);
    x0=((tid&step)?(o0-x0):(x0+o0));
    x1=((tid&step)?(o1-x1):(x1+o1));
  }
  bufA[tid]=x0; bufA[1024+tid]=x1;
  __syncthreads();
  float* cur=bufA; float* nxt=bufB;
  #pragma unroll
  for(int st=0;st<5;st++){
    int step=32<<st;
    float o0=cur[tid^step];
    float o1=cur[1024+(tid^step)];
    float n0=((tid&step)?(o0-x0):(x0+o0));
    float n1=((tid&step)?(o1-x1):(x1+o1));
    nxt[tid]=n0; nxt[1024+tid]=n1;
    __syncthreads();
    x0=n0; x1=n1;
    float* tmp=cur; cur=nxt; nxt=tmp;
  }
  float a=x0, b=x1;
  x0=a+b; x1=a-b;
}
DEV void fwht512_1x512(float& x,float* bufA,float* bufB,int tid){
  #pragma unroll
  for(int st=0;st<5;st++){
    int step=1<<st;
    float o=__shfl_xor(x,step);
    x=((tid&step)?(o-x):(x+o));
  }
  bufA[tid]=x;
  __syncthreads();
  float* cur=bufA; float* nxt=bufB;
  #pragma unroll
  for(int st=0;st<4;st++){
    int step=32<<st;
    float o=cur[tid^step];
    float n=((tid&step)?(o-x):(x+o));
    nxt[tid]=n;
    __syncthreads();
    x=n;
    float* tmp=cur; cur=nxt; nxt=tmp;
  }
}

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

// exp129 MTP input combine: h2[streams,2048] += e2[2048] broadcast
__global__ void __launch_bounds__(256) add_streams_broadcast_kernel(float* __restrict__ h,
        const float* __restrict__ e, int N, int HC){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=N) return;
  float ev=e[i];
  for(int g=0;g<HC;g++) h[(size_t)g*N+i]+=ev;
}

// exp129 MTP input combine helper: 4-stream BF16 GEMV, reads each W row once and
// accumulates all four 2048-wide rmsnorms against it.
__global__ void __launch_bounds__(256) gemv_bf16_4stream_kernel(
        const float* __restrict__ x, const uint16_t* __restrict__ W,
        float* __restrict__ y, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp;
  if(row>=N) return;
  const uint16_t* wr=W+(size_t)row*N;
  float acc[4][8];
  #pragma unroll
  for(int g=0;g<4;g++){
    #pragma unroll
    for(int i=0;i<8;i++) acc[g][i]=0.f;
  }
  for(int j=lane*8;j<N;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    float w0=b2f((uint16_t)(u0&0xFFFFu)), w1=b2f((uint16_t)(u0>>16));
    float w2=b2f((uint16_t)(u1&0xFFFFu)), w3=b2f((uint16_t)(u1>>16));
    float w4=b2f((uint16_t)(u2&0xFFFFu)), w5=b2f((uint16_t)(u2>>16));
    float w6=b2f((uint16_t)(u3&0xFFFFu)), w7=b2f((uint16_t)(u3>>16));
    #pragma unroll
    for(int g=0;g<4;g++){
      const float* xr=x+(size_t)g*N+j;
      float x0=xr[0],x1=xr[1],x2=xr[2],x3=xr[3],x4=xr[4],x5=xr[5],x6=xr[6],x7=xr[7];
      acc[g][0]=fmaf(x0,w0,acc[g][0]); acc[g][1]=fmaf(x1,w1,acc[g][1]);
      acc[g][2]=fmaf(x2,w2,acc[g][2]); acc[g][3]=fmaf(x3,w3,acc[g][3]);
      acc[g][4]=fmaf(x4,w4,acc[g][4]); acc[g][5]=fmaf(x5,w5,acc[g][5]);
      acc[g][6]=fmaf(x6,w6,acc[g][6]); acc[g][7]=fmaf(x7,w7,acc[g][7]);
    }
  }
  #pragma unroll
  for(int g=0;g<4;g++){
    float a=((acc[g][0]+acc[g][1])+(acc[g][2]+acc[g][3]))+
            ((acc[g][4]+acc[g][5])+(acc[g][6]+acc[g][7]));
    a=warp_sum_down(a);
    if(lane==0) y[(size_t)g*N+row]=a;
  }
}

// exp129 MTP input helpers: 2-row/warp 4-stream GEMV with broadcast bias add,
// and fused embedding RMSNorm + fc_embedding GEMV.
__global__ void __launch_bounds__(256) gemv_bf16_4stream_bias_kernel(
        const float* __restrict__ x, const uint16_t* __restrict__ W,
        const float* __restrict__ bias, float* __restrict__ y, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row0=blockIdx.x*16+warp*2;
  if(row0>=N) return;
  bool has1=(row0+1)<N;
  const uint16_t* wr0=W+(size_t)row0*N;
  const uint16_t* wr1=wr0+N;
  float a[4][2];
  #pragma unroll
  for(int g=0;g<4;g++){ a[g][0]=0.f; a[g][1]=0.f; }
  for(int j=lane*8;j<N;j+=256){
    uint4 wv0=*reinterpret_cast<const uint4*>(wr0+j);
    uint4 wv1=*reinterpret_cast<const uint4*>(wr1+j);
    uint32_t u0=wv0.x,u1=wv0.y,u2=wv0.z,u3=wv0.w;
    float wa0=b2f((uint16_t)(u0&0xFFFFu)), wa1=b2f((uint16_t)(u0>>16));
    float wa2=b2f((uint16_t)(u1&0xFFFFu)), wa3=b2f((uint16_t)(u1>>16));
    float wa4=b2f((uint16_t)(u2&0xFFFFu)), wa5=b2f((uint16_t)(u2>>16));
    float wa6=b2f((uint16_t)(u3&0xFFFFu)), wa7=b2f((uint16_t)(u3>>16));
    uint32_t v0=wv1.x,v1=wv1.y,v2=wv1.z,v3=wv1.w;
    float wb0=b2f((uint16_t)(v0&0xFFFFu)), wb1=b2f((uint16_t)(v0>>16));
    float wb2=b2f((uint16_t)(v1&0xFFFFu)), wb3=b2f((uint16_t)(v1>>16));
    float wb4=b2f((uint16_t)(v2&0xFFFFu)), wb5=b2f((uint16_t)(v2>>16));
    float wb6=b2f((uint16_t)(v3&0xFFFFu)), wb7=b2f((uint16_t)(v3>>16));
    #pragma unroll
    for(int g=0;g<4;g++){
      const float* xr=x+(size_t)g*N+j;
      float x0=xr[0],x1=xr[1],x2=xr[2],x3=xr[3],x4=xr[4],x5=xr[5],x6=xr[6],x7=xr[7];
      float ea=fmaf(x0,wa0,x1*wa1); ea=fmaf(x2,wa2,ea); ea=fmaf(x3,wa3,ea);
      ea=fmaf(x4,wa4,ea); ea=fmaf(x5,wa5,ea); ea=fmaf(x6,wa6,ea); ea=fmaf(x7,wa7,ea);
      float eb=fmaf(x0,wb0,x1*wb1); eb=fmaf(x2,wb2,eb); eb=fmaf(x3,wb3,eb);
      eb=fmaf(x4,wb4,eb); eb=fmaf(x5,wb5,eb); eb=fmaf(x6,wb6,eb); eb=fmaf(x7,wb7,eb);
      a[g][0]+=ea; a[g][1]+=eb;
    }
  }
  float b0=bias[row0], b1=has1?bias[row0+1]:0.f;
  #pragma unroll
  for(int g=0;g<4;g++){
    float s0=warp_sum_down(a[g][0]); float s1=warp_sum_down(a[g][1]);
    if(lane==0){ y[(size_t)g*N+row0]=s0+b0; if(has1) y[(size_t)g*N+row0+1]=s1+b1; }
  }
}

__global__ void __launch_bounds__(256) mtp_fc_embed_rms_kernel(
        const uint16_t* __restrict__ emb, const int32_t* __restrict__ tok,
        const uint16_t* __restrict__ norm_w, const uint16_t* __restrict__ W,
        float* __restrict__ out, float eps, int N){
  __shared__ float s_en[2048];
  __shared__ float s_red[8];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int t=tok[0];
  const uint16_t* er=emb+(size_t)t*N;
  float ss=0.f;
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid*8+k;
    float v=b2f(er[i]);
    s_en[i]=v;
    ss+=v*v;
  }
  ss=warp_sum_down(ss);
  if(lane==0) s_red[warp]=ss;
  __syncthreads();
  if(tid==0){
    float s=0.f;
    #pragma unroll
    for(int w=0;w<8;w++) s+=s_red[w];
    s_red[0]=rsqrtf(s*(1.0f/(float)N)+eps);
  }
  __syncthreads();
  float r=s_red[0];
  #pragma unroll
  for(int k=0;k<8;k++){
    int i=tid*8+k;
    s_en[i]=s_en[i]*r*(1.0f+b2f(norm_w[i]));
  }
  __syncthreads();
  int row=blockIdx.x*8+warp;
  if(row>=N) return;
  const uint16_t* wr=W+(size_t)row*N;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    float x0=s_en[j+0],x1=s_en[j+1],x2=s_en[j+2],x3=s_en[j+3];
    float x4=s_en[j+4],x5=s_en[j+5],x6=s_en[j+6],x7=s_en[j+7];
    a0=fmaf(x0,b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x1,b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x2,b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x3,b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x4,b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x5,b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x6,b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x7,b2f((uint16_t)(u3>>16)),a7);
  }
  float a=((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7));
  a=warp_sum_down(a);
  if(lane==0) out[row]=a;
}

// exp126: fused embedding repeat + Engram row decode in one 48x256 launch
// (blocks 0..31 embed 4x2048; blocks 32..47 decode the 16 Engram rows).
template<int V2>
__global__ void __launch_bounds__(256) embed_engram_kernel(const uint16_t* __restrict__ emb,
        const int32_t* __restrict__ tok, float* __restrict__ h, int Hdim,
        const uint8_t* __restrict__ rows, const float* __restrict__ levels_or_pair0,
        const float* __restrict__ H_or_pair1, const float* __restrict__ H128,
        float* __restrict__ out){
  int b=blockIdx.x, tid=threadIdx.x;
  if(b<32){
    int i=b*256+tid;
    if(i<4*Hdim){
      int d=i%Hdim; int t=tok[0];
      h[i]=b2f(emb[(size_t)t*Hdim+d]);
    }
    return;
  }
  int r=b-32;
  if(r>=16) return;
  __shared__ float y[128];
  const uint8_t* row=rows+(size_t)r*66;
  if(tid<64){
    uint16_t sb=(uint16_t)row[64] | ((uint16_t)row[65]<<8);
    __half sh=*reinterpret_cast<__half*>(&sb);
    float scale=__half2float(sh);
    if constexpr(V2){
      uint8_t nb=row[tid];
      uint8_t prev=row[(tid+63)&63];
      int idx=(int)prev*256+(int)nb;
      y[2*tid]=levels_or_pair0[idx]*scale;
      y[2*tid+1]=H_or_pair1[idx]*scale;
    } else {
      uint8_t bb=row[tid];
      y[2*tid]=levels_or_pair0[bb&15]*scale;
      y[2*tid+1]=levels_or_pair0[(bb>>4)&15]*scale;
    }
  }
  __syncthreads();
  if(tid<128){
    float acc=0.f;
    for(int d=0;d<128;d++) acc += y[d]*H128[(size_t)d*128+tid];
    out[r*128+tid]=acc;
  }
}

// exp126: dual BF16 projection sharing one input vector (PLE key+val in one launch).
__global__ void __launch_bounds__(256) gemv_bf16_dual_warprow2_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W0, float* __restrict__ y0, int M0,
        const uint16_t* __restrict__ W1, float* __restrict__ y1, int M1, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int n0=(M0+15)/16;
  bool second=(blockIdx.x>=n0);
  int bid=second? (blockIdx.x-n0) : blockIdx.x;
  int Wm=second? M1 : M0;
  int row0=bid*16+warp*2;
  if(row0>=Wm) return;
  const uint16_t* W=second? W1 : W0;
  float* y=second? y1 : y0;
  int rows=Wm-row0; if(rows>2) rows=2;
  const uint16_t* wr0=W+(size_t)row0*N;
  const uint16_t* wr1=wr0+N;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  float b0=0.f,b1=0.f,b2=0.f,b3=0.f,b4=0.f,b5=0.f,b6=0.f,b7=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint4 w0=*reinterpret_cast<const uint4*>(wr0+j);
    uint4 w1=*reinterpret_cast<const uint4*>(wr1+j);
    uint32_t u0=w0.x,u1=w0.y,u2=w0.z,u3=w0.w;
    uint32_t v0=w1.x,v1=w1.y,v2=w1.z,v3=w1.w;
    a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
    b0=fmaf(x[j+0],b2f((uint16_t)(v0&0xFFFFu)),b0);
    b1=fmaf(x[j+1],b2f((uint16_t)(v0>>16)),b1);
    b2=fmaf(x[j+2],b2f((uint16_t)(v1&0xFFFFu)),b2);
    b3=fmaf(x[j+3],b2f((uint16_t)(v1>>16)),b3);
    b4=fmaf(x[j+4],b2f((uint16_t)(v2&0xFFFFu)),b4);
    b5=fmaf(x[j+5],b2f((uint16_t)(v2>>16)),b5);
    b6=fmaf(x[j+6],b2f((uint16_t)(v3&0xFFFFu)),b6);
    b7=fmaf(x[j+7],b2f((uint16_t)(v3>>16)),b7);
  }
  float acc=((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7));
  float bcc=((b0+b1)+(b2+b3))+((b4+b5)+(b6+b7));
  acc=warp_sum_down(acc); bcc=warp_sum_down(bcc);
  if(lane==0){
    y[row0]=acc;
    if(rows>1) y[row0+1]=bcc;
  }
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
__global__ void __launch_bounds__(256) gemv_bf16_warprow2_kernel(const float* __restrict__ x,
        const uint16_t* __restrict__ W, float* __restrict__ y, int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row0=blockIdx.x*16+warp*2;
  if(row0>=M) return;
  int rows=M-row0; if(rows>2) rows=2;
  const uint16_t* wr0=W+(size_t)row0*N;
  const uint16_t* wr1=wr0+N;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  float b0=0.f,b1=0.f,b2=0.f,b3=0.f,b4=0.f,b5=0.f,b6=0.f,b7=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint4 w0=*reinterpret_cast<const uint4*>(wr0+j);
    uint4 w1=*reinterpret_cast<const uint4*>(wr1+j);
    uint32_t u0=w0.x,u1=w0.y,u2=w0.z,u3=w0.w;
    uint32_t v0=w1.x,v1=w1.y,v2=w1.z,v3=w1.w;
    a0=fmaf(x[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
    a1=fmaf(x[j+1],b2f((uint16_t)(u0>>16)),a1);
    a2=fmaf(x[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
    a3=fmaf(x[j+3],b2f((uint16_t)(u1>>16)),a3);
    a4=fmaf(x[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
    a5=fmaf(x[j+5],b2f((uint16_t)(u2>>16)),a5);
    a6=fmaf(x[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
    a7=fmaf(x[j+7],b2f((uint16_t)(u3>>16)),a7);
    b0=fmaf(x[j+0],b2f((uint16_t)(v0&0xFFFFu)),b0);
    b1=fmaf(x[j+1],b2f((uint16_t)(v0>>16)),b1);
    b2=fmaf(x[j+2],b2f((uint16_t)(v1&0xFFFFu)),b2);
    b3=fmaf(x[j+3],b2f((uint16_t)(v1>>16)),b3);
    b4=fmaf(x[j+4],b2f((uint16_t)(v2&0xFFFFu)),b4);
    b5=fmaf(x[j+5],b2f((uint16_t)(v2>>16)),b5);
    b6=fmaf(x[j+6],b2f((uint16_t)(v3&0xFFFFu)),b6);
    b7=fmaf(x[j+7],b2f((uint16_t)(v3>>16)),b7);
  }
  float acc=((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7));
  float bcc=((b0+b1)+(b2+b3))+((b4+b5)+(b6+b7));
  acc=warp_sum_down(acc); bcc=warp_sum_down(bcc);
  if(lane==0){
    y[row0]=apply_epi<EPI>(acc);
    if(rows>1) y[row0+1]=apply_epi<EPI>(bcc);
  }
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

// exp126: optimized 32x1024 fused HC prep (RMSNorm + down/silu + inject + up + mix + Pre-WHT).
// 3 grid barriers (norm partials, down/inject done, up done); hc_normed is recomputed inline
// from (h, norm_w, rstd[4]) so no global round-trip or barrier is needed before the down GEMV.
__global__ void __launch_bounds__(1024) hc_prep_fused_kernel(
        const float* __restrict__ h, const uint16_t* __restrict__ norm_w,
        const uint16_t* __restrict__ down_comb, const uint16_t* __restrict__ up_w,
        const float* __restrict__ din, float* __restrict__ hc_normed,
        float* __restrict__ hc_w, float* __restrict__ hc_up, float* __restrict__ mixed,
        float* __restrict__ xrot, float* __restrict__ inj,
        float* __restrict__ npart, int* __restrict__ bar_count, int* __restrict__ bar_gen,
        int has_inject, float eps){
  __shared__ float sh[2048];
  __shared__ float sred[32];
  __shared__ float p_red[4][8];
  __shared__ float inj_red[32];
  __shared__ float srstd[4];
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int b=blockIdx.x;
  // ---- phase 0: RMSNorm partials (64 blocks x 128 elements = 8192) ----
  float ss=0.f;
  if(tid<128){ float v=h[b*128+tid]; ss=v*v; }
  ss=warp_sum_down(ss);
  if(lane==0 && warp<4) sred[warp]=ss;
  __syncthreads();
  if(tid==0){
    float s=0.f; for(int w=0;w<4;w++) s+=sred[w];
    npart[b]=s;
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  if(tid<4){
    float tot=0.f;
    #pragma unroll
    for(int k=0;k<16;k++) tot+=npart[tid*16+k];
    srstd[tid]=rsqrtf(tot*0.00048828125f+eps);
  }
  __syncthreads();
  if(tid<128){
    int idx=b*128+tid;
    hc_normed[idx]=h[idx]*srstd[idx>>11]*(1.0f+b2f(norm_w[idx]));
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  // ---- phase 1: down rows 0..255 (4 rows/block, 8 warps/row, N split in 8) ----
  int r=warp>>3, sub=warp&7;
  int row=b*4+r;
  const uint16_t* wr=down_comb+(size_t)row*8192;
  int j0=sub*1024+lane*8;
  int jend=(sub+1)*1024;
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
  if(lane==0) p_red[r][sub]=acc;
  __syncthreads();
  if(tid<4){
    float s=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) s+=p_red[tid][k];
    hc_w[b*4+tid]=siluf(s*0.25f);
  }
  if(has_inject && b<4){
    const uint16_t* wi=down_comb+(size_t)(256+b)*8192;
    float ai=0.f;
    for(int j=tid;j<8192;j+=1024) ai=fmaf(hc_normed[j],b2f(wi[j]),ai);
    ai=warp_sum_down(ai);
    if(lane==0) inj_red[warp]=ai;
    __syncthreads();
    if(tid==0){
      float s=0.f; for(int w=0;w<32;w++) s+=inj_red[w];
      inj[b]=2.0f*sigmoidf(s*0.25f);
    }
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  // ---- phase 2: up rows 8192 (128 rows/block, 4 rows/warp; N=256) ----
  int r0=b*128+warp*4;
  const float* xw=hc_w+lane*8;
  float x0=hc_w[lane*8+0], x1=hc_w[lane*8+1], x2=hc_w[lane*8+2], x3=hc_w[lane*8+3];
  float x4=hc_w[lane*8+4], x5=hc_w[lane*8+5], x6=hc_w[lane*8+6], x7=hc_w[lane*8+7];
  (void)xw;
  uint4 w0=*reinterpret_cast<const uint4*>(up_w+(size_t)(r0+0)*256+lane*8);
  uint4 w1=*reinterpret_cast<const uint4*>(up_w+(size_t)(r0+1)*256+lane*8);
  uint4 w2=*reinterpret_cast<const uint4*>(up_w+(size_t)(r0+2)*256+lane*8);
  uint4 w3=*reinterpret_cast<const uint4*>(up_w+(size_t)(r0+3)*256+lane*8);
  float s0=0.f,s1=0.f,s2=0.f,s3=0.f;
  #define HC_UPD_ROW(Q,SC) { uint32_t q[4]={Q.x,Q.y,Q.z,Q.w}; \
    SC=fmaf(x0,b2f((uint16_t)(q[0]&0xFFFFu)),SC); SC=fmaf(x1,b2f((uint16_t)(q[0]>>16)),SC); \
    SC=fmaf(x2,b2f((uint16_t)(q[1]&0xFFFFu)),SC); SC=fmaf(x3,b2f((uint16_t)(q[1]>>16)),SC); \
    SC=fmaf(x4,b2f((uint16_t)(q[2]&0xFFFFu)),SC); SC=fmaf(x5,b2f((uint16_t)(q[2]>>16)),SC); \
    SC=fmaf(x6,b2f((uint16_t)(q[3]&0xFFFFu)),SC); SC=fmaf(x7,b2f((uint16_t)(q[3]>>16)),SC); }
  HC_UPD_ROW(w0,s0) HC_UPD_ROW(w1,s1) HC_UPD_ROW(w2,s2) HC_UPD_ROW(w3,s3)
  #undef HC_UPD_ROW
  s0=warp_sum_down(s0); s1=warp_sum_down(s1); s2=warp_sum_down(s2); s3=warp_sum_down(s3);
  if(lane==0){ hc_up[r0+0]=s0; hc_up[r0+1]=s1; hc_up[r0+2]=s2; hc_up[r0+3]=s3; }
  grid_barrier_impl(bar_count,bar_gen,64);
  // ---- phase 3: mix + Hadamard pre-rotation on block 0 (1024 threads) ----
  if(b==0){
    for(int i=tid;i<2048;i+=1024){
      float n0=hc_normed[i];
      float n1=hc_normed[2048+i];
      float n2=hc_normed[4096+i];
      float n3=hc_normed[6144+i];
      float v0=sigmoidf(hc_up[i])*n0;
      float v1=sigmoidf(hc_up[2048+i])*n1;
      float v2=sigmoidf(hc_up[4096+i])*n2;
      float v3=sigmoidf(hc_up[6144+i])*n3;
      float mv=(v0+v1+v2+v3)*0.25f;
      mixed[i]=mv;
      sh[i]=din? mv*din[i] : mv;
    }
    __syncthreads();
    for(int step=1;step<2048;step<<=1){
      for(int i=tid;i<2048;i+=1024){
        if((i&step)==0){ float a=sh[i], bb=sh[i|step]; sh[i]=a+bb; sh[i|step]=a-bb; }
      }
      __syncthreads();
    }
    float sc=rsqrtf(2048.0f);
    for(int i=tid;i<2048;i+=1024) xrot[i]=sh[i]*sc;
  }
}

// exp126: fused HC RMSNorm + low-rank down/silu + block-inject dot in one 32x1024 kernel.
// Each block redundantly normalizes h into 32KB shared memory (L2-cached 48KB read) so no
// inter-block barrier is needed before its 8 down rows (4 warps/row split N in 4).

__global__ void __launch_bounds__(1024) hc_norm_down_fused_kernel(
        const float* __restrict__ h, const uint16_t* __restrict__ norm_w,
        const uint16_t* __restrict__ down_comb, float* __restrict__ hc_normed,
        float* __restrict__ hc_w, float* __restrict__ inj,
        int has_inject, float eps){
  __shared__ float sh[8192];
  __shared__ float red[32];
  __shared__ float srstd[4];
  __shared__ float p_red[8][4];
  __shared__ float inj_red[32];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int b=blockIdx.x;
  int g=tid>>8;            // 0..3 branch group, 256 threads/group, 8 elems/thread
  int lt=tid&255;
  int base=g*2048+lt*8;
  float s0=0.f,s1=0.f,s2=0.f,s3=0.f,s4=0.f,s5=0.f,s6=0.f,s7=0.f;
  s0=h[base+0]*h[base+0]; s1=h[base+1]*h[base+1]; s2=h[base+2]*h[base+2]; s3=h[base+3]*h[base+3];
  s4=h[base+4]*h[base+4]; s5=h[base+5]*h[base+5]; s6=h[base+6]*h[base+6]; s7=h[base+7]*h[base+7];
  float ss=((s0+s1)+(s2+s3))+((s4+s5)+(s6+s7));
  ss=warp_sum_down(ss);
  if(lane==0) red[warp]=ss;
  __syncthreads();
  if(tid<4){
    float tot=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) tot+=red[tid*8+k];
    srstd[tid]=rsqrtf(tot*0.00048828125f+eps);
  }
  __syncthreads();
  float r=srstd[g];
  #pragma unroll
  for(int i=0;i<8;i++){
    int idx=base+i;
    sh[idx]=h[idx]*r*(1.0f+b2f(norm_w[idx]));
  }
  if(b==0){
    #pragma unroll
    for(int i=0;i<8;i++){ int idx=base+i; hc_normed[idx]=sh[idx]; }
  }
  __syncthreads();
  // ---- 8 down rows/block, 4 warps/row (split N in 4) ----
  int rr=warp>>2, sub=warp&3;
  int row=b*8+rr;
  const uint16_t* wr=down_comb+(size_t)row*8192;
  int j0=sub*2048+lane*8;
  int jend=(sub+1)*2048;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
  float b0=0.f,b1=0.f,b2=0.f,b3=0.f,b4=0.f,b5=0.f,b6=0.f,b7=0.f;
  for(int j=j0;j<jend;j+=1024){
    uint4 wv0=*reinterpret_cast<const uint4*>(wr+j);
    uint4 wv1=*reinterpret_cast<const uint4*>(wr+j+256);
    uint4 wv2=*reinterpret_cast<const uint4*>(wr+j+512);
    uint4 wv3=*reinterpret_cast<const uint4*>(wr+j+768);
    #define HC8(Q,OFF,SET) { uint32_t q0=Q.x,q1=Q.y,q2=Q.z,q3=Q.w; \
      SET##0=fmaf(sh[j+(OFF)+0],b2f((uint16_t)(q0&0xFFFFu)),SET##0); \
      SET##1=fmaf(sh[j+(OFF)+1],b2f((uint16_t)(q0>>16)),SET##1); \
      SET##2=fmaf(sh[j+(OFF)+2],b2f((uint16_t)(q1&0xFFFFu)),SET##2); \
      SET##3=fmaf(sh[j+(OFF)+3],b2f((uint16_t)(q1>>16)),SET##3); \
      SET##4=fmaf(sh[j+(OFF)+4],b2f((uint16_t)(q2&0xFFFFu)),SET##4); \
      SET##5=fmaf(sh[j+(OFF)+5],b2f((uint16_t)(q2>>16)),SET##5); \
      SET##6=fmaf(sh[j+(OFF)+6],b2f((uint16_t)(q3&0xFFFFu)),SET##6); \
      SET##7=fmaf(sh[j+(OFF)+7],b2f((uint16_t)(q3>>16)),SET##7); }
    HC8(wv0,0,a) HC8(wv1,256,b) HC8(wv2,512,a) HC8(wv3,768,b)
    #undef HC8
  }
  float acc=(((a0+b0)+(a1+b1))+((a2+b2)+(a3+b3)))+(((a4+b4)+(a5+b5))+((a6+b6)+(a7+b7)));
  acc=warp_sum_down(acc);
  if(lane==0) p_red[rr][sub]=acc;
  __syncthreads();
  if(tid<8){
    float s=0.f;
    #pragma unroll
    for(int k=0;k<4;k++) s+=p_red[tid][k];
    hc_w[b*8+tid]=siluf(s*0.25f);
  }
  if(has_inject && b<4){
    const uint16_t* wi=down_comb+(size_t)(256+b)*8192;
    float ai=0.f;
    #pragma unroll
    for(int i=0;i<8;i++){
      int idx=base+i;
      ai=fmaf(sh[idx],b2f(wi[idx]),ai);
    }
    ai=warp_sum_down(ai);
    if(lane==0) inj_red[warp]=ai;
    __syncthreads();
    if(tid==0){
      float s=0.f; for(int w=0;w<32;w++) s+=inj_red[w];
      inj[b]=2.0f*sigmoidf(s*0.25f);
    }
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
  __shared__ float bufA[2048];
  __shared__ float bufB[2048];
  int tid=threadIdx.x;
  float mv0,mv1;
  {
    float a0=sigmoidf(up[tid])*normed[tid];
    float a1=sigmoidf(up[2048+tid])*normed[2048+tid];
    float a2=sigmoidf(up[4096+tid])*normed[4096+tid];
    float a3=sigmoidf(up[6144+tid])*normed[6144+tid];
    mv0=(a0+a1+a2+a3)*0.25f;
    int j=tid+1024;
    a0=sigmoidf(up[j])*normed[j];
    a1=sigmoidf(up[2048+j])*normed[2048+j];
    a2=sigmoidf(up[4096+j])*normed[4096+j];
    a3=sigmoidf(up[6144+j])*normed[6144+j];
    mv1=(a0+a1+a2+a3)*0.25f;
  }
  mixed[tid]=mv0; mixed[1024+tid]=mv1;
  float x0=din? mv0*din[tid] : mv0;
  float x1=din? mv1*din[1024+tid] : mv1;
  fwht2048_2x1024(x0,x1,bufA,bufB,tid);
  float sc=rsqrtf(2048.0f);
  xrot[tid]=x0*sc; xrot[1024+tid]=x1*sc;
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

__global__ void __launch_bounds__(256) rmsnorm_dual_kernel(
        const float* __restrict__ x0, const uint16_t* __restrict__ w0, float* __restrict__ out0,
        const float* __restrict__ x1, const uint16_t* __restrict__ w1, float* __restrict__ out1,
        int G, int n_groups, float eps){
  int b=blockIdx.x, tid=threadIdx.x;
  bool second=(b>=n_groups);
  int g=second? (b-n_groups) : b;
  const float* xr=(second? x1:x0)+(size_t)g*G;
  const uint16_t* ww=second? w1:w0;
  float* orow=(second? out1:out0)+(size_t)g*G;
  float ss=0.f;
  for(int i=tid;i<G;i+=256){ float v=xr[i]; ss+=v*v; }
  ss=warp_sum_down(ss);
  __shared__ float red[8];
  if((tid&31)==0) red[tid>>5]=ss;
  __syncthreads();
  if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; red[0]=rsqrtf(s/(float)G+eps); }
  __syncthreads();
  float rstd=red[0];
  for(int i=tid;i<G;i+=256){
    int idx=g*G+i;
    orow[i]=xr[i]*rstd*(1.0f+b2f(ww[idx]));
  }
}

__global__ void __launch_bounds__(1024) ple_gate_norm_conv_kernel(
        const float* __restrict__ keyn, const float* __restrict__ queryn,
        const float* __restrict__ value, const uint16_t* __restrict__ norm_w,
        const uint16_t* __restrict__ conv_w, float* __restrict__ state,
        float* __restrict__ h, int C, float eps){
  __shared__ float sg[4];
  __shared__ float red[4][8];
  __shared__ float redn[4][8];
  __shared__ float srstd[4];
  __shared__ float g_arr[8192];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  if(tid<256){
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
    for(int i=tid;i<2048;i+=256){
      a0 += keyn[i]*queryn[i];
      a1 += keyn[2048+i]*queryn[2048+i];
      a2 += keyn[4096+i]*queryn[4096+i];
      a3 += keyn[6144+i]*queryn[6144+i];
    }
    a0=warp_sum_down(a0); a1=warp_sum_down(a1); a2=warp_sum_down(a2); a3=warp_sum_down(a3);
    if(lane==0){ red[0][warp]=a0; red[1][warp]=a1; red[2][warp]=a2; red[3][warp]=a3; }
  }
  __syncthreads();
  if(tid<4){
    float s=0.f; for(int w=0;w<8;w++) s+=red[tid][w];
    float g=s/45.254833995939045f;
    if(g==0.f) sg[tid]=0.f;
    else { float mag=sqrtf(fmaxf(fabsf(g),1e-6f)); sg[tid]=copysignf(mag,g); }
    sg[tid]=sigmoidf(sg[tid]);
  }
  __syncthreads();
  int grp=tid>>8, lt=tid&255;
  int wl=warp&7;
  float ss=0.f;
  for(int i=lt;i<2048;i+=256){
    int idx=grp*2048+i;
    float gv=sg[grp]*value[i];
    g_arr[idx]=gv;
    ss+=gv*gv;
  }
  ss=warp_sum_down(ss);
  if(lane==0) redn[grp][wl]=ss;
  __syncthreads();
  if(tid<4){
    float s=0.f; for(int w=0;w<8;w++) s+=redn[tid][w];
    srstd[tid]=rsqrtf(s/2048.0f+eps);
  }
  __syncthreads();
  (void)C;
  for(int c=tid;c<8192;c+=1024){
    int g=c>>11;
    float gv=g_arr[c];
    float normed=gv*srstd[g]*(1.0f+b2f(norm_w[c]));
    const uint16_t* wc=conv_w+(size_t)c*4;
    float acc=b2f(wc[0])*state[0*8192+c] + b2f(wc[1])*state[3*8192+c]
            + b2f(wc[2])*state[6*8192+c] + b2f(wc[3])*normed;
    float cv=siluf(acc);
    h[c] += gv + cv;
    #pragma unroll
    for(int j=0;j<8;j++) state[j*8192+c]=state[(j+1)*8192+c];
    state[8*8192+c]=normed;
  }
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

// ---------------- WELQ-Engram-v2 decode (exp126 GPU path) ----------------
__global__ void __launch_bounds__(128) engram_v2_decode_kernel(
        const uint8_t* __restrict__ rows, const float* __restrict__ pair0,
        const float* __restrict__ pair1, const float* __restrict__ H128,
        float* __restrict__ out){
  int r=blockIdx.x; if(r>=16) return;
  int tid=threadIdx.x;
  __shared__ float y[128];
  const uint8_t* row=rows+(size_t)r*66;
  if(tid<64){
    uint8_t nb=row[tid];
    uint8_t prev=row[(tid+63)&63];
    uint16_t sb=(uint16_t)row[64] | ((uint16_t)row[65]<<8);
    __half sh=*reinterpret_cast<__half*>(&sb);
    float scale=__half2float(sh);
    int idx=(int)prev*256+(int)nb;
    y[2*tid]=pair0[idx]*scale;
    y[2*tid+1]=pair1[idx]*scale;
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

// exp126: fused GDN conv1d + BA projection (64x2048 BF16) in one launch.
// Blocks 0..31 each update 256 conv channels and also compute the two matching BA rows
// (rows 2b,2b+1) with the same 256-thread x 8-elem per-thread reduction order as the
// former blockrow GEMV.
__global__ void __launch_bounds__(256) gdn_conv_ba_fused_kernel(
        const float* __restrict__ x, const uint16_t* __restrict__ w,
        float* __restrict__ state, float* __restrict__ out,
        const float* __restrict__ mixed, const uint16_t* __restrict__ ba_w,
        float* __restrict__ ba_out, int C){
  __shared__ float red[2][8];
  int b=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int c=b*256+tid;
  if(c<C){
    const uint16_t* wc=w+(size_t)c*4;
    float s0=state[0*C+c], s1=state[1*C+c], s2=state[2*C+c];
    float acc=b2f(wc[0])*s0 + b2f(wc[1])*s1 + b2f(wc[2])*s2 + b2f(wc[3])*x[c];
    out[c]=siluf(acc);
    state[0*C+c]=s1; state[1*C+c]=s2; state[2*C+c]=x[c];
  }
  int r0=b*2, r1=r0+1;
  int j=tid*8;
  const uint16_t* wr0=ba_w+(size_t)r0*2048+j;
  const uint16_t* wr1=ba_w+(size_t)r1*2048+j;
  uint4 w0=*reinterpret_cast<const uint4*>(wr0);
  uint4 w1=*reinterpret_cast<const uint4*>(wr1);
  uint32_t u0=w0.x,u1=w0.y,u2=w0.z,u3=w0.w;
  uint32_t t0=w1.x,t1=w1.y,t2=w1.z,t3=w1.w;
  float x0=mixed[j+0],x1=mixed[j+1],x2=mixed[j+2],x3=mixed[j+3];
  float x4=mixed[j+4],x5=mixed[j+5],x6=mixed[j+6],x7=mixed[j+7];
  float b00=x0*b2f((uint16_t)(u0&0xFFFFu)),b01=x1*b2f((uint16_t)(u0>>16));
  float b02=x2*b2f((uint16_t)(u1&0xFFFFu)),b03=x3*b2f((uint16_t)(u1>>16));
  float b04=x4*b2f((uint16_t)(u2&0xFFFFu)),b05=x5*b2f((uint16_t)(u2>>16));
  float b06=x6*b2f((uint16_t)(u3&0xFFFFu)),b07=x7*b2f((uint16_t)(u3>>16));
  float b10=x0*b2f((uint16_t)(t0&0xFFFFu)),b11=x1*b2f((uint16_t)(t0>>16));
  float b12=x2*b2f((uint16_t)(t1&0xFFFFu)),b13=x3*b2f((uint16_t)(t1>>16));
  float b14=x4*b2f((uint16_t)(t2&0xFFFFu)),b15=x5*b2f((uint16_t)(t2>>16));
  float b16=x6*b2f((uint16_t)(t3&0xFFFFu)),b17=x7*b2f((uint16_t)(t3>>16));
  float a0=((b00+b01)+(b02+b03))+((b04+b05)+(b06+b07));
  float a1=((b10+b11)+(b12+b13))+((b14+b15)+(b16+b17));
  a0=warp_sum_down(a0); a1=warp_sum_down(a1);
  if(lane==0){ red[0][warp]=a0; red[1][warp]=a1; }
  __syncthreads();
  if(tid==0){
    float s0=0.f,s1=0.f;
    #pragma unroll
    for(int k=0;k<8;k++){ s0+=red[0][k]; s1+=red[1][k]; }
    ba_out[r0]=s0; ba_out[r1]=s1;
  }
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

__global__ void __launch_bounds__(256) gdn_recurrent2_kernel(const float* __restrict__ qkv_conv,
        const float* __restrict__ z, const float* __restrict__ b, const float* __restrict__ a,
        const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
        const uint16_t* __restrict__ norm_w, float* __restrict__ state, float* __restrict__ out,
        float eps){
  int h=blockIdx.x, tid=threadIdx.x;
  int i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  __shared__ float redq[8], redk[8], redo[8];
  __shared__ float sqs[128], sks[128], skv[256];
  float qraw=0.f, kraw=0.f;
  if(grp==0){
    qraw=qkv_conv[kh*128+i];
    kraw=qkv_conv[2048+kh*128+i];
  }
  float sq=warp_sum_down(qraw*qraw);
  float sk=warp_sum_down(kraw*kraw);
  if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
  __syncthreads();
  if(grp==0){
    float sumq=redq[0]+redq[1]+redq[2]+redq[3];
    float sumk=redk[0]+redk[1]+redk[2]+redk[3];
    sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
    sks[i]=kraw*rsqrtf(sumk+eps);
  }
  float vval=qkv_conv[4096+h*128+i];
  float beta=sigmoidf(b[h]);
  float Alog=b2f(A_log[h]);
  float dtb=b2f(dt_bias[h]);
  float g=-expf(Alog)*softplusf(a[h]+dtb);
  float decay=expf(g);
  __syncthreads();
  float* S=state+(size_t)h*128*128;
  int k0=grp*64, k1=k0+64;
  float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    kv0 += S[(size_t)(kk+0)*128+i]*sks[kk+0];
    kv1 += S[(size_t)(kk+1)*128+i]*sks[kk+1];
    kv2 += S[(size_t)(kk+2)*128+i]*sks[kk+2];
    kv3 += S[(size_t)(kk+3)*128+i]*sks[kk+3];
  }
  float kv=(kv0+kv1)+(kv2+kv3);
  skv[tid]=kv;
  __syncthreads();
  float kv_tot=skv[i]+skv[128+i];
  float delta=(vval-kv_tot*decay)*beta;
  float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    float ns0=S[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
    float ns1=S[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
    float ns2=S[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
    float ns3=S[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
    S[(size_t)(kk+0)*128+i]=ns0; S[(size_t)(kk+1)*128+i]=ns1;
    S[(size_t)(kk+2)*128+i]=ns2; S[(size_t)(kk+3)*128+i]=ns3;
    o0 += ns0*sqs[kk+0]; o1 += ns1*sqs[kk+1];
    o2 += ns2*sqs[kk+2]; o3 += ns3*sqs[kk+3];
  }
  float o=(o0+o1)+(o2+o3);
  skv[tid]=o;
  __syncthreads();
  float o_tot=skv[i]+skv[128+i];
  if(grp==0){
    float so=warp_sum_down(o_tot*o_tot);
    if(lane==0 && warp<4) redo[warp]=so;
  }
  __syncthreads();
  if(grp==0){
    float sumo=redo[0]+redo[1]+redo[2]+redo[3];
    float rstd=rsqrtf(sumo/128.0f+eps);
    float wv=b2f(norm_w[i]);
    out[h*128+i]=(o_tot*rstd)*wv*sigmoidf(z[h*128+i]);
  }
}

// exp135 fused batched GDN rollback across all GDN layers in two launches.
__global__ void __launch_bounds__(256) gdn_conv_rollback_kernel(
        const uint64_t* __restrict__ xp, const uint64_t* __restrict__ wp,
        const uint64_t* __restrict__ sinp, const uint64_t* __restrict__ soutp,
        const uint64_t* __restrict__ outp, int C, int c){
  int layer=blockIdx.y;
  int ch=blockIdx.x*256+threadIdx.x;
  if(ch>=C) return;
  const float* xall=(const float*)xp[layer];
  const uint16_t* w=(const uint16_t*)wp[layer];
  const float* state_in=(const float*)sinp[layer];
  float* state_out=(float*)soutp[layer];
  float* outall=(float*)outp[layer];
  const uint16_t* wc=w+(size_t)ch*4;
  float s0=state_in[0*C+ch], s1=state_in[1*C+ch], s2=state_in[2*C+ch];
  float w0=b2f(wc[0]), w1=b2f(wc[1]), w2=b2f(wc[2]), w3=b2f(wc[3]);
  for(int t=0;t<c;t++){
    float x=xall[(size_t)t*C+ch];
    float acc=w0*s0 + w1*s1 + w2*s2 + w3*x;
    outall[(size_t)t*C+ch]=siluf(acc);
    s0=s1; s1=s2; s2=x;
  }
  state_out[0*C+ch]=s0; state_out[1*C+ch]=s1; state_out[2*C+ch]=s2;
}

__global__ void __launch_bounds__(256) gdn_recurrent_rollback_kernel(
        const uint64_t* __restrict__ qkvp, const uint64_t* __restrict__ bap,
        const uint64_t* __restrict__ alogp, const uint64_t* __restrict__ dtbp,
        const uint64_t* __restrict__ sinp, const uint64_t* __restrict__ soutp,
        int c, float eps){
  int h=blockIdx.x, layer=blockIdx.y, tid=threadIdx.x;
  int i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  const float* qkv_all=(const float*)qkvp[layer];
  const float* ba_all=(const float*)bap[layer];
  const uint16_t* A_log=(const uint16_t*)alogp[layer];
  const uint16_t* dt_bias=(const uint16_t*)dtbp[layer];
  const float* Sin=(const float*)sinp[layer]+(size_t)h*128*128;
  float* Sout=(float*)soutp[layer]+(size_t)h*128*128;
  __shared__ float redq[8], redk[8], sqs[128], sks[128], skv[256];
  int k0=grp*64, k1=k0+64;
  float Alog=b2f(A_log[h]); float dtb=b2f(dt_bias[h]);
  for(int t=0;t<c;t++){
    const float* qkv=qkv_all+(size_t)t*8192;
    const float* ba=ba_all+(size_t)t*64;
    const float* Sread=(t==0)?Sin:Sout;
    float qraw=0.f, kraw=0.f;
    if(grp==0){ qraw=qkv[kh*128+i]; kraw=qkv[2048+kh*128+i]; }
    float sq=warp_sum_down(qraw*qraw);
    float sk=warp_sum_down(kraw*kraw);
    if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
    __syncthreads();
    if(grp==0){
      float sumq=redq[0]+redq[1]+redq[2]+redq[3];
      float sumk=redk[0]+redk[1]+redk[2]+redk[3];
      sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
      sks[i]=kraw*rsqrtf(sumk+eps);
    }
    float vval=qkv[4096+h*128+i];
    float beta=sigmoidf(ba[h]);
    float g=-expf(Alog)*softplusf(ba[32+h]+dtb);
    float decay=expf(g);
    __syncthreads();
    float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
    for(int kk=k0;kk<k1;kk+=4){
      kv0+=Sread[(size_t)(kk+0)*128+i]*sks[kk+0];
      kv1+=Sread[(size_t)(kk+1)*128+i]*sks[kk+1];
      kv2+=Sread[(size_t)(kk+2)*128+i]*sks[kk+2];
      kv3+=Sread[(size_t)(kk+3)*128+i]*sks[kk+3];
    }
    float kv=(kv0+kv1)+(kv2+kv3);
    skv[tid]=kv;
    __syncthreads();
    float kv_tot=skv[i]+skv[128+i];
    float delta=(vval-kv_tot*decay)*beta;
    for(int kk=k0;kk<k1;kk+=4){
      float ns0=Sread[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
      float ns1=Sread[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
      float ns2=Sread[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
      float ns3=Sread[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
      Sout[(size_t)(kk+0)*128+i]=ns0; Sout[(size_t)(kk+1)*128+i]=ns1;
      Sout[(size_t)(kk+2)*128+i]=ns2; Sout[(size_t)(kk+3)*128+i]=ns3;
    }
    __syncthreads();
  }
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
  uint32_t m0,m1;
  if constexpr(LOGN==7){
    m0=(h>>24)&0x7Fu; m1=(h>>16)&0x7Fu;
  } else {
    // LOGN=10: magnitude10 = top7 bits of h (sign bit31 excluded) <<3 | bits15:13 (coord0)
    // or bits15:13 <<3 | bits12:10 (coord1); sign bits are h bit31 and bit23.
    m0=((h>>21)&0x3F8u)|((h>>13)&7u);
    m1=((h>>13)&0x3F8u)|((h>>10)&7u);
  }
  uint32_t v0=__float_as_uint(mag[m0]) ^ (h & 0x80000000u);
  uint32_t v1=__float_as_uint(mag[m1]) ^ ((h<<8) & 0x80000000u);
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
  if constexpr(BP==32){
    return w[c];
  } else if constexpr(K==5){
    constexpr uint32_t M=(1u<<20)-1u;
    if(c==0) return w[0]&M;
    if(c==1) return ((w[0]>>20)|(w[1]<<12))&M;
    if(c==2) return (w[1]>>8)&M;
    if(c==3) return ((w[1]>>28)|(w[2]<<4))&M;
    if(c==4) return ((w[2]>>16)|(w[3]<<16))&M;
    if(c==5) return (w[3]>>4)&M;
    if(c==6) return ((w[3]>>24)|(w[4]<<8))&M;
    return (w[4]>>12)&M;
  } else if constexpr(K==6){
    constexpr uint32_t M=(1u<<24)-1u;
    if(c==0) return w[0]&M;
    if(c==1) return ((w[0]>>24)|(w[1]<<8))&M;
    if(c==2) return ((w[1]>>16)|(w[2]<<16))&M;
    if(c==3) return (w[2]>>8)&M;
    if(c==4) return w[3]&M;
    if(c==5) return ((w[3]>>24)|(w[4]<<8))&M;
    if(c==6) return ((w[4]>>16)|(w[5]<<16))&M;
    return (w[5]>>8)&M;
  } else {
    constexpr uint32_t MASKBP=(1u<<BP)-1u;
    int bit=c*BP; int wi=bit>>5; int off=bit&31;
    uint32_t val=w[wi]>>off;
    if(off && wi+1<K) val |= w[wi+1]<<(32-off);
    return val & MASKBP;
  }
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
template<int K,int L,int LOGN,int W,int SPLITK,int TBMODE=0>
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
      float xe=xrot[cg*8+c]*svec[cg*8+c];
      if constexpr(K==8 && L==8){
        uint32_t segv=w[c], prev=pw[c];
        uint32_t Wd0=((segv&0xFFu)<<8)|(prev>>24);
        uint32_t Wd1=segv&0xFFFFu;
        uint32_t Wd2=(segv>>8)&0xFFFFu;
        uint32_t Wd3=(segv>>16)&0xFFFFu;
        float e0,e1;
        emit_pair<LOGN>(Wd0,lut_mag,e0,e1); acc[0]+=e0*xe; acc[1]+=e1*xe;
        emit_pair<LOGN>(Wd1,lut_mag,e0,e1); acc[2]+=e0*xe; acc[3]+=e1*xe;
        emit_pair<LOGN>(Wd2,lut_mag,e0,e1); acc[4]+=e0*xe; acc[5]+=e1*xe;
        emit_pair<LOGN>(Wd3,lut_mag,e0,e1); acc[6]+=e0*xe; acc[7]+=e1*xe;
      } else {
        uint32_t segv=extract_col_seg<K>(w,c);
        uint32_t prev=extract_col_seg<K>(pw,c);
        uint64_t bits64=0; uint32_t bits32=0;
        if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
        else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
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

template<int K,int L,int LOGN,int W,int SPLITK,int TBMODE=0>
__global__ void __launch_bounds__(W*32) dense_col256_kernel(const uint32_t* __restrict__ packed,
        const float* __restrict__ su, const float* __restrict__ xrot, const float* __restrict__ svec,
        const float* __restrict__ dout, float* __restrict__ y, int M, int N,
        const float* __restrict__ lut_mag, int tb_mode){
  __shared__ float s_acc[W][32][8];
  dense_col256_body<K,L,LOGN,W,SPLITK,TBMODE>(packed,su,xrot,svec,dout,y,M,N,blockIdx.x,blockIdx.y,lut_mag,s_acc,tb_mode);
}

template<int K,int L,int LOGN,int W,int SPLITK,int TBMODE=0>
__global__ void __launch_bounds__(W*32) dense_col256_multi2_kernel(
        const uint32_t* __restrict__ pk0, const float* __restrict__ su0, const float* __restrict__ sv0,
        const float* __restrict__ d0, float* __restrict__ y0, int M0,
        const uint32_t* __restrict__ pk1, const float* __restrict__ su1, const float* __restrict__ sv1,
        const float* __restrict__ d1, float* __restrict__ y1, int M1,
        const float* __restrict__ xrot, int N, const float* __restrict__ lut_mag, int tb_mode){
  __shared__ float s_acc[W][32][8];
  int nt0=M0/256;
  bool first=blockIdx.x<nt0;
  const uint32_t* pk=first?pk0:pk1;
  const float* su=first?su0:su1; const float* sv=first?sv0:sv1;
  const float* d=first?d0:d1; float* y=first?y0:y1;
  int M=first?M0:M1; int tr=first?blockIdx.x:(blockIdx.x-nt0);
  dense_col256_body<K,L,LOGN,W,SPLITK,TBMODE>(pk,su,xrot,sv,d,y,M,N,tr,blockIdx.y,lut_mag,s_acc,tb_mode);
}
template<int K,int L,int LOGN,int W,int SPLITK,int TBMODE=0>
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
  int b=blockIdx.x;
  const uint32_t* pk; const float *su,*sv,*d; float* y; int M,tr;
  if(b<nt0){ pk=pk0; su=su0; sv=sv0; d=d0; y=y0; M=M0; tr=b; }
  else if(b<nt0+nt1){ pk=pk1; su=su1; sv=sv1; d=d1; y=y1; M=M1; tr=b-nt0; }
  else { pk=pk2; su=su2; sv=sv2; d=d2; y=y2; M=M2; tr=b-nt0-nt1; }
  dense_col256_body<K,L,LOGN,W,SPLITK,TBMODE>(pk,su,xrot,sv,d,y,M,N,tr,blockIdx.y,lut_mag,s_acc,tb_mode);
}

template<int SPLITK, int TBMODE=0>
__global__ void __launch_bounds__(256) dense_multi2_shared_router_kernel(
        const uint32_t* __restrict__ pk0, const float* __restrict__ su0, const float* __restrict__ sv0,
        const float* __restrict__ d0, float* __restrict__ part0,
        const uint32_t* __restrict__ pk1, const float* __restrict__ su1, const float* __restrict__ sv1,
        const float* __restrict__ d1, float* __restrict__ part1,
        const float* __restrict__ xrot, const float* __restrict__ lut_mag, int N,
        const float* __restrict__ mixed, const uint16_t* __restrict__ router_w,
        float* __restrict__ router_out, int tb_mode){
  __shared__ float s_acc[8][32][8];
  int tid=threadIdx.x;
  if(blockIdx.z==1){
    int rblock=blockIdx.x+4*blockIdx.y;
    int nwarp=4*SPLITK*8;
    int warp=tid>>5, lane=tid&31;
    for(int row=rblock*8+warp; row<257; row+=nwarp){
      const uint16_t* wr=router_w+(size_t)row*2048;
      float a0=0.f,a1=0.f,a2=0.f,a3=0.f,a4=0.f,a5=0.f,a6=0.f,a7=0.f;
      for(int j=lane*8;j<2048;j+=256){
        uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
        uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
        a0=fmaf(mixed[j+0],b2f((uint16_t)(u0&0xFFFFu)),a0);
        a1=fmaf(mixed[j+1],b2f((uint16_t)(u0>>16)),a1);
        a2=fmaf(mixed[j+2],b2f((uint16_t)(u1&0xFFFFu)),a2);
        a3=fmaf(mixed[j+3],b2f((uint16_t)(u1>>16)),a3);
        a4=fmaf(mixed[j+4],b2f((uint16_t)(u2&0xFFFFu)),a4);
        a5=fmaf(mixed[j+5],b2f((uint16_t)(u2>>16)),a5);
        a6=fmaf(mixed[j+6],b2f((uint16_t)(u3&0xFFFFu)),a6);
        a7=fmaf(mixed[j+7],b2f((uint16_t)(u3>>16)),a7);
      }
      float acc=((a0+a1)+(a2+a3))+((a4+a5)+(a6+a7));
      acc=warp_sum_down(acc);
      if(lane==0) router_out[row]=acc;
    }
    return;
  }
  bool first=blockIdx.x<2;
  const uint32_t* pk=first?pk0:pk1;
  const float* su=first?su0:su1; const float* sv=first?sv0:sv1;
  const float* d=first?d0:d1; float* part=first?part0:part1;
  int tr=first?blockIdx.x:(blockIdx.x-2);
  dense_col256_body<8,8,10,8,SPLITK,TBMODE>(pk,su,xrot,sv,d,part,512,N,tr,blockIdx.y,lut_mag,s_acc,tb_mode);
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
    #pragma unroll 2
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
    #pragma unroll 2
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
// exp126: fused GDN qkv/z epilogue + qkv conv1d + BA projection in one 96x256 launch.
// Blocks 0..63: tid<128 do qkv Had128 epilogue row -> y_qkv (and channel conv update);
//              tid>=128 compute BA row b (64 rows total).
// Blocks 64..95: tid<128 do z Had128 epilogue row -> y_z.
__global__ void __launch_bounds__(256) gdn_epi2_convba_kernel(
        const float* __restrict__ pqkv, const float* __restrict__ suqkv,
        const float* __restrict__ dqkv, float* __restrict__ yqkv, int skq,
        const float* __restrict__ pz, const float* __restrict__ suz,
        const float* __restrict__ dz, float* __restrict__ yz, int skz,
        const uint16_t* __restrict__ conv_w, float* __restrict__ conv_state,
        float* __restrict__ conv_out, const float* __restrict__ mixed,
        const uint16_t* __restrict__ ba_w, float* __restrict__ ba_out){
  __shared__ float sh[4][32];
  __shared__ float ba_red[8];
  int b=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  bool isq=(b<64);
  int row=0;
  float v=0.f;
  if(tid<128){
    if(isq){
      row=b*128+tid;
      v=epi_partial(pqkv,suqkv,row,8192,skq);
    } else {
      row=(b-64)*128+tid;
      v=epi_partial(pz,suz,row,4096,skz);
    }
    #pragma unroll
    for(int st=0;st<5;st++){
      int m=1<<st; float other=__shfl_xor(v,m);
      v=((tid&m)?(other-v):(v+other));
    }
  } else if(isq){
    int lt=tid-128;
    int j=lt*16;
    const uint16_t* wr=ba_w+(size_t)b*2048+j;
    uint4 w0=*reinterpret_cast<const uint4*>(wr);
    uint4 w1=*reinterpret_cast<const uint4*>(wr+8);
    uint32_t u[8]={w0.x,w0.y,w0.z,w0.w,w1.x,w1.y,w1.z,w1.w};
    float acc=0.f;
    #pragma unroll
    for(int q=0;q<8;q++){
      acc=fmaf(mixed[j+2*q+0],b2f((uint16_t)(u[q]&0xFFFFu)),acc);
      acc=fmaf(mixed[j+2*q+1],b2f((uint16_t)(u[q]>>16)),acc);
    }
    acc=warp_sum_down(acc);
    if(lane==0) ba_red[warp]=acc;
  }
  if(tid<128) sh[warp][lane]=v;
  __syncthreads();
  if(tid<128){ float oth=sh[warp^1][lane]; float u=v; v=((warp&1)?(oth-u):(u+oth)); }
  if(isq && tid==128){
    ba_out[b]=ba_red[4]+ba_red[5]+ba_red[6]+ba_red[7];
  }
  __syncthreads();
  if(tid<128) sh[warp][lane]=v;
  __syncthreads();
  if(tid<128){
    float oth2=sh[warp^2][lane];
    v=((warp&2)?(oth2-v):(v+oth2));
    float val=v*0.08838834764831845f*(isq? dqkv[row] : dz[row]);
    if(isq){
      yqkv[row]=val;
      const uint16_t* wc=conv_w+(size_t)row*4;
      float s0=conv_state[row], s1=conv_state[8192+row], s2=conv_state[16384+row];
      float acc=b2f(wc[0])*s0 + b2f(wc[1])*s1 + b2f(wc[2])*s2 + b2f(wc[3])*val;
      conv_out[row]=siluf(acc);
      conv_state[row]=s1; conv_state[8192+row]=s2; conv_state[16384+row]=val;
    } else {
      yz[row]=val;
    }
  }
}

// exp126: fused shared-expert gate/up epilogue (Had128+su+dout) + SiLU*up + Had512 Pre-WHT.
// One 512-thread block handles all 512 rows of both projections and writes xrot_act directly.
__global__ void __launch_bounds__(512) mlp_shared_epi_act_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0,
        const float* __restrict__ p1, const float* __restrict__ s1,
        const float* __restrict__ dout512, const float* __restrict__ din512,
        float* __restrict__ xrot, int sk0, int sk1){
  __shared__ float sw[512];
  __shared__ float sw2[512];
  __shared__ float shg[16][32];
  __shared__ float shu[16][32];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  float gv=epi_partial(p0,s0,tid,512,sk0);
  float uv=epi_partial(p1,s1,tid,512,sk1);
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float og=__shfl_xor(gv,m), ou=__shfl_xor(uv,m);
    gv=((tid&m)?(og-gv):(gv+og));
    uv=((tid&m)?(ou-uv):(uv+ou));
  }
  shg[warp][lane]=gv; shu[warp][lane]=uv; __syncthreads();
  { float og=shg[warp^1][lane], ou=shu[warp^1][lane]; float ug=gv, uu=uv;
    gv=((warp&1)?(og-ug):(ug+og));
    uv=((warp&1)?(ou-uu):(uu+ou)); }
  __syncthreads();
  shg[warp][lane]=gv; shu[warp][lane]=uv; __syncthreads();
  { float og=shg[warp^2][lane], ou=shu[warp^2][lane];
    gv=((warp&2)?(og-gv):(gv+og));
    uv=((warp&2)?(ou-uv):(uv+ou)); }
  float sc=0.08838834764831845f;
  gv*=sc*dout512[tid];
  uv*=sc*dout512[tid];
  float av=siluf(gv)*uv*din512[tid];
  fwht512_1x512(av,sw,sw2,tid);
  xrot[tid]=av*rsqrtf(512.0f);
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
  else if(r==3) moe_gateup_frac_body<5,6,10,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc);
  else if(r==4) moe_gateup_body<8,8,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc,tb_mode);
  else if(r==5) moe_gateup_body<7,8,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc,tb_mode);
  else moe_gateup_frac_body<4,5,10,10,16>(packed,off,su,sv,dout,xrot,top8_ids,y_gu,lut10,s_acc);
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
  else if(r==3) moe_down_frac_body<5,6,10,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr);
  else if(r==4) moe_down_body<8,8,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr,tb_mode);
  else if(r==5) moe_down_body<7,8,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr,tb_mode);
  else moe_down_frac_body<4,5,10,10,16>(packed,off,su,sv,dout,y_gu,din512,top8_ids,top8_weights,y_part,lut10,s_acc,s_xr);
}

// ---------------- exp126 optimized MoE (split-N gateup + fused topk + epi/prep + fast down) ----------------
DEV void router_topk_warp_dev(const float* __restrict__ logits, float* topv, int* topi,
        int32_t* out_ids, float* out_wts, int lane){
  float v0=logits[lane+0], v1=logits[lane+32], v2=logits[lane+64], v3=logits[lane+96];
  float v4=logits[lane+128], v5=logits[lane+160], v6=logits[lane+192], v7=logits[lane+224];
  float lm=fmaxf(fmaxf(fmaxf(v0,v1),fmaxf(v2,v3)),fmaxf(fmaxf(v4,v5),fmaxf(v6,v7)));
  float m=warp_all_max(lm);
  float e0=__expf(v0-m), e1=__expf(v1-m), e2=__expf(v2-m), e3=__expf(v3-m);
  float e4=__expf(v4-m), e5=__expf(v5-m), e6=__expf(v6-m), e7=__expf(v7-m);
  float s=warp_all_sum((e0+e1)+(e2+e3)+(e4+e5)+(e6+e7));
  float inv=1.0f/s;
  float p0=e0*inv,p1=e1*inv,p2=e2*inv,p3=e3*inv,p4=e4*inv,p5=e5*inv,p6=e6*inv,p7=e7*inv;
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
    for(int k=0;k<8;k++){ out_ids[k]=topi[k]; out_wts[k]=topv[k]/sumtop; }
  }
}

template<int K,int L,int LOGN,int W,int S,int TBMODE=0>
DEV void moe_gateup_split_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ sv, const float* __restrict__ xrot,
        int e, int tr, int seg, const float* __restrict__ lut,
        float (*s_acc)[32][8], float* __restrict__ part, int ae, int tb_mode){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1<<(L+K))-1u;
  constexpr int NCG=256;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* svb=sv+(size_t)e*2048;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=seg*W+warp;cg<NCG;cg+=W*S){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    if constexpr(K==4 && LOGN==7){
      uint4 wv=*reinterpret_cast<const uint4*>(p);
      uint4 pv4=make_uint4(0u,0u,0u,0u);
      if(tb_mode==2){
        pv4.x=q4_ds_prev(wv.x,lane); pv4.y=q4_ds_prev(wv.y,lane);
        pv4.z=q4_ds_prev(wv.z,lane); pv4.w=q4_ds_prev(wv.w,lane);
      } else if(lane>0) pv4=*reinterpret_cast<const uint4*>(p-4);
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
  if(warp==0){
    int row0=tr*256+lane*8;
    float* dst=part+((size_t)(seg*8+ae)*1024)+row0;
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      dst[i]=ss;
    }
  }
}

template<int K0,int K1,int L,int LOGN,int W,int S>
DEV void moe_gateup_split_frac_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ sv, const float* __restrict__ xrot,
        int e, int tr, int seg, const float* __restrict__ lut,
        float (*s_acc)[32][8], float* __restrict__ part, int ae){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=256;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  const uint16_t* base=(const uint16_t*)(packed+(size_t)off[e]);
  const uint16_t* prow=base+(size_t)tr*NCG*32*NW16;
  const float* svb=sv+(size_t)e*2048;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=seg*W+warp; cg<NCG; cg+=W*S){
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
  if(warp==0){
    int row0=tr*256+lane*8;
    float* dst=part+((size_t)(seg*8+ae)*1024)+row0;
    #pragma unroll
    for(int i=0;i<8;i++){
      float ss=0.f;
      #pragma unroll
      for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][i];
      dst[i]=ss;
    }
  }
}

template<int TBMODE=0>
__global__ void __launch_bounds__(512) moe_gateup_split_mixed_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ sv, const float* __restrict__ xrot,
        const float* __restrict__ router_logits, int32_t* __restrict__ out_ids,
        float* __restrict__ out_wts, const int8_t* __restrict__ rate_of,
        float* __restrict__ part, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  __shared__ int32_t s_ids[8];
  __shared__ float s_wts[8], s_topv[8];
  __shared__ int s_topi[8];
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  if(warp==0) router_topk_warp_dev(router_logits, s_topv, s_topi, s_ids, s_wts, lane);
  __syncthreads();
  int ae=blockIdx.y;
  int tr=blockIdx.x>>1, seg=blockIdx.x&1;
  if(blockIdx.x==0 && blockIdx.y==0 && tid<8){ out_ids[tid]=s_ids[tid]; out_wts[tid]=s_wts[tid]; }
  int e=s_ids[ae];
  int r=rate_of[e];
  if(r==0) moe_gateup_split_body<4,10,7,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut7,s_acc,part,ae,tb_mode);
  else if(r==1) moe_gateup_split_body<5,9,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==2) moe_gateup_split_body<6,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==3) moe_gateup_split_frac_body<5,6,10,10,16,2>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae);
  else if(r==4) moe_gateup_split_body<8,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==5) moe_gateup_split_body<7,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else moe_gateup_split_frac_body<4,5,10,10,16,2>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae);
}

// exp126: fuse shared-MLP epilogue+Had512 (1 block) with split-N MoE gateup (64 blocks) in one 65-block launch.
template<int TBMODE=0>
__global__ void __launch_bounds__(512) mlp_moe_gateup_split_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0,
        const float* __restrict__ p1, const float* __restrict__ s1,
        const float* __restrict__ dout512, const float* __restrict__ din512,
        float* __restrict__ xrot_act, int sk0, int sk1,
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ sv, const float* __restrict__ xrot,
        const float* __restrict__ router_logits, int32_t* __restrict__ out_ids,
        float* __restrict__ out_wts, const int8_t* __restrict__ rate_of,
        float* __restrict__ part, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  __shared__ int32_t s_ids[8];
  __shared__ float s_wts[8], s_topv[8];
  __shared__ int s_topi[8];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  if(blockIdx.x==64){
    float* sw=&s_acc[0][0][0]; float* sw2=sw+512;
    float* shg=sw+1024; float* shu=sw+1536;
    float gv=epi_partial(p0,s0,tid,512,sk0);
    float uv=epi_partial(p1,s1,tid,512,sk1);
    #pragma unroll
    for(int st=0;st<5;st++){
      int m=1<<st;
      float og=__shfl_xor(gv,m), ou=__shfl_xor(uv,m);
      gv=((tid&m)?(og-gv):(gv+og));
      uv=((tid&m)?(ou-uv):(uv+ou));
    }
    int widx=warp*32+lane;
    shg[widx]=gv; shu[widx]=uv; __syncthreads();
    { float og=shg[(warp^1)*32+lane], ou=shu[(warp^1)*32+lane]; float ug=gv, uu=uv;
      gv=((warp&1)?(og-ug):(ug+og));
      uv=((warp&1)?(ou-uu):(uu+ou)); }
    __syncthreads();
    shg[widx]=gv; shu[widx]=uv; __syncthreads();
    { float og=shg[(warp^2)*32+lane], ou=shu[(warp^2)*32+lane];
      gv=((warp&2)?(og-gv):(gv+og));
      uv=((warp&2)?(ou-uv):(uv+ou)); }
    float sc=0.08838834764831845f;
    gv*=sc*dout512[tid];
    uv*=sc*dout512[tid];
    float av=siluf(gv)*uv*din512[tid];
    fwht512_1x512(av,sw,sw2,tid);
    xrot_act[tid]=av*rsqrtf(512.0f);
    return;
  }
  if(warp==0) router_topk_warp_dev(router_logits, s_topv, s_topi, s_ids, s_wts, lane);
  __syncthreads();
  int ae=blockIdx.x>>3;
  int bx=blockIdx.x&7;
  int tr=bx>>1, seg=bx&1;
  if(blockIdx.x==0 && tid<8){ out_ids[tid]=s_ids[tid]; out_wts[tid]=s_wts[tid]; }
  int e=s_ids[ae];
  int r=rate_of[e];
  if(r==0) moe_gateup_split_body<4,10,7,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut7,s_acc,part,ae,tb_mode);
  else if(r==1) moe_gateup_split_body<5,9,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==2) moe_gateup_split_body<6,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==3) moe_gateup_split_frac_body<5,6,10,10,16,2>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae);
  else if(r==4) moe_gateup_split_body<8,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==5) moe_gateup_split_body<7,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else moe_gateup_split_frac_body<4,5,10,10,16,2>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae);
}

__global__ void __launch_bounds__(512) moe_gateup_epi_prep_kernel(
        const float* __restrict__ part, const float* __restrict__ gu_su,
        const float* __restrict__ dn_sv, const float* __restrict__ dout1024,
        const float* __restrict__ din512, const int32_t* __restrict__ top8_ids,
        float* __restrict__ y_gu, float* __restrict__ xr_down){
  int ae=blockIdx.x, tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int e=top8_ids[ae];
  if(tid<128){
  int tr=warp;
  int row0=tr*256+lane*8;
  float a[8];
  #pragma unroll
  for(int i=0;i<8;i++){
    float v=part[(size_t)(0*8+ae)*1024+row0+i] + part[(size_t)(1*8+ae)*1024+row0+i];
    a[i]=v*gu_su[(size_t)e*1024+row0+i];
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
  for(int i=0;i<8;i++) y_gu[(size_t)ae*1024+row0+i]=a[i]*sc*dout1024[row0+i];
  }
  __syncthreads();
  __shared__ float sA[512];
  __shared__ float sB[512];
  float g=y_gu[(size_t)ae*1024+tid];
  float u=y_gu[(size_t)ae*1024+512+tid];
  float av=siluf(g)*u*din512[tid];
  fwht512_1x512(av,sA,sB,tid);
  float sc512=rsqrtf(512.0f);
  const float* svb=dn_sv+(size_t)e*512;
  xr_down[(size_t)ae*512+tid]=av*sc512*svb[tid];
}

template<int K,int L,int LOGN,int W,int TBMODE=0>
DEV void moe_down_fast_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_down, const int32_t* __restrict__ top8_ids,
        const float* __restrict__ top8_weights, float* __restrict__ y_part,
        const float* __restrict__ lut, float (*s_acc)[32][8], int tb_mode){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1<<(L+K))-1u;
  constexpr int NCG=64;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* sub=su+(size_t)e*2048;
  const float* xrb=xr_down+(size_t)ae*512;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    if constexpr(K==4 && LOGN==7){
      uint4 wv=*reinterpret_cast<const uint4*>(p);
      uint4 pv4=make_uint4(0u,0u,0u,0u);
      if(tb_mode==2){
        pv4.x=q4_ds_prev(wv.x,lane); pv4.y=q4_ds_prev(wv.y,lane);
        pv4.z=q4_ds_prev(wv.z,lane); pv4.w=q4_ds_prev(wv.w,lane);
      } else if(lane>0) pv4=*reinterpret_cast<const uint4*>(p-4);
      uint32_t words4[4]={wv.x,wv.y,wv.z,wv.w};
      uint32_t pwords4[4]={pv4.x,pv4.y,pv4.z,pv4.w};
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t segA=(words4[c>>1]>>((c&1)*16))&0xFFFFu;
        uint32_t prevA=(pwords4[c>>1]>>((c&1)*16))&0xFFFFu;
        uint32_t bits26=(segA<<L)|(prevA>>(16-L));
        float xe=xrb[cg*8+c];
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
        float xe=xrb[cg*8+c];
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
    float we=top8_weights[ae];
    float* out=y_part+(size_t)ae*2048;
    #pragma unroll
    for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
  }
}

template<int K0,int K1,int L,int LOGN,int W>
DEV void moe_down_fast_frac_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_down, const int32_t* __restrict__ top8_ids,
        const float* __restrict__ top8_weights, float* __restrict__ y_part,
        const float* __restrict__ lut, float (*s_acc)[32][8]){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=64;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, ae=blockIdx.y;
  int e=top8_ids[ae];
  const uint16_t* base=(const uint16_t*)(packed+(size_t)off[e]);
  const uint16_t* prow=base+(size_t)tr*NCG*32*NW16;
  const float* sub=su+(size_t)e*2048;
  const float* xrb=xr_down+(size_t)ae*512;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int cg=warp;cg<NCG;cg+=W){
    const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
    uint64_t b[3], pb[3];
    q4_frac_load<NW16>(p,b); q4_frac_prev(b,pb,lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg=q4_frac_seg(b,c*BP,BP);
      uint32_t pseg=q4_frac_seg(pb,c*BP,BP);
      uint32_t bits=(uint32_t)(((uint64_t)seg<<L)|(pseg>>(BP-L)));
      float xe=xrb[cg*8+c];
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

template<int TBMODE=0>
__global__ void __launch_bounds__(512) moe_down_fast_mixed_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_down, const int32_t* __restrict__ top8_ids,
        const float* __restrict__ top8_weights, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_part, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  int ae=blockIdx.y;
  int e=top8_ids[ae];
  int r=rate_of[e];
  if(r==0) moe_down_fast_body<4,10,7,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut7,s_acc,tb_mode);
  else if(r==1) moe_down_fast_body<5,9,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else if(r==2) moe_down_fast_body<6,8,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else if(r==3) moe_down_fast_frac_body<5,6,10,10,16>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc);
  else if(r==4) moe_down_fast_body<8,8,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else if(r==5) moe_down_fast_body<7,8,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else moe_down_fast_frac_body<4,5,10,10,16>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc);
}

// ---------------- exp143 offload MoE kernels (external router ids/weights) ----------------
template<int TBMODE=0>
__global__ void __launch_bounds__(512) moe_gateup_split_off_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ sv, const float* __restrict__ xrot,
        const int32_t* __restrict__ ids, const int8_t* __restrict__ rate_of,
        float* __restrict__ part, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  int ae=blockIdx.y;
  int tr=blockIdx.x>>1, seg=blockIdx.x&1;
  int e=ids[ae];
  int r=rate_of[e];
  if(r==0) moe_gateup_split_body<4,10,7,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut7,s_acc,part,ae,tb_mode);
  else if(r==1) moe_gateup_split_body<5,9,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==2) moe_gateup_split_body<6,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==3) moe_gateup_split_frac_body<5,6,10,10,16,2>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae);
  else if(r==4) moe_gateup_split_body<8,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else if(r==5) moe_gateup_split_body<7,8,10,16,2,TBMODE>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae,tb_mode);
  else moe_gateup_split_frac_body<4,5,10,10,16,2>(packed,off,sv,xrot,e,tr,seg,lut10,s_acc,part,ae);
}

template<int TBMODE=0>
__global__ void __launch_bounds__(512) moe_down_fast_off_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_down, const int32_t* __restrict__ top8_ids,
        const float* __restrict__ top8_weights, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_part, const float* __restrict__ lut7,
        const float* __restrict__ lut10, int tb_mode){
  __shared__ float s_acc[16][32][8];
  int ae=blockIdx.y;
  int e=top8_ids[ae];
  int r=rate_of[e];
  if(r==0) moe_down_fast_body<4,10,7,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut7,s_acc,tb_mode);
  else if(r==1) moe_down_fast_body<5,9,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else if(r==2) moe_down_fast_body<6,8,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else if(r==3) moe_down_fast_frac_body<5,6,10,10,16>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc);
  else if(r==4) moe_down_fast_body<8,8,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else if(r==5) moe_down_fast_body<7,8,10,16,TBMODE>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc,tb_mode);
  else moe_down_fast_frac_body<4,5,10,10,16>(packed,off,su,dout,xr_down,top8_ids,top8_weights,y_part,lut10,s_acc);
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
  // exp132 long-context optimization: one warp per group with coalesced float4 loads.
  // (The original thread-per-group kernel read 128-float rows with stride-512B across
  // lanes, wasting ~8x memory bandwidth at 256K G=65,536.)
  int tid=threadIdx.x;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  if(G<=512) return;
  if(G>max_groups) G=max_groups;
  int warp=tid>>5, lane=tid&31;
  const float4* q0=(const float4*)(qidx+0*128);
  const float4* q1=(const float4*)(qidx+1*128);
  const float4* q2=(const float4*)(qidx+2*128);
  const float4* q3=(const float4*)(qidx+3*128);
  float4 a0=q0[lane], a1=q1[lane], a2=q2[lane], a3=q3[lane];
  int stride=gridDim.x*8;
  for(int g=blockIdx.x*8+warp; g<G; g+=stride){
    const float4* kp=(const float4*)(group_keys+(size_t)g*128+lane*4);
    float4 k=*kp;
    float d0=a0.x*k.x+a0.y*k.y+a0.z*k.z+a0.w*k.w;
    float d1=a1.x*k.x+a1.y*k.y+a1.z*k.z+a1.w*k.w;
    float d2=a2.x*k.x+a2.y*k.y+a2.z*k.z+a2.w*k.w;
    float d3=a3.x*k.x+a3.y*k.y+a3.z*k.z+a3.w*k.w;
    d0=warp_all_sum(d0); d1=warp_all_sum(d1); d2=warp_all_sum(d2); d3=warp_all_sum(d3);
    if(lane==0){
      float sc=(d0>0.f?d0:0.f)+(d1>0.f?d1:0.f)+(d2>0.f?d2:0.f)+(d3>0.f?d3:0.f);
      scores[g]=sc*0.08838834764831845f;
    }
  }
}

__global__ void __launch_bounds__(1024) qsa_select_sort_kernel(const float* __restrict__ scores_in,
        const int32_t* __restrict__ pos_in, int32_t* __restrict__ sel_out, int max_groups, int qstride){
  int tid=threadIdx.x;
  const int NT=1024;
  int q=blockIdx.x;
  const float* scores=scores_in+(size_t)q*(size_t)qstride;
  const int32_t* pos_buf=pos_in+q;
  int32_t* sel_idx=sel_out+(size_t)q*2051;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  if(G<=512) return;
  if(G>max_groups) G=max_groups;
  // exp131/132 long-context: global scores + 1024-thread warp-private radix select.
  __shared__ uint32_t wh[32][256];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_gt[32];
  __shared__ uint32_t warp_eq[32];
  __shared__ uint32_t s_total_gt;
  __shared__ int s_bin;
  __shared__ uint32_t s_above;
  int mywarp=tid>>5, lane=tid&31;
  uint32_t prefix=0u, krem=512u;
  for(int pass=0;pass<4;pass++){
    int shift=24-pass*8;
    for(int i=tid;i<32*256;i+=NT){ ((uint32_t*)wh)[i]=0u; }
    __syncthreads();
    uint32_t match_hi=(pass==0)?0u:(0xFFFFFFFFu << (shift+8));
    for(int i=tid;i<G;i+=NT){
      uint32_t u=__float_as_uint(scores[i]);
      uint32_t key=(u & 0x80000000u) ? ~u : (u | 0x80000000u);
      if(pass==0 || (key & match_hi)==prefix){
        atomicAdd(&wh[mywarp][(key>>shift)&255u],1u);
      }
    }
    __syncthreads();
    if(tid<256){
      uint32_t s0=0u;
      #pragma unroll
      for(int w=0;w<32;w++) s0+=wh[w][tid];
      hist[tid]=s0;
    }
    __syncthreads();
    if(tid<32){
      int ln=tid;
      uint32_t loc=0u;
      #pragma unroll
      for(int j=0;j<8;j++){ loc += hist[255-(ln*8+j)]; }
      uint32_t scan=loc;
      #pragma unroll
      for(int off=1;off<32;off<<=1){
        uint32_t v=__shfl_up(scan,off);
        if(ln>=off) scan+=v;
      }
      uint32_t prev=scan-loc;
      if(prev<krem && prev+loc>=krem){
        uint32_t cum=prev;
        for(int j=0;j<8;j++){
          int bin=255-(ln*8+j);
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
  int chunk=(G+NT-1)/NT;
  int lo=tid*chunk;
  int hi=lo+chunk; if(hi>G) hi=G;
  uint32_t ngt=0u, neq=0u;
  for(int i=lo;i<hi;i++){
    uint32_t u=__float_as_uint(scores[i]);
    uint32_t key=(u & 0x80000000u) ? ~u : (u | 0x80000000u);
    if(key>cutoff) ngt++;
    else if(key==cutoff) neq++;
  }
  uint32_t wg=ngt, we=neq;
  #pragma unroll
  for(int off=1;off<32;off<<=1){
    uint32_t vg=__shfl_up(wg,off);
    uint32_t ve=__shfl_up(we,off);
    if((tid&31)>=off){ wg+=vg; we+=ve; }
  }
  if(lane==31){ warp_gt[mywarp]=wg; warp_eq[mywarp]=we; }
  __syncthreads();
  if(tid<32){
    uint32_t sg=warp_gt[tid], se=warp_eq[tid];
    #pragma unroll
    for(int off=1;off<32;off<<=1){
      uint32_t vv=__shfl_up(sg,off);
      uint32_t vve=__shfl_up(se,off);
      if(tid>=off){ sg+=vv; se+=vve; }
    }
    warp_gt[tid]=sg; warp_eq[tid]=se;
  }
  __syncthreads();
  uint32_t base_g=(tid>=32)?warp_gt[(tid>>5)-1]:0u;
  uint32_t base_e=(tid>=32)?warp_eq[(tid>>5)-1]:0u;
  uint32_t gt_before=base_g + wg - ngt;
  uint32_t eq_before=base_e + we - neq;
  if(tid==NT-1) s_total_gt=gt_before+ngt;
  __syncthreads();
  uint32_t need=512u-s_total_gt;
  uint32_t out_pos=gt_before + (eq_before<need?eq_before:need);
  uint32_t eq_local=0u;
  for(int i=lo;i<hi;i++){
    uint32_t u=__float_as_uint(scores[i]);
    uint32_t key=(u & 0x80000000u) ? ~u : (u | 0x80000000u);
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

template<int M>
__global__ void __launch_bounds__(256) qsa_scores_m_kernel(const float* __restrict__ qidx,
        const float* __restrict__ group_keys, const int32_t* __restrict__ pos_buf,
        float* __restrict__ scores, int max_groups){
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int Gt[M]; int Gmax=0;
  #pragma unroll
  for(int t=0;t<M;t++){ Gt[t]=(pos_buf[t]+1)>>2; if(Gt[t]>Gmax) Gmax=Gt[t]; }
  if(Gmax<=512) return;
  if(Gmax>max_groups) Gmax=max_groups;
  for(int t=0;t<M;t++){ if(Gt[t]>max_groups) Gt[t]=max_groups; }
  float4 q[M][4];
  #pragma unroll
  for(int t=0;t<M;t++){
    const float4* qb=(const float4*)(qidx+t*512);
    #pragma unroll
    for(int h=0;h<4;h++) q[t][h]=qb[h*32+lane];
  }
  int stride=gridDim.x*8;
  for(int g=blockIdx.x*8+warp; g<Gmax; g+=stride){
    const float4* kp=(const float4*)(group_keys+(size_t)g*128+lane*4);
    float4 k=*kp;
    #pragma unroll
    for(int t=0;t<M;t++){
      if(g<Gt[t]){
        float d0=q[t][0].x*k.x+q[t][0].y*k.y+q[t][0].z*k.z+q[t][0].w*k.w;
        float d1=q[t][1].x*k.x+q[t][1].y*k.y+q[t][1].z*k.z+q[t][1].w*k.w;
        float d2=q[t][2].x*k.x+q[t][2].y*k.y+q[t][2].z*k.z+q[t][2].w*k.w;
        float d3=q[t][3].x*k.x+q[t][3].y*k.y+q[t][3].z*k.z+q[t][3].w*k.w;
        d0=warp_all_sum(d0); d1=warp_all_sum(d1); d2=warp_all_sum(d2); d3=warp_all_sum(d3);
        if(lane==0){
          float sc=(d0>0.f?d0:0.f)+(d1>0.f?d1:0.f)+(d2>0.f?d2:0.f)+(d3>0.f?d3:0.f);
          scores[(size_t)t*max_groups+g]=sc*0.08838834764831845f;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256) qsa_select_fused_kernel(const float* __restrict__ scores,
        const float* __restrict__ qidx, const float* __restrict__ gk,
        const int32_t* __restrict__ pos_buf, int32_t* __restrict__ sel_idx, int max_groups,
        int* __restrict__ bar_count, int* __restrict__ bar_gen){
  int tid=threadIdx.x;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  if(G<=512) return;
  if(G>max_groups) G=max_groups;
  int warp=tid>>5, lane=tid&31;
  float q00=qidx[0*128+lane*4+0], q01=qidx[0*128+lane*4+1], q02=qidx[0*128+lane*4+2], q03=qidx[0*128+lane*4+3];
  float q10=qidx[1*128+lane*4+0], q11=qidx[1*128+lane*4+1], q12=qidx[1*128+lane*4+2], q13=qidx[1*128+lane*4+3];
  float q20=qidx[2*128+lane*4+0], q21=qidx[2*128+lane*4+1], q22=qidx[2*128+lane*4+2], q23=qidx[2*128+lane*4+3];
  float q30=qidx[3*128+lane*4+0], q31=qidx[3*128+lane*4+1], q32=qidx[3*128+lane*4+2], q33=qidx[3*128+lane*4+3];
  int nw=gridDim.x*8;
  for(int g=blockIdx.x*8+warp; g<G; g+=nw){
    const float* kg=gk+(size_t)g*128+lane*4;
    float k0=kg[0],k1=kg[1],k2=kg[2],k3=kg[3];
    float d0=q00*k0+q01*k1+q02*k2+q03*k3;
    float d1=q10*k0+q11*k1+q12*k2+q13*k3;
    float d2=q20*k0+q21*k1+q22*k2+q23*k3;
    float d3=q30*k0+q31*k1+q32*k2+q33*k3;
    d0=warp_all_sum(d0); d1=warp_all_sum(d1); d2=warp_all_sum(d2); d3=warp_all_sum(d3);
    if(lane==0){
      float sc=(d0>0.f?d0:0.f)+(d1>0.f?d1:0.f)+(d2>0.f?d2:0.f)+(d3>0.f?d3:0.f);
      ((float*)scores)[g]=sc*0.08838834764831845f;
    }
  }
  grid_barrier_impl(bar_count,bar_gen,gridDim.x);
  if(blockIdx.x!=0) return;
  // Radix-select top-512 groups without a full sort.  Ties at the cutoff are broken by
  // ascending group index (matching the prior bitonic/torch-topk selected set for relu zeros).
  __shared__ uint32_t keys[8208];
  __shared__ uint32_t hist[256];
  __shared__ uint32_t warp_gt[8];
  __shared__ uint32_t warp_eq[8];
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
  // exp132: 32-bit gt/eq scans (supports G up to 65536 at 256K context without
  // 16-bit packing overflow).
  uint32_t wg=ngt, we=neq;
  #pragma unroll
  for(int off=1;off<32;off<<=1){
    uint32_t vg=__shfl_up(wg,off);
    uint32_t ve=__shfl_up(we,off);
    if((tid&31)>=off){ wg+=vg; we+=ve; }
  }
  if((tid&31)==31){ warp_gt[tid>>5]=wg; warp_eq[tid>>5]=we; }
  __syncthreads();
  if(tid<32){
    uint32_t vg=(tid<8)?warp_gt[tid]:0u;
    uint32_t ve=(tid<8)?warp_eq[tid]:0u;
    uint32_t sg=vg, se=ve;
    #pragma unroll
    for(int off=1;off<32;off<<=1){
      uint32_t vv=__shfl_up(sg,off);
      uint32_t vve=__shfl_up(se,off);
      if(tid>=off){ sg+=vv; se+=vve; }
    }
    if(tid<8){ warp_gt[tid]=sg; warp_eq[tid]=se; }
  }
  __syncthreads();
  uint32_t base_g=(tid>=32)?warp_gt[(tid>>5)-1]:0u;
  uint32_t base_e=(tid>=32)?warp_eq[(tid>>5)-1]:0u;
  uint32_t gt_before=base_g + wg - ngt;
  uint32_t eq_before=base_e + we - neq;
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

__global__ void __launch_bounds__(128) qsa_attn_pass2_kernel(const float* __restrict__ part_acc,
        const float* __restrict__ part_m, const float* __restrict__ part_l,
        float* __restrict__ attn_out){
  int qh=blockIdx.x>>1;
  int dim=(blockIdx.x&1)*128+threadIdx.x;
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
    num += sw[s]*part_acc[g*256+dim];
  }
  attn_out[qh*256+dim]=num;
}

// ---------------- exp126 fused QSA prep/indexer + multi-dtype KV cache ----------------
DEV uint8_t f32_to_e4m3(float x){
  uint32_t u=(uint32_t)__builtin_amdgcn_cvt_pk_fp8_f32(x,x,0u,false);
  return (uint8_t)(u & 0xFFu);
}
DEV float e4m3_to_f32(uint8_t b){
  return __builtin_amdgcn_cvt_f32_fp8((uint32_t)b,0);
}

__global__ void __launch_bounds__(512) qsa_epi3_idx_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0,
        const float* __restrict__ d0, float* __restrict__ y0, int sk0,
        const float* __restrict__ p1, const float* __restrict__ s1,
        const float* __restrict__ d1, float* __restrict__ y1, int sk1,
        const float* __restrict__ p2, const float* __restrict__ s2,
        const float* __restrict__ d2, float* __restrict__ y2, int sk2,
        const float* __restrict__ mixed, const int8_t* __restrict__ idx_q,
        const uint16_t* __restrict__ idx_scales, float* __restrict__ qk_out){
  __shared__ float sh[4][32];
  int b=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int row=0; float v=0.f;
  if(tid<128){
    if(b<64){ row=b*128+tid; v=epi_partial(p0,s0,row,8192,sk0); }
    else if(b<68){ row=(b-64)*128+tid; v=epi_partial(p1,s1,row,512,sk1); }
    else { row=(b-68)*128+tid; v=epi_partial(p2,s2,row,512,sk2); }
    #pragma unroll
    for(int st=0;st<5;st++){
      int m=1<<st; float other=__shfl_xor(v,m);
      v=((tid&m)?(other-v):(v+other));
    }
    sh[warp][lane]=v;
  } else {
    int wl=warp-4;
    int rowi=b*12+wl;
    if(rowi<640){
      const __half* scl=reinterpret_cast<const __half*>(idx_scales);
      float sf=__half2float(scl[rowi]);
      const int8_t* wr=idx_q+(size_t)rowi*2048;
      float acc=0.f;
      for(int j=lane*8;j<2048;j+=256){
        uint2 qv=*reinterpret_cast<const uint2*>(wr+j);
        uint32_t u[2]={qv.x,qv.y};
        #pragma unroll
        for(int t=0;t<2;t++){
          uint32_t pp=u[t];
          acc += mixed[j+4*t+0]*(float)(int8_t)(pp&0xFFu)*sf;
          acc += mixed[j+4*t+1]*(float)(int8_t)((pp>>8)&0xFFu)*sf;
          acc += mixed[j+4*t+2]*(float)(int8_t)((pp>>16)&0xFFu)*sf;
          acc += mixed[j+4*t+3]*(float)(int8_t)((pp>>24)&0xFFu)*sf;
        }
      }
      acc=warp_sum_down(acc);
      if(lane==0) qk_out[rowi]=acc;
    }
  }
  __syncthreads();
  if(tid<128){ float oth=sh[warp^1][lane]; float u=v; v=((warp&1)?(oth-u):(u+oth)); }
  __syncthreads();
  if(tid<128) sh[warp][lane]=v;
  __syncthreads();
  if(tid<128){
    float oth2=sh[warp^2][lane];
    v=((warp&2)?(oth2-v):(v+oth2));
    float scale=0.08838834764831845f;
    float dout = (b<64)? d0[row] : ((b<68)? d1[row] : d2[row]);
    float val=v*scale*dout;
    if(b<64) y0[row]=val; else if(b<68) y1[row]=val; else y2[row]=val;
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) qsa_post_fused_kernel(
        const float* __restrict__ qproj, const uint16_t* __restrict__ qnorm_w,
        const float* __restrict__ kproj, const float* __restrict__ vproj,
        const uint16_t* __restrict__ knorm_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_buf,
        void* __restrict__ kcache, void* __restrict__ vcache,
        uint16_t* __restrict__ kscale, uint16_t* __restrict__ vscale,
        float* __restrict__ qbuf, float* __restrict__ gatebuf,
        const float* __restrict__ qk_out, const uint16_t* __restrict__ qln_w,
        const uint16_t* __restrict__ kln_w, float* __restrict__ qidx,
        float* __restrict__ tail, float* __restrict__ group_keys, float eps,
        int write_gk,
        void* __restrict__ khost, void* __restrict__ vhost,
        uint16_t* __restrict__ kshost, uint16_t* __restrict__ vshost,
        int sink, int ring){
  __shared__ float red[8];
  __shared__ float qs[256];
  __shared__ float mred[2][8];
  __shared__ float sscale[2];
  int b=blockIdx.x, tid=threadIdx.x, lane=tid&31;
  int pos=pos_buf[0];
  int wpos=pos;
  bool tier=(ring>0);
  if(tier && pos>=sink) wpos=sink+((pos-sink)%ring);
  if(b<16){
    int h=b;
    float qv=qproj[h*512+tid];
    gatebuf[h*256+tid]=qproj[h*512+256+tid];
    float sq=warp_sum_down(qv*qv);
    if(lane==0) red[tid>>5]=sq;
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
    return;
  }
  if(b<18){
    int kh=b-16;
    if constexpr(KVMODE==3){
      if(tier && pos>=sink+ring){
        int oldslot=pos-ring-sink;
        if(tid<128){
          size_t so=(((size_t)wpos*2+kh)*128)+tid;
          size_t ho=(((size_t)oldslot*2+kh)*128)+tid;
          ((uint8_t*)khost)[ho]=((const uint8_t*)kcache)[so];
          ((uint8_t*)vhost)[ho]=((const uint8_t*)vcache)[so];
        }
        if(tid<8){
          size_t so=(((size_t)wpos*2+kh)*8)+tid;
          size_t ho=(((size_t)oldslot*2+kh)*8)+tid;
          kshost[ho]=kscale[so];
          vshost[ho]=vscale[so];
        }
      }
    }
    float kv=kproj[kh*256+tid];
    float vv=vproj[kh*256+tid];
    float sq=warp_sum_down(kv*kv);
    if(lane==0) red[tid>>5]=sq;
    __syncthreads();
    if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; red[0]=rsqrtf(s/256.0f+eps); }
    __syncthreads();
    float kn=kv*red[0]*(1.0f+b2f(knorm_w[tid]));
    qs[tid]=kn;
    __syncthreads();
    float out=kn;
    if(tid<64){
      float c=cos_tab[(size_t)pos*64+tid];
      float s=sin_tab[(size_t)pos*64+tid];
      if(tid<32) out=kn*c - qs[tid+32]*s;
      else out=kn*c + qs[tid-32]*s;
    }
    if constexpr(KVMODE==0){
      size_t off=((size_t)wpos*2+kh)*256+tid;
      ((float*)kcache)[off]=out;
      ((float*)vcache)[off]=vv;
    } else if constexpr(KVMODE==1){
      size_t off=((size_t)wpos*2+kh)*256+tid;
      ((uint16_t*)kcache)[off]=f2b(out);
      ((uint16_t*)vcache)[off]=f2b(vv);
    } else if constexpr(KVMODE==2){
      size_t off=((size_t)wpos*2+kh)*256+tid;
      float ak=fabsf(out), av=fabsf(vv);
      float wk=warp_all_max(ak), wv=warp_all_max(av);
      if(lane==0){ mred[0][tid>>5]=wk; mred[1][tid>>5]=wv; }
      __syncthreads();
      if(tid==0){
        float mk=0.f,mv=0.f;
        for(int k=0;k<8;k++){ mk=fmaxf(mk,mred[0][k]); mv=fmaxf(mv,mred[1][k]); }
        sscale[0]=(mk>0.f)?(mk/448.0f):1.0f;
        sscale[1]=(mv>0.f)?(mv/448.0f):1.0f;
        kscale[(size_t)wpos*2+kh]=f2h(sscale[0]);
        vscale[(size_t)wpos*2+kh]=f2h(sscale[1]);
      }
      __syncthreads();
      ((uint8_t*)kcache)[off]=f32_to_e4m3(out/sscale[0]);
      ((uint8_t*)vcache)[off]=f32_to_e4m3(vv/sscale[1]);
    } else {
      // KVMODE==3: symmetric per-group-32 INT4 packed nibbles + fp16 group scales.
      int grp=tid>>5; // 8 groups of 32 dims (one warp per group)
      float wk=warp_all_max(fabsf(out)), wv=warp_all_max(fabsf(vv));
      float sk=(wk>0.f)?(wk/7.0f):1.0f;
      float sv=(wv>0.f)?(wv/7.0f):1.0f;
      if(lane==0){
        kscale[((size_t)wpos*2+kh)*8+grp]=f2h(sk);
        vscale[((size_t)wpos*2+kh)*8+grp]=f2h(sv);
      }
      int qk=(int)lrintf(out/sk); if(qk<-7) qk=-7; if(qk>7) qk=7;
      int qv=(int)lrintf(vv/sv); if(qv<-7) qv=-7; if(qv>7) qv=7;
      int qk_n=__shfl_xor(qk,1), qv_n=__shfl_xor(qv,1);
      if((tid&1)==0){
        size_t bidx=(((size_t)wpos*2+kh)*128)+(tid>>1);
        ((uint8_t*)kcache)[bidx]=(uint8_t)((qk&0xF)|((qk_n&0xF)<<4));
        ((uint8_t*)vcache)[bidx]=(uint8_t)((qv&0xF)|((qv_n&0xF)<<4));
      }
    }
    return;
  }
  if(b<22){
    int h=b-18;
    float qv=0.f;
    if(tid<128) qv=qk_out[h*128+tid];
    float sq=warp_sum_down(qv*qv);
    if(lane==0) red[tid>>5]=sq;
    __syncthreads();
    if(tid<128){
      float tot=red[0]+red[1]+red[2]+red[3];
      qs[tid]=qv*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(qln_w[tid]));
    }
    __syncthreads();
    if(tid<128){
      float qn=qs[tid];
      float out=qn;
      if(tid<64){
        float c=cos_tab[(size_t)pos*64+tid];
        float s=sin_tab[(size_t)pos*64+tid];
        if(tid<32) out=qn*c - qs[tid+32]*s;
        else out=qn*c + qs[tid-32]*s;
      }
      qidx[h*128+tid]=out;
    }
    return;
  }
  int slot=pos&3;
  if(slot<3){
    if(tid<128) tail[slot*128+tid]=qk_out[512+tid];
    return;
  }
  float mean=0.f;
  if(tid<128){
    float raw=qk_out[512+tid];
    float m0=tail[0*128+tid], m1=tail[1*128+tid], m2=tail[2*128+tid];
    tail[3*128+tid]=raw;
    mean=(m0+m1+m2+raw)*0.25f;
  }
  float sq=warp_sum_down(mean*mean);
  if(lane==0) red[tid>>5]=sq;
  __syncthreads();
  if(tid<128){
    float tot=red[0]+red[1]+red[2]+red[3];
    qs[tid]=mean*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(kln_w[tid]));
  }
  __syncthreads();
  if(tid<128){
    int gp=pos-3;
    float kn=qs[tid];
    float out=kn;
    if(tid<64){
      float c=cos_tab[(size_t)gp*64+tid];
      float s=sin_tab[(size_t)gp*64+tid];
      if(tid<32) out=kn*c - qs[tid+32]*s;
      else out=kn*c + qs[tid+32-64]*s;
    }
    int g=pos>>2;
    if(write_gk) group_keys[(size_t)g*128+tid]=out;
  }
}

// exp129 fast exact rollback: replay QSA tail/group-key state for c accepted tokens
// from saved qk_out raw tail slices (block22 logic of qsa_post_fused).
__global__ void __launch_bounds__(128) qsa_tail_replay_kernel(
        const float* __restrict__ raw_full, float* __restrict__ tail,
        float* __restrict__ group_keys, const uint16_t* __restrict__ kln_w,
        const float* __restrict__ cos_tab, const float* __restrict__ sin_tab,
        const int32_t* __restrict__ pos_buf, int c, float eps){
  __shared__ float red[4];
  __shared__ float qs[128];
  int tid=threadIdx.x;
  int P=pos_buf[0];
  for(int t=0;t<c;t++){
    int pos=P+t; int slot=pos&3;
    float raw=raw_full[(size_t)t*640+512+tid];
    if(slot<3){
      tail[slot*128+tid]=raw;
      __syncthreads();
      continue;
    }
    float m0=tail[0*128+tid], m1=tail[1*128+tid], m2=tail[2*128+tid];
    tail[3*128+tid]=raw;
    float mean=(m0+m1+m2+raw)*0.25f;
    float sq=warp_sum_down(mean*mean);
    if((tid&31)==0) red[tid>>5]=sq;
    __syncthreads();
    float tot=red[0]+red[1]+red[2]+red[3];
    qs[tid]=mean*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(kln_w[tid]));
    __syncthreads();
    int gp=pos-3;
    float kn=qs[tid]; float out=kn;
    if(tid<64){
      float cc=cos_tab[(size_t)gp*64+tid];
      float ss=sin_tab[(size_t)gp*64+tid];
      if(tid<32) out=kn*cc - qs[tid+32]*ss;
      else out=kn*cc + qs[tid-32]*ss;
    }
    int g=pos>>2;
    group_keys[(size_t)g*128+tid]=out;
    __syncthreads();
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) qsa_prep_fused_kernel(
        const float* __restrict__ qproj, const uint16_t* __restrict__ qnorm_w,
        const float* __restrict__ kproj, const float* __restrict__ vproj,
        const uint16_t* __restrict__ knorm_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_buf,
        void* __restrict__ kcache, void* __restrict__ vcache,
        uint16_t* __restrict__ kscale, uint16_t* __restrict__ vscale,
        const float* __restrict__ mixed, const int8_t* __restrict__ idx_q,
        const uint16_t* __restrict__ idx_scales, float* __restrict__ qbuf,
        float* __restrict__ gatebuf, float* __restrict__ qk_out, float eps){
  int b=blockIdx.x, tid=threadIdx.x;
  if(b<16){
    int h=b; int pos=pos_buf[0];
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
    return;
  }
  if(b<18){
    int kh=b-16; int pos=pos_buf[0];
    float kv=kproj[kh*256+tid];
    float vv=vproj[kh*256+tid];
    float sq=warp_sum_down(kv*kv);
    __shared__ float red[8]; __shared__ float ks[256];
    __shared__ float mred[2][8];
    __shared__ float sscale[2];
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
    if constexpr(KVMODE==0){
      ((float*)kcache)[off]=out;
      ((float*)vcache)[off]=vv;
    } else if constexpr(KVMODE==1){
      ((uint16_t*)kcache)[off]=f2b(out);
      ((uint16_t*)vcache)[off]=f2b(vv);
    } else {
      float ak=fabsf(out), av=fabsf(vv);
      float wk=warp_all_max(ak), wv=warp_all_max(av);
      if((tid&31)==0){ mred[0][tid>>5]=wk; mred[1][tid>>5]=wv; }
      __syncthreads();
      if(tid==0){
        float mk=0.f,mv=0.f;
        for(int k=0;k<8;k++){ mk=fmaxf(mk,mred[0][k]); mv=fmaxf(mv,mred[1][k]); }
        sscale[0]=(mk>0.f)?(mk/448.0f):1.0f;
        sscale[1]=(mv>0.f)?(mv/448.0f):1.0f;
        kscale[(size_t)pos*2+kh]=f2h(sscale[0]);
        vscale[(size_t)pos*2+kh]=f2h(sscale[1]);
      }
      __syncthreads();
      ((uint8_t*)kcache)[off]=f32_to_e4m3(out/sscale[0]);
      ((uint8_t*)vcache)[off]=f32_to_e4m3(vv/sscale[1]);
    }
    return;
  }
  // indexer qk projection: 640x2048 INT8 GEMV, 80 blocks x 8 warps
  int s=b-18;
  int warp=tid>>5, lane=tid&31;
  int row=s*8+warp;
  if(row<640){
    const __half* sh=reinterpret_cast<const __half*>(idx_scales);
    float sf=__half2float(sh[row]);
    const int8_t* wr=idx_q+(size_t)row*2048;
    float acc=0.f;
    for(int j=lane*8;j<2048;j+=256){
      uint2 qv=*reinterpret_cast<const uint2*>(wr+j);
      uint32_t u[2]={qv.x,qv.y};
      #pragma unroll
      for(int t=0;t<2;t++){
        uint32_t p=u[t];
        acc += mixed[j+4*t+0]*(float)(int8_t)(p&0xFFu)*sf;
        acc += mixed[j+4*t+1]*(float)(int8_t)((p>>8)&0xFFu)*sf;
        acc += mixed[j+4*t+2]*(float)(int8_t)((p>>16)&0xFFu)*sf;
        acc += mixed[j+4*t+3]*(float)(int8_t)((p>>24)&0xFFu)*sf;
      }
    }
    acc=warp_sum_down(acc);
    if(lane==0) qk_out[row]=acc;
  }
}

__global__ void __launch_bounds__(128) qsa_indexer_norm_fused_kernel(
        const float* __restrict__ qk_out, const uint16_t* __restrict__ qln_w,
        const uint16_t* __restrict__ kln_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_buf,
        float* __restrict__ qidx, float* __restrict__ tail, float* __restrict__ group_keys,
        float eps){
  int b=blockIdx.x, tid=threadIdx.x;
  int pos=pos_buf[0];
  __shared__ float red[4]; __shared__ float qs[128];
  if(b<4){
    int h=b;
    float qv=qk_out[h*128+tid];
    float sq=warp_sum_down(qv*qv);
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
    return;
  }
  int slot=pos&3;
  float raw=qk_out[512+tid];
  if(slot<3){
    tail[slot*128+tid]=raw;
    return;
  }
  float m0=tail[0*128+tid], m1=tail[1*128+tid], m2=tail[2*128+tid];
  tail[3*128+tid]=raw;
  float mean=(m0+m1+m2+raw)*0.25f;
  float sq=warp_sum_down(mean*mean);
  if((tid&31)==0) red[tid>>5]=sq;
  __syncthreads();
  float tot=red[0]+red[1]+red[2]+red[3];
  float kn=mean*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(kln_w[tid]));
  qs[tid]=kn;
  __syncthreads();
  int gp=pos-3;
  float out=kn;
  if(tid<64){
    float c=cos_tab[(size_t)gp*64+tid];
    float s=sin_tab[(size_t)gp*64+tid];
    if(tid<32) out=kn*c - qs[tid+32]*s;
    else out=kn*c + qs[tid-32]*s;
  }
  int g=pos>>2;
  group_keys[(size_t)g*128+tid]=out;
}

template<int KVMODE>
__global__ void __launch_bounds__(256) qsa_attn_pass1_mode_kernel(
        const float* __restrict__ qbuf, const void* __restrict__ kcache,
        const void* __restrict__ vcache, const uint16_t* __restrict__ kscale,
        const uint16_t* __restrict__ vscale, const int32_t* __restrict__ sel_idx,
        const int32_t* __restrict__ pos_buf, float* __restrict__ part_acc,
        float* __restrict__ part_m, float* __restrict__ part_l){
  // One block = (kv head kh, split 0..31); its 8 warps are the 8 GQA query heads
  // sharing kh.  All warps consume the same token split so K/V are loaded and
  // converted once per token into shared memory (8x less KV traffic).
  int tid=threadIdx.x;
  int warp=tid>>5, lane=tid&31;
  int kh=blockIdx.x>>5;
  int split=blockIdx.x&31;
  int qh=kh*8+warp;
  int pos=pos_buf[0];
  int G=(pos+1)>>2;
  bool dense=(G<=512);
  int nsel=dense? (pos+1) : (2048+((pos+1)&3));
  int start=(split*nsel)/32;
  int end=((split+1)*nsel)/32;
  __shared__ float sk[256];
  __shared__ float sv[256];
  float q[8];
  #pragma unroll
  for(int i=0;i<8;i++) q[i]=qbuf[qh*256+lane*8+i];
  float m=-1e30f, l=0.f;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int t=start;t<end;t++){
    int tok=dense? t : sel_idx[t];
    size_t idx=((size_t)tok*2+kh)*256+tid;
    if constexpr(KVMODE==0){
      sk[tid]=((const float*)kcache)[idx];
      sv[tid]=((const float*)vcache)[idx];
    } else if constexpr(KVMODE==1){
      sk[tid]=b2f(((const uint16_t*)kcache)[idx]);
      sv[tid]=b2f(((const uint16_t*)vcache)[idx]);
    } else if constexpr(KVMODE==2){
      float ks=h2f(kscale[(size_t)tok*2+kh]);
      float vs=h2f(vscale[(size_t)tok*2+kh]);
      sk[tid]=ks*e4m3_to_f32(((const uint8_t*)kcache)[idx]);
      sv[tid]=vs*e4m3_to_f32(((const uint8_t*)vcache)[idx]);
    } else {
      // KVMODE==3: INT4 packed per-group-32 symmetric.
      size_t bidx=(((size_t)tok*2+kh)*128)+(tid>>1);
      uint8_t kb=((const uint8_t*)kcache)[bidx];
      uint8_t vb=((const uint8_t*)vcache)[bidx];
      int nk=(tid&1)?((kb>>4)&15):(kb&15); if(nk>=8) nk-=16;
      int nv=(tid&1)?((vb>>4)&15):(vb&15); if(nv>=8) nv-=16;
      float ks=h2f(kscale[((size_t)tok*2+kh)*8+(tid>>5)]);
      float vs=h2f(vscale[((size_t)tok*2+kh)*8+(tid>>5)]);
      sk[tid]=(float)nk*ks;
      sv[tid]=(float)nv*vs;
    }
    __syncthreads();
    float dot=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) dot += q[i]*sk[lane*8+i];
    dot=warp_all_sum(dot);
    float sc=dot*0.0625f;
    if(sc>m){
      float corr=(l==0.f)?0.f:expf(m-sc);
      l*=corr;
      #pragma unroll
      for(int i=0;i<8;i++) acc[i]*=corr;
      m=sc;
    }
    float p=expf(sc-m);
    l+=p;
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]+=p*sv[lane*8+i];
    __syncthreads();
  }
  size_t gwp=(size_t)qh*32+split;
  float* dst=part_acc+gwp*256+lane*8;
  #pragma unroll
  for(int i=0;i<8;i++) dst[i]=acc[i];
  if(lane==0){ part_m[gwp]=m; part_l[gwp]=l; }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) qsa_attn_pass1_m_kernel(
        const float* __restrict__ qbuf_all, const void* __restrict__ kcache,
        const void* __restrict__ vcache, const uint16_t* __restrict__ kscale,
        const uint16_t* __restrict__ vscale, const int32_t* __restrict__ sel_all,
        const int32_t* __restrict__ pos_all, float* __restrict__ pacc_all,
        float* __restrict__ pm_all, float* __restrict__ pl_all){
  int slot=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int b=blockIdx.x;
  int kh=b>>5, split=b&31;
  int qh=kh*8+warp;
  const float* qbuf=qbuf_all+(size_t)slot*4096;
  const int32_t* sel_idx=sel_all+(size_t)slot*2051;
  int pos=pos_all[slot];
  int G=(pos+1)>>2;
  bool dense=(G<=512);
  int nsel=dense? (pos+1) : (2048+((pos+1)&3));
  int start=(split*nsel)/32;
  int end=((split+1)*nsel)/32;
  __shared__ float sk[256];
  __shared__ float sv[256];
  float q[8];
  #pragma unroll
  for(int i=0;i<8;i++) q[i]=qbuf[qh*256+lane*8+i];
  float m=-1e30f, l=0.f;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int t=start;t<end;t++){
    int tok=dense? t : sel_idx[t];
    size_t idx=((size_t)tok*2+kh)*256+tid;
    if constexpr(KVMODE==0){
      sk[tid]=((const float*)kcache)[idx];
      sv[tid]=((const float*)vcache)[idx];
    } else if constexpr(KVMODE==1){
      sk[tid]=b2f(((const uint16_t*)kcache)[idx]);
      sv[tid]=b2f(((const uint16_t*)vcache)[idx]);
    } else if constexpr(KVMODE==2){
      float ks=h2f(kscale[(size_t)tok*2+kh]);
      float vs=h2f(vscale[(size_t)tok*2+kh]);
      sk[tid]=ks*e4m3_to_f32(((const uint8_t*)kcache)[idx]);
      sv[tid]=vs*e4m3_to_f32(((const uint8_t*)vcache)[idx]);
    } else {
      size_t bidx=(((size_t)tok*2+kh)*128)+(tid>>1);
      uint8_t kb=((const uint8_t*)kcache)[bidx];
      uint8_t vb=((const uint8_t*)vcache)[bidx];
      int nk=(tid&1)?((kb>>4)&15):(kb&15); if(nk>=8) nk-=16;
      int nv=(tid&1)?((vb>>4)&15):(vb&15); if(nv>=8) nv-=16;
      float ks=h2f(kscale[((size_t)tok*2+kh)*8+(tid>>5)]);
      float vs=h2f(vscale[((size_t)tok*2+kh)*8+(tid>>5)]);
      sk[tid]=(float)nk*ks;
      sv[tid]=(float)nv*vs;
    }
    __syncthreads();
    float dot=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) dot += q[i]*sk[lane*8+i];
    dot=warp_all_sum(dot);
    float sc=dot*0.0625f;
    if(sc>m){
      float corr=(l==0.f)?0.f:expf(m-sc);
      l*=corr;
      #pragma unroll
      for(int i=0;i<8;i++) acc[i]*=corr;
      m=sc;
    }
    float p=expf(sc-m);
    l+=p;
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]+=p*sv[lane*8+i];
    __syncthreads();
  }
  size_t g=(size_t)slot*512+(size_t)qh*32+split;
  float* dst=pacc_all+g*256+lane*8;
  #pragma unroll
  for(int i=0;i<8;i++) dst[i]=acc[i];
  if(lane==0){ pm_all[g]=m; pl_all[g]=l; }
}

__global__ void __launch_bounds__(1024) gate_prewht4096_split_kernel(
        const float* __restrict__ attn, const float* __restrict__ gate,
        const float* __restrict__ din4096, float* __restrict__ out){
  __shared__ float bufA[2048];
  __shared__ float bufB[2048];
  int b=blockIdx.x, tid=threadIdx.x;
  int base=b*2048;
  float x0=attn[base+tid]*sigmoidf(gate[base+tid])*din4096[base+tid];
  float x1=attn[base+1024+tid]*sigmoidf(gate[base+1024+tid])*din4096[base+1024+tid];
  fwht2048_2x1024(x0,x1,bufA,bufB,tid);
  float sc=rsqrtf(2048.0f);
  out[base+tid]=x0*sc; out[base+1024+tid]=x1*sc;
}

__global__ void __launch_bounds__(1024) prewht_split_kernel(const float* __restrict__ x,
        const float* __restrict__ din, float* __restrict__ out){
  __shared__ float bufA[2048];
  __shared__ float bufB[2048];
  int b=blockIdx.x, tid=threadIdx.x;
  int base=b*2048;
  float x0=din? (x[base+tid]*din[base+tid]) : x[base+tid];
  float x1=din? (x[base+1024+tid]*din[base+1024+tid]) : x[base+1024+tid];
  fwht2048_2x1024(x0,x1,bufA,bufB,tid);
  float sc=rsqrtf(2048.0f);
  out[base+tid]=x0*sc; out[base+1024+tid]=x1*sc;
}

// ---------------- INT6 had2048 lm_head + argmax + pos ----------------
__global__ void __launch_bounds__(256) lmhead_int6_fast_kernel(const uint8_t* __restrict__ payload,
        const uint16_t* __restrict__ scales, const float* __restrict__ xrot,
        float* __restrict__ logits, int V, float* __restrict__ pv, int32_t* __restrict__ pi){
  __shared__ float s_sw[2048];
  int tid=threadIdx.x;
  for(int i=tid;i<2048;i+=256){
    int ln=i>>6, q=i&63;
    s_sw[q*32+ln]=xrot[i];
  }
  __syncthreads();
  int warp=tid>>5, lane=tid&31;
  const size_t rowbytes=1536;
  float bestv=-1e30f; int besti=0;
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
    if(lane==0){
      logits[row]=acc;
      if(acc>bestv || (acc==bestv && row<besti)){ bestv=acc; besti=row; }
    }
  }
  if(lane==0){
    int wid=blockIdx.x*8+warp;
    pv[wid]=bestv; pi[wid]=besti;
  }
}

// exp129 MTP M=1 INT6 lm_head fast path: vectorized 3x uint4 row loads, padded
// transposed shared xrot, per-warp 64-entry bf16-rounded weight LUT, 4 accumulators.
__global__ void __launch_bounds__(512) lmhead_int6_fast2_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const float* __restrict__ xrot, float* __restrict__ logits,
        int V, float* __restrict__ pv, int32_t* __restrict__ pi){
  __shared__ float s_sw[64][33];
  __shared__ float s_wq[16][64];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  for(int i=tid;i<2048;i+=512){
    int ln=i>>6, q=i&63;
    s_sw[q][ln]=xrot[i];
  }
  __syncthreads();
  float bestv=-1e30f; int besti=0;
  for(int row=blockIdx.x*16+warp; row<V; row+=gridDim.x*16){
    const uint4* p4=reinterpret_cast<const uint4*>(payload+(size_t)row*1536+(size_t)lane*48);
    uint4 q0=p4[0], q1=p4[1], q2=p4[2];
    float sf=__half2float(*reinterpret_cast<const __half*>(scales+row));
    #pragma unroll
    for(int i=lane;i<64;i+=32) s_wq[warp][i]=rbf(sf*(float)(i-32));
    __syncwarp();
    uint32_t words[12]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w,q2.x,q2.y,q2.z,q2.w};
    float acc=0.f;
    #pragma unroll
    for(int chunk=0;chunk<4;chunk++){
      uint32_t w0=words[chunk*3+0], w1=words[chunk*3+1], w2=words[chunk*3+2];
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
        float wv=s_wq[warp][v];
        acc=fmaf(wv,s_sw[qi][lane],acc);
      }
    }
    float a=acc;
    a=warp_sum_down(a);
    if(lane==0){
      logits[row]=a;
      if(a>bestv || (a==bestv && row<besti)){ bestv=a; besti=row; }
    }
  }
  __shared__ float sbv[16];
  __shared__ int sbi[16];
  if(lane==0){ sbv[warp]=bestv; sbi[warp]=besti; }
  __syncthreads();
  if(warp==0){
    float bv=(lane<16)?sbv[lane]:-1e30f;
    int bi=(lane<16)?sbi[lane]:0;
    #pragma unroll
    for(int off=8;off>0;off>>=1){
      float ov=__shfl_down(bv,off); int oi=__shfl_down(bi,off);
      if(ov>bv || (ov==bv && oi<bi)){ bv=ov; bi=oi; }
    }
    if(lane==0){ pv[blockIdx.x]=bv; pi[blockIdx.x]=bi; }
  }
}

// exp129 MTP M=1 INT6 lm_head coalesced-row variant: each warp streams the 1536-byte
// row with three contiguous 512B uint4 load instructions into a per-warp shared row
// buffer, then each lane consumes its 48B payload slice.  Bit-exact with lmhead_int6_fast.
__global__ void __launch_bounds__(512) lmhead_int6_fast3_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const float* __restrict__ xrot, float* __restrict__ logits,
        int V, float* __restrict__ pv, int32_t* __restrict__ pi){
  __shared__ float s_sw[64][33];
  __shared__ float s_wq[16][64];
  __shared__ uint32_t s_row[16][384];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  for(int i=tid;i<2048;i+=512){
    int ln=i>>6, q=i&63;
    s_sw[q][ln]=xrot[i];
  }
  __syncthreads();
  float bestv=-1e30f; int besti=0;
  for(int row=blockIdx.x*16+warp; row<V; row+=gridDim.x*16){
    const uint4* row4=reinterpret_cast<const uint4*>(payload+(size_t)row*1536);
    uint4 a=row4[lane], b=row4[32+lane], c=row4[64+lane];
    uint4* s4=reinterpret_cast<uint4*>(&s_row[warp][0]);
    s4[lane]=a; s4[32+lane]=b; s4[64+lane]=c;
    float sf=__half2float(*reinterpret_cast<const __half*>(scales+row));
    #pragma unroll
    for(int i=lane;i<64;i+=32) s_wq[warp][i]=rbf(sf*(float)(i-32));
    __syncwarp();
    const uint4* q4=reinterpret_cast<const uint4*>(&s_row[warp][lane*12]);
    uint4 q0=q4[0], q1=q4[1], q2=q4[2];
    uint32_t words[12]={q0.x,q0.y,q0.z,q0.w,q1.x,q1.y,q1.z,q1.w,q2.x,q2.y,q2.z,q2.w};
    float acc=0.f;
    #pragma unroll
    for(int chunk=0;chunk<4;chunk++){
      uint32_t w0=words[chunk*3+0], w1=words[chunk*3+1], w2=words[chunk*3+2];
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
        float wv=s_wq[warp][v];
        acc=fmaf(wv,s_sw[qi][lane],acc);
      }
    }
    __syncwarp();
    float aout=acc;
    aout=warp_sum_down(aout);
    if(lane==0){
      logits[row]=aout;
      if(aout>bestv || (aout==bestv && row<besti)){ bestv=aout; besti=row; }
    }
  }
  if(lane==0){
    int wid=blockIdx.x*16+warp;
    pv[wid]=bestv; pi[wid]=besti;
  }
}

__global__ void __launch_bounds__(1024) argmax_warps_fin_kernel(const float* __restrict__ pv,
        const int32_t* __restrict__ pi, int n, int32_t* __restrict__ out){
  int tid=threadIdx.x;
  float best=-1e30f; int bi=0;
  for(int i=tid;i<n;i+=1024){
    float v=pv[i]; int ii=pi[i];
    if(v>best || (v==best && ii<bi)){ best=v; bi=ii; }
  }
  for(int off=16;off>0;off>>=1){
    float ov=__shfl_down(best,off); int oi=__shfl_down(bi,off);
    if(ov>best || (ov==best && oi<bi)){ best=ov; bi=oi; }
  }
  __shared__ float sv[32]; __shared__ int si[32];
  int warp=tid>>5, lane=tid&31;
  if(lane==0){ sv[warp]=best; si[warp]=bi; }
  __syncthreads();
  if(tid==0){
    float mb=sv[0]; int mbi=si[0];
    for(int w=1;w<32;w++){
      float v=sv[w]; int ii=si[w];
      if(v>mb || (v==mb && ii<mbi)){ mb=v; mbi=ii; }
    }
    out[0]=mbi;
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

// ================= exp131 native sampling & speculative rejection =================
#define WELQ_SAMP_MAX_TOP 64

DEV uint32_t wq_logit_key(float v){
  uint32_t u=__float_as_uint(v);
  uint32_t m=(u&0x80000000u)?0xFFFFFFFFu:0x80000000u;
  return u^m;
}
DEV uint64_t wq_splitmix64(uint64_t x){
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}
DEV float wq_uniform(uint64_t seed, uint64_t ctr){
  uint64_t h = wq_splitmix64(seed ^ wq_splitmix64(ctr + 0x632be59bd9b4e019ull));
  return (float)((h >> 40) & 0xFFFFFFull) * (1.0f / 16777216.0f);
}

#define WQ_SAMP_NB 128
#define WQ_SAMP_BLOCK 256
#define WQ_SAMP_L 8
#define WQ_SAMP_SLICE 2048
#define WQ_SAMP_NCAND (WQ_SAMP_NB * WQ_SAMP_L)
#define WQ_SAMP_PER (WQ_SAMP_SLICE / WQ_SAMP_BLOCK)

// exp131 multi-block exact top-k/top-p descriptor. 128 blocks x 256 threads;
// each thread holds <=8 logits in registers and the block selects its top-8
// by repeated warp/block argmax reduction (no shared logit staging).
__global__ void __launch_bounds__(256) q4_samp_stage1_kernel(
        const float* __restrict__ logits, int R, int V, float temp,
        float* __restrict__ out_bm, float* __restrict__ out_bs,
        float* __restrict__ out_cv, int32_t* __restrict__ out_ci){
  int row=blockIdx.y, b=blockIdx.x;
  int tid=threadIdx.x;
  int nchunks=(V + 31) >> 5;
  __shared__ float swm[8], sws[8];
  __shared__ int swi[8];
  __shared__ float sbv; __shared__ int sbi;
  const float NEG=-3.0e38f;
  float rv[WQ_SAMP_PER];
  int rn=0;
  float lm=NEG, ll=0.f; bool first=true;
  int lane=tid&31, warp=tid>>5;
  const float* lp=logits+(size_t)row*V;
  #pragma unroll
  for(int t=0;t<WQ_SAMP_PER;t++){
    // 32-token chunk striping: warp lanes read one contiguous 32-float chunk;
    // chunk c=b+(warp+8t)*NB spreads clustered low-id tokens across blocks.
    int q=tid+t*WQ_SAMP_BLOCK;
    int c=b+((q>>5)*WQ_SAMP_NB);
    int tok=(c<<5)+(q&31);
    if(c<nchunks && tok<V){
      float raw=lp[tok];
      rv[t]=raw; rn=t+1;
      float z=raw/temp;
      if(first){ lm=z; ll=1.f; first=false; }
      else if(z>lm){ ll=ll*expf(lm-z)+1.f; lm=z; }
      else { ll+=expf(z-lm); }
    } else rv[t]=NEG;
  }
  float wm=warp_all_max(lm);
  float ws=warp_all_sum(ll*expf(lm-wm));
  if(lane==0){ swm[warp]=wm; sws[warp]=ws; }
  __syncthreads();
  if(warp==0){
    float xm=(lane<8)?swm[lane]:NEG;
    float xs=(lane<8)?sws[lane]:0.f;
    float M=warp_all_max(xm);
    float S=warp_all_sum(xs*expf(xm-M));
    if(lane==0){
      size_t bi=(size_t)row*WQ_SAMP_NB+b;
      out_bm[bi]=M; out_bs[bi]=S;
    }
  }
  __syncthreads();
  for(int j=0;j<WQ_SAMP_L;j++){
    float best=NEG; int bi=-1;
    #pragma unroll
    for(int t=0;t<WQ_SAMP_PER;t++){
      if(t<rn){
        float v=rv[t];
        int q=tid+t*WQ_SAMP_BLOCK;
        int c=b+((q>>5)*WQ_SAMP_NB);
        int idx=(c<<5)+(q&31);
        if(v>best || (v==best && (bi<0 || idx<bi))){ best=v; bi=idx; }
      }
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1){
      float ov=__shfl_down(best,off); int oi=__shfl_down(bi,off);
      if(ov>best || (ov==best && (oi>=0 && (bi<0 || oi<bi)))){ best=ov; bi=oi; }
    }
    if(lane==0){ swm[warp]=best; swi[warp]=bi; }
    __syncthreads();
    if(warp==0){
      float bv=(lane<8)?swm[lane]:NEG; int ii=(lane<8)?swi[lane]:-1;
      #pragma unroll
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_down(bv,off); int oi=__shfl_down(ii,off);
        if(ov>bv || (ov==bv && (oi>=0 && (ii<0 || oi<ii)))){ bv=ov; ii=oi; }
      }
      if(lane==0){ sbv=bv; sbi=ii; }
    }
    __syncthreads();
    if(tid==0){
      size_t cand=((size_t)row*WQ_SAMP_NB+b)*WQ_SAMP_L+j;
      out_cv[cand]=sbv;
      out_ci[cand]=(sbi>=0 && sbv>-2.0e38f)?sbi:0;
    }
    if(sbi>=0){
      #pragma unroll
      for(int t=0;t<WQ_SAMP_PER;t++){
        int q=tid+t*WQ_SAMP_BLOCK;
        int c=b+((q>>5)*WQ_SAMP_NB);
        int tok=(c<<5)+(q&31);
        if(tok==sbi) rv[t]=NEG;
      }
    }
    __syncthreads();
  }
}

DEV void wq_cand_max_below(const float* __restrict__ cvrow, const int32_t* __restrict__ cirow,
        float last_raw, int tid, float* __restrict__ swm, int* __restrict__ swi,
        float* __restrict__ shv, int* __restrict__ shi){
  int lane=tid&31, warp=tid>>5;
  const float NEG=-3.0e38f;
  float best=NEG; int btok=0;
  for(int idx=tid;idx<WQ_SAMP_NCAND;idx+=256){
    float v=cvrow[idx];
    if(v < last_raw && v > -2.0e38f){
      int tok=cirow[idx];
      if(v>best || (v==best && tok<btok)){ best=v; btok=tok; }
    }
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1){
    float ov=__shfl_down(best,off); int oi=__shfl_down(btok,off);
    if(ov>best || (ov==best && oi<btok)){ best=ov; btok=oi; }
  }
  if(lane==0){ swm[warp]=best; swi[warp]=btok; }
  __syncthreads();
  if(warp==0){
    float bv=(lane<8)?swm[lane]:NEG; int bi=(lane<8)?swi[lane]:0;
    #pragma unroll
    for(int off=16;off>0;off>>=1){
      float ov=__shfl_down(bv,off); int oi=__shfl_down(bi,off);
      if(ov>bv || (ov==bv && oi<bi)){ bv=ov; bi=oi; }
    }
    if(lane==0){ *shv=bv; *shi=bi; }
  }
  __syncthreads();
}

__global__ void __launch_bounds__(256) q4_samp_stage2_kernel(
        const float* __restrict__ cv, const int32_t* __restrict__ ci,
        const float* __restrict__ bm, const float* __restrict__ bs,
        int R, int V, float temp, int top_k, float top_p,
        float* __restrict__ out_maxz, float* __restrict__ out_mass,
        int32_t* __restrict__ out_cutoff, int32_t* __restrict__ out_status,
        int32_t* __restrict__ out_count, int32_t* __restrict__ out_supp_ids,
        float* __restrict__ out_supp_w, int32_t* __restrict__ out_tok,
        uint64_t seed, int desc_base, int write_support, int do_sample,
        float* __restrict__ out_conf){
  int row=blockIdx.x; if(row>=R) return;
  int tid=threadIdx.x;
  __shared__ float swm[8], s_M, s_Z, s_Zk;
  __shared__ int swi[8], s_besti;
  __shared__ float s_bestv;
  __shared__ int sel_i[WELQ_SAMP_MAX_TOP];
  __shared__ float sel_w[WELQ_SAMP_MAX_TOP], sel_v[WELQ_SAMP_MAX_TOP];
  __shared__ int s_status, s_count, s_cutoff;
  __shared__ float s_mass, s_cutoff_raw;
  const float NEG=-3.0e38f;
  if(tid==0){
    size_t rb=(size_t)row*WQ_SAMP_NB;
    float M=NEG;
    for(int b=0;b<WQ_SAMP_NB;b++){ float m=bm[rb+b]; if(m>M) M=m; }
    float Z=0.f;
    for(int b=0;b<WQ_SAMP_NB;b++){
      float s=bs[rb+b];
      if(s>0.f) Z += s*expf(bm[rb+b]-M);
    }
    s_M=M; s_Z=Z; s_status=0; s_count=0; s_cutoff=0; s_mass=0.f;
  }
  __syncthreads();
  float M=s_M, Z=s_Z;
  int k=top_k; if(k<0) k=0; if(k>V) k=V;
  float p=top_p;
  bool has_p=(p>0.f && p<1.f);
  int status=0;
  if(V<=0 || temp<=0.f || k>WELQ_SAMP_MAX_TOP || (k==0 && !has_p)) status=1;
  const float* cvrow=cv+(size_t)row*WQ_SAMP_NCAND;
  const int32_t* cirow=ci+(size_t)row*WQ_SAMP_NCAND;
  int keepcnt=0; float mass=0.f; int cutoff=0; float cutoff_raw=NEG;
  if(status==0){
    if(k>0){
      float last_raw=3.0e38f;
      for(int j=0;j<k;j++){
        if(j>0){
          wq_cand_max_below(cvrow,cirow,last_raw,tid,swm,swi,&s_bestv,&s_besti);
          if(s_bestv < -2.0e38f){ status=1; break; }
        } else {
          wq_cand_max_below(cvrow,cirow,3.0e38f,tid,swm,swi,&s_bestv,&s_besti);
          if(s_bestv < -2.0e38f){ status=1; break; }
        }
        last_raw=s_bestv;
        if(tid==0){
          sel_v[j]=s_bestv; sel_i[j]=s_besti;
          sel_w[j]=expf(s_bestv/temp-M);
        }
        __syncthreads();
      }
      if(status==0){
        if(tid==0){
          float zk=0.f; for(int j=0;j<k;j++) zk+=sel_w[j];
          s_Zk=zk;
          if(has_p){
            float thr=p*zk; float cum=0.f; int kc=0; float cr=NEG; int cut=0;
            for(int j=0;j<k;j++){
              if(cum > thr) break;
              cum += sel_w[j]; kc++; cr=sel_v[j]; cut=(int)wq_logit_key(sel_v[j]/temp);
              if(cum > thr) break;
            }
            s_count=kc; s_mass=cum; s_cutoff=cut; s_cutoff_raw=cr;
          } else {
            s_count=k; s_mass=zk;
            s_cutoff=(int)wq_logit_key(sel_v[k-1]/temp);
            s_cutoff_raw=sel_v[k-1];
          }
        }
        __syncthreads();
        keepcnt=s_count; mass=s_mass; cutoff=s_cutoff; cutoff_raw=s_cutoff_raw;
      }
    } else {
      float thr=p*Z; float cum=0.f; float last_raw=3.0e38f; bool done=false;
      for(int j=0;j<WELQ_SAMP_MAX_TOP;j++){
        wq_cand_max_below(cvrow,cirow,last_raw,tid,swm,swi,&s_bestv,&s_besti);
        if(s_bestv < -2.0e38f){ status=1; break; }
        last_raw=s_bestv;
        if(tid==0){
          sel_v[j]=s_bestv; sel_i[j]=s_besti;
          sel_w[j]=expf(s_bestv/temp-M);
        }
        __syncthreads();
        cum += expf(s_bestv/temp-M);
        if(cum > thr){
          keepcnt=j+1; mass=cum; cutoff=(int)wq_logit_key(last_raw/temp);
          cutoff_raw=last_raw; done=true; break;
        }
      }
      if(!done) status=1;
    }
  }
  if(tid==0){
    if(status==0){
      for(int b=0;b<WQ_SAMP_NB;b++){
        float lv=cvrow[b*WQ_SAMP_L + (WQ_SAMP_L-1)];
        if(lv > -2.0e38f && lv >= cutoff_raw){ status=1; break; }
      }
    }
    int oi=desc_base+row;
    out_maxz[oi]=M; out_mass[oi]=(status==0)?mass:0.f;
    out_cutoff[oi]=(status==0)?cutoff:0; out_status[oi]=status; out_count[oi]=(status==0)?keepcnt:0;
    if(write_support && status==0){
      for(int j=0;j<keepcnt;j++){
        out_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP+j]=sel_i[j];
        out_supp_w[(size_t)row*WELQ_SAMP_MAX_TOP+j]=sel_w[j];
      }
    }
    if(do_sample && row==0){
      if(status==0 && keepcnt>0 && mass>0.f){
        float u=wq_uniform(seed,1ull)*mass;
        float c=0.f; int pick=sel_i[0]; int pj=0;
        for(int j=0;j<keepcnt;j++){
          c += sel_w[j];
          if(u<=c){ pick=sel_i[j]; pj=j; break; }
        }
        out_tok[0]=pick;
        if(out_conf) out_conf[desc_base+row]=sel_w[pj]/mass;
      } else {
        out_tok[0]=-1; // sentinel: caller must use exact PyTorch fallback
        if(out_conf) out_conf[desc_base+row]=0.f;
      }
    } else if(out_conf && status==0 && keepcnt>0 && mass>0.f){
      out_conf[desc_base+row]=sel_w[0]/mass;
    } else if(out_conf){ out_conf[desc_base+row]=0.f; }
  }
}

DEV float wq_prob_from_desc(float raw_logit, float temp, float maxz, float mass, int32_t cutoff_key){
  float z=raw_logit/temp;
  uint32_t key=wq_logit_key(z);
  if(key < (uint32_t)cutoff_key || mass <= 0.f) return 0.f;
  return expf(z-maxz)/mass;
}

__global__ void __launch_bounds__(32) q4_spec_accept_bonus_kernel(
        const float* __restrict__ logits_m, const float* __restrict__ q_logits,
        const float* __restrict__ p_maxz, const float* __restrict__ p_mass,
        const int32_t* __restrict__ p_cutoff, const int32_t* __restrict__ p_status,
        const int32_t* __restrict__ p_count, const int32_t* __restrict__ p_supp_ids,
        const float* __restrict__ p_supp_w,
        const float* __restrict__ q_maxz, const float* __restrict__ q_mass,
        const int32_t* __restrict__ q_cutoff, const int32_t* __restrict__ q_status,
        const int32_t* __restrict__ draft_tokens, int K, int V, float temp,
        uint64_t seed, int32_t* __restrict__ out_r, int32_t* __restrict__ out_bonus,
        int32_t* __restrict__ out_status){
  __shared__ float sw[WELQ_SAMP_MAX_TOP];
  int lane=threadIdx.x&31;
  if(lane==0){
    int status=0;
    for(int j=0;j<=K;j++) if(p_status[j]!=0) status=1;
    for(int j=0;j<K;j++) if(q_status[j]!=0) status=1;
    int r=K;
    if(status==0){
      for(int j=0;j<K;j++){
        int x=draft_tokens[j];
        float pj=wq_prob_from_desc(logits_m[(size_t)j*V+x], temp,
                                   p_maxz[j], p_mass[j], p_cutoff[j]);
        float qj=wq_prob_from_desc(q_logits[(size_t)j*V+x], temp,
                                   q_maxz[j], q_mass[j], q_cutoff[j]);
        float ratio;
        if(qj>0.f) ratio=fminf(1.0f, pj/qj);
        else ratio=(pj>0.f)?1.0f:0.0f;
        float u=wq_uniform(seed, (uint64_t)j);
        if(u < ratio) continue;
        r=j; break;
      }
      int bonus=-1;
      int row=(r<K)?r:K;
      int cnt=p_count[row];
      float pm=p_mass[row];
      float total=0.f;
      for(int k2=0;k2<cnt;k2++){
        float w;
        int tok=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP+k2];
        if(r<K){
          float pprob=p_supp_w[(size_t)row*WELQ_SAMP_MAX_TOP+k2]/pm;
          float qprob=wq_prob_from_desc(q_logits[(size_t)r*V+tok], temp,
                                        q_maxz[r], q_mass[r], q_cutoff[r]);
          w=pprob-qprob; if(w<0.f) w=0.f;
        } else {
          w=p_supp_w[(size_t)row*WELQ_SAMP_MAX_TOP+k2];
        }
        sw[k2]=w;
        total += w;
      }
      if(total<=0.f){
        status=1;
      } else {
        float u=wq_uniform(seed, 17ull)*total;
        float cum=0.f; int pick=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP];
        for(int k2=0;k2<cnt;k2++){
          cum += sw[k2];
          if(u<=cum){ pick=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP+k2]; break; }
        }
        bonus=pick;
      }
      if(status!=0){ out_r[0]=0; out_bonus[0]=0; out_status[0]=1; }
      else { out_r[0]=r; out_bonus[0]=(bonus<0)?0:bonus; out_status[0]=0; }
    } else {
      out_r[0]=0; out_bonus[0]=0; out_status[0]=1;
    }
  }
}


// exp137 DFlash/DMTP lossless acceptance with mixed proposal distributions:
// positions j < n_q use the stored filtered q descriptor (MTP sampled draft);
// positions j >= n_q use a deterministic delta proposal at draft_tokens[j]
// (q(draft)=1, ratio=min(1,p(draft)/1)=p(draft), residual support excludes draft).
__global__ void __launch_bounds__(32) q4_spec_accept_mixed_kernel(
        const float* __restrict__ logits_m, const float* __restrict__ q_logits,
        const float* __restrict__ p_maxz, const float* __restrict__ p_mass,
        const int32_t* __restrict__ p_cutoff, const int32_t* __restrict__ p_status,
        const int32_t* __restrict__ p_count, const int32_t* __restrict__ p_supp_ids,
        const float* __restrict__ p_supp_w,
        const float* __restrict__ q_maxz, const float* __restrict__ q_mass,
        const int32_t* __restrict__ q_cutoff, const int32_t* __restrict__ q_status,
        const int32_t* __restrict__ draft_tokens, int K, int V, float temp, int n_q,
        uint64_t seed, int32_t* __restrict__ out_r, int32_t* __restrict__ out_bonus,
        int32_t* __restrict__ out_status){
  __shared__ float sw[WELQ_SAMP_MAX_TOP];
  int lane=threadIdx.x&31;
  if(lane==0){
    int status=0;
    for(int j=0;j<=K;j++) if(p_status[j]!=0) status=1;
    for(int j=0;j<n_q && j<K;j++) if(q_status[j]!=0) status=1;
    int r=K;
    if(status==0){
      for(int j=0;j<K;j++){
        int x=draft_tokens[j];
        float pj=wq_prob_from_desc(logits_m[(size_t)j*V+x], temp,
                                   p_maxz[j], p_mass[j], p_cutoff[j]);
        float ratio;
        if(j<n_q){
          float qj=wq_prob_from_desc(q_logits[(size_t)j*V+x], temp,
                                     q_maxz[j], q_mass[j], q_cutoff[j]);
          if(qj>0.f) ratio=fminf(1.0f, pj/qj);
          else ratio=(pj>0.f)?1.0f:0.0f;
        } else {
          // deterministic delta proposal: q(x)=1
          ratio=fminf(1.0f, pj);
        }
        float u=wq_uniform(seed, (uint64_t)j);
        if(u < ratio) continue;
        r=j; break;
      }
      int bonus=-1;
      int row=(r<K)?r:K;
      int cnt=p_count[row];
      float pm=p_mass[row];
      int dx=(r<K)?draft_tokens[r]:-1;
      float total=0.f;
      for(int k2=0;k2<cnt;k2++){
        int tok=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP+k2];
        float w;
        if(r>=K){
          w=p_supp_w[(size_t)row*WELQ_SAMP_MAX_TOP+k2];
        } else if(r<n_q){
          float pprob=p_supp_w[(size_t)row*WELQ_SAMP_MAX_TOP+k2]/pm;
          float qprob=wq_prob_from_desc(q_logits[(size_t)r*V+tok], temp,
                                        q_maxz[r], q_mass[r], q_cutoff[r]);
          w=pprob-qprob; if(w<0.f) w=0.f;
        } else {
          if(tok==dx) w=0.f;
          else w=p_supp_w[(size_t)row*WELQ_SAMP_MAX_TOP+k2]/pm;
        }
        sw[k2]=w;
        total += w;
      }
      if(total<=0.f){
        status=1;
      } else {
        float u=wq_uniform(seed, 17ull)*total;
        float cum=0.f; int pick=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP];
        bool picked=false;
        for(int k2=0;k2<cnt;k2++){
          cum += sw[k2];
          if(u<=cum && sw[k2]>0.f){ pick=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP+k2]; picked=true; break; }
        }
        if(!picked){
          for(int k2=0;k2<cnt;k2++) if(sw[k2]>0.f){ pick=p_supp_ids[(size_t)row*WELQ_SAMP_MAX_TOP+k2]; break; }
        }
        bonus=pick;
      }
      if(status!=0){ out_r[0]=0; out_bonus[0]=0; out_status[0]=1; }
      else { out_r[0]=r; out_bonus[0]=(bonus<0)?0:bonus; out_status[0]=0; }
    } else {
      out_r[0]=0; out_bonus[0]=0; out_status[0]=1;
    }
  }
}


// exp137 DFlash-2 greedy candidate-selector walk (7 rows, top-16 candidates, rank 256).
// Single launch, no per-row host round trips; BF16 codebooks, FP32 gates/scores.
__global__ void __launch_bounds__(256) dflash_selector_walk_kernel(
        const float* __restrict__ gate, const int64_t* __restrict__ ids,
        const float* __restrict__ unary, const float* __restrict__ mass,
        const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
        int32_t* __restrict__ out_ids, float* __restrict__ out_conf,
        const int32_t* __restrict__ meta, int K, int rank){
  int anchor=meta[0];
  int forced_first=meta[1];
  __shared__ int32_t s_ids[7][16];
  __shared__ float s_unary[7][16];
  __shared__ float s_mass[7];
  __shared__ float s_state[256];
  __shared__ float s_score[16];
  __shared__ int32_t s_out[7];
  int tid=threadIdx.x;
  for(int d=0; d<K; d++){
    if(tid<16){
      s_ids[d][tid]=(int32_t)ids[(size_t)d*16+tid];
      s_unary[d][tid]=unary[(size_t)d*16+tid];
    }
    if(tid==0) s_mass[d]=mass[d];
  }
  __syncthreads();
  for(int d=0; d<K; d++){
    int prev=(d==0)?anchor:(int)s_out[d-1];
    if(tid<rank){
      s_state[tid]=b2f(pred_cb[(size_t)prev*rank+tid])*gate[(size_t)d*256+tid];
    }
    __syncthreads();
    if(tid<16){
      const uint16_t* sr=succ_cb+(size_t)s_ids[d][tid]*rank;
      float acc=0.f;
      for(int r=0;r<rank;r++) acc=fmaf(b2f(sr[r]),s_state[r],acc);
      s_score[tid]=s_unary[d][tid]+acc;
    }
    __syncthreads();
    if(tid==0){
      float mx=s_score[0];
      #pragma unroll
      for(int c=1;c<16;c++) if(s_score[c]>mx) mx=s_score[c];
      float sum=0.f;
      #pragma unroll
      for(int c=0;c<16;c++) sum+=expf(s_score[c]-mx);
      int best=0;
      #pragma unroll
      for(int c=1;c<16;c++) if(s_score[c]>s_score[best]) best=c;
      int tok=s_ids[d][best];
      out_conf[d]=(expf(s_score[best]-mx)/sum)*s_mass[d];
      if(d==0 && forced_first>=0) tok=forced_first;
      s_out[d]=tok;
    }
    __syncthreads();
  }
  if(tid<K) out_ids[tid]=s_out[tid];
}


// exp137 DFlash-2 fused BF16-block helpers: gate/up SiLU act, 2048 FWHT, QK norm+RoPE,
// and split-KV BF16-cache attention for the 8-row draft block.
__global__ void __launch_bounds__(256) dflash_gu_act_kernel(
        const float* __restrict__ gu, float* __restrict__ act, int B, int N){
  int i=blockIdx.x*256+threadIdx.x;
  if(i>=B*N) return;
  int row=i/N, col=i-row*N;
  float g=gu[(size_t)row*(2*N)+col];
  float u=gu[(size_t)row*(2*N)+N+col];
  act[i]=siluf(g)*u;
}

__global__ void __launch_bounds__(1024) dflash_fwht2048_kernel(
        const float* __restrict__ in, float* __restrict__ out, int R){
  __shared__ float bufA[2048];
  __shared__ float bufB[2048];
  int row=blockIdx.x, tid=threadIdx.x;
  if(row>=R) return;
  float x0=in[(size_t)row*2048+tid];
  float x1=in[(size_t)row*2048+1024+tid];
  fwht2048_2x1024(x0,x1,bufA,bufB,tid);
  float sc=rsqrtf(2048.0f);
  out[(size_t)row*2048+tid]=x0*sc;
  out[(size_t)row*2048+1024+tid]=x1*sc;
}

// grid=(B, 16+2), block=64.  qkv is [B, stride] float; q offset 0 (16 heads x 128),
// k offset 2048 (2x128), v offset 2304 (2x128).  Writes contiguous q_out [B,16,128],
// k_out/v_out [B,2,128] after RMSNorm and RoPE on q/k.
__global__ void __launch_bounds__(64) dflash_qknorm_rope_kernel(
        const float* __restrict__ qkv, const float* __restrict__ q_norm,
        const float* __restrict__ k_norm, const float* __restrict__ rates,
        const float* __restrict__ places, float* __restrict__ q_out,
        float* __restrict__ k_out, float* __restrict__ v_out,
        int stride, float eps){
  int b=blockIdx.x, hh=blockIdx.y, tid=threadIdx.x;
  bool isq=(hh<16);
  int h=isq? hh : (hh-16);
  const float* in=qkv+(size_t)b*stride+(isq? (size_t)h*128 : (size_t)2048+(size_t)h*128);
  const float* nw=isq? q_norm : k_norm;
  int d0=tid, d1=tid+64;
  float x0=in[d0], x1=in[d1];
  float ss=warp_all_sum(x0*x0+x1*x1);
  __shared__ float sh[2];
  if((tid&31)==0) sh[tid>>5]=ss;
  __syncthreads();
  float rstd=rsqrtf((sh[0]+sh[1])*(1.0f/128.0f)+eps);
  x0=x0*rstd*nw[d0]; x1=x1*rstd*nw[d1];
  float ang=places[b]*rates[tid];
  float c=cosf(ang), sn=sinf(ang);
  float r0=x0*c-x1*sn, r1=x0*sn+x1*c;
  if(isq){
    float* o=q_out+((size_t)b*16+(size_t)h)*128;
    o[d0]=r0; o[d1]=r1;
  } else {
    float* o=k_out+((size_t)b*2+(size_t)h)*128;
    o[d0]=r0; o[d1]=r1;
    const float* vin=qkv+(size_t)b*stride+(size_t)2304+(size_t)h*128;
    float* vo=v_out+((size_t)b*2+(size_t)h)*128;
    vo[d0]=vin[d0]; vo[d1]=vin[d1];
  }
}

__global__ void __launch_bounds__(64) dflash_ctx_kv_kernel(
        const uint16_t* __restrict__ kproj, const uint16_t* __restrict__ vproj,
        const float* __restrict__ k_norm, const float* __restrict__ rates,
        float pos0, uint16_t* __restrict__ kcache, uint16_t* __restrict__ vcache,
        int dst0, int N, int W, float eps){
  int row=blockIdx.x, kh=blockIdx.y, tid=threadIdx.x;
  if(row>=N) return;
  int d0=tid, d1=tid+64;
  const uint16_t* kin=kproj+(size_t)(row*2+kh)*128;
  float x0=b2f(kin[d0]), x1=b2f(kin[d1]);
  float ss=warp_all_sum(x0*x0+x1*x1);
  __shared__ float sh[2];
  if((tid&31)==0) sh[tid>>5]=ss;
  __syncthreads();
  float rstd=rsqrtf((sh[0]+sh[1])*(1.0f/128.0f)+eps);
  x0=x0*rstd*k_norm[d0]; x1=x1*rstd*k_norm[d1];
  float ang=(pos0+(float)row)*rates[tid];
  float c=cosf(ang), sn=sinf(ang);
  uint16_t* ko=kcache+(((size_t)kh*W+dst0+row)*128);
  ko[d0]=f2b(x0*c-x1*sn);
  ko[d1]=f2b(x0*sn+x1*c);
  const uint16_t* vin=vproj+(size_t)(row*2+kh)*128;
  uint16_t* vo=vcache+(((size_t)kh*W+dst0+row)*128);
  vo[d0]=vin[d0]; vo[d1]=vin[d1];
}

// DFlash context+near attention, pass 1: grid=(2 kv heads, 32 context splits),
// block=256 (8 warps; warp t handles the 8 GQA heads of query row t, lane l owns
// head-dim l*4..l*4+3).  Online softmax over the split's context tokens; writes
// unnormalized partial acc [2,32,64,128] and m/l [2,32,64].
__global__ void __launch_bounds__(256) dflash_attn_pass1_kernel(
        const float* __restrict__ q, const uint16_t* __restrict__ kcache,
        const uint16_t* __restrict__ vcache, const int32_t* __restrict__ ctx_valid,
        float* __restrict__ pacc, float* __restrict__ pm, float* __restrict__ pl,
        int W){
  const int B=8,H=16,HD=128,SPLITS=32,SH=8;
  int kh=blockIdx.x, split=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  __shared__ float sQ[64][HD];
  for(int idx=tid; idx<64*HD; idx+=256){
    int qi=idx>>7, d=idx&127;
    int t=qi>>3, sh=qi&7;
    sQ[qi][d]=q[((size_t)t*H+kh*SH+sh)*HD+d];
  }
  __syncthreads();
  int valid=ctx_valid[0];
  if(valid<0) valid=0;
  if(valid>W) valid=W;
  int start=(split*valid)/SPLITS;
  int end=((split+1)*valid)/SPLITS;
  float m[8], l[8], acc[8][4];
  #pragma unroll
  for(int j=0;j<8;j++){
    m[j]=-1e30f; l[j]=0.f;
    #pragma unroll
    for(int r=0;r<4;r++) acc[j][r]=0.f;
  }
  float sc=rsqrtf(128.0f);
  int lane4=lane*4;
  for(int tok=start; tok<end; tok++){
    const uint16_t* kp=kcache+(((size_t)kh*W+tok)*HD+lane4);
    const uint16_t* vp=vcache+(((size_t)kh*W+tok)*HD+lane4);
    float k0=b2f(kp[0]), k1=b2f(kp[1]), k2=b2f(kp[2]), k3=b2f(kp[3]);
    float v0=b2f(vp[0]), v1=b2f(vp[1]), v2=b2f(vp[2]), v3=b2f(vp[3]);
    #pragma unroll
    for(int j=0;j<8;j++){
      const float* qp=sQ[warp*8+j]+lane4;
      float dot=qp[0]*k0+qp[1]*k1+qp[2]*k2+qp[3]*k3;
      dot=warp_all_sum(dot)*sc;
      float mn=fmaxf(m[j],dot);
      float alpha=expf(m[j]-mn);
      float p=expf(dot-mn);
      l[j]=l[j]*alpha+p;
      acc[j][0]=acc[j][0]*alpha+p*v0;
      acc[j][1]=acc[j][1]*alpha+p*v1;
      acc[j][2]=acc[j][2]*alpha+p*v2;
      acc[j][3]=acc[j][3]*alpha+p*v3;
      m[j]=mn;
    }
  }
  int sidx=kh*SPLITS+split;
  #pragma unroll
  for(int j=0;j<8;j++){
    int qi=warp*8+j;
    float* pa=pacc+((size_t)sidx*64+qi)*HD+lane4;
    pa[0]=acc[j][0]; pa[1]=acc[j][1]; pa[2]=acc[j][2]; pa[3]=acc[j][3];
    if(lane==0){ pm[(size_t)sidx*64+qi]=m[j]; pl[(size_t)sidx*64+qi]=l[j]; }
  }
}

// Pass 2: grid=128 (one block per query row*head), block=128 (one thread per dim).
// Combines 32 context splits + causal near block keys [0..row].
__global__ void __launch_bounds__(128) dflash_attn_pass2_kernel(
        const float* __restrict__ q, const float* __restrict__ knear,
        const float* __restrict__ vnear, const float* __restrict__ pacc,
        const float* __restrict__ pm, const float* __restrict__ pl,
        float* __restrict__ out){
  const int H=16,HD=128,SPLITS=32,SH=8,KV=2;
  int b=blockIdx.x, d=threadIdx.x;
  int t=b/H, h=b%H, kh=h/SH, sh=h%SH;
  int qi=t*SH+sh;
  int s0=kh*SPLITS;
  float M=-1e30f;
  for(int sp=0;sp<SPLITS;sp++){
    float mm=pm[(size_t)(s0+sp)*64+qi];
    M=fmaxf(M,mm);
  }
  float L=0.f, ACC=0.f;
  if(M>-1e29f){
    for(int sp=0;sp<SPLITS;sp++){
      int idx=s0+sp;
      float mm=pm[(size_t)idx*64+qi];
      float w=expf(mm-M);
      L += pl[(size_t)idx*64+qi]*w;
      ACC += pacc[((size_t)idx*64+qi)*HD+d]*w;
    }
  }
  float qv=q[((size_t)t*H+h)*HD+d];
  __shared__ float s_red[4];
  __shared__ float s_score;
  int warp=d>>5, lane=d&31;
  float mcur=M, lcur=L, acccur=ACC;
  int nkeys=t+1;
  for(int j=0;j<nkeys;j++){
    float kv=knear[((size_t)j*KV+kh)*HD+d];
    float vv=vnear[((size_t)j*KV+kh)*HD+d];
    float prod=qv*kv;
    prod=warp_sum_down(prod);
    if(lane==0) s_red[warp]=prod;
    __syncthreads();
    if(d==0) s_score=(s_red[0]+s_red[1]+s_red[2]+s_red[3])*rsqrtf(128.0f);
    __syncthreads();
    float dot=s_score;
    float mn=fmaxf(mcur,dot);
    float alpha=expf(mcur-mn);
    float pp=expf(dot-mn);
    lcur=lcur*alpha+pp;
    acccur=acccur*alpha+pp*vv;
    mcur=mn;
  }
  out[((size_t)t*H+h)*HD+d]=acccur/lcur;
}

// exp137 DFlash-2 small helper kernels: fused RMSNorm and grouped dynamic conv.
__global__ void __launch_bounds__(256) dflash_rmsnorm_kernel(
        const float* __restrict__ x, const float* __restrict__ w,
        float* __restrict__ out, int rows, int H, float eps){
  int row=blockIdx.x, tid=threadIdx.x;
  const float* xr=x+(size_t)row*H;
  float ss=0.f;
  for(int i=tid;i<H;i+=256){ float v=xr[i]; ss=fmaf(v,v,ss); }
  __shared__ float sh[8];
  ss=warp_sum_down(ss);
  if((tid&31)==0) sh[tid>>5]=ss;
  __syncthreads();
  if(tid<8){
    float v=sh[tid];
    #pragma unroll
    for(int off=4;off>0;off>>=1) v+=__shfl_down(v,off);
    if(tid==0) sh[0]=rsqrtf(v/(float)H+eps);
  }
  __syncthreads();
  float rstd=sh[0];
  float* orow=out+(size_t)row*H;
  for(int i=tid;i<H;i+=256) orow[i]=xr[i]*rstd*w[i];
}

__global__ void __launch_bounds__(256) dflash_conv_kernel(
        const float* __restrict__ x, const float* __restrict__ delta,
        const float* __restrict__ base, const float* __restrict__ residual,
        float* __restrict__ out, int rows, int H, int gsize, int ngroups,
        int kind, int has_res){
  int idx=blockIdx.x*256+threadIdx.x;
  if(idx>=rows*H) return;
  int row=idx/H, col=idx%H, g=col/gsize;
  float cur=x[idx];
  float prev=(row>0)? x[idx-H] : 0.f;
  int dbase=((row*2+kind)*2)*ngroups+g;
  float t0=base[((kind*2+0)*H)+col] + delta[dbase];
  float t1=base[((kind*2+1)*H)+col] + delta[dbase+ngroups];
  float v=t0*cur+t1*prev;
  out[idx]=has_res ? (residual[idx]+v) : v;
}

__global__ void __launch_bounds__(1024) logit_maxprob_kernel(const float* __restrict__ logits,
        int V, float* __restrict__ out){
  __shared__ float sm[32], ss[32];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  float lm=-3.0e38f, ls=0.f;
  for(int i=tid;i<V;i+=1024){
    float z=logits[i];
    if(z>lm){ ls=ls*expf(lm-z)+1.f; lm=z; }
    else ls+=expf(z-lm);
  }
  for(int off=16;off>0;off>>=1){
    float om=__shfl_xor(lm,off), os=__shfl_xor(ls,off);
    float nm=fmaxf(lm,om);
    float ns=ls*expf(lm-nm)+os*expf(om-nm);
    lm=nm; ls=ns;
  }
  if(lane==0){ sm[warp]=lm; ss[warp]=ls; }
  __syncthreads();
  if(warp==0){
    float m=(lane<32)?sm[lane]:-3.0e38f;
    float s=(lane<32)?ss[lane]:0.f;
    for(int off=16;off>0;off>>=1){
      float om=__shfl_xor(m,off), os=__shfl_xor(s,off);
      float nm=fmaxf(m,om);
      float ns=s*expf(m-nm)+os*expf(om-nm);
      m=nm; s=ns;
    }
    if(lane==0) out[0]=1.0f/s;
  }
}

// ================= host launchers =================
static inline hipStream_t cur_stream(){ return at::cuda::getCurrentCUDAStream().stream(); }

void launch_embed(torch::Tensor emb, torch::Tensor tok, torch::Tensor h, int64_t Hdim){
  int n=(int)(4*Hdim); embed_repeat_kernel<<<(n+255)/256,256,0,cur_stream()>>>(
    (const uint16_t*)emb.data_ptr(), (const int32_t*)tok.data_ptr(), h.data_ptr<float>(), (int)Hdim);
}
void launch_add_streams_broadcast(torch::Tensor h, torch::Tensor e, int64_t N, int64_t HC){
  add_streams_broadcast_kernel<<<(int)((N+255)/256),256,0,cur_stream()>>>(
    h.data_ptr<float>(), e.data_ptr<float>(), (int)N, (int)HC);
}
void launch_gemv_bf16_4stream(torch::Tensor x, torch::Tensor W, torch::Tensor y, int64_t N){
  int n=(int)N;
  gemv_bf16_4stream_kernel<<<(n+7)/8,256,0,cur_stream()>>>(x.data_ptr<float>(),
      (const uint16_t*)W.data_ptr(),y.data_ptr<float>(),n);
}
void launch_gemv_bf16_4stream_bias(torch::Tensor x, torch::Tensor W, torch::Tensor bias,
    torch::Tensor y, int64_t N){
  int n=(int)N;
  gemv_bf16_4stream_bias_kernel<<<(n+15)/16,256,0,cur_stream()>>>(x.data_ptr<float>(),
      (const uint16_t*)W.data_ptr(),bias.data_ptr<float>(),y.data_ptr<float>(),n);
}
void launch_mtp_fc_embed_rms(torch::Tensor emb, torch::Tensor tok, torch::Tensor norm_w,
    torch::Tensor W, torch::Tensor out, int64_t N, double eps){
  int n=(int)N;
  mtp_fc_embed_rms_kernel<<<(n+7)/8,256,0,cur_stream()>>>((const uint16_t*)emb.data_ptr(),
      tok.data_ptr<int32_t>(),(const uint16_t*)norm_w.data_ptr(),
      (const uint16_t*)W.data_ptr(),out.data_ptr<float>(),(float)eps,n);
}
void launch_embed_engram_v2(torch::Tensor emb, torch::Tensor tok, torch::Tensor h, int64_t Hdim,
    torch::Tensor rows, torch::Tensor pair0, torch::Tensor pair1, torch::Tensor H128, torch::Tensor out){
  embed_engram_kernel<1><<<48,256,0,cur_stream()>>>( (const uint16_t*)emb.data_ptr(),tok.data_ptr<int32_t>(),
    h.data_ptr<float>(),(int)Hdim,rows.data_ptr<uint8_t>(),pair0.data_ptr<float>(),pair1.data_ptr<float>(),
    H128.data_ptr<float>(),out.data_ptr<float>());
}
void launch_embed_engram_v1(torch::Tensor emb, torch::Tensor tok, torch::Tensor h, int64_t Hdim,
    torch::Tensor rows, torch::Tensor levels, torch::Tensor H128, torch::Tensor out){
  embed_engram_kernel<0><<<48,256,0,cur_stream()>>>((const uint16_t*)emb.data_ptr(),tok.data_ptr<int32_t>(),
    h.data_ptr<float>(),(int)Hdim,rows.data_ptr<uint8_t>(),levels.data_ptr<float>(),levels.data_ptr<float>(),
    H128.data_ptr<float>(),out.data_ptr<float>());
}
void launch_gemv_bf16_dual(torch::Tensor x, torch::Tensor W0, torch::Tensor y0, int64_t M0,
    torch::Tensor W1, torch::Tensor y1, int64_t M1, int64_t N){
  int nb=(int)(((M0+15)/16)+((M1+15)/16));
  gemv_bf16_dual_warprow2_kernel<<<nb,256,0,cur_stream()>>>(x.data_ptr<float>(),
    (const uint16_t*)W0.data_ptr(),y0.data_ptr<float>(),(int)M0,
    (const uint16_t*)W1.data_ptr(),y1.data_ptr<float>(),(int)M1,(int)N);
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
    if(epi==0 && N%256==0 && M>=16){
      dim3 g((int)((M+15)/16));
      gemv_bf16_warprow2_kernel<0><<<g,256,0,st>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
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
}
void launch_hc_down_split(torch::Tensor x, torch::Tensor W, torch::Tensor y, torch::Tensor inj, int64_t M0, int64_t N){
  int total=(int)(M0+4);
  int grid=(total+3)/4;
  hc_down_split_kernel<<<grid,256,0,cur_stream()>>>(x.data_ptr<float>(),(const uint16_t*)W.data_ptr(),
    y.data_ptr<float>(),inj.data_ptr<float>(),(int)M0,(int)N);
}
void launch_prewht(torch::Tensor x, torch::Tensor din, torch::Tensor out, int64_t N, int64_t blk){
  const float* dp = din.numel()? (const float*)din.data_ptr<float>() : nullptr;
  if(N==4096 && blk==2048){
    prewht_split_kernel<<<2,1024,0,cur_stream()>>>(x.data_ptr<float>(),dp,out.data_ptr<float>());
  } else {
    prewht_kernel<<<1,1024,(size_t)N*sizeof(float),cur_stream()>>>(x.data_ptr<float>(),dp,out.data_ptr<float>(),(int)N,(int)blk);
  }
}
void launch_act_prewht512(torch::Tensor gate, torch::Tensor up, torch::Tensor din, torch::Tensor out){
  act_prewht512_kernel<<<1,512,0,cur_stream()>>>(gate.data_ptr<float>(),up.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>());
}
void launch_gate_prewht4096(torch::Tensor attn, torch::Tensor gate, torch::Tensor din, torch::Tensor out){
  gate_prewht4096_split_kernel<<<2,1024,0,cur_stream()>>>(attn.data_ptr<float>(),gate.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>());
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
void launch_hc_prep_fused(torch::Tensor h, torch::Tensor nw, torch::Tensor down_comb, torch::Tensor up_w,
    torch::Tensor din, torch::Tensor hc_normed, torch::Tensor hc_w, torch::Tensor hc_up,
    torch::Tensor mixed, torch::Tensor xrot, torch::Tensor inj,
    torch::Tensor npart, torch::Tensor bc, torch::Tensor bg, int64_t has_inject, double eps){
  const float* dp = din.numel()? (const float*)din.data_ptr<float>() : nullptr;
  hc_prep_fused_kernel<<<64,1024,0,cur_stream()>>>(h.data_ptr<float>(),(const uint16_t*)nw.data_ptr(),
    (const uint16_t*)down_comb.data_ptr(),(const uint16_t*)up_w.data_ptr(),dp,
    hc_normed.data_ptr<float>(),hc_w.data_ptr<float>(),hc_up.data_ptr<float>(),mixed.data_ptr<float>(),
    xrot.data_ptr<float>(),inj.data_ptr<float>(),npart.data_ptr<float>(),
    bc.data_ptr<int>(),bg.data_ptr<int>(),(int)has_inject,(float)eps);
}
void launch_hc_norm_down_fused(torch::Tensor h, torch::Tensor nw, torch::Tensor down_comb,
    torch::Tensor hc_normed, torch::Tensor hc_w, torch::Tensor inj, int64_t has_inject, double eps){
  hc_norm_down_fused_kernel<<<32,1024,0,cur_stream()>>>(h.data_ptr<float>(),(const uint16_t*)nw.data_ptr(),
    (const uint16_t*)down_comb.data_ptr(),hc_normed.data_ptr<float>(),hc_w.data_ptr<float>(),
    inj.data_ptr<float>(),(int)has_inject,(float)eps);
}
void launch_mlp_shared_epi_act(torch::Tensor p0, torch::Tensor s0, torch::Tensor p1, torch::Tensor s1,
    torch::Tensor dout512, torch::Tensor din512, torch::Tensor xrot, int64_t sk0, int64_t sk1){
  mlp_shared_epi_act_kernel<<<1,512,0,cur_stream()>>>(p0.data_ptr<float>(),s0.data_ptr<float>(),
    p1.data_ptr<float>(),s1.data_ptr<float>(),dout512.data_ptr<float>(),din512.data_ptr<float>(),
    xrot.data_ptr<float>(),(int)sk0,(int)sk1);
}
void launch_gdn_epi2_convba(torch::Tensor pqkv, torch::Tensor suqkv, torch::Tensor dqkv,
    torch::Tensor yqkv, int64_t skq, torch::Tensor pz, torch::Tensor suz, torch::Tensor dz,
    torch::Tensor yz, int64_t skz, torch::Tensor conv_w, torch::Tensor conv_state,
    torch::Tensor conv_out, torch::Tensor mixed, torch::Tensor ba_w, torch::Tensor ba_out){
  gdn_epi2_convba_kernel<<<96,256,0,cur_stream()>>>(pqkv.data_ptr<float>(),suqkv.data_ptr<float>(),
    dqkv.data_ptr<float>(),yqkv.data_ptr<float>(),(int)skq,pz.data_ptr<float>(),suz.data_ptr<float>(),
    dz.data_ptr<float>(),yz.data_ptr<float>(),(int)skz,(const uint16_t*)conv_w.data_ptr(),
    conv_state.data_ptr<float>(),conv_out.data_ptr<float>(),mixed.data_ptr<float>(),
    (const uint16_t*)ba_w.data_ptr(),ba_out.data_ptr<float>());
}
void launch_gdn_conv_ba(torch::Tensor x, torch::Tensor w, torch::Tensor state, torch::Tensor out,
    torch::Tensor mixed, torch::Tensor ba_w, torch::Tensor ba_out, int64_t C){
  gdn_conv_ba_fused_kernel<<<32,256,0,cur_stream()>>>(x.data_ptr<float>(),(const uint16_t*)w.data_ptr(),
    state.data_ptr<float>(),out.data_ptr<float>(),mixed.data_ptr<float>(),
    (const uint16_t*)ba_w.data_ptr(),ba_out.data_ptr<float>(),(int)C);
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
void launch_engram_v2_decode(torch::Tensor rows, torch::Tensor pair0, torch::Tensor pair1, torch::Tensor H, torch::Tensor out){
  engram_v2_decode_kernel<<<16,128,0,cur_stream()>>>(rows.data_ptr<uint8_t>(),pair0.data_ptr<float>(),
    pair1.data_ptr<float>(),H.data_ptr<float>(),out.data_ptr<float>());
}
void launch_gemv_int8(torch::Tensor x, torch::Tensor q, torch::Tensor scales, torch::Tensor y, int64_t M, int64_t N){
  gemv_int8_kernel<<<(int)((M+7)/8),256,0,cur_stream()>>>(x.data_ptr<float>(),q.data_ptr<int8_t>(),
    (const uint16_t*)scales.data_ptr(),y.data_ptr<float>(),(int)M,(int)N);
}
void launch_moe_gateup_split_off(torch::Tensor packed, torch::Tensor off,
    torch::Tensor sv, torch::Tensor xrot, torch::Tensor ids, torch::Tensor rate_of,
    torch::Tensor part, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  dim3 g(8,8); hipStream_t st=cur_stream();
  if(tb_mode==2){
    moe_gateup_split_off_kernel<2><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      ids.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),
      (const float*)lut7.data_ptr(),(const float*)lut10.data_ptr(),(int)tb_mode);
  } else {
    moe_gateup_split_off_kernel<0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      ids.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),
      (const float*)lut7.data_ptr(),(const float*)lut10.data_ptr(),(int)tb_mode);
  }
}

void launch_moe_down_fast_off(torch::Tensor packed, torch::Tensor off,
    torch::Tensor su, torch::Tensor dout, torch::Tensor xr_down, torch::Tensor ids,
    torch::Tensor wts, torch::Tensor rate_of, torch::Tensor ypart,
    torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  dim3 g(8,8); hipStream_t st=cur_stream();
  if(tb_mode==2){
    moe_down_fast_off_kernel<2><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
      xr_down.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  } else {
    moe_down_fast_off_kernel<0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
      xr_down.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  }
}


void launch_moe_gateup_split_off_n(torch::Tensor packed, torch::Tensor off,
    torch::Tensor sv, torch::Tensor xrot, torch::Tensor ids, torch::Tensor rate_of,
    torch::Tensor part, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode, int64_t n_ae){
  dim3 g(8, (unsigned)n_ae); hipStream_t st=cur_stream();
  if(tb_mode==2)
    moe_gateup_split_off_kernel<2><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      ids.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),
      (const float*)lut7.data_ptr(),(const float*)lut10.data_ptr(),(int)tb_mode);
  else
    moe_gateup_split_off_kernel<0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      ids.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),
      (const float*)lut7.data_ptr(),(const float*)lut10.data_ptr(),(int)tb_mode);
}
void launch_moe_down_fast_off_n(torch::Tensor packed, torch::Tensor off,
    torch::Tensor su, torch::Tensor dout, torch::Tensor xr_down, torch::Tensor ids,
    torch::Tensor wts, torch::Tensor rate_of, torch::Tensor ypart,
    torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode, int64_t n_ae){
  dim3 g(8, (unsigned)n_ae); hipStream_t st=cur_stream();
  if(tb_mode==2)
    moe_down_fast_off_kernel<2><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
      xr_down.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  else
    moe_down_fast_off_kernel<0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
      xr_down.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
}
void launch_moe_gateup_epi_prep_n(torch::Tensor part, torch::Tensor gu_su, torch::Tensor dn_sv,
    torch::Tensor dout1024, torch::Tensor din512, torch::Tensor ids, torch::Tensor y_gu,
    torch::Tensor xr_down, int64_t n_ae){
  moe_gateup_epi_prep_kernel<<<(int)n_ae,512,0,cur_stream()>>>(part.data_ptr<float>(),
    gu_su.data_ptr<float>(),dn_sv.data_ptr<float>(),dout1024.data_ptr<float>(),
    din512.data_ptr<float>(),ids.data_ptr<int32_t>(),y_gu.data_ptr<float>(),xr_down.data_ptr<float>());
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
void launch_gdn_recurrent2(torch::Tensor qkv, torch::Tensor z, torch::Tensor b, torch::Tensor a,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw, torch::Tensor state, torch::Tensor out, double eps){
  gdn_recurrent2_kernel<<<32,256,0,cur_stream()>>>(qkv.data_ptr<float>(),z.data_ptr<float>(),b.data_ptr<float>(),a.data_ptr<float>(),
    (const uint16_t*)A_log.data_ptr(),(const uint16_t*)dt_bias.data_ptr(),(const uint16_t*)nw.data_ptr(),
    state.data_ptr<float>(),out.data_ptr<float>(),(float)eps);
}
void launch_gdn_conv_rollback(torch::Tensor xp, torch::Tensor wp, torch::Tensor sinp,
    torch::Tensor soutp, torch::Tensor outp, int64_t C, int64_t c){
  int nl=(int)sinp.numel();
  dim3 g((int)((C+255)/256), nl);
  gdn_conv_rollback_kernel<<<g,256,0,cur_stream()>>>(
    (const uint64_t*)xp.data_ptr<int64_t>(), (const uint64_t*)wp.data_ptr<int64_t>(),
    (const uint64_t*)sinp.data_ptr<int64_t>(), (const uint64_t*)soutp.data_ptr<int64_t>(),
    (const uint64_t*)outp.data_ptr<int64_t>(), (int)C, (int)c);
}
void launch_gdn_recurrent_rollback(torch::Tensor qkvp, torch::Tensor bap,
    torch::Tensor alogp, torch::Tensor dtbp, torch::Tensor sinp,
    torch::Tensor soutp, double eps, int64_t c){
  int nl=(int)sinp.numel();
  dim3 g(32, nl);
  gdn_recurrent_rollback_kernel<<<g,256,0,cur_stream()>>>(
    (const uint64_t*)qkvp.data_ptr<int64_t>(), (const uint64_t*)bap.data_ptr<int64_t>(),
    (const uint64_t*)alogp.data_ptr<int64_t>(), (const uint64_t*)dtbp.data_ptr<int64_t>(),
    (const uint64_t*)sinp.data_ptr<int64_t>(), (const uint64_t*)soutp.data_ptr<int64_t>(),
    (int)c, (float)eps);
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
  #define DINSTTB(SK,TB) if(splitk==SK && tb_mode==TB){ \
     dim3 g((int)(M/256),(int)SK); \
     dense_col256_kernel<8,8,10,8,SK,TB><<<g,256,0,st>>>((const uint32_t*)packed.data_ptr(),sup,xp,svp,dp,(SK==1?yp:pp),(int)M,(int)N,lp,(int)tb_mode); \
     if(SK>1){ dense_epilogue_kernel<<<(int)((M+127)/128),128,0,st>>>(pp,sup,dp,yp,(int)M,(int)SK); } return; }
  #define DINST(SK) DINSTTB(SK,0) DINSTTB(SK,2)
  DINST(1); DINST(4); DINST(8); DINST(16);
  #undef DINST
  #undef DINSTTB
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
void launch_moe_gateup_split(torch::Tensor packed, torch::Tensor off, torch::Tensor sv,
    torch::Tensor xrot, torch::Tensor router_logits, torch::Tensor out_ids, torch::Tensor out_wts,
    torch::Tensor rate_of, torch::Tensor part, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  dim3 g(8,8); hipStream_t st=cur_stream();
  if(tb_mode==2){
    moe_gateup_split_mixed_kernel<2><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      router_logits.data_ptr<float>(),out_ids.data_ptr<int32_t>(),out_wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  } else {
    moe_gateup_split_mixed_kernel<0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      router_logits.data_ptr<float>(),out_ids.data_ptr<int32_t>(),out_wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  }
}
void launch_mlp_moe_gateup_split(torch::Tensor p0, torch::Tensor s0, torch::Tensor p1, torch::Tensor s1,
    torch::Tensor dout512, torch::Tensor din512, torch::Tensor xrot_act, int64_t sk0, int64_t sk1,
    torch::Tensor packed, torch::Tensor off, torch::Tensor sv, torch::Tensor xrot,
    torch::Tensor router_logits, torch::Tensor out_ids, torch::Tensor out_wts, torch::Tensor rate_of,
    torch::Tensor part, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* lp7=(const float*)lut7.data_ptr(); const float* lp10=(const float*)lut10.data_ptr();
  if(tb_mode==2){
    mlp_moe_gateup_split_kernel<2><<<65,512,0,st>>>(p0.data_ptr<float>(),s0.data_ptr<float>(),
      p1.data_ptr<float>(),s1.data_ptr<float>(),dout512.data_ptr<float>(),din512.data_ptr<float>(),
      xrot_act.data_ptr<float>(),(int)sk0,(int)sk1,(const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      router_logits.data_ptr<float>(),out_ids.data_ptr<int32_t>(),out_wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),lp7,lp10,(int)tb_mode);
  } else {
    mlp_moe_gateup_split_kernel<0><<<65,512,0,st>>>(p0.data_ptr<float>(),s0.data_ptr<float>(),
      p1.data_ptr<float>(),s1.data_ptr<float>(),dout512.data_ptr<float>(),din512.data_ptr<float>(),
      xrot_act.data_ptr<float>(),(int)sk0,(int)sk1,(const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),sv.data_ptr<float>(),xrot.data_ptr<float>(),
      router_logits.data_ptr<float>(),out_ids.data_ptr<int32_t>(),out_wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),part.data_ptr<float>(),lp7,lp10,(int)tb_mode);
  }
}
void launch_moe_gateup_epi_prep(torch::Tensor part, torch::Tensor gu_su, torch::Tensor dn_sv,
    torch::Tensor dout1024, torch::Tensor din512, torch::Tensor ids, torch::Tensor y_gu, torch::Tensor xr_down){
  moe_gateup_epi_prep_kernel<<<8,512,0,cur_stream()>>>(part.data_ptr<float>(),gu_su.data_ptr<float>(),
    dn_sv.data_ptr<float>(),dout1024.data_ptr<float>(),din512.data_ptr<float>(),
    ids.data_ptr<int32_t>(),y_gu.data_ptr<float>(),xr_down.data_ptr<float>());
}
void launch_moe_down_fast(torch::Tensor packed, torch::Tensor off, torch::Tensor su,
    torch::Tensor dout, torch::Tensor xr_down, torch::Tensor ids, torch::Tensor wts,
    torch::Tensor rate_of, torch::Tensor ypart, torch::Tensor lut7, torch::Tensor lut10, int64_t tb_mode){
  dim3 g(8,8); hipStream_t st=cur_stream();
  if(tb_mode==2){
    moe_down_fast_mixed_kernel<2><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
      xr_down.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  } else {
    moe_down_fast_mixed_kernel<0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),
      xr_down.data_ptr<float>(),ids.data_ptr<int32_t>(),wts.data_ptr<float>(),
      rate_of.data_ptr<int8_t>(),ypart.data_ptr<float>(),(const float*)lut7.data_ptr(),
      (const float*)lut10.data_ptr(),(int)tb_mode);
  }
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
void launch_qsa_select(torch::Tensor qidx, torch::Tensor gk, torch::Tensor scores, torch::Tensor pos,
    torch::Tensor sel, int64_t maxg, torch::Tensor bc, torch::Tensor bg){
  hipStream_t st=cur_stream();
  int ns=(int)((maxg+255)/256); if(ns<1) ns=1;
  if(maxg<=2056){
    qsa_select_fused_kernel<<<ns,256,0,st>>>(scores.data_ptr<float>(),qidx.data_ptr<float>(),
      gk.data_ptr<float>(),pos.data_ptr<int32_t>(),sel.data_ptr<int32_t>(),(int)maxg,
      bc.data_ptr<int>(),bg.data_ptr<int>());
  } else {
    int nsw=(int)((maxg+7)/8); if(nsw<1) nsw=1; if(nsw>2048) nsw=2048;
    qsa_scores_kernel<<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
    qsa_select_sort_kernel<<<1,1024,0,st>>>(scores.data_ptr<float>(),pos.data_ptr<int32_t>(),sel.data_ptr<int32_t>(),(int)maxg,(int)maxg);
  }
}
void launch_qsa_select_m(torch::Tensor qidx, torch::Tensor gk, torch::Tensor scores, torch::Tensor pos,
    torch::Tensor sel, int64_t maxg, int64_t M){
  hipStream_t st=cur_stream();
  int nsw=(int)((maxg+7)/8); if(nsw<1) nsw=1; if(nsw>2048) nsw=2048;
  int mm=(int)M;
  if(mm==2){
    qsa_scores_m_kernel<2><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else if(mm==3){
    qsa_scores_m_kernel<3><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else if(mm==4){
    qsa_scores_m_kernel<4><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else if(mm==5){
    qsa_scores_m_kernel<5><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else if(mm==6){
    qsa_scores_m_kernel<6><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else if(mm==7){
    qsa_scores_m_kernel<7><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else if(mm==8){
    qsa_scores_m_kernel<8><<<nsw,256,0,st>>>(qidx.data_ptr<float>(),gk.data_ptr<float>(),pos.data_ptr<int32_t>(),scores.data_ptr<float>(),(int)maxg);
  } else {
    TORCH_CHECK(false,"bad M");
  }
  qsa_select_sort_kernel<<<mm,1024,0,st>>>(scores.data_ptr<float>(),pos.data_ptr<int32_t>(),sel.data_ptr<int32_t>(),(int)maxg,(int)maxg);
}
void launch_qsa_attn_pass1(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor sel, torch::Tensor pos, torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t kv_mode){
  hipStream_t st=cur_stream();
  if(kv_mode==0){
    qsa_attn_pass1_mode_kernel<0><<<64,256,0,st>>>(qbuf.data_ptr<float>(),(const void*)kc.data_ptr(),
      (const void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),sel.data_ptr<int32_t>(),
      pos.data_ptr<int32_t>(),pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>());
  } else if(kv_mode==1){
    qsa_attn_pass1_mode_kernel<1><<<64,256,0,st>>>(qbuf.data_ptr<float>(),(const void*)kc.data_ptr(),
      (const void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),sel.data_ptr<int32_t>(),
      pos.data_ptr<int32_t>(),pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>());
  } else if(kv_mode==2){
    qsa_attn_pass1_mode_kernel<2><<<64,256,0,st>>>(qbuf.data_ptr<float>(),(const void*)kc.data_ptr(),
      (const void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),sel.data_ptr<int32_t>(),
      pos.data_ptr<int32_t>(),pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>());
  } else {
    qsa_attn_pass1_mode_kernel<3><<<64,256,0,st>>>(qbuf.data_ptr<float>(),(const void*)kc.data_ptr(),
      (const void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),sel.data_ptr<int32_t>(),
      pos.data_ptr<int32_t>(),pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>());
  }
}
void launch_qsa_attn_pass1_m(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor sel, torch::Tensor pos,
    torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t kv_mode, int64_t M){
  hipStream_t st=cur_stream(); dim3 g(64,(int)M);
  #define QAP_M(KV_) qsa_attn_pass1_m_kernel<KV_><<<g,256,0,st>>>(qbuf.data_ptr<float>(),(const void*)kc.data_ptr(), \
      (const void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),sel.data_ptr<int32_t>(), \
      pos.data_ptr<int32_t>(),pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>());
  if(kv_mode==0){ QAP_M(0) } else if(kv_mode==1){ QAP_M(1) } else if(kv_mode==2){ QAP_M(2) } else { QAP_M(3) }
  #undef QAP_M
}
void launch_qsa_epi3_idx(torch::Tensor p0, torch::Tensor s0, torch::Tensor d0,
    torch::Tensor y0, int64_t sk0, torch::Tensor p1, torch::Tensor s1, torch::Tensor d1,
    torch::Tensor y1, int64_t sk1, torch::Tensor p2, torch::Tensor s2, torch::Tensor d2,
    torch::Tensor y2, int64_t sk2, torch::Tensor mixed, torch::Tensor idx_q,
    torch::Tensor idx_scales, torch::Tensor qk_out){
  qsa_epi3_idx_kernel<<<72,512,0,cur_stream()>>>(p0.data_ptr<float>(),s0.data_ptr<float>(),
    d0.data_ptr<float>(),y0.data_ptr<float>(),(int)sk0,p1.data_ptr<float>(),s1.data_ptr<float>(),
    d1.data_ptr<float>(),y1.data_ptr<float>(),(int)sk1,p2.data_ptr<float>(),s2.data_ptr<float>(),
    d2.data_ptr<float>(),y2.data_ptr<float>(),(int)sk2,mixed.data_ptr<float>(),
    idx_q.data_ptr<int8_t>(),(const uint16_t*)idx_scales.data_ptr(),qk_out.data_ptr<float>());
}
void launch_qsa_post_fused(torch::Tensor qproj, torch::Tensor qw, torch::Tensor kproj,
    torch::Tensor vproj, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor qbuf, torch::Tensor gatebuf, torch::Tensor qk_out, torch::Tensor qln,
    torch::Tensor kln, torch::Tensor qidx, torch::Tensor tail, torch::Tensor gk,
    double eps, int64_t kv_mode){
  hipStream_t st=cur_stream();
  if(kv_mode==0){
    qsa_post_fused_kernel<0><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,1,nullptr,nullptr,nullptr,nullptr,0,0);
  } else if(kv_mode==1){
    qsa_post_fused_kernel<1><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,1,nullptr,nullptr,nullptr,nullptr,0,0);
  } else if(kv_mode==2){
    qsa_post_fused_kernel<2><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,1,nullptr,nullptr,nullptr,nullptr,0,0);
  } else {
    qsa_post_fused_kernel<3><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,1,nullptr,nullptr,nullptr,nullptr,0,0);
  }
}
void launch_qsa_post_fused_nogk(torch::Tensor qproj, torch::Tensor qw, torch::Tensor kproj,
    torch::Tensor vproj, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor qbuf, torch::Tensor gatebuf, torch::Tensor qk_out, torch::Tensor qln,
    torch::Tensor kln, torch::Tensor qidx, torch::Tensor tail, torch::Tensor gk,
    double eps, int64_t kv_mode){
  hipStream_t st=cur_stream();
  if(kv_mode==0){
    qsa_post_fused_kernel<0><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,0,nullptr,nullptr,nullptr,nullptr,0,0);
  } else if(kv_mode==1){
    qsa_post_fused_kernel<1><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,0,nullptr,nullptr,nullptr,nullptr,0,0);
  } else if(kv_mode==2){
    qsa_post_fused_kernel<2><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,0,nullptr,nullptr,nullptr,nullptr,0,0);
  } else {
    qsa_post_fused_kernel<3><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(),
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,0,nullptr,nullptr,nullptr,nullptr,0,0);
  }
}

void launch_qsa_post_fused_tier(torch::Tensor qproj, torch::Tensor qw, torch::Tensor kproj,
    torch::Tensor vproj, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor qbuf, torch::Tensor gatebuf, torch::Tensor qk_out, torch::Tensor qln,
    torch::Tensor kln, torch::Tensor qidx, torch::Tensor tail, torch::Tensor gk,
    double eps, int64_t kv_mode, torch::Tensor kh, torch::Tensor vh,
    torch::Tensor ksh, torch::Tensor vsh, int64_t sink, int64_t ring){
  hipStream_t st=cur_stream();
  #define QPT(KV_) qsa_post_fused_kernel<KV_><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(), \
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(), \
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(), \
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(), \
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(), \
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(), \
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,1, \
      (void*)kh.data_ptr(),(void*)vh.data_ptr(),(uint16_t*)ksh.data_ptr(),(uint16_t*)vsh.data_ptr(), \
      (int)sink,(int)ring);
  if(kv_mode==0){ QPT(0) } else if(kv_mode==1){ QPT(1) } else if(kv_mode==2){ QPT(2) } else { QPT(3) }
  #undef QPT
}
void launch_qsa_post_fused_nogk_tier(torch::Tensor qproj, torch::Tensor qw, torch::Tensor kproj,
    torch::Tensor vproj, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor qbuf, torch::Tensor gatebuf, torch::Tensor qk_out, torch::Tensor qln,
    torch::Tensor kln, torch::Tensor qidx, torch::Tensor tail, torch::Tensor gk,
    double eps, int64_t kv_mode, torch::Tensor kh, torch::Tensor vh,
    torch::Tensor ksh, torch::Tensor vsh, int64_t sink, int64_t ring){
  hipStream_t st=cur_stream();
  #define QPN(KV_) qsa_post_fused_kernel<KV_><<<23,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(), \
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(), \
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(), \
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(), \
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(), \
      (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx.data_ptr<float>(), \
      tail.data_ptr<float>(),gk.data_ptr<float>(),(float)eps,0, \
      (void*)kh.data_ptr(),(void*)vh.data_ptr(),(uint16_t*)ksh.data_ptr(),(uint16_t*)vsh.data_ptr(), \
      (int)sink,(int)ring);
  if(kv_mode==0){ QPN(0) } else if(kv_mode==1){ QPN(1) } else if(kv_mode==2){ QPN(2) } else { QPN(3) }
  #undef QPN
}
void launch_qsa_tail_replay(torch::Tensor raw_full, torch::Tensor tail, torch::Tensor group_keys,
    torch::Tensor kln_w, torch::Tensor cos_tab, torch::Tensor sin_tab, torch::Tensor pos_buf,
    int64_t c, double eps){
  qsa_tail_replay_kernel<<<1,128,0,cur_stream()>>>(raw_full.data_ptr<float>(),tail.data_ptr<float>(),
      group_keys.data_ptr<float>(),(const uint16_t*)kln_w.data_ptr(),cos_tab.data_ptr<float>(),
      sin_tab.data_ptr<float>(),pos_buf.data_ptr<int32_t>(),(int)c,(float)eps);
}

void launch_qsa_prep_fused(torch::Tensor qproj, torch::Tensor qw, torch::Tensor kproj, torch::Tensor vproj,
    torch::Tensor kw, torch::Tensor cos, torch::Tensor sin, torch::Tensor pos,
    torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor mixed, torch::Tensor idx_q, torch::Tensor idx_scales,
    torch::Tensor qbuf, torch::Tensor gatebuf, torch::Tensor qk_out, double eps, int64_t kv_mode){
  hipStream_t st=cur_stream();
  if(kv_mode==0){
    qsa_prep_fused_kernel<0><<<98,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      mixed.data_ptr<float>(),idx_q.data_ptr<int8_t>(),(const uint16_t*)idx_scales.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),(float)eps);
  } else if(kv_mode==1){
    qsa_prep_fused_kernel<1><<<98,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      mixed.data_ptr<float>(),idx_q.data_ptr<int8_t>(),(const uint16_t*)idx_scales.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),(float)eps);
  } else {
    qsa_prep_fused_kernel<2><<<98,256,0,st>>>(qproj.data_ptr<float>(),(const uint16_t*)qw.data_ptr(),
      kproj.data_ptr<float>(),vproj.data_ptr<float>(),(const uint16_t*)kw.data_ptr(),
      cos.data_ptr<float>(),sin.data_ptr<float>(),pos.data_ptr<int32_t>(),
      (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(),
      mixed.data_ptr<float>(),idx_q.data_ptr<int8_t>(),(const uint16_t*)idx_scales.data_ptr(),
      qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_out.data_ptr<float>(),(float)eps);
  }
}
void launch_qsa_indexer_norm(torch::Tensor qk_out, torch::Tensor qln, torch::Tensor kln,
    torch::Tensor cos, torch::Tensor sin, torch::Tensor pos, torch::Tensor qidx,
    torch::Tensor tail, torch::Tensor gk, double eps){
  qsa_indexer_norm_fused_kernel<<<5,128,0,cur_stream()>>>(qk_out.data_ptr<float>(),
    (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),cos.data_ptr<float>(),
    sin.data_ptr<float>(),pos.data_ptr<int32_t>(),qidx.data_ptr<float>(),tail.data_ptr<float>(),
    gk.data_ptr<float>(),(float)eps);
}
void launch_qsa_attn_pass2(torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor out){
  qsa_attn_pass2_kernel<<<32,128,0,cur_stream()>>>(pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),out.data_ptr<float>());
}

void launch_lmhead_int6_fast(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot,
    torch::Tensor logits, int64_t V, int64_t grid, torch::Tensor pv, torch::Tensor pi){
  lmhead_int6_fast_kernel<<<(int)grid,256,0,cur_stream()>>>(payload.data_ptr<uint8_t>(),(const uint16_t*)scales.data_ptr(),
    xrot.data_ptr<float>(),logits.data_ptr<float>(),(int)V,pv.data_ptr<float>(),pi.data_ptr<int32_t>());
}
void launch_lmhead_int6_fast2(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot,
    torch::Tensor logits, int64_t V_, int64_t grid_, torch::Tensor pv, torch::Tensor pi){
  int V=(int)V_, gr=(int)grid_/2;
  lmhead_int6_fast2_kernel<<<gr,512,0,cur_stream()>>>(payload.data_ptr<uint8_t>(),(const uint16_t*)scales.data_ptr(),
      xrot.data_ptr<float>(),logits.data_ptr<float>(),V,pv.data_ptr<float>(),pi.data_ptr<int32_t>());
}

void launch_lmhead_int6_fast3(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot,
    torch::Tensor logits, int64_t V_, int64_t grid_, torch::Tensor pv, torch::Tensor pi){
  int V=(int)V_, gr=(int)grid_/2;
  lmhead_int6_fast3_kernel<<<gr,512,0,cur_stream()>>>(payload.data_ptr<uint8_t>(),(const uint16_t*)scales.data_ptr(),
      xrot.data_ptr<float>(),logits.data_ptr<float>(),V,pv.data_ptr<float>(),pi.data_ptr<int32_t>());
}

__global__ void __launch_bounds__(512) argmax_block_step_kernel(
        const float* __restrict__ pv, const int32_t* __restrict__ pi, int n,
        int32_t* __restrict__ out, int32_t* __restrict__ pos, int32_t* __restrict__ kv_len){
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  float best=-1e30f; int bi=0;
  for(int i=tid;i<n;i+=512){
    float v=pv[i]; int ii=pi[i];
    if(v>best || (v==best && ii<bi)){ best=v; bi=ii; }
  }
  for(int off=16;off>0;off>>=1){
    float ov=__shfl_down(best,off); int oi=__shfl_down(bi,off);
    if(ov>best || (ov==best && oi<bi)){ best=ov; bi=oi; }
  }
  __shared__ float sv[16]; __shared__ int si[16];
  if(lane==0){ sv[warp]=best; si[warp]=bi; }
  __syncthreads();
  if(tid==0){
    float mb=sv[0]; int mbi=si[0];
    for(int w=1;w<16;w++){
      float v=sv[w]; int ii=si[w];
      if(v>mb || (v==mb && ii<mbi)){ mb=v; mbi=ii; }
    }
    out[0]=mbi;
    pos[0]+=1; kv_len[0]+=1;
  }
}

void launch_argmax_warps_fin(torch::Tensor pv, torch::Tensor pi, int64_t n, torch::Tensor out){
  argmax_warps_fin_kernel<<<1,1024,0,cur_stream()>>>(pv.data_ptr<float>(),pi.data_ptr<int32_t>(),(int)n,out.data_ptr<int32_t>());
}
void launch_argmax_block_step(torch::Tensor pv, torch::Tensor pi, int64_t n,
    torch::Tensor out, torch::Tensor pos, torch::Tensor kv_len){
  argmax_block_step_kernel<<<1,512,0,cur_stream()>>>(pv.data_ptr<float>(),pi.data_ptr<int32_t>(),
      (int)n,out.data_ptr<int32_t>(),pos.data_ptr<int32_t>(),kv_len.data_ptr<int32_t>());
}
void launch_rmsnorm_dual(torch::Tensor x0, torch::Tensor w0, torch::Tensor out0,
    torch::Tensor x1, torch::Tensor w1, torch::Tensor out1, int64_t G, int64_t ng, double eps){
  rmsnorm_dual_kernel<<<(int)(2*ng),256,0,cur_stream()>>>(x0.data_ptr<float>(),(const uint16_t*)w0.data_ptr(),
    out0.data_ptr<float>(),x1.data_ptr<float>(),(const uint16_t*)w1.data_ptr(),out1.data_ptr<float>(),
    (int)G,(int)ng,(float)eps);
}
void launch_ple_gate_norm_conv(torch::Tensor keyn, torch::Tensor queryn, torch::Tensor value,
    torch::Tensor norm_w, torch::Tensor conv_w, torch::Tensor state, torch::Tensor h, int64_t C, double eps){
  ple_gate_norm_conv_kernel<<<1,1024,0,cur_stream()>>>(keyn.data_ptr<float>(),queryn.data_ptr<float>(),
    value.data_ptr<float>(),(const uint16_t*)norm_w.data_ptr(),(const uint16_t*)conv_w.data_ptr(),
    state.data_ptr<float>(),h.data_ptr<float>(),(int)C,(float)eps);
}
void launch_argmax_native(torch::Tensor x, int64_t n, torch::Tensor out, torch::Tensor pv, torch::Tensor pi){
  int nb=64; int chunk=(int)((n+63)/64);
  argmax_part_kernel<<<nb,256,0,cur_stream()>>>(x.data_ptr<float>(),(int)n,pv.data_ptr<float>(),pi.data_ptr<int32_t>(),chunk);
  argmax_fin_kernel<<<1,64,0,cur_stream()>>>(pv.data_ptr<float>(),pi.data_ptr<int32_t>(),nb,out.data_ptr<int32_t>());
}
void launch_step_end(torch::Tensor pos, torch::Tensor kv){
  step_end_kernel<<<1,1,0,cur_stream()>>>(pos.data_ptr<int32_t>(),kv.data_ptr<int32_t>());
}

// ---- exp131 native sampling launchers ----
void launch_sample_row(torch::Tensor logits, torch::Tensor s_bm, torch::Tensor s_bs,
    torch::Tensor s_cv, torch::Tensor s_ci, torch::Tensor out_tok,
    torch::Tensor out_maxz, torch::Tensor out_mass, torch::Tensor out_cutoff,
    torch::Tensor out_status, torch::Tensor out_count,
    torch::Tensor out_supp_ids, torch::Tensor out_supp_w,
    double temp, int64_t top_k, double top_p, int64_t seed, int64_t desc_idx){
  int V=(int)logits.numel();
  TORCH_CHECK(V<=WQ_SAMP_NB*WQ_SAMP_SLICE,"V exceeds native sampling slice capacity");
  q4_samp_stage1_kernel<<<dim3(WQ_SAMP_NB,1),WQ_SAMP_BLOCK,0,cur_stream()>>>(
      logits.data_ptr<float>(), 1, V, (float)temp,
      s_bm.data_ptr<float>(), s_bs.data_ptr<float>(),
      s_cv.data_ptr<float>(), s_ci.data_ptr<int32_t>());
  q4_samp_stage2_kernel<<<1,WQ_SAMP_BLOCK,0,cur_stream()>>>(
      s_cv.data_ptr<float>(), s_ci.data_ptr<int32_t>(),
      s_bm.data_ptr<float>(), s_bs.data_ptr<float>(),
      1, V, (float)temp, (int)top_k, (float)top_p,
      out_maxz.data_ptr<float>(), out_mass.data_ptr<float>(),
      out_cutoff.data_ptr<int32_t>(), out_status.data_ptr<int32_t>(),
      out_count.data_ptr<int32_t>(), out_supp_ids.data_ptr<int32_t>(),
      out_supp_w.data_ptr<float>(), out_tok.data_ptr<int32_t>(),
      (uint64_t)seed, (int)desc_idx, 0, 1, nullptr);
}
void launch_sample_row_conf(torch::Tensor logits, torch::Tensor s_bm, torch::Tensor s_bs,
    torch::Tensor s_cv, torch::Tensor s_ci, torch::Tensor out_tok,
    torch::Tensor out_maxz, torch::Tensor out_mass, torch::Tensor out_cutoff,
    torch::Tensor out_status, torch::Tensor out_count,
    torch::Tensor out_supp_ids, torch::Tensor out_supp_w, torch::Tensor out_conf,
    double temp, int64_t top_k, double top_p, int64_t seed, int64_t desc_idx){
  int V=(int)logits.numel();
  q4_samp_stage1_kernel<<<dim3(WQ_SAMP_NB,1),WQ_SAMP_BLOCK,0,cur_stream()>>>(
      logits.data_ptr<float>(), 1, V, (float)temp,
      s_bm.data_ptr<float>(), s_bs.data_ptr<float>(),
      s_cv.data_ptr<float>(), s_ci.data_ptr<int32_t>());
  q4_samp_stage2_kernel<<<1,WQ_SAMP_BLOCK,0,cur_stream()>>>(
      s_cv.data_ptr<float>(), s_ci.data_ptr<int32_t>(),
      s_bm.data_ptr<float>(), s_bs.data_ptr<float>(),
      1, V, (float)temp, (int)top_k, (float)top_p,
      out_maxz.data_ptr<float>(), out_mass.data_ptr<float>(),
      out_cutoff.data_ptr<int32_t>(), out_status.data_ptr<int32_t>(),
      out_count.data_ptr<int32_t>(), out_supp_ids.data_ptr<int32_t>(),
      out_supp_w.data_ptr<float>(), out_tok.data_ptr<int32_t>(),
      (uint64_t)seed, (int)desc_idx, 0, 1, out_conf.data_ptr<float>());
}
void launch_filter_desc_rows(torch::Tensor logits, torch::Tensor s_bm, torch::Tensor s_bs,
    torch::Tensor s_cv, torch::Tensor s_ci, torch::Tensor out_maxz,
    torch::Tensor out_mass, torch::Tensor out_cutoff, torch::Tensor out_status,
    torch::Tensor out_count, torch::Tensor out_supp_ids, torch::Tensor out_supp_w,
    double temp, int64_t top_k, double top_p){
  int R=(int)logits.size(0), V=(int)logits.size(1);
  TORCH_CHECK(V<=WQ_SAMP_NB*WQ_SAMP_SLICE,"V exceeds native sampling slice capacity");
  q4_samp_stage1_kernel<<<dim3(WQ_SAMP_NB,R),WQ_SAMP_BLOCK,0,cur_stream()>>>(
      logits.data_ptr<float>(), R, V, (float)temp,
      s_bm.data_ptr<float>(), s_bs.data_ptr<float>(),
      s_cv.data_ptr<float>(), s_ci.data_ptr<int32_t>());
  q4_samp_stage2_kernel<<<R,WQ_SAMP_BLOCK,0,cur_stream()>>>(
      s_cv.data_ptr<float>(), s_ci.data_ptr<int32_t>(),
      s_bm.data_ptr<float>(), s_bs.data_ptr<float>(),
      R, V, (float)temp, (int)top_k, (float)top_p,
      out_maxz.data_ptr<float>(), out_mass.data_ptr<float>(),
      out_cutoff.data_ptr<int32_t>(), out_status.data_ptr<int32_t>(),
      out_count.data_ptr<int32_t>(), out_supp_ids.data_ptr<int32_t>(),
      out_supp_w.data_ptr<float>(), out_count.data_ptr<int32_t>(),
      0ull, 0, 1, 0, nullptr);
}
void launch_spec_accept_bonus(torch::Tensor logits_m, torch::Tensor q_logits,
    torch::Tensor p_maxz, torch::Tensor p_mass, torch::Tensor p_cutoff,
    torch::Tensor p_status, torch::Tensor p_count, torch::Tensor p_supp_ids,
    torch::Tensor p_supp_w, torch::Tensor q_maxz, torch::Tensor q_mass,
    torch::Tensor q_cutoff, torch::Tensor q_status, torch::Tensor draft_tokens,
    torch::Tensor out_r, torch::Tensor out_bonus, torch::Tensor out_status,
    double temp, int64_t seed){
  int K=(int)draft_tokens.numel(), V=(int)logits_m.size(1);
  q4_spec_accept_bonus_kernel<<<1,32,0,cur_stream()>>>(
      logits_m.data_ptr<float>(), q_logits.data_ptr<float>(),
      p_maxz.data_ptr<float>(), p_mass.data_ptr<float>(),
      p_cutoff.data_ptr<int32_t>(), p_status.data_ptr<int32_t>(),
      p_count.data_ptr<int32_t>(), p_supp_ids.data_ptr<int32_t>(),
      p_supp_w.data_ptr<float>(), q_maxz.data_ptr<float>(), q_mass.data_ptr<float>(),
      q_cutoff.data_ptr<int32_t>(), q_status.data_ptr<int32_t>(),
      draft_tokens.data_ptr<int32_t>(), K, V, (float)temp, (uint64_t)seed,
      out_r.data_ptr<int32_t>(), out_bonus.data_ptr<int32_t>(),
      out_status.data_ptr<int32_t>());
}

void launch_spec_accept_mixed(torch::Tensor logits_m, torch::Tensor q_logits,
    torch::Tensor p_maxz, torch::Tensor p_mass, torch::Tensor p_cutoff,
    torch::Tensor p_status, torch::Tensor p_count, torch::Tensor p_supp_ids,
    torch::Tensor p_supp_w, torch::Tensor q_maxz, torch::Tensor q_mass,
    torch::Tensor q_cutoff, torch::Tensor q_status, torch::Tensor draft_tokens,
    torch::Tensor out_r, torch::Tensor out_bonus, torch::Tensor out_status,
    double temp, int64_t seed, int64_t n_q){
  int K=(int)draft_tokens.numel(), V=(int)logits_m.size(1);
  q4_spec_accept_mixed_kernel<<<1,32,0,cur_stream()>>>(
      logits_m.data_ptr<float>(), q_logits.data_ptr<float>(),
      p_maxz.data_ptr<float>(), p_mass.data_ptr<float>(),
      p_cutoff.data_ptr<int32_t>(), p_status.data_ptr<int32_t>(),
      p_count.data_ptr<int32_t>(), p_supp_ids.data_ptr<int32_t>(),
      p_supp_w.data_ptr<float>(), q_maxz.data_ptr<float>(), q_mass.data_ptr<float>(),
      q_cutoff.data_ptr<int32_t>(), q_status.data_ptr<int32_t>(),
      draft_tokens.data_ptr<int32_t>(), K, V, (float)temp, (int)n_q, (uint64_t)seed,
      out_r.data_ptr<int32_t>(), out_bonus.data_ptr<int32_t>(),
      out_status.data_ptr<int32_t>());
}

void launch_dflash_selector_walk(torch::Tensor gate, torch::Tensor ids,
    torch::Tensor unary, torch::Tensor mass, torch::Tensor pred_cb, torch::Tensor succ_cb,
    torch::Tensor out_ids, torch::Tensor out_conf, torch::Tensor meta,
    int64_t K, int64_t rank){
  dflash_selector_walk_kernel<<<1,256,0,cur_stream()>>>(
      gate.data_ptr<float>(), ids.data_ptr<int64_t>(), unary.data_ptr<float>(),
      mass.data_ptr<float>(), (const uint16_t*)pred_cb.data_ptr(),
      (const uint16_t*)succ_cb.data_ptr(), out_ids.data_ptr<int32_t>(),
      out_conf.data_ptr<float>(), meta.data_ptr<int32_t>(), (int)K, (int)rank);
}

void launch_dflash_gu_act(torch::Tensor gu, torch::Tensor act, int64_t B, int64_t N){
  dflash_gu_act_kernel<<<((int)(B*N)+255)/256,256,0,cur_stream()>>>(
      gu.data_ptr<float>(), act.data_ptr<float>(), (int)B, (int)N);
}
void launch_dflash_fwht2048(torch::Tensor in, torch::Tensor out, int64_t R){
  dflash_fwht2048_kernel<<<(int)R,1024,0,cur_stream()>>>(
      in.data_ptr<float>(), out.data_ptr<float>(), (int)R);
}
void launch_dflash_qknorm_rope(torch::Tensor qkv, torch::Tensor q_norm,
    torch::Tensor k_norm, torch::Tensor rates, torch::Tensor places,
    torch::Tensor q_out, torch::Tensor k_out, torch::Tensor v_out,
    int64_t stride, double eps){
  int B=(int)qkv.size(0);
  dim3 g(B,18);
  dflash_qknorm_rope_kernel<<<g,64,0,cur_stream()>>>(
      qkv.data_ptr<float>(), q_norm.data_ptr<float>(), k_norm.data_ptr<float>(),
      rates.data_ptr<float>(), places.data_ptr<float>(), q_out.data_ptr<float>(),
      k_out.data_ptr<float>(), v_out.data_ptr<float>(), (int)stride, (float)eps);
}
void launch_dflash_ctx_kv(torch::Tensor kproj, torch::Tensor vproj,
    torch::Tensor k_norm, torch::Tensor rates, double pos0, torch::Tensor kcache,
    torch::Tensor vcache, int64_t dst0, int64_t N, int64_t W, double eps){
  dim3 g((int)N,2);
  dflash_ctx_kv_kernel<<<g,64,0,cur_stream()>>>(
      reinterpret_cast<const uint16_t*>(kproj.data_ptr()),
      reinterpret_cast<const uint16_t*>(vproj.data_ptr()),
      k_norm.data_ptr<float>(), rates.data_ptr<float>(), (float)pos0,
      reinterpret_cast<uint16_t*>(kcache.data_ptr()),
      reinterpret_cast<uint16_t*>(vcache.data_ptr()),
      (int)dst0, (int)N, (int)W, (float)eps);
}
void launch_dflash_attn(torch::Tensor q, torch::Tensor knear, torch::Tensor vnear,
    torch::Tensor kcache, torch::Tensor vcache, torch::Tensor ctx_valid,
    torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, torch::Tensor out,
    int64_t W){
  dim3 g1(2,32);
  dflash_attn_pass1_kernel<<<g1,256,0,cur_stream()>>>(
      q.data_ptr<float>(), reinterpret_cast<const uint16_t*>(kcache.data_ptr()),
      reinterpret_cast<const uint16_t*>(vcache.data_ptr()), ctx_valid.data_ptr<int32_t>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(), (int)W);
  dflash_attn_pass2_kernel<<<128,128,0,cur_stream()>>>(
      q.data_ptr<float>(), knear.data_ptr<float>(), vnear.data_ptr<float>(),
      pacc.data_ptr<float>(), pm.data_ptr<float>(), pl.data_ptr<float>(),
      out.data_ptr<float>());
}
void launch_dflash_rmsnorm(torch::Tensor x, torch::Tensor w, torch::Tensor out,
    int64_t rows, int64_t H, double eps){
  dflash_rmsnorm_kernel<<<(int)rows,256,0,cur_stream()>>>(x.data_ptr<float>(),
      w.data_ptr<float>(), out.data_ptr<float>(), (int)rows, (int)H, (float)eps);
}
void launch_dflash_conv(torch::Tensor x, torch::Tensor delta, torch::Tensor base,
    torch::Tensor residual, torch::Tensor out, int64_t rows, int64_t H, int64_t gsize,
    int64_t ngroups, int64_t kind, int64_t has_res){
  int n=(int)(rows*H);
  dflash_conv_kernel<<<(n+255)/256,256,0,cur_stream()>>>(x.data_ptr<float>(),
      delta.data_ptr<float>(), base.data_ptr<float>(),
      has_res? residual.data_ptr<float>() : nullptr, out.data_ptr<float>(),
      (int)rows, (int)H, (int)gsize, (int)ngroups, (int)kind, (int)has_res);
}

void launch_dense_multi2_shared_router(torch::Tensor pk0, torch::Tensor su0, torch::Tensor sv0,
    torch::Tensor d0, torch::Tensor p0, torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1,
    torch::Tensor d1, torch::Tensor p1, torch::Tensor xrot, torch::Tensor lut, int64_t N,
    torch::Tensor mixed, torch::Tensor router_w, torch::Tensor router_out, int64_t tb_mode, int64_t splitk){
  hipStream_t st=cur_stream(); const float* lp=(const float*)lut.data_ptr();
  #define DM2SR(SK,TB) { dim3 g(4,(int)SK,2); \
    dense_multi2_shared_router_kernel<SK,TB><<<g,256,0,st>>>((const uint32_t*)pk0.data_ptr(), \
      su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(), \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(), \
      d1.data_ptr<float>(),p1.data_ptr<float>(),xrot.data_ptr<float>(),lp,(int)N, \
      mixed.data_ptr<float>(),(const uint16_t*)router_w.data_ptr(),router_out.data_ptr<float>(),(int)tb_mode); return; }
  if(tb_mode==2){
    if(splitk==8) DM2SR(8,2)
    if(splitk==16) DM2SR(16,2)
  } else {
    if(splitk==8) DM2SR(8,0)
    if(splitk==16) DM2SR(16,0)
  }
  #undef DM2SR
  TORCH_CHECK(false,"unsupported splitk");
}
void launch_dense_multi2(torch::Tensor pk0, torch::Tensor su0, torch::Tensor xrot, torch::Tensor sv0,
    torch::Tensor d0, torch::Tensor y0, torch::Tensor p0, int64_t M0,
    torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1, torch::Tensor d1, torch::Tensor y1, torch::Tensor p1, int64_t M1,
    int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* lp=(const float*)lut.data_ptr();
  #define DM2TB(SK,TB) if(splitk==SK && tb_mode==TB){ dim3 g((int)((M0+M1)/256),(int)SK); \
    dense_col256_multi2_kernel<8,8,10,8,SK,TB><<<g,256,0,st>>>((const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(),(int)M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),d1.data_ptr<float>(),p1.data_ptr<float>(),(int)M1, \
      xrot.data_ptr<float>(),(int)N,lp,(int)tb_mode); return; }
  #define DM2(SK) DM2TB(SK,0) DM2TB(SK,2)
  DM2(1); DM2(4); DM2(8); DM2(16);
  #undef DM2
  #undef DM2TB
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
  #define DM3TB(SK,TB) if(splitk==SK && tb_mode==TB){ dim3 g((int)((M0+M1+M2)/256),(int)SK); \
    dense_col256_multi3_kernel<8,8,10,8,SK,TB><<<g,256,0,st>>>((const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(),(int)M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),d1.data_ptr<float>(),p1.data_ptr<float>(),(int)M1, \
      (const uint32_t*)pk2.data_ptr(),su2.data_ptr<float>(),sv2.data_ptr<float>(),d2.data_ptr<float>(),p2.data_ptr<float>(),(int)M2, \
      xrot.data_ptr<float>(),(int)N,lp,(int)tb_mode); return; }
  #define DM3(SK) DM3TB(SK,0) DM3TB(SK,2)
  DM3(1); DM3(4); DM3(8); DM3(16);
  #undef DM3
  #undef DM3TB
  #undef DM3
  TORCH_CHECK(false,"bad sk");
}
void launch_dense_kernel(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec,
    torch::Tensor dout, torch::Tensor y, torch::Tensor partials, int64_t M, int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* sup=su.data_ptr<float>(); const float* xp=xrot.data_ptr<float>(); const float* svp=svec.data_ptr<float>();
  const float* dp=dout.data_ptr<float>(); const float* lp=(const float*)lut.data_ptr();
  float* yp=y.data_ptr<float>(); float* pp=partials.data_ptr<float>();
  #define DKTB(SK,TB) if(splitk==SK && tb_mode==TB){ dim3 g((int)(M/256),(int)SK); \
    dense_col256_kernel<8,8,10,8,SK,TB><<<g,256,0,st>>>((const uint32_t*)packed.data_ptr(),sup,xp,svp,dp,(SK==1?yp:pp),(int)M,(int)N,lp,(int)tb_mode); return; }
  #define DKINST(SK) DKTB(SK,0) DKTB(SK,2)
  DKINST(1); DKINST(4); DKINST(8); DKINST(16);
  #undef DKINST
  #undef DKTB
  #undef DKINST
  TORCH_CHECK(false,"unsupported splitk");
}
void launch_dense_multi2_w16(torch::Tensor pk0, torch::Tensor su0, torch::Tensor xrot, torch::Tensor sv0,
    torch::Tensor d0, torch::Tensor y0, torch::Tensor p0, int64_t M0,
    torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1, torch::Tensor d1, torch::Tensor y1, torch::Tensor p1, int64_t M1,
    int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream(); const float* lp=(const float*)lut.data_ptr();
  #define DM2W(SK) if(splitk==SK){ dim3 g((int)((M0+M1)/256),(int)SK); \
    dense_col256_multi2_kernel<8,8,10,16,SK,0><<<g,512,0,st>>>((const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(),(int)M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),d1.data_ptr<float>(),p1.data_ptr<float>(),(int)M1, \
      xrot.data_ptr<float>(),(int)N,lp,(int)tb_mode); return; }
  DM2W(1); DM2W(4); DM2W(8); DM2W(16); DM2W(32);
  #undef DM2W
  TORCH_CHECK(false,"bad sk");
}
void launch_dense_multi3_w16(torch::Tensor pk0, torch::Tensor su0, torch::Tensor xrot, torch::Tensor sv0,
    torch::Tensor d0, torch::Tensor y0, torch::Tensor p0, int64_t M0,
    torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1, torch::Tensor d1, torch::Tensor y1, torch::Tensor p1, int64_t M1,
    torch::Tensor pk2, torch::Tensor su2, torch::Tensor sv2, torch::Tensor d2, torch::Tensor y2, torch::Tensor p2, int64_t M2,
    int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream(); const float* lp=(const float*)lut.data_ptr();
  #define DM3W(SK) if(splitk==SK){ dim3 g((int)((M0+M1+M2)/256),(int)SK); \
    dense_col256_multi3_kernel<8,8,10,16,SK,0><<<g,512,0,st>>>((const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),d0.data_ptr<float>(),p0.data_ptr<float>(),(int)M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),d1.data_ptr<float>(),p1.data_ptr<float>(),(int)M1, \
      (const uint32_t*)pk2.data_ptr(),su2.data_ptr<float>(),sv2.data_ptr<float>(),d2.data_ptr<float>(),p2.data_ptr<float>(),(int)M2, \
      xrot.data_ptr<float>(),(int)N,lp,(int)tb_mode); return; }
  DM3W(1); DM3W(4); DM3W(8); DM3W(16); DM3W(32);
  #undef DM3W
  TORCH_CHECK(false,"bad sk");
}
void launch_dense_kernel_w16(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec,
    torch::Tensor dout, torch::Tensor y, torch::Tensor partials, int64_t M, int64_t N, int64_t splitk, torch::Tensor lut, int64_t tb_mode){
  hipStream_t st=cur_stream();
  const float* sup=su.data_ptr<float>(); const float* xp=xrot.data_ptr<float>(); const float* svp=svec.data_ptr<float>();
  const float* dp=dout.data_ptr<float>(); const float* lp=(const float*)lut.data_ptr();
  float* yp=y.data_ptr<float>(); float* pp=partials.data_ptr<float>();
  #define DKW(SK) if(splitk==SK){ dim3 g((int)(M/256),(int)SK); \
    dense_col256_kernel<8,8,10,16,SK,0><<<g,512,0,st>>>((const uint32_t*)packed.data_ptr(),sup,xp,svp,dp,(SK==1?yp:pp),(int)M,(int)N,lp,(int)tb_mode); return; }
  DKW(1); DKW(4); DKW(8); DKW(16); DKW(32);
  #undef DKW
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

void gather_rows_host(uint64_t src_ptr, uint64_t dst_ptr, torch::Tensor offs){
  const uint8_t* src=(const uint8_t*)src_ptr; uint8_t* dst=(uint8_t*)dst_ptr;
  const int64_t* o=offs.data_ptr<int64_t>();
  int n=(int)offs.numel();
  for(int i=0;i<n;i++) std::memcpy(dst+(size_t)i*66, src+(size_t)o[i]*66, 66);
}
void gather_rows_batch_host(uint64_t src_ptr, uint64_t dst_ptr, torch::Tensor offs){
  const uint8_t* src=(const uint8_t*)src_ptr; uint8_t* dst=(uint8_t*)dst_ptr;
  const int64_t* o=offs.data_ptr<int64_t>();
  int64_t n=offs.numel();
  for(int64_t i=0;i<n;i++) std::memcpy(dst+(size_t)i*66, src+(size_t)o[i]*66, 66);
}

// ==================== exp129 small-M fused verify kernels ====================
template<int MR>
__global__ void __launch_bounds__(1024) hc_prep_multi_kernel(
        const float* __restrict__ h, const uint16_t* __restrict__ norm_w,
        const uint16_t* __restrict__ down_comb, const uint16_t* __restrict__ up_w,
        const float* __restrict__ din, float* __restrict__ hc_normed,
        float* __restrict__ hc_w, float* __restrict__ hc_up, float* __restrict__ mixed,
        float* __restrict__ xrot, float* __restrict__ inj,
        float* __restrict__ npart, int* __restrict__ bar_count, int* __restrict__ bar_gen,
        int has_inject, float eps){
  __shared__ float sh[2048];
  __shared__ float sred[MR][4];
  __shared__ float srstd[MR][4];
  __shared__ float p_red[MR][4][8];
  __shared__ float inj_red[MR][32];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int b=blockIdx.x;
  if(tid<128){
    int idx=b*128+tid;
    for(int t=0;t<MR;t++){
      float v=h[(size_t)t*8192+idx]; float ss=v*v;
      ss=warp_sum_down(ss);
      if(lane==0 && warp<4) sred[t][warp]=ss;
    }
  }
  __syncthreads();
  if(tid<MR){
    float ss=0.f;
    for(int w=0;w<4;w++) ss+=sred[tid][w];
    npart[tid*64+b]=ss;
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  if(tid<MR*4){
    int t=tid>>2, g=tid&3; float tot=0.f;
    #pragma unroll
    for(int k=0;k<16;k++) tot+=npart[t*64+g*16+k];
    srstd[t][g]=rsqrtf(tot*0.00048828125f+eps);
  }
  __syncthreads();
  if(tid<128){
    int idx=b*128+tid;
    #pragma unroll
    for(int t=0;t<MR;t++){
      hc_normed[(size_t)t*8192+idx]=h[(size_t)t*8192+idx]*srstd[t][idx>>11]*(1.0f+b2f(norm_w[idx]));
    }
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  {
    int rloc=warp>>3, sub=warp&7;
    int row=b*4+rloc;
    const uint16_t* wr=down_comb+(size_t)row*8192;
    int j0=sub*1024+lane*8, jend=(sub+1)*1024;
    float acc[MR];
    #pragma unroll
    for(int t=0;t<MR;t++) acc[t]=0.f;
    for(int j=j0;j<jend;j+=256){
      uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
      uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
      float w0=b2f((uint16_t)(u0&0xFFFFu)), w1=b2f((uint16_t)(u0>>16));
      float w2=b2f((uint16_t)(u1&0xFFFFu)), w3=b2f((uint16_t)(u1>>16));
      float w4=b2f((uint16_t)(u2&0xFFFFu)), w5=b2f((uint16_t)(u2>>16));
      float w6=b2f((uint16_t)(u3&0xFFFFu)), w7=b2f((uint16_t)(u3>>16));
      #pragma unroll
      for(int t=0;t<MR;t++){
        const float* xr=hc_normed+(size_t)t*8192+j;
        float a=acc[t];
        a=fmaf(xr[0],w0,a); a=fmaf(xr[1],w1,a); a=fmaf(xr[2],w2,a); a=fmaf(xr[3],w3,a);
        a=fmaf(xr[4],w4,a); a=fmaf(xr[5],w5,a); a=fmaf(xr[6],w6,a); a=fmaf(xr[7],w7,a);
        acc[t]=a;
      }
    }
    #pragma unroll
    for(int t=0;t<MR;t++){
      acc[t]=warp_sum_down(acc[t]);
      if(lane==0) p_red[t][rloc][sub]=acc[t];
    }
  }
  __syncthreads();
  if(tid<MR*4){
    int t=tid>>2, rloc=tid&3; float s=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) s+=p_red[t][rloc][k];
    hc_w[(size_t)t*256+b*4+rloc]=siluf(s*0.25f);
  }
  if(has_inject && b<4){
    const uint16_t* wi=down_comb+(size_t)(256+b)*8192;
    float ai[MR];
    #pragma unroll
    for(int t=0;t<MR;t++) ai[t]=0.f;
    for(int j=tid;j<8192;j+=1024){
      float wv=b2f(wi[j]);
      #pragma unroll
      for(int t=0;t<MR;t++) ai[t]=fmaf(hc_normed[(size_t)t*8192+j],wv,ai[t]);
    }
    #pragma unroll
    for(int t=0;t<MR;t++){
      ai[t]=warp_sum_down(ai[t]);
      if(lane==0) inj_red[t][warp]=ai[t];
    }
    __syncthreads();
    if(tid<MR){
      float s=0.f; for(int w=0;w<32;w++) s+=inj_red[tid][w];
      inj[tid*4+b]=2.0f*sigmoidf(s*0.25f);
    }
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  {
    int r0=b*128+warp*4;
    #pragma unroll
    for(int rr=0;rr<4;rr++){
      int row=r0+rr;
      uint4 wv=*reinterpret_cast<const uint4*>(up_w+(size_t)row*256+lane*8);
      uint32_t q0=wv.x,q1=wv.y,q2=wv.z,q3=wv.w;
      float w0=b2f((uint16_t)(q0&0xFFFFu)), w1=b2f((uint16_t)(q0>>16));
      float w2=b2f((uint16_t)(q1&0xFFFFu)), w3=b2f((uint16_t)(q1>>16));
      float w4=b2f((uint16_t)(q2&0xFFFFu)), w5=b2f((uint16_t)(q2>>16));
      float w6=b2f((uint16_t)(q3&0xFFFFu)), w7=b2f((uint16_t)(q3>>16));
      #pragma unroll
      for(int t=0;t<MR;t++){
        const float* xw=hc_w+(size_t)t*256+lane*8;
        float s=0.f;
        s=fmaf(xw[0],w0,s); s=fmaf(xw[1],w1,s); s=fmaf(xw[2],w2,s); s=fmaf(xw[3],w3,s);
        s=fmaf(xw[4],w4,s); s=fmaf(xw[5],w5,s); s=fmaf(xw[6],w6,s); s=fmaf(xw[7],w7,s);
        s=warp_sum_down(s);
        if(lane==0) hc_up[(size_t)t*8192+row]=s;
      }
    }
  }
  grid_barrier_impl(bar_count,bar_gen,64);
  if(b<MR){
    int t=b;
    const float* nrm=hc_normed+(size_t)t*8192;
    const float* upv=hc_up+(size_t)t*8192;
    for(int i=tid;i<2048;i+=1024){
      float n0=nrm[i], n1=nrm[2048+i], n2=nrm[4096+i], n3=nrm[6144+i];
      float v0=sigmoidf(upv[i])*n0;
      float v1=sigmoidf(upv[2048+i])*n1;
      float v2=sigmoidf(upv[4096+i])*n2;
      float v3=sigmoidf(upv[6144+i])*n3;
      float mv=(v0+v1+v2+v3)*0.25f;
      mixed[(size_t)t*2048+i]=mv;
      sh[i]=din? mv*din[i] : mv;
    }
    __syncthreads();
    for(int step=1;step<2048;step<<=1){
      for(int i=tid;i<2048;i+=1024){
        if((i&step)==0){ float a=sh[i], bb=sh[i|step]; sh[i]=a+bb; sh[i|step]=a-bb; }
      }
      __syncthreads();
    }
    float sc=rsqrtf(2048.0f);
    for(int i=tid;i<2048;i+=1024) xrot[(size_t)t*2048+i]=sh[i]*sc;
  }
}

template<int MR,int SPLITK>
__global__ void __launch_bounds__(256) dense_col256_mr_kernel(
        const uint32_t* __restrict__ packed, const float* __restrict__ su,
        const float* __restrict__ xrot, const float* __restrict__ svec,
        float* __restrict__ part, int M, int N, const float* __restrict__ lut){
  constexpr int K=8, L=8, LOGN=10, W=8;
  __shared__ float s_acc[W][32][4][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[MR][8];
  #pragma unroll
  for(int t=0;t<MR;t++){ for(int i=0;i<8;i++) acc[t][i]=0.f; }
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      float xe[MR];
      #pragma unroll
      for(int t=0;t<MR;t++) xe[t]=xrot[(size_t)t*N+cg*8+c]*svec[cg*8+c];
      uint32_t segv=w[c], prev=pw[c];
      uint32_t Wd0=((segv&0xFFu)<<8)|(prev>>24);
      uint32_t Wd1=segv&0xFFFFu;
      uint32_t Wd2=(segv>>8)&0xFFFFu;
      uint32_t Wd3=(segv>>16)&0xFFFFu;
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][0]+=e0*xe[t]; acc[t][1]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd1,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][2]+=e0*xe[t]; acc[t][3]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd2,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][4]+=e0*xe[t]; acc[t][5]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd3,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][6]+=e0*xe[t]; acc[t][7]+=e1*xe[t]; }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int tb=0; tb<MR; tb+=4){
    #pragma unroll
    for(int tl=0; tl<4; tl++){
      int t=tb+tl;
      if(t<MR){
        #pragma unroll
        for(int i=0;i<8;i++) s_acc[warp][lane][tl][i]=acc[t][i];
      }
    }
    __syncthreads();
    if(warp==0){
      #pragma unroll
      for(int tl=0; tl<4; tl++){
        int t=tb+tl;
        if(t<MR){
          #pragma unroll
          for(int i=0;i<8;i++){
            float ss=0.f;
            #pragma unroll
            for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][tl][i];
            part[((size_t)t*SPLITK+seg)*M+row0+i]=ss;
          }
        }
      }
    }
    __syncthreads();
  }
}

template<int MR,int SPLITK>
__global__ void __launch_bounds__(256) dense_col256_mr_kernel_u2(
        const uint32_t* __restrict__ packed, const float* __restrict__ su,
        const float* __restrict__ xrot, const float* __restrict__ svec,
        float* __restrict__ part, int M, int N, const float* __restrict__ lut){
  constexpr int K=8, L=8, LOGN=10, W=8;
  __shared__ float s_acc[W][32][4][8];
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x, seg=blockIdx.y;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[MR][8];
  #pragma unroll
  for(int t=0;t<MR;t++){ for(int i=0;i<8;i++) acc[t][i]=0.f; }
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
    #pragma unroll 2
    for(int c=0;c<8;c++){
      float xe[MR];
      #pragma unroll
      for(int t=0;t<MR;t++) xe[t]=xrot[(size_t)t*N+cg*8+c]*svec[cg*8+c];
      uint32_t segv=w[c], prev=pw[c];
      uint32_t Wd0=((segv&0xFFu)<<8)|(prev>>24);
      uint32_t Wd1=segv&0xFFFFu;
      uint32_t Wd2=(segv>>8)&0xFFFFu;
      uint32_t Wd3=(segv>>16)&0xFFFFu;
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][0]+=e0*xe[t]; acc[t][1]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd1,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][2]+=e0*xe[t]; acc[t][3]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd2,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][4]+=e0*xe[t]; acc[t][5]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd3,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][6]+=e0*xe[t]; acc[t][7]+=e1*xe[t]; }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int tb=0; tb<MR; tb+=4){
    #pragma unroll
    for(int tl=0; tl<4; tl++){
      int t=tb+tl;
      if(t<MR){
        #pragma unroll
        for(int i=0;i<8;i++) s_acc[warp][lane][tl][i]=acc[t][i];
      }
    }
    __syncthreads();
    if(warp==0){
      #pragma unroll
      for(int tl=0; tl<4; tl++){
        int t=tb+tl;
        if(t<MR){
          #pragma unroll
          for(int i=0;i<8;i++){
            float ss=0.f;
            #pragma unroll
            for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][tl][i];
            part[((size_t)t*SPLITK+seg)*M+row0+i]=ss;
          }
        }
      }
    }
    __syncthreads();
  }
}

template<int MR>
__global__ void __launch_bounds__(128) dense_epilogue_mr_kernel(
        const float* __restrict__ part, const float* __restrict__ su,
        const float* __restrict__ dout, float* __restrict__ y, int M, int sk){
  __shared__ float s[4][32];
  int tid=threadIdx.x, row=blockIdx.x*128+tid, t=blockIdx.y;
  float v=0.f;
  if(row<M){
    const float* p=part+(size_t)t*sk*M;
    #pragma unroll 2
    for(int sp=0;sp<sk;sp++) v+=p[(size_t)sp*M+row];
    v*=su[row];
  }
  epi_had128(v,tid,s);
  if(row<M) y[(size_t)t*M+row]=v*0.08838834764831845f*dout[row];
}

template<int MR>
__global__ void __launch_bounds__(128) dense_epi_addinj_mr_kernel(
        const float* __restrict__ part, const float* __restrict__ su,
        const float* __restrict__ dout, float* __restrict__ h,
        const float* __restrict__ inj, int M, int sk){
  __shared__ float s[4][32];
  int tid=threadIdx.x, row=blockIdx.x*128+tid, t=blockIdx.y;
  float v=0.f;
  if(row<M){
    const float* p=part+(size_t)t*sk*M;
    #pragma unroll 2
    for(int sp=0;sp<sk;sp++) v+=p[(size_t)sp*M+row];
    v*=su[row];
  }
  epi_had128(v,tid,s);
  if(row<M){
    float val=v*0.08838834764831845f*dout[row];
    float* hr=h+(size_t)t*8192;
    const float* ij=inj+t*4;
    hr[row]+=val*ij[0]; hr[2048+row]+=val*ij[1];
    hr[4096+row]+=val*ij[2]; hr[6144+row]+=val*ij[3];
  }
}

template<int MR,int NW>
__global__ void __launch_bounds__(NW*32) gemv_bf16_mr_kernel(
        const float* __restrict__ x, const uint16_t* __restrict__ W,
        float* __restrict__ y, int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*NW+warp;
  if(row>=M) return;
  const uint16_t* wr=W+(size_t)row*N;
  float acc[MR];
  #pragma unroll
  for(int t=0;t<MR;t++) acc[t]=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    float w0=b2f((uint16_t)(u0&0xFFFFu)), w1=b2f((uint16_t)(u0>>16));
    float w2=b2f((uint16_t)(u1&0xFFFFu)), w3=b2f((uint16_t)(u1>>16));
    float w4=b2f((uint16_t)(u2&0xFFFFu)), w5=b2f((uint16_t)(u2>>16));
    float w6=b2f((uint16_t)(u3&0xFFFFu)), w7=b2f((uint16_t)(u3>>16));
    #pragma unroll
    for(int t=0;t<MR;t++){
      const float* xr=x+(size_t)t*N+j;
      float a=acc[t];
      a=fmaf(xr[0],w0,a); a=fmaf(xr[1],w1,a); a=fmaf(xr[2],w2,a); a=fmaf(xr[3],w3,a);
      a=fmaf(xr[4],w4,a); a=fmaf(xr[5],w5,a); a=fmaf(xr[6],w6,a); a=fmaf(xr[7],w7,a);
      acc[t]=a;
    }
  }
  #pragma unroll
  for(int t=0;t<MR;t++){
    float a=warp_sum_down(acc[t]);
    if(lane==0) y[(size_t)t*M+row]=a;
  }
}

__global__ void __launch_bounds__(32) vfill_positions_kernel(const int32_t* __restrict__ pos_base,
        int32_t* __restrict__ pos_arr, int MR){
  int t=threadIdx.x;
  if(t<MR) pos_arr[t]=pos_base[0]+t;
}

__global__ void __launch_bounds__(32) vadvance_pos_kernel(int32_t* __restrict__ pos,
        int32_t* __restrict__ kv_len, int M){
  if(threadIdx.x==0){ pos[0]+=M; kv_len[0]+=M; }
}

__global__ void __launch_bounds__(64) moe_dedup_mr_kernel(
        const int32_t* __restrict__ ids, const float* __restrict__ wts, int MR,
        int32_t* __restrict__ uq_ids, uint8_t* __restrict__ uq_mask,
        float* __restrict__ uq_w, int32_t* __restrict__ uq_slot,
        int32_t* __restrict__ uq_count){
  int lane=threadIdx.x;
  int nslots=MR*8;
  if(lane==0) uq_count[0]=0;
  __syncthreads();
  for(int lane=threadIdx.x; lane<nslots; lane+=blockDim.x){
    int e=ids[lane];
    bool first=true;
    for(int j=0;j<lane;j++){ if(ids[j]==e){ first=false; break; } }
    if(first){
      int u=atomicAdd(uq_count,1);
      uint32_t mask=0;
      uq_ids[u]=e;
      for(int j=lane;j<nslots;j++){
        if(ids[j]==e){
          int t=j>>3, s=j&7;
          mask |= (1u<<t);
          uq_w[u*8+t]=wts[j];
          uq_slot[u*8+t]=s;
        }
      }
      uq_mask[u]=(uint8_t)mask;
    }
  }
}

template<int MR>
__global__ void __launch_bounds__(256) router_topk_mr_kernel(
        const float* __restrict__ logits, int32_t* __restrict__ out_ids,
        float* __restrict__ out_wts){
  __shared__ float s_topv[MR][8]; __shared__ int s_topi[MR][8];
  int t=threadIdx.x>>5, lane=threadIdx.x&31;
  if(t>=MR) return;
  router_topk_warp_dev(logits+(size_t)t*257,s_topv[t],s_topi[t],out_ids+(size_t)t*8,
                       out_wts+(size_t)t*8,lane);
}

template<int MR,int NP,int K,int L,int LOGN,int W>
DEV void moe_gateup_mr_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot,
        int e, uint32_t selpack, float* __restrict__ y_gu_u, int u,
        const float* __restrict__ lut, float (*s_acc)[32][8]){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int NCG=256;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  float acc[NP][8];
  #pragma unroll
  for(int k=0;k<NP;k++){ for(int i=0;i<8;i++) acc[k][i]=0.f; }
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(K<=6){
      #pragma unroll
      for(int jj=0;jj<K;jj++) pw[jj]=q4_ds_prev(w[jj],lane);
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      float xe[NP];
      #pragma unroll
      for(int k=0;k<NP;k++){
        int t=(int)((selpack>>(3*k))&7u);
        xe[k]=xrot[(size_t)t*2048+cg*8+c]*svb[cg*8+c];
      }
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev;
      if constexpr(K<=6) prev=extract_col_seg<K>(pw,c);
      else prev=q4_ds_prev(segv,lane);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
        #pragma unroll
        for(int k=0;k<NP;k++){
          acc[k][sl*2+0]+=e0*xe[k];
          acc[k][sl*2+1]+=e1*xe[k];
        }
      }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int k=0;k<NP;k++){
    int t=(int)((selpack>>(3*k))&7u);
    #pragma unroll
    for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[k][i];
    __syncthreads();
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
      for(int i=0;i<8;i+=2){ float u0=a[i], v0=a[i+1]; a[i]=u0+v0; a[i+1]=u0-v0; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u0=a[i], v0=a[i+2]; a[i]=u0+v0; a[i+2]=u0-v0;
                             float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
      { float u0=a[0],v0=a[4]; a[0]=u0+v0; a[4]=u0-v0;
        float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
        float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
        float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(a[i],xm);
          float u0=a[i];
          a[i]=((lane>>stage)&1)?(other-u0):(u0+other);
        }
      }
      float sc=0.08838834764831845f;
      float* out=y_gu_u+((size_t)u*MR+t)*1024;
      #pragma unroll
      for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
    }
    __syncthreads();
  }
}

template<int MR,int NP,int K,int L,int LOGN,int W>
DEV void moe_gateup_mr_body_u2(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot,
        int e, uint32_t selpack, float* __restrict__ y_gu_u, int u,
        const float* __restrict__ lut, float (*s_acc)[32][8]){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int NCG=256;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  float acc[NP][8];
  #pragma unroll
  for(int k=0;k<NP;k++){ for(int i=0;i<8;i++) acc[k][i]=0.f; }
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(K<=6){
      #pragma unroll
      for(int jj=0;jj<K;jj++) pw[jj]=q4_ds_prev(w[jj],lane);
    }
    #pragma unroll 2
    for(int c=0;c<8;c++){
      float xe[NP];
      #pragma unroll
      for(int k=0;k<NP;k++){
        int t=(int)((selpack>>(3*k))&7u);
        xe[k]=xrot[(size_t)t*2048+cg*8+c]*svb[cg*8+c];
      }
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev;
      if constexpr(K<=6) prev=extract_col_seg<K>(pw,c);
      else prev=q4_ds_prev(segv,lane);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
        #pragma unroll
        for(int k=0;k<NP;k++){
          acc[k][sl*2+0]+=e0*xe[k];
          acc[k][sl*2+1]+=e1*xe[k];
        }
      }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int k=0;k<NP;k++){
    int t=(int)((selpack>>(3*k))&7u);
    #pragma unroll
    for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[k][i];
    __syncthreads();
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
      for(int i=0;i<8;i+=2){ float u0=a[i], v0=a[i+1]; a[i]=u0+v0; a[i+1]=u0-v0; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u0=a[i], v0=a[i+2]; a[i]=u0+v0; a[i+2]=u0-v0;
                             float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
      { float u0=a[0],v0=a[4]; a[0]=u0+v0; a[4]=u0-v0;
        float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
        float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
        float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(a[i],xm);
          float u0=a[i];
          a[i]=((lane>>stage)&1)?(other-u0):(u0+other);
        }
      }
      float sc=0.08838834764831845f;
      float* out=y_gu_u+((size_t)u*MR+t)*1024;
      #pragma unroll
      for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
    }
    __syncthreads();
  }
}


template<int MR,int K0,int K1,int L,int LOGN,int W>
DEV void moe_gateup_mr_frac_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot,
        int e, uint32_t selpack, int nsel, float* __restrict__ y_gu_u, int u,
        const float* __restrict__ lut, float (*s_acc)[32][8]){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=256;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  const uint16_t* base=(const uint16_t*)(packed+(size_t)off[e]);
  const uint16_t* prow=base+(size_t)tr*NCG*32*NW16;
  const float* svb=sv+(size_t)e*2048;
  const float* sub=su+(size_t)e*1024;
  int row0=tr*256+lane*8;
  for(int kk=0;kk<nsel;kk++){
    int t=(int)((selpack>>(3*kk))&7u);
    float acc[8]={0,0,0,0,0,0,0,0};
    for(int cg=warp;cg<NCG;cg+=W){
      const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
      uint64_t b[3];
      q4_frac_load<NW16>(p,b);
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t seg=q4_frac_seg(b,c*BP,BP);
        uint32_t pseg=q4_ds_prev(seg,lane);
        uint32_t bits=((uint32_t)seg<<L)|((uint32_t)pseg>>(BP-L));
        float xe=xrot[(size_t)t*2048+cg*8+c]*svb[cg*8+c];
        uint32_t Wd0=bits&((1u<<(L+K0))-1u);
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
      for(int i=0;i<8;i+=2){ float u0=a[i], v0=a[i+1]; a[i]=u0+v0; a[i+1]=u0-v0; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u0=a[i], v0=a[i+2]; a[i]=u0+v0; a[i+2]=u0-v0;
                             float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
      { float u0=a[0],v0=a[4]; a[0]=u0+v0; a[4]=u0-v0;
        float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
        float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
        float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(a[i],xm);
          float u0=a[i];
          a[i]=((lane>>stage)&1)?(other-u0):(u0+other);
        }
      }
      float sc=0.08838834764831845f;
      float* out=y_gu_u+((size_t)u*MR+t)*1024;
      #pragma unroll
      for(int i=0;i<8;i++) out[row0+i]=a[i]*sc*dout[row0+i];
    }
    __syncthreads();
  }
}

template<int MR,int K0,int K1,int L,int LOGN,int W>
DEV void moe_down_mr_frac_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_u, int e, uint32_t selpack, int nsel,
        const float* __restrict__ uq_w, const int32_t* __restrict__ uq_slot,
        float* __restrict__ y_part, int u, const float* __restrict__ lut,
        float (*s_acc)[32][8]){
  constexpr int BP=2*(K0+K1); constexpr int NW16=(8*BP)/16;
  constexpr int NCG=64;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  const uint16_t* base=(const uint16_t*)(packed+(size_t)off[e]);
  const uint16_t* prow=base+(size_t)tr*NCG*32*NW16;
  const float* sub=su+(size_t)e*2048;
  int row0=tr*256+lane*8;
  for(int kk=0;kk<nsel;kk++){
    int t=(int)((selpack>>(3*kk))&7u);
    float acc[8]={0,0,0,0,0,0,0,0};
    for(int cg=warp;cg<NCG;cg+=W){
      const uint16_t* p=prow+((size_t)cg*32+lane)*NW16;
      uint64_t b[3];
      q4_frac_load<NW16>(p,b);
      #pragma unroll
      for(int c=0;c<8;c++){
        uint32_t seg=q4_frac_seg(b,c*BP,BP);
        uint32_t pseg=q4_ds_prev(seg,lane);
        uint32_t bits=((uint32_t)seg<<L)|((uint32_t)pseg>>(BP-L));
        float xe=xr_u[((size_t)u*MR+t)*512+cg*8+c];
        uint32_t Wd0=bits&((1u<<(L+K0))-1u);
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
      for(int i=0;i<8;i+=2){ float u0=a[i], v0=a[i+1]; a[i]=u0+v0; a[i+1]=u0-v0; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u0=a[i], v0=a[i+2]; a[i]=u0+v0; a[i+2]=u0-v0;
                             float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
      { float u0=a[0],v0=a[4]; a[0]=u0+v0; a[4]=u0-v0;
        float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
        float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
        float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(a[i],xm);
          float u0=a[i];
          a[i]=((lane>>stage)&1)?(other-u0):(u0+other);
        }
      }
      float sc=0.08838834764831845f;
      float we=uq_w[u*8+t];
      int slot=uq_slot[u*8+t];
      float* out=y_part+((size_t)t*8+slot)*2048;
      #pragma unroll
      for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
    }
    __syncthreads();
  }
}

template<int MR>
__global__ void __launch_bounds__(512) moe_gateup_mr_mixed_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot,
        const int32_t* __restrict__ uq_ids, const uint8_t* __restrict__ uq_mask,
        const int32_t* __restrict__ uq_count, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_gu_u, const float* __restrict__ lut7,
        const float* __restrict__ lut10){
  __shared__ float s_acc[16][32][8];
  int u=blockIdx.y;
  if(u>=uq_count[0]) return;
  uint32_t mask=(uint32_t)uq_mask[u];
  if(!mask) return;
  uint32_t selpack=0u; int nsel=0;
  #pragma unroll
  for(int t=0;t<MR;t++) if(mask&(1u<<t)){ selpack|=(uint32_t)t<<(3*nsel); nsel++; }
  int e=uq_ids[u]; int r=rate_of[e];
  #define GU_DISP_F(NP_) if(nsel==NP_){ \
    if(r==0) moe_gateup_mr_body<MR,NP_,4,10,7,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut7,s_acc); \
    else if(r==1) moe_gateup_mr_body<MR,NP_,5,9,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else if(r==2) moe_gateup_mr_body<MR,NP_,6,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else if(r==3) moe_gateup_mr_frac_body<MR,5,6,10,10,16>(packed,off,su,sv,dout,xrot,e,selpack,nsel,y_gu_u,u,lut10,s_acc); \
    else if(r==4) moe_gateup_mr_body<MR,NP_,8,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else if(r==5) moe_gateup_mr_body<MR,NP_,7,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else moe_gateup_mr_frac_body<MR,4,5,10,10,16>(packed,off,su,sv,dout,xrot,e,selpack,nsel,y_gu_u,u,lut10,s_acc); return; }
  #define GU_DISP_U(NP_) if(nsel==NP_){ \
    if(r==0) moe_gateup_mr_body_u2<MR,NP_,4,10,7,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut7,s_acc); \
    else if(r==1) moe_gateup_mr_body_u2<MR,NP_,5,9,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else if(r==2) moe_gateup_mr_body_u2<MR,NP_,6,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else if(r==3) moe_gateup_mr_frac_body<MR,5,6,10,10,16>(packed,off,su,sv,dout,xrot,e,selpack,nsel,y_gu_u,u,lut10,s_acc); \
    else if(r==4) moe_gateup_mr_body_u2<MR,NP_,8,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else if(r==5) moe_gateup_mr_body_u2<MR,NP_,7,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else moe_gateup_mr_frac_body<MR,4,5,10,10,16>(packed,off,su,sv,dout,xrot,e,selpack,nsel,y_gu_u,u,lut10,s_acc); return; }
  #define GU_DISP(NP_) if constexpr(MR>=NP_){ if constexpr(MR>=7 && NP_>=5){ GU_DISP_U(NP_) } else { GU_DISP_F(NP_) } }
  GU_DISP(1) GU_DISP(2) GU_DISP(3) GU_DISP(4) GU_DISP(5) GU_DISP(6) GU_DISP(7) GU_DISP(8)
  #undef GU_DISP
  #undef GU_DISP_F
  #undef GU_DISP_U
}

template<int MR>
__global__ void __launch_bounds__(512) moe_gateup_mr_legacy_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ sv,
        const float* __restrict__ dout, const float* __restrict__ xrot,
        const int32_t* __restrict__ uq_ids, const uint8_t* __restrict__ uq_mask,
        const int32_t* __restrict__ uq_count, const int8_t* __restrict__ rate_of,
        float* __restrict__ y_gu_u, const float* __restrict__ lut7,
        const float* __restrict__ lut10){
  __shared__ float s_acc[16][32][8];
  int u=blockIdx.y;
  if(u>=uq_count[0]) return;
  uint32_t mask=(uint32_t)uq_mask[u];
  if(!mask) return;
  uint32_t selpack=0u; int nsel=0;
  #pragma unroll
  for(int t=0;t<MR;t++) if(mask&(1u<<t)){ selpack|=(uint32_t)t<<(3*nsel); nsel++; }
  int e=uq_ids[u]; int r=rate_of[e];
  #define GU_DISP_F_L(NP_) if(nsel==NP_){ \
    if(r==0) moe_gateup_mr_body<MR,NP_,4,10,7,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut7,s_acc); \
    else if(r==1) moe_gateup_mr_body<MR,NP_,5,9,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else moe_gateup_mr_body<MR,NP_,6,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); return; }
  #define GU_DISP_U_L(NP_) if(nsel==NP_){ \
    if(r==0) moe_gateup_mr_body_u2<MR,NP_,4,10,7,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut7,s_acc); \
    else if(r==1) moe_gateup_mr_body_u2<MR,NP_,5,9,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); \
    else moe_gateup_mr_body_u2<MR,NP_,6,8,10,16>(packed,off,su,sv,dout,xrot,e,selpack,y_gu_u,u,lut10,s_acc); return; }
  #define GU_DISP_L(NP_) if constexpr(MR>=NP_){ if constexpr(MR>=7 && NP_>=5){ GU_DISP_U_L(NP_) } else { GU_DISP_F_L(NP_) } }
  GU_DISP_L(1) GU_DISP_L(2) GU_DISP_L(3) GU_DISP_L(4) GU_DISP_L(5) GU_DISP_L(6) GU_DISP_L(7) GU_DISP_L(8)
  #undef GU_DISP_L
  #undef GU_DISP_F_L
  #undef GU_DISP_U_L
}

__global__ void __launch_bounds__(512) moe_prep_mr_kernel(
        const float* __restrict__ y_gu_u, const float* __restrict__ dn_sv,
        const float* __restrict__ din512, const int32_t* __restrict__ uq_ids,
        const uint8_t* __restrict__ uq_mask, const int32_t* __restrict__ uq_count,
        float* __restrict__ xr_u, int MR){
  int flat=blockIdx.x, tid=threadIdx.x;
  if(flat>=MR*8*MR) return;
  int u=flat/MR, t=flat-u*MR;
  if(u>=uq_count[0]) return;
  if(!(uq_mask[u]&(1u<<t))) return;
  int e=uq_ids[u];
  const float* gu=y_gu_u+((size_t)u*MR+t)*1024;
  __shared__ float sA[512];
  __shared__ float sB[512];
  float g=gu[tid], uv=gu[512+tid];
  float av=siluf(g)*uv*din512[tid];
  fwht512_1x512(av,sA,sB,tid);
  float sc512=rsqrtf(512.0f);
  const float* svb=dn_sv+(size_t)e*512;
  xr_u[((size_t)u*MR+t)*512+tid]=av*sc512*svb[tid];
}

template<int MR,int NP,int K,int L,int LOGN,int W>
DEV void moe_down_mr_body(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_u, int e, uint32_t selpack,
        const float* __restrict__ uq_w, const int32_t* __restrict__ uq_slot,
        float* __restrict__ y_part, int u, const float* __restrict__ lut,
        float (*s_acc)[32][8]){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int NCG=64;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* sub=su+(size_t)e*2048;
  float acc[NP][8];
  #pragma unroll
  for(int k=0;k<NP;k++){ for(int i=0;i<8;i++) acc[k][i]=0.f; }
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(K<=6){
      #pragma unroll
      for(int jj=0;jj<K;jj++) pw[jj]=q4_ds_prev(w[jj],lane);
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev;
      if constexpr(K<=6) prev=extract_col_seg<K>(pw,c);
      else prev=q4_ds_prev(segv,lane);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe[NP];
      #pragma unroll
      for(int k=0;k<NP;k++){
        int t=(int)((selpack>>(3*k))&7u);
        xe[k]=xr_u[((size_t)u*MR+t)*512+cg*8+c];
      }
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
        #pragma unroll
        for(int k=0;k<NP;k++){
          acc[k][sl*2+0]+=e0*xe[k];
          acc[k][sl*2+1]+=e1*xe[k];
        }
      }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int k=0;k<NP;k++){
    int t=(int)((selpack>>(3*k))&7u);
    #pragma unroll
    for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[k][i];
    __syncthreads();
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
      for(int i=0;i<8;i+=2){ float u0=a[i], v0=a[i+1]; a[i]=u0+v0; a[i+1]=u0-v0; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u0=a[i], v0=a[i+2]; a[i]=u0+v0; a[i+2]=u0-v0;
                             float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
      { float u0=a[0],v0=a[4]; a[0]=u0+v0; a[4]=u0-v0;
        float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
        float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
        float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(a[i],xm);
          float u0=a[i];
          a[i]=((lane>>stage)&1)?(other-u0):(u0+other);
        }
      }
      float sc=0.08838834764831845f;
      float we=uq_w[u*8+t];
      int slot=uq_slot[u*8+t];
      float* out=y_part+((size_t)t*8+slot)*2048;
      #pragma unroll
      for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
    }
    __syncthreads();
  }
}

template<int MR,int NP,int K,int L,int LOGN,int W>
DEV void moe_down_mr_body_u2(const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_u, int e, uint32_t selpack,
        const float* __restrict__ uq_w, const int32_t* __restrict__ uq_slot,
        float* __restrict__ y_part, int u, const float* __restrict__ lut,
        float (*s_acc)[32][8]){
  constexpr int BP=4*K;
  constexpr uint32_t WMASK=(1u<<(L+K))-1u;
  constexpr int NCG=64;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int tr=blockIdx.x;
  const uint32_t* prow=packed+(size_t)off[e]+(size_t)tr*NCG*32*K;
  const float* sub=su+(size_t)e*2048;
  float acc[NP][8];
  #pragma unroll
  for(int k=0;k<NP;k++){ for(int i=0;i<8;i++) acc[k][i]=0.f; }
  for(int cg=warp;cg<NCG;cg+=W){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    if constexpr(K<=6){
      #pragma unroll
      for(int jj=0;jj<K;jj++) pw[jj]=q4_ds_prev(w[jj],lane);
    }
    #pragma unroll 2
    for(int c=0;c<8;c++){
      uint32_t segv=extract_col_seg<K>(w,c);
      uint32_t prev;
      if constexpr(K<=6) prev=extract_col_seg<K>(pw,c);
      else prev=q4_ds_prev(segv,lane);
      uint64_t bits64=0; uint32_t bits32=0;
      if constexpr(BP+L<=32) bits32=((uint32_t)segv<<L)|((uint32_t)prev>>(BP-L));
      else bits64=((uint64_t)segv<<L)|((uint64_t)prev>>(BP-L));
      float xe[NP];
      #pragma unroll
      for(int k=0;k<NP;k++){
        int t=(int)((selpack>>(3*k))&7u);
        xe[k]=xr_u[((size_t)u*MR+t)*512+cg*8+c];
      }
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd;
        if constexpr(BP+L<=32) Wd=(bits32>>(sl*K))&WMASK;
        else Wd=(uint32_t)((bits64>>(sl*K))&(uint64_t)WMASK);
        float e0,e1; emit_pair<LOGN>(Wd,lut,e0,e1);
        #pragma unroll
        for(int k=0;k<NP;k++){
          acc[k][sl*2+0]+=e0*xe[k];
          acc[k][sl*2+1]+=e1*xe[k];
        }
      }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int k=0;k<NP;k++){
    int t=(int)((selpack>>(3*k))&7u);
    #pragma unroll
    for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[k][i];
    __syncthreads();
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
      for(int i=0;i<8;i+=2){ float u0=a[i], v0=a[i+1]; a[i]=u0+v0; a[i+1]=u0-v0; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u0=a[i], v0=a[i+2]; a[i]=u0+v0; a[i+2]=u0-v0;
                             float u2=a[i+1], v2=a[i+3]; a[i+1]=u2+v2; a[i+3]=u2-v2; }
      { float u0=a[0],v0=a[4]; a[0]=u0+v0; a[4]=u0-v0;
        float u2=a[1],v2=a[5]; a[1]=u2+v2; a[5]=u2-v2;
        float u3=a[2],v3=a[6]; a[2]=u3+v3; a[6]=u3-v3;
        float u4=a[3],v4=a[7]; a[3]=u4+v4; a[7]=u4-v4; }
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(a[i],xm);
          float u0=a[i];
          a[i]=((lane>>stage)&1)?(other-u0):(u0+other);
        }
      }
      float sc=0.08838834764831845f;
      float we=uq_w[u*8+t];
      int slot=uq_slot[u*8+t];
      float* out=y_part+((size_t)t*8+slot)*2048;
      #pragma unroll
      for(int i=0;i<8;i++) out[row0+i]=we*a[i]*sc*dout[row0+i];
    }
    __syncthreads();
  }
}

template<int MR>
__global__ void __launch_bounds__(512) moe_down_mr_mixed_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_u, const int32_t* __restrict__ uq_ids,
        const uint8_t* __restrict__ uq_mask, const float* __restrict__ uq_w,
        const int32_t* __restrict__ uq_slot, const int32_t* __restrict__ uq_count,
        const int8_t* __restrict__ rate_of, float* __restrict__ y_part,
        const float* __restrict__ lut7, const float* __restrict__ lut10){
  __shared__ float s_acc[16][32][8];
  int u=blockIdx.y;
  if(u>=uq_count[0]) return;
  uint32_t mask=(uint32_t)uq_mask[u];
  if(!mask) return;
  uint32_t selpack=0u; int nsel=0;
  #pragma unroll
  for(int t=0;t<MR;t++) if(mask&(1u<<t)){ selpack|=(uint32_t)t<<(3*nsel); nsel++; }
  int e=uq_ids[u]; int r=rate_of[e];
  #define MD_DISP_F(NP_) if(nsel==NP_){ \
    if(r==0) moe_down_mr_body<MR,NP_,4,10,7,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut7,s_acc); \
    else if(r==1) moe_down_mr_body<MR,NP_,5,9,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==2) moe_down_mr_body<MR,NP_,6,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==3) moe_down_mr_frac_body<MR,5,6,10,10,16>(packed,off,su,dout,xr_u,e,selpack,nsel,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==4) moe_down_mr_body<MR,NP_,8,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==5) moe_down_mr_body<MR,NP_,7,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else moe_down_mr_frac_body<MR,4,5,10,10,16>(packed,off,su,dout,xr_u,e,selpack,nsel,uq_w,uq_slot,y_part,u,lut10,s_acc); return; }
  #define MD_DISP_U(NP_) if(nsel==NP_){ \
    if(r==0) moe_down_mr_body_u2<MR,NP_,4,10,7,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut7,s_acc); \
    else if(r==1) moe_down_mr_body_u2<MR,NP_,5,9,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==2) moe_down_mr_body_u2<MR,NP_,6,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==3) moe_down_mr_frac_body<MR,5,6,10,10,16>(packed,off,su,dout,xr_u,e,selpack,nsel,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==4) moe_down_mr_body_u2<MR,NP_,8,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else if(r==5) moe_down_mr_body_u2<MR,NP_,7,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else moe_down_mr_frac_body<MR,4,5,10,10,16>(packed,off,su,dout,xr_u,e,selpack,nsel,uq_w,uq_slot,y_part,u,lut10,s_acc); return; }
  #define MD_DISP(NP_) if constexpr(MR>=NP_){ if constexpr(MR>=7 && NP_>=5){ MD_DISP_U(NP_) } else { MD_DISP_F(NP_) } }
  MD_DISP(1) MD_DISP(2) MD_DISP(3) MD_DISP(4) MD_DISP(5) MD_DISP(6) MD_DISP(7) MD_DISP(8)
  #undef MD_DISP
  #undef MD_DISP_F
  #undef MD_DISP_U
}

template<int MR>
__global__ void __launch_bounds__(512) moe_down_mr_legacy_kernel(
        const uint32_t* __restrict__ packed, const uint32_t* __restrict__ off,
        const float* __restrict__ su, const float* __restrict__ dout,
        const float* __restrict__ xr_u, const int32_t* __restrict__ uq_ids,
        const uint8_t* __restrict__ uq_mask, const float* __restrict__ uq_w,
        const int32_t* __restrict__ uq_slot, const int32_t* __restrict__ uq_count,
        const int8_t* __restrict__ rate_of, float* __restrict__ y_part,
        const float* __restrict__ lut7, const float* __restrict__ lut10){
  __shared__ float s_acc[16][32][8];
  int u=blockIdx.y;
  if(u>=uq_count[0]) return;
  uint32_t mask=(uint32_t)uq_mask[u];
  if(!mask) return;
  uint32_t selpack=0u; int nsel=0;
  #pragma unroll
  for(int t=0;t<MR;t++) if(mask&(1u<<t)){ selpack|=(uint32_t)t<<(3*nsel); nsel++; }
  int e=uq_ids[u]; int r=rate_of[e];
  #define MD_DISP_F_L(NP_) if(nsel==NP_){ \
    if(r==0) moe_down_mr_body<MR,NP_,4,10,7,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut7,s_acc); \
    else if(r==1) moe_down_mr_body<MR,NP_,5,9,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else moe_down_mr_body<MR,NP_,6,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); return; }
  #define MD_DISP_U_L(NP_) if(nsel==NP_){ \
    if(r==0) moe_down_mr_body_u2<MR,NP_,4,10,7,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut7,s_acc); \
    else if(r==1) moe_down_mr_body_u2<MR,NP_,5,9,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); \
    else moe_down_mr_body_u2<MR,NP_,6,8,10,16>(packed,off,su,dout,xr_u,e,selpack,uq_w,uq_slot,y_part,u,lut10,s_acc); return; }
  #define MD_DISP_L(NP_) if constexpr(MR>=NP_){ if constexpr(MR>=7 && NP_>=5){ MD_DISP_U_L(NP_) } else { MD_DISP_F_L(NP_) } }
  MD_DISP_L(1) MD_DISP_L(2) MD_DISP_L(3) MD_DISP_L(4) MD_DISP_L(5) MD_DISP_L(6) MD_DISP_L(7) MD_DISP_L(8)
  #undef MD_DISP_L
  #undef MD_DISP_F_L
  #undef MD_DISP_U_L
}

template<int MR>
__global__ void __launch_bounds__(128) moe_combine_mr_kernel(
        const float* __restrict__ y_part, const float* __restrict__ y_shared,
        const float* __restrict__ router_out, float* __restrict__ h,
        const float* __restrict__ inj){
  int t=blockIdx.y, tid=threadIdx.x, row=blockIdx.x*128+tid;
  if(row>=2048) return;
  float routed=0.f;
  #pragma unroll
  for(int ae=0;ae<8;ae++) routed+=y_part[((size_t)t*8+ae)*2048+row];
  float sd=y_shared[(size_t)t*2048+row];
  float out=routed+sigmoidf(router_out[(size_t)t*257+256])*sd;
  float* hr=h+(size_t)t*8192;
  const float* ij=inj+t*4;
  hr[row]+=out*ij[0]; hr[2048+row]+=out*ij[1];
  hr[4096+row]+=out*ij[2]; hr[6144+row]+=out*ij[3];
}

// exp129 fused multi-token verify helpers
template<int MR>
__global__ void __launch_bounds__(1024) prewht_mr_kernel(
        const float* __restrict__ x, const float* __restrict__ din, float* __restrict__ out){
  __shared__ float bufA[2048];
  __shared__ float bufB[2048];
  int b=blockIdx.x, t=blockIdx.y, tid=threadIdx.x;
  int base=b*2048;
  const float* xb=x+(size_t)t*4096;
  const float* db=din+base;
  float x0=xb[base+tid]*db[tid];
  float x1=xb[base+1024+tid]*db[1024+tid];
  fwht2048_2x1024(x0,x1,bufA,bufB,tid);
  float sc=rsqrtf(2048.0f);
  float* ob=out+(size_t)t*4096+base;
  ob[tid]=x0*sc; ob[1024+tid]=x1*sc;
}

template<int MR>
__global__ void __launch_bounds__(256) gdn_conv_ba_mr_kernel(
        const float* __restrict__ xall, const uint16_t* __restrict__ w,
        float* __restrict__ state, float* __restrict__ outall,
        const float* __restrict__ mixedall, const uint16_t* __restrict__ ba_w,
        float* __restrict__ ba_all, int C){
  __shared__ float red[2][8];
  int b=blockIdx.x, tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int c=b*256+tid;
  int r0=b*2, r1=r0+1;
  int j=tid*8;
  const uint16_t* wr0=ba_w+(size_t)r0*2048+j;
  const uint16_t* wr1=ba_w+(size_t)r1*2048+j;
  uint4 w0=*reinterpret_cast<const uint4*>(wr0);
  uint4 w1=*reinterpret_cast<const uint4*>(wr1);
  uint32_t u0=w0.x,u1=w0.y,u2=w0.z,u3=w0.w;
  uint32_t t0=w1.x,t1=w1.y,t2=w1.z,t3=w1.w;
  float wa0=b2f((uint16_t)(u0&0xFFFFu)),wa1=b2f((uint16_t)(u0>>16));
  float wa2=b2f((uint16_t)(u1&0xFFFFu)),wa3=b2f((uint16_t)(u1>>16));
  float wa4=b2f((uint16_t)(u2&0xFFFFu)),wa5=b2f((uint16_t)(u2>>16));
  float wa6=b2f((uint16_t)(u3&0xFFFFu)),wa7=b2f((uint16_t)(u3>>16));
  float wb0=b2f((uint16_t)(t0&0xFFFFu)),wb1=b2f((uint16_t)(t0>>16));
  float wb2=b2f((uint16_t)(t1&0xFFFFu)),wb3=b2f((uint16_t)(t1>>16));
  float wb4=b2f((uint16_t)(t2&0xFFFFu)),wb5=b2f((uint16_t)(t2>>16));
  float wb6=b2f((uint16_t)(t3&0xFFFFu)),wb7=b2f((uint16_t)(t3>>16));
  for(int mr=0;mr<MR;mr++){
    const float* x=xall+(size_t)mr*C;
    if(c<C){
      const uint16_t* wc=w+(size_t)c*4;
      float s0=state[0*C+c], s1=state[1*C+c], s2=state[2*C+c];
      float acc=b2f(wc[0])*s0 + b2f(wc[1])*s1 + b2f(wc[2])*s2 + b2f(wc[3])*x[c];
      outall[(size_t)mr*C+c]=siluf(acc);
      state[0*C+c]=s1; state[1*C+c]=s2; state[2*C+c]=x[c];
    }
    const float* mixed=mixedall+(size_t)mr*2048+j;
    float x0=mixed[0],x1=mixed[1],x2=mixed[2],x3=mixed[3];
    float x4=mixed[4],x5=mixed[5],x6=mixed[6],x7=mixed[7];
    float a0=((x0*wa0+x1*wa1)+(x2*wa2+x3*wa3))+((x4*wa4+x5*wa5)+(x6*wa6+x7*wa7));
    float a1=((x0*wb0+x1*wb1)+(x2*wb2+x3*wb3))+((x4*wb4+x5*wb5)+(x6*wb6+x7*wb7));
    a0=warp_sum_down(a0); a1=warp_sum_down(a1);
    if(lane==0){ red[0][warp]=a0; red[1][warp]=a1; }
    __syncthreads();
    if(tid==0){
      float s0=0.f,s1=0.f;
      #pragma unroll
      for(int k=0;k<8;k++){ s0+=red[0][k]; s1+=red[1][k]; }
      ba_all[(size_t)mr*64+r0]=s0; ba_all[(size_t)mr*64+r1]=s1;
    }
    __syncthreads();
  }
}

template<int MR>
__global__ void __launch_bounds__(256) gdn_recurrent2_mr_kernel(
        const float* __restrict__ qkv_all, const float* __restrict__ zall,
        const float* __restrict__ ba_all,
        const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
        const uint16_t* __restrict__ norm_w, float* __restrict__ state,
        float* __restrict__ outall, float eps){
  int h=blockIdx.x, tid=threadIdx.x;
  int i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  __shared__ float redq[8], redk[8], redo[8];
  __shared__ float sqs[128], sks[128], skv[256];
  float* S=state+(size_t)h*128*128;
  int k0=grp*64, k1=k0+64;
  float Alog=b2f(A_log[h]); float dtb=b2f(dt_bias[h]);
  for(int mr=0;mr<MR;mr++){
    const float* qkv=qkv_all+(size_t)mr*8192;
    const float* zz=zall+(size_t)mr*4096;
    const float* ba=ba_all+(size_t)mr*64;
    float qraw=0.f, kraw=0.f;
    if(grp==0){ qraw=qkv[kh*128+i]; kraw=qkv[2048+kh*128+i]; }
    float sq=warp_sum_down(qraw*qraw);
    float sk=warp_sum_down(kraw*kraw);
    if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
    __syncthreads();
    if(grp==0){
      float sumq=redq[0]+redq[1]+redq[2]+redq[3];
      float sumk=redk[0]+redk[1]+redk[2]+redk[3];
      sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
      sks[i]=kraw*rsqrtf(sumk+eps);
    }
    float vval=qkv[4096+h*128+i];
    float beta=sigmoidf(ba[h]);
    float g=-expf(Alog)*softplusf(ba[32+h]+dtb);
    float decay=expf(g);
    __syncthreads();
    float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
    for(int kk=k0;kk<k1;kk+=4){
      kv0+=S[(size_t)(kk+0)*128+i]*sks[kk+0];
      kv1+=S[(size_t)(kk+1)*128+i]*sks[kk+1];
      kv2+=S[(size_t)(kk+2)*128+i]*sks[kk+2];
      kv3+=S[(size_t)(kk+3)*128+i]*sks[kk+3];
    }
    float kv=(kv0+kv1)+(kv2+kv3);
    skv[tid]=kv;
    __syncthreads();
    float kv_tot=skv[i]+skv[128+i];
    float delta=(vval-kv_tot*decay)*beta;
    float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
    for(int kk=k0;kk<k1;kk+=4){
      float ns0=S[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
      float ns1=S[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
      float ns2=S[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
      float ns3=S[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
      S[(size_t)(kk+0)*128+i]=ns0; S[(size_t)(kk+1)*128+i]=ns1;
      S[(size_t)(kk+2)*128+i]=ns2; S[(size_t)(kk+3)*128+i]=ns3;
      o0+=ns0*sqs[kk+0]; o1+=ns1*sqs[kk+1];
      o2+=ns2*sqs[kk+2]; o3+=ns3*sqs[kk+3];
    }
    float o=(o0+o1)+(o2+o3);
    skv[tid]=o;
    __syncthreads();
    float o_tot=skv[i]+skv[128+i];
    if(grp==0){
      float so=warp_sum_down(o_tot*o_tot);
      if(lane==0 && warp<4) redo[warp]=so;
    }
    __syncthreads();
    if(grp==0){
      float sumo=redo[0]+redo[1]+redo[2]+redo[3];
      float rstd=rsqrtf(sumo/128.0f+eps);
      float wv=b2f(norm_w[i]);
      outall[(size_t)mr*4096+h*128+i]=(o_tot*rstd)*wv*sigmoidf(zz[h*128+i]);
    }
    __syncthreads();
  }
}


// ==================== exp134 independent-slot batched decode ====================
// Same arithmetic as the exp129 MR kernels; each row mr owns isolated GDN
// conv / recurrent state slabs ([MR,3,C] and [MR,32,128,128]).  Slots are
// parallelized across grid blocks (one block per (slot, head/chunk)) so latency
// does not scale linearly with B.
template<int MR>
__global__ void __launch_bounds__(256) gdn_conv_ba_batch_kernel(
        const float* __restrict__ xall, const uint16_t* __restrict__ w,
        float* __restrict__ state_all, float* __restrict__ outall,
        const float* __restrict__ mixedall, const uint16_t* __restrict__ ba_w,
        float* __restrict__ ba_all, int C){
  __shared__ float red[2][8];
  int mrb=blockIdx.x, b=mrb&31;
  int mr=mrb>>5;
  if(mr>=MR) return;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int c=b*256+tid;
  int r0=b*2, r1=r0+1;
  int j=tid*8;
  float* state=state_all+(size_t)mr*3*C;
  const uint16_t* wr0=ba_w+(size_t)r0*2048+j;
  const uint16_t* wr1=ba_w+(size_t)r1*2048+j;
  uint4 w0=*reinterpret_cast<const uint4*>(wr0);
  uint4 w1=*reinterpret_cast<const uint4*>(wr1);
  uint32_t u0=w0.x,u1=w0.y,u2=w0.z,u3=w0.w;
  uint32_t t0=w1.x,t1=w1.y,t2=w1.z,t3=w1.w;
  float wa0=b2f((uint16_t)(u0&0xFFFFu)),wa1=b2f((uint16_t)(u0>>16));
  float wa2=b2f((uint16_t)(u1&0xFFFFu)),wa3=b2f((uint16_t)(u1>>16));
  float wa4=b2f((uint16_t)(u2&0xFFFFu)),wa5=b2f((uint16_t)(u2>>16));
  float wa6=b2f((uint16_t)(u3&0xFFFFu)),wa7=b2f((uint16_t)(u3>>16));
  float wb0=b2f((uint16_t)(t0&0xFFFFu)),wb1=b2f((uint16_t)(t0>>16));
  float wb2=b2f((uint16_t)(t1&0xFFFFu)),wb3=b2f((uint16_t)(t1>>16));
  float wb4=b2f((uint16_t)(t2&0xFFFFu)),wb5=b2f((uint16_t)(t2>>16));
  float wb6=b2f((uint16_t)(t3&0xFFFFu)),wb7=b2f((uint16_t)(t3>>16));
  const float* x=xall+(size_t)mr*C;
  if(c<C){
    const uint16_t* wc=w+(size_t)c*4;
    float s0=state[0*C+c], s1=state[1*C+c], s2=state[2*C+c];
    float acc=b2f(wc[0])*s0 + b2f(wc[1])*s1 + b2f(wc[2])*s2 + b2f(wc[3])*x[c];
    outall[(size_t)mr*C+c]=siluf(acc);
    state[0*C+c]=s1; state[1*C+c]=s2; state[2*C+c]=x[c];
  }
  const float* mixed=mixedall+(size_t)mr*2048+j;
  float x0=mixed[0],x1=mixed[1],x2=mixed[2],x3=mixed[3];
  float x4=mixed[4],x5=mixed[5],x6=mixed[6],x7=mixed[7];
  float a0=((x0*wa0+x1*wa1)+(x2*wa2+x3*wa3))+((x4*wa4+x5*wa5)+(x6*wa6+x7*wa7));
  float a1=((x0*wb0+x1*wb1)+(x2*wb2+x3*wb3))+((x4*wb4+x5*wb5)+(x6*wb6+x7*wb7));
  a0=warp_sum_down(a0); a1=warp_sum_down(a1);
  if(lane==0){ red[0][warp]=a0; red[1][warp]=a1; }
  __syncthreads();
  if(tid==0){
    float s0=0.f,s1=0.f;
    #pragma unroll
    for(int k=0;k<8;k++){ s0+=red[0][k]; s1+=red[1][k]; }
    ba_all[(size_t)mr*64+r0]=s0; ba_all[(size_t)mr*64+r1]=s1;
  }
}

template<int MR>
__global__ void __launch_bounds__(256) gdn_recurrent2_batch_kernel(
        const float* __restrict__ qkv_all, const float* __restrict__ zall,
        const float* __restrict__ ba_all,
        const uint16_t* __restrict__ A_log, const uint16_t* __restrict__ dt_bias,
        const uint16_t* __restrict__ norm_w, float* __restrict__ state_all,
        float* __restrict__ outall, float eps){
  int mh=blockIdx.x;
  int mr=mh>>5, h=mh&31;
  if(mr>=MR) return;
  int tid=threadIdx.x;
  int i=tid&127, grp=tid>>7;
  int lane=tid&31, warp=tid>>5;
  int kh=h>>1;
  __shared__ float redq[8], redk[8], redo[8];
  __shared__ float sqs[128], sks[128], skv[256];
  int k0=grp*64, k1=k0+64;
  float Alog=b2f(A_log[h]); float dtb=b2f(dt_bias[h]);
  float* S=state_all+(((size_t)mr*32+h)*128*128);
  const float* qkv=qkv_all+(size_t)mr*8192;
  const float* zz=zall+(size_t)mr*4096;
  const float* ba=ba_all+(size_t)mr*64;
  float qraw=0.f, kraw=0.f;
  if(grp==0){ qraw=qkv[kh*128+i]; kraw=qkv[2048+kh*128+i]; }
  float sq=warp_sum_down(qraw*qraw);
  float sk=warp_sum_down(kraw*kraw);
  if(lane==0 && warp<4){ redq[warp]=sq; redk[warp]=sk; }
  __syncthreads();
  if(grp==0){
    float sumq=redq[0]+redq[1]+redq[2]+redq[3];
    float sumk=redk[0]+redk[1]+redk[2]+redk[3];
    sqs[i]=qraw*rsqrtf(sumq+eps)*rsqrtf(128.0f);
    sks[i]=kraw*rsqrtf(sumk+eps);
  }
  float vval=qkv[4096+h*128+i];
  float beta=sigmoidf(ba[h]);
  float g=-expf(Alog)*softplusf(ba[32+h]+dtb);
  float decay=expf(g);
  __syncthreads();
  float kv0=0.f,kv1=0.f,kv2=0.f,kv3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    kv0+=S[(size_t)(kk+0)*128+i]*sks[kk+0];
    kv1+=S[(size_t)(kk+1)*128+i]*sks[kk+1];
    kv2+=S[(size_t)(kk+2)*128+i]*sks[kk+2];
    kv3+=S[(size_t)(kk+3)*128+i]*sks[kk+3];
  }
  float kv=(kv0+kv1)+(kv2+kv3);
  skv[tid]=kv;
  __syncthreads();
  float kv_tot=skv[i]+skv[128+i];
  float delta=(vval-kv_tot*decay)*beta;
  float o0=0.f,o1=0.f,o2=0.f,o3=0.f;
  for(int kk=k0;kk<k1;kk+=4){
    float ns0=S[(size_t)(kk+0)*128+i]*decay + sks[kk+0]*delta;
    float ns1=S[(size_t)(kk+1)*128+i]*decay + sks[kk+1]*delta;
    float ns2=S[(size_t)(kk+2)*128+i]*decay + sks[kk+2]*delta;
    float ns3=S[(size_t)(kk+3)*128+i]*decay + sks[kk+3]*delta;
    S[(size_t)(kk+0)*128+i]=ns0; S[(size_t)(kk+1)*128+i]=ns1;
    S[(size_t)(kk+2)*128+i]=ns2; S[(size_t)(kk+3)*128+i]=ns3;
    o0+=ns0*sqs[kk+0]; o1+=ns1*sqs[kk+1];
    o2+=ns2*sqs[kk+2]; o3+=ns3*sqs[kk+3];
  }
  float o=(o0+o1)+(o2+o3);
  skv[tid]=o;
  __syncthreads();
  float o_tot=skv[i]+skv[128+i];
  if(grp==0){
    float so=warp_sum_down(o_tot*o_tot);
    if(lane==0 && warp<4) redo[warp]=so;
  }
  __syncthreads();
  if(grp==0){
    float sumo=redo[0]+redo[1]+redo[2]+redo[3];
    float rstd=rsqrtf(sumo/128.0f+eps);
    float wv=b2f(norm_w[i]);
    outall[(size_t)mr*4096+h*128+i]=(o_tot*rstd)*wv*sigmoidf(zz[h*128+i]);
  }
}


// ---- exp134 multi-slot QSA kernels: blockIdx.y indexes the independent slot ----
template<int KVMODE>
__global__ void __launch_bounds__(256) qsa_post_fused_slots_kernel(
        const float* __restrict__ qproj_all, const uint16_t* __restrict__ qnorm_w,
        const float* __restrict__ kproj_all, const float* __restrict__ vproj_all,
        const uint16_t* __restrict__ knorm_w, const float* __restrict__ cos_tab,
        const float* __restrict__ sin_tab, const int32_t* __restrict__ pos_all,
        void* __restrict__ kcache_all, void* __restrict__ vcache_all,
        uint16_t* __restrict__ kscale_all, uint16_t* __restrict__ vscale_all,
        float* __restrict__ qbuf_all, float* __restrict__ gatebuf_all,
        const float* __restrict__ qk_all, const uint16_t* __restrict__ qln_w,
        const uint16_t* __restrict__ kln_w, float* __restrict__ qidx_all,
        float* __restrict__ tail_all, float* __restrict__ gk_all, float eps,
        int64_t kc_stride, int64_t vc_stride, int64_t ks_stride, int64_t vs_stride,
        int64_t gk_stride){
  __shared__ float red[8];
  __shared__ float qs[256];
  __shared__ float mred[2][8];
  __shared__ float sscale[2];
  int slot=blockIdx.y, b=blockIdx.x, tid=threadIdx.x, lane=tid&31;
  int pos=pos_all[slot];
  const float* qproj=qproj_all+(size_t)slot*8192;
  const float* kproj=kproj_all+(size_t)slot*512;
  const float* vproj=vproj_all+(size_t)slot*512;
  const float* qk_out=qk_all+(size_t)slot*640;
  float* qbuf=qbuf_all+(size_t)slot*4096;
  float* gatebuf=gatebuf_all+(size_t)slot*4096;
  float* qidx=qidx_all+(size_t)slot*512;
  void* kcache=(void*)((uint8_t*)kcache_all+(size_t)slot*kc_stride);
  void* vcache=(void*)((uint8_t*)vcache_all+(size_t)slot*vc_stride);
  uint16_t* kscale=(uint16_t*)((uint8_t*)kscale_all+(size_t)slot*ks_stride);
  uint16_t* vscale=(uint16_t*)((uint8_t*)vscale_all+(size_t)slot*vs_stride);
  float* tail=tail_all+(size_t)slot*512;
  float* group_keys=gk_all+(size_t)slot*gk_stride;
  if(b<16){
    int h=b;
    float qv=qproj[h*512+tid];
    gatebuf[h*256+tid]=qproj[h*512+256+tid];
    float sq=warp_sum_down(qv*qv);
    if(lane==0) red[tid>>5]=sq;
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
    return;
  }
  if(b<18){
    int kh=b-16;
    float kv=kproj[kh*256+tid];
    float vv=vproj[kh*256+tid];
    float sq=warp_sum_down(kv*kv);
    if(lane==0) red[tid>>5]=sq;
    __syncthreads();
    if(tid==0){ float s=0.f; for(int k=0;k<8;k++) s+=red[k]; red[0]=rsqrtf(s/256.0f+eps); }
    __syncthreads();
    float kn=kv*red[0]*(1.0f+b2f(knorm_w[tid]));
    qs[tid]=kn;
    __syncthreads();
    float out=kn;
    if(tid<64){
      float c=cos_tab[(size_t)pos*64+tid];
      float s=sin_tab[(size_t)pos*64+tid];
      if(tid<32) out=kn*c - qs[tid+32]*s;
      else out=kn*c + qs[tid-32]*s;
    }
    if constexpr(KVMODE==0){
      size_t off=((size_t)pos*2+kh)*256+tid;
      ((float*)kcache)[off]=out; ((float*)vcache)[off]=vv;
    } else if constexpr(KVMODE==1){
      size_t off=((size_t)pos*2+kh)*256+tid;
      ((uint16_t*)kcache)[off]=f2b(out); ((uint16_t*)vcache)[off]=f2b(vv);
    } else if constexpr(KVMODE==2){
      size_t off=((size_t)pos*2+kh)*256+tid;
      float ak=fabsf(out), av=fabsf(vv);
      float wk=warp_all_max(ak), wv=warp_all_max(av);
      if(lane==0){ mred[0][tid>>5]=wk; mred[1][tid>>5]=wv; }
      __syncthreads();
      if(tid==0){
        float mk=0.f,mv=0.f;
        for(int k=0;k<8;k++){ mk=fmaxf(mk,mred[0][k]); mv=fmaxf(mv,mred[1][k]); }
        sscale[0]=(mk>0.f)?(mk/448.0f):1.0f; sscale[1]=(mv>0.f)?(mv/448.0f):1.0f;
        kscale[(size_t)pos*2+kh]=f2h(sscale[0]); vscale[(size_t)pos*2+kh]=f2h(sscale[1]);
      }
      __syncthreads();
      ((uint8_t*)kcache)[off]=f32_to_e4m3(out/sscale[0]);
      ((uint8_t*)vcache)[off]=f32_to_e4m3(vv/sscale[1]);
    } else {
      int grp=tid>>5;
      float wk=warp_all_max(fabsf(out)), wv=warp_all_max(fabsf(vv));
      float sk=(wk>0.f)?(wk/7.0f):1.0f; float sv=(wv>0.f)?(wv/7.0f):1.0f;
      if(lane==0){ kscale[((size_t)pos*2+kh)*8+grp]=f2h(sk); vscale[((size_t)pos*2+kh)*8+grp]=f2h(sv); }
      int qk=(int)lrintf(out/sk); if(qk<-7) qk=-7; if(qk>7) qk=7;
      int qv=(int)lrintf(vv/sv); if(qv<-7) qv=-7; if(qv>7) qv=7;
      int qk_n=__shfl_xor(qk,1), qv_n=__shfl_xor(qv,1);
      if((tid&1)==0){
        size_t bidx=(((size_t)pos*2+kh)*128)+(tid>>1);
        ((uint8_t*)kcache)[bidx]=(uint8_t)((qk&0xF)|((qk_n&0xF)<<4));
        ((uint8_t*)vcache)[bidx]=(uint8_t)((qv&0xF)|((qv_n&0xF)<<4));
      }
    }
    return;
  }
  if(b<22){
    int h=b-18;
    float qv=0.f;
    if(tid<128) qv=qk_out[h*128+tid];
    float sq=warp_sum_down(qv*qv);
    if(lane==0) red[tid>>5]=sq;
    __syncthreads();
    if(tid<128){
      float tot=red[0]+red[1]+red[2]+red[3];
      qs[tid]=qv*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(qln_w[tid]));
    }
    __syncthreads();
    if(tid<128){
      float qn=qs[tid]; float out=qn;
      if(tid<64){
        float c=cos_tab[(size_t)pos*64+tid];
        float s=sin_tab[(size_t)pos*64+tid];
        if(tid<32) out=qn*c - qs[tid+32]*s;
        else out=qn*c + qs[tid-32]*s;
      }
      qidx[h*128+tid]=out;
    }
    return;
  }
  int tslot=pos&3;
  if(tslot<3){
    if(tid<128) tail[tslot*128+tid]=qk_out[512+tid];
    return;
  }
  float mean=0.f;
  if(tid<128){
    float raw=qk_out[512+tid];
    float m0=tail[0*128+tid], m1=tail[1*128+tid], m2=tail[2*128+tid];
    tail[3*128+tid]=raw;
    mean=(m0+m1+m2+raw)*0.25f;
  }
  float sq=warp_sum_down(mean*mean);
  if(lane==0) red[tid>>5]=sq;
  __syncthreads();
  if(tid<128){
    float tot=red[0]+red[1]+red[2]+red[3];
    qs[tid]=mean*rsqrtf(tot/128.0f+eps)*(1.0f+b2f(kln_w[tid]));
  }
  __syncthreads();
  if(tid<128){
    int gp=pos-3;
    float kn=qs[tid]; float out=kn;
    if(tid<64){
      float c=cos_tab[(size_t)gp*64+tid];
      float s=sin_tab[(size_t)gp*64+tid];
      if(tid<32) out=kn*c - qs[tid+32]*s;
      else out=kn*c + qs[tid+32-64]*s;
    }
    int g=pos>>2;
    group_keys[(size_t)g*128+tid]=out;
  }
}

template<int KVMODE>
__global__ void __launch_bounds__(256) qsa_attn_pass1_slots_kernel(
        const float* __restrict__ qbuf_all, const void* __restrict__ kcache_all,
        const void* __restrict__ vcache_all, const uint16_t* __restrict__ kscale_all,
        const uint16_t* __restrict__ vscale_all, const int32_t* __restrict__ sel_all,
        const int32_t* __restrict__ pos_all, float* __restrict__ pacc_all,
        float* __restrict__ pm_all, float* __restrict__ pl_all,
        int64_t kc_stride, int64_t vc_stride, int64_t ks_stride, int64_t vs_stride){
  int slot=blockIdx.y, b=blockIdx.x;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int kh=b>>5, split=b&31;
  int qh=kh*8+warp;
  const float* qbuf=qbuf_all+(size_t)slot*4096;
  const void* kcache=(const void*)((const uint8_t*)kcache_all+(size_t)slot*kc_stride);
  const void* vcache=(const void*)((const uint8_t*)vcache_all+(size_t)slot*vc_stride);
  const uint16_t* kscale=(const uint16_t*)((const uint8_t*)kscale_all+(size_t)slot*ks_stride);
  const uint16_t* vscale=(const uint16_t*)((const uint8_t*)vscale_all+(size_t)slot*vs_stride);
  const int32_t* sel_idx=sel_all+(size_t)slot*2051;
  int pos=pos_all[slot];
  int G=(pos+1)>>2;
  bool dense=(G<=512);
  int nsel=dense? (pos+1) : (2048+((pos+1)&3));
  int start=(split*nsel)/32;
  int end=((split+1)*nsel)/32;
  __shared__ float sk[256];
  __shared__ float sv[256];
  float q[8];
  #pragma unroll
  for(int i=0;i<8;i++) q[i]=qbuf[qh*256+lane*8+i];
  float m=-1e30f, l=0.f;
  float acc[8]={0,0,0,0,0,0,0,0};
  for(int t=start;t<end;t++){
    int tok=dense? t : sel_idx[t];
    size_t idx=((size_t)tok*2+kh)*256+tid;
    if constexpr(KVMODE==0){
      sk[tid]=((const float*)kcache)[idx]; sv[tid]=((const float*)vcache)[idx];
    } else if constexpr(KVMODE==1){
      sk[tid]=b2f(((const uint16_t*)kcache)[idx]); sv[tid]=b2f(((const uint16_t*)vcache)[idx]);
    } else if constexpr(KVMODE==2){
      float ks=h2f(kscale[(size_t)tok*2+kh]); float vs=h2f(vscale[(size_t)tok*2+kh]);
      sk[tid]=ks*e4m3_to_f32(((const uint8_t*)kcache)[idx]);
      sv[tid]=vs*e4m3_to_f32(((const uint8_t*)vcache)[idx]);
    } else {
      size_t bidx=(((size_t)tok*2+kh)*128)+(tid>>1);
      uint8_t kb=((const uint8_t*)kcache)[bidx];
      uint8_t vb=((const uint8_t*)vcache)[bidx];
      int nk=(tid&1)?((kb>>4)&15):(kb&15); if(nk>=8) nk-=16;
      int nv=(tid&1)?((vb>>4)&15):(vb&15); if(nv>=8) nv-=16;
      float ks=h2f(kscale[((size_t)tok*2+kh)*8+(tid>>5)]);
      float vs=h2f(vscale[((size_t)tok*2+kh)*8+(tid>>5)]);
      sk[tid]=(float)nk*ks; sv[tid]=(float)nv*vs;
    }
    __syncthreads();
    float dot=0.f;
    #pragma unroll
    for(int i=0;i<8;i++) dot += q[i]*sk[lane*8+i];
    dot=warp_all_sum(dot);
    float sc=dot*0.0625f;
    if(sc>m){
      float corr=(l==0.f)?0.f:expf(m-sc);
      l*=corr;
      #pragma unroll
      for(int i=0;i<8;i++) acc[i]*=corr;
      m=sc;
    }
    float p=expf(sc-m);
    l+=p;
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]+=p*sv[lane*8+i];
    __syncthreads();
  }
  size_t g=(size_t)slot*512+(size_t)qh*32+split;
  float* dst=pacc_all+g*256+lane*8;
  #pragma unroll
  for(int i=0;i<8;i++) dst[i]=acc[i];
  if(lane==0){ pm_all[g]=m; pl_all[g]=l; }
}

template<int MR>
__global__ void __launch_bounds__(128) qsa_attn_pass2_slots_kernel(
        const float* __restrict__ pacc, const float* __restrict__ pm,
        const float* __restrict__ pl, float* __restrict__ out_all){
  int slot=blockIdx.y;
  int qh=blockIdx.x>>1;
  int dim=(blockIdx.x&1)*128+threadIdx.x;
  int tid=threadIdx.x;
  __shared__ float sw[32];
  if(tid<32){
    int s=tid;
    size_t g=(size_t)slot*512+(size_t)qh*32+s;
    float m=pm[g], l=pl[g];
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
    size_t g=(size_t)slot*512+(size_t)qh*32+s;
    num += sw[s]*pacc[g*256+dim];
  }
  out_all[(size_t)slot*4096+qh*256+dim]=num;
}

template<int MR>
__global__ void __launch_bounds__(1024) gate_prewht4096_slots_kernel(
        const float* __restrict__ attn_all, const float* __restrict__ gate_all,
        const float* __restrict__ din4096, float* __restrict__ out_all){
  __shared__ float bufA[2048];
  __shared__ float bufB[2048];
  int slot=blockIdx.y, b=blockIdx.x, tid=threadIdx.x;
  int base=b*2048;
  const float* attn=attn_all+(size_t)slot*4096;
  const float* gate=gate_all+(size_t)slot*4096;
  float* out=out_all+(size_t)slot*4096;
  float x0=attn[base+tid]*sigmoidf(gate[base+tid])*din4096[base+tid];
  float x1=attn[base+1024+tid]*sigmoidf(gate[base+1024+tid])*din4096[base+1024+tid];
  fwht2048_2x1024(x0,x1,bufA,bufB,tid);
  float sc=rsqrtf(2048.0f);
  out[base+tid]=x0*sc; out[base+1024+tid]=x1*sc;
}


__global__ void __launch_bounds__(256) qsa_scores_slots_kernel(
        const float* __restrict__ qidx_all, const float* __restrict__ gk_all,
        const int32_t* __restrict__ pos_all, float* __restrict__ scores_all,
        int max_groups, int64_t gk_stride){
  int tid=threadIdx.x;
  int slot=blockIdx.y;
  int pos=pos_all[slot];
  int G=(pos+1)>>2;
  if(G<=512) return;
  if(G>max_groups) G=max_groups;
  int warp=tid>>5, lane=tid&31;
  const float* qidx=qidx_all+(size_t)slot*512;
  const float* group_keys=gk_all+(size_t)slot*gk_stride;
  float* scores=scores_all+(size_t)slot*max_groups;
  const float4* q0=(const float4*)(qidx+0*128);
  const float4* q1=(const float4*)(qidx+1*128);
  const float4* q2=(const float4*)(qidx+2*128);
  const float4* q3=(const float4*)(qidx+3*128);
  float4 a0=q0[lane], a1=q1[lane], a2=q2[lane], a3=q3[lane];
  int stride=gridDim.x*8;
  for(int g=blockIdx.x*8+warp; g<G; g+=stride){
    const float4* kp=(const float4*)(group_keys+(size_t)g*128+lane*4);
    float4 k=*kp;
    float d0=a0.x*k.x+a0.y*k.y+a0.z*k.z+a0.w*k.w;
    float d1=a1.x*k.x+a1.y*k.y+a1.z*k.z+a1.w*k.w;
    float d2=a2.x*k.x+a2.y*k.y+a2.z*k.z+a2.w*k.w;
    float d3=a3.x*k.x+a3.y*k.y+a3.z*k.z+a3.w*k.w;
    d0=warp_all_sum(d0); d1=warp_all_sum(d1); d2=warp_all_sum(d2); d3=warp_all_sum(d3);
    if(lane==0){
      float sc=(d0>0.f?d0:0.f)+(d1>0.f?d1:0.f)+(d2>0.f?d2:0.f)+(d3>0.f?d3:0.f);
      scores[g]=sc*0.08838834764831845f;
    }
  }
}

__global__ void __launch_bounds__(32) batch_step_end_kernel(int32_t* pos, int32_t* kv_len, int M){
  int t=threadIdx.x;
  if(t<M){ pos[t]+=1; kv_len[t]+=1; }
}

template<int MR,int SPLITK>
DEV void dense_mr_body(const uint32_t* __restrict__ packed, const float* __restrict__ su,
        const float* __restrict__ xrot, const float* __restrict__ svec,
        float* __restrict__ part, int M, int N, const float* __restrict__ lut,
        float (*s_acc)[32][4][8], int tr, int seg){
  constexpr int K=8, L=8, LOGN=10, W=8;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[MR][8];
  #pragma unroll
  for(int t=0;t<MR;t++){ for(int i=0;i<8;i++) acc[t][i]=0.f; }
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
    #pragma unroll
    for(int c=0;c<8;c++){
      float xe[MR];
      #pragma unroll
      for(int t=0;t<MR;t++) xe[t]=xrot[(size_t)t*N+cg*8+c]*svec[cg*8+c];
      uint32_t segv=w[c], prev=pw[c];
      uint32_t Wd0=((segv&0xFFu)<<8)|(prev>>24);
      uint32_t Wd1=segv&0xFFFFu;
      uint32_t Wd2=(segv>>8)&0xFFFFu;
      uint32_t Wd3=(segv>>16)&0xFFFFu;
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][0]+=e0*xe[t]; acc[t][1]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd1,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][2]+=e0*xe[t]; acc[t][3]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd2,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][4]+=e0*xe[t]; acc[t][5]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd3,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][6]+=e0*xe[t]; acc[t][7]+=e1*xe[t]; }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int tb=0; tb<MR; tb+=4){
    #pragma unroll
    for(int tl=0; tl<4; tl++){
      int t=tb+tl;
      if(t<MR){
        #pragma unroll
        for(int i=0;i<8;i++) s_acc[warp][lane][tl][i]=acc[t][i];
      }
    }
    __syncthreads();
    if(warp==0){
      #pragma unroll
      for(int tl=0; tl<4; tl++){
        int t=tb+tl;
        if(t<MR){
          #pragma unroll
          for(int i=0;i<8;i++){
            float ss=0.f;
            #pragma unroll
            for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][tl][i];
            part[((size_t)t*SPLITK+seg)*M+row0+i]=ss;
          }
        }
      }
    }
    __syncthreads();
  }
}

template<int MR,int SPLITK>
DEV void dense_mr_body_u2(const uint32_t* __restrict__ packed, const float* __restrict__ su,
        const float* __restrict__ xrot, const float* __restrict__ svec,
        float* __restrict__ part, int M, int N, const float* __restrict__ lut,
        float (*s_acc)[32][4][8], int tr, int seg){
  constexpr int K=8, L=8, LOGN=10, W=8;
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int ncg=N>>3;
  const uint32_t* prow=packed+(size_t)tr*ncg*32*K;
  float acc[MR][8];
  #pragma unroll
  for(int t=0;t<MR;t++){ for(int i=0;i<8;i++) acc[t][i]=0.f; }
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    const uint32_t* p=prow+((size_t)cg*32+lane)*K;
    uint32_t w[K]; load_lane_words<K>(p,w);
    uint32_t pw[K];
    #pragma unroll
    for(int j=0;j<K;j++) pw[j]=q4_ds_prev(w[j],lane);
    #pragma unroll 2
    for(int c=0;c<8;c++){
      float xe[MR];
      #pragma unroll
      for(int t=0;t<MR;t++) xe[t]=xrot[(size_t)t*N+cg*8+c]*svec[cg*8+c];
      uint32_t segv=w[c], prev=pw[c];
      uint32_t Wd0=((segv&0xFFu)<<8)|(prev>>24);
      uint32_t Wd1=segv&0xFFFFu;
      uint32_t Wd2=(segv>>8)&0xFFFFu;
      uint32_t Wd3=(segv>>16)&0xFFFFu;
      float e0,e1;
      emit_pair<LOGN>(Wd0,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][0]+=e0*xe[t]; acc[t][1]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd1,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][2]+=e0*xe[t]; acc[t][3]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd2,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][4]+=e0*xe[t]; acc[t][5]+=e1*xe[t]; }
      emit_pair<LOGN>(Wd3,lut,e0,e1);
      #pragma unroll
      for(int t=0;t<MR;t++){ acc[t][6]+=e0*xe[t]; acc[t][7]+=e1*xe[t]; }
    }
  }
  int row0=tr*256+lane*8;
  #pragma unroll
  for(int tb=0; tb<MR; tb+=4){
    #pragma unroll
    for(int tl=0; tl<4; tl++){
      int t=tb+tl;
      if(t<MR){
        #pragma unroll
        for(int i=0;i<8;i++) s_acc[warp][lane][tl][i]=acc[t][i];
      }
    }
    __syncthreads();
    if(warp==0){
      #pragma unroll
      for(int tl=0; tl<4; tl++){
        int t=tb+tl;
        if(t<MR){
          #pragma unroll
          for(int i=0;i<8;i++){
            float ss=0.f;
            #pragma unroll
            for(int ww=0;ww<W;ww++) ss+=s_acc[ww][lane][tl][i];
            part[((size_t)t*SPLITK+seg)*M+row0+i]=ss;
          }
        }
      }
    }
    __syncthreads();
  }
}

template<int MR,int SPLITK>
__global__ void __launch_bounds__(256) dense_multi2_mr_kernel(
        const uint32_t* __restrict__ pk0, const float* __restrict__ su0,
        const float* __restrict__ sv0, const float* __restrict__ xrot, float* __restrict__ p0,
        int M0, const uint32_t* __restrict__ pk1, const float* __restrict__ su1,
        const float* __restrict__ sv1, float* __restrict__ p1, int M1, int N,
        const float* __restrict__ lut){
  __shared__ float s_acc[8][32][4][8];
  int nt0=M0/256;
  bool first=blockIdx.x<nt0;
  const uint32_t* pk=first?pk0:pk1;
  const float* su=first?su0:su1; const float* sv=first?sv0:sv1;
  float* part=first?p0:p1; int M=first?M0:M1; int tr=first?blockIdx.x:(blockIdx.x-nt0);
  if constexpr(MR>=7){ dense_mr_body_u2<MR,SPLITK>(pk,su,xrot,sv,part,M,N,lut,s_acc,tr,blockIdx.y); } else { dense_mr_body<MR,SPLITK>(pk,su,xrot,sv,part,M,N,lut,s_acc,tr,blockIdx.y); }
}

template<int MR,int SPLITK>
__global__ void __launch_bounds__(256) dense_multi3_mr_kernel(
        const uint32_t* __restrict__ pk0, const float* __restrict__ su0,
        const float* __restrict__ sv0, float* __restrict__ p0, int M0,
        const uint32_t* __restrict__ pk1, const float* __restrict__ su1,
        const float* __restrict__ sv1, float* __restrict__ p1, int M1,
        const uint32_t* __restrict__ pk2, const float* __restrict__ su2,
        const float* __restrict__ sv2, float* __restrict__ p2, int M2,
        const float* __restrict__ xrot, int N, const float* __restrict__ lut){
  __shared__ float s_acc[8][32][4][8];
  int nt0=M0/256, nt1=M1/256, b=blockIdx.x;
  const uint32_t* pk; const float *su,*sv; float* part; int M,tr;
  if(b<nt0){ pk=pk0; su=su0; sv=sv0; part=p0; M=M0; tr=b; }
  else if(b<nt0+nt1){ pk=pk1; su=su1; sv=sv1; part=p1; M=M1; tr=b-nt0; }
  else { pk=pk2; su=su2; sv=sv2; part=p2; M=M2; tr=b-nt0-nt1; }
  if constexpr(MR>=7){ dense_mr_body_u2<MR,SPLITK>(pk,su,xrot,sv,part,M,N,lut,s_acc,tr,blockIdx.y); } else { dense_mr_body<MR,SPLITK>(pk,su,xrot,sv,part,M,N,lut,s_acc,tr,blockIdx.y); }
}

template<int MR>
__global__ void __launch_bounds__(128) dense_epilogue2_mr_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0,
        const float* __restrict__ d0, float* __restrict__ y0, int M0, int sk0,
        const float* __restrict__ p1, const float* __restrict__ s1,
        const float* __restrict__ d1, float* __restrict__ y1, int M1, int sk1){
  __shared__ float s[4][32];
  int tid=threadIdx.x, t=blockIdx.y;
  int b0=M0/128, bx=blockIdx.x;
  const float *part,*su,*dout; float *y; int M,sk,row;
  if(bx<b0){ part=p0; su=s0; dout=d0; y=y0; M=M0; sk=sk0; row=bx*128+tid; }
  else { part=p1; su=s1; dout=d1; y=y1; M=M1; sk=sk1; row=(bx-b0)*128+tid; }
  float v=epi_partial(part+(size_t)t*sk*M, su, row, M, sk);
  epi_had128(v,tid,s);
  y[(size_t)t*M+row]=v*0.08838834764831845f*dout[row];
}

template<int MR>
__global__ void __launch_bounds__(128) dense_epilogue3_mr_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0,
        const float* __restrict__ d0, float* __restrict__ y0, int M0, int sk0,
        const float* __restrict__ p1, const float* __restrict__ s1,
        const float* __restrict__ d1, float* __restrict__ y1, int M1, int sk1,
        const float* __restrict__ p2, const float* __restrict__ s2,
        const float* __restrict__ d2, float* __restrict__ y2, int M2, int sk2){
  __shared__ float s[4][32];
  int tid=threadIdx.x, t=blockIdx.y;
  int b0=M0/128, b1=M1/128, bx=blockIdx.x;
  const float *part,*su,*dout; float *y; int M,sk,row;
  if(bx<b0){ part=p0; su=s0; dout=d0; y=y0; M=M0; sk=sk0; row=bx*128+tid; }
  else if(bx<b0+b1){ part=p1; su=s1; dout=d1; y=y1; M=M1; sk=sk1; row=(bx-b0)*128+tid; }
  else { part=p2; su=s2; dout=d2; y=y2; M=M2; sk=sk2; row=(bx-b0-b1)*128+tid; }
  float v=epi_partial(part+(size_t)t*sk*M, su, row, M, sk);
  epi_had128(v,tid,s);
  y[(size_t)t*M+row]=v*0.08838834764831845f*dout[row];
}

template<int MR>
__global__ void __launch_bounds__(256) gemv_int8_mr_kernel(
        const float* __restrict__ x, const int8_t* __restrict__ q,
        const uint16_t* __restrict__ scales, float* __restrict__ y, int M, int N){
  int warp=threadIdx.x>>5, lane=threadIdx.x&31;
  int row=blockIdx.x*8+warp;
  if(row>=M) return;
  const __half* sh=reinterpret_cast<const __half*>(scales);
  float sf=__half2float(sh[row]);
  const int8_t* wr=q+(size_t)row*N;
  float acc[MR];
  #pragma unroll
  for(int t=0;t<MR;t++) acc[t]=0.f;
  for(int j=lane*8;j<N;j+=256){
    uint2 qv=*reinterpret_cast<const uint2*>(wr+j);
    uint32_t u[2]={qv.x,qv.y};
    #pragma unroll
    for(int t2=0;t2<2;t2++){
      uint32_t pp=u[t2];
      float w0=(float)(int8_t)(pp&0xFFu)*sf;
      float w1=(float)(int8_t)((pp>>8)&0xFFu)*sf;
      float w2=(float)(int8_t)((pp>>16)&0xFFu)*sf;
      float w3=(float)(int8_t)((pp>>24)&0xFFu)*sf;
      #pragma unroll
      for(int mr=0;mr<MR;mr++){
        const float* xr=x+(size_t)mr*N+j+4*t2;
        acc[mr]+=xr[0]*w0; acc[mr]+=xr[1]*w1; acc[mr]+=xr[2]*w2; acc[mr]+=xr[3]*w3;
      }
    }
  }
  #pragma unroll
  for(int mr=0;mr<MR;mr++){
    float a=warp_sum_down(acc[mr]);
    if(lane==0) y[(size_t)mr*M+row]=a;
  }
}

template<int MR>
__global__ void __launch_bounds__(512) shared_epi_act_mr_kernel(
        const float* __restrict__ p0, const float* __restrict__ s0,
        const float* __restrict__ p1, const float* __restrict__ s1,
        const float* __restrict__ dout512, const float* __restrict__ din512,
        float* __restrict__ xrot, int sk0, int sk1){
  __shared__ float sw[512];
  __shared__ float sw2[512];
  __shared__ float shg[16][32];
  __shared__ float shu[16][32];
  int t=blockIdx.x; if(t>=MR) return;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  const float* pp0=p0+(size_t)t*sk0*512;
  const float* pp1=p1+(size_t)t*sk1*512;
  float gv=epi_partial(pp0,s0,tid,512,sk0);
  float uv=epi_partial(pp1,s1,tid,512,sk1);
  #pragma unroll
  for(int st=0;st<5;st++){
    int m=1<<st;
    float og=__shfl_xor(gv,m), ou=__shfl_xor(uv,m);
    gv=((tid&m)?(og-gv):(gv+og));
    uv=((tid&m)?(ou-uv):(uv+ou));
  }
  shg[warp][lane]=gv; shu[warp][lane]=uv; __syncthreads();
  { float og=shg[warp^1][lane], ou=shu[warp^1][lane]; float ug=gv, uu=uv;
    gv=((warp&1)?(og-ug):(ug+og));
    uv=((warp&1)?(ou-uu):(uu+ou)); }
  __syncthreads();
  shg[warp][lane]=gv; shu[warp][lane]=uv; __syncthreads();
  { float og=shg[warp^2][lane], ou=shu[warp^2][lane];
    gv=((warp&2)?(og-gv):(gv+og));
    uv=((warp&2)?(ou-uv):(uv+ou)); }
  float sc=0.08838834764831845f;
  gv*=sc*dout512[tid];
  uv*=sc*dout512[tid];
  float av=siluf(gv)*uv*din512[tid];
  fwht512_1x512(av,sw,sw2,tid);
  xrot[(size_t)t*512+tid]=av*rsqrtf(512.0f);
}

template<int MR>
__global__ void __launch_bounds__(128) moe_shared_epi_combine_mr_kernel(
        const float* __restrict__ part, const float* __restrict__ su,
        const float* __restrict__ dout, const float* __restrict__ y_part,
        const float* __restrict__ router_out, float* __restrict__ h,
        const float* __restrict__ inj, int sk){
  __shared__ float s[4][32];
  int t=blockIdx.y, tid=threadIdx.x;
  int row=blockIdx.x*128+tid;
  float v=epi_partial(part+(size_t)t*sk*2048, su, row, 2048, sk);
  epi_had128(v,tid,s);
  float sd=v*0.08838834764831845f*dout[row];
  float routed=0.f;
  #pragma unroll
  for(int ae=0;ae<8;ae++) routed+=y_part[((size_t)t*8+ae)*2048+row];
  float out=routed+sigmoidf(router_out[(size_t)t*257+256])*sd;
  float* hr=h+(size_t)t*8192;
  const float* ij=inj+t*4;
  hr[row]+=out*ij[0]; hr[2048+row]+=out*ij[1];
  hr[4096+row]+=out*ij[2]; hr[6144+row]+=out*ij[3];
}

template<int MR>
__global__ void __launch_bounds__(512) lmhead_int6_fast_mr_fp16x_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const float* __restrict__ xrot, float* __restrict__ logits, int V,
        float* __restrict__ pv, int32_t* __restrict__ pi){
  __shared__ __half s_sw[MR][2048];
  __shared__ uint16_t s_wq[16][4][64];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  for(int t=0;t<MR;t++){
    for(int i=tid;i<2048;i+=512){
      int ln=i>>6, q=i&63;
      s_sw[t][q*32+ln]=__float2half_rn(xrot[(size_t)t*2048+i]);
    }
  }
  __syncthreads();
  const size_t rowbytes=1536;
  float bestv[MR]; int besti[MR];
  #pragma unroll
  for(int t=0;t<MR;t++){ bestv[t]=-1e30f; besti[t]=0; }
  int wid=blockIdx.x*16+warp;
  int total_warps=gridDim.x*16;
  constexpr int TILE=4;
  for(int row0=wid*TILE; row0<V; row0+=total_warps*TILE){
    int nr=0; int rows[TILE]; float sf[TILE];
    #pragma unroll
    for(int r=0;r<TILE;r++){
      int row=row0+r;
      if(row<V){ rows[r]=row; sf[r]=__half2float(*reinterpret_cast<const __half*>(scales+row)); nr++; }
      else rows[r]=-1;
    }
    if(nr==0) continue;
    #pragma unroll
    for(int r=0;r<TILE;r++){
      if(rows[r]>=0){
        for(int i=lane;i<64;i+=32) s_wq[warp][r][i]=f2b(sf[r]*(float)(i-32));
      }
    }
    __syncwarp();
    float acc[TILE][MR];
    #pragma unroll
    for(int r=0;r<TILE;r++)
      #pragma unroll
      for(int t=0;t<MR;t++) acc[r][t]=0.f;
    #pragma unroll 1
    for(int chunk=0;chunk<4;chunk++){
      uint32_t w0[TILE], w1[TILE], w2[TILE];
      #pragma unroll
      for(int r=0;r<TILE;r++){
        if(rows[r]>=0){
          const uint8_t* p=payload+(size_t)rows[r]*rowbytes+(size_t)lane*48+chunk*12;
          const uint32_t* pcw=reinterpret_cast<const uint32_t*>(p);
          w0[r]=pcw[0]; w1[r]=pcw[1]; w2[r]=pcw[2];
        } else { w0[r]=w1[r]=w2[r]=0u; }
      }
      #pragma unroll
      for(int j=0;j<16;j++){
        int bit=6*j;
        int qi=chunk*16+j;
        float xv[MR];
        #pragma unroll
        for(int t=0;t<MR;t++) xv[t]=__half2float(s_sw[t][qi*32+lane]);
        #pragma unroll
        for(int r=0;r<TILE;r++){
          if(rows[r]>=0){
            uint32_t v;
            if(bit<64){
              uint64_t lo64=(uint64_t)w0[r] | ((uint64_t)w1[r]<<32);
              uint64_t val=(lo64>>bit);
              if(bit>58) val |= ((uint64_t)w2[r]<<(64-bit));
              v=(uint32_t)val;
            } else {
              v=w2[r]>>(bit-64);
            }
            v&=63u;
            float wv=b2f(s_wq[warp][r][v]);
            #pragma unroll
            for(int t=0;t<MR;t++) acc[r][t]=fmaf(wv,xv[t],acc[r][t]);
          }
        }
      }
    }
    #pragma unroll
    for(int r=0;r<TILE;r++){
      if(rows[r]>=0){
        int row=rows[r];
        #pragma unroll
        for(int t=0;t<MR;t++){
          float a=warp_sum_down(acc[r][t]);
          if(lane==0){
            logits[(size_t)t*V+row]=a;
            if(a>bestv[t] || (a==bestv[t] && row<besti[t])){ bestv[t]=a; besti[t]=row; }
          }
        }
      }
    }
  }
  if(lane==0){
    #pragma unroll
    for(int t=0;t<MR;t++){ pv[(size_t)t*8192+wid]=bestv[t]; pi[(size_t)t*8192+wid]=besti[t]; }
  }
}

template<int MR>
__global__ void __launch_bounds__(512) lmhead_int6_fast_mr_kernel(
        const uint8_t* __restrict__ payload, const uint16_t* __restrict__ scales,
        const float* __restrict__ xrot, float* __restrict__ logits, int V,
        float* __restrict__ pv, int32_t* __restrict__ pi){
  __shared__ float s_sw[MR][2048];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  for(int t=0;t<MR;t++){
    for(int i=tid;i<2048;i+=512){
      int ln=i>>6, q=i&63;
      s_sw[t][q*32+ln]=xrot[(size_t)t*2048+i];
    }
  }
  __syncthreads();
  const size_t rowbytes=1536;
  float bestv[MR]; int besti[MR];
  #pragma unroll
  for(int t=0;t<MR;t++){ bestv[t]=-1e30f; besti[t]=0; }
  int wid=blockIdx.x*16+warp;
  int total_warps=gridDim.x*16;
  constexpr int TILE=4;
  for(int row0=wid*TILE; row0<V; row0+=total_warps*TILE){
    int nr=0; int rows[TILE]; float sf[TILE];
    #pragma unroll
    for(int r=0;r<TILE;r++){
      int row=row0+r;
      if(row<V){ rows[r]=row; sf[r]=__half2float(*reinterpret_cast<const __half*>(scales+row)); nr++; }
      else rows[r]=-1;
    }
    if(nr==0) continue;
    float acc[TILE][MR];
    #pragma unroll
    for(int r=0;r<TILE;r++)
      #pragma unroll
      for(int t=0;t<MR;t++) acc[r][t]=0.f;
    #pragma unroll 1
    for(int chunk=0;chunk<4;chunk++){
      uint32_t w0[TILE], w1[TILE], w2[TILE];
      #pragma unroll
      for(int r=0;r<TILE;r++){
        if(rows[r]>=0){
          const uint8_t* p=payload+(size_t)rows[r]*rowbytes+(size_t)lane*48+chunk*12;
          const uint32_t* pcw=reinterpret_cast<const uint32_t*>(p);
          w0[r]=pcw[0]; w1[r]=pcw[1]; w2[r]=pcw[2];
        } else { w0[r]=w1[r]=w2[r]=0u; }
      }
      #pragma unroll
      for(int j=0;j<16;j++){
        int bit=6*j;
        int qi=chunk*16+j;
        float xv[MR];
        #pragma unroll
        for(int t=0;t<MR;t++) xv[t]=s_sw[t][qi*32+lane];
        #pragma unroll
        for(int r=0;r<TILE;r++){
          if(rows[r]>=0){
            uint32_t v;
            if(bit<64){
              uint64_t lo64=(uint64_t)w0[r] | ((uint64_t)w1[r]<<32);
              uint64_t val=(lo64>>bit);
              if(bit>58) val |= ((uint64_t)w2[r]<<(64-bit));
              v=(uint32_t)val;
            } else {
              v=w2[r]>>(bit-64);
            }
            v&=63u;
            float wv=rbf(sf[r]*(float)((int)v-32));
            #pragma unroll
            for(int t=0;t<MR;t++) acc[r][t]=fmaf(wv,xv[t],acc[r][t]);
          }
        }
      }
    }
    #pragma unroll
    for(int r=0;r<TILE;r++){
      if(rows[r]>=0){
        int row=rows[r];
        #pragma unroll
        for(int t=0;t<MR;t++){
          float a=warp_sum_down(acc[r][t]);
          if(lane==0){
            logits[(size_t)t*V+row]=a;
            if(a>bestv[t] || (a==bestv[t] && row<besti[t])){ bestv[t]=a; besti[t]=row; }
          }
        }
      }
    }
  }
  if(lane==0){
    #pragma unroll
    for(int t=0;t<MR;t++){
      pv[(size_t)t*8192+wid]=bestv[t];
      pi[(size_t)t*8192+wid]=besti[t];
    }
  }
}

// exp129 optimized barrier-free multi-M HC prep (3 launches: down+inj, up, mix+prewht)
template<int MR>
__global__ void __launch_bounds__(1024) hc_down_multi_kernel(
        const float* __restrict__ h, const uint16_t* __restrict__ norm_w,
        const uint16_t* __restrict__ down_comb, float* __restrict__ hc_w,
        float* __restrict__ inj, float* __restrict__ rstd_out,
        int has_inject, float eps){
  __shared__ float red[MR][32];
  __shared__ float srstd[MR][4];
  __shared__ float pred[MR][8][4];
  __shared__ float inj_red[MR][32];
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int b=blockIdx.x;
  int g=tid>>8, lt=tid&255, base=g*2048+lt*8;
  float ss[MR];
  #pragma unroll
  for(int t=0;t<MR;t++){
    const float* xr=h+(size_t)t*8192+base;
    float ssum=0.f;
    #pragma unroll
    for(int i=0;i<8;i++){ float v=xr[i]; ssum=fmaf(v,v,ssum); }
    ss[t]=ssum;
  }
  #pragma unroll
  for(int t=0;t<MR;t++){
    float ssum=warp_sum_down(ss[t]);
    if(lane==0) red[t][warp]=ssum;
  }
  __syncthreads();
  if(tid<MR*4){
    int t=tid>>2, gg=tid&3;
    float ssum=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) ssum+=red[t][gg*8+k];
    srstd[t][gg]=rsqrtf(ssum*0.00048828125f+eps);
    rstd_out[t*4+gg]=srstd[t][gg];
  }
  __syncthreads();
  int rloc=warp>>2, sub=warp&3;
  int row=b*8+rloc;
  const uint16_t* wr=down_comb+(size_t)row*8192;
  int j0=sub*2048+lane*8, jend=j0+2048;
  float acc[MR];
  #pragma unroll
  for(int t=0;t<MR;t++) acc[t]=0.f;
  for(int j=j0;j<jend;j+=256){
    uint4 wv=*reinterpret_cast<const uint4*>(wr+j);
    uint32_t u0=wv.x,u1=wv.y,u2=wv.z,u3=wv.w;
    float w0=b2f((uint16_t)(u0&0xFFFFu)), w1=b2f((uint16_t)(u0>>16));
    float w2=b2f((uint16_t)(u1&0xFFFFu)), w3=b2f((uint16_t)(u1>>16));
    float w4=b2f((uint16_t)(u2&0xFFFFu)), w5=b2f((uint16_t)(u2>>16));
    float w6=b2f((uint16_t)(u3&0xFFFFu)), w7=b2f((uint16_t)(u3>>16));
    uint4 nv=*reinterpret_cast<const uint4*>(norm_w+j);
    uint32_t n0u=nv.x,n1u=nv.y,n2u=nv.z,n3u=nv.w;
    float n0=1.0f+b2f((uint16_t)(n0u&0xFFFFu)), n1=1.0f+b2f((uint16_t)(n0u>>16));
    float n2=1.0f+b2f((uint16_t)(n1u&0xFFFFu)), n3=1.0f+b2f((uint16_t)(n1u>>16));
    float n4=1.0f+b2f((uint16_t)(n2u&0xFFFFu)), n5=1.0f+b2f((uint16_t)(n2u>>16));
    float n6=1.0f+b2f((uint16_t)(n3u&0xFFFFu)), n7=1.0f+b2f((uint16_t)(n3u>>16));
    #pragma unroll
    for(int t=0;t<MR;t++){
      const float* xr=h+(size_t)t*8192+j;
      float r=srstd[t][sub];
      float a=acc[t];
      a=fmaf(xr[0]*r*n0,w0,a); a=fmaf(xr[1]*r*n1,w1,a); a=fmaf(xr[2]*r*n2,w2,a); a=fmaf(xr[3]*r*n3,w3,a);
      a=fmaf(xr[4]*r*n4,w4,a); a=fmaf(xr[5]*r*n5,w5,a); a=fmaf(xr[6]*r*n6,w6,a); a=fmaf(xr[7]*r*n7,w7,a);
      acc[t]=a;
    }
  }
  #pragma unroll
  for(int t=0;t<MR;t++){
    float ssum=warp_sum_down(acc[t]);
    if(lane==0) pred[t][rloc][sub]=ssum;
  }
  if(has_inject && b<4){
    const uint16_t* wi=down_comb+(size_t)(256+b)*8192;
    float ai[MR];
    #pragma unroll
    for(int t=0;t<MR;t++) ai[t]=0.f;
    for(int idx=tid;idx<8192;idx+=1024){
      int gg=idx>>11;
      float wv=b2f(wi[idx]);
      float nwm=1.0f+b2f(norm_w[idx]);
      #pragma unroll
      for(int t=0;t<MR;t++) ai[t]=fmaf(h[(size_t)t*8192+idx]*srstd[t][gg]*nwm,wv,ai[t]);
    }
    #pragma unroll
    for(int t=0;t<MR;t++){
      float ssum=warp_sum_down(ai[t]);
      if(lane==0) inj_red[t][warp]=ssum;
    }
  }
  __syncthreads();
  if(tid<MR*8){
    int t=tid>>3, rr=tid&7;
    float ssum=pred[t][rr][0]+pred[t][rr][1]+pred[t][rr][2]+pred[t][rr][3];
    hc_w[(size_t)t*256+b*8+rr]=siluf(ssum*0.25f);
  }
  if(has_inject && b<4){
    if(tid<MR){
      float ssum=0.f;
      #pragma unroll
      for(int w=0;w<32;w++) ssum+=inj_red[tid][w];
      inj[tid*4+b]=2.0f*sigmoidf(ssum*0.25f);
    }
  }
}

template<int MR>
__global__ void __launch_bounds__(1024) hc_up_multi_kernel(
        const float* __restrict__ hc_w, const uint16_t* __restrict__ up_w,
        float* __restrict__ hc_up){
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31, b=blockIdx.x;
  int r0=b*128+warp*4;
  #pragma unroll
  for(int rp=0;rp<4;rp+=2){
    int rowA=r0+rp, rowB=rowA+1;
    uint4 wA=*reinterpret_cast<const uint4*>(up_w+(size_t)rowA*256+lane*8);
    uint4 wB=*reinterpret_cast<const uint4*>(up_w+(size_t)rowB*256+lane*8);
    uint32_t a0=wA.x,a1=wA.y,a2=wA.z,a3=wA.w;
    uint32_t b0=wB.x,b1=wB.y,b2=wB.z,b3=wB.w;
    float wa0=b2f((uint16_t)(a0&0xFFFFu)), wa1=b2f((uint16_t)(a0>>16));
    float wa2=b2f((uint16_t)(a1&0xFFFFu)), wa3=b2f((uint16_t)(a1>>16));
    float wa4=b2f((uint16_t)(a2&0xFFFFu)), wa5=b2f((uint16_t)(a2>>16));
    float wa6=b2f((uint16_t)(a3&0xFFFFu)), wa7=b2f((uint16_t)(a3>>16));
    float wb0=b2f((uint16_t)(b0&0xFFFFu)), wb1=b2f((uint16_t)(b0>>16));
    float wb2=b2f((uint16_t)(b1&0xFFFFu)), wb3=b2f((uint16_t)(b1>>16));
    float wb4=b2f((uint16_t)(b2&0xFFFFu)), wb5=b2f((uint16_t)(b2>>16));
    float wb6=b2f((uint16_t)(b3&0xFFFFu)), wb7=b2f((uint16_t)(b3>>16));
    #pragma unroll
    for(int t=0;t<MR;t++){
      const float* xw=hc_w+(size_t)t*256+lane*8;
      float x0=xw[0],x1=xw[1],x2=xw[2],x3=xw[3],x4=xw[4],x5=xw[5],x6=xw[6],x7=xw[7];
      float sA=0.f, sB=0.f;
      sA=fmaf(x0,wa0,sA); sA=fmaf(x1,wa1,sA); sA=fmaf(x2,wa2,sA); sA=fmaf(x3,wa3,sA);
      sA=fmaf(x4,wa4,sA); sA=fmaf(x5,wa5,sA); sA=fmaf(x6,wa6,sA); sA=fmaf(x7,wa7,sA);
      sB=fmaf(x0,wb0,sB); sB=fmaf(x1,wb1,sB); sB=fmaf(x2,wb2,sB); sB=fmaf(x3,wb3,sB);
      sB=fmaf(x4,wb4,sB); sB=fmaf(x5,wb5,sB); sB=fmaf(x6,wb6,sB); sB=fmaf(x7,wb7,sB);
      sA=warp_sum_down(sA); sB=warp_sum_down(sB);
      if(lane==0){ hc_up[(size_t)t*8192+rowA]=sA; hc_up[(size_t)t*8192+rowB]=sB; }
    }
  }
}

template<int MR>
__global__ void __launch_bounds__(1024) hc_mix_multi_kernel(
        const float* __restrict__ h, const uint16_t* __restrict__ norm_w,
        const float* __restrict__ hc_up, const float* __restrict__ rstd_in,
        const float* __restrict__ din, float* __restrict__ mixed,
        float* __restrict__ xrot){
  __shared__ float sh[2048];
  int tid=threadIdx.x; int t=blockIdx.x;
  const float* xr=h+(size_t)t*8192;
  const float* upv=hc_up+(size_t)t*8192;
  float rs[4]={rstd_in[t*4+0],rstd_in[t*4+1],rstd_in[t*4+2],rstd_in[t*4+3]};
  for(int i=tid;i<2048;i+=1024){
    float n0=xr[i]*rs[0]*(1.0f+b2f(norm_w[i]));
    float n1=xr[2048+i]*rs[1]*(1.0f+b2f(norm_w[2048+i]));
    float n2=xr[4096+i]*rs[2]*(1.0f+b2f(norm_w[4096+i]));
    float n3=xr[6144+i]*rs[3]*(1.0f+b2f(norm_w[6144+i]));
    float v0=sigmoidf(upv[i])*n0;
    float v1=sigmoidf(upv[2048+i])*n1;
    float v2=sigmoidf(upv[4096+i])*n2;
    float v3=sigmoidf(upv[6144+i])*n3;
    float mv=(v0+v1+v2+v3)*0.25f;
    mixed[(size_t)t*2048+i]=mv;
    sh[i]=din? mv*din[i] : mv;
  }
  __syncthreads();
  for(int step=1;step<2048;step<<=1){
    for(int i=tid;i<2048;i+=1024){
      if((i&step)==0){ float a=sh[i], bb=sh[i|step]; sh[i]=a+bb; sh[i|step]=a-bb; }
    }
    __syncthreads();
  }
  float sc=rsqrtf(2048.0f);
  for(int i=tid;i<2048;i+=1024) xrot[(size_t)t*2048+i]=sh[i]*sc;
}

void launch_hc_prep_multi(torch::Tensor h, torch::Tensor nw, torch::Tensor down_comb,
    torch::Tensor up_w, torch::Tensor din, torch::Tensor hc_normed, torch::Tensor hc_w,
    torch::Tensor hc_up, torch::Tensor mixed, torch::Tensor xrot, torch::Tensor inj,
    torch::Tensor npart, torch::Tensor bc, torch::Tensor bg, int64_t M, int64_t has_inject,
    double eps){
  int m=(int)M;
  const float* dp=din.numel()? din.data_ptr<float>() : nullptr;
  #define HC_NEW(MR_) { \
    hc_down_multi_kernel<MR_><<<32,1024,0,cur_stream()>>>(h.data_ptr<float>(), \
      (const uint16_t*)nw.data_ptr(),(const uint16_t*)down_comb.data_ptr(), \
      hc_w.data_ptr<float>(),inj.data_ptr<float>(),npart.data_ptr<float>(),(int)has_inject,(float)eps); \
    gemv_bf16_mr_kernel<MR_,16><<<((8192+15)/16),512,0,cur_stream()>>>(hc_w.data_ptr<float>(), \
      (const uint16_t*)up_w.data_ptr(),hc_up.data_ptr<float>(),8192,256); \
    hc_mix_multi_kernel<MR_><<<MR_,1024,0,cur_stream()>>>(h.data_ptr<float>(), \
      (const uint16_t*)nw.data_ptr(),hc_up.data_ptr<float>(),npart.data_ptr<float>(),dp, \
      mixed.data_ptr<float>(),xrot.data_ptr<float>()); return; }
  if(m==2){ HC_NEW(2) } else if(m==3){ HC_NEW(3) } else if(m==4){ HC_NEW(4) } else if(m==5){ HC_NEW(5) } else if(m==6){ HC_NEW(6) } else if(m==7){ HC_NEW(7) } else if(m==8){ HC_NEW(8) } else TORCH_CHECK(false,"bad MR");
  #undef HC_NEW
}

void launch_prewht_mr(torch::Tensor x, torch::Tensor din, torch::Tensor out, int64_t mr_){
  int mr=(int)mr_; dim3 g(2,mr);
  #define PW_MR(MR_) prewht_mr_kernel<MR_><<<g,1024,0,cur_stream()>>>(x.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>());
  if(mr==2){ PW_MR(2) } else if(mr==3){ PW_MR(3) } else if(mr==4){ PW_MR(4) } else if(mr==5){ PW_MR(5) } else if(mr==6){ PW_MR(6) } else if(mr==7){ PW_MR(7) } else if(mr==8){ PW_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef PW_MR
}
void launch_gdn_conv_ba_mr(torch::Tensor xall, torch::Tensor w, torch::Tensor state,
    torch::Tensor outall, torch::Tensor mixedall, torch::Tensor ba_w, torch::Tensor ba_all,
    int64_t C, int64_t mr_){
  int mr=(int)mr_;
  #define GCB_MR(MR_) gdn_conv_ba_mr_kernel<MR_><<<32,256,0,cur_stream()>>>(xall.data_ptr<float>(), \
      (const uint16_t*)w.data_ptr(),state.data_ptr<float>(),outall.data_ptr<float>(), \
      mixedall.data_ptr<float>(),(const uint16_t*)ba_w.data_ptr(),ba_all.data_ptr<float>(),(int)C);
  if(mr==2){ GCB_MR(2) } else if(mr==3){ GCB_MR(3) } else if(mr==4){ GCB_MR(4) } else if(mr==5){ GCB_MR(5) } else if(mr==6){ GCB_MR(6) } else if(mr==7){ GCB_MR(7) } else if(mr==8){ GCB_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef GCB_MR
}
void launch_gdn_conv_ba_batch(torch::Tensor xall, torch::Tensor w, torch::Tensor state,
    torch::Tensor outall, torch::Tensor mixedall, torch::Tensor ba_w, torch::Tensor ba_all,
    int64_t C, int64_t mr_){
  int mr=(int)mr_;
  #define GCB_B(MR_) gdn_conv_ba_batch_kernel<MR_><<<32*MR_,256,0,cur_stream()>>>(xall.data_ptr<float>(), \
      (const uint16_t*)w.data_ptr(),state.data_ptr<float>(),outall.data_ptr<float>(), \
      mixedall.data_ptr<float>(),(const uint16_t*)ba_w.data_ptr(),ba_all.data_ptr<float>(),(int)C);
  if(mr==2){ GCB_B(2) } else if(mr==3){ GCB_B(3) } else if(mr==4){ GCB_B(4) } else if(mr==5){ GCB_B(5) } else if(mr==6){ GCB_B(6) } else TORCH_CHECK(false,"bad MR");
  #undef GCB_B
}
void launch_gdn_recurrent2_batch(torch::Tensor qkv_all, torch::Tensor zall, torch::Tensor ba_all,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw, torch::Tensor state,
    torch::Tensor outall, double eps, int64_t mr_){
  int mr=(int)mr_;
  #define GR_B(MR_) gdn_recurrent2_batch_kernel<MR_><<<32*MR_,256,0,cur_stream()>>>(qkv_all.data_ptr<float>(), \
      zall.data_ptr<float>(),ba_all.data_ptr<float>(),(const uint16_t*)A_log.data_ptr(), \
      (const uint16_t*)dt_bias.data_ptr(),(const uint16_t*)nw.data_ptr(),state.data_ptr<float>(), \
      outall.data_ptr<float>(),(float)eps);
  if(mr==2){ GR_B(2) } else if(mr==3){ GR_B(3) } else if(mr==4){ GR_B(4) } else if(mr==5){ GR_B(5) } else if(mr==6){ GR_B(6) } else TORCH_CHECK(false,"bad MR");
  #undef GR_B
}
void launch_gdn_recurrent2_mr(torch::Tensor qkv_all, torch::Tensor zall, torch::Tensor ba_all,
    torch::Tensor A_log, torch::Tensor dt_bias, torch::Tensor nw, torch::Tensor state,
    torch::Tensor outall, double eps, int64_t mr_){
  int mr=(int)mr_;
  #define GR_MR(MR_) gdn_recurrent2_mr_kernel<MR_><<<32,256,0,cur_stream()>>>(qkv_all.data_ptr<float>(), \
      zall.data_ptr<float>(),ba_all.data_ptr<float>(),(const uint16_t*)A_log.data_ptr(), \
      (const uint16_t*)dt_bias.data_ptr(),(const uint16_t*)nw.data_ptr(),state.data_ptr<float>(), \
      outall.data_ptr<float>(),(float)eps);
  if(mr==2){ GR_MR(2) } else if(mr==3){ GR_MR(3) } else if(mr==4){ GR_MR(4) } else if(mr==5){ GR_MR(5) } else if(mr==6){ GR_MR(6) } else if(mr==7){ GR_MR(7) } else if(mr==8){ GR_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef GR_MR
}
void launch_dense_multi2_mr(torch::Tensor pk0, torch::Tensor su0, torch::Tensor sv0,
    torch::Tensor p0, int64_t M0_, torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1,
    torch::Tensor p1, int64_t M1_, torch::Tensor xrot, int64_t N_, int64_t sk, torch::Tensor lut,
    int64_t mr_){
  int M0=(int)M0_, M1=(int)M1_, N=(int)N_, s=(int)sk, mr=(int)mr_;
  dim3 g((M0+M1)/256,s);
  const float* lp=lut.data_ptr<float>();
  #define DM2MR(MR_,SK_) dense_multi2_mr_kernel<MR_,SK_><<<g,256,0,cur_stream()>>>( \
      (const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),xrot.data_ptr<float>(), \
      p0.data_ptr<float>(),M0,(const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(), \
      p1.data_ptr<float>(),M1,N,lp);
  #define DM2MR_MR(MR_) if(s==4){ DM2MR(MR_,4) } else if(s==8){ DM2MR(MR_,8) } else if(s==16){ DM2MR(MR_,16) } else TORCH_CHECK(false,"bad sk");
  if(mr==2){ DM2MR_MR(2) } else if(mr==3){ DM2MR_MR(3) } else if(mr==4){ DM2MR_MR(4) } else if(mr==5){ DM2MR_MR(5) } else if(mr==6){ DM2MR_MR(6) } else if(mr==7){ DM2MR_MR(7) } else if(mr==8){ DM2MR_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef DM2MR_MR
  #undef DM2MR
}
void launch_dense_multi3_mr(torch::Tensor pk0, torch::Tensor su0, torch::Tensor sv0,
    torch::Tensor p0, int64_t M0_, torch::Tensor pk1, torch::Tensor su1, torch::Tensor sv1,
    torch::Tensor p1, int64_t M1_, torch::Tensor pk2, torch::Tensor su2, torch::Tensor sv2,
    torch::Tensor p2, int64_t M2_, torch::Tensor xrot, int64_t N_, int64_t sk, torch::Tensor lut,
    int64_t mr_){
  int M0=(int)M0_, M1=(int)M1_, M2=(int)M2_, N=(int)N_, s=(int)sk, mr=(int)mr_;
  dim3 g((M0+M1+M2)/256,s);
  const float* lp=lut.data_ptr<float>();
  #define DM3MR(MR_,SK_) dense_multi3_mr_kernel<MR_,SK_><<<g,256,0,cur_stream()>>>( \
      (const uint32_t*)pk0.data_ptr(),su0.data_ptr<float>(),sv0.data_ptr<float>(),p0.data_ptr<float>(),M0, \
      (const uint32_t*)pk1.data_ptr(),su1.data_ptr<float>(),sv1.data_ptr<float>(),p1.data_ptr<float>(),M1, \
      (const uint32_t*)pk2.data_ptr(),su2.data_ptr<float>(),sv2.data_ptr<float>(),p2.data_ptr<float>(),M2, \
      xrot.data_ptr<float>(),N,lp);
  #define DM3MR_MR(MR_) if(s==4){ DM3MR(MR_,4) } else if(s==8){ DM3MR(MR_,8) } else if(s==16){ DM3MR(MR_,16) } else TORCH_CHECK(false,"bad sk");
  if(mr==2){ DM3MR_MR(2) } else if(mr==3){ DM3MR_MR(3) } else if(mr==4){ DM3MR_MR(4) } else if(mr==5){ DM3MR_MR(5) } else if(mr==6){ DM3MR_MR(6) } else if(mr==7){ DM3MR_MR(7) } else if(mr==8){ DM3MR_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef DM3MR_MR
  #undef DM3MR
}
void launch_dense_epilogue2_mr(torch::Tensor p0, torch::Tensor s0, torch::Tensor d0,
    torch::Tensor y0, int64_t M0_, int64_t sk0, torch::Tensor p1, torch::Tensor s1,
    torch::Tensor d1, torch::Tensor y1, int64_t M1_, int64_t sk1, int64_t mr_){
  int M0=(int)M0_, M1=(int)M1_, mr=(int)mr_; dim3 g((M0+M1)/128,mr);
  #define DE2_MR(MR_) dense_epilogue2_mr_kernel<MR_><<<g,128,0,cur_stream()>>>( \
      p0.data_ptr<float>(),s0.data_ptr<float>(),d0.data_ptr<float>(),y0.data_ptr<float>(),M0,(int)sk0, \
      p1.data_ptr<float>(),s1.data_ptr<float>(),d1.data_ptr<float>(),y1.data_ptr<float>(),M1,(int)sk1);
  if(mr==2){ DE2_MR(2) } else if(mr==3){ DE2_MR(3) } else if(mr==4){ DE2_MR(4) } else if(mr==5){ DE2_MR(5) } else if(mr==6){ DE2_MR(6) } else if(mr==7){ DE2_MR(7) } else if(mr==8){ DE2_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef DE2_MR
}
void launch_dense_epilogue3_mr(torch::Tensor p0, torch::Tensor s0, torch::Tensor d0,
    torch::Tensor y0, int64_t M0_, int64_t sk0, torch::Tensor p1, torch::Tensor s1,
    torch::Tensor d1, torch::Tensor y1, int64_t M1_, int64_t sk1, torch::Tensor p2,
    torch::Tensor s2, torch::Tensor d2, torch::Tensor y2, int64_t M2_, int64_t sk2, int64_t mr_){
  int M0=(int)M0_, M1=(int)M1_, M2=(int)M2_, mr=(int)mr_; dim3 g((M0+M1+M2)/128,mr);
  #define DE3_MR(MR_) dense_epilogue3_mr_kernel<MR_><<<g,128,0,cur_stream()>>>( \
      p0.data_ptr<float>(),s0.data_ptr<float>(),d0.data_ptr<float>(),y0.data_ptr<float>(),M0,(int)sk0, \
      p1.data_ptr<float>(),s1.data_ptr<float>(),d1.data_ptr<float>(),y1.data_ptr<float>(),M1,(int)sk1, \
      p2.data_ptr<float>(),s2.data_ptr<float>(),d2.data_ptr<float>(),y2.data_ptr<float>(),M2,(int)sk2);
  if(mr==2){ DE3_MR(2) } else if(mr==3){ DE3_MR(3) } else if(mr==4){ DE3_MR(4) } else if(mr==5){ DE3_MR(5) } else if(mr==6){ DE3_MR(6) } else if(mr==7){ DE3_MR(7) } else if(mr==8){ DE3_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef DE3_MR
}
void launch_gemv_int8_mr(torch::Tensor x, torch::Tensor q, torch::Tensor scales, torch::Tensor y,
    int64_t M_, int64_t N_, int64_t mr_){
  int M=(int)M_, N=(int)N_, mr=(int)mr_; int gr=(M+7)/8;
  #define GI_MR(MR_) gemv_int8_mr_kernel<MR_><<<gr,256,0,cur_stream()>>>(x.data_ptr<float>(), \
      q.data_ptr<int8_t>(),(const uint16_t*)scales.data_ptr(),y.data_ptr<float>(),M,N);
  if(mr==2){ GI_MR(2) } else if(mr==3){ GI_MR(3) } else if(mr==4){ GI_MR(4) } else if(mr==5){ GI_MR(5) } else if(mr==6){ GI_MR(6) } else if(mr==7){ GI_MR(7) } else if(mr==8){ GI_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef GI_MR
}

void launch_dense_mr(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot,
    torch::Tensor svec, torch::Tensor part, torch::Tensor lut, int64_t M_, int64_t N_,
    int64_t sk, int64_t mrows){
  int M=(int)M_, N=(int)N_, s=(int)sk, mr=(int)mrows;
  dim3 g((int)(M/256),(int)sk);
  const float* lp=lut.data_ptr<float>();
  #define DM_CALL(KER_,MR_,SK_) KER_<MR_,SK_><<<g,256,0,cur_stream()>>>( \
      (const uint32_t*)packed.data_ptr(),su.data_ptr<float>(),xrot.data_ptr<float>(),svec.data_ptr<float>(), \
      part.data_ptr<float>(),M,N,lp)
  #define DM_SK(MR_) if(s==4){ \
      if constexpr((MR_)>=7){ DM_CALL(dense_col256_mr_kernel_u2,MR_,4); } else { DM_CALL(dense_col256_mr_kernel,MR_,4); } return; } \
    else if(s==8){ \
      if constexpr((MR_)>=7){ DM_CALL(dense_col256_mr_kernel_u2,MR_,8); } else { DM_CALL(dense_col256_mr_kernel,MR_,8); } return; } \
    else if(s==16){ \
      if constexpr((MR_)>=7){ DM_CALL(dense_col256_mr_kernel_u2,MR_,16); } else { DM_CALL(dense_col256_mr_kernel,MR_,16); } return; } \
    else TORCH_CHECK(false,"bad sk");
  if(mr==2){ DM_SK(2) } else if(mr==3){ DM_SK(3) } else if(mr==4){ DM_SK(4) } else if(mr==5){ DM_SK(5) } else if(mr==6){ DM_SK(6) } else if(mr==7){ DM_SK(7) } else if(mr==8){ DM_SK(8) } else TORCH_CHECK(false,"bad MR");
  #undef DM_SK
}

void launch_dense_epilogue_mr(torch::Tensor part, torch::Tensor su, torch::Tensor dout,
    torch::Tensor y, int64_t M_, int64_t sk, int64_t mrows){
  int M=(int)M_, s=(int)sk, mr=(int)mrows;
  dim3 g((int)(M/128),mr);
  #define DEP_MR(MR_) dense_epilogue_mr_kernel<MR_><<<g,128,0,cur_stream()>>>(part.data_ptr<float>(), \
      su.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,s);
  if(mr==2){ DEP_MR(2) } else if(mr==3){ DEP_MR(3) } else if(mr==4){ DEP_MR(4) } else if(mr==5){ DEP_MR(5) } else if(mr==6){ DEP_MR(6) } else if(mr==7){ DEP_MR(7) } else if(mr==8){ DEP_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef DEP_MR
}

void launch_dense_epi_addinj_mr(torch::Tensor part, torch::Tensor su, torch::Tensor dout,
    torch::Tensor h, torch::Tensor inj, int64_t M_, int64_t sk, int64_t mrows){
  int M=(int)M_, s=(int)sk, mr=(int)mrows;
  dim3 g((int)(M/128),mr);
  #define DEA_MR(MR_) dense_epi_addinj_mr_kernel<MR_><<<g,128,0,cur_stream()>>>(part.data_ptr<float>(), \
      su.data_ptr<float>(),dout.data_ptr<float>(),h.data_ptr<float>(),inj.data_ptr<float>(),M,s);
  if(mr==2){ DEA_MR(2) } else if(mr==3){ DEA_MR(3) } else if(mr==4){ DEA_MR(4) } else if(mr==5){ DEA_MR(5) } else if(mr==6){ DEA_MR(6) } else if(mr==7){ DEA_MR(7) } else if(mr==8){ DEA_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef DEA_MR
}

void launch_gemv_bf16_mr(torch::Tensor x, torch::Tensor W, torch::Tensor y,
    int64_t M_, int64_t N_, int64_t mrows){
  int M=(int)M_, N=(int)N_, mr=(int)mrows;
  int nw=(M>=512)?16:8;
  dim3 g((int)((M+nw-1)/nw));
  #define GV_MR(MR_) if(nw==16){ gemv_bf16_mr_kernel<MR_,16><<<g,512,0,cur_stream()>>>(x.data_ptr<float>(), \
      (const uint16_t*)W.data_ptr(),y.data_ptr<float>(),M,N); } else { \
      gemv_bf16_mr_kernel<MR_,8><<<g,256,0,cur_stream()>>>(x.data_ptr<float>(), \
      (const uint16_t*)W.data_ptr(),y.data_ptr<float>(),M,N); }
  if(mr==2){ GV_MR(2) } else if(mr==3){ GV_MR(3) } else if(mr==4){ GV_MR(4) } else if(mr==5){ GV_MR(5) } else if(mr==6){ GV_MR(6) } else if(mr==7){ GV_MR(7) } else if(mr==8){ GV_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef GV_MR
}

__global__ void __launch_bounds__(256) vbackup_copy_kernel(
        const uint64_t* __restrict__ srcs, const uint64_t* __restrict__ dsts,
        const int64_t* __restrict__ sizes){
  int item=blockIdx.y;
  int tid=blockIdx.x*256+threadIdx.x;
  int stride=gridDim.x*256;
  uint64_t sp=srcs[item], dp=dsts[item];
  int64_t n=sizes[item];
  int64_t n16=n>>4;
  const uint4* s4=reinterpret_cast<const uint4*>(sp);
  uint4* d4=reinterpret_cast<uint4*>(dp);
  for(int64_t i=tid;i<n16;i+=stride) d4[i]=s4[i];
  if(tid==0){
    const uint8_t* sb=reinterpret_cast<const uint8_t*>(sp);
    uint8_t* db=reinterpret_cast<uint8_t*>(dp);
    for(int64_t b=n16<<4;b<n;b++) db[b]=sb[b];
  }
}

void launch_vbackup_copy(torch::Tensor srcs, torch::Tensor dsts, torch::Tensor sizes){
  int nitems=(int)sizes.numel();
  dim3 g(32,nitems);
  vbackup_copy_kernel<<<g,256,0,cur_stream()>>>((const uint64_t*)srcs.data_ptr(),
      (const uint64_t*)dsts.data_ptr(),sizes.data_ptr<int64_t>());
}

void launch_vfill_positions(torch::Tensor pos_base, torch::Tensor pos_arr, int64_t M){
  vfill_positions_kernel<<<1,32,0,cur_stream()>>>(pos_base.data_ptr<int32_t>(),pos_arr.data_ptr<int32_t>(),(int)M);
}
void launch_vadvance_pos(torch::Tensor pos, torch::Tensor kv_len, int64_t M){
  vadvance_pos_kernel<<<1,32,0,cur_stream()>>>(pos.data_ptr<int32_t>(),kv_len.data_ptr<int32_t>(),(int)M);
}
void launch_batch_step_end(torch::Tensor pos, torch::Tensor kv_len, int64_t M){
  batch_step_end_kernel<<<1,32,0,cur_stream()>>>(pos.data_ptr<int32_t>(),kv_len.data_ptr<int32_t>(),(int)M);
}
void launch_moe_dedup_mr(torch::Tensor ids, torch::Tensor wts, int64_t M,
    torch::Tensor uq_ids, torch::Tensor uq_mask, torch::Tensor uq_w, torch::Tensor uq_slot,
    torch::Tensor uq_count){
  moe_dedup_mr_kernel<<<1,64,0,cur_stream()>>>(ids.data_ptr<int32_t>(),wts.data_ptr<float>(),(int)M,
      uq_ids.data_ptr<int32_t>(),uq_mask.data_ptr<uint8_t>(),uq_w.data_ptr<float>(),
      uq_slot.data_ptr<int32_t>(),uq_count.data_ptr<int32_t>());
}
void launch_moe_gateup_mr(torch::Tensor packed, torch::Tensor off, torch::Tensor su,
    torch::Tensor sv, torch::Tensor dout, torch::Tensor xrot, torch::Tensor uq_ids,
    torch::Tensor uq_mask, torch::Tensor uq_count, torch::Tensor rate_of, torch::Tensor y_gu_u,
    torch::Tensor lut7, torch::Tensor lut10, int64_t M){
  int mr=(int)M; dim3 g(4,(int)(mr*8));
  const float* l7=lut7.data_ptr<float>(); const float* l10=lut10.data_ptr<float>();
  #define MG_MR(MR_) moe_gateup_mr_mixed_kernel<MR_><<<g,512,0,cur_stream()>>>((const uint32_t*)packed.data_ptr(), \
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),sv.data_ptr<float>(),dout.data_ptr<float>(), \
      xrot.data_ptr<float>(),uq_ids.data_ptr<int32_t>(),uq_mask.data_ptr<uint8_t>(), \
      uq_count.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),y_gu_u.data_ptr<float>(),l7,l10);
  if(mr==2){ MG_MR(2) } else if(mr==3){ MG_MR(3) } else if(mr==4){ MG_MR(4) } else if(mr==5){ MG_MR(5) } else if(mr==6){ MG_MR(6) } else if(mr==7){ MG_MR(7) } else if(mr==8){ MG_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef MG_MR
}
void launch_moe_prep_mr(torch::Tensor y_gu_u, torch::Tensor dn_sv, torch::Tensor din512,
    torch::Tensor uq_ids, torch::Tensor uq_mask, torch::Tensor uq_count, torch::Tensor xr_u,
    int64_t M){
  int mr=(int)M; dim3 g(512);
  TORCH_CHECK(mr>=2 && mr<=8, "bad MR");
  moe_prep_mr_kernel<<<g,512,0,cur_stream()>>>(y_gu_u.data_ptr<float>(),
      dn_sv.data_ptr<float>(),din512.data_ptr<float>(),uq_ids.data_ptr<int32_t>(),
      uq_mask.data_ptr<uint8_t>(),uq_count.data_ptr<int32_t>(),xr_u.data_ptr<float>(),mr);
}
void launch_moe_down_mr(torch::Tensor packed, torch::Tensor off, torch::Tensor su,
    torch::Tensor dout, torch::Tensor xr_u, torch::Tensor uq_ids, torch::Tensor uq_mask,
    torch::Tensor uq_w, torch::Tensor uq_slot, torch::Tensor uq_count, torch::Tensor rate_of,
    torch::Tensor y_part, torch::Tensor lut7, torch::Tensor lut10, int64_t M){
  int mr=(int)M; dim3 g(8,(int)(mr*8));
  const float* l7=lut7.data_ptr<float>(); const float* l10=lut10.data_ptr<float>();
  #define MD_MR(MR_) moe_down_mr_mixed_kernel<MR_><<<g,512,0,cur_stream()>>>((const uint32_t*)packed.data_ptr(), \
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),xr_u.data_ptr<float>(), \
      uq_ids.data_ptr<int32_t>(),uq_mask.data_ptr<uint8_t>(),uq_w.data_ptr<float>(), \
      uq_slot.data_ptr<int32_t>(),uq_count.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(), \
      y_part.data_ptr<float>(),l7,l10);
  if(mr==2){ MD_MR(2) } else if(mr==3){ MD_MR(3) } else if(mr==4){ MD_MR(4) } else if(mr==5){ MD_MR(5) } else if(mr==6){ MD_MR(6) } else if(mr==7){ MD_MR(7) } else if(mr==8){ MD_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef MD_MR
}
void launch_moe_gateup_mr_legacy(torch::Tensor packed, torch::Tensor off, torch::Tensor su,
    torch::Tensor sv, torch::Tensor dout, torch::Tensor xrot, torch::Tensor uq_ids,
    torch::Tensor uq_mask, torch::Tensor uq_count, torch::Tensor rate_of, torch::Tensor y_gu_u,
    torch::Tensor lut7, torch::Tensor lut10, int64_t M){
  int mr=(int)M; dim3 g(4,(int)(mr*8));
  const float* l7=lut7.data_ptr<float>(); const float* l10=lut10.data_ptr<float>();
  #define MGL_MR(MR_) moe_gateup_mr_legacy_kernel<MR_><<<g,512,0,cur_stream()>>>((const uint32_t*)packed.data_ptr(), \
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),sv.data_ptr<float>(),dout.data_ptr<float>(), \
      xrot.data_ptr<float>(),uq_ids.data_ptr<int32_t>(),uq_mask.data_ptr<uint8_t>(), \
      uq_count.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(),y_gu_u.data_ptr<float>(),l7,l10);
  if(mr==2){ MGL_MR(2) } else if(mr==3){ MGL_MR(3) } else if(mr==4){ MGL_MR(4) } else if(mr==5){ MGL_MR(5) } else if(mr==6){ MGL_MR(6) } else if(mr==7){ MGL_MR(7) } else if(mr==8){ MGL_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef MGL_MR
}
void launch_moe_down_mr_legacy(torch::Tensor packed, torch::Tensor off, torch::Tensor su,
    torch::Tensor dout, torch::Tensor xr_u, torch::Tensor uq_ids, torch::Tensor uq_mask,
    torch::Tensor uq_w, torch::Tensor uq_slot, torch::Tensor uq_count, torch::Tensor rate_of,
    torch::Tensor y_part, torch::Tensor lut7, torch::Tensor lut10, int64_t M){
  int mr=(int)M; dim3 g(8,(int)(mr*8));
  const float* l7=lut7.data_ptr<float>(); const float* l10=lut10.data_ptr<float>();
  #define MDL_MR(MR_) moe_down_mr_legacy_kernel<MR_><<<g,512,0,cur_stream()>>>((const uint32_t*)packed.data_ptr(), \
      (const uint32_t*)off.data_ptr(),su.data_ptr<float>(),dout.data_ptr<float>(),xr_u.data_ptr<float>(), \
      uq_ids.data_ptr<int32_t>(),uq_mask.data_ptr<uint8_t>(),uq_w.data_ptr<float>(), \
      uq_slot.data_ptr<int32_t>(),uq_count.data_ptr<int32_t>(),rate_of.data_ptr<int8_t>(), \
      y_part.data_ptr<float>(),l7,l10);
  if(mr==2){ MDL_MR(2) } else if(mr==3){ MDL_MR(3) } else if(mr==4){ MDL_MR(4) } else if(mr==5){ MDL_MR(5) } else if(mr==6){ MDL_MR(6) } else if(mr==7){ MDL_MR(7) } else if(mr==8){ MDL_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef MDL_MR
}
void launch_moe_combine_mr(torch::Tensor y_part, torch::Tensor y_shared, torch::Tensor router_out,
    torch::Tensor h, torch::Tensor inj, int64_t M){
  int mr=(int)M; dim3 g(16,mr);
  #define MC_MR(MR_) moe_combine_mr_kernel<MR_><<<g,128,0,cur_stream()>>>(y_part.data_ptr<float>(), \
      y_shared.data_ptr<float>(),router_out.data_ptr<float>(),h.data_ptr<float>(),inj.data_ptr<float>());
  if(mr==2){ MC_MR(2) } else if(mr==3){ MC_MR(3) } else if(mr==4){ MC_MR(4) } else if(mr==5){ MC_MR(5) } else if(mr==6){ MC_MR(6) } else if(mr==7){ MC_MR(7) } else if(mr==8){ MC_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef MC_MR
}
void launch_shared_epi_act_mr(torch::Tensor p0, torch::Tensor s0, torch::Tensor p1,
    torch::Tensor s1, torch::Tensor dout512, torch::Tensor din512, torch::Tensor xrot,
    int64_t sk0, int64_t sk1, int64_t mr_){
  int mr=(int)mr_;
  #define SEA_MR(MR_) shared_epi_act_mr_kernel<MR_><<<MR_,512,0,cur_stream()>>>(p0.data_ptr<float>(), \
      s0.data_ptr<float>(),p1.data_ptr<float>(),s1.data_ptr<float>(),dout512.data_ptr<float>(), \
      din512.data_ptr<float>(),xrot.data_ptr<float>(),(int)sk0,(int)sk1);
  if(mr==2){ SEA_MR(2) } else if(mr==3){ SEA_MR(3) } else if(mr==4){ SEA_MR(4) } else if(mr==5){ SEA_MR(5) } else if(mr==6){ SEA_MR(6) } else if(mr==7){ SEA_MR(7) } else if(mr==8){ SEA_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef SEA_MR
}
void launch_moe_shared_epi_combine_mr(torch::Tensor part, torch::Tensor su, torch::Tensor dout,
    torch::Tensor y_part, torch::Tensor router_out, torch::Tensor h, torch::Tensor inj,
    int64_t sk, int64_t mr_){
  int mr=(int)mr_; dim3 g(16,mr);
  #define MSC_MR(MR_) moe_shared_epi_combine_mr_kernel<MR_><<<g,128,0,cur_stream()>>>(part.data_ptr<float>(), \
      su.data_ptr<float>(),dout.data_ptr<float>(),y_part.data_ptr<float>(),router_out.data_ptr<float>(), \
      h.data_ptr<float>(),inj.data_ptr<float>(),(int)sk);
  if(mr==2){ MSC_MR(2) } else if(mr==3){ MSC_MR(3) } else if(mr==4){ MSC_MR(4) } else if(mr==5){ MSC_MR(5) } else if(mr==6){ MSC_MR(6) } else if(mr==7){ MSC_MR(7) } else if(mr==8){ MSC_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef MSC_MR
}
void launch_router_topk_mr(torch::Tensor logits, torch::Tensor ids, torch::Tensor wts, int64_t M){
  int mr=(int)M;
  #define RT_MR(MR_) router_topk_mr_kernel<MR_><<<1,32*MR_,0,cur_stream()>>>(logits.data_ptr<float>(), \
      ids.data_ptr<int32_t>(),wts.data_ptr<float>());
  if(mr==2){ RT_MR(2) } else if(mr==3){ RT_MR(3) } else if(mr==4){ RT_MR(4) } else if(mr==5){ RT_MR(5) } else if(mr==6){ RT_MR(6) } else if(mr==7){ RT_MR(7) } else if(mr==8){ RT_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef RT_MR
}
void launch_lmhead_int6_mr(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot,
    torch::Tensor logits, torch::Tensor argout, torch::Tensor pv, torch::Tensor pi,
    int64_t V_, int64_t grid_, int64_t M){
  int V=(int)V_, gr=(int)grid_, mr=(int)M;
  int gr2=gr/2;  // 16 warps/block (512 threads) -> gridDim*16 = 8192 warps for pv/pi
  #define LH_MR(MR_) lmhead_int6_fast_mr_kernel<MR_><<<gr2,512,0,cur_stream()>>>(payload.data_ptr<uint8_t>(), \
      (const uint16_t*)scales.data_ptr(),xrot.data_ptr<float>(),logits.data_ptr<float>(),V, \
      pv.data_ptr<float>(),pi.data_ptr<int32_t>());
  if(mr==2){ LH_MR(2) } else if(mr==3){ LH_MR(3) } else if(mr==4){ LH_MR(4) } else if(mr==5){ LH_MR(5) } else if(mr==6){ LH_MR(6) } else if(mr==7){ LH_MR(7) } else if(mr==8){ LH_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef LH_MR
  for(int t=0;t<mr;t++){
    argmax_warps_fin_kernel<<<1,1024,0,cur_stream()>>>(pv.data_ptr<float>()+(size_t)t*8192,
        pi.data_ptr<int32_t>()+(size_t)t*8192,8192,argout.data_ptr<int32_t>()+t);
  }
}
void launch_lmhead_int6_mr_noargmax(torch::Tensor payload, torch::Tensor scales, torch::Tensor xrot,
    torch::Tensor logits, torch::Tensor pv, torch::Tensor pi,
    int64_t V_, int64_t grid_, int64_t M){
  int V=(int)V_, gr=(int)grid_, mr=(int)M;
  int gr2=gr/2;
  #define LHN_MR(MR_) if constexpr(MR_==7){ lmhead_int6_fast_mr_fp16x_kernel<MR_><<<gr2,512,0,cur_stream()>>>(payload.data_ptr<uint8_t>(), \
      (const uint16_t*)scales.data_ptr(),xrot.data_ptr<float>(),logits.data_ptr<float>(),V, \
      pv.data_ptr<float>(),pi.data_ptr<int32_t>()); } else { lmhead_int6_fast_mr_kernel<MR_><<<gr2,512,0,cur_stream()>>>(payload.data_ptr<uint8_t>(), \
      (const uint16_t*)scales.data_ptr(),xrot.data_ptr<float>(),logits.data_ptr<float>(),V, \
      pv.data_ptr<float>(),pi.data_ptr<int32_t>()); }
  if(mr==2){ LHN_MR(2) } else if(mr==3){ LHN_MR(3) } else if(mr==4){ LHN_MR(4) } else if(mr==5){ LHN_MR(5) } else if(mr==6){ LHN_MR(6) } else if(mr==7){ LHN_MR(7) } else if(mr==8){ LHN_MR(8) } else TORCH_CHECK(false,"bad MR");
  #undef LHN_MR
}



void launch_qsa_post_fused_slots(torch::Tensor qproj, torch::Tensor qw, torch::Tensor kproj,
    torch::Tensor vproj, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor pos_all, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks, torch::Tensor vs,
    torch::Tensor qbuf, torch::Tensor gatebuf, torch::Tensor qk_all, torch::Tensor qln,
    torch::Tensor kln, torch::Tensor qidx_all, torch::Tensor tail_all, torch::Tensor gk_all,
    double eps, int64_t kv_mode, int64_t M, int64_t kc_s, int64_t vc_s, int64_t ks_s,
    int64_t vs_s, int64_t gk_s){
  dim3 g(23,(int)M); hipStream_t st=cur_stream();
  #define QP_S(KV_) qsa_post_fused_slots_kernel<KV_><<<g,256,0,st>>>(qproj.data_ptr<float>(), \
    (const uint16_t*)qw.data_ptr(),kproj.data_ptr<float>(),vproj.data_ptr<float>(), \
    (const uint16_t*)kw.data_ptr(),cos.data_ptr<float>(),sin.data_ptr<float>(),pos_all.data_ptr<int32_t>(), \
    (void*)kc.data_ptr(),(void*)vc.data_ptr(),(uint16_t*)ks.data_ptr(),(uint16_t*)vs.data_ptr(), \
    qbuf.data_ptr<float>(),gatebuf.data_ptr<float>(),qk_all.data_ptr<float>(), \
    (const uint16_t*)qln.data_ptr(),(const uint16_t*)kln.data_ptr(),qidx_all.data_ptr<float>(), \
    tail_all.data_ptr<float>(),gk_all.data_ptr<float>(),(float)eps,kc_s,vc_s,ks_s,vs_s,gk_s);
  if(kv_mode==0){ QP_S(0) } else if(kv_mode==1){ QP_S(1) } else if(kv_mode==2){ QP_S(2) } else { QP_S(3) }
  #undef QP_S
}
void launch_qsa_attn_pass1_slots(torch::Tensor qbuf, torch::Tensor kc, torch::Tensor vc,
    torch::Tensor ks, torch::Tensor vs, torch::Tensor sel, torch::Tensor pos_all,
    torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl, int64_t kv_mode, int64_t M,
    int64_t kc_s, int64_t vc_s, int64_t ks_s, int64_t vs_s){
  dim3 g(64,(int)M); hipStream_t st=cur_stream();
  #define QA1_S(KV_) qsa_attn_pass1_slots_kernel<KV_><<<g,256,0,st>>>(qbuf.data_ptr<float>(), \
    (const void*)kc.data_ptr(),(const void*)vc.data_ptr(),(const uint16_t*)ks.data_ptr(), \
    (const uint16_t*)vs.data_ptr(),sel.data_ptr<int32_t>(),pos_all.data_ptr<int32_t>(), \
    pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),kc_s,vc_s,ks_s,vs_s);
  if(kv_mode==0){ QA1_S(0) } else if(kv_mode==1){ QA1_S(1) } else if(kv_mode==2){ QA1_S(2) } else { QA1_S(3) }
  #undef QA1_S
}
void launch_qsa_attn_pass2_slots(torch::Tensor pacc, torch::Tensor pm, torch::Tensor pl,
    torch::Tensor out, int64_t M){
  dim3 g(32,(int)M);
  #define QP2S(MR_) qsa_attn_pass2_slots_kernel<MR_><<<g,128,0,cur_stream()>>>(pacc.data_ptr<float>(),pm.data_ptr<float>(),pl.data_ptr<float>(),out.data_ptr<float>())
  if(M==2){ QP2S(2); } else if(M==3){ QP2S(3); } else if(M==4){ QP2S(4); } else if(M==5){ QP2S(5); }
  else if(M==6){ QP2S(6); } else if(M==7){ QP2S(7); } else if(M==8){ QP2S(8); } else TORCH_CHECK(false,"bad MR");
  #undef QP2S
}
void launch_gate_prewht4096_slots(torch::Tensor attn, torch::Tensor gate, torch::Tensor din,
    torch::Tensor out, int64_t M){
  dim3 g(2,(int)M);
  #define GPWS(MR_) gate_prewht4096_slots_kernel<MR_><<<g,1024,0,cur_stream()>>>(attn.data_ptr<float>(),gate.data_ptr<float>(),din.data_ptr<float>(),out.data_ptr<float>())
  if(M==2){ GPWS(2); } else if(M==3){ GPWS(3); } else if(M==4){ GPWS(4); } else if(M==5){ GPWS(5); }
  else if(M==6){ GPWS(6); } else if(M==7){ GPWS(7); } else if(M==8){ GPWS(8); } else TORCH_CHECK(false,"bad MR");
  #undef GPWS
}


void launch_qsa_select_slots(torch::Tensor qidx_all, torch::Tensor gk_all,
    torch::Tensor scores_all, torch::Tensor pos_all, torch::Tensor sel_all,
    int64_t maxg_, int64_t M_, int64_t gk_stride){
  int maxg=(int)maxg_, mm=(int)M_;
  int nsw=(int)((maxg+7)/8); if(nsw<1) nsw=1; if(nsw>2048) nsw=2048;
  dim3 gs(nsw,mm);
  hipStream_t st=cur_stream();
  qsa_scores_slots_kernel<<<gs,256,0,st>>>(qidx_all.data_ptr<float>(),gk_all.data_ptr<float>(),
      pos_all.data_ptr<int32_t>(),scores_all.data_ptr<float>(),maxg,gk_stride);
  qsa_select_sort_kernel<<<mm,1024,0,st>>>(scores_all.data_ptr<float>(),pos_all.data_ptr<int32_t>(),
      sel_all.data_ptr<int32_t>(),maxg,maxg);
}
void launch_maxprob(torch::Tensor logits, torch::Tensor out){
  logit_maxprob_kernel<<<1,1024,0,cur_stream()>>>(logits.data_ptr<float>(),(int)logits.numel(),out.data_ptr<float>());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("embed",&launch_embed);
  m.def("add_streams_broadcast",&launch_add_streams_broadcast);
  m.def("gemv_bf16_4stream",&launch_gemv_bf16_4stream);
  m.def("gemv_bf16_4stream_bias",&launch_gemv_bf16_4stream_bias);
  m.def("mtp_fc_embed_rms",&launch_mtp_fc_embed_rms);
  m.def("embed_engram_v2",&launch_embed_engram_v2);
  m.def("embed_engram_v1",&launch_embed_engram_v1);
  m.def("gemv_bf16_dual",&launch_gemv_bf16_dual);
  m.def("rmsnorm",&launch_rmsnorm);
  m.def("gemv_bf16",&launch_gemv_bf16);
  m.def("hc_down_split",&launch_hc_down_split);
  m.def("prewht",&launch_prewht);
  m.def("act_prewht512",&launch_act_prewht512);
  m.def("gate_prewht4096",&launch_gate_prewht4096);
  m.def("hc_mix",&launch_hc_mix);
  m.def("hc_norm_inj",&launch_hc_norm_inj);
  m.def("hc_norm_down_fused",&launch_hc_norm_down_fused);
  m.def("hc_forward_fused",&launch_hc_forward_fused);
  m.def("hc_prep_fused",&launch_hc_prep_fused);
  m.def("mlp_shared_epi_act",&launch_mlp_shared_epi_act);
  m.def("gdn_epi2_convba",&launch_gdn_epi2_convba);
  m.def("gdn_conv_ba",&launch_gdn_conv_ba);
  m.def("hc_mix_prewht",&launch_hc_mix_prewht);
  m.def("hc_add_inj",&launch_hc_add_inj);
  m.def("ple_gate",&launch_ple_gate);
  m.def("ple_short_conv",&launch_ple_short_conv);
  m.def("engram_decode",&launch_engram_decode);
  m.def("engram_v2_decode",&launch_engram_v2_decode);
  m.def("gemv_int8",&launch_gemv_int8);
  m.def("router_topk",&launch_router_topk);
  m.def("gdn_conv",&launch_gdn_conv);
  m.def("gdn_recurrent",&launch_gdn_recurrent);
  m.def("gdn_recurrent2",&launch_gdn_recurrent2);
  m.def("gdn_conv_rollback",&launch_gdn_conv_rollback);
  m.def("gdn_recurrent_rollback",&launch_gdn_recurrent_rollback);
  m.def("moe_reduce8",&launch_moe_reduce8);
  m.def("moe_combine",&launch_moe_combine);
  m.def("moe_reduce_combine",&launch_moe_reduce_combine);
  m.def("dense_linear",&launch_dense_linear);
  m.def("dense_kernel",&launch_dense_kernel);
  m.def("dense_multi2_w16",&launch_dense_multi2_w16);
  m.def("dense_multi3_w16",&launch_dense_multi3_w16);
  m.def("dense_kernel_w16",&launch_dense_kernel_w16);
  m.def("dense_multi2_shared_router",&launch_dense_multi2_shared_router);
  m.def("dense_multi2",&launch_dense_multi2);
  m.def("dense_multi3",&launch_dense_multi3);
  m.def("dense_epi2",&launch_dense_epi2);
  m.def("dense_epi3",&launch_dense_epi3);
  m.def("dense_epi_addinj",&launch_dense_epi_addinj);
  m.def("moe_shared_epi_combine",&launch_moe_shared_epi_combine);
  m.def("moe_gateup_mixed",&launch_moe_gateup_mixed);
  m.def("moe_down_mixed",&launch_moe_down_mixed);
  m.def("moe_gateup_split",&launch_moe_gateup_split);
  m.def("mlp_moe_gateup_split",&launch_mlp_moe_gateup_split);
  m.def("gather_rows_host",&gather_rows_host);
  m.def("gather_rows_batch_host",&gather_rows_batch_host);
  m.def("moe_gateup_epi_prep",&launch_moe_gateup_epi_prep);
  m.def("moe_down_fast",&launch_moe_down_fast);
  m.def("moe_gateup_split_off",&launch_moe_gateup_split_off);
  m.def("moe_down_fast_off",&launch_moe_down_fast_off);
  m.def("moe_gateup_split_off_n",&launch_moe_gateup_split_off_n);
  m.def("moe_down_fast_off_n",&launch_moe_down_fast_off_n);
  m.def("moe_gateup_epi_prep_n",&launch_moe_gateup_epi_prep_n);
  m.def("qsa_q_norm_rope",&launch_qsa_q_norm_rope);
  m.def("qsa_kv_norm_rope_cache",&launch_qsa_kv_norm_rope_cache);
  m.def("qsa_indexer_q",&launch_qsa_indexer_q);
  m.def("qsa_indexer_k_update",&launch_qsa_indexer_k_update);
  m.def("qsa_select",&launch_qsa_select);
  m.def("qsa_select_m",&launch_qsa_select_m);
  m.def("qsa_epi3_idx",&launch_qsa_epi3_idx);
  m.def("qsa_post_fused",&launch_qsa_post_fused);
  m.def("qsa_post_fused_nogk",&launch_qsa_post_fused_nogk);
  m.def("qsa_post_fused_tier",&launch_qsa_post_fused_tier);
  m.def("qsa_post_fused_nogk_tier",&launch_qsa_post_fused_nogk_tier);
  m.def("qsa_tail_replay",&launch_qsa_tail_replay);
  m.def("qsa_prep_fused",&launch_qsa_prep_fused);
  m.def("qsa_indexer_norm",&launch_qsa_indexer_norm);
  m.def("qsa_attn_pass1",&launch_qsa_attn_pass1);
  m.def("qsa_attn_pass1_m",&launch_qsa_attn_pass1_m);
  m.def("qsa_attn_pass2",&launch_qsa_attn_pass2);
  m.def("qsa_post_fused_slots",&launch_qsa_post_fused_slots);
  m.def("qsa_attn_pass1_slots",&launch_qsa_attn_pass1_slots);
  m.def("qsa_attn_pass2_slots",&launch_qsa_attn_pass2_slots);
  m.def("gate_prewht4096_slots",&launch_gate_prewht4096_slots);
  m.def("qsa_select_slots",&launch_qsa_select_slots);
  m.def("lmhead_int6_fast",&launch_lmhead_int6_fast);
  m.def("lmhead_int6_fast2",&launch_lmhead_int6_fast2);
  m.def("lmhead_int6_fast3",&launch_lmhead_int6_fast3);
  m.def("argmax_warps_fin",&launch_argmax_warps_fin);
  m.def("argmax_block_step",&launch_argmax_block_step);
  m.def("rmsnorm_dual",&launch_rmsnorm_dual);
  m.def("ple_gate_norm_conv",&launch_ple_gate_norm_conv);
  m.def("argmax",&launch_argmax_native);
  m.def("step_end",&launch_step_end);
  m.def("sample_row",&launch_sample_row);
  m.def("sample_row_conf",&launch_sample_row_conf);
  m.def("maxprob",&launch_maxprob);
  m.def("filter_desc_rows",&launch_filter_desc_rows);
  m.def("spec_accept_bonus",&launch_spec_accept_bonus);
  m.def("spec_accept_mixed",&launch_spec_accept_mixed);
  m.def("dflash_selector_walk",&launch_dflash_selector_walk);
  m.def("dflash_gu_act",&launch_dflash_gu_act);
  m.def("dflash_fwht2048",&launch_dflash_fwht2048);
  m.def("dflash_qknorm_rope",&launch_dflash_qknorm_rope);
  m.def("dflash_attn",&launch_dflash_attn);
  m.def("dflash_ctx_kv",&launch_dflash_ctx_kv);
  m.def("dflash_rmsnorm",&launch_dflash_rmsnorm);
  m.def("dflash_conv",&launch_dflash_conv);
  m.def("hc_prep_multi",&launch_hc_prep_multi);
  m.def("dense_mr",&launch_dense_mr);
  m.def("dense_epilogue_mr",&launch_dense_epilogue_mr);
  m.def("dense_epi_addinj_mr",&launch_dense_epi_addinj_mr);
  m.def("gemv_bf16_mr",&launch_gemv_bf16_mr);
  m.def("vfill_positions",&launch_vfill_positions);
  m.def("vadvance_pos",&launch_vadvance_pos);
  m.def("vbackup_copy",&launch_vbackup_copy);
  m.def("moe_dedup_mr",&launch_moe_dedup_mr);
  m.def("moe_gateup_mr",&launch_moe_gateup_mr);
  m.def("moe_gateup_mr_legacy",&launch_moe_gateup_mr_legacy);
  m.def("moe_prep_mr",&launch_moe_prep_mr);
  m.def("moe_down_mr",&launch_moe_down_mr);
  m.def("moe_down_mr_legacy",&launch_moe_down_mr_legacy);
  m.def("moe_combine_mr",&launch_moe_combine_mr);
  m.def("shared_epi_act_mr",&launch_shared_epi_act_mr);
  m.def("prewht_mr",&launch_prewht_mr);
  m.def("gdn_conv_ba_mr",&launch_gdn_conv_ba_mr);
  m.def("gdn_recurrent2_mr",&launch_gdn_recurrent2_mr);
  m.def("gdn_conv_ba_batch",&launch_gdn_conv_ba_batch);
  m.def("gdn_recurrent2_batch",&launch_gdn_recurrent2_batch);
  m.def("batch_step_end",&launch_batch_step_end);
  m.def("dense_multi2_mr",&launch_dense_multi2_mr);
  m.def("dense_multi3_mr",&launch_dense_multi3_mr);
  m.def("dense_epilogue2_mr",&launch_dense_epilogue2_mr);
  m.def("dense_epilogue3_mr",&launch_dense_epilogue3_mr);
  m.def("gemv_int8_mr",&launch_gemv_int8_mr);

  m.def("moe_shared_epi_combine_mr",&launch_moe_shared_epi_combine_mr);
  m.def("router_topk_mr",&launch_router_topk_mr);
  m.def("lmhead_int6_mr",&launch_lmhead_int6_mr);
  m.def("lmhead_int6_mr_noargmax",&launch_lmhead_int6_mr_noargmax);
}

