// exp101: Sym8 fp16 v_dot2_f32_f16 (amd_mixed_dot) decode-GEMV kernels + WHT helpers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>
#define DEV_INLINE __device__ __forceinline__
DEV_INLINE uint32_t signword(int smask,int k){
  uint32_t sg[4]={0u,0x00008000u,0x80000000u,0x80008000u};
  return sg[(smask>>(2*k))&3];
}
DEV_INLINE int smask_of(int kind,uint32_t code){
  if (kind==256) return (int)(code&255u);
  if (kind==512){ int s7=(int)(code&127u); int b7=__popc((unsigned)s7)&1; return s7|(b7<<7); }
  int lo3=(int)(code&7u); int b3=__popc((unsigned)lo3)&1;
  int hi3=(int)((code>>3)&7u); int b7=__popc((unsigned)hi3)&1;
  return lo3|(b3<<3)|(hi3<<4)|(b7<<7);
}
DEV_INLINE int uidx_of(int kind,uint32_t code){
  if (kind==256) return (int)(code>>8);
  if (kind==512) return (int)(code>>7);
  return (int)(code>>6);
}
// MODE 0=load checksum, 1=full. XFP16 1: x as half2 (uint32 words); 0: x fp32.
// KIND 256/512/1024. LDS 1: stage LUT (C uint4) in shared; 0: __ldg global.
template<int MODE,int TPR,int LDS,int XFP16,int KIND,int LAYOUT,int UNROLL>
__global__ void __launch_bounds__(128) sym_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const uint32_t* __restrict__ xh2, const float* __restrict__ xf, float* __restrict__ yrot,
                            int M, int N, const uint4* __restrict__ elig, int Cnum){
  extern __shared__ uint4 s_lut[];
  if (LDS==1){ for(int i=threadIdx.x;i<Cnum;i+=blockDim.x) s_lut[i]=elig[i]; __syncthreads(); }
  int ngroups=N>>6;
  // helpers as lambdas would complicate unroll; inline code paths below.
  if (LAYOUT==1){
    int lane0=threadIdx.x&31;
    int row=(blockIdx.x*4+(threadIdx.x>>5))*32+lane0;
    if (row>=M) return;
    float acc=0.f;
    for(int g=0;g<ngroups;g++){
      uint4 v4=packed[g*M+row];
      uint32_t words[4]={v4.x,v4.y,v4.z,v4.w};
      if (MODE==0){ acc+=(float)((words[0]&1)+(words[1]&1)); continue; }
      if (UNROLL==1){
        #pragma unroll 1
        for(int b=0;b<8;b++){
          uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
          int ui=uidx_of(KIND,code); int sm=smask_of(KIND,code);
          uint4 raw=(LDS==1)? s_lut[ui] : __ldg(elig+ui);
          uint32_t rw4[4]={raw.x,raw.y,raw.z,raw.w};
          if (XFP16==1){
            #pragma unroll
            for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); uint32_t xw=xh2[g*32+b*4+k]; __half2 xv=*reinterpret_cast<__half2*>(&xw); acc=amd_mixed_dot(hv,xv,acc,false); }
          } else {
            #pragma unroll
            for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); float2 fv=__half22float2(hv); acc+=fv.x*xf[g*64+b*8+2*k]+fv.y*xf[g*64+b*8+2*k+1]; }
          }
        }
      } else {
        #pragma unroll
        for(int b=0;b<8;b++){
          uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
          int ui=uidx_of(KIND,code); int sm=smask_of(KIND,code);
          uint4 raw=(LDS==1)? s_lut[ui] : __ldg(elig+ui);
          uint32_t rw4[4]={raw.x,raw.y,raw.z,raw.w};
          if (XFP16==1){
            #pragma unroll
            for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); uint32_t xw=xh2[g*32+b*4+k]; __half2 xv=*reinterpret_cast<__half2*>(&xw); acc=amd_mixed_dot(hv,xv,acc,false); }
          } else {
            #pragma unroll
            for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); float2 fv=__half22float2(hv); acc+=fv.x*xf[g*64+b*8+2*k]+fv.y*xf[g*64+b*8+2*k+1]; }
          }
        }
      }
    }
    yrot[row]=su[row]*acc; return;
  }
  int warps_per_block=blockDim.x>>5;
  int warp_global=blockIdx.x*warps_per_block+(threadIdx.x>>5);
  int lane=threadIdx.x&31;
  constexpr int RPERW=32/TPR;
  int row=warp_global*RPERW+lane/TPR;
  int sub=lane%TPR;
  if (row>=M) return;
  float acc=0.f;
  const uint4* prow=packed+(size_t)row*ngroups;
  for(int g=sub;g<ngroups;g+=TPR){
    uint4 v4=prow[g];
    uint32_t words[4]={v4.x,v4.y,v4.z,v4.w};
    if (MODE==0){ acc+=(float)((words[0]&1)+(words[1]&1)); continue; }
    if (UNROLL==1){
      #pragma unroll 1
      for(int b=0;b<8;b++){
        uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
        int ui=uidx_of(KIND,code); int sm=smask_of(KIND,code);
        uint4 raw=(LDS==1)? s_lut[ui] : __ldg(elig+ui);
        uint32_t rw4[4]={raw.x,raw.y,raw.z,raw.w};
        if (XFP16==1){
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); uint32_t xw=xh2[g*32+b*4+k]; __half2 xv=*reinterpret_cast<__half2*>(&xw); acc=amd_mixed_dot(hv,xv,acc,false); }
        } else {
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); float2 fv=__half22float2(hv); acc+=fv.x*xf[g*64+b*8+2*k]+fv.y*xf[g*64+b*8+2*k+1]; }
        }
      }
    } else if (UNROLL==2){
      #pragma unroll 2
      for(int b=0;b<8;b++){
        uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
        int ui=uidx_of(KIND,code); int sm=smask_of(KIND,code);
        uint4 raw=(LDS==1)? s_lut[ui] : __ldg(elig+ui);
        uint32_t rw4[4]={raw.x,raw.y,raw.z,raw.w};
        if (XFP16==1){
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); uint32_t xw=xh2[g*32+b*4+k]; __half2 xv=*reinterpret_cast<__half2*>(&xw); acc=amd_mixed_dot(hv,xv,acc,false); }
        } else {
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); float2 fv=__half22float2(hv); acc+=fv.x*xf[g*64+b*8+2*k]+fv.y*xf[g*64+b*8+2*k+1]; }
        }
      }
    } else if (UNROLL==4){
      #pragma unroll 4
      for(int b=0;b<8;b++){
        uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
        int ui=uidx_of(KIND,code); int sm=smask_of(KIND,code);
        uint4 raw=(LDS==1)? s_lut[ui] : __ldg(elig+ui);
        uint32_t rw4[4]={raw.x,raw.y,raw.z,raw.w};
        if (XFP16==1){
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); uint32_t xw=xh2[g*32+b*4+k]; __half2 xv=*reinterpret_cast<__half2*>(&xw); acc=amd_mixed_dot(hv,xv,acc,false); }
        } else {
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); float2 fv=__half22float2(hv); acc+=fv.x*xf[g*64+b*8+2*k]+fv.y*xf[g*64+b*8+2*k+1]; }
        }
      }
    } else {
      #pragma unroll
      for(int b=0;b<8;b++){
        uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
        int ui=uidx_of(KIND,code); int sm=smask_of(KIND,code);
        uint4 raw=(LDS==1)? s_lut[ui] : __ldg(elig+ui);
        uint32_t rw4[4]={raw.x,raw.y,raw.z,raw.w};
        if (XFP16==1){
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); uint32_t xw=xh2[g*32+b*4+k]; __half2 xv=*reinterpret_cast<__half2*>(&xw); acc=amd_mixed_dot(hv,xv,acc,false); }
        } else {
          #pragma unroll
          for(int k=0;k<4;k++){ uint32_t w=rw4[k]^signword(sm,k); __half2 hv=*reinterpret_cast<__half2*>(&w); float2 fv=__half22float2(hv); acc+=fv.x*xf[g*64+b*8+2*k]+fv.y*xf[g*64+b*8+2*k+1]; }
        }
      }
    }
  }
  #pragma unroll
  for(int off=TPR/2;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if (sub==0) yrot[row]=su[row]*acc;
}
__global__ void wht_pre_kernel(const float* __restrict__ x, const float* __restrict__ din, const float* __restrict__ sv, float* __restrict__ out){
  __shared__ float s[4096];
  int base=blockIdx.x*4096;
  for(int i=threadIdx.x;i<4096;i+=256) s[i]=x[base+i]*din[base+i];
  __syncthreads();
  for(int len=1;len<4096;len<<=1){
    for(int i=threadIdx.x;i<2048;i+=256){
      int block=(i/len); int j=i%len;
      int idx=block*2*len+j;
      float u=s[idx], v=s[idx+len];
      s[idx]=u+v; s[idx+len]=u-v;
    }
    __syncthreads();
  }
  float sc=1.0f/64.0f;
  for(int i=threadIdx.x;i<4096;i+=256) out[base+i]=s[i]*sc*sv[base+i];
}
__global__ void wht_post_kernel(const float* __restrict__ yrot, const float* __restrict__ dout, float* __restrict__ out, int M){
  __shared__ float s[128];
  int base=blockIdx.x*128;
  int tid=threadIdx.x;
  if (base+tid<M) s[tid]=yrot[base+tid];
  __syncthreads();
  for(int len=1;len<128;len<<=1){
    if (tid<64){
      int blk=tid/len; int j=tid%len;
      int idx=blk*2*len+j;
      float u=s[idx], v=s[idx+len];
      s[idx]=u+v; s[idx+len]=u-v;
    }
    __syncthreads();
  }
  float sc=1.0f/sqrtf(128.0f);
  if (base+tid<M) out[base+tid]=s[tid]*sc*dout[base+tid];
}
void launch_sym(torch::Tensor packed, torch::Tensor su, torch::Tensor xh2, torch::Tensor xf, torch::Tensor yrot, int64_t mode, int64_t tpr, int64_t lds, int64_t xfp16, int64_t kind, int64_t layout, int64_t unroll, int64_t Cnum, torch::Tensor elig){
  int M=su.numel(); int N=(xh2.numel()>0)? (int)xh2.numel()*2 : (int)xf.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem=(lds==1)? (size_t)Cnum*16 : 0;
  const uint32_t* xh2p = xh2.numel()>0? (const uint32_t*)xh2.data_ptr<int32_t>() : nullptr;
  const float* xfp = xf.numel()>0? xf.data_ptr<float>() : nullptr;
  auto setsm=[&](const void* f){ if (smem) hipFuncSetAttribute(f, hipFuncAttributeMaxDynamicSharedMemorySize, (int)smem); };
  if (layout==1){
    int blocks=(M+127)/128;
    #define DL1(MM,LL,XX,KK,UU) if(mode==MM&&lds==LL&&xfp16==XX&&kind==KK&&unroll==UU){ setsm((const void*)sym_kernel<MM,32,LL,XX,KK,1,UU>); sym_kernel<MM,32,LL,XX,KK,1,UU><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xh2p, xfp, yrot.data_ptr<float>(), M, N, (const uint4*)elig.data_ptr(), (int)Cnum); }
    DL1(1,0,1,256,8) DL1(1,1,1,256,8) DL1(1,0,1,1024,8) DL1(1,1,1,1024,8) DL1(0,0,1,256,8) DL1(0,0,1,1024,8)
    #undef DL1
    return;
  }
  int RPERW=32/(int)tpr;
  int blocks=((M+RPERW-1)/RPERW+3)/4;
  #define DSK(MM,TT,LL,XX,KK,UU) if(mode==MM&&tpr==TT&&lds==LL&&xfp16==XX&&kind==KK&&unroll==UU){ setsm((const void*)sym_kernel<MM,TT,LL,XX,KK,0,UU>); sym_kernel<MM,TT,LL,XX,KK,0,UU><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xh2p, xfp, yrot.data_ptr<float>(), M, N, (const uint4*)elig.data_ptr(), (int)Cnum); }
  DSK(0,32,0,1,256,8) DSK(0,32,0,1,1024,8) DSK(0,32,0,1,512,8)
  DSK(1,32,0,1,256,8) DSK(1,32,1,1,256,8) DSK(1,16,0,1,256,8) DSK(1,16,1,1,256,8) DSK(1,8,0,1,256,8) DSK(1,8,1,1,256,8)
  DSK(1,32,0,1,256,1) DSK(1,32,0,1,256,2) DSK(1,32,0,1,256,4)
  DSK(1,32,0,1,1024,8) DSK(1,32,1,1,1024,8) DSK(1,16,0,1,1024,8) DSK(1,16,1,1,1024,8) DSK(1,8,0,1,1024,8) DSK(1,8,1,1,1024,8)
  DSK(1,32,0,1,1024,1) DSK(1,32,0,1,1024,2) DSK(1,32,0,1,1024,4)
  DSK(1,32,0,1,512,8) DSK(1,32,1,1,512,8)
  DSK(1,32,0,0,256,8) DSK(1,32,0,0,1024,8) DSK(1,32,1,0,256,8)
  #undef DSK
}
void launch_wht_pre(torch::Tensor x, torch::Tensor din, torch::Tensor sv, torch::Tensor out){
  int N=x.numel();
  wht_pre_kernel<<<N/4096,256,0,0>>>(x.data_ptr<float>(),din.data_ptr<float>(),sv.data_ptr<float>(),out.data_ptr<float>());
}
void launch_wht_post(torch::Tensor yrot, torch::Tensor dout, torch::Tensor out){
  int M=yrot.numel();
  wht_post_kernel<<<(M+127)/128,128,0,0>>>(yrot.data_ptr<float>(),dout.data_ptr<float>(),out.data_ptr<float>(),M);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_sym",&launch_sym);
  m.def("launch_wht_pre",&launch_wht_pre);
  m.def("launch_wht_post",&launch_wht_post);
}
