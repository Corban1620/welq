// exp103: WELQ-Trellis decode GEMV kernels (V1/V2-ICDF/V2-2DLUT/V2-L14/V4) + WHT helpers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>
#define DEV_INLINE __device__ __forceinline__
DEV_INLINE uint32_t thash(uint32_t W){
  uint32_t h=W*0x2C1B3C6Du;
  h^=(h>>16);
  return h;
}
DEV_INLINE uint32_t extract_bits(uint64_t lo, uint64_t hi, int off, int kk){
  uint64_t comb;
  if (off==0) comb=lo;
  else if (off<64) comb=(lo>>off)|(hi<<(64-off));
  else comb=hi>>(off-64);
  return (uint32_t)comb & ((kk>=32)?0xFFFFFFFFu:((1u<<kk)-1u));
}
// VAR: 1=V1(L14,k2,V1,ICDF) 2=V2-L16-ICDF(L12,k4,V2) 3=V2-L16-2DLUT(L12,k4,V2) 4=V2-L14-ICDF(L10,k4,V2) 5=V4(L8,k8,V4)
template<int VAR>
struct TrellisCfg;
template<> struct TrellisCfg<1>{ static constexpr int L=14,k=2,V=1; };
template<> struct TrellisCfg<2>{ static constexpr int L=12,k=4,V=2; };
template<> struct TrellisCfg<3>{ static constexpr int L=12,k=4,V=2; };
template<> struct TrellisCfg<4>{ static constexpr int L=10,k=4,V=2; };
template<> struct TrellisCfg<5>{ static constexpr int L=8,k=8,V=4; };
// emit weights for one step: outf[0..V) float weights (fp16 LUT values, sign applied).
DEV_INLINE void emit_step(int VAR_, uint32_t W, const uint32_t* lut_icdf, const uint32_t* lut2d, const uint64_t* lut4d, float outf[4]){
  uint32_t h=thash(W);
  if (VAR_==1){
    uint32_t top=h>>24;
    uint32_t mw=lut_icdf[(top&127u)>>1];
    __half2 hv=*reinterpret_cast<const __half2*>(&mw);
    float mag=((top&127u)&1u)? __half2float(*((__half*)&mw+1)) : __half2float(*((__half*)&mw));
    (void)hv;
    outf[0]=((top>>7)&1u)? -mag: mag;
  } else if (VAR_==2 || VAR_==4){
    uint32_t b0=h>>24, b1=(h>>16)&255u;
    uint32_t m0=lut_icdf[(b0&127u)>>1], m1=lut_icdf[(b1&127u)>>1];
    float f0=((b0&127u)&1u)? __half2float(*((__half*)&m0+1)) : __half2float(*((__half*)&m0));
    float f1=((b1&127u)&1u)? __half2float(*((__half*)&m1+1)) : __half2float(*((__half*)&m1));
    outf[0]=((b0>>7)&1u)? -f0: f0;
    outf[1]=((b1>>7)&1u)? -f1: f1;
  } else if (VAR_==3){
    uint32_t idx=(h>>20)&0xFFFu; uint32_t sg=(h>>18)&3u;
    uint32_t w=lut2d[idx];
    uint32_t sw[4]={0u,0x00008000u,0x80000000u,0x80008000u};
    uint32_t ww=w^sw[sg&3u];
    __half2 hv=*reinterpret_cast<__half2*>(&ww);
    float2 fv=__half22float2(hv);
    outf[0]=fv.x; outf[1]=fv.y;
  } else {
    uint32_t idx=(h>>21)&0x7FFu; uint32_t sg=(h>>17)&15u;
    uint64_t raw=lut4d[idx];
    uint32_t rw4[2]={(uint32_t)raw,(uint32_t)(raw>>32)};
    // coords (0,1) in rw4[0], (2,3) in rw4[1]; sign bits sg_i flip via XOR 0x8000 at half positions
    #pragma unroll
    for(int i=0;i<2;i++){
      uint32_t swm=0;
      if ((sg>>(2*i))&1u) swm|=0x00008000u;
      if ((sg>>(2*i+1))&1u) swm|=0x80000000u;
      uint32_t ww=rw4[i]^swm;
      __half2 hv=*reinterpret_cast<__half2*>(&ww);
      float2 fv=__half22float2(hv);
      outf[2*i]=fv.x; outf[2*i+1]=fv.y;
    }
  }
}
// MODE 0=load,1=full. XFP16 1: dot2 with half2 x; 0: fp32 x with float weights.
template<int MODE,int TPR,int LDS,int XFP16,int VAR>
__global__ void __launch_bounds__(128) trellis_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const uint32_t* __restrict__ xh2, const float* __restrict__ xf, float* __restrict__ yrot,
                            int M, int N, const uint32_t* __restrict__ lut_icdf_g, const uint32_t* __restrict__ lut2d_g, const uint64_t* __restrict__ lut4d_g){
  constexpr int L=TrellisCfg<VAR>::L, kk=TrellisCfg<VAR>::k, VV=TrellisCfg<VAR>::V;
  extern __shared__ uint4 s_lut4[];
  uint32_t* s_icdf=(uint32_t*)s_lut4;
  uint32_t* s_2d=(uint32_t*)s_lut4;
  uint64_t* s_4d=(uint64_t*)s_lut4;
  if (LDS==1){
    if (VAR==1||VAR==2||VAR==4){ for(int i=threadIdx.x;i<64;i+=blockDim.x) s_icdf[i]=lut_icdf_g[i]; }
    else if (VAR==3){ for(int i=threadIdx.x;i<4096;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
    else { for(int i=threadIdx.x;i<2048;i+=blockDim.x) s_4d[i]=lut4d_g[i]; }
    __syncthreads();
  }
  const uint32_t* lut_icdf = (LDS==1)? s_icdf : lut_icdf_g;
  const uint32_t* lut_2d = (LDS==1)? s_2d : lut2d_g;
  const uint64_t* lut_4d = (LDS==1)? s_4d : lut4d_g;
  int tiles_per_row=N>>8;
  constexpr int STEPS_PER_GROUP=64/VV;
  int warps_per_block=blockDim.x>>5;
  int warp_global=blockIdx.x*warps_per_block+(threadIdx.x>>5);
  int lane=threadIdx.x&31;
  constexpr int RPERW=32/TPR;
  int row=warp_global*RPERW+lane/TPR;
  int sub=lane%TPR;
  if (row>=M) return;
  float acc=0.f;
  const uint4* prow=packed+(size_t)row*tiles_per_row*4;
  for(int tile=sub; tile<tiles_per_row; tile+=TPR){
    const uint4* ptile=prow+(size_t)tile*4;
    uint32_t state=0;
    #pragma unroll 1
    for(int gw=0;gw<4;gw++){
      uint4 v4=ptile[gw];
      uint64_t lo=((uint64_t)v4.y<<32)|v4.x, hi=((uint64_t)v4.w<<32)|v4.z;
      if (MODE==0){ acc+=(float)((lo&1)+(hi&1)); continue; }
      if (VAR==1){
        // pairs of steps -> half2 dot (fp16x) or 2 FMAs (fp32x)
        #pragma unroll
        for(int st=0;st<STEPS_PER_GROUP;st+=2){
          int t=gw*STEPS_PER_GROUP+st;
          uint32_t nb0=extract_bits(lo,hi,(st*kk)&127,kk);
          uint32_t W0=state|(nb0<<L);
          float of0[4]={0,0,0,0};
          emit_step(VAR,W0,lut_icdf,lut_2d,lut_4d,of0);
          state=(W0>>kk)&((1u<<L)-1u);
          uint32_t nb1=extract_bits(lo,hi,((st+1)*kk)&127,kk);
          uint32_t W1=state|(nb1<<L);
          float of1[4]={0,0,0,0};
          emit_step(VAR,W1,lut_icdf,lut_2d,lut_4d,of1);
          state=(W1>>kk)&((1u<<L)-1u);
          if (XFP16==1){
            __half2 hv=__floats2half2_rn(of0[0],of1[0]);
            uint32_t xw=xh2[tile*128+gw*32+(st>>1)]; __half2 xv=*reinterpret_cast<__half2*>(&xw);
            acc=amd_mixed_dot(hv,xv,acc,false);
          } else {
            acc+=of0[0]*xf[tile*256+t]+of1[0]*xf[tile*256+t+1];
          }
        }
        continue;
      }
      #pragma unroll
      for(int st=0;st<STEPS_PER_GROUP;st++){
        int t=gw*STEPS_PER_GROUP+st;
        uint32_t nb=extract_bits(lo,hi,(st*kk)&127,kk);
        uint32_t W=state|(nb<<L);
        float outf[4]={0,0,0,0};
        emit_step(VAR,W,lut_icdf,lut_2d,lut_4d,outf);
        if (XFP16==1){
          if (VAR==5){
            __half2 hv0=__floats2half2_rn(outf[0],outf[1]);
            __half2 hv1=__floats2half2_rn(outf[2],outf[3]);
            uint32_t xw0=xh2[tile*128+gw*32+st*2]; uint32_t xw1=xh2[tile*128+gw*32+st*2+1];
            __half2 xv0=*reinterpret_cast<__half2*>(&xw0); __half2 xv1=*reinterpret_cast<__half2*>(&xw1);
            acc=amd_mixed_dot(hv0,xv0,acc,false);
            acc=amd_mixed_dot(hv1,xv1,acc,false);
          } else {
            __half2 hv=__floats2half2_rn(outf[0],outf[1]);
            uint32_t xw=xh2[tile*128+gw*32+st]; __half2 xv=*reinterpret_cast<__half2*>(&xw);
            acc=amd_mixed_dot(hv,xv,acc,false);
          }
        } else {
          if (VAR==5){
            #pragma unroll
            for(int i=0;i<4;i++) acc+=outf[i]*xf[tile*256+t*4+i];
          } else {
            acc+=outf[0]*xf[tile*256+t*2]+outf[1]*xf[tile*256+t*2+1];
          }
        }
        state=(W>>kk)&((1u<<L)-1u);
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
void launch_trellis(torch::Tensor packed, torch::Tensor su, torch::Tensor xh2, torch::Tensor xf, torch::Tensor yrot, int64_t mode, int64_t tpr, int64_t lds, int64_t xfp16, int64_t var, torch::Tensor lut_icdf, torch::Tensor lut2d, torch::Tensor lut4d){
  int M=su.numel(); int N=(xh2.numel()>0)? (int)xh2.numel()*2 : (int)xf.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem=0;
  if (lds==1){ smem = (var==1||var==2||var==4)? 256 : (size_t)16*1024; }
  const uint32_t* xh2p = xh2.numel()>0? (const uint32_t*)xh2.data_ptr<int32_t>() : nullptr;
  const float* xfp = xf.numel()>0? xf.data_ptr<float>() : nullptr;
  const uint32_t* lic=(const uint32_t*)lut_icdf.data_ptr();
  const uint32_t* l2d=(const uint32_t*)lut2d.data_ptr();
  const uint64_t* l4d=(const uint64_t*)lut4d.data_ptr();
  int tiles_per_row=N>>8;
  int RPERW=32/(int)tpr;
  int warps_needed=((M+RPERW-1)/RPERW);
  int blocks=(warps_needed+3)/4;
  auto L3=[&](torch::Tensor& t){ return t.numel()>0? t.data_ptr() : nullptr; };
  (void)L3;
  #define DTK(MM,TT,LL,XX,VV) if(mode==MM&&tpr==TT&&lds==LL&&xfp16==XX&&var==VV){ if(smem) hipFuncSetAttribute((const void*)trellis_kernel<MM,TT,LL,XX,VV>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); trellis_kernel<MM,TT,LL,XX,VV><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xh2p, xfp, yrot.data_ptr<float>(), M, N, lic, l2d, l4d); }
  DTK(0,32,0,1,1) DTK(0,32,0,1,2) DTK(0,32,0,1,3) DTK(0,32,0,1,4) DTK(0,32,0,1,5)
  DTK(1,32,0,1,1) DTK(1,32,1,1,1) DTK(1,16,0,1,1) DTK(1,32,0,0,1)
  DTK(1,32,0,1,2) DTK(1,32,1,1,2) DTK(1,16,0,1,2) DTK(1,32,0,0,2)
  DTK(1,32,0,0,4) DTK(1,32,1,0,1) DTK(1,32,1,0,2) DTK(1,32,1,0,3) DTK(1,32,1,0,4) DTK(1,32,1,0,5)
  DTK(1,32,0,1,3) DTK(1,32,1,1,3) DTK(1,16,0,1,3) DTK(1,32,0,0,3)
  DTK(1,32,0,1,4) DTK(1,32,1,1,4) DTK(1,16,0,1,4)
  DTK(1,32,0,1,5) DTK(1,32,1,1,5) DTK(1,16,0,1,5) DTK(1,32,0,0,5)
  DTK(1,8,1,1,5) DTK(1,8,1,1,3) DTK(1,8,1,1,1) DTK(1,16,1,1,1) DTK(1,16,1,1,2) DTK(1,16,1,1,4) DTK(1,16,1,1,5) DTK(1,8,1,1,2) DTK(1,8,1,1,4) DTK(0,32,1,1,1) DTK(0,32,1,1,2) DTK(0,32,1,1,4) DTK(0,32,1,1,5) DTK(1,8,0,1,1) DTK(1,8,0,1,2) DTK(1,8,0,1,4) DTK(1,8,0,1,5) DTK(1,16,0,1,5)
  #undef DTK
  (void)tiles_per_row;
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
  m.def("launch_trellis",&launch_trellis);
  m.def("launch_wht_pre",&launch_wht_pre);
  m.def("launch_wht_post",&launch_wht_post);
}
