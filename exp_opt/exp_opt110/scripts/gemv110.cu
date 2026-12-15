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
template<> struct TrellisCfg<7>{ static constexpr int L=10,k=4,V=2; };
template<> struct TrellisCfg<8>{ static constexpr int L=8,k=4,V=2; };
template<> struct TrellisCfg<14>{ static constexpr int L=10,k=4,V=2; };
template<> struct TrellisCfg<15>{ static constexpr int L=10,k=4,V=2; };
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
  } else if (VAR_==2 || VAR_==4 || VAR_==8){
    uint32_t b0=h>>24, b1=(h>>16)&255u;
    uint32_t m0=lut_icdf[(b0&127u)>>1], m1=lut_icdf[(b1&127u)>>1];
    float f0=((b0&127u)&1u)? __half2float(*((__half*)&m0+1)) : __half2float(*((__half*)&m0));
    float f1=((b1&127u)&1u)? __half2float(*((__half*)&m1+1)) : __half2float(*((__half*)&m1));
    outf[0]=((b0>>7)&1u)? -f0: f0;
    outf[1]=((b1>>7)&1u)? -f1: f1;
  } else if (VAR_==3 || VAR_==7 || VAR_==14){
    uint32_t idx=(h>>20)&0xFFFu; uint32_t sg=(h>>18)&3u;
    uint32_t w=lut2d[idx];
    uint32_t sw[4]={0u,0x00008000u,0x80000000u,0x80008000u};
    uint32_t ww=w^sw[sg&3u];
    __half2 hv=*reinterpret_cast<__half2*>(&ww);
    float2 fv=__half22float2(hv);
    outf[0]=fv.x; outf[1]=fv.y;
  } else if (VAR_==15){
    // Irwin-Hall n=4 from two 16-bit halves of h
    #pragma unroll
    for(int hh=0;hh<2;hh++){
      uint32_t u=(hh==0)?(h&0xFFFFu):(h>>16);
      uint32_t t=(u&0x0F0Fu)+((u>>4)&0x0F0Fu);
      int z=(int)((t&0xFFu)+(t>>8))-30;
      outf[hh]=(float)z*0.108465f;
    }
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

// ---------------- Col256 decode kernel (warp-cooperative tile decode + fused Had128 epilogue) ----------------
template<int VAR>
DEV_INLINE void emit_col_step(uint32_t W, const uint32_t* lut_icdf, const uint32_t* lut2d, const uint64_t* lut4d, float* outf){
  constexpr int VV = (VAR==5)?4:(VAR==1?1:2);
  float tmp[4]={0,0,0,0};
  emit_step(VAR,W,lut_icdf,lut2d,lut4d,tmp);
  #pragma unroll
  for(int i=0;i<VV;i++) outf[i]=tmp[i];
}
// SPLITK: blocks along N (each block handles cols j = seg + warp*SPLITK stride). Epilogue fused when SPLITK==1.
template<int VAR,int SPLITK,int LDS>
__global__ void __launch_bounds__(256) col256_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, const float* __restrict__ svec, float* __restrict__ yrot_or_partials,
                            int M, int N, const uint32_t* __restrict__ lut_icdf_g, const uint32_t* __restrict__ lut2d_g, const uint64_t* __restrict__ lut4d_g,
                            const float* __restrict__ dout){
  constexpr int L=TrellisCfg<VAR>::L, kk=TrellisCfg<VAR>::k, VV=TrellisCfg<VAR>::V;
  constexpr int S=1<<L;
  extern __shared__ uint4 s_lut4[];
  uint32_t* s_icdf=(uint32_t*)s_lut4;
  uint32_t* s_2d=(uint32_t*)s_lut4;
  uint64_t* s_4d=(uint64_t*)s_lut4;
  __shared__ float s_w[8][256];
  __shared__ uint32_t s_tile[8][16];
  __shared__ float s_acc[8][32][8];
  __shared__ uint32_t s_ring[8][32][4];
  if (LDS==1){
    if (VAR==1||VAR==2||VAR==4){ for(int i=threadIdx.x;i<64;i+=blockDim.x) s_icdf[i]=lut_icdf_g[i]; }
    else if (VAR==3){ for(int i=threadIdx.x;i<4096;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
    else { for(int i=threadIdx.x;i<2048;i+=blockDim.x) s_4d[i]=lut4d_g[i]; }
  }
  const uint32_t* lut_icdf = (LDS==1)? s_icdf : lut_icdf_g;
  const uint32_t* lut_2d = (LDS==1)? s_2d : lut2d_g;
  const uint64_t* lut_4d = (LDS==1)? s_4d : (const uint64_t*)lut4d_g;
  __syncthreads();
  int warp=threadIdx.x>>5;
  int lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int seg=blockIdx.y;
  int ntiles_row=M>>8;
  if (tr>=ntiles_row) return;
  float acc[8]={0,0,0,0,0,0,0,0};
  constexpr int NSTEPS=256/VV;
  int ncols=N;
  for(int j=seg*8+warp; j<ncols; j+=8*SPLITK){
    // load tile (64B) cooperatively: lanes 0..3 load uint4s... use all lanes: lane<4 loads uint4 to s_tile words
    if (lane<4){
      uint4 v4=packed[((size_t)tr*N+j)*4+lane];
      s_tile[warp][lane*4+0]=v4.x; s_tile[warp][lane*4+1]=v4.y; s_tile[warp][lane*4+2]=v4.z; s_tile[warp][lane*4+3]=v4.w;
    }
    __syncwarp();
    float x_eff=xrot[j]*svec[j];
    uint32_t state=0;
    // sequential steps; active lane = step%32 computes emit, broadcasts next state via shfl
    for(int st=0;st<NSTEPS;st++){
      int active=st&31;
      // each lane presents its current state estimate; active lane computes from broadcast state
      uint32_t cur_state=__shfl_sync(0xffffffffULL, state, active);
      // nb for this step from tile bits
      int bitpos=st*kk;
      int wi=bitpos>>5; int off=bitpos&31;
      uint32_t wlo=s_tile[warp][wi];
      uint32_t whi=(wi+1<16)? s_tile[warp][wi+1] : 0u;
      uint32_t nb = (uint32_t)(((uint64_t)wlo>>off) | ((uint64_t)whi<<(32-off))) & ((1u<<kk)-1u);
      if (off==0) nb=wlo&((1u<<kk)-1u);
      uint32_t W=cur_state|(nb<<L);
      float outf[4]={0,0,0,0};
      float my_next=state;
      if (lane==active){
        emit_col_step<VAR>(W,lut_icdf,lut_2d,lut_4d,outf);
        #pragma unroll
        for(int v=0;v<VV;v++) s_w[warp][st*VV+v]=outf[v];
        my_next=(W>>kk)&((1u<<L)-1u);
      }
      state=__shfl_sync(0xffffffffULL, my_next, active);
    }
    __syncwarp();
    #pragma unroll
    for(int i=0;i<8;i++) acc[i]+=s_w[warp][lane*8+i]*x_eff;
    __syncwarp();
  }
  // reduce across warps in block (different column subsets, same rows)
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  if (SPLITK==1){
    // warp0 lanes hold final acc after reduction; fused Had128 epilogue
    if (warp==0){
      float aacc[8];
      #pragma unroll
      for(int i=0;i<8;i++){
        float s=0.f;
        #pragma unroll
        for(int w=0;w<8;w++) s+=s_acc[w][lane][i];
        aacc[i]=s;
      }
      int row0=tr*256+lane*8;
      #pragma unroll
      for(int i=0;i<8;i++) aacc[i]*=su[row0+i];
      // Had128: rows 0..127 = lanes 0..15 (each lane 8 contiguous), rows128..255 = lanes16..31
      // stages len 1,2,4 in-register; len 8,16,32,64 via xor 1,2,4,8 (lane within 16-group: lane&15)
      #pragma unroll
      for(int i=0;i<8;i+=2){ float u=aacc[i], v=aacc[i+1]; aacc[i]=u+v; aacc[i+1]=u-v; }
      #pragma unroll
      for(int i=0;i<8;i+=4){ float u=aacc[i], v=aacc[i+2]; aacc[i]=u+v; aacc[i+2]=u-v; float u2=aacc[i+1], v2=aacc[i+3]; aacc[i+1]=u2+v2; aacc[i+3]=u2-v2; }
      // len4 done above? len=4 stage: pairs (i,i+4) for i<4 -- handle: already len1 (i,i+1), len2 (i,i+2); now len4:
      {
        float u=aacc[0],v=aacc[4]; aacc[0]=u+v; aacc[4]=u-v;
        float u2=aacc[1],v2=aacc[5]; aacc[1]=u2+v2; aacc[5]=u2-v2;
        float u3=aacc[2],v3=aacc[6]; aacc[2]=u3+v3; aacc[6]=u3-v3;
        float u4=aacc[3],v4=aacc[7]; aacc[3]=u4+v4; aacc[7]=u4-v4;
      }
      // len 8,16,32,64: xor masks 1,2,4,8 on lane-within-16 (lane&15), partner lane = lane^mask (same 16-group for masks 1,2,4; mask8 flips half: lane^8 stays within 16? lane in 0..15: xor8 flips bit3 -> within 0..15 yes; second block lanes16..31 similarly)
      #pragma unroll
      for(int stage=0;stage<4;stage++){
        int xm=1<<stage;
        #pragma unroll
        for(int i=0;i<8;i++){
          float other=__shfl_xor(aacc[i],xm);
          // butterfly: lane<partner gets sum if its bit clear... standard: for element pairs across lanes: new = (bit? u-v : u+v) where bit = (lane>>stage)&1
          float u=aacc[i];
          aacc[i]=((lane>>stage)&1)? (other-u) : (u+other);
          // note: both lanes compute simultaneously from old values via shfl (other read before write per i) ok since shfl reads all lanes' aacc[i] at sync point
        }
      }
      const float sc=1.0f/sqrtf(128.0f);
      #pragma unroll
      for(int i=0;i<8;i++) yrot_or_partials[row0+i]=aacc[i]*sc*dout[row0+i];
    }
  } else {
    // write partials: [seg][M] rows (lane's 8 rows)
    if (warp==0 || true){
      int row0=tr*256+lane*8;
      // sum across warps in block first (same seg)
      #pragma unroll
      for(int i=0;i<8;i++){
        float s=0.f;
        #pragma unroll
        for(int w=0;w<8;w++) s+=s_acc[w][lane][i];
        yrot_or_partials[((size_t)seg*M)+row0+i]=s;
      }
    }
  }
}
// epilogue for splitk>1: sum partials + su + Had128 + dout. Block = 128 threads = one Had128 block.
__global__ void col256_epilogue_kernel(const float* __restrict__ partials, const float* __restrict__ su, const float* __restrict__ dout, float* __restrict__ y, int M, int splitk){
  __shared__ float s[128];
  int blk=blockIdx.x*128;
  int tid=threadIdx.x;
  int row=blk+tid;
  float v=0.f;
  if (row<M){
    for(int s=0;s<splitk;s++) v+=partials[(size_t)s*M+row];
    v*=su[row];
    s[tid]=v;
  }
  __syncthreads();
  // shared butterfly len 1..64
  for(int len=1;len<128;len<<=1){
    float u=s[tid];
    int partner=tid^len;
    float pv=(partner<128)? s[partner]:0.f;
    __syncthreads();
    s[tid]=((tid&len)? (pv-u):(u+pv));
    __syncthreads();
  }
  if (row<M) y[row]=s[tid]*(1.0f/sqrtf(128.0f))*dout[row];
}
__global__ void wht_pre2_kernel(const float* __restrict__ x, const float* __restrict__ din, const float* __restrict__ sv, float* __restrict__ out){
  __shared__ float s[4096];
  int base=blockIdx.x*4096;
  int tid=threadIdx.x;
  // 512 threads, float4 loads: 1024 float4 per chunk, 2 per thread
  const float4* xf4=(const float4*)(x+base);
  const float4* df4=(const float4*)(din+base);
  float4* sf4=(float4*)s;
  #pragma unroll
  for(int i=0;i<2;i++){
    int idx=tid+i*512;
    float4 xv=xf4[idx]; float4 dv=df4[idx];
    sf4[idx]=make_float4(xv.x*dv.x,xv.y*dv.y,xv.z*dv.z,xv.w*dv.w);
  }
  __syncthreads();
  for(int len=1;len<4096;len<<=1){
    for(int i=0;i<4;i++){
      int idx=tid+i*512;
      int block=idx/len; int j=idx%len;
      int a=block*2*len+j; int b=a+len;
      float u=s[a], v=s[b];
      s[a]=u+v; s[b]=u-v;
    }
    __syncthreads();
  }
  float sc=1.0f/64.0f;
  const float4* svf4=(const float4*)(sv+base);
  float4* of4=(float4*)(out+base);
  #pragma unroll
  for(int i=0;i<2;i++){
    int idx=tid+i*512;
    float4 vv=sf4[idx]; float4 svv=svf4[idx];
    of4[idx]=make_float4(vv.x*sc*svv.x,vv.y*sc*svv.y,vv.z*sc*svv.z,vv.w*sc*svv.w);
  }
}
__global__ void __launch_bounds__(1024) wht_pre3_kernel(const float* __restrict__ x, const float* __restrict__ din, const float* __restrict__ sv, float* __restrict__ out){
  __shared__ float4 s[1024];
  int base=blockIdx.x*4096;
  int tid=threadIdx.x;
  float4 xv=((const float4*)(x+base))[tid];
  float4 dv=((const float4*)(din+base))[tid];
  float a=xv.x*dv.x, b=xv.y*dv.y, c=xv.z*dv.z, d=xv.w*dv.w;
  float a1=a+b, b1=a-b, c1=c+d, d1=c-d; a=a1; b=b1; c=c1; d=d1;
  float a2=a+c, c2=a-c, b2=b+d, d2=b-d; a=a2; b=b2; c=c2; d=d2;
  s[tid]=make_float4(a,b,c,d);
  __syncthreads();
  for(int vl=1; vl<1024; vl<<=1){
    int partner=tid^vl;
    int bitpos=0; int vv=vl; while(vv>1){ vv>>=1; bitpos++; }
    bool hi=((tid>>bitpos)&1)!=0;
    float4 mine=s[tid];
    float4 other=s[partner];
    float4 res= hi? make_float4(other.x-mine.x,other.y-mine.y,other.z-mine.z,other.w-mine.w)
                  : make_float4(mine.x+other.x,mine.y+other.y,mine.z+other.z,mine.w+other.w);
    __syncthreads();
    s[tid]=res;
    __syncthreads();
  }
  float4 v=s[tid];
  float4 svv=((const float4*)(sv+base))[tid];
  float sc=1.0f/64.0f;
  ((float4*)(out+base))[tid]=make_float4(v.x*sc*svv.x,v.y*sc*svv.y,v.z*sc*svv.z,v.w*sc*svv.w);
}
void launch_wht_pre3(torch::Tensor x, torch::Tensor din, torch::Tensor sv, torch::Tensor out){
  int N=x.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  wht_pre3_kernel<<<N/4096,1024,0,stream>>>(x.data_ptr<float>(),din.data_ptr<float>(),sv.data_ptr<float>(),out.data_ptr<float>());
}
void launch_wht_pre2(torch::Tensor x, torch::Tensor din, torch::Tensor sv, torch::Tensor out){
  int N=x.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  wht_pre2_kernel<<<N/4096,512,0,stream>>>(x.data_ptr<float>(),din.data_ptr<float>(),sv.data_ptr<float>(),out.data_ptr<float>());
}
void launch_col256(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec, torch::Tensor dout, torch::Tensor y, int64_t var, int64_t splitk, int64_t lds, int64_t M_, int64_t N_, torch::Tensor lut_icdf, torch::Tensor lut2d, torch::Tensor lut4d){
  int M=(int)M_; int N=(int)N_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem=0;
  if (lds==1){ smem = (var==1||var==2||var==4)? (256 + 8*256*4 + 8*16*4) : (16*1024 + 8*256*4 + 8*16*4); }
  const uint32_t* lic=(const uint32_t*)lut_icdf.data_ptr();
  const uint32_t* l2d=(const uint32_t*)lut2d.data_ptr();
  const uint64_t* l4d=(const uint64_t*)lut4d.data_ptr();
  dim3 grid(M/256,(unsigned)splitk);
  #define DCOL(VV,SK) if(var==VV&&splitk==SK){ if(smem) hipFuncSetAttribute((const void*)col256_kernel<VV,SK,1>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); col256_kernel<VV,SK,1><<<grid,256,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), svec.data_ptr<float>(), y.data_ptr<float>(), M, N, lic, l2d, l4d, dout.numel()>0? dout.data_ptr<float>() : nullptr); }
  DCOL(1,1) DCOL(1,2) DCOL(1,4) DCOL(1,8)
  DCOL(2,1) DCOL(2,2) DCOL(2,4) DCOL(2,8)
  DCOL(4,1) DCOL(4,2) DCOL(4,4) DCOL(4,8)
  DCOL(5,1) DCOL(5,2) DCOL(5,4) DCOL(5,8)
  DCOL(3,1) DCOL(3,2) DCOL(3,4) DCOL(3,8)
  #undef DCOL
  (void)lds;
}
void launch_col256_epilogue(torch::Tensor partials, torch::Tensor su, torch::Tensor dout, torch::Tensor y, int64_t splitk){
  int M=su.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  col256_epilogue_kernel<<<(M+127)/128,128,0,stream>>>(partials.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,(int)splitk);
}

// ---------------- Col256-Par zero-serialization kernel ----------------
template<int VAR,int W,int SPLITK>
__global__ void __launch_bounds__(W*32) colpar_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, const float* __restrict__ svec, float* __restrict__ yrot_or_partials,
                            int M, int N, const uint32_t* __restrict__ lut_icdf_g, const uint32_t* __restrict__ lut2d_g,
                            const float* __restrict__ dout){
  constexpr int L=TrellisCfg<VAR>::L, kk=TrellisCfg<VAR>::k, VV=TrellisCfg<VAR>::V;
  constexpr int WMASK=(1<<(L+kk))-1;
  extern __shared__ uint4 s_lut4[];
  uint32_t* s_icdf=(uint32_t*)s_lut4;
  uint32_t* s_2d=(uint32_t*)s_lut4;
  if (VAR==3 || VAR==7){ for(int i=threadIdx.x;i<4096;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
  else { for(int i=threadIdx.x;i<64;i+=blockDim.x) s_icdf[i]=lut_icdf_g[i]; }
  __shared__ float s_acc[8][32][8];
  __shared__ uint32_t s_ring[8][32][4];
  __syncthreads();
  const uint32_t* lut_icdf = s_icdf;
  const uint32_t* lut_2d = s_2d;
  int warp=threadIdx.x>>5;
  int lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int seg=blockIdx.y;
  int ncg=N>>3;
  float acc[8]={0,0,0,0,0,0,0,0};
  const uint4* prow=packed+(size_t)tr*(N>>3)*32;
  for(int cg=seg*W+warp; cg<ncg; cg+=W*SPLITK){
    uint4 wv=prow[(size_t)cg*32+lane];
    uint32_t words4[4]={wv.x,wv.y,wv.z,wv.w};
    #pragma unroll
    for(int c=0;c<8;c++){
      uint32_t seg16=(words4[c>>1]>>((c&1)*16))&0xFFFFu;
      uint32_t prev16=0;
      if (lane>0){ uint4 pv=prow[(size_t)cg*32+(lane-1)]; uint32_t pw[4]={pv.x,pv.y,pv.z,pv.w}; prev16=(pw[c>>1]>>((c&1)*16))&0xFFFFu; }
      uint32_t bits26=(seg16<<L)|(prev16>>(16-L));
      float x_eff=xrot[cg*8+c]*svec[cg*8+c];
      #pragma unroll
      for(int sl=0;sl<4;sl++){
        uint32_t Wd=(bits26>>(sl*kk))&WMASK;
        float outf[4]={0,0,0,0};
        emit_step(VAR,Wd,lut_icdf,lut_2d,nullptr,outf);
        acc[sl*2+0]+=outf[0]*x_eff;
        acc[sl*2+1]+=outf[1]*x_eff;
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
      for(int i=0;i<8;i++){
        float s=0.f;
        #pragma unroll
        for(int w=0;w<W;w++) s+=s_acc[w][lane][i];
        aacc[i]=s;
      }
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
      float s=0.f;
      #pragma unroll
      for(int w=0;w<W;w++) s+=s_acc[w][lane][i];
      yrot_or_partials[((size_t)seg*M)+row0+i]=s;
    }
  }
}
void launch_colpar(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec, torch::Tensor dout, torch::Tensor y, int64_t var, int64_t W, int64_t splitk, int64_t M_, int64_t N_, torch::Tensor lut_icdf, torch::Tensor lut2d){
  int M=(int)M_; int N=(int)N_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = (var==3||var==7)? (size_t)16*1024 : (size_t)256;
  const uint32_t* lic=(const uint32_t*)lut_icdf.data_ptr();
  const uint32_t* l2d=(const uint32_t*)lut2d.data_ptr();
  dim3 grid(M/256,(unsigned)splitk);
  #define DCP(VV,WW,SK) if(var==VV&&W==WW&&splitk==SK){ hipFuncSetAttribute((const void*)colpar_kernel<VV,WW,SK>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); colpar_kernel<VV,WW,SK><<<grid,WW*32,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), svec.data_ptr<float>(), y.data_ptr<float>(), M, N, lic, l2d, dout.data_ptr<float>()); }
  DCP(4,8,1) DCP(4,8,2) DCP(4,8,4) DCP(4,8,8) DCP(4,4,1) DCP(4,4,4)
  DCP(7,8,1) DCP(7,8,2) DCP(7,8,4) DCP(7,8,8) DCP(7,4,1) DCP(7,4,4)
  DCP(8,8,1) DCP(8,8,2) DCP(8,8,4) DCP(8,8,8) DCP(8,4,1) DCP(8,4,4)
  #undef DCP
}

// ---------------- Col256-Par-v2 zero-hash kernel ----------------
// VAR: 10=NH2D (L10,k4,V2; idx=W>>2, s2=W&3, half2 LUT), 11=NH4D (L7,k8,V4; idx=W>>4, s4=W&15, uint2 LUT),
//      12=Raw64K (L10,k4,V2; half2 RawLUT[W] global, no signs)
template<int VAR,int W,int SPLITK,int USE_SHFL,int UNROLL,int MINB=1,int PK=0>
__global__ void __launch_bounds__(W*32,MINB) colpar2_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, const float* __restrict__ svec, float* __restrict__ yrot_or_partials,
                            int M, int N, const uint32_t* __restrict__ lut2d_g, const uint64_t* __restrict__ lut4d_g, const uint32_t* __restrict__ lutraw_g,
                            const float* __restrict__ dout){
  constexpr int L = (VAR==11)?7:10;
  constexpr int kk = (VAR==11)?8:4;
  constexpr int VV = (VAR==11)?4:2;
  extern __shared__ uint4 s_lut4[];
  uint32_t* s_2d=(uint32_t*)s_lut4;
  uint64_t* s_4d=(uint64_t*)s_lut4;
  if (VAR==10||VAR==16){ for(int i=threadIdx.x;i<4096;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
  __shared__ float s_acc[8][32][8];
  __shared__ uint32_t s_ring[8][32][4];
  __syncthreads();
  const uint32_t* lut_2d = (VAR==10||VAR==16)? s_2d : lut2d_g;
  const uint64_t* lut_4d = lut4d_g;
  int warp=threadIdx.x>>5;
  int lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int seg=blockIdx.y;
  int ncg=N>>3;
  float acc[8]={0,0,0,0,0,0,0,0};
  __half2 pacc[4]={__floats2half2_rn(0,0),__floats2half2_rn(0,0),__floats2half2_rn(0,0),__floats2half2_rn(0,0)};
  int colcount=0;
  const uint4* prow=packed+(size_t)tr*(N>>3)*32;
  uint32_t sw4[4]={0u,0x00008000u,0x80000000u,0x80008000u};
  for(int cg0=seg*W+warp; cg0<ncg; cg0+=W*SPLITK){
    if (PK==1 && colcount>=8){
      #pragma unroll
      for(int i=0;i<4;i++){ float2 fv=__half22float2(pacc[i]); acc[2*i]+=fv.x; acc[2*i+1]+=fv.y; pacc[i]=__floats2half2_rn(0,0); }
      colcount=0;
    }
    colcount+=8;
    uint4 wv=prow[(size_t)cg0*32+lane];
    uint4 pv4;
    if (USE_SHFL==0 && lane>0) pv4=prow[(size_t)cg0*32+(lane-1)];
    uint32_t words4[4]={wv.x,wv.y,wv.z,wv.w};
    uint32_t pwords4[4]={0,0,0,0};
    if (USE_SHFL==0 && lane>0){ pwords4[0]=pv4.x;pwords4[1]=pv4.y;pwords4[2]=pv4.z;pwords4[3]=pv4.w; }
    if (USE_SHFL==3){
      s_ring[warp][lane][0]=wv.x; s_ring[warp][lane][1]=wv.y; s_ring[warp][lane][2]=wv.z; s_ring[warp][lane][3]=wv.w;
      __syncthreads();
    }
    #pragma unroll 1
    for(int c=0;c<8;c++){
      uint32_t seg16=(words4[c>>1]>>((c&1)*16))&0xFFFFu;
      uint32_t prev16;
      if (USE_SHFL==1) prev16=(lane==0)?0u:(uint32_t)__shfl_up((int)seg16,1,32);
      else if (USE_SHFL==2) prev16=(lane==0)?0u:__builtin_amdgcn_ds_bpermute(((lane-1)&31)<<2, seg16);
      else if (USE_SHFL==3) prev16=(lane==0)?0u:((s_ring[warp][lane-1][c>>1]>>((c&1)*16))&0xFFFFu);
      else prev16=(lane==0)?0u:((pwords4[c>>1]>>((c&1)*16))&0xFFFFu);
      float x_eff=xrot[cg0*8+c]*svec[cg0*8+c];
      if (VAR==11){
        // NH4D: seg16 = [nb_{2l} | nb_{2l+1}<<8]; state_2l = prev16>>9; W = state | (nb<<7)
        uint32_t nb0=seg16&0xFFu;
        uint32_t nb1=(seg16>>8)&0xFFu;
        uint32_t st0=(lane==0)?0u:(prev16>>9);
        uint32_t W0=st0|(nb0<<7);
        uint32_t W1=(nb0>>1)|(nb1<<7);
        #pragma unroll
        for(int q=0;q<2;q++){
          uint32_t Wd=(q==0)?W0:W1;
          uint32_t hh=Wd*0x2C1B3C6Du; hh^=(hh>>16);
          uint32_t idx=(hh>>21)&0x7FFu; uint32_t s4=(hh>>17)&15u;
          uint64_t raw=lut_4d[idx];
          uint32_t rw0=(uint32_t)raw, rw1=(uint32_t)(raw>>32);
          uint32_t swm0=0u, swm1=0u;
          if ((s4>>0)&1u) swm0|=0x00008000u; if ((s4>>1)&1u) swm0|=0x80000000u;
          if ((s4>>2)&1u) swm1|=0x00008000u; if ((s4>>3)&1u) swm1|=0x80000000u;
          __half2 hv0=*reinterpret_cast<__half2*>(&rw0); __half2 hv1=*reinterpret_cast<__half2*>(&rw1);
          // apply sign XOR via float conversion path (mask words then reinterpret)
          uint32_t ww0=rw0^swm0, ww1=rw1^swm1;
          __half2 hw0=*reinterpret_cast<__half2*>(&ww0); __half2 hw1=*reinterpret_cast<__half2*>(&ww1);
          if (PK==1){
            __half2 hx=__floats2half2_rn(x_eff,x_eff);
            pacc[q*2+0]=__hfma2(hw0,hx,pacc[q*2+0]);
            pacc[q*2+1]=__hfma2(hw1,hx,pacc[q*2+1]);
          } else {
            float2 f0=__half22float2(hw0); float2 f1=__half22float2(hw1);
            acc[q*4+0]+=f0.x*x_eff; acc[q*4+1]+=f0.y*x_eff; acc[q*4+2]+=f1.x*x_eff; acc[q*4+3]+=f1.y*x_eff;
          }
          (void)hv0; (void)hv1;
        }
      } else {
        uint32_t bits26=(seg16<<L)|(prev16>>(16-L));
        constexpr int WMASK=(1<<(L+kk))-1;
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wd=(bits26>>(sl*kk))&WMASK;
          __half2 hv;
          if (VAR==15){
            uint32_t hh=Wd*0x2C1B3C6Du; hh^=(hh>>16);
            uint32_t u0v=hh&0xFFFFu, u1v=hh>>16;
            uint32_t t0v=(u0v&0x0F0Fu)+((u0v>>4)&0x0F0Fu);
            uint32_t t1v=(u1v&0x0F0Fu)+((u1v>>4)&0x0F0Fu);
            float f0=(float)(((int)((t0v&0xFFu)+(t0v>>8)))-30)*0.108465f;
            float f1=(float)(((int)((t1v&0xFFu)+(t1v>>8)))-30)*0.108465f;
            if (PK==1){
              __half2 hx=__floats2half2_rn(x_eff,x_eff);
              __half2 hv2=__floats2half2_rn(f0,f1);
              pacc[sl]=__hfma2(hv2,hx,pacc[sl]);
            } else {
              acc[sl*2+0]+=f0*x_eff; acc[sl*2+1]+=f1*x_eff;
            }
            continue;
          }
          if (VAR==10){
            uint32_t idx=(Wd>>2)&0xFFFu; uint32_t s2v=Wd&3u;
            uint32_t ww=lut_2d[idx]^sw4[s2v];
            hv=*reinterpret_cast<__half2*>(&ww);
          } else if (VAR==14||VAR==16){
            uint32_t hh=Wd*0x2C1B3C6Du; hh^=(hh>>16);
            uint32_t idx=(hh>>20)&0xFFFu; uint32_t s2v=(hh>>18)&3u;
            uint32_t ww=lut_2d[idx]^sw4[s2v];
            hv=*reinterpret_cast<__half2*>(&ww);
          } else {
            uint32_t ww=__ldg(lutraw_g+Wd);
            hv=*reinterpret_cast<__half2*>(&ww);
          }
          if (PK==1){
            __half2 hx=__floats2half2_rn(x_eff,x_eff);
            pacc[sl]=__hfma2(hv,hx,pacc[sl]);
          } else {
            float2 fv=__half22float2(hv);
            acc[sl*2+0]+=fv.x*x_eff; acc[sl*2+1]+=fv.y*x_eff;
          }
        }
      }
    }
    if (USE_SHFL==3) __syncthreads();
  }
  if (PK==1){
    #pragma unroll
    for(int i=0;i<4;i++){ float2 fv=__half22float2(pacc[i]); acc[2*i]+=fv.x; acc[2*i+1]+=fv.y; }
  }
  #pragma unroll
  for(int i=0;i<8;i++) s_acc[warp][lane][i]=acc[i];
  __syncthreads();
  int row0=tr*256+lane*8;
  if (SPLITK==1){
    if (warp==0){
      float aacc[8];
      #pragma unroll
      for(int i=0;i<8;i++){ float s=0.f; for(int w=0;w<W;w++) s+=s_acc[w][lane][i]; aacc[i]=s; }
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
      float s=0.f;
      #pragma unroll
      for(int w=0;w<W;w++) s+=s_acc[w][lane][i];
      yrot_or_partials[((size_t)seg*M)+row0+i]=s;
    }
  }
}
void launch_colpar2(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec, torch::Tensor dout, torch::Tensor y, int64_t var, int64_t W, int64_t splitk, int64_t use_shfl, int64_t M_, int64_t N_, torch::Tensor lut2d, torch::Tensor lut4d, torch::Tensor lutraw, int64_t pk){
  int M=(int)M_; int N=(int)N_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = (var==10||var==16)? (size_t)16*1024 : (size_t)0;
  const uint32_t* l2d=(const uint32_t*)lut2d.data_ptr();
  const uint64_t* l4d=(const uint64_t*)lut4d.data_ptr();
  const uint32_t* lraw=(const uint32_t*)lutraw.data_ptr();
  dim3 grid(M/256,(unsigned)splitk);
  #define DPP(VV,WW,SK,SF,PV) if(var==VV&&W==WW&&splitk==SK&&use_shfl==SF&&pk==PV){ if(smem) hipFuncSetAttribute((const void*)colpar2_kernel<VV,WW,SK,SF,1,1,PV>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); colpar2_kernel<VV,WW,SK,SF,1,1,PV><<<grid,WW*32,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), svec.data_ptr<float>(), y.data_ptr<float>(), M, N, l2d, l4d, lraw, dout.data_ptr<float>()); }
  // VAR14 = 2DLUTH-L0 (global LUT), VAR16 = 2DLUTH-LDS, VAR15 = ALU, VAR11 = Hash4D-L0, VAR10 = NH2D-LDS, VAR12 = Raw
  DPP(14,8,1,0,0) DPP(14,8,1,2,0) DPP(14,8,1,0,1) DPP(14,8,1,2,1) DPP(14,8,4,0,0) DPP(14,8,4,2,0) DPP(14,8,4,0,1) DPP(14,8,8,0,0) DPP(14,8,8,2,0) DPP(14,8,8,0,1) DPP(14,4,1,0,0) DPP(14,4,4,0,0)
  DPP(16,8,1,0,0) DPP(16,8,1,2,0) DPP(16,8,4,0,0) DPP(16,8,8,0,0)
  DPP(15,8,1,0,0) DPP(15,8,1,2,0) DPP(15,8,1,0,1) DPP(15,8,1,2,1) DPP(15,8,4,0,0) DPP(15,8,4,2,0) DPP(15,8,4,0,1) DPP(15,8,8,0,0) DPP(15,8,8,2,0) DPP(15,8,8,0,1) DPP(15,4,1,0,0) DPP(15,4,4,0,0)
  DPP(11,8,1,0,0) DPP(11,8,1,2,0) DPP(11,8,1,0,1) DPP(11,8,1,2,1) DPP(11,8,4,0,0) DPP(11,8,4,2,0) DPP(11,8,4,0,1) DPP(11,8,8,0,0) DPP(11,8,8,2,0) DPP(11,8,8,0,1) DPP(11,4,1,0,0) DPP(11,4,4,0,0)
  DPP(14,8,1,3,0) DPP(14,8,4,3,0) DPP(14,8,8,3,0)
  DPP(16,8,1,3,0) DPP(16,8,4,3,0) DPP(16,8,8,3,0)
  DPP(15,8,1,3,0) DPP(15,8,4,3,0) DPP(15,8,8,3,0)
  DPP(11,8,1,3,0) DPP(11,8,4,3,0) DPP(11,8,8,3,0)
  DPP(10,8,1,0,0) DPP(10,8,4,0,0) DPP(10,8,8,0,0)
  DPP(12,8,1,0,0) DPP(12,8,4,0,0) DPP(12,8,8,0,0)
  #undef DPP
}

// ===================== exp109 Col256-Par-v5 kernel =====================
// VAR 20 = V2-L14-2DLUTH-Strat (L10,k4,V2; hash idx=(h>>20)&0xFFF s2=(h>>18)&3, half2[4096] LUT)
// VAR 21 = V4-L15-KMeans4D    (L7,k8,V4; hash idx=(h>>21)&0x7FF sg=(h>>17)&15, uint2[2048] LUT)
// SF 0 = direct prev-lane load; SF 2 = fixed ds_bpermute (unconditional compute then select; ternary form miscompiles)
// MODE 0 = scalar fp32 fma; MODE 1 = column-pair fdot2 single fp16 x; MODE 2 = column-pair fdot2 hi/lo x split
// LDS 0 = global/L1 LUT (__ldg-cached const); LDS 1 = 16KB shared LUT staging
template<int VAR,int W,int SPLITK,int SF,int MODE,int LDS,int MINB=1>
__global__ void __launch_bounds__(W*32,MINB) colpar5_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
    const float* __restrict__ xrot, const float* __restrict__ svec, float* __restrict__ yrot_or_partials,
    int M, int N, const uint32_t* __restrict__ lut2d_g, const uint64_t* __restrict__ lut4d_g,
    const float* __restrict__ dout){
  constexpr int isV4=(VAR==24)?1:0;
  constexpr int L=(VAR==24)?8:((VAR==22)?12:((VAR==21)?11:10));
  constexpr int kk=(VAR==24)?8:4;
  extern __shared__ uint4 s_lut4[];
  uint32_t* s_2d=(uint32_t*)s_lut4;
  uint64_t* s_4d=(uint64_t*)s_lut4;
  if (LDS==1){
    if (VAR==23){ for(int i=threadIdx.x;i<64;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
    else if (VAR==24){ for(int i=threadIdx.x;i<2048;i+=blockDim.x) s_4d[i]=lut4d_g[i]; }
    else { for(int i=threadIdx.x;i<4096;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
    __syncthreads();
  }
  const uint32_t* lut2d=(LDS==1)? s_2d : lut2d_g;
  const uint64_t* lut4d=(LDS==1)? s_4d : lut4d_g;
  const uint16_t* licdf=(LDS==1)? (const uint16_t*)s_2d : (const uint16_t*)lut2d_g;
  __shared__ float s_acc[8][32][8];
  int warp=threadIdx.x>>5;
  int lane=threadIdx.x&31;
  int tr=blockIdx.x;
  int seg=blockIdx.y;
  int ncg=N>>3;
  float acc[8]={0,0,0,0,0,0,0,0};
  uint32_t sw4[4]={0u,0x00008000u,0x80000000u,0x80008000u};
  const uint4* prow=packed+(size_t)tr*(N>>3)*32;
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
      __half2 xp_hi, xp_lo;
      if (MODE>=1){
        __half ha_h=__float2half_rn(xa), hb_h=__float2half_rn(xb);
        xp_hi=__halves2half2(ha_h, hb_h);
        if (MODE==2){
          __half ha_l=__float2half_rn(xa-__half2float(ha_h));
          __half hb_l=__float2half_rn(xb-__half2float(hb_h));
          xp_lo=__halves2half2(ha_l, hb_l);
        }
      }
      if (VAR!=24){
        uint32_t bitsA=(segA<<L)|(prevA>>(16-L));
        uint32_t bitsB=(segB<<L)|(prevB>>(16-L));
        constexpr int WMASK=(1<<(L+kk))-1;
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wa=(bitsA>>(sl*kk))&WMASK;
          uint32_t Wb=(bitsB>>(sl*kk))&WMASK;
          uint32_t wa_bits, wb_bits;
          if (VAR==23){
            uint32_t ha=thash(Wa);
            uint32_t b0a=ha>>24, b1a=(ha>>16)&255u;
            uint32_t w0a=(uint32_t)licdf[b0a&127u]^((b0a>>7)?0x8000u:0u);
            uint32_t w1a=(uint32_t)licdf[b1a&127u]^((b1a>>7)?0x8000u:0u);
            wa_bits=w0a|(w1a<<16);
            uint32_t hb=thash(Wb);
            uint32_t b0b=hb>>24, b1b=(hb>>16)&255u;
            uint32_t w0b=(uint32_t)licdf[b0b&127u]^((b0b>>7)?0x8000u:0u);
            uint32_t w1b=(uint32_t)licdf[b1b&127u]^((b1b>>7)?0x8000u:0u);
            wb_bits=w0b|(w1b<<16);
          } else {
            uint32_t ha=thash(Wa), hb=thash(Wb);
            uint32_t idxa=(ha>>20)&0xFFFu, s2a=(ha>>18)&3u;
            uint32_t idxb=(hb>>20)&0xFFFu, s2b=(hb>>18)&3u;
            wa_bits=lut2d[idxa]^sw4[s2a];
            wb_bits=lut2d[idxb]^sw4[s2b];
          }
          int base=sl*2;
          if (MODE==0){
            __half2 hva=*reinterpret_cast<__half2*>(&wa_bits);
            __half2 hvb=*reinterpret_cast<__half2*>(&wb_bits);
            float2 fa=__half22float2(hva), fb=__half22float2(hvb);
            acc[base+0]+=fa.x*xa; acc[base+1]+=fa.y*xa;
            acc[base+0]+=fb.x*xb; acc[base+1]+=fb.y*xb;
          } else {
            uint32_t a0=__byte_perm(wa_bits,wb_bits,0x5410);
            uint32_t a1=__byte_perm(wa_bits,wb_bits,0x7632);
            __half2 h0=*reinterpret_cast<__half2*>(&a0);
            __half2 h1=*reinterpret_cast<__half2*>(&a1);
            acc[base+0]=amd_mixed_dot(h0,xp_hi,acc[base+0],false);
            acc[base+1]=amd_mixed_dot(h1,xp_hi,acc[base+1],false);
            if (MODE==2){
              acc[base+0]=amd_mixed_dot(h0,xp_lo,acc[base+0],false);
              acc[base+1]=amd_mixed_dot(h1,xp_lo,acc[base+1],false);
            }
          }
        }
      } else {
        uint32_t stA=(lane==0)?0u:(prevA>>(16-L));
        uint32_t stB=(lane==0)?0u:(prevB>>(16-L));
        uint32_t nbA0=segA&0xFFu, nbA1=segA>>8;
        uint32_t nbB0=segB&0xFFu, nbB1=segB>>8;
        uint32_t WA[2]={stA|(nbA0<<L), (nbA0>>(8-L))|(nbA1<<L)};
        uint32_t WB[2]={stB|(nbB0<<L), (nbB0>>(8-L))|(nbB1<<L)};
        #pragma unroll
        for(int q=0;q<2;q++){
          uint32_t ha=thash(WA[q]), hb=thash(WB[q]);
          uint32_t idxa=(ha>>21)&0x7FFu, sga=(ha>>17)&15u;
          uint32_t idxb=(hb>>21)&0x7FFu, sgb=(hb>>17)&15u;
          uint64_t ra=lut4d[idxa], rb=lut4d[idxb];
          uint32_t ra0=(uint32_t)ra, ra1=(uint32_t)(ra>>32);
          uint32_t rb0=(uint32_t)rb, rb1=(uint32_t)(rb>>32);
          uint32_t ma0=0u,ma1=0u,mb0=0u,mb1=0u;
          if(sga&1u) ma0|=0x8000u; if(sga&2u) ma0|=0x80000000u;
          if(sga&4u) ma1|=0x8000u; if(sga&8u) ma1|=0x80000000u;
          if(sgb&1u) mb0|=0x8000u; if(sgb&2u) mb0|=0x80000000u;
          if(sgb&4u) mb1|=0x8000u; if(sgb&8u) mb1|=0x80000000u;
          uint32_t va0=ra0^ma0, va1=ra1^ma1;
          uint32_t vb0=rb0^mb0, vb1=rb1^mb1;
          uint32_t vaa[2]={va0,va1}, vbb[2]={vb0,vb1};
          #pragma unroll
          for(int rr=0;rr<2;rr++){
            uint32_t ta=vaa[rr], tb=vbb[rr];
            int base=4*q+2*rr;
            if (MODE==0){
              __half2 hva=*reinterpret_cast<__half2*>(&ta);
              __half2 hvb=*reinterpret_cast<__half2*>(&tb);
              float2 fa=__half22float2(hva), fb=__half22float2(hvb);
              acc[base+0]+=fa.x*xa; acc[base+1]+=fa.y*xa;
              acc[base+0]+=fb.x*xb; acc[base+1]+=fb.y*xb;
            } else {
              uint32_t a0=__byte_perm(ta,tb,0x5410);
              uint32_t a1=__byte_perm(ta,tb,0x7632);
              __half2 h0=*reinterpret_cast<__half2*>(&a0);
              __half2 h1=*reinterpret_cast<__half2*>(&a1);
              acc[base+0]=amd_mixed_dot(h0,xp_hi,acc[base+0],false);
              acc[base+1]=amd_mixed_dot(h1,xp_hi,acc[base+1],false);
              if (MODE==2){
                acc[base+0]=amd_mixed_dot(h0,xp_lo,acc[base+0],false);
                acc[base+1]=amd_mixed_dot(h1,xp_lo,acc[base+1],false);
              }
            }
          }
        }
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
void launch_colpar5(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor svec, torch::Tensor dout, torch::Tensor y,
                    int64_t var, int64_t W_, int64_t splitk, int64_t sf, int64_t mode, int64_t lds, int64_t M_, int64_t N_,
                    torch::Tensor lut2d, torch::Tensor lut4d){
  int M=(int)M_, N=(int)N_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = (lds==1)? ((var==23)? (size_t)256 : (size_t)16*1024) : (size_t)0;
  const uint32_t* l2d=(const uint32_t*)lut2d.data_ptr();
  const uint64_t* l4d=(const uint64_t*)lut4d.data_ptr();
  dim3 grid(M/256,(unsigned)splitk);
  #define DCP5(VV,WW,SK,SF,MODE,LDS) if(var==VV&&W_==WW&&splitk==SK&&sf==SF&&mode==MODE&&lds==LDS){ if(smem) hipFuncSetAttribute((const void*)colpar5_kernel<VV,WW,SK,SF,MODE,LDS>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); colpar5_kernel<VV,WW,SK,SF,MODE,LDS><<<grid,WW*32,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), svec.data_ptr<float>(), y.data_ptr<float>(), M, N, l2d, l4d, dout.data_ptr<float>()); }
  #define DCP5_SK(VV,WW,SF,LDS) DCP5(VV,WW,1,SF,0,LDS) DCP5(VV,WW,2,SF,0,LDS) DCP5(VV,WW,4,SF,0,LDS) DCP5(VV,WW,8,SF,0,LDS) DCP5(VV,WW,16,SF,0,LDS) DCP5(VV,WW,32,SF,0,LDS)
  #define DCP5_W8(VV,SF,LDS) DCP5_SK(VV,8,SF,LDS)
  #define DCP5_W4(VV,SF,LDS) DCP5_SK(VV,4,SF,LDS)
  #define DCP5_W2(VV,SF,LDS) DCP5(VV,2,1,SF,0,LDS) DCP5(VV,2,2,SF,0,LDS) DCP5(VV,2,4,SF,0,LDS) DCP5(VV,2,8,SF,0,LDS)
  #define DCP5_ALL(VV) DCP5_W8(VV,0,0) DCP5_W8(VV,2,0) DCP5_W8(VV,0,1) DCP5_W8(VV,2,1) DCP5_W4(VV,0,0) DCP5_W4(VV,2,0) DCP5_W4(VV,0,1) DCP5_W4(VV,2,1) DCP5_W2(VV,0,0) DCP5_W2(VV,2,0) DCP5_W2(VV,0,1) DCP5_W2(VV,2,1)
  DCP5_ALL(20) DCP5_ALL(21) DCP5_ALL(22) DCP5_ALL(23) DCP5_ALL(24)
  #undef DCP5_ALL
  #undef DCP5_W2
  #undef DCP5_W4
  #undef DCP5_W8
  #undef DCP5_SK
  #undef DCP5
}
__global__ void __launch_bounds__(128) col256_epilogue2_kernel(const float* __restrict__ partials, const float* __restrict__ su, const float* __restrict__ dout, float* __restrict__ y, int M, int splitk){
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
  // within-warp Had32 (stages len=1..16) via shfl_xor
  for(int st=0;st<5;st++){
    int m=1<<st;
    float other=__shfl_xor(v,m);
    v=((tid&m)? (other-v):(v+other));
  }
  s[warp][lane]=v;
  __syncthreads();
  // cross-warp stage len=32
  float oth=s[warp^1][lane];
  float u=v;
  v=((warp&1)? (oth-u):(u+oth));
  __syncthreads();
  s[warp][lane]=v;
  __syncthreads();
  // cross-warp stage len=64
  float oth2=s[warp^2][lane];
  v=((warp&2)? (oth2-v):(v+oth2));
  if (row<M) y[row]=v*(1.0f/sqrtf(128.0f))*dout[row];
}
void launch_col256_epilogue2(torch::Tensor partials, torch::Tensor su, torch::Tensor dout, torch::Tensor y, int64_t splitk){
  int M=su.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  col256_epilogue2_kernel<<<(M+127)/128,128,0,stream>>>(partials.data_ptr<float>(),su.data_ptr<float>(),dout.data_ptr<float>(),y.data_ptr<float>(),M,(int)splitk);
}
__global__ void __launch_bounds__(1024) wht_pre4_kernel(const float* __restrict__ x, const float* __restrict__ din, const float* __restrict__ sv, float* __restrict__ out){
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
  float4 svv=((const float4*)(sv+base))[tid];
  float sc=1.0f/64.0f;
  ((float4*)(out+base))[tid]=make_float4(vv.x*sc*svv.x,vv.y*sc*svv.y,vv.z*sc*svv.z,vv.w*sc*svv.w);
}
void launch_wht_pre4(torch::Tensor x, torch::Tensor din, torch::Tensor sv, torch::Tensor out){
  int N=x.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  wht_pre4_kernel<<<N/4096,1024,0,stream>>>(x.data_ptr<float>(),din.data_ptr<float>(),sv.data_ptr<float>(),out.data_ptr<float>());
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_trellis",&launch_trellis);
  m.def("launch_col256",&launch_col256);
  m.def("launch_colpar",&launch_colpar);
  m.def("launch_colpar2",&launch_colpar2);
  m.def("launch_colpar5",&launch_colpar5);
  m.def("launch_col256_epilogue",&launch_col256_epilogue);
  m.def("launch_col256_epilogue2",&launch_col256_epilogue2);
  m.def("launch_wht_pre2",&launch_wht_pre2);
  m.def("launch_wht_pre3",&launch_wht_pre3);
  m.def("launch_wht_pre4",&launch_wht_pre4);
  m.def("launch_wht_pre",&launch_wht_pre);
  m.def("launch_wht_post",&launch_wht_post);
}
