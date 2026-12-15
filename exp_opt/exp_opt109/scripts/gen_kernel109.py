import os
BASE = open('../exp_opt108/scripts/gemv108.cu').read()
assert 'PYBIND11_MODULE' in BASE
# strip old module def; we will re-add module with extra defs
mod_idx = BASE.index('PYBIND11_MODULE')
body = BASE[:mod_idx]
code = r'''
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
  constexpr int L=(VAR==21)?7:10;
  constexpr int kk=(VAR==21)?8:4;
  extern __shared__ uint4 s_lut4[];
  uint32_t* s_2d=(uint32_t*)s_lut4;
  uint64_t* s_4d=(uint64_t*)s_lut4;
  if (LDS==1){
    if (VAR==20){ for(int i=threadIdx.x;i<4096;i+=blockDim.x) s_2d[i]=lut2d_g[i]; }
    else { for(int i=threadIdx.x;i<2048;i+=blockDim.x) s_4d[i]=lut4d_g[i]; }
    __syncthreads();
  }
  const uint32_t* lut2d=(LDS==1)? s_2d : lut2d_g;
  const uint64_t* lut4d=(LDS==1)? s_4d : lut4d_g;
  __shared__ float s_acc[8][32][8];
  int warp=threadIdx.x>> dialog;
'''
# fix accidental token
code = code.replace('int warp=threadIdx.x>> dialog;','int warp=threadIdx.x>>5;')
code += r'''  int lane=threadIdx.x&31;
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
      if (VAR==20){
        uint32_t bitsA=(segA<<L)|(prevA>>(16-L));
        uint32_t bitsB=(segB<<L)|(prevB>>(16-L));
        constexpr int WMASK=(1<<(L+kk))-1;
        #pragma unroll
        for(int sl=0;sl<4;sl++){
          uint32_t Wa=(bitsA>>(sl*kk))&WMASK;
          uint32_t Wb=(bitsB>>(sl*kk))&WMASK;
          uint32_t ha=thash(Wa), hb=thash(Wb);
          uint32_t idxa=(ha>>20)&0xFFFu, s2a=(ha>>18)&3u;
          uint32_t idxb=(hb>>20)&0xFFFu, s2b=(hb>>18)&3u;
          uint32_t wa_bits=lut2d[idxa]^sw4[s2a];
          uint32_t wb_bits=lut2d[idxb]^sw4[s2b];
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
        uint32_t stA=(lane==0)?0u:(prevA>>9);
        uint32_t stB=(lane==0)?0u:(prevB>>9);
        uint32_t nbA0=segA&0xFFu, nbA1=segA>>8;
        uint32_t nbB0=segB&0xFFu, nbB1=segB>>8;
        uint32_t WA[2]={stA|(nbA0<<L), (nbA0>>1)|(nbA1<<L)};
        uint32_t WB[2]={stB|(nbB0<<L), (nbB0>>1)|(nbB1<<L)};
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
  size_t smem = (lds==1)? (size_t)16*1024 : (size_t)0;
  const uint32_t* l2d=(const uint32_t*)lut2d.data_ptr();
  const uint64_t* l4d=(const uint64_t*)lut4d.data_ptr();
  dim3 grid(M/256,(unsigned)splitk);
  #define DCP5(VV,WW,SK,SF,MODE,LDS) if(var==VV&&W_==WW&&splitk==SK&&sf==SF&&mode==MODE&&lds==LDS){ if(smem) hipFuncSetAttribute((const void*)colpar5_kernel<VV,WW,SK,SF,MODE,LDS>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); colpar5_kernel<VV,WW,SK,SF,MODE,LDS><<<grid,WW*32,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), svec.data_ptr<float>(), y.data_ptr<float>(), M, N, l2d, l4d, dout.data_ptr<float>()); }
  #define DCP5_SK(VV,WW,SF,MODE,LDS) DCP5(VV,WW,1,SF,MODE,LDS) DCP5(VV,WW,2,SF,MODE,LDS) DCP5(VV,WW,4,SF,MODE,LDS) DCP5(VV,WW,8,SF,MODE,LDS) DCP5(VV,WW,16,SF,MODE,LDS) DCP5(VV,WW,32,SF,MODE,LDS)
  #define DCP5_WFULL(VV,SF,MODE,LDS) DCP5_SK(VV,8,SF,MODE,LDS) DCP5_SK(VV,4,SF,MODE,LDS)
  #define DCP5_W2(VV,SF,MODE,LDS) DCP5(VV,2,1,SF,MODE,LDS) DCP5(VV,2,2,SF,MODE,LDS) DCP5(VV,2,4,SF,MODE,LDS) DCP5(VV,2,8,SF,MODE,LDS)
  #define DCP5_M02(VV,SF,LDS) DCP5_WFULL(VV,SF,0,LDS) DCP5_WFULL(VV,SF,2,LDS) DCP5_W2(VV,SF,0,LDS) DCP5_W2(VV,SF,2,LDS)
  #define DCP5_M1(VV,SF,LDS) DCP5_SK(VV,8,SF,1,LDS)
  #define DCP5_V(VV) DCP5_M02(VV,0,0) DCP5_M02(VV,2,0) DCP5_M02(VV,0,1) DCP5_M02(VV,2,1) DCP5_M1(VV,0,0) DCP5_M1(VV,2,0) DCP5_M1(VV,0,1) DCP5_M1(VV,2,1)
  DCP5_V(20) DCP5_V(21)
  #undef DCP5_V
  #undef DCP5_M1
  #undef DCP5_M02
  #undef DCP5_W2
  #undef DCP5_WFULL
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
'''
open('scripts/gemv109.cu','w').write(body+code)
print('gemv109.cu written', len(body)+len(code))
