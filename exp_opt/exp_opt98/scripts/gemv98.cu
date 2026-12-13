// exp97 v2: binary-search tree unpack + magic division + fixed leader unrank.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#define DEV_INLINE __device__ __forceinline__
typedef unsigned __int128 u128;
DEV_INLINE u128 to128(uint64_t h, uint64_t l){ return ((u128)h<<64)|l; }
struct Tables {
  const uint64_t* C1;
  const uint64_t* C2hi; const uint64_t* C2lo;
  const uint64_t* C4hi; const uint64_t* C4lo;
  const uint64_t* cum8hi; const uint64_t* cum8lo;
  const uint64_t* PB;
  const uint64_t* Q2hiT; const uint64_t* Q2loT;
  const uint64_t* Q4hiT; const uint64_t* Q4loT;
  const uint32_t* cum_all;
  const int32_t* cum_start;
  const int32_t* leader_start;
  const int8_t* leaders;
  const int32_t* odd_idx;
  const uint8_t* odd_valid;
  const uint64_t* lut;
  const int32_t* lut_off;
  const uint64_t* C1magicHi; const uint64_t* C1magicLo; const uint8_t* C1shift;
  const uint64_t* C1divM; const uint8_t* C1divS;
  const uint64_t* C2magicHi; const uint64_t* C2magicLo; const uint8_t* C2shift;
  const uint64_t* C4magicHi; const uint64_t* C4magicLo; const uint8_t* C4shift; const uint8_t* C4use128;
  const uint32_t* abs_lut; const int32_t* abs_off; const int32_t* abs_blk;
};
DEV_INLINE u128 div128_64_magic(uint64_t nh, uint64_t nl, uint64_t mh, uint64_t ml, int shift){
  // q = floor(rem * inv / 2^128) with inv = ceil(2^128/d); q in {q_true, q_true+1}; correct downward once. shift unused (0).
  uint64_t pp_lo = nh*mh;
  uint64_t pp_hi = __umul64hi(nh,mh);
  uint64_t h1 = __umul64hi(nh,ml); uint64_t l1 = nh*ml;
  uint64_t h2 = __umul64hi(nl,mh); uint64_t l2 = nl*mh;
  uint64_t mid_lo = l1+l2; uint64_t cmid = (mid_lo<l1)?1:0;
  uint64_t mid_hi = h1+h2+cmid;
  uint64_t p4_hi = __umul64hi(nl,ml);
  uint64_t carry128 = (p4_hi + mid_lo < p4_hi) ? 1 : 0;
  return to128(pp_hi,pp_lo) + (u128)mid_hi + (u128)carry128;
}
DEV_INLINE u128 div128_64_inv(uint64_t nh, uint64_t nl, uint64_t d, uint64_t ih, uint64_t il, uint64_t* rout){
  if (d==1){ *rout=0; return to128(nh,nl); }
  u128 rem = to128(nh,nl);
  u128 q = div128_64_magic(nh,nl,ih,il,0);
  u128 prod = q * (u128)d;
  if (prod > rem){ q -= 1; prod -= (u128)d; }
  *rout = (uint64_t)(rem - prod);
  return q;
}
DEV_INLINE int search_bounds128(const uint64_t* bh, const uint64_t* bl, int base, int stride, int n, u128 val){
  int lo=0, hi=n-1, ans=0;
  while(lo<=hi){
    int mid=(lo+hi)>>1;
    u128 b=to128(bh[base+mid*stride], bl[base+mid*stride]);
    if (b<=val){ ans=mid; lo=mid+1; } else hi=mid-1;
  }
  return ans;
}
DEV_INLINE void pair_unpack_dev(const Tables& T, int s, uint64_t idx, int* k0o, uint64_t* r0o, int* k1o, uint64_t* r1o){
  int lo=0, hi=33, ans=0;
  while(lo<=hi){ int mid=(lo+hi)>>1; if (T.PB[mid*65+s]<=idx){ ans=mid; lo=mid+1; } else hi=mid-1; }
  int k0=ans; int k1=s-k0;
  uint64_t rem = idx - T.PB[k0*65+s];
  uint64_t c1 = (k1>=0 && k1<33) ? T.C1[k1] : 1;
  *k0o=k0; *k1o=k1; *r0o=rem/c1; *r1o=rem%c1;
}
DEV_INLINE void quad_unpack_dev(const Tables& T, int K, u128 rankw, int ks[4], uint64_t rr[4]){
  int base=K*66;
  int s01=search_bounds128(T.Q2hiT,T.Q2loT,base,1,66,rankw);
  if (s01>64) s01=64;
  int s23=K-s01;
  u128 rem = rankw - to128(T.Q2hiT[base+s01],T.Q2loT[base+s01]);
  uint64_t i01, i23;
  if (T.C2hi[s23]==0){
    uint64_t r64;
    u128 q = div128_64_inv((uint64_t)(rem>>64),(uint64_t)rem,T.C2lo[s23],T.C2magicHi[s23],T.C2magicLo[s23],&r64);
    i01=(uint64_t)q; i23=r64;
  } else {
    u128 d=to128(T.C2hi[s23],T.C2lo[s23]);
    i01=(uint64_t)(rem/d); i23=(uint64_t)(rem%d);
  }
  int k0,k1,k2,k3; uint64_t r0,r1,r2,r3;
  pair_unpack_dev(T,s01,i01,&k0,&r0,&k1,&r1);
  pair_unpack_dev(T,s23,i23,&k2,&r2,&k3,&r3);
  ks[0]=k0; ks[1]=k1; ks[2]=k2; ks[3]=k3;
  rr[0]=r0; rr[1]=r1; rr[2]=r2; rr[3]=r3;
}
DEV_INLINE void group_unpack_dev(const Tables& T, uint64_t hi, uint64_t lo, int ks[8], uint64_t rr[8]){
  u128 rank = to128(hi,lo);
  int K=search_bounds128(T.cum8hi,T.cum8lo,0,1,130,rank);
  if (K>128) K=128;
  u128 rem = rank - to128(T.cum8hi[K],T.cum8lo[K]);
  int base=K*66;
  int KL=search_bounds128(T.Q4hiT,T.Q4loT,base,1,66,rem);
  if (KL>64) KL=64;
  int KR=K-KL;
  u128 rem2 = rem - to128(T.Q4hiT[base+KL],T.Q4loT[base+KL]);
  u128 qL, rR;
  if (!T.C4use128[KR]){
    uint64_t r64;
    qL = div128_64_inv((uint64_t)(rem2>>64),(uint64_t)rem2,T.C4lo[KR],T.C4magicHi[KR],T.C4magicLo[KR],&r64);
    rR = (u128)r64;
  } else {
    u128 d=to128(T.C4hi[KR],T.C4lo[KR]);
    qL = rem2/d; rR = rem2%d;
  }
  int ksL[4], ksR[4]; uint64_t rL[4], rRr[4];
  quad_unpack_dev(T,KL,qL,ksL,rL);
  quad_unpack_dev(T,KR,rR,ksR,rRr);
  for(int i=0;i<4;i++){ ks[i]=ksL[i]; ks[i+4]=ksR[i]; rr[i]=rL[i]; rr[i+4]=rRr[i]; }
}
DEV_INLINE uint64_t multinomial_small(const int32_t* cnt, int V){
  static const uint64_t FACT[9]={1,1,2,6,24,120,720,5040,40320};
  int tot=0; for(int j=0;j<V;j++) tot+=cnt[j];
  uint64_t out=FACT[tot];
  for(int j=0;j<V;j++) out/=FACT[cnt[j]];
  return out;
}
DEV_INLINE void code_unrank_dev(const Tables& T, int k, uint64_t rank_w, int32_t out8[8]){
  const uint32_t* cum = T.cum_all + T.cum_start[k];
  int nent = T.cum_start[k+1]-T.cum_start[k];
  int li=0; int l=0, r=nent-1;
  while(l<=r){ int mid=(l+r)>>1; if ((uint64_t)cum[mid]<=rank_w){ li=mid; l=mid+1; } else r=mid-1; }
  uint64_t rem = rank_w - cum[li];
  int lrow = T.leader_start[k] + li;
  const int8_t* leader = T.leaders + lrow*8;
  int32_t vals[8]; int32_t cnt0[8]; int V=0;
  for(int j=0;j<8;j++){
    int32_t v=leader[j]; bool seen=false;
    for(int t=0;t<V;t++) if(vals[t]==v){ cnt0[t]++; seen=true; break; }
    if(!seen){ vals[V]=v; cnt0[V]=1; V++; }
  }
  for(int t=V;t<8;t++){ vals[t]=127; cnt0[t]=0; }
  for(int a=1;a<8;a++){ int32_t vv=vals[a]; int32_t cc=cnt0[a]; int b=a-1; while(b>=0 && vals[b]>vv){ vals[b+1]=vals[b]; cnt0[b+1]=cnt0[b]; b--; } vals[b+1]=vv; cnt0[b+1]=cc; }
  bool all_even=true; int nz=0;
  for(int j=0;j<8;j++){ if(leader[j]&1) all_even=false; if(leader[j]>0) nz++; }
  uint64_t sc = all_even ? (1ULL<<nz) : 128ULL;
  uint64_t perm = rem / sc;
  uint64_t srank = rem % sc;
  int32_t cnt[8]; for(int t=0;t<8;t++) cnt[t]=(t<V?cnt0[t]:0);
  int32_t absvals[8];
  uint64_t rr_ = perm;
  for(int pos=0;pos<8;pos++){
    bool done=false;
    for(int vi=0;vi<8;vi++){
      if(done) break;
      if(cnt[vi]<=0) continue;
      int32_t c2[8]; for(int t=0;t<8;t++) c2[t]=(t<V?cnt[t]:0); c2[vi]--;
      uint64_t block = multinomial_small(c2,8);
      if (rr_ < block){ absvals[pos]=vals[vi]; cnt[vi]--; done=true; }
      else rr_ -= block;
    }
  }
  if (all_even){
    int total_after[8]; int acc=0;
    for(int j=7;j>=0;j--){ if(absvals[j]>0) acc++; total_after[j]=acc; }
    for(int j=0;j<8;j++){
      if(absvals[j]==0){ out8[j]=0; continue; }
      int e=total_after[j]-1;
      int neg = (int)((srank>>e)&1ULL);
      out8[j] = neg ? -absvals[j] : absvals[j];
    }
  } else {
    int oi = T.odd_idx[lrow];
    uint8_t mask = T.odd_valid[oi*128 + srank];
    for(int j=0;j<8;j++){
      int neg=(mask>>j)&1;
      out8[j] = neg ? -absvals[j] : absvals[j];
    }
  }
}

DEV_INLINE void abs_fetch(const Tables& T, int k, uint64_t rank_w, int32_t out8[8]){
  // blocks: b=0 half (patterns=128), b=1..9 -> nnz=8..0 (patterns=1<<nnz); eoff tracks magnitude-entry offset
  uint64_t r = rank_w;
  const int32_t* blk = T.abs_blk + k*10;
  const uint32_t* lut = T.abs_lut + T.abs_off[k];
  int eoff = 0;
  for(int b=0;b<10;b++){
    int32_t blk_sz = blk[b];
    if ((int64_t)r < blk_sz){
      if (b==0){
        uint32_t up = lut[eoff + (r>>7)];
        uint64_t srank = r & 127;
        int usum = 0;
        for(int t=0;t<8;t++) usum += (int)((up>>(4*t))&0xFu);
        int par = (usum>>1)&1;
        int sp = __popc((unsigned)srank) & 1;
        int s7 = par ^ sp;
        for(int j=0;j<8;j++){
          int32_t u = (int32_t)((up>>(4*j))&0xFu);
          int sg = (j<7) ? (int)((srank>>j)&1ULL) : s7;
          out8[j] = sg ? -u : u;
        }
        return;
      } else {
        int nnz = 9-b;
        uint32_t pats = 1u<<nnz;
        uint32_t up = lut[eoff + r/pats];
        uint64_t smask = r % pats;
        int bi=0;
        for(int j=0;j<8;j++){
          int32_t u = (int32_t)((up>>(4*j))&0xFu);
          if(u==0){ out8[j]=0; continue; }
          int sg = (int)((smask>>bi)&1ULL); bi++;
          out8[j] = sg ? -u : u;
        }
        return;
      }
    }
    r -= blk_sz;
    eoff += (b==0) ? (blk_sz>>7) : (blk_sz >> (9-b));
  }
  for(int j=0;j<8;j++) out8[j]=0; // unreachable for k<=9 valid ranks
}
DEV_INLINE void lut_fetch(const Tables& T, int k, uint64_t rank_w, int32_t out8[8]){
  uint64_t packed = T.lut[T.lut_off[k] + rank_w];
  for(int j=0;j<8;j++) out8[j]=(int32_t)((int8_t)((packed>>(8*j))&0xFF));
}
template<int MODE, int PATH, int LAYOUT>
__global__ void __launch_bounds__(128) gemv_kernel(const uint64_t* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, float* __restrict__ yrot,
                            int M, int N, int splitk, Tables T, const uint32_t* __restrict__ abs_ldg){
  extern __shared__ uint32_t s_lut[];
  int wave = threadIdx.x>>5;
  int lane = threadIdx.x&31;
  int ngroups = N>>6;
  if (PATH==2){
    int lut_n = T.abs_off[10];
    for(int i=threadIdx.x;i<lut_n;i+=blockDim.x) s_lut[i]=abs_ldg[i];
    __syncthreads();
  }
  if (LAYOUT==1){
    int row = (blockIdx.x*4 + wave)*32 + lane;
    if (row>=M) return;
    float acc=0.f;
    const uint4* prow4 = (const uint4*)packed;
    for(int g=0; g<ngroups; g++){
      uint4 v4 = prow4[g*M + row];
      uint64_t hi=((uint64_t)v4.y<<32)|v4.x, lo=((uint64_t)v4.w<<32)|v4.z;
      if (MODE==0){ acc += (float)((hi&1)+(lo&1)); continue; }
      int ks[8]; uint64_t rr[8];
      group_unpack_dev(T,hi,lo,ks,rr);
      if (MODE==1){
        #pragma unroll
        for(int c=0;c<8;c++) acc += (float)ks[c]*xrot[g*64+c*8];
        continue;
      }
      #pragma unroll
      for(int c=0;c<8;c++){
        int32_t co[8];
        if (PATH==1 && ks[c]<=9) abs_fetch(T,ks[c],rr[c],co);
        else if (PATH==2 && ks[c]<=9){ Tables T2=T; T2.abs_lut=s_lut; abs_fetch(T2,ks[c],rr[c],co); }
        else if (PATH==3){ if (ks[c]<=9) abs_fetch(T,ks[c],rr[c],co); else { for(int j=0;j<8;j++) co[j]=0; } }
        else code_unrank_dev(T,ks[c],rr[c],co);
        #pragma unroll
        for(int j=0;j<8;j++) acc += (float)co[j]*0.5f*xrot[g*64+c*8+j];
      }
    }
    yrot[row]=su[row]*acc;
    return;
  }
  int wgid = blockIdx.x*4 + wave;
  int row = wgid / splitk;
  int part = wgid % splitk;
  if (row>=M) return;
  int chunk = (ngroups + splitk - 1)/splitk;
  int g0 = part*chunk;
  int g1 = min(ngroups, g0+chunk);
  float acc=0.f;
  const uint64_t* prow = packed + (size_t)row*ngroups*2;
  for(int g=g0+lane; g<g1; g+=32){
    uint64_t hi = prow[g*2], lo = prow[g*2+1];
    if (MODE==0){ acc += (float)((hi&1)+(lo&1)); continue; }
    int ks[8]; uint64_t rr[8];
    group_unpack_dev(T,hi,lo,ks,rr);
    if (MODE==1){
      #pragma unroll
      for(int c=0;c<8;c++) acc += (float)ks[c]*xrot[g*64+c*8];
      continue;
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      int32_t co[8];
      if (PATH==1 && ks[c]<=9) abs_fetch(T,ks[c],rr[c],co);
      else if (PATH==2 && ks[c]<=9){ Tables T2=T; T2.abs_lut=s_lut; abs_fetch(T2,ks[c],rr[c],co); }
      else code_unrank_dev(T,ks[c],rr[c],co);
      #pragma unroll
      for(int j=0;j<8;j++) acc += (float)co[j]*0.5f*xrot[g*64+c*8+j];
    }
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1) acc += __shfl_xor(acc,off);
  if (lane==0){
    if (splitk==1) yrot[row]=su[row]*acc;
    else yrot[row*splitk+part]=acc;
  }
}
__global__ void reduce_kernel(const float* __restrict__ partials, const float* __restrict__ su, float* __restrict__ yrot, int M, int splitk){
  int row=blockIdx.x*blockDim.x+threadIdx.x;
  if (row>=M) return;
  float s=0.f;
  for(int k=0;k<splitk;k++) s+=partials[row*splitk+k];
  yrot[row]=su[row]*s;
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
void launch_gemv(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor yrot, int64_t mode, int64_t path, int64_t layout, int64_t splitk, std::vector<torch::Tensor> tabs){
  Tables T;
  T.C1=tabs[0].data_ptr<uint64_t>(); T.C2hi=tabs[1].data_ptr<uint64_t>(); T.C2lo=tabs[2].data_ptr<uint64_t>();
  T.C4hi=tabs[3].data_ptr<uint64_t>(); T.C4lo=tabs[4].data_ptr<uint64_t>();
  T.cum8hi=tabs[5].data_ptr<uint64_t>(); T.cum8lo=tabs[6].data_ptr<uint64_t>();
  T.PB=tabs[7].data_ptr<uint64_t>();
  T.Q2hiT=tabs[8].data_ptr<uint64_t>(); T.Q2loT=tabs[9].data_ptr<uint64_t>();
  T.Q4hiT=tabs[10].data_ptr<uint64_t>(); T.Q4loT=tabs[11].data_ptr<uint64_t>();
  T.cum_all=tabs[12].data_ptr<uint32_t>(); T.cum_start=tabs[13].data_ptr<int32_t>();
  T.leader_start=tabs[14].data_ptr<int32_t>(); T.leaders=tabs[15].data_ptr<int8_t>();
  T.odd_idx=tabs[16].data_ptr<int32_t>(); T.odd_valid=tabs[17].data_ptr<uint8_t>();
  T.lut=tabs[18].data_ptr<uint64_t>(); T.lut_off=tabs[19].data_ptr<int32_t>();
  T.C1magicHi=tabs[20].data_ptr<uint64_t>(); T.C1magicLo=tabs[21].data_ptr<uint64_t>(); T.C1shift=tabs[22].data_ptr<uint8_t>();
  T.C2magicHi=tabs[23].data_ptr<uint64_t>(); T.C2magicLo=tabs[24].data_ptr<uint64_t>(); T.C2shift=tabs[25].data_ptr<uint8_t>();
  T.C4magicHi=tabs[26].data_ptr<uint64_t>(); T.C4magicLo=tabs[27].data_ptr<uint64_t>(); T.C4shift=tabs[28].data_ptr<uint8_t>(); T.C4use128=tabs[29].data_ptr<uint8_t>();
  T.C1divM=tabs[30].data_ptr<uint64_t>(); T.C1divS=tabs[31].data_ptr<uint8_t>();
  T.abs_lut=tabs[32].data_ptr<uint32_t>(); T.abs_off=tabs[33].data_ptr<int32_t>(); T.abs_blk=tabs[34].data_ptr<int32_t>();
  int M=su.numel(); int N=xrot.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = (path==2) ? (size_t)T.abs_off[10]*sizeof(uint32_t) : 0;
  if (layout==1){
    int blocks=(M+31)/32/4;
    if (mode==0&&path==0) gemv_kernel<0,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, 1, T, T.abs_lut);
    else if (mode==1&&path==0) gemv_kernel<1,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, 1, T, T.abs_lut);
    else if (mode==2&&path==0) gemv_kernel<2,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, 1, T, T.abs_lut);
    else if (mode==2&&path==1) gemv_kernel<2,1,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, 1, T, T.abs_lut);
    else if (mode==2&&path==2){ hipFuncSetAttribute((const void*)gemv_kernel<2,2,1>, hipFuncAttributeMaxDynamicSharedMemorySize, (int)smem); gemv_kernel<2,2,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, 1, T, T.abs_lut); }
    else if (mode==2&&path==3) gemv_kernel<2,3,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, 1, T, T.abs_lut);
    return;
  }
  int waves_total = M*(int)splitk;
  int blocks = (waves_total+3)/4;
  if (mode==0&&path==0) gemv_kernel<0,0,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, (int)splitk, T, T.abs_lut);
  else if (mode==1&&path==0) gemv_kernel<1,0,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, (int)splitk, T, T.abs_lut);
  else if (mode==2&&path==0) gemv_kernel<2,0,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, (int)splitk, T, T.abs_lut);
  else if (mode==2&&path==1) gemv_kernel<2,1,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, (int)splitk, T, T.abs_lut);
  else if (mode==2&&path==2){ hipFuncSetAttribute((const void*)gemv_kernel<2,2,0>, hipFuncAttributeMaxDynamicSharedMemorySize, (int)smem); gemv_kernel<2,2,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, (int)splitk, T, T.abs_lut); }
  else if (mode==2&&path==3) gemv_kernel<2,3,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, (int)splitk, T, T.abs_lut);
  (void)0; // split-K reduction launched separately via launch_reduce (partials live in yrot buffer when splitk>1)
}
void launch_reduce(torch::Tensor partials, torch::Tensor su, torch::Tensor yrot, int64_t splitk){
  int M=su.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  reduce_kernel<<<(M+255)/256,256,0,stream>>>(partials.data_ptr<float>(), su.data_ptr<float>(), yrot.data_ptr<float>(), M, (int)splitk);
}
void launch_wht_pre(torch::Tensor x, torch::Tensor din, torch::Tensor sv, torch::Tensor out){
  int N=x.numel();
  wht_pre_kernel<<<N/4096,256,0,0>>>(x.data_ptr<float>(),din.data_ptr<float>(),sv.data_ptr<float>(),out.data_ptr<float>());
}
void launch_wht_post(torch::Tensor yrot, torch::Tensor dout, torch::Tensor out){
  int M=yrot.numel();
  wht_post_kernel<<<(M+127)/128,128,0,0>>>(yrot.data_ptr<float>(),dout.data_ptr<float>(),out.data_ptr<float>(),M);
}
__global__ void unpack_test_kernel(const uint64_t* __restrict__ hi, const uint64_t* __restrict__ lo, int32_t* __restrict__ outks, uint64_t* __restrict__ outrr, int n, Tables T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int ks[8]; uint64_t rr[8];
  group_unpack_dev(T,hi[i],lo[i],ks,rr);
  for(int c=0;c<8;c++){ outks[i*8+c]=ks[c]; outrr[i*8+c]=rr[c]; }
}
void launch_unpack_test(torch::Tensor hi, torch::Tensor lo, torch::Tensor outks, torch::Tensor outrr, std::vector<torch::Tensor> tabs){
  Tables T;
  T.C1=tabs[0].data_ptr<uint64_t>(); T.C2hi=tabs[1].data_ptr<uint64_t>(); T.C2lo=tabs[2].data_ptr<uint64_t>();
  T.C4hi=tabs[3].data_ptr<uint64_t>(); T.C4lo=tabs[4].data_ptr<uint64_t>();
  T.cum8hi=tabs[5].data_ptr<uint64_t>(); T.cum8lo=tabs[6].data_ptr<uint64_t>();
  T.PB=tabs[7].data_ptr<uint64_t>();
  T.Q2hiT=tabs[8].data_ptr<uint64_t>(); T.Q2loT=tabs[9].data_ptr<uint64_t>();
  T.Q4hiT=tabs[10].data_ptr<uint64_t>(); T.Q4loT=tabs[11].data_ptr<uint64_t>();
  T.cum_all=tabs[12].data_ptr<uint32_t>(); T.cum_start=tabs[13].data_ptr<int32_t>();
  T.leader_start=tabs[14].data_ptr<int32_t>(); T.leaders=tabs[15].data_ptr<int8_t>();
  T.odd_idx=tabs[16].data_ptr<int32_t>(); T.odd_valid=tabs[17].data_ptr<uint8_t>();
  T.lut=tabs[18].data_ptr<uint64_t>(); T.lut_off=tabs[19].data_ptr<int32_t>();
  T.C1magicHi=tabs[20].data_ptr<uint64_t>(); T.C1magicLo=tabs[21].data_ptr<uint64_t>(); T.C1shift=tabs[22].data_ptr<uint8_t>();
  T.C1divM=tabs[30].data_ptr<uint64_t>(); T.C1divS=tabs[31].data_ptr<uint8_t>();
  T.C2magicHi=tabs[23].data_ptr<uint64_t>(); T.C2magicLo=tabs[24].data_ptr<uint64_t>(); T.C2shift=tabs[25].data_ptr<uint8_t>();
  T.C4magicHi=tabs[26].data_ptr<uint64_t>(); T.C4magicLo=tabs[27].data_ptr<uint64_t>(); T.C4shift=tabs[28].data_ptr<uint8_t>(); T.C4use128=tabs[29].data_ptr<uint8_t>();
  T.C1divM=tabs[30].data_ptr<uint64_t>(); T.C1divS=tabs[31].data_ptr<uint8_t>();
  int n=hi.numel();
  unpack_test_kernel<<<(n+255)/256,256,0,0>>>((const uint64_t*)hi.data_ptr(),(const uint64_t*)lo.data_ptr(),outks.data_ptr<int32_t>(),outrr.data_ptr<uint64_t>(),n,T);
}


__global__ void div_test_kernel(const uint64_t* __restrict__ nh, const uint64_t* __restrict__ nl, const uint64_t* __restrict__ d, const uint64_t* __restrict__ ih, const uint64_t* __restrict__ il, uint64_t* __restrict__ qh, uint64_t* __restrict__ ql, uint64_t* __restrict__ rr, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  uint64_t r=0;
  u128 q = div128_64_inv(nh[i],nl[i],d[i],ih[i],il[i],&r);
  qh[i]=(uint64_t)(q>>64); ql[i]=(uint64_t)q; rr[i]=r;
}
void launch_div_test(torch::Tensor nh, torch::Tensor nl, torch::Tensor d, torch::Tensor ih, torch::Tensor il, torch::Tensor qh, torch::Tensor ql, torch::Tensor rr){
  int n=nh.numel();
  div_test_kernel<<<(n+255)/256,256,0,0>>>((const uint64_t*)nh.data_ptr(),(const uint64_t*)nl.data_ptr(),(const uint64_t*)d.data_ptr(),(const uint64_t*)ih.data_ptr(),(const uint64_t*)il.data_ptr(),qh.data_ptr<uint64_t>(),ql.data_ptr<uint64_t>(),rr.data_ptr<uint64_t>(),n);
}




__global__ void abs_test_kernel(const int32_t* __restrict__ kk, const uint64_t* __restrict__ rr, int32_t* __restrict__ out, int n, Tables T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int32_t co[8];
  abs_fetch(T,kk[i],rr[i],co);
  for(int j=0;j<8;j++) out[i*8+j]=co[j];
}
void launch_abs_test(torch::Tensor kk, torch::Tensor rr, torch::Tensor out, std::vector<torch::Tensor> tabs){
  Tables T;
  T.C1=tabs[0].data_ptr<uint64_t>(); T.C2hi=tabs[1].data_ptr<uint64_t>(); T.C2lo=tabs[2].data_ptr<uint64_t>();
  T.C4hi=tabs[3].data_ptr<uint64_t>(); T.C4lo=tabs[4].data_ptr<uint64_t>();
  T.cum8hi=tabs[5].data_ptr<uint64_t>(); T.cum8lo=tabs[6].data_ptr<uint64_t>();
  T.PB=tabs[7].data_ptr<uint64_t>();
  T.Q2hiT=tabs[8].data_ptr<uint64_t>(); T.Q2loT=tabs[9].data_ptr<uint64_t>();
  T.Q4hiT=tabs[10].data_ptr<uint64_t>(); T.Q4loT=tabs[11].data_ptr<uint64_t>();
  T.cum_all=tabs[12].data_ptr<uint32_t>(); T.cum_start=tabs[13].data_ptr<int32_t>();
  T.leader_start=tabs[14].data_ptr<int32_t>(); T.leaders=tabs[15].data_ptr<int8_t>();
  T.odd_idx=tabs[16].data_ptr<int32_t>(); T.odd_valid=tabs[17].data_ptr<uint8_t>();
  T.lut=tabs[18].data_ptr<uint64_t>(); T.lut_off=tabs[19].data_ptr<int32_t>();
  T.C1magicHi=tabs[20].data_ptr<uint64_t>(); T.C1magicLo=tabs[21].data_ptr<uint64_t>(); T.C1shift=tabs[22].data_ptr<uint8_t>();
  T.C2magicHi=tabs[23].data_ptr<uint64_t>(); T.C2magicLo=tabs[24].data_ptr<uint64_t>(); T.C2shift=tabs[25].data_ptr<uint8_t>();
  T.C4magicHi=tabs[26].data_ptr<uint64_t>(); T.C4magicLo=tabs[27].data_ptr<uint64_t>(); T.C4shift=tabs[28].data_ptr<uint8_t>(); T.C4use128=tabs[29].data_ptr<uint8_t>();
  T.C1divM=tabs[30].data_ptr<uint64_t>(); T.C1divS=tabs[31].data_ptr<uint8_t>();
  T.abs_lut=tabs[32].data_ptr<uint32_t>(); T.abs_off=tabs[33].data_ptr<int32_t>(); T.abs_blk=tabs[34].data_ptr<int32_t>();
  int n=kk.numel();
  abs_test_kernel<<<(n+255)/256,256,0,0>>>(kk.data_ptr<int32_t>(),rr.data_ptr<uint64_t>(),out.data_ptr<int32_t>(),n,T);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_gemv",&launch_gemv);
  m.def("launch_wht_pre",&launch_wht_pre);
  m.def("launch_reduce",&launch_reduce);
  m.def("launch_wht_post",&launch_wht_post);
  m.def("launch_unpack_test",&launch_unpack_test);
  m.def("launch_div_test",&launch_div_test);
  m.def("launch_abs_test",&launch_abs_test);
}
