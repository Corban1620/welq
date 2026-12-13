// exp99: Phase2C gfx1201 kernels. v2 tree (copied from exp98, Step0 baseline) +
// tree-v3 (branchless searches, LDS cum8, zero-division magic) + D sparse-split
// main/sparse kernels + Sphere4 K5 timing reference + isolation variants.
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
  // v3 extras
  const uint64_t* pairM; const uint8_t* pairS;
  const uint64_t* Q4hiP; const uint64_t* Q4loP;
  const uint64_t* Q2hiP; const uint64_t* Q2loP;
  const uint64_t* PBpad;
  const uint64_t* Mdhi; const uint8_t* sdhi;
  const uint64_t* i128hi; const uint64_t* i128lo;
  const uint64_t* cum4p; const uint64_t* Q24p; const uint64_t* PB5p;
  const uint64_t* C1t; const uint64_t* C2t; const uint64_t* pairM5; const uint8_t* pairS5;
};
// ---------------- v2 reference code (exp98 verbatim semantics, layout0 only) ----------------
DEV_INLINE u128 div128_64_magic(uint64_t nh, uint64_t nl, uint64_t mh, uint64_t ml, int shift){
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
DEV_INLINE u128 div128_64_inv_v2(uint64_t nh, uint64_t nl, uint64_t d, uint64_t ih, uint64_t il, uint64_t* rout){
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
DEV_INLINE void pair_unpack_v2(const Tables& T, int s, uint64_t idx, int* k0o, uint64_t* r0o, int* k1o, uint64_t* r1o){
  int lo=0, hi=33, ans=0;
  while(lo<=hi){ int mid=(lo+hi)>>1; if (T.PB[mid*65+s]<=idx){ ans=mid; lo=mid+1; } else hi=mid-1; }
  int k0=ans; int k1=s-k0;
  uint64_t rem = idx - T.PB[k0*65+s];
  uint64_t c1 = (k1>=0 && k1<33) ? T.C1[k1] : 1;
  *k0o=k0; *k1o=k1; *r0o=rem/c1; *r1o=rem%c1;
}
DEV_INLINE void quad_unpack_v2(const Tables& T, int K, u128 rankw, int ks[4], uint64_t rr[4]){
  int base=K*66;
  int s01=search_bounds128(T.Q2hiT,T.Q2loT,base,1,66,rankw);
  if (s01>64) s01=64;
  int s23=K-s01;
  u128 rem = rankw - to128(T.Q2hiT[base+s01],T.Q2loT[base+s01]);
  uint64_t i01, i23;
  if (T.C2hi[s23]==0){
    uint64_t r64;
    u128 q = div128_64_inv_v2((uint64_t)(rem>>64),(uint64_t)rem,T.C2lo[s23],T.C2magicHi[s23],T.C2magicLo[s23],&r64);
    i01=(uint64_t)q; i23=r64;
  } else {
    u128 d=to128(T.C2hi[s23],T.C2lo[s23]);
    i01=(uint64_t)(rem/d); i23=(uint64_t)(rem%d);
  }
  int k0,k1,k2,k3; uint64_t r0,r1,r2,r3;
  pair_unpack_v2(T,s01,i01,&k0,&r0,&k1,&r1);
  pair_unpack_v2(T,s23,i23,&k2,&r2,&k3,&r3);
  ks[0]=k0; ks[1]=k1; ks[2]=k2; ks[3]=k3;
  rr[0]=r0; rr[1]=r1; rr[2]=r2; rr[3]=r3;
}
DEV_INLINE void group_unpack_v2(const Tables& T, uint64_t hi, uint64_t lo, int ks[8], uint64_t rr[8]){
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
    qL = div128_64_inv_v2((uint64_t)(rem2>>64),(uint64_t)rem2,T.C4lo[KR],T.C4magicHi[KR],T.C4magicLo[KR],&r64);
    rR = (u128)r64;
  } else {
    u128 d=to128(T.C4hi[KR],T.C4lo[KR]);
    qL = rem2/d; rR = rem2%d;
  }
  int ksL[4], ksR[4]; uint64_t rL[4], rRr[4];
  quad_unpack_v2(T,KL,qL,ksL,rL);
  quad_unpack_v2(T,KR,rR,ksR,rRr);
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
DEV_INLINE void abs_fetch_v2(const Tables& T, int k, uint64_t rank_w, int32_t out8[8]){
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
  for(int j=0;j<8;j++) out8[j]=0;
}
// v2 layout0 kernel (Step0 baseline). PATH: 0=leader,1=abs global,4=abs+clamp(no tail code)
template<int MODE, int PATH>
__global__ void __launch_bounds__(128) gemv_v2_kernel(const uint64_t* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, float* __restrict__ yrot,
                            int M, int N, Tables T){
  int wave = threadIdx.x>>5;
  int lane = threadIdx.x&31;
  int ngroups = N>>6;
  int row = blockIdx.x*4 + wave;
  if (row>=M) return;
  float acc=0.f;
  const uint64_t* prow = packed + (size_t)row*ngroups*2;
  for(int g=lane; g<ngroups; g+=32){
    uint64_t hi = prow[g*2], lo = prow[g*2+1];
    if (MODE==0){ acc += (float)((hi&1)+(lo&1)); continue; }
    int ks[8]; uint64_t rr[8];
    group_unpack_v2(T,hi,lo,ks,rr);
    if (MODE==1){
      #pragma unroll
      for(int c=0;c<8;c++) acc += (float)ks[c]*xrot[g*64+c*8];
      continue;
    }
    #pragma unroll
    for(int c=0;c<8;c++){
      int32_t co[8];
      if (PATH==1){ if (ks[c]<=9) abs_fetch_v2(T,ks[c],rr[c],co); else code_unrank_dev(T,ks[c],rr[c],co); }
      else if (PATH==4){ if (ks[c]<=9) abs_fetch_v2(T,ks[c],rr[c],co); else { for(int j=0;j<8;j++) co[j]=0; } }
      else code_unrank_dev(T,ks[c],rr[c],co);
      #pragma unroll
      for(int j=0;j<8;j++) acc += (float)co[j]*0.5f*xrot[g*64+c*8+j];
    }
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1) acc += __shfl_xor(acc,off);
  if (lane==0) yrot[row]=su[row]*acc;
}
// C1_lut_only: load + dummy (k,rank) from bits + abs_fetch + FMA. NO tree, NO tail.
__global__ void __launch_bounds__(128) lut_only_kernel(const uint64_t* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, float* __restrict__ yrot,
                            int M, int N, Tables T){
  int wave = threadIdx.x>>5;
  int lane = threadIdx.x&31;
  int ngroups = N>>6;
  int row = blockIdx.x*4 + wave;
  if (row>=M) return;
  float acc=0.f;
  const uint64_t* prow = packed + (size_t)row*ngroups*2;
  for(int g=lane; g<ngroups; g+=32){
    uint64_t hi = prow[g*2], lo = prow[g*2+1];
    #pragma unroll
    for(int c=0;c<8;c++){
      int kd = (int)(((lo>>(4*c))>>4)&7ULL);        // 0..7 dummy
      uint64_t rd = ((hi>> (4*c)) ^ (lo<<(c&7))) & 0x3FFFULL; // dummy rank (timing only)
      int32_t co[8];
      abs_fetch_v2(T,kd,rd,co);
      #pragma unroll
      for(int j=0;j<8;j++) acc += (float)co[j]*0.5f*xrot[g*64+c*8+j];
    }
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1) acc += __shfl_xor(acc,off);
  if (lane==0) yrot[row]=su[row]*acc;
}
// ---------------- v3 zero-division helpers ----------------
// branchless correction round: q,prod maintained; rem,d u128
DEV_INLINE void corr128_step(u128 rem, u128 d, u128* qp, u128* prodp){
  u128 q=*qp, prod=*prodp;
  uint64_t over = (prod>rem)?1:0;
  q -= (u128)over; prod -= (u128)over*d;
  u128 r = rem-prod;
  uint64_t under = (r>=d)?1:0;
  q += (u128)under; prod += (u128)under*d;
  *qp=q; *prodp=prod;
}
// 128/64 magic division, branchless (d<=2^64-1 incl 1), 2 correction rounds.
DEV_INLINE void div128_64_bl(uint64_t nh, uint64_t nl, uint64_t d, uint64_t ih, uint64_t il, uint64_t* qh, uint64_t* ql, uint64_t* rout){
  u128 rem = to128(nh,nl);
  u128 q = div128_64_magic(nh,nl,ih,il,0);
  u128 prod = q*(u128)d;
  corr128_step(rem,(u128)d,&q,&prod);
  corr128_step(rem,(u128)d,&q,&prod);
  *qh=(uint64_t)(q>>64); *ql=(uint64_t)q; *rout=(uint64_t)(rem-prod);
}
DEV_INLINE void div64m(uint64_t rem, uint64_t d, uint64_t M, int shift, uint64_t* qo, uint64_t* rout){
  uint64_t q = __umul64hi(rem,M) >> (unsigned)shift;
  u128 prod = (u128)q*(u128)d;
  u128 rem128 = (u128)rem; u128 dd=(u128)d; u128 qq=(u128)q;
  corr128_step(rem128,dd,&qq,&prod);
  corr128_step(rem128,dd,&qq,&prod);
  corr128_step(rem128,dd,&qq,&prod);
  *qo=(uint64_t)qq; *rout=(uint64_t)(rem128-prod);
}
// generic 128/128 division via 128-bit reciprocal: q_est = (rem*inv)>>192, inv=ceil(2^192/d), d>=2^64.
// (rem*inv)>>192 limb form: __umul64hi(rh,ih) + carry128, carry128 = ((rh*il + rl*ih)>>128) in {0,1}.
// q_est within +-2 of q_true (GM), fixed by correction rounds. Requires q_est*d < 2^128
// (holds for codec rem2 ranges; see README range note).
DEV_INLINE void div128_gen(uint64_t rh, uint64_t rl, uint64_t dh, uint64_t dl, uint64_t ih, uint64_t il, uint64_t* qh, uint64_t* ql, uint64_t* roh, uint64_t* rol){
  u128 rem = to128(rh,rl);
  u128 d = to128(dh,dl);
  uint64_t b1lo = rh*il, b2lo = rl*ih;
  u128 bhi = (u128)__umul64hi(rh,il) + (u128)__umul64hi(rl,ih) + (u128)(((b1lo+b2lo)<b1lo)?1:0);
  uint64_t qest = __umul64hi(rh,ih) + (uint64_t)(bhi>>64);
  u128 q = (u128)qest;
  u128 prod = q*d;
  corr128_step(rem,d,&q,&prod);
  corr128_step(rem,d,&q,&prod);
  corr128_step(rem,d,&q,&prod);
  u128 r = rem-prod;
  *qh=(uint64_t)(q>>64); *ql=(uint64_t)q; *roh=(uint64_t)(r>>64); *rol=(uint64_t)r;
}
// branchless binary search over padded row (size power of two), largest i with row[i]<=val; row[0]<=val<=row[last]
DEV_INLINE int bs64_pad(const uint64_t* row, int first_step, uint64_t val){
  int idx=0;
  for(int st=first_step; st>=1; st>>=1){
    int cand=idx+st;
    if (row[cand]<=val) idx=cand;
  }
  return idx;
}
DEV_INLINE int bs128_pad(const uint64_t* rh, const uint64_t* rl, int K, int first_step, uint64_t vh, uint64_t vl){
  const uint64_t* hrow = rh + K*128;
  const uint64_t* lrow = rl + K*128;
  int idx=0;
  for(int st=first_step; st>=1; st>>=1){
    int cand=idx+st;
    uint64_t bh=hrow[cand], bl=lrow[cand];
    if (bh<vh || (bh==vh && bl<=vl)) idx=cand;
  }
  return idx;
}
// cum8 search over LDS arrays (129 entries, indices 0..128) via safe-index branchless steps.
DEV_INLINE int bs_cum8(const uint64_t* ch, const uint64_t* cl, uint64_t vh, uint64_t vl){
  int idx=0;
  #pragma unroll
  for(int it=0;it<8;it++){
    int st=128>>it;
    int cand=idx+st;
    int ci = cand<=128 ? cand : 128;
    uint64_t bh=ch[ci], bl=cl[ci];
    bool take = (cand<=128) && (bh<vh || (bh==vh && bl<=vl));
    idx = take ? cand : idx;
  }
  return idx;
}
// ---------------- tree-v3 unpack ----------------
// s_cum8hi/lo: LDS (or global) cum8 arrays, 129 entries. Q/PB padded global. pairM/pairS/C1 global or LDS.
DEV_INLINE void pair_unpack3(const uint64_t* PBpad, const uint64_t* pairM, const uint8_t* pairS, const uint64_t* C1v, int s, uint64_t idx, int* k0o, uint64_t* r0o, int* k1o, uint64_t* r1o){
  const uint64_t* prow = PBpad + s*64;
  int k0 = bs64_pad(prow,32,idx);
  uint64_t rem = idx - prow[k0];
  int k1 = s-k0;
  uint64_t q,r;
  div64m(rem, C1v[k1], pairM[k1], (int)pairS[k1], &q, &r);
  *k0o=k0; *r0o=q; *k1o=k1; *r1o=r;
}
DEV_INLINE void quad_unpack3(const Tables& T, const uint64_t* s_pairM, const uint8_t* s_pairS, const uint64_t* s_C1v, int K, u128 rankw, int ks[4], uint64_t rr[4]){
  uint64_t vh=(uint64_t)(rankw>>64), vl=(uint64_t)rankw;
  int s01=bs128_pad(T.Q2hiP,T.Q2loP,K,64,vh,vl);
  int s23=K-s01;
  u128 bound = to128(T.Q2hiP[K*128+s01], T.Q2loP[K*128+s01]);
  u128 rem = rankw - bound;
  uint64_t qh,ql,r64;
  div128_64_bl((uint64_t)(rem>>64),(uint64_t)rem,T.C2lo[s23],T.C2magicHi[s23],T.C2magicLo[s23],&qh,&ql,&r64);
  uint64_t i01=ql, i23=r64;
  int k0,k1,k2,k3; uint64_t r0,r1,r2,r3;
  pair_unpack3(T.PBpad,s_pairM,s_pairS,s_C1v,s01,i01,&k0,&r0,&k1,&r1);
  pair_unpack3(T.PBpad,s_pairM,s_pairS,s_C1v,s23,i23,&k2,&r2,&k3,&r3);
  ks[0]=k0; ks[1]=k1; ks[2]=k2; ks[3]=k3;
  rr[0]=r0; rr[1]=r1; rr[2]=r2; rr[3]=r3;
}
DEV_INLINE void group_unpack3(const Tables& T, const uint64_t* s_cum8hi, const uint64_t* s_cum8lo,
                              const uint64_t* s_pairM, const uint8_t* s_pairS, const uint64_t* s_C1v,
                              uint64_t hi, uint64_t lo, int ks[8], uint64_t rr[8]){
  int K=bs_cum8(s_cum8hi,s_cum8lo,hi,lo);
  u128 rem = to128(hi,lo) - to128(s_cum8hi[K],s_cum8lo[K]);
  uint64_t vh=(uint64_t)(rem>>64), vl=(uint64_t)rem;
  int KL=bs128_pad(T.Q4hiP,T.Q4loP,K,64,vh,vl);
  int KR=K-KL;
  u128 rem2 = rem - to128(T.Q4hiP[K*128+KL], T.Q4loP[K*128+KL]);
  u128 qL, rR;
  if (T.C4hi[KR]==0){
    uint64_t qh,ql,r64;
    div128_64_bl((uint64_t)(rem2>>64),(uint64_t)rem2,T.C4lo[KR],T.C4magicHi[KR],T.C4magicLo[KR],&qh,&ql,&r64);
    qL=to128(qh,ql); rR=(u128)r64;
  } else {
    uint64_t qh,ql,roh,rol;
    div128_gen((uint64_t)(rem2>>64),(uint64_t)rem2,T.C4hi[KR],T.C4lo[KR],T.i128hi[KR],T.i128lo[KR],&qh,&ql,&roh,&rol);
    qL=to128(qh,ql); rR=to128(roh,rol);
  }
  int ksL[4], ksR[4]; uint64_t rL[4], rRr[4];
  quad_unpack3(T,s_pairM,s_pairS,s_C1v,KL,qL,ksL,rL);
  quad_unpack3(T,s_pairM,s_pairS,s_C1v,KR,rR,ksR,rRr);
  for(int i=0;i<4;i++){ ks[i]=ksL[i]; ks[i+4]=ksR[i]; rr[i]=rL[i]; rr[i+4]=rRr[i]; }
}
// ---------------- abs_fetch v3: shifts (no div), branchless sign scatter ----------------
DEV_INLINE void abs_fetch3(const uint32_t* lut, const int32_t* off, const int32_t* blk, int k, uint64_t rank_w, int32_t out8[8]){
  uint64_t r = rank_w;
  const int32_t* blkk = blk + k*10;
  const uint32_t* lutbase = lut + off[k];
  int eoff = 0;
  for(int b=0;b<10;b++){
    int32_t blk_sz = blkk[b];
    if ((int64_t)r < (int64_t)blk_sz){
      if (b==0){
        uint32_t up = lutbase[eoff + (r>>7)];
        uint64_t srank = r & 127;
        int usum = 0;
        #pragma unroll
        for(int t=0;t<8;t++) usum += (int)((up>>(4*t))&0xFu);
        int par = (usum>>1)&1;
        int sp = __popc((unsigned)srank) & 1;
        uint32_t signbits = (uint32_t)(srank & 127) | ((uint32_t)(par ^ sp) << 7);
        #pragma unroll
        for(int j=0;j<8;j++){
          uint32_t nib = (up>>(4*j))&0xFu;
          uint32_t sbit = (signbits>>j)&1u;
          int32_t m = (int32_t)(sbit<<31)>>31; // -1 if neg else 0
          out8[j] = ((int32_t)nib ^ m) - m;
        }
        return;
      } else {
        int nnz = 9-b;
        uint32_t up = lutbase[eoff + (r>>nnz)];
        uint64_t smask = r & (uint64_t)(((uint64_t)1<<nnz)-1);
        #pragma unroll
        for(int j=0;j<8;j++){
          uint32_t nib = (up>>(4*j))&0xFu;
          uint32_t nz = (nib!=0)?1u:0u;
          uint32_t sbit = (uint32_t)(smask&1ULL) & nz;
          smask >>= nz;
          int32_t m = (int32_t)(sbit<<31)>>31;
          out8[j] = ((int32_t)nib ^ m) - m;
        }
        return;
      }
    }
    r -= (uint64_t)blk_sz;
    eoff += (b==0) ? (blk_sz>>7) : (blk_sz >> (9-b));
  }
  #pragma unroll
  for(int j=0;j<8;j++) out8[j]=0;
}
// ---------------- tree-v3 kernel ----------------
// LDS layout: cum8hi[129] cum8lo[129] absoff[11] absblk[110] pairM[33] pairS[33] C1v[33] then optional abs lut
template<int MODE, int TPR, int LDS_LUT, int LAYOUT, int UROLL=8>
__global__ void __launch_bounds__(128) gemv3_kernel(const uint64_t* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xrot, float* __restrict__ yrot,
                            int M, int N, Tables T, int lut_entries){
  extern __shared__ uint64_t s_q[];
  uint64_t* s_cum8hi = s_q;
  uint64_t* s_cum8lo = s_q+129;
  int32_t* s_absoff = (int32_t*)(s_q+258);
  int32_t* s_absblk = s_absoff+11;
  uint64_t* s_pairM = (uint64_t*)(s_absblk+112);
  uint8_t* s_pairS = (uint8_t*)(s_pairM+33);
  uint64_t* s_C1v = (uint64_t*)(((uintptr_t)(s_pairS+33)+7)&~(uintptr_t)7);
  uint32_t* s_abs = (uint32_t*)(s_C1v+33);
  const uint32_t* lut_g = T.abs_lut + T.abs_off[0]; // base 0
  for(int i=threadIdx.x;i<129;i+=blockDim.x){ s_cum8hi[i]=T.cum8hi[i]; s_cum8lo[i]=T.cum8lo[i]; }
  if (threadIdx.x<11) s_absoff[threadIdx.x]=T.abs_off[threadIdx.x];
  if (threadIdx.x<110) s_absblk[threadIdx.x]=T.abs_blk[threadIdx.x];
  if (threadIdx.x<33){ s_pairM[threadIdx.x]=T.pairM[threadIdx.x]; s_pairS[threadIdx.x]=T.pairS[threadIdx.x]; s_C1v[threadIdx.x]=T.C1[threadIdx.x]; }
  if (LDS_LUT==1){ for(int i=threadIdx.x;i<lut_entries;i+=blockDim.x) s_abs[i]=lut_g[i]; }
  __syncthreads();
  const uint32_t* lut_rd = (LDS_LUT==1) ? s_abs : lut_g;
  int ngroups = N>>6;
  if (LAYOUT==1){
    int lane0 = threadIdx.x&31;
    int row = (blockIdx.x*4 + (threadIdx.x>>5))*32 + lane0;
    if (row>=M) return;
    float acc=0.f;
    const uint4* prow4 = (const uint4*)packed;
    for(int g=0; g<ngroups; g++){
      uint4 v4 = prow4[g*M + row];
      uint64_t hi=((uint64_t)v4.y<<32)|v4.x, lo=((uint64_t)v4.w<<32)|v4.z;
      if (MODE==0){ acc += (float)((hi&1)+(lo&1)); continue; }
      int ks[8]; uint64_t rr[8];
      group_unpack3(T,s_cum8hi,s_cum8lo,s_pairM,s_pairS,s_C1v,hi,lo,ks,rr);
      if (MODE==1){
        #pragma unroll
        for(int c=0;c<8;c++) acc += (float)ks[c]*xrot[g*64+c*8];
        continue;
      }
      #pragma unroll
      for(int c=0;c<8;c++){
        int32_t co[8];
        abs_fetch3(lut_rd,s_absoff,s_absblk,ks[c],rr[c],co);
        #pragma unroll
        for(int j=0;j<8;j++) acc += (float)co[j]*xrot[g*64+c*8+j];
      }
    }
    yrot[row]=su[row]*acc;
    return;
  }
  // layout0 with TPR threads-per-row segments within warp
  int warps_per_block = blockDim.x>>5;
  int warp_global = blockIdx.x*warps_per_block + (threadIdx.x>>5);
  int lane = threadIdx.x&31;
  constexpr int RPERW = 32/TPR;
  int row = warp_global*RPERW + lane/TPR;
  int sub = lane%TPR;
  if (row>=M) return;
  float acc=0.f;
  const uint64_t* prow = packed + (size_t)row*ngroups*2;
  for(int g=sub; g<ngroups; g+=TPR){
    uint64_t hi = prow[g*2], lo = prow[g*2+1];
    if (MODE==0){ acc += (float)((hi&1)+(lo&1)); continue; }
    int ks[8]; uint64_t rr[8];
    group_unpack3(T,s_cum8hi,s_cum8lo,s_pairM,s_pairS,s_C1v,hi,lo,ks,rr);
    if (MODE==1){
      #pragma unroll
      for(int c=0;c<8;c++) acc += (float)ks[c]*xrot[g*64+c*8];
      continue;
    }
    if (UROLL==1){
      #pragma unroll 1
      for(int c=0;c<8;c++){
        int32_t co[8];
        abs_fetch3(lut_rd,s_absoff,s_absblk,ks[c],rr[c],co);
        #pragma unroll
        for(int j=0;j<8;j++) acc += (float)co[j]*xrot[g*64+c*8+j];
      }
    } else {
      #pragma unroll
      for(int c=0;c<8;c++){
        int32_t co[8];
        abs_fetch3(lut_rd,s_absoff,s_absblk,ks[c],rr[c],co);
        #pragma unroll
        for(int j=0;j<8;j++) acc += (float)co[j]*xrot[g*64+c*8+j];
      }
    }
  }
  #pragma unroll
  for(int off=TPR/2;off>0;off>>=1) acc += __shfl_xor(acc,off);
  if (sub==0) yrot[row]=su[row]*acc;
}
// ---------------- sparse residual kernel ----------------
struct SparseEnt { uint16_t row; uint16_t col; int8_t v[8]; };
__global__ void sparse_kernel(const SparseEnt* __restrict__ ents, const float* __restrict__ su,
                              const float* __restrict__ xhalf, float* __restrict__ yrot, int nent){
  int i = blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=nent) return;
  const SparseEnt& e = ents[i];
  float dot=0.f;
  #pragma unroll
  for(int j=0;j<8;j++) dot += (float)e.v[j]*xhalf[e.col+j];
  atomicAdd(&yrot[e.row], su[e.row]*dot);
}
// ---------------- unpack test (tree-v3) ----------------
__global__ void __launch_bounds__(128) unpack3_test_kernel(const uint64_t* __restrict__ hi, const uint64_t* __restrict__ lo, int32_t* __restrict__ outks, uint64_t* __restrict__ outrr, int n, Tables T){
  extern __shared__ uint64_t s_q[];
  uint64_t* s_cum8hi = s_q;
  uint64_t* s_cum8lo = s_q+129;
  uint64_t* s_pairM = s_q+258;
  uint8_t* s_pairS = (uint8_t*)(s_pairM+33);
  uint64_t* s_C1v = (uint64_t*)(((uintptr_t)(s_pairS+33)+7)&~(uintptr_t)7);
  for(int i=threadIdx.x;i<129;i+=blockDim.x){ s_cum8hi[i]=T.cum8hi[i]; s_cum8lo[i]=T.cum8lo[i]; }
  if (threadIdx.x<33){ s_pairM[threadIdx.x]=T.pairM[threadIdx.x]; s_pairS[threadIdx.x]=T.pairS[threadIdx.x]; s_C1v[threadIdx.x]=T.C1[threadIdx.x]; }
  __syncthreads();
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int ks[8]; uint64_t rr[8];
  group_unpack3(T,s_cum8hi,s_cum8lo,s_pairM,s_pairS,s_C1v,hi[i],lo[i],ks,rr);
  for(int c=0;c<8;c++){ outks[i*8+c]=ks[c]; outrr[i*8+c]=rr[c]; }
}
// ---------------- Sphere4 K5 timing reference ----------------
DEV_INLINE void pair_unpack4(const Tables& T, int s, uint64_t idx, int* k0o, uint64_t* r0o, int* k1o, uint64_t* r1o){
  const uint64_t* prow = T.PB5p + s*64;
  int k0 = bs64_pad(prow,32,idx);
  uint64_t rem = idx - prow[k0];
  int k1 = s-k0;
  uint64_t q,r;
  div64m(rem, T.C1t[k1], T.pairM5[k1], (int)T.pairS5[k1], &q, &r);
  *k0o=k0; *r0o=q; *k1o=k1; *r1o=r;
}
DEV_INLINE void group_unpack4(const Tables& T, uint64_t rankw, int ks[4], uint64_t rr[4]){
  int K4 = bs64_pad(T.cum4p,16,rankw);
  uint64_t rem = rankw - T.cum4p[K4];
  int KL = bs64_pad(T.Q24p + K4*128,64,rem);
  int KR = K4-KL;
  uint64_t rem2 = rem - T.Q24p[K4*128+KL];
  uint64_t qL,rR;
  div64m(rem2, T.C2t[KR], T.pairM5[6+KR], (int)T.pairS5[6+KR], &qL, &rR);
  int k0,k1,k2,k3; uint64_t r0,r1,r2,r3;
  pair_unpack4(T,KL,qL,&k0,&r0,&k1,&r1);
  pair_unpack4(T,KR,rR,&k2,&r2,&k3,&r3);
  ks[0]=k0; ks[1]=k1; ks[2]=k2; ks[3]=k3;
  rr[0]=r0; rr[1]=r1; rr[2]=r2; rr[3]=r3;
}
__global__ void __launch_bounds__(256) s4_tree_kernel(const uint64_t* __restrict__ packed, const float* __restrict__ x4, float* __restrict__ out, int n, Tables T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int ks[4]; uint64_t rr[4];
  group_unpack4(T,packed[i],ks,rr);
  float acc=0.f;
  #pragma unroll
  for(int c=0;c<4;c++) acc += (float)ks[c]*x4[i*4+c];
  out[i]=acc;
}
__global__ void __launch_bounds__(256) s4_unpack_kernel(const uint64_t* __restrict__ packed, int32_t* __restrict__ outks, uint64_t* __restrict__ outrr, int n, Tables T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int ks[4]; uint64_t rr[4];
  group_unpack4(T,packed[i],ks,rr);
  for(int c=0;c<4;c++){ outks[i*4+c]=ks[c]; outrr[i*4+c]=rr[c]; }
}
// ---------------- WHT (copied semantics) ----------------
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
// ---------------- launchers ----------------
static Tables fill_tables(const std::vector<torch::Tensor>& tabs){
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
  T.abs_lut=tabs[32].data_ptr<uint32_t>(); T.abs_off=tabs[33].data_ptr<int32_t>(); T.abs_blk=tabs[34].data_ptr<int32_t>();
  T.pairM=tabs[35].data_ptr<uint64_t>(); T.pairS=tabs[36].data_ptr<uint8_t>();
  T.Q4hiP=tabs[37].data_ptr<uint64_t>(); T.Q4loP=tabs[38].data_ptr<uint64_t>();
  T.Q2hiP=tabs[39].data_ptr<uint64_t>(); T.Q2loP=tabs[40].data_ptr<uint64_t>();
  T.PBpad=tabs[41].data_ptr<uint64_t>();
  T.Mdhi=tabs[42].data_ptr<uint64_t>(); T.sdhi=tabs[43].data_ptr<uint8_t>();
  T.i128hi=tabs[42].data_ptr<uint64_t>(); T.i128lo=tabs[51].data_ptr<uint64_t>();
  T.cum4p=tabs[44].data_ptr<uint64_t>(); T.Q24p=tabs[45].data_ptr<uint64_t>(); T.PB5p=tabs[46].data_ptr<uint64_t>();
  T.C1t=tabs[47].data_ptr<uint64_t>(); T.C2t=tabs[48].data_ptr<uint64_t>(); T.pairM5=tabs[49].data_ptr<uint64_t>(); T.pairS5=tabs[50].data_ptr<uint8_t>();
  // C2t magic for Sphere4 C2 division: stored in extra tabs 51 (M), 52 (S)
  return T;
}
static size_t smem_tree3(const Tables& T, int lds_lut, int lut_entries){
  (void)T;
  size_t s = 258*8 + 11*4 + 112*4 + 33*8 + 33; // carve through pairS
  s = (s+7)&~(size_t)7;                        // align C1v
  s += 33*8;                                   // C1v -> 3120 total non-lut
  if (lds_lut) s += (size_t)lut_entries*4;
  return s;
}
void launch_v2(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor yrot, int64_t mode, int64_t path, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int M=su.numel(); int N=xrot.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int blocks=(M+3)/4;
  if (mode==0&&path==0) gemv_v2_kernel<0,0><<<blocks,128,0,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T);
  else if (mode==1&&path==0) gemv_v2_kernel<1,0><<<blocks,128,0,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T);
  else if (mode==2&&path==1) gemv_v2_kernel<2,1><<<blocks,128,0,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T);
  else if (mode==2&&path==4) gemv_v2_kernel<2,4><<<blocks,128,0,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T);
  else if (mode==2&&path==0) gemv_v2_kernel<2,0><<<blocks,128,0,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T);
}
void launch_lutonly(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor yrot, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int M=su.numel(); int N=xrot.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int blocks=(M+3)/4;
  lut_only_kernel<<<blocks,128,0,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T);
}
void launch_gemv3(torch::Tensor packed, torch::Tensor su, torch::Tensor xrot, torch::Tensor yrot, int64_t mode, int64_t tpr, int64_t lds_lut, int64_t layout, int64_t lut_entries, int64_t uroll, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int M=su.numel(); int N=xrot.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = smem_tree3(T,(int)lds_lut,(int)lut_entries);
  int warps_per_block=4;
  auto setsm=[&](const void* f){ hipFuncSetAttribute(f, hipFuncAttributeMaxDynamicSharedMemorySize, (int)smem); };
  if (layout==1){
    int blocks=(M+127)/128;
    if (mode==0){ gemv3_kernel<0,32,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T, (int)lut_entries); }
    else if (mode==1){ gemv3_kernel<1,32,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T, (int)lut_entries); }
    else if (mode==2){ if(lds_lut){ setsm((const void*)gemv3_kernel<2,32,1,1>); gemv3_kernel<2,32,1,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T, (int)lut_entries); } else { gemv3_kernel<2,32,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T, (int)lut_entries); } }
    return;
  }
  int RPERW = 32/(int)tpr;
  int blocks = ((M+RPERW-1)/RPERW + warps_per_block - 1)/warps_per_block;
  #define DISP(MM,TT,LL) if (mode==MM&&tpr==TT&&lds_lut==LL){ if(LL){ setsm((const void*)gemv3_kernel<MM,TT,LL,0>); } gemv3_kernel<MM,TT,LL,0><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T, (int)lut_entries); }
  DISP(0,1,0) DISP(0,2,0) DISP(0,4,0) DISP(0,8,0) DISP(0,16,0) DISP(0,32,0)
  DISP(1,1,0) DISP(1,2,0) DISP(1,4,0) DISP(1,8,0) DISP(1,16,0) DISP(1,32,0)
  DISP(2,1,0) DISP(2,2,0) DISP(2,4,0) DISP(2,8,0) DISP(2,16,0) DISP(2,32,0)
  DISP(2,32,1) DISP(2,16,1) DISP(2,8,1) DISP(2,4,1) DISP(2,2,1) DISP(2,1,1)
  if (mode==2&&tpr==32&&lds_lut==0&&uroll==1) gemv3_kernel<2,32,0,0,1><<<blocks,128,smem,stream>>>((const uint64_t*)packed.data_ptr(), su.data_ptr<float>(), xrot.data_ptr<float>(), yrot.data_ptr<float>(), M, N, T, (int)lut_entries);
  #undef DISP
}
void launch_sparse(torch::Tensor ents, torch::Tensor su, torch::Tensor xhalf, torch::Tensor yrot){
  int nent = ents.numel()/12;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (nent<=0) return;
  sparse_kernel<<<(nent+255)/256,256,0,stream>>>((const SparseEnt*)ents.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), nent);
}
void launch_unpack3_test(torch::Tensor hi, torch::Tensor lo, torch::Tensor outks, torch::Tensor outrr, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int n=hi.numel();
  size_t smem = (258+33)*8 + 33 + 64*2 + 4096;
  hipFuncSetAttribute((const void*)unpack3_test_kernel, hipFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  unpack3_test_kernel<<<(n+127)/128,128,smem,0>>>((const uint64_t*)hi.data_ptr(),(const uint64_t*)lo.data_ptr(),outks.data_ptr<int32_t>(),outrr.data_ptr<uint64_t>(),n,T);
}
void launch_wht_pre(torch::Tensor x, torch::Tensor din, torch::Tensor sv, torch::Tensor out){
  int N=x.numel();
  wht_pre_kernel<<<N/4096,256,0,0>>>(x.data_ptr<float>(),din.data_ptr<float>(),sv.data_ptr<float>(),out.data_ptr<float>());
}
void launch_wht_post(torch::Tensor yrot, torch::Tensor dout, torch::Tensor out){
  int M=yrot.numel();
  wht_post_kernel<<<(M+127)/128,128,0,0>>>(yrot.data_ptr<float>(),dout.data_ptr<float>(),out.data_ptr<float>(),M);
}
// div fuzz test: counts mismatches vs __int128 hw division on device; writes per-case results optional
__global__ void div_fuzz_kernel(const uint64_t* remh, const uint64_t* reml, const uint64_t* dhi, const uint64_t* dlo, int kind, uint64_t* out, int n, Tables T){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  int fail=0;
  if (kind==0){ // div128_64_bl vs hw, d = dlo[i] (dh assumed 0 slot), magic from C2 tables indexed by (i%65)
    int di = (int)(dlo[i]%65);
    uint64_t qh,ql,r;
    div128_64_bl(remh[i],reml[i], T.C2lo[di], T.C2magicHi[di], T.C2magicLo[di], &qh,&ql,&r);
    u128 rem=to128(remh[i],reml[i]); u128 d=(u128)T.C2lo[di];
    u128 qt = d? rem/d:0; u128 rt = d? rem%d:0;
    if (to128(qh,ql)!=qt || (u128)r!=rt) fail=1;
  } else if (kind==1){ // div64m vs hw, divisor C1t? use C1[idx]
    uint64_t d = T.C1[dlo[i]%33];
    uint64_t q,r; div64m(reml[i], d, T.pairM[dlo[i]%33], (int)T.pairS[dlo[i]%33], &q,&r);
    if (q!=reml[i]/d || r!=reml[i]%d) fail=1;
  } else if (kind==2){ // div128_gen vs hw (dhi>=1)
    uint64_t qh,ql,roh,rol;
    int di=(int)(dhi[i]%129);
    div128_gen(remh[i],reml[i], T.C4hi[di], T.C4lo[di], T.i128hi[di], T.i128lo[di], &qh,&ql,&roh,&rol);
    u128 rem=to128(remh[i],reml[i]); u128 d=to128(T.C4hi[di],T.C4lo[di]);
    if (d==0){ fail=0; }
    else { u128 qt=rem/d; u128 rt=rem%d; if (to128(qh,ql)!=qt || to128(roh,rol)!=rt) fail=1; }
  }
  out[i]=(uint64_t)fail;
}
void launch_div_fuzz(torch::Tensor remh, torch::Tensor reml, torch::Tensor dhi, torch::Tensor dlo, int64_t kind, torch::Tensor out, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int n=remh.numel();
  div_fuzz_kernel<<<(n+255)/256,256,0,0>>>(remh.data_ptr<uint64_t>(),reml.data_ptr<uint64_t>(),dhi.data_ptr<uint64_t>(),dlo.data_ptr<uint64_t>(),(int)kind,out.data_ptr<uint64_t>(),n,T);
}

void launch_s4(torch::Tensor packed, torch::Tensor x4, torch::Tensor out, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int n=packed.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  s4_tree_kernel<<<(n+255)/256,256,0,stream>>>((const uint64_t*)packed.data_ptr(), x4.data_ptr<float>(), out.data_ptr<float>(), n, T);
}
void launch_s4_unpack(torch::Tensor packed, torch::Tensor outks, torch::Tensor outrr, std::vector<torch::Tensor> tabs){
  Tables T=fill_tables(tabs);
  int n=packed.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  s4_unpack_kernel<<<(n+255)/256,256,0,stream>>>((const uint64_t*)packed.data_ptr(), outks.data_ptr<int32_t>(), outrr.data_ptr<uint64_t>(), n, T);
}

// ---------------- exp100 Prefix8 / E8P_fixed16 kernels ----------------
struct PrefixCfg { int base0,base1,base2,base3; int w0,w1,w2,w3; };
DEV_INLINE uint32_t funnel_extract(uint64_t lo, uint64_t hi, int off, int w){
  uint64_t comb;
  if (off==0) comb = lo;
  else if (off<64) comb = (lo>>off) | (hi<<(64-off));
  else comb = hi>>(off-64);
  uint32_t mask = (w>=32)?0xFFFFFFFFu:((w==0)?0u:((1u<<w)-1u));
  return (uint32_t)comb & mask;
}
DEV_INLINE int width_of(const PrefixCfg& C, int t){
  int w = C.w0;
  if (t==1) w=C.w1; else if (t==2) w=C.w2; else if (t==3) w=C.w3;
  return w;
}
DEV_INLINE int base_of(const PrefixCfg& C, int t){
  int b = C.base0;
  if (t==1) b=C.base1; else if (t==2) b=C.base2; else if (t==3) b=C.base3;
  return b;
}
DEV_INLINE float dec_block_u32(uint32_t packed_u, int s8, const float* xh){
  int s7 = s8 & 127;
  int bit7 = (int)((packed_u>>31)&1u) ^ (__popc((unsigned)s7)&1);
  uint32_t smask = (uint32_t)s7 | ((uint32_t)bit7<<7);
  float dot=0.f; float xs=0.f;
  #pragma unroll
  for(int i=0;i<8;i++){
    float mag = (float)(((packed_u>>(3*i))&7u)*2u+1u);
    float sv = __int_as_float(__float_as_int(mag) ^ (int)(((smask&(1u<<i))<<(31-i))));
    float xv = xh[i];
    dot += sv*xv; xs += xv;
  }
  float g = (s8&128) ? -1.0f : 1.0f;
  return g*(dot - 0.5f*xs);
}
// E8P_fixed16: 256-template LUT in LDS (1KB). MODE 0=load,1=full.
template<int MODE,int TPR,int LAYOUT>
__global__ void __launch_bounds__(128) e8p16_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xhalf, float* __restrict__ yrot,
                            int M, int N, const uint32_t* __restrict__ elig){
  __shared__ uint32_t s_lut[256];
  for(int i=threadIdx.x;i<256;i+=blockDim.x) s_lut[i]=elig[i];
  __syncthreads();
  int ngroups=N>>6;
  if (LAYOUT==1){
    int lane0=threadIdx.x&31;
    int row=(blockIdx.x*4+(threadIdx.x>>5))*32+lane0;
    if (row>=M) return;
    float acc=0.f;
    for(int g=0;g<ngroups;g++){
      uint4 v4=packed[g*M+row];
      uint32_t words[4]={v4.x,v4.y,v4.z,v4.w};
      if (MODE==0){ acc+=(float)((words[0]&1)+(words[1]&1)); continue; }
      #pragma unroll
      for(int b=0;b<8;b++){
        uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
        acc += dec_block_u32(s_lut[code>>8], (int)(code&255u), xhalf+g*64+b*8);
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
    #pragma unroll
    for(int b=0;b<8;b++){
      uint32_t code=(words[b>>1]>>((b&1)*16))&0xFFFFu;
      acc += dec_block_u32(s_lut[code>>8], (int)(code&255u), xhalf+g*64+b*8);
    }
  }
  #pragma unroll
  for(int off=TPR/2;off>0;off>>=1) acc+=__shfl_xor(acc,off);
  if (sub==0) yrot[row]=su[row]*acc;
}
// Prefix8: U_LUT global (__ldg) or LDS. MODE 0=load,1=full. UNROLL in {1,2,8}. dg=nullptr -> delta 1.
template<int MODE,int TPR,int LDS_MODE,int UNROLL,int LAYOUT>
__global__ void __launch_bounds__(128) prefix8_kernel(const uint4* __restrict__ packed, const float* __restrict__ su,
                            const float* __restrict__ xhalf, float* __restrict__ yrot,
                            int M, int N, const uint32_t* __restrict__ elig, int lut_entries, PrefixCfg Cfg, const float* __restrict__ dg){
  extern __shared__ uint32_t s_u[];
  if (LDS_MODE==1){ for(int i=threadIdx.x;i<lut_entries;i+=blockDim.x) s_u[i]=elig[i]; __syncthreads(); }
  const uint32_t* lut_rd = (LDS_MODE==1)? s_u : elig;
  int ngroups=N>>6;
  if (LAYOUT==1){
    int lane0=threadIdx.x&31;
    int row=(blockIdx.x*4+(threadIdx.x>>5))*32+lane0;
    if (row>=M) return;
    float acc=0.f;
    for(int g=0;g<ngroups;g++){
      uint4 v4=packed[g*M+row];
      uint64_t lo=((uint64_t)v4.y<<32)|v4.x, hi=((uint64_t)v4.w<<32)|v4.z;
      if (MODE==0){ acc+=(float)((lo&1)+(hi&1)); continue; }
      uint32_t hdr=(uint32_t)(hi>>48);
      int off=0; float gacc=0.f;
      if (UNROLL==1){
        #pragma unroll 1
        for(int b=0;b<8;b++){
          int t=(int)((hdr>>(2*b))&3u); int w=width_of(Cfg,t);
          uint32_t code=funnel_extract(lo,hi,off,w);
          uint32_t pu=lut_rd[base_of(Cfg,t)+(code>>8)];
          gacc += dec_block_u32(pu,(int)(code&255u),xhalf+g*64+b*8);
          off+=w;
        }
      } else if (UNROLL==2){
        #pragma unroll 2
        for(int b=0;b<8;b++){
          int t=(int)((hdr>>(2*b))&3u); int w=width_of(Cfg,t);
          uint32_t code=funnel_extract(lo,hi,off,w);
          uint32_t pu=lut_rd[base_of(Cfg,t)+(code>>8)];
          gacc += dec_block_u32(pu,(int)(code&255u),xhalf+g*64+b*8);
          off+=w;
        }
      } else {
        #pragma unroll
        for(int b=0;b<8;b++){
          int t=(int)((hdr>>(2*b))&3u); int w=width_of(Cfg,t);
          uint32_t code=funnel_extract(lo,hi,off,w);
          uint32_t pu=lut_rd[base_of(Cfg,t)+(code>>8)];
          gacc += dec_block_u32(pu,(int)(code&255u),xhalf+g*64+b*8);
          off+=w;
        }
      }
      acc += (dg? dg[row*ngroups+g]:1.0f)*gacc;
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
    uint64_t lo=((uint64_t)v4.y<<32)|v4.x, hi=((uint64_t)v4.w<<32)|v4.z;
    if (MODE==0){ acc+=(float)((lo&1)+(hi&1)); continue; }
    uint32_t hdr=(uint32_t)(hi>>48);
    int off=0; float gacc=0.f;
    if (UNROLL==1){
      #pragma unroll 1
      for(int b=0;b<8;b++){
        int t=(int)((hdr>>(2*b))&3u); int w=width_of(Cfg,t);
        uint32_t code=funnel_extract(lo,hi,off,w);
        uint32_t pu=lut_rd[base_of(Cfg,t)+(code>>8)];
        gacc += dec_block_u32(pu,(int)(code&255u),xhalf+g*64+b*8);
        off+=w;
      }
    } else if (UNROLL==2){
      #pragma unroll 2
      for(int b=0;b<8;b++){
        int t=(int)((hdr>>(2*b))&3u); int w=width_of(Cfg,t);
        uint32_t code=funnel_extract(lo,hi,off,w);
        uint32_t pu=lut_rd[base_of(Cfg,t)+(code>>8)];
        gacc += dec_block_u32(pu,(int)(code&255u),xhalf+g*64+b*8);
        off+=w;
      }
    } else {
      #pragma unroll
      for(int b=0;b<8;b++){
        int t=(int)((hdr>>(2*b))&3u); int w=width_of(Cfg,t);
        uint32_t code=funnel_extract(lo,hi,off,w);
        uint32_t pu=lut_rd[base_of(Cfg,t)+(code>>8)];
        gacc += dec_block_u32(pu,(int)(code&255u),xhalf+g*64+b*8);
        off+=w;
      }
    }
    acc += (dg? dg[row*ngroups+g]:1.0f)*gacc;
  }
  #pragma unroll
  for(int off2=TPR/2;off2>0;off2>>=1) acc+=__shfl_xor(acc,off2);
  if (sub==0) yrot[row]=su[row]*acc;
}
void launch_e8p16(torch::Tensor packed, torch::Tensor su, torch::Tensor xhalf, torch::Tensor yrot, int64_t mode, int64_t tpr, int64_t layout, torch::Tensor elig){
  int M=su.numel(); int N=xhalf.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  if (layout==1){
    int blocks=(M+127)/128;
    if (mode==0) e8p16_kernel<0,32,1><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>());
    else { e8p16_kernel<1,32,1><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>()); }
    return;
  }
  int RPERW=32/(int)tpr;
  int blocks=((M+RPERW-1)/RPERW+3)/4;
  #define DE8(MM,TT) if(mode==MM&&tpr==TT) e8p16_kernel<MM,TT,0><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>());
  DE8(0,4) DE8(0,8) DE8(0,16) DE8(0,32) DE8(1,4) DE8(1,8) DE8(1,16) DE8(1,32)
  #undef DE8
}
void launch_prefix8(torch::Tensor packed, torch::Tensor su, torch::Tensor xhalf, torch::Tensor yrot, int64_t mode, int64_t tpr, int64_t lds_mode, int64_t layout, int64_t unroll, int64_t lut_entries, std::vector<int64_t> cfg, torch::Tensor elig, torch::Tensor dg_t){
  PrefixCfg Cfg; Cfg.base0=(int)cfg[0]; Cfg.base1=(int)cfg[1]; Cfg.base2=(int)cfg[2]; Cfg.base3=(int)cfg[3];
  Cfg.w0=(int)cfg[4]; Cfg.w1=(int)cfg[5]; Cfg.w2=(int)cfg[6]; Cfg.w3=(int)cfg[7];
  int M=su.numel(); int N=xhalf.numel();
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  size_t smem = (lds_mode==1)? (size_t)lut_entries*4 : 0;
  if (layout==1){
    int blocks=(M+127)/128;
    if (mode==0&&unroll==8&&lds_mode==1){ hipFuncSetAttribute((const void*)prefix8_kernel<0,32,1,8,1>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); prefix8_kernel<0,32,1,8,1><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else if (mode==0&&unroll==8){ prefix8_kernel<0,32,0,8,1><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else if (mode==1&&unroll==1&&lds_mode==1){ hipFuncSetAttribute((const void*)prefix8_kernel<1,32,1,1,1>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); prefix8_kernel<1,32,1,1,1><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else if (mode==1&&unroll==1){ prefix8_kernel<1,32,0,1,1><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else if (mode==1&&unroll==2&&lds_mode==1){ hipFuncSetAttribute((const void*)prefix8_kernel<1,32,1,2,1>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); prefix8_kernel<1,32,1,2,1><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else if (mode==1&&unroll==2){ prefix8_kernel<1,32,0,2,1><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else if (mode==1&&unroll==8&&lds_mode==1){ hipFuncSetAttribute((const void*)prefix8_kernel<1,32,1,8,1>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); prefix8_kernel<1,32,1,8,1><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    else { prefix8_kernel<1,32,0,8,1><<<blocks,128,0,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
    return;
  }
  int RPERW=32/(int)tpr;
  int blocks=((M+RPERW-1)/RPERW+3)/4;
  #define DP8(MM,TT,LL,UU) if(mode==MM&&tpr==TT&&lds_mode==LL&&unroll==UU){ if(LL) hipFuncSetAttribute((const void*)prefix8_kernel<MM,TT,LL,UU,0>,hipFuncAttributeMaxDynamicSharedMemorySize,(int)smem); prefix8_kernel<MM,TT,LL,UU,0><<<blocks,128,smem,stream>>>((const uint4*)packed.data_ptr(), su.data_ptr<float>(), xhalf.data_ptr<float>(), yrot.data_ptr<float>(), M, N, elig.data_ptr<uint32_t>(), (int)lut_entries, Cfg, (dg_t.numel()>0? dg_t.data_ptr<float>() : nullptr)); }
  DP8(0,4,0,8) DP8(0,8,0,8) DP8(0,16,0,8) DP8(0,32,0,8)
  DP8(1,4,0,1) DP8(1,4,0,2) DP8(1,4,0,8) DP8(1,8,0,1) DP8(1,8,0,2) DP8(1,8,0,8)
  DP8(1,16,0,1) DP8(1,16,0,2) DP8(1,16,0,8) DP8(1,32,0,1) DP8(1,32,0,2) DP8(1,32,0,8)
  DP8(1,4,1,1) DP8(1,4,1,8) DP8(1,8,1,1) DP8(1,8,1,8) DP8(1,16,1,1) DP8(1,16,1,8) DP8(1,32,1,1) DP8(1,32,1,2) DP8(1,32,1,8)
  #undef DP8
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_v2",&launch_v2);
  m.def("launch_lutonly",&launch_lutonly);
  m.def("launch_gemv3",&launch_gemv3);
  m.def("launch_sparse",&launch_sparse);
  m.def("launch_unpack3_test",&launch_unpack3_test);
  m.def("launch_wht_pre",&launch_wht_pre);
  m.def("launch_wht_post",&launch_wht_post);
  m.def("launch_div_fuzz",&launch_div_fuzz);
  m.def("launch_s4",&launch_s4);
  m.def("launch_s4_unpack",&launch_s4_unpack);
  m.def("launch_e8p16",&launch_e8p16);
  m.def("launch_prefix8",&launch_prefix8);
}
