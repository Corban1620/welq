// exp142: gfx1201 wave32 WMMA attention kernels for Muse-Glimmer-1.5-30B.
// Layout (verified empirically on gfx1201 wave32 m16n16k16 f16->f32):
//   A: lane l reg r -> row (l%16), k=(l/16)*8+r
//   B: lane l reg r -> col (l%16), k=(l/16)*8+r
//   C: lane l reg r -> row (l/16)*8+r, col (l%16)
// One warp computes the 16 query heads of one KV head (GQA 32Q/2KV).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

#define DEV_INLINE __device__ __forceinline__
typedef __attribute__((ext_vector_type(8))) _Float16 w_h8;
typedef __attribute__((ext_vector_type(8))) float w_f8;

DEV_INLINE float w_mb2f(uint16_t b){ return __uint_as_float(((uint32_t)b)<<16); }
DEV_INLINE w_f8 w_wmma(w_h8 a, w_h8 b, w_f8 c){
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a,b,c);
}
DEV_INLINE w_h8 w_load_h8(const void* p){
  w_h8 h; *reinterpret_cast<uint4*>(&h)=*reinterpret_cast<const uint4*>(p); return h;
}
DEV_INLINE void w_store_h8(void* p, w_h8 h){
  *reinterpret_cast<uint4*>(p)=*reinterpret_cast<const uint4*>(&h);
}

// ---------------- Q prep: normalize + qk_scale + optional RoPE -> fp16 [32,128] ----------------
__global__ void __launch_bounds__(64) muse_attn_wmma_qprep_kernel(
        const float* __restrict__ qraw, const float* __restrict__ inv_freq,
        _Float16* __restrict__ qh, _Float16* __restrict__ qlo,
        const int32_t* __restrict__ pos_ptr,
        int local, float eps, float qk_scale){
  int qhead=blockIdx.x, d=threadIdx.x; // d in 0..63 pair (d, d+64)
  int pos=*pos_ptr;
  float x0=qraw[(size_t)qhead*128+d];
  float x1=qraw[(size_t)qhead*128+d+64];
  float ss=x0*x0+x1*x1;
  #pragma unroll
  for(int o=16;o>0;o>>=1) ss+=__shfl_xor(ss,o);
  __shared__ float red[2];
  int lane=d&31, warp=d>>5;
  if(lane==0) red[warp]=ss;
  __syncthreads();
  float inv=rsqrtf((red[0]+red[1])/128.0f+eps)*qk_scale;
  x0*=inv; x1*=inv;
  if(local){
    float freq=(float)pos*inv_freq[d];
    float c=cosf(freq), s=sinf(freq);
    float y0=x0*c-x1*s;
    float y1=x1*c+x0*s;
    x0=y0; x1=y1;
  }
  _Float16 h0=(_Float16)x0, h1=(_Float16)x1;
  qh[(size_t)qhead*128+d]=h0;
  qh[(size_t)qhead*128+d+64]=h1;
  qlo[(size_t)qhead*128+d]=(_Float16)(x0-(float)h0);
  qlo[(size_t)qhead*128+d+64]=(_Float16)(x1-(float)h1);
}

// ---------------- exp142 K=0 WMMA attention split ----------------
// grid=(nblocks,2 kh), block=128 (4 warps). Dynamic nsel from pos; warps with no chunk exit.
// kv_mode 0 (bf16) and 3 (fp32) handled; other modes use legacy path.
__global__ void __launch_bounds__(128) muse_attn_wmma_split_direct_kernel(
        const _Float16* __restrict__ qh, const void* __restrict__ kcache, const void* __restrict__ vcache,
        float* __restrict__ pacc, float* __restrict__ pml,
        const int32_t* __restrict__ pos_ptr, int local, int kv_mode){
  int bx=blockIdx.x, kh=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int pos=*pos_ptr;
  int nsel = local ? ((pos+1<2048)?(pos+1):2048) : (pos+1);
  if(nsel<0) nsel=0;
  int chunks=(nsel+15)>>4;
  int total_warps=gridDim.x*4;
  int bid=kh*gridDim.x+bx;
  if(bx*4>=chunks){
    if(tid<32){
      int h=tid>>1, isl=tid&1;
      pml[((size_t)(kh*16+h)*64+bx)*2+isl]=isl?0.f:-1e30f;
    }
    return;
  }
  __shared__ __align__(16) unsigned char sm_raw[8192]; // union: P (4*544) / O reduction (8192)
  __shared__ float ml_sh[4][16][2];
  _Float16* p_base=(_Float16*)sm_raw; // 4 * [16][17] = 2176 B
  float* o_sh=(float*)sm_raw;         // 2048 floats = 8192 B
  int head_base=(lane>>4)*8;
  float O[8][8];
  #pragma unroll
  for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]=0.f;
  float mrun[8], lrun[8];
  #pragma unroll
  for(int r=0;r<8;r++){ mrun[r]=-1e30f; lrun[r]=0.f; }
  int wid=bx*4+warp;
  int ntok=lane&15;
  int half=lane>>4;
  int a_head=lane&15;
  int half8=half*8;
  for(int chunk=wid; chunk<chunks; chunk+=total_warps){
    int base_i=chunk*16;
    w_f8 sc; sc[0]=sc[1]=sc[2]=sc[3]=sc[4]=sc[5]=sc[6]=sc[7]=0.f;
    int ii=base_i+ntok;
    bool valid=ii<nsel;
    int slot=0;
    if(valid){
      int tok=local?(pos-ii):ii;
      slot=local?(tok&2047):tok;
    }
    #pragma unroll
    for(int sl=0;sl<8;sl++){
      int dim0=sl*16+half8;
      const _Float16* qp=qh+(size_t)(kh*16+(lane&15))*128+dim0;
      w_h8 qa=w_load_h8(qp);
      w_h8 kb; kb[0]=kb[1]=kb[2]=kb[3]=kb[4]=kb[5]=kb[6]=kb[7]=0.f;
      if(valid){
        size_t off=((size_t)slot*2+kh)*128+dim0;
        if(kv_mode==0){
          const uint16_t* kc=(const uint16_t*)kcache;
          uint4 u=*reinterpret_cast<const uint4*>(kc+off);
          const uint16_t* bb=(const uint16_t*)&u;
          #pragma unroll
          for(int r=0;r<8;r++) kb[r]=(_Float16)w_mb2f(bb[r]);
        } else {
          const float* kc=(const float*)kcache;
          #pragma unroll
          for(int r=0;r<8;r++) kb[r]=(_Float16)kc[off+r];
        }
      }
      sc=w_wmma(qa,kb,sc);
    }
    float alpha[8], corr[8];
    bool valid_tok=valid;
    #pragma unroll
    for(int r=0;r<8;r++){
      float s=sc[r]*0.08838834764831845f;
      if(!valid_tok) s=-1e30f;
      float mx=s;
      mx=fmaxf(mx,__shfl_xor(mx,1)); mx=fmaxf(mx,__shfl_xor(mx,2));
      mx=fmaxf(mx,__shfl_xor(mx,4)); mx=fmaxf(mx,__shfl_xor(mx,8));
      float mn=fmaxf(mrun[r],mx);
      float cr=(lrun[r]>0.f)?__expf(mrun[r]-mn):0.f;
      float al=(valid_tok && mn>-1e29f)?__expf(s-mn):0.f;
      if(lrun[r]<=0.f) al=(valid_tok && mn>-1e29f)?__expf(s-mn):0.f;
      float sum=al;
      sum+=__shfl_xor(sum,1); sum+=__shfl_xor(sum,2); sum+=__shfl_xor(sum,4); sum+=__shfl_xor(sum,8);
      mrun[r]=mn; lrun[r]=lrun[r]*cr+sum; corr[r]=cr; alpha[r]=al;
    }
    #pragma unroll
    for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]*=corr[r];
    _Float16* p_sh=p_base+warp*(16*17);
    #pragma unroll
    for(int r=0;r<8;r++) p_sh[(head_base+r)*17+ntok]=(_Float16)(alpha[r]*256.0f);
    __syncwarp();
    w_h8 pa;
    int a_tok0=half8;
    #pragma unroll
    for(int r=0;r<8;r++) pa[r]=p_sh[a_head*17+a_tok0+r];
    // PV: read V directly from cache; B fragment lane holds dim=l%16, tokens=half*8+r
    #pragma unroll
    for(int tile=0;tile<8;tile++){
      w_h8 vb;
      int b_dim=lane&15;
      #pragma unroll
      for(int r=0;r<8;r++){
        int t_tok=half8+r;
        int ii2=base_i+t_tok;
        float val=0.f;
        if(ii2<nsel){
          int tok2=local?(pos-ii2):ii2;
          int slot2=local?(tok2&2047):tok2;
          size_t off2=((size_t)slot2*2+kh)*128+tile*16+b_dim;
          if(kv_mode==0){
            const uint16_t* vc=(const uint16_t*)vcache;
            val=w_mb2f(vc[off2]);
          } else {
            const float* vc=(const float*)vcache;
            val=vc[off2];
          }
        }
        vb[r]=(_Float16)val;
      }
      w_f8 c;
      #pragma unroll
      for(int r=0;r<8;r++) c[r]=O[tile][r];
      c=w_wmma(pa,vb,c);
      #pragma unroll
      for(int r=0;r<8;r++) O[tile][r]=c[r];
    }
    __syncwarp();
  }
  // ---- reduce 4 warps -> block partial ----
  if(lane==0 || lane==16){
    #pragma unroll
    for(int r=0;r<8;r++){ ml_sh[warp][head_base+r][0]=mrun[r]; ml_sh[warp][head_base+r][1]=lrun[r]; }
  }
  __syncthreads();
  float wf[8];
  #pragma unroll
  for(int r=0;r<8;r++){
    int head=head_base+r;
    float M=-1e30f;
    #pragma unroll
    for(int w=0;w<4;w++) if(ml_sh[w][head][1]>0.f) M=fmaxf(M,ml_sh[w][head][0]);
    wf[r]=(lrun[r]>0.f && M>-1e29f)?__expf(mrun[r]-M):0.f;
  }
  #pragma unroll
  for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]*=wf[r];
  if(warp==0){
    #pragma unroll
    for(int t=0;t<8;t++) for(int r=0;r<8;r++) o_sh[(t*8+r)*32+lane]=O[t][r];
  }
  __syncthreads();
  for(int w=1;w<4;w++){
    if(warp==w){
      #pragma unroll
      for(int t=0;t<8;t++) for(int r=0;r<8;r++) o_sh[(t*8+r)*32+lane]+=O[t][r];
    }
    __syncthreads();
  }
  #pragma unroll
  for(int tt=0;tt<2;tt++){
    int t=warp*2+tt;
    #pragma unroll
    for(int r=0;r<8;r++){
      float val=o_sh[(t*8+r)*32+lane];
      int head=head_base+r;
      int dim=t*16+ntok;
      int qb=kh*16+head;
      pacc[((size_t)qb*64+bx)*128+dim]=val;
    }
  }
  if(tid==0){
    #pragma unroll
    for(int h=0;h<16;h++){
      float M=-1e30f;
      #pragma unroll
      for(int w=0;w<4;w++) if(ml_sh[w][h][1]>0.f) M=fmaxf(M,ml_sh[w][h][0]);
      float L=0.f;
      #pragma unroll
      for(int w=0;w<4;w++){
        float lw=ml_sh[w][h][1];
        if(lw>0.f) L+=lw*__expf(ml_sh[w][h][0]-M);
      }
      int qb=kh*16+h;
      pml[((size_t)qb*64+bx)*2+0]=M; pml[((size_t)qb*64+bx)*2+1]=L;
    }
  }
}


// staged-V variant: coalesced V chunk -> per-warp LDS half, then PV WMMA from LDS
__global__ void __launch_bounds__(128) muse_attn_wmma_split_staged_kernel(
        const _Float16* __restrict__ qh, const _Float16* __restrict__ qlo,
        const void* __restrict__ kcache, const void* __restrict__ vcache,
        float* __restrict__ pacc, float* __restrict__ pml,
        const int32_t* __restrict__ pos_ptr, int local, int kv_mode, int qsplit, int psplit){
  int bx=blockIdx.x, kh=blockIdx.y;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  int pos=*pos_ptr;
  int nsel = local ? ((pos+1<2048)?(pos+1):2048) : (pos+1);
  if(nsel<0) nsel=0;
  int chunks=(nsel+15)>>4;
  int total_warps=gridDim.x*4;
  int bid=kh*gridDim.x+bx;
  if(bx*4>=chunks){
    if(tid<32){
      int h=tid>>1, isl=tid&1;
      pml[((size_t)(kh*16+h)*64+bx)*2+isl]=isl?0.f:-1e30f;
    }
    return;
  }
  __shared__ __align__(16) unsigned char sm_raw[22016];
  __shared__ float ml_sh[4][16][2];
  _Float16* v_base=(_Float16*)sm_raw;                 // 4*16*136 half = 17408 B
  _Float16* p_base=(_Float16*)(sm_raw+17408);         // 4*16*17 half = 2176 B
  _Float16* p2_base=(_Float16*)(sm_raw+19584);        // 4*16*17 half = 2176 B
  float* o_sh=(float*)sm_raw;                         // reuse 8192 B
  int head_base=(lane>>4)*8;
  float O[8][8];
  #pragma unroll
  for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]=0.f;
  float mrun[8], lrun[8];
  #pragma unroll
  for(int r=0;r<8;r++){ mrun[r]=-1e30f; lrun[r]=0.f; }
  int wid=bx*4+warp;
  int ntok=lane&15, half=lane>>4, half8=half*8;
  _Float16* v_sh=v_base+warp*(16*136);
  for(int chunk=wid; chunk<chunks; chunk+=total_warps){
    int base_i=chunk*16;
    w_f8 sc; sc[0]=sc[1]=sc[2]=sc[3]=sc[4]=sc[5]=sc[6]=sc[7]=0.f;
    int ii=base_i+ntok; bool valid=ii<nsel; int slot=0;
    if(valid){ int tok=local?(pos-ii):ii; slot=local?(tok&2047):tok; }
    #pragma unroll
    for(int sl=0;sl<8;sl++){
      int dim0=sl*16+half8;
      size_t qoff=(size_t)(kh*16+(lane&15))*128+dim0;
      w_h8 qa=w_load_h8(qh+qoff);
      w_h8 qal; if(qsplit) qal=w_load_h8(qlo+qoff);
      w_h8 kb; kb[0]=kb[1]=kb[2]=kb[3]=kb[4]=kb[5]=kb[6]=kb[7]=0.f;
      if(valid){
        size_t off=((size_t)slot*2+kh)*128+dim0;
        if(kv_mode==0){
          uint4 u=*reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(kcache)+off);
          const uint16_t* bb=(const uint16_t*)&u;
          #pragma unroll
          for(int r=0;r<8;r++) kb[r]=(_Float16)w_mb2f(bb[r]);
        } else {
          const float* kc=(const float*)kcache;
          #pragma unroll
          for(int r=0;r<8;r++) kb[r]=(_Float16)kc[off+r];
        }
      }
      sc=w_wmma(qa,kb,sc);
      if(qsplit) sc=w_wmma(qal,kb,sc);
    }
    float alpha[8], corr[8];
    #pragma unroll
    for(int r=0;r<8;r++){
      float s=sc[r]*0.08838834764831845f;
      if(!valid) s=-1e30f;
      float mx=s;
      mx=fmaxf(mx,__shfl_xor(mx,1)); mx=fmaxf(mx,__shfl_xor(mx,2));
      mx=fmaxf(mx,__shfl_xor(mx,4)); mx=fmaxf(mx,__shfl_xor(mx,8));
      float mn=fmaxf(mrun[r],mx);
      float cr=(lrun[r]>0.f)?__expf(mrun[r]-mn):0.f;
      float al=(valid && mn>-1e29f)?__expf(s-mn):0.f;
      if(lrun[r]<=0.f) al=(valid && mn>-1e29f)?__expf(s-mn):0.f;
      float sum=al;
      sum+=__shfl_xor(sum,1); sum+=__shfl_xor(sum,2); sum+=__shfl_xor(sum,4); sum+=__shfl_xor(sum,8);
      mrun[r]=mn; lrun[r]=lrun[r]*cr+sum; corr[r]=cr; alpha[r]=al;
    }
    #pragma unroll
    for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]*=corr[r];
    _Float16* p_sh=p_base+warp*(16*17);
    _Float16* p2_sh=p2_base+warp*(16*17);
    #pragma unroll
    for(int r=0;r<8;r++){
      float av=alpha[r]*256.0f;
      _Float16 hi=(_Float16)av;
      p_sh[(head_base+r)*17+ntok]=hi;
      if(psplit) p2_sh[(head_base+r)*17+ntok]=(_Float16)(av-(float)hi);
    }
    __syncwarp();
    w_h8 pa; w_h8 pa2;
    #pragma unroll
    for(int r=0;r<8;r++){
      int pi=(lane&15)*17+half8+r;
      pa[r]=p_sh[pi];
      if(psplit) pa2[r]=p2_sh[pi];
    }
    // stage V chunk coalesced (8 uint4 per lane)
    #pragma unroll
    for(int e=lane;e<256;e+=32){
      int t=e>>4, cchunk=e&15;
      int ii2=base_i+t;
      w_h8 vv; vv[0]=vv[1]=vv[2]=vv[3]=vv[4]=vv[5]=vv[6]=vv[7]=0.f;
      if(ii2<nsel){
        int tok2=local?(pos-ii2):ii2; int slot2=local?(tok2&2047):tok2;
        size_t off2=((size_t)slot2*2+kh)*128+cchunk*8;
        if(kv_mode==0){
          uint4 u=*reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(vcache)+off2);
          const uint16_t* bb=(const uint16_t*)&u;
          #pragma unroll
          for(int r=0;r<8;r++) vv[r]=(_Float16)w_mb2f(bb[r]);
        } else {
          const float* vc=(const float*)vcache;
          #pragma unroll
          for(int r=0;r<8;r++) vv[r]=(_Float16)vc[off2+r];
        }
      }
      _Float16* dst=v_sh+t*136+cchunk*8;
      #pragma unroll
      for(int r=0;r<8;r++) dst[r]=vv[r];
    }
    __syncwarp();
    #pragma unroll
    for(int tile=0;tile<8;tile++){
      w_h8 vb;
      int b_dim=lane&15;
      #pragma unroll
      for(int r=0;r<8;r++) vb[r]=v_sh[(half8+r)*136+tile*16+b_dim];
      w_f8 c;
      #pragma unroll
      for(int r=0;r<8;r++) c[r]=O[tile][r];
      c=w_wmma(pa,vb,c);
      if(psplit) c=w_wmma(pa2,vb,c);
      #pragma unroll
      for(int r=0;r<8;r++) O[tile][r]=c[r];
    }
    __syncwarp();
  }
  if(lane==0 || lane==16){
    #pragma unroll
    for(int r=0;r<8;r++){ ml_sh[warp][head_base+r][0]=mrun[r]; ml_sh[warp][head_base+r][1]=lrun[r]; }
  }
  __syncthreads();
  float wf[8];
  #pragma unroll
  for(int r=0;r<8;r++){
    int head=head_base+r;
    float M=-1e30f;
    #pragma unroll
    for(int w=0;w<4;w++) if(ml_sh[w][head][1]>0.f) M=fmaxf(M,ml_sh[w][head][0]);
    wf[r]=(lrun[r]>0.f && M>-1e29f)?__expf(mrun[r]-M):0.f;
  }
  #pragma unroll
  for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]*=wf[r];
  if(warp==0){
    #pragma unroll
    for(int t=0;t<8;t++) for(int r=0;r<8;r++) o_sh[(t*8+r)*32+lane]=O[t][r];
  }
  __syncthreads();
  for(int w=1;w<4;w++){
    if(warp==w){
      #pragma unroll
      for(int t=0;t<8;t++) for(int r=0;r<8;r++) o_sh[(t*8+r)*32+lane]+=O[t][r];
    }
    __syncthreads();
  }
  #pragma unroll
  for(int tt=0;tt<2;tt++){
    int t=warp*2+tt;
    #pragma unroll
    for(int r=0;r<8;r++){
      float val=o_sh[(t*8+r)*32+lane];
      int qb=kh*16+(head_base+r);
      pacc[((size_t)qb*64+bx)*128+t*16+ntok]=val;
    }
  }
  if(tid==0){
    #pragma unroll
    for(int h=0;h<16;h++){
      float M=-1e30f;
      #pragma unroll
      for(int w=0;w<4;w++) if(ml_sh[w][h][1]>0.f) M=fmaxf(M,ml_sh[w][h][0]);
      float L=0.f;
      #pragma unroll
      for(int w=0;w<4;w++){ float lw=ml_sh[w][h][1]; if(lw>0.f) L+=lw*__expf(ml_sh[w][h][0]-M); }
      int qb=kh*16+h;
      pml[((size_t)qb*64+bx)*2+0]=M; pml[((size_t)qb*64+bx)*2+1]=L;
    }
  }
}

// ---------------- combine: 512 threads (4 split-parts x 128 dims) per q head ----------------
__global__ void __launch_bounds__(128) muse_attn_wmma_combine_kernel(
        const float* __restrict__ pacc, const float* __restrict__ pml,
        const float* __restrict__ gate, float* __restrict__ out){
  __shared__ float sm[64], sl[64], sw[64];
  int qh=blockIdx.x, tid=threadIdx.x;
  int qb=qh;
  if(tid<64){
    sm[tid]=pml[((size_t)qb*64+tid)*2+0];
    sl[tid]=pml[((size_t)qb*64+tid)*2+1];
  }
  __syncthreads();
  if(tid==0){
    float M=-1e30f;
    #pragma unroll 4
    for(int b=0;b<64;b++) if(sl[b]>0.f) M=fmaxf(M,sm[b]);
    float L=0.f;
    #pragma unroll 4
    for(int b=0;b<64;b++) if(sl[b]>0.f) L+=sl[b]*__expf(sm[b]-M);
    float inv=(L>0.f)?(1.0f/L):0.f;
    #pragma unroll 4
    for(int b=0;b<64;b++) sw[b]=(sl[b]>0.f)?(__expf(sm[b]-M)*inv):0.f;
  }
  __syncthreads();
  const float* base=pacc+(size_t)qb*64*128+tid;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  for(int b=0;b<64;b+=4){
    a0=fmaf(base[(size_t)(b+0)*128],sw[b+0],a0);
    a1=fmaf(base[(size_t)(b+1)*128],sw[b+1],a1);
    a2=fmaf(base[(size_t)(b+2)*128],sw[b+2],a2);
    a3=fmaf(base[(size_t)(b+3)*128],sw[b+3],a3);
  }
  float acc=(a0+a1)+(a2+a3);
  float v=acc*0.00390625f;
  int oidx=qh*128+tid;
  float gv=gate[oidx];
  out[oidx]=v/(1.0f+__expf(-gv));
}

__global__ void __launch_bounds__(64) muse_attn_wmma_qprep_mr_kernel(
        const float* __restrict__ qraw, const float* __restrict__ inv_freq,
        _Float16* __restrict__ qh, _Float16* __restrict__ qlo,
        const int32_t* __restrict__ pos_ptr,
        int local, float eps, float qk_scale){
  int qhead=blockIdx.x, tok=blockIdx.y, d=threadIdx.x;
  int pos=*pos_ptr + tok;
  float x0=qraw[(size_t)tok*4096+(size_t)qhead*128+d];
  float x1=qraw[(size_t)tok*4096+(size_t)qhead*128+d+64];
  float ss=x0*x0+x1*x1;
  #pragma unroll
  for(int o=16;o>0;o>>=1) ss+=__shfl_xor(ss,o);
  __shared__ float red[2];
  int lane=d&31, warp=d>>5;
  if(lane==0) red[warp]=ss;
  __syncthreads();
  float inv=rsqrtf((red[0]+red[1])/128.0f+eps)*qk_scale;
  x0*=inv; x1*=inv;
  if(local){
    float freq=(float)pos*inv_freq[d];
    float c=cosf(freq), s=sinf(freq);
    float y0=x0*c-x1*s;
    float y1=x1*c+x0*s;
    x0=y0; x1=y1;
  }
  _Float16 h0=(_Float16)x0, h1=(_Float16)x1;
  qh[(size_t)tok*4096+(size_t)qhead*128+d]=h0;
  qh[(size_t)tok*4096+(size_t)qhead*128+d+64]=h1;
  qlo[(size_t)tok*4096+(size_t)qhead*128+d]=(_Float16)(x0-(float)h0);
  qlo[(size_t)tok*4096+(size_t)qhead*128+d+64]=(_Float16)(x1-(float)h1);
}

__global__ void __launch_bounds__(128) muse_attn_wmma_split_staged_mr_kernel(
        const _Float16* __restrict__ qh, const _Float16* __restrict__ qlo,
        const void* __restrict__ kcache, const void* __restrict__ vcache,
        const uint16_t* __restrict__ new_k, const uint16_t* __restrict__ new_v,
        float* __restrict__ pacc, float* __restrict__ pml,
        const int32_t* __restrict__ pos_ptr, int local, int kv_mode, int qsplit, int psplit){
  int bx=blockIdx.x, kh=blockIdx.y, tok=blockIdx.z;
  int tid=threadIdx.x, warp=tid>>5, lane=tid&31;
  const _Float16* qht=qh+(size_t)tok*4096;
  const _Float16* qlot=qlo+(size_t)tok*4096;
  size_t pml_tok=(size_t)tok*4096;
  size_t tok_p=(size_t)tok*262144;
  int pbase=*pos_ptr;
  int pos=pbase + tok;
  int nsel = local ? ((pos+1<2048)?(pos+1):2048) : (pos+1);
  if(nsel<0) nsel=0;
  int chunks=(nsel+15)>>4;
  int total_warps=gridDim.x*4;
  int bid=kh*gridDim.x+bx;
  if(bx*4>=chunks){
    if(tid<32){
      int h=tid>>1, isl=tid&1;
      pml[pml_tok+((size_t)(kh*16+h)*64+bx)*2+isl]=isl?0.f:-1e30f;
    }
    return;
  }
  __shared__ __align__(16) unsigned char sm_raw[22016];
  __shared__ float ml_sh[4][16][2];
  _Float16* v_base=(_Float16*)sm_raw;                 // 4*16*136 half = 17408 B
  _Float16* p_base=(_Float16*)(sm_raw+17408);         // 4*16*17 half = 2176 B
  _Float16* p2_base=(_Float16*)(sm_raw+19584);        // 4*16*17 half = 2176 B
  float* o_sh=(float*)sm_raw;                         // reuse 8192 B
  int head_base=(lane>>4)*8;
  float O[8][8];
  #pragma unroll
  for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]=0.f;
  float mrun[8], lrun[8];
  #pragma unroll
  for(int r=0;r<8;r++){ mrun[r]=-1e30f; lrun[r]=0.f; }
  int wid=bx*4+warp;
  int ntok=lane&15, half=lane>>4, half8=half*8;
  _Float16* v_sh=v_base+warp*(16*136);
  for(int chunk=wid; chunk<chunks; chunk+=total_warps){
    int base_i=chunk*16;
    w_f8 sc; sc[0]=sc[1]=sc[2]=sc[3]=sc[4]=sc[5]=sc[6]=sc[7]=0.f;
    int ii=base_i+ntok; bool valid=ii<nsel; int slot=0; int tokk=0;
    if(valid){ tokk=local?(pos-ii):ii; slot=local?(tokk&2047):tokk; }
    #pragma unroll
    for(int sl=0;sl<8;sl++){
      int dim0=sl*16+half8;
      size_t qoff=(size_t)(kh*16+(lane&15))*128+dim0;
      w_h8 qa=w_load_h8(qht+qoff);
      w_h8 qal; if(qsplit) qal=w_load_h8(qlot+qoff);
      w_h8 kb; kb[0]=kb[1]=kb[2]=kb[3]=kb[4]=kb[5]=kb[6]=kb[7]=0.f;
      if(valid){
        size_t off=((size_t)slot*2+kh)*128+dim0;
        if(kv_mode==0){
          const uint16_t* ksrc=(const uint16_t*)kcache+off;
          if(new_k!=nullptr && tokk>=pbase)
            ksrc=new_k+((size_t)(tokk-pbase)*2+kh)*128+dim0;
          uint4 u=*reinterpret_cast<const uint4*>(ksrc);
          const uint16_t* bb=(const uint16_t*)&u;
          #pragma unroll
          for(int r=0;r<8;r++) kb[r]=(_Float16)w_mb2f(bb[r]);
        } else {
          const float* kc=(const float*)kcache;
          #pragma unroll
          for(int r=0;r<8;r++) kb[r]=(_Float16)kc[off+r];
        }
      }
      sc=w_wmma(qa,kb,sc);
      if(qsplit) sc=w_wmma(qal,kb,sc);
    }
    float alpha[8], corr[8];
    #pragma unroll
    for(int r=0;r<8;r++){
      float s=sc[r]*0.08838834764831845f;
      if(!valid) s=-1e30f;
      float mx=s;
      mx=fmaxf(mx,__shfl_xor(mx,1)); mx=fmaxf(mx,__shfl_xor(mx,2));
      mx=fmaxf(mx,__shfl_xor(mx,4)); mx=fmaxf(mx,__shfl_xor(mx,8));
      float mn=fmaxf(mrun[r],mx);
      float cr=(lrun[r]>0.f)?__expf(mrun[r]-mn):0.f;
      float al=(valid && mn>-1e29f)?__expf(s-mn):0.f;
      if(lrun[r]<=0.f) al=(valid && mn>-1e29f)?__expf(s-mn):0.f;
      float sum=al;
      sum+=__shfl_xor(sum,1); sum+=__shfl_xor(sum,2); sum+=__shfl_xor(sum,4); sum+=__shfl_xor(sum,8);
      mrun[r]=mn; lrun[r]=lrun[r]*cr+sum; corr[r]=cr; alpha[r]=al;
    }
    #pragma unroll
    for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]*=corr[r];
    _Float16* p_sh=p_base+warp*(16*17);
    _Float16* p2_sh=p2_base+warp*(16*17);
    #pragma unroll
    for(int r=0;r<8;r++){
      float av=alpha[r]*256.0f;
      _Float16 hi=(_Float16)av;
      p_sh[(head_base+r)*17+ntok]=hi;
      if(psplit) p2_sh[(head_base+r)*17+ntok]=(_Float16)(av-(float)hi);
    }
    __syncwarp();
    w_h8 pa; w_h8 pa2;
    #pragma unroll
    for(int r=0;r<8;r++){
      int pi=(lane&15)*17+half8+r;
      pa[r]=p_sh[pi];
      if(psplit) pa2[r]=p2_sh[pi];
    }
    // stage V chunk coalesced (8 uint4 per lane)
    #pragma unroll
    for(int e=lane;e<256;e+=32){
      int t=e>>4, cchunk=e&15;
      int ii2=base_i+t;
      w_h8 vv; vv[0]=vv[1]=vv[2]=vv[3]=vv[4]=vv[5]=vv[6]=vv[7]=0.f;
      if(ii2<nsel){
        int tok2=local?(pos-ii2):ii2; int slot2=local?(tok2&2047):tok2;
        size_t off2=((size_t)slot2*2+kh)*128+cchunk*8;
        if(kv_mode==0){
          const uint16_t* vsrc=(const uint16_t*)vcache+off2;
          if(new_v!=nullptr && tok2>=pbase)
            vsrc=new_v+((size_t)(tok2-pbase)*2+kh)*128+cchunk*8;
          uint4 u=*reinterpret_cast<const uint4*>(vsrc);
          const uint16_t* bb=(const uint16_t*)&u;
          #pragma unroll
          for(int r=0;r<8;r++) vv[r]=(_Float16)w_mb2f(bb[r]);
        } else {
          const float* vc=(const float*)vcache;
          #pragma unroll
          for(int r=0;r<8;r++) vv[r]=(_Float16)vc[off2+r];
        }
      }
      _Float16* dst=v_sh+t*136+cchunk*8;
      #pragma unroll
      for(int r=0;r<8;r++) dst[r]=vv[r];
    }
    __syncwarp();
    #pragma unroll
    for(int tile=0;tile<8;tile++){
      w_h8 vb;
      int b_dim=lane&15;
      #pragma unroll
      for(int r=0;r<8;r++) vb[r]=v_sh[(half8+r)*136+tile*16+b_dim];
      w_f8 c;
      #pragma unroll
      for(int r=0;r<8;r++) c[r]=O[tile][r];
      c=w_wmma(pa,vb,c);
      if(psplit) c=w_wmma(pa2,vb,c);
      #pragma unroll
      for(int r=0;r<8;r++) O[tile][r]=c[r];
    }
    __syncwarp();
  }
  if(lane==0 || lane==16){
    #pragma unroll
    for(int r=0;r<8;r++){ ml_sh[warp][head_base+r][0]=mrun[r]; ml_sh[warp][head_base+r][1]=lrun[r]; }
  }
  __syncthreads();
  float wf[8];
  #pragma unroll
  for(int r=0;r<8;r++){
    int head=head_base+r;
    float M=-1e30f;
    #pragma unroll
    for(int w=0;w<4;w++) if(ml_sh[w][head][1]>0.f) M=fmaxf(M,ml_sh[w][head][0]);
    wf[r]=(lrun[r]>0.f && M>-1e29f)?__expf(mrun[r]-M):0.f;
  }
  #pragma unroll
  for(int t=0;t<8;t++) for(int r=0;r<8;r++) O[t][r]*=wf[r];
  if(warp==0){
    #pragma unroll
    for(int t=0;t<8;t++) for(int r=0;r<8;r++) o_sh[(t*8+r)*32+lane]=O[t][r];
  }
  __syncthreads();
  for(int w=1;w<4;w++){
    if(warp==w){
      #pragma unroll
      for(int t=0;t<8;t++) for(int r=0;r<8;r++) o_sh[(t*8+r)*32+lane]+=O[t][r];
    }
    __syncthreads();
  }
  #pragma unroll
  for(int tt=0;tt<2;tt++){
    int t=warp*2+tt;
    #pragma unroll
    for(int r=0;r<8;r++){
      float val=o_sh[(t*8+r)*32+lane];
      int qb=kh*16+(head_base+r);
      pacc[tok_p+((size_t)qb*64+bx)*128+t*16+ntok]=val;
    }
  }
  if(tid==0){
    #pragma unroll
    for(int h=0;h<16;h++){
      float M=-1e30f;
      #pragma unroll
      for(int w=0;w<4;w++) if(ml_sh[w][h][1]>0.f) M=fmaxf(M,ml_sh[w][h][0]);
      float L=0.f;
      #pragma unroll
      for(int w=0;w<4;w++){ float lw=ml_sh[w][h][1]; if(lw>0.f) L+=lw*__expf(ml_sh[w][h][0]-M); }
      int qb=kh*16+h;
      pml[pml_tok+((size_t)qb*64+bx)*2+0]=M; pml[pml_tok+((size_t)qb*64+bx)*2+1]=L;
    }
  }
}

__global__ void __launch_bounds__(128) muse_attn_wmma_combine_mr_kernel(
        const float* __restrict__ pacc, const float* __restrict__ pml,
        const float* __restrict__ gate, float* __restrict__ out){
  __shared__ float sm[64], sl[64], sw[64];
  int qh=blockIdx.x, tok=blockIdx.y, tid=threadIdx.x;
  size_t pml_tok=(size_t)tok*4096;
  size_t tok_p=(size_t)tok*262144;
  size_t off_tok=(size_t)tok*4096;
  int qb=qh;
  if(tid<64){
    sm[tid]=pml[pml_tok+((size_t)qb*64+tid)*2+0];
    sl[tid]=pml[pml_tok+((size_t)qb*64+tid)*2+1];
  }
  __syncthreads();
  if(tid==0){
    float M=-1e30f;
    #pragma unroll 4
    for(int b=0;b<64;b++) if(sl[b]>0.f) M=fmaxf(M,sm[b]);
    float L=0.f;
    #pragma unroll 4
    for(int b=0;b<64;b++) if(sl[b]>0.f) L+=sl[b]*__expf(sm[b]-M);
    float inv=(L>0.f)?(1.0f/L):0.f;
    #pragma unroll 4
    for(int b=0;b<64;b++) sw[b]=(sl[b]>0.f)?(__expf(sm[b]-M)*inv):0.f;
  }
  __syncthreads();
  const float* base=pacc+tok_p+(size_t)qb*64*128+tid;
  float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
  for(int b=0;b<64;b+=4){
    a0=fmaf(base[(size_t)(b+0)*128],sw[b+0],a0);
    a1=fmaf(base[(size_t)(b+1)*128],sw[b+1],a1);
    a2=fmaf(base[(size_t)(b+2)*128],sw[b+2],a2);
    a3=fmaf(base[(size_t)(b+3)*128],sw[b+3],a3);
  }
  float acc=(a0+a1)+(a2+a3);
  float v=acc*0.00390625f;
  
  float gv=gate[off_tok+(size_t)qh*128+tid];
  out[off_tok+(size_t)qh*128+tid]=v/(1.0f+__expf(-gv));
}


void muse_attn_wmma_mr_launch(torch::Tensor qraw, torch::Tensor gate,
        torch::Tensor kcache, torch::Tensor vcache, torch::Tensor inv_freq,
        torch::Tensor out, torch::Tensor pacc, torch::Tensor pml,
        torch::Tensor qh, torch::Tensor qlo, torch::Tensor pos_dev,
        int64_t local, int64_t kv_mode, double eps, double qk_scale,
        int64_t max_ctx, int64_t qsplit, int64_t psplit, int64_t MR){
  auto st=at::cuda::getCurrentCUDAStream().stream();
  int mr=(int)MR;
  dim3 gq(32,mr);
  muse_attn_wmma_qprep_mr_kernel<<<gq,64,0,st>>>(qraw.data_ptr<float>(),inv_freq.data_ptr<float>(),
      reinterpret_cast<_Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<_Float16*>(qlo.data_ptr<at::Half>()),pos_dev.data_ptr<int32_t>(),
      (int)local,(float)eps,(float)qk_scale);
  dim3 gs(64,2,mr);
  muse_attn_wmma_split_staged_mr_kernel<<<gs,128,0,st>>>(
      reinterpret_cast<const _Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<const _Float16*>(qlo.data_ptr<at::Half>()),
      (const void*)kcache.data_ptr(),(const void*)vcache.data_ptr(),
      nullptr, nullptr,
      pacc.data_ptr<float>(),pml.data_ptr<float>(),pos_dev.data_ptr<int32_t>(),
      (int)local,(int)kv_mode,(int)qsplit,(int)psplit);
  dim3 gc(32,mr);
  muse_attn_wmma_combine_mr_kernel<<<gc,128,0,st>>>(pacc.data_ptr<float>(),pml.data_ptr<float>(),
      gate.data_ptr<float>(),out.data_ptr<float>());
}

// exp165: lossless MR attention reading uncommitted new rows directly from new_k/new_v;
// callers defer KV cache commit to commit_mr_batch after verification (fixes local ring wrap).
void muse_attn_wmma_mr_v2_launch(torch::Tensor qraw, torch::Tensor gate,
        torch::Tensor kcache, torch::Tensor vcache, torch::Tensor new_k, torch::Tensor new_v,
        torch::Tensor inv_freq, torch::Tensor out, torch::Tensor pacc, torch::Tensor pml,
        torch::Tensor qh, torch::Tensor qlo, torch::Tensor pos_dev,
        int64_t local, int64_t kv_mode, double eps, double qk_scale,
        int64_t max_ctx, int64_t qsplit, int64_t psplit, int64_t MR){
  auto st=at::cuda::getCurrentCUDAStream().stream();
  int mr=(int)MR;
  dim3 gq(32,mr);
  muse_attn_wmma_qprep_mr_kernel<<<gq,64,0,st>>>(qraw.data_ptr<float>(),inv_freq.data_ptr<float>(),
      reinterpret_cast<_Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<_Float16*>(qlo.data_ptr<at::Half>()),pos_dev.data_ptr<int32_t>(),
      (int)local,(float)eps,(float)qk_scale);
  dim3 gs(64,2,mr);
  muse_attn_wmma_split_staged_mr_kernel<<<gs,128,0,st>>>(
      reinterpret_cast<const _Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<const _Float16*>(qlo.data_ptr<at::Half>()),
      (const void*)kcache.data_ptr(),(const void*)vcache.data_ptr(),
      (const uint16_t*)new_k.data_ptr(),(const uint16_t*)new_v.data_ptr(),
      pacc.data_ptr<float>(),pml.data_ptr<float>(),pos_dev.data_ptr<int32_t>(),
      (int)local,(int)kv_mode,(int)qsplit,(int)psplit);
  dim3 gc(32,mr);
  muse_attn_wmma_combine_mr_kernel<<<gc,128,0,st>>>(pacc.data_ptr<float>(),pml.data_ptr<float>(),
      gate.data_ptr<float>(),out.data_ptr<float>());
}

void muse_attn_wmma_qprep_launch(torch::Tensor qraw, torch::Tensor inv_freq, torch::Tensor qh, torch::Tensor qlo,
        torch::Tensor pos_dev, int64_t local, double eps, double qk_scale){
  auto st=at::cuda::getCurrentCUDAStream().stream();
  muse_attn_wmma_qprep_kernel<<<32,64,0,st>>>(qraw.data_ptr<float>(),inv_freq.data_ptr<float>(),
      reinterpret_cast<_Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<_Float16*>(qlo.data_ptr<at::Half>()),pos_dev.data_ptr<int32_t>(),
      (int)local,(float)eps,(float)qk_scale);
}
void muse_attn_wmma_split_launch(
        torch::Tensor qh, torch::Tensor qlo, torch::Tensor kcache, torch::Tensor vcache,
        torch::Tensor pacc, torch::Tensor pml, torch::Tensor pos_dev,
        int64_t local, int64_t kv_mode, int64_t max_ctx, int64_t variant, int64_t bx_override,
        int64_t qsplit, int64_t psplit){
  int bx=64;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(bx,2);
  if(variant==0)
    muse_attn_wmma_split_staged_kernel<<<grid,128,0,st>>>(
      reinterpret_cast<const _Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<const _Float16*>(qlo.data_ptr<at::Half>()),
      (const void*)kcache.data_ptr(),(const void*)vcache.data_ptr(),
      pacc.data_ptr<float>(),pml.data_ptr<float>(),pos_dev.data_ptr<int32_t>(),
      (int)local,(int)kv_mode,(int)qsplit,(int)psplit);
  else
    muse_attn_wmma_split_direct_kernel<<<grid,128,0,st>>>(
      reinterpret_cast<const _Float16*>(qh.data_ptr<at::Half>()),
      (const void*)kcache.data_ptr(),(const void*)vcache.data_ptr(),
      pacc.data_ptr<float>(),pml.data_ptr<float>(),pos_dev.data_ptr<int32_t>(),
      (int)local,(int)kv_mode);
}
void muse_attn_wmma_combine_launch(torch::Tensor pacc, torch::Tensor pml, torch::Tensor gate,
        torch::Tensor out, torch::Tensor pos_dev, int64_t local, int64_t bx){
  auto st=at::cuda::getCurrentCUDAStream().stream();
  muse_attn_wmma_combine_kernel<<<32,128,0,st>>>(pacc.data_ptr<float>(),pml.data_ptr<float>(),
      gate.data_ptr<float>(),out.data_ptr<float>());
}
void muse_attn_wmma_launch(
        torch::Tensor qraw, torch::Tensor gate, torch::Tensor kcache, torch::Tensor vcache,
        torch::Tensor inv_freq, torch::Tensor out, torch::Tensor pacc, torch::Tensor pml,
        torch::Tensor qh, torch::Tensor qlo, torch::Tensor pos_dev, int64_t local, int64_t kv_mode,
        double eps, double qk_scale, int64_t max_ctx, int64_t qsplit, int64_t psplit){
  int bx=64;
  auto st=at::cuda::getCurrentCUDAStream().stream();
  muse_attn_wmma_qprep_kernel<<<32,64,0,st>>>(qraw.data_ptr<float>(),inv_freq.data_ptr<float>(),
      reinterpret_cast<_Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<_Float16*>(qlo.data_ptr<at::Half>()),pos_dev.data_ptr<int32_t>(),
      (int)local,(float)eps,(float)qk_scale);
  dim3 grid(bx,2);
  muse_attn_wmma_split_staged_kernel<<<grid,128,0,st>>>(
      reinterpret_cast<const _Float16*>(qh.data_ptr<at::Half>()),
      reinterpret_cast<const _Float16*>(qlo.data_ptr<at::Half>()),
      (const void*)kcache.data_ptr(),(const void*)vcache.data_ptr(),
      pacc.data_ptr<float>(),pml.data_ptr<float>(),pos_dev.data_ptr<int32_t>(),
      (int)local,(int)kv_mode,(int)qsplit,(int)psplit);
  muse_attn_wmma_combine_kernel<<<32,128,0,st>>>(pacc.data_ptr<float>(),pml.data_ptr<float>(),
      gate.data_ptr<float>(),out.data_ptr<float>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("muse_attn_wmma_launch",&muse_attn_wmma_launch);
  m.def("muse_attn_wmma_split_launch",&muse_attn_wmma_split_launch);
  m.def("muse_attn_wmma_combine_launch",&muse_attn_wmma_combine_launch);
  m.def("muse_attn_wmma_qprep_launch",&muse_attn_wmma_qprep_launch);
  m.def("muse_attn_wmma_mr_launch",&muse_attn_wmma_mr_launch);
  m.def("muse_attn_wmma_mr_v2_launch",&muse_attn_wmma_mr_v2_launch);

}
