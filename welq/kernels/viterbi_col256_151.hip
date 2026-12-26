// WELQ V2-Col256 multi-BPW native gfx1201 HIP Viterbi encoder/decoder.
// exp124 upgrades: circular tail-biting (tb_mode 0=Z0, 1=WAVA_free, 2=TB_circ),
// multi-state-per-thread L<=12 (1024 threads x 2/4 states, compact traceback),
// fractional alternating-k rates (2.25=k4/5, 2.75=k5/6), T=64 Engram V2 trellis.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

constexpr int CT_T128 = 128;

template<int L,int K>
__device__ __forceinline__ void ct_step_fixed(const float* __restrict__ s_dp,
        const uint32_t* __restrict__ emit_u32, float x0,float x1,float w0,float w1,
        int s, float& best, int& bb, int& pred_out){
  constexpr int S=(1<<L); constexpr int MASK_S=S-1; constexpr int E=(1<<K);
  best=1e30f; bb=0;
  int predbase, ib;
  if constexpr(L>=K){
    int nb = s >> (L-K);
    predbase = ((s << K) & MASK_S);
    ib = (nb << L) | predbase;
  } else {
    predbase = 0;
    ib = (s << K);
  }
  const uint32_t* ep = emit_u32 + ib;
  for(int b=0; b<E; b+=4){
    uint4 raw = *reinterpret_cast<const uint4*>(ep + b);
    uint32_t raw4[4]={raw.x,raw.y,raw.z,raw.w};
    #pragma unroll
    for(int i=0;i<4;i++){
      int e=b+i;
      int pred;
      if constexpr(L>=K) pred = predbase | e; else pred = e & MASK_S;
      __half2 hw=*reinterpret_cast<const __half2*>(&raw4[i]);
      float2 ew=__half22float2(hw);
      float d0=x0-ew.x, d1=x1-ew.y;
      float c=s_dp[pred] + fmaf(w0,d0*d0,w1*d1*d1);
      if(c<best){ best=c; bb=e; }
    }
  }
  if constexpr(L>=K) pred_out = predbase | bb; else pred_out = bb & MASK_S;
}

template<int L,int K0,int K1>
__device__ __forceinline__ void ct_step_var(const float* __restrict__ s_dp,
        const uint32_t* __restrict__ emit_u32, float x0,float x1,float w0,float w1,
        int t, int s, float& best, int& bb, int& pred_out){
  if constexpr(K1==0){ ct_step_fixed<L,K0>(s_dp,emit_u32,x0,x1,w0,w1,s,best,bb,pred_out); }
  else { if(t&1) ct_step_fixed<L,K1>(s_dp,emit_u32,x0,x1,w0,w1,s,best,bb,pred_out);
         else   ct_step_fixed<L,K0>(s_dp,emit_u32,x0,x1,w0,w1,s,best,bb,pred_out); }
}

template<int L,int K0,int K1>
__device__ __forceinline__ void ct_recover(int t,int state,int edge,int& pred,int& sym,int& kt){
  if constexpr(K1==0) kt=K0; else kt=(t&1)?K1:K0;
  if constexpr(K1==0){
    if constexpr(L>=K0){
      sym = state >> (L-K0);
      pred = ((state << K0) & ((1<<L)-1)) | edge;
    } else {
      pred = edge & ((1<<L)-1);
      sym = ((state << (K0-L)) | (edge >> L)) & ((1<<K0)-1);
    }
  } else {
    // both fractional K values must be <= L
    int k = (t&1)?K1:K0;
    int maskS=(1<<L)-1;
    sym = state >> (L-k);
    pred = ((state << k) & maskS) | edge;
  }
}

template<int T,int L,int K0,int K1>
__device__ __forceinline__ int bitpos_step(int t){
  if constexpr(K1==0) return t*K0;
  else return (t>>1)*(K0+K1) + ((t&1)?K0:0);
}
template<int T,int L,int K0,int K1>
__host__ __device__ __forceinline__ constexpr int total_bits(){ return (K1==0)?(T*K0):((T/2)*(K0+K1)); }
template<int T,int L,int K0,int K1>
__host__ __device__ __forceinline__ constexpr int words_per_tile(){ return (total_bits<T,L,K0,K1>()+63)/64; }

template<int T,int L,int K0,int K1>
__host__ __device__ constexpr int ct_seg_v(){ constexpr int S=1<<L; return (S>1024)?8:16; }

__device__ __forceinline__ void write_bits(uint64_t* sw, int bitpos, uint32_t val, int width){
  int wi=bitpos>>6, off=bitpos&63;
  sw[wi] |= ((uint64_t)val) << off;
  if(off+width>64) sw[wi+1] |= ((uint64_t)val) >> (64-off);
}

__device__ __forceinline__ uint32_t extract_bits64(const uint64_t* w, int bitpos, int width){
  int wi=bitpos>>6, off=bitpos&63;
  uint64_t v=w[wi] >> off;
  if(off+width>64) v |= w[wi+1] << (64-off);
  return (uint32_t)(v & ((width==32)?0xFFFFFFFFu:((1u<<width)-1u)));
}

// ---------------- forward kernel ----------------
template<int T,int L,int K0,int K1>
__global__ void __launch_bounds__(1024) viterbi_exp_fwd(const float* __restrict__ X,
        const uint32_t* __restrict__ emit_u32, const float* __restrict__ Wts,
        float* __restrict__ snap, int32_t* __restrict__ end_state,
        int ntiles, int tb_mode, int Kc, int tile_base){
  constexpr int S=(1<<L); constexpr int MASK_L=S-1;
  constexpr int NTH=(S<32)?32:((S<1024)?S:1024);
  constexpr int SPT=(S>NTH)?(S/NTH):1;
  constexpr int SEG=ct_seg_v<T,L,K0,K1>(); constexpr int NSEG=T/SEG;
  __shared__ float s_dp[S];
  __shared__ uint16_t s_orig[S];
  __shared__ float s_m0[S];
  __shared__ float s_red_v[32];
  __shared__ int s_red_i[32];
  __shared__ int s_shared_int;
  int tile=blockIdx.x;
  int tid=threadIdx.x;
  int lane=tid&31, warp=tid>>5;
  constexpr int NWARPS=(NTH+31)/32;
  const float* xt = X + (size_t)(tile_base+tile)*2*T;
  const float* wt = Wts ? (Wts + (size_t)(tile_base+tile)*2*T) : nullptr;
  float* snap_t = snap + (size_t)tile*(NSEG+1)*S;
  float dp[SPT];
  uint16_t org[SPT];
  #pragma unroll
  for(int j=0;j<SPT;j++){
    int s=tid + j*NTH;
    float v=1e30f;
    if(tb_mode==0) v=(s==0)?0.f:1e30f;
    else v=(s<S)?0.f:1e30f;
    dp[j]=v; org[j]=(uint16_t)((s<S)?s:0);
  }
  // helper macro for a forward pass over T steps
#define FWD_BODY(WRITE_SNAP, TRACK_ORG) do { \
    for(int t=0;t<T;t++){ \
      if((WRITE_SNAP) && (t%SEG)==0){ \
        int seg=t/SEG; \
        _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) snap_t[((size_t)seg*S)+s]=dp[j]; } \
      } \
      _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S){ s_dp[s]=dp[j]; if(TRACK_ORG) s_orig[s]=org[j]; } } \
      __syncthreads(); \
      float x0=xt[2*t], x1=xt[2*t+1]; float w0=1.f,w1=1.f; \
      if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; } \
      _Pragma("unroll") for(int j=0;j<SPT;j++){ \
        int s=tid+j*NTH; \
        if(s<S){ float best; int bb,pred; \
          ct_step_var<L,K0,K1>(s_dp,emit_u32,x0,x1,w0,w1,t,s,best,bb,pred); \
          dp[j]=best; if(TRACK_ORG) org[j]=s_orig[pred]; \
        } \
      } \
      __syncthreads(); \
    } \
    _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S){ s_dp[s]=dp[j]; if(TRACK_ORG) s_orig[s]=org[j]; } } \
    __syncthreads(); \
  } while(0)

  // block argmin helper over valid/unmasked states held in local arrays
#define BLOCK_ARGMIN(OUTV, OUTI) do { \
    float lv=1e30f; int li=0x7fffffff; \
    _Pragma("unroll") for(int j=0;j<SPT;j++){ \
      int s=tid+j*NTH; \
      if(s<S && dp[j]<lv){ lv=dp[j]; li=s; } \
    } \
    for(int off=16;off>0;off>>=1){ \
      float ov=__shfl_xor(lv,off); int oi=__shfl_xor(li,off); \
      if(ov<lv || (ov==lv && oi<li)){ lv=ov; li=oi; } \
    } \
    if(lane==0){ s_red_v[warp]=lv; s_red_i[warp]=li; } \
    __syncthreads(); \
    if(tid<32){ \
      float v2=(tid<NWARPS)?s_red_v[tid]:1e30f; int i2=(tid<NWARPS)?s_red_i[tid]:0x7fffffff; \
      for(int off=16;off>0;off>>=1){ \
        float ov=__shfl_xor(v2,off); int oi=__shfl_xor(i2,off); \
        if(ov<v2 || (ov==v2 && oi<i2)){ v2=ov; i2=oi; } \
      } \
      if(tid==0){ s_red_v[0]=v2; s_red_i[0]=i2; } \
    } \
    __syncthreads(); \
    OUTV=s_red_v[0]; OUTI=s_red_i[0]; \
  } while(0)

  if(tb_mode==2){
    // pass 1 (exp125): uniform-zero wrap over the final K_wrap=32 steps only.
    // Since ceil(L/K)<=3 steps completely flushes the trellis state, the last
    // 32 steps (t=T-32..T-1) give circular boundary metrics m0 at 32/128 cost
    // instead of a full second pass (16-step failed the 0.015 dB tolerance; see exp125).
    constexpr int K_WRAP=(T==128)?32:T; // T=128 matrix wrap; preserve T=64 Engram full wrap bit-compatibility
    for(int t=T-K_WRAP;t<T;t++){
      _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) s_dp[s]=dp[j]; }
      __syncthreads();
      float x0=xt[2*t], x1=xt[2*t+1]; float w0=1.f,w1=1.f;
      if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; }
      _Pragma("unroll") for(int j=0;j<SPT;j++){
        int s=tid+j*NTH;
        if(s<S){ float best; int bb,pred;
          ct_step_var<L,K0,K1>(s_dp,emit_u32,x0,x1,w0,w1,t,s,best,bb,pred);
          dp[j]=best;
        }
      }
      __syncthreads();
    }
    // min over final metrics
    float lv=1e30f;
    #pragma unroll
    for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S && dp[j]<lv) lv=dp[j]; }
    for(int off=16;off>0;off>>=1) lv=fminf(lv,__shfl_xor(lv,off));
    if(lane==0) s_red_v[warp]=lv;
    __syncthreads();
    if(tid<32){
      float v2=(tid<NWARPS)?s_red_v[tid]:1e30f;
      for(int off=16;off>0;off>>=1) v2=fminf(v2,__shfl_xor(v2,off));
      if(tid==0) s_red_v[0]=v2;
    }
    __syncthreads();
    float mn=s_red_v[0];
    #pragma unroll
    for(int j=0;j<SPT;j++){ int s=tid+j*NTH; dp[j]-=mn; if(s<S) s_m0[s]=dp[j]; org[j]=(uint16_t)(tid+j*NTH); }
    __syncthreads();
    // pass 2: warm-start + origin tracking + snapshots
    FWD_BODY(true,true);
    // select globally best fixed point s_orig[s]==s by true closed-path cost s_dp[s]-s_m0[s]
    float fv=1e30f; int fi=0x7fffffff;
    #pragma unroll
    for(int j=0;j<SPT;j++){
      int s=tid+j*NTH;
      if(s<S && (int)s_orig[s]==s){
        float tc=s_dp[s]-s_m0[s];
        if(tc<fv || (tc==fv && s<fi)){ fv=tc; fi=s; }
      }
    }
    for(int off=16;off>0;off>>=1){
      float ov=__shfl_xor(fv,off); int oi=__shfl_xor(fi,off);
      if(ov<fv || (ov==fv && oi<fi)){ fv=ov; fi=oi; }
    }
    if(lane==0){ s_red_v[warp]=fv; s_red_i[warp]=fi; }
    __syncthreads();
    if(tid<32){
      float v2=(tid<NWARPS)?s_red_v[tid]:1e30f; int i2=(tid<NWARPS)?s_red_i[tid]:0x7fffffff;
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_xor(v2,off); int oi=__shfl_xor(i2,off);
        if(ov<v2 || (ov==v2 && oi<i2)){ v2=ov; i2=oi; }
      }
      if(tid==0){ s_red_v[0]=v2; s_red_i[0]=i2; }
    }
    __syncthreads();
    int chosen=s_red_i[0];
    if(chosen>=S || chosen==0x7fffffff){
      // exact WAVA2 closure fallback: constrained start=end from best pass-2 end state origin
      float bv=1e30f; int ei=0x7fffffff;
      #pragma unroll
      for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S && s_dp[s]<bv){ bv=s_dp[s]; ei=s; } }
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_xor(bv,off); int oi=__shfl_xor(ei,off);
        if(ov<bv || (ov==bv && oi<ei)){ bv=ov; ei=oi; }
      }
      if(lane==0){ s_red_v[warp]=bv; s_red_i[warp]=ei; }
      __syncthreads();
      if(tid<32){
        float v2=(tid<NWARPS)?s_red_v[tid]:1e30f; int i2=(tid<NWARPS)?s_red_i[tid]:0x7fffffff;
        for(int off=16;off>0;off>>=1){
          float ov=__shfl_xor(v2,off); int oi=__shfl_xor(i2,off);
          if(ov<v2 || (ov==v2 && oi<i2)){ v2=ov; i2=oi; }
        }
        if(tid==0){ s_red_v[0]=v2; s_red_i[0]=i2; }
      }
      __syncthreads();
      int e2=s_red_i[0]; int s0=(int)s_orig[e2];
      #pragma unroll
      for(int j=0;j<SPT;j++){ int s=tid+j*NTH; dp[j]=(s==s0)?0.f:1e30f; }
      __syncthreads();
      FWD_BODY(true,false);
      chosen=s0;
    }
    if(tid==0) end_state[tile]=chosen;
  } else {
    bool write_snap=true;
    bool track=false;
    // Z0 or WAVA: single uniform/zero-start forward pass
    FWD_BODY(true,false);
    (void)write_snap; (void)track;
    float bv; int bi;
    BLOCK_ARGMIN(bv,bi);
    if(tid==0) end_state[tile]=(bi==0x7fffffff)?0:bi;
  }
  #undef BLOCK_ARGMIN
  #undef FWD_BODY
  // store final snapshot at seg=NSEG for non-TB? TB pass2 also needs final snapshot? backward only uses snapshots at segment starts; final not needed; but write for consistency
  if(tb_mode!=2){
    if(tid==0){
      // final snapshot written lazily by backward? write now
    }
  }
  // write final dp to final snapshot slot
  #pragma unroll
  for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) snap_t[(size_t)NSEG*S+s]=dp[j]; }
  __syncthreads();
}

// ---------------- backward traceback kernel ----------------
template<int T,int L,int K0,int K1>
__global__ void __launch_bounds__(1024) viterbi_exp_bwd(const float* __restrict__ X,
        const uint32_t* __restrict__ emit_u32, const float* __restrict__ Wts,
        const float* __restrict__ snap, const int32_t* __restrict__ end_state,
        int64_t* __restrict__ words, int32_t* __restrict__ start_states,
        int ntiles, int tile_base){
  constexpr int S=(1<<L); constexpr int MASK_L=S-1;
  constexpr int NTH=(S<32)?32:((S<1024)?S:1024);
  constexpr int SPT=(S>NTH)?(S/NTH):1;
  constexpr int SEG=ct_seg_v<T,L,K0,K1>(); constexpr int NSEG=T/SEG;
  constexpr int NW=words_per_tile<T,L,K0,K1>();
  __shared__ float s_dp[S];
  __shared__ uint8_t s_bp[SEG*S];
  __shared__ uint64_t s_words[16];
  __shared__ int s_state;
  int tile=blockIdx.x; int tid=threadIdx.x;
  const float* xt = X + (size_t)(tile_base+tile)*2*T;
  const float* wt = Wts ? (Wts + (size_t)(tile_base+tile)*2*T) : nullptr;
  const float* snap_t = snap + (size_t)tile*(NSEG+1)*S;
  if(tid==0){
    for(int i=0;i<NW;i++) s_words[i]=0;
    s_state=end_state[tile];
  }
  __syncthreads();
  float dp[SPT];
  for(int seg=NSEG-1; seg>=0; seg--){
    int t0=seg*SEG, t1=t0+SEG;
    #pragma unroll
    for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) dp[j]=snap_t[(size_t)seg*S+s]; }
    for(int t=t0;t<t1;t++){
      #pragma unroll
      for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) s_dp[s]=dp[j]; }
      __syncthreads();
      float x0=xt[2*t], x1=xt[2*t+1]; float w0=1.f,w1=1.f;
      if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; }
      #pragma unroll
      for(int j=0;j<SPT;j++){
        int s=tid+j*NTH;
        if(s<S){ float best; int bb,pred;
          ct_step_var<L,K0,K1>(s_dp,emit_u32,x0,x1,w0,w1,t,s,best,bb,pred);
          s_bp[(size_t)(t-t0)*S+s]=(uint8_t)bb; dp[j]=best;
        }
      }
      __syncthreads();
    }
    if(tid==0){
      int state=s_state;
      for(int t=t1-1;t>=t0;t--){
        int edge=(int)s_bp[(size_t)(t-t0)*S+state];
        int pred,sym,kt;
        ct_recover<L,K0,K1>(t,state,edge,pred,sym,kt);
        write_bits(s_words,bitpos_step<T,L,K0,K1>(t), (uint32_t)sym, kt);
        state=pred;
      }
      s_state=state;
    }
    __syncthreads();
  }
  if(tid==0){
    int64_t* wp=words + (size_t)(tile_base+tile)*NW;
    for(int i=0;i<NW;i++) wp[i]=(int64_t)s_words[i];
    if(start_states) start_states[tile_base+tile]=s_state;
  }
}

// ---------------- decode points kernel ----------------
template<int T,int L,int K0,int K1>
__global__ void __launch_bounds__(256) viterbi_exp_decode(const int64_t* __restrict__ words,
        const uint32_t* __restrict__ emit_u32, float* __restrict__ out,
        const int32_t* __restrict__ start_states, int ntiles, int tb_mode){
  int tile=blockIdx.x*blockDim.x+threadIdx.x;
  if(tile>=ntiles) return;
  constexpr int S=(1<<L); constexpr int MASK_L=S-1;
  constexpr int NW=words_per_tile<T,L,K0,K1>();
  constexpr int TBITS=total_bits<T,L,K0,K1>();
  const uint64_t* w=(const uint64_t*)(words + (size_t)tile*NW);
  int state=0;
  if(tb_mode==2){
    int tail=TBITS-L;
    state=(int)extract_bits64(w,tail,L) & MASK_L;
  } else if(tb_mode==1 && start_states){
    state=start_states[tile];
  }
  float* o=out + (size_t)tile*2*T;
  for(int t=0;t<T;t++){
    int kt=(K1==0)?K0:((t&1)?K1:K0);
    uint32_t nb=extract_bits64(w,bitpos_step<T,L,K0,K1>(t),kt);
    uint32_t W=(uint32_t)state | (nb << L);
    uint32_t raw=emit_u32[W];
    __half2 hw=*reinterpret_cast<const __half2*>(&raw);
    float2 ew=__half22float2(hw);
    o[2*t]=ew.x; o[2*t+1]=ew.y;
    state=(int)((W >> kt) & (uint32_t)MASK_L);
  }
}

// ---------------- host launchers ----------------
template<int T,int L,int K0,int K1>
void launch_cfg(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor Wts, torch::Tensor words,
                torch::Tensor start_states, int tb_mode, int Kc){
  int ntiles=(int)X.size(0);
  constexpr int S=1<<L; constexpr int NTH=(S<32)?32:((S<1024)?S:1024);
  constexpr int SEG=ct_seg_v<T,L,K0,K1>(); constexpr int NSEG=T/SEG;
  constexpr int NW=words_per_tile<T,L,K0,K1>();
  auto opts=torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
  // memory budget for snapshots: ~1.5 GiB
  size_t per_tile=(size_t)(NSEG+1)*S*sizeof(float);
  int max_chunk=(int)((size_t)(1600ULL*1024*1024) / (per_tile?per_tile:1));
  if(max_chunk<256) max_chunk=256;
  if(max_chunk>ntiles) max_chunk=ntiles;
  torch::Tensor snap=torch::empty({(int64_t)max_chunk*(NSEG+1)*S},opts);
  torch::Tensor end=torch::empty({max_chunk},opts.dtype(torch::kInt32));
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  const float* wp=Wts.numel()>0 ? Wts.data_ptr<float>() : nullptr;
  int32_t* sp=start_states.numel()>=ntiles ? start_states.data_ptr<int32_t>() : nullptr;
  for(int base=0; base<ntiles; base+=max_chunk){
    int cnt=(ntiles-base<max_chunk)?(ntiles-base):max_chunk;
    viterbi_exp_fwd<T,L,K0,K1><<<cnt,NTH,0,stream>>>(X.data_ptr<float>(),emit_u32.data_ptr<uint32_t>(),
        wp,snap.data_ptr<float>(),end.data_ptr<int32_t>(),cnt,tb_mode,Kc,base);
    viterbi_exp_bwd<T,L,K0,K1><<<cnt,NTH,0,stream>>>(X.data_ptr<float>(),emit_u32.data_ptr<uint32_t>(),
        wp,snap.data_ptr<float>(),end.data_ptr<int32_t>(),(int64_t*)words.data_ptr<int64_t>(),
        sp,cnt,base);
  }
}

void launch_viterbi_mode(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor Wts, torch::Tensor words,
                         torch::Tensor start_states, int64_t k_, int64_t k2_, int64_t L_, int64_t T_,
                         int64_t tb_mode, int64_t Kc){
  int k=(int)k_, k2=(int)k2_, L=(int)L_, T=(int)T_;
  #define DISP(T_,L_,K_,K2_) if(T==T_ && L==L_ && k==K_ && k2==K2_){ launch_cfg<T_,L_,K_,K2_>(X,emit_u32,Wts,words,start_states,(int)tb_mode,(int)Kc); return; }
  // fixed T128
  DISP(128,11,3,0)
  DISP(128,10,4,0) DISP(128,11,4,0) DISP(128,12,4,0)
  DISP(128,9,5,0)  DISP(128,10,5,0)
  DISP(128,8,6,0)  DISP(128,9,6,0)  DISP(128,10,6,0)
  DISP(128,8,7,0)
  DISP(128,8,8,0)  DISP(128,9,8,0)
  DISP(128,10,4,5) DISP(128,10,5,6)
  // Engram V2 T64
  DISP(64,4,8,0) DISP(64,5,8,0) DISP(64,6,8,0)
  // exp139/140 Col128 (T=64) matrix rates 2.0/2.5/2.75/3.0/3.5/4.0
  DISP(64,10,4,0) DISP(64,10,4,5) DISP(64,9,5,0) DISP(64,10,5,6) DISP(64,8,6,0) DISP(64,8,7,0) DISP(64,8,8,0)
  // exp151 Col128 (T=64) smooth low rates 1.5 (k=3,L=11) and fractional 1.75 (k=3/4,L=11)
  DISP(64,11,3,0) DISP(64,11,3,4)
  #undef DISP
  TORCH_CHECK(false,"unsupported (T,L,k,k2)",T,L,k,k2);
}

void launch_viterbi_multi(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor Wts, torch::Tensor words,
                          int64_t k_, int64_t L_, int64_t block256){
  auto st=torch::empty({0},torch::TensorOptions().dtype(torch::kInt32).device(X.device()));
  launch_viterbi_mode(X,emit_u32,Wts,words,st,k_,0,L_,128,0,1);
  (void)block256;
}

void launch_decode_multi2(torch::Tensor words, torch::Tensor emit_u32, torch::Tensor out,
                          torch::Tensor start_states, int64_t k_, int64_t k2_, int64_t L_, int64_t T_,
                          int64_t tb_mode){
  int ntiles=(int)words.size(0); int k=(int)k_,k2=(int)k2_,L=(int)L_,T=(int)T_;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  int blocks=(ntiles+255)/256;
  int32_t* sp=start_states.numel()>=ntiles ? start_states.data_ptr<int32_t>() : nullptr;
  #define DISP(T_,L_,K_,K2_) if(T==T_ && L==L_ && k==K_ && k2==K2_){ viterbi_exp_decode<T_,L_,K_,K2_><<<blocks,256,0,stream>>>((const int64_t*)words.data_ptr<int64_t>(),emit_u32.data_ptr<uint32_t>(),out.data_ptr<float>(),sp,ntiles,(int)tb_mode); return; }
  DISP(128,11,3,0)
  DISP(128,10,4,0) DISP(128,11,4,0) DISP(128,12,4,0)
  DISP(128,9,5,0)  DISP(128,10,5,0)
  DISP(128,8,6,0)  DISP(128,9,6,0)  DISP(128,10,6,0)
  DISP(128,8,7,0)
  DISP(128,8,8,0)  DISP(128,9,8,0)
  DISP(128,10,4,5) DISP(128,10,5,6)
  DISP(64,4,8,0) DISP(64,5,8,0) DISP(64,6,8,0)
  // exp139/140 Col128 (T=64) matrix rates 2.0/2.5/2.75/3.0/3.5/4.0
  DISP(64,10,4,0) DISP(64,10,4,5) DISP(64,9,5,0) DISP(64,10,5,6) DISP(64,8,6,0) DISP(64,8,7,0) DISP(64,8,8,0)
  // exp151 Col128 (T=64) smooth low rates 1.5 and 1.75
  DISP(64,11,3,0) DISP(64,11,3,4)
  #undef DISP
  TORCH_CHECK(false,"unsupported decode (T,L,k,k2)",T,L,k,k2);
}

void launch_decode_multi(torch::Tensor words, torch::Tensor emit_u32, torch::Tensor out, int64_t k_, int64_t L_){
  for(int64_t dummy=0; dummy<1; dummy++){}
  auto st=torch::empty({0},torch::TensorOptions().dtype(torch::kInt32).device(words.device()));
  launch_decode_multi2(words,emit_u32,out,st,k_,0,L_,128,0);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_viterbi_multi",&launch_viterbi_multi,"multi-BPW Col256 HIP Viterbi encode (Z0)");
  m.def("launch_viterbi_mode",&launch_viterbi_mode,"exp124 Viterbi encode with tb_mode/Kc/T/frac");
  m.def("launch_decode_multi",&launch_decode_multi,"multi-BPW Col256 decode");
  m.def("launch_decode_multi2",&launch_decode_multi2,"exp124 decode with tb_mode/T/frac");
}
