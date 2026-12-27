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


// ================= optimized Col256 encoder (packed-key argmin + coalesced emit) =================
template<int L,int K>
__device__ __forceinline__ void ct_step_key_h2(const float* __restrict__ s_dp,
        const uint32_t* __restrict__ emitG, __half2 xh, __half2 wh,
        int s, float& best, int& bb, int& pred_out){
  static_assert(L>=K, "key fast path requires L>=K");
  constexpr int S=(1<<L); constexpr int MASK_S=S-1; constexpr int E=(1<<K);
  constexpr uint32_t EB=(uint32_t)(E-1);
  constexpr uint32_t KMASK=~(EB);
  uint32_t bestkey=0xFFFFFFFFu;
  int predbase=((s << K) & MASK_S);
  const uint32_t* ep=emitG + s*4;
  #pragma unroll
  for(int b=0;b<E;b+=4){
    uint4 raw=*reinterpret_cast<const uint4*>(ep + (size_t)(b>>2)*(size_t)S*4);
    uint32_t raw4[4]={raw.x,raw.y,raw.z,raw.w};
    int pp=predbase+b;
    float4 p4=*reinterpret_cast<const float4*>(s_dp + pp + (((pp)>>5)<<2));
    float pv[4]={p4.x,p4.y,p4.z,p4.w};
    #pragma unroll
    for(int i=0;i<4;i++){
      int e=b+i;
      __half2 hw=*reinterpret_cast<const __half2*>(&raw4[i]);
      __half2 d=__hsub2(xh,hw);
      __half2 sq=__hmul2(d,d);
      float c=__builtin_amdgcn_fdot2(wh,sq,pv[i],false);
      uint32_t key=(__float_as_uint(c) & KMASK) | (uint32_t)e;
      bestkey=min(bestkey,key);
    }
  }
  bb=(int)(bestkey & EB);
  best=__uint_as_float(bestkey & KMASK);
  pred_out=predbase | bb;
}

template<int T,int L,int K0>
__global__ void __launch_bounds__(1024) viterbi_exp_fwd_opt(const float* __restrict__ X,
        const uint32_t* __restrict__ emitG, const float* __restrict__ Wts,
        uint8_t* __restrict__ bp, int32_t* __restrict__ end_state,
        int ntiles, int tb_mode, int Kc, int tile_base){
  static_assert(K0<=6 && L>=K0, "opt dispatch");
  constexpr int S=(1<<L); constexpr int MASK_L=S-1;
  constexpr int NTH=(S<32)?32:((S<1024)?S:1024);
  constexpr int SPT=(S>NTH)?(S/NTH):1;
  constexpr int PAD=(((S+31)/32)*4);
  constexpr int SW=S+PAD;
  constexpr int E=(1<<K0);
  __shared__ float s_dp[SW];
  __shared__ uint16_t s_orig[SW];
  __shared__ float s_m0[S];
  __shared__ float s_red_v[32];
  __shared__ int s_red_i[32];
  int tile=blockIdx.x;
  int tid=threadIdx.x;
  int lane=tid&31, warp=tid>>5;
  constexpr int NWARPS=(NTH+31)/32;
  const float* xt=X + (size_t)(tile_base+tile)*2*T;
  const float* wt=Wts ? (Wts + (size_t)(tile_base+tile)*2*T) : nullptr;
  float dp[SPT]; uint16_t org[SPT];
  #pragma unroll
  for(int j=0;j<SPT;j++){
    int s=tid+j*NTH;
    float v;
    if(tb_mode==0) v=(s==0)?0.f:1e30f; else v=0.f;
    dp[j]=v; org[j]=(uint16_t)((s<S)?s:0);
  }
#define FWD_BODY(WRITE_SNAP, TRACK_ORG) do { \
    for(int t=0;t<T;t++){ \
      _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S){ s_dp[s + (((s)>>5)<<2)]=dp[j]; if(TRACK_ORG) s_orig[s + (((s)>>5)<<2)]=org[j]; } } \
      __syncthreads(); \
      float x0=xt[2*t], x1=xt[2*t+1]; float w0=1.f,w1=1.f; \
      if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; } \
      __half2 xh=__floats2half2_rn(x0,x1); \
      __half2 wh=__floats2half2_rn(w0,w1); \
      _Pragma("unroll") for(int j=0;j<SPT;j++){ \
        int s=tid+j*NTH; \
        if(s<S){ float best; int bb,pred; \
          ct_step_key_h2<L,K0>(s_dp,emitG,xh,wh,s,best,bb,pred); \
          dp[j]=best; \
          if(TRACK_ORG) org[j]=s_orig[pred + (((pred)>>5)<<2)]; \
          if(WRITE_SNAP) bp[(size_t)tile*(size_t)T*S + (size_t)t*S + s]=(uint8_t)bb; \
        } \
      } \
      __syncthreads(); \
    } \
    _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S){ s_dp[s + (((s)>>5)<<2)]=dp[j]; if(TRACK_ORG) s_orig[s + (((s)>>5)<<2)]=org[j]; } } \
    __syncthreads(); \
  } while(0)
#define BLOCK_ARGMIN_OPT(OUTV, OUTI) do { \
    float lv=1e30f; int li=0x7fffffff; \
    _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S && dp[j]<lv){ lv=dp[j]; li=s; } } \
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
    constexpr int K_WRAP=(T==128)?32:T;
    for(int t=T-K_WRAP;t<T;t++){
      _Pragma("unroll") for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) s_dp[s + (((s)>>5)<<2)]=dp[j]; }
      __syncthreads();
      float x0=xt[2*t], x1=xt[2*t+1]; float w0=1.f,w1=1.f;
      if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; }
      __half2 xh=__floats2half2_rn(x0,x1);
      __half2 wh=__floats2half2_rn(w0,w1);
      _Pragma("unroll") for(int j=0;j<SPT;j++){
        int s=tid+j*NTH;
        if(s<S){ float best; int bb,pred;
          ct_step_key_h2<L,K0>(s_dp,emitG,xh,wh,s,best,bb,pred);
          dp[j]=best;
        }
      }
      __syncthreads();
    }
    float lv=1e30f;
    #pragma unroll
    for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S) lv=fminf(lv,dp[j]); }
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
    for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S){ dp[j]-=mn; s_m0[s]=dp[j]; org[j]=(uint16_t)s; } }
    __syncthreads();
    FWD_BODY(true,true);
    float fv=1e30f; int fi=0x7fffffff;
    #pragma unroll
    for(int j=0;j<SPT;j++){
      int s=tid+j*NTH;
      if(s<S && (int)s_orig[s + (((s)>>5)<<2)]==s){
        float tc=s_dp[s + (((s)>>5)<<2)]-s_m0[s];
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
      float lv2=1e30f; int li2=0x7fffffff;
      #pragma unroll
      for(int j=0;j<SPT;j++){ int s=tid+j*NTH; if(s<S){ float v=s_dp[s + (((s)>>5)<<2)]; if(v<lv2){ lv2=v; li2=s; } } }
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_xor(lv2,off); int oi=__shfl_xor(li2,off);
        if(ov<lv2 || (ov==lv2 && oi<li2)){ lv2=ov; li2=oi; }
      }
      if(lane==0){ s_red_v[warp]=lv2; s_red_i[warp]=li2; }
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
      int e2=s_red_i[0];
      int s0=(int)s_orig[e2 + (((e2)>>5)<<2)];
      #pragma unroll
      for(int j=0;j<SPT;j++){ int s=tid+j*NTH; dp[j]=(s==s0)?0.f:1e30f; }
      __syncthreads();
      FWD_BODY(true,false);
      chosen=s0;
    }
    if(tid==0) end_state[tile]=chosen;
  } else {
    FWD_BODY(true,false);
    float bv; int bi;
    BLOCK_ARGMIN_OPT(bv,bi);
    if(tid==0) end_state[tile]=(bi==0x7fffffff)?0:bi;
  }
  #undef BLOCK_ARGMIN_OPT
  #undef FWD_BODY
  __syncthreads();
}

template<int T,int L,int K0>
__global__ void __launch_bounds__(128) viterbi_exp_bwd_opt(
        const uint8_t* __restrict__ bp, int64_t* __restrict__ words,
        int32_t* __restrict__ start_states, const int32_t* __restrict__ end_state,
        int ntiles, int tile_base){
  constexpr int S=(1<<L); constexpr int MASK_L=S-1;
  constexpr int NW=words_per_tile<T,L,K0,0>();
  __shared__ uint64_t s_words[128*16];
  int lane=threadIdx.x;
  int tile=(int)blockIdx.x*128+lane;
  if(tile>=ntiles) return;
  uint64_t* sw=s_words+(size_t)lane*16;
  for(int i=0;i<NW;i++) sw[i]=0;
  int state=end_state[tile];
  for(int t=T-1;t>=0;t--){
    int edge=(int)bp[(size_t)tile*(size_t)T*S+(size_t)t*S+state];
    int pred,sym,kt;
    ct_recover<L,K0,0>(t,state,edge,pred,sym,kt);
    write_bits(sw,bitpos_step<T,L,K0,0>(t),(uint32_t)sym,kt);
    state=pred;
  }
  int64_t* wp=words+(size_t)(tile_base+tile)*NW;
  for(int i=0;i<NW;i++) wp[i]=(int64_t)sw[i];
  if(start_states) start_states[tile_base+tile]=state;
}

template<int T,int L,int K0>
void launch_cfg_opt(torch::Tensor X, torch::Tensor emitG, torch::Tensor Wts, torch::Tensor words,
                    torch::Tensor start_states, int tb_mode, int Kc){
  int ntiles=(int)X.size(0);
  constexpr int S=1<<L; constexpr int NTH=(S<32)?32:((S<1024)?S:1024);
  constexpr int NW=words_per_tile<T,L,K0,0>();
  auto opts_b=torch::TensorOptions().dtype(torch::kUInt8).device(X.device());
  auto opts=torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
  size_t per_tile=(size_t)T*S;
  int max_chunk=(int)((size_t)(512ULL*1024*1024)/(per_tile?per_tile:1));
  if(max_chunk<256) max_chunk=256;
  if(max_chunk>ntiles) max_chunk=ntiles;
  torch::Tensor bp=torch::empty({(int64_t)max_chunk*T*S},opts_b);
  torch::Tensor end=torch::empty({max_chunk},opts.dtype(torch::kInt32));
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  const float* wp=Wts.numel()>0 ? Wts.data_ptr<float>() : nullptr;
  int32_t* sp=start_states.numel()>=ntiles ? start_states.data_ptr<int32_t>() : nullptr;
  for(int base=0;base<ntiles;base+=max_chunk){
    int cnt=(ntiles-base<max_chunk)?(ntiles-base):max_chunk;
    viterbi_exp_fwd_opt<T,L,K0><<<cnt,NTH,0,stream>>>(X.data_ptr<float>(),emitG.data_ptr<uint32_t>(),
        wp,bp.data_ptr<uint8_t>(),end.data_ptr<int32_t>(),cnt,tb_mode,Kc,base);
    int nb=(cnt+127)/128;
    viterbi_exp_bwd_opt<T,L,K0><<<nb,128,0,stream>>>(bp.data_ptr<uint8_t>(),
        (int64_t*)words.data_ptr<int64_t>(),sp,end.data_ptr<int32_t>(),cnt,base);
  }
}

void launch_viterbi_mode_g4(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor emitG,
        torch::Tensor Wts, torch::Tensor words, torch::Tensor start_states,
        int64_t k_, int64_t k2_, int64_t L_, int64_t T_, int64_t tb_mode, int64_t Kc){
  int k=(int)k_, k2=(int)k2_, L=(int)L_, T=(int)T_;
  TORCH_CHECK(k2==0 && T==128 && L>=k && k<=6, "launch_viterbi_mode_g4 unsupported config");
  #define DISP_OPT(L_,K_) if(L==L_ && k==K_){ launch_cfg_opt<128,L_,K_>(X,emitG,Wts,words,start_states,(int)tb_mode,(int)Kc); return; }
  DISP_OPT(11,3)
  DISP_OPT(10,4) DISP_OPT(11,4) DISP_OPT(12,4)
  DISP_OPT(9,5) DISP_OPT(10,5)
  DISP_OPT(8,6) DISP_OPT(9,6) DISP_OPT(10,6)
  #undef DISP_OPT
  TORCH_CHECK(false,"unsupported g4 opt config",L,k);
}
template<int K>
__global__ void pack_col256_kernel(const uint64_t* __restrict__ words,
        uint32_t* __restrict__ out, int64_t B, int64_t N){
  int64_t idx=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  int64_t ncg=N>>3;
  int64_t total=B*ncg*32;
  if(idx>=total) return;
  int lane=(int)(idx&31);
  int64_t tmp=idx>>5;
  int64_t b=tmp/ncg;
  int64_t cg=tmp-b*ncg;
  constexpr int BP=4*K;
  const int bit=lane*BP;
  const int wi=bit>>6;
  const int off=bit&63;
  constexpr int NW=2*K;
  const uint64_t mask=(BP==32)?0xFFFFFFFFull:((1ull<<BP)-1ull);
  uint32_t ow[K];
  #pragma unroll
  for(int i=0;i<K;i++) ow[i]=0;
  #pragma unroll
  for(int c=0;c<8;c++){
    int64_t col=cg*8+c;
    const uint64_t* w=words+(b*N+col)*NW;
    uint64_t v=w[wi]>>off;
    if(off && wi+1<NW) v |= w[wi+1] << (64-off);
    v &= mask;
    const int bpos=c*BP;
    const int w32=bpos>>5;
    const int o32=bpos&31;
    ow[w32] |= (uint32_t)(v << o32);
    if(o32+BP>32 && w32+1<K) ow[w32+1] |= (uint32_t)(v >> (32-o32));
  }
  uint32_t* op=out+((b*ncg+cg)*32+lane)*K;
  #pragma unroll
  for(int i=0;i<K;i++) op[i]=ow[i];
}

torch::Tensor pack_col256_words(torch::Tensor words, int64_t k, int64_t N){
  TORCH_CHECK(words.is_cuda() && words.is_contiguous(), "words must be contiguous CUDA");
  TORCH_CHECK(k>=4 && k<=8, "k out of range");
  TORCH_CHECK(N%8==0, "N%8");
  int64_t B=words.size(0);
  auto out=torch::empty({B, N/8, 32, k}, torch::TensorOptions().dtype(torch::kUInt32).device(words.device()));
  int64_t total=B*(N/8)*32;
  int threads=256;
  int64_t blocks=(total+threads-1)/threads;
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  const uint64_t* wp=reinterpret_cast<const uint64_t*>(words.data_ptr<int64_t>());
  uint32_t* op=out.data_ptr<uint32_t>();
  switch(k){
    case 4: pack_col256_kernel<4><<<blocks,threads,0,stream>>>(wp,op,B,N); break;
    case 5: pack_col256_kernel<5><<<blocks,threads,0,stream>>>(wp,op,B,N); break;
    case 6: pack_col256_kernel<6><<<blocks,threads,0,stream>>>(wp,op,B,N); break;
    case 7: pack_col256_kernel<7><<<blocks,threads,0,stream>>>(wp,op,B,N); break;
    case 8: pack_col256_kernel<8><<<blocks,threads,0,stream>>>(wp,op,B,N); break;
    default: TORCH_CHECK(false,"bad k");
  }
  return out;
}

__global__ void rms_rel_kernel(const float* __restrict__ a, const float* __restrict__ b,
        float* __restrict__ out, int64_t count){
  int64_t e=blockIdx.x;
  int tid=threadIdx.x;
  const float* ae=a+e*count;
  const float* be=b+e*count;
  float ad=0.f, ar=0.f;
  int64_t n4=count>>2;
  const float4* pa4=reinterpret_cast<const float4*>(ae);
  const float4* pb4=reinterpret_cast<const float4*>(be);
  for(int64_t i=tid;i<n4;i+=256){
    float4 va=pa4[i], vb=pb4[i];
    float d0=va.x-vb.x, d1=va.y-vb.y, d2=va.z-vb.z, d3=va.w-vb.w;
    ad += d0*d0+d1*d1+d2*d2+d3*d3;
    ar += vb.x*vb.x+vb.y*vb.y+vb.z*vb.z+vb.w*vb.w;
  }
  for(int64_t i=(n4<<2)+tid;i<count;i+=256){
    float d=ae[i]-be[i]; ad+=d*d; ar+=be[i]*be[i];
  }
  __shared__ float sd[256], sr[256];
  sd[tid]=ad; sr[tid]=ar;
  __syncthreads();
  for(int off=128;off>0;off>>=1){
    if(tid<off){ sd[tid]+=sd[tid+off]; sr[tid]+=sr[tid+off]; }
    __syncthreads();
  }
  if(tid==0){
    float mean_d=sd[0]/(float)count;
    float mean_r=sr[0]/(float)count;
    float den=sqrtf(mean_r);
    if(den<1e-12f) den=1e-12f;
    out[e]=sqrtf(mean_d)/den;
  }
}

torch::Tensor rms_rel_batch(torch::Tensor a, torch::Tensor b){
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a.is_contiguous() && b.is_contiguous(), "contiguous cuda");
  TORCH_CHECK(a.sizes()==b.sizes() && a.scalar_type()==torch::kFloat32, "shape/dtype");
  int64_t E=a.size(0);
  int64_t count=a.numel()/E;
  auto out=torch::empty({E}, a.options());
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  rms_rel_kernel<<<E,256,0,stream>>>(a.data_ptr<float>(),b.data_ptr<float>(),out.data_ptr<float>(),count);
  return out;
}

template<int MAXBP>
__global__ void bcd_prep_xt_kernel(const float* __restrict__ V, const float* __restrict__ G,
        const float* __restrict__ diagH, const float* __restrict__ Delta,
        float* __restrict__ Xt, int64_t M, int64_t N, int s0, int Bp, int nt){
  int blk=blockIdx.x;
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  extern __shared__ float sm[];
  for(int idx=tid; idx<256*Bp; idx+=256){
    int p=idx/Bp, c=idx-p*Bp;
    int64_t m=(int64_t)tm*256+p;
    int64_t vidx=((int64_t)e*M+m)*N + (s0+c);
    float v=V[vidx], g=G[vidx];
    float dh=diagH[(int64_t)e*N + s0+c];
    if(dh<1e-12f) dh=1e-12f;
    float delta=Delta[e];
    sm[c*257+p]=(v - g/dh)/delta;
  }
  __syncthreads();
  for(int c=0;c<Bp;c++){
    int64_t row=(((int64_t)e*Bp+c)*nt+tm);
    Xt[row*256+tid]=sm[c*257+tid];
  }
}

void bcd_prep_xt(torch::Tensor V, torch::Tensor G, torch::Tensor diagH, torch::Tensor Delta,
                 torch::Tensor Xt, int64_t s0, int64_t Bp){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && Bp>=1 && Bp<=16, "shape/Bp");
  TORCH_CHECK(Xt.numel() >= (int64_t)E*Bp*nt*256, "Xt size");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  size_t smem=(size_t)Bp*257*sizeof(float);
  bcd_prep_xt_kernel<16><<<E*nt,256,smem,stream>>>(V.data_ptr<float>(),G.data_ptr<float>(),
      diagH.data_ptr<float>(),Delta.data_ptr<float>(),Xt.data_ptr<float>(),M,N,(int)s0,(int)Bp,nt);
}

__global__ void bcd_prep_dq_kernel(const float* __restrict__ P, const float* __restrict__ Delta,
        const float* __restrict__ V, float* __restrict__ dQ,
        int64_t M, int64_t N, int s0, int Bp, int nt){
  int blk=blockIdx.x;
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  extern __shared__ float sm[];
  for(int c=0;c<Bp;c++){
    int64_t row=(((int64_t)e*Bp+c)*nt+tm);
    float pv=P[row*256+tid]*Delta[e];
    sm[c*257+tid]=pv;
  }
  __syncthreads();
  for(int idx=tid; idx<256*Bp; idx+=256){
    int p=idx/Bp, c=idx-p*Bp;
    int64_t m=(int64_t)tm*256+p;
    int64_t mi=(int64_t)e*M+m;
    float v=V[mi*N + s0+c];
    dQ[mi*Bp+c]=sm[c*257+p]-v;
  }
}

void bcd_prep_dq(torch::Tensor P, torch::Tensor Delta, torch::Tensor V, torch::Tensor dQ,
                 int64_t s0, int64_t Bp){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && Bp>=1 && Bp<=16, "shape/Bp");
  TORCH_CHECK(P.numel() >= (int64_t)E*Bp*nt*256 && dQ.numel() >= (int64_t)E*M*Bp, "size");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  size_t smem=(size_t)Bp*257*sizeof(float);
  bcd_prep_dq_kernel<<<E*nt,256,smem,stream>>>(P.data_ptr<float>(),Delta.data_ptr<float>(),
      V.data_ptr<float>(),dQ.data_ptr<float>(),M,N,(int)s0,(int)Bp,nt);
}


// ---- fused BCD row update: dQH,dJ,acc,V update,in-place mask dQ ----
template<int BP>
__global__ void bcd_row_update_kernel(float* __restrict__ dQ,
        const float* __restrict__ Hreg, const float* __restrict__ G,
        float* __restrict__ V, const uint8_t* __restrict__ active,
        uint8_t* __restrict__ acc_out,
        int64_t E, int64_t M, int64_t N, int s0){
  int blk=blockIdx.x;
  int nt=(int)(M/256);
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  __shared__ float sH[BP*BP];
  __shared__ float sRed[256];
  __shared__ float sAcc;
  #pragma unroll
  for(int i=tid;i<BP*BP;i+=256){
    int r=i/BP, c=i-r*BP;
    sH[i]=Hreg[((int64_t)e*N + (s0+r))*N + (s0+c)];
  }
  __syncthreads();
  int64_t m=(int64_t)tm*256+tid;
  int64_t mi=(int64_t)e*M+m;
  float dq[BP];
  float dJrow=0.f;
  float* dqp=dQ+mi*BP;
  #pragma unroll
  for(int c=0;c<BP;c++) dq[c]=dqp[c];
  #pragma unroll
  for(int c=0;c<BP;c++){
    float dqc=dq[c];
    float hsum=0.f;
    #pragma unroll
    for(int cc=0;cc<BP;cc++) hsum += sH[c*BP+cc]*dq[cc];
    dJrow += hsum*dqc;
    dJrow += 2.f*dqc*G[mi*N + (s0+c)];
  }
  sRed[tid]=dJrow;
  __syncthreads();
  #pragma unroll
  for(int off=128;off>0;off>>=1){
    if(tid<off) sRed[tid]+=sRed[tid+off];
    __syncthreads();
  }
  if(tid==0){
    float tot=sRed[0];
    sAcc=(active[e] && tot<0.f)?1.f:0.f;
  }
  __syncthreads();
  bool acc=sAcc>0.5f;
  if(tid==0) acc_out[blk]=acc?1u:0u;
  #pragma unroll
  for(int c=0;c<BP;c++){
    float val=dq[c];
    if(acc) V[mi*N+(s0+c)] += val;
    else dqp[c]=0.f;
  }
}

void bcd_row_update(torch::Tensor dQ, torch::Tensor Hreg, torch::Tensor G, torch::Tensor V,
                    torch::Tensor active, torch::Tensor acc_out, int64_t s0, int64_t Bp){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && Bp==16, "shape/Bp must 16");
  TORCH_CHECK(Hreg.size(0)==E && Hreg.size(1)==N && Hreg.size(2)==N, "Hreg");
  TORCH_CHECK(dQ.numel() >= E*M*Bp, "dQ");
  TORCH_CHECK(acc_out.numel() >= E*nt, "acc_out");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  bcd_row_update_kernel<16><<<E*nt,256,0,stream>>>(dQ.data_ptr<float>(),Hreg.data_ptr<float>(),
      G.data_ptr<float>(),V.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(active.data_ptr<bool>()),
      reinterpret_cast<uint8_t*>(acc_out.data_ptr<bool>()),E,M,N,(int)s0);
}


// ---- iter0 fused residual prep/update ----
__global__ void iter0_prep_xt_kernel(const float* __restrict__ text,
        const float* __restrict__ Delta, float* __restrict__ Xt,
        int64_t E, int64_t M, int B){
  int blk=blockIdx.x;
  int nt=(int)(M/256);
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  extern __shared__ float sm[];
  int chunk=B<32?B:32;
  for(int cbase=0;cbase<B;cbase+=chunk){
    int cc = (B-cbase<chunk)?(B-cbase):chunk;
    for(int idx=tid; idx<256*cc; idx+=256){
      int p=idx/cc, c=idx-p*cc;
      int64_t m=(int64_t)tm*256+p;
      float v=text[((int64_t)e*M+m)*B + (cbase+c)] / Delta[e];
      sm[c*257+p]=v;
    }
    __syncthreads();
    for(int c=0;c<cc;c++){
      int64_t row=(((int64_t)e*B + cbase+c)*nt + tm);
      Xt[row*256+tid]=sm[c*257+tid];
    }
    __syncthreads();
  }
}

void iter0_prep_xt(torch::Tensor text, torch::Tensor Delta, torch::Tensor Xt, int64_t B){
  int64_t E=text.size(0), M=text.size(1);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && B==text.size(2) && B<=64, "iter0 prep shape");
  TORCH_CHECK(Xt.numel() >= E*B*nt*256, "Xt size");
  size_t smem=(size_t)(B<32?B:32)*257*sizeof(float);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  iter0_prep_xt_kernel<<<E*nt,256,smem,stream>>>(text.data_ptr<float>(),Delta.data_ptr<float>(),
      Xt.data_ptr<float>(),E,M,(int)B);
}

__global__ void iter0_update_kernel(const float* __restrict__ P, const float* __restrict__ Delta,
        float* __restrict__ V, float* __restrict__ R, int64_t E, int64_t M, int64_t N,
        int b0, int B){
  int blk=blockIdx.x;
  int nt=(int)(M/256);
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  extern __shared__ float sm[];
  int chunk=B<32?B:32;
  float de=Delta[e];
  for(int cbase=0;cbase<B;cbase+=chunk){
    int cc=(B-cbase<chunk)?(B-cbase):chunk;
    for(int c=0;c<cc;c++){
      int64_t row=(((int64_t)e*B + cbase+c)*nt + tm);
      sm[c*257+tid]=P[row*256+tid]*de;
    }
    __syncthreads();
    for(int idx=tid; idx<256*cc; idx+=256){
      int p=idx/cc, c=idx-p*cc;
      int64_t m=(int64_t)tm*256+p;
      int64_t mi=((int64_t)e*M+m)*N + (b0+cbase+c);
      float val=sm[c*257+p];
      V[mi]=val;
      R[mi]-=val;
    }
    __syncthreads();
  }
}

void iter0_update(torch::Tensor P, torch::Tensor Delta, torch::Tensor V, torch::Tensor R,
                  int64_t b0, int64_t B){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && B<=64, "iter0 update shape");
  TORCH_CHECK(P.numel() >= E*B*nt*256, "P size");
  size_t smem=(size_t)(B<32?B:32)*257*sizeof(float);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  iter0_update_kernel<<<E*nt,256,smem,stream>>>(P.data_ptr<float>(),Delta.data_ptr<float>(),
      V.data_ptr<float>(),R.data_ptr<float>(),E,M,N,(int)b0,(int)B);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_viterbi_multi",&launch_viterbi_multi,"multi-BPW Col256 HIP Viterbi encode (Z0)");
  m.def("launch_viterbi_mode",&launch_viterbi_mode,"exp124 Viterbi encode with tb_mode/Kc/T/frac");
  m.def("launch_decode_multi",&launch_decode_multi,"multi-BPW Col256 decode");
  m.def("launch_decode_multi2",&launch_decode_multi2,"exp124 decode with tb_mode/T/frac");
  m.def("launch_viterbi_mode_g4",&launch_viterbi_mode_g4,"optimized Col256 T128 key-argmin encoder");
  m.def("pack_col256_words",&pack_col256_words,"GPU Col256 lane packer");
  m.def("rms_rel_batch",&rms_rel_batch,"GPU fused RMS relative error");
  m.def("bcd_prep_xt",&bcd_prep_xt,"fused BCD Ysub/Delta transpose prep");
  m.def("bcd_prep_dq",&bcd_prep_dq,"fused BCD P/Delta/V dQ prep");
  m.def("bcd_row_update",&bcd_row_update,"fused BCD row update");
  m.def("iter0_prep_xt",&iter0_prep_xt,"fused iter0 Xt prep");
  m.def("iter0_update",&iter0_update,"fused iter0 V/R update");
}
