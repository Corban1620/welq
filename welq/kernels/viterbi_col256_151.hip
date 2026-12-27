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


// ================= optimized Col256 high-BPW (k=7/8) encoder =================
// Uses precomputed half2 codebook square table (emit2G) with half2 FMA:
//   cost = dp[e] + A + wh . (e^2 - 2*x*e)
// where A = w0*x0^2+w1*x1^2 is folded into the per-state dp staging value, plus
// a tiny scale-proportional nonnegative pad to keep float keys positive.  One
// BFI inserts the candidate index into the cost key in a single instruction.
// Processes TILES independent tiles per block while sharing codebook loads.
template<int K,int L,int TILES,int UNR,int ILP>
__global__ void __launch_bounds__((1<<L)) viterbi_exp_fwd_opt_high(
        const float* __restrict__ X, const uint32_t* __restrict__ emitG,
        const uint32_t* __restrict__ emit2G, const float* __restrict__ Wts,
        uint8_t* __restrict__ bp, int32_t* __restrict__ end_state,
        int ntiles, int tb_mode, int tile_base){
  constexpr int T=128, S=(1<<L), E=(1<<K), MASK_L=S-1;
  constexpr int PAD=(((S+31)/32)*4), SW=S+PAD, G=E/4;
  constexpr uint32_t EB=(uint32_t)(E-1), KMASK=~(EB);
  __shared__ float s_dp[TILES][SW];
  __shared__ uint16_t s_orig[TILES][SW];
  __shared__ float s_m0[TILES][S];
  __shared__ float s_rv[TILES][16];
  __shared__ int s_ri[TILES][16];
  __shared__ int s_s0[TILES];
  int s=threadIdx.x;
  int tile0=blockIdx.x*TILES;
  float dp[TILES]; uint16_t org[TILES];
  // Scalar-weight normalisation: each step's emission cost is multiplied by a
  // per-(tile,step) positive scalar ws=sqrt(w0*w1); fold the cross-step ratio
  // into the staged dp (exact for isotropic w0==w1) so the inner candidate
  // metric is just dot2(x-e, x-e) + dp.
  float prev_w[TILES];
  #pragma unroll
  for(int k=0;k<TILES;k++) prev_w[k]=1.f;
  #pragma unroll
  for(int k=0;k<TILES;k++){
    if(tb_mode==0) dp[k]=(s==0)?0.f:1e30f; else dp[k]=0.f;
    org[k]=(uint16_t)s;
  }
  auto step=[&](int t,bool write_bp,bool track_org){
    __half2 xh[TILES];
    float ws[TILES];
    #pragma unroll
    for(int k=0;k<TILES;k++){
      int tile=tile0+k;
      if(tile<ntiles){
        const float* xt=X+(size_t)(tile_base+tile)*2*T;
        const float* wt=Wts?(Wts+(size_t)(tile_base+tile)*2*T):nullptr;
        float x0=xt[2*t],x1=xt[2*t+1];
        float w0=1.f,w1=1.f;
        if(wt){w0=wt[2*t];w1=wt[2*t+1];}
        xh[k]=__floats2half2_rn(x0,x1);
        ws[k]=sqrtf(w0*w1);
      } else {
        xh[k]=__floats2half2_rn(0.f,0.f); ws[k]=1.f;
      }
    }
    #pragma unroll
    for(int k=0;k<TILES;k++){
      int off=s+((s>>5)<<2);
      s_dp[k][off]=dp[k]*(prev_w[k]/ws[k]);
      if(track_org) s_orig[k][off]=org[k];
    }
    __syncthreads();
    uint32_t bestk[TILES][ILP];
    #pragma unroll
    for(int k=0;k<TILES;k++)
      #pragma unroll
      for(int q=0;q<ILP;q++) bestk[k][q]=0xFFFFFFFFu;
    int predbase=((s<<K)&MASK_L);
    const uint32_t* ep=emitG+s*4;
    (void)emit2G;
#define VHI_BODY(U) \
    _Pragma(#U) \
    for(int g=0;g<G;g++){ \
      uint4 raw=*reinterpret_cast<const uint4*>(ep+(size_t)g*(size_t)S*4); \
      uint32_t raw4[4]={raw.x,raw.y,raw.z,raw.w}; \
      int pp=predbase+g*4; \
      int pidx=pp+((pp>>5)<<2); \
      _Pragma("unroll") \
      for(int k=0;k<TILES;k++){ \
        float4 p4=*reinterpret_cast<const float4*>(&s_dp[k][pidx]); \
        float pv[4]={p4.x,p4.y,p4.z,p4.w}; \
        _Pragma("unroll") \
        for(int i=0;i<4;i++){ \
          int e=g*4+i; \
          __half2 hw=*reinterpret_cast<const __half2*>(&raw4[i]); \
          __half2 d=__hsub2(xh[k],hw); \
          float c=__builtin_amdgcn_fdot2(d,d,pv[i],false); \
          uint32_t key; \
          asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(key) : "v"(KMASK), "v"(__float_as_uint(c)), "v"((uint32_t)e)); \
          int qi=(ILP==1)?0:(i&(ILP-1)); \
          bestk[k][qi]=min(bestk[k][qi],key); \
        } \
      } \
    }
    if constexpr(UNR==2){ VHI_BODY(unroll 2) }
    else if constexpr(UNR==4){ VHI_BODY(unroll 4) }
    else { VHI_BODY(unroll) }
#undef VHI_BODY
    #pragma unroll
    for(int k=0;k<TILES;k++){
      uint32_t bk=bestk[k][0];
      #pragma unroll
      for(int q=1;q<ILP;q++) bk=min(bk,bestk[k][q]);
      int bb=(int)(bk&EB);
      dp[k]=__uint_as_float(bk&KMASK);
      int tile=tile0+k;
      if(tile<ntiles){
        if(write_bp) bp[(size_t)tile*(size_t)T*S+(size_t)t*S+s]=(uint8_t)bb;
        if(track_org){
          int pred=predbase|bb;
          org[k]=s_orig[k][pred+((pred>>5)<<2)];
        }
        prev_w[k]=ws[k];
      }
    }
    __syncthreads();
  };
  if(tb_mode==2){
    for(int t=T-32;t<T;t++) step(t,false,false);
    #pragma unroll
    for(int k=0;k<TILES;k++){
      float lv=dp[k];
      for(int off=16;off>0;off>>=1) lv=fminf(lv,__shfl_xor(lv,off));
      if((s&31)==0) s_rv[k][s>>5]=lv;
    }
    __syncthreads();
    if(s<32){
      constexpr int NWARP=S/32;
      #pragma unroll
      for(int k=0;k<TILES;k++){
        float v=(s<NWARP)?s_rv[k][s]:1e30f;
        for(int off=16;off>0;off>>=1) v=fminf(v,__shfl_xor(v,off));
        if(s==0) s_rv[k][0]=v;
      }
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<TILES;k++){
      dp[k]-=s_rv[k][0];
      s_m0[k][s]=dp[k];
      org[k]=(uint16_t)s;
    }
    __syncthreads();
    for(int t=0;t<T;t++) step(t,true,true);
    #pragma unroll
    for(int k=0;k<TILES;k++) s_orig[k][s+((s>>5)<<2)]=org[k];
    __syncthreads();
    #pragma unroll
    for(int k=0;k<TILES;k++){
      float fv=1e30f; int fi=0x7fffffff;
      if(s_orig[k][s+((s>>5)<<2)]==s){ fv=dp[k]-s_m0[k][s]; fi=s; }
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_xor(fv,off); int oi=__shfl_xor(fi,off);
        if(ov<fv || (ov==fv && oi<fi)){fv=ov;fi=oi;}
      }
      if((s&31)==0){ s_rv[k][s>>5]=fv; s_ri[k][s>>5]=fi; }
    }
    __syncthreads();
    if(s<32){
      constexpr int NWARP=S/32;
      #pragma unroll
      for(int k=0;k<TILES;k++){
        float v=(s<NWARP)?s_rv[k][s]:1e30f;
        int ii=(s<NWARP)?s_ri[k][s]:0x7fffffff;
        for(int off=16;off>0;off>>=1){
          float ov=__shfl_xor(v,off); int oi=__shfl_xor(ii,off);
          if(ov<v || (ov==v && oi<ii)){v=ov;ii=oi;}
        }
        if(s==0){ s_rv[k][0]=v; s_ri[k][0]=ii; }
      }
    }
    __syncthreads();
    bool inv=false;
    #pragma unroll
    for(int k=0;k<TILES;k++){ int c=s_ri[k][0]; if(c<0 || c>=S || c==0x7fffffff) inv=true; }
    if(inv){
      // rare tail-biting fallback: restart every tile in this block from the
      // origin state of its minimum-metric end state, then re-run forward.
      #pragma unroll
      for(int k=0;k<TILES;k++){
        float lv=dp[k]; int li=s;
        for(int off=16;off>0;off>>=1){
          float ov=__shfl_xor(lv,off); int oi=__shfl_xor(li,off);
          if(ov<lv || (ov==lv && oi<li)){ lv=ov; li=oi; }
        }
        if((s&31)==0){ s_rv[k][s>>5]=lv; s_ri[k][s>>5]=li; }
      }
      __syncthreads();
      if(s<32){
        constexpr int NWARP=S/32;
        #pragma unroll
        for(int k=0;k<TILES;k++){
          float v=(s<NWARP)?s_rv[k][s]:1e30f;
          int ii=(s<NWARP)?s_ri[k][s]:0x7fffffff;
          for(int off=16;off>0;off>>=1){
            float ov=__shfl_xor(v,off); int oi=__shfl_xor(ii,off);
            if(ov<v || (ov==v && oi<ii)){ v=ov; ii=oi; }
          }
          if(s==0){ s_rv[k][0]=v; s_ri[k][0]=ii; }
        }
      }
      __syncthreads();
      #pragma unroll
      for(int k=0;k<TILES;k++){
        int e2=s_ri[k][0];
        int s0v=(int)s_orig[k][e2+((e2>>5)<<2)];
        s_s0[k]=s0v;
        dp[k]=(s==s0v)?0.f:1e30f;
      }
      __syncthreads();
      for(int t=0;t<T;t++) step(t,true,false);
      if(s<TILES){
        int k=s; int tile=tile0+k;
        if(tile<ntiles) end_state[tile]=s_s0[k];
      }
    } else {
      if(s<TILES){
        int k=s; int tile=tile0+k;
        if(tile<ntiles) end_state[tile]=s_ri[k][0];
      }
    }
  } else {
    for(int t=0;t<T;t++) step(t,true,false);
    #pragma unroll
    for(int k=0;k<TILES;k++){
      float fv=1e30f; int fi=0x7fffffff;
      if(s<1024){
        if(dp[k]<fv){fv=dp[k];fi=s;}
      }
      for(int off=16;off>0;off>>=1){
        float ov=__shfl_xor(fv,off); int oi=__shfl_xor(fi,off);
        if(ov<fv || (ov==fv && oi<fi)){fv=ov;fi=oi;}
      }
      if((s&31)==0){ s_rv[k][s>>5]=fv; s_ri[k][s>>5]=fi; }
    }
    __syncthreads();
    if(s<32){
      constexpr int NWARP=S/32;
      #pragma unroll
      for(int k=0;k<TILES;k++){
        float v=(s<NWARP)?s_rv[k][s]:1e30f;
        int ii=(s<NWARP)?s_ri[k][s]:0x7fffffff;
        for(int off=16;off>0;off>>=1){
          float ov=__shfl_xor(v,off); int oi=__shfl_xor(ii,off);
          if(ov<v || (ov==v && oi<ii)){v=ov;ii=oi;}
        }
        if(s==0){ s_rv[k][0]=v; s_ri[k][0]=ii; }
      }
    }
    __syncthreads();
    if(s<TILES){
      int k=s; int tile=tile0+k;
      if(tile<ntiles) end_state[tile]=s_ri[k][0];
    }
  }
}

__global__ void __launch_bounds__(256) square_emit_g_kernel(const uint32_t* __restrict__ src,
        uint32_t* __restrict__ dst, int64_t n){
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){
    uint32_t v=src[i];
    __half2 h=*reinterpret_cast<const __half2*>(&v);
    __half2 q=__hmul2(h,h);
    dst[i]=*reinterpret_cast<uint32_t*>(&q);
  }
}

template<int L,int K>
void launch_cfg_opt_high(torch::Tensor X, torch::Tensor emitG, torch::Tensor emit2G,
        torch::Tensor Wts, torch::Tensor words, torch::Tensor start_states,
        int tb_mode, int Kc){
  int ntiles=(int)X.size(0);
  constexpr int T=128, S=(1<<L);
  constexpr int TILES=(L==8)?6:4;
  constexpr int UNR=2;
  constexpr int ILP=(L==8)?4:2;
  constexpr int NW=words_per_tile<T,L,K,0>();
  auto dev=X.device();
  (void)emit2G;
  auto opts_b=torch::TensorOptions().dtype(torch::kUInt8).device(dev);
  auto opts=torch::TensorOptions().dtype(torch::kFloat32).device(dev);
  size_t per_tile=(size_t)T*S;
  int max_chunk=(int)((size_t)(512ULL*1024*1024)/(per_tile?per_tile:1));
  if(max_chunk<256) max_chunk=256;
  if(max_chunk>ntiles) max_chunk=ntiles;
  torch::Tensor bp=torch::empty({(int64_t)max_chunk*T*S},opts_b);
  torch::Tensor end=torch::empty({max_chunk},opts.dtype(torch::kInt32));
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  const float* wp=Wts.numel()>0?Wts.data_ptr<float>():nullptr;
  int32_t* sp=start_states.numel()>=ntiles?start_states.data_ptr<int32_t>():nullptr;
  for(int base=0;base<ntiles;base+=max_chunk){
    int cnt=(ntiles-base<max_chunk)?(ntiles-base):max_chunk;
    int nb=(cnt+TILES-1)/TILES;
    viterbi_exp_fwd_opt_high<K,L,TILES,UNR,ILP><<<nb,S,0,stream>>>(
        X.data_ptr<float>(),emitG.data_ptr<uint32_t>(),emit2G.data_ptr<uint32_t>(),
        wp,bp.data_ptr<uint8_t>(),end.data_ptr<int32_t>(),cnt,(int)tb_mode,base);
    int nbg=(cnt+127)/128;
    viterbi_exp_bwd_opt<T,L,K><<<nbg,128,0,stream>>>(bp.data_ptr<uint8_t>(),
        (int64_t*)words.data_ptr<int64_t>(),sp,end.data_ptr<int32_t>(),cnt,base);
  }
}

void launch_viterbi_mode_g4_impl(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor emitG,
        torch::Tensor emit2G, torch::Tensor Wts, torch::Tensor words, torch::Tensor start_states,
        int64_t k_, int64_t k2_, int64_t L_, int64_t T_, int64_t tb_mode, int64_t Kc, int64_t logn){
  int k=(int)k_, k2=(int)k2_, L=(int)L_, T=(int)T_;
  TORCH_CHECK(k2==0 && T==128 && L>=k && k<=8, "launch_viterbi_mode_g4 unsupported config");
  if(k>=7){
    #define DISP_OPT_H(L_,K_) if(L==L_ && k==K_){ launch_cfg_opt_high<L_,K_>(X,emitG,emit2G,Wts,words,start_states,(int)tb_mode,(int)Kc); return; }
    DISP_OPT_H(8,7) DISP_OPT_H(8,8) DISP_OPT_H(9,8)
    #undef DISP_OPT_H
    TORCH_CHECK(false,"unsupported high g4 opt config",L,k);
  }
  #define DISP_OPT(L_,K_) if(L==L_ && k==K_){ launch_cfg_opt<128,L_,K_>(X,emitG,Wts,words,start_states,(int)tb_mode,(int)Kc); return; }
  DISP_OPT(11,3)
  DISP_OPT(10,4) DISP_OPT(11,4) DISP_OPT(12,4)
  DISP_OPT(9,5) DISP_OPT(10,5)
  DISP_OPT(8,6) DISP_OPT(9,6) DISP_OPT(10,6)
  #undef DISP_OPT
  TORCH_CHECK(false,"unsupported g4 opt config",L,k);
}
void launch_viterbi_mode_g4(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor emitG,
        torch::Tensor Wts, torch::Tensor words, torch::Tensor start_states,
        int64_t k_, int64_t k2_, int64_t L_, int64_t T_, int64_t tb_mode, int64_t Kc){
  launch_viterbi_mode_g4_impl(X,emit_u32,emitG,torch::Tensor(),Wts,words,start_states,
      k_,k2_,L_,T_,tb_mode,Kc,10);
}
void launch_viterbi_mode_g4_ex(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor emitG,
        torch::Tensor emit2G, torch::Tensor Wts, torch::Tensor words, torch::Tensor start_states,
        int64_t k_, int64_t k2_, int64_t L_, int64_t T_, int64_t tb_mode, int64_t Kc, int64_t logn){
  launch_viterbi_mode_g4_impl(X,emit_u32,emitG,emit2G,Wts,words,start_states,
      k_,k2_,L_,T_,tb_mode,Kc,logn);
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
__global__ void __launch_bounds__(1024) bcd_prep_xt_kernel(const float* __restrict__ V, const float* __restrict__ G,
        const float* __restrict__ diagH, const float* __restrict__ Delta,
        float* __restrict__ Xt, int64_t M, int64_t N, int s0, int Bp, int nt){
  int blk=blockIdx.x;
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  extern __shared__ float sm[];
  for(int idx=tid; idx<256*Bp; idx+=1024){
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
  for(int idx=tid; idx<Bp*256; idx+=1024){
    int c=idx>>8, p=idx&255;
    int64_t row=(((int64_t)e*Bp+c)*nt+tm);
    Xt[row*256+p]=sm[c*257+p];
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
  bcd_prep_xt_kernel<16><<<E*nt,1024,smem,stream>>>(V.data_ptr<float>(),G.data_ptr<float>(),
      diagH.data_ptr<float>(),Delta.data_ptr<float>(),Xt.data_ptr<float>(),M,N,(int)s0,(int)Bp,nt);
}

__global__ void __launch_bounds__(1024) bcd_prep_dq_kernel(const float* __restrict__ P, const float* __restrict__ Delta,
        const float* __restrict__ V, float* __restrict__ dQ,
        int64_t M, int64_t N, int s0, int Bp, int nt){
  int blk=blockIdx.x;
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  extern __shared__ float sm[];
  for(int idx=tid; idx<Bp*256; idx+=1024){
    int c=idx>>8, p=idx&255;
    int64_t row=(((int64_t)e*Bp+c)*nt+tm);
    sm[c*257+p]=P[row*256+p]*Delta[e];
  }
  __syncthreads();
  for(int idx=tid; idx<256*Bp; idx+=1024){
    int p=idx/Bp, c=idx-p*Bp;
    int64_t m=(int64_t)tm*256+p;
    int64_t mi=(int64_t)e*M+m;
    dQ[mi*Bp+c]=sm[c*257+p]-V[mi*N+s0+c];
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
  bcd_prep_dq_kernel<<<E*nt,1024,smem,stream>>>(P.data_ptr<float>(),Delta.data_ptr<float>(),
      V.data_ptr<float>(),dQ.data_ptr<float>(),M,N,(int)s0,(int)Bp,nt);
}


// ---- fused BCD row update: dQH,dJ,acc,V update,in-place mask dQ ----
// Coalesced staging: dQ rows for the M=256 block are contiguous, G is staged
// row-wise into shared memory, and the V update is spread coalesced over all
// 256 threads.  Optional word-store copy writes the winning codewords directly.
template<int BP>
__global__ void bcd_row_update_kernel(float* __restrict__ dQ,
        const float* __restrict__ Hreg, const float* __restrict__ G,
        float* __restrict__ V, const uint8_t* __restrict__ active,
        uint8_t* __restrict__ acc_out,
        int64_t* __restrict__ wdst, const int64_t* __restrict__ wsrc, int64_t NW,
        int64_t E, int64_t M, int64_t N, int s0){
  int blk=blockIdx.x;
  int nt=(int)(M/256);
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  int lane=tid&31;
  __shared__ float sH[BP*BP];
  __shared__ float sDQ[256*BP];
  __shared__ float sG[256*BP];
  __shared__ float sRed[8];
  __shared__ float sAcc;
  #pragma unroll
  for(int i=tid;i<BP*BP;i+=256){
    int r=i/BP, c=i-r*BP;
    sH[i]=Hreg[((int64_t)e*N + (s0+r))*N + (s0+c)];
  }
  int64_t m0=(int64_t)tm*256;
  float* dqbase=dQ + (((int64_t)e*M + m0)*BP);
  for(int off=tid; off<256*BP; off+=256) sDQ[off]=dqbase[off];
  for(int idx=tid; idx<256*BP; idx+=256){
    int m=idx/BP, c=idx-m*BP;
    sG[idx]=G[(((int64_t)e*M + m0 + m)*N) + (s0+c)];
  }
  __syncthreads();
  float dq[BP];
  #pragma unroll
  for(int c=0;c<BP;c++) dq[c]=sDQ[tid*BP+c];
  float dJrow=0.f;
  #pragma unroll
  for(int c=0;c<BP;c++){
    float dqc=dq[c];
    float hsum=0.f;
    #pragma unroll
    for(int cc=0;cc<BP;cc++) hsum += sH[c*BP+cc]*dq[cc];
    dJrow += hsum*dqc;
    dJrow += 2.f*dqc*sG[tid*BP+c];
  }
  #pragma unroll
  for(int off=16;off>0;off>>=1) dJrow += __shfl_xor(dJrow,off);
  if(lane==0) sRed[tid>>5]=dJrow;
  __syncthreads();
  if(tid==0){
    float tot=0.f;
    #pragma unroll
    for(int w=0;w<8;w++) tot+=sRed[w];
    sAcc=(active[e] && tot<0.f)?1.f:0.f;
  }
  __syncthreads();
  bool acc=sAcc>0.5f;
  if(tid==0) acc_out[blk]=acc?1u:0u;
  if(acc && wdst && wsrc){
    int nwords=BP*(int)NW;
    for(int idx=tid; idx<nwords; idx+=256){
      int c=idx/(int)NW, wr=idx-c*(int)NW;
      int64_t src=(((int64_t)e*BP + c)*nt + tm)*(int64_t)NW + wr;
      int64_t dst=(((int64_t)e*nt + tm)*(int64_t)N + (s0+c))*(int64_t)NW + wr;
      wdst[dst]=wsrc[src];
    }
  }
  if(acc){
    for(int idx=tid; idx<256*BP; idx+=256){
      int m=idx/BP, c=idx-m*BP;
      int64_t mi=((int64_t)e*M + m0 + m)*N + (s0+c);
      V[mi] += sDQ[idx];
    }
  } else {
    float* dqp=dqbase + (int64_t)tid*BP;
    #pragma unroll
    for(int c=0;c<BP;c++) dqp[c]=0.f;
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
      reinterpret_cast<uint8_t*>(acc_out.data_ptr<bool>()),nullptr,nullptr,0,E,M,N,(int)s0);
}

void bcd_row_update_words(torch::Tensor dQ, torch::Tensor Hreg, torch::Tensor G, torch::Tensor V,
                    torch::Tensor active, torch::Tensor acc_out,
                    torch::Tensor words_dst, torch::Tensor words_src,
                    int64_t s0, int64_t Bp){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && Bp==16, "shape/Bp must 16");
  TORCH_CHECK(Hreg.size(0)==E && Hreg.size(1)==N && Hreg.size(2)==N, "Hreg");
  TORCH_CHECK(dQ.numel() >= E*M*Bp, "dQ");
  TORCH_CHECK(acc_out.numel() >= E*nt, "acc_out");
  TORCH_CHECK(words_dst.is_contiguous() && words_src.is_contiguous(), "words contiguous");
  int64_t NW=words_src.size(-1);
  TORCH_CHECK(words_dst.dim()==4 && words_dst.size(0)==E && words_dst.size(1)==nt
              && words_dst.size(2)==N && words_dst.size(3)==NW, "words_dst shape");
  TORCH_CHECK(words_src.numel() >= E*Bp*nt*NW, "words_src size");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  bcd_row_update_kernel<16><<<E*nt,256,0,stream>>>(dQ.data_ptr<float>(),Hreg.data_ptr<float>(),
      G.data_ptr<float>(),V.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(active.data_ptr<bool>()),
      reinterpret_cast<uint8_t*>(acc_out.data_ptr<bool>()),
      words_dst.data_ptr<int64_t>(),words_src.data_ptr<int64_t>(),NW,E,M,N,(int)s0);
}


// ---- fused BCD G update: G[e,m,0:s0] += dq[e,m,0:16] @ H[e,s0:s0+16,0:s0] ----
__global__ void __launch_bounds__(256) bcd_g_update_kernel(
        float* __restrict__ G, const float* __restrict__ dq, const float* __restrict__ H,
        const float* __restrict__ V, const float* __restrict__ diagH,
        const float* __restrict__ Delta, float* __restrict__ Xt,
        int64_t E, int64_t M, int64_t N, int s0){
  constexpr int BM=128, BN=1024, K=16;
  int e=blockIdx.z;
  int n0=blockIdx.x*BN + threadIdx.x*4;
  int m0=blockIdx.y*BM;
  __shared__ float sdq[BM*K];
  const float* dq_e=dq + ((int64_t)e*M + m0)*K;
  for(int idx=threadIdx.x; idx<BM*K; idx+=256) sdq[idx]=dq_e[idx];
  __syncthreads();
  if(n0>=s0 || m0>=M) return;
  float4 hv[K];
  const float* H_e=H + (int64_t)e*N*N;
  #pragma unroll
  for(int k=0;k<K;k++) hv[k]=*reinterpret_cast<const float4*>(H_e+(int64_t)(s0+k)*N+n0);
  int next_s0=s0-16;
  bool doxt=(Xt!=nullptr && next_s0>=0 && n0>=next_s0 && n0+3<s0);
  int nt=(int)(M/256);
  int tm=m0>>8;
  int p0=m0&255;
  int64_t xbase[4];
  float dg[4];
  float de=1.f;
  if(doxt){
    de=Delta[e];
    int c0=n0-next_s0;
    #pragma unroll
    for(int j=0;j<4;j++){
      xbase[j]=((((int64_t)e*16 + (c0+j))*nt + tm)*256) + p0;
      dg[j]=diagH[(int64_t)e*N + n0+j];
      if(dg[j]<1e-12f) dg[j]=1e-12f;
    }
  }
  int m1=(m0+BM<M)?(m0+BM):(int)M;
  #pragma unroll 4
  for(int m=m0;m<m1;m++){
    const float* drow=sdq+(m-m0)*K;
    float a0=0.f,a1=0.f,a2=0.f,a3=0.f;
    #pragma unroll
    for(int k=0;k<K;k++){
      float d=drow[k]; float4 h=hv[k];
      a0+=d*h.x; a1+=d*h.y; a2+=d*h.z; a3+=d*h.w;
    }
    int64_t off=((int64_t)e*M+m)*N+n0;
    float4 g=*reinterpret_cast<const float4*>(G+off);
    float gx=g.x+a0, gy=g.y+a1, gz=g.z+a2, gw=g.w+a3;
    g.x=gx; g.y=gy; g.z=gz; g.w=gw;
    *reinterpret_cast<float4*>(G+off)=g;
    if(doxt){
      float4 v=*reinterpret_cast<const float4*>(V+off);
      int dr=m-m0;
      Xt[xbase[0]+dr]=(v.x - gx/dg[0])/de;
      Xt[xbase[1]+dr]=(v.y - gy/dg[1])/de;
      Xt[xbase[2]+dr]=(v.z - gz/dg[2])/de;
      Xt[xbase[3]+dr]=(v.w - gw/dg[3])/de;
    }
  }
}

void bcd_g_update(torch::Tensor dq, torch::Tensor Hreg, torch::Tensor G, int64_t s0, int64_t Bp){
  int64_t E=G.size(0), M=G.size(1), N=G.size(2);
  TORCH_CHECK(Bp==16, "bcd_g_update Bp must 16");
  TORCH_CHECK(dq.is_contiguous() && Hreg.is_contiguous() && G.is_contiguous(), "contiguous");
  TORCH_CHECK(dq.numel() >= E*M*16, "dq size");
  TORCH_CHECK(Hreg.size(0)==E && Hreg.size(1)==N && Hreg.size(2)==N, "Hreg shape");
  int nb=(int)((s0+1023)/1024);
  dim3 grid(nb, (unsigned)((M+127)/128), (unsigned)E);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  bcd_g_update_kernel<<<grid,256,0,stream>>>(G.data_ptr<float>(), dq.data_ptr<float>(),
      Hreg.data_ptr<float>(), nullptr, nullptr, nullptr, nullptr, E, M, N, (int)s0);
}

// ---- fused BCD dQ prep + row update + word store ----
template<int BP>
__global__ void __launch_bounds__(1024) bcd_prep_row_update_kernel(
        const float* __restrict__ P, const float* __restrict__ Delta,
        float* __restrict__ V, const float* __restrict__ Hreg,
        const float* __restrict__ G, const uint8_t* __restrict__ active,
        uint8_t* __restrict__ acc_out, float* __restrict__ dJout, float* __restrict__ dQout,
        int64_t* __restrict__ wdst, const int64_t* __restrict__ wsrc, int64_t NW,
        int64_t E, int64_t M, int64_t N, int s0){
  int blk=blockIdx.x;
  int nt=(int)(M/256);
  int e=blk/nt, tm=blk-e*nt;
  int tid=threadIdx.x;
  int lane=tid&31;
  __shared__ float sP[BP*256];
  __shared__ float sV[256*17];
  __shared__ float sG[256*17];
  __shared__ float sH[BP*BP];
  __shared__ float sRed[8];
  __shared__ float sAcc;
  const float de=Delta[e];
  #pragma unroll
  for(int i=tid;i<BP*BP;i+=256){
    int r=i/BP, c=i-r*BP;
    sH[i]=Hreg[((int64_t)e*N + (s0+r))*N + (s0+c)];
  }
  for(int idx=tid; idx<BP*256; idx+=1024){
    int c=idx>>8, p=idx&255;
    int64_t row=(((int64_t)e*BP+c)*nt+tm);
    sP[c*256+p]=P[row*256+p]*de;
  }
  int64_t m0=(int64_t)tm*256;
  for(int idx=tid; idx<256*BP; idx+=1024){
    int m=idx/BP, c=idx-m*BP;
    int64_t mi=((int64_t)e*M + m0 + m)*N + (s0+c);
    sV[m*17+c]=V[mi];
    sG[m*17+c]=G[mi];
  }
  __syncthreads();
  if(tid<256){
    float dq[BP];
    #pragma unroll
    for(int c=0;c<BP;c++) dq[c]=sP[c*256+tid]-sV[tid*17+c];
    float dJrow=0.f;
    #pragma unroll
    for(int c=0;c<BP;c++){
      float dqc=dq[c];
      float hsum=0.f;
      #pragma unroll
      for(int cc=0;cc<BP;cc++) hsum += sH[c*BP+cc]*dq[cc];
      dJrow += hsum*dqc;
      dJrow += 2.f*dqc*sG[tid*17+c];
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1) dJrow += __shfl_xor(dJrow,off);
    if(lane==0) sRed[tid>>5]=dJrow;
  }
  __syncthreads();
  if(tid==0){
    float tot=0.f;
    #pragma unroll
    for(int w=0;w<8;w++) tot+=sRed[w];
    bool a0=(active[e] && tot<0.f);
    sAcc=a0?1.f:0.f;
    if(dJout) dJout[blk]=a0?tot:0.f;
  }
  __syncthreads();
  bool acc=sAcc>0.5f;
  if(tid==0) acc_out[blk]=acc?1u:0u;
  if(acc && wdst && wsrc){
    int nwords=BP*(int)NW;
    for(int idx=tid; idx<nwords; idx+=1024){
      int c=idx/(int)NW, wr=idx-c*(int)NW;
      int64_t src=(((int64_t)e*BP + c)*nt + tm)*(int64_t)NW + wr;
      int64_t dst=(((int64_t)e*nt + tm)*(int64_t)N + (s0+c))*(int64_t)NW + wr;
      wdst[dst]=wsrc[src];
    }
  }
  for(int idx=tid; idx<256*BP; idx+=1024){
    int m=idx/BP, c=idx-m*BP;
    float dqc=sP[c*256+m]-sV[m*17+c];
    int64_t vmi=((int64_t)e*M + m0 + m)*N + (s0+c);
    int64_t dqi=(((int64_t)e*M + m0 + m)*BP) + c;
    if(acc){ V[vmi] += dqc; dQout[dqi]=dqc; }
    else dQout[dqi]=0.f;
  }
}

void bcd_prep_row_update(torch::Tensor P, torch::Tensor Delta, torch::Tensor V,
        torch::Tensor Hreg, torch::Tensor G, torch::Tensor active, torch::Tensor acc_out,
        torch::Tensor dQout, torch::Tensor words_dst, torch::Tensor words_src,
        int64_t s0, int64_t Bp){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && Bp==16, "shape/Bp must 16");
  TORCH_CHECK(P.is_contiguous() && Delta.is_contiguous() && V.is_contiguous(), "P/Delta/V contiguous");
  TORCH_CHECK(P.numel() >= E*Bp*nt*256, "P size");
  int64_t NW=words_src.size(-1);
  TORCH_CHECK(words_dst.is_contiguous() && words_src.is_contiguous(), "words contiguous");
  TORCH_CHECK(dQout.numel() >= E*M*Bp && acc_out.numel() >= E*nt, "dQ/acc size");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  bcd_prep_row_update_kernel<16><<<E*nt,1024,0,stream>>>(
      P.data_ptr<float>(), Delta.data_ptr<float>(), V.data_ptr<float>(),
      Hreg.data_ptr<float>(), G.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(active.data_ptr<bool>()),
      reinterpret_cast<uint8_t*>(acc_out.data_ptr<bool>()), nullptr,
      dQout.data_ptr<float>(), words_dst.data_ptr<int64_t>(), words_src.data_ptr<int64_t>(),
      NW, E, M, N, (int)s0);
}

void bcd_g_update_fused(torch::Tensor dq, torch::Tensor Hreg, torch::Tensor G,
        torch::Tensor V, torch::Tensor diagH, torch::Tensor Delta, torch::Tensor Xt,
        int64_t s0, int64_t Bp){
  int64_t E=G.size(0), M=G.size(1), N=G.size(2);
  TORCH_CHECK(Bp==16, "bcd_g_update_fused Bp must 16");
  TORCH_CHECK(dq.is_contiguous() && Hreg.is_contiguous() && G.is_contiguous(), "contiguous");
  TORCH_CHECK(V.is_contiguous() && diagH.is_contiguous() && Delta.is_contiguous() && Xt.is_contiguous(), "contiguous2");
  TORCH_CHECK(dq.numel() >= E*M*16, "dq size");
  TORCH_CHECK(Hreg.size(0)==E && Hreg.size(1)==N && Hreg.size(2)==N, "Hreg shape");
  int64_t NWX=Xt.numel();
  TORCH_CHECK(NWX >= E*16*(M/256)*256, "Xt size");
  int nb=(int)((s0+1023)/1024);
  dim3 grid(nb, (unsigned)((M+127)/128), (unsigned)E);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  bcd_g_update_kernel<<<grid,256,0,stream>>>(G.data_ptr<float>(), dq.data_ptr<float>(),
      Hreg.data_ptr<float>(), V.data_ptr<float>(), diagH.data_ptr<float>(),
      Delta.data_ptr<float>(), Xt.data_ptr<float>(), E, M, N, (int)s0);
}

void bcd_prep_row_update_dj(torch::Tensor P, torch::Tensor Delta, torch::Tensor V,
        torch::Tensor Hreg, torch::Tensor G, torch::Tensor active, torch::Tensor acc_out,
        torch::Tensor dJout, torch::Tensor dQout, torch::Tensor words_dst, torch::Tensor words_src,
        int64_t s0, int64_t Bp){
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int nt=(int)(M/256);
  TORCH_CHECK(M%256==0 && Bp==16, "shape/Bp must 16");
  TORCH_CHECK(P.is_contiguous() && Delta.is_contiguous() && V.is_contiguous(), "P/Delta/V contiguous");
  TORCH_CHECK(P.numel() >= E*Bp*nt*256, "P size");
  int64_t NW=words_src.size(-1);
  TORCH_CHECK(words_dst.is_contiguous() && words_src.is_contiguous(), "words contiguous");
  TORCH_CHECK(dQout.numel() >= E*M*Bp && acc_out.numel() >= E*nt, "dQ/acc size");
  TORCH_CHECK(dJout.is_contiguous() && dJout.numel() >= E*nt, "dJ size");
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  bcd_prep_row_update_kernel<16><<<E*nt,1024,0,stream>>>(
      P.data_ptr<float>(), Delta.data_ptr<float>(), V.data_ptr<float>(),
      Hreg.data_ptr<float>(), G.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(active.data_ptr<bool>()),
      reinterpret_cast<uint8_t*>(acc_out.data_ptr<bool>()), dJout.data_ptr<float>(),
      dQout.data_ptr<float>(), words_dst.data_ptr<int64_t>(), words_src.data_ptr<int64_t>(),
      NW, E, M, N, (int)s0);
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
// ---- fast RMS proxy in U-domain: sqrt(sum_mn sv_n^2 (su_m V_mn - Wrot_mn)^2 / den) ----
__global__ void rms_rel_u_kernel(const float* __restrict__ V, const float* __restrict__ su,
        const float* __restrict__ Wrot, const float* __restrict__ sv,
        float* __restrict__ part, int64_t M, int64_t N, int nsplit){
  int e=blockIdx.y;
  int sp=blockIdx.x;
  int tid=threadIdx.x;
  int64_t base=(int64_t)e*M*N;
  const float* Ve=V+base;
  const float* We=Wrot+base;
  const float* sue=su+((int64_t)e*M);
  const float* sve=sv+((int64_t)e*N);
  int64_t row0=(int64_t)sp*M/nsplit;
  int64_t row1=(int64_t)(sp+1)*M/nsplit;
  float acc=0.f;
  for(int64_t m=row0+tid; m<row1; m+=blockDim.x){
    float sm=sue[m];
    const float* vr=Ve+m*N;
    const float* wr=We+m*N;
    int n=0;
    for(; n+4<=N; n+=4){
      float4 v=*reinterpret_cast<const float4*>(vr+n);
      float4 w=*reinterpret_cast<const float4*>(wr+n);
      float4 svv=*reinterpret_cast<const float4*>(sve+n);
      float d0=sm*v.x-w.x, d1=sm*v.y-w.y, d2=sm*v.z-w.z, d3=sm*v.w-w.w;
      acc += svv.x*d0*d0 + svv.y*d1*d1 + svv.z*d2*d2 + svv.w*d3*d3;
    }
    for(; n<N; n++){
      float d=sm*vr[n]-wr[n];
      acc += sve[n]*d*d;
    }
  }
  __shared__ float sred[256];
  sred[tid]=acc;
  __syncthreads();
  for(int off=128;off>0;off>>=1){
    if(tid<off) sred[tid]+=sred[tid+off];
    __syncthreads();
  }
  if(tid==0) part[(int64_t)e*nsplit+sp]=sred[0];
}

torch::Tensor rms_rel_u_batch(torch::Tensor V, torch::Tensor su, torch::Tensor Wrot,
        torch::Tensor sv, int64_t nsplit_){
  TORCH_CHECK(V.is_cuda() && V.is_contiguous() && V.scalar_type()==torch::kFloat32, "V f32 cuda contiguous");
  TORCH_CHECK(su.is_contiguous() && Wrot.is_contiguous() && sv.is_contiguous(), "contiguous");
  int64_t E=V.size(0), M=V.size(1), N=V.size(2);
  int ns=(int)nsplit_;
  auto part=torch::empty({E,(int64_t)ns}, V.options());
  dim3 grid((unsigned)ns, (unsigned)E);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  rms_rel_u_kernel<<<grid,256,0,stream>>>(V.data_ptr<float>(), su.data_ptr<float>(),
      Wrot.data_ptr<float>(), sv.data_ptr<float>(), part.data_ptr<float>(), M, N, ns);
  return part;
}

// ---- batched lower-triangular inverse for 64x64 Cholesky blocks ----
__global__ void tri_inv_lower_kernel(const float* __restrict__ L, float* __restrict__ inv, int b){
  int e=blockIdx.x;
  extern __shared__ float sL[];
  int tid=threadIdx.x;
  const float* Lb=L + (int64_t)e*b*b;
  for(int i=tid;i<b*b;i+=blockDim.x) sL[i]=Lb[i];
  __syncthreads();
  float* ob=inv + (int64_t)e*b*b;
  if(tid<b){
    int j=tid;
    float d=1.f/sL[j*b+j];
    for(int i=0;i<j;i++) ob[i*b+j]=0.f;
    ob[j*b+j]=d;
    for(int i=j+1;i<b;i++){
      const float* Li=sL+i*b;
      float acc=0.f;
      for(int k=j;k<i;k++) acc += Li[k]*ob[k*b+j];
      ob[i*b+j]=-acc/sL[i*b+i];
    }
  }
}

torch::Tensor tri_inv_lower(torch::Tensor L){
  TORCH_CHECK(L.is_cuda() && L.scalar_type()==torch::kFloat32, "f32 cuda");
  int64_t E=L.size(0); int b=(int)L.size(1);
  TORCH_CHECK(L.dim()==3 && L.size(2)==b && b<=256, "tri_inv_lower shape");
  auto Lc=L.contiguous();
  auto out=torch::empty_like(Lc);
  size_t smem=(size_t)b*b*sizeof(float);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  int nb=(b<32)?32:b;
  tri_inv_lower_kernel<<<(unsigned)E, (unsigned)nb, smem, stream>>>(Lc.data_ptr<float>(), out.data_ptr<float>(), b);
  return out;
}

// ---- fast in-place block Hadamard transforms for build_ctx ----
__global__ void fwht_lastdim_kernel(float* __restrict__ x, int blk, float scale, int64_t nvec){
  int64_t v=blockIdx.x;
  if(v>=nvec) return;
  float* p=x + v*(int64_t)blk;
  extern __shared__ float sm[];
  int tid=threadIdx.x, nth=blockDim.x;
  for(int i=tid;i<blk;i+=nth) sm[i]=p[i];
  __syncthreads();
  for(int h=1;h<blk;h<<=1){
    int step=h<<1;
    for(int idx=tid; idx<(blk>>1); idx+=nth){
      int seg=idx/h; int j=idx-seg*h;
      int i0=seg*step+j, i1=i0+h;
      float a=sm[i0], b=sm[i1];
      sm[i0]=a+b; sm[i1]=a-b;
    }
    __syncthreads();
  }
  for(int i=tid;i<blk;i+=nth) p[i]=sm[i]*scale;
  __syncthreads();
}

torch::Tensor fwht_lastdim_(torch::Tensor x, int64_t blk_){
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==torch::kFloat32, "contiguous f32 cuda");
  int blk=(int)blk_;
  TORCH_CHECK(blk>0 && (blk&(blk-1))==0, "blk pow2");
  TORCH_CHECK(x.numel()%blk==0, "numel%blk");
  int64_t nvec=x.numel()/blk;
  float scale=1.f/sqrtf((float)blk);
  size_t smem=(size_t)blk*sizeof(float);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  fwht_lastdim_kernel<<<(unsigned)nvec,256,smem,stream>>>(x.data_ptr<float>(),blk,scale,nvec);
  return x;
}

__global__ void fwht_rows_kernel(float* __restrict__ x, int E, int M, int N, int blk, int BN, float scale){
  int64_t b=blockIdx.x;
  int ng=N/BN;
  int rbcount=M/blk;
  int perE=rbcount*ng;
  int e=(int)(b/perE);
  int rem=(int)(b-e*perE);
  int rb=rem/ng;
  int ngi=rem-rb*ng;
  int n0=ngi*BN;
  int tid=threadIdx.x, nth=blockDim.x;
  int blk_BN;
  // dynamic shared: blk*BN floats, layout row-major [r][c]
  extern __shared__ float sm[];
  int64_t base=((int64_t)e*M + (int64_t)rb*blk)*N + n0;
  for(int idx=tid; idx<blk*BN; idx+=nth){
    int r=idx/BN, c=idx-r*BN;
    sm[idx]=x[base + (int64_t)r*N + c];
  }
  __syncthreads();
  for(int h=1; h<blk; h<<=1){
    int step=h<<1;
    int npairs=(blk>>1)*BN;
    for(int idx=tid; idx<npairs; idx+=nth){
      int c=idx%BN; int pp=idx/BN;
      int seg=pp/h; int j=pp-seg*h;
      int r0=seg*step+j, r1=r0+h;
      int a=r0*BN+c, bb=r1*BN+c;
      float va=sm[a], vb=sm[bb];
      sm[a]=va+vb; sm[bb]=va-vb;
    }
    __syncthreads();
  }
  for(int idx=tid; idx<blk*BN; idx+=nth){
    int r=idx/BN, c=idx-r*BN;
    x[base + (int64_t)r*N + c]=sm[idx]*scale;
  }
  __syncthreads();
}

torch::Tensor fwht_rows_(torch::Tensor x, int64_t blk_){
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==torch::kFloat32, "contiguous f32 cuda");
  TORCH_CHECK(x.dim()==3, "x 3d");
  int E=(int)x.size(0), M=(int)x.size(1), N=(int)x.size(2);
  int blk=(int)blk_;
  TORCH_CHECK(blk>0 && (blk&(blk-1))==0 && M%blk==0, "blk pow2/M%blk");
  const int BN=4;
  TORCH_CHECK(N%BN==0, "N%BN");
  float scale=1.f/sqrtf((float)blk);
  size_t smem=(size_t)blk*BN*sizeof(float);
  int64_t nblocks=(int64_t)E*(M/blk)*(N/BN);
  hipStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  fwht_rows_kernel<<<(unsigned)nblocks,256,smem,stream>>>(x.data_ptr<float>(),E,M,N,blk,BN,scale);
  return x;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_viterbi_multi",&launch_viterbi_multi,"multi-BPW Col256 HIP Viterbi encode (Z0)");
  m.def("launch_viterbi_mode",&launch_viterbi_mode,"exp124 Viterbi encode with tb_mode/Kc/T/frac");
  m.def("launch_decode_multi",&launch_decode_multi,"multi-BPW Col256 decode");
  m.def("launch_decode_multi2",&launch_decode_multi2,"exp124 decode with tb_mode/T/frac");
  m.def("launch_viterbi_mode_g4",&launch_viterbi_mode_g4,"optimized Col256 T128 key-argmin encoder");
  m.def("launch_viterbi_mode_g4",&launch_viterbi_mode_g4_ex,"optimized Col256 T128 high-BPW encoder with square emit table");
  m.def("pack_col256_words",&pack_col256_words,"GPU Col256 lane packer");
  m.def("rms_rel_batch",&rms_rel_batch,"GPU fused RMS relative error");
  m.def("bcd_prep_xt",&bcd_prep_xt,"fused BCD Ysub/Delta transpose prep");
  m.def("bcd_prep_dq",&bcd_prep_dq,"fused BCD P/Delta/V dQ prep");
  m.def("bcd_row_update",&bcd_row_update,"fused BCD row update");
  m.def("bcd_row_update_words",&bcd_row_update_words,"fused BCD row update + word store");
  m.def("bcd_prep_row_update",&bcd_prep_row_update,"fused BCD prep_dq + row update");
  m.def("bcd_prep_row_update_dj",&bcd_prep_row_update_dj,"fused BCD prep_dq + row update with dJ");
  m.def("bcd_g_update",&bcd_g_update,"fused BCD G update");
  m.def("bcd_g_update_fused",&bcd_g_update_fused,"fused BCD G update + next Xt prep");
  m.def("iter0_prep_xt",&iter0_prep_xt,"fused iter0 Xt prep");
  m.def("iter0_update",&iter0_update,"fused iter0 V/R update");
  m.def("rms_rel_u_batch",&rms_rel_u_batch,"fast U-domain RMS partial sums");
  m.def("tri_inv_lower",&tri_inv_lower,"batched lower triangular inverse");
  m.def("fwht_lastdim_",&fwht_lastdim_,"in-place last-dim block Hadamard");
  m.def("fwht_rows_",&fwht_rows_,"in-place row-block Hadamard");
}
