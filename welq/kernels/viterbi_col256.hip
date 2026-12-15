// WELQ V2-Col256 multi-BPW native gfx1201 HIP Viterbi encoder/decoder.
// One templated forward/backward kernel pair supports:
//   k=4 L=10 (2.0 bpw), k=5 L=9/10 (2.5), k=6 L=8/9 (3.0),
//   k=7 L=8 (3.5), k=8 L=8 (4.0). Zero cross-tile state (start state 0).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/amd_detail/amd_hip_fp16.h>
#include <cstdint>
#include <cmath>

constexpr int CT_T = 128;
constexpr int CT_SEG = 16;
constexpr int CT_NSEG = CT_T / CT_SEG;

template<int L,int K>
__device__ __forceinline__ void ct_step_eval(const float* __restrict__ s_dp,
        const uint32_t* __restrict__ emit_u32, float x0, float x1, float w0, float w1,
        int s, float& best, int& bb){
  constexpr int S=(1<<L); constexpr int MASK=S-1; constexpr int E=(1<<K);
  const int nb = s >> (L - K);
  const int predbase = (s << K) & MASK;
  const int wbase = (nb << L) | predbase;
  const uint32_t* ep = emit_u32 + wbase;
  best = 1e30f; bb = 0;
  // E is always a multiple of 4 and wbase is 4-word aligned.
  for(int b=0; b<E; b+=4){
    uint4 raw = *reinterpret_cast<const uint4*>(ep + b);
    uint32_t raw4[4] = {raw.x, raw.y, raw.z, raw.w};
    #pragma unroll
    for(int i=0;i<4;i++){
      int edge = b+i;
      __half2 hw = *reinterpret_cast<const __half2*>(&raw4[i]);
      float2 ew = __half22float2(hw);
      int pred = predbase | edge;
      float d0 = x0 - ew.x;
      float d1 = x1 - ew.y;
      float c = s_dp[pred] + fmaf(w0, d0*d0, w1*d1*d1);
      if(c < best){ best = c; bb = edge; }
    }
  }
}

template<int L,int K>
__global__ void __launch_bounds__(1024) viterbi_multi_fwd(const float* __restrict__ X,
        const uint32_t* __restrict__ emit_u32, const float* __restrict__ Wts,
        float* __restrict__ snap, int32_t* __restrict__ best_state, int ntiles){
  constexpr int S=(1<<L); constexpr int T=128;
  __shared__ float s_dp[1024];
  int tile=blockIdx.x;
  int s=threadIdx.x;
  const float* xt = X + (size_t)tile*256;
  const float* wt = Wts ? Wts + (size_t)tile*256 : nullptr;
  float dp = (s==0) ? 0.f : 1e30f;
  for(int t=0;t<T;t++){
    if((t % CT_SEG)==0){
      snap[((size_t)tile*(CT_NSEG+1)+(t/CT_SEG))*S + s]=dp;
    }
    s_dp[s]=dp;
    __syncthreads();
    float x0=xt[2*t], x1=xt[2*t+1];
    float w0=1.f, w1=1.f;
    if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; }
    float best; int bb;
    ct_step_eval<L,K>(s_dp,emit_u32,x0,x1,w0,w1,s,best,bb);
    dp=best;
    __syncthreads();
  }
  snap[((size_t)tile*(CT_NSEG+1)+CT_NSEG)*S + s]=dp;
  __syncthreads();
  if(s==0){
    const float* fin=snap+((size_t)tile*(CT_NSEG+1)+CT_NSEG)*S;
    int bi=0; float bv=fin[0];
    for(int i=1;i<S;i++){ if(fin[i]<bv){ bv=fin[i]; bi=i; } }
    best_state[tile]=bi;
  }
}

template<int L,int K>
__global__ void __launch_bounds__(1024) viterbi_multi_bwd(const float* __restrict__ X,
        const uint32_t* __restrict__ emit_u32, const float* __restrict__ Wts,
        const float* __restrict__ snap, const int32_t* __restrict__ best_state,
        uint64_t* __restrict__ words, int ntiles){
  constexpr int S=(1<<L); constexpr int MASK=S-1; constexpr int NW=2*K;
  __shared__ float s_dp[1024];
  __shared__ uint8_t s_bp[CT_SEG*S];
  __shared__ uint64_t s_words[16];
  __shared__ int s_state;
  int tile=blockIdx.x;
  int s=threadIdx.x;
  const float* xt = X + (size_t)tile*256;
  const float* wt = Wts ? Wts + (size_t)tile*256 : nullptr;
  if(s==0){
    for(int i=0;i<NW;i++) s_words[i]=0;
    s_state=best_state[tile];
  }
  __syncthreads();
  int state=s_state;
  for(int seg=CT_NSEG-1; seg>=0; seg--){
    int t0=seg*CT_SEG, t1=t0+CT_SEG;
    float dp=snap[((size_t)tile*(CT_NSEG+1)+seg)*S + s];
    for(int t=t0;t<t1;t++){
      s_dp[s]=dp;
      __syncthreads();
      float x0=xt[2*t], x1=xt[2*t+1];
      float w0=1.f, w1=1.f;
      if(wt){ w0=wt[2*t]; w1=wt[2*t+1]; }
      float best; int bb;
      ct_step_eval<L,K>(s_dp,emit_u32,x0,x1,w0,w1,s,best,bb);
      s_bp[(t-t0)*S + s]=(uint8_t)bb;
      dp=best;
      __syncthreads();
    }
    if(s==0){
      for(int t=t1-1;t>=t0;t--){
        int b=s_bp[(t-t0)*S + state];
        int nb = (state >> (L - K));
        int bitpos = t*K;
        int wi = bitpos >> 6;
        int off = bitpos & 63;
        uint64_t val = (uint64_t)(uint32_t)nb;
        s_words[wi] |= val << off;
        if(off + K > 64) s_words[wi+1] |= val >> (64 - off);
        state = ((state << K) & MASK) | b;
      }
      s_state=state;
    }
    __syncthreads();
    state=s_state;
  }
  if(s==0){
    for(int i=0;i<NW;i++) words[(size_t)tile*NW + i]=s_words[i];
  }
}

template<int L,int K>
__global__ void __launch_bounds__(256) decode_multi_kernel(const int64_t* __restrict__ words,
        const uint32_t* __restrict__ emit_u32, float* __restrict__ out, int ntiles){
  int tile=blockIdx.x*blockDim.x+threadIdx.x;
  if(tile>=ntiles) return;
  constexpr int NW=2*K; constexpr int MASK=(1<<L)-1;
  const int64_t* w=words+(size_t)tile*NW;
  uint32_t state=0;
  float* o=out+(size_t)tile*256;
  for(int t=0;t<CT_T;t++){
    int bit=t*K, wi=bit>>6, off=bit&63;
    uint64_t lo=(uint64_t)w[wi];
    uint64_t hi=(wi+1<NW)?(uint64_t)w[wi+1]:0;
    uint32_t comb=(uint32_t)((lo>>off)|(off? (hi<<(64-off)):0));
    uint32_t nb=comb & ((1u<<K)-1u);
    uint32_t W=state | (nb<<L);
    __half2 hw=*reinterpret_cast<const __half2*>(&emit_u32[W]);
    float2 ew=__half22float2(hw);
    o[2*t]=ew.x; o[2*t+1]=ew.y;
    state=(W>>K) & (uint32_t)MASK;
  }
}

void launch_viterbi_multi(torch::Tensor X, torch::Tensor emit_u32, torch::Tensor Wts, torch::Tensor words,
                          int64_t k_, int64_t L_, int64_t block256){
  int ntiles=(int)X.size(0);
  int k=(int)k_, L=(int)L_;
  int NW=2*k;
  auto opts=torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
  int S=1<<L;
  torch::Tensor snap=torch::empty({(int64_t)ntiles*(CT_NSEG+1)*S},opts);
  torch::Tensor best=torch::empty({ntiles},opts.dtype(torch::kInt32));
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const float* wp = Wts.numel()>0 ? Wts.data_ptr<float>() : nullptr;
  #define LVT(K_,L_) if(k==K_ && L==L_){ \
    viterbi_multi_fwd<L_,K_><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit_u32.data_ptr<uint32_t>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),ntiles); \
    viterbi_multi_bwd<L_,K_><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit_u32.data_ptr<uint32_t>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),(uint64_t*)words.data_ptr<int64_t>(),ntiles); }
  LVT(4,10)
  LVT(5,9) LVT(5,10)
  LVT(6,8) LVT(6,9)
  LVT(7,8)
  LVT(8,8)
  #undef LVT
  (void)NW; (void)block256;
}

void launch_decode_multi(torch::Tensor words, torch::Tensor emit_u32, torch::Tensor out, int64_t k_, int64_t L_){
  int ntiles=(int)words.size(0);
  int k=(int)k_, L=(int)L_;
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int blocks=(ntiles+255)/256;
  #define LVD(K_,L_) if(k==K_ && L==L_){ decode_multi_kernel<L_,K_><<<blocks,256,0,stream>>>((const int64_t*)words.data_ptr<int64_t>(),emit_u32.data_ptr<uint32_t>(),out.data_ptr<float>(),ntiles); return; }
  LVD(4,10)
  LVD(5,9) LVD(5,10)
  LVD(6,8) LVD(6,9)
  LVD(7,8)
  LVD(8,8)
  #undef LVD
  TORCH_CHECK(false,"unsupported (k,L)");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_viterbi_multi",&launch_viterbi_multi,"multi-BPW Col256 HIP Viterbi encode");
  m.def("launch_decode_multi",&launch_decode_multi,"multi-BPW Col256 decode");
}
