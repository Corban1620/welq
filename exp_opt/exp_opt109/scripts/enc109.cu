// exp104: native gfx1201 HIP tile-parallel Viterbi encoder (fwd snapshots + bwd segment backtrack).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#define DEV_INLINE __device__ __forceinline__
// One workgroup (blockDim = NSTATES threads) per tile. dp exchanged via LDS each step.
// snap: [ntiles, nseg+1, NSTATES] float snapshots at segment boundaries (seg boundaries every SEG steps; snap[0] implicit dp0).
// best_state: [ntiles] int32.
template<int L,int KK,int VV,int SEG>
__global__ void __launch_bounds__(1024) viterbi_fwd_kernel(const float* __restrict__ X, const float* __restrict__ emit,
    const float* __restrict__ Wts, float* __restrict__ snap, int32_t* __restrict__ best_state, int nsteps_total){
  constexpr int S=1<<L; constexpr int E=1<<KK;
  __shared__ float s_dp[1024];
  __shared__ float s_x[4];
  int tile=blockIdx.x;
  int s=threadIdx.x;
  int nseg=(nsteps_total+SEG-1)/SEG;
  float dp=0.f;
  if (s!=0) dp=1e30f;
  const float* xtile=X+(size_t)tile*256;
  const float* wtile=Wts? Wts+(size_t)tile*256 : nullptr;
  for(int t=0;t<nsteps_total;t++){
    if (t%SEG==0){
      if (s<1024) snap[((size_t)tile*(nseg+1)+(t/SEG))*S+s]=dp;
    }
    s_dp[s]=dp;
    __syncthreads();
    // load x_t[V], w_t[V] into registers (all threads same)
    float xv[4]={0,0,0,0}; float wv[4]={1,1,1,1};
    #pragma unroll
    for(int v=0;v<VV;v++){ xv[v]=xtile[t*VV+v]; if (wtile) wv[v]=wtile[t*VV+v]; }
    float best=1e30f;
    if constexpr (L>=KK){
      int nb=s>>(L-KK);
      #pragma unroll
      for(int b=0;b<E;b++){
        int pred=((s<<KK)&((1<<L)-1))|b;
        float c=s_dp[pred];
        int win=pred|(nb<<L);
        #pragma unroll
        for(int v=0;v<VV;v++){ float e=emit[(size_t)win*VV+v]; float d=xv[v]-e; c+=wv[v]*d*d; }
        if (c<best) best=c;
      }
    } else {
      #pragma unroll
      for(int sp=0;sp<S;sp++){
        #pragma unroll
        for(int nb=0;nb<(1<<(KK-L));nb++){
          int nbv=(s<<(KK-L))+nb;
          float c=s_dp[sp];
          int win=sp|(nbv<<L);
          #pragma unroll
          for(int v=0;v<VV;v++){ float e=emit[(size_t)win*VV+v]; float d=xv[v]-e; c+=wv[v]*d*d; }
          if (c<best) best=c;
        }
      }
    }
    dp=best;
    __syncthreads();
  }
  if (nsteps_total%SEG==0 || true){
    // final snapshot slot nseg (dp after all steps) if not already written (written when t%nseg boundary hits only <nsteps)
    snap[((size_t)tile*(nseg+1)+nseg)*S+s]=dp;
  }
  if (s==0){
    const float* fin=snap+((size_t)tile*(nseg+1)+nseg)*S;
    int bi=0; float bv=fin[0];
    for(int i=1;i<S;i++){ if (fin[i]<bv){ bv=fin[i]; bi=i; } }
    best_state[tile]=bi;
  }
}
// Backward: per tile, walk segments in reverse; recompute segment DP from snapshot keeping bp in LDS [SEG][S] uint8.
template<int L,int KK,int VV,int SEG>
__global__ void __launch_bounds__(1024) viterbi_bwd_kernel(const float* __restrict__ X, const float* __restrict__ emit,
    const float* __restrict__ Wts, const float* __restrict__ snap, const int32_t* __restrict__ best_state,
    uint64_t* __restrict__ words, int nsteps_total){
  constexpr int S=1<<L; constexpr int E=1<<KK;
  __shared__ float s_dp[1024];
  __shared__ uint8_t s_bp[16*1024];
  int tile=blockIdx.x;
  int s=threadIdx.x;
  int nseg=(nsteps_total+SEG-1)/SEG;
  const float* xtile=X+(size_t)tile*256;
  const float* wtile=Wts? Wts+(size_t)tile*256 : nullptr;
  uint64_t mywords[8]={0,0,0,0,0,0,0,0};
  int state=0;
  if (s==0) state=best_state[tile];
  // broadcast state via shared
  __shared__ int s_state;
  if (s==0) s_state=state;
  __syncthreads();
  state=s_state;
  for(int seg=nseg-1;seg>=0;seg--){
    int t0=seg*SEG;
    int t1=min(t0+SEG,nsteps_total);
    // load dp snapshot at seg boundary into registers distributed: dp_reg = snap[seg][s]
    float dp=snap[((size_t)tile*(nseg+1)+seg)*S+s];
    // local copy for segment recompute: keep dp values in LDS exchange each step like fwd
    for(int t=t0;t<t1;t++){
      s_dp[s]=dp;
      __syncthreads();
      float xv[4]={0,0,0,0}; float wv[4]={1,1,1,1};
      #pragma unroll
      for(int v=0;v<VV;v++){ xv[v]=xtile[t*VV+v]; if (wtile) wv[v]=wtile[t*VV+v]; }
      float best=1e30f; int bb=0;
      if constexpr (L>=KK){
        int nb=s>>(L-KK);
        #pragma unroll
        for(int b=0;b<E;b++){
          int pred=((s<<KK)&((1<<L)-1))|b;
          float c=s_dp[pred];
          int win=pred|(nb<<L);
          #pragma unroll
          for(int v=0;v<VV;v++){ float e=emit[(size_t)win*VV+v]; float d=xv[v]-e; c+=wv[v]*d*d; }
          if (c<best){ best=c; bb=b; }
        }
      } else {
        #pragma unroll
        for(int sp=0;sp<S;sp++){
          #pragma unroll
          for(int nb=0;nb<(1<<(KK-L));nb++){
            int nbv=(s<<(KK-L))+nb;
            float c=s_dp[sp];
            int win=sp|(nbv<<L);
            #pragma unroll
            for(int v=0;v<VV;v++){ float e=emit[(size_t)win*VV+v]; float d=xv[v]-e; c+=wv[v]*d*d; }
            if (c<best){ best=c; bb=sp*(1<<(KK-L))+nb; }
          }
        }
      }
      dp=best;
      s_bp[(t-t0)*S+s]=(uint8_t)bb;
      __syncthreads();
    }
    // backtrack segment: thread0 scalar (SEG<=16 steps)
    if (s==0){
      for(int t=t1-1;t>=t0;t--){
        int b=s_bp[(t-t0)*S+state];
        int nb;
        if (L>=KK) nb=(state>>(L-KK));
        else nb=(state<<(KK-L))|(b&((1<<(KK-L))-1));
        int bitpos=t*KK;
        mywords[bitpos>>6]|=((uint64_t)(uint32_t)nb<<(bitpos&63));
        if ((bitpos&63) && (bitpos>>6)+1<8) mywords[(bitpos>>6)+1]|=((uint64_t)(uint32_t)nb>>(64-(bitpos&63)));
        if (L>=KK) state=((state<<KK)&((1<<L)-1))|b;
        else state=(b>>(KK-L));
      }
      s_state=state;
    }
    __syncthreads();
    state=s_state;
  }
  if (s==0){
    #pragma unroll
    for(int i=0;i<8;i++) words[(size_t)tile*8+i]=mywords[i];
  }
}
void launch_viterbi(torch::Tensor X, torch::Tensor emit, torch::Tensor Wts, torch::Tensor words, int64_t var){
  // var: 4=V2-L14 (L10,k4,V2), 5=V2-L12 (L8,k4,V2), 6=V4 (L8,k8,V4)
  int64_t ntiles=X.size(0);
  int V = (var==6||var==7)?4:2;
  int T = 256/V;
  const int SEG=16;
  int nseg=(T+SEG-1)/SEG;
  int S = (var==4)?1024:256;
  auto opts=torch::TensorOptions().dtype(torch::kFloat32).device(X.device());
  torch::Tensor snap=torch::empty({ntiles*(nseg+1)*S},opts);
  torch::Tensor best=torch::empty({ntiles},opts.dtype(torch::kInt32));
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const float* wp = Wts.numel()>0? Wts.data_ptr<float>() : nullptr;
  #define LV(KK_,LL_,VV_) \
    if (var==4){ viterbi_fwd_kernel<10,4,2,16><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),T); \
      viterbi_bwd_kernel<10,4,2,16><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),(uint64_t*)words.data_ptr<int64_t>(),T); } \
    else if (var==5){ viterbi_fwd_kernel<8,4,2,16><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),T); \
      viterbi_bwd_kernel<8,4,2,16><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),(uint64_t*)words.data_ptr<int64_t>(),T); } \
    else if (var==8){ viterbi_fwd_kernel<12,4,2,16><<<(unsigned)ntiles,1024,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),T); \
      viterbi_bwd_kernel<12,4,2,16><<<(unsigned)ntiles,1024,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),(uint64_t*)words.data_ptr<int64_t>(),T); } \
    else if (var==7){ viterbi_fwd_kernel<7,8,4,16><<<(unsigned)ntiles,128,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),T); \
      viterbi_bwd_kernel<7,8,4,16><<<(unsigned)ntiles,128,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),(uint64_t*)words.data_ptr<int64_t>(),T); } \
    else { viterbi_fwd_kernel<8,8,4,16><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),T); \
      viterbi_bwd_kernel<8,8,4,16><<<(unsigned)ntiles,S,0,stream>>>(X.data_ptr<float>(),emit.data_ptr<float>(),wp,snap.data_ptr<float>(),best.data_ptr<int32_t>(),(uint64_t*)words.data_ptr<int64_t>(),T); }
  LV(0,0,0)
  #undef LV
}

// decode: one thread per tile, serial steps in registers from words [ntiles,8] int64
template<int L,int KK,int VV>
__global__ void decode_tiles_kernel(const int64_t* __restrict__ words, const float* __restrict__ emit, float* __restrict__ out, int ntiles){
  int tile=blockIdx.x*blockDim.x+threadIdx.x;
  if (tile>=ntiles) return;
  const int64_t* w=words+(size_t)tile*8;
  uint32_t state=0;
  constexpr int T=256/VV;
  #pragma unroll 1
  for(int t=0;t<T;t++){
    int bitpos=t*KK; int wi=bitpos>>6; int off=bitpos&63;
    uint64_t lo=(uint64_t)w[wi];
    uint64_t hi=(wi+1<8)?(uint64_t)w[wi+1]:0;
    uint32_t nb=(uint32_t)(((lo>>off)|(off? (hi<<(64-off)):0))&((1u<<KK)-1u));
    uint32_t W=state|(nb<<L);
    #pragma unroll
    for(int v=0;v<VV;v++) out[(size_t)tile*256+t*VV+v]=emit[(size_t)W*VV+v];
    state=(W>>KK)&((L>=32)?0xFFFFFFFFu:((1u<<L)-1u));
  }
}
void launch_decode_tiles(torch::Tensor words, torch::Tensor emit, torch::Tensor out, int64_t var){
  int ntiles=words.size(0);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  int blocks=(ntiles+255)/256;
  const int64_t* wp=(const int64_t*)words.data_ptr();
  if (var==4) decode_tiles_kernel<10,4,2><<<blocks,256,0,stream>>>(wp,emit.data_ptr<float>(),out.data_ptr<float>(),ntiles);
  else if (var==5) decode_tiles_kernel<8,4,2><<<blocks,256,0,stream>>>(wp,emit.data_ptr<float>(),out.data_ptr<float>(),ntiles);
  else if (var==7) decode_tiles_kernel<7,8,4><<<blocks,256,0,stream>>>(wp,emit.data_ptr<float>(),out.data_ptr<float>(),ntiles);
  else if (var==8) decode_tiles_kernel<12,4,2><<<blocks,256,0,stream>>>(wp,emit.data_ptr<float>(),out.data_ptr<float>(),ntiles);
  else { decode_tiles_kernel<8,8,4><<<blocks,256,0,stream>>>(wp,emit.data_ptr<float>(),out.data_ptr<float>(),ntiles); }
}
// ================= exp109: fast native gfx1201 Viterbi for V4-L15 (L=7,k=8,V=4,T=64) =================
// 128 threads/WG = 1 thread per next-state, loops 256 incoming edges (sp*2+low); transposed fp16 emit T[e*128+s];
// backpointers kept in 8KB LDS (single pass). Initial state q_0=0 forced.
__global__ void __launch_bounds__(128) v4_fast_fwd_kernel(const float* __restrict__ X, const uint2* __restrict__ T,
    const float* __restrict__ Wts, uint64_t* __restrict__ words, int ntiles){
  int tile=blockIdx.x;
  int s=threadIdx.x;
  __shared__ float s_dp[128];
  __shared__ uint8_t s_bp[64*128];
  const float* xt=X+(size_t)tile*256;
  const float* wt=Wts? Wts+(size_t)tile*256 : nullptr;
  float dp=(s==0)? 0.f : 1e30f;
  for(int t=0;t<64;t++){
    float x0=xt[t*4+0], x1=xt[t*4+1], x2=xt[t*4+2], x3=xt[t*4+3];
    float w0=1.f,w1=1.f,w2=1.f,w3=1.f;
    if (wt){ w0=wt[t*4+0]; w1=wt[t*4+1]; w2=wt[t*4+2]; w3=wt[t*4+3]; }
    s_dp[s]=dp;
    __syncthreads();
    float best=1e30f; int bb=0;
    #pragma unroll 4
    for(int e=0;e<256;e++){
      const uint2 raw=T[(size_t)e*128+s];
      __half2 ha=*reinterpret_cast<const __half2*>(&raw.x);
      __half2 hb=*reinterpret_cast<const __half2*>(&raw.y);
      float2 fa=__half22float2(ha); float2 fb=__half22float2(hb);
      float d0=x0-fa.x, d1=x1-fa.y, d2=x2-fb.x, d3=x3-fb.y;
      float c=s_dp[e>>1] + (w0*d0*d0 + w1*d1*d1 + w2*d2*d2 + w3*d3*d3);
      if(c<best){ best=c; bb=e; }
    }
    dp=best;
    s_bp[t*128+s]=(uint8_t)bb;
    __syncthreads();
  }
  s_dp[s]=dp;
  __syncthreads();
  if (s==0){
    float bv=s_dp[0]; int bi=0;
    for(int i=1;i<128;i++){ if(s_dp[i]<bv){ bv=s_dp[i]; bi=i; } }
    int state=bi;
    uint64_t myw[8]={0,0,0,0,0,0,0,0};
    for(int t=63;t>=0;t--){
      int b=(int)s_bp[t*128+state];
      uint32_t nb=(uint32_t)((state<<1)|(b&1));
      int bitpos=t*8; int wi=bitpos>>6; int off=bitpos&63;
      myw[wi]|=(uint64_t)nb<<off;
      if (off && wi+1<8) myw[wi+1]|=((uint64_t)nb>>(64-off));
      state=b>>1;
    }
    for(int i=0;i<8;i++) words[(size_t)tile*8+i]=myw[i];
  }
}
void launch_viterbi_v4_fast(torch::Tensor X, torch::Tensor T, torch::Tensor Wts, torch::Tensor words){
  int ntiles=X.size(0);
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const float* wp = Wts.numel()>0? Wts.data_ptr<float>() : nullptr;
  v4_fast_fwd_kernel<<<(unsigned)ntiles,128,0,stream>>>(X.data_ptr<float>(),(const uint2*)T.data_ptr(),wp,(uint64_t*)words.data_ptr<int64_t>(),ntiles);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("launch_viterbi",&launch_viterbi);
  m.def("launch_decode_tiles",&launch_decode_tiles);
  m.def("launch_viterbi_v4_fast",&launch_viterbi_v4_fast);
}
