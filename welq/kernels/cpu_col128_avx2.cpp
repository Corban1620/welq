// exp143 Phase 12A: P-core AVX2/FMA CPU GEMV for WELQ Col128 (Nemotron-Cascade-3)
// packed experts. Exact packed decode semantics of nemotron_decode.hip col128_dot_kernel.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <sched.h>

namespace {

template<int K>
static inline uint32_t extract_bits_w(const uint32_t* w, int bit, int width){
  int wi = bit >> 5, off = bit & 31;
  uint64_t v = (uint64_t)w[wi] >> off;
  if (wi + 1 < K) v |= (uint64_t)w[wi + 1] << (32 - off);
  return (uint32_t)(v & ((1ull << width) - 1ull));
}

template<int K, int L>
static void dot_task_nonfrac(const uint16_t* __restrict__ packed, const float* __restrict__ xrot,
                             const float* __restrict__ tabf, int tr, int ncg,
                             int cg0, int cg1, float* __restrict__ out /*128*/){
  constexpr int BP = 4 * K;
  const uint32_t wmask = (1u << (L + K)) - 1u;
  const uint32_t* base = (const uint32_t*)packed + (size_t)tr * ncg * 16 * K;
  for (int lane = 0; lane < 16; lane++){
    int pl = (lane - 1) & 15;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int cg = cg0; cg < cg1; cg++){
      const uint32_t* p = base + ((size_t)cg * 16 + lane) * K;
      const uint32_t* pp = base + ((size_t)cg * 16 + pl) * K;
      uint32_t w[K], pw[K];
      for (int j = 0; j < K; j++){ w[j] = p[j]; pw[j] = pp[j]; }
      for (int c = 0; c < 8; c++){
        uint64_t segv = extract_bits_w<K>(w, c * BP, BP);
        uint64_t prev = extract_bits_w<K>(pw, c * BP, BP);
        uint64_t bits = (segv << L) | (prev >> (BP - L));
        float xe = xrot[cg * 8 + c];
        for (int sl = 0; sl < 4; sl++){
          uint32_t Wd = (uint32_t)((bits >> (sl * K)) & (uint64_t)wmask);
          const float* e = tabf + (size_t)Wd * 2;
          acc[sl * 2 + 0] = fmaf(e[0], xe, acc[sl * 2 + 0]);
          acc[sl * 2 + 1] = fmaf(e[1], xe, acc[sl * 2 + 1]);
        }
      }
    }
    float* o = out + lane * 8;
    for (int i = 0; i < 8; i++) o[i] = acc[i];
  }
}

template<int K0, int K1, int L>
static void dot_task_frac(const uint16_t* __restrict__ packed, const float* __restrict__ xrot,
                          const float* __restrict__ tab14, const float* __restrict__ tab15,
                          const float* __restrict__ tab16, int tr, int ncg,
                          int cg0, int cg1, float* __restrict__ out){
  constexpr int LW = K0 + K1;
  constexpr int BP = 2 * LW;
  const uint16_t* base = packed + (size_t)tr * ncg * 16 * LW;
  for (int lane = 0; lane < 16; lane++){
    int pl = (lane - 1) & 15;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int cg = cg0; cg < cg1; cg++){
      const uint16_t* p = base + ((size_t)cg * 16 + lane) * LW;
      const uint16_t* pp = base + ((size_t)cg * 16 + pl) * LW;
      for (int c = 0; c < 8; c++){
        int bseg = c * BP;
        auto getbits = [LW](const uint16_t* q, int bit, int width) -> uint32_t {
          int wi = bit >> 4, off = bit & 15;
          uint64_t v = (wi < LW) ? ((uint64_t)q[wi] >> off) : 0ULL;
          if (wi + 1 < LW) v |= ((uint64_t)q[wi + 1]) << (16 - off);
          if (wi + 2 < LW) v |= ((uint64_t)q[wi + 2]) << (32 - off);
          return (uint32_t)(v & ((1ull << width) - 1ull));
        };
        uint32_t segv = getbits(p, bseg, BP);
        uint32_t top = getbits(pp, bseg + BP - L, L);
        uint32_t bits = (segv << L) | top;
        float xe = xrot[cg * 8 + c];
        for (int sl = 0; sl < 4; sl++){
          int kt = (sl & 1) ? K1 : K0;
          uint32_t mask = (1u << (L + kt)) - 1u;
          uint32_t Wd = bits & mask;
          bits >>= kt;
          const float* tab = (L + kt == 14) ? tab14 : ((L + kt == 15) ? tab15 : tab16);
          const float* e = tab + (size_t)Wd * 2;
          acc[sl * 2 + 0] = fmaf(e[0], xe, acc[sl * 2 + 0]);
          acc[sl * 2 + 1] = fmaf(e[1], xe, acc[sl * 2 + 1]);
        }
      }
    }
    float* o = out + lane * 8;
    for (int i = 0; i < 8; i++) o[i] = acc[i];
  }
}

static inline void pin_thread(const int* cpus, int ncpus, int tid){
  if (!cpus || ncpus <= 0) return;
  static thread_local int last_cpu = -1;
  int cpu = cpus[tid % ncpus];
  if (cpu == last_cpu) return;
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
  sched_setaffinity(0, sizeof(set), &set);
  last_cpu = cpu;
}

} // namespace

extern "C" {

// tabf layout: 2^14 float2 (tab14) @0, 2^15 (tab15) @32768 floats, 2^16 (tab16) @98304 floats.
// (Caller passes base float table containing [tab14,tab15,tab16] each expanded to float pairs.)
void cpu_col128_dot_raw(const uint16_t* packed_expert, const float* xrot_slot,
                        const float* tabf, int M, int N, int K, int K2, int L,
                        float* out, int nthreads, const int* cpus, int ncpus){
  if (nthreads < 1) nthreads = 1;
  int ntr = M / 128;
  int ncg = N / 8;
  int target_chunks = std::max(1, (nthreads * 4 + ntr - 1) / ntr);
  target_chunks = std::min(target_chunks, ncg);
  int chunk = (ncg + target_chunks - 1) / target_chunks;
  int nchunks = (ncg + chunk - 1) / chunk;
  static std::vector<float> scratch;
  scratch.assign((size_t)ntr * nchunks * 128, 0.0f);
  const float* tab14 = tabf;
  const float* tab15 = tabf + (size_t)16384 * 2;
  const float* tab16 = tabf + (size_t)16384 * 2 + (size_t)32768 * 2;
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    pin_thread(cpus, ncpus, tid);
    #pragma omp for schedule(dynamic, 1)
    for (int task = 0; task < ntr * nchunks; task++){
      int tr = task / nchunks;
      int ch = task % nchunks;
      int cg0 = ch * chunk, cg1 = std::min(ncg, cg0 + chunk);
      float* dst = scratch.data() + ((size_t)task * 128);
      if (K2 != 0){
        if (K == 4 && K2 == 5) dot_task_frac<4,5,10>(packed_expert, xrot_slot, tab14, tab15, tab16, tr, ncg, cg0, cg1, dst);
        else dot_task_frac<5,6,10>(packed_expert, xrot_slot, tab14, tab15, tab16, tr, ncg, cg0, cg1, dst);
      } else {
        if (K == 4) dot_task_nonfrac<4,10>(packed_expert, xrot_slot, tab14, tr, ncg, cg0, cg1, dst);
        else if (K == 5) dot_task_nonfrac<5,9>(packed_expert, xrot_slot, tab14, tr, ncg, cg0, cg1, dst);
        else if (K == 6) dot_task_nonfrac<6,8>(packed_expert, xrot_slot, tab14, tr, ncg, cg0, cg1, dst);
        else if (K == 7) dot_task_nonfrac<7,8>(packed_expert, xrot_slot, tab15, tr, ncg, cg0, cg1, dst);
        else dot_task_nonfrac<8,8>(packed_expert, xrot_slot, tab16, tr, ncg, cg0, cg1, dst);
      }
    }
  }
  for (int tr = 0; tr < ntr; tr++){
    for (int r = 0; r < 128; r++){
      float s = 0.0f;
      for (int ch = 0; ch < nchunks; ch++) s += scratch[((size_t)(tr * nchunks + ch) * 128) + r];
      out[tr * 128 + r] = s;
    }
  }
  (void)L;
}

void cpu_col128_set_affinity(int nthreads, const int* cpus, int ncpus){
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    pin_thread(cpus, ncpus, tid);
  }
}

} // extern "C"
