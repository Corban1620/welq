// exp143 Phase 12A: P-core AVX2/FMA CPU GEMV for WELQ Col256 packed experts.
// Exact decode semantics of qwen4_decode.hip moe_gateup_split_body / moe_down_fast_body.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <sched.h>
#include <immintrin.h>

namespace {

template<int K>
static inline uint32_t extract_col_seg(const uint32_t* w, int c){
  constexpr int BP = 4 * K;
  if constexpr (BP == 32) { return w[c]; }
  else {
    constexpr uint32_t mask = (1u << BP) - 1u;
    int bit = c * BP;
    int wi = bit >> 5;
    int off = bit & 31;
    uint32_t val = w[wi] >> off;
    if (off && wi + 1 < K) val |= w[wi + 1] << (32 - off);
    return val & mask;
  }
}

template<int K, bool GATEUP>
static void raw_task(const uint32_t* __restrict__ packed, const float* __restrict__ sv,
                     const float* __restrict__ xrot, const float* __restrict__ tabf,
                     int L, int tr, int cg0, int cg1, float* __restrict__ out){
  constexpr int BP = 4 * K;
  constexpr int NCG = GATEUP ? 256 : 64;
  const uint32_t wmask = (1u << (L + K)) - 1u;
  const uint32_t* base = packed + (size_t)tr * NCG * 32 * K;
  for (int lane = 0; lane < 32; lane++){
    int pl = (lane - 1) & 31;
    __m256 accv = _mm256_setzero_ps();
    for (int cg = cg0; cg < cg1; cg++){
      const uint32_t* p = base + ((size_t)cg * 32 + lane) * K;
      const uint32_t* pp = base + ((size_t)cg * 32 + pl) * K;
      uint32_t w[K], pw[K];
      for (int j = 0; j < K; j++){ w[j] = p[j]; pw[j] = pp[j]; }
      #pragma GCC unroll 8
      for (int c = 0; c < 8; c++){
        uint32_t segv = extract_col_seg<K>(w, c);
        uint32_t prev = extract_col_seg<K>(pw, c);
        uint64_t bits = ((uint64_t)segv << L) | ((uint64_t)prev >> (BP - L));
        float xe = GATEUP ? xrot[cg * 8 + c] * sv[cg * 8 + c] : xrot[cg * 8 + c];
        uint32_t w0 = (uint32_t)((bits >> (0 * K)) & (uint64_t)wmask);
        uint32_t w1 = (uint32_t)((bits >> (1 * K)) & (uint64_t)wmask);
        uint32_t w2 = (uint32_t)((bits >> (2 * K)) & (uint64_t)wmask);
        uint32_t w3 = (uint32_t)((bits >> (3 * K)) & (uint64_t)wmask);
        __m128i idx4 = _mm_setr_epi32((int)w0, (int)w1, (int)w2, (int)w3);
        __m128i hv = _mm_i32gather_epi32((const int*)tabf, idx4, 4);
        __m256 ev = _mm256_cvtph_ps(hv);
        accv = _mm256_fmadd_ps(ev, _mm256_set1_ps(xe), accv);
      }
    }
    _mm256_storeu_ps(out + lane * 8, accv);
  }
}

static inline void pin_thread(const int* cpus, int ncpus, int tid){
  if (!cpus || ncpus <= 0) return;
  static thread_local int last_cpu = -1;
  int cpu = cpus[tid % ncpus];
  if (cpu == last_cpu) return;
  cpu_set_t set;
  CPU_ZERO(&set); CPU_SET(cpu, &set);
  sched_setaffinity(0, sizeof(set), &set);
  last_cpu = cpu;
}

template<int N>
static void fwht_t(float* __restrict__ a){
  for (int step = 1; step < N; step <<= 1){
    for (int i = 0; i < N; i += step << 1){
      #pragma GCC ivdep
      for (int j = 0; j < step; j++){
        float x = a[i + j], y = a[i + j + step];
        a[i + j] = x + y;
        a[i + j + step] = x - y;
      }
    }
  }
}

static void raw_generic(const uint32_t* packed, const float* sv, const float* xrot,
                        const float* tabf, int K, int L, int ntr, int ncg,
                        float* out, int nthreads, const int* cpus, int ncpus, bool gateup){
  int target_chunks = std::max(1, (nthreads * 4 + ntr - 1) / ntr);
  target_chunks = std::min(target_chunks, ncg);
  int chunk = (ncg + target_chunks - 1) / target_chunks;
  int nchunks = (ncg + chunk - 1) / chunk;
  static std::vector<float> scratch;
  scratch.assign((size_t)ntr * nchunks * 256, 0.0f);
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    pin_thread(cpus, ncpus, tid);
    #pragma omp for schedule(dynamic, 1)
    for (int task = 0; task < ntr * nchunks; task++){
      int tr = task / nchunks;
      int ch = task % nchunks;
      int cg0 = ch * chunk;
      int cg1 = std::min(ncg, cg0 + chunk);
      float* dst = scratch.data() + ((size_t)task * 256);
      if (gateup){
        if (K == 4) raw_task<4,true>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
        else if (K == 5) raw_task<5,true>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
        else if (K == 6) raw_task<6,true>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
        else if (K == 8) raw_task<8,true>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
      } else {
        if (K == 4) raw_task<4,false>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
        else if (K == 5) raw_task<5,false>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
        else if (K == 6) raw_task<6,false>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
        else if (K == 8) raw_task<8,false>(packed, sv, xrot, tabf, L, tr, cg0, cg1, dst);
      }
    }
  }
  for (int tr = 0; tr < ntr; tr++){
    for (int r = 0; r < 256; r++){
      float s = 0.0f;
      for (int ch = 0; ch < nchunks; ch++) s += scratch[((size_t)(tr * nchunks + ch) * 256) + r];
      out[tr * 256 + r] = s;
    }
  }
}

} // namespace

extern "C" {

void cpu_col256_gateup_raw(const uint32_t* packed, const float* sv, const float* xrot,
                           const float* tabf, int K, int L, float* out,
                           int nthreads, const int* cpus, int ncpus){
  if (nthreads < 1) nthreads = 1;
  raw_generic(packed, sv, xrot, tabf, K, L, 4, 256, out, nthreads, cpus, ncpus, true);
}

void cpu_col256_down_raw(const uint32_t* packed, const float* xrot,
                         const float* tabf, int K, int L, float* out,
                         int nthreads, const int* cpus, int ncpus){
  if (nthreads < 1) nthreads = 1;
  raw_generic(packed, nullptr, xrot, tabf, K, L, 8, 64, out, nthreads, cpus, ncpus, false);
}

void cpu_col256_expert(const uint32_t* gu_packed, const uint32_t* dn_packed,
                       const float* gu_su, const float* gu_sv,
                       const float* dn_su, const float* dn_sv,
                       const float* xrot_in, const float* sg1024, const float* sg512,
                       const float* sg2048, const float* tabf,
                       int K, int L, float weight, float* y_part,
                       int nthreads, const int* cpus, int ncpus){
  if (nthreads < 1) nthreads = 1;
  std::vector<float> gu_raw(1024), y_gu(1024), xr_down(512), dn_raw(2048);
  raw_generic(gu_packed, gu_sv, xrot_in, tabf, K, L, 4, 256, gu_raw.data(),
              nthreads, cpus, ncpus, true);
  for (int i = 0; i < 1024; i++) y_gu[i] = gu_raw[i] * gu_su[i];
  const float sc128 = 0.08838834764831845f;
  for (int b = 0; b < 1024; b += 128){
    fwht_t<128>(y_gu.data() + b);
    for (int i = 0; i < 128; i++) y_gu[b + i] *= sc128 * sg1024[b + i];
  }
  for (int i = 0; i < 512; i++){
    float g = y_gu[i], u = y_gu[512 + i];
    float av = (g / (1.0f + expf(-g))) * u * sg512[i];
    xr_down[i] = av;
  }
  fwht_t<512>(xr_down.data());
  const float sc512 = 1.0f / sqrtf(512.0f);
  for (int i = 0; i < 512; i++) xr_down[i] *= sc512 * dn_sv[i];
  raw_generic(dn_packed, nullptr, xr_down.data(), tabf, K, L, 8, 64, dn_raw.data(),
              nthreads, cpus, ncpus, false);
  for (int i = 0; i < 2048; i++) y_part[i] = dn_raw[i] * dn_su[i];
  for (int b = 0; b < 2048; b += 128){
    fwht_t<128>(y_part + b);
    for (int i = 0; i < 128; i++) y_part[b + i] *= weight * sc128 * sg2048[b + i];
  }
}

void cpu_col256_set_affinity(int nthreads, const int* cpus, int ncpus){
  #pragma omp parallel num_threads(nthreads)
  {
    int tid = omp_get_thread_num();
    pin_thread(cpus, ncpus, tid);
  }
}

} // extern "C"
