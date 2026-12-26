// exp152: C++ Strata-grade session helpers: IRQ-spared P-core plan, thread pinning,
// and a persistent cache-governance core with score decay, micro-adapt and swaps.
#include <torch/extension.h>
#include <sched.h>
#include <pthread.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

static int max_freq_mhz(int cpu) {
  char path[256];
  snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
  FILE* f = fopen(path, "r");
  if (!f) return 0;
  long v = 0; if (fscanf(f, "%ld", &v) != 1) v = 0; fclose(f);
  return (int)(v / 1000);
}

std::vector<int> core_plan() {
  int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
  if (ncpu < 1) ncpu = 1;
  std::vector<std::pair<int,int>> f;
  for (int c = 1; c < ncpu; ++c) { // reserve core 0 for GPU IRQ
    int m = max_freq_mhz(c);
    if (m > 0) f.push_back({m, c});
  }
  std::vector<int> fav, workers;
  if (!f.empty()) {
    int mx = 0; for (auto &x : f) mx = std::max(mx, x.first);
    for (auto &x : f) if (x.first >= (int)(mx * 0.95)) fav.push_back(x.second);
    for (auto &x : f) if (x.first < (int)(mx * 0.95)) workers.push_back(x.second);
  } else {
    for (int c = 1; c < ncpu; ++c) fav.push_back(c);
  }
  std::sort(fav.begin(), fav.end());
  std::sort(workers.begin(), workers.end());
  int session_cpu = fav.empty() ? 0 : fav.back(); // favored session P-core
  std::vector<int> pool;
  for (int c : fav) if (c != session_cpu) pool.push_back(c);
  if (pool.empty()) pool = workers;
  std::vector<int> out;
  out.push_back(session_cpu);
  out.insert(out.end(), pool.begin(), pool.end());
  out.push_back(0); // IRQ-spared
  return out;
}

int pin_current_thread(int cpu) {
  if (cpu < 0) return -1;
  cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
  return pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

int pin_current_thread_favored() {
  auto p = core_plan();
  int cpu = p.empty() ? 0 : p[0];
  return pin_current_thread(cpu) == 0 ? cpu : -1;
}

class SessionCore {
 public:
  SessionCore(int n_layers, int n_experts, int n_rates,
              std::vector<int64_t> slots, std::vector<int64_t> slot_bytes,
              std::vector<int64_t> owner, std::vector<int64_t> rates_of_layer,
              std::vector<double> scores, std::vector<double> init_score,
              int adapt_every, int adapt_swaps, double adapt_decay)
      : L_(n_layers), E_(n_experts), R_(n_rates), slots_(slots),
        slot_bytes_(slot_bytes), owner_(owner), rates_(rates_of_layer),
        scores_(scores), init_score_(init_score),
        adapt_every_(std::max(1, adapt_every)), adapt_swaps_(std::max(0, adapt_swaps)),
        decay_(adapt_decay) {
    slot_L_.assign(R_, std::vector<int64_t>());
    slot_E_.assign(R_, std::vector<int64_t>());
    slot_score_.assign(R_, std::vector<double>());
    for (int r = 0; r < R_; ++r) {
      int64_t ns = slots_[r];
      slot_L_[r].assign(ns, -1); slot_E_[r].assign(ns, -1); slot_score_[r].assign(ns, 0.0);
    }
    pool_base_.assign(R_, 0);
    int64_t cur = 0;
    for (int r = 0; r < R_; ++r) {
      pool_base_[r] = cur;
      cur += slots_[r] * slot_bytes_[r];
    }
    // reconstruct reverse owner table (deterministic: later layers overwrite empty slot only)
    for (int L = 0; L < L_; ++L)
      for (int e = 0; e < E_; ++e) {
        int64_t idx = (int64_t)L * E_ + e;
        int64_t s = owner_[idx];
        if (s < 0) continue;
        int64_t r = rates_[idx];
        if (r < 0 || r >= R_ || s >= slots_[r]) continue;
        if (slot_L_[r][s] < 0) {
          slot_L_[r][s] = L; slot_E_[r][s] = e;
          slot_score_[r][s] = scores_[idx];
        }
      }
    step_ = hits_ = misses_ = swaps_ = 0;
    running_ = true;
    pool_ = std::thread([this]() { pool_loop(); });
  }
  ~SessionCore() { running_ = false; if (pool_.joinable()) pool_.join(); }

  std::vector<int64_t> prepare_layer(int64_t L, const std::vector<int64_t>& ids) {
    std::vector<int64_t> out; out.reserve(ids.size());
    for (int64_t e : ids) {
      int64_t idx = L * E_ + e;
      if (idx < 0 || idx >= (int64_t)owner_.size()) { out.push_back(-1); misses_++; continue; }
      int64_t r = rates_[idx];
      int64_t s = owner_[idx];
      if (s >= 0 && r >= 0 && r < R_ && s < slots_[r]) {
        out.push_back(pool_base_[r] + s * slot_bytes_[r]);
        hits_++;
      } else {
        misses_++;
        int64_t sc = misses_ % 8;
        out.push_back(-(sc + 1)); // caller copies miss into scratch sc
        if (adapt_swaps_ > 0) maybe_evict_admit(L, e, idx, r);
      }
      if ((step_ % adapt_every_) == 0) scores_[idx] += 1.0;
    }
    if ((step_ % adapt_every_) == 0) {
      for (double &s : scores_) s *= decay_;
      for (int r = 0; r < R_; ++r)
        for (double &s : slot_score_[r]) s *= decay_;
    }
    step_++;
    return out;
  }

  int64_t micro_adapt(int64_t L, const std::vector<int64_t>& ids) {
    int64_t hit = 0;
    for (int64_t e : ids) {
      int64_t idx = L * E_ + e;
      if (idx < 0 || idx >= (int64_t)owner_.size()) continue;
      scores_[idx] += 1.0;
      int64_t r = rates_[idx], s = owner_[idx];
      if (r >= 0 && r < R_ && s >= 0 && s < slots_[r]) {
        slot_score_[r][s] += 1.0; hit++;
      }
    }
    return hit;
  }

  std::vector<int64_t> snapshot_owner() const { return owner_; }
  std::vector<double> snapshot_scores() const { return scores_; }
  std::vector<int64_t> stats() const {
    return {(int64_t)L_, (int64_t)E_, (int64_t)R_, step_, hits_, misses_, swaps_,
            (int64_t)pool_ticks_.load()};
  }
  void shutdown() { running_ = false; }

 private:
  void maybe_evict_admit(int64_t L, int64_t e, int64_t idx, int64_t r) {
    if (r < 0 || r >= R_ || slots_[r] <= 0) return;
    if (swaps_ >= adapt_swaps_) return;
    // find same-rate victim with minimum slot score
    int64_t best_s = 0; double best_sc = 1e300;
    for (int64_t s = 0; s < slots_[r]; ++s) {
      if (slot_L_[r][s] < 0) { best_s = s; best_sc = -1.0; break; }
      if (slot_score_[r][s] < best_sc) { best_sc = slot_score_[r][s]; best_s = s; }
    }
    double new_sc = scores_[idx];
    if (best_sc >= 0.0 && new_sc <= best_sc) return; // admit only if score improves
    int64_t vL = slot_L_[r][best_s], vE = slot_E_[r][best_s];
    if (vL >= 0 && vE >= 0) owner_[(int64_t)vL * E_ + vE] = -1;
    owner_[idx] = best_s;
    slot_L_[r][best_s] = L; slot_E_[r][best_s] = e; slot_score_[r][best_s] = new_sc;
    swaps_++;
  }
  void pool_loop() {
    cpu_set_t set; CPU_ZERO(&set);
    auto plan = core_plan();
    for (size_t i = 1; i + 1 < plan.size() && i < 17; ++i) CPU_SET(plan[i], &set);
    if (CPU_COUNT(&set) > 0) pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    while (running_.load(std::memory_order_relaxed)) {
      pool_ticks_.fetch_add(1, std::memory_order_relaxed);
      std::this_thread::yield();
    }
  }
  int L_, E_, R_, adapt_every_, adapt_swaps_;
  double decay_;
  std::vector<int64_t> slots_, slot_bytes_, owner_, rates_, pool_base_;
  std::vector<double> scores_, init_score_;
  std::vector<std::vector<int64_t>> slot_L_, slot_E_;
  std::vector<std::vector<double>> slot_score_;
  int64_t step_, hits_, misses_, swaps_;
  std::atomic<int64_t> pool_ticks_{0};
  std::atomic<bool> running_{true};
  std::thread pool_;
};

std::vector<std::vector<int64_t>> session_loop(
    SessionCore& core, const std::vector<std::vector<int64_t>>& layer_ids) {
  std::vector<std::vector<int64_t>> out;
  out.reserve(layer_ids.size());
  for (size_t L = 0; L < layer_ids.size(); ++L)
    out.push_back(core.prepare_layer((int64_t)L, layer_ids[L]));
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("core_plan", &core_plan);
  m.def("pin_current_thread", &pin_current_thread);
  m.def("pin_current_thread_favored", &pin_current_thread_favored);
  m.def("session_loop", &session_loop);
  py::class_<SessionCore>(m, "SessionCore")
      .def(py::init<int,int,int,std::vector<int64_t>,std::vector<int64_t>,
                    std::vector<int64_t>,std::vector<int64_t>,std::vector<double>,
                    std::vector<double>,int,int,double>())
      .def("prepare_layer", &SessionCore::prepare_layer)
      .def("micro_adapt", &SessionCore::micro_adapt)
      .def("snapshot_owner", &SessionCore::snapshot_owner)
      .def("snapshot_scores", &SessionCore::snapshot_scores)
      .def("stats", &SessionCore::stats)
      .def("shutdown", &SessionCore::shutdown);
}
