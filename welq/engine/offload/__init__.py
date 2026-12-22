"""exp143 Phase 12A: strata-grade --offload subsystem and --engram-direct-io.

Layout:
  config.py      - CLI/engine configuration and flag helpers
  hip_ext.py     - pinned host arena (hipHostMalloc/hipHostRegister), async H2D/D2H,
                   incremental owner-table patch kernels
  cpu_avx2.py    - P-core AVX2/FMA CPU GEMV wrappers (Col256 / Col128) with
                   sched_setaffinity P-core pinning and --offload-cpu-threads
  arena.py       - pinned DDR5 host arena exact packed-byte layout
  backend.py     - RAM arena or Tier-3 4 KiB-aligned O_DIRECT .experts reader
  cache.py       - per-rate adaptive indirect GPU cache (owner_table[L,E],
                   static/adaptive, decaying decode scores, score-margin admission,
                   double-buffered miss scratchpad)
  engram_direct.py - true O_DIRECT Engram row reader with reusable aligned buffer
  qwen4_runtime.py / nemotron_runtime.py - engine offload decode/prefill paths
"""
from .config import OffloadConfig, add_offload_args, config_from_args
__all__ = ['OffloadConfig', 'add_offload_args', 'config_from_args']
