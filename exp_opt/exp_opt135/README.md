# exp135 — Phase 8D (PARTIAL / honest misses; not release-complete)

Implemented in `welq/` (uncommitted WIP code in this commit):
- `qwen4_decode.hip` small-M extensions to `M=5,6` (`K=1..5`): MR dispatch for dense/MoE/GDN/lm_head/qsa_select_m, 64-slot unique-expert dedup, new `sample_row_conf` + `maxprob` kernels.
- `qwen4_verify.py` / `qwen4_mtp.py` / `qwen4_spec.py`: verify graphs M=2..6, adaptive confidence-gated drafting prefix K=2 + optional extension to K=5, greedy/sampled paths, prefix front-sync for suffix drafts.
- `welq/engine/suffix_draft.py`: zero-VRAM rolling n-gram suffix index (n=5/4/3, L=2..5).
- `welq/server.py` / `welq/cli.py`: `--mtp-conf-thresh`, `--mtp-kmax`, `--suffix-draft`, `--draft-k` up to 5.
- Prefill single-pass experiment was tested and REVERTED (`cos 0.9934 < 0.9999` vs decode).

Verified so far (short checks, not full gates):
- M=5 and M=6 verify forward kernels run; fixed K=5/M=6 greedy matched sequential decode 21/21 tokens on a short prompt (v127 bf16).
- Adaptive K=1..5 greedy and suffix hybrid greedy matched 21/21 tokens on short prompt.
- Partial 24-prompt benchmark (step1_bench135, conf_thresh 0.75, n=64): T=0 hybrid trailing fixed K=2 (v127 ~157 vs ~165 tok/s; v128 ~164 vs ~170); T=0.6 hybrid reached ~183 tok/s v127/~186 v128 in sampled rows where completed; code-edit T=0 hybrid ~217–256 tok/s; crashes occurred on later benchmark sessions (likely multi-graph teardown/state after repeated adaptive extensions) and full 384/384 + code-edit parity, MC N=2000, 24-prompt complete table, prefill >=2300 tok/s, HIP resource audit, pytest additions, and make_tables135 are NOT complete.
- Prefill measured before revert with chunk=512 single-pass: v127 ~1814 tok/s @2K, ~1953 tok/s @8K; still below >=2300 gate and single-pass failed parity, so reverted to safe exp134 prefill (~1618/1699 tok/s).

Status: **HONEST FAIL / INCOMPLETE** — do not claim exp135 release gates.
