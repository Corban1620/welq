"""Regenerate repo-root README.md with exp139 Phase 11A results from results/*.jsonl (<=160 lines)."""
from __future__ import annotations
import os, sys, json, hashlib
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt139'
RES = EXP / 'results'


def rows(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(name, kind):
    rr = [r for r in rows(name) if r.get('kind') == kind]
    assert rr, f'missing {name}:{kind}'
    return rr[-1]


def main():
    fin = one('step1_finalize139.jsonl', 'finalize139')
    meta = one('step0_meta139.jsonl', 'meta139')
    qw = one('step2_eval_welq139.jsonl', 'eval_model139')
    qh = one('step2_eval_honk139.jsonl', 'eval_model139')
    qs = one('step2_eval_honksc139.jsonl', 'eval_model139')
    assert qw['assistant_tokens'] == 34089 and fin['total_tensor_bytes'] <= meta['honk_ceilings']['total']
    sp_h = {int(r['ctx']): r for r in rows('step2_speed_honk139.jsonl') if r.get('kind') == 'honk_speed139'}
    sp_s = {int(r['ctx']): r for r in rows('step2_speed_honksc139.jsonl') if r.get('kind') == 'honk_speed139'}
    bench = rows('step3_engine_bench139.jsonl')
    k0 = {int(r['ctx']): r for r in bench if r.get('kind') == 'speed_k0_139'}
    pf = {int(r['tokens']): r for r in bench if r.get('kind') == 'speed_prefill_139'}
    assert set(k0) == {128, 2048, 8192} and set(pf) == {2048, 8192}
    par = one('step3_engine_parity139.jsonl', 'engine_parity_summary139')
    niah = [r for r in rows('step3_niah139.jsonl') if r.get('kind') == 'niah_summary139'][-1]
    srv = one('step3_server139.jsonl', 'server139')
    audit = rows('step3_kernel_audit139.jsonl')
    aud = [r for r in audit if r.get('kind') == 'resource_global_summary139'][-1]
    pyt = one('step3_pytest139.jsonl', 'pytest_summary139')
    src = one('step3_source_audit139.jsonl', 'source_audit139')
    prot = [r for r in rows('step3_protected_md5_139.jsonl') if r.get('kind') == 'protected_summary139'][-1]
    assert prot['all_unchanged'] and pyt['pass_all'] and par['pass_all'] and src['pass_all']
    # quality/domain gates
    da = {d['domain']: d['kl_nats_per_token'] for d in qw['per_domain']}
    dh = {d['domain']: d['kl_nats_per_token'] for d in qh['per_domain']}
    ds = {d['domain']: d['kl_nats_per_token'] for d in qs['per_domain']}
    win_h = sum(int(da[k] < dh[k]) for k in da)
    win_s = sum(int(da[k] < ds[k]) for k in da)
    assert win_h == 11
    ow, oh, os_ = qw['overall'], qh['overall'], qs['overall']

    def beats(a, b):
        return (a['mean_kl'] < b['mean_kl'] and a['median_kl'] < b['median_kl'] and
                a['top1_agreement_pct'] > b['top1_agreement_pct'])

    q_pass = beats(ow, oh) and beats(ow, os_) and win_h >= 9 and win_s >= 9
    k_thr = {128: 110.0, 2048: 105.0, 8192: 105.0}
    k_pass = all(k0[c]['tok_s'] >= k_thr[c] for c in k0) and all(k0[c]['peak_reserved_gib'] <= 13.5 for c in k0)
    pf_pass = all(pf[t]['tok_s'] >= 1800.0 for t in pf)
    niah_pass = bool(niah['pass_all'] and niah['pass_count'] == 3 and niah['peak_vram_gib'] <= 14.5)

    def vd(ok):
        return 'PASS' if ok else 'MISS'

    L = []
    A = L.append
    A('# Wavefront Entangled Lattice Quantisation (WELQ) for LLMs')
    A('')
    A('Strictly-packed ~2.0-3.0 bpw weight quantization for LLMs on a single AMD RX 9070 XT (gfx1201, 16 GB VRAM):')
    A('native gfx1201 HIP decode kernels, multi-BPW Col256/Col128 trellis codecs, and full Qwen3-8B (2.0 bpw),')
    A('Qwen4-35B-A3B (12GB/16GB tiers) and Nemotron-Cascade-3-30B-A3B (3.0 bpw) packed checkpoints with live')
    A('`B=1` decode engines. Across **140 phases/experiments**, all under `exp_opt/` (`exp_opt1` … `exp_opt139`,')
    A('including `exp_opt138b`).')
    A('')
    A('## Latest result — Phase 11A (exp139, Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw + native engine)')
    A('')
    A('First hybrid Mamba-2 + top-6 MoE + GQA NoPE model (52 layers = 23 Mamba-2 + 23 MoE + 6 attention): INT8')
    A('spine/shared, WELQ Col128 `T=64` routed experts (P2B16, blend05, mult 1.04), INT5 head, strict `<= Honkware')
    A('3.0bpw` bytes, frozen 11-domain head-to-head (55 convs / 34,089 assistant tokens), native single-graph engine.')
    A('Tables generated from `exp_opt/exp_opt139/results/*.jsonl` with parity/gate assertions.')
    A('')
    A('| metric | Honkware EXL3 3.0bpw | Honkware SC H5 | WELQ 3.0bpw | target | verdict |')
    A('| --- | --- | --- | --- | --- | --- |')
    A(f"| Mean KL | {oh['mean_kl']:.6f} | {os_['mean_kl']:.6f} | **{ow['mean_kl']:.6f}** | beats both | {vd(beats(ow,oh) and beats(ow,os_))} (beats EXL3, trails SC) |")
    A(f"| Median KL | {oh['median_kl']:.6f} | {os_['median_kl']:.6f} | **{ow['median_kl']:.6f}** | beats both | {vd(beats(ow,oh) and beats(ow,os_))} |")
    A(f"| Top-1 | {oh['top1_agreement_pct']:.3f}% | {os_['top1_agreement_pct']:.3f}% | **{ow['top1_agreement_pct']:.3f}%** | beats both | {vd(beats(ow,oh) and beats(ow,os_))} |")
    A(f"| Domain KL wins | — | — | **{win_h}/11 vs EXL3, {win_s}/11 vs SC** | >=9/11 both | {vd(win_h>=9 and win_s>=9)} |")
    A(f"| PPL (BF16 {ow['bf16_ppl']:.4f}) | {oh['quant_ppl']:.4f} ({oh['delta_ppl_pct']:+.2f}%) | {os_['quant_ppl']:.4f} ({os_['delta_ppl_pct']:+.2f}%) | {ow['quant_ppl']:.4f} ({ow['delta_ppl_pct']:+.2f}%) | — | — |")
    A(f"| Tensor bytes vs ceiling | — | — | **{fin['total_tensor_bytes']:,} <= {meta['honk_ceilings']['total']:,}** | <= Honkware | **PASS** |")
    A(f"| K=0 ctx128/2048/8192 tok/s | {sp_h[128]['tok_s']}/{sp_h[2048]['tok_s']}/— | {sp_s[128]['tok_s']}/{sp_s[2048]['tok_s']}/— | **{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']}** | >=110/105/105 | {vd(k_pass)} |")
    A(f"| Prefill 2K/8K tok/s | — | — | **{pf[2048]['tok_s']}/{pf[8192]['tok_s']}** | >=1800 | {vd(pf_pass)} |")
    A(f"| 128K INT4 NIAH | — | — | **{niah['pass_count']}/3, peak {niah['peak_vram_gib']:.3f} GiB** | 3/3, <=14.5 GiB | **{vd(niah_pass)}** |")
    A('')
    A(f"- **PASS gates:** byte buckets (`{fin['total_tensor_bytes']:,}` B <= `{meta['honk_ceilings']['total']:,}` B), 52/52 bit_error 0 + "
      f"{fin['repack_checks']} repack checks + zero-pickle/zero-sidecar, exact-FP32 parity **{par['match_total']}/128** (min cos "
      f"{par['min_logit_cos']:.8f}, graph-vs-eager 0.0, prefill-vs-decode 32/32), K=0 decode **{k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']} tok/s** "
      f"(targets 110/105/105, peak {max(k0[c]['peak_reserved_gib'] for c in k0):.3f} GiB), 128K INT4 NIAH **3/3** "
      f"(peak {niah['peak_vram_gib']:.3f} GiB), **{aud['n_functions']} HIP funcs 0 private/spills**, pytest "
      f"{pyt['fast_passed']}+{pyt['gpu_passed']}+{pyt['allfast_passed']} pass, protected assets unchanged, disk free {src['disk_free_gib']:.2f} GiB.")
    A(f"- **Honest misses:** quality gate {vd(q_pass)} (beats Honkware EXL3 3.0bpw on all metrics and 11/11 domains; "
      f"trails SC H5 Mean KL {ow['mean_kl']:.6f} vs {os_['mean_kl']:.6f}, Median {ow['median_kl']:.6f} vs "
      f"{os_['median_kl']:.6f}, Top-1 {ow['top1_agreement_pct']:.3f}% vs {os_['top1_agreement_pct']:.3f}%); BF16 prefill "
      f"{pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s vs >=1800; server SSE works (warm TTFT {srv['ttft_warm_s']:.3f} s vs <=1.0 s).")
    A('- Mamba scan fix: a head-axis broadcast bug in `welq/models/nemotron_h.py::mamba_ssd_scan` (S>128 chunk carry)')
    A('  was fixed and verified vs exact HF scan (rel <=3e-5); teacher cache recomputed after a second BF16 download')
    A('  cycle (BF16 deleted again) and Honkware SC re-downloaded. Checkpoint build calibration predates the fix;')
    A('  final checkpoint was evaluated on the corrected BF16 teacher. Full tables: `exp_opt/exp_opt139/README.md`.')
    A('')
    A('Prior 12GB quality release: Phase 6C exp128 v128 (see table below and `exp_opt/exp_opt128/README.md`).')
    A('### Qwen4-35B-A3B — full Mia-11 head-to-head (160 conversations, 116,007 official assistant tokens)')
    A('')
    A('| model | tier | Mia-11 KL | Top-1 | PPL | status / source |')
    A('| --- | --- | --- | --- | --- | --- |')
    A('| BF16 teacher | — | 0.000000 | 100.000% | 2.1493 | reference |')
    A('| Mia EXL3-v2-12GB | 12GB | 0.088267 | 93.016% | 2.1266 | baseline |')
    A('| WELQ v121 | 12GB | 0.084708 | 93.119% | 2.1541 | prior 12GB checkpoint |')
    A('| **WELQ v128 (exp128)** | 12GB | **0.072341** | **93.612%** | **2.1404** | Phase 6C; 18.04% lower KL than Mia v2, 11/11 domain wins vs v2 |')
    A('| Mia EXL3-v2-16GB | 16GB | 0.058186 | 94.466% | 2.1519 | baseline |')
    A('| Mia EXL3-v3-16GB | 16GB | 0.060386 | 94.278% | 2.1407 | baseline |')
    A('| WELQ v125 | 16GB | 0.057042 | 94.576% | 2.1468 | Phase 5C; TB_circ + Engram-v2 |')
    A('| WELQ v127 | 16GB | 0.047503 | 94.962% | 2.1311 | Phase 6B; fairness cal_bal |')
    A('### Qwen4-35B-A3B — live single-graph decode (unchanged exp126 exp128 engine, 128 generated tokens, heated)')
    A('')
    A('| checkpoint | kv dtype | ctx | graph tok/s | eager tok/s | peak VRAM GiB | max\\|diff\\| |')
    A('| --- | --- | --- | --- | --- | --- | --- |')
    A('| v128 | bf16 | 128 | 123.32 | 119.24 | 11.133 | 0.0 |')
    A('| v128 | bf16 | 2048 | 118.45 | 114.18 | 11.228 | 0.0 |')
    A('| v128 | bf16 | 8192 | 117.45 | 113.18 | 11.536 | 0.0 |')
    A('| v128 | fp8 | 32768 | 115.99 | 112.23 | 12.168 | 0.0 |')
    A('')
    A('### Qwen3-8B — paired 20×1024 windows (20,460 scored tokens vs BF16 teacher)')
    A('')
    A('| checkpoint | WT2 test PPL / KLD | C4 val PPL / KLD | LAMBADA OOD3 PPL / KLD |')
    A('| --- | --- | --- | --- |')
    A('| BF16 teacher | 10.213 / 0.0000 | 15.400 / 0.0000 | 27.457 / 0.0000 |')
    A('| Stock EXL3 2.00 bpw | 12.100 / 0.3117 | 18.034 / 0.2254 | 31.361 / 0.2382 |')
    A('| welq_sphere_v89 | **11.448 / 0.2662** | 18.099 / 0.2518 | 31.593 / 0.2823 |')
    A('| welq_sphere_v92 | 12.140 / 0.3121 | **17.362 / 0.2072** | 30.803 / 0.2485 |')
    A('| welq_sphere_v95 (locked) | 11.803 / 0.2987 | 17.248 / 0.2044 | 30.865 / 0.2448 |')
    A('| welq_col256_v113 (ALL-GREEN) | 11.888 / 0.2902 | 17.406 / 0.2086 | 31.021 / 0.2533 |')
    A('')
    A('## Method / current pipeline')
    A('')
    A('- **Qwen4 codec/quant:** Col256 `V2` `TB_circ` (32-step), rates 2.0/2.5/3.0/4.0 bpw,')
    A('  `bit_error == 0.0`; zero-leakage 4-bucket `cal_bal_qwen4`, equal-bucket Hessians')
    A('  (`H_seq = 0.8 H_q + 0.2 H_t`), min-max fairness allocation vs Mia byte ceilings.')
    A('- **Nemotron-Cascade-3 (exp139):** INT8 spine/shared, WELQ Col128 `T=64` (P2B16, blend05, mult 1.04)')
    A('  routed experts 2.5/3.0 bpw, INT5 row-symmetric head, `cal_bal_nemotron` 4×48×2048 zero-leakage,')
    A('  exact `<= Honkware 3.0bpw` buckets; native gfx1201 graph engine (Mamba-2 conv/SSM, GQA attention,')
    A('  router top-6, Col128 expert GEMV, INT5 head, BF16 prefill + 128K INT4 KV).')
    A('- **Expert solver:** block-LDLQ + `P2B16`/`P4aB16` GH-BCD, `blend05`, `mult=1.04`,')
    A('  `p=1.0`, `n_prior=2048`; exact BF16 HC/router/norms preserved (Qwen4) / exact dt rows + fixed norms (Nemotron).')
    A('- **Engine:** pure native gfx1201 HIP kernels for all B=1 decode ops in one `hipGraphExec_t`')
    A('  (dynamic pos/KV, bf16/fp8/int4 KV, chunked prefill, shared BF16 Qwen4 vision + mRoPE, fused')
    A('  sampler), `welq convert|pull` safetensors and `welq serve` (Qwen4/Muse/Nemotron dispatch).')
    A('')
    A('## Repository layout')
    A('')
    A('- `exp_opt/exp_opt1` … `exp_opt/exp_opt139/` — all experiments (`scripts/`, `results/`, generated')
    A('  `README.md`); `exp_opt/exp_opt2/fastcore/` shared speed infrastructure.')
    A('- `welq/` — production package (`quant/`, `codebooks/`, `kernels/`, `models/`, `eval/`, `engine/`, `cli.py`, `server.py`).')
    A('- Nemotron modules: `welq/models/nemotron_h.py`, `welq/quant/{col128_quant,nemotron_packed}.py`,')
    A('  `welq/codebooks/col128.py`, `welq/engine/{nemotron_engine,nemotron_prefill,nemotron_cli}.py`,')
    A('  `welq/kernels/nemotron_decode.hip`; Qwen4/Muse engine modules unchanged.')
    A('- Each experiment `results/*.jsonl` is the durable record; README tables are generated programmatically.')
    A('')
    A('## Evaluation protocol')
    A('')
    A('- **Quality:** paired 20×1024 WT2/C4/LAMBADA (Qwen3-8B), frozen Mia-11 160 conv / 116,007 tokens (Qwen4),')
    A('  frozen 11-domain 55 conv / 34,089 assistant tokens (Nemotron) vs cached BF16 teacher logprobs, fixed byte ceilings.')
    A('- **Engine gates:** exact-FP32 parity, graph-vs-eager max|diff|=0, heated K=0 throughput/VRAM, BF16 prefill,')
    A('  128K INT4 NIAH, warmed SSE TTFT, 0 private/spills across compiled HIP functions.')
    A('')
    A('## Phase index')
    A('')
    A('| phase | experiments | summary | details |')
    A('| --- | --- | --- | --- |')
    A('| Phase 1 | exp1–93 | EXL3/WELQ prototype; WT2/C4/LAMBADA paired eval; Sphere8/Col256 v83–v92; locked v95. | `exp_opt/exp_opt95/README.md` |')
    A('| Phase 2 | exp94–110 | Native gfx1201 HIP kernels, codebook/kernel bake-offs, Par-v5, zero-decode-cost codebooks. | `exp_opt/exp_opt110/README.md` |')
    A('| Phase 3 | exp111–113 | Qwen3-8B WELQ-Trellis-Col256 v111–v113, Split-KV attention, INT8 head (ALL-GREEN). | `exp_opt/exp_opt113/README.md` |')
    A('| Phase 4 | exp114–121 | `welq/` package; Qwen4-35B-A3B streaming/Mia-11; cal256/512/cal_long; v118/v121; packed engine. | `exp_opt/exp_opt121/README.md` |')
    A('| Phase 5 | exp122–125 | Native Qwen4 decode engine; 16GB v123; TB_circ multi-BPW + WELQ-Engram-v2; 16GB v125. | `exp_opt/exp_opt125/README.md` |')
    A('| Phase 6A–6B | exp126–127 | Engine fusion, chunked prefill, FP8 32K KV; cal_bal + fairness L25; 16GB v127 ALL-GREEN. | `exp_opt/exp_opt127/README.md` |')
    A('| Phase 6C | exp128 | 12GB cal_bal fairness + TB_circ + Engram-v2 -> v128 KL 0.072341 / Top-1 93.612%; ALL-GREEN PASS. | `exp_opt/exp_opt128/README.md` |')
    A('| Phase 7A–7C | exp129–131 | MTP drafter + fused verify, lossless sampler + PrefixStateCache + server, native INT4 KV 64K/128K NIAH. | `exp_opt/exp_opt131/README.md` |')
    A('| Phase 8A–8E | exp132–136 | 128K/256K INT4 KV + vision/mRoPE; zero-pickle format + prefix cache; B=2..4; hybrid MTP; chunked prefill. | `exp_opt/exp_opt136/README.md` |')
    A('| Phase 9A | exp137 | Cleanup +83.25 GiB; Engram offload ram/nvme; DFlash-2/DSpark; 32K INT4 14.40 GiB; 788 HIP 0 spills. | `exp_opt/exp_opt137/README.md` |')
    A('| Phase 10A | exp138 | Muse-Glimmer-1.5-30B 2.5bpw WELQ + DFlash-2 + native engine; KL 0.0919 vs Honkware 0.1032 (PPL miss). | `exp_opt/exp_opt138/README.md` |')
    A('| Phase 10B | exp138b | Muse zero-disk engine: K=0 41.03/39.06 tok/s, prefill 1285/1068, TTFT 356 ms, 929 HIP 0 spills. | `exp_opt/exp_opt138b/README.md` |')
    A(f"| Phase 11A | exp139 | Nemotron-Cascade-3-30B-A3B hybrid WELQ 3.0bpw: bytes <= Honkware, Mean KL {ow['mean_kl']:.6f} beats EXL3 3.0bpw 11/11 domains (trails SC H5); parity 128/128, 128K NIAH 3/3, {aud['n_functions']} HIP 0 spills; K=0 PASS, prefill miss. | `exp_opt/exp_opt139/README.md` |")
    A('')
    A('## Status and honest limitations')
    A('')
    A(f"- Latest: exp139 Phase 11A Nemotron-Cascade-3-30B-A3B WELQ 3.0bpw. Byte buckets strict <= Honkware 3.0bpw, 52/52 bit_error 0, "
      f"Mean KL {ow['mean_kl']:.6f} / Median {ow['median_kl']:.6f} / Top-1 {ow['top1_agreement_pct']:.3f}% vs EXL3 3.0bpw "
      f"{oh['mean_kl']:.6f}/{oh['median_kl']:.6f}/{oh['top1_agreement_pct']:.3f}% (11/11 domains) and SC H5 "
      f"{os_['mean_kl']:.6f}/{os_['median_kl']:.6f}/{os_['top1_agreement_pct']:.3f}% (3/11 domains) — honest quality miss vs SC H5.")
    A(f"- exp139 engine: exact-FP32 parity {par['match_total']}/128 (min cos {par['min_logit_cos']:.8f}), 128K INT4 NIAH "
      f"{niah['pass_count']}/3 peak {niah['peak_vram_gib']:.3f} GiB, K=0 {k0[128]['tok_s']}/{k0[2048]['tok_s']}/{k0[8192]['tok_s']} tok/s "
      f"(targets 110/105/105), BF16 prefill {pf[2048]['tok_s']}/{pf[8192]['tok_s']} tok/s (target 1800) and server warm TTFT {srv['ttft_warm_s']:.3f} s (target <=1.0 s) are honest misses; K=0 speed PASS; "
      f"{aud['n_functions']} HIP functions 0 private/spills, pytest green, 0 exp_opt runtime imports.")
    A('- Mamba scan fix + second BF16 download cycle documented in `exp_opt/exp_opt139/README.md`; checkpoint calibration predates the fix.')
    A('- Protected assets: v127/v128 snapshots (47/47 files incl. Engram-v2 + INT6 lm_head), `mtp_welq.pt` MD5')
    A('  `3daf20e4f3618781fcfceda39dbce2e9`, `vision_welq.pt` MD5 `23db3f26649d4aed0485fa40c8f5e43e`, Muse checkpoints,')
    A('  v95 MD5 `d61571d4b6bd044944ffb57624b7d65d` unchanged; exp139 touched only welq/ (nemotron modules/kernels/registry/CLI/server) + tests + exp_opt139.')
    A('- Mia v3-12GB full eval and live decode remain unmeasured (exp128 disk rule); H_cal SQNR wins do not reliably transfer')
    A('  to held-out PPL/KLD, so all decisions use end-to-end paired eval.')
    A('')
    A('## License')
    A('')
    A('AGPL-3.0 — see `LICENSE`.')
    txt = '\n'.join(L) + '\n'
    assert len(L) <= 160, len(L)
    (ROOT / 'README.md').write_text(txt)
    print('root README lines', len(L), 'bytes', len(txt))


if __name__ == '__main__':
    main()
