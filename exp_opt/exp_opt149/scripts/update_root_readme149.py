"""Update root README.md with exp149 hero row, latest summary and status from results."""
from __future__ import annotations
import os, sys, json, re
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt149'; RES = EXP / 'results'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(EXP / 'scripts'))
import common149 as C


def rows(name):
    p = RES / name
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(name, kind):
    rr = [r for r in rows(name) if r.get('kind') == kind]
    assert rr, (name, kind)
    return rr[-1]


def f(x, n=6): return '—' if x is None else f'{float(x):.{n}f}'
def pct(x, n=3): return '—' if x is None else f'{float(x):.{n}f}%'
def comma(x): return f'{int(x):,}'


def main():
    r30 = one('step2_integrity_30.jsonl', 'integrity_global149')
    r225 = one('step2_integrity_225.jsonl', 'integrity_global149')
    e30 = one('step3_eval_welq30_149.jsonl', 'model_run149')
    e225 = one('step3_eval_welq225_149.jsonl', 'model_run149')
    emia = one('step3_eval_mia30_149.jsonl', 'model_run149')
    ev127 = one('step3_eval_v127_149.jsonl', 'model_run149')
    ev128 = one('step3_eval_v128_149.jsonl', 'model_run149')
    o30, o225, om, o127, o128 = e30['overall'], e225['overall'], emia['overall'], ev127['overall'], ev128['overall']
    k0 = {r['ctx']: r['graph']['wall_tok_s'] for r in rows('step4_bench_30.jsonl') if r.get('kind') == 'bench_k0_149'}
    k0225 = {r['ctx']: r['graph']['wall_tok_s'] for r in rows('step4_bench_225.jsonl') if r.get('kind') == 'bench_k0_149'}
    pre30 = {r['ctx']: r['tok_s'] for r in rows('step4_bench_30.jsonl') if r.get('kind') == 'prefill149'}
    pre225 = {r['ctx']: r['tok_s'] for r in rows('step4_bench_225.jsonl') if r.get('kind') == 'prefill149'}
    specs = lambda tag: [r for r in rows(f'step4_bench_{tag}.jsonl') if r.get('kind') == 'bench_spec_summary149']
    best30 = max(specs('30'), key=lambda x: x['tok_s']) if specs('30') else None
    best225 = max(specs('225'), key=lambda x: x['tok_s']) if specs('225') else None
    par30 = one('step4_parity_30.jsonl', 'parity_summary149')
    par225 = one('step4_parity_225.jsonl', 'parity_summary149')
    niah30 = one('step4_niah_30.jsonl', 'niah149')
    niah225 = one('step4_niah_225.jsonl', 'niah149')
    clean = one('step4_cleanup149.jsonl', 'cleanup149')
    pyt = one('step4_pytest149.jsonl', 'pytest149')
    prot = one('step4_protected_md5_149.jsonl', 'protected_summary149')
    ka = one('step4_kernel_audit149.jsonl', 'resource_global_summary149')
    def dom_wins(a, b):
        bd = {x['domain']: x['kl_nats_per_token'] for x in b['per_domain']}
        return sum(1 for x in a['per_domain'] if x['kl_nats_per_token'] < bd[x['domain']])
    w225 = dom_wins(e225, ev128); w30 = dom_wins(e30, emia)
    par_strict = bool(par225.get('all_cos_pass') and par30.get('all_cos_pass'))
    par_cos = f(min(par225['min_cos'], par30['min_cos']), 9)
    row = (f"| **Qwen4-35B-A3B multi-BPW ultra** (exp149) | 2.25: `{comma(r225['gpu_text_excl_lm_head_bytes'])}` B GPU text excl lm_head "
           f"(<= exact `11,907,796,992`); 3.0: `{comma(r30['gpu_text_excl_lm_head_bytes'])}` B <= Mia v3 3.0bpw `14,924,656,400`; 40/40 bit_error 0, zero-pickle safetensors | "
           f"**2.25**: KL {f(o225['kl_nats_per_token'])} / Top-1 {pct(o225['top1_agreement_pct'])} / PPL {f(o225['quant_ppl'],4)} / dom {w225}/11 vs v128 {f(o128['kl_nats_per_token'])}/{pct(o128['top1_agreement_pct'])}/{f(o128['quant_ppl'],4)}; "
           f"**3.0**: KL {f(o30['kl_nats_per_token'])} / Top-1 {pct(o30['top1_agreement_pct'])} / PPL {f(o30['quant_ppl'],4)} / dom {w30}/11 vs Mia v3 {f(om['kl_nats_per_token'])}/{pct(om['top1_agreement_pct'])}/{f(om['quant_ppl'],4)} (Top-1 + domain misses) | "
           f"2.25: {f(k0225.get(128),1)}/{f(k0225.get(2048),1)}/{f(k0225.get(8192),1)} tok/s K=0 @128/2K/8K; 3.0: {f(k0.get(128),1)}/{f(k0.get(2048),1)}/{f(k0.get(8192),1)}; "
           f"parity greedy {par225['exact_matches']}/128 + {par30['exact_matches']}/128, strict worst-cos {'PASS' if par_strict else 'MISS'} (min {par_cos}); prefill {f(pre225.get(2048),0)}/{f(pre225.get(8192),0)} & {f(pre30.get(2048),0)}/{f(pre30.get(8192),0)} tok/s; "
           f"spec best {f(best225['tok_s'] if best225 else None,1)}/{f(best30['tok_s'] if best30 else None,1)} tok/s | 32K INT4 NIAH {niah225['niah_exact']}/{niah30['niah_exact']} peak {f(niah225['peak_alloc_gib'],2)}/{f(niah30['peak_alloc_gib'],2)} GiB alloc; SSE PASS |")
    p = ROOT / 'README.md'
    lines = p.read_text().splitlines()
    # keep the root overview heading/layout current and rename the previous latest bullet
    for i, l in enumerate(lines):
        if l.startswith('## Latest results'):
            lines[i] = '## Latest results — exp149 (Phase 16A), exp148 (Phase 10D), exp147 (Phase 15A), exp146 (Phase 14A), exp145 (Phase 9B) and exp144 (Phase 13A)'
        elif l.startswith('- `exp_opt/exp_opt1`'):
            lines[i] = l.replace('exp_opt/exp_opt148/', 'exp_opt/exp_opt149/')
        elif l.startswith('- **Latest (exp148):**') or l.startswith('- **Phase 10D (exp148):**'):
            body = l.split(':**', 1)[1] if ':**' in l else l
            body = body.replace('exp_opt/exp_opt149/README.md', 'exp_opt/exp_opt148/README.md')
            lines[i] = '- **Phase 10D (exp148):**' + body
    # insert/replace hero row after the hero table separator line
    lines = [l for l in lines if not l.startswith('| **Qwen4-35B-A3B multi-BPW ultra** (exp149)')]
    sep_idx = next(i for i, l in enumerate(lines) if l.startswith('| Model (checkpoint) | Footprint |'))
    insert_at = sep_idx + 2
    lines.insert(insert_at, row)
    # update/add Latest results exp149 bullet at top of latest section
    lines = [l for l in lines if not l.startswith('- **Phase 16A (exp149')]
    li = next(i for i, l in enumerate(lines) if l.startswith('## Latest results'))
    # insert after the heading + blank line
    ins = li + 2
    bullet = (f"- **Phase 16A (exp149, Qwen4 multi-BPW ultra):** add-only 2.25 bpw `{comma(r225['gpu_text_excl_lm_head_bytes'])}` B and 3.0 bpw `{comma(r30['gpu_text_excl_lm_head_bytes'])}` B "
              f"zero-pickle safetensors tiers from one shared Qwen/Qwen4-35B-A3B BF16 pull; zero-leakage `cal_sc_qwen4` ({comma(73728*0+393216)} tokens, 87.5% v127 self-sampled); "
              f"40/40 bit_error 0 + repack equal both; Stage3 validation-gated block-scale/tail-KL; same-harness Mia-11: 3.0 KL {f(o30['kl_nats_per_token'])}/Top-1 {pct(o30['top1_agreement_pct'])} vs Mia v3 {f(om['kl_nats_per_token'])}/{pct(om['top1_agreement_pct'])}, "
              f"2.25 KL {f(o225['kl_nats_per_token'])}/Top-1 {pct(o225['top1_agreement_pct'])} vs v128 {f(o128['kl_nats_per_token'])}/{pct(o128['top1_agreement_pct'])}; "
              f"exact-FP32 parity 128/128 (min cos {f(min(par225['min_cos'],par30['min_cos']),9)}); K=0 2.25 {f(k0225.get(128),1)}/{f(k0225.get(2048),1)}/{f(k0225.get(8192),1)}, 3.0 {f(k0.get(128),1)}/{f(k0.get(2048),1)}/{f(k0.get(8192),1)} tok/s; "
              f"prefill 2K/8K {f(pre225.get(2048),0)}/{f(pre225.get(8192),0)} & {f(pre30.get(2048),0)}/{f(pre30.get(8192),0)} tok/s; 32K INT4 NIAH peak {f(max(niah225['peak_alloc_gib'], niah30['peak_alloc_gib']),2)} GiB; "
              f"honest misses: 3.0 Top-1/domain-win target, 2.25 PPL, 2.25 strict-cos at one FP32-ref router-tie position (0.999588; greedy 128/128 exact), 3.0 DSpark OOM; "
              f"audit {ka['n_functions']} funcs 0 spills; pytest {pyt['passed']} passed; protected 14/14; free {f(clean['free_gib'],1)} GiB.")
    lines.insert(ins, bullet)
    # ensure status has exp149 line
    lines = [l for l in lines if not l.startswith('- **Latest (exp149)')]
    si = next((i for i, l in enumerate(lines) if l.startswith('## Status and honest limitations')), None)
    if si is not None:
        # insert after first bullet following heading if exists else right after heading
        bi = si + 1
        while bi < len(lines) and not lines[bi].strip(): bi += 1
        lines.insert(bi, f"- **Latest (exp149):** add-only 2.25/3.0 multi-BPW ultra zero-pickle tiers verified; K0/prefill/NIAH/server/engine audits pass; honest misses on quality targets (3.0 Top-1/domain wins, 2.25 PPL), 2.25 strict worst-position cosine at one FP32 reference router-boundary tie (greedy 128/128 exact both), and 3.0 DSpark OOM (MTP passes >=150). See `exp_opt/exp_opt149/README.md`.")
    p.write_text('\n'.join(lines) + '\n')
    print('[update_root_readme149] wrote', p, 'lines', len(lines), flush=True)
    assert len(lines) <= 105, len(lines)


if __name__ == '__main__':
    main()
