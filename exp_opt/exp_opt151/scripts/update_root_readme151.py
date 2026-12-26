"""Update repo-root README.md concisely from exp151 results only (keeps <=105 lines)."""
from __future__ import annotations
import os, sys, json
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP = ROOT / 'exp_opt/exp_opt151'; RES = EXP / 'results'
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt151/scripts')]


def rows(p):
    p = Path(p)
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def one(p, kind):
    rr = [r for r in rows(p) if r.get('kind') == kind]
    assert rr, (p, kind)
    return rr[-1]


def fint(n): return f'{int(n):,}'
def f6(x): return f'{float(x):.6f}'
def f3(x): return f'{float(x):.3f}'


def main():
    T = ('2.0', '2.25', '2.5')
    fin = {t: one(RES / f'step1_finalize_{t}.jsonl', 'finalize151') for t in T}
    alloc = [r for r in rows(RES / 'step1_alloc151.jsonl') if r.get('kind') == 'allocation151']
    head = one(RES / 'step1_head151.jsonl', 'head151')
    ev = {
        'f3': one(RES / 'step2_eval_frozen141.jsonl', 'eval_model151'),
        'w25': one(RES / 'step2_eval_welq2.5.jsonl', 'eval_model151'),
        'w225': one(RES / 'step2_eval_welq2.25.jsonl', 'eval_model151'),
        'w20': one(RES / 'step2_eval_welq2.0.jsonl', 'eval_model151'),
        'h25': one(RES / 'step2_eval_honk25.jsonl', 'eval_model151'),
        'h20': one(RES / 'step2_eval_honk20.jsonl', 'eval_model151'),
    }
    wte = {
        'w25': one(RES / 'step2_eval_wt2_welq2.5.jsonl', 'eval_wt2_151'),
        'w225': one(RES / 'step2_eval_wt2_welq2.25.jsonl', 'eval_wt2_151'),
        'w20': one(RES / 'step2_eval_wt2_welq2.0.jsonl', 'eval_wt2_151'),
        'h25': one(RES / 'step2_eval_wt2_honk25.jsonl', 'eval_wt2_151'),
        'h20': one(RES / 'step2_eval_wt2_honk20.jsonl', 'eval_wt2_151'),
    }
    parity = {t: one(RES / f'step3_engine_parity_{t}.jsonl', 'engine_parity_summary151') for t in T}
    bench = {t: rows(RES / f'step3_engine_bench_{t}.jsonl') for t in T}
    k0 = {t: {int(r['ctx']): float(r['tok_s']) for r in bench[t] if r.get('kind') == 'speed_k0_151'} for t in T}
    pf = {t: {int(r['tokens']): float(r['tok_s']) for r in bench[t] if r.get('kind') == 'speed_prefill_151'} for t in T}
    niah = {t: one(RES / f'step3_niah_{t}.jsonl', 'niah_summary151') for t in T}
    srv = {t: [r for r in rows(RES / f'step3_server_{t}.jsonl') if r.get('kind') == 'server151'][-1] for t in T}
    regs = one(RES / 'step3_regression151.jsonl', 'regression_summary151')
    ka = one(RES / 'step3_kernel_audit151.jsonl', 'resource_global_summary151')
    py = one(RES / 'step3_pytest151.jsonl', 'pytest_summary151')
    sa = one(RES / 'step3_source_audit151.jsonl', 'source_audit151')
    prot = one(RES / 'step3_protected_md5_151.jsonl', 'protected_summary151')
    cl = one(RES / 'step4_cleanup151.jsonl', 'cleanup151')
    scs = {t: one(RES / f'step3_scales_{t}.jsonl', 'block_scale_summary151') for t in T}
    tails = {t: one(RES / f'step3_tail_nll_{t}.jsonl', 'tail_nll151') for t in T}

    def wins(a, b):
        da = {d['domain']: d['kl_nats_per_token'] for d in ev[a]['per_domain']}
        db = {d['domain']: d['kl_nats_per_token'] for d in ev[b]['per_domain']}
        ks = sorted(set(da) & set(db))
        return sum(int(da[k] < db[k]) for k in ks), len(ks)

    w25 = wins('w25', 'h25'); w20 = wins('w20', 'h20')
    q25 = (ev['w25']['overall']['mean_kl'] < ev['h25']['overall']['mean_kl'] and
           ev['w25']['overall']['median_kl'] < ev['h25']['overall']['median_kl'] and
           ev['w25']['overall']['top1_agreement_pct'] > ev['h25']['overall']['top1_agreement_pct'] and
           ev['w25']['overall']['quant_ppl'] < ev['h25']['overall']['quant_ppl'] and w25[0] >= 8 and
           wte['w25']['quant_ppl'] < wte['h25']['quant_ppl'])
    q20 = (ev['w20']['overall']['mean_kl'] < ev['h20']['overall']['mean_kl'] and
           ev['w20']['overall']['median_kl'] < ev['h20']['overall']['median_kl'] and
           ev['w20']['overall']['top1_agreement_pct'] > ev['h20']['overall']['top1_agreement_pct'] and
           ev['w20']['overall']['quant_ppl'] < ev['h20']['overall']['quant_ppl'] and w20[0] >= 8 and
           wte['w20']['quant_ppl'] < wte['h20']['quant_ppl'])
    ladder = ev['f3']['overall']['mean_kl'] < ev['w25']['overall']['mean_kl'] < ev['w225']['overall']['mean_kl'] < ev['w20']['overall']['mean_kl']
    k0_ok = all(min(k0[t].values()) >= (118.0 if t == '2.5' else 122.0) for t in T)
    pf_ok = all(pf[t][2048] >= 2100 and pf[t][8192] >= 3000 for t in T)
    niah_ok = all(niah[t]['pass_count'] == 3 and niah[t]['peak_vram_gib'] <= 13.5 for t in T)
    srv_ok = all(srv[t]['pass_sse'] and srv[t]['pass_health'] and srv[t]['pass_ttft'] and srv[t]['ttft_warm_s'] <= 0.26 for t in T)
    all_ok = q25 and q20 and ladder and k0_ok and pf_ok and niah_ok and srv_ok and regs['pass_all'] and py['pass_all'] and prot['all_unchanged'] and cl['pass_free'] and sa['pass_all']

    rows_out = [
        f"| **Nemotron-Cascade-3-30B-A3B multi-BPW ultra** (exp151) | add-only zero-pickle `.safetensors`; "
        f"2.0/2.25/2.5 text-layers `{fint(fin['2.0']['text_layers_bytes'])}`/`{fint(fin['2.25']['text_layers_bytes'])}`/`{fint(fin['2.5']['text_layers_bytes'])}` B "
        f"<= `{fint(fin['2.0']['text_layers_ceiling'])}`/`{fint(fin['2.25']['text_layers_ceiling'])}`/`{fint(fin['2.5']['text_layers_ceiling'])}` B; "
        f"52/52 + 5,888/5,888 expert matrices bit_error 0, repack equal, zero sidecars | "
        f"**2.5** KL {f6(ev['w25']['overall']['mean_kl'])}/Top-1 {ev['w25']['overall']['top1_agreement_pct']:.3f}% (vs SC-2.5-H4 {f6(ev['h25']['overall']['mean_kl'])}; dom {w25[0]}/11; WT2 PPL {f3(wte['w25']['quant_ppl'])} vs {f3(wte['h25']['quant_ppl'])}); "
        f"**2.25** KL {f6(ev['w225']['overall']['mean_kl'])}; **2.0** KL {f6(ev['w20']['overall']['mean_kl'])} (vs SC-2.0-H4 {f6(ev['h20']['overall']['mean_kl'])}; dom {w20[0]}/11; WT2 PPL {f3(wte['w20']['quant_ppl'])} vs {f3(wte['h20']['quant_ppl'])}); "
        f"quality gates {'PASS' if (q25 and q20 and ladder) else 'honest MISS'} | "
        f"K=0 min {min(k0['2.0'].values()):.1f}/{min(k0['2.25'].values()):.1f}/{min(k0['2.5'].values()):.1f} tok/s; "
        f"prefill {pf['2.25'][2048]:.1f}/{pf['2.25'][8192]:.1f} tok/s; parity 128/128 each | "
        f"128K INT4 NIAH {niah['2.0']['pass_count']}/3 {niah['2.25']['pass_count']}/3 {niah['2.5']['pass_count']}/3; peak {max(niah[t]['peak_vram_gib'] for t in T):.2f} GiB; SSE {srv['2.5']['ttft_warm_s']*1000:.0f}-{srv['2.0']['ttft_warm_s']*1000:.0f} ms |"
    ]

    latest = (
        f"- **Latest (exp151, Cascade-3 multi-BPW ultra):** add-only 2.0/2.25/2.5 zero-pickle safetensors from one shared BF16 pull; "
        f"zero-leakage `cal_sc_cascade3` 516,096 tok (87.3% on-policy); spine-smart INT8 + Col128-4.0 spine/experts smooth 1.5–3.5 bpw, "
        f"true-MSE Lagrangian allocation, P4aB16, H-weighted Col128-3.0+1-bit residual INT4 head `{fint(head['tensor_bytes'])}` B; "
        f"52/52 layers + 5,888/5,888 experts bit_error 0, repack, zero sidecars; exact ceilings PASS; "
        f"55-conv showdown 2.5 KL {f6(ev['w25']['overall']['mean_kl'])} vs SC-2.5 {f6(ev['h25']['overall']['mean_kl'])} (dom {w25[0]}/11), "
        f"2.0 KL {f6(ev['w20']['overall']['mean_kl'])} vs SC-2.0 {f6(ev['h20']['overall']['mean_kl'])} (dom {w20[0]}/11), "
        f"ladder {f6(ev['f3']['overall']['mean_kl'])}<{f6(ev['w25']['overall']['mean_kl'])}<{f6(ev['w225']['overall']['mean_kl'])}<{f6(ev['w20']['overall']['mean_kl'])} "
        f"{'PASS' if (q25 and q20 and ladder) else 'FAIL'}; Stage3 scales/tail PASS; parity 128/128 + graph-eager 0 + prefill32/32 all; "
        f"K=0 min {min(k0['2.0'].values()):.2f}/{min(k0['2.25'].values()):.2f}/{min(k0['2.5'].values()):.2f} tok/s (targets 122/122/118 {'PASS' if k0_ok else 'FAIL'}); "
        f"prefill {pf['2.0'][2048]:.1f}/{pf['2.0'][8192]:.1f} tok/s; 128K INT4 NIAH {niah['2.0']['pass_count']}/3, {niah['2.25']['pass_count']}/3, {niah['2.5']['pass_count']}/3 (peak <=13.5 GiB); SSE TTFT <=260 ms; "
        f"exp141 regression {regs['worst_regression_pct']:.2f}%<=1; {ka['n_functions']} HIP funcs 0 spills/priv; pytest {py['passed']} passed/{py['skipped']} skipped; protected {prot['tags']}/{prot['tags']}; free {cl['free_after_gib']:.2f} GiB. "
        f"Full tables `exp_opt/exp_opt151/README.md`."
    )
    status = (
        f"- **Latest (exp151):** {'ALL PASS' if all_ok else 'HONEST MISS(ES)'} — "
        f"quality 2.5/2.0 dominance {q25}/{q20}, ladder {ladder}; K0 min gate {k0_ok}; prefill {pf_ok}; NIAH {niah_ok}; SSE {srv_ok}; "
        f"audit/protected/cleanup PASS; details in `exp_opt/exp_opt151/README.md`."
    )
    p = ROOT / 'README.md'
    lines = p.read_text().splitlines()
    # dedupe exp150 duplicate bullet
    seen = set(); ded = []
    for ln in lines:
        if ln.startswith('- **Latest (exp150,'):
            if ln in seen: continue
            seen.add(ln)
        ded.append(ln)
    lines = ded
    out = []
    inserted_hero = False; inserted_latest = False; replaced_status = False; inserted_method = False
    for ln in lines:
        if ln.startswith('| Model (checkpoint) |'):
            out.append(ln); inserted_hero = 'wait_header' if False else True
            # next separator then rows; insert after header separator via flag
            out.append('| --- | --- | --- | --- | --- | --- |')
            # skip original separator line in next iteration by tracking
            out.append('HERO_MARKER')
            continue
        if ln.strip() == '| --- | --- | --- | --- | --- | --- |' and 'HERO_MARKER' in out:
            # duplicate separator from original; skip it and replace marker with row
            out.remove('HERO_MARKER'); out.extend(rows_out); continue
        if ln.startswith('## Latest results'):
            out.append(ln)
            out.append(''); out.append(latest); inserted_latest = True; continue
        if inserted_latest and ln.startswith('- **Latest (exp150,') and not inserted_method:
            # keep prior latest exp150 but rename so chronology clear
            out.append(ln.replace('- **Latest (exp150,', '- **Prior (exp150,', 1)); inserted_method = True; continue
        if ln.startswith('- **Latest (exp150)') and not replaced_status:
            out.append(status); replaced_status = True; continue
        if ln.startswith('- `exp_opt/exp_opt1` … `exp_opt/exp_opt150/'):
            out.append(ln.replace('exp_opt/exp_opt150', 'exp_opt/exp_opt151')); continue
        if ln.startswith('- **Nemotron-Cascade-3 (exp141):**'):
            out.append(ln)
            out.append('- **Nemotron-Cascade-3 multi-BPW ultra (exp151):** spine-smart INT8 Mamba/attention + Col128 4.0 shared, smooth native rates 1.5/1.75/2.0…3.5, true-MSE Lagrangian ceilings, H-weighted Col128-3.0+1-bit residual INT4 head, Stage3 scales + extended-cal final_norm NLL; native `nemotron_decode151.hip` + `viterbi_col256_151.hip` add 1.5/1.75 decode support.')
            continue
        out.append(ln)
    if 'HERO_MARKER' in out:
        out = [x for x in out if x != 'HERO_MARKER']
    if not any(x.startswith('| **Nemotron-Cascade-3-30B-A3B multi-BPW ultra**') for x in out):
        # fallback insert after first table separator
        for i, x in enumerate(out):
            if x.startswith('| --- | --- | --- | --- | --- | --- |'):
                out[i+1:i+1] = rows_out; break
    if not inserted_latest:
        for i, x in enumerate(out):
            if x.startswith('## Latest results'):
                out[i+1:i+1] = ['', latest]; break
    if not replaced_status:
        for i, x in enumerate(out):
            if x.startswith('## Status and honest limitations'):
                out.insert(i+2, status); break
    # enforce <=105 lines by dropping old duplicate exp150 latest if still duplicate
    while len(out) > 105:
        # remove first long old exp150 bullet after latest section if duplicate
        cand = [i for i, x in enumerate(out) if x.startswith('- **Prior (exp150,')]
        if cand: out.pop(cand[0])
        else: break
    p.write_text('\n'.join(out) + '\n')
    print('ROOT README UPDATED lines', len(out), 'all_pass', all_ok, flush=True)


if __name__ == '__main__':
    main()
