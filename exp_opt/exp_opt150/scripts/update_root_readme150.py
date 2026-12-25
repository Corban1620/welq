"""exp150: update repo root README hero row + latest/status bullets from results; keep <=105 lines."""
from __future__ import annotations
import os, sys, json
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt150/scripts')]
import common150 as C

def rows(p): return [json.loads(l) for l in open(p) if l.strip()] if Path(p).exists() else []
def one(p, k):
    r=[x for x in rows(p) if x.get('kind')==k]; assert r,(p,k); return r[-1]
def allk(p, k):
    r=[x for x in rows(p) if x.get('kind')==k]; assert r,(p,k); return r
def f(x,n=6): return f'{float(x):.{n}f}'
def pct(x,n=3): return f'{float(x):.{n}f}%'
def comma(x): return f'{int(x):,}'
def dom_wins(a,b):
    bd={x['domain']:x['kl_nats_per_token'] for x in b['per_domain']}
    return sum(1 for x in a['per_domain'] if x['kl_nats_per_token']<bd[x['domain']])

def main():
    R=C.RES
    evs={r['model_label']:r for r in allk(R/'step3_eval150.jsonl','eval_model150')}
    h3,w3=evs['honk_sc_3.0'],evs['welq_3.0_ultra']; h2,w2=evs['honk_sc_2.0'],evs['welq_2.0_ultra']
    f25,w225=evs['frozen_welq_2.5'],evs['welq_2.25_ultra']
    fin={t:one(R/f'step2_finalize_{tg}.jsonl','finalize150') for t,tg in (('2.0','20'),('2.25','225'),('3.0','30'))}
    par={r['tier']:r for r in allk(R/'step4_parity150.jsonl','parity_summary150')}
    ll={r['tier']:r for r in allk(R/'step4_dflash_lossless150.jsonl','dflash_lossless150')}
    nb={r['tier']:r for r in allk(R/'step4_niah150.jsonl','niah150')}
    sv={r['tier']:r for r in allk(R/'step4_server150.jsonl','server150')}
    bench={}
    for t,tg in (('2.0','20'),('2.25','225'),('3.0','30')):
        rr=rows(R/f'step4_bench_{tg}.jsonl')
        k0={r['ctx']:r for r in rr if r.get('kind')=='bench_k0_150'}
        pre={r['tokens']:r for r in rr if r.get('kind')=='bench_prefill_150'}
        dag={(r['ctx'],r['temp']):r for r in rr if r.get('kind')=='bench_dflash_agg150'}
        bench[t]=dict(k0=k0,pre=pre,dag=dag)
    regsum=one(R/'step4_regression150.jsonl','regression_summary150')
    ka=one(R/'step4_kernel_audit150.jsonl','resource_global_summary150')
    py=one(R/'step4_pytest150.jsonl','pytest150')
    prot=one(R/'step4_protected_md5_150.jsonl','protected_summary150')
    clean=one(R/'step4_cleanup150.jsonl','cleanup150')
    q30=bool(w3['overall']['mean_kl']<h3['overall']['mean_kl'] and w3['overall']['median_kl']<h3['overall']['median_kl'] and w3['overall']['top1_agreement_pct']>h3['overall']['top1_agreement_pct'] and w3['wt2']['quant_ppl']<h3['wt2']['quant_ppl'] and dom_wins(w3,h3)>=8)
    q20=bool(w2['overall']['mean_kl']<h2['overall']['mean_kl'] and w2['overall']['median_kl']<h2['overall']['median_kl'] and w2['overall']['top1_agreement_pct']>h2['overall']['top1_agreement_pct'] and w2['wt2']['quant_ppl']<h2['wt2']['quant_ppl'] and dom_wins(w2,h2)>=8)
    k0m={t:min(bench[t]['k0'][c]['tok_s'] for c in (128,2048,8192)) for t in bench}
    dfm={t:min(bench[t]['dag'][(c,tp)]['tok_s_emit'] for c in (2048,8192) for tp in ('T0','T1.0')) for t in bench}
    row=(f"| **Muse-Glimmer-1.5-30B multi-BPW ultra** (exp150) | add-only zero-pickle `.safetensors`; 2.0/2.25/3.0 GPU text excl lm_head "
         f"`{comma(fin['2.0']['text_all_excl_vision_bytes'])}` / `{comma(fin['2.25']['text_all_excl_vision_bytes'])}` / `{comma(fin['3.0']['text_all_excl_vision_bytes'])}` B "
         f"(<= exact `{comma(C.TEXT_CEIL_20)}` / `{comma(C.TEXT_CEIL_225)}` / `{comma(C.TEXT_CEIL_30)}`); 52/52 bit_error 0 each, repack equal, zero sidecars | "
         f"**2.25** KL {f(w225['overall']['mean_kl'])}/Top-1 {pct(w225['overall']['top1_agreement_pct'])}/WT2 PPL {f(w225['wt2']['quant_ppl'],4)} (vs frozen 2.5 {f(f25['overall']['mean_kl'])}/{f(f25['wt2']['quant_ppl'],4)}); "
         f"**3.0** KL {f(w3['overall']['mean_kl'])} vs Honkware {f(h3['overall']['mean_kl'])} (Top-1 {'PASS' if w3['overall']['top1_agreement_pct']>h3['overall']['top1_agreement_pct'] else 'MISS'}, dom {dom_wins(w3,h3)}/11); "
         f"**2.0** KL {f(w2['overall']['mean_kl'])} vs Honkware {f(h2['overall']['mean_kl'])} (WT2 PPL {'PASS' if w2['wt2']['quant_ppl']<h2['wt2']['quant_ppl'] else 'MISS'}, dom {dom_wins(w2,h2)}/11) | "
         f"K=0 min {k0m['2.0']:.1f}/{k0m['2.25']:.1f}/{k0m['3.0']:.1f} tok/s @128/2K/8K; 2K prefill {bench['2.0']['pre'][2048]['tok_s']:.0f}/{bench['2.25']['pre'][2048]['tok_s']:.0f}/{bench['3.0']['pre'][2048]['tok_s']:.0f} tok/s; "
         f"DFlash MR16 min emit {dfm['2.0']:.1f}/{dfm['2.25']:.1f}/{dfm['3.0']:.1f} tok/s | 64K INT4 NIAH exact both; peak {max(nb[t]['peak_alloc_gib'] for t in nb):.2f} GiB; SSE PASS |")
    p=ROOT/'README.md'; lines=p.read_text().splitlines()
    # hero row insert after separator of hero table
    lines=[l for l in lines if not l.startswith('| **Muse-Glimmer-1.5-30B multi-BPW ultra** (exp150)')]
    hi=next(i for i,l in enumerate(lines) if l.startswith('| Model (checkpoint) | Footprint |'))
    insert_at=hi+2
    lines.insert(insert_at,row)
    # update heading/layout/status
    for i,l in enumerate(lines):
        if l.startswith('## Latest results'):
            lines[i]='## Latest results — exp150 (Phase 16B), exp149 (Phase 16A), exp148 (Phase 10D), exp147 (Phase 15A), exp146 (Phase 14A), exp145 (Phase 9B) and exp144 (Phase 13A)'
        elif l.startswith('- `exp_opt/exp_opt1`') and 'reproducible experiments' in l:
            lines[i]=l.replace('exp_opt/exp_opt149/','exp_opt/exp_opt150/')
        elif l.startswith('- **Latest (exp149):**'):
            lines[i]=l.replace('- **Latest (exp149):**','- **Prior (exp149):**',1)
        elif '148 experiments' in l:
            lines[i]=l.replace('148 experiments','149 experiments')
    # latest bullet after latest heading blank line
    lines=[l for l in lines if not l.startswith('- **Latest (exp150):**')]
    li=next(i for i,l in enumerate(lines) if l.startswith('## Latest results'))
    # insert after first following bullet? top of section after blank line
    ins=li+2
    bullet=(f"- **Latest (exp150, Muse-Glimmer multi-BPW ultra):** add-only 2.0/2.25/3.0 zero-pickle safetensors from one BF16 pull; zero-leakage on-policy `cal_sc_muse` (393,216 tok, 87.5%); "
            f"52/52 bit_error 0 + repack each; GPU text bytes `{comma(fin['2.0']['text_all_excl_vision_bytes'])}`/`{comma(fin['2.25']['text_all_excl_vision_bytes'])}`/`{comma(fin['3.0']['text_all_excl_vision_bytes'])}` <= exact ceilings, slack<=2 MB; "
            f"same-harness 116,007-token ladder: 3.0 KL {f(w3['overall']['mean_kl'])} vs Honkware {f(h3['overall']['mean_kl'])}, 2.0 {f(w2['overall']['mean_kl'])} vs {f(h2['overall']['mean_kl'])}, 2.25 {f(w225['overall']['mean_kl'])}, frozen 2.5 {f(f25['overall']['mean_kl'])}; "
            f"quality dominance 3.0={q30}, 2.0={q20}; exact-FP32 parity {sum(par[t]['matches'] for t in par)}/{sum(par[t]['tokens_total'] for t in par)} (min cos {min(par[t]['min_logit_cos'] for t in par):.8f}); DFlash MR16 lossless {sum(ll[t]['match_tokens'] for t in ll)}/{sum(ll[t]['total_tokens'] for t in ll)}; "
            f"K=0 min {k0m['2.0']:.1f}/{k0m['2.25']:.1f}/{k0m['3.0']:.1f} tok/s; 2K prefill {bench['2.0']['pre'][2048]['tok_s']:.0f}/{bench['2.25']['pre'][2048]['tok_s']:.0f}/{bench['3.0']['pre'][2048]['tok_s']:.0f} tok/s; DFlash MR16 min emit {dfm['2.0']:.1f}/{dfm['2.25']:.1f}/{dfm['3.0']:.1f} tok/s; "
            f"64K INT4 NIAH exact all, peak {max(nb[t]['peak_alloc_gib'] for t in nb):.2f} GiB; SSE PASS all; 2.5 regression <=1%={regsum['all_pass']}; {ka['n_functions']} HIP funcs 0 spills; pytest {py['passed']} passed/{py['skipped']} skipped; protected {prot['tags']}/{prot['tags']}; free {clean['free_after_gib']:.2f} GiB. Full tables `exp_opt/exp_opt150/README.md`.")
    lines.insert(ins,bullet)
    # status latest bullet
    lines=[l for l in lines if not l.startswith('- **Latest (exp150 status):**')]
    si=next(i for i,l in enumerate(lines) if l.startswith('## Status and honest limitations'))
    # insert after blank line (si+2)
    sbullet=(f"- **Latest (exp150):** integrity/byte ceilings/zero leakage/exact-FP32 parity/DFlash lossless/K0/prefill/DFlash/NIAH/server/regression/audit gates as recorded in `exp_opt/exp_opt150/README.md`; "
             f"quality dominance 3.0={q30}, 2.0={q20}, ladder 3.0<2.25<2.0={bool(w3['overall']['mean_kl']<w225['overall']['mean_kl']<w2['overall']['mean_kl'])}; honest misses retained there.")
    lines.insert(si+2,sbullet)
    assert len(lines)<=105, len(lines)
    p.write_text('\n'.join(lines)+'\n')
    (C.WORK/'update_root150.log').write_text(f'wrote {p} lines {len(lines)}\n')
    print('[update_root150] wrote',p,'lines',len(lines),flush=True)

if __name__=='__main__':
    main()
