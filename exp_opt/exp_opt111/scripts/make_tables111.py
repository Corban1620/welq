"""exp111 tables: generated programmatically ONLY from exp_opt111/results/*.jsonl with assertions."""
import json,statistics,math
from math import comb
from pathlib import Path
RES=Path('../exp_opt111/results')
def load(n): return [json.loads(l) for l in open(RES/n) if l.strip()]
s0=load('step0_111.jsonl'); s1=load('step1_111.jsonl'); full=load('full252_111.jsonl')
asm=load('assembly111.jsonl'); vk=load('verify_kernel111.jsonl'); b111=load('bench111.jsonl')
z111=load('zeroshot111.jsonl'); par=load('parity111.jsonl'); eng=load('engine111.jsonl')
def mcnemar(c1,c2):
    b=sum(1 for a,bb in zip(c1,c2) if a==1 and bb==0)
    c=sum(1 for a,bb in zip(c1,c2) if a==0 and bb==1)
    n=b+c
    if n==0: return 1.0,b,c
    p=sum(comb(n,k) for k in range(0,min(b,c)+1))*2/(2**n)
    return min(1.0,p),b,c
out=[]
# ---------------- Step 0 ----------------
out.append('### Step 0 — p-schedule pre-flight (V2-L14-ICDF Col256, P4a B16 mult1.08 Bld1; TriMix cal256)')
out.append('')
out.append('| module | label | p_bal | Δ_WT2 | Δ_C4 | Δ_OOD3 | mean3 | RMS % | iter0_s | solve_s | bit_error | eval gram |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
for r in s0:
    if r.get('kind')=='p_check':
        assert r['bit_error']==0.0
        out.append(f"| {r['module']} | {r['label']} | {r['p']} | {r['delta_WT2']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_OOD3']:+.3f} | {r['mean3']:+.3f} | {r['rms']*100:.2f} | {r['iter0_s']} | {r['solve_s']} | {r['bit_error']:.1e} | {r['eval_gram']}{' (proxy: '+r['eval_gram_note'].split(';')[-1].strip()+')' if r['module']=='L7.v' else ''} |")
dec=[r for r in s0 if r.get('kind')=='decision'][-1]
out.append(f"- Decision: avg p=0.65 mean3 {dec['avg_p65']:+.3f} dB vs schedule {dec['avg_sched']:+.3f} dB (degrade {dec['degrade_avg']:+.3f} dB; per-module degrade {dec['per_module_degrade']}; threshold 0.15 dB). **use_schedule={dec['use_schedule']}** -> {dec['schedule']}. (L7.v eval gram is mlp7 proxy; L7 attn eval gram not cached.)")
out.append('')
# ---------------- Step 1 ----------------
acct=[r for r in s1 if r.get('kind')=='acct'][-1]
asumm=[r for r in s1 if r.get('kind')=='assembly_summary'][-1]
out.append('### Step 1 — full 252-matrix quantization, exact bytes/bpw, wall breakdown, reload-from-disk integrity')
out.append('')
out.append('| metric | value |')
out.append('|---|---:|')
for k in ['n_matrices','total_params','payload_bytes','scale_bytes','lut_bytes','sign_bytes','linear_payload_bytes','file_bytes','bpw_payload','bpw_linear','bpw_file','nominal_2p00630_bytes','capture_s','iter0_s','bcd_s','pack_s','bal_s','ctx_s','overhead_s','solve_sum_s','save_s','max_rms','mean_rms','max_bit_error','n_over_33p5','n_over_35','refit_accept_count']:
    if k in acct: out.append(f"| {k} | {acct[k]} |")
out.append(f"- Wall breakdown: capture_s={acct['capture_s']} (cached exp92 TriMix cal256 grams; zero LAMBADA calibration); iter0_s={acct['iter0_s']} + BCD_s={acct['bcd_s']} + pack_s={acct['pack_s']} + bal_s={acct['bal_s']} + ctx_s={acct['ctx_s']} + other_s={acct['overhead_s']} = solve_sum_s={acct['solve_sum_s']}s (+ checkpoint save_s={acct['save_s']}s).")
out.append('')
out.append('| family | n | mean RMS % | max RMS % | mean RMS % v95 | mean RMS % exl3 | max bit_error | shape_ok | words repack | container pack |')
out.append('|---|---:|---:|---:|---:|---:|---:|---|---|---|')
for r in s1:
    if r.get('kind')=='family_rms':
        out.append(f"| {r['family']} | {r['n']} | {r['mean_rms']*100:.2f} | {r['max_rms']*100:.2f} | {r['mean_rms_v95']*100:.2f} | {r['mean_rms_exl3']*100:.2f} | {r['max_bit_error']:.1e} | {r['all_shape_ok']} | {r['all_words_repack']} | {r['all_container_pack']} |")
assert len(full)==252 and all(r['bit_error']==0.0 for r in full)
assert len(asm)==252 and asumm['n']==252 and asumm['max_bit_error']==0.0
out.append(f"- Reload-from-disk verification: 252/252 rows, all shape_ok, max |rms_decoded-rms_jsonl| = {asumm['max_rms_dev']:.2e} (<1e-4), max bit_error = {asumm['max_bit_error']:.1e}, words_repack_equal_all={asumm['words_repack_equal_all']}, 0/252 >35% RMS (n_over_35={acct['n_over_35']}); overall mean/max RMS vs teacher: {asumm['mean_rms']*100:.2f}%/{asumm['max_rms']*100:.2f}% (v95 mean/max {asumm['rms_overall_mean_v95']*100:.2f}%/{asumm['rms_overall_max_v95']*100:.2f}%, EXL3 {asumm['rms_overall_mean_exl3']*100:.2f}%/{asumm['rms_overall_max_exl3']*100:.2f}%).")
for r in vk:
    if r.get('kind')=='kernel_parity':
        assert r['pass_cos'] and r['pass_rel']
        out.append(f"- Direct Par-v5 engine-kernel parity {r['key']} {r['shape']}: cos={r['cos']:.9f}, rel_L2={r['rel_L2']:.2e}, maxdiff={r['maxdiff']:.2e} (cos>=0.999999 PASS, rel<=1e-5 PASS).")
out.append('')
# ---------------- Step 2 ----------------
out.append('### Step 2a — 3-benchmark paired 20x1024 PPL/KLD (from reloaded work/model_v111)')
out.append('')
bmap={(r['bench'],r['model']):r for r in b111}
models=['teacher_bf16','welq_v111','welq_v95','stock_exl3']
for bn in ['WT2','C4','OOD3']:
    for m in models: assert (bn,m) in bmap, (bn,m)
out.append('| bench | model | PPL | KLD (nats/tok) | n_tokens |')
out.append('|---|---|---:|---:|---:|')
for bn in ['WT2','C4','OOD3']:
    for m in models:
        r=bmap[(bn,m)]
        out.append(f"| {bn} | {m} | {r['ppl']:.4f} | {r['kld']:.5f} | {r['n_tokens']} |")
mean_ppl={}; mean_kld={}
for m in models:
    mean_ppl[m]=statistics.mean(bmap[(bn,m)]['ppl'] for bn in ['WT2','C4','OOD3'])
    mean_kld[m]=statistics.mean(bmap[(bn,m)]['kld'] for bn in ['WT2','C4','OOD3'])
out.append('| 3-domain MEAN | '+ ' | '.join(f"{m}: PPL {mean_ppl[m]:.4f} / KLD {mean_kld[m]:.5f}" for m in models)+' |')
def wins(model,other):
    wp=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,model)]['ppl']<bmap[(bn,other)]['ppl'])
    wk=sum(1 for bn in ['WT2','C4','OOD3'] if bmap[(bn,model)]['kld']<bmap[(bn,other)]['kld'])
    return wp,wk
wp_s,wk_s=wins('welq_v111','stock_exl3'); wp_v,wk_v=wins('welq_v111','welq_v95')
out.append(f"- Wins vs Stock EXL3: PPL {wp_s}/3, KLD {wk_s}/3 (total {wp_s+wk_s}/6; target >=5/6). vs v95: PPL {wp_v}/3, KLD {wk_v}/3 ({wp_v+wk_v}/6). 3-domain mean: v111 {'beats' if mean_ppl['welq_v111']<mean_ppl['stock_exl3'] and mean_kld['welq_v111']<mean_kld['stock_exl3'] else 'does NOT beat'} Stock EXL3 on both mean PPL and mean KLD.")
out.append('')
out.append('### Step 2b — 4-task downstream zero-shot accuracy (N=500 exact exp95/96 splits)')
out.append('')
zmap={(r['task'],r['model']):r for r in z111}
tasks=['lambada','hellaswag','arc','winogrande']
for t in tasks:
    for m in models: assert (t,m) in zmap, (t,m)
out.append('| task | model | acc % | target-pos KLD vs teacher | teacher top-1 agree % | Δpp vs v95 | McNemar p vs v95 | Δpp vs EXL3 | McNemar p vs EXL3 |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for t in tasks:
    for m in models:
        r=zmap[(t,m)]
        c_v=zmap[(t,'welq_v95')]['correct']; c_e=zmap[(t,'stock_exl3')]['correct']
        pv,b,c=mcnemar(r['correct'],c_v); pe,b2,c2=mcnemar(r['correct'],c_e)
        dv=(r['acc']-zmap[(t,'welq_v95')]['acc'])*100; de=(r['acc']-zmap[(t,'stock_exl3')]['acc'])*100
        kld=f"{r['target_kld_mean']:.4f}" if t=='lambada' else '-'
        agr=f"{r['teacher_agreement']*100:.2f}" if (t=='lambada' and r.get('teacher_agreement') is not None) else '-'
        out.append(f"| {t} | {m} | {r['acc']*100:.2f} | {kld} | {agr} | {dv:+.2f} | {pv:.4g} | {de:+.2f} | {pe:.4g} |")
out.append('- Lambada: first-500 split, greedy first-token accuracy; target-position KLD = mean KL(teacher||student) over the 500 target positions; teacher_agreement = fraction of items where model top-1 equals teacher top-1. Full N=5,153 split skipped per <90 s condition (exp96 measured ~160 s/model for full split).')
out.append('')
# ---------------- Step 3 ----------------
out.append('### Step 3 — real end-to-end Qwen3-8B B=1 HIP-Graph decode engine (packed work/welq_col256_v111.pt)')
out.append('')
prow=[r for r in par if r.get('prompt_idx',-1)>=0]
ptot=[r for r in par if r.get('prompt_idx',-1)==-1]
out.append('| prompt | prompt_len | step-0 logits cos | step-0 max|diff| | token match | pass cos>=0.9999 | pass maxdiff<=0.15 |')
out.append('|---|---:|---:|---:|---|---|---|')
for r in prow:
    assert r['pass_cos'] and r['pass_maxdiff']
    out.append(f"| {r['prompt'][:48]}… | {r['prompt_len']} | {r['step0_cos']:.7f} | {r['step0_maxdiff']:.4f} | {r['match']}/{r['n']} | {r['pass_cos']} | {r['pass_maxdiff']} |")
if ptot:
    out.append(f"- Total token match: {ptot[-1]['match']}/{ptot[-1]['n']} across both prompts.")
out.append('')
out.append('| ctx | mode | ms/tok | tok/s | n_tokens |')
out.append('|---:|---|---:|---:|---:|')
bm={(r['ctx'],r['mode']):r for r in eng if r.get('kind')=='bench'}
for ctx in (128,2048):
    for mode in ('eager','graph'):
        r=bm[(ctx,mode)]
        out.append(f"| {ctx} | {mode} | {r['ms_per_tok']:.3f} | {r['tok_s']:.1f} | {r['n_tokens']} |")
bref=[r for r in eng if r.get('kind')=='bf16_ref']
if bref:
    br=bref[-1]
    g128=bm[(128,'graph')]
    out.append(f"- Speed gate: graph ctx=128 = {g128['tok_s']:.1f} tok/s ({g128['ms_per_tok']:.2f} ms/tok) vs >=90 tok/s gate ({'PASS' if g128['tok_s']>=90 else 'FAIL'}) and >=100 tok/s target ({'PASS' if g128['tok_s']>=100 else 'FAIL'}); {br['locked_bf16_ms_per_tok']/g128['ms_per_tok']:.2f}x locked BF16 24.26 ms/tok and {br['measured_bf16_linear_floor_ms']/g128['ms_per_tok']:.2f}x measured BF16 linear floor 22.39 ms/tok.")
out.append('')
comp={}
for r in eng:
    if r.get('kind')=='component': comp[(r['ctx'],r['comp'])]=r['ms_per_tok']
out.append('| ctx | component | ms/tok | % of graph total |')
out.append('|---:|---|---:|---:|')
for ctx in (128,2048):
    tot=bm[(ctx,'graph')]['ms_per_tok']
    for c in ['linear','attn','norms_rope_silu','lm_head','embed']:
        if (ctx,c) in comp:
            out.append(f"| {ctx} | {c} | {comp[(ctx,c)]:.3f} | {comp[(ctx,c)]/tot*100:.1f}% |")
    used=sum(comp[(ctx,c)] for c in ['linear','attn','norms_rope_silu','lm_head','embed'] if (ctx,c) in comp)
    out.append(f"| {ctx} | misc/graph-overhead (total - measured components) | {tot-used:+.3f} | {(tot-used)/tot*100:+.1f}% |")
vr=[r for r in eng if r.get('kind')=='vram']
if vr:
    out.append(f"- Peak GPU VRAM: {vr[-1]['peak_alloc_gb']:.2f} GB allocated (init after load {vr[-1]['init_after_load_gb']:.2f} GB) vs BF16 Qwen3-8B ~16.4 GB weights. {vr[-1]['note']}.")
initr=[r for r in eng if r.get('kind')=='init']
if initr: out.append(f"- Engine checkpoint->GPU load time: {initr[-1]['load_s']} s.")
# sample text
sample=[r for r in prow if r.get('engine_text')]
if sample:
    out.append('')
    out.append('**~30-token coherent sample (live packed engine, prompt 0):**')
    out.append('```text')
    out.append(sample[0]['engine_text'])
    out.append('```')
out.append('')
# ---------------- final gates ----------------
spd_ok=bm[(128,'graph')]['tok_s']>=90
qual_mean_ok=mean_ppl['welq_v111']<mean_ppl['stock_exl3'] and mean_kld['welq_v111']<mean_kld['stock_exl3']
qual_wins_ok=(wp_s+wk_s)>=5
integ_ok=(acct['max_bit_error']==0.0 and acct['n_over_35']==0 and all(r['pass_cos'] and r['pass_rel'] for r in vk) and all(r['pass_cos'] and r['pass_maxdiff'] for r in prow))
out.append('### Final release gate (computed)')
out.append(f"- Format & integrity (2.00630 bpw-class, 252/252 bit_error==0, 0/252 >35% RMS, kernel parity PASS, engine step-0 logits cos>=0.9999/maxdiff<=0.15): **{'PASS' if integ_ok else 'FAIL'}** (bpw_linear={acct['bpw_linear']:.6f}, words repack all={asumm['words_repack_equal_all']}).")
out.append(f"- Quality (beats Stock EXL3 on 3-domain mean PPL AND mean KLD; >=5/6 wins target): **{'PASS' if (qual_mean_ok and qual_wins_ok) else 'FAIL'}** (mean PPL {mean_ppl['welq_v111']:.4f} vs {mean_ppl['stock_exl3']:.4f}, mean KLD {mean_kld['welq_v111']:.5f} vs {mean_kld['stock_exl3']:.5f}, wins {wp_s+wk_s}/6).")
out.append(f"- Real end-to-end speed (full-model HIP-Graph >=90 tok/s at ctx=128; >=100 target): **{'PASS' if spd_ok else 'FAIL'}** ({bm[(128,'graph')]['tok_s']:.1f} tok/s, {bm[(128,'graph')]['ms_per_tok']:.2f} ms/tok).")
open(RES/'tables111.md','w').write('\n'.join(out)+'\n')
print('tables111 written; gates',integ_ok,qual_mean_ok,qual_wins_ok,spd_ok)
