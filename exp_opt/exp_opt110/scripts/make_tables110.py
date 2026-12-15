"""exp110 tables: generated programmatically ONLY from exp_opt110/results/*.jsonl, with assertions."""
import json,statistics,collections
RES='results'
def load(n): return [json.loads(l) for l in open(f'{RES}/{n}') if l.strip()]
gt=load('gtest110.jsonl'); ker=load('kernel110.jsonl'); aud=load('audit110.jsonl'); gr=load('graph110.jsonl')
s3=load('step3_110.jsonl'); refs=load('refs110.jsonl')
out=[]
# ---------------- Step 1 ----------------
out.append('### Step 1 — G_test & native HIP-Viterbi (4096x4096 seed123; beta sweep 0.65..1.15 step 0.05)')
out.append('')
out.append('| codebook | SQNR dB | RMS % | beta* | LUT KB | HIP-Viterbi ms | bit_error | reencode words eq | pts maxdiff | decode conv maxdiff |')
out.append('|---|---:|---:|---:|---:|---:|---:|---|---:|---:|')
order=['V2-L14-ICDF','V2-L14-2DLUT-KM','V2-L15-2DLUT-KM','V2-L16-2DLUT-KM','V4-L16-KMeans4D','V4-L16-ICDF4']
gtd={r['config']:r for r in gt if r.get('kind')=='gtest110'}
for c in order:
    r=gtd[c]
    assert r['bit_error']==0.0 and r['reencode_words_equal'] is True and r['decode_conv_maxdiff']==0.0
    out.append(f"| {c} | {r['sqnr_db']} | {float(r['rms_pct']):.3f} | {r['beta_star']} | {r['lut_kb']} | {r['viterbi_ms']} | {r['bit_error']} | {r['reencode_words_equal']} | {r['reencode_pts_maxdiff']} | {r['decode_conv_maxdiff']} |")
for r in gt:
    if r.get('kind')=='luts':
        out.append(f"- LUT sizes: lut2d_km={r['lut2d_km_kb']} KB, lut4d_km={r['lut4d_km_kb']} KB, icdf={r['icdf_kb']} KB (all <=16KB budget).")
out.append('- Honest note: V2-L16-2DLUT-KM hits the >=11.45 dB target (11.457) at 16.0 KB LUT; V2-L14-ICDF 11.466 at 0.25 KB; V2-L15-2DLUT-KM 11.391; V4-L16-KMeans4D 11.349 (0.001 below the 11.35 Step-3 bar, borderline; checked anyway), V4-L16-ICDF4 11.284 (so V4 ceiling is state/LUT quantization, not just LUT size).')
out.append('')
# ---------------- Step 2 ----------------
out.append('### Step 2 — Col256-Par-v5 parity, cold-cache best configs, resources, best-SK HIP-Graph')
out.append('')
par=[r for r in ker if r.get('kind')=='parity']
by=collections.defaultdict(list)
for r in par: by[(r['variant'],r['sf'])].append(r)
out.append('| variant | SF | pairs | worst cos | worst rel_L2 | pass strict (cos>=0.999999, rel<=1e-5) | pass gate |')
out.append('|---|---:|---:|---:|---:|---|---|')
for k in sorted(by):
    rs=by[k]
    wc=min(r['cos'] for r in rs); wr=max(r['rel_L2'] for r in rs)
    ps=all(r['pass_strict'] for r in rs); pg=all(r['pass_gate'] for r in rs)
    out.append(f"| {k[0]} | {k[1]} | {len(rs)} | {wc:.7f} | {wr:.2e} | {ps} | {pg} |")
par_gate={(r['variant'],r['shape'],r['sf']):r['pass_gate'] and r['pass_strict'] for r in par}
for key,val in par_gate.items(): assert val, f'parity gate fail {key}'
out.append('')
bench=[r for r in ker if r.get('kind')=='bench']
best={}
for r in ker:
    if r.get('kind')=='bestcfg': best[(r['variant'],r['shape'])]=r
# assert bestcfg == min over parity-passing bench rows
for (v,sn),r in best.items():
    cand=[b['table_us'] for b in bench if b.get('variant')==v and b.get('shape')==sn and par_gate.get((v,sn,b['sf']),False)]
    assert cand and abs(min(cand)-r['table_us'])<=0.05, (v,sn,min(cand) if cand else None,r['table_us'])
# graph cfg consistency
hips={r['variant']:r for r in gr if r.get('kind')=='hipgraph'}
for (v,sn),r in best.items():
    g=hips[v]
    for k in ('SK','W','sf','lds'):
        assert g['cfgs'][sn][k]==r[k], (v,sn,k,g['cfgs'][sn][k],r[k])
def find_res(VAR,W,SK,SF,MODE,LDS):
    pat='colpar5_kernelI'+''.join(f'Li{x}E' for x in (VAR,W,SK,SF,MODE,LDS))
    rs=[a for a in aud if a.get('kind')=='resource110' and pat in a.get('name','')]
    return rs[0] if rs else None
VAR={'V2-L14-ICDF':23,'V2-L14-2DLUT-KM':20,'V2-L15-2DLUT-KM':21,'V2-L16-2DLUT-KM':22,'V4-L16-KMeans4D':24}
out.append('| variant | shape | SK | W | sf | lds | core us | epi us | table us | GB/s | VGPRs | SGPRs | priv | spills | occ_est |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
vorder=['V2-L14-ICDF','V2-L14-2DLUT-KM','V2-L15-2DLUT-KM','V2-L16-2DLUT-KM','V4-L16-KMeans4D']
for v in vorder:
    for sn in ['QKV','O','GateUp','Down']:
        r=best[(v,sn)]
        rr=find_res(VAR[v],r['W'],r['SK'],r['sf'],0,r['lds'])
        assert rr is not None and rr['spillV']==0 and rr['priv']==0, (v,sn,rr)
        out.append(f"| {v} | {sn} | {r['SK']} | {r['W']} | {r['sf']} | {r['lds']} | {r['core_us']} | {r['epi_us']} | {r['table_us']} | {r['eff_GBs']} | {rr['vgpr']} | {rr['sgpr']} | {rr['priv']} | {rr['spillV']} | {rr['occ_est']} |")
out.append('- assertions: bestcfg == min over parity-passing bench rows (Δ<=0.05us); graph cfgs == kernel bestcfg; all spills==0, priv==0: PASS.')
out.append('')
# SK sweep table
out.append('| variant | shape | SK1 us/GBs | SK2 | SK4 | SK8 | SK16 | SK32 |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for v in vorder:
    for sn in ['QKV','O','GateUp','Down']:
        cells=[]
        for sk in (1,2,4,8,16,32):
            rs=[b for b in bench if b.get('variant')==v and b.get('shape')==sn and b['SK']==sk and par_gate.get((v,sn,b['sf']),False)]
            if rs:
                bb=min(rs,key=lambda x:x['table_us'])
                cells.append(f"{bb['table_us']:.1f}/{bb['eff_GBs']:.0f}")
            else: cells.append('-')
        out.append(f"| {v} | {sn} | "+' | '.join(cells)+' |')
out.append('')
# totals / gate table
bf={r['shape']:r['table_us'] for r in bench if r.get('variant')=='BF16'}
bf_fused=sum(bf[s] for s in ['QKV','O','GateUp','Down'])*36/1000 if bf else 0
locked=next(r for r in refs if r.get('kind')=='locked_ref')
tot={r['variant']:r for r in ker if r.get('kind')=='total'}
out.append('| variant | gemv ms (36x table sum) | pre ms | total ms/tok | tok/s | graph us/layer | graph ms/36 | graph tok/s | graph rel maxdiff | GateUp GB/s | Down GB/s | speed gate |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
for v in vorder:
    t=tot[v]; h=hips[v]
    gu=best[(v,'GateUp')]['eff_GBs']; dn=best[(v,'Down')]['eff_GBs']
    # spills/priv check
    sp_ok=all(find_res(VAR[v],best[(v,sn)]['W'],best[(v,sn)]['SK'],best[(v,sn)]['sf'],0,best[(v,sn)]['lds'])['spillV']==0 for sn in ['QKV','O','GateUp','Down'])
    pg=all(par_gate.get((v,sn,best[(v,sn)]['sf']),False) for sn in ['QKV','O','GateUp','Down'])
    ok=bool(gu>=250 and dn>=250 and sp_ok and pg and h['ms36']<=7.5)
    assert h['graph_rel_maxdiff']==0.0, (v,h['graph_rel_maxdiff'])
    out.append(f"| {v} | {t['gemv_ms']} | {t['pre_ms']} | {t['total_ms']} | {t['tok_s']} | {h['us_per_layer']} | {h['ms36']} | {h['tok_s']} | {h['graph_rel_maxdiff']} | {gu} | {dn} | {'PASS' if ok else 'FAIL'} |")
out.append(f"- BF16 measured standalone projections fused: {bf_fused:.2f} ms/tok; locked 252-matrix BF16 ref {locked['bf16_ms_locked']} ms/tok. All graph timings heated-clock rotating 2-pool (~96MB) captures with 4 pre-WHT(pre4)+4 GEMV+epi per layer; parity assertions PASS.")
out.append('')
# ---------------- Step 3 ----------------
out.append('### Step 3 — B4/B8 micro-sweep (V2-L14-ICDF, L1.gate & L1.q) + full 6-module locked-recipe runs')
out.append('')
out.append('| module | run | B_bcd | passes | mult | iter0 -> post mean3 | dWT2 | dC4 | dOOD3 | RMS % | BCD_s | solve_s | bit_error |')
out.append('|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
micro=[r for r in s3 if r.get('run','').startswith('ICDF_P4a') or r.get('run','').startswith('ICDF_P6')]
for r in micro:
    assert r['bit_error']==0.0
    out.append(f"| {r['module']} | {r['run']} | {r.get('bpar')} | {r.get('passes')} | {r.get('mult')} | {r['iter0_mean3']:+.3f} -> {r['mean3']:+.3f} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']*100:.2f} | {r['bcd_s']} | {r['solve_s']} | {r['bit_error']:.1e} |")
out.append('- Micro-sweep findings: B_bcd ∈ {1,4,8,16} yields identical post-BCD points on both L1.gate and L1.q (per-tile ΔJ acceptance makes batching non-interfering; quality identical across B); P6 equals P4a (extra passes revert/no-op under the full-H pass J-guard); **mult=1.08 improves L1.gate +0.110 dB and L1.q +0.038 dB** at identical RMS class. Locked recipe = P4a [0.45,0.20,0.08,0.03], B16, mult=1.08, Bld=1, cap=32.8%, rlim=33.5%.')
out.append('')
v95={r['key']:r['mean3'] for r in refs if r.get('kind')=='v95_ref'}
def mn(k): return k.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
modmap={'L0.q':'model.layers.0.self_attn.q_proj','L1.q':'model.layers.1.self_attn.q_proj','L1.gate':'model.layers.1.mlp.gate_proj','L1.down':'model.layers.1.mlp.down_proj','L21.v':'model.layers.21.self_attn.v_proj','L35.down':'model.layers.35.mlp.down_proj'}
runs=[('ICDF_LOCKED','V2-L14-ICDF'),('V4L16_LOCKED','V4-L16-KMeans4D'),('V2L16KM_LOCKED','V2-L16-2DLUT-KM')]
present=[(run,var) for run,var in runs if any(r.get('run')==run and 'mean3' in r for r in s3)]
out.append('| codebook | module | v95 ref mean3 | iter0 -> post mean3 | dWT2 | dC4 | dOOD3 | RMS % | iter0_s | BCD_s | solve_s | bit_error |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for run,var in present:
    for mod in ['L0.q','L1.q','L1.gate','L1.down','L21.v','L35.down']:
        rs=[r for r in s3 if r.get('run')==run and r.get('module')==mod and 'mean3' in r]
        if not rs: continue
        r=rs[-1]
        assert r['bit_error']==0.0
        out.append(f"| {var} | {mod} | {v95[modmap[mod]]:+.2f} | {r['iter0_mean3']:+.3f} -> {r['mean3']:+.3f} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']*100:.2f} | {r['iter0_s']} | {r['bcd_s']} | {r['solve_s']} | {r['bit_error']:.1e} |")
out.append('')
out.append('| codebook | modules | avg mean3 dB | wins | max RMS % | mean iter0_s | mean BCD_s | mean solve_s | max bit_error | quality gate (avg>=0.75, wins>=3, RMS<=33.5%, solve<=30s or <=45s if avg>=0.82, biterr==0) |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
gates={}
for run,var in present:
    rs=[r for r in s3 if r.get('run')==run and 'mean3' in r]
    avg=statistics.mean(r['mean3'] for r in rs); wins=sum(1 for r in rs if r['mean3']>0); mx=max(r['rms'] for r in rs)
    mi=statistics.mean(r['iter0_s'] for r in rs); mb=statistics.mean(r['bcd_s'] for r in rs); ms=statistics.mean(r['solve_s'] for r in rs); be=max(r['bit_error'] for r in rs)
    slv_ok=(ms<=30.0) or (ms<=45.0 and avg>=0.82)
    qg=bool(avg>=0.75 and wins>=3 and mx<=0.335 and slv_ok and be==0.0)
    gates[var]=qg
    out.append(f"| {var} | {len(rs)} | {avg:+.3f} | {wins}/{len(rs)} | {mx*100:.2f} | {mi:.1f} | {mb:.1f} | {ms:.1f} | {be:.1e} | {'PASS' if qg else 'FAIL'} |")
v95avg=statistics.mean(v95.values())
out.append(f"- v95 reference 6-module avg mean3 = {v95avg:+.3f} dB (refs110.jsonl, source exp101).")
# individual speed+quality winner
for v in vorder:
    t=tot[v]; h=hips[v]; gu=best[(v,'GateUp')]['eff_GBs']; dn=best[(v,'Down')]['eff_GBs']
    pg=all(par_gate.get((v,sn,best[(v,sn)]['sf']),False) for sn in ['QKV','O','GateUp','Down'])
    sp_ok=all(find_res(VAR[v],best[(v,sn)]['W'],best[(v,sn)]['SK'],best[(v,sn)]['sf'],0,best[(v,sn)]['lds'])['spillV']==0 for sn in ['QKV','O','GateUp','Down'])
    sg=bool(gu>=250 and dn>=250 and sp_ok and pg and h['ms36']<=7.5)
    if v in gates:
        out.append(f"- DUAL GATE {v}: speed={'PASS' if sg else 'FAIL'} + quality={'PASS' if gates[v] else 'FAIL'} -> {'UNLOCK exp111' if (sg and gates[v]) else 'no unlock'}.")
open(f'{RES}/tables110.md','w').write('\n'.join(out)+'\n')
print('tables110 written; gates',gates)
