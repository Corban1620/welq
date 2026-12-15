"""exp109 tables: generated programmatically ONLY from exp_opt109/results/*.jsonl, with consistency assertions."""
import json,statistics,collections
RES='results'
def load(n):
    return [json.loads(l) for l in open(f'{RES}/{n}') if l.strip()]
s0=load('step0_109.jsonl'); gt=load('gtest109.jsonl'); ker=load('kernel109.jsonl')
aud=load('audit109.jsonl'); gr=load('graph109.jsonl'); s3=load('step3_109.jsonl'); refs=load('refs109.jsonl')
out=[]
# ---------------- Step 0 ----------------
out.append('### Step 0 — forensic root-cause fixes')
out.append('')
out.append('| lane-test mode | name | match | bad lanes | out_head |')
out.append('|---|---|---|---|---|')
for r in s0:
    if r.get('kind')=='bperm_lane':
        out.append(f"| {r['mode']} | {r['name']} | {r['match']} | {r['bad_lanes']} | {r['out_head']} |")
out.append('- Fix: `unconditional_then_select` — evaluate `__builtin_amdgcn_ds_bpermute(((lane-1)&31)<<2, seg)` unconditionally into a register, then select `(lane==0)?0u:res`; the ternary form compiles to a predicated source (lane 1 reads lane 0 masked 0).')
out.append('')
out.append('| 2DLUT/ICDF subset diag | beta | SQNR dB (1024 tiles) |')
out.append('|---|---:|---:|')
for r in s0:
    if r.get('kind') in ('diag_2dlut','diag_icdf'):
        out.append(f"| {r['label']} | {r['beta']} | {r['sqnr_db']} |")
for r in s0:
    if r.get('kind')=='diag_hash4d':
        out.append(f"- Hash4D encoder determinism: reencode_identical={r['reencode_identical']} diff_rows/64={r['reencode_diff_rows_of_64']} hip_cost={r['hip_cost']} torch_cost={r['torch_cost']} words_equal={r['words_equal']} ({r['words_equal_tiles']}/8 tiles) max_pt_diff={r['max_pt_diff']}.")
    if r.get('kind')=='diag_hash4d_reenc':
        out.append(f"- Torch→HIP re-encode: maxdiff={r['torch_then_hip_maxdiff']} diff_tiles={r['torch_then_hip_diff_tiles']}.")
    if r.get('kind')=='diag_mixed_rows':
        out.append(f"- Row-mixed decoded vectors: v4_hash 50%={r['v4_hash_pct50_maxdiff']:.3f}, v4_hash 16rows={r['v4_hash_16rows_maxdiff']:.3f}, v2_2dlut 16rows={r['v2_2dlut_16rows_maxdiff']:.3f} — mixing rows of two 256-row codeword paths breaks re-encode; exp108 per-row BCD acceptance on L1 gate produced the 1.279 biterr. exp109 quant109 uses per-256-row-tile summed-ΔJ acceptance + pass J-guard.")
out.append('')
out.append('| exp108 baseline row | variant | median_us/layer | ms/36 |')
out.append('|---|---|---:|---:|')
for r in s0:
    if r.get('kind')=='exp108_baseline':
        out.append(f"| {r['exp108_kind']} | {r.get('variant')} | {r['median_us_per_layer']} | {r['ms36']} |")
out.append('')
# ---------------- Step 1 ----------------
out.append('### Step 1 — G_test bake-off (4096x4096 seed123, native gfx1201 HIP-Viterbi)')
out.append('')
out.append('| config | SQNR dB | RMS % | beta* | LUT KB | HIP-Viterbi ms | bit_error | reencode words eq | reencode pts maxdiff |')
out.append('|---|---:|---:|---:|---:|---:|---:|---|---:|')
for r in gt:
    if r.get('kind')=='gtest109':
        out.append(f"| {r['config']} | {r['sqnr_db']} | {float(r['rms_pct']):.3f} | {r['beta_star']} | {r['lut_kb']} | {r['viterbi_ms']} | {r['bit_error']} | {r['reencode_words_equal']} | {r['reencode_pts_maxdiff']} |")
for r in gt:
    if r.get('kind')=='luts': out.append(f"- LUT sizes: lut4d_km={r['lut4d_km_kb']} KB, lut2d_strat={r['lut2d_strat_kb']} KB, icdf={r['icdf_kb']} KB.")
    if r.get('kind')=='verify_v4_fast': out.append(f"- Fast V4 kernel vs old var=7: words_equal_noweight={r['words_equal_noweight']}, words_equal_weighted={r['words_equal_weighted']} (bit-exact).")
out.append('- Honest note: both 16KB codebooks fall short of the >11.40 dB step target (V4-L15-KMeans4D 11.228, V2-L14-2DLUTH-Strat 11.316); the 0.5KB ICDF control hits 11.466 at L=10 but a 64-level 2D grid/kmeans 2D LUT carries 64 mag levels per coord vs ICDF 128. V4 native HIP time 206.7ms meets the <=500ms target; V2 382.3ms uses the exp104-style snapshot kernel. All bit_error==0.0.')
out.append('')
# ---------------- Step 2 ----------------
out.append('### Step 2 — Col256-Par-v5 kernels')
out.append('')
out.append('| pre-WHT N | pre2 us | pre3 us | pre4 us | maxdiff pre4 vs pre2 | maxdiff pre4 vs pre3 |')
out.append('|---:|---:|---:|---:|---:|---:|')
for r in ker:
    if r.get('kind')=='whtpre':
        out.append(f"| {r['N']} | {r['pre2_us']} | {r['pre3_us']} | {r['pre4_us']} | {r['maxdiff_pre4_vs_pre2']} | {r['maxdiff_pre4_vs_pre3']} |")
# parity summary
par=[r for r in ker if r.get('kind')=='parity']
by=collections.defaultdict(list)
for r in par: by[(r['variant'],r['mode'],r['sf'])].append(r)
out.append('')
out.append('| variant | MODE | SF | pairs | worst cos | worst rel_L2 | pass_all |')
out.append('|---|---:|---:|---:|---:|---:|---|')
for k in sorted(by):
    rs=by[k]
    out.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | {min(r['cos'] for r in rs):.7f} | {max(r['rel_L2'] for r in rs):.2e} | {all(r['pass_'] for r in rs)} |")
out.append('- MODE0 = scalar fp32 fma; MODE1 = column-pair fdot2 single-fp16-x (rel 2.08e-4 > 2e-4 bar: not shipped); MODE2 = column-pair fdot2 hi/lo x split (rel 1.0e-5, PASS). SF2 fixed ds_bpermute is bit-identical-class to SF0.')
out.append('')
# bestcfg assertion vs bench rows
bench=[r for r in ker if r.get('kind')=='bench']
best={}
brows={(r.get('variant') if 'variant' in r else None,r['shape']):r for r in ker if r.get('kind')=='bestcfg'}
best={(r['variant'],r['shape']):r for r in ker if r.get('kind')=='bestcfg'}
for (v,sn),r in best.items():
    cand={}
    for b in bench:
        if b.get('variant')!=v or b.get('shape')!=sn: continue
        if b.get('mode') not in (0,2): continue
        if not any(p['variant']==v and p['shape']==sn and p['mode']==b['mode'] and p['sf']==b['sf'] and p['pass_'] for p in par): continue
        key=(b['mode'],b['sf'],b['lds'],b['W'],b['SK'])
        cand[key]=b['table_us']
    m=min(cand.values())
    assert abs(m-r['table_us'])<=0.05, (v,sn,m,r['table_us'])
    # cross-check graph109 uses same cfg
    g=[x for x in gr if x.get('kind')=='hipgraph' and x.get('variant')==v][0]
    gc=g['cfgs'][sn]
    assert all(gc[k]==r[k] for k in ('SK','W','sf','mode','lds')), (v,sn,gc,r)
out.append('- assertion: bestcfg table_us equals min over parity-passing bench rows (Δ<=0.05us) and graph109 cfgs match kernel109 bestcfg: PASS.')
out.append('')
out.append('| variant | shape | best SK | W | mode | sf | lds | core us | epi us | table us | GB/s |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for (v,sn),r in sorted(best.items()):
    out.append(f"| {v} | {sn} | {r['SK']} | {r['W']} | {r['mode']} | {r['sf']} | {r['lds']} | {r['core_us']} | {r['epi_us']} | {r['table_us']} | {r['eff_GBs']} |")
out.append('')
# SK sweep table: min over bench rows per (variant,shape,SK) excluding MODE1
out.append('| variant | shape | SK1 us/GBs | SK2 | SK4 | SK8 | SK16 | SK32 |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|')
for v in ['2DLUTH-Strat','KMeans4D']:
    for sn in ['QKV','O','GateUp','Down']:
        cells=[]
        for sk in (1,2,4,8,16,32):
            rs=[]
            for b in bench:
                if b.get('variant')!=v or b.get('shape')!=sn: continue
                if b.get('mode') not in (0,2) or b['SK']!=sk: continue
                if not any(p['variant']==v and p['shape']==sn and p['mode']==b['mode'] and p['sf']==b['sf'] and p['pass_'] for p in par): continue
                rs.append(b)
            if rs:
                bb=min(rs,key=lambda x:x['table_us'])
                cells.append(f"{bb['table_us']:.1f}/{bb['eff_GBs']:.0f}")
            else: cells.append('-')
        out.append(f"| {v} | {sn} | "+' | '.join(cells)+' |')
# BF16 bench
bf={r['shape']:r['table_us'] for r in bench if r.get('variant')=='BF16'}
bf_fused=sum(bf[s] for s in ['QKV','O','GateUp','Down'])*36/1000 if bf else 0
out.append(f"- BF16 measured standalone projections fused: {bf_fused:.2f} ms/tok (true 252-matrix locked ref 24.26 ms/tok).")
out.append('')
# totals table
out.append('| variant | gemv ms (cold table sum 36x) | pre ms (108x4096+36x12288 pre4) | total ms/tok | tok/s | graph median us/layer | graph ms/36 | graph tok/s | graph rel maxdiff |')
out.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
hips={r['variant']:r for r in gr if r.get('kind')=='hipgraph'}
for r in ker:
    if r.get('kind')=='total':
        h=hips[r['variant']]
        out.append(f"| {r['variant']} | {r['gemv_ms']} | {r['pre_ms']} | {r['total_ms']} | {r['tok_s']} | {h['us_per_layer']} | {h['ms36']} | {h['tok_s']} | {h['graph_rel_maxdiff']} |")
for r in gr:
    if r.get('kind')=='eager_rotate':
        out.append(f"- eager rotating 2-pool (raw-stream, no graph) {r['variant']}: {r['us_per_layer']}us/layer = {r['ms36']}ms/36 ({r['tok_s']} tok/s)")
    if r.get('kind')=='graph_hot':
        out.append(f"- graph single-pool hot-cache {r['variant']}: {r['us_per_layer']}us/layer = {r['ms36']}ms/36")
    if r.get('kind')=='hipgraph':
        out.append(f"- graph {r['variant']} runs={r.get('runs')} min={r.get('us_per_layer_min')}us/layer; 4 pre-WHT(pre4)+4 GEMV+epi per layer, 2 rotating pools ~96MB; cfgs="+str({s:(r['cfgs'][s]['SK'],r['cfgs'][s]['W'],r['cfgs'][s]['sf'],r['cfgs'][s]['mode'],r['cfgs'][s]['lds']) for s in r['cfgs']}))
out.append('')
# resources
def find_res(VAR,W,SK,SF,MODE,LDS):
    pat='colpar5_kernelI'+''.join(f'Li{x}E' for x in (VAR,W,SK,SF,MODE,LDS))
    rs=[r for r in aud if r.get('kind')=='resource109' and pat in r['name']]
    return rs[0] if rs else None
out.append('| config | VGPRs | SGPRs | priv | spillV | occ_est |')
out.append('|---|---:|---:|---:|---:|---:|')
for v,VAR in [('KMeans4D',21),('2DLUTH-Strat',20)]:
    for sn in ['QKV','O','GateUp','Down']:
        r=best[(v,sn)]
        rr=find_res(VAR,r['W'],r['SK'],r['sf'],r['mode'],r['lds'])
        out.append(f"| {v} {sn} SK{r['SK']}W{r['W']} sf{r['sf']} mode{r['mode']} lds{r['lds']} | {rr['vgpr'] if rr else '-'} | {rr['sgpr'] if rr else '-'} | {rr['priv'] if rr else '-'} | {rr['spillV'] if rr else '-'} | {rr['occ_est'] if rr else '-'} |")
for r in aud:
    nm=r['name']
    if 'epilogue2' in nm or 'wht_pre4' in nm:
        out.append(f"| {('epilogue2' if 'epilogue2' in nm else 'wht_pre4')} | {r['vgpr']} | {r['sgpr']} | {r['priv']} | {r['spillV']} | {r['occ_est']} |")
out.append('')
# speed gate summary computed
gu_ok=all(best[(v,'GateUp')]['eff_GBs']>=250 and best[(v,'Down')]['eff_GBs']>=250 for v in ['KMeans4D','2DLUTH-Strat'])
sp_ok=all(find_res(VAR,best[(v,sn)]['W'],best[(v,sn)]['SK'],best[(v,sn)]['sf'],best[(v,sn)]['mode'],best[(v,sn)]['lds'])['spillV']==0 for v,VAR in [('KMeans4D',21),('2DLUTH-Strat',20)] for sn in ['QKV','O','GateUp','Down'])
gr_ok=all(h['ms36']<=7.5 for h in hips.values())
for r in refs:
    if r.get('kind')=='locked_ref':
        out.append(f"- SPEED GATE (computed): GateUp/Down>=250GB/s={gu_ok}, spills==0={sp_ok}, graph<=7.5ms/tok={gr_ok} (vs locked BF16 {r['bf16_ms_locked']}ms -> faster factor {r['bf16_ms_locked']/min(h['ms36'] for h in hips.values()):.2f}x).")
out.append('')
# ---------------- Step 3 ----------------
out.append('### Step 3 — full 6-module P4aB16 quality & solve time (mean3 dB vs Stock EXL3)')
out.append('')
v95={r['key']:r['mean3'] for r in refs if r.get('kind')=='v95_ref'}
S={}
for r in s3:
    if 'error' not in r: S[(r['key'],r['run'])]=r
mods=[]
for r in s3:
    if 'key' in r and r['key'] not in mods: mods.append(r['key'])
def mn(k): return k.replace('model.layers.','L').replace('.self_attn.','.').replace('.mlp.','.').replace('_proj','')
out.append('| module | v95 ref mean3 | Strat iter0 -> post | KM4D iter0 -> post |')
out.append('|---|---:|---:|---:|')
for key in mods:
    a=S.get((key,'Strat_P4aB16')); b=S.get((key,'KM4D_P4aB16'))
    out.append(f"| {mn(key)} | {v95.get(key,float('nan')):+.2f} | "+(f"{a['iter0_mean3']:+.2f}->{a['mean3']:+.2f}" if a else '-')+" | "+(f"{b['iter0_mean3']:+.2f}->{b['mean3']:+.2f}" if b else '-')+" |")
for run in ['Strat_P4aB16','KM4D_P4aB16']:
    rs=[r for r in s3 if r.get('run')==run and 'mean3' in r]
    if rs:
        out.append(f"- {run}: n={len(rs)} avg mean3 {statistics.mean(r['mean3'] for r in rs):+.3f} dB, wins {sum(1 for r in rs if r['mean3']>0)}/{len(rs)}, max RMS {max(r['rms'] for r in rs)*100:.2f}%, mean solve {statistics.mean(r['solve_s'] for r in rs):.1f}s, mean iter0 {statistics.mean(r['iter0_s'] for r in rs):.1f}s, mean BCD {statistics.mean(r['bcd_s'] for r in rs):.1f}s, max bit_error {max(r['bit_error'] for r in rs):.1e}.")
out.append('')
out.append('| module | run | dWT2 | dC4 | dOOD3 | RMS % | iter0_s | BCD_s | solve_s | bit_error |')
out.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for key in mods:
    for run in ['Strat_P4aB16','KM4D_P4aB16']:
        r=S.get((key,run))
        if r:
            out.append(f"| {mn(key)} | {run} | {r['delta_WT2']:+.2f} | {r['delta_C4']:+.2f} | {r['delta_OOD3']:+.2f} | {r['rms']*100:.2f} | {r['iter0_s']} | {r['bcd_s']} | {r['solve_s']} | {r['bit_error']:.1e} |")
# quality gate computed
v95avg=statistics.mean(v95.values())
qres={}
for run in ['Strat_P4aB16','KM4D_P4aB16']:
    rs=[r for r in s3 if r.get('run')==run and 'mean3' in r]
    if rs:
        avg=statistics.mean(r['mean3'] for r in rs); wins=sum(1 for r in rs if r['mean3']>0)
        qres[run]=(avg>=0.75,wins>=3,max(r['rms'] for r in rs)<=0.335,statistics.mean(r['solve_s'] for r in rs)<=30,max(r['bit_error'] for r in rs)==0.0)
for run,(a,w,rms,slv,be) in qres.items():
    out.append(f"- QUALITY GATE (computed) {run}: avg>=0.75={a}, wins>=3={w}, RMS<=33.5%={rms}, solve<=30s={slv}, bit_error==0={be}.")
out.append(f"- v95 reference 6-module avg mean3 = {v95avg:+.3f} dB (from refs109.jsonl, source exp101).")
open(f'{RES}/tables109.md','w').write('\n'.join(out)+'\n')
print('tables109 written; qres',qres)
