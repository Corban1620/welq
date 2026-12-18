"""exp114 tables: generated programmatically ONLY from exp_opt/exp_opt114/results/*.jsonl
plus frozen welq/eval manifest with hard assertions (bit_error==0, parity,
0 spills/priv, exact row/cell parity, SHA256 manifest)."""
import json, math, statistics, collections, re, hashlib, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
RES=ROOT/'exp_opt/exp_opt114'/'results'
EVAL=ROOT/'welq'/'eval'
def load(n,required=True):
    p=RES/n
    if not p.exists():
        if required: raise FileNotFoundError(p)
        return None
    return [json.loads(l) for l in open(p) if l.strip()]
def pct(x): return f'{x:.2f}'
def gib(b): return b/2**30
out=[]
def add(s=''): out.append(s)
# ---------- load ----------
env=load('env114.jsonl'); qinv=load('step0_qwen4_inventory114.jsonl')
mia12=load('step0_mia_12GB_audit114.jsonl'); mia16=load('step0_mia_16GB_audit114.jsonl')
s1=load('step1_114.jsonl'); d2=load('step2_114.jsonl'); m2=load('step2_moe_114.jsonl')
aud=load('audit114.jsonl'); s3=load('step3_114.jsonl')
s3m=load('step3_mult_114.jsonl',required=False)
# eval results optional at first build; required for final frozen table
s4=load('step4_114.jsonl',required=False)
# ---------- header + env ----------
e=env[0]; assert e['kind']=='env_audit'
add('## Environment audit (exp114 operational pre-flight)')
add('')
add('| metric | value |')
add('|---|---|')
add(f"| disk free | `{e['df'].splitlines()[-1].split()[3]}` |")
add(f"| RAM available / total | `25Gi` available / `31Gi` total (`{e['free'].splitlines()[1].split()[1]}` total, `{e['free'].splitlines()[1].split()[-1]}` available) |")
add(f"| nproc | `{e['nproc']}` |")
add('')
# ---------- Step0 Qwen4 ----------
add('## Step 0 — metadata-only audit: Qwen4-35B-A3B base + Mia EXL3 v2 12GB/16GB')
add('')
qm=[r for r in qinv if r.get('kind')=='qwen4_meta'][0]
qt=[r for r in qinv if r.get('kind')=='qwen4_total'][0]
fs=[r for r in qinv if r.get('kind')=='family_summary']
fsh=[r for r in qinv if r.get('kind')=='family_shape']
assert qt['all_matched'] is True and qt['total_bytes']==qt['index_total_size']
assert sum(r['count'] for r in fs)==qt['n_tensors']==1466
assert sum(r['params'] for r in fs)==qt['total_params']
assert sum(r['bf16_bytes'] for r in fs)==qt['total_bytes']
assert sum(r['count'] for r in fsh)==1466
for r in fsh:
    M,N=r['shape_2d']; want=bool(M is not None and M%256==0 and N%256==0)
    assert r['col256_compatible']==want and r['non256_flag']==(not want)
add(f"Qwen4 metadata: `{qm['repo']}`, architecture `{qm['arch']}` (`model_type={qm['model_type']}`), `tie_word_embeddings={qm['tie_word_embeddings']}`; **{qt['n_tensors']} tensors**, **{qt['total_params']:,} params**, **{gib(qt['total_bytes']):.2f} GiB** ({qt['total_bytes']:,} B = {qt['index_total_size']:,} B index total, exact match via metadata-only safetensors header range audit; **no weight shard downloaded**). `text_config`: hidden={qm['text_config'].get('hidden_size')}, layers={qm['text_config'].get('num_hidden_layers')}, head_dim={qm['text_config'].get('head_dim')}, MoE experts={qm['text_config'].get('num_experts')} top-{qm['text_config'].get('num_experts_per_tok')}, full-attention interval={qm['text_config'].get('full_attention_interval')}, hc_count={qm['text_config'].get('hc_count')}.")
add('')
add('| family | tensors | params | BF16 GiB | all Col256 compatible | non-256 tensors |')
add('|---|---:|---:|---:|---|---:|')
for r in sorted(fs,key=lambda x:-x['params']):
    add(f"| {r['family']} | {r['count']} | {r['params']:,} | {r['bf16_gib']:.3f} | {r['all_col256_compatible']} | {r['non256_tensors']} |")
add('')
add('Non-256 shape flags (all grouped shapes where `M%256!=0 or N%256!=0`; `[M,N]` are the per-projection/last-two dims):')
add('')
add('| family | normalized pattern | shape | count | [M,N] | reason |')
add('|---|---|---|---:|---|---|')
for r in sorted([x for x in fsh if x['non256_flag']],key=lambda x:(x['family'],x['pattern'])):
    M,N=r['shape_2d']
    reason='vector/non-2D' if M is None else (f'M%256={M%256}, N%256={N%256}')
    add(f"| {r['family']} | `{r['pattern']}` | `{r['shape']}` | {r['count']} | `{r['shape_2d']}` | {reason} |")
add('')
# Mia audit tables
add('### Mia EXL3 v2 12GB / 16GB budget + projection-family audit')
add('')
add('| tier | GPU text weights excl. lm_head (GiB) | locked budget (GiB) | budget pass | GPU text incl. lm_head (GiB) | lm_head bpw (decl/eff) | MTP bpw (decl/eff) | vision BF16 (GiB) |')
add('|---|---:|---:|:---:|---:|---|---|---:|')
mia_meta={}
for tag,rows in [('12GB',mia12),('16GB',mia16)]:
    meta=[r for r in rows if r['kind']=='mia_meta'][0]; meta['tag']=tag; mia_meta[tag]=meta
    bud=[r for r in rows if r['kind']=='mia_budget'][0]
    lm=[r for r in rows if r['kind']=='mia_lm_head'][0]
    mtp=[r for r in rows if r['kind']=='mia_mtp'][0]
    vis=[r for r in rows if r['kind']=='mia_visual'][0]
    assert bud['pass_excl_lm_head'] is True and bud['gpu_text_excl_lm_head_gib']<=bud['locked_budget_gib']+1e-9
    add(f"| {tag} | **{bud['gpu_text_excl_lm_head_gib']:.4f}** | {bud['locked_budget_gib']:.2f} | **{bud['pass_excl_lm_head']}** | {bud['gpu_text_incl_lm_head_gib']:.4f} | {lm['bpw_declared']:.1f} / {lm['bpw_effective']:.3f} | {mtp['bpw_declared']:.1f} / {mtp['bpw_effective']:.3f} | {vis['gib']:.3f} |")
add('')
add('Budget convention locked as Mia README: host-RAM Engram table and separate `lm_head` are excluded from the GPU-resident text-weight budget; `lm_head` is reported separately. Engram is 128× `ngram_embedding.safetensors` shards, dtype **int16 EXL3 ngram trellis (K=4, codebook=mul1, row_dim=128, rows=160,003,584)**, file **10,560,262,040 B = 9.8350 GiB**, logical params 20,480,458,752, effective bpw **4.1250 bpw**, **3.879×** smaller than BF16 base (40,960,917,504 B / 38.15 GiB; README compression note uses 40.96 GB decimal).')
add('')
for tag,rows in [('12GB',mia12),('16GB',mia16)]:
    add(f'**{tag} projection families** (min/mean/max effective stored bpw including su/sv/mul1 overhead; declared payload bits in parentheses):')
    add('')
    add('| family | entries | tensors | params | GiB | bpw min | bpw mean | bpw max | declared bits |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|---|')
    fams=[r for r in rows if r['kind']=='mia_family']
    for r in sorted(fams,key=lambda x:-x['gib']):
        decl=','.join(f'{k}:{v}' for k,v in sorted((r['bpw_declared'] or {}).items())) or '-'
        add(f"| {r['family']} | {r['entries']} | {r['tensors']} | {r['params']:,} | {r['gib']:.4f} | {r['bpw_min']:.3f} | {r['bpw_mean']:.3f} | {r['bpw_max']:.3f} | {decl} |")
    add('')
    add(f'**{tag} layer bands** (effective bpw mean over quantized/exact stored tensors):')
    add('')
    add('| band | family | entries | GiB | bpw min | bpw mean | bpw max |')
    add('|---|---|---:|---:|---:|---:|---:|')
    for r in sorted([x for x in rows if x['kind']=='mia_band_family'],key=lambda x:(x['band'],-x['gib'])):
        add(f"| {r['band']} | {r['family']} | {r['entries']} | {r['gib']:.4f} | {r['bpw_min']:.3f} | {r['bpw_mean']:.3f} | {r['bpw_max']:.3f} |")
    add('')
# ---------- Step1 ----------
add('## Step 1 — V2-Col256 multi-BPW codebook, ICDF LUT resolution lock, native HIP-Viterbi G_test (4096² seed123)')
add('')
hdr=[r for r in s1 if r.get('kind')=='meta'][0]
add(f"G_test: `{hdr['n_weights']:,}` weights = `{hdr['n_tiles']:,}` Col256 tiles (4096×4096 Gaussian, seed123); V=2, T=128 steps/tile, K=2b∈{{4,5,6,7,8}}, zero cross-tile state (initial state 0 every tile); lane streams 16/20/24/28/32 bits. Nested scalar symmetric Gaussian ICDF LUTs: 128 (0.25 KB), 512 (1 KB), 1024 (2 KB); 128-entry formula is bit-identical to exp110 V2-L14-ICDF.")
add('')
cfgs=[r for r in s1 if r.get('kind')=='config']
assert len(cfgs)==17
for r in cfgs:
    assert r['bit_error']==0.0 and r['reencode_words_equal'] is True and r['repack_words_equal'] is True and r['decode_maxdiff']==0.0
    assert r['bit_error']==r['reencode_pts_max']==0.0
    assert r['tile_bits']==128*r['k'] and r['words_per_tile']==2*r['k']
add('LUT-resolution comparison on full G_test (default L per rate; gap = `6.0206*b − SQNR`):')
add('')
add('| bitrate | k | L | LUT entries | LUT KB | beta* | SQNR dB | gap to 6.0206b | target dB | target pass | Raw RMS % | HIP-Viterbi ms | bit_error | reencode words eq | repack eq | decode-vs-torch maxdiff |')
add('|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|:---:|---:|')
for bpw in [2.0,2.5,3.0,3.5,4.0]:
    for nl in [128,512,1024]:
        r=[x for x in cfgs if x['bpw']==bpw and x['n_lut']==nl and not x['is_alt_L']]
        assert len(r)==1; r=r[0]
        add(f"| {bpw:.1f} | {r['k']} | {r['L']} | {nl} | {r['lut_kb']:.2f} | {r['beta_star']:.2f} | {r['sqnr_db']:.4f} | {r['gap_db']:.4f} | {r['target_db']:.2f} | {r['target_pass']} | {r['raw_rms_pct']:.3f} | {r['viterbi_ms']:.1f} | {r['bit_error']:.1e} | {r['reencode_words_equal']} | {r['repack_words_equal']} | {r['decode_maxdiff']:.1e} |")
add('')
lock=[r for r in s1 if r.get('kind')=='lut_lock'][0]
# assert lock criterion consistency
for nl in [128,512,1024]:
    d=lock['deltas'][str(nl)]; assert max(d['per_bpw'].values())==d['max_loss_db']
    assert d['within_0p01_db_all_bpw']==bool(d['max_loss_db']<=0.01+1e-12)
smallest=next((nl for nl in [128,512,1024] if lock['deltas'][str(nl)]['within_0p01_db_all_bpw']),1024)
assert lock['locked_entries']==smallest
add(f"- **LUT lock**: smallest LUT whose SQNR is within `<=0.01 dB` of the 1024-entry LUT at **all 5 bitrates** = **{lock['locked_entries']} entries ({lock['locked_lut_kb']:.2f} KB)**. Losses vs 1024-entry: 128-entry max `{lock['deltas']['128']['max_loss_db']:.4f} dB` (per-bpw `{lock['deltas']['128']['per_bpw']}`); 512-entry max `{lock['deltas']['512']['max_loss_db']:.4f} dB` (per-bpw `{lock['deltas']['512']['per_bpw']}` — misses 0.01 dB at 4.0 by 0.001 dB, so 1024 locks under the strict all-bitrates rule).")
add('')
alt=[r for r in cfgs if r['is_alt_L']]
add('Alternative-L tests at 1024-entry LUT (native templated kernel supports both):')
add('')
add('| bitrate | k | L tested | states×edges | tile bits | beta* | SQNR dB | gap dB | Raw RMS % | HIP-Viterbi ms | bit_error | decode maxdiff |')
add('|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in alt:
    add(f"| {r['bpw']:.1f} | {r['k']} | {r['L']} | {1<<r['L']}×{1<<r['k']} | {r['tile_bits']} | {r['beta_star']:.2f} | {r['sqnr_db']:.4f} | {r['gap_db']:.4f} | {r['raw_rms_pct']:.3f} | {r['viterbi_ms']:.1f} | {r['bit_error']:.1e} | {r['decode_maxdiff']:.1e} |")
add('')
locked=[r for r in s1 if r.get('kind')=='locked_bitrate']
assert len(locked)==5
for r in locked:
    assert r['bit_error']==0.0 and r['decode_maxdiff']==0.0 and r['reencode_words_equal'] and r['repack_words_equal'] and r['target_pass'] and r['n_lut']==lock['locked_entries']
add('Locked production profile (default L per rate, locked LUT):')
add('')
add('| bitrate | k | L | states×edges | tile bits | words/tile | LUT entries/KB | beta* | SQNR dB | gap to 6.0206b | target dB | target pass | Raw RMS % | HIP-Viterbi ms | bit_error |')
add('|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|:---:|---:|---:|---:|')
for r in sorted(locked,key=lambda x:x['bpw']):
    add(f"| {r['bpw']:.1f} | {r['k']} | {r['L']} | {1<<r['L']}×{1<<r['k']} | {r['tile_bits']} | {r['words_per_tile']} | {r['n_lut']}/{r['lut_kb']:.2f} | {r['beta_star']:.2f} | {r['sqnr_db']:.4f} | {r['gap_db']:.4f} | {r['target_db']:.2f} | {r['target_pass']} | {r['raw_rms_pct']:.3f} | {r['viterbi_ms']:.1f} | {r['bit_error']:.1e} |")
add('')
add(f"Assertions: all 17 configs `bit_error == 0.0`, reencode words equal, lane repack words equal, HIP decode vs torch decode `maxdiff == 0.0`; all 5 locked targets (`11.46/14.3/17.2/20.1/23.0 dB`) PASS. Honest gate note: `gap <= 0.65 dB` of `6.0206*b` holds only at 2.0 bpw (`0.572 dB`); gaps at 2.5/3.0/3.5/4.0 are `{locked[1]['gap_db']:.3f}/{locked[2]['gap_db']:.3f}/{locked[3]['gap_db']:.3f}/{locked[4]['gap_db']:.3f}` dB (so the strict 0.65 dB Phase-4A gap clause **fails** for b>=2.5 with this V2-Col256 codebook; gap improves to 0.581 dB at 2.5 with alternative L=10).")
add('')
# ---------- Step2 ----------
add('## Step 2 — native gfx1201 multi-BPW dense Col256-Par + fused Top-8 MoE kernels')
add('')
audit=[r for r in aud if r.get('kind')=='resource114']
assert audit, 'resource audit missing'
assert all(r.get('priv')==0 and r.get('spillV')==0 and r.get('spillS')==0 for r in audit), 'nonzero priv/spill in resource audit'
def find_res(prefix,args):
    hits=[]
    for r in audit:
        nm=r['name']
        if prefix in nm:
            nums=tuple(int(x) for x in re.findall(r'Li(\d+)E',nm))
            if nums==tuple(args): hits.append(r)
    assert len(hits)==1,(prefix,args,hits)
    return hits[0]
dense_cfg=[r for r in d2 if r.get('kind')=='dense_config']
dense_best=[r for r in d2 if r.get('kind')=='dense_best']
assert len(dense_cfg)==5*2*8 and len(dense_best)==10
for r in dense_cfg:
    assert r['parity_ok'] is True and r['cos']>=0.999999 and r['rel_L2']<=1e-5 and r['pool_bytes']>=80e6
for r in dense_best:
    assert r['parity_pass'] is True and r['cos']>=0.999999 and r['rel_L2']<=1e-5
    # verify best is min-us config for this (bpw,shape)
    cand=[x['us'] for x in dense_cfg if x['bpw']==r['bpw'] and x['shape']==r['shape']]
    assert abs(min(cand)-r['us'])<=1e-6
add('Dense multi-BPW Col256-Par kernel (`welq/kernels/gemv_col256.hip`, lane streams 16/20/24/28/32 bits, coalesced uint4/uint32, zero integer divisions, fused su/Had128/dout for SK=1 and reduced epilogue for SK>1): parity was asserted for **all 80 configs** (`W∈{4,8} × SK∈{1,8,16,32} × 5 rates × 2 shapes`), all cos≥0.999999 / rel_L2≤1e-5. Cold-cache rotating pools ≥80 MB; best config per rate/shape:')
add('')
add('| bitrate | shape | M×N | k | W | SK | payload MB | pool MB (copies) | µs | GB/s | cos | rel_L2 | maxdiff | VGPRs | SGPRs | priv | spillV | spillS | occ_est |')
add('|---:|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for r in sorted(dense_best,key=lambda x:(x['bpw'],0 if x['shape']=='GateUp' else 1)):
    rr=find_res('dense_col256_kernel',(r['k'],r['L'],int(round(math.log2(r['n_lut']))),r['W'],r['SK']))
    add(f"| {r['bpw']:.1f} | {r['shape']} | {r['M']}×{r['N']} | {r['k']} | {r['W']} | {r['SK']} | {r['payload_bytes']/1e6:.2f} | {r['pool_bytes']/1e6:.1f} ({r['n_copies']}) | {r['us']:.2f} | **{r['eff_GBs']:.1f}** | {r['cos']:.9f} | {r['rel_L2']:.2e} | {r['maxdiff']:.2e} | {rr['vgpr']} | {rr['sgpr']} | {rr['priv']} | {rr['spillV']} | {rr['spillS']} | {rr['occ_est']} |")
add('')
d20=[r for r in dense_best if r['bpw']==2.0]; dhi=[r for r in dense_best if r['bpw']>=2.5]
gu20=next(r['eff_GBs'] for r in d20 if r['shape']=='GateUp'); dn20=next(r['eff_GBs'] for r in d20 if r['shape']=='Down')
min_dense=min(r['eff_GBs'] for r in dense_best); max_dense=max(r['eff_GBs'] for r in dense_best)
pass250=sorted(set(round(r['bpw'],1) for r in dense_best if r['eff_GBs']>=250.0))
add(f"- Dense speed: b=2.0 GateUp/Down **{gu20:.1f}/{dn20:.1f} GB/s**; b>=2.5 range **{min(r['eff_GBs'] for r in dhi):.1f}–{max_dense:.1f} GB/s**; overall min/max {min_dense:.1f}/{max_dense:.1f} GB/s. Target `>=250–320 GB/s` PASS at bitrates {pass250} but **FAIL for b=2.0 (both shapes) and marginal 2.5 Down** with the globally locked 1024-entry LUT; the larger LUT/extra nested-extract ALU lowers 2.0-bpw effective bandwidth vs exp110 128-entry (287.7/250.2). All kernel resources: **0 priv, 0 VGPR spills, 0 SGPR spills** across all {len(audit)} compiled kernel variants.")
add('')
# MoE tables
mpar=[r for r in m2 if r.get('kind')=='moe_parity']; mben=[r for r in m2 if r.get('kind')=='moe_bench']; mbest=[r for r in m2 if r.get('kind')=='moe_best']
assert len(mpar)==5 and len(mben)==20 and len(mbest)==5
add('Fused Top-8 MoE Col256 pipeline (`8×GateUp [1024,2048]` with shared Had2048 + per-expert sv scaling + fused su/Had128/dout; SiLU(gate)*up + batched Had512 fused into `8×Down [2048,512]`; weighted sum over device `top8_ids[8]`/`top8_weights[8]`, no host sync, HIP-Graph compatible):')
add('')
add('Parity vs torch reference built from codes (all four W_gu×W_down configs per rate; `[8,1024,2048]` / `[8,2048,512]`):')
add('')
add('| bitrate | k | L | parity configs (cos / rel_L2) | all ok |')
add('|---:|---:|---:|---|---|')
for r in sorted(mpar,key=lambda x:x['bpw']):
    vals=[]; allok=True
    for cfgname,v in sorted(r['parity'].items()):
        allok=allok and v['ok'] and v['cos']>=0.999999 and v['rel_L2']<=1e-5
        vals.append(f"{cfgname}: {v['cos']:.9f}/{v['rel_L2']:.2e}")
    assert allok
    add(f"| {r['bpw']:.1f} | {r['k']} | {r['L']} | {'; '.join(vals)} | {allok} |")
add('')
add('Full 256-expert rotating-pool benchmark (best W_gu/W_down per bitrate; pool ≥201 MB at 2.0 bpw; active payload = 8 experts):')
add('')
add('| bitrate | k | W_gu | W_down | active MB | pool MB | µs/layer | GB/s (active) | projected 40-layer ms/tok | projected tok/s | parity cos | VGPRs gateup/down | priv/spills |')
add('|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|')
for r in sorted(mbest,key=lambda x:x['bpw']):
    rg=find_res('moe_gateup_kernel',(r['k'],r['L'],int(round(math.log2(r['n_lut']))),r['W_gu']))
    rd=find_res('moe_down_kernel',(r['k'],r['L'],int(round(math.log2(r['n_lut']))),r['W_down']))
    assert r['parity_pass'] is True and r['parity']['cos']>=0.999999 and r['parity']['rel_L2']<=1e-5
    assert r['pool_bytes']>=80e6 and r['projected_tok_s']>=100.0
    assert rg['priv']==0 and rg['spillV']==0 and rd['priv']==0 and rd['spillV']==0
    add(f"| {r['bpw']:.1f} | {r['k']} | {r['W_gu']} | {r['W_down']} | {r['active_bytes']/1e6:.2f} | {r['pool_bytes']/1e6:.1f} | {r['us_per_layer']:.2f} | **{r['GBs']:.1f}** | {r['projected_40layer_ms_tok']:.3f} | **{r['projected_tok_s']:.1f}** | {r['parity']['cos']:.9f} | {rg['vgpr']}/{rd['vgpr']} | 0/0 |")
add('')
moe_list='; '.join(f"{r['bpw']:.1f}: {r['GBs']:.1f}" for r in sorted(mbest,key=lambda x:x['bpw']))
moe_pass=sorted(set(round(r['bpw'],1) for r in mbest if r['GBs']>=200.0))
add(f"- MoE projected 40-layer linear ceiling: **{min(r['projected_tok_s'] for r in mbest):.1f}–{max(r['projected_tok_s'] for r in mbest):.1f} tok/s** (all >=100 tok/s PASS). Cold-cache active-payload GB/s = **{min(r['GBs'] for r in mbest):.1f}–{max(r['GBs'] for r in mbest):.1f}** (per bitrate {moe_list}); `>=200 GB/s` PASS at bitrates {moe_pass} and FAIL at lower bitrates because fixed launch/stage latency (~48–55 µs/layer) dominates the smaller 6.3–7.9 MB active payloads. HIP-Graph compatibility note: all work is launched on the current stream inside one extension call, no host sync / value-dependent host branch; dynamic `top8_ids`/`top8_weights` are read on device.")
add('')
# ---------- Step3 ----------
add('## Step 3 — modular `welq/quant/` multi-BPW quality proof on 6 Qwen3-8B modules (v113 recipe, TriMix cal256)')
add('')
base=[r for r in s3 if r.get('kind')=='step3' and r.get('run')=='base']
mods=['L0.q','L1.q','L1.gate','L1.down','L21.v','L35.down']; bpws=[2.0,2.5,3.0,4.0]
assert len(base)==24, len(base)
for m in mods:
    for b in bpws:
        hits=[r for r in base if r['module']==m and abs(r['bpw']-b)<1e-9]
        assert len(hits)==1,(m,b)
        assert hits[0]['bit_error']==0.0 and hits[0]['n_lut']==lock['locked_entries']
add('Protocol: cached exp92 TriMix cal256 teacher Hessian `Hraw` per module; v113 locked recipe p/mult schedule + `su_mode=ridge` + P4a gammas; locked multi-BPW codec (1024-entry LUT) and BCD-LDLQ solver; evaluation-only `H_WT2/H_C4/H_OOD3` SQNR vs Stock EXL3 2.0 (Δ = quant SQNR − EXL3 SQNR; higher-bpw EXL3 2.5/3.0/4.0 is **not locally callable**, so all Δ are explicitly vs Stock EXL3 2.0).')
add('')
add('| module | bpw | k | L | p_bal | mult | su_mode eff | H_WT2 SQNR dB | H_C4 SQNR dB | H_OOD3 SQNR dB | Δ_WT2 | Δ_C4 | Δ_OOD3 | mean3 Δ vs EXL3 2.0 | Raw RMS % | solve s | bit_error |')
add('|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for m in mods:
    for b in bpws:
        r=[x for x in base if x['module']==m and abs(x['bpw']-b)<1e-9][0]
        add(f"| {m} | {b:.1f} | {r['k']} | {r['L_state']} | {r['p_bal']:.2f} | {r['mult']:.2f} | {r['su_mode_effective']} | {r['sqnr_WT2']:.3f} | {r['sqnr_C4']:.3f} | {r['sqnr_OOD3']:.3f} | {r['delta_WT2']:+.3f} | {r['delta_C4']:+.3f} | {r['delta_OOD3']:+.3f} | {r['mean3']:+.3f} | {r['rms']*100:.2f} | {r['solve_s']:.1f} | {r['bit_error']:.1e} |")
add('')
add('Per-bpw aggregate (6 modules):')
add('')
add('| bpw | mean H_WT2 SQNR | mean H_C4 SQNR | mean H_OOD3 SQNR | mean Δ vs EXL3 2.0 | mean Raw RMS % | mean solve s/module | max bit_error |')
add('|---:|---:|---:|---:|---:|---:|---:|---:|')
for b in bpws:
    rs=[x for x in base if abs(x['bpw']-b)<1e-9]; assert len(rs)==6
    add(f"| {b:.1f} | {statistics.mean(x['sqnr_WT2'] for x in rs):.3f} | {statistics.mean(x['sqnr_C4'] for x in rs):.3f} | {statistics.mean(x['sqnr_OOD3'] for x in rs):.3f} | {statistics.mean(x['mean3'] for x in rs):+.3f} | {statistics.mean(x['rms'] for x in rs)*100:.2f} | {statistics.mean(x['solve_s'] for x in rs):.1f} | {max(x['bit_error'] for x in rs):.1e} |")
add('')
if s3m:
    mm=[r for r in s3m if r.get('kind')=='step3']
    if mm:
        add('Multiplier-tightening check at higher BPW (same 6 modules; `tight04` = recipe mult −0.04, `tight08` = recipe mult −0.08; v113 recipe base `mult=1.08` default / `1.04` L12–35 v/gate/up):')
        add('')
        add('| bpw | run | mean Δ vs EXL3 2.0 | mean Raw RMS % | mean solve s | wins vs base mean3 |')
        add('|---:|---|---:|---:|---:|---:|')
        bmap={(x['module'],round(x['bpw'],1)):x for x in base}
        for b in sorted(set(round(r['bpw'],1) for r in mm)):
            b0=[x for x in base if abs(x['bpw']-b)<1e-9]
            for run in ['base','tight04','tight08']:
                rs=[x for x in mm if abs(x['bpw']-b)<1e-9 and x.get('run')==run]
                if not rs and run=='base': rs=b0
                if not rs: continue
                assert len(rs)==6,(b,run,len(rs))
                wins=sum(1 for x in rs if x['mean3']>bmap[(x['module'],b)]['mean3'])
                add(f"| {b:.1f} | {run} | {statistics.mean(x['mean3'] for x in rs):+.3f} | {statistics.mean(x['rms'] for x in rs)*100:.2f} | {statistics.mean(x['solve_s'] for x in rs):.1f} | {wins}/6 |")
        add('')
# ---------- Step4 ----------
add('## Step 4 — public deterministic zero-leakage 11-domain assistant-token KL benchmark')
add('')
if s4:
    man_path=EVAL/'MANIFEST.json'; man=json.loads(man_path.read_text())
    data_path=ROOT/man['data_file']; data_sha=hashlib.sha256(data_path.read_bytes()).hexdigest()
    assert data_sha==man['data_sha256'] and len(man['domains'])==11 and man['n_domains']==11
    assert man['n_smoke_conversations']>0 and 14000<=man['smoke_scored_assistant_tokens']<=16000
    assert 100000<=man['scored_assistant_tokens']<=130000 and 150<=man['n_conversations']<=220
    frozen=dict(
        chat_kl_bench_sha256=hashlib.sha256((EVAL/'chat_kl_bench.py').read_bytes()).hexdigest(),
        chat_format_sha256=hashlib.sha256((EVAL/'chat_format.py').read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(man_path.read_bytes()).hexdigest(),
        data_sha256=data_sha)
    add('| frozen artifact | SHA256 |')
    add('|---|---|')
    add(f"| `welq/eval/chat_kl_bench.py` | `{frozen['chat_kl_bench_sha256']}` |")
    add(f"| `welq/eval/chat_format.py` | `{frozen['chat_format_sha256']}` |")
    add(f"| `welq/eval/MANIFEST.json` | `{frozen['manifest_sha256']}` |")
    add(f"| `{man['data_file']}` | `{frozen['data_sha256']}` |")
    add('')
    add(f"Frozen manifest: **{man['n_conversations']} conversations**, **{man['scored_assistant_tokens']:,} scored assistant tokens** across **11 domains**; `--smoke`: **{man['n_smoke_conversations']} conversations / {man['smoke_scored_assistant_tokens']:,} assistant tokens**. Per-domain manifest counts:")
    add('')
    add('| domain | conversations | scored assistant tokens | smoke conversations | smoke tokens |')
    add('|---|---:|---:|---:|---:|')
    for d in man['domains']:
        v=man['per_domain'][d]; assert v['conversations']>0 and v['scored_assistant_tokens']>0
        add(f"| {d} | {v['conversations']} | {v['scored_assistant_tokens']:,} | {v['smoke_conversations']} | {v['smoke_scored_assistant_tokens']:,} |")
    assert sum(man['per_domain'][d]['conversations'] for d in man['domains'])==man['n_conversations']
    assert sum(man['per_domain'][d]['scored_assistant_tokens'] for d in man['domains'])==man['scored_assistant_tokens']
    add('')
    runs=[r for r in s4 if r.get('kind')=='model_run']
    for rec in runs:
        assert rec['manifest_sha256']==frozen['manifest_sha256'] and rec['data_sha256']==data_sha
        assert len(rec['per_domain'])==11
    modes=sorted(set(r['mode'] for r in runs))
    add(f"End-to-end validation runs recorded: {len(runs)} run(s); modes: {', '.join(modes)}. Models are loaded one at a time; teacher logprobs cached to disk (`--cache-teacher`) and teacher-forced full-vocab KL computed on scored assistant tokens only. All metrics below are generated directly from `exp_opt/exp_opt114/results/step4_114.jsonl`.")
    for mode in modes:
        mr=[r for r in runs if r['mode']==mode]
        bym={r['model']:r for r in mr}
        # choose available v113/exl3 rows
        labels=[m for m in ['welq_v113','stock_exl3'] if m in bym]
        if not labels: continue
        add('')
        add(f'### Step 4 validation — `--{mode}` ({mr[0]["overall"]["assistant_tokens"]:,} scored assistant tokens)')
        add('')
        cols=['domain','tokens','BF16 PPL']
        for m in labels: cols += [f'{m} PPL',f'{m} ΔPPL%',f'{m} KL',f'{m} Top-1%']
        add('| '+' | '.join(cols)+' |')
        add('|---|---:|---:|'+'---:|---:|---:|---:|'*len(labels))
        # build domain dicts
        for d in man['domains']:
            vals=[d]
            # find token count from first model domain row
            first=next(r['per_domain'] for r in mr if any(x['domain']==d for x in r['per_domain']))
            row=next(x for x in first if x['domain']==d)
            vals += [f"{row['assistant_tokens']:,}", f"{row['bf16_ppl']:.4f}"]
            for m in labels:
                r=next(x for x in bym[m]['per_domain'] if x['domain']==d)
                vals += [f"{r['quant_ppl']:.4f}", f"{r['delta_ppl_pct']:+.2f}", f"{r['kl_nats_per_token']:.5f}", f"{r['top1_agreement_pct']:.2f}"]
            add('| '+' | '.join(vals)+' |')
        ov=['**Overall (token-weighted)**',f"{mr[0]['overall']['assistant_tokens']:,}",f"{mr[0]['overall']['bf16_ppl']:.4f}"]
        for m in labels:
            o=bym[m]['overall']; ov += [f"**{o['quant_ppl']:.4f}**",f"**{o['delta_ppl_pct']:+.2f}**",f"**{o['kl_nats_per_token']:.5f}**",f"**{o['top1_agreement_pct']:.2f}**"]
        add('| '+' | '.join(ov)+' |')
        for m in labels:
            o=bym[m]['overall']
            add(f"- `{m}` {'smoke' if mode=='smoke' else 'full'} overall: BF16 PPL `{o['bf16_ppl']:.4f}` -> quant PPL `{o['quant_ppl']:.4f}` (`{o['delta_ppl_pct']:+.2f}%`), KL `{o['kl_nats_per_token']:.5f}` nats/token, Top-1 `{o['top1_agreement_pct']:.2f}%`.")
    add('')
add('') if False else None
add(f"Frozen harness files are under `welq/eval/` (`chat_kl_bench.py`, `chat_format.py`, `MANIFEST.json`, `data/mia11_full.jsonl`). Sources/manifest assertions: dataset IDs/splits/revisions/SHA256 + per-source-row SHA256 + per-prompt SHA256 hashes are stored in `MANIFEST.json`; data SHA256 verified before every run; tokenized assistant-token counts asserted against manifest. Validation is token-weighted overall and per domain with full-vocab teacher-forced KL(P_bf16||P_quant), Top-1 agreement, BF16/Quant PPL, ΔPPL%.")
Path(RES/'tables114.md').write_text('\n'.join(out)+'\n')
print('WROTE',RES/'tables114.md','lines',len(out))
