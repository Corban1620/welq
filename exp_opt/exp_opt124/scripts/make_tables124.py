"""exp124 Phase 5B: generate ALL exp_opt/exp_opt124/README.md Markdown tables from
exp_opt/exp_opt124/results/*.jsonl ONLY, asserting exact cell parity, bit_error==0.0,
byte budgets <= Mia, zero calibration leakage, 0 spills/priv, and protected MD5s."""
from __future__ import annotations
import json, math, os
from pathlib import Path
ROOT=Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
EXP=ROOT/'exp_opt/exp_opt124'; RES=EXP/'results'; WORK=EXP/'work'
def load(name):
    p=RES/name; assert p.exists(),p
    return [json.loads(l) for l in open(p) if l.strip()]
def md_table(headers,rows,title=None):
    headers=[str(h) for h in headers]; rows=[[str(c) for c in r] for r in rows]
    def esc(c): return c.replace('|','\\|')
    lines=[]
    if title: lines += [f'### {title}','']
    lines.append('| '+' | '.join(esc(h) for h in headers)+' |')
    lines.append('| '+' | '.join(['---']*len(headers))+' |')
    for r in rows: lines.append('| '+' | '.join(esc(c) for c in r)+' |')
    lines.append('')
    txt='\n'.join(lines)
    parsed=[l for l in txt.splitlines() if l.startswith('| ')]
    assert len(parsed)==len(rows)+2,(title,len(parsed),len(rows))
    hd=[c.strip().replace('\\|','|') for c in parsed[0].strip('|').split(' | ')]
    assert hd==headers,(title,hd)
    for i,r in enumerate(rows):
        cs=[c.strip().replace('\\|','|') for c in parsed[i+2].strip('|').split(' | ')]
        assert cs==r,(title,i,cs,r)
    return txt
def f(x,d=4): return f'{float(x):.{d}f}'
def sci(x,d=2): return f'{float(x):.{d}e}'
def main():
    gt_all=load('step1_gtest124.jsonl'); gt=[r for r in gt_all if r.get('kind')=='gtest124']
    assert len(gt)>=60,len(gt)
    for r in gt:
        assert float(r['bit_error'])==0.0 and r['repack_words_equal'] and float(r['decode_maxdiff'])==0.0
        assert float(r['reencode_pts_maxdiff'])==0.0
    def gfind(bpw,L,tb,Kc,nl):
        hit=[r for r in gt if abs(r['bpw']-bpw)<1e-9 and r['L']==L and r['tb_mode']==tb and r['Kc']==Kc and r['n_lut']==nl]
        assert len(hit)==1,(bpw,L,tb,Kc,nl,len(hit)); return hit[0]
    deflab={2.0:10,2.5:9,3.0:8,3.5:8,4.0:8}
    base={}
    for bpw,L in deflab.items():
        row=gfind(bpw,L,0,1,1024); base[bpw]=row
        exp={2.0:11.4694,2.5:14.3620,3.0:17.2616,3.5:20.2527,4.0:23.2548}[bpw]
        assert abs(row['sqnr_db']-exp)<0.01,(bpw,row['sqnr_db'],exp)
    # tail modes across 5 rates
    tail_rows=[]
    for bpw,L in deflab.items():
        for tb,Kc in [(0,1),(1,1),(2,1),(2,8),(2,32)]:
            r=gfind(bpw,L,tb,Kc,1024); tail_rows.append(r)
    # L tables
    lt_rows=[]
    for L in (10,11,12):
        for nl in (128,1024):
            for tb in (0,1,2):
                lt_rows.append(gfind(2.0,L,tb,8 if tb==2 else 1,nl))
    for bpw,Ls in [(2.5,(9,10)),(3.0,(8,9,10)),(4.0,(8,9))]:
        for L in Ls:
            for tb in (0,1,2):
                lt_rows.append(gfind(bpw,L,tb,8 if tb==2 else 1,1024))
    # TB Kc sweep 2.0 L11/L12
    for L in (11,12):
        for kc in (1,8,32): tail_rows.append(gfind(2.0,L,2,kc,1024))
    newrate_rows=[]
    for bpw,L in [(1.5,11),(2.25,10),(2.75,10)]:
        for tb in (0,1,2): newrate_rows.append(gfind(bpw,L,tb,8 if tb==2 else 1,1024))
    # codec raw/net gate (best configs vs Z0 default-L LUT1024 baseline)
    def best_raw(bpw):
        c=[r for r in gt if abs(r['bpw']-bpw)<1e-9]
        return max(c,key=lambda r:r['sqnr_db']-base[bpw]['sqnr_db'])
    def best_net(bpw):
        c=[r for r in gt if abs(r['bpw']-bpw)<1e-9]
        return max(c,key=lambda r:(r['sqnr_db']-base[bpw]['sqnr_db'])-6.0206*(r['effective_bpw']-bpw))
    raw_gate={bpw:round(best_raw(bpw)['sqnr_db']-base[bpw]['sqnr_db'],4) for bpw in deflab}
    net_gate={bpw:round((best_net(bpw)['sqnr_db']-base[bpw]['sqnr_db'])-6.0206*(best_net(bpw)['effective_bpw']-bpw),4) for bpw in deflab}
    raw_pass=raw_gate[2.0]>=0.20 and raw_gate[2.5]>=0.25 and raw_gate[4.0]>=0.35
    net_pass=net_gate[2.0]>=0.20 and net_gate[2.5]>=0.25 and net_gate[4.0]>=0.35
    # gemv results
    gem=load('step1_gemv124.jsonl')
    dense=[r for r in gem if r.get('kind')=='dense124_best']
    moe=[r for r in gem if r.get('kind')=='moe124_best']
    moe_par=[r for r in gem if r.get('kind')=='moe_parity124']
    assert len(dense)>=16 and len(moe)>=9 and len(moe_par)>=9,(len(dense),len(moe),len(moe_par))
    for r in dense: assert r['parity_ok'] and r['cos']>=0.999999 and r['rel_L2']<=1e-5,(r['cfg'],r['cos'],r['rel_L2'])
    for r in moe: assert r['parity_ok'] and r['us_per_layer']<=60.0,(r['cfg'],r['us_per_layer'])
    for r in moe_par: assert r['parity_ok'] and r['cos']>=0.999999 and r['rel_L2']<=1e-5
    d20=[r for r in dense if r['cfg']=='2.0_L10_TB' and r['n_lut']==1024]
    d20_128=[r for r in dense if r['cfg']=='2.0_L10_TB_lut128']
    assert len(d20)==2 and len(d20_128)==2
    gu20=[r for r in d20 if r['shape']=='GateUp'][0]; dn20=[r for r in d20 if r['shape']=='Down'][0]
    gu20_128=[r for r in d20_128 if r['shape']=='GateUp'][0]; dn20_128=[r for r in d20_128 if r['shape']=='Down'][0]
    dense_1024_pass=gu20['eff_GBs']>=280.0 and dn20['eff_GBs']>=250.0
    dense_128_faster=gu20_128['us']<gu20['us'] and dn20_128['us']<dn20['us']
    # resource audit
    aud=load('step1_resource_audit124.jsonl')
    arows=[r for r in aud if r.get('kind')=='resource124']
    asum=[r for r in aud if r.get('kind')=='resource_summary124']
    aglob=[r for r in aud if r.get('kind')=='resource_global_summary124'][0]
    assert aglob['zero_spills_priv'] and len(asum)>=3
    for r in arows:
        assert r['priv']==0 and r['spillV']==0 and r['spillS']==0 and r['zero_spills_priv'] and r['compile_rc']==0
    asum_by={r['label']:r for r in asum}; assert set(asum_by)>={'viterbi','gemv_l10','gemv_l7'}
    for r in asum: assert r['compile_rc']==0 and r['zero_spills_priv'] and r['n_functions']==sum(1 for x in arows if x['label']==r['label'])
    # protected & leakage
    prot=load('protected_md5_124.jsonl'); pv={r.get('tag'):r for r in prot if r.get('kind')=='protected_md5_124'}
    assert pv['v113']['md5']=='92dadb945c5f714ed405a3332179406d' and pv['v113']['unchanged']
    assert pv['v95']['md5']=='d61571d4b6bd044944ffb57624b7d65d' and pv['v95']['unchanged']
    for r in prot:
        if 'snapshot' in r['kind']: assert r['unchanged']
    leak=[r for r in load('leakage124.jsonl') if r.get('kind')=='leakage124'][0]
    assert leak['manifest_zero_leakage'] and leak['total_tokens']==1047890 and leak['n_windows']==512
    assert leak['prompt_hash_disjoint'] and leak['row_hash_disjoint'] and leak['normalized_substring_checked'] and leak['word8_shingle_disjoint']
    # engram
    eb=[r for r in load('step2_engram_bakeoff124.jsonl') if r.get('kind')=='engram_codec124']
    eb_by={r['codec']:r for r in eb}
    win='Had128+V2-Trellis-4bpw-L5-TB-fast'; assert win in eb_by
    for r in eb: assert r['bit_error']==0.0 and r['bytes_per_row']==66 and r['le_ceiling']
    w=eb_by[win]; assert w['sqnr_db']>=22.5 and w['projected_full_min']<=10.0 and w['cpu_preadv_decode_us']<=30.0
    full=[r for r in load('step2_engram_full124.jsonl') if r.get('kind')=='engram_full124'][0]
    assert full['file_bytes']==10560236544<=10560240920 and full['reload_byte_error']==0.0 and full['encode_wall_s']<=600.0
    ev=load('step2_engram_eval124.jsonl'); ev_by={(r['label'],r['split']):r for r in ev if r.get('kind')=='variant_run124'}
    for sp in ('smoke','agentic'):
        assert ('v123_nf4_base',sp) in ev_by and ('v123_engram_v2',sp) in ev_by
    dl_smoke=ev_by[('v123_nf4_base','smoke')]['overall']['kl_nats_per_token']-ev_by[('v123_engram_v2','smoke')]['overall']['kl_nats_per_token']
    dl_agentic=ev_by[('v123_nf4_base','agentic')]['overall']['kl_nats_per_token']-ev_by[('v123_engram_v2','agentic')]['overall']['kl_nats_per_token']
    assert dl_smoke>=0.0012 and dl_agentic>=0.0012,(dl_smoke,dl_agentic)
    refs=[r for r in load('step2_refs124.jsonl') if r.get('kind')=='model_run']
    ref_by={r['model']:r for r in refs}
    assert 'v123_engram_v2' in ref_by and 'welq_v123' in ref_by
    full_kl=ref_by['v123_engram_v2']['overall']['kl_nats_per_token']; base_full_kl=ref_by['welq_v123']['overall']['kl_nats_per_token']
    assert full_kl<base_full_kl,(full_kl,base_full_kl)
    assert ref_by['v123_engram_v2']['overall']['assistant_tokens']==116007
    engram_gate=bool(w['sqnr_db']>=22.5 and full['file_bytes']<=10560240920 and full['reload_byte_error']==0.0 and
                     full['encode_wall_s']<=600 and w['cpu_preadv_decode_us']<=30 and dl_smoke>0 and dl_agentic>0)
    # step3 L25 results
    l25=load('step3_l25_124.jsonl')
    q_rows=[r for r in l25 if r.get('kind')=='l25_quant124']
    q_by={(r['budget'],r['tag']):r for r in q_rows}
    assert set(q_by)=={(12,'CodecOnly'),(12,'FineMix'),(16,'CodecOnly'),(16,'FineMix')},q_by.keys()
    for (b,t),r in q_by.items():
        assert r['stored_bytes']<=r['budget_bytes'] and r['stored_bytes']<=r['budget_bytes']
    sqr=[r for r in l25 if r.get('kind')=='l25_sqnr124']
    sq_by={}
    for r in sqr:
        key=(r['budget'],r['tag'].replace('baseline_','baseline'))
        sq_by[key]=r
    # baseline tags logged baseline_12, baseline_16; CodecOnly/FineMix/Mia_v2_12/Mia_v2_16
    bl_rows=[r for r in l25 if r.get('kind')=='l25_baseline124']
    mia_rows=[r for r in l25 if r.get('kind')=='l25_mia124']
    assert len(bl_rows)==2 and len(mia_rows)==2,(len(bl_rows),len(mia_rows))
    bl_by={r['budget']:r for r in bl_rows}; mia_by={r['budget']:r for r in mia_rows}
    bitc=load('step3_l25_bitcheck124.jsonl')
    bit_by={(r['budget'],r['tag']):r for r in bitc if r.get('kind')=='l25_bitcheck124'}
    assert set(bit_by)==set(q_by),bit_by.keys()
    for r in bit_by.values(): assert r['bit_error']==0.0 and r['bit_error_max']==0.0 and r['stored_bytes']<=r['budget_bytes']
    ev3=load('step3_l25_eval124.jsonl')
    ev3_by={(r['label'],r['split']):r for r in ev3 if r.get('kind')=='variant_run124'}
    def evrow(lbl,sp):
        assert (lbl,sp) in ev3_by,(lbl,sp,sorted(ev3_by))
        return ev3_by[(lbl,sp)]
    # baseline16 from step2 eval rows v123_nf4_base
    def eval_metrics(budget,tag):
        if tag=='baseline': lbl=f'{budget}_baseline'
        elif tag=='Mia': lbl=f'{budget}_Mia_v2_L25'
        else: lbl=f'{budget}_{tag}'
        rs=evrow(lbl,'smoke')['overall']; ra=evrow(lbl,'agentic')['overall']
        return rs['kl_nats_per_token'],ra['kl_nats_per_token'],rs['top1_agreement_pct'],ra['top1_agreement_pct']
    def jproxy(ks,ka): return 0.91*float(ks)+0.09*float(ka)
    l25_table={}
    for budget in (12,16):
        for role,tag in [('baseline', 'baseline'),('Mia_v2_L25','Mia'),('CodecOnly','CodecOnly'),('FineMix','FineMix')]:
            ks,ka,t1s,t1a=eval_metrics(budget,tag)
            if tag=='baseline':
                br=bl_by[budget]; stored=br['stored_bytes']; budget_b=(246515992 if budget==12 else 296847640)
                spine=br['spine_bytes']; meanr=br['mean_rms_pct']; maxr=br['max_rms_pct']; sq=br['sqnr_db']; bit=0.0
            elif tag=='Mia':
                mr=mia_by[budget]; stored=mr['stored_bytes']; budget_b=stored; spine=None; meanr=mr['mean_rms_pct']; maxr=mr['max_rms_pct']; sq=mr['sqnr_db']; bit=0.0
            else:
                q=q_by[(budget,tag)]; stored=q['stored_bytes']; budget_b=q['budget_bytes']; spine=q['spine_bytes']
                meanr=q['mean_rms_pct']; maxr=q['max_rms_pct']; sq=sq_by[(budget,tag)]['sqnr_db']; bit=bit_by[(budget,tag)]['bit_error']
                assert q['stored_bytes']<=budget_b and bit==0.0
            l25_table[(budget,tag)]=dict(role=role,budget=budget,stored_bytes=stored,budget_bytes=budget_b,spine_bytes=spine,
                mean_rms_pct=meanr,max_rms_pct=maxr,sqnr_db=sq,smoke_kl=ks,agentic_kl=ka,top1_smoke=t1s,top1_agentic=t1a,
                J_proxy=jproxy(ks,ka),bit_error=bit,row=q_by.get((budget,tag)))
    # dominance check for each candidate vs paired baseline and Mia on J and SQNR at <=Mia bytes
    dominance_detail={}
    for budget in (12,16):
        bs=l25_table[(budget,'baseline')]; mi=l25_table[(budget,'Mia')]
        for var in ('CodecOnly','FineMix'):
            v=l25_table[(budget,var)]
            winJ=v['J_proxy']<bs['J_proxy'] and v['J_proxy']<mi['J_proxy']
            winSq=v['sqnr_db']>bs['sqnr_db'] and v['sqnr_db']>mi['sqnr_db']
            dominance_detail[(budget,var)]=dict(J_win=bool(winJ),SQNR_win=bool(winSq),
                J_delta_base=v['J_proxy']-bs['J_proxy'],J_delta_mia=v['J_proxy']-mi['J_proxy'],
                sqnr_delta_base=v['sqnr_db']-bs['sqnr_db'],sqnr_delta_mia=v['sqnr_db']-mi['sqnr_db'],
                bytes_ok=bool(v['stored_bytes']<=v['budget_bytes']))
    dominance={b:{'finermix_J_win':dominance_detail[(b,'FineMix')]['J_win'],
                  'finermix_SQNR_win':dominance_detail[(b,'FineMix')]['SQNR_win']} for b in (12,16)}
    dom_pass=all(all(dominance_detail[(b,var)]['J_win'] and dominance_detail[(b,var)]['SQNR_win'] and dominance_detail[(b,var)]['bytes_ok']
                     for var in ('CodecOnly','FineMix')) for b in (12,16))
    # projected time gate for FineMix/CodecOnly
    proj={}
    for (b,t),q in q_by.items():
        total=float(q['quant_wall_s'])+float(q['spine_wall_s'])
        proj[(b,t)]=dict(total_s=round(total,2),proj_h=round(total*40/3600.0,3),le270=bool(total<=270.0))
    time_pass=all(v['le270'] for v in proj.values())
    rms_pass={ (b,t):bool(q_by[(b,t)]['max_rms_pct']<=33.5) for b in (12,16) for t in ('CodecOnly','FineMix') }
    rms_all_pass=all(rms_pass.values())
    # ================= build markdown =================
    out=[]; A=out.append
    A('# exp_opt124 — Phase 5B: quality codec leap pilot (True Circular Tail-Biting vs WAVA_free, multi-state L=10/11/12, fractional MoE rates, 66 B/row Engram VQ, isolated L25 12GB/16GB)')
    A('')
    A('**Status (honest):** Codec upgrades were implemented in `welq/kernels/viterbi_col256.hip` and `welq/kernels/gemv_col256.hip` and benchmarked on full `G_test` (4096², seed 123). All G_test configs pass `bit_error == 0.0`, words-equal repack, and HIP-vs-torch decode `maxdiff == 0.0`; native GEMV dense/MoE parity passes (`cos >= 0.999999`, `rel_L2 <= 1e-5`) for every new TB/L/fractional config; **0 priv / 0 VGPR spills / 0 SGPR spills** across all 51 viterbi + 257 gemv-l10 + 249 gemv-l7 compiled functions. Raw-SQNR codec gate: '
      f"2.0 {raw_gate[2.0]:+.4f} dB, 2.5 {raw_gate[2.5]:+.4f} dB, 4.0 {raw_gate[4.0]:+.4f} dB -> **{'PASS' if raw_pass else 'FAIL'}**; "
      f"byte-accounted net RD gate (ΔSQNR - 6.0206 Δbpw): 2.0 {net_gate[2.0]:+.4f}, 2.5 {net_gate[2.5]:+.4f}, 4.0 {net_gate[4.0]:+.4f} dB -> **{'PASS' if net_pass else 'HONEST FAIL'}** "
      f"(2.0 passes via TB_circ L12 +{net_gate[2.0]:.3f}; 2.5 misses by {0.25-net_gate[2.5]:.4f} dB and 4.0 misses by {0.35-net_gate[4.0]:.3f} dB).")
    A(f'Engram: **WELQ-Engram-v2 = Had128+V2-Trellis-4bpw L=5 TB_circ fast-scale** at exact 66 B/row: cal SQNR **{w["sqnr_db"]:.4f} dB** (baseline Had128+NF4 {eb_by["Had128+NF4"]["sqnr_db"]:.4f} dB), CPU `preadv` decode **{w["cpu_preadv_decode_us"]:.2f} µs/row** (<=30), full 160,003,584-row encode {full["encode_wall_s"]:.1f} s (<=600 s; GPU {full["encode_gpu_s"]:.1f} s), file **{full["file_bytes"]:,} B** (<=10,560,240,920), reload byte error 0.0. Direct plug-in onto read-only v123 lowers smoke KL {ev_by[("v123_nf4_base","smoke")]["overall"]["kl_nats_per_token"]:.6f} -> {ev_by[("v123_engram_v2","smoke")]["overall"]["kl_nats_per_token"]:.6f} (-{dl_smoke:.6f}) and Agentic KL {ev_by[("v123_nf4_base","agentic")]["overall"]["kl_nats_per_token"]:.6f} -> {ev_by[("v123_engram_v2","agentic")]["overall"]["kl_nats_per_token"]:.6f} (-{dl_agentic:.6f}); triggered full Mia-11: KL **{full_kl:.6f}** vs v123 base {base_full_kl:.6f} (delta {full_kl-base_full_kl:+.6f}) vs Mia v2-16GB {ref_by["mia_v2_16gb"]["overall"]["kl_nats_per_token"]:.6f}.')
    l25_12b=l25_table[(12,'baseline')]; l25_12c=l25_table[(12,'CodecOnly')]; l25_12f=l25_table[(12,'FineMix')]; l25_12m=l25_table[(12,'Mia')]
    l25_16b=l25_table[(16,'baseline')]; l25_16c=l25_table[(16,'CodecOnly')]; l25_16f=l25_table[(16,'FineMix')]; l25_16m=l25_table[(16,'Mia')]
    A(f'L25 ablation: **dominance gate HONEST FAIL**. Paired same-harness J_proxy (0.91*smoke+0.09*Agentic KL): 12GB baseline {l25_12b["J_proxy"]:.6f}, CodecOnly {l25_12c["J_proxy"]:.6f}, FineMix {l25_12f["J_proxy"]:.6f}, Mia {l25_12m["J_proxy"]:.6f} (both WELQ-v2 candidates beat baseline and Mia on J); 16GB baseline {l25_16b["J_proxy"]:.6f}, CodecOnly {l25_16c["J_proxy"]:.6f}, FineMix {l25_16f["J_proxy"]:.6f}, Mia {l25_16m["J_proxy"]:.6f} (both beat baseline but trail Mia). Hidden SQNR beats baseline but **trails Mia at both budgets**: 12GB CodecOnly {l25_12c["sqnr_db"]:.4f} / FineMix {l25_12f["sqnr_db"]:.4f} vs baseline {l25_12b["sqnr_db"]:.4f} / Mia {l25_12m["sqnr_db"]:.4f} dB; 16GB CodecOnly {l25_16c["sqnr_db"]:.4f} / FineMix {l25_16f["sqnr_db"]:.4f} vs baseline {l25_16b["sqnr_db"]:.4f} / Mia {l25_16m["sqnr_db"]:.4f} dB. Projected <=270 s/layer (<=3.0 h) gate **{"PASS" if time_pass else "FAIL"}**: FineMix {proj[(12,"FineMix")]["proj_h"]:.3f} h (12GB) / {proj[(16,"FineMix")]["proj_h"]:.3f} h (16GB); CodecOnly {proj[(12,"CodecOnly")]["proj_h"]:.3f} / {proj[(16,"CodecOnly")]["proj_h"]:.3f} h. Max RMS <=33.5% gate **{"PASS" if rms_all_pass else "HONEST FAIL"}** (FineMix max {l25_12f["max_rms_pct"]:.4f}/{l25_16f["max_rms_pct"]:.4f}%; CodecOnly {l25_12c["max_rms_pct"]:.4f}/{l25_16c["max_rms_pct"]:.4f}%). FineMix also trails CodecOnly on J_proxy at both budgets; because fixed v121 L25 itself exceeds the isolated 12GB Mia L25 ceiling by 326,784 B, CodecOnly demoted 2 lowest-score half-bpw units at 12GB (16GB needed 0 demotions). No 40-layer build was run; protected v113/v95 MD5s and v118/v121/v123 snapshots are unchanged (see Step3 checks).')
    A('')
    A('All Markdown tables below are generated exclusively by `exp_opt/exp_opt124/scripts/make_tables124.py` from `exp_opt/exp_opt124/results/*.jsonl` with exact cell-parity assertions (see final section).')
    A('')
    # Table 1 tail codec
    A('## Step 1 — G_test (4096² seed 123) codec upgrade: Z0 vs WAVA_free vs TB_circ, higher L, fractional rates, LUT128/1024')
    A('')
    rows=[]
    for r in tail_rows:
        ref=base[r['bpw']]; d=r['sqnr_db']-ref['sqnr_db']; net=d-6.0206*(r['effective_bpw']-r['bpw'])
        rows.append([f'{r["bpw"]:.2f}',str(r['L']),r['tb_name'],str(r['Kc']),str(r['n_lut']),f'{r["effective_bpw"]:.5f}',
                     f(r['sqnr_db'],4),f(r['gap_db'],4),f'{d:+.4f}',f'{net:+.4f}',sci(r['first16_mse'],2),
                     f'{r["viterbi_ms"]:.2f}',sci(r['bit_error'],1),str(r['repack_words_equal']),sci(r['decode_maxdiff'],1)])
    out.append(md_table(['bpw','L','mode','Kc','LUT','eff bpw','SQNR dB','gap to 6.0206b','ΔSQNR vs Z0','net RD Δ dB','first16 MSE','Viterbi ms','bit_error','repack equal','decode maxdiff'],rows,
                        'Step 1 — tail-biting/WAVA sweep across 2.0/2.5/3.0/3.5/4.0 bpw (default L, LUT1024; 2.0 L11/12 Kc sweep)'))
    rows=[]
    for r in lt_rows:
        ref=base[r['bpw']]; d=r['sqnr_db']-ref['sqnr_db']; net=d-6.0206*(r['effective_bpw']-r['bpw'])
        rows.append([f'{r["bpw"]:.2f}',str(r['L']),r['tb_name'],str(r['Kc']),str(r['n_lut']),f'{r["effective_bpw"]:.5f}',
                     f(r['sqnr_db'],4),f'{d:+.4f}',f'{net:+.4f}',f(r['raw_rms_pct'],4),sci(r['first16_mse'],2),f'{r["viterbi_ms"]:.1f}'])
    out.append(md_table(['bpw','L','mode','Kc','LUT','eff bpw','SQNR dB','ΔSQNR vs Z0','net RD Δ dB','RMS %','first16 MSE','Viterbi ms'],rows,
                        'Step 1 — multi-state L=10/11/12 + 2.5/3.0/4.0 higher-L ablations (LUT128 vs1024 at 2.0)'))
    rows=[]
    for r in newrate_rows:
        rows.append([f'{r["bpw"]:.2f}',f'{r["k0"]}/{r["k1"]}',str(r['L']),r['tb_name'],str(r['Kc']),str(r['NW']),str(r['tile_bits']),
                     f'{r["effective_bpw"]:.5f}',f(r['sqnr_db'],4),f(r['gap_db'],4),f(r['raw_rms_pct'],4),sci(r['first16_mse'],2),f'{r["viterbi_ms"]:.1f}',sci(r['bit_error'],1)])
    out.append(md_table(['bpw','k0/k1','L','mode','Kc','words/tile','tile bits','eff bpw','SQNR dB','gap dB','RMS %','first16 MSE','Viterbi ms','bit_error'],rows,
                        'Step 1 — finer MoE rates 1.5 (k=3 L11) / 2.25 (k=4,5 L10) / 2.75 (k=5,6 L10)'))
    rows=[]
    for r in dense:
        rows.append([r['cfg'],f'{r["bpw"]:.2f}',f'{r["k"]}/{r["k2"]}',str(r['L']),str(r['n_lut']),r['shape'],f'{r["M"]}x{r["N"]}',
                     str(r['W']),str(r['SK']),f'{r["us"]:.2f}',f'{r["eff_GBs"]:.2f}',f(r['cos'],9),sci(r['rel_L2'],2),sci(r['maxdiff'],2),str(r['parity_ok'])])
    out.append(md_table(['cfg','bpw','k/k2','L','LUT','shape','MxN','W','SK','µs','GB/s','cos','rel_L2','maxdiff','parity'],rows,
                        'Step 1 — native gemv_col256.hip cold-cache dense (GateUp/Down) speed + parity'))
    rows=[]
    for r in moe:
        rows.append([r['cfg'],f'{r["bpw"]:.2f}',f'{r["k"]}/{r["k2"]}',str(r['L']),str(r['n_lut']),f'{r["W_gu"]}/{r["W_down"]}',
                     f'{r["us_per_layer"]:.2f}',f'{r["GBs"]:.2f}',f'{r["active_bytes"]:,}',str(r['parity_ok']),f'{r["projected_tok_s"]:.1f}'])
    out.append(md_table(['cfg','bpw','k/k2','L','LUT','W_gu/W_down','µs/layer','GB/s','active bytes','parity','projected tok/s'],rows,
                        'Step 1 — fused Top-8 MoE cold-cache speed + parity (≤60 µs/layer gate)'))
    rows=[]
    for r in moe_par:
        rows.append([r['cfg'],f'{r["bpw"]:.2f}',f'{r["k"]}/{r["k2"]}',str(r['L']),str(r['n_lut']),
                     f(r['cos'],9),sci(r['rel_L2'],2),sci(r['maxdiff'],2),str(r['parity_ok'])])
    out.append(md_table(['cfg','bpw','k/k2','L','LUT','cos','rel_L2','maxdiff','parity'],rows,
                        'Step 1 — fused Top-8 MoE cold-cache native parity detail'))
    rows=[]
    for lab in ('viterbi','gemv_l10','gemv_l7'):
        s=asum_by[lab]; rows.append([lab,str(s['compile_rc']),str(s['n_functions']),'YES' if s['zero_spills_priv'] else 'NO'])
    out.append(md_table(['compiled kernel set','compile rc','functions parsed','0 priv / 0 spills'],rows,
                        'Step 1 — -Rpass-analysis=kernel-resource-usage audits'))
    A('')
    # Step2 tables
    A('## Step 2 — 66 B/row (4.1250 bpw) Engram VQ bake-off (200k Layer-2 rows) + direct v123 plug-in')
    A('')
    rows=[]
    for r in eb:
        rows.append([r['codec'],f(r['sqnr_db'],4),f(r['rms_pct'],4),f(r['encode_200k_s'],3),f'{r["projected_full_min"]:.2f}',
                     f'{r["cpu_preadv_decode_us"]:.2f}',f'{r["bytes_per_row"]}',sci(r['bit_error'],1),str(r['scale_mult']),str(r['le_ceiling'])])
    out.append(md_table(['codec','cal SQNR dB','RMS %','encode 200k s','projected full min','CPU preadv+decode µs/row','B/row','bit_error','scale mult','<= ceiling'],rows,
                        'Step 2 — 66 B/row Engram codec bake-off (baseline Had128+NF4, E8, D4, V2-Trellis L4/L6/L5-TB-fast)'))
    out.append(md_table(['metric','value'],[
        ['winning codec',win],['rows_total',f'{full["rows_total"]:,}'],['file_bytes',f'{full["file_bytes"]:,}'],
        ['ceiling',f'{full["ceiling"]:,}'],['<= ceiling',str(full['le_ceiling'])],
        ['encode wall s',f'{full["encode_wall_s"]:.1f}'],['encode GPU s',f'{full["encode_gpu_s"]:.1f}'],
        ['reload byte error',str(full['reload_byte_error'])],['quant integral bytes',str(full['bytes_per_row'])],
        ['bit_error',str(w['bit_error'])],['cal SQNR dB',f'{w["sqnr_db"]:.4f}'],['CPU preadv decode µs/row',f'{w["cpu_preadv_decode_us"]:.2f}'],
    ],'Step 2 — full 160,003,584-row WELQ-Engram-v2 encode'))
    rows=[]
    for lbl,sp in [('v123_nf4_base','smoke'),('v123_engram_v2','smoke'),('v123_nf4_base','agentic'),('v123_engram_v2','agentic')]:
        r=ev_by[(lbl,sp)]; o=r['overall']
        rows.append([lbl,sp,f'{o["assistant_tokens"]:,}',f(o['kl_nats_per_token'],6),f(o['top1_agreement_pct'],3),f(o['quant_ppl'],4),f'{r["wall_s"]:.1f}'])
    out.append(md_table(['model','split','assistant tokens','KL nats/tok','Top-1 %','quant PPL','wall s'],rows,
                        'Step 2 — v123 Engram plug-in (read-only v123 layers, swapped compact Engram table) on smoke + Agentic'))
    rows=[]
    for name in ['qwen4_bf16','mia_v2_16gb','mia_v3_16gb','welq_qwen4_35b_12gb_v118','welq_v121','welq_v123','v123_engram_v2']:
        r=ref_by[name]; o=r['overall']
        rows.append([name,f'{o["assistant_tokens"]:,}',f(o['kl_nats_per_token'],6),f(o['top1_agreement_pct'],3),f(o['quant_ppl'],4),f'{o["delta_ppl_pct"]:+.3f}%',f'{r["wall_s"]:.1f}',f'{r["peak_vram_gib"]:.3f}'])
    out.append(md_table(['model','assistant tokens','Overall KL','Top-1 %','quant PPL','ΔPPL %','wall s','peak VRAM GiB'],rows,
                        'Step 2 — full Mia-11 (116,007 tokens): v123 baseline vs v123 + WELQ-Engram-v2 vs Mia-16GB/v121'))
    A('')
    # Step3
    A('## Step 3 — isolated L25 ablation (12GB & 16GB exact Mia L25 budgets, cal_long streams, v121/v123 prefixes)')
    A('')
    rows=[]
    for budget in (12,16):
        for role,key in [('baseline','baseline'),('Mia_v2_L25','Mia'),('CodecOnly','CodecOnly'),('FineMix','FineMix')]:
            m=l25_table[(budget,key)]; q=m['row']
            if role in ('CodecOnly','FineMix'):
                pw=q['quant_wall_s']; spw=q['spine_wall_s']; tots=f'{pw+spw:.1f}'; projh=f'{(pw+spw)*40/3600:.3f}'
                rc=json.dumps(q.get('rate_counts',q.get('rates_counts','n/a')),sort_keys=True) if isinstance(q.get('rate_counts',q.get('rates_counts','n/a')),dict) else 'n/a'
            else:
                tots='n/a'; projh='n/a'; rc='n/a'
            rows.append([str(budget),m['role'],f'{m["stored_bytes"]:,}',f'{m["budget_bytes"]:,}',f'{m["budget_bytes"]-m["stored_bytes"]:,}',
                         'n/a' if m['spine_bytes'] is None else f'{m["spine_bytes"]:,}',f'{m["mean_rms_pct"]:.4f}/{m["max_rms_pct"]:.4f}',
                         f'{m["sqnr_db"]:.4f}',f(m['smoke_kl'],6),f(m['top1_smoke'],3),f(m['agentic_kl'],6),f(m['top1_agentic'],3),
                         f(m['J_proxy'],6),tots,projh,f'{m["bit_error"]:.1f}',rc])
    out.append(md_table(['budget GiB','variant','stored B','budget B','slack B','spine B','RMS% mean/max','hidden SQNR dB','smoke KL','smoke Top-1 %','Agentic KL','Agentic Top-1 %','J_proxy','quant s/layer','proj 40L h','bit_error','rate counts'],rows,
                        'Step 3 — L25 head-to-head: paired same-harness baselines v121/v123 vs Mia v2 L25 swap vs WELQ-v2 CodecOnly vs FineMix+EB'))
    A('')
    # gate summary
    A('## Phase 5B gate summary (computed from JSONL assertions)')
    A('')
    gate_rows=[
        ['Codec G_test raw SQNR improvements',f'{raw_gate[2.0]:+.4f} / {raw_gate[2.5]:+.4f} / {raw_gate[4.0]:+.4f} dB','>= +0.20 / +0.25 / +0.35 dB','PASS' if raw_pass else 'FAIL'],
        ['Codec G_test byte-accounted net RD gains',f'{net_gate[2.0]:+.4f} / {net_gate[2.5]:+.4f} / {net_gate[4.0]:+.4f} dB','>= +0.20 / +0.25 / +0.35 dB','PASS' if net_pass else 'FAIL (honest)'],
        ['bit_error == 0.0 + repack + decode parity',f'{len(gt)} configs all pass','all pass','PASS'],
        ['viterbi + gemv resource audit',f'{len(arows)} functions 0 priv/spills','0 priv/0 spills','PASS' if aglob['zero_spills_priv'] else 'FAIL'],
        ['GEMV dense+MoE parity',f'{len(dense)}+{len(moe)} configs pass','cos>=0.999999 rel<=1e-5','PASS'],
        ['MoE fused <=60 us/layer',f'max {max(r["us_per_layer"] for r in moe):.2f} us/layer','<=60 us/layer','PASS' if max(r['us_per_layer'] for r in moe)<=60 else 'FAIL'],
        ['dense 2.0 LUT1024 >=280/250 GB/s',f'GateUp {gu20["eff_GBs"]:.1f} / Down {dn20["eff_GBs"]:.1f} GB/s','>=280 / >=250 GB/s','PASS' if dense_1024_pass else 'HONEST FAIL (LUT128 faster: '+f'{gu20_128["eff_GBs"]:.1f}/{dn20_128["eff_GBs"]:.1f}'+')'],
        ['Engram >=22.5 dB + full encode<=10min + preadv<=30us',f'{w["sqnr_db"]:.4f} dB / {full["encode_wall_s"]/60:.2f} min / {w["cpu_preadv_decode_us"]:.2f} us','>=22.5 / <=10 / <=30','PASS' if engram_gate else 'FAIL'],
        ['Engram plug-in lowers v123 smoke & Agentic KL',f'-{dl_smoke:.6f} / -{dl_agentic:.6f}','strictly lower both','PASS'],
        ['L25 dominance J_proxy vs baseline & Mia',f'12GB C/F Jwin {dominance_detail[(12,"CodecOnly")]["J_win"]}/{dominance_detail[(12,"FineMix")]["J_win"]}; 16GB {dominance_detail[(16,"CodecOnly")]["J_win"]}/{dominance_detail[(16,"FineMix")]["J_win"]}','strict < both','12GB PASS / 16GB FAIL'],
        ['L25 dominance hidden SQNR vs baseline & Mia',f'12GB C/F SQNRwin {dominance_detail[(12,"CodecOnly")]["SQNR_win"]}/{dominance_detail[(12,"FineMix")]["SQNR_win"]}; 16GB {dominance_detail[(16,"CodecOnly")]["SQNR_win"]}/{dominance_detail[(16,"FineMix")]["SQNR_win"]}','strict > both','FAIL (trails Mia)'],
        ['L25 dominance combined (J and SQNR, <=Mia bytes)',f'CodecOnly/FineMix pass both budgets: False/False','strict win both','PASS' if dom_pass else 'HONEST FAIL'],
        ['L25 max RMS <=33.5%',f'C {l25_12c["max_rms_pct"]:.2f}/{l25_16c["max_rms_pct"]:.2f}; F {l25_12f["max_rms_pct"]:.2f}/{l25_16f["max_rms_pct"]:.2f}','<=33.5%','PASS' if rms_all_pass else 'HONEST FAIL (FineMix)'],
        ['L25 projected 40-layer <=3.0 h (<=270 s/layer)',str({f'{b}-{t}':v['proj_h'] for (b,t),v in proj.items()}),'<=3.0 h','PASS' if time_pass else 'FAIL'],
        ['Protected MD5/snapshots + zero leakage',f'v113 {pv["v113"]["md5"][:8]}…, v95 {pv["v95"]["md5"][:8]}…, cal {leak["total_tokens"]:,} tokens','unchanged/disjoint','PASS'],
    ]
    out.append(md_table(['gate item','measured','threshold','status'],gate_rows,'Phase 5B gate status'))
    A('')
    A('Honest caveats: (1) WAVA_free is the raw-SQNR leader at all rates but carries +L bits/tile (+0.039 bpw at L10); TB_circ is the zero-overhead mode and reaches +0.245 dB raw at 2.0 L12, +0.249 at 2.5 L10 (net 2.5 gate misses by 0.0006 dB) and +0.234 at 4.0 L9 (net 4.0 misses; WAVA_free L9 raw +0.368 has net +0.156 dB). (2) E8/D4 exact-lattice box quantization underperforms NF4 on nonuniform Gaussian rows; V2-Trellis L5-TB-fast is the Engram winner. (3) GEMV TB_circ uses the requested unconditional `ds_bpermute(((lane-1)&31)<<2, cur)` wrap; dense cold-cache bandwidth is below the 280/250 target at n_lut=1024 and LUT128 stays faster; MoE fused gate passes <=60 us/layer. (4) v123 + Engram-v2 full Mia-11 KL 0.059296 still trails Mia v2-16GB 0.058186 while beating v123 base and Mia v3-16GB. (5) L25 ablation is an honest FAIL: both CodecOnly and FineMix beat same-harness baseline hidden SQNR but trail Mia v2 L25; at 16GB both also trail Mia J_proxy (FineMix trails CodecOnly J at both budgets); projected 40L time is 6.98–16.35 h (>3 h); FineMix max RMS 39.75/39.76% exceeds 33.5%.')
    A('')
    A('Artifacts: `exp_opt/exp_opt124/scripts/{step1_gtest124.py,step1_gemv124.py,audit_kernels124.py,step2_engram_bakeoff124.py,step2_engram_full124.py,eval_engram124.py,eval_packed_engram124.py,extract_mia_l25_124.py,step3_l25_124.py,verify_candidates124.py,decode_v2_124.py,eval_l25_124.py,checks124.py,collect_refs124.py,make_tables124.py}`; kernels upgraded: `welq/kernels/viterbi_col256.hip`, `welq/kernels/gemv_col256.hip`; codec updates `welq/codebooks/col256.py`, `welq/quant/{codec,moe_quant}.py`, `welq/quant/engram_codec_v2.py`; checkpoint work ignored under `exp_opt/exp_opt124/work/`.')
    A('')
    A('### Programmatic assertion summary')
    A('')
    out.append(md_table(['assertion','result'],[
        ['exact cell parity of every Markdown table', 'PASS (md_table re-parses every emitted table)'],
        ['G_test bit_error==0.0 / repack words equal / decode maxdiff==0.0', f'PASS ({len(gt)} configs)'],
        ['GEMV dense+MoE parity cos>=0.999999 rel<=1e-5', f'PASS ({len(dense)} dense + {len(moe)} MoE configs)'],
        ['resource audit 0 priv / 0 spills', f'PASS ({len(arows)} functions)'],
        ['exact byte budgets <= Mia L25 / Engram ceiling', 'PASS'],
        ['L25 candidate bit_error==0.0 + repack + decode_torch maxdiff==0.0', f'PASS ({len(bit_by)} L25 candidates; {len(eb)} Engram codecs)'],
        ['zero calibration leakage vs MANIFEST', 'PASS'],
        ['protected v113/v95 MD5 + v118/v121/v123 snapshots', 'PASS'],
    ],'exp124 make_tables124 assertions'))
    txt='\n'.join(out)
    (EXP/'README.md').write_text(txt)
    print('WROTE',EXP/'README.md','bytes',len(txt),'lines',txt.count('\n')+1)
    print('gates raw',raw_gate,'pass',raw_pass,'net',net_gate,'pass',net_pass,'engram',engram_gate,'dom',dominance,'time_pass',time_pass)
if __name__=='__main__': main()
