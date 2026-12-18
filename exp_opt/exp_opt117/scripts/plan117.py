"""exp117 exact spine accounting + OptMix allocation (routing-frequency x sensitivity)."""
from __future__ import annotations
import sys, os, json, re, math, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from welq.quant.calib import load_dense, down_gdiag, expert_H_gateup_cal, expert_H_down_cal, load_expert_gateup_mmap, load_expert_down_mmap
from safetensors import safe_open
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
HESS = WORK / 'cal512_hess'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())
MIA_SPINE = 161810024
MIA_TOTAL = 11585090432
WELQ_ENGRAM_BYTES = 10560236544
PLE_EXACT_BYTES = 42058008
EFFECTIVE_DEC_BUDGET = MIA_TOTAL - WELQ_ENGRAM_BYTES - PLE_EXACT_BYTES  # 982,795,880
MIA_DEC_CEIL = 982857320
BASE_EXPERT_BYTES = 821035008
UPGRADE_UNIT = 196608  # whole-expert 2.0->2.5 or 2.5->3.0

def headers():
    return json.load(open(ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'))

def clas(k):
    # only the main language-model decoder L0-L3; exclude MTP layers and PLE
    m = re.match(r'^model\.language_model\.layers\.(\d+)\.', k)
    if not m or int(m.group(1)) > 3: return None
    rel = k[m.end():]
    if rel.startswith('ple.') or rel.startswith('mlp.experts.'): return None
    if 'hyper_connection' in rel or k.endswith('hc_expand'):
        return ('bf16_hc', 'HC')
    if rel.endswith('mlp.gate.weight'):
        return ('bf16_router', 'routers')
    if rel.endswith(('linear_attn.in_proj_qkv.weight','linear_attn.in_proj_z.weight','linear_attn.out_proj.weight')):
        return ('spine_main', 'GDN')
    if rel.endswith(('self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight','self_attn.o_proj.weight')):
        return ('spine_main', 'QSA')
    if rel.endswith('self_attn.indexer.index_qk_proj.weight'):
        return ('spine_main', 'QSA_indexer')
    if rel.endswith(('mlp.shared_expert.gate_proj.weight','mlp.shared_expert.up_proj.weight','mlp.shared_expert.down_proj.weight')):
        return ('spine_main', 'shared')
    return ('fixed', 'fixed')

def welq_bytes(M, N, bpw):
    Mp = ((M + 255) // 256) * 256
    return int(Mp * N * bpw / 8) + 2 * (Mp + N)
def int8_bytes(M, N): return M * N + 2 * M

def spine_accounting(variant):
    h = headers(); DT = {'BF16':2,'F16':2,'F32':4,'I64':8,'I32':4,'I16':2,'I8':1,'U8':1}
    tot = {'bf16_hc':0,'bf16_router':0,'fixed':0,'spine_main':0}
    main_by = {}
    recs = []
    for k, v in h.items():
        c = clas(k)
        if c is None: continue
        kind, fam = c
        sh = [int(x) for x in v['shape']]; num = math.prod(sh) if sh else 1
        base = num * DT[v['dtype']]
        if kind == 'bf16_hc' or kind == 'bf16_router' or kind == 'fixed':
            nb = base
        else:
            M, N = sh[-2], sh[-1]
            if variant == 'col256_4bpw':
                if fam == 'QSA_indexer': nb = int8_bytes(M, N)
                else: nb = welq_bytes(M, N, 4.0)
            elif variant == 'hybrid_match':
                if fam in ('QSA','QSA_indexer','shared'): nb = int8_bytes(M, N)
                elif fam == 'GDN':
                    if k.endswith('linear_attn.in_proj_qkv.weight'): nb = welq_bytes(M, N, 4.0)
                    else: nb = welq_bytes(M, N, 3.5)
                else: raise ValueError(fam)
            else: raise ValueError(variant)
            main_by[fam] = main_by.get(fam, 0) + nb
        tot[kind] += nb
        recs.append(dict(kind='spine_accounting_item', variant=variant, key=k, category=kind, family=fam,
                         shape=sh, stored_bytes=int(nb), base_bf16_bytes=int(base)))
    total = sum(tot.values()); slack = MIA_SPINE - total
    assert total <= MIA_SPINE, (variant, total, MIA_SPINE)
    assert tot['fixed'] == 1002112, tot['fixed']
    return tot, total, slack, main_by, recs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p-bal', type=float, default=1.0)
    ap.add_argument('--mult', type=float, default=1.08)
    ap.add_argument('--su-mode', default='ridge')
    ap.add_argument('--n-prior', type=float, default=2048.0)
    ap.add_argument('--down-floor-scale', type=float, default=1.0)
    ap.add_argument('--solver-tag', default='TBD')
    args = ap.parse_args()
    out_records = []
    plan = dict(kind='plan117', p_bal=args.p_bal, mult=args.mult, su_mode=args.su_mode, n_prior=args.n_prior,
                down_floor_scale=args.down_floor_scale, solver_tag=args.solver_tag,
                mia_spine=MIA_SPINE, mia_total=MIA_TOTAL, welq_engram_bytes=WELQ_ENGRAM_BYTES,
                ple_exact_bytes=PLE_EXACT_BYTES, effective_dec_budget=EFFECTIVE_DEC_BUDGET,
                mia_dec_ceiling=MIA_DEC_CEIL, base_expert_bytes=BASE_EXPERT_BYTES)
    for variant in ['hybrid_match','col256_4bpw']:
        tot, total, slack, main_by, recs = spine_accounting(variant)
        plan[variant] = dict(total_bytes=int(total), slack_vs_mia_spine=int(slack),
                             by_category={k:int(v) for k,v in tot.items()}, main_by_family={k:int(v) for k,v in main_by.items()})
        out_records.extend(recs)
        print(variant, 'spine total', total, 'slack', slack, 'main', main_by, 'cats', tot)
    # variant full-budget feasibility
    for name, sv in [('v2_unif20','hybrid_match'), ('v2_optmix','col256_4bpw')]:
        sp_total = plan[sv]['total_bytes']
        dec = sp_total + BASE_EXPERT_BYTES
        full = dec + WELQ_ENGRAM_BYTES + PLE_EXACT_BYTES
        plan[name] = dict(spine_variant=sv, spine_bytes=sp_total, base_decoder_bytes=dec,
                          base_full_bytes=full, dec_slack_effective=EFFECTIVE_DEC_BUDGET-dec,
                          dec_slack_vs_mia_ceiling=MIA_DEC_CEIL-dec, full_slack=MIA_TOTAL-full)
        assert full <= MIA_TOTAL and dec <= MIA_DEC_CEIL, (name, dec, full)
        print(name, plan[name])
    # OptMix allocation using cal512 H_seq and routing-frequency x sensitivity
    sv = 'col256_4bpw'
    dec_slack = EFFECTIVE_DEC_BUDGET - (plan[sv]['total_bytes'] + BASE_EXPERT_BYTES)
    units = int(dec_slack // UPGRADE_UNIT)
    print('OptMix units', units, 'slack', dec_slack)
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    counts_all = []
    for l in range(4):
        dense = load_dense(HESS, l)
        counts_all.append(np.asarray(dense['counts_t'], dtype=np.float64))
    total_counts = float(sum(c.sum() for c in counts_all))
    scores = []
    t0 = time.time()
    for l in range(4):
        dense = load_dense(HESS, l)
        mmap_g = load_expert_gateup_mmap(HESS, l); mmap_d = load_expert_down_mmap(HESS, l)
        gdiag = down_gdiag(dense, mmap_d)
        rels = ['mlp.experts.gate_up_proj','mlp.experts.down_proj']
        tensors = {}
        for rel in rels:
            k = f'model.language_model.layers.{l}.{rel}'
            with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as f: tensors[rel] = f.get_tensor(k)
        Wgu = tensors['mlp.experts.gate_up_proj']; Wdn = tensors['mlp.experts.down_proj']
        for b0 in range(0, 256, 32):
            sub = list(range(b0, b0+32)); E = len(sub)
            Hg = expert_H_gateup_cal(dense, mmap_g, sub, n_prior=args.n_prior, p_bal=args.p_bal, jitter=1e-6, device='cuda:0')
            Wg = Wgu[sub, :512, :].float().cuda(); Wu = Wgu[sub, 512:, :].float().cuda()
            eg = ((torch.bmm(Wg, Hg) * Wg).sum(dim=(1,2)) + (torch.bmm(Wu, Hg) * Wu).sum(dim=(1,2))).cpu()
            Hd = expert_H_down_cal(dense, mmap_d, sub, gdiag, floor_scale=args.down_floor_scale, p_bal=args.p_bal, device='cuda:0')
            Wd = Wdn[sub].float().cuda()
            ed = ((torch.bmm(Wd, Hd) * Wd).sum(dim=(1,2))).cpu()
            for i, e in enumerate(sub):
                p_route = counts_all[l][e] / total_counts
                sens = float(eg[i] + ed[i])
                scores.append(dict(layer=l, expert=e, p_route=float(p_route), sensitivity=sens,
                                   score=float(p_route * sens)))
            del Hg, Wg, Wu, Hd, Wd; gc.collect(); torch.cuda.empty_cache()
        del dense, mmap_g, mmap_d, tensors; gc.collect(); torch.cuda.empty_cache()
        print('scored layer', l, round(time.time()-t0,1), flush=True)
    # greedy residual waterfilling: upgrade top current residual score, error multiplier 0.514 per 0.5 bpw
    for s in scores:
        s['rate'] = 2.0; s['residual'] = s['score']; s['increments'] = 0
    inc_records = []
    avail = [s for s in scores if s['increments'] < 2]
    for step in range(units):
        best = max(avail, key=lambda s: (s['residual'], -s['layer'], -s['expert']))
        old_rate = best['rate']; best['increments'] += 1
        best['rate'] = 2.5 if best['increments'] == 1 else 3.0
        best['residual'] *= 0.514
        if best['increments'] >= 2:
            avail.remove(best)
        inc_records.append(dict(step=step, layer=best['layer'], expert=best['expert'],
                                old_rate=old_rate, new_rate=best['rate'], score=best['score']))
    rates = {str(l): [2.0]*256 for l in range(4)}
    for s in scores: rates[str(s['layer'])][s['expert']] = s['rate']
    n3 = sum(1 for s in scores if s['rate'] == 3.0); n25 = sum(1 for s in scores if s['rate'] == 2.5)
    used = units * UPGRADE_UNIT
    expert_bytes = sum(3 * (int(512*2048*r/8) + (512+2048)*2) for l in range(4) for r in rates[str(l)])
    dec_total = plan[sv]['total_bytes'] + expert_bytes
    full_total = dec_total + WELQ_ENGRAM_BYTES + PLE_EXACT_BYTES
    assert dec_total <= MIA_DEC_CEIL and dec_total <= EFFECTIVE_DEC_BUDGET and full_total <= MIA_TOTAL
    plan['optmix'] = dict(units_total=int(units), used_upgrade_bytes=int(used),
                          remaining_decoder_bytes=int(dec_slack-used),
                          n_2_0=int(1024-n3-n25), n_2_5=int(n25), n_3_0=int(n3),
                          expert_bytes=int(expert_bytes), decoder_bytes=int(dec_total), full_bytes=int(full_total),
                          rates_by_layer=rates, allocation_scores=scores, increments=inc_records)
    plan['v2_optmix'].update(dict(n_2_0=int(1024-n3-n25), n_2_5=int(n25), n_3_0=int(n3),
                                  expert_bytes=int(expert_bytes), decoder_bytes=int(dec_total),
                                  full_bytes=int(full_total)))
    (WORK / 'plan117.json').write_text(json.dumps(plan, indent=1, sort_keys=True))
    with open(RES / 'spine_accounting117.jsonl', 'w') as f:
        for r in out_records: f.write(json.dumps(r, sort_keys=True) + '\n')
    with open(RES / 'plan117.jsonl', 'w') as f:
        f.write(json.dumps({k:v for k,v in plan.items() if k in ['kind','p_bal','mult','su_mode','n_prior','down_floor_scale','solver_tag','mia_spine','mia_total','welq_engram_bytes','ple_exact_bytes','effective_dec_budget','mia_dec_ceiling','base_expert_bytes','hybrid_match','col256_4bpw','v2_unif20','v2_optmix']}, sort_keys=True) + '\n')
    print('PLAN117 DONE', json.dumps({k:plan[k] for k in ['v2_unif20','v2_optmix']}, indent=1))

if __name__ == '__main__': main()
