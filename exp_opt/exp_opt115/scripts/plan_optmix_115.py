"""Compute exact L0-L3 byte budgets for Match and select OptMix 2.5/L10 expert upgrades."""
from __future__ import annotations
import sys, json, re, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt115'; RES = EXP / 'results'; WORK = EXP / 'work'


def main():
    hdr = json.load(open(ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'))
    idx = json.load(open(ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/model.safetensors.index.json'))
    wm = idx['weight_map']
    DT = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1}
    base_layer = {}
    base_bytes = {}
    for k, v in hdr.items():
        if not k.startswith('model.language_model.layers.'):
            continue
        m = re.search(r'\.layers\.(\d+)\.', k)
        if not m: continue
        L = int(m.group(1))
        if L > 3: continue
        numel = math.prod(int(x) for x in v['shape']) if v['shape'] else 1
        b = numel * DT[v['dtype']]
        base_layer[k] = L
        base_bytes[k] = b
    # Mia L0-3 exact total from exp115 step0 audit
    mia_rows = [json.loads(l) for l in open(RES / 'step0_mia115.jsonl')]
    mia_total = None; mia_fam = {}
    for r in mia_rows:
        if r.get('kind') == 'mia_band_family' and r.get('band') == 'L0-3':
            mia_fam[r['family']] = r['bytes']
    mia_total = sum(mia_fam.values())
    assert mia_total == 11585090432, mia_total
    # Match quantized records
    qrows = [json.loads(l) for l in open(RES / 'step2_quant115.jsonl')]
    qrows = [r for r in qrows if r.get('mode') == 'match']
    override_replace = {}  # full key -> stored bytes
    for r in qrows:
        if r.get('kind') == 'quant_dense':
            full = f"model.language_model.layers.{r['layer']}.{r['key']}"
            assert full in base_bytes, full
            override_replace[full] = int(r['stored_bytes'])
        elif r.get('kind') == 'quant_expert_group':
            l = r['layer']
            if r['group'] == 'routed_gateup':
                # aggregate both gate/up into one combined key stored bytes
                full = f'model.language_model.layers.{l}.mlp.experts.gate_up_proj'
            elif r['group'] == 'routed_down':
                full = f'model.language_model.layers.{l}.mlp.experts.down_proj'
            else:
                raise ValueError(r)
            override_replace[full] = override_replace.get(full, 0) + int(r['stored_bytes'])
    # Engram table keys replaced by WELQ INT4 table total
    engram_shards = [k for k in base_bytes if '.ple.ple_embedding.ngram_embedding.shard_' in k]
    assert len(engram_shards) == 128, len(engram_shards)
    engram_welq_bytes = 10560236544
    base_ngram_bytes = sum(base_bytes[k] for k in engram_shards)
    total_match = 0
    for k, b in base_bytes.items():
        if k in override_replace:
            total_match += override_replace[k]
        elif k in engram_shards:
            pass
        else:
            total_match += b
    total_match += engram_welq_bytes
    slack = mia_total - total_match
    assert slack >= 0, (total_match, mia_total, slack)
    # hits
    counts_by_layer = {}
    for l in open(RES / 'step2_calcap115.jsonl'):
        r = json.loads(l)
        if r.get('kind') == 'cal_capture_layer' and r.get('n_tokens') == 262144:
            counts_by_layer[r['layer']] = r['counts']
    assert set(counts_by_layer) == {0, 1, 2, 3}
    cand = []
    for l in range(4):
        for e, h in enumerate(counts_by_layer[l]):
            cand.append((int(h), l, e))
    cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    delta_per_expert = 3 * 65536  # 2.0->2.5 for gate, up, down (L=10 same payload)
    assert engram_welq_bytes == 160003584 * 66
    n_up = slack // delta_per_expert
    selected = cand[:n_up]
    selected_set = {(l, e) for _, l, e in selected}
    upgraded = {str(l): sorted([e for l2, e in selected_set if l2 == l]) for l in range(4)}
    n_by_layer = {str(l): len(upgraded[str(l)]) for l in range(4)}
    optmix_total = total_match + len(selected) * delta_per_expert
    plan = dict(kind='optmix_plan', mia_l0_3_total_bytes=mia_total,
                walq_match_l0_3_total_bytes=total_match,
                slack_bytes=slack, delta_per_expert_bytes=delta_per_expert,
                min_hits_upgraded=selected[-1][0] if selected else None,
                max_hits_not_upgraded=cand[len(selected)][0] if len(selected) < len(cand) else None,
                n_upgraded=len(selected), upgraded_by_layer=n_by_layer,
                upgraded_experts=upgraded,
                upgraded_hits=[[int(h), int(l), int(e)] for h, l, e in selected],
                walq_optmix_l0_3_total_bytes=optmix_total,
                optmix_le_mia=bool(optmix_total <= mia_total),
                match_engram_bytes=engram_welq_bytes,
                base_ngram_bytes=base_ngram_bytes,
                match_override_keys=len(override_replace),
                match_override_stored_bytes=sum(override_replace.values()),
                exact_nonoverridden_bytes=total_match - sum(override_replace.values()) - engram_welq_bytes,
                mia_family_bytes=mia_fam)
    (WORK / 'optmix_plan.json').write_text(json.dumps(plan, indent=1, sort_keys=True))
    with open(RES / 'step2_budget115.jsonl', 'a') as f:
        f.write(json.dumps(plan, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in plan.items() if k not in ('upgraded_experts', 'upgraded_hits')}, indent=1, sort_keys=True))

if __name__ == '__main__':
    main()
