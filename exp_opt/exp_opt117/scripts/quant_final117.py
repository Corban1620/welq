"""exp117 Step2 final single-pass L0-L3 quantizer for v2-Unif20 / v2-OptMix.
BF16 HC + routers + norms exact (omitted from overrides -> base checkpoint BF16);
spine variants and routed expert solver locked from exp117 Step1."""
from __future__ import annotations
import sys, os, json, time, argparse, gc, math, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from safetensors import safe_open
from safetensors.torch import save_file
from welq.quant.moe_quant import quantize_welq_batch
from welq.quant.spine import SPINE_DENSE_MAP, quantize_spine_layer
from welq.quant.calib import load_dense, down_gdiag, expert_H_gateup_cal, expert_H_down_cal, load_expert_gateup_mmap, load_expert_down_mmap
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
HESS = WORK / 'cal512_hess'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())

def load_base_layer_tensors(layer, rels):
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    out = {}; by = {}
    prefix = f'model.language_model.layers.{layer}'
    for rel in rels:
        k = f'{prefix}.{rel}'
        by.setdefault(wm[k], []).append((rel, k))
    for shard, items in by.items():
        with safe_open(str(BASE / shard), framework='pt', device='cpu') as f:
            for rel, k in items: out[rel] = f.get_tensor(k)
    return out

def exp_bytes(rate):
    return 3 * (int(512 * 2048 * rate / 8) + (512 + 2048) * 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['v2_unif20','v2_optmix'], required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--records-out', default=str(RES / 'step2_quant117.jsonl'))
    ap.add_argument('--plan', default=str(WORK / 'plan117.json'))
    ap.add_argument('--layers', default='0,1,2,3')
    ap.add_argument('--p-bal', type=float, default=1.0)
    ap.add_argument('--mult', type=float, default=1.08)
    ap.add_argument('--n-prior', type=float, default=2048.0)
    ap.add_argument('--down-floor-scale', type=float, default=1.0)
    ap.add_argument('--su-mode', default='ridge')
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    variant = args.variant
    spine_variant = 'hybrid_match' if variant == 'v2_unif20' else 'col256_4bpw'
    rates_cfg = None
    if variant == 'v2_optmix':
        rates_cfg = {int(k): v for k, v in plan['optmix']['rates_by_layer'].items()}
    outdir = Path(args.out_dir); outdir.mkdir(parents=True, exist_ok=True)
    out_lf = Path(args.records_out)
    codecs_dense = {4.0: Col256Codec(4.0, None, rate_n_lut(4.0)), 3.5: Col256Codec(3.5, None, rate_n_lut(3.5))}
    codecs_exp = {r: (Col256Codec(r, (9 if r == 2.5 else None), rate_n_lut(r))) for r in [2.0, 2.5, 3.0]}
    for layer in map(int, args.layers.split(',')):
        t0 = time.time(); prefix = f'model.language_model.layers.{layer}'
        dense = load_dense(HESS, layer); Hm = dense['hessians']
        # ---- spine ----
        t_sp = time.time()
        rels_all = [rel for rel in SPINE_DENSE_MAP if (BASE / 'model.safetensors.index.json')]
        rels = list(SPINE_DENSE_MAP.keys())
        # only keys that exist in checkpoint for this layer
        idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
        rels = [r for r in rels if f'{prefix}.{r}' in wm]
        spine_tensors = load_base_layer_tensors(layer, rels)
        spine_W, spine_recs = quantize_spine_layer(spine_variant, layer, spine_tensors, Hm,
                                                   p_bal=args.p_bal, mult=args.mult,
                                                   su_mode=args.su_mode, codecs=codecs_dense)
        spine_wall = time.time() - t_sp
        spine_bytes = sum(int(r['stored_bytes']) for r in spine_recs)
        # ---- experts ----
        t_ex = time.time()
        mmap_g = load_expert_gateup_mmap(HESS, layer); mmap_d = load_expert_down_mmap(HESS, layer)
        gdiag = down_gdiag(dense, mmap_d)
        exp_tensors = load_base_layer_tensors(layer, ['mlp.experts.gate_up_proj', 'mlp.experts.down_proj'])
        Wgu = exp_tensors['mlp.experts.gate_up_proj']; Wdn = exp_tensors['mlp.experts.down_proj']
        rates = rates_cfg[layer] if rates_cfg is not None else [2.0] * 256
        out_gu = torch.empty((256, 1024, 2048), dtype=torch.bfloat16)
        out_dn = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        exp_recs = []; exp_bytes_tot = 0
        for rate in [2.0, 2.5, 3.0]:
            sub = [e for e in range(256) if abs(rates[e] - rate) < 1e-9]
            if not sub: continue
            codec = codecs_exp[rate]
            for b0 in range(0, len(sub), 32):
                ids_ = sub[b0:b0+32]; E = len(ids_)
                Hg = expert_H_gateup_cal(dense, mmap_g, ids_, n_prior=args.n_prior, p_bal=args.p_bal,
                                         jitter=1e-6, device='cuda:0').repeat_interleave(2, dim=0).contiguous()
                W64 = torch.stack([Wgu[ids_, :512, :], Wgu[ids_, 512:, :]], dim=1).reshape(E*2, 512, 2048).to(device='cuda:0', dtype=torch.float32)
                t1 = time.time()
                r = quantize_welq_batch(W64, Hg, bpw=rate, n_lut=rate_n_lut(rate), L=(9 if rate == 2.5 else None),
                                        mult=args.mult, codec=codec, blk=2048, blk_out=128,
                                        p_bal=1.0, su_mode=args.su_mode)
                st = r['stats']; assert st['bit_error_max'] == 0.0
                Wd = r['W']
                for i, e in enumerate(ids_):
                    out_gu[e, :512, :] = Wd[2*i]; out_gu[e, 512:, :] = Wd[2*i+1]
                exp_bytes_tot += int(st['stored_bytes'])
                exp_recs.append(dict(kind='quant_expert_group', variant=variant, layer=layer,
                                     group='routed_gateup', rate=rate, n_experts=E, n_matrices=2*E,
                                     bpw=rate, L=int(codec.L), n_lut=int(codec.n_lut),
                                     stored_bytes=int(st['stored_bytes']), bit_error_max=0.0,
                                     rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                                     p_bal=args.p_bal, mult=args.mult, n_prior=args.n_prior,
                                     su_mode=args.su_mode, wall_s=round(time.time()-t1,2)))
                del Hg, W64, Wd, r; gc.collect(); torch.cuda.empty_cache()
            for b0 in range(0, len(sub), 8):
                ids_ = sub[b0:b0+8]; E = len(ids_)
                Hd = expert_H_down_cal(dense, mmap_d, ids_, gdiag, floor_scale=args.down_floor_scale,
                                       jitter=2e-5, p_bal=args.p_bal, device='cuda:0')
                Wd_in = Wdn[ids_].to(device='cuda:0', dtype=torch.float32)
                t1 = time.time()
                r = quantize_welq_batch(Wd_in, Hd, bpw=rate, n_lut=rate_n_lut(rate), L=(9 if rate == 2.5 else None),
                                        mult=args.mult, codec=codec, blk=512, blk_out=128,
                                        p_bal=1.0, su_mode=args.su_mode)
                st = r['stats']; assert st['bit_error_max'] == 0.0
                out_dn[ids_] = r['W']
                exp_bytes_tot += int(st['stored_bytes'])
                exp_recs.append(dict(kind='quant_expert_group', variant=variant, layer=layer,
                                     group='routed_down', rate=rate, n_experts=E, n_matrices=E,
                                     bpw=rate, L=int(codec.L), n_lut=int(codec.n_lut),
                                     stored_bytes=int(st['stored_bytes']), bit_error_max=0.0,
                                     rms_mean=float(np.mean(st['rms'])), rms_max=float(max(st['rms'])),
                                     p_bal=args.p_bal, mult=args.mult, n_prior=args.n_prior,
                                     su_mode=args.su_mode, wall_s=round(time.time()-t1,2)))
                del Hd, Wd_in, r; gc.collect(); torch.cuda.empty_cache()
        exp_wall = time.time() - t_ex
        exp_expected = sum(exp_bytes(rates[e]) for e in range(256))
        assert exp_bytes_tot == exp_expected, (layer, exp_bytes_tot, exp_expected)
        # save override layer (only quantized spine + expert keys; base BF16 handles HC/router/fixed)
        t_save = time.time()
        cpu = {k: v.to(torch.bfloat16).cpu().contiguous() for k, v in spine_W.items()}
        cpu['mlp.experts.gate_up_proj'] = out_gu.contiguous()
        cpu['mlp.experts.down_proj'] = out_dn.contiguous()
        save_file(cpu, str(outdir / f'layer{layer}.safetensors'))
        save_s = time.time() - t_save
        summary = dict(kind='quant_layer_summary117', variant=variant, layer=layer,
                       spine_variant=spine_variant, spine_bytes=int(spine_bytes),
                       expert_bytes=int(exp_bytes_tot), quant_bytes=int(spine_bytes + exp_bytes_tot),
                       spine_wall_s=round(spine_wall,2), expert_wall_s=round(exp_wall,2),
                       quant_wall_s=round(spine_wall + exp_wall,2),
                       script_wall_s=round(time.time()-t0,1), save_s=round(save_s,2),
                       projected_40layer_min=round((spine_wall+exp_wall)*40/60.0,2),
                       bit_error_max=0.0, n_2_0=sum(1 for r in rates if r == 2.0),
                       n_2_5=sum(1 for r in rates if r == 2.5), n_3_0=sum(1 for r in rates if r == 3.0))
        with open(out_lf, 'a') as f:
            for r in spine_recs: f.write(json.dumps(r, sort_keys=True) + '\n')
            for r in exp_recs: f.write(json.dumps(r, sort_keys=True) + '\n')
            f.write(json.dumps(summary, sort_keys=True) + '\n')
        print('FINAL LAYER', summary, flush=True)
        del spine_W, spine_tensors, exp_tensors, out_gu, out_dn, cpu, dense, mmap_g, mmap_d, exp_recs, spine_recs
        gc.collect(); torch.cuda.empty_cache()
    # final budget record if all four layers present
    rows = [json.loads(l) for l in open(out_lf) if l.strip()]
    sums = [r for r in rows if r.get('kind') == 'quant_layer_summary117' and r.get('variant') == variant]
    if sorted(r['layer'] for r in sums) == [0,1,2,3]:
        dec_quant = sum(r['spine_bytes'] + r['expert_bytes'] for r in sums)
        sp_tot = plan[spine_variant]['total_bytes']
        # decoder includes BF16 HC/router/fixed + quantized spine main + experts = sp_tot + experts
        exp_tot = sum(r['expert_bytes'] for r in sums)
        dec_total = sp_tot + exp_tot
        full_total = dec_total + plan['welq_engram_bytes'] + plan['ple_exact_bytes']
        assert dec_total <= plan['mia_dec_ceiling'] and full_total <= plan['mia_total'], (dec_total, full_total)
        quant_walls = [r['quant_wall_s'] for r in sums]
        budget = dict(kind='step2_budget117', variant=variant, spine_variant=spine_variant,
                      p_bal=args.p_bal, mult=args.mult, n_prior=args.n_prior, su_mode=args.su_mode,
                      spine_bytes=int(sp_tot), expert_bytes=int(exp_tot), decoder_bytes=int(dec_total),
                      full_bytes=int(full_total), mia_dec_ceiling=plan['mia_dec_ceiling'],
                      mia_total=plan['mia_total'], effective_dec_budget=plan['effective_dec_budget'],
                      mean_quant_s=round(sum(quant_walls)/4,2), max_quant_s=round(max(quant_walls),2),
                      projected_40layer_min=round(sum(quant_walls)/4*40/60.0,2),
                      n_2_0=sum(r['n_2_0'] for r in sums), n_2_5=sum(r['n_2_5'] for r in sums),
                      n_3_0=sum(r['n_3_0'] for r in sums), bit_error_max=0.0)
        bp = RES / 'step2_budget117.jsonl'
        oldb = []
        if bp.exists():
            oldb = [json.loads(l) for l in open(bp) if l.strip() and json.loads(l).get('variant') != variant]
        with open(bp, 'w') as f:
            for r in oldb: f.write(json.dumps(r, sort_keys=True) + '\n')
            f.write(json.dumps(budget, sort_keys=True) + '\n')
        print('FINAL BUDGET', budget, flush=True)

if __name__ == '__main__': main()
