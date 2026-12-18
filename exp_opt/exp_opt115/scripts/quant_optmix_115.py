"""exp115 OptMix: upgrade selected highest-hit experts (whole expert) 2.0 -> 2.5 bpw L=10.

Dense tensors are identical to Match (3.0 bpw). Upgraded experts are quantized from
scratch with WELQ-Col256 2.5 bpw / L=10 / 1024-entry LUT, E_batch=32 experts for
gate+up (64 strips) and E_batch=8 for down; remaining experts are copied from Match.
"""
from __future__ import annotations
import sys, os, json, time, argparse, gc, shutil
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt115' / 'scripts'))
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
import quant_l0_3_115 as Q

EXP = ROOT / 'exp_opt/exp_opt115'; WORK = EXP / 'work'; RES = EXP / 'results'
BPW = 2.5; L_UP = 10; NLUT = 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', default='0,1,2,3')
    ap.add_argument('--out', default=str(RES / 'step2_quant115.jsonl'))
    ap.add_argument('--plan', default=str(WORK / 'optmix_plan.json'))
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    up_by_layer = {int(k): v for k, v in plan['upgraded_experts'].items()}
    outpath = Path(args.out)
    # load Match layer summaries for timing/base bytes
    match_summary = {}
    for l in open(outpath):
        r = json.loads(l)
        if r.get('kind') == 'quant_layer_summary' and r.get('mode') == 'match':
            match_summary[r['layer']] = r
    codec25 = Q.Col256Codec(BPW, L_UP, NLUT)
    od_match = WORK / 'overrides115' / 'match'
    od_opt = WORK / 'overrides115' / 'optmix'
    od_opt.mkdir(parents=True, exist_ok=True)
    pd_opt = WORK / 'packed115' / 'optmix'
    pd_opt.mkdir(parents=True, exist_ok=True)
    for layer in map(int, args.layers.split(',')):
        t0 = time.time()
        up = sorted(up_by_layer.get(layer, []))
        if not up:
            shutil.copyfile(od_match / f'layer{layer}.safetensors', od_opt / f'layer{layer}.safetensors')
            print(f'L{layer} no upgrades', flush=True)
            continue
        # load Match overrides
        with safe_open(str(od_match / f'layer{layer}.safetensors'), framework='pt', device='cpu') as fh:
            keys = list(fh.keys())
            od = {k: fh.get_tensor(k) for k in keys}
        gu = od['mlp.experts.gate_up_proj'].clone()
        dn = od['mlp.experts.down_proj'].clone()
        assert gu.shape == (256, 1024, 2048) and dn.shape == (256, 2048, 512)
        # load base expert weights and H metadata
        idx, wm, tensors, n_tok, H_layer_mean, mmap_g, mmap_d, gdiag = Q.load_expert_meta(layer)
        W_gu_all = tensors['mlp.experts.gate_up_proj']
        W_dn_all = tensors['mlp.experts.down_proj']
        n_up = len(up)
        E_gu = 32; E_dn = 8
        up_packed = {}
        for b0 in range(0, n_up, E_gu):
            idxs = up[b0:b0 + E_gu]; E = len(idxs)
            H_eff = Q.expert_H_gateup(mmap_g, idxs, n_tok, H_layer_mean)
            H64 = H_eff.repeat_interleave(2, dim=0).contiguous()
            Wg = W_gu_all[idxs, :512, :]
            Wu = W_gu_all[idxs, 512:, :]
            W64 = torch.stack([Wg, Wu], dim=1).reshape(E * 2, 512, 2048).to(torch.float32)
            r = Q.quantize_welq_batch(W64, H64.to(codec25.device), bpw=BPW, n_lut=NLUT, L=L_UP,
                                      codec=codec25, blk=2048, blk_out=128)
            st = r['stats']; assert st['bit_error_max'] == 0.0
            Wd = r['W']
            for i, e in enumerate(idxs):
                gu[e, :512, :] = Wd[2 * i]
                gu[e, 512:, :] = Wd[2 * i + 1]
            rec = dict(kind='quant_expert_upgrade', mode='optmix', layer=layer, group='routed_gateup',
                       n_experts=E, n_matrices=2 * E, bpw=BPW, L=L_UP, n_lut=NLUT,
                       stored_bytes=st['stored_bytes'], delta_bytes=2 * 65536 * E,
                       bit_error_max=st['bit_error_max'], rms_max=max(st['rms']),
                       rms_mean=float(np.mean(st['rms'])), elapsed_s=st['elapsed_s'],
                       wall_s=st['elapsed_s']['total'])
            with open(outpath, 'a') as f:
                f.write(json.dumps(rec, sort_keys=True) + '\n')
            del H_eff, H64, W64, Wd, r; gc.collect(); torch.cuda.empty_cache()
            print(f'  L{layer} upgrade gateup {idxs[0]}-{idxs[-1]} ({E}) {st["elapsed_s"]}', flush=True)
        for b0 in range(0, n_up, E_dn):
            idxs = up[b0:b0 + E_dn]; E = len(idxs)
            H_eff = Q.expert_H_down(mmap_d, idxs, n_tok, gdiag)
            Wdn = W_dn_all[idxs].to(torch.float32)
            r = Q.quantize_welq_batch(Wdn, H_eff.to(codec25.device), bpw=BPW, n_lut=NLUT, L=L_UP,
                                      codec=codec25, blk=512, blk_out=128)
            st = r['stats']; assert st['bit_error_max'] == 0.0
            dn[idxs] = r['W']
            rec = dict(kind='quant_expert_upgrade', mode='optmix', layer=layer, group='routed_down',
                       n_experts=E, n_matrices=E, bpw=BPW, L=L_UP, n_lut=NLUT,
                       stored_bytes=st['stored_bytes'], delta_bytes=65536 * E,
                       bit_error_max=st['bit_error_max'], rms_max=max(st['rms']),
                       rms_mean=float(np.mean(st['rms'])), elapsed_s=st['elapsed_s'],
                       wall_s=st['elapsed_s']['total'])
            with open(outpath, 'a') as f:
                f.write(json.dumps(rec, sort_keys=True) + '\n')
            del H_eff, Wdn, r; gc.collect(); torch.cuda.empty_cache()
            print(f'  L{layer} upgrade down {idxs[0]}-{idxs[-1]} ({E}) {st["elapsed_s"]}', flush=True)
        od['mlp.experts.gate_up_proj'] = gu
        od['mlp.experts.down_proj'] = dn
        save_file({k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in od.items()},
                  str(od_opt / f'layer{layer}.safetensors'))
        upgrade_wall = round(time.time() - t0, 1)
        ms = match_summary[layer]
        wall = round(ms['wall_s'] + upgrade_wall, 1)
        layer_bytes = ms['stored_bytes_total'] + n_up * 196608
        rec = dict(kind='quant_layer_summary', mode='optmix', layer=layer, stored_bytes_total=layer_bytes,
                   match_layer_stored_bytes=ms['stored_bytes_total'], n_upgraded_experts=n_up,
                   upgrade_delta_bytes=n_up * 196608, upgrade_wall_s=upgrade_wall,
                   wall_s=wall, projected_40layer_s=round(wall * 40, 1),
                   projected_40layer_min=round(wall * 40 / 60.0, 1), bit_error_max=0.0)
        with open(outpath, 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('OPTMIX LAYER', layer, 'upgraded', n_up, 'wall_est', wall, 'bytes', layer_bytes, flush=True)
        del od, gu, dn, W_gu_all, W_dn_all, tensors; gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__':
    main()
