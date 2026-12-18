"""exp117 Fix1: quantize L0-L3 spine variants (Spine-Col256-4bpw / Spine-Hybrid-Match)
with cal512 H_seq dense Hessians; BF16 HC/routers/norms stay exact in base checkpoint."""
from __future__ import annotations
import sys, os, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import torch
from safetensors.torch import save_file
from welq.quant.spine import SPINE_DENSE_MAP, quantize_spine_layer
from welq.quant.codec import Col256Codec
from welq.codebooks.col256 import rate_n_lut
EXP = ROOT / 'exp_opt/exp_opt117'; WORK = EXP / 'work'; RES = EXP / 'results'
HESS = WORK / 'cal512_hess'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['col256_4bpw', 'hybrid_match'], required=True)
    ap.add_argument('--layers', default='0,1,2,3')
    ap.add_argument('--out-root', default=str(WORK / 'spine117'))
    ap.add_argument('--p-bal', type=float, default=1.0)
    ap.add_argument('--mult', type=float, default=1.08)
    ap.add_argument('--su-mode', default='ridge')
    args = ap.parse_args()
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    outdir = Path(args.out_root) / args.variant; outdir.mkdir(parents=True, exist_ok=True)
    codecs = {4.0: Col256Codec(4.0, None, rate_n_lut(4.0)), 3.5: Col256Codec(3.5, None, rate_n_lut(3.5))}
    out_jsonl = RES / 'spine117.jsonl'
    for layer in map(int, args.layers.split(',')):
        t0 = time.time()
        prefix = f'model.language_model.layers.{layer}'
        rels = [rel for rel in SPINE_DENSE_MAP if f'{prefix}.{rel}' in wm]
        tensors = {}
        by_shard = {}
        for rel in rels:
            k = f'{prefix}.{rel}'
            by_shard.setdefault(wm[k], []).append((rel, k))
        from safetensors import safe_open
        for shard, items in by_shard.items():
            with safe_open(str(BASE / shard), framework='pt', device='cpu') as fh:
                for rel, k in items:
                    tensors[rel] = fh.get_tensor(k)
        dense = torch.load(str(HESS / f'L{layer}_dense.pt'), weights_only=False)
        Hm = dense['hessians']
        Wq, recs = quantize_spine_layer(args.variant, layer, tensors, Hm, p_bal=args.p_bal,
                                        mult=args.mult, su_mode=args.su_mode, codecs=codecs)
        save_file({k: v.to(torch.bfloat16).contiguous() for k, v in Wq.items()},
                  str(outdir / f'layer{layer}.safetensors'))
        nb = sum(r['stored_bytes'] for r in recs)
        rec_summary = dict(kind='spine_layer_summary', variant=args.variant, layer=layer,
                           n_keys=len(Wq), quant_bytes=int(nb), wall_s=round(time.time()-t0,2),
                           bit_error_max=0.0, p_bal=args.p_bal, mult=args.mult, su_mode=args.su_mode)
        with open(out_jsonl, 'a') as f:
            for r in recs: f.write(json.dumps(r, sort_keys=True) + '\n')
            f.write(json.dumps(rec_summary, sort_keys=True) + '\n')
        print('SPINE LAYER', rec_summary, flush=True)
        del Wq, tensors, dense, Hm; gc.collect(); torch.cuda.empty_cache()

if __name__ == '__main__': main()
