"""exp116 per-layer output SQNR/RMS% vs BF16 teacher for an override dir (cal batch)."""
from __future__ import annotations
import sys, os, json, time, argparse, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.modeling_qwen4_moe import create_compression_mask, create_recurrent_attention_mask
from welq.models.qwen4_stream import Qwen4StreamModel
EXP = ROOT / 'exp_opt/exp_opt116'; WORK = EXP / 'work'; RES = EXP / 'results'
BASE = next((ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots').iterdir())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True)
    ap.add_argument('--override-dir', required=True)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--out', default=str(RES / 'step2_layer_sqnr116.jsonl'))
    ap.add_argument('--compact-engram', default=str(ROOT / 'exp_opt/exp_opt115/work/engram_compact115'))
    args = ap.parse_args()
    t0 = time.time(); dev = 'cuda:0'
    tokens = torch.load(str(ROOT / 'exp_opt/exp_opt115/work/cal256_qwen4.pt'), weights_only=False)['tokens'].long()[:args.bs]
    model = Qwen4StreamModel(str(BASE), device=dev, dtype=torch.bfloat16, max_layers=4,
                             compact_engram_dir=args.compact_engram)
    idx = json.load(open(BASE / 'model.safetensors.index.json')); wm = idx['weight_map']
    k = 'model.language_model.embed_tokens.weight'
    with safe_open(str(BASE / wm[k]), framework='pt', device='cpu') as fh:
        Wemb = fh.get_tensor(k).to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        h = torch.nn.functional.embedding(tokens.to(dev), Wemb).repeat(1, 1, model.config.hc_count).contiguous()
    del Wemb
    B, T = tokens.shape
    am = torch.ones((B, T), dtype=torch.long, device=dev)
    dummy = torch.empty((B, T, model.config.hidden_size), dtype=torch.bfloat16, device=dev)
    pos = model.rotary_emb(dummy, torch.arange(T, device=dev).view(1, 1, -1).expand(4, B, -1)[1:])
    conv_mask = create_recurrent_attention_mask(config=model.config, inputs_embeds=dummy, attention_mask=am, cache=None)
    comp_mask = create_compression_mask(config=model.config, inputs_embeds=dummy, attention_mask=am, cache=None)
    ids = tokens.to(dev)
    h_ref = h.clone(); h_q = h.clone(); recs = []
    for li in range(4):
        model.override_dir = None
        lr = model._make_layer(li)
        model.override_dir = Path(args.override_dir)
        lq = model._make_layer(li)
        with torch.no_grad():
            out_r = lr(h_ref, position_embeddings=pos, attention_mask=comp_mask, conv_mask=conv_mask, cache=None, ple_input_ids=ids)
            out_q = lq(h_q, position_embeddings=pos, attention_mask=comp_mask, conv_mask=conv_mask, cache=None, ple_input_ids=ids)
        orf = out_r.float(); oqf = out_q.float()
        sig = float(orf.square().sum()); err = float((oqf - orf).square().sum())
        sqnr = 10.0 * np.log10(sig / max(err, 1e-30)); rms = 100.0 * np.sqrt(err / max(sig, 1e-30))
        maxd = float((oqf - orf).abs().max())
        rec = dict(kind='layer_output_sqnr', mode=args.label, layer=li, bs=B, tokens=int(B * T),
                   signal_sq_sum=sig, error_sq_sum=err, sqnr_db=round(float(sqnr), 4),
                   rms_pct=round(float(rms), 4), max_abs_diff=round(maxd, 6), wall_s=round(time.time() - t0, 1))
        recs.append(rec); print(rec, flush=True)
        h_ref = out_r; h_q = out_q
        del lr, lq, orf, oqf; gc.collect(); torch.cuda.empty_cache()
    # replace previous same-label rows if rerun
    p = Path(args.out)
    old = []
    if p.exists():
        old = [json.loads(l) for l in open(p) if l.strip() and json.loads(l).get('mode') != args.label]
    with open(p, 'w') as f:
        for r in old + recs:
            f.write(json.dumps(r, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
