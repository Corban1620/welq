"""exp126 Step3 compare: bf16 vs fp8 ctx=2048 logits cos, KV cache cos, and /32 greedy."""
import argparse, json
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'exp_opt/exp_opt126/results/step3_kv126.jsonl'

def relcos(a, b):
    a = a.float().reshape(-1); b = b.float().reshape(-1)
    dot = na = nb = d2 = 0.0; mx = 0.0
    step = 1 << 20
    for i in range(0, a.numel(), step):
        x = a[i:i + step].double(); y = b[i:i + step].double()
        dot += float((x * y).sum()); na += float((x * x).sum()); nb += float((y * y).sum())
        d = x - y; d2 += float((d * d).sum()); mx = max(mx, float(d.abs().max()))
    cos = 1.0 if mx == 0.0 else min(1.0, max(-1.0, dot / ((na ** 0.5) * (nb ** 0.5) + 1e-300)))
    return ((d2 / (nb + 1e-30)) ** 0.5, cos, mx)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bf16', required=True); ap.add_argument('--fp8', required=True)
    ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args()
    b = torch.load(args.bf16, weights_only=False); f = torch.load(args.fp8, weights_only=False)
    rl, cl, mx = relcos(f['logits'], b['logits'])
    per_step = [relcos(f['step_logits'][i], b['step_logits'][i]) for i in range(len(b['step_logits']))]
    kr, kc, km = relcos(f['kv_cache_f16'], b['kv_cache_f16'])
    match = sum(int(x == y) for x, y in zip(b['toks'], f['toks']))
    rec = dict(kind='step3_kv_compare126', ckpt='v125', ctx=int(b['ctx']), kv_a='bf16', kv_b='fp8',
               cos_ctx_logits=cl, rel_ctx_logits=rl, max_abs_ctx_logits=mx,
               cos_first_step=per_step[0][1], rel_first_step=per_step[0][0],
               cos_last_step=per_step[-1][1], cos_min_step=min(x[1] for x in per_step),
               greedy_match=match, greedy_total=len(b['toks']),
               kv_cache_cos=kc, kv_cache_rel=kr, kv_cache_max_abs=km,
               argmax_ctx_match=bool(b['argmax_ctx'] == f['argmax_ctx']),
               prefill_s_bf16=round(b['prefill_s'], 4), prefill_s_fp8=round(f['prefill_s'], 4),
               peak_alloc_bf16=round(b['peak_alloc_gib'], 4), peak_alloc_fp8=round(f['peak_alloc_gib'], 4),
               pass_cos_ctx=bool(cl >= 0.9995), pass_cos_first=bool(per_step[0][1] >= 0.9995),
               pass_kv_cache_cos=bool(kc >= 0.9995), pass_greedy=bool(match >= 30),
               gen_bf16=b['toks'], gen_fp8=f['toks'])
    with open(args.out, 'a') as fh: fh.write(json.dumps(rec, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in rec.items() if k not in ('gen_bf16', 'gen_fp8')}, sort_keys=True))

if __name__ == '__main__':
    main()
