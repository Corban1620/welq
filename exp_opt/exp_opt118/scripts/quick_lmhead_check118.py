"""exp118 Step2.1 quick v118 + BF16 lm_head vs INT6 lm_head check on cached smoke hidden states.

Uses fused GPU scoring against cached fp16 teacher logprobs (same math as the eval harness:
q logprobs rounded through fp16; teacher fp16 rows renormalized by logsumexp in fp32; KL/Top-1/PPL
accumulated in fp32). This avoids slow CPU accumulation of full [tokens, vocab] logprob matrices.
"""
from __future__ import annotations
import sys, json, time, math, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt118/scripts')); sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt117/scripts'))
import numpy as np, torch
from safetensors import safe_open
from welq.eval.chat_kl_bench import load_manifest, select_convs, load_input_cache, DOMAINS, DEFAULT_MANIFEST
from eval_packed118 import IN_SMOKE, TC_SMOKE, BASE
from packed118 import CKPT, WORK, RES
from qwen4_packed118 import decode_lm_head_int6

@torch.inference_mode()
def score_hidden(encoded, hidden_by_id, Wlm, dev='cuda:0', chunk=512):
    t0 = time.time()
    acc = {d: dict(tokens=0, kl_sum=0.0, nll_teacher=0.0, nll_quant=0.0, top1=0) for d in DOMAINS}
    Wt = Wlm.t()
    for item in encoded:
        c = item['conv']; cid = c['id']; dom = c['domain']; tpos = item['tpos']; ids = item['ids']; nt = len(tpos)
        x = hidden_by_id[cid].to(device=dev, dtype=torch.bfloat16)
        tgt = torch.tensor([ids[p] for p in tpos], dtype=torch.long, device=dev)
        t_np = np.load(Path(TC_SMOKE) / f'{cid}.npy', mmap_mode='r')
        assert t_np.shape[0] == nt, (cid, t_np.shape, nt)
        d = acc[dom]
        for a in range(0, nt, chunk):
            b = min(nt, a + chunk)
            logits = (x[a:b] @ Wt).float()
            ql = torch.log_softmax(logits, dim=-1).to(torch.float16).float()
            del logits
            tl = torch.from_numpy(np.asarray(t_np[a:b]).astype(np.float16).copy()).to(device=dev, dtype=torch.float32)
            tl = tl - torch.logsumexp(tl, dim=1, keepdim=True)
            tp = torch.exp(tl)
            tt = tgt[a:b]
            kl = float((tp * (tl - ql)).sum().item())
            nll_t = float(-tl.gather(1, tt.unsqueeze(1)).sum().item())
            nll_q = float(-ql.gather(1, tt.unsqueeze(1)).sum().item())
            top1 = int((ql.argmax(-1) == tl.argmax(-1)).sum().item())
            d['tokens'] += b - a; d['kl_sum'] += kl; d['nll_teacher'] += nll_t; d['nll_quant'] += nll_q; d['top1'] += top1
            del ql, tl, tp, tt
        del x, tgt
        torch.cuda.empty_cache()
    per_domain = []
    for dom in DOMAINS:
        d = acc[dom]
        if d['tokens'] == 0: continue
        bf = math.exp(d['nll_teacher']/d['tokens']); q = math.exp(d['nll_quant']/d['tokens'])
        per_domain.append(dict(domain=dom, assistant_tokens=d['tokens'], bf16_ppl=bf, quant_ppl=q,
                               delta_ppl_pct=100.0*(q/bf-1.0), kl_nats_per_token=d['kl_sum']/d['tokens'],
                               top1_agreement_pct=100.0*d['top1']/d['tokens']))
    toks = sum(d['tokens'] for d in acc.values())
    kl_sum = sum(d['kl_sum'] for d in acc.values()); nll_t = sum(d['nll_teacher'] for d in acc.values())
    nll_q = sum(d['nll_quant'] for d in acc.values()); top1 = sum(d['top1'] for d in acc.values())
    overall = dict(assistant_tokens=toks, bf16_ppl=math.exp(nll_t/toks), quant_ppl=math.exp(nll_q/toks),
                   delta_ppl_pct=100.0*(math.exp(nll_q/toks)/math.exp(nll_t/toks)-1.0),
                   kl_nats_per_token=kl_sum/toks, top1_agreement_pct=100.0*top1/toks)
    del Wt
    return per_domain, overall, round(time.time()-t0, 2)

@torch.inference_mode()
def main():
    m, convs, df = load_manifest(DEFAULT_MANIFEST, None)
    sel = select_convs(m, convs, smoke=True)
    raw_in, encoded = load_input_cache(str(IN_SMOKE), sel)
    hd = torch.load(str(WORK / 'hidden_smoke_welq118.pt'), map_location='cpu', weights_only=False)['hidden']
    idx = json.load(open(BASE/'model.safetensors.index.json')); wm = idx['weight_map']
    with safe_open(str(BASE/wm['lm_head.weight']), framework='pt', device='cpu') as fh:
        Wbf = fh.get_tensor('lm_head.weight').to(device='cuda:0', dtype=torch.bfloat16)
    t_all = time.time()
    pd_bf, ov_bf, w_bf = score_hidden(encoded, hd, Wbf)
    del Wbf; gc.collect(); torch.cuda.empty_cache()
    Wint = decode_lm_head_int6(CKPT, device='cuda:0', dtype=torch.bfloat16)
    pd_in, ov_in, w_in = score_hidden(encoded, hd, Wint)
    del Wint; gc.collect(); torch.cuda.empty_cache()
    total = time.time() - t_all
    meta = json.load(open(CKPT/'lm_head_meta.json'))
    dkl = abs(ov_in['kl_nats_per_token'] - ov_bf['kl_nats_per_token'])
    dtop = ov_bf['top1_agreement_pct'] - ov_in['top1_agreement_pct']
    rec_bf = dict(kind='lmhead_check118', model='v118_bf16_lmhead', overall=ov_bf, per_domain=pd_bf,
                  score_wall_s=w_bf, lmhead_bytes=1017118720, score_method='gpu_fused_fp16_qlogprobs')
    rec_in = dict(kind='lmhead_check118', model='v118_int6_lmhead', overall=ov_in, per_domain=pd_in,
                  score_wall_s=w_in, lmhead_bytes=int(meta['file_bytes']),
                  delta_kl_vs_bf16_lmhead=dkl, delta_top1_pp_vs_bf16_lmhead=dtop,
                  score_method='gpu_fused_fp16_qlogprobs')
    summary = dict(kind='lmhead_check_summary118', total_wall_s=round(total, 2), at_most_30s=bool(total <= 30.0),
                   delta_kl=float(dkl), delta_top1_pp=float(dtop),
                   v118_bf16_lmhead=ov_bf, v118_int6_lmhead=ov_in)
    with open(RES / 'lmhead_check118.jsonl', 'w') as f:
        for r in (rec_bf, rec_in, summary): f.write(json.dumps(r, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=1, sort_keys=True))
if __name__ == '__main__': main()
