"""HF student phase: score an imprinted BF16 model against cached teacher logits.

Reuses the exact exp_opt1 windows/token IDs/vocab crop, so the result is paired
with the stock EXL3 2.0 bpw baseline (ppl 12.096 / kld 0.3116 at 20x1024).
"""
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent / "exp_opt1/work/eval/2.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    meta = json.load(open(CACHE / "meta.json"))
    vocab = meta["vocab_size"]
    rows = meta["rows"] if not a.limit else min(a.limit, meta["rows"])

    print(f"Loading {a.model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
    model.eval()
    dev = model.device
    res = []
    t0 = time.time()
    for i in range(rows):
        cached = torch.load(CACHE / f"teacher_{i:05d}.pt", map_location="cpu", weights_only=True)
        ids = cached["input_ids"].unsqueeze(0).to(dev)
        tlog = cached["logits"].float()
        with torch.inference_mode():
            slog = model(input_ids=ids, use_cache=False).logits[0, :-1, :vocab].float().cpu()
        assert slog.shape == tlog.shape, (slog.shape, tlog.shape)
        lp_s = torch.log_softmax(slog, -1)
        lp_t = torch.log_softmax(tlog, -1)
        tgt = cached["input_ids"][1:].long()
        kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
        nll_t = -lp_t.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_s = -lp_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        n = kl.numel()
        res.append(dict(window=i, tokens=n, kld_sum=float(kl.sum()),
                        nll_t_sum=float(nll_t.sum()), nll_s_sum=float(nll_s.sum())))
        print(f"window {i+1}/{rows} kld {kl.mean():.5f} "
              f"ppl_s {math.exp(nll_s.mean()):.4f} {round(time.time()-t0,1)}s", flush=True)

    nt = sum(r["tokens"] for r in res)
    out = {
        "model": str(a.model), "rows": rows, "n_tokens": nt,
        "wt2_kld_nats": sum(r["kld_sum"] for r in res) / nt,
        "wt2_teacher_ppl": math.exp(sum(r["nll_t_sum"] for r in res) / nt),
        "wt2_student_ppl": math.exp(sum(r["nll_s_sum"] for r in res) / nt),
        "per_window": res,
        "protocol": {k: meta.get(k) for k in ("dataset", "dataset_config", "split", "length",
                                            "rows", "window_mode", "window_offset")},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "per_window"}, indent=2), flush=True)


if __name__ == "__main__": main()
