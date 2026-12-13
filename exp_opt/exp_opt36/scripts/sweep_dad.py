"""30-generation DAD parameter sweep on L0 q_proj with live activations."""
from __future__ import annotations
import json, random, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3"), str(ROOT.parent / "exp_opt35/scripts")):
    if p not in sys.path: sys.path.insert(0, p)
from dad import capture, affine_warp
from welq4_engine import quantize_weight
from methods import harness as B3

SRC = ROOT.parent / "exp_opt1/models/Qwen3-8B-BF16"
CACHE = ROOT.parent / "exp_opt1/work/eval/2.0"


def main():
    ids = json.load(open(CACHE / "meta.json"))["token_ids"][0]
    case = B3.load_case("L0")
    dev = "cuda:0"
    model = AutoModelForCausalLM.from_pretrained(str(SRC), dtype=torch.bfloat16,
                                                 device_map="auto", low_cpu_mem_usage=True)
    cap = capture(model, [torch.tensor([ids], dtype=torch.long)])
    del model; torch.cuda.empty_cache()
    X = cap["model.layers.0.self_attn.q_proj"].float()
    H = (X.T @ X) / X.shape[0]; H = (H + H.T) / 2
    ck = torch.load(str(ROOT.parent / "exp_opt35/work/adaptive_codebooks_fast.pt"),
                    map_location="cpu", weights_only=False)
    Cb, Cr = ck["Cb"].to(dev), ck["Cr"].to(dev)
    best = (-1e9, None); t0 = time.time(); log = []
    for g in range(30):
        dither = round(random.uniform(0.8, 1.2), 4)
        fb = round(random.uniform(1.0, 1.5), 4)
        alpha = round(random.uniform(0.1, 0.3), 4)
        Q = quantize_weight(case.W.contiguous(), H, Cb, Cr, fb=fb, alpha=alpha, device=dev)
        Wq, _ = affine_warp(case.W.contiguous(), Q, X, dither)
        sc = B3.score(case, Wq)["h_sqnr_db"]
        if sc > best[0]: best = (sc, dict(dither=dither, fb=fb, alpha=alpha))
        log.append(dict(gen=g, sqnr=round(sc,3), dither=dither, fb=fb, alpha=alpha))
        print(f"gen {g:02d} {sc:7.3f} best {best[0]:7.3f} dither {dither} fb {fb} a {alpha}", flush=True)
    out = dict(best=best, log=log, elapsed_s=round(time.time()-t0,1))
    (ROOT / "results/sweep.json").write_text(json.dumps(out, indent=2))
    print("BEST", best, flush=True)


if __name__ == "__main__": main()
