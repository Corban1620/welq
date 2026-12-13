"""DAD full-model sweep + paired 1024-context WikiText-2 PPL."""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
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
OUT = ROOT / "work/model_dad"


def windows(n):
    ids = json.load(open(CACHE / "meta.json"))["token_ids"]
    return [torch.tensor([w], dtype=torch.long) for w in ids[:n]]


def modules():
    out = []
    for l in range(36):
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((f"model.layers.{l}.self_attn.{s}", "attn"))
        for s in ("gate_proj", "up_proj", "down_proj"):
            out.append((f"model.layers.{l}.mlp.{s}", s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dither", type=float, default=1.0)
    ap.add_argument("--nwin", type=int, default=2)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix != ".safetensors": shutil.copy2(p, OUT / p.name)
    t0 = time.time()
    dev = "cuda:0"
    model = AutoModelForCausalLM.from_pretrained(str(SRC), dtype=torch.bfloat16,
                                                 device_map="auto", low_cpu_mem_usage=True)
    cap = capture(model, windows(a.nwin), dev)
    print("captured", len(cap), "modules", round(time.time()-t0,1), "s", flush=True)
    del model
    import gc; gc.collect()
    torch.cuda.empty_cache()
    ck = torch.load(str(ROOT.parent / "exp_opt35/work/adaptive_codebooks_fast.pt"),
                    map_location="cpu", weights_only=False)
    Cb, Cr, Cd = ck["Cb"].to(dev), ck["Cr"].to(dev), ck["Cd"].to(dev)
    mods = modules(); done = {}
    for shard in sorted(SRC.glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt") as sf:
            data = {k: sf.get_tensor(k) for k in sf.keys()}
            n = 0
            for key, kind in mods:
                wkey = key + ".weight"
                if wkey not in data: continue
                W = data[wkey].float().contiguous()
                X = cap[key].float()                       # this module's live input
                Hx_src = X
                if kind in ("gate_proj", "up_proj"):
                    Hx_src = cap["model.layers.0.mlp.down_proj"].float()
                elif kind == "down_proj":
                    Hx_src = cap["model.layers.0.self_attn.q_proj"].float()
                elif ".k_proj" in key or ".v_proj" in key:
                    Hx_src = X[:, :1024]                   # match 1024 output rows
                H = (Hx_src.T @ Hx_src) / Hx_src.shape[0]; H = (H + H.T) / 2
                Cbase = Cd if kind == "down_proj" else Cb
                Cres = Cr if kind == "attn" else None
                Q = quantize_weight(W, H, Cbase, Cres, device=dev)
                Wq, st = affine_warp(W, Q, X, a.dither)
                data[wkey] = Wq.to(torch.bfloat16).contiguous()
                done[wkey] = dict(kind=kind, mse=round(float((Wq-W).square().mean()),6), **st)
                n += 1
            save_file(data, str(OUT / shard.name), metadata={"format": "pt"})
            print("shard", shard.name[-12:], "patched", n, round(time.time()-t0,1), "s", flush=True)
    (OUT / "imprint.json").write_text(json.dumps(dict(
        dither=a.dither, windows=a.nwin, modules=done,
        elapsed_s=round(time.time()-t0,1)), indent=2))
    print("DONE", len(done), round(time.time()-t0,1), "s", flush=True)


if __name__ == "__main__": main()
