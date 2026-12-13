"""Capture down_proj input Hessians (12288-dim) with forward hooks on BF16 model.

Only these are missing from the EXL3 captured state (all other linears see the
4096-dim hidden state already stored there).  Accumulators are fp16 on CPU.
"""
from __future__ import annotations
import sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "exp_opt1"
IDS = BASE / "work/baseline/bpw_2.0/ckpt/original_input_ids.safetensors"
OUT = ROOT / "work/downproj_H.pt"


def main():
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(BASE / "models/Qwen3-8B-BF16"), torch_dtype=torch.bfloat16,
        device_map="auto", low_cpu_mem_usage=True)
    model.eval()
    acc = {}
    handles = []
    for name, mod in model.named_modules():
        if name.endswith("mlp.down_proj") and isinstance(mod, torch.nn.Linear):
            h = torch.zeros(mod.in_features, mod.in_features, dtype=torch.float16)
            acc[name] = h
            def hook(m, inp, out, key=name):
                x = inp[0].detach().float()
                if x.ndim == 3: x = x.reshape(-1, x.shape[-1])
                x = x.cpu()
                acc[key].add_((x.T @ x).to(torch.float16))
            handles.append(mod.register_forward_hook(hook))
    print("hooks", len(acc), "load", round(time.time()-t0,1), flush=True)
    with safe_open(str(IDS), framework="pt") as f:
        keys = sorted(f.keys(), key=lambda s: int(s.split(".")[1]))[:2]
        for i, k in enumerate(keys):
            ids = f.get_tensor(k).to(model.device)
            with torch.inference_mode():
                model(input_ids=ids, use_cache=False)
            print("seq", i, "done", round(time.time()-t0,1), flush=True)
    for h in handles: h.remove()
    torch.save({"H": acc, "n_sequences": len(keys)}, str(OUT))
    print("saved", OUT, len(acc), round(time.time()-t0,1), flush=True)


if __name__ == "__main__": main()
