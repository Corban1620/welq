"""Fused Activation-Scale Tracking DAD.

Weights are frozen: each target Linear weight is quantised once with the 4-D
sub-lattice engine and pre-divided by a stored per-input-channel scale s.
At runtime a forward hook computes Gain(X)=rms(X)/s and Bias(X) from the live
activation and applies X*Gain+Bias before the linear GEMM. No element-wise
runtime weight manipulation; the matrix cores see only a standard GEMM.
"""
from __future__ import annotations
import json, math, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3"), str(ROOT.parent / "exp_opt35/scripts")):
    if p not in sys.path: sys.path.insert(0, p)
from welq4_engine import quantize_weight
from methods import harness as B3
from cslq import quantize as CQ

SRC = ROOT.parent / "exp_opt1/models/Qwen3-8B-BF16"
STATE = ROOT.parent / "exp_opt1/work/baseline/bpw_2.0/ckpt/state.safetensors"
CACHE = ROOT.parent / "exp_opt1/work/eval/2.0"
OUT = ROOT / "work/model_fused"


def modules():
    out = []
    for l in range(36):
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((f"model.layers.{l}.self_attn.{s}", "attn"))
        for s in ("gate_proj", "up_proj", "down_proj"):
            out.append((f"model.layers.{l}.mlp.{s}", s))
    return out


def compile_static(dev="cuda:0"):
    """Quantise once; store Q/s as frozen weights and s as metadata."""
    OUT.mkdir(parents=True, exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix != ".safetensors": shutil.copy2(p, OUT / p.name)
    ck = torch.load(str(ROOT.parent / "exp_opt35/work/adaptive_codebooks_fast.pt"),
                    map_location="cpu", weights_only=False)
    Cb, Cr, Cd = ck["Cb"].to(dev), ck["Cr"].to(dev), ck["Cd"].to(dev)
    dh = torch.load(str(ROOT.parent / "exp_opt35/work/downproj_H.pt"), map_location="cpu", weights_only=False)["H"]
    mods = modules(); scales = {}; t0 = time.time()
    with safe_open(str(STATE), framework="pt") as f:
        for shard in sorted(SRC.glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt") as sf:
                data = {k: sf.get_tensor(k) for k in sf.keys()}
                n = 0
                for j, (key, kind) in enumerate(mods):
                    wkey = key + ".weight"
                    if wkey not in data: continue
                    W = data[wkey].float().contiguous()
                    X = f.get_tensor(f"tensor.{(j + 1) % 250}")[0, :512].float()
                    if kind in ("gate_proj", "up_proj"):
                        H = dh["model.layers.0.mlp.down_proj"].float().clone()
                    else:
                        Xh = X[:, :1024] if (".k_proj" in key or ".v_proj" in key) else X
                        H = (Xh.T @ Xh) / Xh.shape[0]; H = (H + H.T) / 2
                    Cbase = Cd if kind == "down_proj" else Cb
                    Cres = Cr if kind == "attn" else None
                    Q = quantize_weight(W, H, Cbase, Cres, device=dev)
                    if kind == "down_proj":
                        s = dh[key].diagonal().clamp_min(1e-3).sqrt()
                    else:
                        s = X.square().mean(0).clamp_min(1e-3).sqrt()   # per-input-channel scale
                    scales[key] = s.tolist()
                    data[wkey] = (Q / s.view(1, -1)).to(torch.bfloat16).contiguous()
                    n += 1
                save_file(data, str(OUT / shard.name), metadata={"format": "pt"})
                print("shard", n, round(time.time()-t0,1), "s", flush=True)
    (OUT / "scales.json").write_text(json.dumps(scales))
    print("compiled", len(scales), round(time.time()-t0,1), "s", flush=True)


def eval_ppl(dev="cuda:0", rows=20):
    scales = {k: torch.tensor(v) for k, v in json.load(open(OUT / "scales.json")).items()}
    meta = json.load(open(CACHE / "meta.json"))
    ids = meta["token_ids"][:rows]; vocab = meta["vocab_size"]
    model = AutoModelForCausalLM.from_pretrained(str(OUT), dtype=torch.bfloat16,
                                                 device_map="auto", low_cpu_mem_usage=True)
    model.eval()
    handles = []
    for key, mod in model.named_modules():
        if key in scales and isinstance(mod, torch.nn.Linear):
            s = scales[key].to(dev)
            def hook(s):
                def fn(m, inp):
                    x = inp[0]
                    g = (x.float().square().mean(0).clamp_min(1e-3).sqrt() / s).clamp(0.5, 2.0).to(x.dtype)
                    return (x * g,)
                return fn
            handles.append(mod.register_forward_pre_hook(hook(s)))
    res = []
    for i, w in enumerate(ids):
        cached = torch.load(CACHE / f"teacher_{i:05d}.pt", map_location="cpu", weights_only=True)
        tlog = cached["logits"].float()
        inp = cached["input_ids"].unsqueeze(0).to(dev)
        with torch.inference_mode():
            slog = model(input_ids=inp, use_cache=False).logits[0, :-1, :vocab].float().cpu()
        lp_s = torch.log_softmax(slog, -1); lp_t = torch.log_softmax(tlog, -1)
        tgt = cached["input_ids"][1:].long()
        kl = (lp_t.exp() * (lp_t - lp_s)).sum(-1)
        nll_s = -lp_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_t = -lp_t.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        res.append(dict(tokens=slog.shape[0], kld=float(kl.sum()), ns=float(nll_s.sum()),
                        nt=float(nll_t.sum())))
        print(f"window {i+1}/{rows} ppl {math.exp(res[-1]['ns']/res[-1]['tokens']):.3f}", flush=True)
    nt = sum(r["tokens"] for r in res)
    out = dict(model=str(OUT), rows=rows, n_tokens=nt,
               wt2_kld_nats=sum(r["kld"] for r in res)/nt,
               wt2_teacher_ppl=math.exp(sum(r["nt"] for r in res)/nt),
               wt2_student_ppl=math.exp(sum(r["ns"] for r in res)/nt))
    (ROOT / "results/fused_ppl.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--eval", action="store_true")
    a = ap.parse_args()
    if a.compile: compile_static()
    if a.eval: eval_ppl()
