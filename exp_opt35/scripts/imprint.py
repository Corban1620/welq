"""Build a BF16 model whose attention matrices are WELQ/EXL3 imprinted at 2 bpw.

Controlled comparison: the SAME 144 matrices (q/k/v/o of all 36 layers) are
replaced in both variants, so the effective bitrate is identical.  Only the
quantiser differs.  Weights are dequantised back to bf16 so a plain HF forward
measures pure reconstruction quality -- no custom inference kernel needed.
"""
from __future__ import annotations
import argparse, json, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from welq8_engine import lloyd, quantize_weight
from cslq import quantize as CQ

BASE = ROOT.parent / "exp_opt1"
SRC_DIR = BASE / "models/Qwen3-8B-BF16"
STATE = BASE / "work/baseline/bpw_2.0/ckpt/state.safetensors"
CK29 = ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"
SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj")


def module_keys():
    out = []
    for layer in range(36):
        for s in SUFFIXES:
            out.append(f"model.layers.{layer}.self_attn.{s}.weight")
    return out


def make_codebook(device="cuda"):
    ck = torch.load(str(CK29), map_location="cpu", weights_only=False)
    C = ck["codebook"].to(device).float()
    # Lloyd-refine on real L0 q_proj regularised weights (matches exp_opt34)
    from methods import harness as B3
    case = B3.load_case("L0")
    xr, _, _, _ = CQ.regularize(case.W)
    sample = xr[:256].reshape(-1, 8)[:120000].to(device)
    C = lloyd(C, sample, steps=24).half()
    return C


def get_H(f, i, rows=512):
    X = f.get_tensor(f"tensor.{i % 250}")[0, :rows].float()
    H = (X.T @ X) / X.shape[0]
    return (H + H.T) / 2


def exl3_quant(W, H, key):
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    device = torch.device("cuda:0")
    Hd = {"H": (H * W.shape[0]).contiguous().to(device), "packed": False, "n": W.shape[0],
          "first_key": key, "count": W.shape[0], "finalized": False,
          "num_total": W.numel(), "inf_nan": torch.zeros(2, dtype=torch.long, device=device),
          "device": device}
    qa = {"seed": 0, "K": 2, "devices": [0], "apply_out_scales": None, "mul1": True,
          "scaled_hessian": True, "key": key}
    torch.manual_seed(0)
    Wq, _, _ = quantize_exl3(W.to(device).contiguous(), Hd, qa,
                             return_weight_q=True, verbose=False)
    del Hd
    return Wq.float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("welq", "exl3"), required=True)
    ap.add_argument("--bpw", type=float, default=2.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for p in SRC_DIR.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, out / p.name)

    keys = module_keys()
    if a.limit: keys = keys[:a.limit]
    Cb = make_codebook() if a.method == "welq" else None
    t0 = time.time()
    done = {}
    with safe_open(str(STATE), framework="pt") as f:
        for shard in sorted(SRC_DIR.glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt") as sf:
                data = {k: sf.get_tensor(k) for k in sf.keys()}
                patched = 0
                for j, key in enumerate(keys):
                    if key not in data: continue
                    W = data[key].float().T.contiguous()   # HF (out,in) -> quantizer (in,out)
                    H = get_H(f, j + 1)
                    if a.method == "welq":
                        Wq = quantize_weight(W, H, Cb)
                    else:
                        Wq = exl3_quant(W, H, key)
                    data[key] = Wq.T.to(torch.bfloat16).contiguous()
                    patched += 1
                    done[key] = {"shape": list(W.shape),
                                 "mse": round(float((Wq - W).square().mean()), 6)}
                    if patched % 12 == 0:
                        print(f"{a.method} {patched}/{len(keys)} {key} "
                              f"{round(time.time()-t0,1)}s", flush=True)
                save_file(data, str(out / shard.name), metadata={"format": "pt"})
                del data
    (out / "imprint.json").write_text(json.dumps({
        "method": a.method, "bpw": a.bpw, "modules": done,
        "n_modules": len(done), "elapsed_s": round(time.time()-t0, 1)}, indent=2))
    print("DONE", a.method, len(done), "modules", round(time.time()-t0, 1), "s", flush=True)


if __name__ == "__main__": main()
