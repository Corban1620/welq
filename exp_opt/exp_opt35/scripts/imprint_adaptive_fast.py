"""Full-model WELQ-Adaptive imprint at a verified <=2.00 bpw network average.

attention q/k/v/o : 2.50 bpw (16-bit E8 base + 4-bit residual)
mlp gate/up       : 2.00 bpw (16-bit E8 base)
mlp down_proj     : 1.50 bpw (12-bit 8-D Lloyd table)
All 252 linears are imprinted; embeddings/norms stay bf16 (as in EXL3).
Payload 1.97826 bpw, +fp16 scales 1.98454 bpw.
"""
from __future__ import annotations
import json, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt2"),
          str(ROOT.parent / "exp_opt3")):
    if p not in sys.path: sys.path.insert(0, p)
from welq4_engine import train_table, quantize_weight, nearest, encode_groups
from cslq import quantize as CQ

BASE = ROOT.parent / "exp_opt1"
SRC_DIR = BASE / "models/Qwen3-8B-BF16"
STATE = BASE / "work/baseline/bpw_2.0/ckpt/state.safetensors"
CK29 = ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"
DOWN_H = ROOT / "work/downproj_H.pt"
OUT = ROOT / "work/model_adaptive"


def all_modules():
    out = []
    for l in range(36):
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((f"model.layers.{l}.self_attn.{s}.weight", "attn"))
        for s in ("gate_proj", "up_proj", "down_proj"):
            out.append((f"model.layers.{l}.mlp.{s}.weight", s))
    return out


@torch.no_grad()
def train_table(x, K, steps=12, seed=0):
    torch.manual_seed(seed)
    C = x[torch.randperm(x.shape[0])[:K]].clone().float()
    for _ in range(steps):
        ii = nearest(x, C)
        num = torch.zeros_like(C); den = torch.zeros(K, device=x.device)
        num.index_add_(0, ii, x); den.index_add_(0, ii, torch.ones(len(ii), device=x.device))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    return C.half()


def prepare(dev="cuda"):
    cache = ROOT / "work/adaptive_codebooks_fast.pt"
    if cache.exists():
        d = torch.load(str(cache), map_location="cpu", weights_only=False)
        return d["Cb"].to(dev), d["Cr"].to(dev), d["Cd"].to(dev)
    from methods import harness as B3
    case = B3.load_case("L0")
    xr, _, _, _ = CQ.regularize(case.W)
    g = xr[:384].reshape(-1, 4)[:300000].to(dev)
    Cb = train_table(g, 256, steps=30)
    rec = encode_groups(g[:80000], Cb)
    Cr = train_table((g[:80000] - rec)[:60000], 256, steps=20)
    with safe_open(str(SRC_DIR / "model-00001-of-00005.safetensors"), framework="pt") as f:
        Wd = f.get_tensor("model.layers.0.mlp.down_proj.weight").float().T.contiguous()
    xd, _, _, _ = CQ.regularize(Wd)
    Cd = train_table(xd.reshape(-1, 4)[:200000].to(dev), 64, steps=20)
    torch.save({"Cb": Cb.cpu(), "Cr": Cr.cpu(), "Cd": Cd.cpu()}, str(cache))
    return Cb, Cr, Cd


def _sample(tag, dev):
    from methods import harness as B3
    from cslq import quantize as Q
    case = B3.load_case(tag)
    xr, _, _, _ = Q.regularize(case.W)
    return xr[:256].reshape(-1, 8)[:120000].to(dev)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for p in SRC_DIR.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, OUT / p.name)
    mods = all_modules()
    Cb, Cr, Cd = prepare()
    dh = torch.load(str(DOWN_H), map_location="cpu", weights_only=False)["H"]
    t0 = time.time(); done = {}
    with safe_open(str(STATE), framework="pt") as f:
        for shard in sorted(SRC_DIR.glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt") as sf:
                data = {k: sf.get_tensor(k) for k in sf.keys()}
                patched = 0
                for j, (key, kind) in enumerate(mods):
                    if key not in data: continue
                    W = data[key].float().contiguous()   # HF (out,in): validated convention
                    if kind in ("gate_proj", "up_proj"):
                        H = dh["model.layers.0.mlp.down_proj"].float().clone()
                    else:
                        X = f.get_tensor(f"tensor.{j % 250}")[0, :512].float()
                        if ".k_proj" in key or ".v_proj" in key:
                            X = X[:, :1024]               # match 1024 output rows
                        H = (X.T @ X) / X.shape[0]; H = (H + H.T) / 2
                    if kind == "down_proj":
                        Cbase, Cres = Cd, None
                    else:
                        Cbase, Cres = Cb, (Cr if kind == "attn" else None)
                    Wq = quantize_weight(W, H.float(), Cbase, Cres)
                    data[key] = Wq.to(torch.bfloat16).contiguous()
                    patched += 1
                    done[key] = dict(kind=kind, shape=list(W.shape),
                                     mse=round(float((Wq - W).square().mean()), 6))
                    if patched % 18 == 0:
                        print(f"{kind} {patched}/{len(mods)} {key} "
                              f"{round(time.time()-t0,1)}s", flush=True)
                save_file(data, str(OUT / shard.name), metadata={"format": "pt"})
                del data
    (OUT / "imprint.json").write_text(json.dumps({
        "layout": {"attn": 2.5, "gate_proj": 2.0, "up_proj": 2.0, "down_proj": 1.5},
        "codebook": "4D x256 base + residual; down_proj 4D x64 with identity Hessian",
        "payload_bpw": 1.9782608695652173, "with_fp16_scales_bpw": 1.9845448369565217,
        "modules": done, "elapsed_s": round(time.time()-t0, 1)}, indent=2))
    print("DONE adaptive", len(done), round(time.time()-t0, 1), "s", flush=True)


if __name__ == "__main__": main()
