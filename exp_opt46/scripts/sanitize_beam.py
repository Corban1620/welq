"""exp_opt37 sanitisation: uniform 2.00 bpw, fb=1.0, alpha=0.0.

Clean baseline intended to isolate whether the earlier perplexity collapse
was caused by over-unity feedback / cross-lane diffusion / 1.5 bpw down_proj.

Design choices (deliberately boring):
  * 4 position-specific 4-D sub-lattice tables (4 x 256 x 4 floats = 4096
    floats, 16 KiB in fp32 / 8 KiB in fp16), 8 bits per 4 weights = 2.00 bpw
    payload on every linear matrix.  No residual stage, no wave scan.
  * fb = 1.0 (standard block-LDLQ feedback), alpha = 0.0 (no diffusion).
  * Hessians are captured fresh from the BF16 source on one calibration
    sequence (original_input_ids tensor.0), per-module input activations,
    subsampled to 512 rows.  No stale/misindexed captured state.
  * Quantisation is done in engine orientation W_t = W_hf.T with
    H over the input dimension, then transposed back for HF storage.
  * Per-module raw RMS error, H-SQNR and KL-proxy are logged.
"""
from __future__ import annotations
import argparse, gc, json, math, shutil, sys, time
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT.parent / "exp_opt35/scripts"),
          str(ROOT.parent / "exp_opt2"), str(ROOT.parent / "exp_opt3"),
          str(ROOT.parent / "exp_opt28/scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from cslq import quantize as CQ
from convert_welq_adaptive import regularize_gpu
from welq4_engine import refit_gpu

BASE = ROOT.parent / "exp_opt1"
SRC = BASE / "models/Qwen3-8B-BF16"
CAL_IDS = BASE / "work/baseline/bpw_2.0/ckpt/original_input_ids.safetensors"
SENS = ROOT.parent / "exp_opt2/work/sensitivity.pt"
OUT = ROOT / "work/model_beam"
CB_CACHE = ROOT / "work/codebook8_refined.pt"
CK29 = ROOT.parent / "exp_opt29/work/e8_checkpoint.pt"
FB, ALPHA = 1.0, 0.0
SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def modules():
    out = []
    for layer in range(36):
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((f"model.layers.{layer}.self_attn.{s}", "attn"))
        for s in ("gate_proj", "up_proj", "down_proj"):
            out.append((f"model.layers.{layer}.mlp.{s}", s))
    return out


@torch.no_grad()
def capture_activations(dev="cuda:0", rows=512):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(SRC), dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
    model.eval()
    cap = {}
    handles = []

    def make_hook(key):
        def hook(mod, inp, out):
            x = inp[0].detach()
            if x.ndim == 3:
                x = x[0]
            idx = torch.linspace(0, x.shape[0] - 1, steps=min(rows, x.shape[0])).long()
            cap[key] = x[idx].float().cpu()
        return hook

    for key, mod in model.named_modules():
        if key.endswith(SUFFIXES) and isinstance(mod, torch.nn.Linear):
            handles.append(mod.register_forward_hook(make_hook(key)))
    with safe_open(str(CAL_IDS), framework="pt") as f:
        ids = f.get_tensor("tensor.0").to(dev)
    with torch.inference_mode():
        model.model(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return cap


def make_search(C):
    Cf = C.float()
    return (Cf.half().T.contiguous(), (Cf.square().sum(-1) * 0.5).half())


@torch.no_grad()
def nearest8(x, C, search=None, chunk=8192, tile=16384):
    """Exact-equivalent nearest-centroid search by max score x.c - |c|^2/2.

    Tiled over the 65,536-entry codebook; fp16 scores agree with fp32 on
    >99% of regularised groups with identical MSE (profiled in exp38).
    """
    Cth, cnh = search if search is not None else make_search(C)
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for s0 in range(0, x.shape[0], chunk):
        xb = x[s0:s0 + chunk].half()
        best = None; bi = None
        for t in range(0, C.shape[0], tile):
            sc = torch.mm(xb, Cth[:, t:t + tile]) - cnh[None, t:t + tile]
            v, j = sc.max(-1)
            if best is None:
                best, bi = v, t + j
            else:
                m = v > best
                best = torch.where(m, v, best)
                bi = torch.where(m, t + j, bi)
        idx[s0:s0 + chunk] = bi
    return idx


@torch.no_grad()
def topk_search(x, C, search, K, chunk=4096):
    Cth, cnh = search
    idx = torch.empty(x.shape[0], K, dtype=torch.int64, device=x.device)
    for s0 in range(0, x.shape[0], chunk):
        xb = x[s0:s0 + chunk].half()
        sc = torch.mm(xb, Cth) - cnh[None, :]
        idx[s0:s0 + chunk] = sc.topk(K, dim=1).indices
    return idx


@torch.no_grad()
def encode8_beam(rows, C, search, L, i0, kk, H=4, B=4, K=4):
    """Multi-block beam over rows within each column-group.

    Horizon H propagates candidate error into the next H row-blocks;
    beam B keeps the B lowest partial-cost paths over the 16 rows of the
    current block; only the root (current) block is committed.
    """
    k, n = rows.shape
    G = n // 8
    T = rows.reshape(k, G, 8).permute(1, 0, 2).contiguous()
    idx = topk_search(T.reshape(-1, 8), C, search, K)
    Cand = C[idx].float().reshape(G, k, K, 8)
    E = T.unsqueeze(2) - Cand
    Ms = []
    for h in range(1, H + 1):
        if i0 + 16 * h < kk:
            Ms.append(L[i0 + 16 * h:i0 + 16 * (h + 1), i0:i0 + 16].T)
        else:
            Ms.append(torch.zeros(k, k, device=rows.device))
    ps = [torch.zeros(G, B, k, 8, device=rows.device) for _ in Ms]
    choices = torch.full((G, B, k), -1, dtype=torch.int64, device=rows.device)
    gidx = torch.arange(G, device=rows.device).view(-1, 1)
    vals = torch.zeros(G, B, device=rows.device)
    for r in range(k):
        e = E[:, r]                                              # (G,K,8)
        score = e.square().sum(-1).unsqueeze(1).expand(G, B, K).contiguous()
        props = []
        for h, M in enumerate(Ms):
            prop = ps[h].unsqueeze(2) + M[:, r].view(1, 1, 1, k, 1) * e.view(G, 1, K, 1, 8)
            props.append(prop)
            score = score + prop.square().sum(dim=(3, 4))
        vals, sel = torch.topk(score.reshape(G, B * K), B, dim=1, largest=False)
        newb, newk = sel // K, sel % K
        choices_new = choices[gidx, newb].clone()
        choices_new[:, :, r] = newk
        choices = choices_new
        ps = [props[h][gidx, newb, newk] for h in range(len(Ms))]
    b0 = vals.argmin(1)
    ch = choices.gather(1, b0.view(-1, 1, 1).expand(-1, 1, k)).squeeze(1)   # (G,16)
    Qg = Cand.gather(2, ch.view(-1, k, 1, 1).expand(-1, -1, 1, 8)).squeeze(2)                 # (G,16,8)
    return Qg.permute(1, 0, 2).reshape(k, n)


@torch.no_grad()
def encode8(rows, C, search):
    """rows: (16, n) engine-oriented block; 8 weights per codeword."""
    k, n = rows.shape
    g = rows.reshape(k, n // 8, 8).reshape(-1, 8)
    ii = nearest8(g, C, search)
    return C[ii].float().reshape(k, n)


@torch.no_grad()
def quantize_engine(Wt, H, C, fb=FB, dev="cuda:0", beam=False):
    """Wt: (in, out) float CPU.  Returns Wq (in, out) float CPU."""
    Wf = torch.nan_to_num(Wt.float().to(dev))
    Hf = torch.nan_to_num(H.float().to(dev), nan=0.0, posinf=1e6, neginf=-1e6)
    Hf = (Hf + Hf.T) / 2
    x, su, sv = regularize_gpu(Wf)
    Hs = CQ.rotate_hessian(Hf, su)
    Hs = (Hs + Hs.T) / 2
    base = max(float(Hs.diag().mean()), 1e-2)
    eye = torch.eye(Hs.shape[0], device=dev)
    L = None
    for mult in (0.025, 0.1, 0.5, 2.0, 10.0, 100.0):
        try:
            L = CQ.block_ldl(Hs + eye * (mult * base), 16)
            break
        except Exception:
            continue
    if L is None:
        L = CQ.block_ldl(torch.diag(Hs.diagonal().clamp_min(base)), 16)
    Csearch = make_search(C)
    q = torch.zeros_like(x)
    kk, n = x.shape
    for i0 in range(kk // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < kk // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        if beam:
            q[i0 * 16:(i0 + 1) * 16] = encode8_beam(rows, C, Csearch, L, i0, kk)
        else:
            q[i0 * 16:(i0 + 1) * 16] = encode8(rows, C, Csearch)
    xq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv.to(dev)
    Hd = Hf + eye * 0.025 * Hf.diag().mean()
    xq, _, _ = refit_gpu(Wf, xq, Hd, su.view(kk, 1), sv.view(1, n).to(dev), damping=0.025)
    return xq.cpu()


def prepare_codebook(dev="cuda:0"):
    """Load verified 1 MB Gosset E8 checkpoint; 24-step Lloyd refinement."""
    if CB_CACHE.exists():
        d = torch.load(str(CB_CACHE), map_location="cpu", weights_only=False)
        return d["C"].to(dev)
    ck = torch.load(str(CK29), map_location="cpu", weights_only=False)
    C = ck["codebook"].to(dev).float()
    with safe_open(str(SRC / "model-00001-of-00005.safetensors"), framework="pt") as f:
        W = f.get_tensor("model.layers.0.self_attn.q_proj.weight").float()
    Wt = W.T.contiguous().to(dev)
    x, _, _ = regularize_gpu(Wt)
    sample = x[:384].reshape(-1, 8)[:200000].contiguous()
    for step in range(24):
        srch = make_search(C)
        ii = nearest8(sample, C, srch)
        num = torch.zeros_like(C); den = torch.zeros(len(C), device=dev)
        num.index_add_(0, ii, sample)
        den.index_add_(0, ii, torch.ones(len(ii), device=dev))
        live = den > 0
        C = torch.where(live[:, None], num / den.clamp_min(1)[:, None], C)
    C = C.half()
    torch.save({"C": C.cpu(), "source": str(CK29), "lloyd_steps": 24}, str(CB_CACHE))
    return C.to(dev)


@torch.no_grad()
def metrics(Wt, Wq, H, sens, dev="cuda:0"):
    Wg = Wt.float().to(dev); Qg = Wq.float().to(dev); Hg = H.float().to(dev)
    E = Qg - Wg
    raw_rms_rel = float(E.square().mean().sqrt() / Wg.square().mean().sqrt().clamp_min(1e-12))
    num = CQ.h_weighted_error(E, Hg)
    den = CQ.h_weighted_error(Wg, Hg)
    hp = num / max(den, 1e-12)
    out = Wg.shape[1]
    if sens is not None and sens.numel() == out:
        s = sens.float().reshape(-1)
        kl = CQ.weighted_proxy(E, Wg, Hg, s)
        kl_note = "sens"
    elif sens is not None and sens.numel() == 1:
        kl = hp
        kl_note = "scalar-sens->H-proxy"
    else:
        kl = hp
        kl_note = "no-matching-sens->H-proxy"
    rowmax = E.abs().amax(dim=1)
    return dict(max_abs_delta=float(E.abs().max()), worst_row_max_abs=float(rowmax.max()),
                raw_rms_rel=round(raw_rms_rel, 6),
                raw_mse=float(E.square().mean()),
                h_sqnr_db=round(-10 * math.log10(max(hp, 1e-30)), 4),
                h_proxy=float(hp), kl_proxy=float(kl), kl_note=kl_note)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-modules", type=int, default=0)
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in SRC.iterdir():
        if p.is_file() and p.suffix != ".safetensors":
            shutil.copy2(p, out_dir / p.name)
    dev = "cuda:0"
    t0 = time.time()
    print("capturing activations...", flush=True)
    cap = capture_activations(dev)
    print(f"captured {len(cap)} modules in {time.time()-t0:.1f}s", flush=True)
    Cs = prepare_codebook(dev)
    print(f"codebook {tuple(Cs.shape)} floats={Cs.numel()} bytes_fp16={Cs.numel()*2} "
          f"bytes_fp32={Cs.numel()*4}", flush=True)
    sens_all = torch.load(str(SENS), map_location="cpu", weights_only=False)["per_key"]
    mods = modules()
    if a.max_modules:
        mods = mods[:a.max_modules]
    log_path = ROOT / "results" / ("smoke_metrics.jsonl" if a.max_modules else "metrics.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    total_bits, total_params = 0.0, 0
    records = []
    lf = open(log_path, "w")
    for shard in sorted(SRC.glob("model-*.safetensors")):
        with safe_open(str(shard), framework="pt") as sf:
            data = {k: sf.get_tensor(k) for k in sf.keys()}
            n = 0
            for key, kind in mods:
                wkey = key + ".weight"
                if wkey not in data:
                    continue
                Whf = data[wkey].float().contiguous()
                Wt = Whf.T.contiguous()
                X = cap[key]
                H = (X.T @ X) / X.shape[0]
                H = (H + H.T) / 2
                Wq = quantize_engine(Wt, H, Cs, dev=dev, beam=(int(key.split(".")[2]) <= 3))
                m = metrics(Wt, Wq, H, sens_all.get(key), dev)
                data[wkey] = Wq.T.to(torch.bfloat16).contiguous()
                inp, out = Wt.shape
                bits = 2.0 * inp * out + 16 * (inp + out)
                total_bits += bits
                total_params += inp * out
                rec = dict(key=key, kind=kind, shape_hf=list(Whf.shape),
                           shape_engine=list(Wt.shape), **m)
                records.append(rec)
                lf.write(json.dumps(rec) + "\n"); lf.flush()
                n += 1
                if len(records) % 18 == 0 or len(records) <= 7:
                    print(f"{len(records):3d} {key} rms={m['raw_rms_rel']:.4f} "
                          f"sqnr={m['h_sqnr_db']:.3f} kl={m['kl_proxy']:.6f} "
                          f"{time.time()-t0:.1f}s", flush=True)
                del cap[key]
            save_file(data, str(out_dir / shard.name), metadata={"format": "pt"})
            del data
    lf.close()
    def agg(sel):
        if not sel:
            return {}
        return dict(n=len(sel),
                    raw_rms_mean=round(sum(r["raw_rms_rel"] for r in sel) / len(sel), 6),
                    raw_rms_max=round(max(r["raw_rms_rel"] for r in sel), 6),
                    h_sqnr_mean=round(sum(r["h_sqnr_db"] for r in sel) / len(sel), 4),
                    h_sqnr_min=round(min(r["h_sqnr_db"] for r in sel), 4),
                    kl_proxy_mean=float(sum(r["kl_proxy"] for r in sel) / len(sel)))
    summary = dict(
        fb=FB, alpha=ALPHA, codebook=dict(shape=list(Cs.shape), floats=Cs.numel(),
                                          bytes_fp16=Cs.numel() * 2, bytes_fp32=Cs.numel() * 4),
        payload_bpw=2.0, effective_bpw_with_fp16_scales=round(total_bits / max(total_params, 1), 6),
        n_modules=len(records), elapsed_s=round(time.time() - t0, 1),
        overall=agg(records),
        by_kind={k: agg([r for r in records if r["kind"] == k]) for k in ("attn", "gate_proj", "up_proj", "down_proj")},
        records=records)
    (ROOT / "results" / ("smoke_summary.json" if a.max_modules else "summary.json")).write_text(
        json.dumps(summary, indent=2))
    (out_dir / "imprint.json").write_text(json.dumps(
        {k: v for k, v in summary.items() if k != "records"}, indent=2))
    print("DONE", len(records), "modules", round(time.time() - t0, 1), "s", flush=True)
    print(json.dumps({k: summary[k] for k in ("effective_bpw_with_fp16_scales", "overall", "by_kind")}, indent=2))


if __name__ == "__main__":
    main()
