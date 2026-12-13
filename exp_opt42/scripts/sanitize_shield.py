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
OUT = ROOT / "work/model_shield"
CB_CACHE = ROOT / "work/codebooks_adaptive3.pt"
BASE38 = ROOT.parent / "exp_opt38/results/summary.json"
C8_CACHE = ROOT.parent / "exp_opt38/work/codebook8_refined.pt"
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
def encode8(rows, C, search):
    """rows: (16, n) engine-oriented block; 8 weights per codeword."""
    k, n = rows.shape
    g = rows.reshape(k, n // 8, 8).reshape(-1, 8)
    ii = nearest8(g, C, search)
    return C[ii].float().reshape(k, n)


@torch.no_grad()
def nearest_small(x, C, chunk=16384):
    idx = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    Cf = C.float()
    cn = Cf.square().sum(-1)[None, :]
    for s0 in range(0, x.shape[0], chunk):
        xb = x[s0:s0 + chunk]
        d = torch.addmm(cn, xb, Cf.T, beta=1.0, alpha=-2.0).add_(xb.square().sum(-1)[:, None])
        idx[s0:s0 + chunk] = d.argmin(-1)
    return idx


@torch.no_grad()
def encode_block(rows, bundle, tier, searches):
    """rows: (16, n) regularised block. alpha=0: no carry anywhere."""
    k, n = rows.shape
    if tier == 1.5:
        Cs = bundle["C4"]
        g = rows.reshape(k, n // 16, 4, 4).reshape(-1, 4, 4)
        q = torch.empty_like(g)
        for sp in range(4):
            ii = nearest_small(g[:, sp], Cs[sp])
            q[:, sp] = Cs[sp][ii].float()
        return q.reshape(k, n)
    g = rows.reshape(k, n // 8, 8).reshape(-1, 8)
    ii = nearest8(g, bundle["C8"], searches["C8"])
    q = bundle["C8"][ii].float()
    if tier == 2.5:
        jj = nearest_small(g - q, bundle["Cr"])
        q = q + bundle["Cr"][jj].float()
    return q.reshape(k, n)


@torch.no_grad()
def quantize_engine(Wt, H, bundle, tier, fb=FB, dev="cuda:0", damp_mult=0.025):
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
    for mult in (damp_mult, 0.1, 0.5, 2.0, 10.0, 100.0):
        try:
            L = CQ.block_ldl(Hs + eye * (mult * base), 16)
            break
        except Exception:
            continue
    if L is None:
        L = CQ.block_ldl(torch.diag(Hs.diagonal().clamp_min(base)), 16)
    searches = {"C8": make_search(bundle["C8"])}
    q = torch.zeros_like(x)
    kk, n = x.shape
    for i0 in range(kk // 16 - 1, -1, -1):
        rows = x[i0 * 16:(i0 + 1) * 16]
        if i0 + 1 < kk // 16:
            err = x[(i0 + 1) * 16:] - q[(i0 + 1) * 16:]
            rows = rows + fb * (L[(i0 + 1) * 16:, i0 * 16:(i0 + 1) * 16].T @ err)
        q[i0 * 16:(i0 + 1) * 16] = encode_block(rows, bundle, tier, searches)
    xq = CQ.preapply_had(CQ.preapply_had(q, 0), 1) * su * sv.to(dev)
    Hd = Hf + eye * 0.025 * Hf.diag().mean()
    xq, _, _ = refit_gpu(Wf, xq, Hd, su.view(kk, 1), sv.view(1, n).to(dev), damping=0.025)
    return xq.cpu()


def _train_k(x, K, steps=20, T0=0.6, seed=0):
    torch.manual_seed(seed)
    C = x[torch.randperm(x.shape[0])[:K]].clone().float()
    for t in range(steps):
        T = T0 * math.exp(-3.5 * t / steps)
        d = (x[:, None, :] - C[None]).square().sum(-1)
        soft = torch.softmax(-d / max(T, 1e-4), -1)
        C = (soft.T @ x) / soft.sum(0).clamp_min(1e-6)[:, None]
    return C.half()


def prepare_codebooks(dev="cuda:0"):
    """C8 (Lloyd-refined, cached from exp38) + 16-entry residual + 4x64 4-D."""
    if CB_CACHE.exists():
        d = torch.load(str(CB_CACHE), map_location="cpu", weights_only=False)
        return {k: v.to(dev) for k, v in d.items() if isinstance(v, torch.Tensor)}
    if C8_CACHE.exists():
        C8 = torch.load(str(C8_CACHE), map_location="cpu", weights_only=False)["C"].to(dev)
    else:
        raise FileNotFoundError(f"refined 8D codebook missing: {C8_CACHE}")
    with safe_open(str(SRC / "model-00001-of-00005.safetensors"), framework="pt") as f:
        Wq_ = f.get_tensor("model.layers.0.self_attn.q_proj.weight").float()
        Wd_ = f.get_tensor("model.layers.0.mlp.down_proj.weight").float()
    xq, _, _ = regularize_gpu(Wq_.T.contiguous().to(dev))
    sample8 = xq[:256].reshape(-1, 8)[:120000].contiguous()
    srch = make_search(C8)
    ib = nearest8(sample8, C8, srch)
    resid = sample8 - C8[ib].float()
    Cr = _train_k(resid[:80000], 16, steps=16)
    xd, _, _ = regularize_gpu(Wd_.T.contiguous().to(dev))
    groups16 = xd[:4096].reshape(-1, 16)[:150000].contiguous().reshape(-1, 4, 4)
    C4 = torch.stack([_train_k(groups16[:, sp], 64, steps=24) for sp in range(4)]).half()
    bundle = {"C8": C8.half().cpu(), "Cr": Cr.cpu(), "C4": C4.cpu()}
    torch.save(bundle, str(CB_CACHE))
    return {k: v.to(dev) for k, v in bundle.items()}


def allocate(records38, frac=0.15, rms_ceiling=0.35):
    """Data-driven tiers from exp38 measurements.

    score_i = kl_proxy_i / numel_i (per-parameter impact).  Top modules by
    score get 2.50 bpw until their parameter total reaches frac of the
    network; lowest-score modules (with exp38 raw RMS <= ceiling) get
    1.50 bpw until their parameter total >= the up-tier total, so the
    payload average is <= 2.00 bpw.  Everything else stays at 2.00 bpw.
    """
    recs = []
    for r in records38:
        n = r["shape_engine"][0] * r["shape_engine"][1]
        recs.append(dict(key=r["key"], n=n, kl=r["kl_proxy"],
                         rms=r["raw_rms_rel"], score=r["kl_proxy"] / max(n, 1)))
    total = sum(r["n"] for r in recs)
    target = frac * total
    desc = sorted(recs, key=lambda r: r["score"], reverse=True)
    up, acc = [], 0
    for r in desc:
        up.append(r); acc += r["n"]
        if acc >= target:
            break
    up_params = acc
    up_keys = {r["key"] for r in up}
    down, acc = [], 0
    for r in reversed(desc):
        if r["key"] in up_keys or r["rms"] > rms_ceiling:
            continue
        down.append(r); acc += r["n"]
        if acc >= up_params:
            break
    if acc < up_params:  # guardrail fallback: allow any remaining module
        for r in reversed(desc):
            if r["key"] in up_keys or r["key"] in {d["key"] for d in down}:
                continue
            down.append(r); acc += r["n"]
            if acc >= up_params:
                break
    down_params = acc
    tier = {r["key"]: 2.0 for r in recs}
    for r in up: tier[r["key"]] = 2.5
    for r in down: tier[r["key"]] = 1.5
    payload = sum(tier[r["key"]] * r["n"] for r in recs) / total
    def kind_of(k):
        return k.split(".")[-1]
    def layer_of(k):
        return int(k.split(".")[2])
    breakdown = {}
    for t in (1.5, 2.0, 2.5):
        sel = [r for r in recs if tier[r["key"]] == t]
        breakdown[str(t)] = dict(
            n=len(sel), params=sum(r["n"] for r in sel),
            by_kind={k: sum(1 for r in sel if kind_of(r["key"]) == k)
                     for k in sorted({kind_of(r["key"]) for r in sel})},
            layers=sorted({layer_of(r["key"]) for r in sel}),
            keys=[r["key"] for r in sel])
    info = dict(score="kl_proxy/numel", frac=frac, target_params=int(target),
                up_params=int(up_params), down_params=int(down_params),
                payload_bpw=round(payload, 6), rms_ceiling=rms_ceiling, breakdown=breakdown)
    return tier, info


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
    bundle = prepare_codebooks(dev)
    Cs = bundle["C8"]
    print(f"C8 {tuple(Cs.shape)} bytes={Cs.numel()*2}  Cr {tuple(bundle['Cr'].shape)}  "
          f"C4 {tuple(bundle['C4'].shape)}", flush=True)
    sens_all = torch.load(str(SENS), map_location="cpu", weights_only=False)["per_key"]
    # Layer-shield tiers (per exp41 X-ray): L0-3 -> 2.50, L27-35 -> 1.50, else 2.00
    tier_map = {}
    for kkey, _ in modules():
        lay = int(kkey.split(".")[2])
        tier_map[kkey] = 2.5 if lay <= 3 else (1.5 if lay >= 27 else 2.0)
    _rec38 = {r["key"]: r for r in json.load(open(BASE38))["records"]}
    _tot = sum(r["shape_engine"][0] * r["shape_engine"][1] for r in _rec38.values())
    _payload = sum(tier_map[k] * r["shape_engine"][0] * r["shape_engine"][1]
                   for k, r in _rec38.items()) / _tot
    def _brk(t):
        sel = [k for k, v in tier_map.items() if v == t]
        return dict(n=len(sel),
                    params=sum(_rec38[k]["shape_engine"][0] * _rec38[k]["shape_engine"][1] for k in sel),
                    by_kind={kk: sum(1 for k in sel if k.split(".")[-1] == kk)
                             for kk in sorted({k.split(".")[-1] for k in sel})},
                    layers=sorted({int(k.split(".")[2]) for k in sel}))
    alloc_info = dict(score="layer_shield_L0-3_up_L27-35_down", payload_bpw=round(_payload, 6),
                      damping=dict(shield_layers_0_3=0.05, default=0.025),
                      breakdown={"1.5": _brk(1.5), "2.0": _brk(2.0), "2.5": _brk(2.5)})
    (ROOT / "results/allocation.json").write_text(json.dumps(alloc_info, indent=2))
    print("SHIELD payload", alloc_info["payload_bpw"],
          {k: (v["n"], v["by_kind"]) for k, v in alloc_info["breakdown"].items()}, flush=True)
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
                tier = tier_map[key]
                damp = 0.05 if int(key.split(".")[2]) <= 3 else 0.025
                Wq = quantize_engine(Wt, H, bundle, tier, dev=dev, damp_mult=damp)
                m = metrics(Wt, Wq, H, sens_all.get(key), dev)
                data[wkey] = Wq.T.to(torch.bfloat16).contiguous()
                inp, out = Wt.shape
                bpw_kind = tier
                bits = bpw_kind * inp * out + 16 * (inp + out)
                total_bits += bits
                total_params += inp * out
                rec = dict(key=key, kind=kind, tier=tier, shape_hf=list(Whf.shape),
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
        payload_bpw=round(sum(r.get("tier", 2.0) * r["shape_engine"][0] * r["shape_engine"][1] for r in records) / max(total_params, 1), 6) if records else 0,
        allocation={k: {kk: vv for kk, vv in v.items() if kk != "keys"} for k, v in alloc_info["breakdown"].items()},
        layout={"by_tier_bpw": [1.5, 2.0, 2.5]},
        effective_bpw_with_fp16_scales=round(total_bits / max(total_params, 1), 6),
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
