"""exp116 Step0: extract Mia EXL3-v2-12GB exact quantized weights + Engram rows using q4_35b ExLlamaV3.

Run under the q4_35b tabby-venv (do NOT rewrite a custom EXL3 dequantizer):
  - L0-L3 quantized linear/expert tensors -> bf16 overrides compatible with welq/models/qwen4_stream.py
  - Mia 4.125-bpw ngram trellis rows -> compact uint16 bf16 tables for cal256 and smoke inputs
    (using exp115 LUTs read-only; new files written under exp_opt/exp_opt116/work)
  - Engram cal-row SQNR/RMS vs BF16 base compact table
"""
from __future__ import annotations
import sys, os, json, time, argparse, shutil, gc
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'exp_opt/exp_opt116'; WORK = EXP / 'work'; RES = EXP / 'results'
EXP115 = ROOT / 'exp_opt/exp_opt115'
MIA = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/models/Qwen4-35B-A3B-EXL3-v2-12GB')
EX_REPO = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/AI/inference/q4_35b/recipes/exllamav3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EX_REPO))
import numpy as np
import torch


def load_model():
    import argparse as ap
    from exllamav3 import model_init
    p = ap.ArgumentParser(); model_init.add_args(p, cache=True)
    a = p.parse_args(['-m', str(MIA), '-cs', '256', '-nw'])
    res = model_init.init(a, quiet=True, progress=False, device=torch.device('cuda:0'))
    return res[:4]


def find_ngram(model):
    seen = set()
    def walk(mod):
        if id(mod) in seen: return None
        seen.add(id(mod))
        if type(mod).__name__ == 'NGramEmbedding':
            return mod
        for child in getattr(mod, 'modules', []):
            r = walk(child)
            if r is not None: return r
        return None
    for top in model.modules:
        r = walk(top)
        if r is not None: return r
    return None


def extract_engram_compact(ng, model, lut_path, outdir, chunk=50000):
    lut_path = Path(lut_path); outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    lut = np.load(str(lut_path), mmap_mode='r')
    uids = np.where(lut >= 0)[0].astype(np.int64)
    n = len(uids); t0 = time.time()
    table = np.empty((n, 128), dtype=np.uint16)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        u = torch.from_numpy(uids[a:b])
        rows = ng.fetch_rows(u, out_dtype=torch.float16)  # GPU fp16 exact Mia trellis dequant
        table[a:b] = rows.to(torch.bfloat16).cpu().view(torch.uint16).numpy()
        del rows, u
        if a % (chunk * 10) == 0:
            print(f'  engram rows {a}/{n} t={time.time()-t0:.1f}s', flush=True)
    np.save(str(outdir / 'table.npy'), table)
    shutil.copyfile(str(lut_path), str(outdir / 'lut.npy'))
    meta = dict(kind='mia_engram_compact', n_unique_rows=int(n), rows_total=int(160003584),
                table_bytes=int(table.nbytes), wall_s=round(time.time() - t0, 1), source=str(MIA))
    (outdir / 'meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True))
    print('saved', outdir, meta, flush=True)
    return table, meta


def engram_sqnr(table_mia, table_bf16_path):
    bf = np.load(str(table_bf16_path), mmap_mode='r')
    assert bf.shape == table_mia.shape
    n = table_mia.shape[0]
    sig = 0.0; err = 0.0; mx = 0.0
    for a in range(0, n, 65536):
        b = min(n, a + 65536)
        x = torch.from_numpy(np.ascontiguousarray(table_mia[a:b])).view(torch.bfloat16).float()
        y = torch.from_numpy(np.ascontiguousarray(bf[a:b])).view(torch.bfloat16).float()
        d = x - y
        sig += float(y.square().sum()); err += float(d.square().sum())
        mx = max(mx, float(d.abs().max()))
    sqnr = 10.0 * np.log10(sig / max(err, 1e-30))
    rms = 100.0 * np.sqrt(err / max(sig, 1e-30))
    return dict(n_rows=int(n), sqnr_db=round(float(sqnr), 4), rms_pct=round(float(rms), 4),
                max_abs_diff=round(mx, 6), signal_sq_sum=sig, error_sq_sum=err)


def extract_layers(model, layers=(0, 1, 2, 3)):
    hdr = json.load(open(ROOT / 'exp_opt/exp_opt114/work/meta/Qwen4-35B-A3B/headers.json'))
    outdir = WORK / 'mia_l0_3_overrides'; outdir.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file
    recs = []
    for l in layers:
        t0 = time.time(); prefix = f'model.language_model.layers.{l}'
        block = None
        for m in model.modules:
            if getattr(m, 'key', None) == prefix and type(m).__name__ == 'TransformerBlock':
                block = m; break
        assert block is not None, l
        ov = {}
        # --- non-expert quantized linears ---
        found = {}
        seen = set()
        def walk(mod):
            if id(mod) in seen: return
            seen.add(id(mod))
            if type(mod).__name__ == 'Linear':
                inner = getattr(mod, 'inner', None)
                if inner is not None and type(inner).__name__ == 'LinearEXL3':
                    k = getattr(mod, 'key', None)
                    if k and k.startswith(prefix + '.') and '.mlp.experts.' not in k:
                        found[k] = mod
            for c in getattr(mod, 'modules', []):
                walk(c)
        walk(block)
        for k, mod in sorted(found.items()):
            rel = k[len(prefix) + 1:] + '.weight'
            exp_shape = tuple(int(x) for x in hdr[prefix + '.' + rel]['shape'])
            w = mod.inner.get_weight_tensor()  # [in, out] fp16 exact EXL3 dequant
            if tuple(w.shape) == exp_shape:
                pass
            elif tuple(w.T.shape) == exp_shape:
                w = w.T
            else:
                raise RuntimeError(f'shape mismatch {k}: {tuple(w.shape)} expected {exp_shape}')
            ov[rel] = w.to(torch.bfloat16).contiguous().cpu()
            del w
        # --- routed experts ---
        mlp = block.mlp
        gates = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
        ups = torch.empty((256, 512, 2048), dtype=torch.bfloat16)
        downs = torch.empty((256, 2048, 512), dtype=torch.bfloat16)
        for e in range(256):
            g = mlp.gates[e].inner.get_weight_tensor()
            u = mlp.ups[e].inner.get_weight_tensor()
            d = mlp.downs[e].inner.get_weight_tensor()
            assert tuple(g.shape) == (2048, 512) and tuple(u.shape) == (2048, 512) and tuple(d.shape) == (512, 2048), (e, g.shape, u.shape, d.shape)
            gates[e] = g.T.to(torch.bfloat16)
            ups[e] = u.T.to(torch.bfloat16)
            downs[e] = d.T.to(torch.bfloat16)
            del g, u, d
            if e % 64 == 0:
                print(f'  layer{l} experts {e}/256 t={time.time()-t0:.1f}s', flush=True)
        ov['mlp.experts.gate_up_proj'] = torch.cat([gates, ups], dim=1).contiguous()
        ov['mlp.experts.down_proj'] = downs.contiguous()
        del gates, ups, downs
        save_file(ov, str(outdir / f'layer{l}.safetensors'))
        nbytes = sum(v.numel() * 2 for v in ov.values())
        rec = dict(kind='mia_extract_layer', layer=l, keys=sorted(ov.keys()), n_tensors=len(ov),
                   override_bf16_bytes=int(nbytes), wall_s=round(time.time() - t0, 1))
        with open(RES / 'step0_mia_extract116.jsonl', 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print('extracted layer', l, 'keys', len(ov), 'wall', rec['wall_s'], flush=True)
        del ov; gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', default='all', choices=['all', 'engram', 'layers'])
    ap.add_argument('--chunk', type=int, default=50000)
    args = ap.parse_args()
    t0 = time.time()
    model, config, cache, tok = load_model()
    print('model loaded', round(time.time() - t0, 1), flush=True)
    if args.part in ('all', 'engram'):
        ng = find_ngram(model)
        assert ng is not None
        print('ngram module', ng.key, 'K', ng.K, 'rows', ng.num_rows, 'head_dim', ng.head_dim, flush=True)
        cal_tab, cal_meta = extract_engram_compact(
            ng, model, EXP115 / 'work/engram_compact115/lut.npy', WORK / 'mia_engram_compact_cal', chunk=args.chunk)
        smoke_tab, smoke_meta = extract_engram_compact(
            ng, model, EXP115 / 'work/engram_compact_smoke115/lut.npy', WORK / 'mia_engram_compact_smoke', chunk=args.chunk)
        sq = engram_sqnr(cal_tab, EXP115 / 'work/engram_compact115/table.npy')
        rec = dict(kind='mia_engram_isolated', **sq,
                   cal_unique_rows=cal_meta['n_unique_rows'], smoke_unique_rows=smoke_meta['n_unique_rows'],
                   table_bytes=10560240920, file_bytes=10560262040,
                   trellis_words_per_row=33, row_dim=128, bpw=4.125009959151915)
        with open(RES / 'step0_mia_engram116.jsonl', 'a') as f:
            f.write(json.dumps(rec, sort_keys=True) + '\n')
        print(json.dumps(rec, indent=1, sort_keys=True), flush=True)
        del cal_tab, smoke_tab; gc.collect()
    if args.part in ('all', 'layers'):
        extract_layers(model, layers=(0, 1, 2, 3))
    print('EXTRACT MIA DONE', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
