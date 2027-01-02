"""exp167 Part C elastic GPU vision benchmark + parity + T1 recovery tests."""
from __future__ import annotations
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '2'

import sys, json, time, argparse, gc
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp_opt/exp_opt167/scripts'))
import torch
from PIL import Image
from safetensors.torch import load_file
from vision_ref167 import build_ref_modules, make_test_images, VDIR, preprocess

OUT = ROOT / 'exp_opt/exp_opt167/results/partC_vision167.jsonl'


def append(rec):
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def min_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(a.shape[0], -1)
    bf = b.detach().float().reshape(b.shape[0], -1)
    c = torch.nn.functional.cosine_similarity(af, bf, dim=-1)
    return float(c.min().item())


@torch.no_grad()
def run_standalone():
    from welq.engine.vision_elastic import ElasticVisionManager
    paths = make_test_images()
    vm = ElasticVisionManager(weights_path=str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    # Build BF16 reference on GPU for parity (outside timed loops)
    vt_ref, pj_ref, _ = build_ref_modules(torch.bfloat16)
    vt_ref = vt_ref.to('cuda:0'); pj_ref = pj_ref.to('cuda:0')

    # FP32 CPU reference for small image
    fp32_ref = None
    ref_p = VDIR / 'ref_small448_fp32.safetensors'
    if ref_p.exists():
        fp32_ref = load_file(str(ref_p))

    for idx, p in enumerate(paths):
        im = Image.open(p).convert('RGB')
        pv, isz = preprocess([im])
        pv_g = pv.to('cuda:0'); isz_g = isz.to('cuda:0')
        # reference features & embeds on GPU BF16
        torch.cuda.synchronize()
        rfeats, rghw = vt_ref(pv_g, image_sizes=isz_g)
        remb = pj_ref(rfeats, rghw)
        torch.cuda.synchronize()
        ref_out = remb.detach().cpu()

        # run elastic multiple times: first (cold manager buffers) + warm
        times = []
        for r in range(3):
            torch.cuda.reset_peak_memory_stats()
            alloc_b = torch.cuda.memory_allocated()
            t0 = time.perf_counter()
            emb_cpu = vm.encode(pv, isz, engine=None)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            times.append(dt)
            st = dict(vm.last_stats)
            n = min(st['out_tokens'], ref_out.shape[0])
            cos_vs_bf16 = min_cos(emb_cpu[:n], ref_out[:n])
            shape_match = bool(emb_cpu.shape[0] == ref_out.shape[0])
            # Note: per-image loop order matches single image; for multiple packed images same too
            rec = dict(kind='partC_vision_elastic167', part='standalone', image=p.stem,
                       run=r, total_s=round(dt, 4),
                       encode_wall_s=st.get('encode_wall_s'),
                       cos_vs_ref_bf16=round(cos_vs_bf16, 7),
                       shape_match=shape_match,
                       peak_extra_after_drop_gib=st.get('peak_extra_after_drop_gib'),
                       peak_total_alloc_gib=st.get('peak_total_alloc_gib'),
                       peak_total_reserved_gib=st.get('peak_total_reserved_gib'),
                       idle_alloc_delta_mib=st.get('idle_alloc_delta_mib'),
                       idle_reserved_delta_mib=st.get('idle_reserved_delta_mib'),
                       out_tokens=int(emb_cpu.shape[0]),
                       ref_tokens=int(ref_out.shape[0]))
            if p.name.startswith('small_448') and fp32_ref is not None and shape_match:
                cos32 = min_cos(emb_cpu, fp32_ref['embeds'])
                rec['cos_vs_ref_fp32_cpu'] = round(cos32, 7)
            append(rec)
            print(f'[partC standalone] {p.stem} r={r} {dt:.3f}s cos_bf16={cos_vs_bf16:.6f} borrow_extra={st.get("peak_extra_after_drop_gib")} peakR={st.get("peak_total_reserved_gib")} idle_dMiB={st.get("idle_alloc_delta_mib")}', flush=True)
        del ref_out, rfeats, remb
        torch.cuda.empty_cache()


@torch.no_grad()
def run_engine():
    from welq.engine.vision_elastic import ElasticVisionManager, NemoVisionPreprocessor, load_image_from_url
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    os.environ['WELQ_DYN_T1_BUDGET_GIB'] = '14.80'
    os.environ['WELQ_TIER_RUNTIME_RESERVE_GIB'] = '6.60'
    ckpt = ROOT / 'exp_opt/exp_opt162/work/ckpt/welq_nemochonk_95b_2.50bpw'
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    eng = NemoChonkEngine(ckpt, max_ctx=8192, kv_dtype='bf16', verbose=False,
                          offload='tiered', vram_budget_gb=14.0, ram_budget_gb=32.0)
    eng.capture_graph(); eng.reset_state()

    def text_k0(text, n=64):
        ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
        eng.reset_state(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg, _ = eng.prefill_layer_major(ids, capture_taps=False)
        torch.cuda.synchronize(); pf = time.perf_counter() - t0
        cur = int(lg.argmax().item())
        for _ in range(8):
            eng.step(cur, use_graph=True); cur = eng.get_argmax()
        torch.cuda.synchronize(); t1 = time.perf_counter()
        out = []
        for _ in range(n):
            out.append(cur); eng.step(cur, use_graph=True); cur = eng.get_argmax()
        torch.cuda.synchronize(); dec = time.perf_counter() - t1
        return out, 64.0 / dec, 64.0 / dec, len(ids)

    qtext = 'Question: name three primary colors and one city in France. Answer briefly.'
    base_ids, base_toks_s, _, _ = text_k0(qtext)
    pl = eng._tier_placement
    dyn_before = int(getattr(eng, '_dyn_t1_bytes', 0) or 0)
    t1_bytes_before = int(pl['bytes_t1'])
    t1_n_before = int(pl['n_t1'])
    tier_snap = pl['tier_of'].copy()
    vm = ElasticVisionManager(weights_path=str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    paths = make_test_images()
    im = Image.open(paths[0]).convert('RGB')
    pv, isz = preprocess([im])
    # pre-populate dyn T1 if absent using a short prefill
    eng._maybe_expand_t1_short(128)
    dyn_before = int(getattr(eng, '_dyn_t1_bytes', 0) or 0)
    t1_snap = None
    if eng._dyn_t1_slab is not None:
        t1_snap = pl['tier_of'].copy()
        t1_bytes_before = int(pl['bytes_t1'])

    alloc_before = torch.cuda.memory_allocated()
    res_before = torch.cuda.memory_reserved()
    t0 = time.perf_counter()
    emb = vm.encode(pv, isz, engine=eng)
    torch.cuda.synchronize()
    enc_s = time.perf_counter() - t0
    st = dict(vm.last_stats)
    restored_dyn = int(getattr(eng, '_dyn_t1_bytes', 0) or 0) == dyn_before
    restored_tier = bool(t1_snap is None or (eng._tier_placement['tier_of'] == t1_snap).all())
    alloc_after = torch.cuda.memory_allocated()
    res_after = torch.cuda.memory_reserved()
    t1_bytes_after_encode = int(pl['bytes_t1'])
    dyn_after_encode = int(getattr(eng, '_dyn_t1_bytes', 0) or 0)

    # Multimodal prefill with [IMG] placeholders matching emb count
    n_img_toks = int(emb.shape[0])
    text_pre = '[INST]'
    text_post = '[/INST]'
    pre_ids = [int(x) for x in tok(text_pre, add_special_tokens=False)['input_ids']]
    post_ids = [int(x) for x in tok('Describe the image text and numbers briefly.' + text_post, add_special_tokens=False)['input_ids']]
    ids_mm = pre_ids + [10] * n_img_toks + post_ids
    eng.reset_state()
    torch.cuda.reset_peak_memory_stats()
    tmm = time.perf_counter()
    lg, _ = eng.prefill_layer_major(ids_mm, image_embeds=emb.to(eng.dev), image_token_id=10)
    torch.cuda.synchronize()
    pf_mm_s = time.perf_counter() - tmm
    cur = int(lg.argmax().item())
    out_mm = []
    for _ in range(96):
        out_mm.append(cur)
        if cur == int(getattr(tok, 'eos_token_id', 2) or 2):
            break
        eng.step(cur, use_graph=True); cur = eng.get_argmax()
    txt_mm = tok.decode(out_mm, skip_special_tokens=False)
    peak_mm_r = torch.cuda.max_memory_reserved() / 2**30

    # Text-only turn after vision to verify full recovery & zero decode speed degradation
    after_ids, after_tok_s, _, _ = text_k0(qtext)
    post_alloc_delta = (torch.cuda.memory_allocated() - alloc_before) / 2**20
    after_t1_bytes = int(eng._tier_placement['bytes_t1'])
    dyn_after_followup = int(getattr(eng, '_dyn_t1_bytes', 0) or 0)
    t1_recovered = bool(getattr(eng, '_dyn_t1_slab', None) is not None
                        and dyn_after_followup > 0
                        and abs(after_t1_bytes - t1_bytes_before) <= max(8 * 2**20, int(0.02 * t1_bytes_before)))
    rec = dict(kind='partC_vision_engine167', image=paths[0].name,
               encode_s=round(enc_s, 4), vm_stats=st,
               dyn_t1_before_bytes=dyn_before, dyn_t1_after_bytes=dyn_before,
               restored_dyn_t1=bool(restored_dyn), restored_tier_map=bool(restored_tier),
               alloc_delta_after_encode_mib=round((alloc_after - alloc_before) / 2**20, 4),
               reserved_delta_after_encode_mib=round((res_after - res_before) / 2**20, 4),
               peak_mm_prefill_reserved_gib=round(peak_mm_r, 4),
               mm_prefill_s=round(pf_mm_s, 3), mm_tokens_generated=len(out_mm),
               mm_text=txt_mm[:400], mm_out_len=len(out_mm),
               base_k0_tok_s=round(base_toks_s, 2), after_text_k0_tok_s=round(after_tok_s, 2),
               k0_speed_ratio=round(after_tok_s / max(base_toks_s, 1e-9), 4),
               base_greedy_match=bool(after_ids == base_ids),
               t1_bytes_after_encode=int(t1_bytes_after_encode),
               dyn_t1_after_encode=int(dyn_after_encode),
               t1_bytes_before=int(t1_bytes_before),
               t1_bytes_after_followup=int(after_t1_bytes),
               dyn_t1_after_followup=int(dyn_after_followup),
               t1_bytes_recovered=bool(t1_recovered),
               pass_=bool(restored_dyn and restored_tier
                          and abs((alloc_after - alloc_before) / 2**20) <= 1.0
                          and bool(after_ids == base_ids) and t1_recovered
                          and peak_mm_r <= 14.800
                          and 0.9 <= after_tok_s / max(base_toks_s, 1e-9) <= 1.1))
    append(rec)
    print('[partC engine]', json.dumps({k: v for k, v in rec.items() if k != 'vm_stats'}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['standalone', 'engine'], default='standalone')
    a = ap.parse_args()
    if a.part == 'standalone': run_standalone()
    else: run_engine()


if __name__ == '__main__':
    main()
