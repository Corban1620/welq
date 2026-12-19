"""exp132 Step 2: shared vision_welq.pt size + exact visual feature parity vs the
HF Qwen4 BF16 visual tower on 2 diagnostic images."""
from __future__ import annotations
import os, sys, json, glob, time, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
import torch
from PIL import Image
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt132/scripts')]
from common132 import VISION, IMGS, RES, load_tok
from welq.engine.qwen4_engine import resolve_model_dir
from welq.engine.qwen4_vision import load_processor, processor_apply_chat_template, load_vision_tower

OUT = RES / 'step2_vision132.jsonl'
BUDGET = int(0.85 * 2**30)


def append(rec):
    print(json.dumps(rec, sort_keys=True), flush=True)
    with open(OUT, 'a') as f:
        f.write(json.dumps(rec, sort_keys=True) + '\n')


def build_reference_vision(model_dir):
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel
    snap = sorted(glob.glob(str(ROOT / 'hf_cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*')))[-1]
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    wm = json.load(open(Path(snap) / 'model.safetensors.index.json'))['weight_map']
    vis_keys = sorted(k for k in wm if k.startswith('model.visual.'))
    ref = Qwen4MoeVisionModel(cfg.vision_config)
    sd = {}; by = {}
    for k in vis_keys:
        by.setdefault(wm[k], []).append(k)
    for sh, ks in by.items():
        with safe_open(str(Path(snap) / sh), framework='pt') as f:
            for k in ks:
                sd[k[len('model.visual.'):]] = f.get_tensor(k).contiguous()
    ref.load_state_dict(sd, strict=True)
    return ref.to('cuda', dtype=torch.bfloat16).eval()


@torch.no_grad()
def main():
    global OUT
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default=str(OUT))
    args = ap.parse_args(); OUT = Path(args.out); OUT.parent.mkdir(parents=True, exist_ok=True)
    _tok, md = load_tok(); proc = load_processor(md)
    meta = json.load(open(IMGS / 'meta.json'))
    fbytes = int(VISION.stat().st_size)
    build = json.loads(open(RES / 'vision_build132.jsonl').readline())
    append(dict(kind='vision_artifact132', path=str(VISION.relative_to(ROOT)),
                file_bytes=fbytes, file_gib=round(fbytes / 2**30, 6),
                budget_bytes=BUDGET, budget_gib=0.85, shared_across=['v127', 'v128'],
                n_tensors=int(build['n_tensors']), n_params=int(build['n_params']),
                zero_backbone_changes=True, pass_size=bool(fbytes <= BUDGET)))
    ref = build_reference_vision(md)
    enc = load_vision_tower(VISION, md, 'cuda')
    for key in ('ocr_code', 'bar_chart'):
        im = Image.open(IMGS / meta[key]['file']).convert('RGB')
        out = processor_apply_chat_template(
            proc, [{'role': 'user', 'content': [{'type': 'image', 'image': im},
                                               {'type': 'text', 'text': meta[key]['prompt']}]}],
            add_generation_prompt=True, reasoning_effort='off')
        pv = out['pixel_values'].cuda(); g = out['image_grid_thw'].cuda()
        for _ in range(2):
            ours = enc.encode_raw(pv, g)
            r = ref(pv, grid_thw=g).pooler_output
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(5):
            ours = enc.encode_raw(pv, g)
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) / 5 * 1000.0
        r = ref(pv, grid_thw=g).pooler_output
        a = ours.float(); b = r.float()
        cos = float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))
        rel = float((a - b).norm() / (b.norm() + 1e-30)); mx = float((a - b).abs().max())
        rec = dict(kind='step2_vision_parity132', image=key, shape=list(ours.shape),
                   encode_ms=round(ms, 3), cos=cos, rel_l2=rel, max_abs=mx,
                   pass_cos=bool(cos >= 0.99999), pass_rel=bool(rel <= 1e-4),
                   pass_all=bool(cos >= 0.99999 and rel <= 1e-4))
        append(rec)


if __name__ == '__main__':
    main()
