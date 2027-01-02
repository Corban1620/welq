"""Test-only reference NemoChonk vision loader + test image generator (exp167)."""
from __future__ import annotations
import sys, json
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
VDIR = ROOT / 'exp_opt/exp_opt167/work/vision'
TDIR = VDIR / 'test_images'


def make_test_images():
    from PIL import Image, ImageDraw
    TDIR.mkdir(parents=True, exist_ok=True)
    p1 = TDIR / 'ocr_1024.png'
    if not p1.exists():
        im = Image.new('RGB', (1024, 768), (245, 245, 240))
        d = ImageDraw.Draw(im)
        # Large readable block text (PIL default font scaled via canvas tricks)
        for i, line in enumerate(['WELQ 2027', 'STEP SIXTEEN', 'CODE 4092']):
            # draw thick block glyphs using simple rectangles + large built-in font if available
            try:
                from PIL import ImageFont
                f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 72)
            except Exception:
                f = None
            d.text((50, 50 + i * 170), line, fill=(15, 20, 30), font=f)
        im.save(p1)
    p2 = TDIR / 'wide_1280.png'
    if not p2.exists():
        im = Image.new('RGB', (1280, 720))
        px = im.load()
        for y in range(720):
            for x in range(1280):
                px[x, y] = (int(255 * x / 1280), int(255 * y / 720), 128)
        d = ImageDraw.Draw(im)
        d.rectangle((200, 150, 1080, 570), outline=(255, 255, 0), width=12)
        d.ellipse((520, 260, 760, 460), fill=(200, 40, 40))
        im.save(p2)
    p4 = TDIR / 'texture_1152.png'
    if not p4.exists():
        import math, random
        rng = random.Random(2027)
        im = Image.new('RGB', (1152, 864))
        px = im.load()
        phase = [rng.uniform(0, 6.28) for _ in range(6)]
        for y in range(864):
            for x in range(1152):
                r = 128 + 60*math.sin(x/23.0 + phase[0]) + 35*math.sin((x+y)/41.0 + phase[1]) + rng.randint(-12, 12)
                g = 128 + 55*math.sin(y/19.0 + phase[2]) + 30*math.cos((x-2*y)/37.0 + phase[3]) + rng.randint(-12, 12)
                b = 120 + 45*math.cos((2*x+y)/53.0 + phase[4]) + 25*math.sin(x/11.0 + phase[5]) + rng.randint(-10, 10)
                px[x, y] = (max(0, min(255, int(r))), max(0, min(255, int(g))), max(0, min(255, int(b))))
        d = ImageDraw.Draw(im)
        for k in range(18):
            x0 = rng.randint(10, 1000); y0 = rng.randint(10, 760)
            d.rectangle((x0, y0, x0+70, y0+45), outline=(250, 250, 40), width=3)
        im.save(p4)
    p3 = TDIR / 'small_448.png'
    if not p3.exists():
        im = Image.new('RGB', (448, 448), (32, 64, 128))
        d = ImageDraw.Draw(im)
        d.rectangle((60, 90, 388, 358), fill=(230, 230, 230))
        try:
            from PIL import ImageFont
            f = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 44)
        except Exception:
            f = None
        d.text((95, 185), 'WELQ', fill=(10, 20, 60), font=f)
        im.save(p3)
    return [p1, p2, p3, p4]


def build_ref_modules(dtype=torch.bfloat16):
    s = str(VDIR)
    if s not in sys.path:
        sys.path.insert(0, s)
    import modeling_nemochonk as mn
    from configuration_nemochonk import NemoChonkConfig
    cfg = NemoChonkConfig(**json.loads((VDIR / 'config.json').read_text()))
    vt = mn.NemoChonkVisionEncoder(cfg.vision_config)
    pj = mn.NemoChonkMultiModalProjector(cfg)
    sd = load_file(str(VDIR / 'nemochonk_vision_bf16.safetensors'))
    v_sd = {k[len('model.vision_tower.'):]: v for k, v in sd.items() if k.startswith('model.vision_tower.')}
    p_sd = {k[len('model.multi_modal_projector.'):]: v for k, v in sd.items() if k.startswith('model.multi_modal_projector.')}
    vt.load_state_dict(v_sd, strict=True)
    pj.load_state_dict(p_sd, strict=True)
    return vt.to(dtype=dtype), pj.to(dtype=dtype), cfg


def preprocess(images):
    from transformers import PixtralImageProcessor, PixtralProcessor, AutoTokenizer
    from PIL import Image
    ip = PixtralImageProcessor(**json.loads((VDIR / 'preprocessor_config.json').read_text()))
    proc = PixtralImageProcessor(**json.loads((VDIR / 'preprocessor_config.json').read_text()))
    out = proc(images=images, return_tensors='pt')
    return out['pixel_values'], out['image_sizes']
