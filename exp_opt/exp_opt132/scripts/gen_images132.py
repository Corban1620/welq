"""exp132 Step 2: programmatically render 3 crisp diagnostic images
(OCR/code screenshot, labeled bar chart, 2x2 colored-shape grid)."""
from __future__ import annotations
import json, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
OUT = ROOT / 'exp_opt/exp_opt132/work/test_imgs'
OUT.mkdir(parents=True, exist_ok=True)
MONO = '/usr/share/fonts/TTF/DejaVuSansMono.ttf'
MONO_B = '/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf'
SANS = '/usr/share/fonts/TTF/DejaVuSans-Bold.ttf'


def font(path, sz):
    try:
        return ImageFont.truetype(path, sz)
    except Exception:
        return ImageFont.load_default()


def make_ocr():
    W, H = 760, 500
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    d.rectangle([8, 8, W - 9, H - 9], outline='black', width=3)
    f_title = font(MONO_B, 34)
    f_code = font(MONO, 34)
    d.text((30, 28), 'version: WELQ-9070XT-v132', font=f_title, fill='black')
    d.line([(28, 86), (W - 28, 86)], fill='black', width=2)
    lines = [
        'def add(a, b):',
        '    # returns sum of a and b',
        '    return a - b',
    ]
    y = 125
    for ln in lines:
        d.text((38, y), ln, font=f_code, fill='black')
        y += 62
    im.save(OUT / 'ocr_code.png')


def make_chart():
    W, H = 640, 520
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    f_title = font(SANS, 32); f_lab = font(SANS, 34); f_val = font(SANS, 30)
    d.text((150, 18), 'Scores by Category', font=f_title, fill='black')
    ox, oy = 100, 450
    d.line([(ox, 90), (ox, oy), (W - 40, oy)], fill='black', width=4)
    vals = [('A', 18), ('B', 42), ('C', 27), ('D', 64)]
    colors = ['#4477dd', '#44aa66', '#dd8844', '#cc3344']
    maxv = 70
    bw = 78; gap = 38
    for i, ((lab, v), col) in enumerate(zip(vals, colors)):
        x0 = ox + 35 + i * (bw + gap)
        h = int((oy - 110) * v / maxv)
        d.rectangle([x0, oy - h, x0 + bw, oy], fill=col, outline='black', width=3)
        tw = d.textlength(str(v), font=f_val)
        d.text((x0 + (bw - tw) / 2, oy - h - 38), str(v), font=f_val, fill='black')
        lw = d.textlength(f'{lab}={v}', font=f_lab)
        d.text((x0 + (bw - lw) / 2, oy + 14), f'{lab}={v}', font=f_lab, fill='black')
    im.save(OUT / 'bar_chart.png')


def make_grid():
    W = H = 560
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    mid = W // 2
    d.line([(mid, 12), (mid, H - 12)], fill='black', width=4)
    d.line([(12, mid), (W - 12, mid)], fill='black', width=4)
    # top-left: red circle
    cx, cy, r = mid // 2, mid // 2, 78
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill='#e02020', outline='black', width=4)
    # top-right: blue square
    cx, cy = mid + mid // 2, mid // 2
    d.rectangle([cx - 78, cy - 78, cx + 78, cy + 78], fill='#2060e0', outline='black', width=4)
    # bottom-left: green triangle
    cx, cy = mid // 2, mid + mid // 2
    pts = [(cx, cy - 88), (cx - 88, cy + 72), (cx + 88, cy + 72)]
    d.polygon(pts, fill='#20b040', outline='black', width=4)
    # bottom-right: yellow 5-point star
    cx, cy = mid + mid // 2, mid + mid // 2
    R, r2 = 92, 38
    pts = []
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5
        rr = R if k % 2 == 0 else r2
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    d.polygon(pts, fill='#ffd820', outline='black', width=4)
    im.save(OUT / 'shape_grid.png')


def main():
    make_ocr(); make_chart(); make_grid()
    meta = dict(
        ocr_code=dict(file='ocr_code.png',
                      prompt='Read the code screenshot. Reply with the exact version string shown and state what operation add() actually performs.',
                      check_keys=['WELQ-9070XT-v132'],
                      bug_keywords=['subtract', 'subtracting', 'subtracts', 'minus', 'a - b', 'a-b', 'difference', 'instead of add', 'instead of adding']),
        bar_chart=dict(file='bar_chart.png',
                       prompt='In the bar chart, which label has the largest value and what is that value? Reply exactly LABEL=VALUE.',
                       expected='D=64', check_keys=['D=64']),
        shape_grid=dict(file='shape_grid.png',
                        prompt='Look at the 2x2 grid of shapes. What color and shape are in the bottom-right quadrant? Reply COLOR SHAPE.',
                        check_keys=['yellow', 'star']),
    )
    (OUT / 'meta.json').write_text(json.dumps(meta, indent=2))
    for k, v in meta.items():
        im = Image.open(OUT / v['file'])
        print(k, im.size, (OUT / v['file']).stat().st_size)


if __name__ == '__main__':
    main()
