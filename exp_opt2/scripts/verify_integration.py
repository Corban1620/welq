"""Check that install() patches the pinned EXL3 quantizer without vendor edits.

Does NOT run convert.py.  Use this before any full conversion.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cslq import integrate, e8p  # noqa: E402

from exllamav3.modules.quant import exl3_lib  # noqa: E402
from exllamav3.conversion import convert_model as CM  # noqa: E402

Q = exl3_lib.quantize
before = (Q.codebook_scale, Q.quantize_tiles, Q.pack_trellis,
          Q.codebook_markers, CM.make_quant_args)
status = integrate.install(None, enabled=True)
print(status)
assert Q.codebook_scale == e8p.E8P_RMS
assert Q.quantize_tiles.__module__.startswith("cslq") or "quantize_tiles" in Q.quantize_tiles.__name__

# Exercise the patched tile path exactly as ldlq() does.
qa = {"K": 2, "devices": ["cpu"], "cslq_lattice": True}
tiles = torch.randn(64, 256)
qt, enc = Q.quantize_tiles(tiles, qa)
packed = Q.pack_trellis(enc, qa)
markers = Q.codebook_markers(qa)
assert qt.shape == tiles.shape and packed.shape == (64, 32)
assert "lattice" in markers and "mul1" not in markers

# Restore, so importing this script never leaves a patched module behind.
(Q.codebook_scale, Q.quantize_tiles, Q.pack_trellis,
 Q.codebook_markers, CM.make_quant_args) = before
print("patched tile path OK; vendor modules restored")
