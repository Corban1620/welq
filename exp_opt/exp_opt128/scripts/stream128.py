"""exp128 streaming helpers: reuse exp127 bucket-aware cal_bal capture and add a
disk+RAM hybrid hidden stream so the 12GB build fits the 13GB free /run/media disk."""
from __future__ import annotations
import sys, os, json, time, math, gc, shutil
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
for _p in [ROOT, ROOT/'exp_opt/exp_opt115/work/pydeps', ROOT/'exp_opt/exp_opt118/scripts', ROOT/'exp_opt/exp_opt119/scripts',
           ROOT/'exp_opt/exp_opt120/scripts', ROOT/'exp_opt/exp_opt121/scripts', ROOT/'exp_opt/exp_opt123/scripts',
           ROOT/'exp_opt/exp_opt124/scripts', ROOT/'exp_opt/exp_opt125/scripts', ROOT/'exp_opt/exp_opt127/scripts',
           ROOT/'exp_opt/exp_opt128/scripts']:
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np, torch
from stream127 import (build_batches127, capture_stream_pass127, forward_packed_stream127,
                       CalBalNgramBF16, CalBalNgramV2, LayerCapture127, BucketHessCapture)
from stream121 import split_bytes_gpu, DiskStream, MemStream, load_hidden_gpu
from common128 import CAL_BAL


def build_batches128(max_padded=16000, max_batch=8, max_attn=25_000_000):
    return build_batches127(cal_path=CAL_BAL, max_padded=max_padded, max_batch=max_batch, max_attn=max_attn)


class HybridStream:
    """Split-byte hidden stream with a dynamic disk cap: batches are spilled to
    disk byte-accurately only until the configured cap is reached, the rest live
    as compressed bytes in RAM (~5.6-6.4x footprint reduction vs raw bf16)."""
    def __init__(self, path, batches=None, disk_cap_bytes=0, create=False, clear=False):
        self.path = Path(path)
        if clear and self.path.exists():
            shutil.rmtree(self.path)
        if create:
            self.path.mkdir(parents=True, exist_ok=True)
        self.chunks = {}
        self.disk_ids = set()
        self.disk_bytes = 0
        self.disk_cap_bytes = int(disk_cap_bytes)

    def _paths(self, bi):
        return self.path / f'b{bi:03d}.lo', self.path / f'b{bi:03d}.hi'

    def store(self, bi, out_gpu):
        lo_b, hi_b = split_bytes_gpu(out_gpu)
        nbytes = len(lo_b) + len(hi_b)
        if bi in self.disk_ids:
            plo, phi = self._paths(bi)
            old = (plo.stat().st_size if plo.exists() else 0) + (phi.stat().st_size if phi.exists() else 0)
            if self.disk_bytes - old + nbytes <= self.disk_cap_bytes:
                ptmp = plo.with_suffix('.lo.tmp'); ptmp.write_bytes(lo_b); os.replace(ptmp, plo)
                ptmp = phi.with_suffix('.hi.tmp'); ptmp.write_bytes(hi_b); os.replace(ptmp, phi)
                self.disk_bytes += nbytes - old
            else:
                # Layer outputs can compress slightly worse than embeddings; keep the
                # disk cap hard by evicting this batch to RAM and deleting its files.
                self.chunks[bi] = (lo_b, hi_b)
                self.disk_ids.discard(bi)
                self.disk_bytes -= old
                for f in (plo, phi):
                    if f.exists(): f.unlink()
            return
        if bi in self.chunks:
            self.chunks[bi] = (lo_b, hi_b)
            return
        if self.disk_bytes + nbytes <= self.disk_cap_bytes:
            plo, phi = self._paths(bi)
            ptmp = plo.with_suffix('.lo.tmp'); ptmp.write_bytes(lo_b); os.replace(ptmp, plo)
            ptmp = phi.with_suffix('.hi.tmp'); ptmp.write_bytes(hi_b); os.replace(ptmp, phi)
            self.disk_ids.add(bi); self.disk_bytes += nbytes
        else:
            self.chunks[bi] = (lo_b, hi_b)

    def load_bytes(self, bi):
        if bi in self.chunks:
            return self.chunks[bi]
        plo, phi = self._paths(bi)
        return plo.read_bytes(), phi.read_bytes()

    def exists(self, bi):
        if bi in self.chunks:
            return True
        plo, phi = self._paths(bi)
        return plo.exists() and phi.exists()

    def stats(self):
        ram = sum(len(a) + len(b) for a, b in self.chunks.values() if a is not None)
        return dict(disk_ids=len(self.disk_ids), disk_bytes=int(self.disk_bytes),
                    ram_ids=sum(1 for v in self.chunks.values() if v is not None),
                    ram_bytes=int(ram), disk_cap_bytes=int(self.disk_cap_bytes))
