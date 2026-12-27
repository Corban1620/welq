"""Cross-tier quantization dedup cache keyed by ``(matrix_id, rate)``.

NemoChonk multi-BPW builds often request the same routed matrix at the same
rate in several tier passes.  This helper caches the completed quantizer
artifact (CPU tensors + packed numpy payload + stats) and serves repeat
requests without touching the GPU.
"""
from __future__ import annotations
from collections import OrderedDict
from typing import Any, Callable, Hashable


class QuantDedupCache:
    """Small bounded LRU cache for quantized-matrix artifacts.

    Keys are normalised to ``(matrix_id, round(float(rate), 4))`` so tier
    manifests that spell 2.5 as ``2.5``/``"2.50"`` collide as intended.
    """

    def __init__(self, max_entries: int | None = None):
        if max_entries is not None and int(max_entries) < 1:
            raise ValueError('max_entries must be >= 1 or None')
        self.max_entries = None if max_entries is None else int(max_entries)
        self._entries: "OrderedDict[tuple, Any]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def key(matrix_id: Hashable, rate: float) -> tuple:
        return (matrix_id, round(float(rate), 4))

    def get(self, matrix_id: Hashable, rate: float, default=None):
        k = self.key(matrix_id, rate)
        if k in self._entries:
            self.hits += 1
            self._entries.move_to_end(k)
            return self._entries[k]
        self.misses += 1
        return default

    def put(self, matrix_id: Hashable, rate: float, value) -> tuple:
        k = self.key(matrix_id, rate)
        if k in self._entries:
            self._entries.move_to_end(k)
        self._entries[k] = value
        while self.max_entries is not None and len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
            self.evictions += 1
        return k

    def get_or_compute(self, matrix_id: Hashable, rate: float, compute_fn: Callable[[], Any]):
        hit = self.get(matrix_id, rate)
        if hit is not None:
            return hit
        value = compute_fn()
        self.put(matrix_id, rate, value)
        return value

    def __contains__(self, item) -> bool:
        try:
            matrix_id, rate = item
        except Exception:
            return False
        return self.key(matrix_id, rate) in self._entries

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def stats(self) -> dict:
        return dict(size=len(self._entries), hits=self.hits, misses=self.misses,
                    evictions=self.evictions, max_entries=self.max_entries)


__all__ = ['QuantDedupCache']
