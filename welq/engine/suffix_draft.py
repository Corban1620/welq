"""Zero-VRAM, <15us CPU prompt/history suffix-lookup drafter (exp135)."""
from __future__ import annotations


class SuffixDrafter:
    def __init__(self, max_k=5, ngram_sizes=(5, 4, 3), keep=6):
        self.max_k = int(max_k)
        self.sizes = tuple(ngram_sizes)
        self.keep = int(keep)
        self.seq = []
        self.index = {n: {} for n in self.sizes}
        self.hits = 0
        self.queries = 0

    def reset(self, tokens):
        self.seq = [int(x) for x in tokens]
        self.index = {n: {} for n in self.sizes}
        L = len(self.seq)
        for i in range(L):
            for n in self.sizes:
                if i + n < L:
                    key = tuple(self.seq[i:i + n])
                    d = self.index[n].setdefault(key, [])
                    d.append(i)
                    if len(d) > self.keep:
                        del d[0]
        return self

    def append(self, tokens):
        if isinstance(tokens, int):
            tokens = [tokens]
        for tok in tokens:
            self.seq.append(int(tok))
            p = len(self.seq) - 1
            for n in self.sizes:
                start = p - n
                if start >= 0:
                    key = tuple(self.seq[start:start + n])
                    d = self.index[n].setdefault(key, [])
                    if not d or d[-1] != start:
                        d.append(start)
                        if len(d) > self.keep:
                            del d[0]

    def lookup(self, context=None, max_k=None):
        self.queries += 1
        ctx = self.seq if context is None else context
        k = self.max_k if max_k is None else min(int(max_k), self.max_k)
        L = len(ctx)
        if L == 0:
            return None
        seq = self.seq
        for n in self.sizes:
            if L < n:
                continue
            key = tuple(int(x) for x in ctx[-n:])
            starts = self.index[n].get(key)
            if not starts:
                continue
            for s in reversed(starts):
                c0 = s + n
                if c0 >= len(seq):
                    continue
                cont = [int(x) for x in seq[c0:min(c0 + k, len(seq))]]
                if len(cont) >= 2:
                    self.hits += 1
                    return cont[:k]
        return None
