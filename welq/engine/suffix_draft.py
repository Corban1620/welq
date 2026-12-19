"""Zero-VRAM, <15us CPU prompt/history suffix-lookup drafter (exp135)."""
from __future__ import annotations


class SuffixDrafter:
    def __init__(self, max_k=5, ngram_sizes=(32, 24), keep=6, min_n=24,
                 min_cont=4, cooldown_miss=2, cooldown_steps=4, penalty_steps=32):
        self.max_k = int(max_k)
        self.sizes = tuple(sorted((n for n in ngram_sizes if n >= int(min_n)), reverse=True))
        if not self.sizes:
            self.sizes = (int(min_n),)
        self.keep = int(keep)
        self.min_cont = int(min_cont)
        self.cooldown_miss = int(cooldown_miss)
        self.cooldown_steps = int(cooldown_steps)
        self.penalty_steps = int(penalty_steps)
        self.seq = []
        self.index = {n: {} for n in self.sizes}
        self.hits = 0
        self.queries = 0
        self.misses = 0
        self.miss_streak = 0
        self.cooldown = 0
        self.paused = 0
        self.prompt_len = 0
        self.last_info = None

    def reset(self, tokens):
        self.seq = [int(x) for x in tokens]
        self.prompt_len = len(self.seq)
        self.last_info = None
        self.index = {n: {} for n in self.sizes}
        self.miss_streak = 0
        self.cooldown = 0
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

    def penalize(self):
        self.miss_streak = 0
        self.cooldown = max(self.cooldown, self.penalty_steps)

    def lookup(self, context=None, max_k=None):
        self.queries += 1
        self.last_info = None
        if self.cooldown > 0:
            self.cooldown -= 1
            self.paused += 1
            return None
        ctx = self.seq if context is None else context
        k = self.max_k if max_k is None else min(int(max_k), self.max_k)
        L = len(ctx)
        if L > 0:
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
                    if len(cont) >= self.min_cont:
                        self.hits += 1
                        self.miss_streak = 0
                        self.last_info = dict(n=int(n), start=int(s), cont=len(cont),
                                              prompt=bool(s < self.prompt_len), k=int(k))
                        return cont[:k]
        self.misses += 1
        self.miss_streak += 1
        if self.miss_streak >= self.cooldown_miss:
            self.cooldown = self.cooldown_steps
            self.miss_streak = 0
        return None
