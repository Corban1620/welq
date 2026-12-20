"""Native gfx1201 HIP sampling / Leviathan-Chen rejection helper (exp131).

Wraps the fused q4_samp_stage1/stage2 and q4_spec_accept_bonus kernels in
qwen4_decode.hip. Any distribution outside the exact top-p<=64 support fast path
returns fallback (status!=0) and callers transparently use the PyTorch reference.
"""
from __future__ import annotations
import random
import torch

NB = 128
L = 8
NCAND = NB * L
MAX_ROWS = 8
MAX_TOP = 64


class NativeSampler:
    def __init__(self, ext, device, max_rows=MAX_ROWS):
        for name in ('sample_row', 'filter_desc_rows', 'spec_accept_bonus'):
            if not hasattr(ext, name):
                raise RuntimeError(f'native sampling extension missing {name}')
        self.ext = ext
        self.device = torch.device(device)
        self.max_rows = int(max_rows)
        assert self.max_rows >= 8
        dev = self.device
        self.s_bm = torch.empty((self.max_rows, NB), dtype=torch.float32, device=dev)
        self.s_bs = torch.empty((self.max_rows, NB), dtype=torch.float32, device=dev)
        self.s_cv = torch.empty((self.max_rows, NCAND), dtype=torch.float32, device=dev)
        self.s_ci = torch.empty((self.max_rows, NCAND), dtype=torch.int32, device=dev)
        # target descriptor/support
        self.p_maxz = torch.empty(self.max_rows, dtype=torch.float32, device=dev)
        self.p_mass = torch.empty(self.max_rows, dtype=torch.float32, device=dev)
        self.p_cutoff = torch.empty(self.max_rows, dtype=torch.int32, device=dev)
        self.p_status = torch.zeros(self.max_rows, dtype=torch.int32, device=dev)
        self.p_count = torch.empty(self.max_rows, dtype=torch.int32, device=dev)
        self.p_supp_ids = torch.empty((self.max_rows, MAX_TOP), dtype=torch.int32, device=dev)
        self.p_supp_w = torch.empty((self.max_rows, MAX_TOP), dtype=torch.float32, device=dev)
        # draft descriptor
        self.q_maxz = torch.empty(self.max_rows, dtype=torch.float32, device=dev)
        self.q_mass = torch.empty(self.max_rows, dtype=torch.float32, device=dev)
        self.q_cutoff = torch.empty(self.max_rows, dtype=torch.int32, device=dev)
        self.q_status = torch.zeros(self.max_rows, dtype=torch.int32, device=dev)
        self.q_count = torch.empty(self.max_rows, dtype=torch.int32, device=dev)
        self.tok_buf = torch.zeros(self.max_rows, dtype=torch.int32, device=dev)
        self.q_conf = torch.zeros(self.max_rows, dtype=torch.float32, device=dev)
        self.accept_out = torch.zeros(3, dtype=torch.int32, device=dev)
        self._ctr = 0
        self.fallbacks = 0
        self.native_calls = 0

    def next_seed(self, generator=None, seed=None):
        if seed is not None:
            return int(seed) & 0x7FFFFFFFFFFFFFFF
        if generator is not None:
            base = int(generator.initial_seed()) & 0x7FFFFFFFFFFFFFFF
        else:
            base = random.getrandbits(63)
        self._ctr += 1
        x = (base ^ ((self._ctr * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF
        return x

    @torch.no_grad()
    def sample_row_into(self, logits, out_tok_slice, desc_idx=0, temperature=1.0,
                        top_p=1.0, top_k=0, generator=None, seed=None):
        sd = self.next_seed(generator, seed)
        self.native_calls += 1
        self.ext.sample_row(
            logits.contiguous(), self.s_bm, self.s_bs, self.s_cv, self.s_ci,
            out_tok_slice, self.q_maxz, self.q_mass, self.q_cutoff, self.q_status,
            self.q_count, self.p_supp_ids, self.p_supp_w,
            float(temperature), int(top_k), float(top_p), int(sd), int(desc_idx))
        return sd

    @torch.no_grad()
    def sample_row_into_conf(self, logits, out_tok_slice, desc_idx=0, temperature=1.0,
                             top_p=1.0, top_k=0, generator=None, seed=None):
        sd = self.next_seed(generator, seed)
        self.native_calls += 1
        if hasattr(self.ext, 'sample_row_conf'):
            self.ext.sample_row_conf(
                logits.contiguous(), self.s_bm, self.s_bs, self.s_cv, self.s_ci,
                out_tok_slice, self.q_maxz, self.q_mass, self.q_cutoff, self.q_status,
                self.q_count, self.p_supp_ids, self.p_supp_w, self.q_conf,
                float(temperature), int(top_k), float(top_p), int(sd), int(desc_idx))
        else:
            self.ext.sample_row(
                logits.contiguous(), self.s_bm, self.s_bs, self.s_cv, self.s_ci,
                out_tok_slice, self.q_maxz, self.q_mass, self.q_cutoff, self.q_status,
                self.q_count, self.p_supp_ids, self.p_supp_w,
                float(temperature), int(top_k), float(top_p), int(sd), int(desc_idx))
            self.q_conf[desc_idx] = 1.0
        return sd

    @torch.no_grad()
    def sample_row(self, logits, temperature=1.0, top_p=1.0, top_k=0,
                   generator=None, seed=None, desc_idx=0):
        out = self.tok_buf[desc_idx:desc_idx + 1]
        self.sample_row_into(logits, out, desc_idx=desc_idx, temperature=temperature,
                             top_p=top_p, top_k=top_k, generator=generator, seed=seed)
        tok = int(out.item())  # single D2H sync; -1 sentinel means exact fallback
        if tok < 0:
            self.fallbacks += 1
            return None
        return tok

    @torch.no_grad()
    def filter_rows_async(self, logits_rows, temperature=1.0, top_p=1.0, top_k=0):
        R = int(logits_rows.shape[0])
        assert 1 <= R <= self.max_rows
        self.ext.filter_desc_rows(
            logits_rows.contiguous(), self.s_bm, self.s_bs, self.s_cv, self.s_ci,
            self.p_maxz, self.p_mass, self.p_cutoff, self.p_status, self.p_count,
            self.p_supp_ids, self.p_supp_w,
            float(temperature), int(top_k), float(top_p))

    @torch.no_grad()
    def filter_rows(self, logits_rows, temperature=1.0, top_p=1.0, top_k=0):
        R = int(logits_rows.shape[0])
        self.filter_rows_async(logits_rows, temperature, top_p, top_k)
        sts = self.p_status[:R].tolist()
        if any(s != 0 for s in sts):
            self.fallbacks += 1
            return False
        return True

    @torch.no_grad()
    @torch.no_grad()
    def accept_bonus_mixed(self, logits_m, q_logits, draft_tokens_tensor, K, n_q=0,
                           temperature=1.0, generator=None, seed=None):
        """Lossless accept/bonus with mixed proposal: first n_q positions use the
        filtered q descriptor/q_logits (MTP), remaining positions are deterministic
        delta proposals (DFlash selector).  Returns (r, bonus) or None for fallback."""
        sd = self.next_seed(generator, seed)
        out = self.accept_out
        self.ext.spec_accept_mixed(
            logits_m.contiguous(), q_logits.contiguous(),
            self.p_maxz, self.p_mass, self.p_cutoff, self.p_status, self.p_count,
            self.p_supp_ids, self.p_supp_w,
            self.q_maxz, self.q_mass, self.q_cutoff, self.q_status,
            draft_tokens_tensor, out[:1], out[1:2], out[2:3],
            float(temperature), int(sd), int(n_q))
        r, bonus, st = out.tolist()
        if st != 0:
            self.fallbacks += 1
            return None
        return int(r), int(bonus)

    def accept_bonus(self, logits_m, q_logits, draft_tokens_tensor, K, temperature=1.0,
                     generator=None, seed=None):
        sd = self.next_seed(generator, seed)
        out = self.accept_out
        self.ext.spec_accept_bonus(
            logits_m, q_logits, self.p_maxz, self.p_mass, self.p_cutoff,
            self.p_status, self.p_count, self.p_supp_ids, self.p_supp_w,
            self.q_maxz, self.q_mass, self.q_cutoff, self.q_status,
            draft_tokens_tensor, out[:1], out[1:2], out[2:3],
            float(temperature), int(sd))
        r, bonus, st = out.tolist()
        if st != 0:
            self.fallbacks += 1
            return None
        return int(r), int(bonus)


@torch.no_grad()
def native_or_torch_sample(logits, sampler, temperature=1.0, top_p=1.0, top_k=0,
                           generator=None, presence_penalty=0.0, seen=None):
    """Sample one token with the fused HIP kernel, exact PyTorch fallback."""
    if sampler is not None and not presence_penalty:
        tok = sampler.sample_row(logits, temperature=temperature, top_p=top_p,
                                 top_k=top_k, generator=generator)
        if tok is not None:
            return int(tok)
    from .spec_sampling import sample_next_token
    return int(sample_next_token(logits, temperature=temperature, top_p=top_p, top_k=top_k,
                                 generator=generator, presence_penalty=presence_penalty,
                                 seen=seen))
