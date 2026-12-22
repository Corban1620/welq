"""On-policy self-calibration utilities for WELQ QUANTIZER V2 (hq/ultra).

Contract:
  * self-sampled calibration windows >= 85% of total tokens;
  * diversity anchors <= 15% of total tokens;
  * strict zero leakage against held-out eval and tail subsets via normalized
    64-character substring sets and prompt/text SHA-256 hashes.
The module is pure/standalone: callers pass tokenized prompts and evaluation
windows; no experiment-tree paths or runtime imports are referenced.
"""
from __future__ import annotations
import hashlib, json, re, time
from typing import Dict, Iterable, List, Sequence, Set, Tuple
import numpy as np
import torch


def norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    return s.strip()


def char64_set(s: str) -> Set[str]:
    s = norm_text(s)
    return {s[i:i + 64] for i in range(max(0, len(s) - 63))}


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def verify_zero_leakage(tokens: np.ndarray, tokenizer,
                        forbidden_char64: Iterable[Set[str]],
                        forbidden_prompt_hashes: Iterable[str] = (),
                        prompt_hashes: Iterable[str] = (),
                        chunk_tokens: int = 4096) -> dict:
    """Decode calibration tokens in bounded chunks and assert 64-char disjointness."""
    forbidden = set()
    for s in forbidden_char64:
        forbidden |= set(s)
    arr = np.asarray(tokens).reshape(-1).tolist()
    cal = set()
    for a in range(0, len(arr), chunk_tokens):
        cal |= char64_set(tokenizer.decode(arr[a:a + chunk_tokens],
                                            skip_special_tokens=False))
    overlap = cal & forbidden
    if overlap:
        raise AssertionError(f'calibration zero-leakage violation: {len(overlap)} shared 64-char windows')
    if prompt_hashes:
        fh = set(forbidden_prompt_hashes)
        ph_ov = set(prompt_hashes) & fh
        if ph_ov:
            raise AssertionError(f'calibration prompt hash leakage: {len(ph_ov)}')
    return dict(cal_char64_windows=len(cal), forbidden_char64_windows=len(forbidden),
                overlap=0, zero_leakage=True)


@torch.no_grad()
def generate_response_batch(model, tokenizer, prompt_ids_list: Sequence[Sequence[int]],
                            max_new_tokens: int, seed: int,
                            temperature: float = 0.8, top_p: float = 0.95,
                            top_k: int = 50, device: str = 'cuda:0') -> List[List[int]]:
    """Batched sampled generation returning only newly generated tokens per prompt."""
    eos = int(tokenizer.eos_token_id)
    pad = eos
    maxlen = max(len(x) for x in prompt_ids_list)
    inp = torch.full((len(prompt_ids_list), maxlen), pad, dtype=torch.long, device=device)
    att = torch.zeros_like(inp)
    for i, ids in enumerate(prompt_ids_list):
        inp[i, maxlen - len(ids):] = torch.tensor(list(ids), dtype=torch.long, device=device)
        att[i, maxlen - len(ids):] = 1
    torch.manual_seed(int(seed))
    out = model.generate(input_ids=inp, attention_mask=att, max_new_tokens=int(max_new_tokens),
                         do_sample=True, temperature=float(temperature), top_p=float(top_p),
                         top_k=int(top_k), eos_token_id=eos, pad_token_id=pad,
                         use_cache=True, min_new_tokens=16)
    new = out[:, maxlen:].cpu().tolist()
    res = []
    for row in new:
        seq = []
        for t in row:
            seq.append(int(t))
            if int(t) == eos:
                break
        res.append(seq)
    del inp, att, out
    return res


@torch.no_grad()
def generate_cal_sc(model, tokenizer, prompts_by_bucket: Dict[int, List[dict]],
                    eval_char64: Set[str], tail_char64: Set[str],
                    anchors: np.ndarray | None = None,
                    n_buckets: int = 4, windows_per_bucket: int = 24,
                    onpolicy_windows_per_bucket: int = 21, window_len: int = 2048,
                    max_new: int = 768, batch: int = 8, seed: int = 144,
                    eval_prompt_hashes: Iterable[str] = (),
                    tail_prompt_hashes: Iterable[str] = (),
                    log_fn=None) -> Tuple[np.ndarray, List[dict]]:
    """Generate on-policy stream windows and assemble 4-bucket cal_sc tokens."""
    target_stream = int(onpolicy_windows_per_bucket) * int(window_len)
    n_anchor = int(windows_per_bucket) - int(onpolicy_windows_per_bucket)
    all_tokens = np.zeros((n_buckets, windows_per_bucket, window_len), dtype=np.int32)
    stats = []
    for b in range(n_buckets):
        t0 = time.time()
        stream: List[int] = []
        gen_tokens = responses = skipped_leak = skipped_dup = 0
        seen = set()
        plist = prompts_by_bucket[b]
        if not plist:
            raise ValueError(f'bucket {b}: empty prompt bank')
        cursor = 0; batch_i = 0
        eos = int(tokenizer.eos_token_id)
        while len(stream) < target_stream:
            batch_p = [plist[(cursor + j) % len(plist)] for j in range(batch)]
            cursor += batch
            gens = generate_response_batch(model, tokenizer,
                                           [p['prompt_ids'] for p in batch_p],
                                           max_new, seed + b * 10000 + batch_i)
            batch_i += 1
            for p, gen in zip(batch_p, gens):
                if not gen:
                    continue
                gtxt = tokenizer.decode(gen, skip_special_tokens=False)
                g64 = char64_set(gtxt)
                if (g64 & eval_char64) or (g64 & tail_char64):
                    skipped_leak += 1; continue
                gh = sha256_text(gtxt)
                if gh in seen:
                    skipped_dup += 1; continue
                seen.add(gh)
                seq = list(p['prompt_ids']) + list(gen)
                if seq[-1] != eos:
                    seq.append(eos)
                stream.extend(seq)
                gen_tokens += len(gen); responses += 1
            if log_fn is not None:
                log_fn(f'bucket {b} stream {len(stream)}/{target_stream} '
                       f'responses {responses} wall {time.time()-t0:.1f}s')
        arr = np.asarray(stream[:target_stream], dtype=np.int32).reshape(onpolicy_windows_per_bucket, window_len)
        all_tokens[b, :onpolicy_windows_per_bucket] = arr
        if n_anchor > 0:
            if anchors is None or anchors.shape[0] < n_anchor:
                raise ValueError('anchors required for diversity anchor windows')
            all_tokens[b, onpolicy_windows_per_bucket:] = anchors[:n_anchor].astype(np.int32)
        stats.append(dict(bucket=b, responses=responses, generated_tokens=gen_tokens,
                          stream_tokens=len(stream), skipped_leak=skipped_leak,
                          skipped_duplicate=skipped_dup, wall_s=round(time.time() - t0, 1)))
    return all_tokens, stats


def verify_cal_sc_npz(tokens: np.ndarray, tokenizer, eval_char64: Set[str],
                      tail_char64: Set[str], prompt_hashes: Iterable[str] = (),
                      eval_prompt_hashes: Iterable[str] = (),
                      tail_prompt_hashes: Iterable[str] = (),
                      required_onpolicy_fraction: float = 0.85,
                      onpolicy_windows_per_bucket: int = 21) -> dict:
    """Validate shape, >=85% on-policy fraction, and zero leakage for a cal_sc array."""
    arr = np.asarray(tokens)
    if arr.ndim != 3:
        raise ValueError(f'cal_sc tokens must be [buckets, windows, len], got {arr.shape}')
    nb, nw, wl = arr.shape
    onpolicy_frac = (onpolicy_windows_per_bucket * wl * nb) / float(arr.size)
    if onpolicy_frac < required_onpolicy_fraction:
        raise ValueError(f'on-policy fraction {onpolicy_frac:.4f} < {required_onpolicy_fraction}')
    zl = verify_zero_leakage(arr, tokenizer, [eval_char64, tail_char64],
                             set(eval_prompt_hashes) | set(tail_prompt_hashes),
                             prompt_hashes)
    zl.update(buckets=nb, windows_per_bucket=nw, window_len=wl,
              onpolicy_windows_per_bucket=onpolicy_windows_per_bucket,
              onpolicy_fraction=round(onpolicy_frac, 4),
              total_tokens=int(arr.size),
              tokens_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
    return zl
