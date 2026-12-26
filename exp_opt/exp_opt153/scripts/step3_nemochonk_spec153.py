"""exp153 Step 3/4: NemoChonk real M=2..8 verify + zero-VRAM lookup benchmark."""
from __future__ import annotations
import os, sys, json, time, gc, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts')]
import numpy as np, torch
import common153 as C
from welq.engine.lookup import LookupEngine, _filtered_probs, point_mass_accept


def _sample(logits, sampled, temp, top_p, top_k, min_p, gen):
    if not sampled:
        return int(logits.argmax().item())
    p = _filtered_probs(logits, temperature=temp, top_p=top_p, top_k=top_k, min_p=min_p)
    return int(torch.multinomial(p, 1, generator=gen).item())


@torch.no_grad()
def main():
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    out = C.RES / 'step3_nemochonk153.jsonl'; out.unlink(missing_ok=True)
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    code = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
    code_txt = (code * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
    novel = ("Write a concise explanation of why the sky appears blue at noon and red at sunset, then list three practical photography tips.")
    def enc(t):
        r = tok.encode(t, add_special_tokens=False)
        if isinstance(r, dict): r = r['input_ids']
        return [int(x) for x in r]
    prompts = {'Code-Edit': enc(code_txt), 'Chat': enc(novel)}
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0, lookup=True)
    load_s = time.time() - t0
    print('[step3] loaded', round(load_s, 1), flush=True)
    def k0(ids, n, sampled, temp, top_p, top_k, min_p, seed):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
        pending = _sample(logits, sampled, temp, top_p, top_k, min_p, gen)
        res = []; t0 = time.perf_counter()
        for i in range(n):
            res.append(pending)
            if i + 1 >= n: break
            eng.step(pending, use_graph=False); torch.cuda.synchronize()
            pending = _sample(eng.logits, sampled, temp, top_p, top_k, min_p, gen)
        return res, n / max(time.perf_counter() - t0, 1e-9)
    def spec(ids, n, sampled, temp, top_p, top_k, min_p, seed, width=4):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        logits, _ = eng.prefill_layer_major(ids); torch.cuda.synchronize()
        pending = _sample(logits, sampled, temp, top_p, top_k, min_p, gen)
        le = LookupEngine(mode='on', offloaded=True, base_width=3, abs_width=8, burst_width=8)
        le.reset(ids)
        res = []; t0 = time.perf_counter(); rounds = 0; accepted = 0; drafted = 0; verified = 0
        while len(res) < n:
            rounds += 1
            info = le.propose(pending, max_k=min(width, 7))
            if info is None or len(info.tokens) == 0:
                res.append(pending); le.append([pending])
                if len(res) >= n: break
                eng.step(pending, use_graph=False); torch.cuda.synchronize()
                pending = _sample(eng.logits, sampled, temp, top_p, top_k, min_p, gen)
                continue
            drafts = list(info.tokens)[:min(width, 7)]
            inputs = [pending] + drafts
            pos0 = int(eng.pos); snap = eng.snapshot_recurrent()
            L = eng.verify_tokens(inputs, pos0, return_all=True); verified += len(inputs)
            ts = [_sample(L[i], sampled, temp, top_p, top_k, min_p, gen) for i in range(len(inputs))]
            r = 0
            while r < len(drafts) and ts[r] == drafts[r]: r += 1
            bonus = ts[r]
            P = r + 1
            emitted = inputs[:P]
            res.extend(emitted)
            eng.rollback_verify(inputs, pos0, P, snap); torch.cuda.synchronize()
            le.append(emitted); le.update_round(accepted=r, proposed=len(drafts))
            accepted += r; drafted += len(drafts); pending = bonus
        wall = time.perf_counter() - t0
        return res[:n], n / max(wall, 1e-9), dict(rounds=rounds, accepted=accepted, drafted=drafted,
                                                  verified=verified, lookup=le.stats())
    # greedy parity + speed for 64 tokens both prompts
    for pname, ids in prompts.items():
        for temp_mode in ('T0', 'T1.0'):
            sampled = temp_mode == 'T1.0'; temp = 1.0 if sampled else 0.0
            seed = 153000 + (0 if pname == 'Code-Edit' else 500)
            r0, s0 = k0(ids, 64, sampled, temp, 1.0, 0, 0.005 if sampled else 0.0, seed)
            r1, s1, st = spec(ids, 64, sampled, temp, 1.0, 0, 0.005 if sampled else 0.0, seed)
            rec = dict(kind='nemochonk_spec153', prompt=pname, temp=temp_mode, n=64,
                       k0_tok_s=round(s0, 2), lookup_tok_s=round(s1, 2),
                       speedup=round(s1 / max(s0, 1e-9), 3),
                       greedy_exact_match=bool(r0 == r1) if not sampled else None,
                       match_count=int(sum(int(a == b) for a, b in zip(r0, r1))) if not sampled else None,
                       spec_stats=st, load_s=round(load_s, 1))
            C.append(out, rec); print('[step3]', rec, flush=True)
    # 256-token greedy lossless parity on Code-Edit
    ids = prompts['Code-Edit']; seed = 153777
    r0, s0 = k0(ids, 256, False, 0.0, 1.0, 0, 0.0, seed)
    r1, s1, st = spec(ids, 256, False, 0.0, 1.0, 0, 0.0, seed)
    m = sum(int(a == b) for a, b in zip(r0, r1))
    rec = dict(kind='nemochonk_lossless153', n=256, matches=m, total=256,
               pass_exact=bool(m == 256 and r0 == r1), k0_tok_s=round(s0, 2),
               lookup_tok_s=round(s1, 2), speedup=round(s1 / max(s0, 1e-9), 3),
               spec_stats=st)
    C.append(out, rec); print('[step3] lossless', rec, flush=True)
    # MC point mass on real row? synthetic N=2000 TV
    torch.manual_seed(153); rng = np.random.default_rng(153)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    p = torch.softmax(logits[0], -1).numpy(); counts = np.zeros(4)
    us = rng.random(2001)
    for i in range(2000):
        rr = point_mass_accept(logits, [1], temperature=1.0, top_p=1.0, min_p=0.005, u=[float(us[i])])
        counts[rr.emitted[0]] += 1
    tv = 0.5 * float(np.abs(counts / 2000 - p).sum())
    C.append(out, dict(kind='mc153', n=2000, tv=round(tv, 5), pass_tv=bool(tv <= 0.03),
                       target_p=[round(float(x), 5) for x in p],
                       emp_p=[round(float(x), 5) for x in counts / 2000]))
    print('[step3] MC', tv, flush=True)
    eng.close()

if __name__ == '__main__': main()
