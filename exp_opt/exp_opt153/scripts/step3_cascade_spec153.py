"""exp153 Step 3: Cascade3 real M>1 verify + Mamba-2 rollback with zero-VRAM lookup."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt153/scripts'),
                str(ROOT / 'exp_opt/exp_opt115/work/pydeps')]
import torch, numpy as np
import common153 as C
from welq.engine.lookup import LookupEngine, _filtered_probs, point_mass_accept

def enc(tok, t):
    r = tok.encode(t, add_special_tokens=False)
    if isinstance(r, dict): r = r['input_ids']
    return [int(x) for x in r]

@torch.no_grad()
def main():
    from welq.engine.nemotron_engine import NemotronEngine
    from welq.eval.qwen4_chat import load_qwen4_tokenizer
    from welq.engine.qwen4_engine import resolve_model_dir
    from welq.cli import _ensure_tokenizer_deps
    _ensure_tokenizer_deps(); tok = load_qwen4_tokenizer(resolve_model_dir(str(C.CKPT_QWEN4), None))
    code = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
    code_ids = enc(tok, (code * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n")
    chat_ids = enc(tok, "Write a concise explanation of why the sky appears blue at noon and red at sunset, then list three practical photography tips.")
    out = C.RES / 'step3_cascade153.jsonl'; out.unlink(missing_ok=True)
    t0 = time.time()
    eng = NemotronEngine(str(C.FROZEN141), max_ctx=8192, verbose=False, lookup=True,
                         build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
    eng.capture_graph(); eng.reset_state(); load_s = time.time() - t0
    def sample(logits, sampled, temp, top_p, gen):
        if not sampled: return int(logits.argmax().item())
        p = _filtered_probs(logits, temperature=temp, top_p=top_p, top_k=0, min_p=0.0)
        return int(torch.multinomial(p, 1, generator=gen).item())
    def run(ids, n, sampled, temp, top_p, seed, lookup_on):
        gen = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.prefill(ids, use_graph=True); torch.cuda.synchronize()
        pending = sample(eng.logits, sampled, temp, top_p, gen)
        le = LookupEngine(mode='on', offloaded=False, base_width=3, abs_width=8, burst_width=8) if lookup_on else None
        if le is not None: le.reset(ids)
        res = []; t0 = time.perf_counter(); rounds = 0; accepted = 0; drafted = 0; verified = 0; rollbacks = 0
        while len(res) < n:
            rounds += 1
            info = le.propose(pending, max_k=3) if le is not None else None
            if info is None or not info.tokens:
                res.append(pending)
                if le is not None: le.append([pending])
                if len(res) >= n: break
                eng.step(pending, use_graph=True); torch.cuda.synchronize()
                pending = sample(eng.logits, sampled, temp, top_p, gen)
                continue
            drafts = list(info.tokens)[:3]
            inputs = [pending] + drafts; pos0 = int(eng.pos)
            snap = eng.snapshot_recurrent()
            L = eng.verify_tokens(inputs, compute_logits=True); verified += len(inputs)
            ts = [sample(L[i], sampled, temp, top_p, gen) for i in range(len(inputs))]
            r = 0
            while r < len(drafts) and ts[r] == drafts[r]: r += 1
            bonus = ts[r]; P = r + 1; emitted = inputs[:P]
            res.extend(emitted)
            if P < len(inputs): rollbacks += 1
            eng.rollback_verify(inputs, pos0, P, snap); torch.cuda.synchronize()
            le.append(emitted); le.update_round(accepted=r, proposed=len(drafts))
            accepted += r; drafted += len(drafts); pending = bonus
        wall = time.perf_counter() - t0
        return res[:n], n / max(wall, 1e-9), dict(rounds=rounds, accepted=accepted, drafted=drafted,
                                                  verified=verified, rollbacks=rollbacks,
                                                  lookup=(le.stats() if le is not None else None))
    for pname, ids in (('Code-Edit', code_ids), ('Chat', chat_ids)):
        for tm in ('T0', 'T1.0'):
            sampled = tm == 'T1.0'; temp = 1.0 if sampled else 0.0
            seed = 153200 + (0 if pname == 'Code-Edit' else 500)
            r0, s0, st0 = run(ids, 64, sampled, temp, 0.95 if sampled else 1.0, seed, False)
            r1, s1, st1 = run(ids, 64, sampled, temp, 0.95 if sampled else 1.0, seed, True)
            rec = dict(kind='cascade_spec153', prompt=pname, temp=tm, n=64,
                       k0_tok_s=round(s0, 2), lookup_tok_s=round(s1, 2),
                       speedup=round(s1 / max(s0, 1e-9), 3),
                       match=int(sum(int(a == b) for a, b in zip(r0, r1))) if not sampled else None,
                       greedy_exact=bool(r0 == r1) if not sampled else None,
                       lookup_stats=st1, load_s=round(load_s, 1))
            C.append(out, rec); print('[cascade153]', rec, flush=True)
    # 128-token greedy lossless parity on code-edit
    r0, s0, _ = run(code_ids, 128, False, 0.0, 1.0, 153777, False)
    r1, s1, st1 = run(code_ids, 128, False, 0.0, 1.0, 153777, True)
    m = sum(int(a == b) for a, b in zip(r0, r1))
    rec = dict(kind='cascade_lossless153', n=128, matches=m, total=128, pass_exact=bool(m == 128 and r0 == r1),
               k0_tok_s=round(s0, 2), lookup_tok_s=round(s1, 2), speedup=round(s1 / max(s0, 1e-9), 3),
               lookup_stats=st1)
    C.append(out, rec); print('[cascade153] lossless', rec, flush=True)
    # MC N=2000
    torch.manual_seed(153); rng = np.random.default_rng(153)
    logits = torch.tensor([[2.0, 1.0, 0.0, -1.0]])
    p = _filtered_probs(logits[0], 1.0, 0.95, 0, 0.0).numpy(); counts = np.zeros(4); us = rng.random(2001)
    for i in range(2000):
        rr = point_mass_accept(logits, [1], temperature=1.0, top_p=0.95, u=[float(us[i])])
        counts[rr.emitted[0]] += 1
    tv = 0.5 * float(np.abs(counts / 2000 - p).sum())
    C.append(out, dict(kind='mc153', model='cascade3', n=2000, tv=round(tv, 5), pass_tv=bool(tv <= 0.03)))

if __name__ == '__main__': main()
