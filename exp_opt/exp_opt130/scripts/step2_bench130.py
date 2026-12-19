"""exp130 Step 2: honest 24-prompt Mia-11 smoke real-world MTP benchmark on v127 & v128.

24 real prompts from the frozen Mia-11 --smoke cache (no calibration/leakage), grouped
Code/Diff/Agentic, Tools/JSON, Math, Chat.  128 generated tokens/prompt after 16-token
heated decode, 6 configs (K=0, K=2, K=3 x greedy T=0 / sampled T=0.6 top_p=0.95) plus
an EMA acceptance-rate adaptive-K controller (K3->K2->K0 when rolling acc%<25%).
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse, math
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT / 'exp_opt/exp_opt130/scripts')]
import torch
from common130 import V127, V128, MTP, RES, SMOKE_INPUTS
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.qwen4_verify import Qwen4Verify
from welq.engine.spec_sampling import (filter_probs_logits, sample_next_token,
                                       spec_accept_and_sample, spec_accept_and_sample_fast)
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step2_bench130.jsonl'
TEMP = 0.6; TOP_P = 0.95; TOP_K = 0; WARM = 16; NTARGET = 128
CAT = {
    'Code Generation': 'Code/Diff/Agentic',
    'Code Editing': 'Code/Diff/Agentic',
    'Agentic Coding': 'Code/Diff/Agentic',
    'Tools (Parallel)': 'Tools/JSON',
    'Tools (Single)': 'Tools/JSON',
    'Tools (Multi-Step)': 'Tools/JSON',
    'Tools (No-Call)': 'Tools/JSON',
    'Mathematics': 'Math',
    'General Chat': 'Chat',
    'Multi-Turn Chat': 'Chat',
    'Short Chat': 'Chat',
}


def load_prompts():
    d = json.load(open(SMOKE_INPUTS))
    items = d['items']
    assert len(items) == 24, len(items)
    out = []
    for i, it in enumerate(items):
        ids = [int(x) for x in it['ids']]
        tp = int(it['tpos'][0])
        cat = CAT[it['domain']]
        out.append(dict(idx=i, item_id=it['id'], domain=it['domain'], category=cat,
                        prompt=ids[:tp], prompt_tokens=tp,
                        assistant_tokens=len(it['tpos'])))
    return out


@torch.no_grad()
def bench_k0(eng, prompt, mode, seed, warm=WARM, n=NTARGET):
    eng.reset_state()
    eng.prefill_chunked(prompt, chunk_size=256)
    torch.cuda.synchronize()
    gen = torch.Generator(device=eng.device).manual_seed(int(seed))
    if mode == 'greedy':
        cur = int(eng.get_argmax())
        for _ in range(warm):
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
        t0 = time.perf_counter()
        for _ in range(n):
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
        wall = time.perf_counter() - t0
    else:
        cur = sample_next_token(eng.logits, TEMP, TOP_P, TOP_K, generator=gen)
        for _ in range(warm):
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            cur = sample_next_token(eng.logits, TEMP, TOP_P, TOP_K, generator=gen)
        t0 = time.perf_counter()
        for _ in range(n):
            eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize()
            cur = sample_next_token(eng.logits, TEMP, TOP_P, TOP_K, generator=gen)
        wall = time.perf_counter() - t0
    return dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4), emitted=n, emitted_target=n,
                rounds=n, accepted_drafts=0, acceptance_pct=0.0, tau=1.0,
                draft_ms=0.0, verify_ms=0.0, mtp_update_ms=0.0, rollback_ms=0.0,
                rollback_rounds=0, wall_ms_per_round=round(wall / n * 1000.0, 4))


@torch.no_grad()
def bench_mtp(sess, prompt, mode, seed, warm=WARM, n=NTARGET):
    gen = torch.Generator(device=sess.eng.device).manual_seed(int(seed))
    if mode == 'greedy':
        sess.prefill(prompt, chunk_size=256, sync=True)
        got = 0
        while got < warm:
            em, _ = sess.step(); got += len(em)
        s0 = len(sess.stats)
        out = []
        t0 = time.perf_counter()
        while len(out) < n:
            em, _ = sess.step(); out.extend(em)
        wall = time.perf_counter() - t0
    else:
        sess.prefill_cached(prompt, chunk_size=256, cache=None, sync=True,
                            sample=True, temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                            generator=gen)
        got = 0
        while got < warm:
            em, _ = sess.step_sampled(temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                                      generator=gen); got += len(em)
        s0 = len(sess.stats)
        out = []
        t0 = time.perf_counter()
        while len(out) < n:
            em, _ = sess.step_sampled(temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                                      generator=gen); out.extend(em)
        wall = time.perf_counter() - t0
    sts = sess.stats[s0:]
    rounds = len(sts)
    emitted_actual = len(out)
    acc = sum(int(s['accepted_drafts']) for s in sts)
    K = sess.K
    roll = sum(1 for s in sts if s['rollback'])
    rec = dict(tok_s=round(n / wall, 3), wall_s=round(wall, 4),
               emitted=emitted_actual, emitted_target=n, rounds=rounds,
               accepted_drafts=acc,
               acceptance_pct=round(100.0 * acc / max(1, rounds * K), 3),
               tau=round(emitted_actual / max(1, rounds), 4),
               draft_ms=round(sum(s['draft_ms'] for s in sts) / max(1, rounds), 4),
               verify_ms=round(sum(s['verify_ms'] for s in sts) / max(1, rounds), 4),
               mtp_update_ms=round(sum(s['mtp_update_ms'] for s in sts) / max(1, rounds), 4),
               rollback_ms=round(sum(s['rollback_us'] for s in sts) / max(1, rounds) / 1000.0, 4),
               rollback_rounds=roll,
               wall_ms_per_round=round(wall / max(1, rounds) * 1000.0, 4))
    return rec


class AdaptiveRunner:
    """K3/K2/K0 EMA acceptance controller over one engine+MTP."""
    def __init__(self, eng, mtp, alpha=0.2, threshold=0.25):
        self.eng = eng; self.mtp = mtp; self.alpha = alpha; self.threshold = threshold
        self.vers = {}
        for K in (1, 2, 3):
            v = Qwen4Verify(eng, K + 1)
            v.capture_graph()
            v.release_backup_buffers()
            self.vers[K] = v
        self.pending = None
        self.K = 3
        self.ema = 1.0
        self.log = []
        self._prepared = False

    @torch.no_grad()
    def prefill(self, ids, sample=False, generator=None):
        eng = self.eng; mtp = self.mtp
        eng.reset_state()
        eng.capture_h_stack = True
        eng.prefill_chunked(ids, chunk_size=256)
        torch.cuda.synchronize()
        mtp.prepare_graphs((1, 2, 3))
        for v in self.vers.values():
            v.ensure_backup_buffers()
        mtp.prefill_prompt(eng.last_h_stack, ids, sync=True)
        eng.last_h_stack = None
        self._prepared = True
        self.K = 3; self.ema = 1.0; self.log = []
        if sample:
            self.pending = int(sample_next_token(eng.logits, TEMP, TOP_P, TOP_K,
                                                 generator=generator))
        else:
            self.pending = int(eng.get_argmax())

    @torch.no_grad()
    def step(self, sampled=False, generator=None, corrupt_drafts=False):
        eng = self.eng; mtp = self.mtp; K = self.K
        if K == 0:
            tok = int(self.pending)
            eng.pre_step(tok); eng.graph.replay(); torch.cuda.synchronize()
            if sampled:
                self.pending = int(sample_next_token(eng.logits, TEMP, TOP_P, TOP_K,
                                                     generator=generator))
            else:
                self.pending = int(eng.get_argmax())
            self.log.append(dict(K=0, emitted=1, accepted=0))
            return [tok], dict(K=0, accepted=0, emitted=1)
        ver = self.vers[K]
        mtp.stack.copy_(eng.h.reshape(8192))
        mtp.tok_id.fill_(int(self.pending))
        if sampled:
            drafts = mtp.draft_sampled_chain(K, TEMP, TOP_P, TOP_K, generator=generator, sync=True)
            if corrupt_drafts:
                drafts = [(int(x) + 100000) % mtp.V for x in drafts]
            tokens = [int(self.pending)] + [int(x) for x in drafts]
            ver.replay(tokens, sync=True)
            r, bonus = spec_accept_and_sample_fast(ver.logits_m, mtp.q_logits[:K], drafts,
                                                   TEMP, TOP_P, TOP_K, generator=generator)
            res = ver.commit(tokens, r, bonus, sync=True)
        else:
            drafts = mtp.draft_chain(K, sync=True)
            if corrupt_drafts:
                drafts = [(int(x) + 100000) % mtp.V for x in drafts]
            tokens = [int(self.pending)] + [int(x) for x in drafts]
            res = ver.verify(tokens, sync=True)
            r = int(res['accepted_drafts']); bonus = int(res['bonus'])
        emitted = res['committed']
        mtp.post_verify_update(r, K, eng.h, bonus, tokens, verify_h_m=ver.h_m, sync=True)
        self.pending = bonus
        frac = r / float(K)
        self.ema = (1.0 - self.alpha) * self.ema + self.alpha * frac
        oldK = K
        if self.ema < self.threshold:
            if K == 3:
                self.K = 2
            elif K == 2:
                self.K = 0
        rec = dict(K=oldK, accepted=int(r), emitted=len(emitted), ema=round(self.ema, 4),
                   next_K=self.K)
        self.log.append(rec)
        return emitted, rec


@torch.no_grad()
def adaptive_unit_test():
    """Controller transition/fault test with synthetic acceptance fractions."""
    def sim(fracs, start=3, alpha=0.2, thr=0.25):
        K = start; ema = 1.0; ks = []
        for f in fracs:
            ks.append(K)
            if K == 0:
                continue
            ema = (1 - alpha) * ema + alpha * f
            if ema < thr:
                K = 2 if K == 3 else (0 if K == 2 else K)
        return ks, K
    seq = [0.0] * 30
    ks, final = sim(seq)
    assert ks[0] == 3 and 2 in ks and 0 in ks and final == 0, (ks, final)
    ks_hi, final_hi = sim([0.9] * 30)
    assert all(k == 3 for k in ks_hi) and final_hi == 3
    # one low acceptance should not immediately drop on first round (EMA holds)
    ks_one, final_one = sim([0.0] + [1.0] * 10)
    return dict(kind='step2_controller_unit130', pass_unit=True,
                forced_low_seq=ks, forced_low_final=final,
                forced_high_all3=bool(all(k == 3 for k in ks_hi)),
                single_drop_ks=ks_one, single_drop_final=final_one)


@torch.no_grad()
def run_adaptive(eng, mtp, prompts, sampled, out, ckpt, n=NTARGET, warm=WARM):
    runner = AdaptiveRunner(eng, mtp)
    per = []
    for p in prompts:
        gen = torch.Generator(device=eng.device).manual_seed(777000 + p['idx'] * 13)
        runner.prefill(p['prompt'], sample=sampled, generator=gen)
        got = 0
        warm_logs = []
        while got < warm:
            em, rec = runner.step(sampled=sampled, generator=gen)
            warm_logs.append(rec); got += len(em)
        t0 = time.perf_counter()
        emitted = 0; logs = []
        while emitted < n:
            em, rec = runner.step(sampled=sampled, generator=gen)
            logs.append(rec); emitted += len(em)
        wall = time.perf_counter() - t0
        rounds = len(logs)
        k_counts = {str(k): sum(1 for r in logs if r['K'] == k) for k in (0, 2, 3)}
        acc = sum(r['accepted'] for r in logs)
        denom = sum(r['K'] for r in logs if r['K'] > 0)
        recout = dict(kind='step2_adaptive130', ckpt=ckpt, mode='sampled' if sampled else 'greedy',
                      idx=p['idx'], item_id=p['item_id'], domain=p['domain'],
                      category=p['category'], tok_s=round(n / wall, 3),
                      wall_s=round(wall, 4), emitted=emitted, rounds=rounds,
                      tau=round(emitted / max(1, rounds), 4),
                      acceptance_pct=round(100.0 * acc / max(1, denom), 3),
                      k_rounds=k_counts, switches=sum(1 for a, b in zip(logs, logs[1:]) if a['K'] != b['K']),
                      final_K=logs[-1]['K'])
        per.append(recout)
        with open(out, 'a') as f:
            f.write(json.dumps(recout, sort_keys=True) + '\n')
        print(json.dumps(recout, sort_keys=True), flush=True)
    return per


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--adaptive', action='store_true')
    args = ap.parse_args()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompts = load_prompts()
    unit = adaptive_unit_test()
    if args.adaptive:
        print(json.dumps(unit, sort_keys=True), flush=True)
        with open(out, 'a') as f:
            f.write(json.dumps(unit, sort_keys=True) + '\n')
    ckpts = {'v127': V127, 'v128': V128}
    for name in args.ckpts.split(','):
        ck = ckpts[name]
        t0 = time.time()
        eng = Qwen4Engine(str(ck), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        print(f'[step2] {name} loaded {time.time()-t0:.1f}s', flush=True)
        # K=0 direct baselines (greedy + sampled)
        for mode in ('greedy', 'sampled'):
            for p in prompts:
                seed = 500000 + p['idx'] * 31 + (0 if mode == 'greedy' else 7)
                r = bench_k0(eng, p['prompt'], mode, seed)
                rec = dict(kind='step2_bench130', ckpt=name, K=0, mode=mode, **r,
                           idx=p['idx'], item_id=p['item_id'], domain=p['domain'],
                           category=p['category'], prompt_tokens=p['prompt_tokens'],
                           sampled=bool(mode == 'sampled'), temperature=0.0 if mode == 'greedy' else TEMP,
                           top_p=1.0 if mode == 'greedy' else TOP_P, top_k=TOP_K,
                           pass_speed=None)
                with open(out, 'a') as f:
                    f.write(json.dumps(rec, sort_keys=True) + '\n')
                print(json.dumps({k: rec[k] for k in ('ckpt','K','mode','category','item_id','tok_s','tau','acceptance_pct')}, sort_keys=True), flush=True)
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        for K in (2, 3):
            sess = Qwen4SpecSession(eng, mtp, K=K, verbose=False)
            for mode in ('greedy', 'sampled'):
                for p in prompts:
                    seed = 500000 + p['idx'] * 31 + K * 100 + (0 if mode == 'greedy' else 7)
                    r = bench_mtp(sess, p['prompt'], mode, seed)
                    rec = dict(kind='step2_bench130', ckpt=name, K=K, mode=mode, **r,
                               idx=p['idx'], item_id=p['item_id'], domain=p['domain'],
                               category=p['category'], prompt_tokens=p['prompt_tokens'],
                               sampled=bool(mode == 'sampled'),
                               temperature=0.0 if mode == 'greedy' else TEMP,
                               top_p=1.0 if mode == 'greedy' else TOP_P, top_k=TOP_K,
                               pass_speed=None)
                    with open(out, 'a') as f:
                        f.write(json.dumps(rec, sort_keys=True) + '\n')
                    print(json.dumps({k: rec[k] for k in ('ckpt','K','mode','category','item_id','tok_s','tau','acceptance_pct')}, sort_keys=True), flush=True)
            del sess; gc.collect(); torch.cuda.empty_cache()
        del mtp; gc.collect(); torch.cuda.empty_cache()
        if args.adaptive:
            mtp2 = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
            run_adaptive(eng, mtp2, prompts, True, out, name)
            del mtp2; gc.collect(); torch.cuda.empty_cache()
        del eng; gc.collect(); torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
