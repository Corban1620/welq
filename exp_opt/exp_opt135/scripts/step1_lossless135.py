"""exp135 Step1: greedy 384/384 across K=1..5 + adaptive + hybrid suffix/MTP on
v127/v128, 4 code-edit exact prompts, and MC N=2000 T=0.6 distribution parity."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT/'exp_opt/exp_opt115/work/pydeps'),
                str(ROOT/'exp_opt/exp_opt135/scripts'),
                str(ROOT/'exp_opt/exp_opt131/scripts')]
import torch
from common135 import RES, V127, V128, MTP, append, CODE_EDIT_PROMPTS
from welq.engine.qwen4_engine import Qwen4Engine, resolve_model_dir
from welq.engine.qwen4_mtp import Qwen4MTP
from welq.engine.qwen4_spec import Qwen4SpecSession
from welq.engine.suffix_draft import SuffixDrafter
from welq.eval.qwen4_chat import load_qwen4_tokenizer
from welq.cli import _ensure_tokenizer_deps

OUT = RES / 'step1_lossless135.jsonl'
PROMPTS = {
    'coding_python_rust': "Write a Python function that returns the longest increasing subsequence of an integer list, then write the equivalent Rust implementation using binary search. Include concise comments.",
    'json_tool_call': "You are an API assistant. Generate a JSON array of twelve tool calls named get_weather for cities Paris, London, Tokyo and Rome, with fields city and units. Output only JSON.",
    'general_qa': "Explain in clear detail why the Roman Republic transformed into the Roman Empire, discussing the roles of Marius, Sulla, Pompey, Caesar and Augustus.",
}
FIXED_PROMPT = ("You are an expert Python engineer. Write a concise function that merges two sorted "
                "integer lists into one sorted list without using itertools. Include input checks "
                "and two example calls in your answer.")
CKPTS = {'v127': V127, 'v128': V128}


@torch.no_grad()
def greedy_ref(eng, ids, n):
    eng.reset_state(); eng.prefill_chunked(ids, chunk_size=256); torch.cuda.synchronize()
    cur = int(eng.get_argmax()); out = []
    for _ in range(n):
        out.append(cur)
        eng.pre_step(cur); eng.graph.replay(); torch.cuda.synchronize(); cur = int(eng.get_argmax())
    return out


@torch.no_grad()
def run_mode(sess, ids, n):
    sess.prefill(ids, chunk_size=256, sync=True)
    s0 = len(sess.stats)
    out = []
    while len(out) < n:
        em, _ = sess.step(); out.extend(em)
    sts = sess.stats[s0:]
    return out[:n], sts


def set_mode(sess, mtp, kind, k=2):
    if kind == 'fixed':
        sess.K = int(k); sess.M = int(k) + 1
        sess.ver = sess.verify[int(k) + 1]
        sess._fixed = True; sess.conf_thresh = None; sess.suffix_draft = False; sess.suffix = None
    elif kind == 'adaptive':
        sess.K = 2; sess.M = 3; sess.ver = sess.verify[3]
        sess._fixed = False; sess.conf_thresh = 0.94; sess.kmax = 5
        sess.suffix_draft = False; sess.suffix = None
    else:
        sess.K = 2; sess.M = 3; sess.ver = sess.verify[3]
        sess._fixed = False; sess.conf_thresh = 0.94; sess.kmax = 5
        sess.suffix_draft = True
        sess.suffix = SuffixDrafter(max_k=5)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpts', default='v127,v128')
    ap.add_argument('--tokens', type=int, default=128); ap.add_argument('--code-tokens', type=int, default=64)
    ap.add_argument('--mode', default='greedy,mc')
    args = ap.parse_args()
    if OUT.exists() and args.mode == 'greedy,mc':
        OUT.unlink()
    _ensure_tokenizer_deps(); md = resolve_model_dir(None); tok = load_qwen4_tokenizer(md)
    prompts = {k: [int(x) for x in tok.encode(v, add_special_tokens=False)] for k, v in PROMPTS.items()}
    code_prompts = [(nm, [int(x) for x in tok.encode(txt, add_special_tokens=False)]) for nm, txt in CODE_EDIT_PROMPTS]
    fixed_ids = [int(x) for x in tok.encode(FIXED_PROMPT, add_special_tokens=False)]
    for name in args.ckpts.split(','):
        eng = Qwen4Engine(str(CKPTS[name]), max_ctx=8192, kv_dtype='bf16', verbose=False, model_dir=str(md))
        eng.reset_state(); eng.capture_graph(); eng.reset_state()
        mtp = Qwen4MTP(eng, MTP, max_ctx=8192, kv_mode=1, verbose=False)
        sess = Qwen4SpecSession(eng, mtp, K=2, verbose=False)
        mtp.prepare_graphs((1, 2, 3, 4, 5))
        for M in range(2, 7):
            sess._get_ver(M)
        print('[lossless135] loaded', name, flush=True)
        if 'greedy' in args.mode:
            refs = {pn: greedy_ref(eng, ids, args.tokens) for pn, ids in prompts.items()}
            need = sum(len(v) for v in refs.values())
            for kind, k in ([('fixed', k) for k in (1,2,3,4,5)] + [('adaptive',2), ('hybrid',2)]):
                set_mode(sess, mtp, kind, k)
                total = 0; match = 0; per = {}
                for pn, ids in prompts.items():
                    out, sts = run_mode(sess, ids, args.tokens)
                    ref = refs[pn]
                    m = sum(int(a == b) for a, b in zip(out, ref))
                    per[pn] = dict(tokens=len(out), match=m, pass_exact=bool(m == len(ref)),
                                   rounds=len(sts),
                                   accepted=sum(int(s['accepted_drafts']) for s in sts),
                                   suffix_hits=sum(1 for s in sts if s.get('suffix_used', False)))
                    total += len(ref); match += m
                label = kind if kind != 'fixed' else f'fixed_K{k}'
                rec = dict(kind='greedy_parity135', ckpt=name, mode=label, K=(k if kind=='fixed' else 2),
                           tokens_per_prompt=args.tokens, total_tokens=total, match_tokens=match,
                           pass_all=bool(match == total and total == need), per_prompt=per)
                append(OUT, rec)
                assert rec['pass_all'], rec
            # code-edit prompt parity for fixed K=1..5 + adaptive + hybrid
            code_refs = {nm: greedy_ref(eng, ids, args.code_tokens) for nm, ids in code_prompts}
            code_modes = [('fixed', k) for k in (1, 2, 3, 4, 5)] + [('adaptive', 2), ('hybrid', 2)]
            for kind, kk in code_modes:
                set_mode(sess, mtp, kind, kk)
                code_mode_label = kind if kind != 'fixed' else f'fixed_K{kk}'
                total = 0; match = 0; suffix_rounds = 0; suffix_drafted = 0; suffix_acc = 0; per = {}
                for nm, ids in code_prompts:
                    out, sts = run_mode(sess, ids, args.code_tokens)
                    ref = code_refs[nm]
                    m = sum(int(a == b) for a, b in zip(out, ref))
                    sr = [s for s in sts if s.get('suffix_used', False)]
                    suffix_rounds += len(sr)
                    suffix_drafted += sum(int(s.get('K_drafted', 0)) for s in sr)
                    suffix_acc += sum(int(s['accepted_drafts']) for s in sr)
                    per[nm] = dict(tokens=len(out), match=m, pass_exact=bool(m == len(ref)),
                                   rounds=len(sts), suffix_rounds=len(sr),
                                   suffix_drafted=sum(int(s.get('K_drafted',0)) for s in sr),
                                   suffix_accepted=sum(int(s['accepted_drafts']) for s in sr))
                    total += len(ref); match += m
                rec = dict(kind='code_edit_parity135', ckpt=name, mode=code_mode_label,
                           tokens_per_prompt=args.code_tokens, total_tokens=total, match_tokens=match,
                           suffix_rounds=suffix_rounds, suffix_drafted=suffix_drafted,
                           suffix_accepted=suffix_acc,
                           suffix_accept_pct=round(100.0*suffix_acc/max(1,suffix_drafted),2),
                           pass_all=bool(match == total), per_prompt=per)
                append(OUT, rec)
                assert rec['pass_all'], rec
                if kind == 'hybrid':
                    assert suffix_rounds > 0, ('hybrid suffix never fired on code prompts', rec)
        if 'mc' in args.mode:
            from step1_lossless131 import run_mc
            sess.K = 1; sess.M = 2; sess.ver = sess.verify[2]; sess._fixed = True
            sess.conf_thresh = None; sess.suffix_draft = False; sess.suffix = None
            run_mc(eng, mtp, sess, fixed_ids, OUT, name)
        del sess, mtp, eng; gc.collect(); torch.cuda.empty_cache()
    print('LOSSLESS135 DONE', flush=True)

if __name__ == '__main__':
    main()
