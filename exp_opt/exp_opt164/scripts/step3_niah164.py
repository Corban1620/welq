"""exp140 Step 3: 128K context NIAH 3/3 passkey retrieval with native engine (exp140 ckpt)."""
from __future__ import annotations
import os, sys, json, time, gc, argparse
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt164/scripts')]
import torch
import common164 as C


def rss_gib():
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024*1024), 3)
    except Exception:
        return 0.0
from welq.engine.nemotron_engine import NemotronEngine
from welq.engine.nemotron_prefill import prefill_chunked_long


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tier', choices=list(C.TIERS), required=True)
    ap.add_argument('--ckpt-dir', default=None); ap.add_argument('--out', default=None)
    args = ap.parse_args(); tier = args.tier; ckpt = Path(args.ckpt_dir) if args.ckpt_dir else C.CKPT[tier]
    out = Path(args.out) if args.out else C.RES / f'step3_niah164_{tier}.jsonl'
    if out.exists(): out.unlink()
    tok = C.load_tok()
    filler_text = ('The archive records many routine engineering notes about schedules, storage, '
                   'network configuration, maintenance windows and verification procedures. ')
    filler_ids = [int(x) for x in tok(filler_text, add_special_tokens=False)['input_ids']]
    target = 32768
    max_ctx = target + 256
    eng = NemotronEngine(str(ckpt), max_ctx=max_ctx, verbose=True, kv_dtype='int4', build_dir=str(C.VBUILD), kernel_build_dir=str(C.NEMO_BUILD))
    torch.cuda.reset_peak_memory_stats()
    trials = [('passkey-739184', 0.10), ('passkey-284615', 0.50), ('passkey-916372', 0.90)]
    rows = []
    for pi, (key, depth) in enumerate(trials):
        needle = f' The secret passkey is {key}. '
        needle_ids = [int(x) for x in tok(needle, add_special_tokens=False)['input_ids']]
        question = f'\nQuestion: What is the secret passkey? Answer with the passkey only.\nAnswer:'
        q_ids = [int(x) for x in tok(question, add_special_tokens=False)['input_ids']]
        need = target - len(q_ids) - len(needle_ids)
        assert need > 0
        base = (filler_ids * (need // len(filler_ids) + 2))[:need]
        ins = int(need * depth)
        ids = base[:ins] + needle_ids + base[ins:] + q_ids
        assert len(ids) == target
        eng.reset_state()
        t0 = time.time()
        logits, _h, _pf = prefill_chunked_long(eng, ids, chunk=2048, write_state=True,
                                               return_logits=True, verbose=True, offload_embed=True)
        pre_s = time.time() - t0
        # save prefill states, capture graph after offload restore, restore states
        saved = []
        for d in eng.mamba_layers:
            saved.append((d['conv_state'].clone(), d['ssm_state'].clone()))
        for d in eng.attn_layers:
            saved.append((d['kc'].clone(), d['vc'].clone(), d['ks'].clone(), d['vs'].clone()))
        eng.capture_graph()
        si = 0
        for d in eng.mamba_layers:
            d['conv_state'].copy_(saved[si][0]); d['ssm_state'].copy_(saved[si][1]); si += 1
        for d in eng.attn_layers:
            d['kc'].copy_(saved[si][0]); d['vc'].copy_(saved[si][1])
            d['ks'].copy_(saved[si][2]); d['vs'].copy_(saved[si][3]); si += 1
        del saved
        eng.pos = len(ids); eng.pos_buf[0] = len(ids)
        cur = int(logits.argmax().item())
        gen = []
        for _ in range(64):
            gen.append(cur)
            if cur == int(getattr(tok, 'eos_token_id', 11) or 11):
                break
            eng.step(cur, use_graph=True)
            cur = int(eng.logits.argmax().item())
        text = tok.decode(gen, skip_special_tokens=False)
        ok = key in text
        peak = torch.cuda.max_memory_allocated() / 2**30
        rec = dict(kind='niah164', tier=tier, trial=pi, passkey=key, depth=depth, prompt_tokens=len(ids),
                   prefill_s=round(pre_s, 2), prefill_tok_s=round(len(ids) / max(pre_s, 1e-9), 2),
                   generated=text, pass_key=bool(ok), kv_dtype='int4',
                   peak_vram_gib=round(peak, 4), rss_gib=rss_gib(), ctx_limit_gib=14.80)
        C.append(out, rec); rows.append(rec)
        print(f'[niah151] trial {pi} depth {depth} pass {ok} prefill {pre_s:.1f}s peak {peak:.3f}GiB text={text!r}', flush=True)
        del logits
        gc.collect(); torch.cuda.empty_cache()
    summ = dict(kind='niah_summary164', tier=tier, trials=len(rows), pass_count=sum(int(r['pass_key']) for r in rows),
                context_tokens=target, kv_dtype='int4',
                peak_vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 4),
                rss_gib=rss_gib(),
                t3_zero=not bool(getattr(eng, '_tier_has_t3', False)),
                pass_vram=bool(torch.cuda.max_memory_allocated() / 2**30 <= 14.80),
                pass_all=bool(all(r['pass_key'] for r in rows) and torch.cuda.max_memory_allocated()/2**30 <= 14.80))
    C.append(out, summ)
    print('NIAH164', summ, flush=True)
    if not summ['pass_all']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
