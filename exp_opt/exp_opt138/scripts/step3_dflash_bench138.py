"""exp138 Step 3: heated WELQ Muse + DFlash-2 effective throughput benchmark.

4 domain prompts (Coding, Tools, Math, Chat), contexts 128 and 2048, temperatures T=0
and T=1.0/top_p=0.95/top_k=64, fixed M=8 (max draft 7), 64 requested tokens after 16
warmup tokens. Reports effective tok/s, tau, draft ms, peak VRAM.
"""
from __future__ import annotations
import os, sys, json, time, gc, argparse, math
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt138/scripts')]
import torch
import common138 as C
from welq.engine.muse_engine import MuseEngine
from welq.engine.muse_dflash2 import MuseDFlash2, MuseDFlashSession, filtered_probs

PROMPTS = {
    'Coding': "Write a concise Python function to merge two sorted lists and include two example calls.",
    'Tools': "Return a JSON array of three get_weather tool calls for Paris, London and Tokyo.",
    'Math': "Compute 17 * 23 step by step and explain each arithmetic step concisely.",
    'Chat': "Explain in two short paragraphs why the sky is blue and why sunsets are red.",
}



@torch.no_grad()
def synth_context(eng, df, sess, ids, ctx, sampled, temp, gen):
    """Zero-KV context probe at absolute position ctx (same convention as engine K=0 probe):
    all historical KV cache entries are zero (one real anchor committed at ctx-1), draft
    context rings hold zero K/V at valid slots; avoids O(T) chunked prefill weight rereads."""
    from welq.engine.muse_engine import MuseEngine
    sess.reset_state()
    for lay in eng.layers:
        lay['kc'].zero_(); lay['vc'].zero_(); lay['ks'].zero_(); lay['vs'].zero_()
    for lay in df.layers:
        lay['ctx_k'].zero_(); lay['ctx_v'].zero_()
    win = df.window
    df.ctx_pos.fill_(-10 ** 9)
    k0 = max(0, ctx - win)
    positions = torch.arange(k0, ctx, dtype=torch.long, device=eng.dev)
    slots = torch.remainder(positions, win)
    df.ctx_pos.index_copy_(0, slots, positions)
    df.pos = ctx; df.taps_count = ctx
    tok_last = int(ids[-1]) if len(ids) else 200000
    eng.batch_forward([tok_last, tok_last], ctx - 1)
    eng.commit_mr_batch(ctx - 1, 1)
    logits = eng.mr_logits[0].detach().float()
    if sampled:
        probs = filtered_probs(logits, temp, 0.95, 64)
        pend = int(torch.multinomial(probs, 1, generator=gen).item())
    else:
        pend = int(logits.argmax().item())
    sess.pos = ctx; sess.pending = pend; sess._seq = []
    torch.cuda.synchronize()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', default='128,2048')
    ap.add_argument('--temps', default='0.0,1.0')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--warm', type=int, default=16)
    args = ap.parse_args()
    out = C.RES / 'step3_dflash_bench138.jsonl'
    if out.exists():
        out.unlink()
    tok = C.load_tok()
    base = tok('The quick brown fox jumps over the lazy dog while noting technical details. ',
               add_special_tokens=False)['input_ids']
    def pad_to(ids, ctx):
        ids = list(ids)
        if len(ids) >= ctx:
            return ids[-ctx:]
        f = []
        while len(ids) + len(f) < ctx:
            f.extend(base)
        return ids + f[:ctx - len(ids)]
    raw_prompts = {}
    for name, text in PROMPTS.items():
        txt = C.render_muse(tok, [{'role': 'user', 'content': text}], add_generation_prompt=True)
        raw_prompts[name] = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
    eng = MuseEngine(str(C.CKPT), max_ctx=4096, kv_dtype='bf16', verbose=False,
                     build_dir=str(C.WORK / 'extbuild_muse138'),
                     gemv_build_root=str(C.WORK / 'extbuild_gemv138'),
                     embed_host=True, capture_taps=True, mr_build_dir=str(C.WORK / 'extbuild_muse_mr138'),
                     viterbi_build_dir=str(C.WORK / 'extbuild_viterbi138'))
    df = MuseDFlash2(eng, assistant_path=str(C.WORK / 'welq_muse_assistant_4bpw/muse_assistant_welq.safetensors'),
                     build_dir=str(C.WORK / 'extbuild_viterbi138'), verbose=True)
    sess = MuseDFlashSession(eng, df, spec_mode='dflash2', dspark_thresh=None, max_draft=7)
    print('[dflash_bench138] loaded vram', round(torch.cuda.memory_allocated()/2**30, 3), flush=True)
    # Measure runtime peak (exclude the one-time assistant-load dequant transient).
    torch.cuda.reset_peak_memory_stats()
    for ctx in [int(x) for x in args.contexts.split(',')]:
        for temp_s in args.temps.split(','):
            temp = float(temp_s); sampled = temp > 0.0
            rows = []
            for di, (dom, rid) in enumerate(raw_prompts.items()):
                ids = pad_to(rid, ctx)
                t0 = time.perf_counter()
                gen = None
                if sampled:
                    gen = torch.Generator(device=eng.dev).manual_seed(910000 + di * 37)
                synth_context(eng, df, sess, ids, ctx, sampled, temp if sampled else 0.0, gen)
                pre_s = time.perf_counter() - t0
                # warmup
                got = 0; s0 = len(sess.stats)
                while got < args.warm:
                    em, _ = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                                      top_k=64 if sampled else 0, generator=gen)
                    got += len(em)
                s0 = len(sess.stats)
                torch.cuda.reset_peak_memory_stats()
                t1 = time.perf_counter(); emitted = 0
                while emitted < args.n:
                    em, rec = sess.step(temperature=temp if sampled else 0.0, top_p=0.95,
                                        top_k=64 if sampled else 0, generator=gen)
                    emitted += len(em)
                torch.cuda.synchronize(); wall = time.perf_counter() - t1
                row_peak = torch.cuda.max_memory_allocated() / 2**30
                sts = sess.stats[s0:]
                tau = emitted / max(1, len(sts))
                row = dict(kind='dflash_bench138', ctx=ctx, temp=('T0' if not sampled else 'T1.0'),
                           domain=dom, n_requested=args.n, emitted=int(emitted),
                           rounds=len(sts), wall_s=round(wall, 4),
                           tok_s=round(args.n / wall, 2),
                           tok_s_emitted=round(emitted / wall, 2),
                           tau=round(tau, 3), accepted_drafts=int(sum(x['accepted_drafts'] for x in sts)),
                           mean_k_drafted=round(float(sum(x['K_drafted'] for x in sts) / len(sts)), 3),
                           draft_ms=round(float(sum(x['draft_ms'] for x in sts) / len(sts)), 3),
                           prefill_s=round(pre_s, 2), prompt_tokens=len(ids),
                           context_mode='zero_kv_probe',
                           dspark_thresh='fixed_m8',
                           peak_vram_gib=round(row_peak, 3))
                C.append(out, row); rows.append(row)
                print(f'[dflash_bench138] ctx{ctx} {row["temp"]} {dom} {row["tok_s"]} tok/s tau {row["tau"]}', flush=True)
            # aggregate per ctx/temp
            agg = dict(kind='dflash_bench_agg138', ctx=ctx, temp=rows[0]['temp'],
                       tok_s=round(sum(r['tok_s'] for r in rows) / len(rows), 2),
                       tok_s_emitted=round(sum(r['tok_s_emitted'] for r in rows) / len(rows), 2),
                       tau=round(sum(r['tau'] for r in rows) / len(rows), 3),
                       draft_ms=round(sum(r['draft_ms'] for r in rows) / len(rows), 3),
                       n_prompts=len(rows),
                       peak_vram_gib=max(r['peak_vram_gib'] for r in rows))
            C.append(out, agg)
    print('DFLASH BENCH138 DONE', flush=True)


if __name__ == '__main__':
    main()
