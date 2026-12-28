"""exp157 calibraton dedup repair: regenerate duplicate greedy windows with unique prompts/variants."""
from __future__ import annotations
import os, sys, json, time, hashlib, collections, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import numpy as np
import torch
import common157 as C
import step0_cal157 as S

GEN_DIR = C.WORK / 'cal_sc_nemochonk' / 'gen'


def main():
    t0 = time.time()
    leak = json.load(open(C.EVAL / 'leak_index157.json'))
    forbid64 = set(leak['eval_char64']) | set(leak['wt2_char64'])
    forbid_hashes = (set(leak['eval_prompt_hashes']) | set(leak['eval_text_hashes']) |
                     set(leak['eval_ids_hashes']) | set(leak['wt2_window_hashes']))
    tok = C.load_tok(C.SRC_ROOT)
    eval_ids = {json.loads(l)['id'] for l in open(C.EVAL / 'eval_nemochonk_11domain.jsonl') if l.strip()}
    src_rows = [json.loads(l) for l in open(C.MIA11) if l.strip()]
    held = [r for r in src_rows if r['id'] not in eval_ids]
    held_by_id = {r['id']: r for r in held}
    banks = S.bucket_prompt_bank(tok, held, forbid64, forbid_hashes)
    # find duplicates per bucket (keep first occurrence)
    seen = set(); jobs = []; used_global = {}
    for b in range(5):
        for w in range(C.ONPOL_PER_BUCKET):
            p = GEN_DIR / f'b{b}_w{w:02d}.npy'
            arr = np.load(str(p))
            h = hashlib.sha256(arr.tobytes()).hexdigest()
            if h in seen:
                jobs.append((b, w, h))
            else:
                seen.add(h); used_global[h] = (b, w)
    print(f'[repair157] duplicate slots {len(jobs)} -> need regeneration; existing unique {len(seen)}', flush=True)
    if not jobs:
        print('NO REPAIRS NEEDED', flush=True); return
    # collect used prompt hashes per bucket from metadata
    used_prompt = {b: set() for b in range(5)}
    for b in range(5):
        for w in range(C.ONPOL_PER_BUCKET):
            mf = GEN_DIR / f'b{b}_w{w:02d}.json'
            if mf.exists():
                try:
                    m = json.loads(mf.read_text())
                    if m.get('prompt_sha256'): used_prompt[b].add(m['prompt_sha256'])
                except Exception:
                    pass
    # engine
    from welq.engine.nemochonk_engine import NemoChonkEngine
    eng = NemoChonkEngine(C.FROZEN146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0)
    eng.capture_graph(); eng.reset_state()
    print(f'[repair157] engine loaded {time.time()-t0:.1f}s', flush=True)
    variant_ctr = {b: 0 for b in range(5)}

    def pick_prompt(b, attempt):
        bank = banks[b]
        unused = [p for p in bank if p['prompt_sha256'] not in used_prompt[b]]
        if unused:
            p = unused[(variant_ctr[b] + attempt) % len(unused)]
            return None, p  # use bank entry as-is
        # synthesize variant from a bank entry (append instruction to last message)
        variant_ctr[b] += 1
        p = bank[(variant_ctr[b] + attempt) % len(bank)]
        row = held_by_id[p['id']]
        msgs_all = [{'role': m['role'], 'content': m['content']} for m in row['messages']]
        pref = msgs_all[:int(p['prefix_msgs'])]
        if not pref: pref = msgs_all[:1]
        last = pref[-1]
        suffix = f'\n\nAdditional variation {variant_ctr[b]}: provide a fresh complete response with different numbers or steps.'
        if last['role'] == 'user':
            last = dict(last, content=str(last.get('content', '')) + suffix)
        else:
            pref = pref + [{'role': 'user', 'content': suffix.strip()}]
        pref[-1] = last if last['role'] == 'user' else pref[-1]
        txt = C.render_nemochonk(tok, pref, add_generation_prompt=True)
        ids = [int(x) for x in tok(txt, add_special_tokens=False)['input_ids']]
        if len(ids) > 256: ids = ids[-256:]
        ph = C.sha(json.dumps(pref, sort_keys=True, ensure_ascii=False))
        return dict(id=f"{p['id']}_var{variant_ctr[b]}", src_domain=p['src_domain'],
                    prefix_msgs=len(pref), prompt_ids=ids, prompt_sha256=ph, prompt_len=len(ids),
                    text='\n'.join(str(m.get('content', '')) for m in pref)), None

    repaired = 0
    for b, w, old_h in jobs:
        attempts = 0
        while True:
            custom, bankp = pick_prompt(b, attempts)
            if custom is not None:
                p = custom
            else:
                p = bankp
            prompt_ids = list(p['prompt_ids'])
            if custom is None:
                # mark prompt used so next replacement varies
                used_prompt[b].add(p['prompt_sha256'])
            else:
                used_prompt[b].add(p['prompt_sha256'])
            eng.reset_state()
            logits, _ = eng.prefill_layer_major(prompt_ids)
            cur = int(logits.argmax().item())
            toks = []
            for i in range(C.WINDOW_LEN):
                toks.append(cur)
                if i + 1 < C.WINDOW_LEN:
                    eng.step(cur, use_graph=eng.captured)
                    cur = eng.get_argmax()
            torch.cuda.synchronize()
            arr = np.asarray(toks, dtype=np.int32)
            h = hashlib.sha256(arr.tobytes()).hexdigest()
            txt = tok.decode(toks, skip_special_tokens=False)
            c64 = C.char64_set(txt); th = C.sha(txt)
            if h in seen or th in forbid_hashes or (c64 & forbid64):
                attempts += 1
                if attempts > 12:
                    raise RuntimeError(f'cannot repair b{b} w{w}: repeated dup/leak')
                if custom is None:
                    # try another unused bank prompt
                    continue
                continue
            np.save(str(GEN_DIR / f'b{b}_w{w:02d}.npy'), arr)
            (GEN_DIR / f'b{b}_w{w:02d}.json').write_text(json.dumps(dict(
                bucket=b, window=w, prompt_id=p['id'], prompt_sha256=p['prompt_sha256'],
                prompt_len=len(prompt_ids), seed=157, attempts=attempts, repaired=True,
                text_sha256=th, arr_sha256=h), sort_keys=True))
            seen.add(h); used_global[h] = (b, w); repaired += 1
            print(f'[repair157] b{b} w{w} repaired ({repaired}/{len(jobs)}) prompt={p["id"]} len={len(prompt_ids)} attempts={attempts}', flush=True)
            break
    eng.close()
    print('REPAIR157 DONE repaired', repaired, 'wall', round(time.time() - t0, 1), flush=True)


if __name__ == '__main__':
    main()
