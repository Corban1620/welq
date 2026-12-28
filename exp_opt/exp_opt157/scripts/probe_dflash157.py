import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt157/scripts')]
import torch
import common157 as C

@torch.no_grad()
def main():
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from welq.engine.dflash2_nemochonk import NemoChonkDFlash2
    from welq.engine.nemochonk_dflash_spec import NemoChonkDFlashSession
    from transformers import AutoTokenizer
    ckpt = C.FROZEN146
    tok = AutoTokenizer.from_pretrained(str(ckpt), trust_remote_code=True)
    t0 = time.time()
    eng = NemoChonkEngine(ckpt, max_ctx=4096, kv_dtype='bf16', verbose=True,
                          offload='hybrid', vram_budget_gb=14.0)
    print('LOAD', time.time()-t0, 'full_graph', flush=True)
    eng.capture_graph(); eng.reset_state()
    print('CAP', time.time()-t0, 'full_moe', getattr(eng, '_moe_full_graph', None), flush=True)
    t1 = time.time()
    dflash = NemoChonkDFlash2(eng, str(C.DFLASH153), verbose=True)
    print('DFLASH LOAD', time.time()-t1, flush=True)
    sess = NemoChonkDFlashSession(eng, dflash, max_draft=7, lookup=True, verbose=True)
    text = 'The capital of France is'
    ids = [int(x) for x in tok(text, add_special_tokens=False)['input_ids']]
    eng.reset_state()
    t0=time.perf_counter(); base = eng.generate_greedy(ids, n_tokens=64, use_graph=True); k0w=time.perf_counter()-t0
    print('K0', len(base), base[:8], 'wall', k0w, 'tok_s', 64/k0w, flush=True)
    sess.reset_state()
    t0=time.perf_counter(); sess.prefill_cached(ids, sample=False); pre=time.perf_counter()-t0
    gen=[]; t0=time.perf_counter()
    while len(gen) < 64:
        em, rec = sess.step_greedy(); gen.extend(em)
    gen=gen[:64]; wall=time.perf_counter()-t0
    print('SPEC', gen[:8], 'match', sum(a==b for a,b in zip(base,gen)), '/64', 'pre', pre, 'wall', wall, 'tok_s', 64/wall, flush=True)
    print('STATS', len(sess.stats), sess.stats[:5], flush=True)
    # sampled speed
    genr = torch.Generator(device=eng.dev).manual_seed(123)
    sess.reset_state(); sess.prefill_cached(ids, sample=True, temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=genr)
    for _ in range(1):
        sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=genr)
    s0=len(sess.stats); emitted=0; t0=time.perf_counter()
    while emitted < 64:
        em, rec = sess.step_sampled(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, generator=genr); emitted += len(em)
    wall=time.perf_counter()-t0
    sts=sess.stats[s0:]
    print('SPEC_SAMPLED tok_s', emitted/wall, 'emitted', emitted, 'rounds', len(sts), 'tau', emitted/len(sts), 'first', sts[:2], flush=True)
    eng.close()

if __name__ == '__main__':
    main()
