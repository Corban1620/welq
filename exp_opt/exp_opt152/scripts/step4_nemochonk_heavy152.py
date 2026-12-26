"""exp152 Step 4: NemoChonk T=0/T=1.0 + 256-token no-hijack lossless benchmark."""
from __future__ import annotations
import os, sys, json, time, gc
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''; os.environ['MALLOC_ARENA_MAX'] = '1'
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt152/scripts')]
import torch
import common152 as C
from welq.engine.lookup import LookupEngine

def main():
    from transformers import AutoTokenizer
    from welq.engine.nemochonk_engine import NemoChonkEngine
    out = C.RES / 'step4_nemochonk152.jsonl'; out.unlink(missing_ok=True)
    tok = AutoTokenizer.from_pretrained(str(C.CKPT146), trust_remote_code=True)
    code = ("def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
            "    while i < len(a) and j < len(b):\n"
            "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n"
            "        else:\n            out.append(b[j]); j += 1\n"
            "    return out + a[i:] + b[j:]\n\n")
    txt = (code * 4) + "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n"
    r = tok.encode(txt, add_special_tokens=False)
    ids = [int(x) for x in (r['input_ids'] if isinstance(r, dict) else r)]
    t0 = time.time()
    eng = NemoChonkEngine(C.CKPT146, max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0, lookup=True)
    load_s = time.time() - t0
    print('[step4][nemochonk] loaded', round(load_s, 1), flush=True)
    @torch.no_grad()
    def gen(n, sampled, temp, seed, use_lookup):
        g = torch.Generator(device=eng.dev).manual_seed(seed) if sampled else None
        eng.reset_state(); eng.begin_prefill_state()
        logits, _ = eng.prefill_layer_major(ids)
        cur = int(logits.argmax().item()) if not sampled else int(torch.multinomial(
            torch.softmax(logits.float() / temp, -1), 1, generator=g).item())
        if use_lookup: eng.lookup_reset(ids)
        outt = []; ts = time.perf_counter()
        for i in range(n):
            outt.append(cur)
            if use_lookup: eng.lookup_propose(cur); eng.lookup_append([cur])
            eng.step(cur, use_graph=False); torch.cuda.synchronize()
            if sampled:
                cur = int(torch.multinomial(torch.softmax(eng.logits.float() / temp, -1), 1, generator=g).item())
            else:
                cur = eng.get_argmax()
        return outt, n / max(time.perf_counter() - ts, 1e-9)
    # 256-token greedy parity lookup off vs on
    a, sa = gen(256, False, 0.0, 1, False)
    b, sb = gen(256, False, 0.0, 1, True)
    m = sum(int(x == y) for x, y in zip(a, b))
    rec = dict(kind='lossless152', model='nemochonk', n=256, matches=m, total=256,
               pass_exact=bool(m == 256), lookup_off_tok_s=round(sa, 2), lookup_on_tok_s=round(sb, 2),
               lookup_stats=eng.lookup_stats(), load_s=round(load_s, 1))
    C.append(out, rec); print('[step4][nemochonk] lossless', rec, flush=True)
    # T=0/T=1.0 short benchmark (lookup on) and VRAM/RSS
    for sampled, temp in ((False, 0.0), (True, 1.0)):
        o, ts = gen(64, sampled, temp, 777, True)
        st = eng.offload_stats(); vr = eng.vram_gib()
        r = dict(kind='step4_nemochonk152', temp=('T0' if not sampled else 'T1.0'), n=64,
                 tok_s=round(ts, 2), lookup_stats=eng.lookup_stats(),
                 peak_reserved_gib=vr['peak_reserved'], rss_gib=st.get('rss_gib'),
                 adaptive_hit_pct=st.get('adaptive_hit_pct'))
        C.append(out, r); print('[step4][nemochonk]', r, flush=True)
    C.append(out, dict(kind='step4_nemochonk_summary152', load_s=round(load_s, 1),
                       lossless_256=bool(m == 256)))
    eng.close()

if __name__ == '__main__': main()
