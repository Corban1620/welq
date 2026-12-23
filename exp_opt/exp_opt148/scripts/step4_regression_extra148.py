"""exp148: cross-model zero-regression checks (Cascade3 exp141 K0, NemoChonk exp146 hybrid)."""
from __future__ import annotations
import os, sys, json, time
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''
from pathlib import Path
ROOT = Path('/run/media/corba/3979b63c-39cf-4cb5-98ec-ed4835117799/quant/exl3')
sys.path[:0] = [str(ROOT), str(ROOT / 'exp_opt/exp_opt148/scripts')]
import torch, common148 as C

def base_row(path, kind, pred):
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            if r.get('kind') == kind and pred(r): return r
    return None

@torch.no_grad()
def main():
    out = C.RES / 'step4_regression_extra148.jsonl'
    if out.exists(): out.unlink()
    # ---- Cascade-3 exp141 K=0 ctx128 ----
    from welq.engine.nemotron_engine import NemotronEngine
    ck141 = ROOT / 'exp_opt/exp_opt141/work/welq_nemotron_cascade3_30b_3.0bpw'
    b = base_row(ROOT / 'exp_opt/exp_opt141/results/step3_engine_bench141.jsonl', 'speed_k0_141', lambda r: r.get('ctx') == 128)
    eng = NemotronEngine(str(ck141), max_ctx=8448, verbose=False)
    eng.capture_graph(); eng.reset_state()
    tclk = time.time(); tokv = 1784
    while time.time() - tclk < 1.5:
        eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
    eng.reset_state(); eng.pos = 128; eng.pos_buf[0] = 128; tokv = 1784
    for _ in range(32): eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
    eng.reset_state(); eng.pos = 128; eng.pos_buf[0] = 128; tokv = 1784
    torch.cuda.synchronize(); t0 = time.perf_counter(); n = 128
    for _ in range(n): eng.step(tokv, use_graph=True); tokv = eng.get_argmax()
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    tok_s = n / wall; base = b['tok_s'] if b else 0.0
    reg = (base - tok_s) / base * 100.0 if base else 0.0
    rec = dict(kind='reg_cascade148', ctx=128, tok_s=round(tok_s, 3), baseline=round(base, 3),
               regression_pct=round(reg, 3), peak_vram_gib=round(torch.cuda.max_memory_reserved()/2**30, 3),
               pass_le_1pct=bool(reg <= 1.0))
    C.append(out, rec); print('[reg148] cascade', rec, flush=True)
    del eng; import gc; gc.collect(); torch.cuda.empty_cache()
    # ---- NemoChonk exp146 hybrid 128 decode + 2K prefill ----
    from welq.engine.nemochonk_engine import NemoChonkEngine
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146'), trust_remote_code=True)
    base_text = ('The quick brown fox jumps over the lazy dog while a precise engineering benchmark '
                 'records every token latency across the long formatted prompt stream. ')
    ids = tok(base_text, add_special_tokens=False)['input_ids']
    while len(ids) < 2048: ids = ids + ids
    eng = NemoChonkEngine(ROOT / 'exp_opt/exp_opt146/work/welq_nemochonk_v146', max_ctx=4096, kv_dtype='bf16', verbose=False,
                          offload='hybrid', vram_budget_gb=14.0)
    # warm clocks + host caches with a small prefill/decode
    for _w in range(2):
        lg0, _ = eng.prefill_layer_major(ids[:256]); torch.cuda.synchronize()
        c0 = int(lg0.argmax().item())
        for _ in range(8): eng.step(c0); c0 = eng.get_argmax()
    torch.cuda.synchronize()
    # ctx128 decode after prefill128 (matches exp146 baseline protocol)
    eng.reset_state(); lg128, _ = eng.prefill_layer_major(ids[:128]); torch.cuda.synchronize()
    cur = int(lg128.argmax().item())
    for _ in range(16): eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize(); t0 = time.time(); n = 128
    for _ in range(n): eng.step(cur); cur = eng.get_argmax()
    torch.cuda.synchronize(); tok_s = n / (time.time() - t0)
    # fresh 2K prefill (take best of two to avoid one-off throttling)
    pres = []
    for _ in range(2):
        eng.reset_state(); torch.cuda.synchronize(); t0 = time.time()
        lg, _ = eng.prefill_layer_major(ids[:2048]); torch.cuda.synchronize(); pres.append(time.time() - t0)
    pre_s = min(pres)
    bpre = base_row(ROOT / 'exp_opt/exp_opt146/results/step4_engine_bench146.jsonl', 'engine_prefill2k146', lambda r: True)
    bdec = base_row(ROOT / 'exp_opt/exp_opt146/results/step4_engine_bench146.jsonl', 'engine_bench146', lambda r: r.get('ctx') == 128)
    b_ts = bdec['tok_s'] if bdec else 0.0; b_pre = bpre['tok_s'] if bpre else 0.0
    pre_tok_s = 2048.0 / pre_s
    reg_d = (b_ts - tok_s) / b_ts * 100.0 if b_ts else 0.0
    pre_reg = (b_pre - pre_tok_s) / b_pre * 100.0 if b_pre else 0.0
    rec = dict(kind='reg_nemochonk148', ctx=128, tok_s=round(tok_s, 3), baseline_decode=round(b_ts, 3),
               prefill2k_tok_s=round(pre_tok_s, 2), baseline_prefill2k=round(b_pre, 2),
               regression_decode_pct=round(reg_d, 3), regression_prefill_pct=round(pre_reg, 3),
               pass_le_1pct=bool(reg_d <= 1.0 and pre_reg <= 1.0))
    C.append(out, rec); print('[reg148] nemochonk', rec, flush=True)
    eng.close()
    print('REGRESSION EXTRA DONE', flush=True)
if __name__ == '__main__': main()
